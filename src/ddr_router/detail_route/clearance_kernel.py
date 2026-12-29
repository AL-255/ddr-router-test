"""Dynamic 3W/4W/5W + BGA neckdown clearance engine built on SpatialIndex (STRtree)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from shapely.geometry import LineString, Point
from shapely.geometry.base import BaseGeometry
from shapely.ops import nearest_points, unary_union

from ..config.schema import RouterConfig
from ..model.board import BoardModel, Pad
from ..model.geometry import Point2D, SpatialIndex, TraceSegment, Via


@dataclass(frozen=True)
class ClearanceViolation:
    """Single copper clearance, short, plane-split, or board-edge violation."""

    kind: str  # "short" | "spacing" | "pad_clearance" | "via_clearance" | "plane_split" | "board_edge"
    layer: str
    net_a: int
    net_b: int
    actual_mm: float
    required_mm: float
    pos: Point2D
    in_neckdown: bool = False


@dataclass
class ClearanceCheckResult:
    """Outcome of checking a candidate segment or via against the ClearanceKernel."""

    ok: bool
    min_clearance_mm: float = math.inf
    violations: List[ClearanceViolation] = field(default_factory=list)
    offending_net_ids: Set[int] = field(default_factory=set)


class ClearanceKernel:
    """Net-class-aware 3W/4W/5W + BGA neckdown spatial clearance engine.

    Maintains:
      - A static ``SpatialIndex`` for footprint pads and preserved non-routed copper.
      - A dynamic per-net ledger of routed ``TraceSegment`` and ``Via`` objects, backed
        by a lazily rebuilt ``SpatialIndex`` for O(log M) exact Shapely queries.
      - Cached BGA neckdown collar polygons and L2/L3 reference plane domains.
    """

    def __init__(
        self,
        board: BoardModel,
        config: RouterConfig,
        *,
        routed_net_ids: Optional[Set[int]] = None,
        safety_margin_mm: float = 0.004,
        drc_pad_via_clearance_mm: Optional[float] = None,
    ) -> None:
        self.board = board
        self.config = config
        self.signal_layers: Tuple[str, ...] = tuple(config.stackup.signal_layers) or (
            "F.Cu",
            "B.Cu",
        )
        self.safety_margin_mm = float(safety_margin_mm)
        # Outside BGA neckdown, keep pad/via clearances comfortably above min_clearance
        self.drc_pad_via_clearance_mm = (
            float(drc_pad_via_clearance_mm)
            if drc_pad_via_clearance_mm is not None
            else max(config.manufacturing.min_clearance_mm, 0.16)
        )
        self._routed_net_scope: Set[int] = (
            set(routed_net_ids)
            if routed_net_ids is not None
            else set(board.ddr_groups.all_ddr_net_ids)
        )

        # Board safe area for copper
        edge_clr = config.manufacturing.board_edge_clearance_mm
        if board.outline is not None:
            shrunk = board.outline.buffer(-edge_clr)
            self._safe_outline: Optional[BaseGeometry] = (
                shrunk if not shrunk.is_empty else board.outline
            )
        else:
            self._safe_outline = None

        # Cached BGA neckdown collars (and tight-pad collars where gap < 0.30 mm, e.g. 0.52 mm Micron SMD)
        self._bga_collars: List[BaseGeometry] = [
            bga.neckdown_collar for bga in board.bgas.values()
        ]
        self._bga_collar_union: Optional[BaseGeometry] = (
            unary_union(self._bga_collars) if self._bga_collars else None
        )
        self._tight_bga_collars: List[BaseGeometry] = [
            bga.neckdown_collar for bga in board.bgas.values() if bga.is_tight_pad
        ]
        self._tight_bga_collar_union: Optional[BaseGeometry] = (
            unary_union(self._tight_bga_collars) if self._tight_bga_collars else None
        )

        # Reference plane domains (In1.Cu for F.Cu, In2.Cu for B.Cu)
        self._plane_domains: Dict[str, List[Tuple[str, BaseGeometry]]] = {}
        self._build_plane_domains()

        # Static index: pads + non-routed board segments/arcs/vias
        self.static_index = SpatialIndex()
        self.static_pads_by_layer: Dict[str, List[Pad]] = {lyr: [] for lyr in self.signal_layers}
        self.static_segments_by_layer: Dict[str, List[TraceSegment]] = {
            lyr: [] for lyr in self.signal_layers
        }
        self.static_vias: List[Via] = []
        # Virtual BGA exit runway segments (prevent earlier nets from entombing unrouted exits)
        self.runway_segments_by_layer: Dict[str, List[TraceSegment]] = {
            lyr: [] for lyr in self.signal_layers
        }
        self._populate_static_index()

        # Dynamic routed copper by net_id
        self._net_segments: Dict[int, List[TraceSegment]] = {}
        self._net_vias: Dict[int, List[Via]] = {}
        self._dynamic_index = SpatialIndex()
        self._dynamic_dirty = False

    def _build_plane_domains(self) -> None:
        ref_map = {"F.Cu": "In1.Cu", "B.Cu": "In2.Cu"}
        for sig_lyr in self.signal_layers:
            plane_lyr = ref_map.get(sig_lyr)
            if not plane_lyr:
                self._plane_domains[sig_lyr] = []
                continue
            zones = self.board.get_zones_on_layer(plane_lyr)
            grouped: Dict[str, BaseGeometry] = {}
            for z in zones:
                key = z.net_name or f"NET_{z.net_id}"
                grouped[key] = (
                    unary_union([grouped[key], z.outline]) if key in grouped else z.outline
                )
            # Slightly tighter than hs_auditor's 0.05mm buffer so anything passing here passes audit
            self._plane_domains[sig_lyr] = [
                (k, dom.buffer(0.03)) for k, dom in grouped.items()
            ]

    def add_static_copper(
        self,
        segments: Sequence[TraceSegment] = (),
        vias: Sequence[Via] = (),
    ) -> None:
        """Register pre-routed BGA escape segments/vias as persistent per-net obstacles.

        Each net ignores its own escape copper while respecting every other net's escape
        segments and dogbone vias across PathFinder rip-up iterations.
        """
        for seg in segments:
            if seg.layer not in self.signal_layers:
                continue
            self.static_segments_by_layer[seg.layer].append(seg)
            self.static_index.add_segment(seg)
        for via in vias:
            self.static_vias.append(via)
            self.static_index.add_via(via, layers=self.signal_layers)

    def add_escape_runways(self, escape_plan: object, runway_mm: float = 0.80) -> None:
        """Register virtual outward keepout runways in front of every escaped BGA exit port.

        Prevents earlier-routed nets from turning sideways right across an adjacent unrouted
        BGA exit port and entombing it inside the neckdown collar. Runways are ONLY used as
        A* keepouts for OTHER nets (never emitted as PCB copper and ignored by check_segment).
        """
        escaped_pins = getattr(escape_plan, "escaped_pins", None)
        if not escaped_pins:
            return
        for ep in escaped_pins.values():
            if ep.layer not in self.signal_layers:
                continue
            bga = self.board.bgas.get(ep.footprint_ref)
            if bga is None:
                continue
            bx0, by0, bx1, by1 = bga.bbox
            ex, ey = ep.exit_pos.x, ep.exit_pos.y
            # Determine outward unit normal from the BGA face this pin exited
            dx_l = bx0 - ex
            dx_r = ex - bx1
            dy_t = by0 - ey
            dy_b = ey - by1
            best = max(dx_l, dx_r, dy_t, dy_b)
            if best <= 0.0:
                continue
            if best == dx_l:
                ox, oy = -1.0, 0.0
            elif best == dx_r:
                ox, oy = 1.0, 0.0
            elif best == dy_t:
                ox, oy = 0.0, -1.0
            else:
                ox, oy = 0.0, 1.0
            # Keep runway strictly inside BGA neckdown collar so adjacent 0.40mm ports stay parallel
            cmin_x, cmin_y, cmax_x, cmax_y = bga.neckdown_collar.bounds
            max_len = runway_mm
            if ox < 0:
                max_len = min(max_len, max(0.0, ex - cmin_x - 0.15))
            elif ox > 0:
                max_len = min(max_len, max(0.0, cmax_x - ex - 0.15))
            elif oy < 0:
                max_len = min(max_len, max(0.0, ey - cmin_y - 0.15))
            else:
                max_len = min(max_len, max(0.0, cmax_y - ey - 0.15))
            if max_len < 0.25:
                continue
            r_end = Point2D(round(ex + ox * max_len, 4), round(ey + oy * max_len, 4))
            neck_w = bga.effective_neckdown_width(self.config)
            self.runway_segments_by_layer[ep.layer].append(
                TraceSegment(
                    net_id=ep.net_id,
                    layer=ep.layer,
                    start=ep.exit_pos,
                    end=r_end,
                    width_mm=neck_w,
                    is_neckdown=True,
                )
            )

    def _populate_static_index(self) -> None:
        for fp in self.board.footprints.values():
            for pad in fp.pads:
                poly = pad.to_copper_polygon()
                pad_lyrs = [
                    lyr
                    for lyr in self.signal_layers
                    if lyr in pad.layers or "*.Cu" in pad.layers
                ]
                if not pad_lyrs:
                    pad_lyrs = ["F.Cu"]
                for lyr in pad_lyrs:
                    self.static_pads_by_layer[lyr].append(pad)
                    self.static_index.add_geometry(
                        layer=lyr,
                        net_id=pad.net_id,
                        kind="pad",
                        geometry=poly,
                        centerline=Point(pad.pos.x, pad.pos.y),
                        width_mm=max(pad.size_mm),
                        payload=pad,
                    )

        for seg in self.board.segments:
            if seg.net_id in self._routed_net_scope or seg.layer not in self.signal_layers:
                continue
            self.static_segments_by_layer[seg.layer].append(seg)
            self.static_index.add_segment(seg)

        for arc in self.board.arcs:
            if arc.net_id in self._routed_net_scope or arc.layer not in self.signal_layers:
                continue
            self.static_index.add_arc(arc)

        for via in self.board.vias:
            if via.net_id in self._routed_net_scope:
                continue
            self.static_vias.append(via)
            self.static_index.add_via(via, layers=self.signal_layers)

    def _ensure_dynamic_index(self) -> SpatialIndex:
        if self._dynamic_dirty:
            idx = SpatialIndex()
            for segs in self._net_segments.values():
                for s in segs:
                    if s.layer in self.signal_layers:
                        idx.add_segment(s)
            for vias in self._net_vias.values():
                for v in vias:
                    idx.add_via(v, layers=self.signal_layers)
            self._dynamic_index = idx
            self._dynamic_dirty = False
        return self._dynamic_index

    def set_net_route(
        self,
        net_id: int,
        segments: Sequence[TraceSegment],
        vias: Sequence[Via] = (),
    ) -> None:
        """Register or replace routed copper for ``net_id`` in the dynamic spatial index."""
        self._net_segments[net_id] = list(segments)
        self._net_vias[net_id] = list(vias)
        self._dynamic_dirty = True

    def add_net_copper(
        self,
        net_id: int,
        segments: Sequence[TraceSegment] = (),
        vias: Sequence[Via] = (),
    ) -> None:
        """Append routed copper for ``net_id``."""
        self._net_segments.setdefault(net_id, []).extend(segments)
        self._net_vias.setdefault(net_id, []).extend(vias)
        self._dynamic_dirty = True

    def remove_net_route(self, net_id: int) -> None:
        """Remove all dynamic routed copper belonging to ``net_id`` (PathFinder rip-up)."""
        changed = False
        if net_id in self._net_segments:
            del self._net_segments[net_id]
            changed = True
        if net_id in self._net_vias:
            del self._net_vias[net_id]
            changed = True
        if changed:
            self._dynamic_dirty = True

    def get_net_segments(self, net_id: int) -> List[TraceSegment]:
        return list(self._net_segments.get(net_id, ()))

    def get_net_vias(self, net_id: int) -> List[Via]:
        return list(self._net_vias.get(net_id, ()))

    def all_dynamic_segments(self) -> List[TraceSegment]:
        out: List[TraceSegment] = []
        for segs in self._net_segments.values():
            out.extend(segs)
        return out

    def all_dynamic_vias(self) -> List[Via]:
        out: List[Via] = []
        for vias in self._net_vias.values():
            out.extend(vias)
        return out

    def is_in_neckdown_collar(self, pt: Point2D) -> bool:
        if self._bga_collar_union is None:
            return False
        return bool(self._bga_collar_union.covers(Point(pt.x, pt.y)))

    def is_in_tight_neckdown_collar(self, pt: Point2D) -> bool:
        if self._tight_bga_collar_union is None:
            return False
        return bool(self._tight_bga_collar_union.covers(Point(pt.x, pt.y)))

    def segment_in_neckdown_collar(self, p0: Point2D, p1: Point2D) -> bool:
        if not self._bga_collars:
            return False
        line = LineString([p0.as_tuple(), p1.as_tuple()])
        return any(c.covers(line) for c in self._bga_collars)

    def segment_in_tight_neckdown_collar(self, p0: Point2D, p1: Point2D) -> bool:
        if not self._tight_bga_collars:
            return False
        line = LineString([p0.as_tuple(), p1.as_tuple()])
        return any(c.covers(line) for c in self._tight_bga_collars)

    def effective_neckdown_clearance_mm(self, pt: Optional[Point2D] = None) -> float:
        base = self.config.impedance.neckdown.clearance_mm
        if pt is not None and self.is_in_tight_neckdown_collar(pt):
            return min(base, self.config.manufacturing.min_clearance_mm)
        return base

    def effective_neckdown_width_mm(self, pt: Optional[Point2D] = None) -> float:
        base = self.config.impedance.neckdown.width_mm
        if pt is not None and self.is_in_tight_neckdown_collar(pt):
            return min(base, self.config.manufacturing.min_trace_width_mm)
        return base

    def is_inside_board(self, pt: Point2D, extra_margin_mm: float = 0.0) -> bool:
        if self._safe_outline is None:
            return True
        if extra_margin_mm <= 0.0:
            return bool(self._safe_outline.covers(Point(pt.x, pt.y)))
        return bool(self._safe_outline.buffer(-extra_margin_mm).covers(Point(pt.x, pt.y)))

    def plane_domain_index_at(self, layer: str, pt: Point2D) -> int:
        """Return index of covering reference plane domain on ``layer``, or -1 if void."""
        domains = self._plane_domains.get(layer)
        if not domains:
            return 0
        p = Point(pt.x, pt.y)
        for idx, (_, dom) in enumerate(domains):
            if dom.covers(p):
                return idx
        return -1

    def crosses_plane_split(self, layer: str, p0: Point2D, p1: Point2D) -> bool:
        """Return True if segment ``p0 -> p1`` on ``layer`` crosses a reference plane split/void."""
        if not self.config.via_rules.return_path.forbid_plane_split_crossing:
            return False
        domains = self._plane_domains.get(layer)
        if not domains:
            return False
        if self.segment_in_neckdown_collar(p0, p1):
            return False
        line = LineString([p0.as_tuple(), p1.as_tuple()])
        if line.length < 1e-6:
            return False
        return not any(dom.covers(line) for _, dom in domains)

    def nominal_width_mm(self, net_id: int, layer: str = "F.Cu") -> float:
        spec = self.board.ddr_groups.get(net_id)
        if spec.signal_class.is_differential:
            return self.config.diff_width(layer)
        return self.config.se_width(layer)

    def required_clearance_mm(
        self,
        net_a: int,
        width_a: float,
        net_b: int,
        width_b: float,
        *,
        pos: Optional[Point2D] = None,
        in_neckdown: Optional[bool] = None,
        layer: str = "F.Cu",
        kind_b: str = "segment",
    ) -> float:
        """Compute required edge-to-edge clearance (mm) between net_a and net_b."""
        if net_a == net_b:
            return 0.0

        neck = (
            in_neckdown
            if in_neckdown is not None
            else (self.is_in_neckdown_collar(pos) if pos is not None else False)
        )

        # Pad/via obstacles use manufacturing/DRC clearance (or neckdown inside BGA collar)
        if kind_b in {"pad", "via"}:
            if neck and self.config.impedance.neckdown.enabled:
                return self.effective_neckdown_clearance_mm(pos)
            return self.drc_pad_via_clearance_mm

        spec_a = self.board.ddr_groups.get(net_a)
        spec_b = self.board.ddr_groups.get(net_b)
        is_partner = spec_a.diff_partner_net_id == net_b
        req = self.config.required_e2e_clearance_mm(
            spec_a.signal_class.value,
            spec_a.group_id,
            width_a,
            spec_b.signal_class.value,
            spec_b.group_id,
            width_b,
            is_diff_partner=is_partner,
            in_neckdown=neck,
            layer=layer,
        )
        if neck and not is_partner and pos is not None and self.is_in_tight_neckdown_collar(pos):
            return min(req, self.config.manufacturing.min_clearance_mm)
        return req

    def max_search_radius_mm(self, layer: str = "F.Cu") -> float:
        se_w = self.config.se_width(layer)
        max_kw = max(
            self.config.spacing_rules.intra_group_kw,
            self.config.spacing_rules.inter_group_kw,
            self.config.spacing_rules.dqs_to_other_kw,
            self.config.spacing_rules.ck_to_other_kw,
        )
        return max((max_kw - 1.0) * se_w, self.config.spacing_rules.non_ddr_to_ddr_mm) + 0.25

    def check_segment(
        self,
        seg: TraceSegment,
        *,
        ignore_net_ids: Iterable[int] = (),
        check_plane_split: bool = True,
        check_board_edge: bool = True,
    ) -> ClearanceCheckResult:
        """Exact STRtree check of a candidate segment against static & dynamic copper."""
        ignored = set(ignore_net_ids)
        ignored.add(seg.net_id)
        violations: List[ClearanceViolation] = []
        offending: Set[int] = set()
        min_clr = math.inf

        if check_board_edge and self._safe_outline is not None:
            seg_poly = seg.to_copper_polygon()
            if not self._safe_outline.buffer(0.01).covers(seg_poly):
                violations.append(
                    ClearanceViolation(
                        kind="board_edge",
                        layer=seg.layer,
                        net_a=seg.net_id,
                        net_b=-1,
                        actual_mm=0.0,
                        required_mm=self.config.manufacturing.board_edge_clearance_mm,
                        pos=seg.midpoint,
                    )
                )
        else:
            seg_poly = seg.to_copper_polygon()

        if check_plane_split and self.crosses_plane_split(seg.layer, seg.start, seg.end):
            violations.append(
                ClearanceViolation(
                    kind="plane_split",
                    layer=seg.layer,
                    net_a=seg.net_id,
                    net_b=-1,
                    actual_mm=0.0,
                    required_mm=0.05,
                    pos=seg.midpoint,
                )
            )

        search_r = self.max_search_radius_mm(seg.layer)
        min_drc = self.config.manufacturing.min_clearance_mm

        for idx in (self.static_index, self._ensure_dynamic_index()):
            hits = idx.query_nearby(seg.layer, seg_poly, search_r, exclude_net_id=seg.net_id)
            for it, dist in hits:
                if it.net_id in ignored:
                    continue
                p_a, p_b = nearest_points(seg_poly, it.geometry)
                mid = Point2D(0.5 * (p_a.x + p_b.x), 0.5 * (p_a.y + p_b.y))
                in_neck = self.is_in_neckdown_collar(Point2D(p_a.x, p_a.y)) or self.is_in_neckdown_collar(
                    Point2D(p_b.x, p_b.y)
                )
                req = self.required_clearance_mm(
                    seg.net_id,
                    seg.width_mm,
                    it.net_id,
                    it.width_mm,
                    pos=mid,
                    in_neckdown=in_neck,
                    layer=seg.layer,
                    kind_b=it.kind,
                )
                spec_a = self.board.ddr_groups.get(seg.net_id)
                is_partner = spec_a.diff_partner_net_id == it.net_id
                if (
                    it.kind == "pad"
                    and not in_neck
                    and not is_partner
                    and spec_a.signal_class.is_ddr_high_speed
                ):
                    spec_b = self.board.ddr_groups.get(it.net_id)
                    if spec_b.signal_class.is_ddr_high_speed and isinstance(it.payload, Pad):
                        own_pads = self.board.get_pads_by_net(seg.net_id)
                        near_own = any(
                            p.footprint_ref == it.payload.footprint_ref
                            and p.pos.distance_to(it.payload.pos) < 2.5
                            for p in own_pads
                        )
                        if not near_own:
                            kw_req = self.config.required_e2e_clearance_mm(
                                spec_a.signal_class.value,
                                spec_a.group_id,
                                seg.width_mm,
                                spec_b.signal_class.value,
                                spec_b.group_id,
                                self.nominal_width_mm(it.net_id, seg.layer),
                                is_diff_partner=False,
                                in_neckdown=False,
                                layer=seg.layer,
                            )
                            req = max(req, kw_req)
                eff_req = (req - 0.012) if is_partner else (req + self.safety_margin_mm)

                if dist < min_clr:
                    min_clr = dist

                if dist + 1e-6 < eff_req:
                    if dist < min_drc:
                        vkind = "short"
                    elif it.kind == "pad":
                        vkind = "pad_clearance"
                    elif it.kind == "via":
                        vkind = "via_clearance"
                    else:
                        vkind = "spacing"
                    violations.append(
                        ClearanceViolation(
                            kind=vkind,
                            layer=seg.layer,
                            net_a=seg.net_id,
                            net_b=it.net_id,
                            actual_mm=round(dist, 4),
                            required_mm=round(req, 4),
                            pos=mid,
                            in_neckdown=in_neck,
                        )
                    )
                    offending.add(it.net_id)

        return ClearanceCheckResult(
            ok=(len(violations) == 0),
            min_clearance_mm=min_clr,
            violations=violations,
            offending_net_ids=offending,
        )

    def check_via(
        self,
        via: Via,
        *,
        ignore_net_ids: Iterable[int] = (),
        check_board_edge: bool = True,
    ) -> ClearanceCheckResult:
        """Exact STRtree check of a candidate via on all signal layers."""
        ignored = set(ignore_net_ids)
        ignored.add(via.net_id)
        violations: List[ClearanceViolation] = []
        offending: Set[int] = set()
        min_clr = math.inf

        via_poly = via.to_copper_polygon()
        if check_board_edge and self._safe_outline is not None:
            if not self._safe_outline.buffer(0.01).covers(via_poly):
                violations.append(
                    ClearanceViolation(
                        kind="board_edge",
                        layer="F.Cu",
                        net_a=via.net_id,
                        net_b=-1,
                        actual_mm=0.0,
                        required_mm=self.config.manufacturing.board_edge_clearance_mm,
                        pos=via.pos,
                    )
                )

        in_neck = self.is_in_neckdown_collar(via.pos)
        req_clr = (
            self.effective_neckdown_clearance_mm(via.pos)
            if (in_neck and self.config.impedance.neckdown.enabled)
            else self.drc_pad_via_clearance_mm
        )
        search_r = req_clr + 0.20

        for lyr in self.signal_layers:
            for idx in (self.static_index, self._ensure_dynamic_index()):
                hits = idx.query_nearby(lyr, via_poly, search_r, exclude_net_id=via.net_id)
                for it, dist in hits:
                    if it.net_id in ignored:
                        continue
                    if dist < min_clr:
                        min_clr = dist
                    if dist + 1e-6 < req_clr + self.safety_margin_mm:
                        violations.append(
                            ClearanceViolation(
                                kind="short"
                                if dist < self.config.manufacturing.min_clearance_mm
                                else "via_clearance",
                                layer=lyr,
                                net_a=via.net_id,
                                net_b=it.net_id,
                                actual_mm=round(dist, 4),
                                required_mm=round(req_clr, 4),
                                pos=via.pos,
                                in_neckdown=in_neck,
                            )
                        )
                        offending.add(it.net_id)

        return ClearanceCheckResult(
            ok=(len(violations) == 0),
            min_clearance_mm=min_clr,
            violations=violations,
            offending_net_ids=offending,
        )

    def find_all_violations(self) -> List[ClearanceViolation]:
        """Audit all dynamic routed segments and vias for shorts, 3W/4W/5W spacing, or splits."""
        all_violations: List[ClearanceViolation] = []
        seen_keys: Set[Tuple[str, str, int, int, int, int]] = set()

        for nid, segs in sorted(self._net_segments.items()):
            for seg in segs:
                res = self.check_segment(seg)
                for v in res.violations:
                    a, b = min(v.net_a, v.net_b), max(v.net_a, v.net_b)
                    key = (
                        v.kind,
                        v.layer,
                        a,
                        b,
                        int(round(v.pos.x * 10)),
                        int(round(v.pos.y * 10)),
                    )
                    if key not in seen_keys:
                        seen_keys.add(key)
                        all_violations.append(v)

        for nid, vias in sorted(self._net_vias.items()):
            for via in vias:
                res = self.check_via(via)
                for v in res.violations:
                    a, b = min(v.net_a, v.net_b), max(v.net_a, v.net_b)
                    key = (
                        v.kind,
                        v.layer,
                        a,
                        b,
                        int(round(v.pos.x * 10)),
                        int(round(v.pos.y * 10)),
                    )
                    if key not in seen_keys:
                        seen_keys.add(key)
                        all_violations.append(v)

        return all_violations
