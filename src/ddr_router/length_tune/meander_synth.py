"""Collision-free 45-degree chamfered trombone/accordion meander synthesizer.

Supports both single-ended traces and edge-coupled differential pairs while
enforcing:
  - >= 3W self-coupling spacing (preferred 3.5W-4W, e.g. 0.35-0.42 mm E2E)
  - 45-degree chamfered bends (strictly >= 135 deg interior angles; no 90 deg)
  - Binary-search amplitude sizing to +/-0.02 mm precision
  - STRtree collision checking against pads, vias, keepouts, other-net traces
    with full 3W/4W/5W clearances, board outline margins, BGA neckdown collars,
    and L3 reference plane splits on L4 (and L2 on L1).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

from shapely.geometry import LineString, Point, Polygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union
from shapely.strtree import STRtree

from ..config.schema import RouterConfig
from ..model.board import BoardModel
from ..model.geometry import Point2D, TraceArc, TraceSegment, Via
from ..model.netlist import NetSpec
from ..model.solution import RoutingSolution

_SQRT2 = math.sqrt(2.0)
_TAN_22_5 = math.tan(math.radians(22.5))  # sqrt(2) - 1 ~= 0.41421356
_TWO_MINUS_SQRT2 = 2.0 - _SQRT2  # ~= 0.58578644


@dataclass
class _ObstacleEntry:
    entry_id: int
    net_id: int
    layer: str
    kind: str  # "segment" | "arc" | "via" | "pad" | "keepout"
    geometry: BaseGeometry
    width_mm: float
    seg_ref_key: Optional[Tuple[int, int]] = None  # (net_id, seg_idx) for dynamic updates


class ObstacleIndex:
    """Spatial collision, clearance, and plane-split checker backed by Shapely STRtree."""

    def __init__(
        self,
        board: BoardModel,
        solution: RoutingSolution,
        config: RouterConfig,
        *,
        keepouts: Sequence[BaseGeometry] = (),
        safety_margin_mm: float = 0.008,
        min_pad_via_clearance_mm: float = 0.205,
    ) -> None:
        self.board = board
        self.config = config
        self.safety_margin_mm = safety_margin_mm
        self.min_pad_via_clearance_mm = max(
            config.manufacturing.min_clearance_mm, min_pad_via_clearance_mm
        )

        self._entries_by_layer: Dict[str, List[_ObstacleEntry]] = {}
        self._trees_by_layer: Dict[str, STRtree] = {}
        self._dirty_layers: Set[str] = set()
        self._next_id = 0

        # Board safe interior polygon (respecting board edge clearance)
        self._board_safe_area: Optional[BaseGeometry] = None
        if board.outline is not None:
            safe = board.outline.buffer(-config.manufacturing.board_edge_clearance_mm)
            if not safe.is_empty:
                self._board_safe_area = safe

        # Precompute continuous reference plane domains per signal layer
        # F.Cu -> In1.Cu, B.Cu -> In2.Cu
        self._plane_domains: Dict[str, List[BaseGeometry]] = {}
        if config.via_rules.return_path.forbid_plane_split_crossing:
            ref_map = {"F.Cu": "In1.Cu", "B.Cu": "In2.Cu"}
            for sig_lyr, plane_lyr in ref_map.items():
                zones = board.get_zones_on_layer(plane_lyr)
                if not zones:
                    continue
                by_net: Dict[str, BaseGeometry] = {}
                for z in zones:
                    key = z.net_name or f"NET_{z.net_id}"
                    by_net[key] = (
                        unary_union([by_net[key], z.outline]) if key in by_net else z.outline
                    )
                self._plane_domains[sig_lyr] = list(by_net.values())

        # Index static obstacles: pads, non-DDR board copper, keepouts, all vias
        sig_layers = tuple(config.stackup.signal_layers)
        for fp in board.footprints.values():
            for pad in fp.pads:
                poly = pad.to_copper_polygon()
                pad_lyrs = [
                    lyr for lyr in sig_layers if lyr in pad.layers or "*.Cu" in pad.layers
                ]
                for lyr in pad_lyrs:
                    self._add_entry(
                        layer=lyr,
                        net_id=pad.net_id,
                        kind="pad",
                        geometry=poly,
                        width_mm=max(pad.size_mm),
                    )

        for ko in keepouts:
            if ko is not None and not ko.is_empty:
                for lyr in sig_layers:
                    self._add_entry(
                        layer=lyr,
                        net_id=-999,
                        kind="keepout",
                        geometry=ko,
                        width_mm=0.0,
                    )

        # Preserve non-DDR copper from board if not replaced by solution
        routed_ids = solution.routed_net_ids
        for seg in board.segments:
            if seg.layer in sig_layers and seg.net_id not in routed_ids:
                self._add_entry(
                    layer=seg.layer,
                    net_id=seg.net_id,
                    kind="segment",
                    geometry=seg.to_copper_polygon(),
                    width_mm=seg.width_mm,
                )
        for arc in board.arcs:
            if arc.layer in sig_layers and arc.net_id not in routed_ids:
                self._add_entry(
                    layer=arc.layer,
                    net_id=arc.net_id,
                    kind="arc",
                    geometry=arc.to_copper_polygon(),
                    width_mm=arc.width_mm,
                )
        for via in board.vias:
            if via.net_id not in routed_ids:
                vpoly = via.to_copper_polygon()
                for lyr in sig_layers:
                    self._add_entry(
                        layer=lyr,
                        net_id=via.net_id,
                        kind="via",
                        geometry=vpoly,
                        width_mm=via.pad_mm,
                    )

        # Index solution vias & arcs
        for via in solution.vias:
            vpoly = via.to_copper_polygon()
            for lyr in sig_layers:
                self._add_entry(
                    layer=lyr,
                    net_id=via.net_id,
                    kind="via",
                    geometry=vpoly,
                    width_mm=via.pad_mm,
                )
        for arc in solution.arcs:
            if arc.layer in sig_layers:
                self._add_entry(
                    layer=arc.layer,
                    net_id=arc.net_id,
                    kind="arc",
                    geometry=arc.to_copper_polygon(),
                    width_mm=arc.width_mm,
                )

        # Index dynamic per-net solution segments (can be replaced when a net is tuned)
        self._net_seg_entries: Dict[int, List[_ObstacleEntry]] = {}
        self.sync_solution_segments(solution.segments)

    def _add_entry(
        self,
        *,
        layer: str,
        net_id: int,
        kind: str,
        geometry: BaseGeometry,
        width_mm: float,
        seg_ref_key: Optional[Tuple[int, int]] = None,
    ) -> _ObstacleEntry:
        entry = _ObstacleEntry(
            entry_id=self._next_id,
            net_id=net_id,
            layer=layer,
            kind=kind,
            geometry=geometry,
            width_mm=width_mm,
            seg_ref_key=seg_ref_key,
        )
        self._next_id += 1
        self._entries_by_layer.setdefault(layer, []).append(entry)
        self._dirty_layers.add(layer)
        return entry

    def sync_solution_segments(self, segments: Sequence[TraceSegment]) -> None:
        """Rebuild all dynamic solution segment entries from ``segments``."""
        # Remove previous dynamic segment entries
        for lyr, entries in self._entries_by_layer.items():
            kept = [e for e in entries if e.seg_ref_key is None]
            if len(kept) != len(entries):
                self._entries_by_layer[lyr] = kept
                self._dirty_layers.add(lyr)
        self._net_seg_entries.clear()

        sig_layers = set(self.config.stackup.signal_layers)
        per_net_idx: Dict[int, int] = {}
        for seg in segments:
            if seg.layer not in sig_layers:
                continue
            sidx = per_net_idx.get(seg.net_id, 0)
            per_net_idx[seg.net_id] = sidx + 1
            entry = self._add_entry(
                layer=seg.layer,
                net_id=seg.net_id,
                kind="segment",
                geometry=seg.to_copper_polygon(),
                width_mm=seg.width_mm,
                seg_ref_key=(seg.net_id, sidx),
            )
            self._net_seg_entries.setdefault(seg.net_id, []).append(entry)

    def update_net_segments(self, net_id: int, net_segments: Sequence[TraceSegment]) -> None:
        """Replace indexed dynamic segment obstacles for a single net."""
        old_entries = self._net_seg_entries.pop(net_id, [])
        if old_entries:
            old_ids = {e.entry_id for e in old_entries}
            for lyr in {e.layer for e in old_entries}:
                self._entries_by_layer[lyr] = [
                    e for e in self._entries_by_layer.get(lyr, []) if e.entry_id not in old_ids
                ]
                self._dirty_layers.add(lyr)

        sig_layers = set(self.config.stackup.signal_layers)
        new_entries: List[_ObstacleEntry] = []
        for sidx, seg in enumerate(net_segments):
            if seg.layer not in sig_layers:
                continue
            entry = self._add_entry(
                layer=seg.layer,
                net_id=net_id,
                kind="segment",
                geometry=seg.to_copper_polygon(),
                width_mm=seg.width_mm,
                seg_ref_key=(net_id, sidx),
            )
            new_entries.append(entry)
        self._net_seg_entries[net_id] = new_entries

    def _ensure_tree(self, layer: str) -> Optional[STRtree]:
        entries = self._entries_by_layer.get(layer)
        if not entries:
            return None
        if layer in self._dirty_layers or layer not in self._trees_by_layer:
            self._trees_by_layer[layer] = STRtree([e.geometry for e in entries])
            self._dirty_layers.discard(layer)
        return self._trees_by_layer[layer]

    def required_clearance_to_entry(
        self,
        spec_a: NetSpec,
        width_a: float,
        entry: _ObstacleEntry,
        *,
        layer: str,
        self_e2e_mm: float,
        in_neckdown: bool = False,
    ) -> float:
        """Compute required edge-to-edge clearance between candidate trace and an obstacle."""
        if entry.kind == "keepout":
            return self.safety_margin_mm

        if entry.net_id == spec_a.net_id:
            # Same-net non-adjacent segment self-coupling spacing; pads/vias of same net
            # may connect cleanly (handled by attachment exclusion elsewhere)
            if entry.kind == "segment":
                return self_e2e_mm + self.safety_margin_mm
            return 0.0

        spec_b = self.board.ddr_groups.get(entry.net_id)
        is_partner = spec_a.diff_partner_net_id == entry.net_id
        if is_partner:
            return self.config.diff_gap(layer) - 0.005

        if entry.kind in {"pad", "via"}:
            base = (
                self.config.impedance.neckdown.clearance_mm
                if in_neckdown
                else self.min_pad_via_clearance_mm
            )
            return base + self.safety_margin_mm

        req = self.config.required_e2e_clearance_mm(
            spec_a.signal_class.value,
            spec_a.group_id,
            width_a,
            spec_b.signal_class.value,
            spec_b.group_id,
            entry.width_mm,
            is_diff_partner=False,
            in_neckdown=in_neckdown,
            layer=layer,
        )
        return max(req, self.config.manufacturing.min_clearance_mm) + self.safety_margin_mm

    def line_covered_by_single_plane(self, layer: str, line: LineString) -> bool:
        """Return True iff ``line`` stays over a single continuous reference plane domain."""
        domains = self._plane_domains.get(layer)
        if not domains:
            return True
        if line.length < 1e-9:
            return True
        return any(dom.covers(line) for dom in domains)

    def inside_board_outline(self, copper_poly: BaseGeometry) -> bool:
        if self._board_safe_area is None:
            return True
        return bool(self._board_safe_area.covers(copper_poly))

    def inside_any_bga_collar(self, geom: BaseGeometry) -> bool:
        return any(bga.neckdown_collar.intersects(geom) for bga in self.board.bgas.values())

    def check_candidate_segments(
        self,
        net_id: int,
        layer: str,
        candidate_segments: Sequence[TraceSegment],
        *,
        replaced_seg_keys: Set[Tuple[int, int]],
        attachment_points: Sequence[Point2D] = (),
        self_e2e_mm: float = 0.280,
        allow_in_bga_collar: bool = False,
        partner_net_id: Optional[int] = None,
        clearance_width_override_mm: Optional[float] = None,
        skip_untouched_external: bool = False,
    ) -> bool:
        """Return True iff every candidate segment is 100% DRC-, 3W-, and plane-split-clean."""
        if not candidate_segments:
            return True

        spec_a = self.board.ddr_groups.get(net_id)
        tree = self._ensure_tree(layer)
        entries = self._entries_by_layer.get(layer, [])

        # Compute worst-case search radius once
        max_se_w = max(self.config.impedance.single_ended.width_mm.values())
        max_kw = max(
            self.config.spacing_rules.intra_group_kw,
            self.config.spacing_rules.inter_group_kw,
            self.config.spacing_rules.dqs_to_other_kw,
            self.config.spacing_rules.ck_to_other_kw,
        )
        search_r = (
            max((max_kw - 1.0) * max_se_w, self.config.spacing_rules.non_ddr_to_ddr_mm, self_e2e_mm)
            + 0.15
        )
        attach_pts = [Point(p.x, p.y) for p in attachment_points]

        # 1. Check each candidate segment against board outline, BGA collars, plane splits, and STRtree
        cand_polys: List[BaseGeometry] = []
        for seg in candidate_segments:
            if seg.length_mm < 1e-6:
                continue
            line = seg.to_centerline()
            poly = seg.to_copper_polygon()
            cand_polys.append(poly)

            # Untouched collinear lead-in/lead-out subsets of the original segment do not
            # move off the original centerline (they may legitimately enter a BGA collar).
            if skip_untouched_external and not seg.is_meander:
                continue

            if not self.inside_board_outline(poly):
                return False
            if not allow_in_bga_collar and self.inside_any_bga_collar(line):
                return False
            if not self.line_covered_by_single_plane(layer, line):
                return False

            if tree is None:
                continue
            hits = tree.query(poly.buffer(search_r))
            for idx in hits:
                entry = entries[int(idx)]
                if entry.seg_ref_key is not None and entry.seg_ref_key in replaced_seg_keys:
                    continue
                # Partner net is checked jointly when meandering coupled diff pairs
                if partner_net_id is not None and entry.net_id == partner_net_id:
                    if entry.seg_ref_key is not None and entry.seg_ref_key in replaced_seg_keys:
                        continue

                if entry.net_id == net_id:
                    # Allow touching same-net copper right at the attachment points
                    if entry.kind in {"pad", "via"}:
                        continue
                    if any(
                        entry.geometry.distance(ap) <= seg.width_mm + 0.08
                        and poly.distance(ap) <= seg.width_mm + 0.08
                        for ap in attach_pts
                    ):
                        continue

                in_neck = allow_in_bga_collar and self.inside_any_bga_collar(line)
                eff_w = (
                    clearance_width_override_mm
                    if clearance_width_override_mm is not None
                    else seg.width_mm
                )
                req = self.required_clearance_to_entry(
                    spec_a,
                    eff_w,
                    entry,
                    layer=layer,
                    self_e2e_mm=self_e2e_mm,
                    in_neckdown=in_neck,
                )
                if req <= 0.0:
                    continue
                dist = float(poly.distance(entry.geometry))
                if dist + 1e-4 < req:
                    return False

        # 2. Check internal self-spacing among non-adjacent candidate segments
        # Only pairs separated by enough polyline arc length (> 1.15 * (self_e2e + w))
        # represent opposing/adjacent meander legs rather than the same chamfered bend.
        n_cands = len(cand_polys)
        seg_lens = [s.length_mm for s in candidate_segments if s.length_mm >= 1e-6]
        min_arc_sep = 1.15 * (self_e2e_mm + candidate_segments[0].width_mm)
        for i in range(n_cands):
            arc_between = 0.0
            for j in range(i + 2, n_cands):
                arc_between += seg_lens[j - 1]
                if arc_between < min_arc_sep:
                    continue
                dist = float(cand_polys[i].distance(cand_polys[j]))
                if dist + 1e-4 < self_e2e_mm:
                    return False

        return True

    def max_lateral_clearance(
        self,
        net_id: int,
        layer: str,
        origin: Point2D,
        normal: Tuple[float, float],
        width_mm: float,
        *,
        max_probe_mm: float,
        replaced_seg_keys: Set[Tuple[int, int]],
        self_e2e_mm: float = 0.280,
        partner_net_id: Optional[int] = None,
        allow_in_bga_collar: bool = False,
        clearance_width_override_mm: Optional[float] = None,
        steps: int = 10,
    ) -> float:
        """Binary-search maximum collision-free lateral excursion from ``origin`` along ``normal``."""
        lo = 0.0
        hi = max_probe_mm
        best = 0.0
        for _ in range(steps):
            mid = 0.5 * (lo + hi)
            p_end = Point2D(origin.x + normal[0] * mid, origin.y + normal[1] * mid)
            probe = TraceSegment(
                net_id=net_id,
                layer=layer,
                start=origin,
                end=p_end,
                width_mm=width_mm,
            )
            ok = self.check_candidate_segments(
                net_id,
                layer,
                [probe],
                replaced_seg_keys=replaced_seg_keys,
                attachment_points=[origin],
                self_e2e_mm=self_e2e_mm,
                allow_in_bga_collar=allow_in_bga_collar,
                partner_net_id=partner_net_id,
                clearance_width_override_mm=clearance_width_override_mm,
            )
            if ok:
                best = mid
                lo = mid
            else:
                hi = mid
        return best


@dataclass(frozen=True)
class MeanderResult:
    """Outcome of a single-ended or differential meander synthesis attempt."""

    success: bool
    requested_extra_mm: float
    achieved_extra_mm: float
    remaining_extra_mm: float
    segments_added: int
    waves_inserted: int
    layer: str = "F.Cu"
    note: str = ""


def _round_pt(x: float, y: float) -> Point2D:
    return Point2D(round(x, 6), round(y, 6))


def _polyline_length(pts: Sequence[Point2D]) -> float:
    return sum(a.distance_to(b) for a, b in zip(pts[:-1], pts[1:]))


def _polyline_to_segments(
    pts: Sequence[Point2D],
    *,
    net_id: int,
    layer: str,
    width_mm: float,
    is_meander: bool = True,
) -> List[TraceSegment]:
    """Convert a sequence of 2D points into clean non-degenerate TraceSegments."""
    cleaned: List[Point2D] = []
    for p in pts:
        if not cleaned or cleaned[-1].distance_to(p) > 1e-4:
            cleaned.append(p)
    if len(cleaned) >= 2 and cleaned[-1] != pts[-1]:
        cleaned[-1] = pts[-1]
    segs: List[TraceSegment] = []
    for a, b in zip(cleaned[:-1], cleaned[1:]):
        if a.distance_to(b) > 1e-4:
            segs.append(
                TraceSegment(
                    net_id=net_id,
                    layer=layer,
                    start=a,
                    end=b,
                    width_mm=width_mm,
                    is_meander=is_meander,
                )
            )
    return segs


def _build_local_frame(start: Point2D, end: Point2D) -> Tuple[Tuple[float, float], Tuple[float, float], float]:
    """Return ``(tangent, left_normal, length_mm)`` for segment ``start -> end``."""
    dx = end.x - start.x
    dy = end.y - start.y
    length = math.hypot(dx, dy)
    if length < 1e-9:
        return (1.0, 0.0), (0.0, 1.0), 0.0
    tx, ty = dx / length, dy / length
    nx, ny = -ty, tx
    return (tx, ty), (nx, ny), length


def _to_world(
    origin: Point2D,
    tangent: Tuple[float, float],
    normal: Tuple[float, float],
    s: float,
    n: float,
) -> Point2D:
    return _round_pt(
        origin.x + s * tangent[0] + n * normal[0],
        origin.y + s * tangent[1] + n * normal[1],
    )


def build_chamfered_wave_points(
    origin: Point2D,
    tangent: Tuple[float, float],
    normal: Tuple[float, float],
    *,
    s_start: float,
    num_lobes: int,
    amplitude_mm: float,
    chamfer_mm: float,
    flat_mm: float,
    side: float = 1.0,
    bilateral: bool = False,
    amplitude_neg_mm: Optional[float] = None,
) -> Tuple[List[Point2D], float]:
    """Build 45-degree chamfered trombone/accordion vertices in world coordinates.

    All bends are strictly 135 degrees (no 90-degree or acute corners).
    Returns ``(points, s_end)`` where ``points[0]`` is at ``(s_start, 0)`` and
    ``points[-1]`` is at ``(s_end, 0)``.
    """
    c = chamfer_mm
    f = flat_mm
    amp_pos = amplitude_mm
    amp_neg = amplitude_mm if amplitude_neg_mm is None else amplitude_neg_mm
    pts: List[Point2D] = []
    s = s_start

    def _emit(sv: float, nv: float) -> None:
        pts.append(_to_world(origin, tangent, normal, sv, nv))

    if not bilateral:
        # Series of unilateral U-waves (all on `side` in {+1, -1})
        _emit(s, 0.0)
        for k in range(num_lobes):
            if k > 0:
                s += f
                _emit(s, 0.0)
            if amp_pos <= 2.0 * c + 1e-6:
                # Continuous 45-degree trapezoid (interior angle 135 deg everywhere)
                # Keep constant span (4c + f) so legs stay >= leg_pitch apart and
                # join continuously with the full U-wave at amp == 2c.
                h = amp_pos
                trap_flat = max(f, (4.0 * c + f) - 2.0 * h)
                _emit(s + h, side * h)
                _emit(s + h + trap_flat, side * h)
                _emit(s + 2.0 * h + trap_flat, 0.0)
                s += 2.0 * h + trap_flat
            else:
                # Full chamfered U-wave with vertical legs of length (amp - 2c)
                _emit(s + c, side * c)
                _emit(s + c, side * (amp_pos - c))
                _emit(s + 2.0 * c, side * amp_pos)
                _emit(s + 2.0 * c + f, side * amp_pos)
                _emit(s + 3.0 * c + f, side * (amp_pos - c))
                _emit(s + 3.0 * c + f, side * c)
                _emit(s + 4.0 * c + f, 0.0)
                s += 4.0 * c + f
        return pts, s

    # Bilateral alternating accordion across baseline (starts on `side`, then alternates)
    _emit(s, 0.0)
    cur_sign = side
    for k in range(num_lobes):
        amp_k = amp_pos if cur_sign == side else amp_neg
        if k == 0:
            # Entry from baseline (s, 0) to lobe 0 top
            _emit(s + c, cur_sign * c)
            if amp_k > 2.0 * c + 1e-6:
                _emit(s + c, cur_sign * (amp_k - c))
            _emit(s + 2.0 * c, cur_sign * amp_k)
            _emit(s + 2.0 * c + f, cur_sign * amp_k)
            s += 2.0 * c + f
        else:
            prev_sign = -cur_sign
            prev_amp = amp_pos if prev_sign == side else amp_neg
            # Continuous vertical drop/rise across baseline from prev_sign*prev_amp to cur_sign*amp_k
            _emit(s + c, prev_sign * (prev_amp - c))
            _emit(s + c, cur_sign * (amp_k - c))
            _emit(s + 2.0 * c, cur_sign * amp_k)
            _emit(s + 2.0 * c + f, cur_sign * amp_k)
            s += 2.0 * c + f
        cur_sign = -cur_sign

    # Exit from last lobe back to baseline
    last_sign = -cur_sign
    last_amp = amp_pos if last_sign == side else amp_neg
    _emit(s + c, last_sign * (last_amp - c))
    if last_amp > 2.0 * c + 1e-6:
        _emit(s + c, last_sign * c)
    _emit(s + 2.0 * c, 0.0)
    s += 2.0 * c
    return pts, s


def offset_polyline_mitered(
    pts: Sequence[Point2D],
    offset_mm: float,
) -> List[Point2D]:
    """Offset an octilinear polyline laterally by ``offset_mm`` (+left / -right) with exact miters.

    For 45-degree chamfered centerlines, every resulting segment is strictly parallel
    to the centerline segment at exact perpendicular distance ``abs(offset_mm)``.
    """
    if len(pts) < 2:
        return list(pts)

    # Deduplicate consecutive identical points
    clean: List[Point2D] = [pts[0]]
    for p in pts[1:]:
        if p.distance_to(clean[-1]) > 1e-7:
            clean.append(p)
    if len(clean) < 2:
        return clean

    tangents: List[Tuple[float, float]] = []
    normals: List[Tuple[float, float]] = []
    for a, b in zip(clean[:-1], clean[1:]):
        dx, dy = b.x - a.x, b.y - a.y
        L = math.hypot(dx, dy)
        tx, ty = dx / L, dy / L
        tangents.append((tx, ty))
        normals.append((-ty, tx))

    out: List[Point2D] = []
    # First point
    out.append(_round_pt(clean[0].x + offset_mm * normals[0][0], clean[0].y + offset_mm * normals[0][1]))

    # Interior vertices
    for i in range(1, len(clean) - 1):
        u = tangents[i - 1]
        v = tangents[i]
        nu = normals[i - 1]
        nv = normals[i]
        denom = 1.0 + (u[0] * v[0] + u[1] * v[1])
        if denom < 1e-6:
            # 180-deg reversal fallback (should not happen in chamfered waves)
            mx, my = nu[0], nu[1]
        else:
            mx = (nu[0] + nv[0]) / denom
            my = (nu[1] + nv[1]) / denom
        out.append(_round_pt(clean[i].x + offset_mm * mx, clean[i].y + offset_mm * my))

    # Last point
    out.append(
        _round_pt(clean[-1].x + offset_mm * normals[-1][0], clean[-1].y + offset_mm * normals[-1][1])
    )
    return out


def _self_spacing_e2e(config: RouterConfig, width_mm: float, is_diff: bool = False) -> float:
    """Compute required meander self-coupling E2E spacing (>= 3W, pref 3.5W-4W)."""
    ref_w = max(width_mm, config.se_width("F.Cu"))
    # Enforce >= 3W C2C (2W E2E), preferring meander_self_kw (3.5W -> 0.350 mm on 3313)
    kw = max(3.0, config.spacing_rules.meander_self_kw)
    base = (kw - 1.0) * ref_w
    if is_diff:
        return max(base, 0.350)
    return max(base, 2.0 * ref_w)


def _find_free_windows(
    seg: TraceSegment,
    obstacles: ObstacleIndex,
    *,
    replaced_seg_keys: Set[Tuple[int, int]],
    self_e2e_mm: float,
    width_mm: float,
    lead_margin_mm: float,
    max_probe_mm: float,
    sample_step_mm: float = 0.25,
    partner_net_id: Optional[int] = None,
    clearance_width_override_mm: Optional[float] = None,
) -> List[Tuple[float, float, float, float]]:
    """Scan a straight segment for collision-free meander windows.

    Returns a list of ``(s_start, s_end, min_left_mm, min_right_mm)`` windows
    strictly outside BGA neckdown collars.
    """
    tangent, normal, length = _build_local_frame(seg.start, seg.end)
    usable_len = length - 2.0 * lead_margin_mm
    if usable_len < 0.60:
        return []

    n_samples = max(3, int(usable_len / sample_step_mm) + 1)
    s_vals = [
        lead_margin_mm + usable_len * i / (n_samples - 1) for i in range(n_samples)
    ]

    left_env: List[float] = []
    right_env: List[float] = []
    valid_sample: List[bool] = []
    for s in s_vals:
        pt = _to_world(seg.start, tangent, normal, s, 0.0)
        if obstacles.inside_any_bga_collar(Point(pt.x, pt.y)):
            left_env.append(0.0)
            right_env.append(0.0)
            valid_sample.append(False)
            continue
        ml = obstacles.max_lateral_clearance(
            seg.net_id,
            seg.layer,
            pt,
            normal,
            width_mm,
            max_probe_mm=max_probe_mm,
            replaced_seg_keys=replaced_seg_keys,
            self_e2e_mm=self_e2e_mm,
            partner_net_id=partner_net_id,
            clearance_width_override_mm=clearance_width_override_mm,
            steps=8,
        )
        mr = obstacles.max_lateral_clearance(
            seg.net_id,
            seg.layer,
            pt,
            (-normal[0], -normal[1]),
            width_mm,
            max_probe_mm=max_probe_mm,
            replaced_seg_keys=replaced_seg_keys,
            self_e2e_mm=self_e2e_mm,
            partner_net_id=partner_net_id,
            clearance_width_override_mm=clearance_width_override_mm,
            steps=8,
        )
        left_env.append(ml)
        right_env.append(mr)
        valid_sample.append(max(ml, mr) >= 0.25)

    # Extract contiguous valid spans
    windows: List[Tuple[float, float, float, float]] = []
    i = 0
    while i < n_samples:
        if not valid_sample[i]:
            i += 1
            continue
        j = i
        while j + 1 < n_samples and valid_sample[j + 1]:
            j += 1
        if j > i:
            s0 = s_vals[i]
            s1 = s_vals[j]
            ml_min = min(left_env[i : j + 1])
            mr_min = min(right_env[i : j + 1])
            windows.append((s0, s1, ml_min, mr_min))
            # Also try the tighter inner half if the outer edges are pinched by an obstacle
            if j - i >= 4:
                best_l = max(left_env[i : j + 1])
                best_r = max(right_env[i : j + 1])
                if best_l > ml_min + 0.5 or best_r > mr_min + 0.5:
                    thresh = 0.5 * max(best_l, best_r)
                    sub_i = next((k for k in range(i, j + 1) if max(left_env[k], right_env[k]) >= thresh), i)
                    sub_j = next((k for k in range(j, i - 1, -1) if max(left_env[k], right_env[k]) >= thresh), j)
                    if sub_j > sub_i and (sub_i > i or sub_j < j):
                        windows.append(
                            (
                                s_vals[sub_i],
                                s_vals[sub_j],
                                min(left_env[sub_i : sub_j + 1]),
                                min(right_env[sub_i : sub_j + 1]),
                            )
                        )
        i = j + 1

    # Prefer wider/longer windows first
    windows.sort(key=lambda w: (w[1] - w[0]) * max(w[2], w[3]), reverse=True)
    return windows


def synthesize_se_meander_on_segment(
    seg: TraceSegment,
    seg_index: int,
    extra_len_mm: float,
    obstacles: ObstacleIndex,
    config: RouterConfig,
    *,
    max_amplitude_mm: float = 4.5,
    tolerance_mm: float = 0.02,
) -> Tuple[List[TraceSegment], MeanderResult]:
    """Insert a collision-free 45-degree chamfered meander into one SE segment.

    Uses binary-search amplitude sizing across collision-free lateral envelopes
    to add as close to ``extra_len_mm`` as physically fits without violating
    3W/4W/5W clearances, meander self-spacing (>= 3W), BGA collars, pads/vias,
    or L3 reference plane splits on L4.
    """
    if extra_len_mm <= tolerance_mm:
        return [seg], MeanderResult(
            success=True,
            requested_extra_mm=extra_len_mm,
            achieved_extra_mm=0.0,
            remaining_extra_mm=0.0,
            segments_added=0,
            waves_inserted=0,
            layer=seg.layer,
        )

    w = seg.width_mm
    self_e2e = _self_spacing_e2e(config, w, is_diff=False)
    chamfer = round(max(1.5 * w, 0.20), 4)  # ~0.21 mm for 0.14 mm SE
    leg_pitch = w + self_e2e  # >= 0.49 mm for 3.5W self-spacing
    flat = max(0.08, leg_pitch - 2.0 * chamfer)
    # Recompute exact leg pitch in case flat was floored
    leg_pitch = 2.0 * chamfer + flat
    lead_margin = max(0.30, 0.8 * leg_pitch)

    tangent, normal, seg_len = _build_local_frame(seg.start, seg.end)
    replaced_keys = {(seg.net_id, seg_index)}

    windows = _find_free_windows(
        seg,
        obstacles,
        replaced_seg_keys=replaced_keys,
        self_e2e_mm=self_e2e,
        width_mm=w,
        lead_margin_mm=lead_margin,
        max_probe_mm=max_amplitude_mm,
    )
    if not windows:
        return [seg], MeanderResult(
            success=False,
            requested_extra_mm=extra_len_mm,
            achieved_extra_mm=0.0,
            remaining_extra_mm=extra_len_mm,
            segments_added=0,
            waves_inserted=0,
            layer=seg.layer,
            note="No collision-free meander window on segment",
        )

    best_segs: Optional[List[TraceSegment]] = None
    best_gain = 0.0
    best_lobes = 0

    def _try_build_and_validate(
        s0: float,
        s1: float,
        num_lobes: int,
        amp: float,
        side: float,
        bilateral: bool,
        amp_neg: Optional[float] = None,
    ) -> Optional[Tuple[List[TraceSegment], float]]:
        wave_pts, s_end = build_chamfered_wave_points(
            seg.start,
            tangent,
            normal,
            s_start=s0,
            num_lobes=num_lobes,
            amplitude_mm=amp,
            chamfer_mm=chamfer,
            flat_mm=flat,
            side=side,
            bilateral=bilateral,
            amplitude_neg_mm=amp_neg,
        )
        if s_end > s1 + 1e-4 or s_end > seg_len - lead_margin + 1e-4:
            return None

        # Assemble full segment replacement with exact seg.start / seg.end
        full_pts: List[Point2D] = [seg.start] + wave_pts + [seg.end]
        cand_segs = _polyline_to_segments(
            full_pts,
            net_id=seg.net_id,
            layer=seg.layer,
            width_mm=w,
            is_meander=True,
        )
        # Mark entry/exit straight stubs as non-meander if they exist
        if len(cand_segs) >= 3:
            cand_segs[0] = TraceSegment(
                net_id=seg.net_id,
                layer=seg.layer,
                start=cand_segs[0].start,
                end=cand_segs[0].end,
                width_mm=w,
                is_meander=False,
            )
            cand_segs[-1] = TraceSegment(
                net_id=seg.net_id,
                layer=seg.layer,
                start=cand_segs[-1].start,
                end=cand_segs[-1].end,
                width_mm=w,
                is_meander=False,
            )

        ok = obstacles.check_candidate_segments(
            seg.net_id,
            seg.layer,
            cand_segs,
            replaced_seg_keys=replaced_keys,
            attachment_points=[seg.start, seg.end],
            self_e2e_mm=self_e2e,
            skip_untouched_external=True,
        )
        if not ok:
            return None
        gain = sum(s.length_mm for s in cand_segs) - seg_len
        return cand_segs, gain

    # Evaluate windows and modes (bilateral when both sides free, unilateral left/right)
    for s0, s1, ml, mr in windows:
        span = s1 - s0
        modes: List[Tuple[bool, float, float, float]] = []
        # (bilateral, side, amp_pos_max, amp_neg_max)
        if ml >= 2.0 * chamfer + 0.05 and mr >= 2.0 * chamfer + 0.05:
            modes.append((True, 1.0, min(ml, max_amplitude_mm), min(mr, max_amplitude_mm)))
        if ml >= 0.15:
            modes.append((False, 1.0, min(ml, max_amplitude_mm), 0.0))
        if mr >= 0.15:
            modes.append((False, -1.0, min(mr, max_amplitude_mm), 0.0))

        for bilateral, side, amax_pos, amax_neg in modes:
            if bilateral:
                max_lobes = int((span - 2.0 * chamfer) / leg_pitch)
                if max_lobes < 2:
                    continue
                min_lobes = 2
            else:
                # Unilateral span for N lobes (A >= 2c): 4Nc + (2N - 1)f = 2N*leg_pitch - f
                max_lobes = int((span + flat) / (2.0 * leg_pitch))
                if max_lobes < 1:
                    # Check if a small single trapezoid fits
                    if span >= 2.0 * min(amax_pos, 2.0 * chamfer) + flat:
                        max_lobes = 1
                    else:
                        continue
                min_lobes = 1

            # Choose lobe counts: prefer moderate aspect ratio (compact waves)
            # Estimate ideal lobe count for requested extra length
            target_amp = min(amax_pos, 1.8)
            est_gain_per_lobe = max(0.3, 2.0 * target_amp - 2.0 * _TWO_MINUS_SQRT2 * chamfer)
            ideal_n = max(min_lobes, min(max_lobes, int(math.ceil(extra_len_mm / est_gain_per_lobe))))
            candidate_ns: List[int] = []
            for n in (ideal_n, max_lobes, min(max_lobes, ideal_n + 1), max(min_lobes, ideal_n - 1), min_lobes):
                if min_lobes <= n <= max_lobes and n not in candidate_ns:
                    candidate_ns.append(n)

            for n_lobes in candidate_ns:
                # Center the wave group nicely inside [s0, s1]
                if bilateral:
                    req_span = n_lobes * leg_pitch + 2.0 * chamfer
                else:
                    req_span = n_lobes * (4.0 * chamfer + flat) + max(0, n_lobes - 1) * flat
                s_centered = s0 + max(0.0, 0.5 * (span - req_span))

                # Determine upper amplitude bound
                hi_amp = amax_pos if not bilateral else min(amax_pos, amax_neg)
                lo_amp = (2.0 * chamfer + 0.02) if bilateral else 0.05
                if hi_amp < lo_amp:
                    continue

                # Check maximum achievable gain at hi_amp
                hi_res = _try_build_and_validate(
                    s_centered,
                    s1,
                    n_lobes,
                    hi_amp,
                    side,
                    bilateral,
                    hi_amp if bilateral else None,
                )
                if hi_res is None:
                    # Binary-search largest valid amplitude first
                    valid_lo, valid_hi = lo_amp, hi_amp
                    valid_best: Optional[Tuple[List[TraceSegment], float]] = None
                    for _ in range(10):
                        mid = 0.5 * (valid_lo + valid_hi)
                        res = _try_build_and_validate(
                            s_centered,
                            s1,
                            n_lobes,
                            mid,
                            side,
                            bilateral,
                            mid if bilateral else None,
                        )
                        if res is not None:
                            valid_best = res
                            valid_lo = mid
                            if res[1] >= extra_len_mm:
                                break
                        else:
                            valid_hi = mid
                    if valid_best is None:
                        continue
                    hi_res = valid_best
                    hi_amp = valid_lo

                if hi_res[1] <= extra_len_mm + tolerance_mm:
                    # Even max amplitude doesn't overshoot target — keep if best so far
                    if hi_res[1] > best_gain:
                        best_segs, best_gain, best_lobes = hi_res[0], hi_res[1], n_lobes
                    if abs(extra_len_mm - best_gain) <= tolerance_mm:
                        return best_segs, MeanderResult(
                            success=True,
                            requested_extra_mm=extra_len_mm,
                            achieved_extra_mm=round(best_gain, 5),
                            remaining_extra_mm=round(max(0.0, extra_len_mm - best_gain), 5),
                            segments_added=len(best_segs) - 1,
                            waves_inserted=best_lobes,
                            layer=seg.layer,
                        )
                    continue

                # hi_res overshoots target: binary-search exact amplitude in [lo_amp, hi_amp]
                lo = lo_amp
                hi = hi_amp
                local_best = hi_res
                for _ in range(18):
                    mid = 0.5 * (lo + hi)
                    res = _try_build_and_validate(
                        s_centered,
                        s1,
                        n_lobes,
                        mid,
                        side,
                        bilateral,
                        mid if bilateral else None,
                    )
                    if res is None:
                        hi = mid
                        continue
                    _, gain = res
                    if abs(gain - extra_len_mm) < abs(local_best[1] - extra_len_mm):
                        local_best = res
                    if abs(gain - extra_len_mm) <= tolerance_mm * 0.5:
                        local_best = res
                        break
                    if gain < extra_len_mm:
                        lo = mid
                    else:
                        hi = mid

                if (
                    best_segs is None
                    or abs(local_best[1] - extra_len_mm) < abs(best_gain - extra_len_mm)
                ):
                    best_segs, best_gain, best_lobes = local_best[0], local_best[1], n_lobes

                if abs(best_gain - extra_len_mm) <= tolerance_mm:
                    return best_segs, MeanderResult(
                        success=True,
                        requested_extra_mm=extra_len_mm,
                        achieved_extra_mm=round(best_gain, 5),
                        remaining_extra_mm=round(max(0.0, extra_len_mm - best_gain), 5),
                        segments_added=len(best_segs) - 1,
                        waves_inserted=best_lobes,
                        layer=seg.layer,
                    )

    if best_segs is None:
        return [seg], MeanderResult(
            success=False,
            requested_extra_mm=extra_len_mm,
            achieved_extra_mm=0.0,
            remaining_extra_mm=extra_len_mm,
            segments_added=0,
            waves_inserted=0,
            layer=seg.layer,
            note="Unable to fit collision-free meander wave",
        )

    rem = max(0.0, extra_len_mm - best_gain)
    return best_segs, MeanderResult(
        success=rem <= tolerance_mm,
        requested_extra_mm=extra_len_mm,
        achieved_extra_mm=round(best_gain, 5),
        remaining_extra_mm=round(rem, 5),
        segments_added=len(best_segs) - 1,
        waves_inserted=best_lobes,
        layer=seg.layer,
        note="" if rem <= tolerance_mm else "Partial meander absorption (segment envelope saturated)",
    )


def synthesize_se_meander(
    net_segments: List[TraceSegment],
    candidate_seg_indices: Sequence[int],
    extra_len_mm: float,
    obstacles: ObstacleIndex,
    config: RouterConfig,
    *,
    max_amplitude_mm: float = 4.5,
    tolerance_mm: float = 0.02,
) -> Tuple[List[TraceSegment], MeanderResult]:
    """Distribute SE meander length across one or more eligible segments of a net.

    Returns ``(updated_net_segments, MeanderResult)`` and updates ``obstacles``
    for this net when successful/partially successful.
    """
    if extra_len_mm <= tolerance_mm or not candidate_seg_indices:
        return list(net_segments), MeanderResult(
            success=extra_len_mm <= tolerance_mm,
            requested_extra_mm=extra_len_mm,
            achieved_extra_mm=0.0,
            remaining_extra_mm=max(0.0, extra_len_mm),
            segments_added=0,
            waves_inserted=0,
        )

    working = list(net_segments)
    net_id = working[candidate_seg_indices[0]].net_id

    # Sort eligible segments longest-first so meanders go on clean long straights
    ordered_ids = sorted(
        [i for i in candidate_seg_indices if 0 <= i < len(working)],
        key=lambda i: working[i].length_mm,
        reverse=True,
    )

    # Track segments by identity index shifting as replacements happen
    index_map = {orig_i: orig_i for orig_i in range(len(working))}
    remaining = extra_len_mm
    total_achieved = 0.0
    total_added = 0
    total_waves = 0
    last_layer = working[ordered_ids[0]].layer

    for orig_i in ordered_ids:
        if remaining <= tolerance_mm:
            break
        cur_i = index_map[orig_i]
        seg = working[cur_i]
        if seg.length_mm < 1.2:
            continue
        new_segs, res = synthesize_se_meander_on_segment(
            seg,
            cur_i,
            remaining,
            obstacles,
            config,
            max_amplitude_mm=max_amplitude_mm,
            tolerance_mm=tolerance_mm,
        )
        if res.achieved_extra_mm > 1e-3:
            delta_count = len(new_segs) - 1
            working[cur_i : cur_i + 1] = new_segs
            # Update index map for subsequent original segments
            for k, mapped in list(index_map.items()):
                if mapped > cur_i:
                    index_map[k] = mapped + delta_count
            obstacles.update_net_segments(net_id, working)
            total_achieved += res.achieved_extra_mm
            remaining = max(0.0, extra_len_mm - total_achieved)
            total_added += res.segments_added
            total_waves += res.waves_inserted
            last_layer = seg.layer

    return working, MeanderResult(
        success=remaining <= tolerance_mm,
        requested_extra_mm=extra_len_mm,
        achieved_extra_mm=round(total_achieved, 5),
        remaining_extra_mm=round(remaining, 5),
        segments_added=total_added,
        waves_inserted=total_waves,
        layer=last_layer,
        note="" if remaining <= tolerance_mm else "Meander-starved: insufficient free space",
    )


@dataclass(frozen=True)
class CoupledSegmentPair:
    """A pair of parallel coupled differential segments on the same layer."""

    pos_seg_idx: int
    neg_seg_idx: int
    layer: str
    center_start: Point2D
    center_end: Point2D
    # Sign (+1 or -1) mapping left normal of centerline to pos_seg vs neg_seg
    pos_side: float
    c2c_mm: float
    overlap_length_mm: float
    pos_reversed: bool
    neg_reversed: bool


def find_coupled_segment_pairs(
    pos_segments: Sequence[TraceSegment],
    neg_segments: Sequence[TraceSegment],
    config: RouterConfig,
    *,
    pos_allowed_indices: Optional[Set[int]] = None,
    neg_allowed_indices: Optional[Set[int]] = None,
    min_overlap_mm: float = 1.5,
) -> List[CoupledSegmentPair]:
    """Identify parallel coupled segments belonging to a differential pair."""
    pairs: List[CoupledSegmentPair] = []
    used_neg: Set[int] = set()

    for pi, pseg in enumerate(pos_segments):
        if pos_allowed_indices is not None and pi not in pos_allowed_indices:
            continue
        if pseg.length_mm < min_overlap_mm:
            continue
        ptan, pnorm, plen = _build_local_frame(pseg.start, pseg.end)
        target_c2c = config.diff_width(pseg.layer) + config.diff_gap(pseg.layer)

        best_match: Optional[CoupledSegmentPair] = None
        for ni, nseg in enumerate(neg_segments):
            if ni in used_neg:
                continue
            if neg_allowed_indices is not None and ni not in neg_allowed_indices:
                continue
            if nseg.layer != pseg.layer or nseg.length_mm < min_overlap_mm:
                continue
            ntan, _, _ = _build_local_frame(nseg.start, nseg.end)
            dot = ptan[0] * ntan[0] + ptan[1] * ntan[1]
            if abs(dot) < 0.9995:  # Must be parallel within ~1.8 deg
                continue

            neg_rev = dot < 0.0
            n_start = nseg.end if neg_rev else nseg.start
            n_end = nseg.start if neg_rev else nseg.end

            # Project n_start and n_end onto pseg local frame
            ds0 = (n_start.x - pseg.start.x) * ptan[0] + (n_start.y - pseg.start.y) * ptan[1]
            dn0 = (n_start.x - pseg.start.x) * pnorm[0] + (n_start.y - pseg.start.y) * pnorm[1]
            ds1 = (n_end.x - pseg.start.x) * ptan[0] + (n_end.y - pseg.start.y) * ptan[1]
            dn1 = (n_end.x - pseg.start.x) * pnorm[0] + (n_end.y - pseg.start.y) * pnorm[1]

            if abs(dn0 - dn1) > 0.03:
                continue
            c2c = abs(0.5 * (dn0 + dn1))
            if abs(c2c - target_c2c) > 0.04:
                continue

            ov_s0 = max(0.0, min(ds0, ds1))
            ov_s1 = min(plen, max(ds0, ds1))
            ov_len = ov_s1 - ov_s0
            if ov_len < min_overlap_mm:
                continue

            # Centerline is halfway between pseg (n=0) and nseg (n=dn)
            dn_mid = 0.5 * (dn0 + dn1)
            c_start = _to_world(pseg.start, ptan, pnorm, ov_s0, 0.5 * dn_mid)
            c_end = _to_world(pseg.start, ptan, pnorm, ov_s1, 0.5 * dn_mid)
            # If nseg is at +dn_mid along pnorm, then pos is on the -1 side of centerline normal
            pos_side = -1.0 if dn_mid > 0 else 1.0

            cand = CoupledSegmentPair(
                pos_seg_idx=pi,
                neg_seg_idx=ni,
                layer=pseg.layer,
                center_start=c_start,
                center_end=c_end,
                pos_side=pos_side,
                c2c_mm=c2c,
                overlap_length_mm=ov_len,
                pos_reversed=False,
                neg_reversed=neg_rev,
            )
            if best_match is None or cand.overlap_length_mm > best_match.overlap_length_mm:
                best_match = cand

        if best_match is not None:
            used_neg.add(best_match.neg_seg_idx)
            pairs.append(best_match)

    pairs.sort(key=lambda cp: cp.overlap_length_mm, reverse=True)
    return pairs


def _splice_offset_into_segment(
    orig: TraceSegment,
    offset_pts: Sequence[Point2D],
    *,
    is_reversed: bool,
) -> List[TraceSegment]:
    """Splice ``offset_pts`` (in centerline direction) cleanly into ``orig``."""
    ordered = list(reversed(offset_pts)) if is_reversed else list(offset_pts)
    full: List[Point2D] = [orig.start] + ordered + [orig.end]
    segs = _polyline_to_segments(
        full,
        net_id=orig.net_id,
        layer=orig.layer,
        width_mm=orig.width_mm,
        is_meander=True,
    )
    if len(segs) >= 3:
        segs[0] = TraceSegment(
            net_id=orig.net_id,
            layer=orig.layer,
            start=segs[0].start,
            end=segs[0].end,
            width_mm=orig.width_mm,
            is_meander=False,
        )
        segs[-1] = TraceSegment(
            net_id=orig.net_id,
            layer=orig.layer,
            start=segs[-1].start,
            end=segs[-1].end,
            width_mm=orig.width_mm,
            is_meander=False,
        )
    return segs


def synthesize_diff_pair_meander(
    pos_segments: List[TraceSegment],
    neg_segments: List[TraceSegment],
    extra_len_mm: float,
    obstacles: ObstacleIndex,
    config: RouterConfig,
    *,
    pos_allowed_indices: Optional[Set[int]] = None,
    neg_allowed_indices: Optional[Set[int]] = None,
    max_amplitude_mm: float = 5.0,
    tolerance_mm: float = 0.02,
) -> Tuple[List[TraceSegment], List[TraceSegment], MeanderResult]:
    """Insert collision-free coupled differential meanders preserving S_diff and 0 skew.

    Meanders the virtual centerline with exact 45-degree miters and offsets both
    legs by +/- (W_diff + S_diff) / 2. Both legs receive identical added length
    and preserve continuous edge-coupled spacing throughout the serpentine.
    """
    if extra_len_mm <= tolerance_mm:
        return list(pos_segments), list(neg_segments), MeanderResult(
            success=True,
            requested_extra_mm=extra_len_mm,
            achieved_extra_mm=0.0,
            remaining_extra_mm=0.0,
            segments_added=0,
            waves_inserted=0,
        )

    work_p = list(pos_segments)
    work_n = list(neg_segments)
    if not work_p or not work_n:
        return work_p, work_n, MeanderResult(
            success=False,
            requested_extra_mm=extra_len_mm,
            achieved_extra_mm=0.0,
            remaining_extra_mm=extra_len_mm,
            segments_added=0,
            waves_inserted=0,
            note="Empty differential pair segments",
        )

    pos_net_id = work_p[0].net_id
    neg_net_id = work_n[0].net_id

    pairs = find_coupled_segment_pairs(
        work_p,
        work_n,
        config,
        pos_allowed_indices=pos_allowed_indices,
        neg_allowed_indices=neg_allowed_indices,
    )
    if not pairs:
        return work_p, work_n, MeanderResult(
            success=False,
            requested_extra_mm=extra_len_mm,
            achieved_extra_mm=0.0,
            remaining_extra_mm=extra_len_mm,
            segments_added=0,
            waves_inserted=0,
            note="No coupled differential segments available for meandering",
        )

    p_map = {i: i for i in range(len(work_p))}
    n_map = {i: i for i in range(len(work_n))}

    remaining = extra_len_mm
    total_achieved = 0.0
    total_added = 0
    total_waves = 0
    last_layer = pairs[0].layer

    for cp in pairs:
        if remaining <= tolerance_mm:
            break
        cur_pi = p_map[cp.pos_seg_idx]
        cur_ni = n_map[cp.neg_seg_idx]
        pseg = work_p[cur_pi]
        nseg = work_n[cur_ni]

        w_diff = pseg.width_mm
        s_diff = config.diff_gap(cp.layer)
        half_c2c = 0.5 * cp.c2c_mm
        w_super = 2.0 * w_diff + s_diff
        self_e2e = _self_spacing_e2e(config, w_diff, is_diff=True)

        # Ensure inner-leg miter stays strictly non-degenerate:
        # L_c_inner = c*sqrt(2) - 2*half_c2c*tan(22.5) > 0.08
        # f_inner = f - 2*half_c2c*tan(22.5) > 0.06
        min_inner_miter = 2.0 * half_c2c * _TAN_22_5
        chamfer = round(max(0.28, (min_inner_miter + 0.14) / _SQRT2), 4)
        leg_pitch = w_super + self_e2e
        flat = max(min_inner_miter + 0.08, leg_pitch - 2.0 * chamfer)
        leg_pitch = 2.0 * chamfer + flat
        lead_margin = max(0.45, 0.75 * leg_pitch)

        center_seg = TraceSegment(
            net_id=pos_net_id,
            layer=cp.layer,
            start=cp.center_start,
            end=cp.center_end,
            width_mm=w_super,
        )
        tangent, normal, c_len = _build_local_frame(cp.center_start, cp.center_end)
        replaced_keys = {(pos_net_id, cur_pi), (neg_net_id, cur_ni)}

        windows = _find_free_windows(
            center_seg,
            obstacles,
            replaced_seg_keys=replaced_keys,
            self_e2e_mm=self_e2e,
            width_mm=w_super,
            lead_margin_mm=lead_margin,
            max_probe_mm=max_amplitude_mm,
            partner_net_id=neg_net_id,
            clearance_width_override_mm=w_diff,
        )
        if not windows:
            continue

        best_cand: Optional[Tuple[List[TraceSegment], List[TraceSegment], float, int]] = None

        def _try_diff_wave(
            s0: float,
            s1: float,
            n_lobes: int,
            amp: float,
            side: float,
            bilateral: bool,
        ) -> Optional[Tuple[List[TraceSegment], List[TraceSegment], float]]:
            c_pts, s_end = build_chamfered_wave_points(
                cp.center_start,
                tangent,
                normal,
                s_start=s0,
                num_lobes=n_lobes,
                amplitude_mm=amp,
                chamfer_mm=chamfer,
                flat_mm=flat,
                side=side,
                bilateral=bilateral,
                amplitude_neg_mm=amp if bilateral else None,
            )
            if s_end > s1 + 1e-4 or s_end > c_len - lead_margin + 1e-4:
                return None

            # Prepend/append straight baseline points along the centerline so the
            # first and last bends get exact 45-degree miters landing cleanly on pseg/nseg!
            lead_pre = _to_world(cp.center_start, tangent, normal, max(0.0, s0 - 0.25), 0.0)
            lead_post = _to_world(cp.center_start, tangent, normal, min(c_len, s_end + 0.25), 0.0)
            c_pts_ext = [lead_pre] + c_pts + [lead_post]

            p_off = offset_polyline_mitered(c_pts_ext, cp.pos_side * half_c2c)[1:-1]
            n_off = offset_polyline_mitered(c_pts_ext, -cp.pos_side * half_c2c)[1:-1]

            cand_p = _splice_offset_into_segment(pseg, p_off, is_reversed=cp.pos_reversed)
            cand_n = _splice_offset_into_segment(nseg, n_off, is_reversed=cp.neg_reversed)

            # Validate BOTH legs against ObstacleIndex (including 4W/5W clearances,
            # pads, vias, L3 plane splits, and self-spacing!)
            ok_p = obstacles.check_candidate_segments(
                pos_net_id,
                cp.layer,
                cand_p,
                replaced_seg_keys=replaced_keys,
                attachment_points=[pseg.start, pseg.end],
                self_e2e_mm=self_e2e,
                partner_net_id=neg_net_id,
                skip_untouched_external=True,
            )
            if not ok_p:
                return None
            ok_n = obstacles.check_candidate_segments(
                neg_net_id,
                cp.layer,
                cand_n,
                replaced_seg_keys=replaced_keys,
                attachment_points=[nseg.start, nseg.end],
                self_e2e_mm=self_e2e,
                partner_net_id=pos_net_id,
                skip_untouched_external=True,
            )
            if not ok_n:
                return None

            # Also verify P-to-N distance stays >= s_diff - 0.012 across the meander (no pinch)
            p_polys = [s.to_copper_polygon() for s in cand_p]
            n_polys = [s.to_copper_polygon() for s in cand_n]
            for ip, pp in enumerate(p_polys):
                for jn, npoly in enumerate(n_polys):
                    if float(pp.distance(npoly)) + 1e-3 < s_diff - 0.012:
                        return None

            gain_p = sum(s.length_mm for s in cand_p) - pseg.length_mm
            gain_n = sum(s.length_mm for s in cand_n) - nseg.length_mm
            if abs(gain_p - gain_n) > 0.05:
                return None
            return cand_p, cand_n, 0.5 * (gain_p + gain_n)

        for s0, s1, ml, mr in windows:
            span = s1 - s0
            modes: List[Tuple[bool, float, float]] = []
            # ml/mr already buffered by w_super/2, so they represent safe centerline amplitudes
            eff_l = max(0.0, ml)
            eff_r = max(0.0, mr)
            if eff_l >= 2.0 * chamfer + 0.05 and eff_r >= 2.0 * chamfer + 0.05:
                modes.append((True, 1.0, min(eff_l, eff_r, max_amplitude_mm)))
            if eff_l >= 2.0 * chamfer + 0.05 or eff_l >= 0.35:
                modes.append((False, 1.0, min(eff_l, max_amplitude_mm)))
            if eff_r >= 2.0 * chamfer + 0.05 or eff_r >= 0.35:
                modes.append((False, -1.0, min(eff_r, max_amplitude_mm)))

            for bilateral, side, amax in modes:
                if bilateral:
                    max_lobes = int((span - 2.0 * chamfer) / leg_pitch)
                    min_lobes = 2
                else:
                    max_lobes = int((span + flat) / (2.0 * leg_pitch))
                    min_lobes = 1
                if max_lobes < min_lobes:
                    continue

                lo_amp = (2.0 * chamfer + 0.04) if bilateral else max(0.25, 0.5 * chamfer)
                if amax < lo_amp:
                    continue

                est_gain = max(0.4, 2.0 * min(amax, 2.0) - 2.0 * _TWO_MINUS_SQRT2 * chamfer)
                ideal_n = max(min_lobes, min(max_lobes, int(math.ceil(remaining / est_gain))))
                cand_ns: List[int] = []
                for n in (ideal_n, max_lobes, min_lobes):
                    if min_lobes <= n <= max_lobes and n not in cand_ns:
                        cand_ns.append(n)

                for n_lobes in cand_ns:
                    if bilateral:
                        req_span = n_lobes * leg_pitch + 2.0 * chamfer
                    else:
                        req_span = n_lobes * (4.0 * chamfer + flat) + max(0, n_lobes - 1) * flat
                    s_centered = s0 + max(0.0, 0.5 * (span - req_span))

                    hi_res = _try_diff_wave(s_centered, s1, n_lobes, amax, side, bilateral)
                    hi_amp = amax
                    if hi_res is None:
                        vlo, vhi = lo_amp, amax
                        vbest = None
                        for _ in range(10):
                            mid = 0.5 * (vlo + vhi)
                            r = _try_diff_wave(s_centered, s1, n_lobes, mid, side, bilateral)
                            if r is not None:
                                vbest = r
                                vlo = mid
                                if r[2] >= remaining:
                                    break
                            else:
                                vhi = mid
                        if vbest is None:
                            continue
                        hi_res = vbest
                        hi_amp = vlo

                    if hi_res[2] <= remaining + tolerance_mm:
                        if best_cand is None or hi_res[2] > best_cand[2]:
                            best_cand = (hi_res[0], hi_res[1], hi_res[2], n_lobes)
                    else:
                        lo, hi = lo_amp, hi_amp
                        local_best = hi_res
                        for _ in range(16):
                            mid = 0.5 * (lo + hi)
                            r = _try_diff_wave(s_centered, s1, n_lobes, mid, side, bilateral)
                            if r is None:
                                hi = mid
                                continue
                            if abs(r[2] - remaining) < abs(local_best[2] - remaining):
                                local_best = r
                            if abs(r[2] - remaining) <= tolerance_mm * 0.5:
                                local_best = r
                                break
                            if r[2] < remaining:
                                lo = mid
                            else:
                                hi = mid
                        if (
                            best_cand is None
                            or abs(local_best[2] - remaining) < abs(best_cand[2] - remaining)
                        ):
                            best_cand = (local_best[0], local_best[1], local_best[2], n_lobes)

                    if best_cand is not None and abs(best_cand[2] - remaining) <= tolerance_mm:
                        break
                if best_cand is not None and abs(best_cand[2] - remaining) <= tolerance_mm:
                    break
            if best_cand is not None and abs(best_cand[2] - remaining) <= tolerance_mm:
                break

        if best_cand is not None and best_cand[2] > 1e-3:
            new_p, new_n, gain, n_lobes = best_cand
            dp_cnt = len(new_p) - 1
            dn_cnt = len(new_n) - 1
            work_p[cur_pi : cur_pi + 1] = new_p
            work_n[cur_ni : cur_ni + 1] = new_n
            for k, mapped in list(p_map.items()):
                if mapped > cur_pi:
                    p_map[k] = mapped + dp_cnt
            for k, mapped in list(n_map.items()):
                if mapped > cur_ni:
                    n_map[k] = mapped + dn_cnt
            obstacles.update_net_segments(pos_net_id, work_p)
            obstacles.update_net_segments(neg_net_id, work_n)
            total_achieved += gain
            remaining = max(0.0, extra_len_mm - total_achieved)
            total_added += dp_cnt + dn_cnt
            total_waves += n_lobes
            last_layer = cp.layer

    return work_p, work_n, MeanderResult(
        success=remaining <= tolerance_mm,
        requested_extra_mm=extra_len_mm,
        achieved_extra_mm=round(total_achieved, 5),
        remaining_extra_mm=round(remaining, 5),
        segments_added=total_added,
        waves_inserted=total_waves,
        layer=last_layer,
        note="" if remaining <= tolerance_mm else "Diff pair meander-starved",
    )
