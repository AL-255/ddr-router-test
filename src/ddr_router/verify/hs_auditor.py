"""Independent high-speed DDR PCB auditor (3W/kW, vias, return-path, stubs, skew)."""

from __future__ import annotations

import csv
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import networkx as nx
from shapely.geometry import Point
from shapely.ops import nearest_points, unary_union

from ..config.schema import RouterConfig
from ..io.kicad_reader import read_kicad_pcb
from ..model.board import BoardModel, Pad
from ..model.geometry import Point2D, SpatialIndex, TraceArc, TraceSegment, Via
from ..model.netlist import SignalClass

_ALL_COPPER_ORDER: Tuple[str, ...] = (
    "F.Cu",
    "In1.Cu",
    "In2.Cu",
    "In3.Cu",
    "In4.Cu",
    "In5.Cu",
    "In6.Cu",
    "B.Cu",
)
_COPPER_ORDER_INDEX: Dict[str, int] = {lyr: idx for idx, lyr in enumerate(_ALL_COPPER_ORDER)}


def _is_planeless_2layer_board(board: BoardModel, config: RouterConfig) -> bool:
    """Return True when evaluating a plane-less 2-layer board with no inner copper planes."""
    if config.stackup.preset == "JLC02161H-2L" or not config.stackup.plane_layers:
        if len(board.zones) == 0:
            return True
    has_inner_cu = any(
        name.startswith("In") and name.endswith(".Cu") for name in board.layers
    )
    return bool(len(board.zones) == 0 and len(board.layers) > 0 and not has_inner_cu)


def _adjacent_ref_plane_map(config: RouterConfig) -> Dict[str, str]:
    """Map each configured signal layer to its nearest reference plane layer in stackup order."""
    planes = config.stackup.plane_layers
    if not planes:
        return {}
    active_set = set(config.stackup.signal_layers) | set(planes.keys())
    ordered = [lyr for lyr in _ALL_COPPER_ORDER if lyr in active_set]
    idx_map = {lyr: idx for idx, lyr in enumerate(ordered)}
    plane_list = [lyr for lyr in ordered if lyr in planes]
    if not plane_list:
        return {}
    ref_map: Dict[str, str] = {}
    for sig in config.stackup.signal_layers:
        s_idx = idx_map.get(sig, 0)
        best_plane = min(
            plane_list,
            key=lambda pl: (
                abs(idx_map[pl] - s_idx),
                0 if planes[pl].role == "ground_ref" else 1,
            ),
        )
        ref_map[sig] = best_plane
    return ref_map


def _via_spanned_signal_layers(via: Via, sig_layers: Sequence[str]) -> List[str]:
    """Return all signal layers spanned between ``via.layers[0]`` and ``via.layers[-1]``."""
    if not via.layers:
        return list(sig_layers)
    if len(via.layers) >= 2:
        i0 = _COPPER_ORDER_INDEX.get(via.layers[0], 0)
        i1 = _COPPER_ORDER_INDEX.get(via.layers[-1], len(_ALL_COPPER_ORDER) - 1)
        lo, hi = min(i0, i1), max(i0, i1)
        spanned = [
            lyr
            for lyr in sig_layers
            if lo <= _COPPER_ORDER_INDEX.get(lyr, -1) <= hi
        ]
        if spanned:
            return spanned
    return [lyr for lyr in via.layers if lyr in sig_layers] or list(sig_layers)


@dataclass(frozen=True)
class SpacingViolation:
    """3W / 4W / 5W or neckdown spacing violation between two copper features."""

    layer: str
    net_a: str
    net_b: str
    actual_mm: float
    required_mm: float
    pos_mm: Tuple[float, float]
    in_neckdown: bool = False


@dataclass(frozen=True)
class ViaViolation:
    """Via count limit, diff-pair symmetry, or intra-byte parity violation."""

    net_name: str
    kind: str  # "max_vias" | "diff_asymmetry" | "byte_via_mismatch"
    actual: int
    limit: int
    detail: str


@dataclass(frozen=True)
class ReturnPathViolation:
    """Missing L1<->L4 return-path stitching/decap or L3 plane-split crossing."""

    kind: str  # "missing_stitching_or_decap" | "plane_split_crossing"
    net_name: str
    layer: str
    pos_mm: Tuple[float, float]
    detail: str


@dataclass(frozen=True)
class StubViolation:
    """Fly-by stub, VTT tail distance, or T-topology/Star branch mismatch violation."""

    kind: str  # "stub_length" | "vtt_distance" | "branch_mismatch"
    net_name: str
    actual_mm: float
    limit_mm: float
    detail: str


@dataclass(frozen=True)
class SkewCheckResult:
    """Result of a single DDR3L flight-time / skew constraint check (SK-1..SK-6)."""

    rule_id: str
    description: str
    passed: bool
    measured_ps: float
    limit_ps: float
    measured_mm: float
    detail: str


@dataclass
class NetTimingMetrics:
    """Extracted copper length, via count, and flight time for one DDR net."""

    net_id: int
    net_name: str
    signal_class: str
    group_id: str
    total_length_mm: float
    layer_lengths_mm: Dict[str, float] = field(default_factory=dict)
    via_count: int = 0
    # Sink ref -> (path_length_mm, path_vias, total_delay_ps)
    sink_paths: Dict[str, Tuple[float, int, float]] = field(default_factory=dict)


@dataclass
class HighSpeedAuditReport:
    """Complete independent high-speed DDR audit report."""

    board_path: str
    stackup_preset: str
    topology_mode: str
    ddr_net_count: int
    spacing_pairs_checked: int
    spacing_compliance_pct: float
    min_ddr_clearance_outside_bga_mm: Optional[float]
    max_vias_observed: int
    mean_vias_observed: float
    spacing_violations: List[SpacingViolation] = field(default_factory=list)
    neckdown_violations: List[str] = field(default_factory=list)
    via_violations: List[ViaViolation] = field(default_factory=list)
    return_path_violations: List[ReturnPathViolation] = field(default_factory=list)
    stub_violations: List[StubViolation] = field(default_factory=list)
    skew_checks: List[SkewCheckResult] = field(default_factory=list)
    net_metrics: Dict[str, NetTimingMetrics] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return (
            not self.spacing_violations
            and not self.neckdown_violations
            and not any(v.kind in {"max_vias", "diff_asymmetry"} for v in self.via_violations)
            and not self.return_path_violations
            and not self.stub_violations
            and all(sc.passed for sc in self.skew_checks)
        )

    def to_dict(self) -> Dict[str, object]:
        data = asdict(self)
        data["passed"] = self.passed
        return data

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)


def load_package_delays_csv(csv_path: Union[str, Path]) -> Dict[str, float]:
    """Load optional per-net or per-pin package flight delays (ps) from CSV.

    Accepts columns ``net``/``signal``/``pin`` and ``delay_ps`` (or min/max ps).
    """
    delays: Dict[str, float] = {}
    with Path(csv_path).open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            key = (
                row.get("net")
                or row.get("signal")
                or row.get("pin")
                or row.get("Pin Name")
                or ""
            ).strip()
            if not key:
                continue
            if row.get("delay_ps"):
                delays[key] = float(row["delay_ps"])
            elif row.get("min_delay_ps") and row.get("max_delay_ps"):
                delays[key] = 0.5 * (float(row["min_delay_ps"]) + float(row["max_delay_ps"]))
    return delays


def _point_in_any_bga_collar(pt: Point, board: BoardModel) -> bool:
    return any(bga.neckdown_collar.covers(pt) for bga in board.bgas.values())


def _point_in_tight_bga_collar(pt: Point, board: BoardModel) -> bool:
    return any(bga.neckdown_collar.covers(pt) for bga in board.bgas.values() if bga.is_tight_pad)


def _check_spacing_and_neckdown(
    board: BoardModel,
    config: RouterConfig,
) -> Tuple[int, float, Optional[float], List[SpacingViolation], List[str]]:
    """Audit 3W/4W/5W spacing and BGA neckdown width/length limits."""
    ddr_ids = board.ddr_groups.all_ddr_net_ids
    sindex = SpatialIndex()

    for seg in board.segments:
        if seg.layer in config.stackup.signal_layers:
            sindex.add_segment(seg)
    for arc in board.arcs:
        if arc.layer in config.stackup.signal_layers:
            sindex.add_arc(arc)

    max_se_w = max(config.impedance.single_ended.width_mm.values())
    max_kw = max(
        config.spacing_rules.intra_group_kw,
        config.spacing_rules.inter_group_kw,
        config.spacing_rules.dqs_to_other_kw,
        config.spacing_rules.ck_to_other_kw,
    )
    search_r = max((max_kw - 1.0) * max_se_w, config.spacing_rules.non_ddr_to_ddr_mm) + 0.15

    violations: List[SpacingViolation] = []
    neckdown_issues: List[str] = []
    seen_pairs: set[Tuple[int, int]] = set()
    checked_outside = 0
    passed_outside = 0
    min_outside_clearance: Optional[float] = None

    # Audit segment neckdown width & cumulative neckdown length per net
    neckdown_len_by_net: Dict[int, float] = {}
    for seg in board.segments:
        if seg.net_id not in ddr_ids or seg.layer not in config.stackup.signal_layers:
            continue
        spec = board.ddr_groups.get(seg.net_id)
        nom_w = (
            config.diff_width(seg.layer)
            if spec.signal_class.is_differential
            else config.se_width(seg.layer)
        )
        in_collar = board.segment_in_bga_neckdown_collar(seg)
        if seg.width_mm + 0.005 < nom_w:
            if not in_collar:
                neckdown_issues.append(
                    f"{spec.name} on {seg.layer} uses neckdown width {seg.width_mm:.3f}mm "
                    f"(< {nom_w:.3f}mm) outside BGA collar near ({seg.midpoint.x:.2f}, {seg.midpoint.y:.2f})"
                )
            else:
                neckdown_len_by_net[seg.net_id] = (
                    neckdown_len_by_net.get(seg.net_id, 0.0) + seg.length_mm
                )

    max_neck_per_bga = config.impedance.neckdown.max_length_mm * max(1, len(board.bgas))
    for nid, nlen in neckdown_len_by_net.items():
        if nlen > max_neck_per_bga + 1e-6:
            spec = board.ddr_groups.get(nid)
            neckdown_issues.append(
                f"{spec.name} total neckdown length {nlen:.2f}mm exceeds budget {max_neck_per_bga:.2f}mm"
            )

    # Audit pairwise clearances
    for layer in config.stackup.signal_layers:
        items = sindex._items_by_layer.get(layer, [])
        for it_a in items:
            if it_a.net_id not in ddr_ids:
                continue
            spec_a = board.ddr_groups.get(it_a.net_id)
            hits = sindex.query_nearby(
                layer, it_a.geometry, search_r, exclude_net_id=it_a.net_id
            )
            for it_b, dist in hits:
                pair_key = (min(it_a.item_id, it_b.item_id), max(it_a.item_id, it_b.item_id))
                if pair_key in seen_pairs:
                    continue
                seen_pairs.add(pair_key)

                spec_b = board.ddr_groups.get(it_b.net_id)
                is_partner = spec_a.diff_partner_net_id == spec_b.net_id

                p_a, p_b = nearest_points(it_a.geometry, it_b.geometry)
                mid_pt = Point(0.5 * (p_a.x + p_b.x), 0.5 * (p_a.y + p_b.y))
                in_neck = _point_in_any_bga_collar(p_a, board) or _point_in_any_bga_collar(p_b, board)

                req = config.required_e2e_clearance_mm(
                    spec_a.signal_class.value,
                    spec_a.group_id,
                    it_a.width_mm,
                    spec_b.signal_class.value,
                    spec_b.group_id,
                    it_b.width_mm,
                    is_diff_partner=is_partner,
                    in_neckdown=in_neck,
                    layer=layer,
                )
                if in_neck and not is_partner and (
                    _point_in_tight_bga_collar(p_a, board) or _point_in_tight_bga_collar(p_b, board)
                ):
                    req = min(req, config.manufacturing.min_clearance_mm)

                # For diff partners, check tolerance around gap (min gap check here)
                eff_req = req - 0.015 if is_partner else req
                violated = dist + 1e-3 < eff_req

                if not in_neck and not is_partner and spec_b.signal_class.is_ddr_high_speed:
                    checked_outside += 1
                    if min_outside_clearance is None or dist < min_outside_clearance:
                        min_outside_clearance = dist
                    if not violated:
                        passed_outside += 1

                if violated:
                    violations.append(
                        SpacingViolation(
                            layer=layer,
                            net_a=spec_a.name,
                            net_b=spec_b.name,
                            actual_mm=round(dist, 4),
                            required_mm=round(req, 4),
                            pos_mm=(round(mid_pt.x, 3), round(mid_pt.y, 3)),
                            in_neckdown=in_neck,
                        )
                    )

    compliance_pct = (
        100.0 if checked_outside == 0 else round(100.0 * passed_outside / checked_outside, 2)
    )
    return checked_outside, compliance_pct, min_outside_clearance, violations, neckdown_issues


def _check_vias(
    board: BoardModel,
    config: RouterConfig,
) -> Tuple[int, float, List[ViaViolation]]:
    """Audit max vias per net, diff-pair symmetry, and intra-byte via parity."""
    ddr_ids = sorted(board.ddr_groups.all_ddr_net_ids)
    via_counts: Dict[int, int] = {nid: 0 for nid in ddr_ids}
    for v in board.vias:
        if v.net_id in via_counts:
            via_counts[v.net_id] += 1

    violations: List[ViaViolation] = []
    for nid, cnt in via_counts.items():
        spec = board.ddr_groups.get(nid)
        limit = config.max_vias_for_class(spec.signal_class.value)
        if cnt > limit:
            violations.append(
                ViaViolation(
                    net_name=spec.name,
                    kind="max_vias",
                    actual=cnt,
                    limit=limit,
                    detail=f"{spec.name} ({spec.signal_class.value}) has {cnt} vias > limit {limit}",
                )
            )

    if config.via_rules.diff_pair_symmetric_vias:
        all_pairs = list(board.ddr_groups.clock_pairs) + [
            bl.dqs_pair for bl in board.ddr_groups.byte_lanes.values() if bl.dqs_pair is not None
        ]
        for dp in all_pairs:
            cp = via_counts.get(dp.pos_net_id, 0)
            cn = via_counts.get(dp.neg_net_id, 0)
            if cp != cn:
                violations.append(
                    ViaViolation(
                        net_name=dp.name,
                        kind="diff_asymmetry",
                        actual=abs(cp - cn),
                        limit=0,
                        detail=f"Diff pair {dp.name} via mismatch: {dp.pos_name}={cp}, {dp.neg_name}={cn}",
                    )
                )

    if config.via_rules.match_via_count_within_byte_lane:
        for lane_id, bl in sorted(board.ddr_groups.byte_lanes.items()):
            counts = {via_counts.get(nid, 0) for nid in bl.all_net_ids if nid in via_counts}
            if len(counts) > 1:
                violations.append(
                    ViaViolation(
                        net_name=f"BYTE{lane_id}",
                        kind="byte_via_mismatch",
                        actual=max(counts) - min(counts),
                        limit=0,
                        detail=f"BYTE{lane_id} mixes via counts {sorted(counts)} across lane nets",
                    )
                )

    max_v = max(via_counts.values()) if via_counts else 0
    mean_v = round(sum(via_counts.values()) / len(via_counts), 3) if via_counts else 0.0
    return max_v, mean_v, violations


def _check_return_path_and_splits(
    board: BoardModel,
    config: RouterConfig,
) -> List[ReturnPathViolation]:
    """Audit return-path stitching vias / decoupling caps and reference plane-split crossings."""
    if _is_planeless_2layer_board(board, config):
        return []
    violations: List[ReturnPathViolation] = []
    ddr_ids = board.ddr_groups.all_ddr_net_ids

    if config.via_rules.return_path.enforce_stitching_or_decap:
        gnd_via_pts = [
            v.pos for v in board.vias if v.net_id in board.ddr_groups.gnd_net_ids
        ]
        # Also include GND through-hole pads
        for fp in board.footprints.values():
            for pad in fp.pads:
                if pad.net_id in board.ddr_groups.gnd_net_ids and pad.pad_type == "thru_hole":
                    gnd_via_pts.append(pad.pos)

        decap_pts = [pos for _, pos, _ in board.decoupling_cap_positions()]
        max_gnd_d = config.via_rules.return_path.max_gnd_via_distance_mm
        max_cap_d = config.via_rules.return_path.max_decap_distance_mm

        for v in board.vias:
            if v.net_id not in ddr_ids:
                continue
            nearest_gnd = (
                min((v.pos.distance_to(p) for p in gnd_via_pts), default=math.inf)
            )
            nearest_cap = (
                min((v.pos.distance_to(p) for p in decap_pts), default=math.inf)
            )
            if nearest_gnd > max_gnd_d + 1e-6 and nearest_cap > max_cap_d + 1e-6:
                spec = board.ddr_groups.get(v.net_id)
                violations.append(
                    ReturnPathViolation(
                        kind="missing_stitching_or_decap",
                        net_name=spec.name,
                        layer=f"{v.layers[0]}<->{v.layers[1]}",
                        pos_mm=(round(v.pos.x, 3), round(v.pos.y, 3)),
                        detail=(
                            f"Signal via at ({v.pos.x:.2f},{v.pos.y:.2f}) has nearest GND via "
                            f"{nearest_gnd:.2f}mm (>{max_gnd_d}mm) and nearest decap "
                            f"{nearest_cap:.2f}mm (>{max_cap_d}mm)"
                        ),
                    )
                )

    if config.via_rules.return_path.forbid_plane_split_crossing:
        # Map each signal layer (F.Cu, In2.Cu, In3.Cu, In5.Cu, B.Cu) to its adjacent reference plane
        ref_map = _adjacent_ref_plane_map(config)
        for sig_layer, plane_layer in ref_map.items():
            zones = board.get_zones_on_layer(plane_layer)
            if not zones:
                continue
            # Group zone outlines by net_name to represent continuous reference domains
            domain_by_net: Dict[str, object] = {}
            for z in zones:
                key = z.net_name or f"NET_{z.net_id}"
                domain_by_net[key] = (
                    unary_union([domain_by_net[key], z.outline])
                    if key in domain_by_net
                    else z.outline
                )
            for seg in board.segments:
                if seg.net_id not in ddr_ids or seg.layer != sig_layer:
                    continue
                if board.segment_in_bga_neckdown_collar(seg):
                    continue
                line = seg.to_centerline()
                if line.length < 1e-6:
                    continue
                # Must be covered (within small 0.05mm buffer) by at least one single plane net domain
                covered_by_single = any(
                    dom.buffer(0.05).covers(line) for dom in domain_by_net.values()
                )
                if not covered_by_single:
                    spec = board.ddr_groups.get(seg.net_id)
                    violations.append(
                        ReturnPathViolation(
                            kind="plane_split_crossing",
                            net_name=spec.name,
                            layer=sig_layer,
                            pos_mm=(round(seg.midpoint.x, 3), round(seg.midpoint.y, 3)),
                            detail=(
                                f"{spec.name} on {sig_layer} crosses a {plane_layer} reference "
                                f"plane split/void near ({seg.midpoint.x:.2f}, {seg.midpoint.y:.2f})"
                            ),
                        )
                    )

    return violations


def _snap_key(pt: Point2D, tol_mm: float = 0.05) -> Tuple[int, int]:
    return (int(round(pt.x / tol_mm)), int(round(pt.y / tol_mm)))


def _point_to_segment_projection(
    pt: Point2D, a: Point2D, b: Point2D
) -> Tuple[float, float]:
    dx = b.x - a.x
    dy = b.y - a.y
    len_sq = dx * dx + dy * dy
    if len_sq < 1e-12:
        return 0.0, pt.distance_to(a)
    t = ((pt.x - a.x) * dx + (pt.y - a.y) * dy) / len_sq
    proj = Point2D(a.x + t * dx, a.y + t * dy)
    return t, pt.distance_to(proj)


def _build_net_graph(
    board: BoardModel,
    net_id: int,
    config: RouterConfig,
    is_diff: bool,
    snap_tol_mm: float = 0.025,
) -> Tuple[nx.Graph, Dict[str, List[Tuple[str, int, int]]], Dict[str, float], int]:
    """Build a per-net copper connectivity graph across all 2/4/6/8-layer signal layers + vias.

    Nodes are ``(layer, gx, gy)``; edges store ``length_mm``, ``delay_ps``, and ``is_via``.
    Connects through-hole and blind/buried vias across all spanned signal layers (including
    ``In2.Cu``, ``In3.Cu``, and ``In5.Cu`` on 6L/8L stackups), splits segments at interior
    T-junctions, and bridges close vertices (<=0.06mm) so graph connectivity matches physical
    copper identically.
    Returns ``(graph, ref_to_nodes, layer_lengths_mm, via_count)``.
    """
    g = nx.Graph()
    layer_lengths: Dict[str, float] = {}
    sig_layer_list = [
        lyr for lyr in _ALL_COPPER_ORDER if lyr in config.stackup.signal_layers
    ] or list(config.stackup.signal_layers)
    sig_layers = set(sig_layer_list)

    def _add_edge(u: Tuple[str, int, int], v: Tuple[str, int, int], length_mm: float, delay_ps: float, is_via: bool) -> None:
        if u == v:
            return
        if g.has_edge(u, v):
            if delay_ps < g[u][v]["delay_ps"]:
                g[u][v].update(length_mm=length_mm, delay_ps=delay_ps, is_via=is_via)
        else:
            g.add_edge(u, v, length_mm=length_mm, delay_ps=delay_ps, is_via=is_via)

    net_segs = [s for s in board.get_segments_by_net(net_id) if s.layer in sig_layers]
    net_vias = board.get_vias_by_net(net_id)
    net_pads = board.get_pads_by_net(net_id)

    for seg in net_segs:
        length = seg.length_mm
        layer_lengths[seg.layer] = layer_lengths.get(seg.layer, 0.0) + length
        tpd = config.delay_ps_per_mm(seg.layer, is_diff=is_diff)
        k0 = _snap_key(seg.start, snap_tol_mm)
        k1 = _snap_key(seg.end, snap_tol_mm)
        _add_edge((seg.layer, k0[0], k0[1]), (seg.layer, k1[0], k1[1]), length, length * tpd, False)

    for arc in board.get_arcs_by_net(net_id):
        if arc.layer not in sig_layers:
            continue
        length = arc.length_mm
        layer_lengths[arc.layer] = layer_lengths.get(arc.layer, 0.0) + length
        tpd = config.delay_ps_per_mm(arc.layer, is_diff=is_diff)
        k0 = _snap_key(arc.start, snap_tol_mm)
        k1 = _snap_key(arc.end, snap_tol_mm)
        _add_edge((arc.layer, k0[0], k0[1]), (arc.layer, k1[0], k1[1]), length, length * tpd, False)

    via_delay = (
        config.stackup.propagation.via_z_delay_ps
        if config.skew_budgets.include_via_z_delay
        else 0.0
    )
    for via in net_vias:
        k = _snap_key(via.pos, snap_tol_mm)
        spanned = _via_spanned_signal_layers(via, sig_layer_list)
        for i in range(len(spanned)):
            u = (spanned[i], k[0], k[1])
            g.add_node(u)
            for j in range(i + 1, len(spanned)):
                v = (spanned[j], k[0], k[1])
                _add_edge(u, v, 0.0, via_delay, True)

    ref_to_nodes: Dict[str, List[Tuple[str, int, int]]] = {}
    layer_nodes: Dict[str, List[Tuple[str, int, int]]] = {}
    for node in list(g.nodes()):
        layer_nodes.setdefault(node[0], []).append(node)

    # Bridge close vertices on the same layer (<= 0.06mm) to eliminate bucket-boundary gaps
    merge_tol = max(2.0 * snap_tol_mm, 0.06)
    for lyr, nodes in layer_nodes.items():
        n_cnt = len(nodes)
        for i in range(n_cnt):
            u = nodes[i]
            for j in range(i + 1, n_cnt):
                v = nodes[j]
                if g.has_edge(u, v):
                    continue
                dx = (v[1] - u[1]) * snap_tol_mm
                dy = (v[2] - u[2]) * snap_tol_mm
                if abs(dx) > merge_tol or abs(dy) > merge_tol:
                    continue
                if math.hypot(dx, dy) <= merge_tol:
                    _add_edge(u, v, 0.0, 0.0, False)

    # Snap vias to nearby same-layer nodes within via pad radius across all spanned signal layers
    for via in net_vias:
        k = _snap_key(via.pos, snap_tol_mm)
        via_snap_r = via.pad_mm / 2.0 + 0.03
        for lyr in _via_spanned_signal_layers(via, sig_layer_list):
            vnode = (lyr, k[0], k[1])
            for existing in layer_nodes.get(lyr, ()):
                if existing == vnode:
                    continue
                dx = (existing[1] - k[0]) * snap_tol_mm
                dy = (existing[2] - k[1]) * snap_tol_mm
                if math.hypot(dx, dy) <= via_snap_r:
                    _add_edge(vnode, existing, 0.0, 0.0, False)

    for pad in net_pads:
        pad_layers = [
            lyr
            for lyr in sig_layer_list
            if lyr in pad.layers or "*.Cu" in pad.layers
        ]
        if not pad_layers:
            pad_layers = [sig_layer_list[0]]
        k = _snap_key(pad.pos, snap_tol_mm)
        for lyr in pad_layers:
            pnode = (lyr, k[0], k[1])
            g.add_node(pnode)
            # Snap pad to any existing copper vertex within pad radius + 0.05mm
            snap_r = max(pad.size_mm) / 2.0 + 0.05
            for existing in layer_nodes.get(lyr, []):
                dx = (existing[1] - k[0]) * snap_tol_mm
                dy = (existing[2] - k[1]) * snap_tol_mm
                d = math.hypot(dx, dy)
                if 0.0 < d <= snap_r:
                    _add_edge(pnode, existing, 0.0, 0.0, False)
            ref_to_nodes.setdefault(pad.footprint_ref, []).append(pnode)

    return g, ref_to_nodes, layer_lengths, len(net_vias)


def _shortest_path_metrics(
    g: nx.Graph,
    src_nodes: Sequence[Tuple[str, int, int]],
    dst_nodes: Sequence[Tuple[str, int, int]],
) -> Optional[Tuple[float, int, float, List[Tuple[str, int, int]]]]:
    """Return (length_mm, via_count, delay_ps, path_nodes) between src and dst sets."""
    best: Optional[Tuple[float, int, float, List[Tuple[str, int, int]]]] = None
    for s in src_nodes:
        if s not in g:
            continue
        for d in dst_nodes:
            if d not in g:
                continue
            try:
                path = nx.shortest_path(g, s, d, weight="delay_ps")
            except nx.NetworkXNoPath:
                continue
            total_len = 0.0
            total_delay = 0.0
            vias = 0
            for a, b in zip(path[:-1], path[1:]):
                edata = g[a][b]
                total_len += float(edata["length_mm"])
                total_delay += float(edata["delay_ps"])
                if edata["is_via"]:
                    vias += 1
            if best is None or total_delay < best[2]:
                best = (total_len, vias, total_delay, path)
    return best


def _check_timing_and_topology(
    board: BoardModel,
    config: RouterConfig,
    package_delays_ps: Dict[str, float],
) -> Tuple[Dict[str, NetTimingMetrics], List[SkewCheckResult], List[StubViolation]]:
    """Compute per-net flight times and evaluate SK-1..SK-6 + topology stub/branch rules."""
    ddr_ids = board.ddr_groups.all_ddr_net_ids
    src_ref = config.topology.addr_cmd_ctrl_clock.source_ref
    if src_ref not in board.footprints and board.footprints:
        if "U_SRC" in board.footprints:
            src_ref = "U_SRC"
        else:
            fp_hs = {
                ref: len({p.net_id for p in fp.pads if p.net_id in ddr_ids})
                for ref, fp in board.footprints.items()
            }
            active_fps = [ref for ref, cnt in fp_hs.items() if cnt > 0]
            if active_fps:
                src_ref = max(active_fps, key=lambda r: (fp_hs[r], len(board.footprints[r].pads), r))

    dram_refs = [r for r in config.topology.addr_cmd_ctrl_clock.dram_order if r in board.footprints]
    if not dram_refs and board.footprints:
        dram_refs = sorted(
            {
                bl.dram_ref
                for bl in board.ddr_groups.byte_lanes.values()
                if bl.dram_ref in board.footprints and bl.dram_ref != src_ref
            }
        )
    if not dram_refs and board.footprints:
        dram_refs = sorted(
            [
                ref
                for ref, fp in board.footprints.items()
                if ref != src_ref
                and not fp.is_vtt_resistor
                and not fp.is_decoupling_cap
                and any(p.net_id in ddr_ids for p in fp.pads)
                and len(fp.pads) >= 4
            ]
        )
    vtt_prefix = config.topology.addr_cmd_ctrl_clock.vtt_termination.resistor_prefix.upper()
    topo_mode = config.topology.addr_cmd_ctrl_clock.mode

    net_metrics: Dict[str, NetTimingMetrics] = {}
    stub_violations: List[StubViolation] = []
    skew_checks: List[SkewCheckResult] = []

    for nid in sorted(board.ddr_groups.all_ddr_net_ids):
        spec = board.ddr_groups.get(nid)
        g, ref_to_nodes, layer_lengths, via_cnt = _build_net_graph(
            board, nid, config, is_diff=spec.signal_class.is_differential
        )
        total_len = sum(layer_lengths.values())
        pkg_ps = package_delays_ps.get(spec.name, 0.0)
        sink_paths: Dict[str, Tuple[float, int, float]] = {}
        sink_node_paths: Dict[str, List[Tuple[str, int, int]]] = {}

        src_nodes = ref_to_nodes.get(src_ref, [])
        for ref, nodes in ref_to_nodes.items():
            if ref == src_ref:
                continue
            res = _shortest_path_metrics(g, src_nodes, nodes)
            if res is not None:
                plen, pvias, pdelay, pnodes = res
                sink_paths[ref] = (round(plen, 4), pvias, round(pdelay + pkg_ps, 3))
                sink_node_paths[ref] = pnodes

        net_metrics[spec.name] = NetTimingMetrics(
            net_id=nid,
            net_name=spec.name,
            signal_class=spec.signal_class.value,
            group_id=spec.group_id,
            total_length_mm=round(total_len, 4),
            layer_lengths_mm={k: round(v, 4) for k, v in layer_lengths.items()},
            via_count=via_cnt,
            sink_paths=sink_paths,
        )

        # Topology checks for shared ACC / CK nets
        if spec.signal_class in {SignalClass.DDR_ACC, SignalClass.DDR_CK}:
            present_drams = [r for r in dram_refs if r in sink_node_paths]
            vtt_refs = [
                r
                for r in sink_node_paths
                if r.upper().startswith(vtt_prefix)
                or (r in board.footprints and board.footprints[r].is_vtt_resistor)
            ]

            if topo_mode == "fly_by" and len(present_drams) >= 2:
                # Main trunk ends at VTT resistor if present, else last DRAM.
                # When VTT is attached, check tap stubs on ALL DRAMs including the last DRAM!
                trunk_end = vtt_refs[0] if vtt_refs else present_drams[-1]
                trunk_nodes = set(sink_node_paths[trunk_end])
                max_stub = config.topology.addr_cmd_ctrl_clock.max_stub_length_mm
                drams_to_check = present_drams if vtt_refs else present_drams[:-1]
                for dref in drams_to_check:
                    dpath = sink_node_paths[dref]
                    last_shared = 0
                    for idx, nd in enumerate(dpath):
                        if nd in trunk_nodes:
                            last_shared = idx
                    stub_len = sum(
                        float(g[a][b]["length_mm"])
                        for a, b in zip(dpath[last_shared:-1], dpath[last_shared + 1 :])
                    )
                    if stub_len > max_stub + 1e-4:
                        stub_violations.append(
                            StubViolation(
                                kind="stub_length",
                                net_name=spec.name,
                                actual_mm=round(stub_len, 3),
                                limit_mm=max_stub,
                                detail=f"{spec.name} tap stub to {dref} is {stub_len:.2f}mm > {max_stub:.2f}mm",
                            )
                        )
                # Check VTT distance past last DRAM
                if vtt_refs and config.topology.addr_cmd_ctrl_clock.vtt_termination.enabled:
                    last_dram = present_drams[-1]
                    vtt_ref = vtt_refs[0]
                    tail_res = _shortest_path_metrics(
                        g, ref_to_nodes[last_dram], ref_to_nodes[vtt_ref]
                    )
                    max_vtt = (
                        config.topology.addr_cmd_ctrl_clock.vtt_termination.max_distance_after_last_dram_mm
                    )
                    if tail_res is not None and tail_res[0] > max_vtt + 1e-4:
                        stub_violations.append(
                            StubViolation(
                                kind="vtt_distance",
                                net_name=spec.name,
                                actual_mm=round(tail_res[0], 3),
                                limit_mm=max_vtt,
                                detail=f"{spec.name} distance {last_dram}->{vtt_ref} is {tail_res[0]:.2f}mm > {max_vtt:.2f}mm",
                            )
                        )

            elif topo_mode == "multidrop" and len(present_drams) >= 2:
                # For multidrop, the spine spans between the extreme DRAMs (not just U1->VTT),
                # so only intermediate tap branches off the spine are stubs!
                spine_res = _shortest_path_metrics(
                    g, ref_to_nodes[present_drams[0]], ref_to_nodes[present_drams[-1]]
                )
                spine_nodes = set(spine_res[3]) if spine_res is not None else set()
                max_stub = config.topology.addr_cmd_ctrl_clock.max_stub_length_mm
                for dref in present_drams[1:-1]:
                    dpath = sink_node_paths[dref]
                    last_shared = 0
                    for idx, nd in enumerate(dpath):
                        if nd in spine_nodes:
                            last_shared = idx
                    stub_len = sum(
                        float(g[a][b]["length_mm"])
                        for a, b in zip(dpath[last_shared:-1], dpath[last_shared + 1 :])
                    )
                    if stub_len > max_stub + 1e-4:
                        stub_violations.append(
                            StubViolation(
                                kind="stub_length",
                                net_name=spec.name,
                                actual_mm=round(stub_len, 3),
                                limit_mm=max_stub,
                                detail=f"{spec.name} multidrop stub to {dref} is {stub_len:.2f}mm > {max_stub:.2f}mm",
                            )
                        )
                if vtt_refs and config.topology.addr_cmd_ctrl_clock.vtt_termination.enabled:
                    vtt_ref = vtt_refs[0]
                    nearest_tail = min(
                        (
                            r[0]
                            for dref in present_drams
                            if (r := _shortest_path_metrics(g, ref_to_nodes[dref], ref_to_nodes[vtt_ref]))
                            is not None
                        ),
                        default=None,
                    )
                    max_vtt = (
                        config.topology.addr_cmd_ctrl_clock.vtt_termination.max_distance_after_last_dram_mm
                    )
                    if nearest_tail is not None and nearest_tail > max_vtt + 1e-4:
                        stub_violations.append(
                            StubViolation(
                                kind="vtt_distance",
                                net_name=spec.name,
                                actual_mm=round(nearest_tail, 3),
                                limit_mm=max_vtt,
                                detail=f"{spec.name} distance DRAM->{vtt_ref} is {nearest_tail:.2f}mm > {max_vtt:.2f}mm",
                            )
                        )

            elif topo_mode == "daisy_chain" and len(present_drams) >= 2:
                # Verify VTT tail distance SK-8 past last DRAM
                if vtt_refs and config.topology.addr_cmd_ctrl_clock.vtt_termination.enabled:
                    last_dram = present_drams[-1]
                    vtt_ref = vtt_refs[0]
                    tail_res = _shortest_path_metrics(
                        g, ref_to_nodes[last_dram], ref_to_nodes[vtt_ref]
                    )
                    max_vtt = (
                        config.topology.addr_cmd_ctrl_clock.vtt_termination.max_distance_after_last_dram_mm
                    )
                    if tail_res is not None and tail_res[0] > max_vtt + 1e-4:
                        stub_violations.append(
                            StubViolation(
                                kind="vtt_distance",
                                net_name=spec.name,
                                actual_mm=round(tail_res[0], 3),
                                limit_mm=max_vtt,
                                detail=f"{spec.name} distance {last_dram}->{vtt_ref} is {tail_res[0]:.2f}mm > {max_vtt:.2f}mm",
                            )
                        )

            elif topo_mode in {"t_topology", "star"} and len(present_drams) >= 2:
                # Measure branch lengths from common split node to each DRAM
                paths = [sink_node_paths[r] for r in present_drams]
                common_prefix_len = 0
                for step in zip(*paths):
                    if len(set(step)) == 1:
                        common_prefix_len += 1
                    else:
                        break
                branch_idx = max(0, common_prefix_len - 1)
                branch_lens: List[float] = []
                for p in paths:
                    blen = sum(
                        float(g[a][b]["length_mm"])
                        for a, b in zip(p[branch_idx:-1], p[branch_idx + 1 :])
                    )
                    branch_lens.append(blen)
                mismatch = max(branch_lens) - min(branch_lens)
                max_mis = config.topology.addr_cmd_ctrl_clock.max_branch_mismatch_mm
                if mismatch > max_mis + 1e-4:
                    stub_violations.append(
                        StubViolation(
                            kind="branch_mismatch",
                            net_name=spec.name,
                            actual_mm=round(mismatch, 3),
                            limit_mm=max_mis,
                            detail=(
                                f"{spec.name} ({topo_mode}) branch mismatch {mismatch:.3f}mm "
                                f"> {max_mis:.3f}mm (branches={[round(x, 2) for x in branch_lens]})"
                            ),
                        )
                    )

    se_ps_mm = config.delay_ps_per_mm("F.Cu", is_diff=False)
    diff_ps_mm = config.delay_ps_per_mm("F.Cu", is_diff=True)
    budgets = config.skew_budgets

    def _net_delay(name: str, sink_ref: Optional[str] = None) -> Optional[float]:
        m = net_metrics.get(name)
        if m is None:
            return None
        if sink_ref and sink_ref in m.sink_paths:
            return m.sink_paths[sink_ref][2]
        if m.sink_paths:
            # Prefer DRAM sink over VTT if multiple sinks exist
            for dref in dram_refs:
                if dref in m.sink_paths:
                    return m.sink_paths[dref][2]
            return next(iter(m.sink_paths.values()))[2]
        if m.total_length_mm > 0:
            is_diff = m.signal_class in {"DDR_CK", "DDR_DQS"}
            via_ps = (
                m.via_count * config.stackup.propagation.via_z_delay_ps
                if budgets.include_via_z_delay
                else 0.0
            )
            return (
                sum(
                    length * config.delay_ps_per_mm(lyr, is_diff=is_diff)
                    for lyr, length in m.layer_lengths_mm.items()
                )
                + via_ps
                + package_delays_ps.get(name, 0.0)
            )
        return None

    # SK-1: Intra-pair differential skew (CK and DQS[0..3])
    all_pairs = list(board.ddr_groups.clock_pairs) + [
        bl.dqs_pair for bl in board.ddr_groups.byte_lanes.values() if bl.dqs_pair is not None
    ]
    for dp in all_pairs:
        sinks_to_check = dram_refs if dp.signal_class == SignalClass.DDR_CK else [None]
        for sref in sinks_to_check:
            tp = _net_delay(dp.pos_name, sref)
            tn = _net_delay(dp.neg_name, sref)
            if tp is None or tn is None:
                continue
            skew_ps = abs(tp - tn)
            tag = f"{dp.name}@{sref}" if sref else dp.name
            skew_checks.append(
                SkewCheckResult(
                    rule_id="SK-1",
                    description=f"Intra-pair diff skew ({tag})",
                    passed=skew_ps <= budgets.intra_pair_diff_ps + 1e-6,
                    measured_ps=round(skew_ps, 3),
                    limit_ps=budgets.intra_pair_diff_ps,
                    measured_mm=round(skew_ps / diff_ps_mm, 4),
                    detail=f"{dp.pos_name}={tp:.2f}ps vs {dp.neg_name}={tn:.2f}ps",
                )
            )

    # SK-2: Intra-byte DQ/DM to DQS skew
    dqs_delays_by_lane: Dict[int, Tuple[str, float]] = {}
    for lane_id, bl in sorted(board.ddr_groups.byte_lanes.items()):
        if bl.dqs_pair is None:
            continue
        tp = _net_delay(bl.dqs_pair.pos_name, bl.dram_ref)
        tn = _net_delay(bl.dqs_pair.neg_name, bl.dram_ref)
        if tp is None or tn is None:
            continue
        t_dqs = 0.5 * (tp + tn)
        dqs_delays_by_lane[lane_id] = (bl.dram_ref, t_dqs)

        lane_members = list(bl.dq_net_ids) + ([bl.dm_net_id] if bl.dm_net_id is not None else [])
        worst_skew = 0.0
        worst_name = ""
        checked_any = False
        for nid in lane_members:
            sname = board.ddr_groups.get(nid).name
            td = _net_delay(sname, bl.dram_ref)
            if td is None:
                continue
            checked_any = True
            diff = abs(td - t_dqs)
            if diff >= worst_skew:
                worst_skew = diff
                worst_name = sname
        if checked_any:
            skew_checks.append(
                SkewCheckResult(
                    rule_id="SK-2",
                    description=f"Intra-byte DQ/DM-to-DQS skew (BYTE{lane_id})",
                    passed=worst_skew <= budgets.dq_to_dqs_ps + 1e-6,
                    measured_ps=round(worst_skew, 3),
                    limit_ps=budgets.dq_to_dqs_ps,
                    measured_mm=round(worst_skew / se_ps_mm, 4),
                    detail=f"Worst net {worst_name}: delta={worst_skew:.2f}ps vs DQS{lane_id}={t_dqs:.2f}ps",
                )
            )

    # SK-3: ACC-to-CK skew at each DRAM + SK-4: Write leveling CK >= DQS
    if board.ddr_groups.clock_pairs:
        ck = board.ddr_groups.clock_pairs[0]
        for dref in dram_refs:
            tck_p = _net_delay(ck.pos_name, dref)
            tck_n = _net_delay(ck.neg_name, dref)
            if tck_p is None or tck_n is None:
                continue
            t_ck = 0.5 * (tck_p + tck_n)

            worst_acc_skew = 0.0
            worst_acc_name = ""
            checked_acc = False
            for nid in board.ddr_groups.acc_net_ids:
                aname = board.ddr_groups.get(nid).name
                ta = _net_delay(aname, dref)
                if ta is None:
                    continue
                checked_acc = True
                diff = abs(ta - t_ck)
                if diff >= worst_acc_skew:
                    worst_acc_skew = diff
                    worst_acc_name = aname
            if checked_acc:
                skew_checks.append(
                    SkewCheckResult(
                        rule_id="SK-3",
                        description=f"ACC-to-CK skew at {dref}",
                        passed=worst_acc_skew <= budgets.acc_to_ck_ps + 1e-6,
                        measured_ps=round(worst_acc_skew, 3),
                        limit_ps=budgets.acc_to_ck_ps,
                        measured_mm=round(worst_acc_skew / se_ps_mm, 4),
                        detail=f"Worst ACC {worst_acc_name}: delta={worst_acc_skew:.2f}ps vs CK@{dref}={t_ck:.2f}ps",
                    )
                )

            # SK-4: Write leveling CK >= DQS for every byte lane on this DRAM
            for lane_id, (lane_dram, t_dqs) in sorted(dqs_delays_by_lane.items()):
                if lane_dram != dref:
                    continue
                margin = t_ck - t_dqs
                ok = (
                    budgets.ck_minus_dqs_min_ps - 1e-6
                    <= margin
                    <= budgets.ck_minus_dqs_max_ps + 1e-6
                )
                skew_checks.append(
                    SkewCheckResult(
                        rule_id="SK-4",
                        description=f"Write leveling CK >= DQS{lane_id} ({dref})",
                        passed=ok,
                        measured_ps=round(margin, 3),
                        limit_ps=budgets.ck_minus_dqs_min_ps,
                        measured_mm=round(margin / se_ps_mm, 4),
                        detail=f"CK@{dref}={t_ck:.2f}ps - DQS{lane_id}={t_dqs:.2f}ps = {margin:+.2f}ps",
                    )
                )

    # SK-5: Byte-to-byte DQS spread
    if len(dqs_delays_by_lane) >= 2:
        vals = [t for _, t in dqs_delays_by_lane.values()]
        spread = max(vals) - min(vals)
        skew_checks.append(
            SkewCheckResult(
                rule_id="SK-5",
                description="Byte-to-byte DQS flight-time spread",
                passed=spread <= budgets.max_byte_to_byte_spread_ps + 1e-6,
                measured_ps=round(spread, 3),
                limit_ps=budgets.max_byte_to_byte_spread_ps,
                measured_mm=round(spread / diff_ps_mm, 4),
                detail=f"min={min(vals):.2f}ps, max={max(vals):.2f}ps",
            )
        )

    # SK-6: Absolute max delay
    max_dq_seen = 0.0
    max_acc_seen = 0.0
    for name, m in net_metrics.items():
        if not m.sink_paths:
            continue
        peak = max(v[2] for v in m.sink_paths.values())
        if m.signal_class in {"DDR_DQ", "DDR_DM", "DDR_DQS"}:
            max_dq_seen = max(max_dq_seen, peak)
        elif m.signal_class in {"DDR_ACC", "DDR_CK"}:
            max_acc_seen = max(max_acc_seen, peak)

    if max_dq_seen > 0:
        skew_checks.append(
            SkewCheckResult(
                rule_id="SK-6a",
                description="Max DQ/DM/DQS flight delay",
                passed=max_dq_seen <= budgets.max_dq_delay_ps + 1e-6,
                measured_ps=round(max_dq_seen, 3),
                limit_ps=budgets.max_dq_delay_ps,
                measured_mm=round(max_dq_seen / se_ps_mm, 4),
                detail=f"peak={max_dq_seen:.2f}ps <= {budgets.max_dq_delay_ps:.1f}ps",
            )
        )
    if max_acc_seen > 0:
        skew_checks.append(
            SkewCheckResult(
                rule_id="SK-6b",
                description="Max ACC/CK flight delay",
                passed=max_acc_seen <= budgets.max_acc_ck_delay_ps + 1e-6,
                measured_ps=round(max_acc_seen, 3),
                limit_ps=budgets.max_acc_ck_delay_ps,
                measured_mm=round(max_acc_seen / se_ps_mm, 4),
                detail=f"peak={max_acc_seen:.2f}ps <= {budgets.max_acc_ck_delay_ps:.1f}ps",
            )
        )

    return net_metrics, skew_checks, stub_violations


def audit_board(
    board: BoardModel,
    config: Optional[RouterConfig] = None,
    *,
    package_delays_ps: Optional[Dict[str, float]] = None,
) -> HighSpeedAuditReport:
    """Run all independent high-speed DDR audits on a parsed ``BoardModel``."""
    cfg = config if config is not None else RouterConfig()
    pkg_delays: Dict[str, float] = {}
    if cfg.skew_budgets.package_delay_csv:
        pkg_delays.update(load_package_delays_csv(cfg.skew_budgets.package_delay_csv))
    if package_delays_ps:
        pkg_delays.update(package_delays_ps)

    (
        checked_outside,
        compliance_pct,
        min_outside_clr,
        spacing_violations,
        neckdown_violations,
    ) = _check_spacing_and_neckdown(board, cfg)
    max_vias, mean_vias, via_violations = _check_vias(board, cfg)
    return_path_violations = _check_return_path_and_splits(board, cfg)
    net_metrics, skew_checks, stub_violations = _check_timing_and_topology(
        board, cfg, pkg_delays
    )

    return HighSpeedAuditReport(
        board_path=board.source_path or "<memory>",
        stackup_preset=cfg.stackup.preset,
        topology_mode=cfg.topology.addr_cmd_ctrl_clock.mode,
        ddr_net_count=len(board.ddr_groups.all_ddr_net_ids),
        spacing_pairs_checked=checked_outside,
        spacing_compliance_pct=compliance_pct,
        min_ddr_clearance_outside_bga_mm=(
            round(min_outside_clr, 4) if min_outside_clr is not None else None
        ),
        max_vias_observed=max_vias,
        mean_vias_observed=mean_vias,
        spacing_violations=spacing_violations,
        neckdown_violations=neckdown_violations,
        via_violations=via_violations,
        return_path_violations=return_path_violations,
        stub_violations=stub_violations,
        skew_checks=skew_checks,
        net_metrics=net_metrics,
    )


def audit_kicad_pcb(
    pcb_path: Union[str, Path],
    config: Optional[RouterConfig] = None,
    *,
    package_delays_ps: Optional[Dict[str, float]] = None,
) -> HighSpeedAuditReport:
    """Parse ``pcb_path`` from disk and run the full high-speed DDR audit."""
    cfg = config if config is not None else RouterConfig()
    board = read_kicad_pcb(pcb_path, config=cfg)
    return audit_board(board, cfg, package_delays_ps=package_delays_ps)
