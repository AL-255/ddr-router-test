"""Planar 1-trace/channel Min-Cost Max-Flow (MCMF) 4-layer 0.80mm BGA escape router."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

import networkx as nx
from shapely.geometry import LineString, Point

from ..config.schema import RouterConfig
from ..model.board import BGAInfo, BoardModel, Pad
from ..model.geometry import Point2D, TraceSegment, Via
from .bga_grid import BGAGridAnalysis, DogboneCandidate, analyze_bga_grid


@dataclass
class EscapedPin:
    """Single escaped BGA signal pin with its layer, exit port, segments, and optional dogbone via."""

    net_id: int
    net_name: str
    footprint_ref: str
    pad_number: str
    layer: str  # "F.Cu" (0 vias) | "B.Cu" (1 dogbone via)
    pad_pos: Point2D
    exit_pos: Point2D
    via: Optional[Via] = None
    segments: List[TraceSegment] = field(default_factory=list)


@dataclass
class EscapePlan:
    """Complete escape routing plan for one or more BGAs."""

    escaped_pins: Dict[Tuple[str, str], EscapedPin] = field(default_factory=dict)
    secondary_ports: Dict[Tuple[str, str], EscapedPin] = field(default_factory=dict)
    unrouted_pins: List[Tuple[str, str]] = field(default_factory=list)
    all_segments: List[TraceSegment] = field(default_factory=list)
    all_vias: List[Via] = field(default_factory=list)
    l1_count: int = 0
    l4_count: int = 0

    @property
    def success_rate(self) -> float:
        total = len(self.escaped_pins) + len(self.unrouted_pins)
        return 1.0 if total == 0 else len(self.escaped_pins) / total


def _chamfer_polyline(pts: Sequence[Point2D], chamfer_mm: float = 0.10) -> List[Point2D]:
    """Replace 90-degree interior corners with 45-degree mitered chamfers (>= 135 deg bends)."""
    if len(pts) <= 2:
        return list(pts)
    out: List[Point2D] = [pts[0]]
    for i in range(1, len(pts) - 1):
        p_prev, p_curr, p_next = pts[i - 1], pts[i], pts[i + 1]
        v1x, v1y = p_curr.x - p_prev.x, p_curr.y - p_prev.y
        v2x, v2y = p_next.x - p_curr.x, p_next.y - p_curr.y
        l1 = math.hypot(v1x, v1y)
        l2 = math.hypot(v2x, v2y)
        if l1 < 1e-6 or l2 < 1e-6:
            continue
        dot = (v1x * v2x + v1y * v2y) / (l1 * l2)
        # Collinear -> drop redundant midpoint
        if dot > 0.999:
            continue
        # Apply 45-deg chamfer on sharp turns (~90 deg)
        if dot < 0.35:
            c = min(chamfer_mm, 0.35 * l1, 0.35 * l2)
            p_a = Point2D(round(p_curr.x - (v1x / l1) * c, 6), round(p_curr.y - (v1y / l1) * c, 6))
            p_b = Point2D(round(p_curr.x + (v2x / l2) * c, 6), round(p_curr.y + (v2y / l2) * c, 6))
            out.append(p_a)
            out.append(p_b)
        else:
            out.append(p_curr)
    out.append(pts[-1])
    return out


def _polyline_to_segments(
    pts: Sequence[Point2D],
    net_id: int,
    layer: str,
    width_mm: float,
) -> List[TraceSegment]:
    segs: List[TraceSegment] = []
    for p0, p1 in zip(pts[:-1], pts[1:]):
        if p0.distance_to(p1) > 1e-5:
            segs.append(
                TraceSegment(
                    net_id=net_id,
                    layer=layer,
                    start=p0,
                    end=p1,
                    width_mm=width_mm,
                    is_neckdown=True,
                )
            )
    return segs


def _assign_dogbones(
    l4_pins: Sequence[Tuple[int, int]],
    analysis: BGAGridAnalysis,
    l1_pin_set: Set[Tuple[int, int]],
    *,
    existing_via_cells: Set[Tuple[int, int]] = frozenset(),  # type: ignore[assignment]
    blocked_via_cells: Set[Tuple[int, int]] = frozenset(),  # type: ignore[assignment]
    penalized_via_cells: Set[Tuple[int, int]] = frozenset(),  # type: ignore[assignment]
    blocked_l1_edges: Set[Tuple[Tuple[int, int], Tuple[int, int]]] = frozenset(),  # type: ignore[assignment]
    forbidden_quads: Optional[Dict[Tuple[int, int], Set[Tuple[int, int]]]] = None,
) -> Dict[Tuple[int, int], DogboneCandidate]:
    """Assign a unique, collision-free diagonal dogbone via cell to every L4 pin via MCMF."""
    if not l4_pins:
        return {}
    g = nx.DiGraph()
    src, snk = "SRC", "SNK"
    bga = analysis.bga
    cx, cy = bga.center.x, bga.center.y
    forb = forbidden_quads or {}

    for rc in l4_pins:
        pin_node = ("P", rc)
        g.add_edge(src, pin_node, capacity=1, weight=0)
        forb_q = forb.get(rc, set())
        b_rc = (2 * rc[0], 2 * rc[1])
        for cand in analysis.dogbone_candidates.get(rc, []):
            if not cand.valid or cand.quadrant in forb_q:
                continue
            v_rc = cand.grid_via_rc
            if v_rc in blocked_via_cells:
                continue
            if blocked_l1_edges:
                o1 = (b_rc[0], v_rc[1])
                o2 = (v_rc[0], b_rc[1])
                if (o1, o2) in blocked_l1_edges or (o2, o1) in blocked_l1_edges:
                    continue
            via_node = ("V", v_rc)
            # Prefer outward quadrants, avoid crowding L1 pins, and avoid getting
            # sandwiched next to pre-existing power/GND vias on B.Cu
            outward = -int(round(10 * math.hypot(cand.via_pos.x - cx, cand.via_pos.y - cy)))
            adj_l1 = sum(
                1
                for dr in (-1, 1)
                for dc in (-1, 1)
                if ((cand.grid_via_rc[0] + dr) // 2, (cand.grid_via_rc[1] + dc) // 2) in l1_pin_set
            )
            adj_pwr = sum(
                1
                for dr, dc in ((-2, 0), (2, 0), (0, -2), (0, 2))
                if (cand.grid_via_rc[0] + dr, cand.grid_via_rc[1] + dc) in existing_via_cells
            )
            pen_cell = 600 if v_rc in penalized_via_cells else 0
            weight = 1000 + outward + 40 * adj_l1 + 120 * adj_pwr + pen_cell
            g.add_edge(pin_node, via_node, capacity=1, weight=weight)
            if not g.has_edge(via_node, snk):
                g.add_edge(via_node, snk, capacity=1, weight=0)

    flow = nx.max_flow_min_cost(g, src, snk)
    assigned: Dict[Tuple[int, int], DogboneCandidate] = {}
    for rc in l4_pins:
        pin_node = ("P", rc)
        fmap = flow.get(pin_node, {})
        for vnode, fval in fmap.items():
            if fval > 0 and isinstance(vnode, tuple) and vnode[0] == "V":
                vrc = vnode[1]
                cand = next(c for c in analysis.dogbone_candidates[rc] if c.grid_via_rc == vrc)
                assigned[rc] = cand
                break
    return assigned


def _solve_layer_mcmf(
    start_nodes: Dict[Tuple[int, int], Tuple[int, int]],
    blocked_nodes: Set[Tuple[int, int]],
    r_min: int,
    r_max: int,
    c_min: int,
    c_max: int,
    *,
    allow_start_diagonals: bool = True,
    preferred_side_vec: Optional[Tuple[float, float]] = None,
    blocked_edges: Optional[Set[Tuple[Tuple[int, int], Tuple[int, int]]]] = None,
    pin_priorities: Optional[Dict[Tuple[int, int], int]] = None,
    side_weights: Optional[Dict[str, int]] = None,
) -> Dict[Tuple[int, int], List[Tuple[int, int]]]:
    """Solve node-disjoint planar escape on the half-pitch lattice using MCMF.

    Parameters
    ----------
    start_nodes:
        Mapping ``pin_key -> (gr, gc)`` start coordinate on the half-pitch grid.
    blocked_nodes:
        Half-pitch coordinates occupied by other pads/vias that cannot be traversed.
    r_min..c_max:
        Inclusive lattice bounds; perimeter cells are exit ports connected to SINK.

    Returns mapping ``pin_key -> list of (gr, gc)`` grid coordinates from start to perimeter.
    """
    if not start_nodes:
        return {}

    g = nx.DiGraph()
    src, snk = "SRC", "SNK"
    start_coords = set(start_nodes.values())
    coord_to_pin = {v: k for k, v in start_nodes.items()}

    def _in(rc: Tuple[int, int]) -> Tuple[str, int, int]:
        return ("IN", rc[0], rc[1])

    def _out(rc: Tuple[int, int]) -> Tuple[str, int, int]:
        return ("OUT", rc[0], rc[1])

    # Node-splitting (capacity=1) enforces strictly 1 trace per 0.80mm channel & zero crossings
    mid_r = 0.5 * (r_min + r_max)
    mid_c = 0.5 * (c_min + c_max)
    for r in range(r_min, r_max + 1):
        for c in range(c_min, c_max + 1):
            rc = (r, c)
            if rc in blocked_nodes and rc not in start_coords:
                continue
            g.add_edge(_in(rc), _out(rc), capacity=1, weight=0)

            is_perimeter = r in (r_min, r_max) or c in (c_min, c_max)
            if is_perimeter:
                side_bias = 0
                if preferred_side_vec is not None:
                    # Gentle tie-breaker toward facing peer without forcing long interior detours
                    dr = r - mid_r
                    dc = c - mid_c
                    norm = math.hypot(dr, dc) or 1.0
                    align = (dc * preferred_side_vec[0] + dr * preferred_side_vec[1]) / norm
                    side_bias = int(round((1.0 - align) * 4.0))
                if side_weights:
                    if r == r_min:
                        side_bias += side_weights.get("N", 0)
                    elif r == r_max:
                        side_bias += side_weights.get("S", 0)
                    elif c == c_min:
                        side_bias += side_weights.get("W", 0)
                    elif c == c_max:
                        side_bias += side_weights.get("E", 0)
                # Strongly prefer full-pitch (0.80mm-separated, even along edge) exit ports
                # so adjacent escaped traces leave the BGA collar with >= 0.80mm pitch!
                on_h_edge = r in (r_min, r_max)
                on_v_edge = c in (c_min, c_max)
                is_even_port = (on_h_edge and (c % 2 == 0)) or (on_v_edge and (r % 2 == 0))
                half_pitch_pen = 0 if is_even_port else 18
                g.add_edge(_out(rc), snk, capacity=1, weight=10 + side_bias + half_pitch_pen)

    # Connect SRC -> start pins (optional priority bias keeps 3-chip ACC/CK pins on L1!)
    prios = pin_priorities or {}
    for pin_key, s_rc in start_nodes.items():
        g.add_edge(src, _in(s_rc), capacity=1, weight=prios.get(pin_key, 0))

    # Add edges:
    # - Orthogonal channel moves everywhere (keeps >= 0.40mm center distance from balls/vias!)
    # - Diagonal exit allowed ONLY on the first hop leaving a ball/via center to an open diagonal cell
    b_edges = blocked_edges or set()
    for r in range(r_min, r_max + 1):
        for c in range(c_min, c_max + 1):
            rc = (r, c)
            if rc in blocked_nodes and rc not in start_coords:
                continue
            u_out = _out(rc)
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                if not (r_min <= nr <= r_max and c_min <= nc <= c_max):
                    continue
                nrc = (nr, nc)
                if nrc in blocked_nodes or nrc in start_coords:
                    continue
                if (rc, nrc) in b_edges or (nrc, rc) in b_edges:
                    continue
                g.add_edge(u_out, _in(nrc), capacity=1, weight=20)

            if allow_start_diagonals and rc in start_coords:
                for dr, dc in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
                    nr, nc = r + dr, c + dc
                    if not (r_min <= nr <= r_max and c_min <= nc <= c_max):
                        continue
                    nrc = (nr, nc)
                    if nrc in blocked_nodes or nrc in start_coords:
                        continue
                    if (rc, nrc) in b_edges or (nrc, rc) in b_edges:
                        continue
                    g.add_edge(u_out, _in(nrc), capacity=1, weight=28)

    flow = nx.max_flow_min_cost(g, src, snk)

    # Trace each unit flow from start_coords to snk
    paths: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
    for s_rc, pin_key in coord_to_pin.items():
        if flow.get(src, {}).get(_in(s_rc), 0) <= 0:
            continue
        path: List[Tuple[int, int]] = [s_rc]
        curr = s_rc
        visited = {curr}
        for _ in range((r_max - r_min + 2) * (c_max - c_min + 2)):
            out_flows = flow.get(_out(curr), {})
            if out_flows.get(snk, 0) > 0:
                paths[pin_key] = path
                break
            nxt: Optional[Tuple[int, int]] = None
            for target_node, fval in out_flows.items():
                if fval > 0 and isinstance(target_node, tuple) and target_node[0] == "IN":
                    cand_rc = (target_node[1], target_node[2])
                    if cand_rc not in visited:
                        nxt = cand_rc
                        break
            if nxt is None:
                break
            path.append(nxt)
            visited.add(nxt)
            curr = nxt
    return paths


def escape_bga(
    board: BoardModel,
    bga_ref: str,
    config: Optional[RouterConfig] = None,
    *,
    target_net_ids: Optional[Set[int]] = None,
    preferred_side_vec: Optional[Tuple[float, float]] = None,
    side_weights: Optional[Dict[str, int]] = None,
    bf_net_ids: Optional[Set[int]] = None,
    is_final_dram: bool = False,
) -> EscapePlan:
    """Escape all DDR signal pins of a 0.80mm BGA on 4 layers (L1 direct + L4 dogbone).

    Guarantees:
      - Strictly 1 trace per 0.80 mm BGA ball/via channel on both ``F.Cu`` and ``B.Cu``.
      - ``0`` vias for L1-escaped outer pins; ``1`` dogbone via (`0.20/0.40 mm`) for L4 pins.
      - Zero trace-to-trace crossings and ``>= 0.15 mm`` pad/via clearance on 0.80 mm pitch.
      - 45-degree chamfered turns (all interior angles ``>= 135 deg``).
    """
    cfg = config if config is not None else RouterConfig()
    bga = board.bgas[bga_ref]
    ddr_ids = target_net_ids if target_net_ids is not None else board.ddr_groups.all_ddr_net_ids

    # Collect pre-existing non-DDR vias and segments inside/near this BGA collar
    half_p = 0.5 * bga.pitch_mm
    min_x, min_y, max_x, max_y = bga.bbox
    pad_box = bga.pitch_mm * 1.5
    neck_w = bga.effective_neckdown_width(cfg)
    min_clr = bga.effective_neckdown_clearance(cfg)
    obs_margin = 0.012

    existing_vias = [
        v
        for v in board.vias
        if v.net_id not in ddr_ids
        and (min_x - pad_box <= v.pos.x <= max_x + pad_box)
        and (min_y - pad_box <= v.pos.y <= max_y + pad_box)
    ]

    def _near_bga_seg(s: TraceSegment) -> bool:
        return (
            s.net_id not in ddr_ids
            and max(s.start.x, s.end.x) >= min_x - pad_box
            and min(s.start.x, s.end.x) <= max_x + pad_box
            and max(s.start.y, s.end.y) >= min_y - pad_box
            and min(s.start.y, s.end.y) <= max_y + pad_box
        )

    existing_fcu_segs = [s for s in board.segments if s.layer == "F.Cu" and _near_bga_seg(s)]
    existing_bcu_segs = [s for s in board.segments if s.layer == "B.Cu" and _near_bga_seg(s)]

    analysis = analyze_bga_grid(
        bga,
        cfg,
        existing_vias=existing_vias,
        existing_fcu_segments=existing_fcu_segs,
    )

    signal_rcs: List[Tuple[int, int]] = [
        rc for rc, pad in sorted(bga.ball_grid.items()) if pad.net_id in ddr_ids
    ]
    if not signal_rcs:
        return EscapePlan()

    # Initial layer partition: outer rings (0, 1) and center-alley-adjacent -> L1;
    # on large SoC BGAs (>= 200 balls, e.g. Xilinx CLG400), prioritize multi-chip
    # ACC/CK/RST balls up to depth <= 4 on L1 (0 vias at SoC!) and route ring-1 SE DQ/DM
    # balls via L4 dogbones (which already need 2 vias for intra-byte via parity!) so
    # 3-chip shared fly-by nets retain their full 2-via budget for planar U2->U3 routing!
    is_dram_bga = bga_ref != cfg.topology.addr_cmd_ctrl_clock.source_ref
    allow_deep_soc_acc = (not is_dram_bga) and len(bga.ball_grid) >= 200
    l1_pins: Set[Tuple[int, int]] = set()
    l4_pins: Set[Tuple[int, int]] = set()
    net_to_rc: Dict[int, Tuple[int, int]] = {bga.ball_grid[rc].net_id: rc for rc in signal_rcs}
    for rc in signal_rcs:
        depth = analysis.ring_depth.get(rc, 0)
        sc = board.ddr_groups.get(bga.ball_grid[rc].net_id).signal_class.value
        if allow_deep_soc_acc:
            if (
                sc in ("DDR_CK", "DDR_ACC", "DDR_RST") and depth <= 4
            ) or (
                sc == "DDR_DQS" and depth <= 1
            ) or (
                depth == 0
            ):
                l1_pins.add(rc)
            elif any(c.valid for c in analysis.dogbone_candidates.get(rc, [])):
                l4_pins.add(rc)
            else:
                l1_pins.add(rc)
        elif depth <= 1 or rc in analysis.center_alley_adjacent:
            l1_pins.add(rc)
        else:
            l4_pins.add(rc)

    def _sync_diff_pair_layers() -> None:
        """Keep differential pair partners (CK_P/N, DQS_P/N) on the same escape layer."""
        for rc in list(l4_pins):
            spec = board.ddr_groups.get(bga.ball_grid[rc].net_id)
            if spec.diff_partner_net_id is not None and spec.diff_partner_net_id in net_to_rc:
                prc = net_to_rc[spec.diff_partner_net_id]
                if prc in l1_pins:
                    l1_pins.remove(prc)
                    l4_pins.add(prc)

    _sync_diff_pair_layers()

    # Half-pitch grid bounds with 1 half-step (0.40mm) outer escape collar right at BGA edge,
    # automatically expanded past any outer-perimeter power vias (e.g. Micron col 1/9 fanout)
    # so every escaped pin exits into unobstructed copper well inside the 1.5mm neckdown collar.
    r_min, r_max = -1, 2 * (bga.num_rows - 1) + 1
    c_min, c_max = -1, 2 * (bga.num_cols - 1) + 1
    for ev in existing_vias:
        if min_y - bga.pitch_mm <= ev.pos.y <= max_y + bga.pitch_mm:
            if ev.pos.x < min_x - 0.10:
                c_min = min(c_min, int(math.floor((ev.pos.x - min_x) / half_p)) - 1)
            elif ev.pos.x > max_x + 0.10:
                c_max = max(c_max, int(math.ceil((ev.pos.x - min_x) / half_p)) + 1)
        if min_x - bga.pitch_mm <= ev.pos.x <= max_x + bga.pitch_mm:
            if ev.pos.y < min_y - 0.10:
                r_min = min(r_min, int(math.floor((ev.pos.y - min_y) / half_p)) - 1)
            elif ev.pos.y > max_y + 0.10:
                r_max = max(r_max, int(math.ceil((ev.pos.y - min_y) / half_p)) + 1)
    # Cap collar expansion at 3 half-steps (1.20mm <= 1.50mm neckdown collar)
    r_min = max(r_min, -3)
    r_max = min(r_max, 2 * (bga.num_rows - 1) + 3)
    c_min = max(c_min, -3)
    c_max = min(c_max, 2 * (bga.num_cols - 1) + 3)
    all_ball_half = {(2 * r, 2 * c) for (r, c) in bga.ball_grid.keys()}

    def _to_world(grc: Tuple[int, int]) -> Point2D:
        return Point2D(round(min_x + grc[1] * half_p, 6), round(min_y + grc[0] * half_p, 6))

    # Build static obstacle node & edge masks from existing non-DDR vias & segments
    static_via_nodes: Set[Tuple[int, int]] = set()
    static_l1_nodes: Set[Tuple[int, int]] = set()
    static_l4_nodes: Set[Tuple[int, int]] = set()
    static_l1_edges: Set[Tuple[Tuple[int, int], Tuple[int, int]]] = set()
    static_l4_edges: Set[Tuple[Tuple[int, int], Tuple[int, int]]] = set()

    if existing_vias or existing_fcu_segs or existing_bcu_segs:
        fcu_lines = [
            (s, LineString([s.start.as_tuple(), s.end.as_tuple()])) for s in existing_fcu_segs
        ]
        bcu_lines = [
            (s, LineString([s.start.as_tuple(), s.end.as_tuple()])) for s in existing_bcu_segs
        ]
        via_pts = [(v, Point(v.pos.x, v.pos.y)) for v in existing_vias]
        signal_half_set = {(2 * r, 2 * c) for (r, c) in signal_rcs}

        for gr in range(r_min, r_max + 1):
            for gc in range(c_min, c_max + 1):
                grc = (gr, gc)
                if grc in signal_half_set:
                    continue
                wpt = _to_world(grc)
                spt = Point(wpt.x, wpt.y)
                for v, _ in via_pts:
                    if wpt.distance_to(v.pos) < (v.pad_mm / 2.0 + neck_w / 2.0 + min_clr + obs_margin):
                        static_via_nodes.add(grc)
                        break
                for s, sline in fcu_lines:
                    if spt.distance(sline) < (s.width_mm / 2.0 + neck_w / 2.0 + min_clr + obs_margin):
                        static_l1_nodes.add(grc)
                        break
                for s, sline in bcu_lines:
                    if spt.distance(sline) < (s.width_mm / 2.0 + neck_w / 2.0 + min_clr + obs_margin):
                        static_l4_nodes.add(grc)
                        break

        # Check grid edges (orthogonal + diagonal) against existing vias and segments
        def _mark_blocked_edges(
            layer_lines: Sequence[Tuple[TraceSegment, LineString]],
            out_edges: Set[Tuple[Tuple[int, int], Tuple[int, int]]],
        ) -> None:
            for gr in range(r_min, r_max + 1):
                for gc in range(c_min, c_max + 1):
                    u = (gr, gc)
                    pu = _to_world(u)
                    for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                        nr, nc = gr + dr, gc + dc
                        if not (r_min <= nr <= r_max and c_min <= nc <= c_max):
                            continue
                        v_rc = (nr, nc)
                        pv = _to_world(v_rc)
                        eline = LineString([pu.as_tuple(), pv.as_tuple()])
                        blocked = False
                        for ev, ev_pt in via_pts:
                            if eline.distance(ev_pt) < (
                                ev.pad_mm / 2.0 + neck_w / 2.0 + min_clr + obs_margin
                            ):
                                blocked = True
                                break
                        if not blocked:
                            for es, es_line in layer_lines:
                                if eline.distance(es_line) < (
                                    es.width_mm / 2.0 + neck_w / 2.0 + min_clr + obs_margin
                                ):
                                    blocked = True
                                    break
                        if blocked:
                            out_edges.add((u, v_rc))
                            out_edges.add((v_rc, u))

        _mark_blocked_edges(fcu_lines, static_l1_edges)
        _mark_blocked_edges(bcu_lines, static_l4_edges)

    l1_paths: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
    secondary_l1_paths: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
    l4_paths: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
    dogbones: Dict[Tuple[int, int], DogboneCandidate] = {}

    # Identify pre-existing via half-pitch cells for dogbone spacing avoidance
    existing_via_cells: Set[Tuple[int, int]] = {
        (int(round((v.pos.y - min_y) / half_p)), int(round((v.pos.x - min_x) / half_p)))
        for v in existing_vias
    }

    # Geometry-driven dual-port through-ball escape on final DRAM BGA (e.g. U3 with flanking
    # F.Cu & B.Cu R_VTT resistors):
    #   - Nets terminated by a B.Cu R_VTT pad escape via L4 dogbone (0 F.Cu U3 footprint!).
    #   - Nets terminated by an F.Cu R_VTT bank escape outward toward their R_VTT bank (W/E/N)
    #     AND interior bank nets receive a second N/S center-alley trunk port so U2->U3->R_VTT
    #     routes planarly at 0 vias with zero F.Cu R_VTT enclosure cages!
    handled_dual_port_u3 = False
    vtt_prefix = cfg.topology.addr_cmd_ctrl_clock.vtt_termination.resistor_prefix.upper()
    if (
        is_final_dram
        and (bga.is_tight_pad or len(bga.ball_grid) >= 90)
        and analysis.empty_interior_slots
    ):
        vtt_fcu_by_side: Dict[str, List[Tuple[float, int]]] = {"W": [], "E": [], "N": [], "S": []}
        bcu_vtt_nids: Set[int] = set()
        bx0, by0, bx1, by1 = bga.bbox
        for fref, fp in board.footprints.items():
            if not (fref.upper().startswith(vtt_prefix) or fp.is_vtt_resistor):
                continue
            sig_pad = next((p for p in fp.pads if p.net_id in ddr_ids), None)
            if sig_pad is None:
                continue
            if fp.layer == "B.Cu":
                bcu_vtt_nids.add(sig_pad.net_id)
            else:
                px, py = sig_pad.pos.x, sig_pad.pos.y
                if px < bx0 - 1.0:
                    vtt_fcu_by_side["W"].append((py, sig_pad.net_id))
                elif px > bx1 + 1.0:
                    vtt_fcu_by_side["E"].append((py, sig_pad.net_id))
                elif py < by0 - 1.0:
                    vtt_fcu_by_side["N"].append((px, sig_pad.net_id))
                else:
                    vtt_fcu_by_side["S"].append((px, sig_pad.net_id))

        if bcu_vtt_nids and (vtt_fcu_by_side["W"] or vtt_fcu_by_side["E"]):
            # Detect contiguous W/E F.Cu R_VTT banks (>= 3 resistors with <= 1.8mm pitch):
            # interior resistors strictly between top & bottom of a bank need a 2nd N/S trunk port.
            interior_vtt_nids: Set[int] = set()
            for side_k in ("W", "E"):
                items = sorted(vtt_fcu_by_side[side_k])
                banks: List[List[Tuple[float, int]]] = []
                for it in items:
                    if not banks or it[0] - banks[-1][-1][0] > 1.8:
                        banks.append([it])
                    else:
                        banks[-1].append(it)
                for bank in banks:
                    if len(bank) >= 3:
                        for _, bnid in bank[1:-1]:
                            interior_vtt_nids.add(bnid)

            handled_dual_port_u3 = True
            # Determine center-alley half-pitch column span from empty interior slots
            alley_cols = sorted({c for _, c in analysis.empty_interior_slots})
            a_c0 = 2 * alley_cols[0] - 1
            a_c1 = 2 * alley_cols[-1] + 1
            alley_strict = {
                (r, c) for r in range(r_min, r_max) for c in range(a_c0, a_c1 + 1)
            }
            we_block = {(r, c_min) for r in range(r_min, r_max + 1)} | {
                (r, c_max) for r in range(r_min, r_max + 1)
            }

            # Stage 0: Pre-assign L4 dogbones ONLY for the B.Cu-VTT nets FIRST, keeping the
            # entire center alley gc=5..11 open for interior BF dual-port trunks (except CK_P/N
            # at r=6..7 which sit below the top-half BF rows).
            bcu_vtt_rcs = sorted(
                rc for rc in signal_rcs if bga.ball_grid[rc].net_id in bcu_vtt_nids
            )
            fcu_vtt_rc_set = {
                rc
                for rc in signal_rcs
                if bga.ball_grid[rc].net_id
                in ({n for _, n in vtt_fcu_by_side["W"]} | {n for _, n in vtt_fcu_by_side["E"]} | {n for _, n in vtt_fcu_by_side["N"]})
            }
            # Keep the 5 inner center-alley columns (gc=a_c0+1..a_c1-1) clear of B.Cu dogbones
            # AND steer alley-adjacent B.Cu-VTT balls (A1, A0, BA2, CK) into gc=a_c0/a_c1
            # (not gc=3, 13) so horizontal W/E channels stay open for all 7 dual-port BF nets!
            alley_core = {
                (r, c) for r in range(r_min, r_max) for c in range(a_c0 + 1, a_c1)
            }
            we_inner_ch = {
                (r, c) for r in range(2, 12) for c in (a_c0 - 2, a_c1 + 2)
            }
            pre_bcu_dogs = _assign_dogbones(
                bcu_vtt_rcs,
                analysis,
                fcu_vtt_rc_set,
                existing_via_cells=existing_via_cells,
                blocked_via_cells=alley_core | static_l4_nodes | static_via_nodes,
                penalized_via_cells=we_inner_ch,
            )
            pre_dog_cells = {c.grid_via_rc for c in pre_bcu_dogs.values()}
            pre_stub_edges: Set[Tuple[Tuple[int, int], Tuple[int, int]]] = set()
            for rc, cand in pre_bcu_dogs.items():
                b_rc = (2 * rc[0], 2 * rc[1])
                v_rc = cand.grid_via_rc
                o1, o2 = (b_rc[0], v_rc[1]), (v_rc[0], b_rc[1])
                pre_stub_edges.add((o1, o2))
                pre_stub_edges.add((o2, o1))

            base_obs = all_ball_half | pre_dog_cells | static_via_nodes | static_l1_nodes
            eff_edges = static_l1_edges | pre_stub_edges
            used_l1: Set[Tuple[int, int]] = set()
            l1_paths = {}

            # Stage 1: Lock byte-lane DQS pairs on L1 FIRST, exiting straight SOUTH via the
            # bottom half of the center alley toward U1 (zero interference with outer DQ balls!)
            dqs_rcs = [
                rc
                for rc in signal_rcs
                if board.ddr_groups.get(bga.ball_grid[rc].net_id).signal_class.value == "DDR_DQS"
            ]
            if dqs_rcs:
                # Keep bottom-half center-alley DQS pairs strictly inside the alley (gc=a_c0..a_c1)
                # so they exit straight South toward U1 without blocking outer DQ dogbones (F2/C3)!
                dqs_outer_blk = {
                    (r, c)
                    for r in range(r_min, r_max + 1)
                    for c in range(c_min, c_max + 1)
                    if c < a_c0 or c > a_c1
                }
                p_dqs = _solve_layer_mcmf(
                    {rc: (2 * rc[0], 2 * rc[1]) for rc in dqs_rcs},
                    base_obs | dqs_outer_blk,
                    r_min,
                    r_max,
                    c_min,
                    c_max,
                    blocked_edges=eff_edges,
                    side_weights={"S": -100, "W": 200, "E": 200, "N": 200},
                )
                l1_paths.update(p_dqs)
                for pts in p_dqs.values():
                    used_l1.update(pts[1:])

            # Stage 2: Escape F.Cu R_VTT banks + DRST_B outward (W -> W, E -> E, N -> N),
            # keeping the center alley open for interior dual-port BF trunks!
            w_nids = {n for _, n in vtt_fcu_by_side["W"]}
            e_nids = {n for _, n in vtt_fcu_by_side["E"]}
            n_nids = {n for _, n in vtt_fcu_by_side["N"]} | {
                bga.ball_grid[rc].net_id
                for rc in signal_rcs
                if board.ddr_groups.get(bga.ball_grid[rc].net_id).signal_class.value == "DDR_RST"
            }
            for side_nids, sw, extra_blk in (
                (n_nids, {"N": -100, "S": 200, "W": 200, "E": 200}, we_block),
                (w_nids, {"W": -100, "N": 200, "S": 200, "E": 200}, alley_strict),
                (e_nids, {"E": -100, "N": 200, "S": 200, "W": 200}, alley_strict),
            ):
                starts_s = {
                    rc: (2 * rc[0], 2 * rc[1])
                    for rc in signal_rcs
                    if bga.ball_grid[rc].net_id in side_nids and rc not in l1_paths
                }
                if not starts_s:
                    continue
                p_s = _solve_layer_mcmf(
                    starts_s,
                    base_obs | extra_blk | used_l1,
                    r_min,
                    r_max,
                    c_min,
                    c_max,
                    blocked_edges=eff_edges,
                    side_weights=sw,
                )
                l1_paths.update(p_s)
                for pts in p_s.values():
                    used_l1.update(pts[1:])

            # Stage 3: Dual-port center-alley N/S trunk exits for interior F.Cu VTT nets +
            # primary S/N alley exits for any F.Cu VTT balls blocked on E/W (e.g. CAS_B/RAS_B)!
            unplaced_fcu_vtt = {
                rc
                for rc in signal_rcs
                if bga.ball_grid[rc].net_id in (w_nids | e_nids | n_nids) and rc not in l1_paths
            }
            p2_targets = {
                rc: (2 * rc[0], 2 * rc[1])
                for rc in signal_rcs
                if (bga.ball_grid[rc].net_id in interior_vtt_nids or rc in unplaced_fcu_vtt)
            }
            if p2_targets:
                p2 = _solve_layer_mcmf(
                    p2_targets,
                    base_obs | we_block | used_l1,
                    r_min,
                    r_max,
                    c_min,
                    c_max,
                    blocked_edges=eff_edges,
                    side_weights={"N": -20, "S": -10, "W": 500, "E": 500},
                )
                for rc, pts in p2.items():
                    if rc in l1_paths:
                        secondary_l1_paths[rc] = pts
                    else:
                        l1_paths[rc] = pts
                    used_l1.update(pts[1:])

            # Stage 4: Remaining non-B.Cu-VTT signals (DRST_B + Byte 0/1 DQ/DM):
            # Iteratively promote any unescaped L1 pin to L4 while reserving L4 dogbone
            # interstitials BEFORE L1 routing so EVERY remaining pin gets a valid L1 or L4 escape!
            fixed_u3_l1_paths = dict(l1_paths)
            fixed_u3_used = set(used_l1)
            rem_l1_set = {
                rc
                for rc in signal_rcs
                if rc not in fixed_u3_l1_paths and bga.ball_grid[rc].net_id not in bcu_vtt_nids
            }
            rem_l4_set: Set[Tuple[int, int]] = set()
            # Start deep non-outer/non-alley DQ/DM pins on L4
            for rc in list(rem_l1_set):
                sc = board.ddr_groups.get(bga.ball_grid[rc].net_id).signal_class.value
                ring_d = min(rc[0], bga.num_rows - 1 - rc[0], rc[1], bga.num_cols - 1 - rc[1])
                if sc not in ("DDR_RST", "DDR_DQS") and ring_d >= 2 and rc not in analysis.center_alley_adjacent:
                    rem_l1_set.remove(rc)
                    rem_l4_set.add(rc)

            rem_dogs_final: Dict[Tuple[int, int], DogboneCandidate] = {}
            for _rem_round in range(6):
                cur_rem_dogs = _assign_dogbones(
                    sorted(rem_l4_set),
                    analysis,
                    set(fixed_u3_l1_paths.keys()) | rem_l1_set,
                    existing_via_cells=existing_via_cells | pre_dog_cells,
                    blocked_via_cells=fixed_u3_used | pre_dog_cells | static_l4_nodes | static_via_nodes,
                    forbidden_quads=None,
                )
                rem_dog_cells = {c.grid_via_rc for c in cur_rem_dogs.values()}
                rem_stub_e: Set[Tuple[Tuple[int, int], Tuple[int, int]]] = set()
                for rc, cand in cur_rem_dogs.items():
                    b_rc, v_rc = (2 * rc[0], 2 * rc[1]), cand.grid_via_rc
                    o1, o2 = (b_rc[0], v_rc[1]), (v_rc[0], b_rc[1])
                    rem_stub_e.add((o1, o2))
                    rem_stub_e.add((o2, o1))
                rem_prios = {
                    rc: (
                        -2000
                        if board.ddr_groups.get(bga.ball_grid[rc].net_id).signal_class.value
                        in ("DDR_RST", "DDR_DQS")
                        else -100
                    )
                    for rc in rem_l1_set
                }
                p_rem = _solve_layer_mcmf(
                    {rc: (2 * rc[0], 2 * rc[1]) for rc in sorted(rem_l1_set)},
                    base_obs | fixed_u3_used | rem_dog_cells,
                    r_min,
                    r_max,
                    c_min,
                    c_max,
                    blocked_edges=eff_edges | rem_stub_e,
                    pin_priorities=rem_prios,
                )
                failed_rem = [rc for rc in rem_l1_set if rc not in p_rem]
                rem_dogs_final = cur_rem_dogs
                if not failed_rem:
                    l1_paths = {**fixed_u3_l1_paths, **p_rem}
                    used_l1 = fixed_u3_used | {pt for pts in p_rem.values() for pt in pts[1:]}
                    break
                promoted = False
                for rc in failed_rem:
                    if any(c.valid for c in analysis.dogbone_candidates.get(rc, [])):
                        rem_l1_set.remove(rc)
                        rem_l4_set.add(rc)
                        promoted = True
                if not promoted:
                    l1_paths = {**fixed_u3_l1_paths, **p_rem}
                    used_l1 = fixed_u3_used | {pt for pts in p_rem.values() for pt in pts[1:]}
                    break
            else:
                l1_paths = {**fixed_u3_l1_paths, **p_rem}
                used_l1 = fixed_u3_used | {pt for pts in p_rem.values() for pt in pts[1:]}

            # Stage 5: L4 dogbones for ALL B.Cu-VTT nets (pre-assigned!) + remaining DQ/DM,
            # strictly avoiding all L1 path cells & crossed diagonal L1 edges (0 F.Cu shorts!)
            l1_pins = set(l1_paths.keys())
            l4_pins = {rc for rc in signal_rcs if rc not in l1_pins}
            u3_blocked_via_cells = set(used_l1)
            u3_blocked_l1_edges: Set[Tuple[Tuple[int, int], Tuple[int, int]]] = set()
            for pts in list(l1_paths.values()) + list(secondary_l1_paths.values()):
                for a_rc, b_rc in zip(pts[:-1], pts[1:]):
                    u3_blocked_l1_edges.add((a_rc, b_rc))
                    u3_blocked_l1_edges.add((b_rc, a_rc))
    if not handled_dual_port_u3:
        u3_blocked_via_cells = set()
        u3_blocked_l1_edges = set()

    # Strongly prioritize keeping 3-chip shared ACC/CK/RST nets on F.Cu (0 vias)
    # on DRAM BGAs and large SoC BGAs so total vias across U1->U2->U3->VTT stay <= 2!
    # On large SoC BGAs, give highest L1 priority to ACC nets sitting in the top rows
    # of the first DRAM (which exit DRAM North and benefit most from a 2-via B.Cu bridge).
    l1_pin_priorities: Dict[Tuple[int, int], int] = {}
    if not handled_dual_port_u3 and (is_dram_bga or allow_deep_soc_acc):
        dram_top_nets: Set[int] = set()
        if allow_deep_soc_acc:
            dram_refs = [r for r in cfg.topology.addr_cmd_ctrl_clock.dram_order if r in board.bgas]
            if dram_refs:
                d0 = board.bgas[dram_refs[0]]
                for pad in d0.ball_grid.values():
                    if pad.net_id in ddr_ids and pad.pos.y < d0.center.y - 2.0:
                        dram_top_nets.add(pad.net_id)
        for rc in signal_rcs:
            nid_rc = bga.ball_grid[rc].net_id
            sc = board.ddr_groups.get(nid_rc).signal_class.value
            if sc in ("DDR_CK", "DDR_ACC", "DDR_RST"):
                if allow_deep_soc_acc:
                    l1_pin_priorities[rc] = -1600 if nid_rc in dram_top_nets else -700
                else:
                    l1_pin_priorities[rc] = -600

    # Iterative promotion: any pin unable to escape on L1 promotes to L4 (with dogbone via)
    for _round in range(0 if handled_dual_port_u3 else 6):
        _sync_diff_pair_layers()
        dogbones = _assign_dogbones(
            sorted(l4_pins), analysis, l1_pins, existing_via_cells=existing_via_cells
        )
        dogbone_half = {cand.grid_via_rc for cand in dogbones.values()}

        # Also block F.Cu edges crossing our own new DDR L1 dogbone stubs
        l1_stub_edges: Set[Tuple[Tuple[int, int], Tuple[int, int]]] = set()
        for rc, cand in dogbones.items():
            b_rc = (2 * rc[0], 2 * rc[1])
            v_rc = cand.grid_via_rc
            # Opposite diagonal inside the same 1x1 half-pitch square crosses the stub
            o1 = (b_rc[0], v_rc[1])
            o2 = (v_rc[0], b_rc[1])
            l1_stub_edges.add((o1, o2))
            l1_stub_edges.add((o2, o1))

        base_l1_blocked = all_ball_half | dogbone_half | static_via_nodes | static_l1_nodes
        eff_l1_blocked_edges = static_l1_edges | l1_stub_edges

        # Pre-assign outer-ring adjacent differential pairs (CK_P/N, DQS_P/N) on L1 so both
        # legs exit side-by-side on the SAME BGA face with no SE trace squeezed between them.
        fixed_l1_paths: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
        fixed_l1_cells: Set[Tuple[int, int]] = set()
        seen_dp: Set[Tuple[int, int]] = set()
        for rc in sorted(l1_pins):
            if rc in seen_dp:
                continue
            spec = board.ddr_groups.get(bga.ball_grid[rc].net_id)
            if spec.diff_partner_net_id is None or spec.diff_partner_net_id not in net_to_rc:
                continue
            prc = net_to_rc[spec.diff_partner_net_id]
            if prc not in l1_pins:
                continue
            seen_dp.add(rc)
            seen_dp.add(prc)
            r1, c1 = rc
            r2, c2 = prc
            # Check if both balls share an outer BGA face and are adjacent
            face_step: Optional[Tuple[int, int]] = None
            if c1 == c2 == bga.num_cols - 1 and abs(r1 - r2) == 1:
                face_step = (0, 1)
            elif c1 == c2 == 0 and abs(r1 - r2) == 1:
                face_step = (0, -1)
            elif r1 == r2 == 0 and abs(c1 - c2) == 1:
                face_step = (-1, 0)
            elif r1 == r2 == bga.num_rows - 1 and abs(c1 - c2) == 1:
                face_step = (1, 0)
            if face_step is not None:
                b1, b2 = (2 * r1, 2 * c1), (2 * r2, 2 * c2)
                # Walk straight out to the actual collar perimeter (r_min/r_max/c_min/c_max)
                p1_list = [b1]
                p2_list = [b2]
                extra_cells: Set[Tuple[int, int]] = set()
                cur1, cur2 = b1, b2
                ok_dp = True
                for _step in range(4):
                    if (
                        cur1[0] in (r_min, r_max) or cur1[1] in (c_min, c_max)
                    ) and (
                        cur2[0] in (r_min, r_max) or cur2[1] in (c_min, c_max)
                    ):
                        break
                    nxt1 = (cur1[0] + face_step[0], cur1[1] + face_step[1])
                    nxt2 = (cur2[0] + face_step[0], cur2[1] + face_step[1])
                    mid_e = ((nxt1[0] + nxt2[0]) // 2, (nxt1[1] + nxt2[1]) // 2)
                    if (
                        nxt1 in base_l1_blocked
                        or nxt2 in base_l1_blocked
                        or (cur1, nxt1) in eff_l1_blocked_edges
                        or (cur2, nxt2) in eff_l1_blocked_edges
                    ):
                        ok_dp = False
                        break
                    p1_list.append(nxt1)
                    p2_list.append(nxt2)
                    extra_cells.update({nxt1, nxt2, mid_e})
                    cur1, cur2 = nxt1, nxt2
                if ok_dp and len(p1_list) > 1:
                    fixed_l1_paths[rc] = p1_list
                    fixed_l1_paths[prc] = p2_list
                    fixed_l1_cells.update(extra_cells)
                    continue

            # Also pair ring-1 adjacent diff pairs (e.g. U1 CK_P/N, DQS0/1/2 at r=1) straight out
            # between outer-ring balls so both legs exit side-by-side (0.80mm-1.60mm apart)
            if r1 == r2 == 1 and abs(c1 - c2) == 1:
                rc_lo, rc_hi = (rc, prc) if c1 < c2 else (prc, rc)
                c_lo, c_hi = rc_lo[1], rc_hi[1]
                b_lo, b_hi = (2, 2 * c_lo), (2, 2 * c_hi)
                # Try shifted channels: (+1,+1), (-1,-1), or straddling (-1,+1) if center blocked
                for d_lo, d_hi in ((1, 1), (-1, -1), (-1, 1)):
                    gc_lo, gc_hi = 2 * c_lo + d_lo, 2 * c_hi + d_hi
                    if not (c_min <= gc_lo <= c_max and c_min <= gc_hi <= c_max):
                        continue
                    p_lo = [b_lo, (1, gc_lo), (0, gc_lo)]
                    p_hi = [b_hi, (1, gc_hi), (0, gc_hi)]
                    for rr in range(-1, r_min - 1, -1):
                        p_lo.append((rr, gc_lo))
                        p_hi.append((rr, gc_hi))
                    all_c = set(p_lo[1:]) | set(p_hi[1:])
                    edges_ok = all(
                        (a, b_) not in eff_l1_blocked_edges
                        for plist in (p_lo, p_hi)
                        for a, b_ in zip(plist[:-1], plist[1:])
                    )
                    if edges_ok and not (all_c & (base_l1_blocked | fixed_l1_cells)):
                        fixed_l1_paths[rc_lo] = p_lo
                        fixed_l1_paths[rc_hi] = p_hi
                        fixed_l1_cells.update(all_c)
                        break
                continue

            # Also pair center-alley adjacent diff pairs (e.g. Micron U2/U3 CK_P/N J7/K7)
            # side-by-side (0.40mm apart) straight out the top of the 2.40mm center alley!
            if (
                rc in analysis.center_alley_adjacent
                and prc in analysis.center_alley_adjacent
                and c1 == c2
                and abs(r1 - r2) == 1
            ):
                # Determine alley direction (+1 if empty interior is to the right, else -1)
                alley_dir = 1 if (r1, c1 + 1) in analysis.empty_interior_slots else (
                    -1 if (r1, c1 - 1) in analysis.empty_interior_slots else 0
                )
                if alley_dir != 0:
                    # Exit top if in top half, else bottom; leading ball takes c_inner
                    # so the trailing ball steps past it into c_outer without crossing!
                    top_rc, bot_rc = (rc, prc) if r1 < r2 else (prc, rc)
                    exit_up = (r1 + r2) < bga.num_rows
                    lead_rc, trail_rc = (top_rc, bot_rc) if exit_up else (bot_rc, top_rc)
                    lr, lc = lead_rc
                    tr_, tc_ = trail_rc
                    # Use center of the 2.40mm alley (offset +3/+4) so the alley-adjacent
                    # column (+2, e.g. gc=6) stays completely open for neighboring ACC balls (L7)!
                    c_inner = 2 * lc + 3 * alley_dir
                    c_outer = 2 * tc_ + 4 * alley_dir
                    p_lead = [
                        (2 * lr, 2 * lc),
                        (2 * lr, 2 * lc + alley_dir),
                        (2 * lr, 2 * lc + 2 * alley_dir),
                        (2 * lr, c_inner),
                    ] + [
                        (rr, c_inner) for rr in (
                            range(2 * lr - 1, r_min - 1, -1) if exit_up else range(2 * lr + 1, r_max + 1)
                        )
                    ]
                    p_trail = [
                        (2 * tr_, 2 * tc_),
                        (2 * tr_, 2 * tc_ + alley_dir),
                        (2 * tr_, 2 * tc_ + 2 * alley_dir),
                        (2 * tr_, c_inner),
                        (2 * tr_, c_outer),
                    ] + [
                        (rr, c_outer) for rr in (
                            range(2 * tr_ - 1, r_min - 1, -1) if exit_up else range(2 * tr_ + 1, r_max + 1)
                        )
                    ]
                    all_c = set(p_lead[1:]) | set(p_trail[1:])
                    edges_ok = all(
                        (a, b_) not in eff_l1_blocked_edges
                        for plist in (p_lead, p_trail)
                        for a, b_ in zip(plist[:-1], plist[1:])
                    )
                    if edges_ok and not (all_c & (base_l1_blocked | fixed_l1_cells)):
                        fixed_l1_paths[lead_rc] = p_lead
                        fixed_l1_paths[trail_rc] = p_trail
                        fixed_l1_cells.update(all_c)

        # L1 blocks all balls + all dogbone via locations + existing obstacles + reserved DP exits
        l1_blocked = base_l1_blocked | fixed_l1_cells
        l1_starts = {
            rc: (2 * rc[0], 2 * rc[1]) for rc in sorted(l1_pins) if rc not in fixed_l1_paths
        }
        l1_paths = dict(fixed_l1_paths)
        l1_paths.update(
            _solve_layer_mcmf(
                l1_starts,
                l1_blocked,
                r_min,
                r_max,
                c_min,
                c_max,
                allow_start_diagonals=True,
                preferred_side_vec=preferred_side_vec,
                blocked_edges=eff_l1_blocked_edges,
                pin_priorities=l1_pin_priorities,
                side_weights=side_weights,
            )
        )

        failed_l1 = [rc for rc in l1_pins if rc not in l1_paths]
        if not failed_l1:
            break
        # Promote unescaped L1 pins to L4 if they have a valid dogbone candidate
        promoted_any = False
        for rc in failed_l1:
            if any(c.valid for c in analysis.dogbone_candidates.get(rc, [])):
                l1_pins.remove(rc)
                l4_pins.add(rc)
                promoted_any = True
        _sync_diff_pair_layers()
        if not promoted_any:
            break

    # Final dogbone & L4 MCMF pass with automatic dogbone-quadrant retry for trapped L4 pins.
    # On dual-port U3, all B.Cu-VTT nets (FB + CK) get dual L4 ports from the SAME B.Cu dogbone via:
    #   - primary port exiting NORTH (y=12.8) straight to B.Cu R_VTT18..26 (y=8.91, 0 crossings!)
    #   - secondary port exiting WEST (x=44.4) straight into the open B.Cu inter-DRAM corridor!
    forbidden_quads: Dict[Tuple[int, int], Set[Tuple[int, int]]] = {}
    best_dogbones: Dict[Tuple[int, int], DogboneCandidate] = {}
    best_l4_paths: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
    best_sec_l4_paths: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
    for _l4_try in range(4):
        if handled_dual_port_u3:
            if _l4_try == 0 and rem_dogs_final and all(
                rc in pre_bcu_dogs or rc in rem_dogs_final for rc in l4_pins
            ):
                dogbones = {**pre_bcu_dogs, **rem_dogs_final}
            else:
                rem_l4 = sorted(rc for rc in l4_pins if rc not in pre_bcu_dogs or rc in forbidden_quads)
                kept_pre = {rc: c for rc, c in pre_bcu_dogs.items() if rc not in forbidden_quads}
                kept_pre_cells = {c.grid_via_rc for c in kept_pre.values()}
                rem_dogs = _assign_dogbones(
                    rem_l4,
                    analysis,
                    l1_pins,
                    existing_via_cells=existing_via_cells | kept_pre_cells,
                    blocked_via_cells=u3_blocked_via_cells | kept_pre_cells | static_l4_nodes | static_via_nodes,
                    blocked_l1_edges=u3_blocked_l1_edges,
                    forbidden_quads=forbidden_quads,
                )
                dogbones = {**kept_pre, **rem_dogs}
        else:
            dogbones = _assign_dogbones(
                sorted(l4_pins),
                analysis,
                l1_pins,
                existing_via_cells=existing_via_cells,
                blocked_via_cells=u3_blocked_via_cells,
                blocked_l1_edges=u3_blocked_l1_edges,
                forbidden_quads=forbidden_quads,
            )
        dogbone_half = {cand.grid_via_rc for cand in dogbones.values()}
        l4_starts = {rc: dogbones[rc].grid_via_rc for rc in sorted(dogbones.keys())}
        l4_blocked = dogbone_half | static_via_nodes | static_l4_nodes
        cur_sec_l4_paths: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
        if handled_dual_port_u3 and bcu_vtt_nids:
            bcu_l4_starts = {
                rc: vrc
                for rc, vrc in l4_starts.items()
                if bga.ball_grid[rc].net_id in bcu_vtt_nids
            }
            other_l4_starts = {
                rc: vrc for rc, vrc in l4_starts.items() if rc not in bcu_l4_starts
            }
            # 1) Primary B.Cu-VTT exits -> strictly EAST (straight to B.Cu R_VTT18..26 at x=55.79!)
            # Keep r <= 15 (top ACC/CK half, y <= 19.2) so bottom-half Byte 0/1 DQ/DM pins (e.g. U3.H8 y=19.6) stay 100% open!
            # Give CK_P/N highest priority so J7/K7 claim y=18.0/18.8 straight east before BA1 drops down!
            bcu_row_cap = 15
            non_east_perim = (
                {(r_min, c) for c in range(c_min, c_max)}
                | {(r, c_min) for r in range(r_min, r_max + 1)}
                | {(r_max, c) for c in range(c_min, c_max)}
                | {(r, c) for r in range(bcu_row_cap + 1, r_max + 1) for c in range(c_min, c_max + 1)}
            )
            bcu_prios = {
                rc: (
                    -600
                    if board.ddr_groups.get(bga.ball_grid[rc].net_id).signal_class.value == "DDR_CK"
                    else -100
                )
                for rc in bcu_l4_starts
            }
            p_bcu_e = _solve_layer_mcmf(
                bcu_l4_starts,
                l4_blocked | non_east_perim,
                r_min,
                r_max,
                c_min,
                c_max,
                allow_start_diagonals=True,
                blocked_edges=static_l4_edges,
                side_weights={"E": -80, "W": 500, "N": 500, "S": 500},
                pin_priorities=bcu_prios,
            )
            used_l4_bcu = {pt for pts in p_bcu_e.values() for pt in pts[1:]}
            # 2) Remaining primary L4 pins (Byte 0/1 DQ/DM) BEFORE any uncapped retry -> 169/169!
            p_other = _solve_layer_mcmf(
                other_l4_starts,
                l4_blocked | used_l4_bcu,
                r_min,
                r_max,
                c_min,
                c_max,
                allow_start_diagonals=True,
                preferred_side_vec=preferred_side_vec,
                blocked_edges=static_l4_edges,
            )
            used_l4_all = used_l4_bcu | {pt for pts in p_other.values() for pt in pts[1:]}
            # Retry any unplaced B.Cu-VTT primary pin cleanly around p_other
            if len(p_bcu_e) < len(bcu_l4_starts):
                rem_bcu_e = {rc: vrc for rc, vrc in bcu_l4_starts.items() if rc not in p_bcu_e}
                p_bcu_e2 = _solve_layer_mcmf(
                    rem_bcu_e,
                    l4_blocked | used_l4_all,
                    r_min,
                    r_max,
                    c_min,
                    c_max,
                    allow_start_diagonals=True,
                    blocked_edges=static_l4_edges,
                    side_weights={"E": -80, "N": 50, "W": 500, "S": 500},
                )
                p_bcu_e.update(p_bcu_e2)
                used_l4_all.update(pt for pts in p_bcu_e2.values() for pt in pts[1:])
            # 3) Secondary B.Cu-VTT trunk ports for ALL 9 FB+CK nets -> WEST or NORTH (both 100% open on B.Cu!)
            # Prioritize CK_P/N strictly WEST so CK enters U3 coupled from the inter-DRAM B.Cu corridor!
            non_wn_perim = (
                {(r, c_max) for r in range(r_min + 1, r_max + 1)}
                | {(r_max, c) for c in range(c_min + 1, c_max + 1)}
            )
            p_bcu_w = _solve_layer_mcmf(
                bcu_l4_starts,
                l4_blocked | used_l4_all | non_wn_perim,
                r_min,
                r_max,
                c_min,
                c_max,
                allow_start_diagonals=True,
                blocked_edges=static_l4_edges,
                side_weights={"W": -80, "N": -40, "S": 500, "E": 500},
                pin_priorities={
                    rc: (
                        -500
                        if board.ddr_groups.get(bga.ball_grid[rc].net_id).signal_class.value == "DDR_CK"
                        else -100
                    )
                    for rc in bcu_l4_starts
                },
            )
            cur_sec_l4_paths.update(p_bcu_w)
            l4_paths = {**p_bcu_e, **p_other}
        else:
            l4_paths = _solve_layer_mcmf(
                l4_starts,
                l4_blocked,
                r_min,
                r_max,
                c_min,
                c_max,
                allow_start_diagonals=True,
                preferred_side_vec=preferred_side_vec,
                blocked_edges=static_l4_edges,
            )
        if len(l4_paths) >= len(best_l4_paths):
            best_dogbones = dogbones
            best_l4_paths = l4_paths
            best_sec_l4_paths = cur_sec_l4_paths
        failed_l4 = [rc for rc in l4_starts if rc not in l4_paths]
        if not failed_l4:
            break
        progressed = False
        for rc in failed_l4:
            cur_q = dogbones[rc].quadrant
            alt_exists = any(
                c.valid and c.quadrant != cur_q and c.quadrant not in forbidden_quads.get(rc, set())
                for c in analysis.dogbone_candidates.get(rc, [])
            )
            if alt_exists:
                forbidden_quads.setdefault(rc, set()).add(cur_q)
                progressed = True
        if not progressed:
            break
    dogbones = best_dogbones
    l4_paths = best_l4_paths
    secondary_l4_paths = best_sec_l4_paths

    # Convert grid paths into exact world coordinates, chamfered TraceSegments, and Vias
    via_pad = cfg.via_rules.signal_via.pad_mm
    via_drill = cfg.via_rules.signal_via.drill_mm

    plan = EscapePlan()
    for rc in signal_rcs:
        pad = bga.ball_grid[rc]
        key = (bga_ref, pad.number)
        if rc in l1_paths:
            raw_pts = [_to_world(grc) for grc in l1_paths[rc]]
            raw_pts[0] = pad.pos
            eff_chamfer = 0.05 if bga.is_tight_pad else 0.10
            pts = _chamfer_polyline(raw_pts, chamfer_mm=eff_chamfer)
            segs = _polyline_to_segments(pts, pad.net_id, "F.Cu", neck_w)
            ep = EscapedPin(
                net_id=pad.net_id,
                net_name=pad.net_name,
                footprint_ref=bga_ref,
                pad_number=pad.number,
                layer="F.Cu",
                pad_pos=pad.pos,
                exit_pos=pts[-1],
                via=None,
                segments=segs,
            )
            plan.escaped_pins[key] = ep
            plan.all_segments.extend(segs)
            plan.l1_count += 1
            if rc in secondary_l1_paths:
                sec_raw = [_to_world(grc) for grc in secondary_l1_paths[rc]]
                sec_raw[0] = pad.pos
                sec_pts = _chamfer_polyline(sec_raw, chamfer_mm=eff_chamfer)
                sec_segs = _polyline_to_segments(sec_pts, pad.net_id, "F.Cu", neck_w)
                plan.secondary_ports[key] = EscapedPin(
                    net_id=pad.net_id,
                    net_name=pad.net_name,
                    footprint_ref=bga_ref,
                    pad_number=pad.number,
                    layer="F.Cu",
                    pad_pos=pad.pos,
                    exit_pos=sec_pts[-1],
                    via=None,
                    segments=sec_segs,
                )
                plan.all_segments.extend(sec_segs)
        elif rc in l4_paths and rc in dogbones:
            cand = dogbones[rc]
            via = Via(
                net_id=pad.net_id,
                pos=cand.via_pos,
                pad_mm=via_pad,
                drill_mm=via_drill,
                layers=("F.Cu", "B.Cu"),
                role="dogbone",
            )
            # L1 dogbone stub from BGA ball -> dogbone via
            stub_segs = _polyline_to_segments([pad.pos, cand.via_pos], pad.net_id, "F.Cu", neck_w)
            # L4 escape segments from dogbone via -> collar perimeter
            raw_l4 = [_to_world(grc) for grc in l4_paths[rc]]
            raw_l4[0] = cand.via_pos
            pts_l4 = _chamfer_polyline(raw_l4, chamfer_mm=0.10)
            l4_segs = _polyline_to_segments(pts_l4, pad.net_id, "B.Cu", neck_w)
            ep = EscapedPin(
                net_id=pad.net_id,
                net_name=pad.net_name,
                footprint_ref=bga_ref,
                pad_number=pad.number,
                layer="B.Cu",
                pad_pos=pad.pos,
                exit_pos=pts_l4[-1],
                via=via,
                segments=stub_segs + l4_segs,
            )
            plan.escaped_pins[key] = ep
            plan.all_segments.extend(stub_segs)
            plan.all_segments.extend(l4_segs)
            plan.all_vias.append(via)
            plan.l4_count += 1
            if rc in secondary_l4_paths:
                sec_raw_l4 = [_to_world(grc) for grc in secondary_l4_paths[rc]]
                sec_raw_l4[0] = cand.via_pos
                sec_pts_l4 = _chamfer_polyline(sec_raw_l4, chamfer_mm=0.10)
                sec_segs_l4 = _polyline_to_segments(sec_pts_l4, pad.net_id, "B.Cu", neck_w)
                plan.secondary_ports[key] = EscapedPin(
                    net_id=pad.net_id,
                    net_name=pad.net_name,
                    footprint_ref=bga_ref,
                    pad_number=pad.number,
                    layer="B.Cu",
                    pad_pos=pad.pos,
                    exit_pos=sec_pts_l4[-1],
                    via=None,
                    segments=sec_segs_l4,
                )
                plan.all_segments.extend(sec_segs_l4)
        else:
            plan.unrouted_pins.append(key)

    # On full-size / tight-pad BGAs (e.g. 96-ball Micron FBGA-96 center alley or 400-ball
    # Xilinx CLG400), promote escape segments to nominal impedance width wherever they clear
    # all nearby pads, vias, and neighbor segments by >= min_clr so neckdown length <= 7.5mm.
    if bga.is_tight_pad or len(bga.ball_grid) >= 90:
        _promote_clear_escape_widths(
            plan,
            board,
            bga,
            cfg,
            existing_vias=existing_vias,
            existing_fcu_segs=existing_fcu_segs,
            existing_bcu_segs=existing_bcu_segs,
        )

    return plan


def _promote_clear_escape_widths(
    plan: EscapePlan,
    board: BoardModel,
    bga: BGAInfo,
    cfg: RouterConfig,
    *,
    existing_vias: Sequence[Via],
    existing_fcu_segs: Sequence[TraceSegment],
    existing_bcu_segs: Sequence[TraceSegment],
) -> None:
    """Widen escape segments to nominal width whenever full min_clr holds against all neighbors."""
    min_clr = bga.effective_neckdown_clearance(cfg)
    margin = 0.004

    # Collect obstacle geometries per layer
    pad_obs: List[Tuple[int, float, Point]] = [
        (pad.net_id, 0.5 * max(pad.size_mm), Point(pad.pos.x, pad.pos.y))
        for pad in bga.ball_grid.values()
    ]
    all_vias = list(existing_vias) + list(plan.all_vias)
    via_obs: List[Tuple[int, float, Point]] = [
        (v.net_id, 0.5 * v.pad_mm, Point(v.pos.x, v.pos.y)) for v in all_vias
    ]
    static_by_lyr: Dict[str, List[Tuple[int, float, LineString]]] = {
        "F.Cu": [
            (s.net_id, 0.5 * s.width_mm, LineString([s.start.as_tuple(), s.end.as_tuple()]))
            for s in existing_fcu_segs
        ],
        "B.Cu": [
            (s.net_id, 0.5 * s.width_mm, LineString([s.start.as_tuple(), s.end.as_tuple()]))
            for s in existing_bcu_segs
        ],
    }

    # Precompute target nominal width and geometry for each escaped segment
    def _nom_w(net_id: int, layer: str) -> float:
        spec = board.ddr_groups.get(net_id)
        return cfg.diff_width(layer) if spec.signal_class.is_differential else cfg.se_width(layer)

    def _subdivide_seg(seg: TraceSegment, max_step: float = 0.40) -> List[TraceSegment]:
        L = seg.length_mm
        if L <= max_step + 1e-4:
            return [seg]
        n = int(math.ceil(L / max_step))
        out: List[TraceSegment] = []
        for i in range(n):
            t0 = i / n
            t1 = (i + 1) / n
            p0 = Point2D(
                round(seg.start.x + t0 * (seg.end.x - seg.start.x), 5),
                round(seg.start.y + t0 * (seg.end.y - seg.start.y), 5),
            )
            p1 = Point2D(
                round(seg.start.x + t1 * (seg.end.x - seg.start.x), 5),
                round(seg.start.y + t1 * (seg.end.y - seg.start.y), 5),
            )
            out.append(
                TraceSegment(
                    net_id=seg.net_id,
                    layer=seg.layer,
                    start=p0,
                    end=p1,
                    width_mm=seg.width_mm,
                    uuid=None,
                    is_neckdown=seg.is_neckdown,
                    is_meander=seg.is_meander,
                )
            )
        return out

    # Subdivide long neckdown segments into <= 0.40mm pieces so only the exact pad-pinch
    # stays necked down while open corridors widen to nominal width; then re-merge collinear runs.
    sub_map: Dict[int, List[TraceSegment]] = {}
    expanded_segs: List[TraceSegment] = []
    for seg in plan.all_segments:
        nom_w = _nom_w(seg.net_id, seg.layer)
        pieces = _subdivide_seg(seg, 0.20) if (seg.width_mm + 1e-4 < nom_w and seg.length_mm > 0.35) else [seg]
        sub_map[id(seg)] = pieces
        expanded_segs.extend(pieces)

    seg_records: List[Tuple[TraceSegment, float, LineString]] = [
        (s, _nom_w(s.net_id, s.layer), LineString([s.start.as_tuple(), s.end.as_tuple()]))
        for s in expanded_segs
    ]
    by_lyr: Dict[str, List[Tuple[TraceSegment, float, LineString]]] = {"F.Cu": [], "B.Cu": []}
    for rec in seg_records:
        by_lyr.setdefault(rec[0].layer, []).append(rec)

    promoted_map: Dict[int, TraceSegment] = {}
    for layer, recs in by_lyr.items():
        stat_lines = static_by_lyr.get(layer, ())
        for seg, nom_w, line in recs:
            if seg.width_mm + 1e-4 >= nom_w:
                continue
            half_w = 0.5 * nom_w
            ok = True
            # Check F.Cu pads
            if layer == "F.Cu":
                for pnid, prad, ppt in pad_obs:
                    if pnid != seg.net_id and line.distance(ppt) < (prad + half_w + min_clr + margin):
                        ok = False
                        break
            if not ok:
                continue
            # Check all vias (both layers)
            for vnid, vrad, vpt in via_obs:
                if vnid != seg.net_id and line.distance(vpt) < (vrad + half_w + min_clr + margin):
                    ok = False
                    break
            if not ok:
                continue
            # Check pre-existing non-DDR segments
            for snid, shw, sline in stat_lines:
                if snid != seg.net_id and line.distance(sline) < (shw + half_w + min_clr + margin):
                    ok = False
                    break
            if not ok:
                continue
            # Check other escaped segments (conservatively assume neighbor may also widen to its nom_w)
            for oseg, onom_w, oline in recs:
                if oseg.net_id == seg.net_id:
                    continue
                ohw = 0.5 * max(oseg.width_mm, onom_w)
                if line.distance(oline) < (ohw + half_w + min_clr + margin):
                    ok = False
                    break
            if ok:
                promoted_map[id(seg)] = TraceSegment(
                    net_id=seg.net_id,
                    layer=seg.layer,
                    start=seg.start,
                    end=seg.end,
                    width_mm=nom_w,
                    uuid=seg.uuid,
                    is_neckdown=False,
                    is_meander=seg.is_meander,
                )

    def _merge_collinear(pieces: List[TraceSegment]) -> List[TraceSegment]:
        if len(pieces) <= 1:
            return pieces
        merged: List[TraceSegment] = [pieces[0]]
        for cur in pieces[1:]:
            prev = merged[-1]
            if (
                prev.net_id == cur.net_id
                and prev.layer == cur.layer
                and abs(prev.width_mm - cur.width_mm) < 1e-5
                and prev.end.distance_to(cur.start) < 1e-4
            ):
                # Same direction (collinear sub-segments of original segment)
                merged[-1] = TraceSegment(
                    net_id=prev.net_id,
                    layer=prev.layer,
                    start=prev.start,
                    end=cur.end,
                    width_mm=prev.width_mm,
                    uuid=None,
                    is_neckdown=prev.is_neckdown,
                    is_meander=prev.is_meander,
                )
            else:
                merged.append(cur)
        return merged

    if promoted_map:
        new_all: List[TraceSegment] = []
        for orig_s in plan.all_segments:
            pcs = [promoted_map.get(id(p), p) for p in sub_map[id(orig_s)]]
            new_all.extend(_merge_collinear(pcs))
        plan.all_segments = new_all
        for ep in plan.escaped_pins.values():
            new_ep: List[TraceSegment] = []
            for orig_s in ep.segments:
                pcs = [promoted_map.get(id(p), p) for p in sub_map[id(orig_s)]]
                new_ep.extend(_merge_collinear(pcs))
            ep.segments = new_ep
        for ep in plan.secondary_ports.values():
            new_ep = []
            for orig_s in ep.segments:
                pcs = [promoted_map.get(id(p), p) for p in sub_map[id(orig_s)]]
                new_ep.extend(_merge_collinear(pcs))
            ep.segments = new_ep

    return None


def escape_all_bgas(
    board: BoardModel,
    config: Optional[RouterConfig] = None,
    *,
    target_net_ids: Optional[Set[int]] = None,
) -> EscapePlan:
    """Escape DDR signal pins across every BGA (SoC + DRAMs) in the board."""
    cfg = config if config is not None else RouterConfig()
    src_ref = cfg.topology.addr_cmd_ctrl_clock.source_ref
    dram_refs = [r for r in cfg.topology.addr_cmd_ctrl_clock.dram_order if r in board.bgas]

    # Escape SoC (src_ref) first so DRAM escapes know which shared ACC/CK/RST nets
    # used a SoC B.Cu dogbone via (BF cohort) vs escaped on SoC F.Cu (FB cohort).
    bga_order = sorted(board.bgas.keys(), key=lambda r: (0 if r == src_ref else 1, r))
    bf_net_ids: Set[int] = set()

    combined = EscapePlan()
    for ref in bga_order:
        bga = board.bgas[ref]
        # Compute preferred exit direction toward facing peer(s)
        pref: Optional[Tuple[float, float]] = None
        if ref == src_ref and dram_refs:
            tx = sum(board.bgas[r].center.x for r in dram_refs) / len(dram_refs)
            ty = sum(board.bgas[r].center.y for r in dram_refs) / len(dram_refs)
            dx, dy = tx - bga.center.x, ty - bga.center.y
            norm = math.hypot(dx, dy) or 1.0
            pref = (dx / norm, dy / norm)
        elif ref in dram_refs and src_ref in board.bgas:
            dx = board.bgas[src_ref].center.x - bga.center.x
            dy = board.bgas[src_ref].center.y - bga.center.y
            norm = math.hypot(dx, dy) or 1.0
            pref = (dx / norm, dy / norm)

        sub = escape_bga(
            board,
            ref,
            cfg,
            target_net_ids=target_net_ids,
            preferred_side_vec=pref,
            side_weights=(
                {"N": -6, "E": -4, "W": 6, "S": 0}
                if (len(dram_refs) >= 2 and ref in (dram_refs[0], dram_refs[-1]) and (bga.is_tight_pad or len(bga.ball_grid) >= 90))
                else None
            ),
            bf_net_ids=bf_net_ids if (ref != src_ref and len(dram_refs) >= 2) else None,
            is_final_dram=(len(dram_refs) >= 2 and ref == dram_refs[-1]),
        )
        if ref == src_ref:
            for ep in sub.escaped_pins.values():
                if ep.layer == "B.Cu":
                    sc = board.ddr_groups.get(ep.net_id).signal_class.value
                    if sc in ("DDR_ACC", "DDR_CK", "DDR_RST"):
                        bf_net_ids.add(ep.net_id)
        combined.escaped_pins.update(sub.escaped_pins)
        combined.secondary_ports.update(sub.secondary_ports)
        combined.unrouted_pins.extend(sub.unrouted_pins)
        combined.all_segments.extend(sub.all_segments)
        combined.all_vias.extend(sub.all_vias)
        combined.l1_count += sub.l1_count
        combined.l4_count += sub.l4_count

    return combined
