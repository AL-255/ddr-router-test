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
        for cand in analysis.dogbone_candidates.get(rc, []):
            if not cand.valid or cand.quadrant in forb_q:
                continue
            via_node = ("V", cand.grid_via_rc)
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
            weight = 1000 + outward + 40 * adj_l1 + 120 * adj_pwr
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

    # Initial layer partition: outer rings (0, 1) and center-alley-adjacent -> L1; inner rings -> L4
    l1_pins: Set[Tuple[int, int]] = set()
    l4_pins: Set[Tuple[int, int]] = set()
    net_to_rc: Dict[int, Tuple[int, int]] = {bga.ball_grid[rc].net_id: rc for rc in signal_rcs}
    for rc in signal_rcs:
        depth = analysis.ring_depth.get(rc, 0)
        if depth <= 1 or rc in analysis.center_alley_adjacent:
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
    l4_paths: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
    dogbones: Dict[Tuple[int, int], DogboneCandidate] = {}

    # Identify pre-existing via half-pitch cells for dogbone spacing avoidance
    existing_via_cells: Set[Tuple[int, int]] = {
        (int(round((v.pos.y - min_y) / half_p)), int(round((v.pos.x - min_x) / half_p)))
        for v in existing_vias
    }
    # On DRAMs (non-source BGAs), strongly prioritize keeping 3-chip shared ACC/CK/RST
    # nets on F.Cu (0 vias) so total vias across U1->U2->U3->VTT remain <= 2!
    is_dram_bga = bga_ref != cfg.topology.addr_cmd_ctrl_clock.source_ref
    l1_pin_priorities: Dict[Tuple[int, int], int] = {}
    if is_dram_bga:
        for rc in signal_rcs:
            sc = board.ddr_groups.get(bga.ball_grid[rc].net_id).signal_class.value
            if sc in ("DDR_CK", "DDR_ACC", "DDR_RST"):
                l1_pin_priorities[rc] = -600

    # Iterative promotion: any pin unable to escape on L1 promotes to L4 (with dogbone via)
    for _round in range(6):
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

            # Also pair ring-1 adjacent diff pairs (e.g. U1 CK_P/N at r=1) straight out
            # between outer-ring balls so both legs exit side-by-side (0.80mm apart)
            if r1 == r2 == 1 and abs(c1 - c2) == 1:
                b1, b2 = (2 * r1, 2 * c1), (2 * r2, 2 * c2)
                c_lo, c_hi = min(c1, c2), max(c1, c2)
                # Diagonal step into half-pitch channels (1, 2*c_lo+1) & (1, 2*c_hi+1) or -1
                for dc_shift in (1, -1):
                    p1_list = [b1, (1, 2 * c1 + dc_shift), (0, 2 * c1 + dc_shift)]
                    p2_list = [b2, (1, 2 * c2 + dc_shift), (0, 2 * c2 + dc_shift)]
                    for rr in range(-1, r_min - 1, -1):
                        p1_list.append((rr, 2 * c1 + dc_shift))
                        p2_list.append((rr, 2 * c2 + dc_shift))
                    all_c = set(p1_list[1:]) | set(p2_list[1:])
                    edges_ok = all(
                        (a, b_) not in eff_l1_blocked_edges
                        for plist in (p1_list, p2_list)
                        for a, b_ in zip(plist[:-1], plist[1:])
                    )
                    if edges_ok and not (all_c & (base_l1_blocked | fixed_l1_cells)):
                        fixed_l1_paths[rc] = p1_list
                        fixed_l1_paths[prc] = p2_list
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

    # Final dogbone & L4 MCMF pass with automatic dogbone-quadrant retry for trapped L4 pins
    forbidden_quads: Dict[Tuple[int, int], Set[Tuple[int, int]]] = {}
    best_dogbones: Dict[Tuple[int, int], DogboneCandidate] = {}
    best_l4_paths: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
    for _l4_try in range(4):
        dogbones = _assign_dogbones(
            sorted(l4_pins),
            analysis,
            l1_pins,
            existing_via_cells=existing_via_cells,
            forbidden_quads=forbidden_quads,
        )
        dogbone_half = {cand.grid_via_rc for cand in dogbones.values()}
        l4_starts = {rc: dogbones[rc].grid_via_rc for rc in sorted(dogbones.keys())}
        l4_blocked = dogbone_half | static_via_nodes | static_l4_nodes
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
            pts = _chamfer_polyline(raw_pts, chamfer_mm=0.10)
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
        else:
            plan.unrouted_pins.append(key)

    return plan


def _spread_bga_face_exits(
    plan: EscapePlan,
    board: BoardModel,
    bga: BGAInfo,
    cfg: RouterConfig,
    existing_vias: Sequence[Via],
    existing_fcu_segs: Sequence[TraceSegment],
    existing_bcu_segs: Sequence[TraceSegment],
) -> None:
    """Fan out closely-spaced (0.40mm) BGA perimeter exits inside neckdown_collar to 3W/4W/5W pitch.

    Preserves exact monotonic ordering along every face (North/South/East/West) and layer
    (F.Cu/B.Cu) so adjacent traces diverge cleanly at 45 degrees with zero crossings, keeping
    differential pairs tightly coupled while giving SE neighbors >= 0.46-0.74mm spacing right
    at the outer edge of the neckdown collar.
    """
    bx0, by0, bx1, by1 = bga.bbox
    cx0, cy0, cx1, cy1 = bga.neckdown_collar.bounds
    neck_w = bga.effective_neckdown_width(cfg)
    min_clr = bga.effective_neckdown_clearance(cfg)
    se_w = cfg.se_width("F.Cu")

    # Classify each escaped pin by (layer, face)
    # face in ("N", "S", "W", "E")
    groups: Dict[Tuple[str, str], List[EscapedPin]] = {}
    for (ref, _), ep in plan.escaped_pins.items():
        if ref != bga.footprint_ref:
            continue
        ex, ey = ep.exit_pos.x, ep.exit_pos.y
        dists = [
            (by0 - ey, "N"),
            (ey - by1, "S"),
            (bx0 - ex, "W"),
            (ex - bx1, "E"),
        ]
        best_d, face = max(dists, key=lambda t: t[0])
        if best_d <= 0.0:
            continue
        groups.setdefault((ep.layer, face), []).append(ep)

    def _req_pitch(ep_a: EscapedPin, ep_b: EscapedPin, layer: str) -> float:
        sa = board.ddr_groups.get(ep_a.net_id)
        sb = board.ddr_groups.get(ep_b.net_id)
        if sa.diff_partner_net_id == ep_b.net_id:
            return cfg.diff_width(layer) + cfg.diff_gap(layer) + 0.02
        wa = cfg.diff_width(layer) if sa.signal_class.is_differential else cfg.se_width(layer)
        wb = cfg.diff_width(layer) if sb.signal_class.is_differential else cfg.se_width(layer)
        e2e = cfg.required_e2e_clearance_mm(
            sa.signal_class.value,
            sa.group_id,
            wa,
            sb.signal_class.value,
            sb.group_id,
            wb,
            is_diff_partner=False,
            in_neckdown=False,
            layer=layer,
        )
        return 0.5 * (wa + wb) + e2e + 0.03

    obs_vias = [(v, Point(v.pos.x, v.pos.y)) for v in existing_vias]
    obs_segs = {
        "F.Cu": [(s, LineString([s.start.as_tuple(), s.end.as_tuple()])) for s in existing_fcu_segs],
        "B.Cu": [(s, LineString([s.start.as_tuple(), s.end.as_tuple()])) for s in existing_bcu_segs],
    }

    for (layer, face), eps in groups.items():
        if len(eps) < 2:
            continue
        is_horiz = face in ("N", "S")
        # Sort monotonically along the face axis
        eps.sort(key=lambda ep: ep.exit_pos.x if is_horiz else ep.exit_pos.y)
        coords = [ep.exit_pos.x if is_horiz else ep.exit_pos.y for ep in eps]
        perp0 = [ep.exit_pos.y if is_horiz else ep.exit_pos.x for ep in eps]

        # Check if any adjacent pair on this face is tighter than 3W/4W/5W pitch
        req_gaps = [_req_pitch(eps[i], eps[i + 1], layer) for i in range(len(eps) - 1)]
        if all((coords[i + 1] - coords[i]) >= req_gaps[i] - 0.02 for i in range(len(req_gaps))):
            continue

        # Target outward coordinate inside neckdown_collar (0.10mm inside outer collar bound)
        if face == "N":
            target_perp = round(cy0 + 0.12, 4)
            radial_room = min(perp0) - target_perp
        elif face == "S":
            target_perp = round(cy1 - 0.12, 4)
            radial_room = target_perp - max(perp0)
        elif face == "W":
            target_perp = round(cx0 + 0.12, 4)
            radial_room = min(perp0) - target_perp
        else:
            target_perp = round(cx1 - 0.12, 4)
            radial_room = target_perp - max(perp0)

        if radial_room < 0.35:
            continue

        # Compute minimal monotonic spread targets t[i] respecting req_gaps[i] and centered
        # around the original group centroid, clamped to max 45-degree shift <= radial_room - 0.10
        n = len(eps)
        t = list(coords)
        # Forward + backward relaxation to satisfy t[i+1] - t[i] >= req_gaps[i]
        for _ in range(12):
            changed = False
            for i in range(n - 1):
                gap = t[i + 1] - t[i]
                need = req_gaps[i]
                if gap < need - 1e-4:
                    deficit = 0.5 * (need - gap)
                    t[i] -= deficit
                    t[i + 1] += deficit
                    changed = True
            if not changed:
                break

        # Clamp lateral shift to what 45-deg fanout can cleanly achieve inside radial_room
        # AND avoid invading orthogonal faces at the corners
        max_lat = max(0.0, radial_room - 0.12)
        if is_horiz:
            lo_bound, hi_bound = cx0 + 0.20, cx1 - 0.20
        else:
            lo_bound, hi_bound = cy0 + 0.20, cy1 - 0.20

        # Check if bounded within [lo_bound, hi_bound] and max_lat; scale shift down smoothly if needed
        shifts = [t[i] - coords[i] for i in range(n)]
        max_abs_shift = max((abs(s) for s in shifts), default=0.0)
        scale = 1.0
        if max_abs_shift > max_lat and max_abs_shift > 1e-6:
            scale = min(scale, max_lat / max_abs_shift)
        for i in range(n):
            ti = coords[i] + shifts[i] * scale
            if ti < lo_bound and shifts[i] < -1e-6:
                scale = min(scale, max(0.0, (lo_bound - coords[i]) / shifts[i]))
            elif ti > hi_bound and shifts[i] > 1e-6:
                scale = min(scale, max(0.0, (hi_bound - coords[i]) / shifts[i]))
        t = [round(coords[i] + shifts[i] * scale, 4) for i in range(n)]

        # Build candidate 45-deg fanout polylines for all pins on this face & validate clearance!
        cand_segs_by_pin: List[Tuple[EscapedPin, Point2D, List[TraceSegment]]] = []
        valid_face = True
        for i, ep in enumerate(eps):
            c0 = coords[i]
            c1 = t[i]
            p0_v = perp0[i]
            dc = c1 - c0
            adc = abs(dc)
            sgn_r = -1.0 if face in ("N", "W") else 1.0
            r_total = abs(target_perp - p0_v)
            # Small straight lead-out (0.10mm), then 45-deg diagonal by adc, then straight to target_perp
            lead = min(0.10, max(0.0, 0.5 * (r_total - adc)))
            p_lead = p0_v + sgn_r * lead
            p_diag = p_lead + sgn_r * adc
            if is_horiz:
                raw = [
                    ep.exit_pos,
                    Point2D(round(c0, 5), round(p_lead, 5)),
                    Point2D(round(c1, 5), round(p_diag, 5)),
                    Point2D(round(c1, 5), round(target_perp, 5)),
                ]
            else:
                raw = [
                    ep.exit_pos,
                    Point2D(round(p_lead, 5), round(c0, 5)),
                    Point2D(round(p_diag, 5), round(c1, 5)),
                    Point2D(round(target_perp, 5), round(c1, 5)),
                ]
            segs_i = _polyline_to_segments(raw, ep.net_id, layer, neck_w)
            # Validate against existing vias and non-DDR segments on this layer
            for s in segs_i:
                sline = LineString([s.start.as_tuple(), s.end.as_tuple()])
                for ev, ev_pt in obs_vias:
                    if ev.net_id != ep.net_id and sline.distance(ev_pt) < (
                        ev.pad_mm / 2.0 + neck_w / 2.0 + min_clr + 0.005
                    ):
                        valid_face = False
                        break
                if not valid_face:
                    break
                for es, es_line in obs_segs.get(layer, ()):
                    if es.net_id != ep.net_id and sline.distance(es_line) < (
                        es.width_mm / 2.0 + neck_w / 2.0 + min_clr + 0.005
                    ):
                        valid_face = False
                        break
                if not valid_face:
                    break
            if not valid_face:
                break
            cand_segs_by_pin.append((ep, raw[-1], segs_i))

        if not valid_face:
            continue

        # Pairwise clearance check among the fanned segments on this face & against already-placed segments
        cand_lines = [
            (ep.net_id, s, LineString([s.start.as_tuple(), s.end.as_tuple()]))
            for ep, _, segs_i in cand_segs_by_pin
            for s in segs_i
        ]
        for a_i in range(len(cand_lines)):
            na, sa, la = cand_lines[a_i]
            for b_i in range(a_i + 1, len(cand_lines)):
                nb, sb, lb = cand_lines[b_i]
                if na == nb:
                    continue
                if la.distance(lb) < (neck_w + min_clr + 0.002):
                    valid_face = False
                    break
            if not valid_face:
                break

        if not valid_face:
            continue

        # Also verify against ALL existing escaped segments on this layer from other faces
        other_net_segs = [
            (s.net_id, s.width_mm, LineString([s.start.as_tuple(), s.end.as_tuple()]))
            for s in plan.all_segments
            if s.layer == layer
        ]
        for na, sa, la in cand_lines:
            for onid, ow, ol in other_net_segs:
                if onid == na:
                    continue
                if la.distance(ol) < (0.5 * (neck_w + ow) + min_clr + 0.002):
                    valid_face = False
                    break
            if not valid_face:
                break

        if not valid_face:
            continue

        # Commit clean fanned-out exit ports!
        for ep, new_exit, segs_i in cand_segs_by_pin:
            ep.segments.extend(segs_i)
            ep.exit_pos = new_exit
            plan.all_segments.extend(segs_i)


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

    combined = EscapePlan()
    for ref, bga in sorted(board.bgas.items()):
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
                {"N": 6, "W": -4, "E": -4, "S": 0}
                if (len(dram_refs) >= 2 and ref == dram_refs[0])
                else (
                    {"N": -6, "E": -4, "W": 6, "S": 0}
                    if (len(dram_refs) >= 2 and ref == dram_refs[-1])
                    else None
                )
            ),
        )
        combined.escaped_pins.update(sub.escaped_pins)
        combined.unrouted_pins.extend(sub.unrouted_pins)
        combined.all_segments.extend(sub.all_segments)
        combined.all_vias.extend(sub.all_vias)
        combined.l1_count += sub.l1_count
        combined.l4_count += sub.l4_count

    return combined
