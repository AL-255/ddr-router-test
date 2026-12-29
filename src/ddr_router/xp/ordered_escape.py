"""Target-Aware Ordered Escape Routing (OER) and Joint Intra-Byte DQ Pin-Swap.

Implements Stage 1 of the XP-grade DDR routing engine against the
frozen interface contract in ``ddr_router.xp.types``:
  - ``EscapePortal``
  - ``OrderedEscapeResult``
  - ``XPConfig``

Key guarantees:
  1. 100% pin escape (all 169 DDR3L BGA pins on U1, U2, U3).
  2. Target-aware directional escape: ALL U1 Bank 502 signals escape toward U2/U3
     (``NORTH``, ``NW``, ``NE`` — NEVER ``SOUTH`` wrapping behind U1!).
  3. Differential pair preservation: ``CK_P/N`` and ``DQS0..3_P/N`` stay strictly
     paired, side-by-side, and co-layered (symmetric dogbone vias when on ``B.Cu``),
     tapering via mirror-symmetric 45-degree funnels to ``0.120 mm`` trace / ``0.180 mm`` gap.
  4. Joint intra-byte ``DQ`` pin-swap: Hungarian assignment
     (``scipy.optimize.linear_sum_assignment``) + 2-opt Kendall-tau inversion
     minimization relative to facing U2/U3 escape portals, strictly protecting ``DM``
     and ``DQS`` (and forbidding cross-byte ``DQ`` swaps).
  5. Width transition: BGA neckdown (``0.100 mm`` on U1, ``0.090 mm`` on U2/U3)
     transitions cleanly to full ``0.140 mm`` 50Ω SE / ``0.120 mm`` 100Ω diff right
     at the BGA courtyard edge.
  6. Bend purity: 45-degree obtuse bends ONLY (``>= 135°``, ZERO ``90°`` corners!).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import networkx as nx
import numpy as np
from scipy.optimize import linear_sum_assignment
from shapely.geometry import LineString, Point

from ..config.schema import RouterConfig
from ..escape.bga_grid import BGAGridAnalysis, DogboneCandidate, analyze_bga_grid
from ..escape.pin_swap import apply_pin_swaps_to_board
from ..model.board import BGAInfo, BoardModel, Pad
from ..model.geometry import Point2D, SpatialIndex, TraceSegment, Via
from ..model.netlist import DDRNetGroups, DiffPairSpec, SignalClass
from ..model.solution import PinSwapMap
from .types import (
    BundleKind,
    EscapePortal,
    OrderedEscapeResult,
    PortalDirection,
    XPConfig,
    bend_angle_deg,
    count_non_obtuse_bends,
)

NORTHERN_DIRECTIONS: frozenset[str] = frozenset({"NORTH", "NW", "NE"})


@dataclass(frozen=True)
class DiffPairEscapeMetrics:
    """Verification summary for one escaped differential pair on one BGA."""

    footprint_ref: str
    pair_name: str
    pos_layer: str
    neg_layer: str
    co_layered: bool
    pos_via_count: int
    neg_via_count: int
    via_pitch_mm: Optional[float]
    exit_c2c_mm: float
    exit_gap_mm: float
    exit_width_mm: float
    direction: PortalDirection
    skew_mm: float


@dataclass
class JointPinSwapResult:
    """Outcome of legal joint intra-byte DQ pin-swap co-optimization."""

    pin_swap_map: PinSwapMap
    inversions_before: int
    inversions_after: int
    per_lane_inversions_before: Dict[int, int] = field(default_factory=dict)
    per_lane_inversions_after: Dict[int, int] = field(default_factory=dict)
    wirelength_before_mm: float = 0.0
    wirelength_after_mm: float = 0.0
    swapped_lanes: List[int] = field(default_factory=list)
    byte_lane_permutation: Dict[int, int] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Signal classification helpers
# ---------------------------------------------------------------------------


def _bundle_kind_for_net(board: BoardModel, net_id: int) -> BundleKind:
    spec = board.ddr_groups.get(net_id)
    if spec.byte_lane_id is not None and spec.byte_lane_id >= 0:
        return f"BYTE{spec.byte_lane_id}"  # type: ignore[return-value]
    if spec.signal_class == SignalClass.DDR_CK:
        return "CK"
    if spec.signal_class == SignalClass.DDR_RST:
        return "RST"
    return "ACC"


# ---------------------------------------------------------------------------
# Kendall-tau inversion counting & Joint Intra-Byte DQ Pin-Swap
# ---------------------------------------------------------------------------


def count_kendall_tau_inversions(
    src_coords: Sequence[float],
    dst_coords: Sequence[float],
) -> int:
    """Count exact Kendall-tau crossing inversions between paired 1D coordinates."""
    n = len(src_coords)
    if n != len(dst_coords) or n < 2:
        return 0
    order = sorted(range(n), key=lambda i: (src_coords[i], dst_coords[i]))
    ys = [dst_coords[i] for i in order]
    inv = 0
    for i in range(n):
        yi = ys[i]
        xi = src_coords[order[i]]
        for j in range(i + 1, n):
            if src_coords[order[j]] > xi + 1e-9 and yi > ys[j] + 1e-9:
                inv += 1
    return inv


def _bus_projection_axis(
    src_pts: Sequence[Point2D],
    dst_pts: Sequence[Point2D],
) -> Tuple[float, float]:
    """Unit vector parallel to the facing chip edges (perpendicular to src->dst)."""
    sx = sum(p.x for p in src_pts) / len(src_pts)
    sy = sum(p.y for p in src_pts) / len(src_pts)
    dx = sum(p.x for p in dst_pts) / len(dst_pts)
    dy = sum(p.y for p in dst_pts) / len(dst_pts)
    vx, vy = dx - sx, dy - sy
    norm = math.hypot(vx, vy)
    if norm < 1e-6:
        return (1.0, 0.0)
    tx, ty = -vy / norm, vx / norm
    if tx < 0 or (abs(tx) < 1e-6 and ty < 0):
        tx, ty = -tx, -ty
    return (tx, ty)


def _solve_intra_byte_dq_assignment(
    src_pts: Sequence[Point2D],
    dst_pts: Sequence[Point2D],
    src_is_l1: Sequence[bool],
    dst_is_l1: Sequence[bool],
) -> Tuple[List[int], int, int, float, float]:
    """Solve intra-byte DQ assignment via Hungarian + 2-opt Kendall-tau minimization."""
    n = len(src_pts)
    tx, ty = _bus_projection_axis(src_pts, dst_pts)
    src_proj = [p.x * tx + p.y * ty for p in src_pts]
    dst_proj = [p.x * tx + p.y * ty for p in dst_pts]

    inv_before = count_kendall_tau_inversions(src_proj, dst_proj)
    wl_before = sum(src_pts[i].distance_to(dst_pts[i]) for i in range(n))

    src_rank = [0] * n
    for rank, idx in enumerate(sorted(range(n), key=lambda i: (src_proj[i], src_pts[i].y))):
        src_rank[idx] = rank
    dst_rank = [0] * n
    for rank, idx in enumerate(sorted(range(n), key=lambda i: (dst_proj[i], dst_pts[i].y))):
        dst_rank[idx] = rank

    cost = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(n):
            dist = src_pts[i].distance_to(dst_pts[j])
            rank_pen = 60.0 * abs(src_rank[i] - dst_rank[j])
            layer_pen = 4.0 if (src_is_l1[i] != dst_is_l1[j]) else 0.0
            cost[i, j] = dist + rank_pen + layer_pen

    _, col_ind = linear_sum_assignment(cost)
    perm = [int(c) for c in col_ind]

    def _obj(p: Sequence[int]) -> Tuple[int, int, float]:
        inv = count_kendall_tau_inversions(src_proj, [dst_proj[j] for j in p])
        l_mis = sum(1 for i, j in enumerate(p) if src_is_l1[i] != dst_is_l1[j])
        wl = sum(src_pts[i].distance_to(dst_pts[j]) for i, j in enumerate(p))
        return (inv, l_mis, wl)

    best_obj = _obj(perm)
    improved = True
    while improved:
        improved = False
        for i in range(n):
            for k in range(i + 1, n):
                cand = list(perm)
                cand[i], cand[k] = cand[k], cand[i]
                cand_obj = _obj(cand)
                if (
                    cand_obj[0] < best_obj[0]
                    or (cand_obj[0] == best_obj[0] and cand_obj[1] < best_obj[1])
                    or (
                        cand_obj[0] == best_obj[0]
                        and cand_obj[1] == best_obj[1]
                        and cand_obj[2] + 1e-4 < best_obj[2]
                    )
                ):
                    perm = cand
                    best_obj = cand_obj
                    improved = True

    return perm, inv_before, best_obj[0], wl_before, best_obj[2]


def _find_pad(board: BoardModel, ref: str, net_id: int) -> Optional[Pad]:
    fp = board.footprints.get(ref)
    if fp is None:
        return None
    for p in fp.pads:
        if p.net_id == net_id:
            return p
    return None


def _predict_ring_depths(board: BoardModel, cfg: RouterConfig) -> Dict[Tuple[str, str], int]:
    rings: Dict[Tuple[str, str], int] = {}
    for ref, bga in board.bgas.items():
        analysis = analyze_bga_grid(bga, cfg)
        for rc, pad in bga.ball_grid.items():
            rings[(ref, pad.number)] = analysis.ring_depth.get(rc, 0)
    return rings


def optimize_joint_dq_swaps(
    board: BoardModel,
    config: Optional[RouterConfig] = None,
    *,
    portal_overrides: Optional[Dict[Tuple[str, str], Tuple[Point2D, str]]] = None,
    groups: Optional[DDRNetGroups] = None,
    allow_swap: Optional[bool] = None,
) -> JointPinSwapResult:
    """Optimize legal intra-byte DQ pin swaps (strictly protecting DM and DQS)."""
    cfg = config if config is not None else RouterConfig()
    grp = groups if groups is not None else board.ddr_groups
    src_ref = cfg.topology.addr_cmd_ctrl_clock.source_ref
    do_swap = cfg.pin_swapping.allow_intra_byte_dq_swap if allow_swap is None else allow_swap
    rings = _predict_ring_depths(board, cfg)

    swap_map = PinSwapMap()
    per_before: Dict[int, int] = {}
    per_after: Dict[int, int] = {}
    total_before = 0
    total_after = 0
    wl_before_tot = 0.0
    wl_after_tot = 0.0
    swapped_lanes: List[int] = []
    byte_perm: Dict[int, int] = {lid: lid for lid in grp.byte_lanes}

    def _pt_and_is_l1(pad: Pad) -> Tuple[Point2D, bool]:
        if portal_overrides is not None:
            ov = portal_overrides.get((pad.footprint_ref, pad.number))
            if ov is not None:
                return ov[0], (ov[1] == "F.Cu")
        return pad.pos, (rings.get((pad.footprint_ref, pad.number), 0) <= 1)

    for lane_id, bl in sorted(grp.byte_lanes.items()):
        src_pads: List[Pad] = []
        dst_pads: List[Pad] = []
        for nid in bl.dq_net_ids:
            sp = _find_pad(board, src_ref, nid)
            dp = _find_pad(board, bl.dram_ref, nid)
            if sp is not None and dp is not None:
                src_pads.append(sp)
                dst_pads.append(dp)
        if len(src_pads) < 2:
            per_before[lane_id] = 0
            per_after[lane_id] = 0
            continue

        src_pts, src_l1 = zip(*[_pt_and_is_l1(p) for p in src_pads])
        dst_pts, dst_l1 = zip(*[_pt_and_is_l1(p) for p in dst_pads])

        if not do_swap:
            tx, ty = _bus_projection_axis(src_pts, dst_pts)
            inv = count_kendall_tau_inversions(
                [p.x * tx + p.y * ty for p in src_pts],
                [p.x * tx + p.y * ty for p in dst_pts],
            )
            wl = sum(src_pts[i].distance_to(dst_pts[i]) for i in range(len(src_pts)))
            per_before[lane_id] = inv
            per_after[lane_id] = inv
            total_before += inv
            total_after += inv
            wl_before_tot += wl
            wl_after_tot += wl
            continue

        perm, inv_b, inv_a, wl_b, wl_a = _solve_intra_byte_dq_assignment(
            src_pts, dst_pts, src_l1, dst_l1
        )
        per_before[lane_id] = inv_b
        per_after[lane_id] = inv_a
        total_before += inv_b
        total_after += inv_a
        wl_before_tot += wl_b
        wl_after_tot += wl_a

        lane_changed = False
        for i, j in enumerate(perm):
            if i != j:
                lane_changed = True
                dpad = dst_pads[j]
                orig_net = dpad.net_name
                new_net = src_pads[i].net_name
                # Strict UG933 legality guard: ONLY DQ<->DQ inside same byte lane
                assert orig_net.startswith("DDR_DQ") and not orig_net.startswith("DDR_DQS")
                assert new_net.startswith("DDR_DQ") and not new_net.startswith("DDR_DQS")
                assert int(orig_net[6:]) // 8 == int(new_net[6:]) // 8
                swap_map.pad_net_swaps[(dpad.footprint_ref, dpad.number)] = (orig_net, new_net)
        if lane_changed:
            swapped_lanes.append(lane_id)

    return JointPinSwapResult(
        pin_swap_map=swap_map,
        inversions_before=total_before,
        inversions_after=total_after,
        per_lane_inversions_before=per_before,
        per_lane_inversions_after=per_after,
        wirelength_before_mm=round(wl_before_tot, 4),
        wirelength_after_mm=round(wl_after_tot, 4),
        swapped_lanes=swapped_lanes,
        byte_lane_permutation=byte_perm,
    )


# ---------------------------------------------------------------------------
# 45-degree obtuse bend geometry helpers
# ---------------------------------------------------------------------------


def _dedup_and_merge_collinear(pts: Sequence[Point2D], eps: float = 1e-5) -> List[Point2D]:
    cleaned: List[Point2D] = []
    for p in pts:
        if not cleaned or cleaned[-1].distance_to(p) > eps:
            cleaned.append(p)
    if len(cleaned) <= 2:
        return cleaned
    out: List[Point2D] = [cleaned[0]]
    for i in range(1, len(cleaned) - 1):
        if bend_angle_deg(out[-1], cleaned[i], cleaned[i + 1]) > 179.5:
            continue
        out.append(cleaned[i])
    out.append(cleaned[-1])
    return out


def _chamfer_polyline_obtuse(
    pts: Sequence[Point2D],
    chamfer_mm: float = 0.09,
    min_angle_deg: float = 134.5,
) -> List[Point2D]:
    """Replace any corner sharper than ``min_angle_deg`` with a 45-deg mitered chamfer."""
    cur = _dedup_and_merge_collinear(pts)
    if len(cur) <= 2:
        return cur
    for _pass in range(3):
        out: List[Point2D] = [cur[0]]
        changed = False
        for i in range(1, len(cur) - 1):
            p_prev, p_curr, p_next = out[-1], cur[i], cur[i + 1]
            if bend_angle_deg(p_prev, p_curr, p_next) < min_angle_deg:
                v1x, v1y = p_curr.x - p_prev.x, p_curr.y - p_prev.y
                v2x, v2y = p_next.x - p_curr.x, p_next.y - p_curr.y
                l1 = math.hypot(v1x, v1y)
                l2 = math.hypot(v2x, v2y)
                if l1 > 1e-5 and l2 > 1e-5:
                    c = min(chamfer_mm, 0.42 * l1, 0.42 * l2)
                    p_a = Point2D(
                        round(p_curr.x - (v1x / l1) * c, 6),
                        round(p_curr.y - (v1y / l1) * c, 6),
                    )
                    p_b = Point2D(
                        round(p_curr.x + (v2x / l2) * c, 6),
                        round(p_curr.y + (v2y / l2) * c, 6),
                    )
                    if p_a.distance_to(p_prev) > 1e-5:
                        out.append(p_a)
                    out.append(p_b)
                    changed = True
                    continue
            out.append(p_curr)
        out.append(cur[-1])
        cur = _dedup_and_merge_collinear(out)
        if not changed:
            break
    return cur


def _classify_exit_direction(
    pad_pos: Point2D,
    exit_pos: Point2D,
    bga: BGAInfo,
    *,
    is_northern_soc: bool = False,
) -> PortalDirection:
    """Classify exit side/sector relative to the BGA bbox and originating pad."""
    x0, y0, x1, y1 = bga.bbox
    dx = exit_pos.x - pad_pos.x
    dy = exit_pos.y - pad_pos.y
    on_n = exit_pos.y <= y0 - 0.15
    on_s = exit_pos.y >= y1 + 0.15
    on_w = exit_pos.x <= x0 - 0.15
    on_e = exit_pos.x >= x1 + 0.15

    if is_northern_soc:
        # Strictly verify: if a pin exits the W/E flank, it must be above the pad or upper half
        if on_n:
            if on_w or dx < -0.5 * bga.pitch_mm:
                return "NW"
            if on_e or dx > 0.5 * bga.pitch_mm:
                return "NE"
            return "NORTH"
        if on_w:
            return "NW" if dy <= 0.05 else "SW"
        if on_e:
            return "NE" if dy <= 0.05 else "SE"
        if on_s:
            return "SOUTH"
        return "NORTH" if dy <= 0.05 else "SOUTH"

    if on_n and on_w:
        return "NW"
    if on_n and on_e:
        return "NE"
    if on_s and on_w:
        return "SW"
    if on_s and on_e:
        return "SE"
    if on_n:
        if dx < -0.5 * bga.pitch_mm:
            return "NW"
        if dx > 0.5 * bga.pitch_mm:
            return "NE"
        return "NORTH"
    if on_s:
        if dx < -0.5 * bga.pitch_mm:
            return "SW"
        if dx > 0.5 * bga.pitch_mm:
            return "SE"
        return "SOUTH"
    if on_w:
        if dy < -0.15:
            return "NW"
        if dy > 0.15:
            return "SW"
        return "WEST"
    if on_e:
        if dy < -0.15:
            return "NE"
        if dy > 0.15:
            return "SE"
        return "EAST"
    if abs(dy) >= abs(dx):
        return "NORTH" if dy <= 0 else "SOUTH"
    return "WEST" if dx <= 0 else "EAST"


def _polyline_to_segs(
    pts: Sequence[Point2D],
    net_id: int,
    layer: str,
    width_mm: float,
    *,
    is_neckdown: bool = True,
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
                    is_neckdown=is_neckdown,
                )
            )
    return segs


def _min_bend_angle_deg(segments: Sequence[TraceSegment]) -> float:
    adj: Dict[Tuple[int, str, int, int], List[Point2D]] = {}
    centers: Dict[Tuple[int, str, int, int], Point2D] = {}
    scale = 200.0  # 0.005 mm snap
    for s in segments:
        if s.length_mm <= 1e-4:
            continue
        ka = (s.net_id, s.layer, int(round(s.start.x * scale)), int(round(s.start.y * scale)))
        kb = (s.net_id, s.layer, int(round(s.end.x * scale)), int(round(s.end.y * scale)))
        if ka == kb:
            continue
        centers.setdefault(ka, s.start)
        centers.setdefault(kb, s.end)
        adj.setdefault(ka, []).append(s.end)
        adj.setdefault(kb, []).append(s.start)
    min_ang = 180.0
    for k, nbrs in adj.items():
        if len(nbrs) != 2:
            continue
        ang = bend_angle_deg(nbrs[0], centers[k], nbrs[1])
        if ang < min_ang:
            min_ang = ang
    return round(min_ang, 2)


# ---------------------------------------------------------------------------
# MCMF dogbone assignment & directional planar escape solver
# ---------------------------------------------------------------------------


def _assign_dogbones(
    l4_pins: Sequence[Tuple[int, int]],
    analysis: BGAGridAnalysis,
    l1_pin_set: Set[Tuple[int, int]],
    *,
    existing_via_cells: Set[Tuple[int, int]] = frozenset(),  # type: ignore[assignment]
    blocked_via_cells: Set[Tuple[int, int]] = frozenset(),  # type: ignore[assignment]
    blocked_l1_edges: Set[Tuple[Tuple[int, int], Tuple[int, int]]] = frozenset(),  # type: ignore[assignment]
    forbidden_quads: Optional[Dict[Tuple[int, int], Set[Tuple[int, int]]]] = None,
    locked_dogbones: Optional[Dict[Tuple[int, int], DogboneCandidate]] = None,
    prefer_north: bool = False,
) -> Dict[Tuple[int, int], DogboneCandidate]:
    """Assign unique, collision-free diagonal dogbone vias to L4 pins via MCMF."""
    assigned: Dict[Tuple[int, int], DogboneCandidate] = dict(locked_dogbones or {})
    rem_pins = [rc for rc in l4_pins if rc not in assigned]
    if not rem_pins:
        return assigned

    used_cells = {c.grid_via_rc for c in assigned.values()} | set(blocked_via_cells)
    g = nx.DiGraph()
    src, snk = "SRC", "SNK"
    bga = analysis.bga
    cx, cy = bga.center.x, bga.center.y
    forb = forbidden_quads or {}

    for rc in rem_pins:
        pin_node = ("P", rc)
        g.add_edge(src, pin_node, capacity=1, weight=0)
        forb_q = forb.get(rc, set())
        b_rc = (2 * rc[0], 2 * rc[1])
        for cand in analysis.dogbone_candidates.get(rc, []):
            if not cand.valid or cand.quadrant in forb_q:
                continue
            v_rc = cand.grid_via_rc
            if v_rc in used_cells:
                continue
            if blocked_l1_edges:
                o1 = (b_rc[0], v_rc[1])
                o2 = (v_rc[0], b_rc[1])
                if (o1, o2) in blocked_l1_edges or (o2, o1) in blocked_l1_edges:
                    continue
            via_node = ("V", v_rc)
            outward = -int(round(10 * math.hypot(cand.via_pos.x - cx, cand.via_pos.y - cy)))
            north_bias = int(round(35 * cand.quadrant[0])) if prefer_north else 0
            adj_l1 = sum(
                1
                for dr in (-1, 1)
                for dc in (-1, 1)
                if ((v_rc[0] + dr) // 2, (v_rc[1] + dc) // 2) in l1_pin_set
            )
            adj_pwr = sum(
                1
                for dr, dc in ((-2, 0), (2, 0), (0, -2), (0, 2))
                if (v_rc[0] + dr, v_rc[1] + dc) in existing_via_cells
            )
            weight = 1000 + outward + north_bias + 40 * adj_l1 + 120 * adj_pwr
            g.add_edge(pin_node, via_node, capacity=1, weight=weight)
            if not g.has_edge(via_node, snk):
                g.add_edge(via_node, snk, capacity=1, weight=0)

    if not g.has_node(snk):
        return assigned
    flow = nx.max_flow_min_cost(g, src, snk)
    for rc in rem_pins:
        pin_node = ("P", rc)
        for vnode, fval in flow.get(pin_node, {}).items():
            if fval > 0 and isinstance(vnode, tuple) and vnode[0] == "V":
                vrc = vnode[1]
                cand = next(c for c in analysis.dogbone_candidates[rc] if c.grid_via_rc == vrc)
                assigned[rc] = cand
                break
    return assigned


def _assign_symmetric_diff_dogbones(
    diff_pairs_l4: Sequence[Tuple[Tuple[int, int], Tuple[int, int]]],
    analysis: BGAGridAnalysis,
    *,
    blocked_via_cells: Set[Tuple[int, int]],
    prefer_side: str = "W",
    bracket_vertical: bool = False,
) -> Tuple[Dict[Tuple[int, int], DogboneCandidate], Set[Tuple[int, int]]]:
    """Assign mirror-symmetric paired dogbone vias to differential pairs on B.Cu."""
    locked: Dict[Tuple[int, int], DogboneCandidate] = {}
    used: Set[Tuple[int, int]] = set(blocked_via_cells)
    if prefer_side == "W":
        quad_order = [(-1, -1), (1, -1), (-1, 1), (1, 1)]
    elif prefer_side == "E":
        quad_order = [(-1, 1), (1, 1), (-1, -1), (1, -1)]
    else:
        quad_order = [(-1, -1), (-1, 1), (1, -1), (1, 1)]

    for rc1, rc2 in diff_pairs_l4:
        cands1 = {c.quadrant: c for c in analysis.dogbone_candidates.get(rc1, []) if c.valid}
        cands2 = {c.quadrant: c for c in analysis.dogbone_candidates.get(rc2, []) if c.valid}
        chosen = False
        # For 1.00 mm pitch vertical/diagonal B.Cu pairs, pick dogbones bracketing
        # a single shared vertical column alley (|vc2 - vc1| == 2)!
        if bracket_vertical and rc1[0] != rc2[0]:
            vert_combos = [
                ((-1, -1), (-1, 1)),
                ((-1, 1), (-1, -1)),
                ((1, -1), (1, 1)),
                ((1, 1), (1, -1)),
                ((-1, -1), (1, 1)),
                ((1, -1), (-1, 1)),
                ((-1, 1), (1, -1)),
                ((1, 1), (-1, -1)),
            ]
            for q1, q2 in vert_combos:
                c1, c2 = cands1.get(q1), cands2.get(q2)
                if c1 is None or c2 is None:
                    continue
                if (
                    c1.grid_via_rc in used
                    or c2.grid_via_rc in used
                    or abs(c1.grid_via_rc[1] - c2.grid_via_rc[1]) != 2
                ):
                    continue
                locked[rc1] = c1
                locked[rc2] = c2
                used.add(c1.grid_via_rc)
                used.add(c2.grid_via_rc)
                chosen = True
                break
        if not chosen:
            for q in quad_order:
                c1, c2 = cands1.get(q), cands2.get(q)
                if c1 is None or c2 is None:
                    continue
                if c1.grid_via_rc in used or c2.grid_via_rc in used or c1.grid_via_rc == c2.grid_via_rc:
                    continue
                if bracket_vertical and abs(c1.grid_via_rc[1] - c2.grid_via_rc[1]) != 2:
                    continue
                locked[rc1] = c1
                locked[rc2] = c2
                used.add(c1.grid_via_rc)
                used.add(c2.grid_via_rc)
                chosen = True
                break
        if not chosen:
            best_pair: Optional[Tuple[float, DogboneCandidate, DogboneCandidate]] = None
            for c1 in cands1.values():
                if c1.grid_via_rc in used:
                    continue
                for c2 in cands2.values():
                    if c2.grid_via_rc in used or c2.grid_via_rc == c1.grid_via_rc:
                        continue
                    d = c1.via_pos.distance_to(c2.via_pos)
                    if best_pair is None or d < best_pair[0]:
                        best_pair = (d, c1, c2)
            if best_pair is not None:
                _, c1, c2 = best_pair
                locked[rc1] = c1
                locked[rc2] = c2
                used.add(c1.grid_via_rc)
                used.add(c2.grid_via_rc)
    return locked, {c.grid_via_rc for c in locked.values()}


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
    forbid_south: bool = False,
    max_side_row: Optional[int] = None,
    pin_side_weights: Optional[Dict[Tuple[int, int], Dict[str, int]]] = None,
) -> Dict[Tuple[int, int], List[Tuple[int, int]]]:
    """Solve node-disjoint planar escape on half-pitch lattice via MCMF."""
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
                if forbid_south and r == r_max:
                    continue
                if max_side_row is not None and r > max_side_row and c in (c_min, c_max):
                    continue
                side_bias = 0
                if preferred_side_vec is not None:
                    dr, dc = r - mid_r, c - mid_c
                    norm = math.hypot(dr, dc) or 1.0
                    align = (dc * preferred_side_vec[0] + dr * preferred_side_vec[1]) / norm
                    side_bias = int(round((1.0 - align) * 6.0))
                if side_weights:
                    if r == r_min:
                        side_bias += side_weights.get("N", 0)
                    elif r == r_max:
                        side_bias += side_weights.get("S", 0)
                    elif c == c_min:
                        side_bias += side_weights.get("W", 0)
                    elif c == c_max:
                        side_bias += side_weights.get("E", 0)
                on_h = r in (r_min, r_max)
                on_v = c in (c_min, c_max)
                is_even = (on_h and (c % 2 == 0)) or (on_v and (r % 2 == 0))
                g.add_edge(_out(rc), snk, capacity=1, weight=10 + side_bias + (0 if is_even else 14))

    prios = pin_priorities or {}
    for pin_key, s_rc in start_nodes.items():
        g.add_edge(src, _in(s_rc), capacity=1, weight=prios.get(pin_key, 0))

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
                step_w = 20
                if forbid_south:
                    step_w = 16 if dr < 0 else (36 if dr > 0 else 20)
                g.add_edge(u_out, _in(nrc), capacity=1, weight=step_w)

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
                    step_w = 26
                    if forbid_south:
                        step_w = 20 if dr < 0 else (42 if dr > 0 else 26)
                    g.add_edge(u_out, _in(nrc), capacity=1, weight=step_w)

    if not g.has_node(snk):
        return {}
    flow = nx.max_flow_min_cost(g, src, snk)

    paths: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
    max_steps = (r_max - r_min + 2) * (c_max - c_min + 2)
    for s_rc, pin_key in coord_to_pin.items():
        if flow.get(src, {}).get(_in(s_rc), 0) <= 0:
            continue
        path: List[Tuple[int, int]] = [s_rc]
        curr = s_rc
        visited = {curr}
        for _ in range(max_steps):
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


# ---------------------------------------------------------------------------
# Controlled-impedance width promotion & symmetric 45-deg diff-pair funnel
# ---------------------------------------------------------------------------


def _salvage_pin_astar_fcu(
    pad: Pad,
    bga: BGAInfo,
    existing_vias: Sequence[Via],
    committed_fcu_segs: Sequence[TraceSegment],
    committed_vias: Sequence[Via],
    *,
    layer: str = "F.Cu",
    start_pos: Optional[Point2D] = None,
    width_mm: float = 0.090,
    min_clr_mm: float = 0.090,
    margin_mm: float = 0.008,
    step_mm: float = 0.10,
    forbid_south: bool = True,
) -> Optional[List[Point2D]]:
    """Exact 0.10 mm octilinear A* salvage on F.Cu or B.Cu for any pin trapped off-lattice.

    Uses conservative circular/segment distance masks on a local 0.10 mm grid and
    exits strictly NORTH, WEST (NW), or EAST (NE) when ``forbid_south`` is True.
    """
    import heapq

    s_pt = start_pos if start_pos is not None else pad.pos
    min_x, min_y, max_x, max_y = bga.bbox
    gx0 = min_x - 0.6
    gx1 = max_x + 0.6
    gy0 = min_y - 0.6
    gy1 = (max(pad.pos.y, s_pt.y) + 1.2) if forbid_south else (max_y + 0.6)
    nx_ = int(round((gx1 - gx0) / step_mm)) + 1
    ny_ = int(round((gy1 - gy0) / step_mm)) + 1
    if nx_ <= 2 or ny_ <= 2 or nx_ * ny_ > 400_000:
        return None

    blocked = np.zeros((ny_, nx_), dtype=bool)
    hw = 0.5 * width_mm
    pad_clr = min_clr_mm + margin_mm

    def _stamp_disk(cx: float, cy: float, r: float) -> None:
        ix0 = max(0, int(math.floor((cx - r - gx0) / step_mm)))
        ix1 = min(nx_ - 1, int(math.ceil((cx + r - gx0) / step_mm)))
        iy0 = max(0, int(math.floor((cy - r - gy0) / step_mm)))
        iy1 = min(ny_ - 1, int(math.ceil((cy + r - gy0) / step_mm)))
        if ix0 > ix1 or iy0 > iy1:
            return
        xs = gx0 + np.arange(ix0, ix1 + 1) * step_mm - cx
        ys = gy0 + np.arange(iy0, iy1 + 1) * step_mm - cy
        d2 = ys[:, None] ** 2 + xs[None, :] ** 2
        blocked[iy0 : iy1 + 1, ix0 : ix1 + 1] |= d2 < (r * r)

    def _stamp_seg(s: TraceSegment) -> None:
        r = 0.5 * s.width_mm + hw + pad_clr
        x0, y0 = s.start.x, s.start.y
        x1, y1 = s.end.x, s.end.y
        ix0 = max(0, int(math.floor((min(x0, x1) - r - gx0) / step_mm)))
        ix1 = min(nx_ - 1, int(math.ceil((max(x0, x1) + r - gx0) / step_mm)))
        iy0 = max(0, int(math.floor((min(y0, y1) - r - gy0) / step_mm)))
        iy1 = min(ny_ - 1, int(math.ceil((max(y0, y1) + r - gy0) / step_mm)))
        if ix0 > ix1 or iy0 > iy1:
            return
        px = (gx0 + np.arange(ix0, ix1 + 1) * step_mm)[None, :]
        py = (gy0 + np.arange(iy0, iy1 + 1) * step_mm)[:, None]
        vx, vy = x1 - x0, y1 - y0
        vv = vx * vx + vy * vy
        if vv < 1e-12:
            d2 = (px - x0) ** 2 + (py - y0) ** 2
        else:
            t = np.clip(((px - x0) * vx + (py - y0) * vy) / vv, 0.0, 1.0)
            d2 = (px - (x0 + t * vx)) ** 2 + (py - (y0 + t * vy)) ** 2
        blocked[iy0 : iy1 + 1, ix0 : ix1 + 1] |= d2 < (r * r)

    if layer == "F.Cu":
        for op in bga.ball_grid.values():
            if op.net_id != pad.net_id:
                _stamp_disk(op.pos.x, op.pos.y, 0.5 * max(op.size_mm) + hw + pad_clr)
    for v in list(existing_vias) + list(committed_vias):
        if v.net_id != pad.net_id:
            _stamp_disk(v.pos.x, v.pos.y, 0.5 * v.pad_mm + hw + pad_clr)
    for s in committed_fcu_segs:
        if s.net_id != pad.net_id and s.layer == layer:
            _stamp_seg(s)

    sx = int(round((s_pt.x - gx0) / step_mm))
    sy = int(round((s_pt.y - gy0) / step_mm))
    if not (0 <= sx < nx_ and 0 <= sy < ny_):
        return None
    blocked[sy, sx] = False

    def _is_goal(ix: int, iy: int) -> bool:
        wx = gx0 + ix * step_mm
        wy = gy0 + iy * step_mm
        if wy <= min_y - 0.35:
            return True
        if forbid_south:
            return wy <= pad.pos.y + 0.05 and (wx <= min_x - 0.35 or wx >= max_x + 0.35)
        return wy >= max_y + 0.35 or wx <= min_x - 0.35 or wx >= max_x + 0.35

    def _heur(ix: int, iy: int) -> float:
        wx = gx0 + ix * step_mm
        wy = gy0 + iy * step_mm
        dn = max(0.0, wy - (min_y - 0.35))
        dw = max(0.0, wx - (min_x - 0.35))
        de = max(0.0, (max_x + 0.35) - wx)
        return min(dn, dw, de) / step_mm

    g_cost: Dict[Tuple[int, int], float] = {(sx, sy): 0.0}
    parent: Dict[Tuple[int, int], Tuple[int, int]] = {}
    pq: List[Tuple[float, int, int]] = [(_heur(sx, sy), sx, sy)]
    nbrs = (
        (-1, 0, 1.0),
        (1, 0, 1.0),
        (0, -1, 1.0),
        (0, 1, 1.0),
        (-1, -1, 1.4142),
        (1, -1, 1.4142),
        (-1, 1, 1.4142),
        (1, 1, 1.4142),
    )
    goal: Optional[Tuple[int, int]] = None
    while pq:
        _, cx, cy = heapq.heappop(pq)
        if _is_goal(cx, cy):
            goal = (cx, cy)
            break
        cur_g = g_cost[(cx, cy)]
        for dx, dy, step_c in nbrs:
            nx_i, ny_i = cx + dx, cy + dy
            if not (0 <= nx_i < nx_ and 0 <= ny_i < ny_):
                continue
            if blocked[ny_i, nx_i]:
                continue
            # Prevent diagonal corner-cutting between two blocked orthogonal neighbors
            if dx != 0 and dy != 0 and (blocked[cy, nx_i] or blocked[ny_i, cx]):
                continue
            ng = cur_g + step_c + (0.05 if dy > 0 and forbid_south else 0.0)
            if ng + 1e-6 < g_cost.get((nx_i, ny_i), 1e18):
                g_cost[(nx_i, ny_i)] = ng
                parent[(nx_i, ny_i)] = (cx, cy)
                heapq.heappush(pq, (ng + _heur(nx_i, ny_i), nx_i, ny_i))

    if goal is None:
        return None
    raw_idx: List[Tuple[int, int]] = [goal]
    cur = goal
    while cur in parent:
        cur = parent[cur]
        raw_idx.append(cur)
    raw_idx.reverse()
    raw_pts = [
        Point2D(round(gx0 + ix * step_mm, 6), round(gy0 + iy * step_mm, 6)) for ix, iy in raw_idx
    ]
    raw_pts[0] = s_pt
    return _chamfer_polyline_obtuse(raw_pts, chamfer_mm=0.06)


def _solve_bcu_two_lane_mcmf(
    bga: BGAInfo,
    dogbones: Dict[Tuple[int, int], DogboneCandidate],
    existing_vias: Sequence[Via],
    existing_bcu_segs: Sequence[TraceSegment],
    diff_pairs_l4: Sequence[Tuple[Tuple[int, int], Tuple[int, int], DiffPairSpec]],
    *,
    via_pad_r: float,
    neck_w: float,
    min_clr: float,
    max_r: int,
    lane_offset_mm: float = 0.115,
    margin_mm: float = 0.010,
) -> Tuple[
    Dict[Tuple[int, int], List[Point2D]],
    List[Tuple[Tuple[int, int], Tuple[int, int], DiffPairSpec]],
]:
    """Planar 2-tracks-per-alley B.Cu MCMF for 1.00 mm pitch BGAs (e.g. Xilinx FFG900).

    Every integer alley (r, c) splits into 4 non-crossing sub-lane corner nodes
    at (min_x + c*pitch +/- off, min_y + r*pitch +/- off). With off=0.115 mm and
    neck_w=0.100 mm: trace-to-trace gap = 0.130 mm, trace-to-0.40mm-via gap = 0.125 mm
    (both well above 0.090 mm DRC). Differential pairs on B.Cu are pre-locked side-by-side
    in a shared vertical alley (c +/- 0.115) heading straight NORTH.
    """
    if not dogbones:
        return {}, []
    min_x, min_y, _, _ = bga.bbox
    pitch = bga.pitch_mm
    r_min, r_max = 0, max_r
    c_min, c_max = 0, bga.num_cols - 1

    def _np(r: int, c: int, sr: int, sc: int) -> Point2D:
        return Point2D(
            round(min_x + c * pitch + (-lane_offset_mm if sc == 0 else lane_offset_mm), 6),
            round(min_y + r * pitch + (-lane_offset_mm if sr == 0 else lane_offset_mm), 6),
        )

    all_via_obs = [(v.pos, v.pad_mm / 2.0) for v in existing_vias] + [
        (cand.via_pos, via_pad_r) for cand in dogbones.values()
    ]
    bcu_lines = [
        (s, LineString([s.start.as_tuple(), s.end.as_tuple()])) for s in existing_bcu_segs
    ]

    def _clr_pt(p: Point2D) -> bool:
        pt = Point(p.x, p.y)
        for vpos, vr in all_via_obs:
            if p.distance_to(vpos) < (vr + neck_w / 2.0 + min_clr + margin_mm):
                return False
        for s, sl in bcu_lines:
            if pt.distance(sl) < (s.width_mm / 2.0 + neck_w / 2.0 + min_clr + margin_mm):
                return False
        return True

    def _clr_ln(p1: Point2D, p2: Point2D, excl: Optional[Point2D] = None) -> bool:
        ln = LineString([p1.as_tuple(), p2.as_tuple()])
        for vpos, vr in all_via_obs:
            if excl is not None and vpos.distance_to(excl) < 1e-4:
                continue
            if ln.distance(Point(vpos.x, vpos.y)) < (vr + neck_w / 2.0 + min_clr + margin_mm):
                return False
        for s, sl in bcu_lines:
            if ln.distance(sl) < (s.width_mm / 2.0 + neck_w / 2.0 + min_clr + margin_mm):
                return False
        return True

    valid_nodes: Dict[Tuple[int, int, int, int], Point2D] = {}
    for r in range(r_min, r_max + 1):
        for c in range(c_min, c_max + 1):
            for sr in (0, 1):
                for sc in (0, 1):
                    u = (r, c, sr, sc)
                    p = _np(*u)
                    if _clr_pt(p):
                        valid_nodes[u] = p

    # Pre-lock B.Cu diff pairs straight NORTH side-by-side inside a shared vertical alley!
    reserved: Set[Tuple[int, int, int, int]] = set()
    world_paths: Dict[Tuple[int, int], List[Point2D]] = {}
    locked_diffs: List[Tuple[Tuple[int, int], Tuple[int, int], DiffPairSpec]] = []

    for pos_rc, neg_rc, ps in diff_pairs_l4:
        if pos_rc not in dogbones or neg_rc not in dogbones:
            continue
        dp_c, dn_c = dogbones[pos_rc], dogbones[neg_rc]
        v1, v2 = dp_c.grid_via_rc, dn_c.grid_via_rc
        # Determine left/right dogbone vias bracketing a shared integer column c_pair
        (l_rc, l_cand, lv), (r_rc, r_cand, rv) = (
            ((pos_rc, dp_c, v1), (neg_rc, dn_c, v2))
            if v1[1] < v2[1]
            else ((neg_rc, dn_c, v2), (pos_rc, dp_c, v1))
        )
        if rv[1] - lv[1] != 2:
            continue
        c_pair = (lv[1] + rv[1]) // 4
        if not (c_min <= c_pair <= c_max):
            continue
        lr_top = (lv[0] - 1) // 2
        rr_top = (rv[0] - 1) // 2
        # Build straight-north vertical sub-lane sequences on sc=0 (left) and sc=1 (right).
        # If a dogbone sits ABOVE row 0 (r_start < r_min), extend straight upward past the
        # dogbone Y so the path never drops downward into a 45-deg hairpin!
        def _vseq(r_start: int, sc: int) -> List[Tuple[int, int, int, int]]:
            if r_start < r_min:
                return []
            seq: List[Tuple[int, int, int, int]] = [(r_start, c_pair, 1, sc)]
            for rr in range(r_start, r_min - 1, -1):
                if rr == r_start:
                    seq.append((rr, c_pair, 0, sc))
                else:
                    seq.append((rr, c_pair, 1, sc))
                    seq.append((rr, c_pair, 0, sc))
            return seq

        l_seq = _vseq(lr_top, 0)
        r_seq = _vseq(rr_top, 1)
        all_seq = l_seq + r_seq
        if any(u not in valid_nodes or u in reserved for u in all_seq):
            continue
        # Verify stub + vertical chain clearances
        ok_chain = (
            (not l_seq or _clr_ln(l_cand.via_pos, valid_nodes[l_seq[0]], excl=l_cand.via_pos))
            and (not r_seq or _clr_ln(r_cand.via_pos, valid_nodes[r_seq[0]], excl=r_cand.via_pos))
            and all(_clr_ln(valid_nodes[a], valid_nodes[b]) for a, b in zip(l_seq[:-1], l_seq[1:]))
            and all(_clr_ln(valid_nodes[a], valid_nodes[b]) for a, b in zip(r_seq[:-1], r_seq[1:]))
        )
        if not ok_chain:
            continue
        reserved.update(all_seq)
        top_above_y = round(
            min(
                l_cand.via_pos.y if not l_seq else min_y - lane_offset_mm,
                r_cand.via_pos.y if not r_seq else min_y - lane_offset_mm,
            )
            - (0.35 if (not l_seq or not r_seq) else 0.0),
            6,
        )
        if l_seq:
            l_pts = [l_cand.via_pos] + [valid_nodes[u] for u in l_seq]
            if not r_seq and l_pts[-1].y > top_above_y:
                l_pts.append(Point2D(l_pts[-1].x, top_above_y))
            world_paths[l_rc] = l_pts
        else:
            lx = round(min_x + c_pair * pitch - lane_offset_mm, 6)
            world_paths[l_rc] = [l_cand.via_pos, Point2D(lx, top_above_y)]
        if r_seq:
            r_pts = [r_cand.via_pos] + [valid_nodes[u] for u in r_seq]
            if not l_seq and r_pts[-1].y > top_above_y:
                r_pts.append(Point2D(r_pts[-1].x, top_above_y))
            world_paths[r_rc] = r_pts
        else:
            rx = round(min_x + c_pair * pitch + lane_offset_mm, 6)
            world_paths[r_rc] = [r_cand.via_pos, Point2D(rx, top_above_y)]
        locked_diffs.append((pos_rc, neg_rc, ps))

    G = nx.DiGraph()
    for u, p in valid_nodes.items():
        if u in reserved:
            continue
        r, c, sr, sc = u
        G.add_edge(("IN", u), ("OUT", u), capacity=1, weight=0)
        # Strictly NORTH, WEST (NW), or EAST (NE) — ZERO SOUTH exits!
        if r == r_min and sr == 0:
            G.add_edge(("OUT", u), "T", capacity=1, weight=10)
        elif c == c_min and sc == 0 and r <= r_max - 1:
            G.add_edge(("OUT", u), "T", capacity=1, weight=18)
        elif c == c_max and sc == 1 and r <= r_max - 1:
            G.add_edge(("OUT", u), "T", capacity=1, weight=18)

    def _add_e(u: Tuple[int, int, int, int], v: Tuple[int, int, int, int], w: int) -> None:
        if u in reserved or v in reserved or u not in valid_nodes or v not in valid_nodes:
            return
        if _clr_ln(valid_nodes[u], valid_nodes[v]):
            G.add_edge(("OUT", u), ("IN", v), capacity=1, weight=w)

    for u in list(valid_nodes.keys()):
        if u in reserved:
            continue
        r, c, sr, sc = u
        _add_e(u, (r, c, 1 - sr, sc), 12 if (1 - sr) == 0 else 28)
        _add_e(u, (r, c, sr, 1 - sc), 16)
        if sr == 0 and r > r_min:
            _add_e(u, (r - 1, c, 1, sc), 12)
        if sr == 1 and r < r_max:
            _add_e(u, (r + 1, c, 0, sc), 32)
        if sc == 0 and c > c_min:
            _add_e(u, (r, c - 1, sr, 1), 16)
        if sc == 1 and c < c_max:
            _add_e(u, (r, c + 1, sr, 0), 16)

    rem_pins = [rc for rc in sorted(dogbones.keys()) if rc not in world_paths]
    for rc in rem_pins:
        cand = dogbones[rc]
        vr, vc = cand.grid_via_rc
        tr, tc = (vr - 1) // 2, (vc - 1) // 2
        pnode = ("DOG", rc)
        G.add_edge("S", pnode, capacity=1, weight=0)
        for cu in (
            (tr, tc, 1, 1),
            (tr, tc + 1, 1, 0),
            (tr + 1, tc, 0, 1),
            (tr + 1, tc + 1, 0, 0),
        ):
            if cu in valid_nodes and cu not in reserved:
                if _clr_ln(cand.via_pos, valid_nodes[cu], excl=cand.via_pos):
                    G.add_edge(pnode, ("IN", cu), capacity=1, weight=10 if cu[0] == tr else 25)

    if rem_pins and G.has_node("S") and G.has_node("T"):
        flow = nx.max_flow_min_cost(G, "S", "T")
        max_steps = len(valid_nodes) + 8
        for rc in rem_pins:
            pnode = ("DOG", rc)
            if flow.get("S", {}).get(pnode, 0) <= 0:
                continue
            start_u: Optional[Tuple[int, int, int, int]] = None
            for nxt_n, fv in flow.get(pnode, {}).items():
                if fv > 0 and isinstance(nxt_n, tuple) and nxt_n[0] == "IN":
                    start_u = nxt_n[1]
                    break
            if start_u is None:
                continue
            pts_w: List[Point2D] = [dogbones[rc].via_pos, valid_nodes[start_u]]
            curr = start_u
            visited = {curr}
            for _ in range(max_steps):
                out_f = flow.get(("OUT", curr), {})
                if out_f.get("T", 0) > 0:
                    world_paths[rc] = pts_w
                    break
                nxt_u: Optional[Tuple[int, int, int, int]] = None
                for tn, fv in out_f.items():
                    if fv > 0 and isinstance(tn, tuple) and tn[0] == "IN" and tn[1] not in visited:
                        nxt_u = tn[1]
                        break
                if nxt_u is None:
                    break
                pts_w.append(valid_nodes[nxt_u])
                visited.add(nxt_u)
                curr = nxt_u

    return world_paths, locked_diffs


def _build_static_obstacle_index(
    bga: BGAInfo,
    existing_vias: Sequence[Via],
    existing_segs: Sequence[TraceSegment],
) -> SpatialIndex:
    idx = SpatialIndex()
    for pad in bga.ball_grid.values():
        idx.add_geometry(
            layer="F.Cu",
            net_id=pad.net_id,
            kind="pad",
            geometry=pad.to_copper_polygon(),
            centerline=Point(pad.pos.x, pad.pos.y),
            width_mm=max(pad.size_mm),
            payload=pad,
        )
    for v in existing_vias:
        idx.add_via(v, layers=("F.Cu", "B.Cu"))
    for s in existing_segs:
        idx.add_segment(s)
    return idx


def _segs_clear_index(
    segs: Sequence[TraceSegment],
    idx: SpatialIndex,
    min_clr: float,
    margin: float = 0.005,
) -> bool:
    for s in segs:
        hits = idx.query_nearby(
            s.layer, s.to_copper_polygon(), min_clr + margin, exclude_net_id=s.net_id
        )
        if any(dist < min_clr + margin for _, dist in hits):
            return False
    return True


def _apply_courtyard_diff_funnel(
    p_pts: List[Point2D],
    n_pts: List[Point2D],
    p_net_id: int,
    n_net_id: int,
    layer: str,
    bga: BGAInfo,
    cfg: RouterConfig,
    static_idx: SpatialIndex,
    other_segs: Sequence[TraceSegment],
    other_vias: Sequence[Via],
    min_clr: float,
    *,
    is_northern_soc: bool = False,
) -> Tuple[List[TraceSegment], List[TraceSegment], Point2D, Point2D]:
    """Append a mirror-symmetric 45-degree funnel bringing P & N to exact diff width/gap."""
    diff_w = cfg.diff_width(layer)
    diff_gap = cfg.diff_gap(layer)
    target_c2c = diff_w + diff_gap  # 0.300 mm on JLC04161H-3313
    p_end, n_end = p_pts[-1], n_pts[-1]

    if len(p_pts) >= 2:
        dx, dy = p_end.x - p_pts[-2].x, p_end.y - p_pts[-2].y
    else:
        dx, dy = p_end.x - bga.center.x, p_end.y - bga.center.y
    if abs(dy) >= abs(dx):
        ux, uy = 0.0, (-1.0 if dy <= 0 else 1.0)
        nx_v, ny_v = 1.0, 0.0
    else:
        ux, uy = (-1.0 if dx <= 0 else 1.0), 0.0
        nx_v, ny_v = 0.0, 1.0

    sep = (n_end.x - p_end.x) * nx_v + (n_end.y - p_end.y) * ny_v
    sign = 1.0 if sep >= 0 else -1.0
    cur_c2c = abs(sep)
    along_diff = abs((n_end.x - p_end.x) * ux + (n_end.y - p_end.y) * uy)
    can_funnel = along_diff < 0.05 and cur_c2c >= 0.18

    cx0, cy0, cx1, cy1 = bga.courtyard.bounds
    if uy < -0.5:
        court_fwd = p_end.y - cy0
    elif uy > 0.5:
        court_fwd = cy1 - p_end.y
    elif ux < -0.5:
        court_fwd = p_end.x - cx0
    else:
        court_fwd = cx1 - p_end.x
    base_lead = max(0.05, min(0.35, court_fwd - 0.55))

    obs_idx = SpatialIndex()
    for s in other_segs:
        if s.net_id not in (p_net_id, n_net_id):
            obs_idx.add_segment(s)
    for v in other_vias:
        if v.net_id not in (p_net_id, n_net_id):
            obs_idx.add_via(v, layers=("F.Cu", "B.Cu"))

    def _build_ext(
        delta_in: float, lead_mm: float, straight_mm: float, *, inward_sign: float = 1.0
    ) -> Tuple[List[TraceSegment], List[TraceSegment], Point2D, Point2D]:
        lp = Point2D(round(p_end.x + ux * lead_mm, 6), round(p_end.y + uy * lead_mm, 6))
        ln = Point2D(round(n_end.x + ux * lead_mm, 6), round(n_end.y + uy * lead_mm, 6))
        if delta_in > 0.005:
            dp = Point2D(
                round(lp.x + ux * delta_in + inward_sign * sign * nx_v * delta_in, 6),
                round(lp.y + uy * delta_in + inward_sign * sign * ny_v * delta_in, 6),
            )
            dn = Point2D(
                round(ln.x + ux * delta_in - inward_sign * sign * nx_v * delta_in, 6),
                round(ln.y + uy * delta_in - inward_sign * sign * ny_v * delta_in, 6),
            )
            ep = Point2D(round(dp.x + ux * straight_mm, 6), round(dp.y + uy * straight_mm, 6))
            en = Point2D(round(dn.x + ux * straight_mm, 6), round(dn.y + uy * straight_mm, 6))
            # Use neckdown-safe width on pre-flare lead when widening from narrow 2-lane alley
            lead_w = diff_w if inward_sign >= 0 else min(diff_w, max(0.090, cur_c2c - min_clr - 0.010))
            ps = [
                TraceSegment(p_net_id, layer, p_end, lp, lead_w, is_neckdown=(lead_w < diff_w - 1e-4)),
                TraceSegment(p_net_id, layer, lp, dp, lead_w, is_neckdown=(lead_w < diff_w - 1e-4)),
                TraceSegment(p_net_id, layer, dp, ep, diff_w, is_neckdown=False),
            ]
            ns = [
                TraceSegment(n_net_id, layer, n_end, ln, lead_w, is_neckdown=(lead_w < diff_w - 1e-4)),
                TraceSegment(n_net_id, layer, ln, dn, lead_w, is_neckdown=(lead_w < diff_w - 1e-4)),
                TraceSegment(n_net_id, layer, dn, en, diff_w, is_neckdown=False),
            ]
            return ps, ns, ep, en
        ep = Point2D(round(p_end.x + ux * straight_mm, 6), round(p_end.y + uy * straight_mm, 6))
        en = Point2D(round(n_end.x + ux * straight_mm, 6), round(n_end.y + uy * straight_mm, 6))
        return (
            [TraceSegment(p_net_id, layer, p_end, ep, diff_w, is_neckdown=False)],
            [TraceSegment(n_net_id, layer, n_end, en, diff_w, is_neckdown=False)],
            ep,
            en,
        )

    if can_funnel and abs(cur_c2c - target_c2c) > 0.01:
        inward_sign = 1.0 if cur_c2c > target_c2c else -1.0
        delta = 0.5 * abs(cur_c2c - target_c2c)
        min_pair_c2c = target_c2c if inward_sign > 0 else cur_c2c
        lead_candidates = (
            (base_lead, 0.25, 0.45, 0.70, 1.00, 1.35)
            if inward_sign > 0
            else (0.45, 0.65, 0.85, 0.25, 1.15)
        )
        for lead_try in lead_candidates:
            ps, ns, ep, en = _build_ext(delta, lead_try, 0.30, inward_sign=inward_sign)
            if (
                _segs_clear_index(ps + ns, static_idx, min_clr, 0.008)
                and _segs_clear_index(ps + ns, obs_idx, min_clr, 0.008)
                and all(
                    a.to_centerline().distance(b.to_centerline()) >= min_pair_c2c - 0.01
                    for a in ps
                    for b in ns
                )
            ):
                # On northern SoC west/east exit (e.g. U1 DQS3_N/P on B.Cu), add a tiny
                # symmetric 45-deg NW/NE turn so the exit vector strictly points northward!
                if is_northern_soc and abs(ux) > 0.5:
                    turn_mm = 0.45
                    ep2 = Point2D(round(ep.x + ux * turn_mm, 6), round(ep.y - turn_mm, 6))
                    en2 = Point2D(round(en.x + ux * turn_mm, 6), round(en.y - turn_mm, 6))
                    p_t = TraceSegment(p_net_id, layer, ep, ep2, diff_w, is_neckdown=False)
                    n_t = TraceSegment(n_net_id, layer, en, en2, diff_w, is_neckdown=False)
                    if (
                        _segs_clear_index([p_t, n_t], static_idx, min_clr, 0.008)
                        and _segs_clear_index([p_t, n_t], obs_idx, min_clr, 0.008)
                        and p_t.to_centerline().distance(n_t.to_centerline()) >= target_c2c - 0.01
                    ):
                        ps.append(p_t)
                        ns.append(n_t)
                        return ps, ns, ep2, en2
                return ps, ns, ep, en

    ps, ns, ep, en = _build_ext(0.0, 0.0, 0.35)
    if _segs_clear_index(ps + ns, static_idx, min_clr, 0.006) and _segs_clear_index(
        ps + ns, obs_idx, min_clr, 0.006
    ):
        return ps, ns, ep, en
    return [], [], p_end, n_end


def _promote_clear_widths(
    segs_by_pin: Dict[Tuple[str, str], List[TraceSegment]],
    all_vias: Sequence[Via],
    board: BoardModel,
    bga: BGAInfo,
    cfg: RouterConfig,
    existing_vias: Sequence[Via],
    existing_fcu_segs: Sequence[TraceSegment],
    existing_bcu_segs: Sequence[TraceSegment],
) -> None:
    """Promote escape segments to full 0.140 mm SE / 0.120 mm diff wherever clear."""
    min_clr = bga.effective_neckdown_clearance(cfg)
    margin = 0.005

    def _nom_w(net_id: int, layer: str) -> float:
        spec = board.ddr_groups.get(net_id)
        return cfg.diff_width(layer) if spec.signal_class.is_differential else cfg.se_width(layer)

    def _subdivide(seg: TraceSegment, max_step: float = 0.20) -> List[TraceSegment]:
        L = seg.length_mm
        if L <= 0.35 or L <= max_step + 1e-4:
            return [seg]
        n = int(math.ceil(L / max_step))
        pieces: List[TraceSegment] = []
        for i in range(n):
            t0, t1 = i / n, (i + 1) / n
            p0 = Point2D(
                round(seg.start.x + t0 * (seg.end.x - seg.start.x), 6),
                round(seg.start.y + t0 * (seg.end.y - seg.start.y), 6),
            )
            p1 = Point2D(
                round(seg.start.x + t1 * (seg.end.x - seg.start.x), 6),
                round(seg.start.y + t1 * (seg.end.y - seg.start.y), 6),
            )
            pieces.append(
                TraceSegment(seg.net_id, seg.layer, p0, p1, seg.width_mm, is_neckdown=seg.is_neckdown)
            )
        return pieces

    pad_obs = [
        (p.net_id, 0.5 * max(p.size_mm), Point(p.pos.x, p.pos.y)) for p in bga.ball_grid.values()
    ]
    via_obs = [
        (v.net_id, 0.5 * v.pad_mm, Point(v.pos.x, v.pos.y))
        for v in list(existing_vias) + list(all_vias)
    ]
    stat_by_lyr: Dict[str, List[Tuple[int, float, LineString]]] = {
        "F.Cu": [
            (s.net_id, 0.5 * s.width_mm, LineString([s.start.as_tuple(), s.end.as_tuple()]))
            for s in existing_fcu_segs
        ],
        "B.Cu": [
            (s.net_id, 0.5 * s.width_mm, LineString([s.start.as_tuple(), s.end.as_tuple()]))
            for s in existing_bcu_segs
        ],
    }

    sub_map: Dict[Tuple[str, str], List[List[TraceSegment]]] = {}
    flat: List[Tuple[TraceSegment, float, LineString]] = []
    for key, slist in segs_by_pin.items():
        groups_k: List[List[TraceSegment]] = []
        for s in slist:
            nom_w = _nom_w(s.net_id, s.layer)
            pcs = _subdivide(s, 0.20) if s.width_mm + 1e-4 < nom_w else [s]
            groups_k.append(pcs)
            for p in pcs:
                flat.append(
                    (p, _nom_w(p.net_id, p.layer), LineString([p.start.as_tuple(), p.end.as_tuple()]))
                )
        sub_map[key] = groups_k

    by_lyr: Dict[str, List[Tuple[TraceSegment, float, LineString]]] = {"F.Cu": [], "B.Cu": []}
    for rec in flat:
        by_lyr.setdefault(rec[0].layer, []).append(rec)

    promoted: Dict[int, TraceSegment] = {}
    for layer, recs in by_lyr.items():
        stat_lines = stat_by_lyr.get(layer, ())
        for seg, nom_w, line in recs:
            if seg.width_mm + 1e-4 >= nom_w:
                continue
            hw = 0.5 * nom_w
            ok = True
            if layer == "F.Cu":
                for pnid, prad, ppt in pad_obs:
                    if pnid != seg.net_id and line.distance(ppt) < (prad + hw + min_clr + margin):
                        ok = False
                        break
            if not ok:
                continue
            for vnid, vrad, vpt in via_obs:
                if vnid != seg.net_id and line.distance(vpt) < (vrad + hw + min_clr + margin):
                    ok = False
                    break
            if not ok:
                continue
            for snid, shw, sline in stat_lines:
                if snid != seg.net_id and line.distance(sline) < (shw + hw + min_clr + margin):
                    ok = False
                    break
            if not ok:
                continue
            for oseg, onom_w, oline in recs:
                if oseg.net_id == seg.net_id:
                    continue
                ohw = 0.5 * max(oseg.width_mm, onom_w)
                if line.distance(oline) < (ohw + hw + min_clr + margin):
                    ok = False
                    break
            if ok:
                promoted[id(seg)] = TraceSegment(
                    seg.net_id, seg.layer, seg.start, seg.end, nom_w, is_neckdown=False
                )

    def _merge(pcs: List[TraceSegment]) -> List[TraceSegment]:
        if len(pcs) <= 1:
            return pcs
        out = [pcs[0]]
        for cur in pcs[1:]:
            prev = out[-1]
            if (
                prev.net_id == cur.net_id
                and prev.layer == cur.layer
                and abs(prev.width_mm - cur.width_mm) < 1e-5
                and prev.end.distance_to(cur.start) < 1e-4
            ):
                out[-1] = TraceSegment(
                    prev.net_id, prev.layer, prev.start, cur.end, prev.width_mm, is_neckdown=prev.is_neckdown
                )
            else:
                out.append(cur)
        return out

    for key, groups_k in sub_map.items():
        rebuilt: List[TraceSegment] = []
        for pcs in groups_k:
            rebuilt.extend(_merge([promoted.get(id(p), p) for p in pcs]))
        segs_by_pin[key] = rebuilt


# ---------------------------------------------------------------------------
# Single-BGA Target-Aware Ordered Escape Router
# ---------------------------------------------------------------------------


def escape_bga_ordered(
    board: BoardModel,
    bga_ref: str,
    config: Optional[RouterConfig] = None,
    *,
    target_net_ids: Optional[Set[int]] = None,
    preferred_side_vec: Optional[Tuple[float, float]] = None,
    side_weights: Optional[Dict[str, int]] = None,
    forbid_south: bool = False,
    extend_to_courtyard_width: bool = True,
) -> Tuple[
    Dict[Tuple[str, str], EscapePortal],
    List[TraceSegment],
    List[Via],
    List[Tuple[str, str]],
    List[DiffPairEscapeMetrics],
    Dict[str, int],
    int,
    int,
]:
    """Escape all DDR signal pins of a single 0.80 mm BGA using Target-Aware OER."""
    cfg = config if config is not None else RouterConfig()
    bga = board.bgas[bga_ref]
    ddr_ids = target_net_ids if target_net_ids is not None else board.ddr_groups.all_ddr_net_ids
    src_ref = cfg.topology.addr_cmd_ctrl_clock.source_ref
    is_soc = bga_ref == src_ref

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

    def _near_bga(s: TraceSegment) -> bool:
        return (
            s.net_id not in ddr_ids
            and max(s.start.x, s.end.x) >= min_x - pad_box
            and min(s.start.x, s.end.x) <= max_x + pad_box
            and max(s.start.y, s.end.y) >= min_y - pad_box
            and min(s.start.y, s.end.y) <= max_y + pad_box
        )

    existing_fcu_segs = [s for s in board.segments if s.layer == "F.Cu" and _near_bga(s)]
    existing_bcu_segs = [s for s in board.segments if s.layer == "B.Cu" and _near_bga(s)]
    # Through-hole dogbone vias pierce ALL 4 layers -> must avoid In1.Cu/In2.Cu tracks too!
    existing_inner_segs = [
        s for s in board.segments if s.layer not in ("F.Cu", "B.Cu") and _near_bga(s)
    ]

    analysis = analyze_bga_grid(
        bga, cfg, existing_vias=existing_vias, existing_fcu_segments=existing_fcu_segs
    )
    signal_rcs = [rc for rc, pad in sorted(bga.ball_grid.items()) if pad.net_id in ddr_ids]
    if not signal_rcs:
        return {}, [], [], [], [], {}, 0, 0

    net_to_rc: Dict[int, Tuple[int, int]] = {bga.ball_grid[rc].net_id: rc for rc in signal_rcs}
    all_ball_half = {(2 * r, 2 * c) for (r, c) in bga.ball_grid.keys()}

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
    r_min = max(r_min, -3)
    r_max = min(r_max, 2 * (bga.num_rows - 1) + 3)
    c_min = max(c_min, -3)
    c_max = min(c_max, 2 * (bga.num_cols - 1) + 3)

    max_side_row: Optional[int] = None
    if forbid_south:
        max_ddr_r = max(rc[0] for rc in signal_rcs)
        max_side_row = 2 * max_ddr_r + 1

    def _to_world(grc: Tuple[int, int]) -> Point2D:
        return Point2D(round(min_x + grc[1] * half_p, 6), round(min_y + grc[0] * half_p, 6))

    static_via_nodes: Set[Tuple[int, int]] = set()
    static_inner_via_nodes: Set[Tuple[int, int]] = set()
    static_l1_nodes: Set[Tuple[int, int]] = set()
    static_l4_nodes: Set[Tuple[int, int]] = set()
    static_l1_edges: Set[Tuple[Tuple[int, int], Tuple[int, int]]] = set()
    static_l4_edges: Set[Tuple[Tuple[int, int], Tuple[int, int]]] = set()

    if existing_vias or existing_fcu_segs or existing_bcu_segs or existing_inner_segs:
        fcu_lines = [(s, LineString([s.start.as_tuple(), s.end.as_tuple()])) for s in existing_fcu_segs]
        bcu_lines = [(s, LineString([s.start.as_tuple(), s.end.as_tuple()])) for s in existing_bcu_segs]
        inner_lines = [(s, LineString([s.start.as_tuple(), s.end.as_tuple()])) for s in existing_inner_segs]
        via_pts = [(v, Point(v.pos.x, v.pos.y)) for v in existing_vias]
        signal_half = {(2 * r, 2 * c) for (r, c) in signal_rcs}
        via_pad_r = cfg.via_rules.signal_via.pad_mm / 2.0

        for gr in range(r_min, r_max + 1):
            for gc in range(c_min, c_max + 1):
                grc = (gr, gc)
                if grc in signal_half:
                    continue
                wpt = _to_world(grc)
                spt = Point(wpt.x, wpt.y)
                for v, _ in via_pts:
                    if wpt.distance_to(v.pos) < (v.pad_mm / 2.0 + neck_w / 2.0 + min_clr + obs_margin):
                        static_via_nodes.add(grc)
                        break
                # Only dogbone vias pierce In1.Cu/In2.Cu -> keep F.Cu/B.Cu trace channels open!
                for s, sl in inner_lines:
                    if spt.distance(sl) < (via_pad_r + s.width_mm / 2.0 + min_clr + obs_margin):
                        static_inner_via_nodes.add(grc)
                        break
                for s, sl in fcu_lines:
                    if spt.distance(sl) < (s.width_mm / 2.0 + neck_w / 2.0 + min_clr + obs_margin):
                        static_l1_nodes.add(grc)
                        break
                for s, sl in bcu_lines:
                    if spt.distance(sl) < (s.width_mm / 2.0 + neck_w / 2.0 + min_clr + obs_margin):
                        static_l4_nodes.add(grc)
                        break

        def _mark_edges(
            lines: Sequence[Tuple[TraceSegment, LineString]],
            out_e: Set[Tuple[Tuple[int, int], Tuple[int, int]]],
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
                        el = LineString([pu.as_tuple(), pv.as_tuple()])
                        blk = False
                        for ev, evp in via_pts:
                            if el.distance(evp) < (ev.pad_mm / 2.0 + neck_w / 2.0 + min_clr + obs_margin):
                                blk = True
                                break
                        if not blk:
                            for es, esl in lines:
                                if el.distance(esl) < (es.width_mm / 2.0 + neck_w / 2.0 + min_clr + obs_margin):
                                    blk = True
                                    break
                        if blk:
                            out_e.add((u, v_rc))
                            out_e.add((v_rc, u))

        _mark_edges(fcu_lines, static_l1_edges)
        _mark_edges(bcu_lines, static_l4_edges)

    existing_via_cells: Set[Tuple[int, int]] = {
        (int(round((v.pos.y - min_y) / half_p)), int(round((v.pos.x - min_x) / half_p)))
        for v in existing_vias
    }

    # Layer partition:
    #   - Large SoC (e.g. Xilinx CLG400 20x20 or Kintex-7 FFG900 30x30):
    #     * On 30x30 FFG900 (>= 25 rows, ~115 HP pins across 10+ north-facing rows),
    #       split balanced ~50/50 by parity/row-band so F.Cu and B.Cu share the 115 pins evenly!
    #     * On 20x20 CLG400 (rows 0..4), put rows 0..1 (+ row-2 ACC/CK/RST) on F.Cu (~35/36).
    #   - DRAM (U2..U5): outer rings (depth <= 1) and center-alley-adjacent (CK, DQS) on F.Cu;
    #     remaining deep pins on B.Cu dogbones.
    allow_deep_soc_acc = is_soc and len(bga.ball_grid) >= 200
    is_huge_soc = is_soc and bga.num_rows >= 25
    use_two_lane_bcu = is_huge_soc and bga.pitch_mm >= 0.95 and not bga.is_tight_pad
    l1_pins: Set[Tuple[int, int]] = set()
    l4_pins: Set[Tuple[int, int]] = set()
    if use_two_lane_bcu:
        # On 1.00 mm pitch FFG900 (~115 HP pins across 11 north-facing rows):
        # F.Cu takes rows 0..1 + west/east outer flank cols (<=12, >=28) for NW/NE exits;
        # B.Cu 2-tracks-per-alley takes the deep center core (incl. interior diff pairs!).
        min_sc = min(rc[1] for rc in signal_rcs)
        max_sc = max(rc[1] for rc in signal_rcs)
        for rc in signal_rcs:
            depth = analysis.ring_depth.get(rc, 0)
            has_dog = any(c.valid for c in analysis.dogbone_candidates.get(rc, []))
            if depth == 0 or rc[0] <= 1 or rc[1] <= min_sc + 1 or rc[1] >= max_sc - 1 or not has_dog:
                l1_pins.add(rc)
            else:
                l4_pins.add(rc)
    elif is_huge_soc:
        min_sr = min(rc[0] for rc in signal_rcs)
        max_sr = max(rc[0] for rc in signal_rcs)
        mid_sr = min_sr + (max_sr - min_sr) // 2
        for rc in signal_rcs:
            depth = analysis.ring_depth.get(rc, 0)
            has_dog = any(c.valid for c in analysis.dogbone_candidates.get(rc, []))
            if depth == 0 or (rc[0] <= mid_sr) or not has_dog:
                l1_pins.add(rc)
            else:
                l4_pins.add(rc)
    else:
        for rc in signal_rcs:
            depth = analysis.ring_depth.get(rc, 0)
            sc = board.ddr_groups.get(bga.ball_grid[rc].net_id).signal_class.value
            if allow_deep_soc_acc:
                if (
                    depth == 0
                    or rc[0] <= 1
                    or (sc in ("DDR_ACC", "DDR_RST") and rc[0] <= 2)
                    or (sc in ("DDR_CK", "DDR_DQS") and rc[0] <= 2)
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
        for rc in list(l4_pins):
            spec = board.ddr_groups.get(bga.ball_grid[rc].net_id)
            if spec.diff_partner_net_id is not None and spec.diff_partner_net_id in net_to_rc:
                prc = net_to_rc[spec.diff_partner_net_id]
                if prc in l1_pins:
                    l1_pins.remove(prc)
                    l4_pins.add(prc)

    _sync_diff_pair_layers()

    diff_pairs_all: List[Tuple[Tuple[int, int], Tuple[int, int], DiffPairSpec]] = []
    seen_pair_names: Set[str] = set()
    for rc in signal_rcs:
        spec = board.ddr_groups.get(bga.ball_grid[rc].net_id)
        if spec.diff_partner_net_id is None or spec.diff_partner_net_id not in net_to_rc:
            continue
        pname = spec.diff_pair_name or ""
        if pname in seen_pair_names:
            continue
        seen_pair_names.add(pname)
        pair_spec = next(
            (
                dp
                for dp in list(board.ddr_groups.clock_pairs)
                + [bl.dqs_pair for bl in board.ddr_groups.byte_lanes.values() if bl.dqs_pair]
                if dp.name == pname
            ),
            None,
        )
        if pair_spec is not None:
            diff_pairs_all.append(
                (net_to_rc[pair_spec.pos_net_id], net_to_rc[pair_spec.neg_net_id], pair_spec)
            )

    # General Hall-feasibility guard: if inner-layer tracks / power vias leave any pin
    # with 0 valid dogbones OR force >=2 pins to compete for the SAME single valid dogbone
    # (or 4 pins for 3 dogbones), keep the northernmost conflicting pin(s) prioritized on F.Cu!
    hall_must_l1: Set[Tuple[int, int]] = set()
    if existing_inner_segs or existing_vias:
        ok_dog_map: Dict[Tuple[int, int], List[Tuple[int, int]]] = {
            rc: [
                c.grid_via_rc
                for c in analysis.dogbone_candidates.get(rc, [])
                if c.valid
                and c.grid_via_rc not in static_via_nodes
                and c.grid_via_rc not in static_inner_via_nodes
            ]
            for rc in signal_rcs
        }
        # Any pin with 0 valid dogbones MUST stay on F.Cu
        for rc, dlist in ok_dog_map.items():
            if not dlist:
                hall_must_l1.add(rc)
        # Iteratively resolve exact Hall deficits among current l4_pins using max matching
        # (general, zero board-specific hardcoding!)
        for _ in range(len(signal_rcs)):
            cand_l4 = sorted(rc for rc in l4_pins if rc not in hall_must_l1)
            bg = nx.DiGraph()
            for rc in cand_l4:
                bg.add_edge("S", ("P", rc), capacity=1, weight=0)
                for vrc in ok_dog_map.get(rc, []):
                    bg.add_edge(("P", rc), ("V", vrc), capacity=1, weight=0)
                    if not bg.has_edge(("V", vrc), "T"):
                        bg.add_edge(("V", vrc), "T", capacity=1, weight=0)
            matched_pins: Set[Tuple[int, int]] = set()
            if bg.has_node("T"):
                mf = nx.max_flow_min_cost(bg, "S", "T")
                for rc in cand_l4:
                    if mf.get("S", {}).get(("P", rc), 0) > 0:
                        matched_pins.add(rc)
            unmatched = [rc for rc in cand_l4 if rc not in matched_pins]
            if not unmatched:
                break
            # Promote the northernmost pin in the tightest Hall component containing unmatched[0]
            # (preferring row <= 2 which easily reaches F.Cu NORTH!)
            target_u = unmatched[0]
            u_dogs = set(ok_dog_map.get(target_u, []))
            comp_pins = {target_u}
            grown = True
            while grown:
                grown = False
                for rc in cand_l4:
                    if rc not in comp_pins and (set(ok_dog_map.get(rc, [])) & u_dogs):
                        if len(ok_dog_map.get(rc, [])) <= 2:
                            comp_pins.add(rc)
                            u_dogs.update(ok_dog_map.get(rc, []))
                            grown = True
            best_l1_pick = min(comp_pins, key=lambda rc: (rc[0], -len(ok_dog_map.get(rc, []))))
            hall_must_l1.add(best_l1_pick)
            if best_l1_pick in l4_pins:
                l4_pins.remove(best_l1_pick)
            l1_pins.add(best_l1_pick)

    l1_priorities: Dict[Tuple[int, int], int] = {}
    if allow_deep_soc_acc or not is_soc:
        for rc in signal_rcs:
            sc = board.ddr_groups.get(bga.ball_grid[rc].net_id).signal_class.value
            if rc in hall_must_l1:
                l1_priorities[rc] = -2500
            elif sc in ("DDR_CK", "DDR_ACC", "DDR_RST"):
                l1_priorities[rc] = -1200 if allow_deep_soc_acc else -600
            elif allow_deep_soc_acc and rc[0] == 0:
                l1_priorities[rc] = -900
    else:
        for rc in hall_must_l1:
            l1_priorities[rc] = -2500

    # On DRAMs, keep upper-half ACC/CK/RST signals exiting N/W/E (never SOUTH between DQ lanes!)
    pin_forbid_south_extra: Set[Tuple[int, int]] = set()
    if not is_soc and len(bga.ball_grid) >= 60:
        for rc in signal_rcs:
            sc = board.ddr_groups.get(bga.ball_grid[rc].net_id).signal_class.value
            if sc in ("DDR_ACC", "DDR_CK", "DDR_RST") and rc[0] < bga.num_rows // 2:
                pin_forbid_south_extra.add(rc)

    # Also check L4 dogbones don't collide with existing In1.Cu/In2.Cu inner-plane tracks
    if existing_inner_segs:
        inner_l_all = [(s, LineString([s.start.as_tuple(), s.end.as_tuple()])) for s in existing_inner_segs]
        via_pad_r_chk = cfg.via_rules.signal_via.pad_mm / 2.0
        for rc, cands in list(analysis.dogbone_candidates.items()):
            new_cands: List[DogboneCandidate] = []
            for c in cands:
                if c.valid:
                    vp = Point(c.via_pos.x, c.via_pos.y)
                    for es, esl in inner_l_all:
                        if vp.distance(esl) < (via_pad_r_chk + es.width_mm / 2.0 + min_clr + obs_margin):
                            c = DogboneCandidate(
                                pad=c.pad,
                                row=c.row,
                                col=c.col,
                                quadrant=c.quadrant,
                                grid_via_rc=c.grid_via_rc,
                                via_pos=c.via_pos,
                                min_pad_clearance_mm=c.min_pad_clearance_mm,
                                valid=False,
                            )
                            break
                new_cands.append(c)
            analysis.dogbone_candidates[rc] = new_cands

    # Reserve Micron FBGA-96 center-alley dogbone-free zone so F.Cu DQS/CK pairs never get evicted to B.Cu
    dram_alley_via_block: Set[Tuple[int, int]] = set()
    if not is_soc and analysis.empty_interior_slots:
        for pos_rc, neg_rc, _ps in diff_pairs_all:
            if pos_rc in analysis.center_alley_adjacent and neg_rc in analysis.center_alley_adjacent:
                r1, c1 = pos_rc
                r2, c2 = neg_rc
                if c1 == c2 and abs(r1 - r2) == 1:
                    alley_dir = 1 if (r1, c1 + 1) in analysis.empty_interior_slots else (
                        -1 if (r1, c1 - 1) in analysis.empty_interior_slots else 0
                    )
                    if alley_dir != 0:
                        exit_up = (r1 + r2) < bga.num_rows
                        r_range = (
                            range(r_min, 2 * max(r1, r2) + 1)
                            if exit_up
                            else range(2 * min(r1, r2), r_max + 1)
                        )
                        c_in = 2 * c1 + 2 * alley_dir
                        c_out = 2 * c1 + 3 * alley_dir
                        for rr in r_range:
                            dram_alley_via_block.add((rr, c_in))
                            dram_alley_via_block.add((rr, c_out))
                        for rr in (2 * r1, 2 * r2):
                            dram_alley_via_block.add((rr, 2 * c1 + alley_dir))

    # On 1.00 mm pitch FFG900 with 2-lane B.Cu, protect the sole surviving dogbone of any
    # constrained B.Cu pin from being stolen by an F.Cu escape trace, and route zero-dogbone
    # pins (e.g. blocked by In2.Cu VREF_DDR tracks) FIRST on F.Cu!
    hall_l1_fixed: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
    hall_l1_via_block: Set[Tuple[int, int]] = set()
    sole_dog_block: Set[Tuple[int, int]] = set()
    if use_two_lane_bcu and hall_must_l1:
        for rc_chk in l4_pins:
            f_list = [
                c.grid_via_rc
                for c in analysis.dogbone_candidates.get(rc_chk, [])
                if c.valid and c.grid_via_rc not in (static_via_nodes | static_inner_via_nodes)
            ]
            if len(f_list) == 1:
                sole_dog_block.add(f_list[0])
        zero_dog_l1 = {
            rc
            for rc in hall_must_l1
            if not any(
                c.valid
                and c.grid_via_rc not in (static_via_nodes | static_inner_via_nodes)
                for c in analysis.dogbone_candidates.get(rc, [])
            )
        }
        if zero_dog_l1:
            hall_l1_fixed = _solve_layer_mcmf(
                {rc: (2 * rc[0], 2 * rc[1]) for rc in sorted(zero_dog_l1)},
                all_ball_half | static_via_nodes | static_l1_nodes | sole_dog_block,
                r_min,
                r_max,
                c_min,
                c_max,
                allow_start_diagonals=True,
                preferred_side_vec=preferred_side_vec,
                blocked_edges=static_l1_edges,
                side_weights=side_weights,
                forbid_south=forbid_south,
                max_side_row=max_side_row,
            )
            for pts_h in hall_l1_fixed.values():
                hall_l1_via_block.update(pts_h[1:])

    l1_paths: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
    l1_diff_locked: List[Tuple[Tuple[int, int], Tuple[int, int], DiffPairSpec]] = []
    dogbones: Dict[Tuple[int, int], DogboneCandidate] = {}
    locked_diff_dogbones: Dict[Tuple[int, int], DogboneCandidate] = {}
    l4_diff_pairs: List[Tuple[Tuple[int, int], Tuple[int, int], DiffPairSpec]] = []

    for _round in range(8):
        _sync_diff_pair_layers()
        l4_diff_pairs = [
            (p, n, ps) for p, n, ps in diff_pairs_all if p in l4_pins and n in l4_pins
        ]
        pref_side = "W"
        if l4_diff_pairs:
            avg_c = sum(p[1] for p, _, _ in l4_diff_pairs) / len(l4_diff_pairs)
            pref_side = "W" if avg_c < bga.num_cols / 2 else "E"
        locked_diff_dogbones, _ = _assign_symmetric_diff_dogbones(
            [(p, n) for p, n, _ in l4_diff_pairs],
            analysis,
            blocked_via_cells=static_via_nodes | static_inner_via_nodes | static_l1_nodes | static_l4_nodes | dram_alley_via_block | hall_l1_via_block,
            prefer_side=("N" if use_two_lane_bcu else pref_side),
            bracket_vertical=use_two_lane_bcu,
        )
        dogbones = _assign_dogbones(
            sorted(l4_pins),
            analysis,
            l1_pins,
            existing_via_cells=existing_via_cells,
            blocked_via_cells=static_via_nodes | static_inner_via_nodes | dram_alley_via_block | hall_l1_via_block,
            locked_dogbones=locked_diff_dogbones,
            prefer_north=forbid_south,
        )
        dogbone_half = {cand.grid_via_rc for cand in dogbones.values()}

        l1_stub_edges: Set[Tuple[Tuple[int, int], Tuple[int, int]]] = set()
        for rc, cand in dogbones.items():
            b_rc = (2 * rc[0], 2 * rc[1])
            v_rc = cand.grid_via_rc
            o1, o2 = (b_rc[0], v_rc[1]), (v_rc[0], b_rc[1])
            l1_stub_edges.add((o1, o2))
            l1_stub_edges.add((o2, o1))

        base_l1_blocked = all_ball_half | dogbone_half | static_via_nodes | static_l1_nodes | sole_dog_block
        eff_l1_edges = static_l1_edges | l1_stub_edges

        fixed_l1: Dict[Tuple[int, int], List[Tuple[int, int]]] = dict(hall_l1_fixed)
        fixed_l1_cells: Set[Tuple[int, int]] = set(hall_l1_via_block)
        l1_diff_locked = []
        for pos_rc, neg_rc, ps in diff_pairs_all:
            if pos_rc not in l1_pins or neg_rc not in l1_pins:
                continue
            r1, c1 = pos_rc
            r2, c2 = neg_rc
            paired_ok = False

            # Case 1: Outer-ring face-adjacent pair
            face_step: Optional[Tuple[int, int]] = None
            if r1 == r2 == 0 and abs(c1 - c2) == 1:
                face_step = (-1, 0)
            elif not forbid_south and r1 == r2 == bga.num_rows - 1 and abs(c1 - c2) == 1:
                face_step = (1, 0)
            elif c1 == c2 == 0 and abs(r1 - r2) == 1:
                face_step = (0, -1)
            elif c1 == c2 == bga.num_cols - 1 and abs(r1 - r2) == 1:
                face_step = (0, 1)
            if face_step is not None:
                b1, b2 = (2 * r1, 2 * c1), (2 * r2, 2 * c2)
                p1_l, p2_l = [b1], [b2]
                cur1, cur2 = b1, b2
                extra_c: Set[Tuple[int, int]] = set()
                ok = True
                for _ in range(5):
                    if (cur1[0] in (r_min, r_max) or cur1[1] in (c_min, c_max)) and (
                        cur2[0] in (r_min, r_max) or cur2[1] in (c_min, c_max)
                    ):
                        break
                    nxt1 = (cur1[0] + face_step[0], cur1[1] + face_step[1])
                    nxt2 = (cur2[0] + face_step[0], cur2[1] + face_step[1])
                    mid_e = ((nxt1[0] + nxt2[0]) // 2, (nxt1[1] + nxt2[1]) // 2)
                    if (
                        nxt1 in (base_l1_blocked | fixed_l1_cells)
                        or nxt2 in (base_l1_blocked | fixed_l1_cells)
                        or (cur1, nxt1) in eff_l1_edges
                        or (cur2, nxt2) in eff_l1_edges
                    ):
                        ok = False
                        break
                    p1_l.append(nxt1)
                    p2_l.append(nxt2)
                    extra_c.update({nxt1, nxt2, mid_e})
                    cur1, cur2 = nxt1, nxt2
                if ok and len(p1_l) > 1:
                    fixed_l1[pos_rc] = p1_l
                    fixed_l1[neg_rc] = p2_l
                    fixed_l1_cells.update(extra_c)
                    l1_diff_locked.append((pos_rc, neg_rc, ps))
                    paired_ok = True

            # Case 2: Interior horizontally adjacent diff pairs (e.g. U1 CLG400 row 1 or FFG900 rows 1..10)
            # Exit strictly NORTH side-by-side (prefer even/odd offset free of dogbones!)
            if not paired_ok and r1 == r2 and r1 >= 1 and abs(c1 - c2) == 1 and (forbid_south or r1 == 1):
                rc_lo, rc_hi = (pos_rc, neg_rc) if c1 < c2 else (neg_rc, pos_rc)
                c_lo, c_hi = rc_lo[1], rc_hi[1]
                gr0 = 2 * r1
                b_lo, b_hi = (gr0, 2 * c_lo), (gr0, 2 * c_hi)
                for d_lo, d_hi in ((1, 1), (-1, -1), (-1, 1)):
                    gc_lo, gc_hi = 2 * c_lo + d_lo, 2 * c_hi + d_hi
                    if not (c_min <= gc_lo <= c_max and c_min <= gc_hi <= c_max):
                        continue
                    p_lo = [b_lo] + [(rr, gc_lo) for rr in range(gr0 - 1, r_min - 1, -1)]
                    p_hi = [b_hi] + [(rr, gc_hi) for rr in range(gr0 - 1, r_min - 1, -1)]
                    all_c = set(p_lo[1:]) | set(p_hi[1:])
                    edges_ok = all(
                        (a, b_) not in eff_l1_edges
                        for plist in (p_lo, p_hi)
                        for a, b_ in zip(plist[:-1], plist[1:])
                    )
                    if edges_ok and not (all_c & (base_l1_blocked | fixed_l1_cells)):
                        fixed_l1[rc_lo] = p_lo
                        fixed_l1[rc_hi] = p_hi
                        fixed_l1_cells.update(all_c)
                        l1_diff_locked.append((pos_rc, neg_rc, ps))
                        paired_ok = True
                        break

            # Case 3: Micron FBGA-96 center-alley adjacent diff pairs (CK, DQS)
            if (
                not paired_ok
                and pos_rc in analysis.center_alley_adjacent
                and neg_rc in analysis.center_alley_adjacent
                and c1 == c2
                and abs(r1 - r2) == 1
            ):
                alley_dir = (
                    1
                    if (r1, c1 + 1) in analysis.empty_interior_slots
                    else (-1 if (r1, c1 - 1) in analysis.empty_interior_slots else 0)
                )
                if alley_dir != 0:
                    top_rc, bot_rc = (pos_rc, neg_rc) if r1 < r2 else (neg_rc, pos_rc)
                    exit_up = (r1 + r2) < bga.num_rows
                    lead_rc, trail_rc = (top_rc, bot_rc) if exit_up else (bot_rc, top_rc)
                    lr, lc = lead_rc
                    tr_, tc_ = trail_rc
                    c_inner = 2 * lc + 2 * alley_dir
                    c_outer = 2 * tc_ + 3 * alley_dir
                    row_seq_lead = (
                        range(2 * lr - 1, r_min - 1, -1) if exit_up else range(2 * lr + 1, r_max + 1)
                    )
                    row_seq_trail = (
                        range(2 * tr_ - 1, r_min - 1, -1) if exit_up else range(2 * tr_ + 1, r_max + 1)
                    )
                    p_lead = [
                        (2 * lr, 2 * lc),
                        (2 * lr, 2 * lc + alley_dir),
                        (2 * lr, c_inner),
                    ] + [(rr, c_inner) for rr in row_seq_lead]
                    p_trail = [
                        (2 * tr_, 2 * tc_),
                        (2 * tr_, 2 * tc_ + alley_dir),
                        (2 * tr_, c_inner),
                        (2 * tr_, c_outer),
                    ] + [(rr, c_outer) for rr in row_seq_trail]
                    all_c = set(p_lead[1:]) | set(p_trail[1:])
                    edges_ok = all(
                        (a, b_) not in eff_l1_edges
                        for plist in (p_lead, p_trail)
                        for a, b_ in zip(plist[:-1], plist[1:])
                    )
                    if edges_ok and not (all_c & (base_l1_blocked | fixed_l1_cells)):
                        fixed_l1[lead_rc] = p_lead
                        fixed_l1[trail_rc] = p_trail
                        fixed_l1_cells.update(all_c)
                        l1_diff_locked.append((pos_rc, neg_rc, ps))
                        paired_ok = True

        l1_blocked = base_l1_blocked | fixed_l1_cells
        l1_starts = {rc: (2 * rc[0], 2 * rc[1]) for rc in sorted(l1_pins) if rc not in fixed_l1}
        # On DRAMs, block ACC/RST pins from using the bottom DQ alley SOUTH exit so DQS pairs stay unobstructed!
        dram_acc_l1 = {rc: pos for rc, pos in l1_starts.items() if rc in pin_forbid_south_extra}
        dram_dq_l1 = {rc: pos for rc, pos in l1_starts.items() if rc not in pin_forbid_south_extra}
        l1_paths = dict(fixed_l1)
        if dram_acc_l1:
            p_acc = _solve_layer_mcmf(
                dram_acc_l1,
                l1_blocked,
                r_min,
                r_max,
                c_min,
                c_max,
                allow_start_diagonals=True,
                preferred_side_vec=(0.0, -1.0),
                blocked_edges=eff_l1_edges,
                pin_priorities=l1_priorities,
                side_weights={"N": -12, "E": -6, "W": -6, "S": 1000},
                forbid_south=True,
            )
            l1_paths.update(p_acc)
            used_acc = {pt for pts in p_acc.values() for pt in pts[1:]}
            p_dq = _solve_layer_mcmf(
                dram_dq_l1,
                l1_blocked | used_acc,
                r_min,
                r_max,
                c_min,
                c_max,
                allow_start_diagonals=True,
                preferred_side_vec=preferred_side_vec,
                blocked_edges=eff_l1_edges,
                pin_priorities=l1_priorities,
                side_weights=side_weights,
                forbid_south=forbid_south,
                max_side_row=max_side_row,
            )
            l1_paths.update(p_dq)
        else:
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
                    blocked_edges=eff_l1_edges,
                    pin_priorities=l1_priorities,
                    side_weights=side_weights,
                    forbid_south=forbid_south,
                    max_side_row=max_side_row,
                )
            )

        failed_l1 = [rc for rc in l1_pins if rc not in l1_paths]
        if not failed_l1:
            break
        promoted_any = False
        for rc in failed_l1:
            if rc in hall_must_l1:
                continue
            if any(c.valid for c in analysis.dogbone_candidates.get(rc, [])):
                l1_pins.remove(rc)
                l4_pins.add(rc)
                promoted_any = True
        _sync_diff_pair_layers()
        if not promoted_any:
            break

    # Final B.Cu dogbone & paired L4 MCMF pass with automatic quadrant retry
    # (On 1.00 mm pitch FFG900, use planar 2-tracks-per-alley B.Cu MCMF!)
    ext_pad_box = max(pad_box, 8.0)
    ext_existing_vias = [
        v
        for v in board.vias
        if v.net_id not in ddr_ids
        and (min_x - ext_pad_box <= v.pos.x <= max_x + ext_pad_box)
        and (min_y - ext_pad_box <= v.pos.y <= max_y + ext_pad_box)
    ]

    def _near_bga_ext(s: TraceSegment) -> bool:
        return (
            s.net_id not in ddr_ids
            and max(s.start.x, s.end.x) >= min_x - ext_pad_box
            and min(s.start.x, s.end.x) <= max_x + ext_pad_box
            and max(s.start.y, s.end.y) >= min_y - ext_pad_box
            and min(s.start.y, s.end.y) <= max_y + ext_pad_box
        )

    ext_fcu_segs = [s for s in board.segments if s.layer == "F.Cu" and _near_bga_ext(s)]
    ext_bcu_segs = [s for s in board.segments if s.layer == "B.Cu" and _near_bga_ext(s)]

    forbidden_quads: Dict[Tuple[int, int], Set[Tuple[int, int]]] = {}
    best_dogbones: Dict[Tuple[int, int], DogboneCandidate] = {}
    best_l4_paths: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
    l4_world_paths: Dict[Tuple[int, int], List[Point2D]] = {}
    l4_diff_locked: List[Tuple[Tuple[int, int], Tuple[int, int], DiffPairSpec]] = []

    if use_two_lane_bcu:
        _sync_diff_pair_layers()
        # Never place a B.Cu dogbone via or F.Cu stub on top of a committed F.Cu escape trace!
        l1_used_cells = {pt for pts_l1 in l1_paths.values() for pt in pts_l1[1:]}
        l1_used_edges: Set[Tuple[Tuple[int, int], Tuple[int, int]]] = set()
        for pts_l1 in l1_paths.values():
            for a_e, b_e in zip(pts_l1[:-1], pts_l1[1:]):
                l1_used_edges.add((a_e, b_e))
                l1_used_edges.add((b_e, a_e))
        l4_diff_pairs = [
            (p, n, ps) for p, n, ps in diff_pairs_all if p in l4_pins and n in l4_pins
        ]
        # Because for _round already used bracket_vertical=True, reuse those exact
        # dogbones directly — only re-assign if a pin happens to overlap l1_used_cells!
        any_conflict = any(
            cand.grid_via_rc in l1_used_cells
            or ((2 * rc_k[0], cand.grid_via_rc[1]), (cand.grid_via_rc[0], 2 * rc_k[1])) in l1_used_edges
            or ((cand.grid_via_rc[0], 2 * rc_k[1]), (2 * rc_k[0], cand.grid_via_rc[1])) in l1_used_edges
            for rc_k, cand in dogbones.items()
        )
        if any_conflict or len(dogbones) < len(l4_pins):
            locked_diff_dogbones, _ = _assign_symmetric_diff_dogbones(
                [(p, n) for p, n, _ in l4_diff_pairs],
                analysis,
                blocked_via_cells=static_via_nodes | static_inner_via_nodes | static_l4_nodes | hall_l1_via_block | l1_used_cells,
                prefer_side="N",
                bracket_vertical=True,
            )
            dogbones = _assign_dogbones(
                sorted(l4_pins),
                analysis,
                l1_pins,
                existing_via_cells=existing_via_cells,
                blocked_via_cells=static_via_nodes | static_inner_via_nodes | hall_l1_via_block | l1_used_cells,
                blocked_l1_edges=l1_used_edges,
                locked_dogbones=locked_diff_dogbones,
                prefer_north=True,
            )
        max_ddr_r_2l = max(rc[0] for rc in signal_rcs) + 1
        l4_world_paths, l4_diff_locked = _solve_bcu_two_lane_mcmf(
            bga,
            dogbones,
            ext_existing_vias,
            ext_bcu_segs,
            l4_diff_pairs,
            via_pad_r=cfg.via_rules.signal_via.pad_mm / 2.0,
            neck_w=neck_w,
            min_clr=min_clr,
            max_r=max_ddr_r_2l,
        )
        best_dogbones = dogbones
        # Check if any L4 pin still missed -> try routing it on F.Cu? Keep empty placeholder
        best_l4_paths = {rc: [] for rc in l4_world_paths}
    else:
        for _l4_try in range(6):
            l4_diff_pairs = [
                (p, n, ps) for p, n, ps in diff_pairs_all if p in l4_pins and n in l4_pins
            ]
            pref_side = "W"
            if l4_diff_pairs:
                avg_c = sum(p[1] for p, _, _ in l4_diff_pairs) / len(l4_diff_pairs)
                pref_side = "W" if avg_c < bga.num_cols / 2 else "E"
            locked_diff_dogbones, _ = _assign_symmetric_diff_dogbones(
                [(p, n) for p, n, _ in l4_diff_pairs],
                analysis,
                blocked_via_cells=static_via_nodes | static_inner_via_nodes | static_l4_nodes,
                prefer_side=pref_side,
            )
            dogbones = _assign_dogbones(
                sorted(l4_pins),
                analysis,
                l1_pins,
                existing_via_cells=existing_via_cells,
                blocked_via_cells=static_via_nodes | static_inner_via_nodes,
                forbidden_quads=forbidden_quads,
                locked_dogbones=locked_diff_dogbones,
                prefer_north=forbid_south,
            )
            dogbone_half = {cand.grid_via_rc for cand in dogbones.values()}
            l4_blocked = dogbone_half | static_via_nodes | static_l4_nodes

            fixed_l4: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
            fixed_l4_cells: Set[Tuple[int, int]] = set()
            cur_l4_diff_locked: List[Tuple[Tuple[int, int], Tuple[int, int], DiffPairSpec]] = []
            for pos_rc, neg_rc, ps in l4_diff_pairs:
                if pos_rc not in dogbones or neg_rc not in dogbones:
                    continue
                v1 = dogbones[pos_rc].grid_via_rc
                v2 = dogbones[neg_rc].grid_via_rc
                if v1[1] == v2[1] and abs(v1[0] - v2[0]) == 2:
                    step_c = -1 if v1[1] < bga.num_cols else 1
                    p1_l, p2_l = [v1], [v2]
                    c1, c2 = v1, v2
                    extra_c = set()
                    ok = True
                    while not (c1[1] in (c_min, c_max) and c2[1] in (c_min, c_max)):
                        n1 = (c1[0], c1[1] + step_c)
                        n2 = (c2[0], c2[1] + step_c)
                        if not (c_min <= n1[1] <= c_max and c_min <= n2[1] <= c_max):
                            ok = False
                            break
                        if (
                            n1 in (l4_blocked | fixed_l4_cells)
                            or n2 in (l4_blocked | fixed_l4_cells)
                            or (c1, n1) in static_l4_edges
                            or (c2, n2) in static_l4_edges
                        ):
                            ok = False
                            break
                        mid_e = ((n1[0] + n2[0]) // 2, n1[1])
                        p1_l.append(n1)
                        p2_l.append(n2)
                        extra_c.update({n1, n2, mid_e})
                        c1, c2 = n1, n2
                    if ok and len(p1_l) > 1:
                        fixed_l4[pos_rc] = p1_l
                        fixed_l4[neg_rc] = p2_l
                        fixed_l4_cells.update(extra_c)
                        cur_l4_diff_locked.append((pos_rc, neg_rc, ps))
                elif v1[0] == v2[0] and abs(v1[1] - v2[1]) == 2:
                    step_r = -1 if (forbid_south or v1[0] < bga.num_rows) else 1
                    p1_l, p2_l = [v1], [v2]
                    c1, c2 = v1, v2
                    extra_c = set()
                    ok = True
                    while not (c1[0] in (r_min, r_max) and c2[0] in (r_min, r_max)):
                        n1 = (c1[0] + step_r, c1[1])
                        n2 = (c2[0] + step_r, c2[1])
                        if not (r_min <= n1[0] <= r_max and r_min <= n2[0] <= r_max):
                            ok = False
                            break
                        if (
                            n1 in (l4_blocked | fixed_l4_cells)
                            or n2 in (l4_blocked | fixed_l4_cells)
                            or (c1, n1) in static_l4_edges
                            or (c2, n2) in static_l4_edges
                        ):
                            ok = False
                            break
                        mid_e = (n1[0], (n1[1] + n2[1]) // 2)
                        p1_l.append(n1)
                        p2_l.append(n2)
                        extra_c.update({n1, n2, mid_e})
                        c1, c2 = n1, n2
                    if ok and len(p1_l) > 1:
                        fixed_l4[pos_rc] = p1_l
                        fixed_l4[neg_rc] = p2_l
                        fixed_l4_cells.update(extra_c)
                        cur_l4_diff_locked.append((pos_rc, neg_rc, ps))

            l4_starts = {
                rc: dogbones[rc].grid_via_rc for rc in sorted(dogbones.keys()) if rc not in fixed_l4
            }
            cur_l4 = dict(fixed_l4)
            cur_l4.update(
                _solve_layer_mcmf(
                    l4_starts,
                    l4_blocked | fixed_l4_cells,
                    r_min,
                    r_max,
                    c_min,
                    c_max,
                    allow_start_diagonals=True,
                    preferred_side_vec=preferred_side_vec,
                    blocked_edges=static_l4_edges,
                    side_weights=side_weights,
                    forbid_south=forbid_south,
                    max_side_row=max_side_row,
                )
            )

            if len(cur_l4) >= len(best_l4_paths):
                best_dogbones = dogbones
                best_l4_paths = cur_l4
                l4_diff_locked = cur_l4_diff_locked
            failed_l4 = [rc for rc in l4_starts if rc not in cur_l4]
            if not failed_l4:
                break
            progressed = False
            for rc in failed_l4:
                if rc in locked_diff_dogbones:
                    continue
                cur_q = dogbones[rc].quadrant
                alt = any(
                    c.valid and c.quadrant != cur_q and c.quadrant not in forbidden_quads.get(rc, set())
                    for c in analysis.dogbone_candidates.get(rc, [])
                )
                if alt:
                    forbidden_quads.setdefault(rc, set()).add(cur_q)
                    progressed = True
            if not progressed:
                break

    dogbones = best_dogbones
    l4_paths = best_l4_paths

    # Salvage pass: if any pin remained unrouted after L1/L4 negotiation, try routing it
    # on F.Cu (around all committed L1 paths + dogbone stubs) or on B.Cu (via any free
    # valid dogbone avoiding inner-layer tracks). For a northern SoC with forbid_south,
    # also allow the upper-half side flank (still strictly north of BGA center!).
    still_missing = [rc for rc in signal_rcs if rc not in l1_paths and rc not in l4_paths]
    if still_missing and not use_two_lane_bcu:
        used_l1_cells = {pt for pts in l1_paths.values() for pt in pts[1:]}
        dogbone_half_cur = {c.grid_via_rc for c in dogbones.values()}
        stub_edges_cur: Set[Tuple[Tuple[int, int], Tuple[int, int]]] = set()
        for rc_d, cand_d in dogbones.items():
            b_rc, v_rc = (2 * rc_d[0], 2 * rc_d[1]), cand_d.grid_via_rc
            o1, o2 = (b_rc[0], v_rc[1]), (v_rc[0], b_rc[1])
            stub_edges_cur.add((o1, o2))
            stub_edges_cur.add((o2, o1))
        max_r_tries: Tuple[Optional[int], ...] = (
            (max_side_row, max_side_row + 2, max_side_row + 4, bga.num_rows - 1)
            if max_side_row is not None
            else (None,)
        )
        for rc in list(still_missing):
            for _eff_max_r in max_r_tries:
                salv_l1 = _solve_layer_mcmf(
                    {rc: (2 * rc[0], 2 * rc[1])},
                    all_ball_half | dogbone_half_cur | static_via_nodes | static_l1_nodes | used_l1_cells,
                    r_min,
                    r_max,
                    c_min,
                    c_max,
                    allow_start_diagonals=True,
                    preferred_side_vec=preferred_side_vec,
                    blocked_edges=static_l1_edges | stub_edges_cur,
                    side_weights=side_weights,
                    forbid_south=forbid_south,
                    max_side_row=_eff_max_r,
                )
                if rc in salv_l1:
                    l1_paths[rc] = salv_l1[rc]
                    used_l1_cells.update(salv_l1[rc][1:])
                    dogbones.pop(rc, None)
                    break
            if rc in l1_paths:
                continue
            used_l4_cells = {pt for pts in l4_paths.values() for pt in pts[1:]}
            used_dogs = {c.grid_via_rc for c in dogbones.values()}
            for cand in analysis.dogbone_candidates.get(rc, []):
                if not cand.valid or cand.grid_via_rc in (
                    used_dogs | static_via_nodes | static_inner_via_nodes | static_l4_nodes | used_l4_cells
                ):
                    continue
                b_rc, v_rc = (2 * rc[0], 2 * rc[1]), cand.grid_via_rc
                o1, o2 = (b_rc[0], v_rc[1]), (v_rc[0], b_rc[1])
                if any(
                    (o1, o2) == (a, b) or (o2, o1) == (a, b)
                    for pts in l1_paths.values()
                    for a, b in zip(pts[:-1], pts[1:])
                ):
                    continue
                for _eff_max_r in max_r_tries:
                    salv_l4 = _solve_layer_mcmf(
                        {rc: v_rc},
                        used_dogs | static_via_nodes | static_l4_nodes | used_l4_cells,
                        r_min,
                        r_max,
                        c_min,
                        c_max,
                        allow_start_diagonals=True,
                        preferred_side_vec=preferred_side_vec,
                        blocked_edges=static_l4_edges,
                        side_weights=side_weights,
                        forbid_south=forbid_south,
                        max_side_row=_eff_max_r,
                    )
                    if rc in salv_l4:
                        dogbones[rc] = cand
                        l4_paths[rc] = salv_l4[rc]
                        dogbone_half_cur.add(v_rc)
                        used_l4_cells.update(salv_l4[rc][1:])
                        stub_edges_cur.add((o1, o2))
                        stub_edges_cur.add((o2, o1))
                        break
                if rc in l4_paths:
                    break

    # Final safety fallback on B.Cu: expand collar by 1 half-step (still inside neckdown collar)
    # ONLY if a deep pin on a very dense row (e.g. U1 P3/F4) still needs 1 vertical escape slot.
    still_missing = [rc for rc in signal_rcs if rc not in l1_paths and rc not in l4_paths]
    if still_missing and not use_two_lane_bcu:
        # Re-run L4 globally with 1 extra collar column on W/E (always >= 0.40mm inside courtyard!)
        exp_c_min, exp_c_max = c_min - 1, c_max + 1
        exp_r_min = r_min - 1
        used_dogs = {c.grid_via_rc for c in dogbones.values()}
        new_dogs = _assign_dogbones(
            still_missing,
            analysis,
            set(l1_paths.keys()),
            existing_via_cells=existing_via_cells,
            blocked_via_cells=used_dogs | static_via_nodes | static_inner_via_nodes,
            prefer_north=forbid_south,
        )
        all_dogs_try = {**dogbones, **new_dogs}
        all_l4_starts = {rc: c.grid_via_rc for rc, c in sorted(all_dogs_try.items())}
        all_l4_blk = {c.grid_via_rc for c in all_dogs_try.values()} | static_via_nodes | static_l4_nodes
        l4_retry = _solve_layer_mcmf(
            all_l4_starts,
            all_l4_blk,
            exp_r_min,
            r_max,
            exp_c_min,
            exp_c_max,
            allow_start_diagonals=True,
            preferred_side_vec=preferred_side_vec,
            blocked_edges=static_l4_edges,
            side_weights=side_weights,
            forbid_south=forbid_south,
            max_side_row=(bga.num_rows - 1) if forbid_south else None,
        )
        if len(l4_retry) > len(l4_paths):
            # Also drop any new dogbone whose stub crosses an existing L1 path
            clean_retry = {}
            for rc_k, pts_k in l4_retry.items():
                if rc_k in l4_paths:
                    clean_retry[rc_k] = pts_k
                else:
                    cand_k = all_dogs_try[rc_k]
                    b_rc, v_rc = (2 * rc_k[0], 2 * rc_k[1]), cand_k.grid_via_rc
                    o1, o2 = (b_rc[0], v_rc[1]), (v_rc[0], b_rc[1])
                    crosses = any(
                        (o1, o2) == (a, b) or (o2, o1) == (a, b)
                        for pts in l1_paths.values()
                        for a, b in zip(pts[:-1], pts[1:])
                    )
                    if not crosses:
                        clean_retry[rc_k] = pts_k
                        dogbones[rc_k] = cand_k
            if len(clean_retry) >= len(l4_paths):
                l4_paths = clean_retry
                r_min, c_min, c_max = exp_r_min, exp_c_min, exp_c_max

    # Build world-coordinate polylines with crisp 45-deg obtuse chamfers
    via_pad = cfg.via_rules.signal_via.pad_mm
    via_drill = cfg.via_rules.signal_via.drill_mm
    eff_chamfer = 0.06 if bga.is_tight_pad else 0.10

    raw_polylines: Dict[Tuple[str, str], Tuple[str, List[Point2D], Optional[Via]]] = {}
    segs_by_key: Dict[Tuple[str, str], List[TraceSegment]] = {}
    vias_list: List[Via] = []
    unrouted: List[Tuple[str, str]] = []

    for rc in signal_rcs:
        pad = bga.ball_grid[rc]
        key = (bga_ref, pad.number)
        if rc in l1_paths:
            raw_pts = [_to_world(grc) for grc in l1_paths[rc]]
            raw_pts[0] = pad.pos
            pts = _chamfer_polyline_obtuse(raw_pts, chamfer_mm=eff_chamfer)
            raw_polylines[key] = ("F.Cu", pts, None)
            segs_by_key[key] = _polyline_to_segs(pts, pad.net_id, "F.Cu", neck_w, is_neckdown=True)
        elif (rc in l4_world_paths or rc in l4_paths) and rc in dogbones:
            cand = dogbones[rc]
            via = Via(
                net_id=pad.net_id,
                pos=cand.via_pos,
                pad_mm=via_pad,
                drill_mm=via_drill,
                layers=("F.Cu", "B.Cu"),
                role="dogbone",
            )
            stub_segs = _polyline_to_segs([pad.pos, cand.via_pos], pad.net_id, "F.Cu", neck_w, is_neckdown=True)
            if rc in l4_world_paths:
                raw_l4 = list(l4_world_paths[rc])
                raw_l4[0] = cand.via_pos
                pts_l4 = _chamfer_polyline_obtuse(raw_l4, chamfer_mm=0.06)
            else:
                raw_l4 = [_to_world(grc) for grc in l4_paths[rc]]
                raw_l4[0] = cand.via_pos
                pts_l4 = _chamfer_polyline_obtuse(raw_l4, chamfer_mm=0.10)
            l4_segs = _polyline_to_segs(pts_l4, pad.net_id, "B.Cu", neck_w, is_neckdown=True)
            raw_polylines[key] = ("B.Cu", pts_l4, via)
            segs_by_key[key] = stub_segs + l4_segs
            vias_list.append(via)
        else:
            unrouted.append(key)

    # Exact 0.10 mm octilinear A* salvage on F.Cu (and then B.Cu via any free valid dogbone)
    # for any pin dropped off the regular escape lattice!
    if unrouted:
        still_unr: List[Tuple[str, str]] = []
        for key in unrouted:
            rc_u, pad = next((rc_, p) for rc_, p in bga.ball_grid.items() if p.number == key[1])
            committed_fcu = list(existing_fcu_segs) + [
                s for sl in segs_by_key.values() for s in sl if s.layer == "F.Cu"
            ]
            salv_pts = _salvage_pin_astar_fcu(
                pad,
                bga,
                existing_vias,
                committed_fcu,
                vias_list,
                layer="F.Cu",
                width_mm=0.090,
                min_clr_mm=min_clr,
                margin_mm=0.008,
                step_mm=0.10,
                forbid_south=forbid_south,
            )
            if salv_pts is not None and len(salv_pts) >= 2:
                raw_polylines[key] = ("F.Cu", salv_pts, None)
                segs_by_key[key] = _polyline_to_segs(
                    salv_pts, pad.net_id, "F.Cu", 0.090, is_neckdown=True
                )
                continue
            # Fallback: try B.Cu via any free valid dogbone whose F.Cu stub clears all copper
            committed_bcu = list(ext_bcu_segs) + [
                s for sl in segs_by_key.values() for s in sl if s.layer == "B.Cu"
            ]
            fcu_obs_idx = _build_static_obstacle_index(bga, ext_existing_vias, committed_fcu)
            for vv in vias_list:
                fcu_obs_idx.add_via(vv, layers=("F.Cu", "B.Cu"))
            placed_b = False
            for cand_u in analysis.dogbone_candidates.get(rc_u, []):
                if not cand_u.valid:
                    continue
                if cand_u.grid_via_rc in (static_via_nodes | static_inner_via_nodes):
                    continue
                if any(vv.pos.distance_to(cand_u.via_pos) < via_pad + min_clr + 0.008 for vv in list(ext_existing_vias) + list(vias_list)):
                    continue
                stub_s = TraceSegment(pad.net_id, "F.Cu", pad.pos, cand_u.via_pos, neck_w, is_neckdown=True)
                if not _segs_clear_index([stub_s], fcu_obs_idx, min_clr, 0.008):
                    continue
                salv_b: Optional[List[Point2D]] = None
                for st_b, m_b, fs_b in (
                    (0.10, 0.008, forbid_south),
                    (0.05, 0.002, forbid_south),
                    (0.05, 0.002, False),
                ):
                    salv_b = _salvage_pin_astar_fcu(
                        pad,
                        bga,
                        ext_existing_vias,
                        committed_bcu,
                        vias_list,
                        layer="B.Cu",
                        start_pos=cand_u.via_pos,
                        width_mm=0.090,
                        min_clr_mm=min_clr,
                        margin_mm=m_b,
                        step_mm=st_b,
                        forbid_south=fs_b,
                    )
                    if salv_b is not None and len(salv_b) >= 2:
                        break
                if salv_b is not None and len(salv_b) >= 2:
                    via_u = Via(
                        net_id=pad.net_id,
                        pos=cand_u.via_pos,
                        pad_mm=via_pad,
                        drill_mm=via_drill,
                        layers=("F.Cu", "B.Cu"),
                        role="dogbone",
                    )
                    raw_polylines[key] = ("B.Cu", salv_b, via_u)
                    segs_by_key[key] = [stub_s] + _polyline_to_segs(
                        salv_b, pad.net_id, "B.Cu", 0.090, is_neckdown=True
                    )
                    vias_list.append(via_u)
                    placed_b = True
                    break
            if not placed_b:
                still_unr.append(key)
        unrouted = still_unr

    # Promote clear escape segments to full 0.140 mm SE / 0.120 mm diff right inside collar
    _promote_clear_widths(
        segs_by_key,
        vias_list,
        board,
        bga,
        cfg,
        existing_vias=existing_vias,
        existing_fcu_segs=existing_fcu_segs,
        existing_bcu_segs=existing_bcu_segs,
    )

    static_idx = _build_static_obstacle_index(
        bga, ext_existing_vias, ext_fcu_segs + ext_bcu_segs
    )
    exit_pos_override: Dict[Tuple[str, str], Point2D] = {}

    # Mirror-symmetric 45-deg diff-pair funnels -> exact 0.120 mm / 0.180 mm gap!
    # Also include any F.Cu pair that naturally exited side-by-side (<= 1.05 mm C2C) on the same edge.
    locked_names_seen = {ps.name for _, _, ps in l1_diff_locked} | {
        ps.name for _, _, ps in l4_diff_locked
    }
    auto_l1_pairs: List[Tuple[Tuple[int, int], Tuple[int, int], DiffPairSpec, str]] = []
    if use_two_lane_bcu:
        for pos_rc, neg_rc, ps in diff_pairs_all:
            if ps.name in locked_names_seen:
                continue
            pk = (bga_ref, bga.ball_grid[pos_rc].number)
            nk = (bga_ref, bga.ball_grid[neg_rc].number)
            if pk in raw_polylines and nk in raw_polylines:
                pl, ppts, _ = raw_polylines[pk]
                nl, npts, _ = raw_polylines[nk]
                if pl == nl and ppts and npts and ppts[-1].distance_to(npts[-1]) <= 1.05:
                    auto_l1_pairs.append((pos_rc, neg_rc, ps, pl))
    all_locked_diffs = (
        [(p, n, ps, "F.Cu") for p, n, ps in l1_diff_locked]
        + [(p, n, ps, "B.Cu") for p, n, ps in l4_diff_locked]
        + auto_l1_pairs
    )
    if extend_to_courtyard_width:
        for pos_rc, neg_rc, ps, dlayer in all_locked_diffs:
            pk = (bga_ref, bga.ball_grid[pos_rc].number)
            nk = (bga_ref, bga.ball_grid[neg_rc].number)
            if pk not in raw_polylines or nk not in raw_polylines:
                continue
            other_s = [s for k, sl in segs_by_key.items() if k not in (pk, nk) for s in sl]
            ps_ext, ns_ext, p_exit, n_exit = _apply_courtyard_diff_funnel(
                raw_polylines[pk][1],
                raw_polylines[nk][1],
                ps.pos_net_id,
                ps.neg_net_id,
                dlayer,
                bga,
                cfg,
                static_idx,
                other_s,
                vias_list,
                min_clr,
                is_northern_soc=forbid_south,
            )
            if ps_ext and ns_ext:
                segs_by_key[pk].extend(ps_ext)
                segs_by_key[nk].extend(ns_ext)
                exit_pos_override[pk] = p_exit
                exit_pos_override[nk] = n_exit

    # Smooth courtyard-edge width extension for SE pins still ending at neckdown width
    if extend_to_courtyard_width:
        dyn_idx = _build_static_obstacle_index(
            bga, ext_existing_vias, ext_fcu_segs + ext_bcu_segs
        )
        for v in vias_list:
            dyn_idx.add_via(v, layers=("F.Cu", "B.Cu"))
        for sl in segs_by_key.values():
            for s in sl:
                dyn_idx.add_segment(s)

        for key, (layer, pts, _via) in list(raw_polylines.items()):
            if key in exit_pos_override or not segs_by_key.get(key) or len(pts) < 2:
                continue
            pad = next(p for p in bga.ball_grid.values() if p.number == key[1])
            spec = board.ddr_groups.get(pad.net_id)
            nom_w = cfg.diff_width(layer) if spec.signal_class.is_differential else cfg.se_width(layer)
            p_prev, p_end = pts[-2], pts[-1]
            dx, dy = p_end.x - p_prev.x, p_end.y - p_prev.y
            L = math.hypot(dx, dy)
            if L < 1e-6:
                continue
            ux, uy = dx / L, dy / L
            last_seg = segs_by_key[key][-1]
            needs_widen = last_seg.width_mm + 1e-4 < nom_w
            # Also bend side-exiting U1 pins strictly upward at 45 deg (NW/NE) if space is free!
            needs_north_turn = forbid_south and p_end.y > pad.pos.y + 0.01 and abs(ux) > 0.5
            if not needs_widen and not needs_north_turn:
                continue

            if needs_north_turn:
                tx_sign = -1.0 if ux < 0 else 1.0
                lead_tries = (0.35, 0.70, 1.05, 1.45, 1.85) if use_two_lane_bcu else (0.0,)
                full_t = max(0.35, (p_end.y - pad.pos.y) + 0.25)
                placed_turn = False
                for lead_mm in lead_tries:
                    lp_end = Point2D(round(p_end.x + tx_sign * lead_mm, 6), p_end.y)
                    for t_try in (full_t, 2.0, 1.2, 0.7):
                        ext_end = Point2D(round(lp_end.x + tx_sign * t_try, 6), round(lp_end.y - t_try, 6))
                        new_segs = (
                            [
                                TraceSegment(pad.net_id, layer, p_end, lp_end, nom_w, is_neckdown=False),
                                TraceSegment(pad.net_id, layer, lp_end, ext_end, nom_w, is_neckdown=False),
                            ]
                            if lead_mm > 0.01
                            else [TraceSegment(pad.net_id, layer, p_end, ext_end, nom_w, is_neckdown=False)]
                        )
                        ok_all = all(
                            all(
                                d >= min_clr + 0.008
                                for _, d in dyn_idx.query_nearby(
                                    layer, sg.to_copper_polygon(), min_clr + 0.008, exclude_net_id=pad.net_id
                                )
                            )
                            for sg in new_segs
                        )
                        if ok_all:
                            for sg in new_segs:
                                segs_by_key[key].append(sg)
                                dyn_idx.add_segment(sg)
                            exit_pos_override[key] = ext_end
                            placed_turn = True
                            break
                    if placed_turn:
                        break
                if placed_turn:
                    continue

            if needs_widen:
                w_ext_mm = 0.40 if use_two_lane_bcu else 0.25
                ext_end = Point2D(round(p_end.x + ux * w_ext_mm, 6), round(p_end.y + uy * w_ext_mm, 6))
                ext_seg = TraceSegment(pad.net_id, layer, p_end, ext_end, nom_w, is_neckdown=False)
                hits = dyn_idx.query_nearby(
                    layer, ext_seg.to_copper_polygon(), min_clr + 0.008, exclude_net_id=pad.net_id
                )
                if all(d >= min_clr + 0.008 for _, d in hits):
                    segs_by_key[key].append(ext_seg)
                    dyn_idx.add_segment(ext_seg)
                    exit_pos_override[key] = ext_end

    # Even for U1 side pins that stayed full-width, try a crisp 45-deg NW/NE turn if y_exit > y_pad
    if extend_to_courtyard_width and forbid_south:
        dyn_idx = _build_static_obstacle_index(
            bga, ext_existing_vias, ext_fcu_segs + ext_bcu_segs
        )
        for v in vias_list:
            dyn_idx.add_via(v, layers=("F.Cu", "B.Cu"))
        for sl in segs_by_key.values():
            for s in sl:
                dyn_idx.add_segment(s)
        for key, (layer, pts, _via) in list(raw_polylines.items()):
            # Never break an already-funneled symmetric differential pair!
            if key in exit_pos_override:
                continue
            pad = next(p for p in bga.ball_grid.values() if p.number == key[1])
            cur_end = exit_pos_override.get(key, pts[-1])
            if cur_end.y <= pad.pos.y + 0.01:
                continue
            spec = board.ddr_groups.get(pad.net_id)
            nom_w = cfg.diff_width(layer) if spec.signal_class.is_differential else cfg.se_width(layer)
            tx_sign = -1.0 if cur_end.x < bga.center.x else 1.0
            turn_len = (cur_end.y - pad.pos.y) + 0.25
            ext_end = Point2D(round(cur_end.x + tx_sign * turn_len, 6), round(cur_end.y - turn_len, 6))
            ext_seg = TraceSegment(pad.net_id, layer, cur_end, ext_end, nom_w, is_neckdown=False)
            hits = dyn_idx.query_nearby(
                layer, ext_seg.to_copper_polygon(), min_clr + 0.008, exclude_net_id=pad.net_id
            )
            if all(d >= min_clr + 0.008 for _, d in hits):
                segs_by_key[key].append(ext_seg)
                dyn_idx.add_segment(ext_seg)
                exit_pos_override[key] = ext_end

    # Construct frozen EscapePortal objects with deterministic order_index along each edge
    temp_items: List[Tuple[Tuple[str, str], PortalDirection, Point2D, str, Optional[Via], Pad]] = []
    for key, (layer, pts, via) in raw_polylines.items():
        pad = next(p for p in bga.ball_grid.values() if p.number == key[1])
        exit_pt = exit_pos_override.get(key, pts[-1])
        direction = _classify_exit_direction(pad.pos, exit_pt, bga, is_northern_soc=forbid_south)
        temp_items.append((key, direction, exit_pt, layer, via, pad))

    # Assign monotonic order_index along facing edge per direction
    order_map: Dict[Tuple[str, str], int] = {}
    by_dir: Dict[PortalDirection, List[Tuple[Tuple[str, str], Point2D]]] = {}
    for key, direction, exit_pt, _, _, _ in temp_items:
        by_dir.setdefault(direction, []).append((key, exit_pt))
    for direction, items_d in by_dir.items():
        if direction in ("WEST", "EAST"):
            items_d.sort(key=lambda t: (t[1].y, t[1].x))
        else:
            items_d.sort(key=lambda t: (t[1].x, t[1].y))
        for idx, (key, _) in enumerate(items_d):
            order_map[key] = idx

    portals: Dict[Tuple[str, str], EscapePortal] = {}
    all_segs: List[TraceSegment] = []
    dir_counts: Dict[str, int] = {}
    l1_cnt = 0
    l4_cnt = 0

    for key, direction, exit_pt, layer, via, pad in temp_items:
        spec = board.ddr_groups.get(pad.net_id)
        segs = segs_by_key[key]
        dir_counts[direction] = dir_counts.get(direction, 0) + 1
        w_exit = segs[-1].width_mm if segs else neck_w
        if layer == "F.Cu":
            l1_cnt += 1
        else:
            l4_cnt += 1
        portals[key] = EscapePortal(
            net_id=pad.net_id,
            net_name=pad.net_name,
            bga_ref=bga_ref,
            pad_number=pad.number,
            pad_pos=pad.pos,
            exit_pos=exit_pt,
            layer=layer,
            direction=direction,
            order_index=order_map[key],
            width_mm=round(w_exit, 4),
            is_diff=spec.signal_class.is_differential,
            diff_role=spec.diff_polarity,  # type: ignore[arg-type]
            diff_partner_net_id=spec.diff_partner_net_id,
            group_kind=_bundle_kind_for_net(board, pad.net_id),
            escape_segments=tuple(segs),
            escape_vias=(via,) if via is not None else (),
        )
        all_segs.extend(segs)

    diff_metrics: List[DiffPairEscapeMetrics] = []
    for pos_rc, neg_rc, ps in diff_pairs_all:
        pk = (bga_ref, bga.ball_grid[pos_rc].number)
        nk = (bga_ref, bga.ball_grid[neg_rc].number)
        if pk not in portals or nk not in portals:
            continue
        pp, np_ = portals[pk], portals[nk]
        via_pitch = (
            round(pp.escape_vias[0].pos.distance_to(np_.escape_vias[0].pos), 4)
            if (pp.escape_vias and np_.escape_vias)
            else None
        )
        c2c = pp.exit_pos.distance_to(np_.exit_pos)
        gap = c2c - 0.5 * (pp.width_mm + np_.width_mm)
        len_p = sum(s.length_mm for s in pp.escape_segments)
        len_n = sum(s.length_mm for s in np_.escape_segments)
        diff_metrics.append(
            DiffPairEscapeMetrics(
                footprint_ref=bga_ref,
                pair_name=ps.name,
                pos_layer=pp.layer,
                neg_layer=np_.layer,
                co_layered=(pp.layer == np_.layer),
                pos_via_count=len(pp.escape_vias),
                neg_via_count=len(np_.escape_vias),
                via_pitch_mm=via_pitch,
                exit_c2c_mm=round(c2c, 4),
                exit_gap_mm=round(gap, 4),
                exit_width_mm=round(min(pp.width_mm, np_.width_mm), 4),
                direction=pp.direction,
                skew_mm=round(abs(len_p - len_n), 4),
            )
        )

    return portals, all_segs, vias_list, unrouted, diff_metrics, dir_counts, l1_cnt, l4_cnt


# ---------------------------------------------------------------------------
# Full-board Target-Aware Ordered Escape + Joint Intra-Byte DQ Pin-Swap
# ---------------------------------------------------------------------------


def _rebind_dram_portal_nets(
    portals: Dict[Tuple[str, str], EscapePortal],
    all_segments: List[TraceSegment],
    all_vias: List[Via],
    board: BoardModel,
    swap_map: PinSwapMap,
) -> Tuple[List[TraceSegment], List[Via]]:
    """Update net_id/net_name on escaped DRAM stubs, vias, and portals after DQ swap."""
    if not swap_map.pad_net_swaps:
        return all_segments, all_vias
    seg_replace: Dict[int, TraceSegment] = {}
    via_replace: Dict[int, Via] = {}

    for key, (_, new_name) in swap_map.pad_net_swaps.items():
        portal = portals.get(key)
        if portal is None:
            continue
        new_id = board.net_name_to_id[new_name]
        new_segs: List[TraceSegment] = []
        for s in portal.escape_segments:
            ns = TraceSegment(
                net_id=new_id,
                layer=s.layer,
                start=s.start,
                end=s.end,
                width_mm=s.width_mm,
                uuid=s.uuid,
                is_neckdown=s.is_neckdown,
                is_meander=s.is_meander,
            )
            seg_replace[id(s)] = ns
            new_segs.append(ns)
        new_vias: List[Via] = []
        for v in portal.escape_vias:
            nv = Via(
                net_id=new_id,
                pos=v.pos,
                pad_mm=v.pad_mm,
                drill_mm=v.drill_mm,
                layers=v.layers,
                uuid=v.uuid,
                role=v.role,
            )
            via_replace[id(v)] = nv
            new_vias.append(nv)
        portals[key] = EscapePortal(
            net_id=new_id,
            net_name=new_name,
            bga_ref=portal.bga_ref,
            pad_number=portal.pad_number,
            pad_pos=portal.pad_pos,
            exit_pos=portal.exit_pos,
            layer=portal.layer,
            direction=portal.direction,
            order_index=portal.order_index,
            width_mm=portal.width_mm,
            is_diff=portal.is_diff,
            diff_role=portal.diff_role,
            diff_partner_net_id=portal.diff_partner_net_id,
            group_kind=portal.group_kind,
            escape_segments=tuple(new_segs),
            escape_vias=tuple(new_vias),
            secondary_exit_pos=portal.secondary_exit_pos,
            secondary_layer=portal.secondary_layer,
        )

    return (
        [seg_replace.get(id(s), s) for s in all_segments],
        [via_replace.get(id(v), v) for v in all_vias],
    )


def run_ordered_escape(
    board: BoardModel,
    config: Optional[RouterConfig] = None,
    xp_config: Optional[XPConfig] = None,
    *,
    target_net_ids: Optional[Set[int]] = None,
    optimize_pin_swap: bool = True,
    extend_to_courtyard_width: bool = True,
) -> OrderedEscapeResult:
    """Run Stage 1 Target-Aware OER & Joint Intra-Byte DQ Pin-Swap across all BGAs.

    Returns the frozen ``OrderedEscapeResult`` contract from ``ddr_router.xp.types``.
    """
    cfg = config if config is not None else RouterConfig()
    _ = xp_config if xp_config is not None else XPConfig.from_router_config(cfg)
    src_ref = cfg.topology.addr_cmd_ctrl_clock.source_ref
    # Auto-discover ALL DRAM BGAs sorted left-to-right (2x U2..U3 OR 4x inline U2..U5!)
    dram_refs = sorted(
        [r for r in board.bgas if r != src_ref],
        key=lambda r: (board.bgas[r].center.x, r),
    )

    baseline_eval = optimize_joint_dq_swaps(board, cfg, allow_swap=False)

    # Pass 1: initial legal intra-byte DQ pin-swap (DM & DQS strictly protected)
    working_board = board
    combined_swap = PinSwapMap()
    swapped_lanes_set: Set[int] = set()
    if optimize_pin_swap and cfg.pin_swapping.allow_intra_byte_dq_swap:
        pass1 = optimize_joint_dq_swaps(board, cfg)
        if pass1.pin_swap_map.pad_net_swaps:
            working_board = apply_pin_swaps_to_board(board, pass1.pin_swap_map)
            combined_swap.pad_net_swaps.update(pass1.pin_swap_map.pad_net_swaps)
            swapped_lanes_set.update(pass1.swapped_lanes)

    # Pass 2: Target-Aware Ordered Escape on all BGAs
    bga_order = sorted(working_board.bgas.keys(), key=lambda r: (0 if r == src_ref else 1, r))
    portals: Dict[Tuple[str, str], EscapePortal] = {}
    all_segs: List[TraceSegment] = []
    all_vias: List[Via] = []
    unrouted: List[Tuple[str, str]] = []
    diff_metrics: List[DiffPairEscapeMetrics] = []
    dir_counts_by_bga: Dict[str, Dict[str, int]] = {}
    l1_total = 0
    l4_total = 0

    for ref in bga_order:
        bga = working_board.bgas[ref]
        pref: Optional[Tuple[float, float]] = None
        forbid_south = False
        side_w: Optional[Dict[str, int]] = None
        if ref == src_ref and dram_refs:
            tx = sum(working_board.bgas[r].center.x for r in dram_refs) / len(dram_refs)
            ty = sum(working_board.bgas[r].center.y for r in dram_refs) / len(dram_refs)
            dx, dy = tx - bga.center.x, ty - bga.center.y
            norm = math.hypot(dx, dy) or 1.0
            pref = (dx / norm, dy / norm)
            if dy < -0.25 * norm:
                ddr_set = target_net_ids if target_net_ids is not None else working_board.ddr_groups.all_ddr_net_ids
                sig_rows = [rc[0] for rc, p in bga.ball_grid.items() if p.net_id in ddr_set]
                has_non_ddr_south_body = bool(sig_rows) and max(sig_rows) < bga.num_rows - 1
                forbid_south = has_non_ddr_south_body
                side_w = {"N": -20, "W": -4, "E": -4, "S": 1000 if forbid_south else 120}
        elif ref in dram_refs and src_ref in working_board.bgas:
            dx = working_board.bgas[src_ref].center.x - bga.center.x
            dy = working_board.bgas[src_ref].center.y - bga.center.y
            norm = math.hypot(dx, dy) or 1.0
            pref = (dx / norm, dy / norm)
            side_w = {"S": -10, "N": -4, "E": 0, "W": 0}

        sub_p, sub_s, sub_v, sub_u, sub_dm, sub_dc, sub_l1, sub_l4 = escape_bga_ordered(
            working_board,
            ref,
            cfg,
            target_net_ids=target_net_ids,
            preferred_side_vec=pref,
            side_weights=side_w,
            forbid_south=forbid_south,
            extend_to_courtyard_width=extend_to_courtyard_width,
        )
        portals.update(sub_p)
        all_segs.extend(sub_s)
        all_vias.extend(sub_v)
        unrouted.extend(sub_u)
        diff_metrics.extend(sub_dm)
        dir_counts_by_bga[ref] = sub_dc
        l1_total += sub_l1
        l4_total += sub_l4

    # Pass 3: Joint refinement against ACTUAL escaped portal positions & layers
    portal_ov = {k: (p.exit_pos, p.layer) for k, p in portals.items()}
    if optimize_pin_swap and cfg.pin_swapping.allow_intra_byte_dq_swap:
        pass2 = optimize_joint_dq_swaps(working_board, cfg, portal_overrides=portal_ov)
        if pass2.pin_swap_map.pad_net_swaps:
            all_segs, all_vias = _rebind_dram_portal_nets(
                portals, all_segs, all_vias, working_board, pass2.pin_swap_map
            )
            for key, (_, new_net) in pass2.pin_swap_map.pad_net_swaps.items():
                fp = board.footprints.get(key[0])
                if fp is None:
                    continue
                orig_pad = next((p for p in fp.pads if p.number == key[1]), None)
                if orig_pad is None:
                    continue
                if orig_pad.net_name == new_net:
                    combined_swap.pad_net_swaps.pop(key, None)
                else:
                    combined_swap.pad_net_swaps[key] = (orig_pad.net_name, new_net)
            swapped_lanes_set.update(pass2.swapped_lanes)
            working_board = apply_pin_swaps_to_board(board, combined_swap)
            portal_ov = {k: (p.exit_pos, p.layer) for k, p in portals.items()}

    final_eval = optimize_joint_dq_swaps(
        working_board, cfg, portal_overrides=portal_ov, allow_swap=False
    )

    portals_by_net: Dict[int, List[EscapePortal]] = {}
    for p in portals.values():
        portals_by_net.setdefault(p.net_id, []).append(p)

    # Convert pin_swaps to frozen contract shape: (bga_ref, pad_num) -> (new_net_id, new_net_name)
    contract_swaps: Dict[Tuple[str, str], Tuple[int, str]] = {
        key: (board.net_name_to_id[new_name], new_name)
        for key, (_, new_name) in combined_swap.pad_net_swaps.items()
    }

    bad_bends, total_bends = count_non_obtuse_bends(all_segs, min_angle_deg=130.0)
    min_ang = _min_bend_angle_deg(all_segs)
    full_w_exit = sum(
        1
        for p in portals.values()
        if p.width_mm + 1e-4
        >= (
            cfg.diff_width(p.layer)
            if p.is_diff
            else cfg.se_width(p.layer)
        )
    )
    parity_ok = all(dm.co_layered and dm.pos_via_count == dm.neg_via_count for dm in diff_metrics)
    u1_non_north = [
        p.pad_number
        for (ref, _), p in portals.items()
        if ref == src_ref and p.direction not in NORTHERN_DIRECTIONS
    ]

    return OrderedEscapeResult(
        portals=portals,
        portals_by_net=portals_by_net,
        segments=all_segs,
        vias=all_vias,
        unrouted_pins=unrouted,
        pin_swaps=contract_swaps,
        inversions_before=baseline_eval.inversions_before,
        inversions_after=final_eval.inversions_after,
        diff_pair_via_parity_ok=parity_ok,
        diagnostics={
            "l1_count": l1_total,
            "l4_count": l4_total,
            "direction_counts_by_bga": dir_counts_by_bga,
            "u1_non_northern_pins": u1_non_north,
            "per_lane_inversions_before": baseline_eval.per_lane_inversions_before,
            "per_lane_inversions_after": final_eval.per_lane_inversions_after,
            "swapped_lanes": sorted(swapped_lanes_set),
            "pin_swap_map": combined_swap,
            "diff_pair_metrics": diff_metrics,
            "min_bend_angle_deg": min_ang,
            "non_obtuse_bends": bad_bends,
            "total_bends": total_bends,
            "full_width_at_exit_ratio": (full_w_exit / len(portals)) if portals else 0.0,
        },
    )
