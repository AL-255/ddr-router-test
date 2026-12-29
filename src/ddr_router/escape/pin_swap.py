"""Legal Zynq-7020 PS DDR3L intra-byte DQ and optional whole-byte pin-swap optimizer."""

from __future__ import annotations

import copy
import itertools
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..config.schema import RouterConfig
from ..model.board import BoardModel, Pad
from ..model.netlist import ByteLaneSpec, DDRNetGroups
from ..model.solution import PinSwapMap
from .bga_grid import analyze_bga_grid


@dataclass
class PinSwapResult:
    """Outcome and metrics of legal DDR3L pin-swap co-optimization."""

    pin_swap_map: PinSwapMap
    crossings_before: int
    crossings_after: int
    wirelength_before_mm: float
    wirelength_after_mm: float
    swapped_lanes: List[int] = field(default_factory=list)
    byte_lane_permutation: Dict[int, int] = field(default_factory=dict)


def count_order_crossings(pairs: Sequence[Tuple[float, float]]) -> int:
    """Count exact pairwise wire crossings between projected (src_coord, dst_coord) pairs."""
    ordered = sorted(pairs, key=lambda p: (p[0], p[1]))
    crossings = 0
    n = len(ordered)
    for i in range(n):
        for j in range(i + 1, n):
            if ordered[i][0] < ordered[j][0] and ordered[i][1] > ordered[j][1]:
                crossings += 1
    return crossings


def _bus_projection_axis(
    src_pads: Sequence[Pad],
    dst_pads: Sequence[Pad],
) -> Tuple[float, float]:
    """Unit vector parallel to the facing chip edges (perpendicular to src->dst vector)."""
    sx = sum(p.pos.x for p in src_pads) / len(src_pads)
    sy = sum(p.pos.y for p in src_pads) / len(src_pads)
    dx = sum(p.pos.x for p in dst_pads) / len(dst_pads)
    dy = sum(p.pos.y for p in dst_pads) / len(dst_pads)
    vx, vy = dx - sx, dy - sy
    norm = math.hypot(vx, vy)
    if norm < 1e-6:
        return (1.0, 0.0)
    # Perpendicular unit vector (points right when src is below dst)
    tx, ty = -vy / norm, vx / norm
    if tx < 0 or (abs(tx) < 1e-6 and ty < 0):
        tx, ty = -tx, -ty
    return (tx, ty)


def _pad_ring_map(board: BoardModel, config: RouterConfig) -> Dict[Tuple[str, str], int]:
    """Map (footprint_ref, pad_number) -> BGA ring depth (0=outermost)."""
    rings: Dict[Tuple[str, str], int] = {}
    for ref, bga in board.bgas.items():
        analysis = analyze_bga_grid(bga, config)
        for rc, pad in bga.ball_grid.items():
            rings[(ref, pad.number)] = analysis.ring_depth.get(rc, 0)
    return rings


def _find_pad(board: BoardModel, ref: str, net_id: int) -> Optional[Pad]:
    fp = board.footprints.get(ref)
    if fp is None:
        return None
    for p in fp.pads:
        if p.net_id == net_id:
            return p
    return None


def _optimize_single_byte_dq(
    src_pads: List[Pad],
    dst_pads: List[Pad],
    rings: Dict[Tuple[str, str], int],
) -> Tuple[List[int], int, int, float, float]:
    """Solve exact 8x8 (or NxN) intra-byte DQ linear assignment minimizing crossings + span.

    Returns ``(col_ind, crossings_before, crossings_after, wl_before, wl_after)``.
    """
    n = len(src_pads)
    assert n == len(dst_pads) and n > 0
    tx, ty = _bus_projection_axis(src_pads, dst_pads)

    src_proj = [p.pos.x * tx + p.pos.y * ty for p in src_pads]
    dst_proj = [p.pos.x * tx + p.pos.y * ty for p in dst_pads]

    # Sort ranks along the facing bus edge
    src_rank = [0] * n
    for rank, idx in enumerate(sorted(range(n), key=lambda i: (src_proj[i], src_pads[i].pos.y))):
        src_rank[idx] = rank
    dst_rank = [0] * n
    for rank, idx in enumerate(sorted(range(n), key=lambda i: (dst_proj[i], dst_pads[i].pos.y))):
        dst_rank[idx] = rank

    crossings_before = count_order_crossings(list(zip(src_proj, dst_proj)))
    wl_before = sum(src_pads[i].pos.distance_to(dst_pads[i].pos) for i in range(n))

    cost = np.zeros((n, n), dtype=float)
    for i in range(n):
        sr = rings.get((src_pads[i].footprint_ref, src_pads[i].number), 0)
        src_is_l1 = sr <= 1
        for j in range(n):
            dr = rings.get((dst_pads[j].footprint_ref, dst_pads[j].number), 0)
            dst_is_l1 = dr <= 1
            dist = src_pads[i].pos.distance_to(dst_pads[j].pos)
            rank_pen = 50.0 * abs(src_rank[i] - dst_rank[j])
            layer_pen = 3.0 if (src_is_l1 != dst_is_l1) else 0.0
            cost[i, j] = dist + rank_pen + layer_pen

    _, col_ind = linear_sum_assignment(cost)
    col_list = [int(c) for c in col_ind]

    after_pairs = [(src_proj[i], dst_proj[col_list[i]]) for i in range(n)]
    crossings_after = count_order_crossings(after_pairs)
    wl_after = sum(src_pads[i].pos.distance_to(dst_pads[col_list[i]].pos) for i in range(n))
    return col_list, crossings_before, crossings_after, wl_before, wl_after


def optimize_pin_swaps(
    board: BoardModel,
    config: Optional[RouterConfig] = None,
    groups: Optional[DDRNetGroups] = None,
) -> PinSwapResult:
    """Compute legal Zynq-7020 PS DDR3L intra-byte DQ and optional whole-byte pin swaps.

    Strict UG933 legality guarantees:
      - ``DM`` is NEVER swapped with ``DQ``.
      - ``DQS_P`` / ``DQS_N`` are NEVER swapped with ``DQ`` or polarity-inverted.
      - Cross-byte ``DQ`` swaps are NEVER generated.
      - Optional whole-byte swaps move all 11 nets ``{DQ[7:0], DM, DQS_P, DQS_N}``
        atomically as a single unit.
    """
    cfg = config if config is not None else RouterConfig()
    grp = groups if groups is not None else board.ddr_groups
    src_ref = cfg.topology.addr_cmd_ctrl_clock.source_ref
    rings = _pad_ring_map(board, cfg)

    swap_map = PinSwapMap()
    total_cross_before = 0
    total_cross_after = 0
    total_wl_before = 0.0
    total_wl_after = 0.0
    swapped_lanes: List[int] = []
    byte_perm: Dict[int, int] = {lid: lid for lid in grp.byte_lanes}

    # 1. Optional atomic whole-byte-lane swap (evaluated per DRAM chip so U2 stays on U2, U3 on U3)
    working_board = board
    if cfg.pin_swapping.allow_byte_lane_swap:
        lanes_by_dram: Dict[str, List[ByteLaneSpec]] = {}
        for bl in sorted(grp.byte_lanes.values(), key=lambda b: b.lane_id):
            lanes_by_dram.setdefault(bl.dram_ref, []).append(bl)

        for dram_ref, dlanes in lanes_by_dram.items():
            if len(dlanes) < 2:
                continue
            # Compute source centroid and DRAM centroid for each lane
            src_cents: List[Tuple[float, float]] = []
            dst_cents: List[Tuple[float, float]] = []
            valid_lanes: List[ByteLaneSpec] = []
            for bl in dlanes:
                sp = [p for nid in bl.all_net_ids if (p := _find_pad(board, src_ref, nid)) is not None]
                dp = [p for nid in bl.all_net_ids if (p := _find_pad(board, dram_ref, nid)) is not None]
                if sp and dp:
                    src_cents.append((sum(p.pos.x for p in sp) / len(sp), sum(p.pos.y for p in sp) / len(sp)))
                    dst_cents.append((sum(p.pos.x for p in dp) / len(dp), sum(p.pos.y for p in dp) / len(dp)))
                    valid_lanes.append(bl)
            if len(valid_lanes) < 2:
                continue

            # Evaluate permutations using crossing count + Euclidean span (uncrossing dominates)
            axis_x, axis_y = _bus_projection_axis(
                [p for bl in valid_lanes for nid in bl.all_net_ids if (p := _find_pad(board, src_ref, nid)) is not None],
                [p for bl in valid_lanes for nid in bl.all_net_ids if (p := _find_pad(board, dram_ref, nid)) is not None],
            )
            src_projs = [c[0] * axis_x + c[1] * axis_y for c in src_cents]
            dst_projs = [c[0] * axis_x + c[1] * axis_y for c in dst_cents]

            def _perm_score(perm: Tuple[int, ...]) -> float:
                cross = count_order_crossings(
                    [(src_projs[i], dst_projs[perm[i]]) for i in range(len(valid_lanes))]
                )
                dist = sum(
                    math.hypot(
                        src_cents[i][0] - dst_cents[perm[i]][0],
                        src_cents[i][1] - dst_cents[perm[i]][1],
                    )
                    for i in range(len(valid_lanes))
                )
                return 50.0 * cross + dist

            best_perm = tuple(range(len(valid_lanes)))
            best_score = _perm_score(best_perm)
            for perm in itertools.permutations(range(len(valid_lanes))):
                score = _perm_score(perm)
                if score + 1e-4 < best_score:
                    best_score = score
                    best_perm = perm

            if best_perm != tuple(range(len(valid_lanes))):
                # Record atomic swap of all 11 signals (DQ[0..7], DM, DQS_P, DQS_N) on DRAM pads
                for i, j in enumerate(best_perm):
                    if i == j:
                        continue
                    src_lane = valid_lanes[i]
                    dst_lane = valid_lanes[j]
                    byte_perm[src_lane.lane_id] = dst_lane.lane_id
                    if (min(src_lane.lane_id, dst_lane.lane_id), max(src_lane.lane_id, dst_lane.lane_id)) not in swap_map.byte_lane_swaps:
                        swap_map.byte_lane_swaps.append(
                            (min(src_lane.lane_id, dst_lane.lane_id), max(src_lane.lane_id, dst_lane.lane_id))
                        )
                    # Map DRAM pads of dst_lane -> nets of src_lane
                    pair_triples: List[Tuple[Optional[int], Optional[int]]] = [
                        (src_lane.dm_net_id, dst_lane.dm_net_id),
                        (
                            src_lane.dqs_pair.pos_net_id if src_lane.dqs_pair else None,
                            dst_lane.dqs_pair.pos_net_id if dst_lane.dqs_pair else None,
                        ),
                        (
                            src_lane.dqs_pair.neg_net_id if src_lane.dqs_pair else None,
                            dst_lane.dqs_pair.neg_net_id if dst_lane.dqs_pair else None,
                        ),
                    ]
                    for snid, dnid in zip(src_lane.dq_net_ids, dst_lane.dq_net_ids):
                        pair_triples.append((snid, dnid))
                    for snid, dnid in pair_triples:
                        if snid is None or dnid is None:
                            continue
                        dpad = _find_pad(board, dram_ref, dnid)
                        if dpad is not None:
                            old_name = board.nets[dnid].name
                            new_name = board.nets[snid].name
                            swap_map.pad_net_swaps[(dram_ref, dpad.number)] = (old_name, new_name)
                working_board = apply_pin_swaps_to_board(board, swap_map)

    # 2. Intra-byte DQ bit swapping (strictly within same byte lane; DM and DQS untouched)
    for lane_id, bl in sorted(grp.byte_lanes.items()):
        src_dq_pads: List[Pad] = []
        dst_dq_pads: List[Pad] = []
        for nid in bl.dq_net_ids:
            sp = _find_pad(working_board, src_ref, nid)
            dp = _find_pad(working_board, bl.dram_ref, nid)
            if sp is not None and dp is not None:
                src_dq_pads.append(sp)
                dst_dq_pads.append(dp)
        if len(src_dq_pads) < 2:
            continue

        if not cfg.pin_swapping.allow_intra_byte_dq_swap:
            tx, ty = _bus_projection_axis(src_dq_pads, dst_dq_pads)
            pairs = [
                (
                    src_dq_pads[i].pos.x * tx + src_dq_pads[i].pos.y * ty,
                    dst_dq_pads[i].pos.x * tx + dst_dq_pads[i].pos.y * ty,
                )
                for i in range(len(src_dq_pads))
            ]
            c = count_order_crossings(pairs)
            wl = sum(src_dq_pads[i].pos.distance_to(dst_dq_pads[i].pos) for i in range(len(src_dq_pads)))
            total_cross_before += c
            total_cross_after += c
            total_wl_before += wl
            total_wl_after += wl
            continue

        col_ind, cb, ca, wlb, wla = _optimize_single_byte_dq(src_dq_pads, dst_dq_pads, rings)
        total_cross_before += cb
        total_cross_after += ca
        total_wl_before += wlb
        total_wl_after += wla

        lane_changed = False
        for i, j in enumerate(col_ind):
            if i != j:
                lane_changed = True
                # DRAM pad dst_dq_pads[j] (originally carrying dst_dq_pads[j].net_name)
                # is reassigned to src_dq_pads[i].net_name
                dpad = dst_dq_pads[j]
                orig_pad = next(
                    p for p in board.footprints[dpad.footprint_ref].pads if p.number == dpad.number
                )
                swap_map.pad_net_swaps[(dpad.footprint_ref, dpad.number)] = (
                    orig_pad.net_name,
                    src_dq_pads[i].net_name,
                )
        if lane_changed:
            swapped_lanes.append(lane_id)

    return PinSwapResult(
        pin_swap_map=swap_map,
        crossings_before=total_cross_before,
        crossings_after=total_cross_after,
        wirelength_before_mm=round(total_wl_before, 4),
        wirelength_after_mm=round(total_wl_after, 4),
        swapped_lanes=swapped_lanes,
        byte_lane_permutation=byte_perm,
    )


def apply_pin_swaps_to_board(board: BoardModel, pin_swap_map: PinSwapMap) -> BoardModel:
    """Return a deep-copied ``BoardModel`` with swapped DRAM pad net assignments applied."""
    if not pin_swap_map.pad_net_swaps:
        return board
    cloned = copy.deepcopy(board)
    for (ref, pad_num), (_, new_net_name) in pin_swap_map.pad_net_swaps.items():
        fp = cloned.footprints.get(ref)
        if fp is None:
            continue
        new_net_id = cloned.net_name_to_id[new_net_name]
        for idx, p in enumerate(fp.pads):
            if p.number == pad_num:
                fp.pads[idx] = Pad(
                    footprint_ref=p.footprint_ref,
                    number=p.number,
                    pad_type=p.pad_type,
                    shape=p.shape,
                    pos=p.pos,
                    local_pos=p.local_pos,
                    size_mm=p.size_mm,
                    rotation_deg=p.rotation_deg,
                    layers=p.layers,
                    net_id=new_net_id,
                    net_name=new_net_name,
                    drill_mm=p.drill_mm,
                )
                break
        # Refresh BGA ball_grid pad reference if this footprint is a BGA
        if ref in cloned.bgas:
            bga = cloned.bgas[ref]
            for rc, bpad in list(bga.ball_grid.items()):
                if bpad.number == pad_num:
                    bga.ball_grid[rc] = next(p for p in fp.pads if p.number == pad_num)
                    break
    return cloned
