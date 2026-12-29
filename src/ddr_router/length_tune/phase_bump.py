"""Localized differential intra-pair phase-bump skew compensator (SK-1).

Inserts compact 45-degree chamfered outward phase bumps on the shorter leg of a
differential pair (CK_P/N or DQS[3:0]_P/N) as close as possible to the point of
asymmetry (pad breakout or unbalanced bend) to close intra-pair skew to <= +/-2 ps
(<= +/-0.33 mm) while preserving coupled differential spacing everywhere else and
strictly respecting 4W/5W clearances, pads, vias, keepouts, and L3 plane splits.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple

from shapely.geometry import Point
from shapely.ops import nearest_points

from ..config.schema import RouterConfig
from ..model.board import BoardModel
from ..model.geometry import Point2D, TraceArc, TraceSegment, Via
from ..model.netlist import DiffPairSpec
from .delay_model import DelayModel, NetFlightTime
from .meander_synth import (
    ObstacleIndex,
    _build_local_frame,
    _polyline_to_segments,
    _to_world,
    build_chamfered_wave_points,
)


@dataclass(frozen=True)
class PhaseBumpResult:
    """Outcome of an intra-pair differential phase-bump compensation pass."""

    pair_name: str
    branch_label: str
    initial_skew_ps: float  # Signed T(P) - T(N) before compensation
    final_skew_ps: float  # Signed T(P) - T(N) after compensation
    compensated_net_id: Optional[int]
    compensated_net_name: Optional[str]
    added_length_mm: float
    bumps_inserted: int
    bump_position_mm: Optional[Tuple[float, float]] = None
    asymmetry_origin_mm: Optional[Tuple[float, float]] = None
    passed: bool = True
    note: str = ""


def _outward_normal_sign(
    seg: TraceSegment,
    partner_segments: Sequence[TraceSegment],
) -> float:
    """Return +1.0 or -1.0 choosing the left/right normal pointing AWAY from partner."""
    _, normal, _ = _build_local_frame(seg.start, seg.end)
    same_layer_partner = [p for p in partner_segments if p.layer == seg.layer]
    if not same_layer_partner:
        return 1.0

    mid_pt = Point(seg.midpoint.x, seg.midpoint.y)
    best_dist = math.inf
    nearest_partner_pt: Optional[Point] = None
    for pseg in same_layer_partner:
        pline = pseg.to_centerline()
        d = float(mid_pt.distance(pline))
        if d < best_dist:
            best_dist = d
            _, np_pt = nearest_points(mid_pt, pline)
            nearest_partner_pt = np_pt

    if nearest_partner_pt is None:
        return 1.0

    vx = nearest_partner_pt.x - seg.midpoint.x
    vy = nearest_partner_pt.y - seg.midpoint.y
    dot = vx * normal[0] + vy * normal[1]
    # Point strictly AWAY from the partner leg so intra-pair gap never pinches!
    return -1.0 if dot > 0.0 else 1.0


def find_asymmetry_origin(
    pos_segments: Sequence[TraceSegment],
    neg_segments: Sequence[TraceSegment],
    pos_directed: Sequence[Tuple[int, bool]],
    neg_directed: Sequence[Tuple[int, bool]],
) -> Optional[Point2D]:
    """Estimate the geometric origin of intra-pair length asymmetry along a branch.

    Inspects:
      1. Pad breakout length mismatch at launch (start of path) and landing (end of path).
      2. Unbalanced bends along the shorter leg.
    Returns the world coordinate where compensation should be localized.
    """
    if not pos_directed or not neg_directed:
        return None

    def _ordered_pts(
        segs: Sequence[TraceSegment], directed: Sequence[Tuple[int, bool]]
    ) -> List[Tuple[Point2D, Point2D]]:
        out: List[Tuple[Point2D, Point2D]] = []
        for idx, is_rev in directed:
            if 0 <= idx < len(segs):
                s = segs[idx]
                out.append((s.end, s.start) if is_rev else (s.start, s.end))
        return out

    p_chain = _ordered_pts(pos_segments, pos_directed)
    n_chain = _ordered_pts(neg_segments, neg_directed)
    if not p_chain or not n_chain:
        return None

    launch_diff = abs(
        p_chain[0][0].distance_to(p_chain[0][1]) - n_chain[0][0].distance_to(n_chain[0][1])
    )
    land_diff = abs(
        p_chain[-1][0].distance_to(p_chain[-1][1]) - n_chain[-1][0].distance_to(n_chain[-1][1])
    )

    # Check net bend imbalance along the path
    max_bend_pt: Optional[Point2D] = None
    net_turn_deg = 0.0
    for a, b in zip(p_chain[:-1], p_chain[1:]):
        ang_a = math.degrees(math.atan2(a[1].y - a[0].y, a[1].x - a[0].x))
        ang_b = math.degrees(math.atan2(b[1].y - b[0].y, b[1].x - b[0].x))
        delta = ((ang_b - ang_a + 180.0) % 360.0) - 180.0
        if abs(delta) > 5.0:
            net_turn_deg += delta
            if max_bend_pt is None:
                max_bend_pt = a[1]

    # Estimate bend-induced length delta (~0.124 mm per 45-deg unbalanced turn)
    bend_est_mm = abs(net_turn_deg) / 45.0 * 0.124

    if launch_diff >= land_diff and launch_diff >= bend_est_mm:
        return p_chain[0][1]
    if land_diff >= launch_diff and land_diff >= bend_est_mm:
        return p_chain[-1][0]
    if max_bend_pt is not None:
        return max_bend_pt
    return p_chain[0][1]


def insert_phase_bump_on_segment(
    seg: TraceSegment,
    seg_index: int,
    extra_len_mm: float,
    partner_segments: Sequence[TraceSegment],
    obstacles: ObstacleIndex,
    config: RouterConfig,
    *,
    asymmetry_origin: Optional[Point2D] = None,
    max_bump_height_mm: float = 1.6,
    tolerance_mm: float = 0.015,
    allow_in_bga_collar: bool = False,
) -> Tuple[List[TraceSegment], float, int, Optional[Point2D]]:
    """Insert localized outward 45-degree phase bump(s) into ``seg``.

    Returns ``(new_segments, achieved_extra_mm, bumps_inserted, bump_center_pt)``.
    """
    if extra_len_mm <= tolerance_mm or seg.length_mm < 0.70:
        return [seg], 0.0, 0, None

    w = seg.width_mm
    tangent, normal, seg_len = _build_local_frame(seg.start, seg.end)
    side = _outward_normal_sign(seg, partner_segments)

    chamfer = round(max(1.25 * w, 0.15), 4)
    self_e2e = max(2.0 * w, 0.24)
    flat = max(0.18, self_e2e + w - 2.0 * chamfer)
    lead_margin = 0.20

    usable_len = seg_len - 2.0 * lead_margin
    if usable_len < 0.40:
        return [seg], 0.0, 0, None

    # Project asymmetry_origin onto this segment to localize bump closest to skew source
    if asymmetry_origin is not None:
        s_pref = (
            (asymmetry_origin.x - seg.start.x) * tangent[0]
            + (asymmetry_origin.y - seg.start.y) * tangent[1]
        )
        s_pref = max(lead_margin, min(seg_len - lead_margin, s_pref))
    else:
        s_pref = lead_margin + 0.25 * usable_len

    replaced_keys = {(seg.net_id, seg_index)}

    def _try_bump(
        s0: float,
        n_bumps: int,
        amp: float,
    ) -> Optional[Tuple[List[TraceSegment], float, Point2D]]:
        wave_pts, s_end = build_chamfered_wave_points(
            seg.start,
            tangent,
            normal,
            s_start=s0,
            num_lobes=n_bumps,
            amplitude_mm=amp,
            chamfer_mm=chamfer,
            flat_mm=flat,
            side=side,
            bilateral=False,
        )
        if s_end > seg_len - lead_margin + 1e-4 or s0 < lead_margin - 1e-4:
            return None

        full_pts = [seg.start] + wave_pts + [seg.end]
        cand_segs = _polyline_to_segments(
            full_pts,
            net_id=seg.net_id,
            layer=seg.layer,
            width_mm=w,
            is_meander=True,
        )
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

        # Validate against ObstacleIndex (note partner_net_id=None so partner leg IS checked
        # for >= diff_gap clearance — outward bump always increases gap!)
        ok = obstacles.check_candidate_segments(
            seg.net_id,
            seg.layer,
            cand_segs,
            replaced_seg_keys=replaced_keys,
            attachment_points=[seg.start, seg.end],
            self_e2e_mm=self_e2e,
            allow_in_bga_collar=allow_in_bga_collar,
            partner_net_id=None,
            skip_untouched_external=True,
        )
        if not ok:
            return None
        gain = sum(s.length_mm for s in cand_segs) - seg_len
        center_pt = _to_world(seg.start, tangent, normal, 0.5 * (s0 + s_end), 0.5 * side * amp)
        return cand_segs, gain, center_pt

    # Candidate longitudinal anchor points sorted by closeness to asymmetry origin
    n_slots = max(5, int(usable_len / 0.40) + 1)
    slot_positions = [
        lead_margin + usable_len * i / max(1, n_slots - 1) for i in range(n_slots)
    ]
    slot_positions.sort(key=lambda sv: abs(sv - s_pref))

    best_result: Optional[Tuple[List[TraceSegment], float, int, Point2D]] = None

    # Prefer 1 compact bump first, then 2..4 compact bumps if larger skew must be absorbed
    for n_bumps in (1, 2, 3, 4):
        # Minimum span needed for small bump
        min_span = n_bumps * (0.10 + flat) + max(0, n_bumps - 1) * flat
        if min_span > usable_len:
            continue

        for s_anchor in slot_positions:
            # Skip points inside BGA collar unless explicitly allowed
            probe_pt = _to_world(seg.start, tangent, normal, s_anchor, 0.0)
            if not allow_in_bga_collar and obstacles.inside_any_bga_collar(
                Point(probe_pt.x, probe_pt.y)
            ):
                continue

            # Determine maximum lateral clearance on the outward side at s_anchor
            max_lat = obstacles.max_lateral_clearance(
                seg.net_id,
                seg.layer,
                probe_pt,
                (side * normal[0], side * normal[1]),
                w,
                max_probe_mm=max_bump_height_mm,
                replaced_seg_keys=replaced_keys,
                self_e2e_mm=self_e2e,
                allow_in_bga_collar=allow_in_bga_collar,
                steps=8,
            )
            if max_lat < 0.04:
                continue

            # Adjust s0 so bump fits inside [lead_margin, seg_len - lead_margin]
            est_span = n_bumps * (4.0 * chamfer + flat) + max(0, n_bumps - 1) * flat
            s0 = max(lead_margin, min(seg_len - lead_margin - min(est_span, usable_len), s_anchor))

            # Binary-search amplitude in [0.03, max_lat] to match extra_len_mm
            hi_amp = min(max_lat, max_bump_height_mm)
            lo_amp = 0.03

            # First check if hi_amp itself is valid; if not, shrink hi_amp to max valid
            hi_res = _try_bump(s0, n_bumps, hi_amp)
            if hi_res is None:
                vlo, vhi = lo_amp, hi_amp
                vbest = None
                for _ in range(10):
                    mid = 0.5 * (vlo + vhi)
                    r = _try_bump(s0, n_bumps, mid)
                    if r is not None:
                        vbest = r
                        vlo = mid
                        if r[1] >= extra_len_mm:
                            break
                    else:
                        vhi = mid
                if vbest is None:
                    continue
                hi_res = vbest
                hi_amp = vlo

            if hi_res[1] <= extra_len_mm + tolerance_mm:
                if best_result is None or hi_res[1] > best_result[1]:
                    best_result = (hi_res[0], hi_res[1], n_bumps, hi_res[2])
                if abs(hi_res[1] - extra_len_mm) <= tolerance_mm:
                    return best_result
                continue

            # Overshoots target -> binary-search exact height
            lo, hi = lo_amp, hi_amp
            local_best = hi_res
            for _ in range(18):
                mid = 0.5 * (lo + hi)
                r = _try_bump(s0, n_bumps, mid)
                if r is None:
                    hi = mid
                    continue
                if abs(r[1] - extra_len_mm) < abs(local_best[1] - extra_len_mm):
                    local_best = r
                if abs(r[1] - extra_len_mm) <= tolerance_mm * 0.5:
                    local_best = r
                    break
                if r[1] < extra_len_mm:
                    lo = mid
                else:
                    hi = mid

            if (
                best_result is None
                or abs(local_best[1] - extra_len_mm) < abs(best_result[1] - extra_len_mm)
            ):
                best_result = (local_best[0], local_best[1], n_bumps, local_best[2])
            if abs(local_best[1] - extra_len_mm) <= tolerance_mm:
                return best_result

    if best_result is None:
        return [seg], 0.0, 0, None
    return best_result


def compensate_branch_skew(
    board: BoardModel,
    pair: DiffPairSpec,
    pos_segments: List[TraceSegment],
    neg_segments: List[TraceSegment],
    *,
    pos_candidate_indices: Sequence[int],
    neg_candidate_indices: Sequence[int],
    pos_directed: Sequence[Tuple[int, bool]],
    neg_directed: Sequence[Tuple[int, bool]],
    skew_ps: float,
    delay_model: DelayModel,
    obstacles: ObstacleIndex,
    config: RouterConfig,
    branch_label: str = "main",
    target_skew_ps: Optional[float] = None,
) -> Tuple[List[TraceSegment], List[TraceSegment], PhaseBumpResult]:
    """Close intra-pair skew ``skew_ps = T(P) - T(N)`` on one branch segment subset."""
    limit_ps = config.skew_budgets.intra_pair_diff_ps
    tol_ps = target_skew_ps if target_skew_ps is not None else min(0.5, 0.4 * limit_ps)

    if abs(skew_ps) <= tol_ps:
        return list(pos_segments), list(neg_segments), PhaseBumpResult(
            pair_name=pair.name,
            branch_label=branch_label,
            initial_skew_ps=round(skew_ps, 3),
            final_skew_ps=round(skew_ps, 3),
            compensated_net_id=None,
            compensated_net_name=None,
            added_length_mm=0.0,
            bumps_inserted=0,
            passed=abs(skew_ps) <= limit_ps + 1e-6,
        )

    origin_pt = find_asymmetry_origin(pos_segments, neg_segments, pos_directed, neg_directed)
    # If skew_ps > 0, P is longer -> bump N; else bump P
    bump_pos = skew_ps < 0.0
    work_p = list(pos_segments)
    work_n = list(neg_segments)
    target_segs = work_p if bump_pos else work_n
    partner_segs = work_n if bump_pos else work_p
    target_net_id = pair.pos_net_id if bump_pos else pair.neg_net_id
    target_net_name = pair.pos_name if bump_pos else pair.neg_name
    cand_indices = list(pos_candidate_indices if bump_pos else neg_candidate_indices)

    if not cand_indices:
        return work_p, work_n, PhaseBumpResult(
            pair_name=pair.name,
            branch_label=branch_label,
            initial_skew_ps=round(skew_ps, 3),
            final_skew_ps=round(skew_ps, 3),
            compensated_net_id=target_net_id,
            compensated_net_name=target_net_name,
            added_length_mm=0.0,
            bumps_inserted=0,
            asymmetry_origin_mm=origin_pt.as_tuple() if origin_pt else None,
            passed=abs(skew_ps) <= limit_ps + 1e-6,
            note="No candidate segments available on shorter leg",
        )

    # Rank candidate segments by closeness to asymmetry_origin (while preferring segments >= 1.0mm)
    def _rank_key(idx: int) -> Tuple[int, float, float]:
        s = target_segs[idx]
        too_short = 1 if s.length_mm < 1.0 else 0
        dist_origin = (
            s.midpoint.distance_to(origin_pt) if origin_pt is not None else 0.0
        )
        return (too_short, dist_origin, -s.length_mm)

    ordered_cands = sorted(
        [i for i in cand_indices if 0 <= i < len(target_segs)],
        key=_rank_key,
    )

    index_map = {i: i for i in range(len(target_segs))}
    remaining_ps = abs(skew_ps)
    total_added_mm = 0.0
    total_added_ps = 0.0
    total_bumps = 0
    first_bump_pt: Optional[Point2D] = None

    for orig_i in ordered_cands:
        if remaining_ps <= tol_ps:
            break
        cur_i = index_map[orig_i]
        seg = target_segs[cur_i]
        req_mm = delay_model.length_for_delay_mm(remaining_ps, seg.layer, is_diff=True)
        tol_mm = max(0.01, delay_model.length_for_delay_mm(tol_ps * 0.5, seg.layer, is_diff=True))

        new_segs, gained_mm, n_bumps, bpt = insert_phase_bump_on_segment(
            seg,
            cur_i,
            req_mm,
            partner_segs,
            obstacles,
            config,
            asymmetry_origin=origin_pt,
            tolerance_mm=tol_mm,
        )
        if gained_mm > 1e-3:
            delta_cnt = len(new_segs) - 1
            target_segs[cur_i : cur_i + 1] = new_segs
            for k, mapped in list(index_map.items()):
                if mapped > cur_i:
                    index_map[k] = mapped + delta_cnt
            obstacles.update_net_segments(target_net_id, target_segs)
            gained_ps = delay_model.trace_delay_ps(gained_mm, seg.layer, is_diff=True)
            total_added_mm += gained_mm
            total_added_ps += gained_ps
            remaining_ps = max(0.0, abs(skew_ps) - total_added_ps)
            total_bumps += n_bumps
            if first_bump_pt is None and bpt is not None:
                first_bump_pt = bpt

    final_skew_ps = (
        skew_ps + total_added_ps if bump_pos else skew_ps - total_added_ps
    )
    passed = abs(final_skew_ps) <= limit_ps + 1e-6

    return work_p, work_n, PhaseBumpResult(
        pair_name=pair.name,
        branch_label=branch_label,
        initial_skew_ps=round(skew_ps, 3),
        final_skew_ps=round(final_skew_ps, 3),
        compensated_net_id=target_net_id,
        compensated_net_name=target_net_name,
        added_length_mm=round(total_added_mm, 5),
        bumps_inserted=total_bumps,
        bump_position_mm=first_bump_pt.as_tuple() if first_bump_pt else None,
        asymmetry_origin_mm=origin_pt.as_tuple() if origin_pt else None,
        passed=passed,
        note="" if passed else f"Residual intra-pair skew {final_skew_ps:+.2f}ps > +/-{limit_ps}ps",
    )


def compensate_diff_pair_skew(
    board: BoardModel,
    pair: DiffPairSpec,
    pos_segments: List[TraceSegment],
    neg_segments: List[TraceSegment],
    pos_arcs: Sequence[TraceArc],
    neg_arcs: Sequence[TraceArc],
    pos_vias: Sequence[Via],
    neg_vias: Sequence[Via],
    delay_model: DelayModel,
    obstacles: ObstacleIndex,
    config: RouterConfig,
    *,
    dram_refs: Optional[Sequence[str]] = None,
    topology_mode: Optional[str] = None,
) -> Tuple[List[TraceSegment], List[TraceSegment], List[PhaseBumpResult]]:
    """Topology-aware intra-pair phase equalization for a differential pair (CK or DQS).

    Handles point-to-point DQS pairs as well as multi-DRAM CK pairs across
    Fly-by / Daisy-chain / Multidrop (hop-by-hop) and T-topology / Star
    (shared trunk + per-DRAM branches) so |T(P) - T(N)| <= +/-2 ps at EVERY load.
    """
    work_p = list(pos_segments)
    work_n = list(neg_segments)
    results: List[PhaseBumpResult] = []
    mode = topology_mode or config.topology.addr_cmd_ctrl_clock.mode

    def _measure() -> Tuple[NetFlightTime, NetFlightTime]:
        ft_p = delay_model.compute_net_flight_time(
            board, pair.pos_net_id, work_p, pos_arcs, pos_vias
        )
        ft_n = delay_model.compute_net_flight_time(
            board, pair.neg_net_id, work_n, neg_arcs, neg_vias
        )
        return ft_p, ft_n

    ft_p, ft_n = _measure()

    # Determine relevant DRAM sinks
    if dram_refs is not None:
        sinks = [r for r in dram_refs if r in ft_p.branches and r in ft_n.branches]
    else:
        cfg_drams = list(config.topology.addr_cmd_ctrl_clock.dram_order)
        sinks = [r for r in cfg_drams if r in ft_p.branches and r in ft_n.branches]
        if not sinks:
            sinks = [r for r in ft_p.branches if r in ft_n.branches]

    if not sinks:
        return work_p, work_n, results

    # Single-sink (DQS or single-DRAM CK)
    if len(sinks) == 1:
        sref = sinks[0]
        br_p = ft_p.branches[sref]
        br_n = ft_n.branches[sref]
        skew_ps = br_p.total_delay_ps - br_n.total_delay_ps
        work_p, work_n, res = compensate_branch_skew(
            board,
            pair,
            work_p,
            work_n,
            pos_candidate_indices=br_p.segment_indices,
            neg_candidate_indices=br_n.segment_indices,
            pos_directed=br_p.directed_segments,
            neg_directed=br_n.directed_segments,
            skew_ps=skew_ps,
            delay_model=delay_model,
            obstacles=obstacles,
            config=config,
            branch_label=sref,
        )
        results.append(res)
        return work_p, work_n, results

    # Multi-sink (e.g. CK to U2, U3)
    if mode in {"t_topology", "star"}:
        # 1. Compensate common trunk skew (if all branches share the same skew sign)
        skews = [ft_p.branches[r].total_delay_ps - ft_n.branches[r].total_delay_ps for r in sinks]
        trunk_p = ft_p.shared_trunk_segment_indices(sinks)
        trunk_n = ft_n.shared_trunk_segment_indices(sinks)
        if trunk_p and trunk_n and (all(s > 0.5 for s in skews) or all(s < -0.5 for s in skews)):
            common_skew = min(skews) if skews[0] > 0 else max(skews)
            p_dir = [d for d in ft_p.branches[sinks[0]].directed_segments if d[0] in set(trunk_p)]
            n_dir = [d for d in ft_n.branches[sinks[0]].directed_segments if d[0] in set(trunk_n)]
            work_p, work_n, res = compensate_branch_skew(
                board,
                pair,
                work_p,
                work_n,
                pos_candidate_indices=trunk_p,
                neg_candidate_indices=trunk_n,
                pos_directed=p_dir,
                neg_directed=n_dir,
                skew_ps=common_skew,
                delay_model=delay_model,
                obstacles=obstacles,
                config=config,
                branch_label="trunk",
            )
            results.append(res)

        # 2. Compensate residual skew on each exclusive branch M -> U_k
        for sref in sinks:
            ft_p, ft_n = _measure()
            br_p = ft_p.branches[sref]
            br_n = ft_n.branches[sref]
            skew_ps = br_p.total_delay_ps - br_n.total_delay_ps
            excl_p = ft_p.exclusive_branch_segment_indices(sref, sinks)
            excl_n = ft_n.exclusive_branch_segment_indices(sref, sinks)
            if not excl_p:
                excl_p = list(br_p.segment_indices)
            if not excl_n:
                excl_n = list(br_n.segment_indices)
            p_dir = [d for d in br_p.directed_segments if d[0] in set(excl_p)]
            n_dir = [d for d in br_n.directed_segments if d[0] in set(excl_n)]
            work_p, work_n, res = compensate_branch_skew(
                board,
                pair,
                work_p,
                work_n,
                pos_candidate_indices=excl_p,
                neg_candidate_indices=excl_n,
                pos_directed=p_dir,
                neg_directed=n_dir,
                skew_ps=skew_ps,
                delay_model=delay_model,
                obstacles=obstacles,
                config=config,
                branch_label=sref,
            )
            results.append(res)
        return work_p, work_n, results

    # Fly-by / Daisy-chain / Multidrop: equalize sequentially hop-by-hop (U1->U2, then U2->U3)
    vtt_prefix = config.topology.addr_cmd_ctrl_clock.vtt_termination.resistor_prefix.upper()
    vtt_refs_p = [
        r for r in ft_p.branches
        if r.upper().startswith(vtt_prefix)
        or (r in board.footprints and board.footprints[r].is_vtt_resistor)
    ]
    vtt_refs_n = [
        r for r in ft_n.branches
        if r.upper().startswith(vtt_prefix)
        or (r in board.footprints and board.footprints[r].is_vtt_resistor)
    ]

    for sref in sinks:
        ft_p, ft_n = _measure()
        hops_p = ft_p.flyby_hop_segment_indices(sinks, vtt_refs=vtt_refs_p)
        hops_n = ft_n.flyby_hop_segment_indices(sinks, vtt_refs=vtt_refs_n)
        br_p = ft_p.branches[sref]
        br_n = ft_n.branches[sref]
        skew_ps = br_p.total_delay_ps - br_n.total_delay_ps
        cand_p = hops_p.get(sref) or list(br_p.segment_indices)
        cand_n = hops_n.get(sref) or list(br_n.segment_indices)
        p_dir = [d for d in br_p.directed_segments if d[0] in set(cand_p)]
        n_dir = [d for d in br_n.directed_segments if d[0] in set(cand_n)]
        work_p, work_n, res = compensate_branch_skew(
            board,
            pair,
            work_p,
            work_n,
            pos_candidate_indices=cand_p,
            neg_candidate_indices=cand_n,
            pos_directed=p_dir,
            neg_directed=n_dir,
            skew_ps=skew_ps,
            delay_model=delay_model,
            obstacles=obstacles,
            config=config,
            branch_label=sref,
        )
        results.append(res)

    return work_p, work_n, results
