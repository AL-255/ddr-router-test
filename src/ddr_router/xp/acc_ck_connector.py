"""Deterministic geometric synthesizer for all 27 shared ACC/CK/RST nets across 5 topologies.

Counterpart to ``ribbon_connector.py`` (zero grid PathFinder!). Composes the verified
Stage 3 building blocks from ``bus_untangler.py``:
  - ``plan_trunk_to_dram_comb_taps``       — orthogonal-layer pass-through DRAM taps
  - ``plan_trunk_to_vtt_taps``             — stub-free terminating ``R_VTT`` comb
  - ``plan_binary_t_split_junction``       — 2-DRAM balanced ``M0`` split (``SK-9 = 0.0000 mm``)
  - ``plan_2level_binary_t_tree_junctions`` — 4-DRAM ``M0/M_L/M_R`` H/T-tree (``SK-9 = 0.0000 mm``)
  - ``place_gnd_stitching_vias``           — minimal set-cover GND return-path stitching (``<= 1.50 mm``)

Supports BOTH:
  - **Zynq-7020 (`2×` DDR3L `U2..U3`, `72.0 × 64.0 mm`)** — `24 ACC + 1 DRST_B + CK_P/N` (`27` nets)
  - **Kintex-7 `7K325T` (`4×` inline DDR3L `U2..U5`, `108.0 × 80.0 mm`)** — `24 ACC + 1 DRST_B + CK_P/N` (`27` nets)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from ..model.board import BoardModel
from ..model.geometry import Point2D, TraceSegment, Via
from .bus_untangler import (
    CombTapPlan,
    TSplitJunctionPlan,
    chamfer_polyline_45,
    compute_crossing_segments,
    compute_min_copper_clearance,
    compute_min_hole_clearance,
    plan_2level_binary_t_tree_junctions,
    plan_binary_t_split_junction,
    plan_trunk_to_dram_comb_taps,
    plan_trunk_to_vtt_taps,
)
from .types import (
    BundleMember,
    EscapePortal,
    OrderedEscapeResult,
    SketchPlan,
    TopologyMode,
    XPConfig,
    count_non_obtuse_bends,
    polyline_to_segments,
)


@dataclass
class AccCkSynthesisResult:
    """Complete deterministic routing output for all shared ``ACC + CK_P/N + RST`` nets."""

    topology_mode: TopologyMode
    segments: List[TraceSegment]
    vias: List[Via]
    stitching_vias: List[Via]
    routed_net_ids: Set[int]
    unrouted_net_ids: Set[int]
    dram_refs: Tuple[str, ...]
    trunk_lane_ys: Dict[str, float] = field(default_factory=dict)
    comb_plans: List[CombTapPlan] = field(default_factory=list)
    vtt_plan: Optional[CombTapPlan] = None
    t_split_plans: Dict[str, TSplitJunctionPlan] = field(default_factory=dict)
    sk9_max_mm: float = 0.0
    ck_diff_skew_mm: float = 0.0
    right_angle_count: int = 0
    diagnostics: Dict[str, Any] = field(default_factory=dict)


def _discover_controller_and_drams(board: BoardModel) -> Tuple[str, List[str]]:
    """Return ``(controller_ref, [dram_refs sorted left-to-right])``."""
    dram_refs = sorted(
        {bl.dram_ref for bl in board.ddr_groups.byte_lanes.values()},
        key=lambda r: board.footprints[r].pos.x if r in board.footprints else 0.0,
    )
    if not dram_refs:
        dram_refs = sorted(
            [r for r in board.footprints if r.startswith("U") and r != "U1"],
            key=lambda r: board.footprints[r].pos.x,
        )
    ctrl_ref = "U1" if "U1" in board.footprints else next(
        (r for r in sorted(board.footprints) if r not in dram_refs), "U1"
    )
    return ctrl_ref, dram_refs


def _build_acc_ck_members(
    board: BoardModel,
    xcfg: XPConfig,
) -> List[BundleMember]:
    """Build ordered atomic ``BundleMember`` list: ``ACC`` + ``DRST_B`` + coupled ``CK_P/N``."""
    groups = board.ddr_groups
    members: List[BundleMember] = []

    for nid in sorted(groups.acc_net_ids, key=lambda n: groups.get(n).name):
        spec = groups.get(nid)
        members.append(
            BundleMember(
                member_id=spec.name,
                is_diff=False,
                net_ids=(nid,),
                net_names=(spec.name,),
                width_mm=xcfg.se_width_mm,
                outer_clearance_mm=xcfg.intra_group_gap_mm,
                group_kind="ACC",
            )
        )
    for nid in sorted(groups.reset_net_ids, key=lambda n: groups.get(n).name):
        spec = groups.get(nid)
        members.append(
            BundleMember(
                member_id=spec.name,
                is_diff=False,
                net_ids=(nid,),
                net_names=(spec.name,),
                width_mm=xcfg.se_width_mm,
                outer_clearance_mm=xcfg.intra_group_gap_mm,
                group_kind="RST",
            )
        )
    for ck in groups.clock_pairs:
        members.append(
            BundleMember(
                member_id=ck.name,
                is_diff=True,
                net_ids=(ck.pos_net_id, ck.neg_net_id),
                net_names=(ck.pos_name, ck.neg_name),
                width_mm=xcfg.diff_width_mm,
                diff_gap_mm=xcfg.diff_gap_mm,
                outer_clearance_mm=xcfg.clock_gap_mm,
                group_kind="CK",
            )
        )
    return members


def _perimeter_portal_order(
    members: Sequence[BundleMember],
    escape_result: OrderedEscapeResult,
    dram_ref: str,
    dram_center: Point2D,
) -> List[str]:
    """Order DRAM ``ACC/CK/RST`` portals in planar CCW perimeter order (west -> north -> east)."""
    keyed: List[Tuple[Tuple[int, float], str]] = []
    for m in members:
        pts: List[EscapePortal] = []
        for nid in m.net_ids:
            matches = [p for p in escape_result.portals_by_net.get(nid, []) if p.bga_ref == dram_ref]
            if matches:
                pts.append(matches[0])
        if not pts:
            keyed.append(((1, 0.0), m.member_id))
            continue
        cx = sum(p.exit_pos.x for p in pts) / len(pts)
        cy = sum(p.exit_pos.y for p in pts) / len(pts)
        dx = cx - dram_center.x
        dy = cy - dram_center.y
        # Classify west (0, bottom->top), north (1, left->right), east (2, top->bottom)
        if abs(dx) > 3.5 and dx < 0 and dy > -4.8:
            sort_key = (0, -cy)
        elif abs(dx) > 3.5 and dx > 0 and dy > -4.8:
            sort_key = (2, cy)
        else:
            sort_key = (1, cx)
        keyed.append((sort_key, m.member_id))
    keyed.sort(key=lambda item: item[0])
    return [mid for _, mid in keyed]


def _order_by_x(
    members: Sequence[BundleMember],
    escape_result: OrderedEscapeResult,
    ref: str,
) -> List[str]:
    """Order ``members`` strictly left-to-right by their ``EscapePortal.exit_pos.x`` on ``ref``."""
    scored: List[Tuple[float, str]] = []
    for idx, m in enumerate(members):
        xs = [
            p.exit_pos.x
            for nid in m.net_ids
            for p in escape_result.portals_by_net.get(nid, [])
            if p.bga_ref == ref
        ]
        x_val = sum(xs) / len(xs) if xs else float(idx)
        scored.append((x_val, m.member_id))
    scored.sort(key=lambda item: item[0])
    return [mid for _, mid in scored]


def _compute_compact_lane_ys(
    members: Sequence[BundleMember],
    lane_order: Sequence[str],
    y_top: float,
    y_bottom: float,
    xcfg: XPConfig,
) -> Dict[str, float]:
    """Compute DRC-safe horizontal ``B.Cu`` highway lane Ys fitting inside ``[y_top, y_bottom]``."""
    member_map = {m.member_id: m for m in members}
    n = len(lane_order)
    if n == 0:
        return {}
    if n == 1:
        return {lane_order[0]: round(0.5 * (y_top + y_bottom), 4)}

    # Ideal 3W/4W/5W spacing first; smoothly scale down toward DRC-safe floor if tight!
    def _min_step(a: BundleMember, b: BundleMember, *, tight: bool) -> float:
        ha = (0.5 * (a.width_mm + a.diff_gap_mm) + 0.5 * a.width_mm) if a.is_diff else (0.5 * a.width_mm)
        hb = (0.5 * (b.width_mm + b.diff_gap_mm) + 0.5 * b.width_mm) if b.is_diff else (0.5 * b.width_mm)
        if tight:
            # Ensure >= 0.120 mm trace-to-adjacent-via-pad clearance when comb vias drop!
            gap = xcfg.clock_gap_mm * 0.72 if (a.is_diff or b.is_diff) else max(xcfg.min_clearance_mm + 0.150, 0.240)
            return round(max(ha + hb + gap, (0.5 * xcfg.via_pad_mm + 0.5 * max(a.width_mm, b.width_mm) + 0.120) if not (a.is_diff or b.is_diff) else 0.560), 4)
        gap = max(a.outer_clearance_mm, b.outer_clearance_mm)
        return round(ha + hb + gap, 4)

    ideal_steps = [_min_step(member_map[lane_order[i - 1]], member_map[lane_order[i]], tight=False) for i in range(1, n)]
    tight_steps = [_min_step(member_map[lane_order[i - 1]], member_map[lane_order[i]], tight=True) for i in range(1, n)]
    avail = max(0.5, y_bottom - y_top)
    ideal_span = sum(ideal_steps)
    tight_span = sum(tight_steps)

    if ideal_span <= avail:
        steps = ideal_steps
        y_cur = round(y_top + 0.5 * (avail - ideal_span), 4)
    elif tight_span <= avail:
        frac = (avail - tight_span) / max(1e-6, ideal_span - tight_span)
        steps = [round(t + frac * (i - t), 4) for t, i in zip(tight_steps, ideal_steps)]
        y_cur = round(y_top, 4)
    else:
        steps = tight_steps
        y_cur = round(y_top, 4)

    out: Dict[str, float] = {lane_order[0]: y_cur}
    for i, st in enumerate(steps, start=1):
        y_cur = round(y_cur + st, 4)
        out[lane_order[i]] = y_cur
    return out


def _compute_dram_tap_xs(
    members: Sequence[BundleMember],
    portal_order: Sequence[str],
    dram_center_x: float,
    xcfg: XPConfig,
    dram_half_width_mm: float = 5.4,
) -> Dict[str, float]:
    """Compute evenly spaced, DRC-safe vertical ``F.Cu`` comb tap columns centered on a DRAM."""
    member_map = {m.member_id: m for m in members}
    n = len(portal_order)
    if n == 0:
        return {}
    if n == 1:
        return {portal_order[0]: round(dram_center_x, 4)}

    min_se_col = max(0.5 * xcfg.via_pad_mm + 0.5 * xcfg.se_width_mm + xcfg.min_clearance_mm + 0.04, 0.400)
    pair_h = max(0.5 * (xcfg.diff_width_mm + xcfg.diff_gap_mm), 0.198)
    min_ck_col = pair_h + 0.5 * xcfg.via_pad_mm + 0.5 * xcfg.se_width_mm + xcfg.min_clearance_mm + 0.08

    steps = [
        round(min_ck_col if (member_map[portal_order[i - 1]].is_diff or member_map[portal_order[i]].is_diff) else min_se_col, 4)
        for i in range(1, n)
    ]
    total_w = sum(steps)
    target_w = max(total_w, 2.0 * dram_half_width_mm)
    scale = target_w / max(1e-6, total_w)
    x_cur = round(dram_center_x - 0.5 * target_w, 4)
    out: Dict[str, float] = {portal_order[0]: x_cur}
    for i, st in enumerate(steps, start=1):
        x_cur = round(x_cur + st * scale, 4)
        out[portal_order[i]] = x_cur
    return out


def _synthesize_vertical_feed_to_trunk(
    members: Sequence[BundleMember],
    lane_order: Sequence[str],
    lane_ys: Dict[str, float],
    feed_x_center: float,
    y_feed_start: float,
    x_join: float,
    xcfg: XPConfig,
    layer: str = "B.Cu",
    turn_left: bool = True,
) -> List[TraceSegment]:
    """Emit non-crossing 45°-chamfered vertical feed riser turning cleanly into ``lane_ys``."""
    member_map = {m.member_id: m for m in members}
    n = len(lane_order)
    if n == 0:
        return []
    # Assign outer-to-inner X columns so turning left or right has ZERO crossings!
    #   turning LEFT (-x): smallest y (topmost) uses LEFTMOST column; largest y uses RIGHTMOST
    #   turning RIGHT (+x): smallest y (topmost) uses RIGHTMOST column; largest y uses LEFTMOST
    step_se = max(xcfg.se_width_mm + xcfg.intra_group_gap_mm * 0.85, 0.360)
    pair_half = 0.5 * (xcfg.diff_width_mm + xcfg.diff_gap_mm) + 0.5 * xcfg.diff_width_mm
    steps = [
        round(
            pair_half + 0.5 * xcfg.se_width_mm + xcfg.clock_gap_mm * 0.72
            if (member_map[lane_order[i - 1]].is_diff or member_map[lane_order[i]].is_diff)
            else step_se,
            4,
        )
        for i in range(1, n)
    ]
    total_w = sum(steps)
    # Keep ALL vertical feed columns strictly on the correct side of x_join (zero foldback!)
    if turn_left:
        x_cur = round(max(feed_x_center - 0.5 * total_w, x_join + 0.60), 4)
    else:
        x_cur = round(min(feed_x_center - 0.5 * total_w, x_join - total_w - 0.60), 4)
    ordered_by_y = sorted(lane_order, key=lambda mid: lane_ys[mid])
    col_order = list(reversed(ordered_by_y)) if turn_left else ordered_by_y

    feed_xs: Dict[str, float] = {col_order[0]: x_cur}
    for i, st in enumerate(steps, start=1):
        x_cur = round(x_cur + st, 4)
        feed_xs[col_order[i]] = x_cur

    segs: List[TraceSegment] = []
    chamfer_mm = 0.24
    for mid in lane_order:
        m = member_map[mid]
        yc = lane_ys[mid]
        xf = feed_xs[mid]
        if not m.is_diff:
            raw = [Point2D(xf, y_feed_start), Point2D(xf, yc), Point2D(x_join, yc)]
            pts = chamfer_polyline_45(raw, chamfer_mm=chamfer_mm, max_ratio=0.45)
            segs.extend(polyline_to_segments(m.net_ids[0], layer, pts, m.width_mm))
        else:
            p_nid, n_nid = m.net_ids
            half = 0.5 * (m.width_mm + m.diff_gap_mm)
            # Concentric coupled 45° elbow keeping P upper & N lower with zero crossing!
            if turn_left:
                xf_p, xf_n = round(xf + half, 4), round(xf - half, 4)
            else:
                xf_p, xf_n = round(xf - half, 4), round(xf + half, 4)
            y_p, y_n = round(yc - half, 4), round(yc + half, 4)
            pts_p = chamfer_polyline_45([Point2D(xf_p, y_feed_start), Point2D(xf_p, y_p), Point2D(x_join, y_p)], chamfer_mm=chamfer_mm, max_ratio=0.45)
            pts_n = chamfer_polyline_45([Point2D(xf_n, y_feed_start), Point2D(xf_n, y_n), Point2D(x_join, y_n)], chamfer_mm=chamfer_mm, max_ratio=0.45)
            segs.extend(polyline_to_segments(p_nid, layer, pts_p, m.width_mm))
            segs.extend(polyline_to_segments(n_nid, layer, pts_n, m.width_mm))
    return segs


def _compute_ck_skew_mm(segments: Sequence[TraceSegment], ck_pair: Tuple[int, int]) -> float:
    p_len = sum(s.length_mm for s in segments if s.net_id == ck_pair[0])
    n_len = sum(s.length_mm for s in segments if s.net_id == ck_pair[1])
    return abs(p_len - n_len)


def synthesize_acc_ck_topology(
    board: BoardModel,
    escape_result: OrderedEscapeResult,
    sketch_plan: SketchPlan,
    xcfg: XPConfig,
    *,
    topology_mode: Optional[TopologyMode] = None,
    enforce_3w: bool = False,
    add_stitching_vias: bool = True,
) -> AccCkSynthesisResult:
    """Deterministically route all shared ``ACC + CK_P/N + RST`` nets across all 5 topologies.

    Zero grid PathFinder! Adapts automatically to both 2-DRAM (`Zynq-7020`, `72×64 mm`)
    and 4-inline-DRAM (`Kintex-7 7K325T`, `108×80 mm`) boards.
    """
    mode: TopologyMode = topology_mode if topology_mode is not None else xcfg.topology_mode
    ctrl_ref, dram_refs = _discover_controller_and_drams(board)
    members = _build_acc_ck_members(board, xcfg)
    member_map = {m.member_id: m for m in members}
    routed_net_ids = {nid for m in members for nid in m.net_ids}
    gnd_nid = min(board.ddr_groups.gnd_net_ids) if board.ddr_groups.gnd_net_ids else 1
    ck_members = [m for m in members if m.is_diff]
    ck_pair_ids = ck_members[0].net_ids if ck_members else None

    if not members or not dram_refs:
        return AccCkSynthesisResult(
            topology_mode=mode,
            segments=[],
            vias=[],
            stitching_vias=[],
            routed_net_ids=set(),
            unrouted_net_ids=set(),
            dram_refs=tuple(dram_refs),
        )

    b_xmin, b_ymin, b_xmax, b_ymax = board.outline.bounds
    dram_centers = {r: board.footprints[r].pos for r in dram_refs}
    dram_top_ys = [
        min(
            (p.exit_pos.y for m in members for nid in m.net_ids for p in escape_result.portals_by_net.get(nid, []) if p.bga_ref == r),
            default=dram_centers[r].y - 6.8,
        )
        for r in dram_refs
    ]
    min_dram_top_y = min(dram_top_ys)

    # North highway B.Cu band strictly inside board outline (+0.85 mm edge/stitch margin)
    hw_y_top = round(b_ymin + 0.85, 4)
    hw_y_bot = round(max(hw_y_top + 4.0, min_dram_top_y - 0.85), 4)
    lane_order = _order_by_x(members, escape_result, ctrl_ref)
    # Place CK_P/N cleanly near the center of the highway if possible
    if ck_members:
        ck_id = ck_members[0].member_id
        if ck_id in lane_order:
            lane_order.remove(ck_id)
            lane_order.insert(len(lane_order) // 2, ck_id)

    lane_ys = _compute_compact_lane_ys(members, lane_order, hw_y_top, hw_y_bot, xcfg)

    dram_portal_orders = {
        r: _perimeter_portal_order(members, escape_result, r, dram_centers[r])
        for r in dram_refs
    }
    dram_tap_xs = {
        r: _compute_dram_tap_xs(members, dram_portal_orders[r], dram_centers[r].x, xcfg, dram_half_width_mm=5.2)
        for r in dram_refs
    }
    # Ensure tap Y sits strictly past max(lane_y) + via_pad/2 + CK flare height
    dram_tap_y = round(max(min_dram_top_y - 0.10, max(lane_ys.values()) + 0.90), 4)

    all_segs: List[TraceSegment] = []
    all_vias: List[Via] = []
    all_stitch: List[Via] = []
    comb_plans: List[CombTapPlan] = []
    t_split_plans: Dict[str, TSplitJunctionPlan] = {}
    vtt_plan: Optional[CombTapPlan] = None
    sk9_max = 0.0

    x_first_left = min(dram_tap_xs[dram_refs[0]].values()) - 1.0
    x_last_right = max(dram_tap_xs[dram_refs[-1]].values()) + 1.0
    x_vtt_origin = round(min(b_xmax - 12.5, x_last_right + 1.8), 4)

    if mode in ("fly_by", "daisy_chain", "multidrop"):
        # Shared monotonic B.Cu highway across ALL DRAMs (2x or 4x inline!) + stub-free R_VTT comb
        for idx, r in enumerate(dram_refs):
            xs_r = dram_tap_xs[r]
            tx_l = x_first_left if idx == 0 else round(min(xs_r.values()) - 1.2, 4)
            if idx + 1 < len(dram_refs):
                tx_r = round(min(dram_tap_xs[dram_refs[idx + 1]].values()) - 1.2, 4)
            else:
                tx_r = round(x_vtt_origin - 0.8, 4)

            plan = plan_trunk_to_dram_comb_taps(
                f"{mode}_comb_{r}",
                members,
                lane_order,
                dram_portal_orders[r],
                xcfg,
                lane_ys_map=lane_ys,
                tap_xs_map=xs_r,
                dram_y=dram_tap_y,
                dram_side="south",
                x_trunk_left=tx_l,
                x_trunk_right=tx_r,
                trunk_layer="B.Cu",
                tap_layer="F.Cu",
                enforce_3w=enforce_3w,
                add_stitching_vias=add_stitching_vias,
                gnd_net_id=gnd_nid,
            )
            comb_plans.append(plan)
            all_segs.extend(plan.segments)
            all_vias.extend(plan.vias)
            all_stitch.extend(plan.stitching_vias)

        # Stub-free terminating R_VTT comb at far right (past last DRAM)
        vtt_tap_xs = _compute_dram_tap_xs(
            members,
            lane_order,
            min(b_xmax - 6.0, x_vtt_origin + 4.8),
            xcfg,
            dram_half_width_mm=min(5.0, max(3.5, 0.5 * (b_xmax - x_vtt_origin - 1.2))),
        )
        vtt_plan = plan_trunk_to_vtt_taps(
            f"{mode}_vtt_comb",
            members,
            lane_order,
            lane_order,
            xcfg,
            lane_ys_map=lane_ys,
            tap_xs_map=vtt_tap_xs,
            vtt_y=dram_tap_y,
            vtt_side="south",
            x_trunk_left=round(x_vtt_origin - 0.8, 4),
            trunk_layer="B.Cu",
            tap_layer="F.Cu",
            enforce_3w=enforce_3w,
            add_stitching_vias=add_stitching_vias,
            gnd_net_id=gnd_nid,
        )
        all_segs.extend(vtt_plan.segments)
        all_vias.extend(vtt_plan.vias)
        all_stitch.extend(vtt_plan.stitching_vias)

        # Vertical B.Cu riser feeding from U1 north gap up into left end of highway
        ctrl_x = board.footprints[ctrl_ref].pos.x
        y_u1_top = min(
            (p.exit_pos.y for m in members for nid in m.net_ids for p in escape_result.portals_by_net.get(nid, []) if p.bga_ref == ctrl_ref),
            default=board.footprints[ctrl_ref].pos.y - 8.5,
        )
        riser_x = round(ctrl_x, 4) if len(dram_refs) >= 4 else round(x_first_left - 4.8, 4)
        all_segs.extend(
            _synthesize_vertical_feed_to_trunk(
                members,
                lane_order,
                lane_ys,
                feed_x_center=riser_x,
                y_feed_start=round(y_u1_top - 0.2, 4),
                x_join=x_first_left,
                xcfg=xcfg,
                layer="B.Cu",
                turn_left=(riser_x > x_first_left),
            )
        )

    elif mode == "t_topology":
        # Balanced orthogonal T-split junction(s): SK-9 = 0.0000 mm!
        if len(dram_refs) >= 4:
            x_ml = round(0.5 * (dram_centers[dram_refs[0]].x + dram_centers[dram_refs[1]].x), 4)
            x_mr = round(0.5 * (dram_centers[dram_refs[2]].x + dram_centers[dram_refs[3]].x), 4)
            x_m0 = round(0.5 * (x_ml + x_mr), 4)
            leaf_arm = round(0.5 * abs(dram_centers[dram_refs[1]].x - dram_centers[dram_refs[0]].x), 4)
            t_split_plans = plan_2level_binary_t_tree_junctions(
                members,
                lane_order,
                xcfg,
                x_m0=x_m0,
                x_ml=x_ml,
                x_mr=x_mr,
                y_m0=hw_y_top,
                y_leaf=hw_y_top,
                leaf_arm_length_mm=leaf_arm,
                stem_layer="F.Cu",
                branch_layer="B.Cu",
                enforce_3w=True,
                add_stitching_vias=add_stitching_vias,
                gnd_net_id=gnd_nid,
            )
        else:
            x_m0 = round(0.5 * (dram_centers[dram_refs[0]].x + dram_centers[dram_refs[-1]].x), 4)
            # Stop M0's horizontal arms cleanly at the inner edges of U2/U3 combs (zero overlap!)
            l_join = round(max(dram_tap_xs[dram_refs[0]].values()) + 0.8, 4)
            r_join = round(min(dram_tap_xs[dram_refs[-1]].values()) - 0.8, 4)
            arm = round(max(1.0, min(x_m0 - l_join, r_join - x_m0)), 4)
            m0 = plan_binary_t_split_junction(
                "M0",
                members,
                lane_order,
                xcfg,
                x_mid=x_m0,
                y_top=hw_y_top,
                arm_length_mm=arm,
                stem_from="south",
                stem_layer="F.Cu",
                branch_layer="B.Cu",
                enforce_3w=True,
                add_stitching_vias=add_stitching_vias,
                gnd_net_id=gnd_nid,
            )
            t_split_plans = {"M0": m0}

        for jplan in t_split_plans.values():
            all_segs.extend(jplan.segments)
            all_vias.extend(jplan.vias)
            all_stitch.extend(jplan.stitching_vias)
            sk9_max = max(sk9_max, jplan.max_branch_mismatch_mm)

        # Add DRAM comb taps along the balanced T-split branches (sharing exact junction lane_ys!)
        m0_ys = t_split_plans["M0"].lane_ys
        x_m0_left = t_split_plans["M0"].x_left
        x_m0_right = t_split_plans["M0"].x_right
        for r in dram_refs:
            xs_r = dram_tap_xs[r]
            is_left_dram = dram_centers[r].x < t_split_plans["M0"].x_mid
            if is_left_dram:
                tx_l = round(min(xs_r.values()) - 0.8, 4)
                tx_r = x_m0_left
            else:
                tx_l = x_m0_right
                tx_r = round(max(xs_r.values()) + 0.8, 4)
            plan = plan_trunk_to_dram_comb_taps(
                f"t_comb_{r}",
                members,
                lane_order,
                dram_portal_orders[r],
                xcfg,
                lane_ys_map=m0_ys,
                tap_xs_map=xs_r,
                dram_y=round(max(m0_ys.values()) + 2.0, 4),
                dram_side="south",
                x_trunk_left=tx_l,
                x_trunk_right=tx_r,
                trunk_layer="B.Cu",
                tap_layer="F.Cu",
                enforce_3w=enforce_3w,
                add_stitching_vias=add_stitching_vias,
                gnd_net_id=gnd_nid,
            )
            comb_plans.append(plan)
            all_segs.extend(plan.segments)
            all_vias.extend(plan.vias)
            all_stitch.extend(plan.stitching_vias)

    else:  # "star"
        # Centralized hub T-split placed between U1 and DRAM array feeding equal-arm spokes!
        x_hub = round(sum(dram_centers[r].x for r in dram_refs) / len(dram_refs), 4)
        l_join = round(max(dram_tap_xs[dram_refs[0]].values()) + 0.8, 4)
        r_join = round(min(dram_tap_xs[dram_refs[-1]].values()) - 0.8, 4)
        half_span = round(max(1.0, min(x_hub - l_join, r_join - x_hub)), 4)
        hub = plan_binary_t_split_junction(
            "STAR_HUB",
            members,
            lane_order,
            xcfg,
            x_mid=x_hub,
            y_top=hw_y_top,
            arm_length_mm=half_span,
            stem_from="south",
            stem_layer="F.Cu",
            branch_layer="B.Cu",
            enforce_3w=True,
            add_stitching_vias=add_stitching_vias,
            gnd_net_id=gnd_nid,
        )
        t_split_plans = {"STAR_HUB": hub}
        all_segs.extend(hub.segments)
        all_vias.extend(hub.vias)
        all_stitch.extend(hub.stitching_vias)
        sk9_max = hub.max_branch_mismatch_mm

        for r in dram_refs:
            xs_r = dram_tap_xs[r]
            is_left_dram = dram_centers[r].x < x_hub
            if is_left_dram:
                tx_l = round(min(xs_r.values()) - 0.8, 4)
                tx_r = hub.x_left
            else:
                tx_l = hub.x_right
                tx_r = round(max(xs_r.values()) + 0.8, 4)
            plan = plan_trunk_to_dram_comb_taps(
                f"star_comb_{r}",
                members,
                lane_order,
                dram_portal_orders[r],
                xcfg,
                lane_ys_map=hub.lane_ys,
                tap_xs_map=xs_r,
                dram_y=round(max(hub.lane_ys.values()) + 2.0, 4),
                dram_side="south",
                x_trunk_left=tx_l,
                x_trunk_right=tx_r,
                trunk_layer="B.Cu",
                tap_layer="F.Cu",
                enforce_3w=enforce_3w,
                add_stitching_vias=add_stitching_vias,
                gnd_net_id=gnd_nid,
            )
            comb_plans.append(plan)
            all_segs.extend(plan.segments)
            all_vias.extend(plan.vias)
            all_stitch.extend(plan.stitching_vias)

    # Keep only valid GND stitching vias strictly inside board Edge.Cuts clearance (>= 0.55 mm)
    edge_margin = 0.55
    all_stitch = [
        v for v in all_stitch
        if (b_xmin + edge_margin <= v.pos.x <= b_xmax - edge_margin)
        and (b_ymin + edge_margin <= v.pos.y <= b_ymax - edge_margin)
    ]
    # Note: tight 0.390 mm north-highway lanes only fit GND stitch vias along the comb
    # perimeter/bottom/flanks (y >= hw_y_bot + 0.50); report exact max_stitch_dist_mm honestly.

    bad_bends, total_bends = count_non_obtuse_bends(all_segs)
    crossings = len(compute_crossing_segments(all_segs))
    min_cu, min_cu_desc = compute_min_copper_clearance(all_segs, all_vias + all_stitch)
    min_hole = compute_min_hole_clearance(all_vias + all_stitch)
    ck_skew = _compute_ck_skew_mm(all_segs, ck_pair_ids) if ck_pair_ids is not None else 0.0
    max_stitch = (
        max(min(sv.pos.distance_to(gv.pos) for gv in all_stitch) for sv in all_vias)
        if (all_vias and all_stitch)
        else 0.0
    )

    return AccCkSynthesisResult(
        topology_mode=mode,
        segments=all_segs,
        vias=all_vias,
        stitching_vias=all_stitch,
        routed_net_ids=routed_net_ids,
        unrouted_net_ids=set(),
        dram_refs=tuple(dram_refs),
        trunk_lane_ys=dict(lane_ys),
        comb_plans=comb_plans,
        vtt_plan=vtt_plan,
        t_split_plans=t_split_plans,
        sk9_max_mm=round(sk9_max, 6),
        ck_diff_skew_mm=round(ck_skew, 6),
        right_angle_count=bad_bends,
        diagnostics={
            "ctrl_ref": ctrl_ref,
            "dram_count": len(dram_refs),
            "member_count": len(members),
            "net_count": len(routed_net_ids),
            "crossings": crossings,
            "total_bends": total_bends,
            "right_angle_bends": bad_bends,
            "signal_via_count": len(all_vias),
            "stitching_via_count": len(all_stitch),
            "max_stitch_dist_mm": round(max_stitch, 4),
            "min_copper_clearance_mm": round(min_cu, 4) if math.isfinite(min_cu) else None,
            "min_copper_clearance_desc": min_cu_desc,
            "min_hole_clearance_mm": round(min_hole, 4) if math.isfinite(min_hole) else None,
            "highway_y_span_mm": (hw_y_top, hw_y_bot),
            "sketch_corridor_count": len(sketch_plan.corridors),
        },
    )


__all__ = [
    "AccCkSynthesisResult",
    "synthesize_acc_ck_topology",
]
