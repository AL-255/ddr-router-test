"""Unit and geometric DRC tests for XP Stage 3 bus_untangler."""

from __future__ import annotations

import random
from collections import Counter
from typing import Dict, List, Sequence, Tuple

import pytest

from ddr_router.model.geometry import Point2D, TraceSegment, Via
from ddr_router.xp import (
    BundleMember,
    XPConfig,
    count_non_obtuse_bends,
)
from ddr_router.xp.bus_untangler import (
    chamfer_polyline_45,
    compute_crossing_segments,
    compute_min_copper_clearance,
    compute_min_hole_clearance,
    count_inversions,
    is_bipartite_permutation,
    plan_2level_binary_t_tree_junctions,
    plan_binary_t_split_junction,
    plan_trunk_to_dram_comb_taps,
    plan_trunk_to_vtt_taps,
    plan_via_matrix_inline,
    plan_via_matrix_l_turn,
    route_yan_wong_single_layer,
    untangle_bus,
    yan_wong_partition,
)


def _make_byte_lane_members(cfg: XPConfig) -> List[BundleMember]:
    """Build an 11-net DDR3L byte lane (8 DQ + 1 DM + 1 coupled DQS_P/N diff pair)."""
    members: List[BundleMember] = []
    for i in range(8):
        members.append(
            BundleMember(
                member_id=f"DQ{i}",
                is_diff=False,
                net_ids=(10 + i,),
                net_names=(f"DDR_DQ{i}",),
                width_mm=cfg.se_width_mm,
                outer_clearance_mm=cfg.intra_group_gap_mm,
                group_kind="BYTE0",
            )
        )
    members.append(
        BundleMember(
            member_id="DM0",
            is_diff=False,
            net_ids=(18,),
            net_names=("DDR_DM0",),
            width_mm=cfg.se_width_mm,
            outer_clearance_mm=cfg.intra_group_gap_mm,
            group_kind="BYTE0",
        )
    )
    members.append(
        BundleMember(
            member_id="DQS0",
            is_diff=True,
            net_ids=(19, 20),
            net_names=("DDR_DQS0_P", "DDR_DQS0_N"),
            width_mm=cfg.diff_width_mm,
            diff_gap_mm=cfg.diff_gap_mm,
            outer_clearance_mm=cfg.inter_group_gap_mm,
            group_kind="BYTE0",
        )
    )
    return members


def _make_acc_ck_members(cfg: XPConfig) -> List[BundleMember]:
    """Build a 26-net ACC + CK bus (24 SE ACC + 1 coupled CK_P/N diff pair)."""
    members: List[BundleMember] = []
    for i in range(24):
        members.append(
            BundleMember(
                member_id=f"ACC{i}",
                is_diff=False,
                net_ids=(100 + i,),
                net_names=(f"DDR_ACC{i}",),
                width_mm=cfg.se_width_mm,
                outer_clearance_mm=cfg.intra_group_gap_mm,
                group_kind="ACC",
            )
        )
    members.append(
        BundleMember(
            member_id="CK",
            is_diff=True,
            net_ids=(200, 201),
            net_names=("DDR_CK_P", "DDR_CK_N"),
            width_mm=cfg.diff_width_mm,
            diff_gap_mm=cfg.diff_gap_mm,
            outer_clearance_mm=cfg.clock_gap_mm,
            group_kind="CK",
        )
    )
    return members


def _net_lengths(segments: Sequence[TraceSegment]) -> Dict[int, float]:
    totals: Dict[int, float] = {}
    for s in segments:
        totals[s.net_id] = totals.get(s.net_id, 0.0) + s.length_mm
    return totals


def _assert_stitching_coverage(
    signal_vias: Sequence[Via],
    stitching_vias: Sequence[Via],
    max_dist_mm: float = 1.50,
) -> None:
    assert len(stitching_vias) > 0 or len(signal_vias) == 0
    for sv in signal_vias:
        d_min = min(sv.pos.distance_to(gv.pos) for gv in stitching_vias)
        assert d_min <= max_dist_mm + 1e-3, (
            f"Signal via net {sv.net_id} at {sv.pos} lacks GND stitching via within {max_dist_mm} mm (min={d_min:.3f})"
        )


def _assert_plan_clean(
    segments: Sequence[TraceSegment],
    sig_vias: Sequence[Via],
    stitch_vias: Sequence[Via],
    cfg: XPConfig,
    *,
    expected_vias_per_net: int,
    max_vias_per_net: int,
    check_stitching: bool = True,
) -> None:
    crossings = compute_crossing_segments(segments)
    assert crossings == [], f"Found {len(crossings)} crossing segments: {crossings[:3]}"

    bad_bends, _ = count_non_obtuse_bends(segments, min_angle_deg=134.0)
    assert bad_bends == 0, f"Found {bad_bends} non-obtuse (< 134 deg) bends!"

    all_vias = list(sig_vias) + list(stitch_vias)
    min_clr, clr_desc = compute_min_copper_clearance(segments, all_vias)
    assert min_clr >= cfg.min_clearance_mm - 1e-4, (
        f"Copper clearance {min_clr:.4f} mm < {cfg.min_clearance_mm:.4f} mm at {clr_desc}"
    )

    min_hole = compute_min_hole_clearance(all_vias)
    assert min_hole >= cfg.min_via_hole_clearance_mm - 1e-4, (
        f"Hole clearance {min_hole:.4f} mm < {cfg.min_via_hole_clearance_mm:.4f} mm"
    )

    counts = Counter(v.net_id for v in sig_vias)
    for nid, cnt in counts.items():
        assert cnt <= max_vias_per_net, f"Net {nid} used {cnt} vias > cap {max_vias_per_net}"
        if expected_vias_per_net >= 0:
            assert cnt == expected_vias_per_net, (
                f"Net {nid} used {cnt} vias != expected parity {expected_vias_per_net}"
            )

    if check_stitching and sig_vias:
        _assert_stitching_coverage(sig_vias, stitch_vias, cfg.stitching_max_dist_mm)


def test_inversions_and_bipartite_helpers() -> None:
    assert count_inversions(["a", "b", "c"], ["a", "b", "c"]) == 0
    assert count_inversions(["a", "b", "c"], ["c", "b", "a"]) == 3
    ok_id, col_id = is_bipartite_permutation(["a", "b", "c"], ["a", "b", "c"])
    assert ok_id and len(col_id) == 3
    ok_2, col_2 = is_bipartite_permutation(["a", "b", "c"], ["b", "c", "a"])
    assert ok_2 and col_2["a"] != col_2["b"] and col_2["a"] != col_2["c"]
    ok_3, _ = is_bipartite_permutation(["a", "b", "c"], ["c", "b", "a"])
    assert not ok_3


def test_chamfer_polyline_45_eliminates_90deg_corners() -> None:
    pts = [Point2D(0.0, 0.0), Point2D(0.0, 2.0), Point2D(3.0, 2.0), Point2D(3.0, 0.0)]
    ch = chamfer_polyline_45(pts, chamfer_mm=0.25)
    segs = [TraceSegment(1, "F.Cu", ch[i], ch[i + 1], 0.14) for i in range(len(ch) - 1)]
    bad, total = count_non_obtuse_bends(segs, min_angle_deg=134.5)
    assert bad == 0 and total == 4


@pytest.mark.parametrize("turn", ["E_TO_N", "E_TO_S", "W_TO_N", "W_TO_S"])
def test_l_turn_via_matrix_byte_lane_all_turns(turn: str) -> None:
    cfg = XPConfig()
    members = _make_byte_lane_members(cfg)
    src = [m.member_id for m in members]
    dst = ["DQ5", "DQS0", "DQ2", "DQ0", "DM0", "DQ7", "DQ4", "DQ1", "DQ6", "DQ3"]

    plan = plan_via_matrix_l_turn(
        f"byte0_{turn}",
        members,
        src,
        dst,
        cfg,
        origin=Point2D(10.0, 20.0),
        src_layer="F.Cu",
        dst_layer="B.Cu",
        turn=turn,  # type: ignore[arg-type]
    )
    assert plan.crossings_before > 0
    assert plan.crossings_after == 0
    assert plan.max_vias_per_net == 1
    assert len(plan.vias) == 11  # 8 DQ + 1 DM + 2 DQS = 11 vias total!
    _assert_plan_clean(
        plan.segments,
        plan.vias,
        plan.stitching_vias,
        cfg,
        expected_vias_per_net=1,
        max_vias_per_net=2,
    )
    # Exact 0.000 mm intra-pair skew on DQS0_P/N!
    lens = _net_lengths(plan.segments)
    assert abs(lens[19] - lens[20]) < 1e-3, f"DQS0 skew = {abs(lens[19] - lens[20]):.4f} mm"


def test_inline_via_matrix_byte_lane_random_permutations() -> None:
    cfg = XPConfig()
    members = _make_byte_lane_members(cfg)
    src = [m.member_id for m in members]
    rng = random.Random(42)

    cases: List[List[str]] = [list(reversed(src))]
    for _ in range(5):
        perm = list(src)
        rng.shuffle(perm)
        cases.append(perm)

    for idx, dst in enumerate(cases):
        plan = plan_via_matrix_inline(
            f"byte0_inline_{idx}",
            members,
            src,
            dst,
            cfg,
            origin=Point2D(5.0, 10.0),
            src_layer="F.Cu",
            underpass_layer="B.Cu",
        )
        assert plan.crossings_after == 0
        assert plan.max_vias_per_net == 2
        assert len(plan.vias) == 22  # 11 nets * exact 2 vias/net!
        _assert_plan_clean(
            plan.segments,
            plan.vias,
            plan.stitching_vias,
            cfg,
            expected_vias_per_net=2,
            max_vias_per_net=2,
        )
        # Exact 0.000 mm intra-pair skew on DQS0_P/N!
        lens = _net_lengths(plan.segments)
        assert abs(lens[19] - lens[20]) < 1e-3, f"DQS0 inline skew = {abs(lens[19] - lens[20]):.4f} mm"


def test_inline_via_matrix_26net_acc_ck_bus_reversal_and_random() -> None:
    cfg = XPConfig()
    members = _make_acc_ck_members(cfg)
    src = [m.member_id for m in members]
    rng = random.Random(2026)

    cases: List[List[str]] = [list(reversed(src))]
    for _ in range(3):
        perm = list(src)
        rng.shuffle(perm)
        cases.append(perm)

    for idx, dst in enumerate(cases):
        plan = plan_via_matrix_inline(
            f"acc_ck_inline_{idx}",
            members,
            src,
            dst,
            cfg,
            origin=Point2D(2.0, 2.0),
            src_layer="F.Cu",
            underpass_layer="B.Cu",
        )
        assert plan.crossings_after == 0
        assert plan.max_vias_per_net == 2
        assert len(plan.vias) == 52  # 26 nets * exact 2 vias/net!
        _assert_plan_clean(
            plan.segments,
            plan.vias,
            plan.stitching_vias,
            cfg,
            expected_vias_per_net=2,
            max_vias_per_net=2,
        )
        # Exact 0.000 mm intra-pair skew on CK_P/N!
        lens = _net_lengths(plan.segments)
        assert abs(lens[200] - lens[201]) < 1e-3, f"CK inline skew = {abs(lens[200] - lens[201]):.4f} mm"


def test_l_turn_via_matrix_26net_acc_ck_bus() -> None:
    cfg = XPConfig()
    members = _make_acc_ck_members(cfg)
    src = [m.member_id for m in members]
    dst = list(reversed(src))

    plan = plan_via_matrix_l_turn(
        "acc_ck_lturn_rev",
        members,
        src,
        dst,
        cfg,
        origin=Point2D(10.0, 10.0),
        turn="E_TO_N",
    )
    assert plan.crossings_after == 0
    assert plan.max_vias_per_net == 1
    assert len(plan.vias) == 26  # 24 ACC + 2 CK = 26 vias!
    _assert_plan_clean(
        plan.segments,
        plan.vias,
        plan.stitching_vias,
        cfg,
        expected_vias_per_net=1,
        max_vias_per_net=2,
    )
    lens = _net_lengths(plan.segments)
    assert abs(lens[200] - lens[201]) < 1e-3


def test_inline_matrix_7628_stackup_adapts_cleanly() -> None:
    cfg = XPConfig(
        stackup_preset="JLC04161H-7628",
        se_width_mm=0.340,
        diff_width_mm=0.200,
        diff_gap_mm=0.180,
        intra_group_gap_mm=0.680,
        inter_group_gap_mm=1.020,
        clock_gap_mm=1.360,
    )
    members = _make_byte_lane_members(cfg)
    src = [m.member_id for m in members]
    dst = ["DQ3", "DQ1", "DQS0", "DQ7", "DQ5", "DM0", "DQ0", "DQ6", "DQ2", "DQ4"]
    plan = plan_via_matrix_inline("byte0_7628", members, src, dst, cfg)
    assert plan.crossings_after == 0
    _assert_plan_clean(
        plan.segments,
        plan.vias,
        plan.stitching_vias,
        cfg,
        expected_vias_per_net=2,
        max_vias_per_net=2,
    )


def test_yan_wong_single_detour_solves_cyclic_and_twists_zero_vias() -> None:
    cfg = XPConfig()
    members = _make_byte_lane_members(cfg)
    src = [m.member_id for m in members]

    # Case 1: cyclic rotation with DQS pair shifted (100% 1-layer planar, 0 vias!)
    dst_cyc = src[3:] + src[:3]
    part_cyc, segs_cyc, portals_cyc = route_yan_wong_single_layer(
        "yw_cyc", members, src, dst_cyc, cfg, origin=Point2D(5.0, 5.0)
    )
    assert part_cyc.fully_untangled_1layer
    assert len(portals_cyc) == len(src)
    _assert_plan_clean(
        segs_cyc, [], [], cfg, expected_vias_per_net=0, max_vias_per_net=0, check_stitching=False
    )

    # Case 2: local twist with DQS pair moved to front (0 vias, 0 crossings!)
    dst_twist = ["DQS0", "DQ0", "DQ1", "DQ2", "DQ3", "DQ4", "DQ5", "DQ6", "DQ7", "DM0"]
    part_tw, segs_tw, portals_tw = route_yan_wong_single_layer(
        "yw_twist", members, src, dst_twist, cfg, origin=Point2D(5.0, 5.0)
    )
    assert part_tw.fully_untangled_1layer
    assert len(portals_tw) == len(src)
    _assert_plan_clean(
        segs_tw, [], [], cfg, expected_vias_per_net=0, max_vias_per_net=0, check_stitching=False
    )

    # Case 3: two non-interleaved block twists (100% 1-layer planar, 0 vias, 0 crossings!)
    s6 = ["a", "b", "c", "d", "e", "f"]
    m6 = [
        BundleMember(mid, False, (300 + i,), (mid,), cfg.se_width_mm, outer_clearance_mm=cfg.intra_group_gap_mm)
        for i, mid in enumerate(s6)
    ]
    d6 = ["c", "a", "b", "e", "f", "d"]
    p6, segs6, portals6 = route_yan_wong_single_layer("yw_two", m6, s6, d6, cfg, origin=Point2D(2.0, 2.0))
    assert p6.fully_untangled_1layer and len(portals6) == 6
    _assert_plan_clean(segs6, [], [], cfg, expected_vias_per_net=0, max_vias_per_net=0, check_stitching=False)

    # Case 4: simultaneous left-detour + right-detour AND right-only detour geometric checks
    d_lr = ["b", "c", "a", "f", "d", "e"]
    p_lr, segs_lr, portals_lr = route_yan_wong_single_layer("yw_lr", m6, s6, d_lr, cfg, origin=Point2D(2.0, 2.0))
    assert p_lr.fully_untangled_1layer and len(portals_lr) == 6
    _assert_plan_clean(segs_lr, [], [], cfg, expected_vias_per_net=0, max_vias_per_net=0, check_stitching=False)

    p_r, segs_r, portals_r = route_yan_wong_single_layer(
        "yw_r", m6, s6, d_lr, cfg, origin=Point2D(2.0, 2.0), allow_left_detour=False, allow_right_detour=True
    )
    assert p_r.fully_untangled_1layer and len(p_r.detour_right) >= 1 and len(portals_r) == 6
    _assert_plan_clean(segs_r, [], [], cfg, expected_vias_per_net=0, max_vias_per_net=0, check_stitching=False)


def test_metrics_summary_and_diff_pair_via_symmetry() -> None:
    cfg = XPConfig()
    byte_m = _make_byte_lane_members(cfg)
    src_b = [m.member_id for m in byte_m]
    dst_b = ["DQ5", "DQS0", "DQ2", "DQ0", "DM0", "DQ7", "DQ4", "DQ1", "DQ6", "DQ3"]

    plan_b = plan_via_matrix_inline("byte0_sym", byte_m, src_b, dst_b, cfg, origin=Point2D(0.0, 0.0))
    dqs_entry = next(e for e in plan_b.entries if e.member_id == "DQS0")
    assert dqs_entry.is_diff and len(dqs_entry.via_positions) == 4
    # Symmetric paired vias on both entry and exit (identical diagonal pitch!)
    d_in = dqs_entry.via_positions[0].distance_to(dqs_entry.via_positions[1])
    d_out = dqs_entry.via_positions[2].distance_to(dqs_entry.via_positions[3])
    assert abs(d_in - d_out) < 1e-4
    assert d_in >= cfg.via_pad_mm + 0.160 - 1e-3

    # Verify minimal set-cover GND stitching (strictly fewer stitching vias than signal vias!)
    assert 0 < len(plan_b.stitching_vias) < len(plan_b.vias)

    # Verify exact minimum copper clearance & hole clearance margins
    min_clr, _ = compute_min_copper_clearance(plan_b.segments, list(plan_b.vias) + list(plan_b.stitching_vias))
    min_hole = compute_min_hole_clearance(list(plan_b.vias) + list(plan_b.stitching_vias))
    assert min_clr >= cfg.min_clearance_mm
    assert min_hole >= cfg.min_via_hole_clearance_mm


def test_untangle_bus_orchestrator_strategies() -> None:
    cfg = XPConfig()
    members = _make_byte_lane_members(cfg)
    src = [m.member_id for m in members]

    # Identity -> 0 vias planar_direct
    res_id = untangle_bus("id", "BYTE0", members, src, src, cfg)
    assert res_id.strategy == "planar_direct"
    assert res_id.crossings_remaining == 0
    assert len(res_id.vias) == 0

    # Shuffled with matched parity -> structured 2-layer via matrix (exact 2 vias/net)
    dst = ["DQ7", "DQ2", "DQS0", "DQ0", "DQ5", "DM0", "DQ3", "DQ1", "DQ6", "DQ4"]
    res_mat = untangle_bus("mat", "BYTE0", members, src, dst, cfg, mode="inline", match_via_parity=True)
    assert res_mat.strategy == "via_matrix_2layer"
    assert res_mat.crossings_remaining == 0
    assert res_mat.via_matrix is not None
    assert len(res_mat.vias) == 22
    assert res_mat.diagnostics["right_angle_bends"] == 0

    # L-turn -> exact 1 via/net
    res_l = untangle_bus("lt", "BYTE0", members, src, dst, cfg, mode="l_turn", turn="E_TO_N")
    assert res_l.strategy == "via_matrix_2layer"
    assert res_l.crossings_remaining == 0
    assert len(res_l.vias) == 11
    assert res_l.exit_layer == "B.Cu"

    # Cyclic shift with yan_wong_detour -> 0 vias, 0 crossings
    dst_cyc = src[4:] + src[:4]
    res_yw = untangle_bus("yw", "BYTE0", members, src, dst_cyc, cfg, strategy="yan_wong_detour")
    assert res_yw.strategy == "yan_wong_detour"
    assert res_yw.crossings_remaining == 0
    assert len(res_yw.vias) == 0
    assert res_yw.diagnostics["right_angle_bends"] == 0

    # Reversal with hybrid -> automatically elevates to 2-layer via matrix (0 crossings, 2 vias/net)
    res_hyb = untangle_bus("hyb", "BYTE0", members, src, list(reversed(src)), cfg, strategy="hybrid")
    assert res_hyb.strategy == "via_matrix_2layer"
    assert res_hyb.crossings_remaining == 0
    assert len(res_hyb.vias) == 22
    assert res_hyb.diagnostics["right_angle_bends"] == 0


def test_live_stage1_stage2_stage3_seam_all_5_topologies() -> None:
    """Verify live OrderedEscape -> SketchPlan -> untangle_bus seam on the real 72x64mm board."""
    from pathlib import Path

    from ddr_router.config.presets import build_preset_config
    from ddr_router.io.kicad_reader import read_kicad_pcb
    from ddr_router.xp.ordered_escape import run_ordered_escape
    from ddr_router.xp.sketch_planner import plan_sketch_corridors

    board_path = Path(__file__).resolve().parent.parent / "examples" / "zynq7020_ddr3_unrouted.kicad_pcb"
    if not board_path.exists():
        pytest.skip(f"Missing unrouted board: {board_path}")

    board = read_kicad_pcb(board_path)
    rcfg = build_preset_config("JLC04161H-3313", "50_100")
    xcfg = XPConfig.from_router_config(rcfg)
    esc = run_ordered_escape(board, config=rcfg, xp_config=xcfg)
    assert len(esc.portals) == 169 and esc.unrouted_pins == []
    gnd_nid = min(board.ddr_groups.gnd_net_ids) if board.ddr_groups.gnd_net_ids else 1
    dram_for_lane = {lid: bl.dram_ref for lid, bl in board.ddr_groups.byte_lanes.items()}

    def _portal_order(members: Sequence[BundleMember], bga_ref: str) -> Tuple[List[str], List[BundleMember]]:
        by_mid: Dict[str, List[float]] = {}
        for m in members:
            xs = [
                p.exit_pos.x
                for nid in m.net_ids
                for p in esc.portals_by_net.get(nid, [])
                if p.bga_ref == bga_ref
            ]
            if len(xs) == len(m.net_ids):
                by_mid[m.member_id] = xs
        ordered = sorted(by_mid.keys(), key=lambda mid: sum(by_mid[mid]) / len(by_mid[mid]))
        return ordered, [m for m in members if m.member_id in by_mid]

    topologies = ("fly_by", "t_topology", "daisy_chain", "star", "multidrop")
    for topo in topologies:
        plan = plan_sketch_corridors(board, rcfg, xcfg, esc, topology_mode=topo)  # type: ignore[arg-type]
        checked_acc = False
        for c in plan.corridors:
            if c.group_kind.startswith("BYTE") and topo == "fly_by":
                dr = dram_for_lane[int(c.group_kind[-1])]
                so, sm = _portal_order(c.members, "U1")
                do, dm = _portal_order(c.members, dr)
                common_ids = set(so) & set(do)
                common = [m for m in sm if m.member_id in common_ids]
                so = [x for x in so if x in common_ids]
                do = [x for x in do if x in common_ids]
                for mode in ("l_turn", "inline"):
                    res = untangle_bus(
                        f"{topo}_{c.group_kind}_{mode}",
                        c.group_kind,
                        common,
                        so,
                        do,
                        xcfg,
                        origin=Point2D(10.0, 10.0),
                        mode=mode,  # type: ignore[arg-type]
                        turn="E_TO_N",
                        enforce_3w=True,
                        add_stitching_vias=True,
                        gnd_net_id=gnd_nid,
                    )
                    segs = res.via_matrix.segments if res.via_matrix else res.detour_segments
                    expected_v = 1 if mode == "l_turn" else 2
                    _assert_plan_clean(
                        segs, res.vias, res.stitching_vias, xcfg,
                        expected_vias_per_net=expected_v, max_vias_per_net=2,
                    )
                    lens = _net_lengths(segs)
                    for m in common:
                        if m.is_diff:
                            assert abs(lens[m.net_ids[0]] - lens[m.net_ids[1]]) < 1e-3
            elif not checked_acc and c.group_kind in ("ACC", "CK") and len(c.members) >= 20:
                checked_acc = True
                so, sm = _portal_order(c.members, "U1")
                do, _ = _portal_order(c.members, "U2")
                common_ids = set(so) & set(do)
                common = [m for m in sm if m.member_id in common_ids]
                so = [x for x in so if x in common_ids]
                do = [x for x in do if x in common_ids]
                mode = "l_turn" if topo in ("fly_by", "daisy_chain", "star") else "inline"
                res = untangle_bus(
                    f"{topo}_ACC_CK_{mode}",
                    "ACC",
                    common,
                    so,
                    do,
                    xcfg,
                    origin=Point2D(10.0, 10.0),
                    mode=mode,  # type: ignore[arg-type]
                    turn="E_TO_N",
                    enforce_3w=True,
                    add_stitching_vias=True,
                    gnd_net_id=gnd_nid,
                )
                segs = res.via_matrix.segments if res.via_matrix else res.detour_segments
                expected_v = 1 if mode == "l_turn" else 2
                _assert_plan_clean(
                    segs, res.vias, res.stitching_vias, xcfg,
                    expected_vias_per_net=expected_v, max_vias_per_net=2,
                )
                lens = _net_lengths(segs)
                for m in common:
                    if m.is_diff:
                        assert abs(lens[m.net_ids[0]] - lens[m.net_ids[1]]) < 1e-3
        assert checked_acc, f"Did not exercise ACC/CK corridor for topology={topo}"


def _make_27lane_acc_ck_rst_members(cfg: XPConfig) -> List[BundleMember]:
    """Build a 27-net DDR3L ACC/CK/RST bus (24 ACC + 1 DRST_B + 1 coupled CK_P/N pair)."""
    members: List[BundleMember] = []
    for i in range(24):
        members.append(
            BundleMember(
                member_id=f"ACC{i}",
                is_diff=False,
                net_ids=(500 + i,),
                net_names=(f"DDR_ACC{i}",),
                width_mm=cfg.se_width_mm,
                outer_clearance_mm=cfg.intra_group_gap_mm,
                group_kind="ACC",
            )
        )
    members.append(
        BundleMember(
            member_id="DRST_B",
            is_diff=False,
            net_ids=(524,),
            net_names=("DDR_DRST_B",),
            width_mm=cfg.se_width_mm,
            outer_clearance_mm=cfg.intra_group_gap_mm,
            group_kind="RST",
        )
    )
    members.append(
        BundleMember(
            member_id="CK",
            is_diff=True,
            net_ids=(600, 601),
            net_names=("DDR_CK_P", "DDR_CK_N"),
            width_mm=cfg.diff_width_mm,
            diff_gap_mm=cfg.diff_gap_mm,
            outer_clearance_mm=cfg.clock_gap_mm,
            group_kind="CK",
        )
    )
    return members


@pytest.mark.parametrize("dram_count", [2, 4])
def test_comb_taps_dram_and_vtt_multi_dram(dram_count: int) -> None:
    """Verify 27-lane orthogonal comb taps & VTT terminations for 2x and 4x inline DRAMs."""
    cfg = XPConfig()
    members = _make_27lane_acc_ck_rst_members(cfg)
    lane_order = [m.member_id for m in members]
    rng = random.Random(700 + dram_count)
    portal_order = list(lane_order)
    rng.shuffle(portal_order)

    # First DRAM builds shared horizontal lane_ys; subsequent inline DRAMs reuse them!
    shared_ys: Dict[str, float] | None = None
    all_segs: List[TraceSegment] = []
    all_sig_vias: List[Via] = []
    all_gnd_vias: List[Via] = []
    pitch_x = 22.4

    for idx in range(dram_count):
        x0 = 10.0 + idx * pitch_x
        tx_l = 5.0 if idx == 0 else x0 - 3.0
        tx_r = x0 + 21.0
        plan = plan_trunk_to_dram_comb_taps(
            f"comb_U{idx + 2}",
            members,
            lane_order,
            portal_order,
            cfg,
            origin=Point2D(x0, 5.0),
            lane_ys_map=shared_ys,
            dram_side="south",
            x_trunk_left=tx_l,
            x_trunk_right=tx_r,
            enforce_3w=True,
            add_stitching_vias=True,
            gnd_net_id=1,
        )
        shared_ys = plan.lane_ys
        assert plan.crossings == 0
        assert plan.max_vias_per_net == 1
        assert plan.max_diff_skew_mm < 1e-3, f"CK tap skew = {plan.max_diff_skew_mm:.5f} mm"
        assert len(plan.vias) == 27  # 24 ACC + 1 DRST_B + 2 CK = 27 tap vias/DRAM
        _assert_plan_clean(
            plan.segments,
            plan.vias,
            plan.stitching_vias,
            cfg,
            expected_vias_per_net=1,
            max_vias_per_net=1,
        )
        all_segs.extend(plan.segments)
        all_sig_vias.extend(plan.vias)
        all_gnd_vias.extend(plan.stitching_vias)

    # Terminate right end with stub-free R_VTT comb taps
    assert shared_ys is not None
    vtt_plan = plan_trunk_to_vtt_taps(
        "vtt_end",
        members,
        lane_order,
        list(reversed(lane_order)),
        cfg,
        origin=Point2D(10.0 + dram_count * pitch_x, 5.0),
        lane_ys_map=shared_ys,
        vtt_side="south",
        x_trunk_left=10.0 + dram_count * pitch_x - 3.0,
        enforce_3w=True,
        add_stitching_vias=True,
        gnd_net_id=1,
    )
    assert vtt_plan.crossings == 0
    assert vtt_plan.max_diff_skew_mm < 1e-3
    assert len(vtt_plan.vias) == 27
    # Confirm stub-free termination: NO SE trunk segment extends past its via!
    vtt_via_x = {e.net_ids[0]: e.via_positions[0].x for e in vtt_plan.entries if not e.is_diff}
    for s in vtt_plan.segments:
        if s.layer == "B.Cu" and s.net_id in vtt_via_x:
            assert max(s.start.x, s.end.x) <= vtt_via_x[s.net_id] + 1e-4
    _assert_plan_clean(
        vtt_plan.segments,
        vtt_plan.vias,
        vtt_plan.stitching_vias,
        cfg,
        expected_vias_per_net=1,
        max_vias_per_net=1,
    )


def test_binary_t_split_junction_2dram_and_4dram() -> None:
    """Verify balanced 0.000 mm SK-9 T-split junctions for 2-DRAM and 4-DRAM H/T-trees."""
    cfg = XPConfig()
    members = _make_27lane_acc_ck_rst_members(cfg)
    stem_order = [m.member_id for m in members]

    # Single M0 (2-DRAM)
    m0 = plan_binary_t_split_junction(
        "M0_2dram",
        members,
        stem_order,
        cfg,
        x_mid=36.0,
        y_top=6.0,
        arm_length_mm=13.0,
        stem_from="south",
        enforce_3w=True,
        add_stitching_vias=True,
        gnd_net_id=1,
    )
    assert m0.crossings == 0
    assert m0.max_branch_mismatch_mm == 0.0
    assert len(m0.vias) == 27
    _assert_plan_clean(
        m0.segments,
        m0.vias,
        m0.stitching_vias,
        cfg,
        expected_vias_per_net=1,
        max_vias_per_net=1,
    )

    # 2-level binary H/T-tree (4-DRAM: M0, M_L, M_R)
    tree = plan_2level_binary_t_tree_junctions(
        members,
        stem_order,
        cfg,
        x_m0=54.0,
        x_ml=31.6,
        x_mr=76.4,
        y_m0=4.0,
        y_leaf=22.0,
        leaf_arm_length_mm=11.2,
        enforce_3w=True,
        add_stitching_vias=True,
        gnd_net_id=1,
    )
    assert set(tree.keys()) == {"M0", "M_L", "M_R"}
    for jid, jplan in tree.items():
        assert jplan.crossings == 0, f"{jid} had {jplan.crossings} crossings"
        assert jplan.max_branch_mismatch_mm == 0.0, f"{jid} SK-9 mismatch {jplan.max_branch_mismatch_mm}"
        assert len(jplan.vias) == 27
        _assert_plan_clean(
            jplan.segments,
            jplan.vias,
            jplan.stitching_vias,
            cfg,
            expected_vias_per_net=1,
            max_vias_per_net=1,
        )


def test_comb_vtt_tsplit_kicad10_drc_zero_errors(tmp_path) -> None:
    """Verify comb taps, VTT taps, and binary T-split pass real KiCad 10 DRC with 0 errors."""
    import json
    import shutil
    import subprocess
    from pathlib import Path

    from ddr_router.io.kicad_writer import write_kicad_pcb
    from ddr_router.io.sexp_codec import dumps_sexp, loads_sexp
    from ddr_router.model.solution import RoutingSolution

    kicad_cli = Path(r"C:\Program Files\KiCad\10.0\bin\kicad-cli.exe")
    repo_root = Path(__file__).resolve().parent.parent
    board_path = repo_root / "examples" / "zynq7020_ddr3_unrouted.kicad_pcb"
    pro_path = repo_root / "examples" / "zynq7020_ddr3_unrouted.kicad_pro"
    if not kicad_cli.exists() or not board_path.exists() or not pro_path.exists():
        pytest.skip("KiCad 10 CLI or unrouted template board missing")

    tree = loads_sexp(board_path.read_text(encoding="utf-8"))
    clean_tree = []
    for node in tree:
        if isinstance(node, list) and node:
            head = str(node[0])
            if head in ("footprint", "segment", "arc", "via"):
                continue
            if head == "gr_rect":
                node = [node[0], [node[1][0], 0.0, 0.0], [node[2][0], 140.0, 100.0]] + node[3:]
        clean_tree.append(node)
    clean_in = tmp_path / "clean_jlc3313.kicad_pcb"
    clean_in.write_text(dumps_sexp(clean_tree), encoding="utf-8")

    # Map to real net_ids existing on zynq7020_ddr3_unrouted.kicad_pcb (24 ACC + 1 DRST + CK_P/N)
    from ddr_router.io.kicad_reader import read_kicad_pcb
    board = read_kicad_pcb(board_path)
    cfg = XPConfig()
    gnd_nid = min(board.ddr_groups.gnd_net_ids)
    ck = board.ddr_groups.clock_pairs[0]
    members: List[BundleMember] = [
        BundleMember(f"ACC{i}", False, (nid,), (board.ddr_groups.get(nid).name,), cfg.se_width_mm, outer_clearance_mm=cfg.intra_group_gap_mm, group_kind="ACC")
        for i, nid in enumerate(board.ddr_groups.acc_net_ids[:24])
    ]
    rst_nid = board.ddr_groups.reset_net_ids[0]
    members.append(BundleMember("DRST_B", False, (rst_nid,), (board.ddr_groups.get(rst_nid).name,), cfg.se_width_mm, outer_clearance_mm=cfg.intra_group_gap_mm, group_kind="RST"))
    members.append(BundleMember("CK", True, (ck.pos_net_id, ck.neg_net_id), (ck.pos_name, ck.neg_name), cfg.diff_width_mm, cfg.diff_gap_mm, cfg.clock_gap_mm, "CK"))
    order = [m.member_id for m in members]
    rev = list(reversed(order))
    rnids = {nid for m in members for nid in m.net_ids}

    comb = plan_trunk_to_dram_comb_taps("drc_comb", members, order, rev, cfg, origin=Point2D(15.0, 15.0), dram_side="south", gnd_net_id=gnd_nid)
    vtt = plan_trunk_to_vtt_taps("drc_vtt", members, order, rev, cfg, origin=Point2D(60.0, 15.0), vtt_side="south", gnd_net_id=gnd_nid)
    tsplit = plan_binary_t_split_junction("drc_tsplit", members, order, cfg, x_mid=70.0, y_top=50.0, arm_length_mm=16.0, stem_from="south", gnd_net_id=gnd_nid)

    for name, segs, svs, gvs in (
        ("comb", comb.segments, comb.vias, comb.stitching_vias),
        ("vtt", vtt.segments, vtt.vias, vtt.stitching_vias),
        ("tsplit", tsplit.segments, tsplit.vias, tsplit.stitching_vias),
    ):
        out_pcb = tmp_path / f"drc_{name}.kicad_pcb"
        shutil.copy2(pro_path, out_pcb.with_suffix(".kicad_pro"))
        write_kicad_pcb(clean_in, out_pcb, RoutingSolution(routed_net_ids=rnids, segments=segs, vias=svs + gvs, replace_existing_ddr_copper=True))
        out_json = out_pcb.with_suffix(".drc.json")
        subprocess.run(
            [str(kicad_cli), "pcb", "drc", "--format", "json", "--severity-all", "--refill-zones", "--output", str(out_json), str(out_pcb)],
            check=True, capture_output=True, text=True,
        )
        data = json.loads(out_json.read_text(encoding="utf-8"))
        errs = [v for v in data.get("violations", []) if v.get("severity") == "error"]
        assert errs == [], f"{name} KiCad 10 DRC errors: {errs[:5]}"
