"""Tests for SURF RBS tautening, concentric 45-deg hug-contour ribbons, and fan-in/out."""

from __future__ import annotations

import math

import pytest
from shapely.geometry import LineString, Point, box

from ddr_router.model.geometry import Point2D
from ddr_router.xp import (
    BundleMember,
    RibbonSolution,
    SketchCorridor,
    XPConfig,
    count_non_obtuse_bends,
)
from ddr_router.xp.hug_contour_router import (
    DEFAULT_CLR_3W_MM,
    DEFAULT_CLR_4W_MM,
    DEFAULT_CLR_5W_MM,
    DEFAULT_GAP_DIFF_MM,
    DEFAULT_MIN_DRC_CLR_MM,
    DEFAULT_W_DIFF_MM,
    DEFAULT_W_NECK_MM,
    DEFAULT_W_SE_MM,
    FanPinAnchor,
    HugRibbonRules,
    PinchRegion,
    RibbonMember,
    compute_member_offsets,
    count_bad_bends,
    expand_bundle_ribbon,
    expand_concentric_ribbon,
    generate_pad_to_ribbon_fan,
    has_self_intersection,
    is_octilinear,
    min_interior_angle_deg,
    miter_obtuse_bends,
    octilinearize_pair,
    offset_polyline_miter,
    polyline_length,
    route_corridor_ribbon,
    rubber_band_tauten,
)


def _byte_lane_members() -> list[RibbonMember]:
    """11-net byte lane: DQ0..DQ7 + DM0 + coupled DQS0_P/N at one edge."""
    members = [
        RibbonMember(net_id=100 + i, net_name=f"DDR_DQ{i}", group="BYTE0")
        for i in range(8)
    ]
    members.append(RibbonMember(net_id=108, net_name="DDR_DM0", group="BYTE0"))
    members.append(
        RibbonMember(
            net_id=109,
            net_name="DDR_DQS0_P",
            group="BYTE0",
            is_dqs=True,
            pair_id="DQS0",
            is_pos=True,
        )
    )
    members.append(
        RibbonMember(
            net_id=110,
            net_name="DDR_DQS0_N",
            group="BYTE0",
            is_dqs=True,
            pair_id="DQS0",
            is_pos=False,
        )
    )
    return members


def _acc_ck_members() -> list[RibbonMember]:
    """26-net ACC/CK bus: 24 ACC nets + coupled CK_P/N pair."""
    members = [
        RibbonMember(net_id=200 + i, net_name=f"DDR_ACC{i}", group="ACC")
        for i in range(24)
    ]
    members.append(
        RibbonMember(
            net_id=224,
            net_name="DDR_CK_P",
            group="CLOCK",
            is_clock=True,
            pair_id="CK",
            is_pos=True,
        )
    )
    members.append(
        RibbonMember(
            net_id=225,
            net_name="DDR_CK_N",
            group="CLOCK",
            is_clock=True,
            pair_id="CK",
            is_pos=False,
        )
    )
    return members


def _pair_e2e_min(pts_a, w_a: float, pts_b, w_b: float) -> float:
    la = LineString([(p.x, p.y) for p in pts_a])
    lb = LineString([(p.x, p.y) for p in pts_b])
    return float(la.distance(lb)) - 0.5 * (w_a + w_b)


# ---------------------------------------------------------------------------
# 1. Octilinear & bend-angle purity primitives
# ---------------------------------------------------------------------------
def test_octilinearize_and_miter_90_and_acute_bends():
    pair = octilinearize_pair(Point2D(0.0, 0.0), Point2D(5.0, 2.0))
    assert is_octilinear(pair)
    assert min_interior_angle_deg(pair) == pytest.approx(135.0, abs=0.2)

    sharp_90 = [Point2D(0.0, 0.0), Point2D(5.0, 0.0), Point2D(5.0, 5.0)]
    chamfered = miter_obtuse_bends(sharp_90, miter_leg_mm=0.6)
    assert count_bad_bends(chamfered) == 0
    assert is_octilinear(chamfered)
    assert min_interior_angle_deg(chamfered) == pytest.approx(135.0, abs=0.2)

    acute_45 = [Point2D(0.0, 0.0), Point2D(4.0, 0.0), Point2D(1.0, 3.0)]
    opened = miter_obtuse_bends(acute_45, miter_leg_mm=0.6)
    assert count_bad_bends(opened) == 0
    assert min_interior_angle_deg(opened) >= 134.5

    hairpin = [Point2D(0.0, 0.0), Point2D(4.0, 0.0), Point2D(0.0, 0.05)]
    opened_hp = miter_obtuse_bends(hairpin, miter_leg_mm=0.6)
    assert count_bad_bends(opened_hp) == 0
    assert min_interior_angle_deg(opened_hp) >= 134.5


# ---------------------------------------------------------------------------
# 2. SURF Rubber-Band Sketch (RBS) tautening
# ---------------------------------------------------------------------------
def test_rbs_tautens_slack_path_in_free_space():
    slack = [
        Point2D(0.0, 10.0),
        Point2D(3.0, 16.0),
        Point2D(8.0, 18.0),
        Point2D(14.0, 14.0),
        Point2D(20.0, 10.0),
    ]
    taut = rubber_band_tauten(slack, obstacles=[], octilinear=True)
    assert is_octilinear(taut)
    assert count_bad_bends(taut) == 0
    assert polyline_length(taut) == pytest.approx(20.0, abs=0.05)
    assert taut[0] == slack[0]
    assert taut[-1] == slack[-1]


def test_rbs_preserves_homotopy_around_obstacle():
    via_obs = Point(10.0, 10.0).buffer(0.6, quad_segs=8)
    # Path passing strictly ABOVE (negative Y) the obstacle
    path_above = [
        Point2D(0.0, 10.0),
        Point2D(5.0, 4.0),
        Point2D(10.0, 2.0),
        Point2D(15.0, 4.0),
        Point2D(20.0, 10.0),
    ]
    # Path passing strictly BELOW (positive Y) the obstacle
    path_below = [
        Point2D(0.0, 10.0),
        Point2D(5.0, 16.0),
        Point2D(10.0, 18.0),
        Point2D(15.0, 16.0),
        Point2D(20.0, 10.0),
    ]

    taut_above = rubber_band_tauten(
        path_above,
        obstacles=[via_obs],
        half_ribbon_width_mm=0.5,
        obstacle_clearance_mm=0.14,
        octilinear=True,
    )
    taut_below = rubber_band_tauten(
        path_below,
        obstacles=[via_obs],
        half_ribbon_width_mm=0.5,
        obstacle_clearance_mm=0.14,
        octilinear=True,
    )

    assert is_octilinear(taut_above) and count_bad_bends(taut_above) == 0
    assert is_octilinear(taut_below) and count_bad_bends(taut_below) == 0
    # Strictly shorter than initial slack paths
    assert polyline_length(taut_above) < polyline_length(path_above)
    assert polyline_length(taut_below) < polyline_length(path_below)
    # Homotopy strictly preserved: above stays < 10.0 at x=10, below stays > 10.0 at x=10
    min_y_above = min(p.y for p in taut_above)
    max_y_below = max(p.y for p in taut_below)
    assert min_y_above < 10.0 - 1.1
    assert max_y_below > 10.0 + 1.1
    # Must clear the inflated obstacle by >= half_ribbon_width + obstacle_clearance
    la = LineString([(p.x, p.y) for p in taut_above])
    lb = LineString([(p.x, p.y) for p in taut_below])
    assert la.distance(via_obs) >= 0.60
    assert lb.distance(via_obs) >= 0.60


def test_rbs_respects_board_boundary():
    board = box(0.0, 0.0, 30.0, 20.0)
    path = [Point2D(5.0, 10.0), Point2D(15.0, 0.8), Point2D(25.0, 10.0)]
    obs = box(12.0, 6.0, 18.0, 14.0)
    taut = rubber_band_tauten(
        path,
        obstacles=[obs],
        half_ribbon_width_mm=0.5,
        obstacle_clearance_mm=0.2,
        board_boundary=board,
        octilinear=True,
    )
    assert is_octilinear(taut)
    assert count_bad_bends(taut) == 0
    assert all(1.0 <= p.y <= 19.0 for p in taut)


# ---------------------------------------------------------------------------
# 3. Concentric 45-deg mitered ribbon expansion (3W / 4W / 5W / diff coupling)
# ---------------------------------------------------------------------------
def test_concentric_byte_lane_around_90_deg_corner():
    members = _byte_lane_members()
    cl = [Point2D(10.0, 30.0), Point2D(10.0, 10.0), Point2D(32.0, 10.0)]
    sol = expand_concentric_ribbon(cl, members, layer="F.Cu")

    assert sol.drc_ok
    assert sol.crossing_count == 0
    assert sol.self_intersection_count == 0
    assert sol.bad_bend_count == 0
    assert sol.min_interior_angle_deg >= 134.5

    # Check open-board controlled-impedance widths & exact octilinearity
    for nid in sol.ordered_net_ids:
        tr = sol.tracks[nid]
        expected_w = DEFAULT_W_DIFF_MM if tr.pair_id is not None else DEFAULT_W_SE_MM
        assert tr.width_mm == pytest.approx(expected_w, abs=1e-6)
        assert all(seg.width_mm == pytest.approx(expected_w, abs=1e-6) for seg in tr.segments)
        assert is_octilinear(tr.points)
        assert not has_self_intersection(tr.points)
        assert tr.bad_bend_count == 0

    # Check exact pairwise E2E clearances along the ENTIRE ribbon including bends!
    for i in range(len(members) - 1):
        ma, mb = members[i], members[i + 1]
        ta, tb = sol.tracks[ma.net_id], sol.tracks[mb.net_id]
        e2e = _pair_e2e_min(ta.points, ta.width_mm, tb.points, tb.width_mm)
        if ma.pair_id is not None and ma.pair_id == mb.pair_id:
            # Coupled diff pair 100 ohm: exact 0.180 mm gap along straight AND 45-deg bends!
            assert e2e == pytest.approx(DEFAULT_GAP_DIFF_MM, abs=0.003)
        elif ma.is_dqs or mb.is_dqs:
            # DQS-to-DQ: exact 4W (0.420 mm E2E)
            assert e2e == pytest.approx(DEFAULT_CLR_4W_MM, abs=0.003)
        else:
            # Intra-byte DQ-DQ / DQ-DM: exact 3W (0.280 mm E2E)
            assert e2e == pytest.approx(DEFAULT_CLR_3W_MM, abs=0.003)


def test_concentric_26net_acc_ck_bus_5w_isolation_and_sbend():
    members = _acc_ck_members()
    cl = [
        Point2D(5.0, 40.0),
        Point2D(25.0, 40.0),
        Point2D(25.0, 20.0),
        Point2D(50.0, 20.0),
    ]
    sol = expand_concentric_ribbon(cl, members, layer="B.Cu")

    assert sol.drc_ok
    assert sol.crossing_count == 0
    assert sol.self_intersection_count == 0
    assert sol.bad_bend_count == 0
    assert sol.min_interior_angle_deg >= 134.5

    # ACC23 -> CK_P must have exact 5W (0.560 mm E2E) clock isolation
    acc_last = sol.tracks[223]
    ck_p = sol.tracks[224]
    ck_n = sol.tracks[225]
    assert _pair_e2e_min(acc_last.points, acc_last.width_mm, ck_p.points, ck_p.width_mm) == pytest.approx(
        DEFAULT_CLR_5W_MM, abs=0.003
    )
    assert _pair_e2e_min(ck_p.points, ck_p.width_mm, ck_n.points, ck_n.width_mm) == pytest.approx(
        DEFAULT_GAP_DIFF_MM, abs=0.003
    )
    # ACC0 -> ACC1 must have exact 3W (0.280 mm E2E)
    assert _pair_e2e_min(
        sol.tracks[200].points, DEFAULT_W_SE_MM, sol.tracks[201].points, DEFAULT_W_SE_MM
    ) == pytest.approx(DEFAULT_CLR_3W_MM, abs=0.003)


def test_inter_group_4w_separation():
    members = [
        RibbonMember(net_id=1, net_name="DDR_DQ0", group="BYTE0"),
        RibbonMember(net_id=2, net_name="DDR_DQ1", group="BYTE0"),
        RibbonMember(net_id=3, net_name="DDR_DQ8", group="BYTE1"),
        RibbonMember(net_id=4, net_name="DDR_DQ9", group="BYTE1"),
    ]
    cl = [Point2D(0.0, 0.0), Point2D(10.0, 0.0), Point2D(14.0, 4.0), Point2D(24.0, 4.0)]
    sol = expand_concentric_ribbon(cl, members)
    assert sol.drc_ok
    assert _pair_e2e_min(sol.tracks[1].points, DEFAULT_W_SE_MM, sol.tracks[2].points, DEFAULT_W_SE_MM) == pytest.approx(
        DEFAULT_CLR_3W_MM, abs=0.002
    )
    assert _pair_e2e_min(sol.tracks[2].points, DEFAULT_W_SE_MM, sol.tracks[3].points, DEFAULT_W_SE_MM) == pytest.approx(
        DEFAULT_CLR_4W_MM, abs=0.002
    )


def test_exact_miter_offset_math_no_pinch_on_tight_chamfer():
    # Tight pre-chamfered 90-deg bend whose diagonal is way too small for an 11-net bundle
    cl = [
        Point2D(0.0, 20.0),
        Point2D(0.0, 10.2),
        Point2D(0.2, 10.0),
        Point2D(20.0, 10.0),
    ]
    members = _byte_lane_members()
    sol = expand_concentric_ribbon(cl, members)
    assert sol.drc_ok
    assert sol.crossing_count == 0
    assert sol.self_intersection_count == 0
    assert sol.bad_bend_count == 0
    assert sol.achieved_min_e2e_mm >= DEFAULT_GAP_DIFF_MM - 0.005


def test_graceful_local_hug_compression_and_drc_floor_reporting():
    members = _byte_lane_members()
    _, _, nom_w = compute_member_offsets(members, HugRibbonRules(), 1.0)
    cl = [Point2D(0.0, 10.0), Point2D(30.0, 10.0)]

    # Mild pinch: forces local compression below 3W, still well above 0.090 mm DRC floor
    pinch_ok = PinchRegion(s_start_mm=12.0, s_end_mm=18.0, available_width_mm=nom_w - 0.90, label="via_gap")
    sol_ok = expand_concentric_ribbon(cl, members, pinch_regions=[pinch_ok])
    assert len(sol_ok.compressed_regions) == 1
    rep = sol_ok.compressed_regions[0]
    assert 0.0 < rep.compression_ratio < 1.0
    assert not rep.below_drc_floor
    assert rep.min_e2e_clearance_mm >= DEFAULT_MIN_DRC_CLR_MM - 1e-4
    assert sol_ok.crossing_count == 0
    assert sol_ok.bad_bend_count == 0
    # Coupled diff pair MUST remain exact 0.180 mm even inside compressed pinch!
    dqs_p, dqs_n = sol_ok.tracks[109], sol_ok.tracks[110]
    assert _pair_e2e_min(dqs_p.points, dqs_p.width_mm, dqs_n.points, dqs_n.width_mm) == pytest.approx(
        DEFAULT_GAP_DIFF_MM, abs=0.003
    )

    # Severe pinch below DRC floor: must flag honestly and never silently lie
    pinch_bad = PinchRegion(s_start_mm=12.0, s_end_mm=18.0, available_width_mm=1.20, label="impossible")
    sol_bad = expand_concentric_ribbon(cl, members, pinch_regions=[pinch_bad])
    assert not sol_bad.drc_ok
    assert sol_bad.compressed_regions[0].below_drc_floor


# ---------------------------------------------------------------------------
# 4. Pad-to-ribbon 45-degree fan-in / fan-out transition
# ---------------------------------------------------------------------------
def test_fan_in_converging_bga_pitch_to_3w_ribbon():
    # 4 SE nets + 1 coupled diff pair fanning from 0.80 mm BGA pitch down to tight 3W/4W ribbon
    members = [
        RibbonMember(net_id=1, net_name="DQ0", group="BYTE0"),
        RibbonMember(net_id=2, net_name="DQ1", group="BYTE0"),
        RibbonMember(net_id=3, net_name="DQ2", group="BYTE0"),
        RibbonMember(net_id=4, net_name="DQ3", group="BYTE0"),
        RibbonMember(net_id=5, net_name="DQS0_P", group="BYTE0", is_dqs=True, pair_id="DQS0", is_pos=True),
        RibbonMember(net_id=6, net_name="DQS0_N", group="BYTE0", is_dqs=True, pair_id="DQS0", is_pos=False),
    ]
    rules = HugRibbonRules()
    offsets, _, _ = compute_member_offsets(members, rules, 1.0)
    # Ribbon heads north (0, -1) centered at x=20, starting at y=30
    ribbon_entries = {m.net_id: Point2D(20.0 + offsets[i], 30.0) for i, m in enumerate(members)}
    # Pins sit south at y=35 spaced at 0.80 mm (diff pair at 0.30 mm pitch)
    pin_xs = [20.0 - 2.0, 20.0 - 1.2, 20.0 - 0.4, 20.0 + 0.4, 20.0 + 1.2, 20.0 + 1.5]
    # Note: left-normal of (0, -1) is (1, 0), so increasing offset goes +X!
    pins = [
        FanPinAnchor(
            net_id=m.net_id,
            net_name=m.net_name,
            pos=Point2D(pin_xs[i], 35.0),
            layer="F.Cu",
            neck_width_mm=DEFAULT_W_NECK_MM,
            ribbon_width_mm=DEFAULT_W_DIFF_MM if m.pair_id else DEFAULT_W_SE_MM,
            group=m.group,
            is_dqs=m.is_dqs,
            pair_id=m.pair_id,
            is_pos=m.is_pos,
        )
        for i, m in enumerate(members)
    ]

    fan = generate_pad_to_ribbon_fan(
        pins,
        ribbon_entries,
        ribbon_tangent=(0.0, -1.0),
        rules=rules,
        neck_collar_len_mm=0.25,
    )
    assert fan.crossing_count == 0
    assert fan.bad_bend_count == 0
    assert fan.min_interior_angle_deg >= 134.5
    assert fan.min_e2e_clearance_mm >= DEFAULT_GAP_DIFF_MM - 0.005

    # Verify neckdown occurs strictly near pad collar and open-board fan segments are full width
    neck_segs = [s for s in fan.segments if s.is_neckdown]
    full_segs = [s for s in fan.segments if not s.is_neckdown]
    assert {s.net_id for s in neck_segs} == {m.net_id for m in members}
    assert all(s.width_mm == pytest.approx(DEFAULT_W_NECK_MM, abs=1e-6) for s in neck_segs)
    for m in members:
        neck_len = sum(s.length_mm for s in neck_segs if s.net_id == m.net_id)
        assert neck_len == pytest.approx(0.25, abs=0.005)
    assert len(full_segs) >= len(members)


def test_fan_in_staggered_pins_and_auto_entry_shift():
    rules = HugRibbonRules()
    pins = [
        FanPinAnchor(net_id=1, net_name="A0", pos=Point2D(0.0, 0.0), ribbon_width_mm=DEFAULT_W_SE_MM),
        FanPinAnchor(net_id=2, net_name="A1", pos=Point2D(0.4, 0.8), ribbon_width_mm=DEFAULT_W_SE_MM),
        FanPinAnchor(net_id=3, net_name="A2", pos=Point2D(0.0, 1.6), ribbon_width_mm=DEFAULT_W_SE_MM),
    ]
    # Intentionally too-short entry plane x=0.9 (auto shift must push it right!)
    entries = {
        1: Point2D(0.9, 0.38),
        2: Point2D(0.9, 0.80),
        3: Point2D(0.9, 1.22),
    }
    fan = generate_pad_to_ribbon_fan(
        pins,
        entries,
        ribbon_tangent=(1.0, 0.0),
        rules=rules,
        allow_entry_shift=True,
    )
    assert fan.entry_shift_mm > 0.0
    assert fan.crossing_count == 0
    assert fan.bad_bend_count == 0
    assert fan.min_e2e_clearance_mm >= DEFAULT_CLR_3W_MM - 0.005


# ---------------------------------------------------------------------------
# 5. Frozen xp.types Contract Integration
# ---------------------------------------------------------------------------
def test_route_corridor_ribbon_frozen_contract():
    xcfg = XPConfig()
    bundle_members = (
        BundleMember("DQ0", False, (10,), ("DDR_DQ0",), 0.140, 0.0, 0.280, "BYTE0"),
        BundleMember("DQ1", False, (11,), ("DDR_DQ1",), 0.140, 0.0, 0.280, "BYTE0"),
        BundleMember("DQ2", False, (12,), ("DDR_DQ2",), 0.140, 0.0, 0.280, "BYTE0"),
        BundleMember("DQS0", True, (13, 14), ("DDR_DQS0_P", "DDR_DQS0_N"), 0.120, 0.180, 0.420, "BYTE0"),
    )
    corridor = SketchCorridor(
        corridor_id="BYTE0_U1_U2",
        group_kind="BYTE0",
        topology_mode="fly_by",
        layer="F.Cu",
        centerline=(Point2D(20.0, 36.0), Point2D(20.0, 26.0), Point2D(28.0, 18.0)),
        members=bundle_members,
        required_width_mm=2.1,
        available_width_mm=4.0,
        slack_mm=1.9,
        oversubscribed=False,
    )
    obs = [Point(16.0, 28.0).buffer(0.5, quad_segs=6)]
    fan_in_pins = {
        10: Point2D(18.5, 40.0),
        11: Point2D(19.3, 40.0),
        12: Point2D(20.1, 40.0),
        13: Point2D(20.9, 40.0),
        14: Point2D(21.2, 40.0),
    }

    sol = route_corridor_ribbon(
        corridor,
        config=xcfg,
        obstacles=obs,
        fan_in_pins=fan_in_pins,
        tauten=True,
    )
    assert isinstance(sol, RibbonSolution)
    assert sol.corridor_id == "BYTE0_U1_U2"
    assert sol.right_angle_count == 0
    assert sol.obtuse_bend_pct == pytest.approx(100.0, abs=0.01)
    assert len(sol.ribbons) == 4
    dqs_rib = sol.ribbons[-1]
    assert dqs_rib.is_diff
    assert dqs_rib.net_ids == (13, 14)
    assert dqs_rib.diff_gap_mm == pytest.approx(0.180, abs=0.005)

    bad, total = count_non_obtuse_bends(sol.all_segments, min_angle_deg=130.0)
    assert bad == 0
    assert total > 0

    # Ensure open-board ribbon segments are full impedance width (0.140 SE / 0.120 diff)
    for rp in sol.ribbons:
        exp_w = 0.120 if rp.is_diff else 0.140
        assert all(s.width_mm == pytest.approx(exp_w, abs=1e-6) for s in rp.segments)


def test_real_stage1_to_stage4_byte_seam_zero_join_gap_and_zero_bad_bends():
    """Live Stage 1 -> Stage 2 -> Stage 4 seam on zynq7020_ddr3_unrouted.kicad_pcb."""
    from pathlib import Path

    from ddr_router.config import build_preset_config
    from ddr_router.io import read_kicad_pcb
    from ddr_router.xp.ordered_escape import run_ordered_escape
    from ddr_router.xp.sketch_planner import plan_sketch_corridors

    pcb_path = (
        Path(__file__).resolve().parent.parent
        / "examples"
        / "zynq7020_ddr3_unrouted.kicad_pcb"
    )
    if not pcb_path.exists():
        pytest.skip(f"Missing real board: {pcb_path}")

    cfg = build_preset_config("JLC04161H-3313", "50_100", "fly_by")
    xcfg = XPConfig.from_router_config(cfg)
    board = read_kicad_pcb(pcb_path, cfg)
    esc = run_ordered_escape(board, cfg, xcfg, optimize_pin_swap=True)
    sketch = plan_sketch_corridors(board, cfg, xcfg, esc, topology_mode="fly_by")
    byte_corridors = [c for c in sketch.corridors if c.group_kind.startswith("BYTE")]
    assert len(byte_corridors) == 4

    for c in byte_corridors:
        gk = c.group_kind
        u1_pins = {p.net_id: p.exit_pos for p in esc.portals.values() if p.group_kind == gk and p.bga_ref == "U1"}
        dr_pins = {p.net_id: p.exit_pos for p in esc.portals.values() if p.group_kind == gk and p.bga_ref != "U1"}
        rsol = route_corridor_ribbon(
            c,
            config=xcfg,
            fan_in_pins=u1_pins,
            fan_out_pins=dr_pins,
            neck_collar_len_mm=0.0,
            tauten=True,
        )
        assert rsol.right_angle_count == 0
        assert rsol.obtuse_bend_pct == pytest.approx(100.0, abs=0.01)
        assert rsol.diagnostics["crossing_count"] == 0
        assert rsol.diagnostics["self_intersection_count"] == 0

        # Exact 0.000 mm fan-in / fan-out to ribbon join gap on every single leg
        fi_pts = {s.net_id: [] for s in rsol.fan_in_segments}
        for s in rsol.fan_in_segments:
            fi_pts[s.net_id].extend([s.start, s.end])
        fo_pts = {s.net_id: [] for s in rsol.fan_out_segments}
        for s in rsol.fan_out_segments:
            fo_pts[s.net_id].extend([s.start, s.end])

        for rp in rsol.ribbons:
            exp_w = 0.120 if rp.is_diff else 0.140
            assert all(s.width_mm == pytest.approx(exp_w, abs=1e-6) for s in rp.segments)
            if rp.is_diff:
                assert rp.diff_gap_mm == pytest.approx(0.180, abs=0.005)
            for leg_idx, nid in enumerate(rp.net_ids):
                r_start = rp.polylines[leg_idx][0]
                r_end = rp.polylines[leg_idx][-1]
                assert min(r_start.distance_to(q) for q in fi_pts[nid]) < 1e-4
                assert min(r_end.distance_to(q) for q in fo_pts[nid]) < 1e-4
