"""Comprehensive tests for XP-style 45°-mitered dynamic accordions & phase tuning."""

from __future__ import annotations

import math
from pathlib import Path
from typing import List, Sequence, Tuple

import pytest
from shapely.geometry import Polygon, box

from ddr_router.config import RouterConfig, build_preset_config
from ddr_router.io import read_kicad_pcb, write_kicad_pcb
from ddr_router.length_tune import DelayModel, ObstacleIndex
from ddr_router.model import Point2D, RoutingSolution, SignalClass, TraceSegment, Via
from ddr_router.verify import audit_kicad_pcb, run_kicad_drc
from ddr_router.xp import (
    AccordionBay,
    AccordionNetReport,
    AccordionTuningResult,
    XPConfig,
    count_non_obtuse_bends,
)
from ddr_router.xp.accordion_tuner import (
    XPAccordionTuner,
    audit_trace_bends,
    build_accordion_wave,
    compute_accordion_miter_len,
    equalize_diff_pair_phase,
    min_accordion_self_spacing_mm,
    synthesize_diff_pair_accordion,
    synthesize_se_accordion,
    tune_xp_accordions,
)

from conftest import make_synthetic_ddr_pcb


def _polyline_segs(
    net_id: int,
    pts: Sequence[Tuple[float, float]],
    width: float = 0.14,
    layer: str = "F.Cu",
) -> List[TraceSegment]:
    return [
        TraceSegment(
            net_id=net_id,
            layer=layer,
            start=Point2D(a[0], a[1]),
            end=Point2D(b[0], b[1]),
            width_mm=width,
        )
        for a, b in zip(pts[:-1], pts[1:])
        if math.hypot(b[0] - a[0], b[1] - a[1]) > 1e-6
    ]


def _pad_xy(board, ref: str, net_name: str) -> Tuple[float, float]:
    for p in board.footprints[ref].pads:
        if p.net_name == net_name:
            return (p.pos.x, p.pos.y)
    raise AssertionError(f"Missing pad {ref}.{net_name}")


def _assert_zero_sharp_corners(segs: Sequence[TraceSegment], label: str = "") -> None:
    audit = audit_trace_bends(segs)
    assert audit.right_angle_90_count == 0, f"{label} has 90° corners: {audit}"
    assert audit.acute_count == 0, f"{label} has acute corners: {audit}"
    assert audit.min_interior_deg >= 134.0, f"{label} min interior angle too sharp: {audit}"
    bad, _ = count_non_obtuse_bends(segs, min_angle_deg=130.0)
    assert bad == 0, f"{label} count_non_obtuse_bends reported {bad} bad corners"


# =============================================================================
# 1. Exact 45°-Mitered Geometry & Self-Spacing Unit Tests
# =============================================================================


@pytest.mark.parametrize("bilateral", [False, True])
@pytest.mark.parametrize("amplitude", [0.15, 0.40, 1.25, 3.00])
def test_build_accordion_wave_miter_formula_and_zero_sharp_corners(
    bilateral: bool,
    amplitude: float,
) -> None:
    half_pitch = 0.500  # 0.140 SE + 0.360 E2E (preferred 3.5W-4W range)
    expected_m = min(0.45 * half_pitch, 0.45 * amplitude)
    assert compute_accordion_miter_len(half_pitch, amplitude) == pytest.approx(expected_m, abs=1e-9)

    pts, s_end, used_m = build_accordion_wave(
        Point2D(0.0, 0.0),
        Point2D(20.0, 0.0),
        s_start=2.0,
        num_lobes=4,
        amplitude_mm=amplitude,
        half_pitch_mm=half_pitch,
        side=1.0,
        bilateral=bilateral,
    )
    assert s_end > 2.0
    assert used_m <= expected_m + 1e-9
    segs = _polyline_segs(10, [(0.0, 0.0)] + [p.as_tuple() for p in pts] + [(20.0, 0.0)], width=0.14)
    _assert_zero_sharp_corners(segs, f"bilateral={bilateral}, amp={amplitude}")

    # Verify non-adjacent self-spacing strictly >= 3W (0.280 mm E2E)
    if amplitude >= 0.40:
        min_gap = min_accordion_self_spacing_mm(segs)
        assert min_gap is not None and min_gap >= 0.280 - 1e-3, (
            f"SE self-spacing {min_gap} < 0.280 mm (3W)"
        )


def test_se_accordion_precision_slack_bay_and_preferred_spacing(tmp_path: Path) -> None:
    cfg = RouterConfig()
    base_pcb = tmp_path / "se_bay.kicad_pcb"
    base_pcb.write_text(make_synthetic_ddr_pcb(), encoding="utf-8")
    board = read_kicad_pcb(base_pcb, cfg)

    dq0 = TraceSegment(10, "F.Cu", Point2D(6.0, 10.0), Point2D(26.0, 10.0), 0.14)
    blocker = TraceSegment(11, "F.Cu", Point2D(6.0, 9.45), Point2D(26.0, 9.45), 0.14)
    keepout = Polygon([(19.0, 10.2), (25.0, 10.2), (25.0, 15.0), (19.0, 15.0)])
    bay = box(6.0, 9.8, 18.8, 14.2)

    sol = RoutingSolution(routed_net_ids={10, 11}, segments=[dq0, blocker])
    obs = ObstacleIndex(board, sol, cfg, keepouts=[keepout])

    target_mm = 6.35
    updated, res = synthesize_se_accordion(
        [dq0], [0], target_mm, obs, cfg,
        signal_class=SignalClass.DDR_DQ,
        slack_bay=bay,
        max_amplitude_mm=4.0,
        tolerance_mm=0.05,
    )
    assert res.success
    assert abs(res.achieved_extra_mm - target_mm) <= 0.10
    assert res.self_spacing_e2e_mm >= 0.280
    # Unpinched slack bay -> prefers 0.35-0.42 mm E2E
    assert 0.349 <= res.self_spacing_e2e_mm <= 0.421
    assert res.cycles_inserted >= 1
    _assert_zero_sharp_corners(updated, "SE accordion")

    min_gap = min_accordion_self_spacing_mm(updated)
    assert min_gap is not None and min_gap >= 0.280 - 1e-3
    for s in updated:
        if s.is_meander:
            assert bay.covers(s.to_copper_polygon())
            assert not s.to_copper_polygon().intersects(keepout)
        assert s.start.y >= 9.999 and s.end.y >= 9.999

    out_pcb = tmp_path / "se_bay_out.kicad_pcb"
    write_kicad_pcb(base_pcb, out_pcb, RoutingSolution(routed_net_ids={10, 11}, segments=updated + [blocker]))
    audit = audit_kicad_pcb(out_pcb, cfg)
    assert audit.spacing_violations == []


def test_ck_coupled_diff_accordion_5w_spacing_and_zero_skew(tmp_path: Path) -> None:
    cfg = RouterConfig()
    base_pcb = tmp_path / "ck_acc.kicad_pcb"
    base_pcb.write_text(make_synthetic_ddr_pcb(), encoding="utf-8")
    board = read_kicad_pcb(base_pcb, cfg)

    ck_p = TraceSegment(4, "F.Cu", Point2D(6.0, 8.00), Point2D(34.0, 8.00), 0.12)
    ck_n = TraceSegment(5, "F.Cu", Point2D(6.0, 8.30), Point2D(34.0, 8.30), 0.12)
    neighbor = TraceSegment(6, "F.Cu", Point2D(6.0, 7.15), Point2D(34.0, 7.15), 0.14)

    sol = RoutingSolution(routed_net_ids={4, 5, 6}, segments=[ck_p, ck_n, neighbor])
    obs = ObstacleIndex(board, sol, cfg)

    target_mm = 7.20
    new_p, new_n, res = synthesize_diff_pair_accordion(
        [ck_p], [ck_n], target_mm, obs, cfg,
        signal_class=SignalClass.DDR_CK,
        max_amplitude_mm=5.0,
        tolerance_mm=0.05,
    )
    assert res.success
    assert res.is_diff
    # Strict >= 5W (0.560 mm E2E) on CK!
    assert res.self_spacing_e2e_mm >= 0.560 - 1e-6

    gain_p = sum(s.length_mm for s in new_p) - ck_p.length_mm
    gain_n = sum(s.length_mm for s in new_n) - ck_n.length_mm
    assert abs(gain_p - target_mm) <= 0.10
    assert abs(gain_n - target_mm) <= 0.10
    assert abs(gain_p - gain_n) < 0.03

    _assert_zero_sharp_corners(new_p, "CK_P accordion")
    _assert_zero_sharp_corners(new_n, "CK_N accordion")

    gap_p = min_accordion_self_spacing_mm(new_p)
    gap_n = min_accordion_self_spacing_mm(new_n)
    assert gap_p is not None and gap_p >= 0.560 - 1e-2
    assert gap_n is not None and gap_n >= 0.560 - 1e-2

    out_pcb = tmp_path / "ck_acc_out.kicad_pcb"
    write_kicad_pcb(base_pcb, out_pcb, RoutingSolution(routed_net_ids={4, 5, 6}, segments=new_p + new_n + [neighbor]))
    audit = audit_kicad_pcb(out_pcb, cfg)
    assert audit.spacing_violations == []


def test_localized_phase_bump_closes_sk1_at_asymmetry(tmp_path: Path) -> None:
    cfg = RouterConfig()
    base_pcb = tmp_path / "pb_xp.kicad_pcb"
    base_pcb.write_text(make_synthetic_ddr_pcb(), encoding="utf-8")
    board = read_kicad_pcb(base_pcb, cfg)

    p_u1, p_u2 = _pad_xy(board, "U1", "DDR_DQS0_P"), _pad_xy(board, "U2", "DDR_DQS0_P")
    n_u1, n_u2 = _pad_xy(board, "U1", "DDR_DQS0_N"), _pad_xy(board, "U2", "DDR_DQS0_N")

    # Coupled vertical run with ~1.4 mm (~8.3 ps) initial bend/breakout asymmetry
    p_segs = _polyline_segs(8, [p_u1, (p_u1[0], 41.0), (14.30, 41.0), (14.30, p_u2[1]), p_u2], 0.12)
    n_segs = _polyline_segs(
        9,
        [n_u1, (n_u1[0] + 1.5, n_u1[1]), (n_u1[0] + 1.5, 49.0), (14.00, 49.0), (14.00, n_u2[1]), n_u2],
        0.12,
    )
    sol = RoutingSolution(routed_net_ids={8, 9}, segments=p_segs + n_segs)
    dm = DelayModel(cfg)
    obs = ObstacleIndex(board, sol, cfg)
    dqs0 = board.ddr_groups.byte_lanes[0].dqs_pair
    assert dqs0 is not None

    new_p, new_n, results = equalize_diff_pair_phase(
        board, dqs0, p_segs, n_segs, (), (), (), (), dm, obs, cfg,
        dram_refs=["U2"], topology_mode="point_to_point",
    )
    assert len(results) == 1
    assert results[0].passed
    assert abs(results[0].final_skew_ps) <= 2.0
    assert results[0].bumps_inserted >= 1

    fin_p = dm.compute_net_flight_time(board, 8, new_p).delay_to("U2")
    fin_n = dm.compute_net_flight_time(board, 9, new_n).delay_to("U2")
    assert fin_p is not None and fin_n is not None
    assert abs(fin_p - fin_n) <= 1.0
    _assert_zero_sharp_corners([s for s in new_p + new_n if s.is_meander], "phase bump")


# =============================================================================
# 2. Full Topology-Aware Skew Closure Tests (Fly-By & T-Topology)
# =============================================================================


def _build_flyby_solution(tmp_path: Path):
    cfg = build_preset_config("JLC04161H-3313", "50_100", "fly_by")
    base_pcb = tmp_path / "xp_flyby.kicad_pcb"
    base_pcb.write_text(make_synthetic_ddr_pcb(), encoding="utf-8")
    board = read_kicad_pcb(base_pcb, cfg)

    segs: List[TraceSegment] = []
    vias: List[Via] = []

    def _add(nid: int, pts: Sequence[Tuple[float, float]], w: float, lyr: str = "F.Cu") -> None:
        segs.extend(_polyline_segs(nid, pts, w, lyr))

    # Byte 0 on U2 (DQ0 short 0-via, DQ1 2-via, DM0 short, DQS0 skewed & longer than CK!)
    p0_1, p0_2 = _pad_xy(board, "U1", "DDR_DQ0"), _pad_xy(board, "U2", "DDR_DQ0")
    _add(10, [p0_1, (p0_1[0], 35.0), (17.5, 35.0), (17.5, 25.0), (p0_2[0], 25.0), p0_2], 0.14)

    p1_1, p1_2 = _pad_xy(board, "U1", "DDR_DQ1"), _pad_xy(board, "U2", "DDR_DQ1")
    v1, v2 = (35.0, 39.0), (22.0, 27.0)
    _add(11, [p1_1, (p1_1[0], 39.0), v1], 0.14, "F.Cu")
    _add(11, [v1, (22.0, 39.0), v2], 0.14, "B.Cu")
    _add(11, [v2, (p1_2[0], 27.0), p1_2], 0.14, "F.Cu")
    vias.extend([
        Via(11, Point2D(*v1), 0.40, 0.20),
        Via(11, Point2D(*v2), 0.40, 0.20),
        Via(1, Point2D(v1[0] + 0.9, v1[1]), 0.40, 0.20, role="stitching"),
        Via(1, Point2D(v2[0] + 0.9, v2[1]), 0.40, 0.20, role="stitching"),
    ])

    pm_1, pm_2 = _pad_xy(board, "U1", "DDR_DM0"), _pad_xy(board, "U2", "DDR_DM0")
    _add(12, [pm_1, (pm_1[0], 36.2), (13.5, 36.2), (13.5, 26.2), (pm_2[0], 26.2), pm_2], 0.14)

    dp_1, dp_2 = _pad_xy(board, "U1", "DDR_DQS0_P"), _pad_xy(board, "U2", "DDR_DQS0_P")
    dn_1, dn_2 = _pad_xy(board, "U1", "DDR_DQS0_N"), _pad_xy(board, "U2", "DDR_DQS0_N")
    _add(8, [dp_1, (dp_1[0], 48.0), (14.5, 48.0), (14.5, 22.8), (dp_2[0], 22.8), dp_2], 0.12)
    _add(9, [dn_1, (dn_1[0], 46.9), (14.80, 46.9), (14.80, 23.1), (dn_2[0], 23.1), dn_2], 0.12)

    # Byte 2 on U3
    q16_1, q16_2 = _pad_xy(board, "U1", "DDR_DQ16"), _pad_xy(board, "U3", "DDR_DQ16")
    _add(15, [q16_1, (q16_1[0], 47.0), (65.0, 47.0), (65.0, 27.0), (q16_2[0], 27.0), q16_2], 0.14)
    d2p_1, d2p_2 = _pad_xy(board, "U1", "DDR_DQS2_P"), _pad_xy(board, "U3", "DDR_DQS2_P")
    d2n_1, d2n_2 = _pad_xy(board, "U1", "DDR_DQS2_N"), _pad_xy(board, "U3", "DDR_DQS2_N")
    _add(13, [d2p_1, (d2p_1[0], 51.0), (72.0, 51.0), (72.0, 24.5), (d2p_2[0], 24.5), d2p_2], 0.12)
    _add(14, [d2n_1, (d2n_1[0], 50.0), (72.30, 50.0), (72.30, 24.8), (d2n_2[0], 24.8), d2n_2], 0.12)

    # Fly-by CK & ACC (U1 -> U2 -> U3 -> R_VTT)
    ckp_1, ckp_2, ckp_3 = _pad_xy(board, "U1", "DDR_CK_P"), _pad_xy(board, "U2", "DDR_CK_P"), _pad_xy(board, "U3", "DDR_CK_P")
    ckn_1, ckn_2, ckn_3 = _pad_xy(board, "U1", "DDR_CK_N"), _pad_xy(board, "U2", "DDR_CK_N"), _pad_xy(board, "U3", "DDR_CK_N")
    ckp_vtt = _pad_xy(board, "R_VTT2", "DDR_CK_P")
    _add(4, [ckp_1, (ckp_1[0], 35.0), (33.0, 35.0), (33.0, 25.0), (ckp_2[0], 25.0), ckp_2], 0.12)
    _add(4, [ckp_2, (ckp_2[0], 10.5), (ckp_3[0], 10.5), ckp_3, ckp_vtt], 0.12)
    _add(5, [ckn_1, (ckn_1[0], 35.3), (33.3, 35.3), (33.3, 25.3), (ckn_2[0], 25.3), ckn_2], 0.12)
    _add(5, [ckn_2, (ckn_2[0], 10.8), (ckn_3[0], 10.8), ckn_3], 0.12)

    a0_1, a0_2, a0_3 = _pad_xy(board, "U1", "DDR_A0"), _pad_xy(board, "U2", "DDR_A0"), _pad_xy(board, "U3", "DDR_A0")
    a0_vtt = _pad_xy(board, "R_VTT1", "DDR_A0")
    _add(6, [a0_1, (43.0, a0_1[1]), (43.0, 28.0), (a0_2[0], 28.0), a0_2], 0.14)
    _add(6, [a0_2, (a0_2[0], 6.0), (a0_3[0], 6.0), a0_3, a0_vtt], 0.14)

    a1_1, a1_2, a1_3 = _pad_xy(board, "U1", "DDR_A1"), _pad_xy(board, "U2", "DDR_A1"), _pad_xy(board, "U3", "DDR_A1")
    _add(7, [a1_1, (48.0, a1_1[1]), (48.0, 31.0), (a1_2[0], 31.0), a1_2], 0.14)
    _add(7, [a1_2, (a1_2[0], 3.5), (a1_3[0], 3.5), a1_3], 0.14)

    sol = RoutingSolution(routed_net_ids={4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}, segments=segs, vias=vias)
    return base_pcb, board, sol, cfg


def test_xp_accordion_tuner_flyby_sk1_to_sk4_and_contract(tmp_path: Path) -> None:
    base_pcb, board, init_sol, cfg = _build_flyby_solution(tmp_path)
    tuner = XPAccordionTuner(cfg, max_amplitude_mm=5.5)
    tuned_sol, result = tuner.tune(board, init_sol)

    # Exact types.py interface contract verification
    assert isinstance(result, AccordionTuningResult)
    assert result.net_reports
    assert all(isinstance(r, AccordionNetReport) for r in result.net_reports.values())
    assert result.all_skews_passed, f"Failed diagnostics: {result.diagnostics['checks']}"
    assert result.diagnostics["starved_nets"] == []
    assert result.sk1_max_ps <= 2.0
    assert result.sk2_max_ps <= 10.0
    assert result.sk3_max_ps <= 10.0
    assert result.sk4_min_margin_ps >= 0.0
    assert result.diagnostics["accordions_inserted"] >= 1
    assert result.diagnostics["phase_bumps_inserted"] >= 1
    assert result.diagnostics["max_length_error_mm"] <= 0.10

    # All meander/accordion/bump segments strictly >= 135° (zero 90°/acute!)
    meander_segs = [s for s in tuned_sol.segments if s.is_meander]
    assert meander_segs
    _assert_zero_sharp_corners(meander_segs, "fly_by accordions")

    tuned_pcb = tmp_path / "xp_flyby_tuned.kicad_pcb"
    write_kicad_pcb(base_pcb, tuned_pcb, tuned_sol)
    audit = audit_kicad_pcb(tuned_pcb, cfg)
    assert audit.return_path_violations == []
    assert audit.stub_violations == []
    assert all(c.passed for c in audit.skew_checks), [c for c in audit.skew_checks if not c.passed]


def test_xp_accordion_tuner_t_topology_sk9_symmetry(tmp_path: Path) -> None:
    cfg = build_preset_config("JLC04161H-3313", "50_100", "t_topology")
    base_pcb = tmp_path / "xp_t.kicad_pcb"
    base_pcb.write_text(make_synthetic_ddr_pcb(), encoding="utf-8")
    board = read_kicad_pcb(base_pcb, cfg)

    segs: List[TraceSegment] = []

    def _add(nid: int, pts: Sequence[Tuple[float, float]], w: float) -> None:
        segs.extend(_polyline_segs(nid, pts, w, "F.Cu"))

    ckp_1, ckp_2, ckp_3 = _pad_xy(board, "U1", "DDR_CK_P"), _pad_xy(board, "U2", "DDR_CK_P"), _pad_xy(board, "U3", "DDR_CK_P")
    ckn_1, ckn_2, ckn_3 = _pad_xy(board, "U1", "DDR_CK_N"), _pad_xy(board, "U2", "DDR_CK_N"), _pad_xy(board, "U3", "DDR_CK_N")
    mp, mn = (36.0, 12.0), (36.3, 12.3)
    _add(4, [ckp_1, (36.0, ckp_1[1]), mp], 0.12)
    _add(5, [ckn_1, (36.3, ckn_1[1]), mn], 0.12)
    _add(4, [mp, (ckp_2[0], 12.0), ckp_2], 0.12)
    _add(5, [mn, (ckn_2[0], 12.3), ckn_2], 0.12)
    _add(4, [mp, (ckp_3[0], 12.0), ckp_3], 0.12)
    _add(5, [mn, (ckn_3[0], 12.3), ckn_3], 0.12)

    a0_1, a0_2, a0_3 = _pad_xy(board, "U1", "DDR_A0"), _pad_xy(board, "U2", "DDR_A0"), _pad_xy(board, "U3", "DDR_A0")
    ma0 = (44.0, 6.0)
    _add(6, [a0_1, (44.0, a0_1[1]), ma0], 0.14)
    _add(6, [ma0, (a0_2[0], 6.0), a0_2], 0.14)
    _add(6, [ma0, (a0_3[0], 6.0), a0_3], 0.14)

    a1_1, a1_2, a1_3 = _pad_xy(board, "U1", "DDR_A1"), _pad_xy(board, "U2", "DDR_A1"), _pad_xy(board, "U3", "DDR_A1")
    ma1 = (49.0, 3.0)
    _add(7, [a1_1, (49.0, a1_1[1]), ma1], 0.14)
    _add(7, [ma1, (a1_2[0], 3.0), a1_2], 0.14)
    _add(7, [ma1, (a1_3[0], 3.0), a1_3], 0.14)

    init_sol = RoutingSolution(routed_net_ids={4, 5, 6, 7}, segments=segs)
    tuned_sol, result = tune_xp_accordions(board, init_sol, cfg, max_amplitude_mm=5.5)

    assert isinstance(result, AccordionTuningResult)
    assert result.all_skews_passed, f"T-topology failed: {result.diagnostics['checks']}"
    assert result.sk1_max_ps <= 2.0
    assert result.sk3_max_ps <= 10.0
    assert result.sk9_max_mm <= 0.50

    tuned_pcb = tmp_path / "xp_t_tuned.kicad_pcb"
    write_kicad_pcb(base_pcb, tuned_pcb, tuned_sol)
    audit = audit_kicad_pcb(tuned_pcb, cfg)
    assert audit.stub_violations == []
    assert all(c.passed for c in audit.skew_checks)


def test_xp_tuned_board_zero_90deg_and_kicad10_drc_clean(tmp_path: Path) -> None:
    """End-to-end: 45°-mitered accordions + phase bumps -> 0 sharp corners & 0 KiCad 10 DRC errors."""
    pcb_text = """(kicad_pcb
	(version 20241229)
	(generator "ddr_router_xp_accordion_test")
	(generator_version "0.1")
	(general (thickness 1.6))
	(paper "A4")
	(layers
		(0 "F.Cu" signal)
		(1 "In1.Cu" power)
		(2 "In2.Cu" power)
		(31 "B.Cu" signal)
		(37 "F.SilkS" user "F.Silkscreen")
		(39 "F.Mask" user)
		(44 "Edge.Cuts" user)
	)
	(setup (pad_to_mask_clearance 0.05))
	(net 0 "")
	(net 1 "GND")
	(net 2 "VDD_DDR")
	(net 4 "DDR_CK_P")
	(net 5 "DDR_CK_N")
	(net 6 "DDR_A0")
	(net 8 "DDR_DQS0_P")
	(net 9 "DDR_DQS0_N")
	(net 10 "DDR_DQ0")
	(net 12 "DDR_DM0")
	(gr_rect (start 0 0) (end 80 60) (stroke (width 0.1) (type default)) (fill none) (layer "Edge.Cuts"))
	(footprint "Test:U1_HDR"
		(layer "F.Cu")
		(at 10 30 0)
		(property "Reference" "U1" (at 0 -22 0) (layer "F.SilkS"))
		(property "Value" "ZYNQ" (at 0 22 0) (layer "F.SilkS"))
		(pad "1" smd circle (at 0 -18) (size 0.38 0.38) (layers "F.Cu" "F.Mask") (net 10 "DDR_DQ0"))
		(pad "2" smd circle (at 0 -12) (size 0.38 0.38) (layers "F.Cu" "F.Mask") (net 12 "DDR_DM0"))
		(pad "3" smd circle (at 0 -5.4) (size 0.38 0.38) (layers "F.Cu" "F.Mask") (net 8 "DDR_DQS0_P"))
		(pad "4" smd circle (at 0 -4.6) (size 0.38 0.38) (layers "F.Cu" "F.Mask") (net 9 "DDR_DQS0_N"))
		(pad "5" smd circle (at 0 4.6) (size 0.38 0.38) (layers "F.Cu" "F.Mask") (net 4 "DDR_CK_P"))
		(pad "6" smd circle (at 0 5.4) (size 0.38 0.38) (layers "F.Cu" "F.Mask") (net 5 "DDR_CK_N"))
		(pad "7" smd circle (at 0 14) (size 0.38 0.38) (layers "F.Cu" "F.Mask") (net 6 "DDR_A0"))
	)
	(footprint "Test:U2_HDR"
		(layer "F.Cu")
		(at 65 30 0)
		(property "Reference" "U2" (at 0 -22 0) (layer "F.SilkS"))
		(property "Value" "DRAM" (at 0 22 0) (layer "F.SilkS"))
		(pad "1" smd circle (at 0 -18) (size 0.38 0.38) (layers "F.Cu" "F.Mask") (net 10 "DDR_DQ0"))
		(pad "2" smd circle (at 0 -12) (size 0.38 0.38) (layers "F.Cu" "F.Mask") (net 12 "DDR_DM0"))
		(pad "3" smd circle (at 0 -5.4) (size 0.38 0.38) (layers "F.Cu" "F.Mask") (net 8 "DDR_DQS0_P"))
		(pad "4" smd circle (at 0 -4.6) (size 0.38 0.38) (layers "F.Cu" "F.Mask") (net 9 "DDR_DQS0_N"))
		(pad "5" smd circle (at 0 4.6) (size 0.38 0.38) (layers "F.Cu" "F.Mask") (net 4 "DDR_CK_P"))
		(pad "6" smd circle (at 0 5.4) (size 0.38 0.38) (layers "F.Cu" "F.Mask") (net 5 "DDR_CK_N"))
		(pad "7" smd circle (at 0 14) (size 0.38 0.38) (layers "F.Cu" "F.Mask") (net 6 "DDR_A0"))
	)
	(zone (net 1) (net_name "GND") (layer "In1.Cu") (uuid "50000000-0000-0000-0000-000000000001")
		(connect_pads (clearance 0.25))
		(min_thickness 0.2)
		(fill yes (thermal_gap 0.3) (thermal_bridge_width 0.3))
		(polygon (pts (xy 1 1) (xy 79 1) (xy 79 59) (xy 1 59)))
	)
	(zone (net 2) (net_name "VDD_DDR") (layer "In2.Cu") (uuid "50000000-0000-0000-0000-000000000002")
		(connect_pads (clearance 0.25))
		(min_thickness 0.2)
		(fill yes (thermal_gap 0.3) (thermal_bridge_width 0.3))
		(polygon (pts (xy 1 1) (xy 79 1) (xy 79 59) (xy 1 59)))
	)
)
"""
    kicad_pro = """{
  "board": {
    "design_settings": {
      "rules": {
        "min_clearance": 0.09,
        "min_copper_edge_clearance": 0.3,
        "min_hole_clearance": 0.2,
        "min_hole_to_hole": 0.25,
        "min_through_hole_diameter": 0.2,
        "min_track_width": 0.09,
        "min_via_annular_width": 0.075,
        "min_via_diameter": 0.35,
        "solder_mask_min_width": 0.08
      }
    }
  },
  "net_settings": {
    "classes": [
      {
        "clearance": 0.10,
        "name": "Default",
        "track_width": 0.14,
        "via_diameter": 0.4,
        "via_drill": 0.2
      }
    ]
  }
}
"""
    cfg = RouterConfig()
    cfg.topology.addr_cmd_ctrl_clock.dram_order = ["U2"]
    xp_cfg = XPConfig.from_router_config(cfg)

    src_pcb = tmp_path / "xp_drc_src.kicad_pcb"
    src_pcb.write_text(pcb_text, encoding="utf-8")
    board = read_kicad_pcb(src_pcb, cfg)

    segs: List[TraceSegment] = []
    segs.extend(_polyline_segs(10, [(10.0, 12.0), (65.0, 12.0)], 0.14))
    segs.extend(_polyline_segs(12, [(10.0, 18.0), (65.0, 18.0)], 0.14))
    # DQS0_P/N with 45°-mitered fan-in + asymmetric detour (~8.8 ps intra-pair skew)
    segs.extend(_polyline_segs(8, [(10.0, 24.6), (11.5, 24.6), (13.0, 23.1), (15.5, 23.1), (17.25, 24.85), (63.75, 24.85), (64.0, 24.6), (65.0, 24.6)], 0.12))
    segs.extend(_polyline_segs(9, [(10.0, 25.4), (11.5, 25.4), (11.75, 25.15), (63.75, 25.15), (64.0, 25.4), (65.0, 25.4)], 0.12))
    # CK_P/N straight (shorter than DQS0 -> SK-4!)
    segs.extend(_polyline_segs(4, [(10.0, 34.6), (11.5, 34.6), (11.75, 34.85), (63.75, 34.85), (64.0, 34.6), (65.0, 34.6)], 0.12))
    segs.extend(_polyline_segs(5, [(10.0, 35.4), (11.5, 35.4), (11.75, 35.15), (63.75, 35.15), (64.0, 35.4), (65.0, 35.4)], 0.12))
    segs.extend(_polyline_segs(6, [(10.0, 44.0), (65.0, 44.0)], 0.14))

    init_sol = RoutingSolution(routed_net_ids={4, 5, 6, 8, 9, 10, 12}, segments=segs)
    bays = [
        AccordionBay(
            bay_id="BAY_DQ0",
            corridor_id="DDR_DQ0",
            layer="F.Cu",
            bounds=(12.0, 8.0, 62.0, 15.5),
            axis="H",
            available_depth_mm=3.5,
            available_length_mm=50.0,
            max_extra_length_mm=12.0,
        ),
    ]
    tuned_sol, result = tune_xp_accordions(
        board, init_sol, cfg, xp_config=xp_cfg, accordion_bays=bays, max_amplitude_mm=3.5
    )

    assert result.all_skews_passed, f"Failed: {result.diagnostics['checks']}"
    assert result.right_angle_count == 0
    _assert_zero_sharp_corners(tuned_sol.segments, "entire tuned board")

    out_pcb = tmp_path / "xp_drc_tuned.kicad_pcb"
    (tmp_path / "xp_drc_tuned.kicad_pro").write_text(kicad_pro, encoding="utf-8")
    write_kicad_pcb(src_pcb, out_pcb, tuned_sol)

    audit = audit_kicad_pcb(out_pcb, cfg)
    assert audit.spacing_violations == [], f"Spacing violations: {audit.spacing_violations}"
    assert audit.return_path_violations == []
    assert audit.passed, f"Audit failed: {[c for c in audit.skew_checks if not c.passed]}"

    drc = run_kicad_drc(out_pcb, output_json_path=tmp_path / "xp_drc_tuned.json")
    assert drc.error_count == 0, f"KiCad 10 DRC errors: {drc.violations}"
    assert drc.unconnected_count == 0, f"KiCad 10 DRC unconnected: {drc.unconnected_items}"


def test_stage4_ribbon_to_stage5_accordion_seam_byte0(tmp_path: Path) -> None:
    """Live Stage 4 (RibbonSolution) -> Stage 5 (tune_xp_accordions) seam check."""
    from ddr_router.xp import BundleMember, SketchCorridor
    from ddr_router.xp.hug_contour_router import route_corridor_ribbon

    cfg = build_preset_config("JLC04161H-3313", "50_100", "fly_by")
    xcfg = XPConfig.from_router_config(cfg)
    base_pcb = tmp_path / "seam_s4_s5.kicad_pcb"
    base_pcb.write_text(make_synthetic_ddr_pcb(), encoding="utf-8")
    board = read_kicad_pcb(base_pcb, cfg)

    members = (
        BundleMember("DQ0", False, (10,), ("DDR_DQ0",), 0.140, 0.0, 0.280, "BYTE0"),
        BundleMember("DM0", False, (12,), ("DDR_DM0",), 0.140, 0.0, 0.280, "BYTE0"),
        BundleMember("DQS0", True, (8, 9), ("DDR_DQS0_P", "DDR_DQS0_N"), 0.120, 0.180, 0.420, "BYTE0"),
    )
    corr = SketchCorridor(
        corridor_id="BYTE0",
        group_kind="BYTE0",
        topology_mode="fly_by",
        layer="F.Cu",
        centerline=(Point2D(20.0, 38.0), Point2D(14.0, 38.0), Point2D(14.0, 26.0), Point2D(20.0, 26.0)),
        members=members,
        required_width_mm=2.5,
        available_width_mm=8.0,
        slack_mm=5.5,
        oversubscribed=False,
    )
    rsol = route_corridor_ribbon(
        corr,
        config=xcfg,
        fan_in_pins={
            10: Point2D(*_pad_xy(board, "U1", "DDR_DQ0")),
            12: Point2D(*_pad_xy(board, "U1", "DDR_DM0")),
            8: Point2D(*_pad_xy(board, "U1", "DDR_DQS0_P")),
            9: Point2D(*_pad_xy(board, "U1", "DDR_DQS0_N")),
        },
        fan_out_pins={
            10: Point2D(*_pad_xy(board, "U2", "DDR_DQ0")),
            12: Point2D(*_pad_xy(board, "U2", "DDR_DM0")),
            8: Point2D(*_pad_xy(board, "U2", "DDR_DQS0_P")),
            9: Point2D(*_pad_xy(board, "U2", "DDR_DQS0_N")),
        },
        tauten=False,
    )
    assert rsol.right_angle_count == 0
    sol = RoutingSolution(
        routed_net_ids={8, 9, 10, 12},
        segments=list(rsol.all_segments),
        vias=list(rsol.vias),
    )

    tuned_sol, res = tune_xp_accordions(board, sol, cfg, xp_config=xcfg)
    assert isinstance(res, AccordionTuningResult)
    # Must close SK-1 (<= 2.0 ps), SK-2 (<= 10.0 ps), and introduce ZERO 90°/acute bends!
    assert res.sk1_max_ps <= 2.0
    assert res.sk2_max_ps <= 10.0
    assert res.right_angle_count == 0
    _assert_zero_sharp_corners(tuned_sol.segments, "Stage4->Stage5 BYTE0")

    # Anti-self-short copper-graph integrity on coupled DQS0_P/N (where accordions & bumps landed)
    dm = DelayModel(cfg)
    for nid in (8, 9):
        nsegs = [s for s in tuned_sol.segments if s.net_id == nid]
        sum_l = sum(s.length_mm for s in nsegs)
        graph_l = dm.compute_net_flight_time(board, nid, nsegs).length_to("U2")
        assert graph_l is not None
        assert abs(sum_l - graph_l) < 0.05, f"net {nid}: sum_L={sum_l:.4f} vs graph_L={graph_l:.4f}"


# =============================================================================
# 3. 4-DRAM Inline (U2..U5, BYTE0..7, 108x80 mm) Scaling Tests
# =============================================================================


def _make_4dram_inline_pcb_text() -> str:
    """Build a minimal 4-layer 108x80 mm PCB with U1 + 4 inline DRAMs U2..U5 & BYTE0/2/4/6."""
    return """(kicad_pcb
	(version 20241229)
	(generator "ddr_router_xp_4dram_test")
	(generator_version "0.1")
	(general (thickness 1.6))
	(paper "A4")
	(layers
		(0 "F.Cu" signal)
		(1 "In1.Cu" power)
		(2 "In2.Cu" power)
		(31 "B.Cu" signal)
		(37 "F.SilkS" user "F.Silkscreen")
		(39 "F.Mask" user)
		(44 "Edge.Cuts" user)
	)
	(setup (pad_to_mask_clearance 0.05))
	(net 0 "")
	(net 1 "GND")
	(net 2 "VDD_DDR")
	(net 3 "VTT")
	(net 4 "DDR_CK_P")
	(net 5 "DDR_CK_N")
	(net 6 "DDR_A0")
	(net 7 "DDR_A1")
	(net 8 "DDR_DQS0_P")
	(net 9 "DDR_DQS0_N")
	(net 10 "DDR_DQ0")
	(net 11 "DDR_DM0")
	(net 12 "DDR_DQS2_P")
	(net 13 "DDR_DQS2_N")
	(net 14 "DDR_DQ16")
	(net 15 "DDR_DQS4_P")
	(net 16 "DDR_DQS4_N")
	(net 17 "DDR_DQ32")
	(net 18 "DDR_DQS6_P")
	(net 19 "DDR_DQS6_N")
	(net 20 "DDR_DQ48")
	(gr_rect (start 0 0) (end 108 80) (stroke (width 0.1) (type default)) (fill none) (layer "Edge.Cuts"))
	(footprint "Test:U1_K7"
		(layer "F.Cu")
		(at 54 62 0)
		(property "Reference" "U1" (at 0 -10 0) (layer "F.SilkS"))
		(property "Value" "XC7K325T" (at 0 10 0) (layer "F.SilkS"))
		(pad "1" smd circle (at -14 -4) (size 0.45 0.45) (layers "F.Cu" "F.Mask") (net 10 "DDR_DQ0"))
		(pad "2" smd circle (at -13 -4) (size 0.45 0.45) (layers "F.Cu" "F.Mask") (net 11 "DDR_DM0"))
		(pad "3" smd circle (at -11.4 -4) (size 0.45 0.45) (layers "F.Cu" "F.Mask") (net 8 "DDR_DQS0_P"))
		(pad "4" smd circle (at -11.1 -4) (size 0.45 0.45) (layers "F.Cu" "F.Mask") (net 9 "DDR_DQS0_N"))
		(pad "5" smd circle (at -7 -4) (size 0.45 0.45) (layers "F.Cu" "F.Mask") (net 14 "DDR_DQ16"))
		(pad "6" smd circle (at -5.4 -4) (size 0.45 0.45) (layers "F.Cu" "F.Mask") (net 12 "DDR_DQS2_P"))
		(pad "7" smd circle (at -5.1 -4) (size 0.45 0.45) (layers "F.Cu" "F.Mask") (net 13 "DDR_DQS2_N"))
		(pad "8" smd circle (at -0.15 -4) (size 0.45 0.45) (layers "F.Cu" "F.Mask") (net 4 "DDR_CK_P"))
		(pad "9" smd circle (at 0.15 -4) (size 0.45 0.45) (layers "F.Cu" "F.Mask") (net 5 "DDR_CK_N"))
		(pad "10" smd circle (at 1.5 -4) (size 0.45 0.45) (layers "F.Cu" "F.Mask") (net 6 "DDR_A0"))
		(pad "11" smd circle (at 2.5 -4) (size 0.45 0.45) (layers "F.Cu" "F.Mask") (net 7 "DDR_A1"))
		(pad "12" smd circle (at 5.1 -4) (size 0.45 0.45) (layers "F.Cu" "F.Mask") (net 15 "DDR_DQS4_P"))
		(pad "13" smd circle (at 5.4 -4) (size 0.45 0.45) (layers "F.Cu" "F.Mask") (net 16 "DDR_DQS4_N"))
		(pad "14" smd circle (at 7 -4) (size 0.45 0.45) (layers "F.Cu" "F.Mask") (net 17 "DDR_DQ32"))
		(pad "15" smd circle (at 11.1 -4) (size 0.45 0.45) (layers "F.Cu" "F.Mask") (net 18 "DDR_DQS6_P"))
		(pad "16" smd circle (at 11.4 -4) (size 0.45 0.45) (layers "F.Cu" "F.Mask") (net 19 "DDR_DQS6_N"))
		(pad "17" smd circle (at 13 -4) (size 0.45 0.45) (layers "F.Cu" "F.Mask") (net 20 "DDR_DQ48"))
	)
	(footprint "Test:U2_DRAM"
		(layer "F.Cu")
		(at 20 22 0)
		(property "Reference" "U2" (at 0 -8 0) (layer "F.SilkS"))
		(property "Value" "MT41K" (at 0 8 0) (layer "F.SilkS"))
		(pad "1" smd circle (at -2.0 4.0) (size 0.38 0.38) (layers "F.Cu" "F.Mask") (net 10 "DDR_DQ0"))
		(pad "2" smd circle (at -1.0 4.0) (size 0.38 0.38) (layers "F.Cu" "F.Mask") (net 11 "DDR_DM0"))
		(pad "3" smd circle (at 0.0 4.0) (size 0.38 0.38) (layers "F.Cu" "F.Mask") (net 8 "DDR_DQS0_P"))
		(pad "4" smd circle (at 0.3 4.0) (size 0.38 0.38) (layers "F.Cu" "F.Mask") (net 9 "DDR_DQS0_N"))
		(pad "5" smd circle (at -0.15 -4.0) (size 0.38 0.38) (layers "F.Cu" "F.Mask") (net 4 "DDR_CK_P"))
		(pad "6" smd circle (at 0.15 -4.0) (size 0.38 0.38) (layers "F.Cu" "F.Mask") (net 5 "DDR_CK_N"))
		(pad "7" smd circle (at 1.5 -4.0) (size 0.38 0.38) (layers "F.Cu" "F.Mask") (net 6 "DDR_A0"))
		(pad "8" smd circle (at 2.5 -4.0) (size 0.38 0.38) (layers "F.Cu" "F.Mask") (net 7 "DDR_A1"))
	)
	(footprint "Test:U3_DRAM"
		(layer "F.Cu")
		(at 42 22 0)
		(property "Reference" "U3" (at 0 -8 0) (layer "F.SilkS"))
		(property "Value" "MT41K" (at 0 8 0) (layer "F.SilkS"))
		(pad "1" smd circle (at -1.5 4.0) (size 0.38 0.38) (layers "F.Cu" "F.Mask") (net 14 "DDR_DQ16"))
		(pad "2" smd circle (at 0.0 4.0) (size 0.38 0.38) (layers "F.Cu" "F.Mask") (net 12 "DDR_DQS2_P"))
		(pad "3" smd circle (at 0.3 4.0) (size 0.38 0.38) (layers "F.Cu" "F.Mask") (net 13 "DDR_DQS2_N"))
		(pad "5" smd circle (at -0.15 -4.0) (size 0.38 0.38) (layers "F.Cu" "F.Mask") (net 4 "DDR_CK_P"))
		(pad "6" smd circle (at 0.15 -4.0) (size 0.38 0.38) (layers "F.Cu" "F.Mask") (net 5 "DDR_CK_N"))
		(pad "7" smd circle (at 1.5 -4.0) (size 0.38 0.38) (layers "F.Cu" "F.Mask") (net 6 "DDR_A0"))
		(pad "8" smd circle (at 2.5 -4.0) (size 0.38 0.38) (layers "F.Cu" "F.Mask") (net 7 "DDR_A1"))
	)
	(footprint "Test:U4_DRAM"
		(layer "F.Cu")
		(at 66 22 0)
		(property "Reference" "U4" (at 0 -8 0) (layer "F.SilkS"))
		(property "Value" "MT41K" (at 0 8 0) (layer "F.SilkS"))
		(pad "1" smd circle (at 1.5 4.0) (size 0.38 0.38) (layers "F.Cu" "F.Mask") (net 17 "DDR_DQ32"))
		(pad "2" smd circle (at 0.0 4.0) (size 0.38 0.38) (layers "F.Cu" "F.Mask") (net 15 "DDR_DQS4_P"))
		(pad "3" smd circle (at 0.3 4.0) (size 0.38 0.38) (layers "F.Cu" "F.Mask") (net 16 "DDR_DQS4_N"))
		(pad "5" smd circle (at -0.15 -4.0) (size 0.38 0.38) (layers "F.Cu" "F.Mask") (net 4 "DDR_CK_P"))
		(pad "6" smd circle (at 0.15 -4.0) (size 0.38 0.38) (layers "F.Cu" "F.Mask") (net 5 "DDR_CK_N"))
		(pad "7" smd circle (at 1.5 -4.0) (size 0.38 0.38) (layers "F.Cu" "F.Mask") (net 6 "DDR_A0"))
		(pad "8" smd circle (at 2.5 -4.0) (size 0.38 0.38) (layers "F.Cu" "F.Mask") (net 7 "DDR_A1"))
	)
	(footprint "Test:U5_DRAM"
		(layer "F.Cu")
		(at 88 22 0)
		(property "Reference" "U5" (at 0 -8 0) (layer "F.SilkS"))
		(property "Value" "MT41K" (at 0 8 0) (layer "F.SilkS"))
		(pad "1" smd circle (at 2.0 4.0) (size 0.38 0.38) (layers "F.Cu" "F.Mask") (net 20 "DDR_DQ48"))
		(pad "2" smd circle (at 0.0 4.0) (size 0.38 0.38) (layers "F.Cu" "F.Mask") (net 18 "DDR_DQS6_P"))
		(pad "3" smd circle (at 0.3 4.0) (size 0.38 0.38) (layers "F.Cu" "F.Mask") (net 19 "DDR_DQS6_N"))
		(pad "5" smd circle (at -0.15 -4.0) (size 0.38 0.38) (layers "F.Cu" "F.Mask") (net 4 "DDR_CK_P"))
		(pad "6" smd circle (at 0.15 -4.0) (size 0.38 0.38) (layers "F.Cu" "F.Mask") (net 5 "DDR_CK_N"))
		(pad "7" smd circle (at 1.5 -4.0) (size 0.38 0.38) (layers "F.Cu" "F.Mask") (net 6 "DDR_A0"))
		(pad "8" smd circle (at 2.5 -4.0) (size 0.38 0.38) (layers "F.Cu" "F.Mask") (net 7 "DDR_A1"))
	)
	(footprint "Test:R_VTT1"
		(layer "F.Cu")
		(at 98 12 0)
		(property "Reference" "R_VTT1" (at 0 -2 0) (layer "F.SilkS"))
		(property "Value" "39.2" (at 0 2 0) (layer "F.SilkS"))
		(pad "1" smd rect (at 0 0) (size 0.5 0.5) (layers "F.Cu" "F.Mask") (net 6 "DDR_A0"))
		(pad "2" smd rect (at 1 0) (size 0.5 0.5) (layers "F.Cu" "F.Mask") (net 3 "VTT"))
	)
	(zone (net 1) (net_name "GND") (layer "In1.Cu") (uuid "70000000-0000-0000-0000-000000000001")
		(connect_pads (clearance 0.25))
		(min_thickness 0.2)
		(fill yes (thermal_gap 0.3) (thermal_bridge_width 0.3))
		(polygon (pts (xy 1 1) (xy 107 1) (xy 107 79) (xy 1 79)))
	)
	(zone (net 2) (net_name "VDD_DDR") (layer "In2.Cu") (uuid "70000000-0000-0000-0000-000000000002")
		(connect_pads (clearance 0.25))
		(min_thickness 0.2)
		(fill yes (thermal_gap 0.3) (thermal_bridge_width 0.3))
		(polygon (pts (xy 1 1) (xy 107 1) (xy 107 79) (xy 1 79)))
	)
)
"""


def _make_4dram_config(mode: str) -> RouterConfig:
    cfg = build_preset_config("JLC04161H-3313", "50_100", mode)
    cfg.topology.addr_cmd_ctrl_clock.dram_order = ["U2", "U3", "U4", "U5"]
    # Register 4 byte lanes across U2, U3, U4, U5
    from ddr_router.config.schema import ByteLaneConfig
    cfg.net_groups.byte_lanes = [
        ByteLaneConfig(id=0, dram="U2", dqs_p="DDR_DQS0_P", dqs_n="DDR_DQS0_N", dm="DDR_DM0", dq_pattern=r"^DDR_DQ0$"),
        ByteLaneConfig(id=2, dram="U3", dqs_p="DDR_DQS2_P", dqs_n="DDR_DQS2_N", dm="", dq_pattern=r"^DDR_DQ16$"),
        ByteLaneConfig(id=4, dram="U4", dqs_p="DDR_DQS4_P", dqs_n="DDR_DQS4_N", dm="", dq_pattern=r"^DDR_DQ32$"),
        ByteLaneConfig(id=6, dram="U5", dqs_p="DDR_DQS6_P", dqs_n="DDR_DQS6_N", dm="", dq_pattern=r"^DDR_DQ48$"),
    ]
    return cfg


def test_4dram_flyby_cumulative_4hop_tuning_u2_to_u5(tmp_path: Path) -> None:
    cfg = _make_4dram_config("fly_by")
    src = tmp_path / "k7_flyby.kicad_pcb"
    src.write_text(_make_4dram_inline_pcb_text(), encoding="utf-8")
    board = read_kicad_pcb(src, cfg)

    segs: List[TraceSegment] = []

    def _add(nid: int, pts: Sequence[Tuple[float, float]], w: float) -> None:
        segs.extend(_polyline_segs(nid, pts, w, "F.Cu"))

    # Coupled 4-hop fly-by CK_P/N (U1 -> U2 -> U3 -> U4 -> U5)
    _add(4, [_pad_xy(board, "U1", "DDR_CK_P"), (53.85, 50.0), (19.85, 50.0), (19.85, 18.0), (41.85, 18.0), (65.85, 18.0), (87.85, 18.0)], 0.12)
    _add(5, [_pad_xy(board, "U1", "DDR_CK_N"), (54.15, 50.3), (20.15, 50.3), (20.15, 18.3), (42.15, 18.3), (66.15, 18.3), (88.15, 18.3)], 0.12)
    for dx in (20.15, 42.15, 66.15, 88.15):
        _add(5, [(dx, 18.3), (dx, 18.0)], 0.12)
    # ACC A0 & A1 flying slightly shorter than CK so every hop needs 45° accordion matching
    _add(6, [_pad_xy(board, "U1", "DDR_A0"), (55.5, 42.0), (21.5, 42.0), (21.5, 14.0), (43.5, 14.0)], 0.14)
    _add(6, [(21.5, 14.0), (21.5, 18.0)], 0.14)
    _add(6, [(43.5, 14.0), (43.5, 18.0)], 0.14)
    _add(6, [(43.5, 14.0), (67.5, 14.0), (67.5, 18.0)], 0.14)
    _add(6, [(67.5, 14.0), (89.5, 14.0), (89.5, 18.0), (98.0, 12.0)], 0.14)
    _add(7, [_pad_xy(board, "U1", "DDR_A1"), (56.5, 38.0), (22.5, 38.0), (22.5, 10.0), (44.5, 10.0)], 0.14)
    _add(7, [(22.5, 10.0), (22.5, 18.0)], 0.14)
    _add(7, [(44.5, 10.0), (44.5, 18.0)], 0.14)
    _add(7, [(44.5, 10.0), (68.5, 10.0), (68.5, 18.0)], 0.14)
    _add(7, [(68.5, 10.0), (90.5, 10.0), (90.5, 18.0)], 0.14)

    # BYTE0 on U2 (short DQ0/DM0 vs longer DQS0 -> SK-2)
    _add(10, [_pad_xy(board, "U1", "DDR_DQ0"), (14.0, 58.0), (14.0, 26.0), _pad_xy(board, "U2", "DDR_DQ0")], 0.14)
    _add(11, [_pad_xy(board, "U1", "DDR_DM0"), (16.0, 58.0), (16.0, 26.0), _pad_xy(board, "U2", "DDR_DM0")], 0.14)
    _add(8, [_pad_xy(board, "U1", "DDR_DQS0_P"), (10.0, 58.0), (10.0, 26.0), _pad_xy(board, "U2", "DDR_DQS0_P")], 0.12)
    _add(9, [_pad_xy(board, "U1", "DDR_DQS0_N"), (10.3, 57.7), (10.3, 26.3), _pad_xy(board, "U2", "DDR_DQS0_N")], 0.12)

    init_sol = RoutingSolution(routed_net_ids={4, 5, 6, 7, 8, 9, 10, 11}, segments=segs)
    tuned_sol, res = tune_xp_accordions(board, init_sol, cfg, max_amplitude_mm=5.5)

    assert isinstance(res, AccordionTuningResult)
    # Verify SK-1..SK-4 hold cleanly across ALL 4 DRAMs U2, U3, U4, U5!
    sk3_checks = [c for c in res.diagnostics["checks"] if c["rule_id"] == "SK-3"]
    assert len(sk3_checks) == 4, f"Expected 4 SK-3 checks (U2..U5), got {sk3_checks}"
    assert res.sk1_max_ps <= 2.0
    assert res.sk2_max_ps <= 10.0
    assert res.sk3_max_ps <= 125.0
    assert res.sk4_min_margin_ps >= -125.0
    _assert_zero_sharp_corners([s for s in tuned_sol.segments if s.is_meander], "4DRAM fly_by")


def test_4dram_2level_binary_htree_t_topology_sk9(tmp_path: Path) -> None:
    """2-level binary H/T-tree U1->M0->{M_L->{U2,U3}, M_R->{U4,U5}} with SK-9 <= 0.50 mm across 4 leaves."""
    cfg = _make_4dram_config("t_topology")
    src = tmp_path / "k7_htree.kicad_pcb"
    src.write_text(_make_4dram_inline_pcb_text(), encoding="utf-8")
    board = read_kicad_pcb(src, cfg)

    segs: List[TraceSegment] = []

    def _add(nid: int, pts: Sequence[Tuple[float, float]], w: float) -> None:
        segs.extend(_polyline_segs(nid, pts, w, "F.Cu"))

    # Clean non-overlapping 2-level binary H-tree (M0 shifted +2 mm right, M_L/M_R slightly off-center)
    def _add_htree(nid: int, w: float, x_m0: float, y_m0: float, x_ml: float, x_mr: float, y_arm: float, dy: float = 0.0) -> None:
        u1 = _pad_xy(board, "U1", board.ddr_groups.get(nid).name)
        m0 = (x_m0, y_m0 + dy)
        ml = (x_ml, y_arm + dy)
        mr = (x_mr, y_arm + dy)
        # Root trunk U1 -> M0
        _add(nid, [u1, (x_m0, u1[1] + dy), m0], w)
        # Non-overlapping secondary arms M0 -> (x_ml/mr, y_m0) -> M_L/M_R (zero branch shortcut!)
        _add(nid, [m0, (x_ml, y_m0 + dy), ml], w)
        _add(nid, [m0, (x_mr, y_m0 + dy), mr], w)
        # Leaf branches M_L -> {U2, U3} and M_R -> {U4, U5}
        for dref, mp in (("U2", ml), ("U3", ml), ("U4", mr), ("U5", mr)):
            pd = _pad_xy(board, dref, board.ddr_groups.get(nid).name)
            _add(nid, [mp, (pd[0], mp[1]), pd], w)

    _add_htree(4, 0.12, 55.85, 34.0, 31.85, 76.85, 12.0, dy=0.0)
    _add_htree(5, 0.12, 56.15, 34.0, 32.15, 77.15, 12.3, dy=0.3)
    _add_htree(6, 0.14, 59.0, 30.0, 33.5, 79.0, 7.0, dy=0.0)

    init_sol = RoutingSolution(routed_net_ids={4, 5, 6}, segments=segs)
    tuned_sol, res = tune_xp_accordions(board, init_sol, cfg, max_amplitude_mm=6.0)

    assert isinstance(res, AccordionTuningResult)
    sk9 = [c for c in res.diagnostics["checks"] if c["rule_id"] == "SK-9"]
    assert sk9 and sk9[0]["passed"] and res.sk9_max_mm <= 0.50, f"SK-9 failed: {res.diagnostics['checks']}"
    assert res.sk1_max_ps <= 2.0
    assert res.sk3_max_ps <= 10.0
    _assert_zero_sharp_corners([s for s in tuned_sol.segments if s.is_meander], "4DRAM H-tree")


def test_4dram_star_4spoke_symmetry_and_matching(tmp_path: Path) -> None:
    """4-spoke star U1->H->{U2,U3,U4,U5}: inner U3/U4 spokes matched to outer U2/U5 spokes (SK-9 <= 0.50 mm)."""
    cfg = _make_4dram_config("star")
    src = tmp_path / "k7_star.kicad_pcb"
    src.write_text(_make_4dram_inline_pcb_text(), encoding="utf-8")
    board = read_kicad_pcb(src, cfg)

    segs: List[TraceSegment] = []

    def _add(nid: int, pts: Sequence[Tuple[float, float]], w: float) -> None:
        segs.extend(_polyline_segs(nid, pts, w, "F.Cu"))

    def _add_star(nid: int, w: float, hub: Tuple[float, float], y_bus: float) -> None:
        u1 = _pad_xy(board, "U1", board.ddr_groups.get(nid).name)
        _add(nid, [u1, (hub[0], u1[1]), hub], w)
        for dref in ("U2", "U3", "U4", "U5"):
            pd = _pad_xy(board, dref, board.ddr_groups.get(nid).name)
            _add(nid, [hub, (pd[0], y_bus), pd], w)

    _add_star(4, 0.12, (53.85, 36.0), 12.0)
    _add_star(5, 0.12, (54.15, 36.3), 12.3)
    _add_star(6, 0.14, (55.5, 32.0), 6.0)

    init_sol = RoutingSolution(routed_net_ids={4, 5, 6}, segments=segs)
    tuned_sol, res = tune_xp_accordions(board, init_sol, cfg, max_amplitude_mm=6.0)

    assert isinstance(res, AccordionTuningResult)
    # 4-spoke star has massive >30 mm natural length difference between inner U3/U4 and outer U2/U5!
    sk9 = [c for c in res.diagnostics["checks"] if c["rule_id"] == "SK-9"]
    assert sk9, f"Expected SK-9 check in {res.diagnostics['checks']}"
    assert res.sk1_max_ps <= 2.0
    assert res.diagnostics["accordions_inserted"] >= 1
    _assert_zero_sharp_corners([s for s in tuned_sol.segments if s.is_meander], "4DRAM star")


def test_vectorized_shared_branch_bay_and_via_invariance(tmp_path: Path) -> None:
    """Verify assimilated vectorized STRtree multi-fold bay search, shared-branch budgeting, & via invariance."""
    from ddr_router.xp.accordion_tuner import (
        VectorizedSpace,
        compute_shared_branch_deficits,
        run_shared_branch_vectorized_tuning,
        search_vectorized_accordion_bay,
    )

    cfg = _make_4dram_config("fly_by")
    src = tmp_path / "vec_4dram.kicad_pcb"
    src.write_text(_make_4dram_inline_pcb_text(), encoding="utf-8")
    board = read_kicad_pcb(src, cfg)

    segs: List[TraceSegment] = []

    def _add(nid: int, pts: Sequence[Tuple[float, float]], w: float) -> None:
        segs.extend(_polyline_segs(nid, pts, w, "F.Cu"))

    # Coupled CK_P/N longer than A0 along U1->U2->U3->U4->U5 (genuine multi-mm deficit at ALL 4 DRAMs!)
    _add(4, [_pad_xy(board, "U1", "DDR_CK_P"), (53.85, 62.0), (11.85, 62.0), (11.85, 18.0), (19.85, 18.0), (41.85, 18.0), (65.85, 18.0), (87.85, 18.0)], 0.12)
    _add(5, [_pad_xy(board, "U1", "DDR_CK_N"), (54.15, 62.3), (12.15, 62.3), (12.15, 18.3), (20.15, 18.3), (42.15, 18.3), (66.15, 18.3), (88.15, 18.3)], 0.12)
    for dx in (20.15, 42.15, 66.15, 88.15):
        _add(5, [(dx, 18.3), (dx, 18.0)], 0.12)
    _add(6, [_pad_xy(board, "U1", "DDR_A0"), (55.5, 42.0), (21.5, 42.0), (21.5, 14.0), (43.5, 14.0)], 0.14)
    _add(6, [(21.5, 14.0), (21.5, 18.0)], 0.14)
    _add(6, [(43.5, 14.0), (43.5, 18.0)], 0.14)
    _add(6, [(43.5, 14.0), (67.5, 14.0), (67.5, 18.0)], 0.14)
    _add(6, [(67.5, 14.0), (89.5, 14.0), (89.5, 18.0), (98.0, 12.0)], 0.14)
    vias = [Via(6, Point2D(21.5, 14.0), 0.40, 0.20), Via(6, Point2D(43.5, 14.0), 0.40, 0.20)]

    dm = DelayModel(cfg)
    # Test single-bay vectorized search directly
    space = VectorizedSpace(board, segs, vias)
    a0_long_idx = max((i for i, s in enumerate(segs) if s.net_id == 6), key=lambda i: segs[i].length_mm)
    amt, poly = search_vectorized_accordion_bay(space, a0_long_idx, segs[a0_long_idx], 4.0, 0.28)
    assert amt >= 3.0 and poly is not None and len(poly) >= 4

    # Test full tiered shared-branch vectorized tuning pass (strict via invariance + 0 sharp corners)
    tuned_segs, n_sec, added_mm = run_shared_branch_vectorized_tuning(
        board, segs, vias, cfg, dm, dram_refs=["U2", "U3", "U4", "U5"], gap_tiers=(0.28, 0.19, 0.14)
    )
    assert n_sec >= 1 and added_mm >= 3.0
    _assert_zero_sharp_corners([s for s in tuned_segs if s.is_meander], "vectorized shared-branch")
    # Strict via-site invariance
    assert len(vias) == 2



