"""Unit and integration tests for the 2D Laplace PDE EM solver and MTL analyzer."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from shapely.geometry import Polygon

from ddr_router.eval.em_solver import (
    EPS0,
    MU0,
    build_cross_section,
    em_delay_ps_per_mm,
    em_impedance_ohm,
    em_phase_velocity_mm_per_ns,
    em_via_delay_ps,
    evaluate_em,
    evaluate_em_crosstalk_impedance,
    get_em_lut,
    solve_2d_laplace_fvm,
    solve_mtl_modal,
)
from ddr_router.eval.types import EmCrosstalkImpedanceMetrics
from ddr_router.io.kicad_reader import read_kicad_pcb
from ddr_router.model.board import BoardModel, NetInfo, Zone
from ddr_router.model.geometry import Point2D, TraceSegment
from ddr_router.model.netlist import DDRNetGroups, NetSpec, SignalClass

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_maxwell_matrices_spd_symmetric_and_vacuum_identity() -> None:
    xsec = build_cross_section("JLC04161H-3313", "F.Cu")
    conds = [(-0.42, -0.28), (-0.07, 0.07), (0.28, 0.42)]
    sol = solve_2d_laplace_fvm(conds, xsec, fine_mm=0.006, ratio=1.28)

    assert sol.C.shape == (3, 3)
    assert sol.L.shape == (3, 3)
    # Symmetry to machine precision
    assert np.allclose(sol.C, sol.C.T, rtol=0.0, atol=1e-13 * np.max(np.abs(sol.C)))
    assert np.allclose(sol.L, sol.L.T, rtol=0.0, atol=1e-13 * np.max(np.abs(sol.L)))
    # Strictly positive definite
    assert np.all(np.linalg.eigvalsh(sol.C) > 0.0)
    assert np.all(np.linalg.eigvalsh(sol.L) > 0.0)
    # Physical sign of mutual coupling
    assert sol.C[0, 1] < 0.0 and sol.C[1, 2] < 0.0
    assert sol.L[0, 1] > 0.0 and sol.L[1, 2] > 0.0
    # Exact L * C0 == mu0 * eps0 * I
    prod = sol.L @ sol.C0
    target = (MU0 * EPS0) * np.eye(3)
    assert np.allclose(prod, target, rtol=1e-11, atol=1e-28)


def test_stackup_physical_impedance_targets() -> None:
    x3313 = build_cross_section("JLC04161H-3313", "F.Cu")
    sol_se_3313 = solve_2d_laplace_fvm([(-0.070, 0.070)], x3313, fine_mm=0.004)
    z0_3313 = math.sqrt(float(sol_se_3313.L[0, 0] / sol_se_3313.C[0, 0]))
    dly_3313 = 1e9 * math.sqrt(float(sol_se_3313.L[0, 0] * sol_se_3313.C[0, 0]))
    assert 45.0 <= z0_3313 <= 55.0
    assert 5.5 <= dly_3313 <= 6.5

    sol_dp_3313 = solve_2d_laplace_fvm([(-0.210, -0.090), (0.090, 0.210)], x3313, fine_mm=0.005)
    c_o = float(sol_dp_3313.C[0, 0] - sol_dp_3313.C[0, 1])
    l_o = float(sol_dp_3313.L[0, 0] - sol_dp_3313.L[0, 1])
    zdiff_3313 = 2.0 * math.sqrt(l_o / c_o)
    assert 90.0 <= zdiff_3313 <= 110.0

    x7628 = build_cross_section("JLC04161H-7628", "F.Cu")
    sol_se_7628 = solve_2d_laplace_fvm([(-0.170, 0.170)], x7628, fine_mm=0.005)
    z0_7628 = math.sqrt(float(sol_se_7628.L[0, 0] / sol_se_7628.C[0, 0]))
    assert 45.0 <= z0_7628 <= 55.0

    sol_dp_7628 = solve_2d_laplace_fvm([(-0.290, -0.090), (0.090, 0.290)], x7628, fine_mm=0.006)
    c_o7 = float(sol_dp_7628.C[0, 0] - sol_dp_7628.C[0, 1])
    l_o7 = float(sol_dp_7628.L[0, 0] - sol_dp_7628.L[0, 1])
    zdiff_7628 = 2.0 * math.sqrt(l_o7 / c_o7)
    assert 90.0 <= zdiff_7628 <= 110.0

    # Inner layer In2.Cu over thick core must exhibit much higher impedance than F.Cu microstrip
    x_in2 = build_cross_section("JLC04161H-3313", "In2.Cu")
    sol_in2 = solve_2d_laplace_fvm([(-0.070, 0.070)], x_in2, fine_mm=0.008)
    z0_in2 = math.sqrt(float(sol_in2.L[0, 0] / sol_in2.C[0, 0]))
    assert z0_in2 > 95.0


def test_mesh_convergence() -> None:
    xsec = build_cross_section("JLC04161H-3313", "F.Cu")
    coarse = solve_2d_laplace_fvm([(-0.070, 0.070)], xsec, fine_mm=0.006, ratio=1.26)
    fine = solve_2d_laplace_fvm([(-0.070, 0.070)], xsec, fine_mm=0.003, ratio=1.20)
    zc = math.sqrt(float(coarse.L[0, 0] / coarse.C[0, 0]))
    zf = math.sqrt(float(fine.L[0, 0] / fine.C[0, 0]))
    dc = 1e9 * math.sqrt(float(coarse.L[0, 0] * coarse.C[0, 0]))
    df = 1e9 * math.sqrt(float(fine.L[0, 0] * fine.C[0, 0]))
    assert abs(zf - zc) / zf < 0.015
    assert abs(df - dc) / df < 0.005


def test_monotonic_coupling_and_crosstalk_vs_spacing() -> None:
    xsec = build_cross_section("JLC04161H-3313", "F.Cu")
    w = 0.140
    spacings = [0.09, 0.14, 0.22, 0.35, 0.60, 1.00]
    cm_ratios = []
    lm_ratios = []
    next_vals = []
    fext_vals = []
    s31_vals = []
    zdiff_vals = []

    for s in spacings:
        sol = solve_2d_laplace_fvm(
            [(-0.5 * s - w, -0.5 * s), (0.5 * s, 0.5 * s + w)], xsec, fine_mm=0.0055
        )
        cm_ratios.append(-float(sol.C[0, 1] / sol.C[0, 0]))
        lm_ratios.append(float(sol.L[0, 1] / sol.L[0, 0]))
        c_o = float(sol.C[0, 0] - sol.C[0, 1])
        l_o = float(sol.L[0, 0] - sol.L[0, 1])
        zdiff_vals.append(2.0 * math.sqrt(l_o / c_o))
        mtl = solve_mtl_modal(sol.C, sol.L, length_m=0.015, victim_idx=1, z_term_ohm=50.0)
        next_vals.append(mtl.next_peak_mv)
        fext_vals.append(mtl.fext_peak_mv)
        s31_vals.append(mtl.s31_800mhz_db)

    for a, b in zip(cm_ratios, cm_ratios[1:]):
        assert b < a
    for a, b in zip(lm_ratios, lm_ratios[1:]):
        assert b < a
    for a, b in zip(next_vals, next_vals[1:]):
        assert b < a
    for a, b in zip(s31_vals, s31_vals[1:]):
        assert b < a
    for a, b in zip(zdiff_vals, zdiff_vals[1:]):
        assert b > a
    # FEXT decays monotonically past the tight-coupling peak (s >= 0.14 mm)
    for a, b in zip(fext_vals[1:], fext_vals[2:]):
        assert b < a


def test_homogeneous_zero_fext_and_multi_aggressor_and_matched_s21() -> None:
    # Homogeneous vacuum: identical even/odd phase velocities -> FEXT vanishes!
    x_vac = build_cross_section("JLC04161H-3313", "F.Cu")
    x_vac_hom = type(x_vac)(
        **{**x_vac.__dict__, "er_sub": 1.0, "er_sm": 1.0, "t_sm_mm": 0.0}
    )
    sol_hom = solve_2d_laplace_fvm([(-0.22, -0.08), (0.08, 0.22)], x_vac_hom, fine_mm=0.006)
    z0_hom = math.sqrt(float(sol_hom.L[0, 0] / sol_hom.C[0, 0]))
    ze_h = math.sqrt(float((sol_hom.L[0, 0] + sol_hom.L[0, 1]) / (sol_hom.C[0, 0] + sol_hom.C[0, 1])))
    zo_h = math.sqrt(float((sol_hom.L[0, 0] - sol_hom.L[0, 1]) / (sol_hom.C[0, 0] - sol_hom.C[0, 1])))
    z_match = math.sqrt(ze_h * zo_h)
    mtl_hom = solve_mtl_modal(
        sol_hom.C, sol_hom.L, length_m=0.030, victim_idx=1, z_term_ohm=z_match
    )
    assert mtl_hom.fext_peak_mv < 0.05
    # Saturated long-line NEXT matches exact modal formula
    kb_exact = (math.sqrt(ze_h) - math.sqrt(zo_h)) / (math.sqrt(ze_h) + math.sqrt(zo_h))
    expected_next_mv = kb_exact * 1350.0
    assert abs(mtl_hom.next_peak_mv - expected_next_mv) / expected_next_mv < 0.10
    assert z0_hom > 70.0

    # Single-conductor lossless matched line: |S21| == 1.0
    sol_1 = solve_2d_laplace_fvm([(-0.07, 0.07)], build_cross_section("JLC04161H-3313", "F.Cu"))
    z0_1 = math.sqrt(float(sol_1.L[0, 0] / sol_1.C[0, 0]))
    mtl_1 = solve_mtl_modal(sol_1.C, sol_1.L, length_m=0.020, z_term_ohm=z0_1)
    assert abs(abs(mtl_1.s_fe_800mhz[0, 0]) - 1.0) < 1e-12

    # 3-conductor multi-aggressor worst-case NEXT >= single-aggressor NEXT
    sol_3 = solve_2d_laplace_fvm(
        [(-0.35, -0.21), (-0.07, 0.07), (0.21, 0.35)],
        build_cross_section("JLC04161H-3313", "F.Cu"),
        fine_mm=0.006,
    )
    mtl_3 = solve_mtl_modal(sol_3.C, sol_3.L, length_m=0.015, victim_idx=1, z_term_ohm=50.0)
    assert mtl_3.multi_agg_next_peak_mv > mtl_3.next_peak_mv * 1.5


def test_lut_interpolation_matches_direct_pde_and_helpers() -> None:
    lut = get_em_lut("JLC04161H-3313", "F.Cu")
    # Regression guard for tiny C (1e-10 F/m) / L (1e-7 H/m) interpolation scaling
    c_int, l_int = lut.pair_cl_matrices(0.140, 0.160)
    sol_dir = solve_2d_laplace_fvm(
        [(-0.220, -0.080), (0.080, 0.220)], lut.xsec, fine_mm=0.0055, ratio=1.28
    )
    assert np.allclose(c_int, sol_dir.C, rtol=0.02)
    assert np.allclose(l_int, sol_dir.L, rtol=0.02)

    dly_se = em_delay_ps_per_mm(0.140, "F.Cu", "JLC04161H-3313")
    dly_diff = em_delay_ps_per_mm(0.120, "F.Cu", "JLC04161H-3313", is_diff=True, gap_mm=0.180)
    vp_se = em_phase_velocity_mm_per_ns(0.140, "F.Cu", "JLC04161H-3313")
    assert 5.5 <= dly_se <= 6.5
    assert 5.3 <= dly_diff < dly_se  # odd mode travels faster than SE in microstrip
    assert abs(vp_se * dly_se - 1000.0) < 1e-6
    assert 45.0 <= em_impedance_ohm(0.140, "F.Cu", "JLC04161H-3313") <= 55.0
    assert 90.0 <= em_impedance_ohm(0.120, "F.Cu", "JLC04161H-3313", is_diff=True, gap_mm=0.180) <= 110.0
    assert 8.0 <= em_via_delay_ps(1.60, "JLC04161H-3313") <= 13.0


def test_synthetic_ref_plane_void_and_accordion_pushout() -> None:
    groups = DDRNetGroups(
        specs_by_id={
            1: NetSpec(net_id=1, name="DDR_DQ0", signal_class=SignalClass.DDR_DQ, group_id="BYTE0")
        }
    )
    board = BoardModel(
        nets={1: NetInfo(1, "DDR_DQ0"), 2: NetInfo(2, "GND")},
        ddr_groups=groups,
        segments=[
            # Runs from x=0..10 at y=5, crosses void x=[4, 6]
            TraceSegment(1, "F.Cu", Point2D(0.0, 5.0), Point2D(10.0, 5.0), 0.140),
            # Anti-parallel same-net meander leg gap=0.16 mm (center delta = 0.30 mm)
            TraceSegment(1, "F.Cu", Point2D(0.0, 5.30), Point2D(10.0, 5.30), 0.140),
        ],
        zones=[
            Zone(2, "GND", "In1.Cu", Polygon([(0, 0), (4, 0), (4, 10), (0, 10)])),
            Zone(2, "GND", "In1.Cu", Polygon([(6, 0), (10, 0), (10, 10), (6, 10)])),
        ],
    )
    res = evaluate_em(board, stackup="JLC04161H-3313")
    assert res.ref_plane_void_crossings == 2
    assert abs(res.ref_plane_void_length_mm - 4.0) < 0.05
    assert abs(res.ref_plane_coverage_pct - 80.0) < 0.5
    assert res.accordion_self_coupled_length_mm == pytest.approx(10.0, abs=0.05)
    assert res.accordion_delay_pushout_ps > 1.0
    assert res.accordion_impedance_drop_ohm > 2.0


def test_real_boards_integration_and_speed() -> None:
    flyby = REPO_ROOT / "examples" / "zynq7020_ddr3_routed_flyby.kicad_pcb"
    flyby_7628 = REPO_ROOT / "examples" / "zynq7020_ddr3_routed_flyby_7628.kicad_pcb"
    baseline = REPO_ROOT / "baseline" / "zynq7020_ddr3_baseline.kicad_pcb"

    # Warm LUTs first
    get_em_lut("JLC04161H-3313", "F.Cu")
    get_em_lut("JLC04161H-7628", "F.Cu")

    r_fb = evaluate_em(read_kicad_pcb(flyby), stackup="JLC04161H-3313")
    assert r_fb.runtime_s < 1.5
    assert r_fb.se_z0_in_10pct_len_pct > 60.0
    assert r_fb.worst_next_mv > 10.0
    assert r_fb.worst_fext_mv > 5.0
    assert -40.0 < r_fb.worst_s31_800mhz_db < -10.0
    assert r_fb.multi_agg_worst_next_mv >= r_fb.worst_next_mv
    assert r_fb.ref_plane_coverage_pct > 90.0
    assert r_fb.inner_layer_hs_length_mm == 0.0

    r_7628 = evaluate_em(read_kicad_pcb(flyby_7628), stackup="JLC04161H-7628")
    assert r_7628.runtime_s < 2.0
    assert r_7628.worst_next_mv > r_fb.worst_next_mv

    r_base = evaluate_em(read_kicad_pcb(baseline), stackup="JLC04161H-3313")
    assert r_base.inner_layer_hs_length_mm > 300.0
    assert r_base.se_z0_max_ohm > 100.0
    assert r_base.accordion_delay_pushout_ps > 10.0


def test_frozen_contract_entry_point_and_roundtrip() -> None:
    flyby = REPO_ROOT / "examples" / "zynq7020_ddr3_routed_flyby.kicad_pcb"
    codex_fb = REPO_ROOT / "baseline_codex" / "results" / "flyby_tuned.kicad_pcb"

    m_fb = evaluate_em_crosstalk_impedance(flyby, stackup="JLC04161H-3313")
    assert isinstance(m_fb, EmCrosstalkImpedanceMetrics)
    assert 0.0 <= m_fb.em_si_score_100 <= 100.0
    assert m_fb.total_coupled_parallel_mm > 0.0
    assert m_fb.coupled_pair_count > 50
    assert m_fb.se_within_10pct_length_pct > 60.0
    assert m_fb.worst_pair_next_mv > 0.0
    assert m_fb.worst_victim_multi_next_mv >= m_fb.worst_pair_next_mv
    roundtrip = EmCrosstalkImpedanceMetrics.from_dict(m_fb.to_dict())
    assert roundtrip == m_fb

    if codex_fb.exists():
        m_cx = evaluate_em_crosstalk_impedance(codex_fb, stackup="JLC04161H-3313")
        assert 0.0 <= m_cx.em_si_score_100 <= 100.0
        assert m_cx.se_within_10pct_length_pct > 80.0


def test_em_cross_section_plot_exists() -> None:
    png = REPO_ROOT / "benchmarks" / "eval_plots" / "em_cross_section_fields.png"
    assert png.exists()
    assert png.stat().st_size > 50_000
