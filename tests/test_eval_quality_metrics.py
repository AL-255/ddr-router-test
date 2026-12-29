"""Unit and integration tests for `ddr_router.eval.quality_metrics`."""

from __future__ import annotations

import os
import shutil
import tempfile
from dataclasses import replace
from pathlib import Path

import pytest

from ddr_router.config import build_preset_config
from ddr_router.eval.catalog import get_board
from ddr_router.eval.quality_metrics import (
    DEFAULT_DRC_CACHE_DIR,
    _build_em_net_graph,
    _count_dangling_stubs,
    _MemoizedEmDelay,
    _shortest_path_delay_len,
    compute_pareto_frontier,
    compute_routing_quality_score_100,
    evaluate_routing_quality,
    run_cached_kicad_drc,
)
from ddr_router.eval.types import (
    BoardEvaluationResult,
    BoardSpec,
    EmCrosstalkImpedanceMetrics,
    OutlinePolygon,
    PlacementDensityMetrics,
    RoutingDensityMetrics,
    RoutingQualityMetrics,
)
from ddr_router.io.kicad_reader import read_kicad_pcb
from ddr_router.model.board import BoardModel, Footprint, NetInfo, Pad
from ddr_router.model.geometry import Point2D, TraceSegment, Via
from ddr_router.model.netlist import (
    ByteLaneSpec,
    DDRNetGroups,
    DiffPairSpec,
    NetSpec,
    SignalClass,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
ZYNQ_FLYBY_PCB = REPO_ROOT / "examples" / "zynq7020_ddr3_routed_flyby.kicad_pcb"
ZYNQ_BASELINE_PCB = REPO_ROOT / "baseline" / "zynq7020_ddr3_baseline.kicad_pcb"
ZYNQ_LEGACY_ORIG_PCB = (
    REPO_ROOT / "examples" / "legacy_v1" / "zynq7020_ddr3_v1_flyby_orig.kicad_pcb"
)
KINTEX_STAR_PCB = REPO_ROOT / "examples" / "kintex7_7k325t_4x_ddr3_routed_star.kicad_pcb"


def _make_dummy_result(
    board_id: str,
    *,
    pd_score: float,
    rd_score: float,
    rq_score: float,
    em_score: float,
    next_pct: float,
    vias: int,
    sk1_ps: float,
) -> BoardEvaluationResult:
    outline = OutlinePolygon(
        kind="aabb", area_mm2=100.0, perimeter_mm=40.0, vertex_count=4, width_mm=10.0, height_mm=10.0
    )
    spec = BoardSpec(
        board_id=board_id,
        task="zynq7020",
        tier="test",
        topology="fly_by",
        stackup="JLC04161H-3313",
        pcb_path=f"C:/fake/{board_id}.kicad_pcb",
        pro_path=None,
    )
    pd = PlacementDensityMetrics(
        board_area_mm2=4608.0,
        board_width_mm=72.0,
        board_height_mm=64.0,
        footprint_count=55,
        fcu_footprint_count=55,
        bcu_footprint_count=0,
        component_courtyard_area_fcu_mm2=500.0,
        component_courtyard_area_bcu_mm2=0.0,
        component_courtyard_area_total_mm2=500.0,
        component_projected_footprint_area_mm2=500.0,
        board_placement_density_pct=10.8,
        projected_placement_density_pct=10.8,
        placement_hull_area_mm2=1000.0,
        placement_hull_density_pct=50.0,
        placement_bbox_area_mm2=1200.0,
        placement_bbox_density_pct=41.7,
        active_pin_count=200,
        active_pin_density_per_cm2=4.34,
        ctrl_to_dram_min_gap_mm=5.0,
        dram_c2c_pitch_mm=26.0,
        courtyard_overlap_mm2=0.0,
        courtyard_overlap_pairs=0,
        placement_density_score_100=pd_score,
    )
    rd = RoutingDensityMetrics(
        hs_net_count=71,
        board_area_mm2=4608.0,
        routing_aabb_area_mm2=1000.0,
        routing_aabb_width_mm=40.0,
        routing_aabb_height_mm=25.0,
        routing_aabb_perimeter_mm=130.0,
        routing_hull_area_mm2=900.0,
        routing_hull_perimeter_mm=120.0,
        routing_hull_vertices=12,
        routing_alpha_area_mm2=700.0,
        routing_alpha_perimeter_mm=140.0,
        routing_alpha_vertices=40,
        routing_alpha_components=1,
        routing_board_utilization_pct=15.2,
        routing_compactness_vs_components_pct=70.0,
        total_hs_wirelength_mm=1500.0,
        wirelength_per_alpha_area_mm_per_mm2=2.14,
        wirelength_per_hull_area_mm_per_mm2=1.67,
        outer_copper_fill_pct=15.0,
        fcu_copper_fill_pct=18.0,
        bcu_copper_fill_pct=12.0,
        fcu_share_pct=60.0,
        bcu_share_pct=40.0,
        inner_layer_hs_length_mm=0.0,
        octile_lower_bound_mm=1200.0,
        octile_detour_ratio=1.25,
        routing_density_score_100=rd_score,
        aabb_outline=outline,
        hull_outline=outline,
        alpha_outline=outline,
    )
    rq = RoutingQualityMetrics(
        drc_ran=True,
        drc_clean=True,
        drc_errors=0,
        drc_unconnected=0,
        drc_warnings=10,
        drc_as_saved_errors=0,
        drc_as_saved_unconnected=0,
        drc_refilled_errors=0,
        hs_nets_expected=71,
        hs_nets_routed=71,
        paths_expected=125,
        paths_found=125,
        connectivity_complete=True,
        g6_parity_max_delta_mm=0.0,
        g6_parity_pass=True,
        same_net_min_clearance_mm=0.25,
        stub_count=0,
        total_stub_length_mm=0.0,
        max_stub_length_mm=0.0,
        sk1_worst_diff_pair_ps=sk1_ps,
        sk1_rms_diff_pair_ps=sk1_ps * 0.5,
        sk1_pass_count=6,
        sk1_total_pairs=6,
        sk1_pass=sk1_ps <= 2.0,
        sk2_worst_byte_dq_dqs_ps=5.0,
        sk2_rms_byte_dq_dqs_ps=2.5,
        sk2_pass_count=36,
        sk2_total_signals=36,
        sk2_pass=True,
        sk3_worst_dqs_ck_ps=120.0,
        sk3_write_leveling_pass=True,
        sk4_worst_acc_ck_ps=10.0,
        sk4_rms_acc_ck_ps=5.0,
        sk4_pass_count=48,
        sk4_total_paths=48,
        sk4_pass=True,
        sk9_min_diff_coupled_pct=90.0,
        sk9_mean_diff_coupled_pct=95.0,
        sk9_pass=True,
        total_hs_vias=vias,
        max_vias_per_net=4,
        mean_vias_per_net=round(vias / 71.0, 2),
        layer_transitions_total=vias,
        return_path_coverage_pct=100.0,
        inner_plane_hs_mm=0.0,
        inner_plane_hs_segs=0,
        bend_obtuse_pct=100.0,
        bend_90_count=0,
        bend_acute_count=0,
        clearance_3w_pct=95.0,
        nominal_width_pct=95.0,
        routing_quality_score_100=rq_score,
        pareto_optimal=False,
    )
    em = EmCrosstalkImpedanceMetrics(
        stackup="JLC04161H-3313",
        vddq_mv=1350.0,
        rise_time_ps=150.0,
        eval_freq_mhz=800.0,
        se_target_z0_ohm=50.0,
        se_nominal_z0_ohm=50.0,
        se_mean_z0_ohm=50.0,
        se_min_z0_ohm=49.0,
        se_max_z0_ohm=51.0,
        se_rms_error_ohm=0.5,
        se_worst_error_pct=2.0,
        se_within_10pct_length_pct=99.0,
        diff_target_zdiff_ohm=100.0,
        diff_nominal_zdiff_ohm=100.0,
        diff_mean_zdiff_ohm=100.0,
        diff_min_zdiff_ohm=98.0,
        diff_max_zdiff_ohm=102.0,
        diff_rms_error_ohm=1.0,
        diff_worst_error_pct=2.0,
        diff_within_10pct_length_pct=99.0,
        overall_impedance_within_10pct_pct=99.0,
        nominal_se_vp_mm_per_ns=165.0,
        nominal_se_delay_ps_per_mm=6.06,
        nominal_diff_odd_vp_mm_per_ns=170.0,
        nominal_diff_odd_delay_ps_per_mm=5.88,
        coupled_pair_count=10,
        total_coupled_parallel_mm=20.0,
        worst_pair_next_mv=next_pct * 13.5,
        worst_pair_next_pct=next_pct,
        worst_pair_fext_mv=next_pct * 6.0,
        worst_pair_fext_pct=next_pct * 0.45,
        worst_victim_multi_next_mv=next_pct * 13.5,
        worst_victim_multi_next_pct=next_pct,
        worst_victim_multi_fext_mv=next_pct * 6.0,
        worst_victim_multi_fext_pct=next_pct * 0.45,
        rms_victim_next_pct=next_pct * 0.5,
        worst_victim_net="DDR_DQ0",
        worst_aggressor_net="DDR_DQ1",
        worst_s31_800mhz_db=-26.0,
        worst_s41_800mhz_db=-32.0,
        ref_plane_void_crossing_count=0,
        ref_plane_void_crossing_mm=0.0,
        ref_plane_coverage_pct=100.0,
        accordion_coupled_segments=0,
        accordion_coupled_length_mm=0.0,
        accordion_worst_delay_pushout_ps=0.0,
        accordion_worst_z0_shift_ohm=0.0,
        em_si_score_100=em_score,
    )
    return BoardEvaluationResult(
        spec=spec,
        placement_density=pd,
        routing_density=rd,
        routing_quality=rq,
        em_crosstalk_impedance=em,
        placement_density_score_100=pd_score,
        routing_density_score_100=rd_score,
        routing_quality_score_100=rq_score,
        em_si_score_100=em_score,
        composite_score_100=0.25 * (pd_score + rd_score + rq_score + em_score),
    )


def _synthetic_board_with_stub_and_via() -> BoardModel:
    """Create a tiny synthetic 2-net board with a via transition and a 2.5mm dangling stub."""
    groups = DDRNetGroups()
    s1 = NetSpec(1, "DDR_DQS0_P", SignalClass.DDR_DQS, "BYTE0", byte_lane_id=0, diff_pair_name="DQS0", diff_polarity="P", diff_partner_net_id=2)
    s2 = NetSpec(2, "DDR_DQS0_N", SignalClass.DDR_DQS, "BYTE0", byte_lane_id=0, diff_pair_name="DQS0", diff_polarity="N", diff_partner_net_id=1)
    groups.specs_by_id[1] = s1
    groups.specs_by_id[2] = s2
    groups.specs_by_name["DDR_DQS0_P"] = s1
    groups.specs_by_name["DDR_DQS0_N"] = s2
    groups.byte_lanes[0] = ByteLaneSpec(
        lane_id=0,
        dram_ref="U2",
        dqs_pair=DiffPairSpec("DQS0", SignalClass.DDR_DQS, 1, 2, "DDR_DQS0_P", "DDR_DQS0_N", "BYTE0", byte_lane_id=0),
        dm_net_id=None,
    )

    u1 = Footprint(
        reference="U1",
        value="FPGA",
        library_id="BGA",
        layer="F.Cu",
        pos=Point2D(0.0, 0.0),
        rotation_deg=0.0,
        pads=[
            Pad("U1", "A1", "smd", "circle", Point2D(0.0, 0.0), Point2D(0.0, 0.0), (0.4, 0.4), 0.0, ("F.Cu",), 1, "DDR_DQS0_P"),
            Pad("U1", "A2", "smd", "circle", Point2D(0.0, 2.0), Point2D(0.0, 2.0), (0.4, 0.4), 0.0, ("F.Cu",), 2, "DDR_DQS0_N"),
        ],
    )
    u2 = Footprint(
        reference="U2",
        value="DRAM",
        library_id="FBGA",
        layer="F.Cu",
        pos=Point2D(10.0, 0.0),
        rotation_deg=0.0,
        pads=[
            Pad("U2", "B1", "smd", "circle", Point2D(10.0, 0.0), Point2D(0.0, 0.0), (0.5, 0.5), 0.0, ("F.Cu",), 1, "DDR_DQS0_P"),
            Pad("U2", "B2", "smd", "circle", Point2D(10.0, 2.0), Point2D(0.0, 2.0), (0.5, 0.5), 0.0, ("B.Cu",), 2, "DDR_DQS0_N"),
        ],
    )

    segs = [
        # Net 1: 10.0 mm straight F.Cu + a 2.5 mm dangling stub at x=5.0
        TraceSegment(1, "F.Cu", Point2D(0.0, 0.0), Point2D(5.0, 0.0), 0.120),
        TraceSegment(1, "F.Cu", Point2D(5.0, 0.0), Point2D(10.0, 0.0), 0.120),
        TraceSegment(1, "F.Cu", Point2D(5.0, 0.0), Point2D(5.0, -2.5), 0.120),
        # Net 2: 5.0 mm on F.Cu + via at (5,2) + 5.0 mm on B.Cu
        TraceSegment(2, "F.Cu", Point2D(0.0, 2.0), Point2D(5.0, 2.0), 0.120),
        TraceSegment(2, "B.Cu", Point2D(5.0, 2.0), Point2D(10.0, 2.0), 0.120),
    ]
    vias = [Via(2, Point2D(5.0, 2.0), pad_mm=0.40, drill_mm=0.20, layers=("F.Cu", "B.Cu"))]

    return BoardModel(
        source_path="<synthetic>",
        nets={1: NetInfo(1, "DDR_DQS0_P"), 2: NetInfo(2, "DDR_DQS0_N")},
        net_name_to_id={"DDR_DQS0_P": 1, "DDR_DQS0_N": 2},
        footprints={"U1": u1, "U2": u2},
        segments=segs,
        vias=vias,
        ddr_groups=groups,
    )


def test_em_graph_delay_via_and_stub_detection():
    board = _synthetic_board_with_stub_and_via()
    cfg = build_preset_config("JLC04161H-3313", "50_100", "fly_by")

    def fake_delay(width_mm: float, layer: str, stackup: str, **kwargs) -> float:
        return 6.0 if layer == "F.Cu" else 6.5

    dm = _MemoizedEmDelay("JLC04161H-3313", cfg, delay_fn=fake_delay, via_delay_ps=10.5)

    g1, r1, _l1, v1, lt1 = _build_em_net_graph(board, 1, cfg, dm, is_diff=True)
    res1 = _shortest_path_delay_len(g1, r1["U1"], r1["U2"])
    assert res1 is not None
    d1, len1, _vh1 = res1
    assert len1 == pytest.approx(10.0, abs=1e-3)
    assert d1 == pytest.approx(60.0, abs=0.1)  # 10 mm * 6.0 ps/mm
    assert v1 == 0 and lt1 == 0

    terms1 = {n for nodes in r1.values() for n in nodes}
    scnt, stot, smax = _count_dangling_stubs(g1, terms1)
    assert scnt == 1
    assert stot == pytest.approx(2.5, abs=0.02)
    assert smax == pytest.approx(2.5, abs=0.02)

    g2, r2, _l2, v2, lt2 = _build_em_net_graph(board, 2, cfg, dm, is_diff=True)
    res2 = _shortest_path_delay_len(g2, r2["U1"], r2["U2"])
    assert res2 is not None
    d2, len2, vh2 = res2
    assert len2 == pytest.approx(10.0, abs=1e-3)
    # 5 mm * 6.0 + 5 mm * 6.5 + 10.5 via = 73.0 ps
    assert d2 == pytest.approx(73.0, abs=0.2)
    assert v2 == 1 and lt2 == 1 and vh2 == 1


def test_pareto_frontier_dominance_and_ranking():
    r_a = _make_dummy_result("A", pd_score=90, rd_score=80, rq_score=95, em_score=90, next_pct=2.0, vias=180, sk1_ps=0.5)
    # Strictly dominated by A on every objective
    r_b = _make_dummy_result("B", pd_score=70, rd_score=60, rq_score=80, em_score=70, next_pct=5.0, vias=250, sk1_ps=3.0)
    # Trade-off: lower PD/RQ but best EM NEXT & vias -> Pareto optimal!
    r_c = _make_dummy_result("C", pd_score=60, rd_score=55, rq_score=75, em_score=98, next_pct=0.8, vias=120, sk1_ps=0.2)
    # Dominated by B? No, worse than A and C, better than B on nothing -> rank 3
    r_d = _make_dummy_result("D", pd_score=50, rd_score=50, rq_score=60, em_score=50, next_pct=8.0, vias=300, sk1_ps=5.0)

    out = compute_pareto_frontier([r_a, r_b, r_c, r_d])
    by_id = {r.spec.board_id: r for r in out}

    assert [r.spec.board_id for r in out] == ["A", "B", "C", "D"]
    assert by_id["A"].pareto_optimal is True and by_id["A"].pareto_rank == 1
    assert by_id["A"].routing_quality.pareto_optimal is True
    assert by_id["C"].pareto_optimal is True and by_id["C"].pareto_rank == 1
    assert by_id["B"].pareto_optimal is False and by_id["B"].pareto_rank == 2
    assert by_id["D"].pareto_optimal is False and by_id["D"].pareto_rank == 3

    # Custom 2-objective frontier
    out2 = compute_pareto_frontier(
        [r_a, r_b, r_c, r_d],
        objectives=[("placement_density_score_100", "max"), ("total_hs_vias", "min")],
    )
    by_id2 = {r.spec.board_id: r for r in out2}
    assert by_id2["A"].pareto_optimal is True
    assert by_id2["C"].pareto_optimal is True
    assert by_id2["B"].pareto_optimal is False


def test_quality_score_monotonic_sanity():
    good = compute_routing_quality_score_100(
        drc_ran=True, drc_errors=0, drc_unconnected=0,
        paths_expected=125, paths_found=125,
        g6_parity_pass=True, g6_parity_max_delta_mm=0.0, total_stub_length_mm=0.0,
        sk1_worst_diff_pair_ps=0.5, sk1_pass_count=6, sk1_total_pairs=6,
        sk2_worst_byte_dq_dqs_ps=4.0, sk2_pass_count=36, sk2_total_signals=36,
        sk4_worst_acc_ck_ps=8.0, sk4_pass_count=48, sk4_total_paths=48,
        sk9_mean_diff_coupled_pct=96.0,
        mean_vias_per_net=2.0, return_path_coverage_pct=100.0,
        inner_plane_hs_segs=0, inner_plane_hs_mm=0.0,
        bend_obtuse_pct=100.0, bend_90_count=0, bend_acute_count=0,
        clearance_3w_pct=98.0, nominal_width_pct=96.0,
    )
    poor = compute_routing_quality_score_100(
        drc_ran=True, drc_errors=50, drc_unconnected=5,
        paths_expected=125, paths_found=115,
        g6_parity_pass=False, g6_parity_max_delta_mm=2.5, total_stub_length_mm=10.0,
        sk1_worst_diff_pair_ps=40.0, sk1_pass_count=1, sk1_total_pairs=6,
        sk2_worst_byte_dq_dqs_ps=80.0, sk2_pass_count=10, sk2_total_signals=36,
        sk4_worst_acc_ck_ps=120.0, sk4_pass_count=5, sk4_total_paths=48,
        sk9_mean_diff_coupled_pct=15.0,
        mean_vias_per_net=5.5, return_path_coverage_pct=40.0,
        inner_plane_hs_segs=50, inner_plane_hs_mm=30.0,
        bend_obtuse_pct=75.0, bend_90_count=20, bend_acute_count=5,
        clearance_3w_pct=60.0, nominal_width_pct=65.0,
    )
    assert 90.0 <= good <= 100.0
    assert 0.0 <= poor < 40.0
    assert good > poor


def test_drc_cache_readonly_and_hit(tmp_path: Path):
    """Verify DRC runs strictly in isolated cache dir, hits cache on 2nd call, and never alters source dir."""
    src_dir = tmp_path / "readonly_src"
    src_dir.mkdir()
    dst_pcb = src_dir / ZYNQ_FLYBY_PCB.name
    dst_pro = src_dir / ZYNQ_FLYBY_PCB.with_suffix(".kicad_pro").name
    shutil.copy2(ZYNQ_FLYBY_PCB, dst_pcb)
    shutil.copy2(ZYNQ_FLYBY_PCB.with_suffix(".kicad_pro"), dst_pro)

    before_listing = sorted(
        (p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in src_dir.iterdir()
    )
    cache_dir = tmp_path / "drc_cache"

    res1 = run_cached_kicad_drc(dst_pcb, pro_path=dst_pro, cache_dir=cache_dir)
    assert res1.drc_ran is True
    assert res1.cache_hit is False
    assert res1.drc_clean is True
    assert res1.drc_errors == 0 and res1.drc_unconnected == 0
    assert res1.drc_as_saved_errors == 0 and res1.drc_refilled_errors == 0

    res2 = run_cached_kicad_drc(dst_pcb, pro_path=dst_pro, cache_dir=cache_dir)
    assert res2.drc_ran is True
    assert res2.cache_hit is True
    assert res2.cache_key == res1.cache_key

    after_listing = sorted(
        (p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in src_dir.iterdir()
    )
    assert after_listing == before_listing


def test_drc_legacy_orig_graceful(tmp_path: Path):
    """Verify legacy_v1_orig (1000+ DRC errors, missing .kicad_pro) completes cleanly without crashing."""
    spec = get_board(ZYNQ_LEGACY_ORIG_PCB)
    cache_dir = tmp_path / "legacy_cache"
    res = run_cached_kicad_drc(
        ZYNQ_LEGACY_ORIG_PCB,
        pro_path=spec.pro_path,
        cache_dir=cache_dir,
        run_as_saved=False,
    )
    assert res.drc_ran is True
    assert res.drc_clean is False
    assert 1200 <= res.drc_errors <= 1400


def test_real_zynq_flyby_no_drc():
    spec = get_board(ZYNQ_FLYBY_PCB)
    q = evaluate_routing_quality(
        ZYNQ_FLYBY_PCB,
        stackup=spec.stackup,
        spec=spec,
        run_drc=False,
    )
    assert q.drc_ran is False
    assert q.hs_nets_expected == 71
    assert q.hs_nets_routed == 71
    assert q.paths_expected == 125
    assert q.paths_found == 125
    assert q.connectivity_complete is True
    assert q.g6_parity_pass is True
    assert q.inner_plane_hs_segs == 0
    assert q.total_hs_vias > 0
    assert q.return_path_coverage_pct >= 0.0
    assert 0.0 <= q.routing_quality_score_100 <= 100.0


def test_real_kintex_star_connectivity_223_of_223():
    """Verify interior pad projection fixes the R_VTT pad-snap miss on Kintex-7 star."""
    spec = get_board(KINTEX_STAR_PCB)
    q = evaluate_routing_quality(
        KINTEX_STAR_PCB,
        stackup=spec.stackup,
        spec=spec,
        run_drc=False,
    )
    assert q.hs_nets_expected == 115
    assert q.hs_nets_routed == 115
    assert q.paths_expected == 223
    assert q.paths_found == 223
    assert q.connectivity_complete is True
    assert q.g6_parity_pass is True
    assert q.bend_obtuse_pct == pytest.approx(100.0, abs=0.01)
    assert q.bend_90_count == 0 and q.bend_acute_count == 0
    assert q.inner_plane_hs_segs == 0


def test_real_zynq_baseline_inner_plane_detected():
    spec = get_board("zynq_baseline")
    q = evaluate_routing_quality(
        ZYNQ_BASELINE_PCB,
        stackup=spec.stackup,
        spec=spec,
        run_drc=False,
    )
    assert q.hs_nets_routed == 71
    assert q.paths_found == 125
    assert q.inner_plane_hs_segs > 0
    assert q.inner_plane_hs_mm > 0.0
    assert q.via_controlled_length_assumed is False


def test_uncontrolled_via_length_zero_delay_and_delta_vias_fails_spec(tmp_path: Path):
    """Verify #326: via_delay=0.0 ps default, matched trace length + Δvias!=0 fails strict mem specs."""
    groups = DDRNetGroups()
    sp = NetSpec(1, "DDR_DQS0_P", SignalClass.DDR_DQS, "BYTE0", byte_lane_id=0, diff_pair_name="DQS0", diff_polarity="P", diff_partner_net_id=2)
    sn = NetSpec(2, "DDR_DQS0_N", SignalClass.DDR_DQS, "BYTE0", byte_lane_id=0, diff_pair_name="DQS0", diff_polarity="N", diff_partner_net_id=1)
    sdq = NetSpec(3, "DDR_DQ0", SignalClass.DDR_DQ, "BYTE0", byte_lane_id=0)
    groups.specs_by_id = {1: sp, 2: sn, 3: sdq}
    groups.specs_by_name = {s.name: s for s in (sp, sn, sdq)}
    groups.byte_lanes[0] = ByteLaneSpec(
        lane_id=0,
        dram_ref="U2",
        dqs_pair=DiffPairSpec("DQS0", SignalClass.DDR_DQS, 1, 2, "DDR_DQS0_P", "DDR_DQS0_N", "BYTE0", byte_lane_id=0),
        dm_net_id=None,
        dq_net_ids=[3],
    )

    u1 = Footprint(
        reference="U1", value="FPGA", library_id="BGA", layer="F.Cu", pos=Point2D(0.0, 0.0), rotation_deg=0.0,
        pads=[
            Pad("U1", "A1", "smd", "circle", Point2D(0.0, 0.0), Point2D(0.0, 0.0), (0.4, 0.4), 0.0, ("F.Cu",), 1, "DDR_DQS0_P"),
            Pad("U1", "A2", "smd", "circle", Point2D(0.0, 2.0), Point2D(0.0, 2.0), (0.4, 0.4), 0.0, ("F.Cu",), 2, "DDR_DQS0_N"),
            Pad("U1", "A3", "smd", "circle", Point2D(0.0, 4.0), Point2D(0.0, 4.0), (0.4, 0.4), 0.0, ("F.Cu",), 3, "DDR_DQ0"),
        ],
    )
    u2 = Footprint(
        reference="U2", value="DRAM", library_id="FBGA", layer="F.Cu", pos=Point2D(10.0, 0.0), rotation_deg=0.0,
        pads=[
            Pad("U2", "B1", "smd", "circle", Point2D(10.0, 0.0), Point2D(0.0, 0.0), (0.5, 0.5), 0.0, ("F.Cu",), 1, "DDR_DQS0_P"),
            Pad("U2", "B2", "smd", "circle", Point2D(10.0, 2.0), Point2D(0.0, 2.0), (0.5, 0.5), 0.0, ("F.Cu",), 2, "DDR_DQS0_N"),
            Pad("U2", "B3", "smd", "circle", Point2D(10.0, 4.0), Point2D(0.0, 4.0), (0.5, 0.5), 0.0, ("F.Cu",), 3, "DDR_DQ0"),
        ],
    )
    # Exact 10.0 mm trace length on ALL 3 nets!
    # Net 1 (DQS0_P): 0 vias (straight F.Cu)
    # Net 2 (DQS0_N): 2 vias (F.Cu -> In2.Cu jumper -> F.Cu) -> Δvias=2 vs P!
    # Net 3 (DQ0): 0 vias (straight F.Cu) -> Δvias=2 vs max(vias(DQS0_P, DQS0_N))=2!
    segs = [
        TraceSegment(1, "F.Cu", Point2D(0.0, 0.0), Point2D(10.0, 0.0), 0.120),
        TraceSegment(2, "F.Cu", Point2D(0.0, 2.0), Point2D(3.0, 2.0), 0.120),
        TraceSegment(2, "In2.Cu", Point2D(3.0, 2.0), Point2D(7.0, 2.0), 0.120),
        TraceSegment(2, "F.Cu", Point2D(7.0, 2.0), Point2D(10.0, 2.0), 0.120),
        TraceSegment(3, "F.Cu", Point2D(0.0, 4.0), Point2D(10.0, 4.0), 0.140),
    ]
    vias = [
        Via(2, Point2D(3.0, 2.0), pad_mm=0.40, drill_mm=0.20, layers=("F.Cu", "B.Cu")),
        Via(2, Point2D(7.0, 2.0), pad_mm=0.40, drill_mm=0.20, layers=("F.Cu", "B.Cu")),
    ]
    board = BoardModel(
        source_path="<synthetic_uncontrolled_via>",
        nets={1: NetInfo(1, "DDR_DQS0_P"), 2: NetInfo(2, "DDR_DQS0_N"), 3: NetInfo(3, "DDR_DQ0")},
        net_name_to_id={"DDR_DQS0_P": 1, "DDR_DQS0_N": 2, "DDR_DQ0": 3},
        footprints={"U1": u1, "U2": u2},
        segments=segs,
        vias=vias,
        ddr_groups=groups,
    )

    dummy_pcb = tmp_path / "dummy.kicad_pcb"
    dummy_pcb.write_text("", encoding="utf-8")

    # Constant 6.0 ps/mm pure-trace delay across layers -> ΔL=0.0, ΔT=0.0 ps, ONLY Δvias=2 differs!
    q = evaluate_routing_quality(
        dummy_pcb,
        stackup="JLC04161H-3313",
        run_drc=False,
        board=board,
        delay_fn=lambda w, lyr, stk, **kw: 6.0,
    )
    assert q.via_controlled_length_assumed is False
    assert q.paths_found == 3 and q.paths_expected == 3
    # In2.Cu jumper (4.0 mm) IS traversed in path length and counted in inner_plane_hs_mm
    assert q.inner_plane_hs_segs == 1
    assert q.inner_plane_hs_mm == pytest.approx(4.0, abs=1e-3)
    # Trace skew is ZERO on all pairs/signals (proving In2.Cu 4mm + 0 ps/via worked!)
    assert q.sk1_worst_diff_pair_mm == pytest.approx(0.0, abs=1e-3)
    assert q.sk1_worst_diff_pair_ps == pytest.approx(0.0, abs=1e-2)
    assert q.sk2_worst_byte_dq_dqs_mm == pytest.approx(0.0, abs=1e-3)
    # Yet Δvias == 2 MUST fail strict SK-1 and SK-2 memory specifications!
    assert q.sk1_worst_via_diff == 2
    assert q.sk1_max_pair_vias == 2
    assert q.sk1_mem_spec_pass is False
    assert q.sk2_worst_via_diff == 2
    assert q.sk2_via_parity_count == 0
    assert q.sk2_mem_spec_pass is False
    assert q.byte_via_cap_2_pass is True
    assert q.meets_ug933_ug586_strict_spec is False
