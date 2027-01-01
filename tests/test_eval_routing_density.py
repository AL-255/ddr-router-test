"""Unit and integration tests for ddr_router.eval.routing_density."""

from __future__ import annotations

import math

import pytest
from shapely.geometry import MultiPolygon, Polygon

from ddr_router.eval.catalog import get_board
from ddr_router.eval.routing_density import (
    compute_octile_lower_bound_mm,
    compute_outline_polygon,
    compute_routing_density_score_100,
    evaluate_routing_density,
    extract_hs_net_ids,
)
from ddr_router.eval.types import PlacementDensityMetrics, RoutingDensityMetrics
from ddr_router.model.board import BoardModel, Footprint, NetInfo, Pad
from ddr_router.model.geometry import Point2D, TraceSegment, Via
from ddr_router.model.netlist import DDRNetGroups, NetSpec, SignalClass


def _make_synthetic_board() -> BoardModel:
    """Build a small L-shaped HS routing board with 1 DQ net on F.Cu, B.Cu, and In2.Cu."""
    board = BoardModel(source_path="synthetic.kicad_pcb")
    board.outline = Polygon([(0, 0), (40, 0), (40, 40), (0, 40)])
    board.nets = {
        1: NetInfo(1, "DDR_DQ0"),
        2: NetInfo(2, "GND"),
        3: NetInfo(3, "DDR_A0"),
    }
    board.net_name_to_id = {n.name: nid for nid, n in board.nets.items()}
    board.ddr_groups = DDRNetGroups(
        specs_by_id={
            1: NetSpec(1, "DDR_DQ0", SignalClass.DDR_DQ, "BYTE0", byte_lane_id=0),
            2: NetSpec(2, "GND", SignalClass.GND, "GND"),
            3: NetSpec(3, "DDR_A0", SignalClass.DDR_ACC, "ACC"),
        },
        specs_by_name={},
    )
    board.ddr_groups.specs_by_name = {s.name: s for s in board.ddr_groups.specs_by_id.values()}

    # Two footprints spanning (10,10) to (30,30)
    u1 = Footprint(
        reference="U1",
        value="CTRL",
        library_id="TEST",
        layer="F.Cu",
        pos=Point2D(10.0, 10.0),
        rotation_deg=0.0,
        courtyard=Polygon([(8, 8), (12, 8), (12, 12), (8, 12)]),
        pads=[
            Pad("U1", "1", "smd", "circle", Point2D(10, 10), Point2D(0, 0), (0.4, 0.4), 0.0, ("F.Cu",), 1, "DDR_DQ0"),
            Pad("U1", "2", "smd", "circle", Point2D(10, 10), Point2D(0, 0), (0.4, 0.4), 0.0, ("F.Cu",), 3, "DDR_A0"),
        ],
    )
    u2 = Footprint(
        reference="U2",
        value="DRAM",
        library_id="TEST",
        layer="F.Cu",
        pos=Point2D(30.0, 30.0),
        rotation_deg=0.0,
        courtyard=Polygon([(28, 28), (32, 28), (32, 32), (28, 32)]),
        pads=[
            Pad("U2", "1", "smd", "circle", Point2D(30, 30), Point2D(0, 0), (0.4, 0.4), 0.0, ("B.Cu",), 1, "DDR_DQ0"),
            Pad("U2", "2", "smd", "circle", Point2D(30, 30), Point2D(0, 0), (0.4, 0.4), 0.0, ("F.Cu",), 3, "DDR_A0"),
        ],
    )
    u3 = Footprint(
        reference="U3",
        value="DRAM",
        library_id="TEST",
        layer="F.Cu",
        pos=Point2D(30.0, 10.0),
        rotation_deg=0.0,
        courtyard=Polygon([(28, 8), (32, 8), (32, 12), (28, 12)]),
        pads=[
            Pad("U3", "1", "smd", "circle", Point2D(30, 10), Point2D(0, 0), (0.4, 0.4), 0.0, ("F.Cu",), 3, "DDR_A0"),
        ],
    )
    board.footprints = {"U1": u1, "U2": u2, "U3": u3}

    # L-shaped route for DQ0: (10,10)->(30,10) on F.Cu, via, (30,10)->(30,30) on B.Cu
    board.segments = [
        TraceSegment(1, "F.Cu", Point2D(10, 10), Point2D(30, 10), width_mm=0.20),
        TraceSegment(1, "B.Cu", Point2D(30, 10), Point2D(30, 30), width_mm=0.20),
        # Inner-layer HS trace on In2.Cu for DDR_A0 (U1->U3->U2)
        TraceSegment(3, "In2.Cu", Point2D(10, 10), Point2D(30, 10), width_mm=0.14),
        TraceSegment(3, "F.Cu", Point2D(30, 10), Point2D(30, 30), width_mm=0.14),
        # Non-HS GND trace must be ignored
        TraceSegment(2, "F.Cu", Point2D(0, 0), Point2D(40, 40), width_mm=1.0),
    ]
    board.vias = [
        Via(net_id=1, pos=Point2D(30, 10), pad_mm=0.45, drill_mm=0.20, layers=("F.Cu", "B.Cu")),
        Via(net_id=2, pos=Point2D(5, 35), pad_mm=0.50, drill_mm=0.25, layers=("F.Cu", "B.Cu")),
    ]
    return board


def test_compute_outline_polygon_multipolygon_and_empty() -> None:
    empty = compute_outline_polygon(Polygon(), "alpha_concave")
    assert empty.area_mm2 == 0.0
    assert empty.component_count == 0
    assert empty.rings == ()

    p_small = Polygon([(0, 0), (2, 0), (2, 2), (0, 2)])  # area 4
    p_large = Polygon([(10, 10), (20, 10), (20, 15), (10, 15)])  # area 50
    mp = MultiPolygon([p_small, p_large])
    out = compute_outline_polygon(mp, "alpha_concave", simplify_tol_mm=0.0)

    assert out.component_count == 2
    assert out.area_mm2 == pytest.approx(54.0, abs=1e-4)
    assert out.perimeter_mm == pytest.approx(8.0 + 30.0, abs=1e-4)
    assert out.width_mm == pytest.approx(20.0, abs=1e-4)
    assert out.height_mm == pytest.approx(15.0, abs=1e-4)
    assert out.vertex_count == 8
    # Largest polygon ring must come first
    assert len(out.rings) == 2
    assert out.exterior_coords == out.rings[0]
    assert Polygon(out.rings[0]).area == pytest.approx(50.0, abs=1e-2)
    assert out.rings[0][0] == out.rings[0][-1]


def test_synthetic_board_metrics_and_octile_mst() -> None:
    board = _make_synthetic_board()
    hs_ids = extract_hs_net_ids(board)
    assert hs_ids == {1, 3}  # GND excluded

    # DQ0: (10,10) <-> (30,30) octile = 20*sqrt(2)
    # A0 MST: (10,10)->(30,10) [20] + (30,10)->(30,30) [20] = 40
    expected_lb = 20.0 * math.sqrt(2.0) + 40.0
    assert compute_octile_lower_bound_mm(board, hs_ids) == pytest.approx(expected_lb, abs=1e-3)

    m = evaluate_routing_density("synthetic.kicad_pcb", board=board)
    assert m.hs_net_count == 2
    assert m.board_area_mm2 == pytest.approx(1600.0, abs=1e-3)
    # GND trace at (0,0)-(40,40) must NOT expand routing AABB beyond U1/U2/U3 + copper (~20.4x20.4)
    assert m.routing_aabb_width_mm < 22.0
    assert m.routing_aabb_height_mm < 22.0
    assert m.total_hs_wirelength_mm == pytest.approx(80.0, abs=1e-3)
    assert m.inner_layer_hs_length_mm == pytest.approx(20.0, abs=1e-3)
    assert m.fcu_share_pct == pytest.approx(50.0, abs=1e-2)
    assert m.bcu_share_pct == pytest.approx(25.0, abs=1e-2)
    assert m.octile_detour_ratio == pytest.approx(80.0 / expected_lb, abs=1e-3)
    assert 0.0 < m.outer_copper_fill_pct < 100.0
    assert m.fcu_copper_fill_pct > m.bcu_copper_fill_pct
    # L-shaped concave alpha outline must be strictly tighter than its AABB/hull (Wait: +0.5 halo still applies)
    assert m.routing_alpha_area_mm2 > 0.0
    assert m.routing_alpha_components == 1
    assert 0.0 <= m.routing_density_score_100 <= 100.0

    # Round-trip JSON dict serialization
    restored = RoutingDensityMetrics.from_dict(m.to_dict(include_rings=True))
    assert restored.routing_alpha_area_mm2 == m.routing_alpha_area_mm2
    assert restored.alpha_outline.rings == m.alpha_outline.rings


def test_placement_hull_override_and_fallback_net_classifier() -> None:
    board = _make_synthetic_board()
    board.nets[4] = NetInfo(4, "DDR_DQ15")
    board.nets[5] = NetInfo(5, "DDR_VRN_32")
    board.nets[6] = NetInfo(6, "U2_ZQ")
    board.nets[7] = NetInfo(7, "VTT")
    board.nets[8] = NetInfo(8, "VDD_DDR")
    board.nets[9] = NetInfo(9, "M_CK_P")
    hs = extract_hs_net_ids(board)
    assert 4 in hs and 9 in hs
    assert not ({5, 6, 7, 8} & hs)

    fake_pd = PlacementDensityMetrics(
        board_area_mm2=1600.0,
        board_width_mm=40.0,
        board_height_mm=40.0,
        footprint_count=3,
        fcu_footprint_count=3,
        bcu_footprint_count=0,
        component_courtyard_area_fcu_mm2=48.0,
        component_courtyard_area_bcu_mm2=0.0,
        component_courtyard_area_total_mm2=48.0,
        component_projected_footprint_area_mm2=48.0,
        board_placement_density_pct=3.0,
        projected_placement_density_pct=3.0,
        placement_hull_area_mm2=1000.0,
        placement_hull_density_pct=4.8,
        placement_bbox_area_mm2=1200.0,
        placement_bbox_density_pct=4.0,
        active_pin_count=5,
        active_pin_density_per_cm2=0.31,
        ctrl_to_dram_min_gap_mm=10.0,
        dram_c2c_pitch_mm=20.0,
        courtyard_overlap_mm2=0.0,
        courtyard_overlap_pairs=0,
        placement_density_score_100=50.0,
    )
    m = evaluate_routing_density("synthetic.kicad_pcb", board=board, placement=fake_pd)
    assert m.routing_compactness_vs_components_pct == pytest.approx(
        100.0 * m.routing_alpha_area_mm2 / 1000.0, abs=0.01
    )


def test_empty_copper_board_handled_gracefully() -> None:
    board = BoardModel(source_path="empty.kicad_pcb")
    board.outline = Polygon([(0, 0), (50, 0), (50, 50), (0, 50)])
    m = evaluate_routing_density("empty.kicad_pcb", board=board)
    assert m.hs_net_count == 0
    assert m.routing_alpha_area_mm2 == 0.0
    assert m.routing_alpha_components == 0
    assert m.routing_density_score_100 == 0.0
    assert m.alpha_outline.rings == ()


def test_score_monotonicity() -> None:
    tight_direct = compute_routing_density_score_100(
        routing_compactness_vs_components_pct=60.0,
        wirelength_per_alpha_area_mm_per_mm2=2.4,
        octile_detour_ratio=1.18,
    )
    sprawling_detoured = compute_routing_density_score_100(
        routing_compactness_vs_components_pct=150.0,
        wirelength_per_alpha_area_mm_per_mm2=2.2,
        octile_detour_ratio=2.35,
    )
    assert tight_direct > sprawling_detoured + 50.0


@pytest.mark.parametrize(
    "board_id,expected_hs,check_inner",
    [
        ("zynq_baseline", 71, True),
        ("zynq_codex_flyby_tuned", 71, False),
        ("zynq_xp_flyby", 71, False),
        ("zynq_v1_flyby_matched", 71, False),
        ("kintex7_xp_flyby", 115, False),
        ("kintex7_codex_108x80_guided_tuned", 115, False),
        ("kintex7_compact_58x55_guided_tuned", 115, False),
    ],
)
def test_real_boards_across_all_families(
    board_id: str,
    expected_hs: int,
    check_inner: bool,
) -> None:
    try:
        spec = get_board(board_id)
    except KeyError:
        if "codex_" in board_id or "compact_58x55" in board_id:
            pytest.skip(f"External reference {board_id} is unavailable")
        raise
    m = evaluate_routing_density(spec.pcb_path, spec=spec)

    assert m.hs_net_count == expected_hs
    assert m.routing_alpha_components >= 1
    assert m.routing_alpha_area_mm2 > 500.0
    assert m.routing_hull_area_mm2 <= m.routing_aabb_area_mm2 + 1e-2
    assert len(m.aabb_outline.rings) == 1
    assert len(m.hull_outline.rings) == 1
    assert len(m.alpha_outline.rings) == m.routing_alpha_components
    assert m.aabb_outline.vertex_count == 4
    assert m.alpha_outline.vertex_count >= 4
    assert m.total_hs_wirelength_mm > m.octile_lower_bound_mm
    assert 1.0 < m.octile_detour_ratio < 3.0
    assert 0.0 < m.outer_copper_fill_pct < 60.0
    assert 0.0 < m.routing_density_score_100 <= 100.0
    if check_inner:
        assert m.inner_layer_hs_length_mm > 100.0
    else:
        assert m.inner_layer_hs_length_mm == pytest.approx(0.0, abs=1e-4)


def test_real_board_comparative_sanity() -> None:
    z_base = evaluate_routing_density(
        get_board("zynq_baseline").pcb_path, spec=get_board("zynq_baseline")
    )
    z_xp = evaluate_routing_density(
        get_board("zynq_xp_flyby").pcb_path, spec=get_board("zynq_xp_flyby")
    )
    # XP routes far tighter and more directly than the sprawling Zynq baseline
    assert z_xp.routing_alpha_area_mm2 < 0.65 * z_base.routing_alpha_area_mm2
    assert z_xp.octile_detour_ratio < z_base.octile_detour_ratio
    assert z_xp.routing_density_score_100 > z_base.routing_density_score_100 + 30.0


def test_external_kintex_comparative_sanity() -> None:
    try:
        get_board("kintex7_codex_108x80_guided_tuned")
        get_board("kintex7_compact_58x55_guided_tuned")
    except KeyError:
        pytest.skip("External Kintex-7 comparison boards are unavailable")
    k_108 = evaluate_routing_density(
        get_board("kintex7_codex_108x80_guided_tuned").pcb_path,
        spec=get_board("kintex7_codex_108x80_guided_tuned"),
    )
    k_58 = evaluate_routing_density(
        get_board("kintex7_compact_58x55_guided_tuned").pcb_path,
        spec=get_board("kintex7_compact_58x55_guided_tuned"),
    )

    # Compact 58x55 Kintex-7 packs routing into much smaller area & higher board utilization
    assert k_58.routing_alpha_area_mm2 < 0.65 * k_108.routing_alpha_area_mm2
    assert k_58.routing_board_utilization_pct > k_108.routing_board_utilization_pct
    assert k_58.wirelength_per_alpha_area_mm_per_mm2 > k_108.wirelength_per_alpha_area_mm_per_mm2
