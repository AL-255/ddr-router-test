"""Unit and integration tests for Phase 3 global_route (tile grid, via-bounded router, stitching)."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from ddr_router.config import RouterConfig, build_preset_config
from ddr_router.global_route import (
    GlobalRouter,
    GlobalTileGrid,
    net_pitch_demand_mm,
    plan_stitching_vias,
    route_two_point_via_bounded,
    run_global_routing,
)
from ddr_router.io import read_kicad_pcb
from ddr_router.model import Point2D, SignalClass, TraceSegment, Via
from ddr_router.verify import audit_board

from conftest import make_synthetic_ddr_pcb


def _load_synthetic_board(tmp_path: Path, cfg: RouterConfig | None = None):
    pcb = tmp_path / "synth.kicad_pcb"
    pcb.write_text(make_synthetic_ddr_pcb(), encoding="utf-8")
    return read_kicad_pcb(pcb, cfg or RouterConfig())


def test_tile_grid_3w_4w_5w_demands_and_l3_plane_split_barrier(tmp_path: Path) -> None:
    cfg3313 = build_preset_config("JLC04161H-3313", "50_100", "fly_by")
    cfg7628 = build_preset_config("JLC04161H-7628", "50_100", "fly_by")
    board = _load_synthetic_board(tmp_path, cfg3313)

    # Check 3W/4W/5W effective channel pitch demand on 3313 vs 7628
    dq_spec = board.ddr_groups.specs_by_name["DDR_DQ0"]
    dqs_spec = board.ddr_groups.specs_by_name["DDR_DQS0_P"]
    ck_spec = board.ddr_groups.specs_by_name["DDR_CK_P"]

    assert net_pitch_demand_mm(dq_spec, cfg3313) == pytest.approx(0.420, abs=1e-4)
    assert net_pitch_demand_mm(dqs_spec, cfg3313, as_diff_pair=True) == pytest.approx(0.840, abs=1e-4)
    assert net_pitch_demand_mm(ck_spec, cfg3313, as_diff_pair=True) == pytest.approx(0.980, abs=1e-4)

    # 7628 uses much wider 0.340mm SE traces -> >2x wider 3W pitch demand
    assert net_pitch_demand_mm(dq_spec, cfg7628) == pytest.approx(1.020, abs=1e-4)
    assert net_pitch_demand_mm(ck_spec, cfg7628, as_diff_pair=True) > net_pitch_demand_mm(
        ck_spec, cfg3313, as_diff_pair=True
    )

    grid = GlobalTileGrid(board, cfg3313, tile_size_mm=1.0)
    assert grid.nx == 80 and grid.ny == 60
    assert grid.layers == ["F.Cu", "B.Cu"]

    # BGA footprints must be tagged in bga_mask
    u1_tile = grid.world_to_tile(board.bgas["U1"].center)
    assert bool(grid.bga_mask[u1_tile[1], u1_tile[0]]) is True

    # L3 (In2.Cu) has VDD_DDR on X=[1,62] and VTT on X=[64,79], leaving a split/void at X=[62,64].
    # On B.Cu, crossing X=61 -> X=65 must be blocked by the plane split!
    t_left = grid.world_to_tile(Point2D(60.5, 30.5))
    t_void = grid.world_to_tile(Point2D(62.5, 30.5))
    assert bool(grid.tile_valid["B.Cu"][t_void[1], t_void[0]]) is False
    assert bool(grid.tile_valid["F.Cu"][t_void[1], t_void[0]]) is True

    # Direct B.Cu-only search across the L3 split (max_vias=0) must return None!
    res_bcu_split = route_two_point_via_bounded(
        grid,
        Point2D(58.5, 30.5),
        "B.Cu",
        Point2D(68.5, 30.5),
        "B.Cu",
        max_vias=0,
    )
    assert res_bcu_split is None

    # With max_vias=2, it can hop B.Cu -> F.Cu (over solid In1.Cu GND) -> B.Cu cleanly!
    res_hop = route_two_point_via_bounded(
        grid,
        Point2D(58.5, 30.5),
        "B.Cu",
        Point2D(68.5, 30.5),
        "B.Cu",
        max_vias=2,
    )
    assert res_hop is not None
    waypoints, via_tiles, final_vias, _ = res_hop
    assert final_vias == 2
    assert len(via_tiles) == 2
    # Confirm no B.Cu step ever crosses a split-blocked edge
    for (t0, l0), (t1, l1) in zip(waypoints[:-1], waypoints[1:]):
        if l0 == l1 and t0 != t1:
            assert not grid.is_edge_split_blocked(l0, t0, t1)


def test_via_bounded_router_enforces_hard_via_cap(tmp_path: Path) -> None:
    cfg = RouterConfig()
    board = _load_synthetic_board(tmp_path, cfg)
    grid = GlobalTileGrid(board, cfg, tile_size_mm=1.0)

    # Create a complete vertical wall on F.Cu at gx=35 from top to bottom of board
    grid.tile_valid["F.Cu"][:, 35] = False

    # max_vias=0: impossible to cross the F.Cu wall
    assert (
        route_two_point_via_bounded(
            grid, Point2D(20.5, 30.5), "F.Cu", Point2D(50.5, 30.5), "F.Cu", max_vias=0
        )
        is None
    )

    # max_vias=1: still impossible to start on F.Cu, go to B.Cu, and return to F.Cu!
    assert (
        route_two_point_via_bounded(
            grid, Point2D(20.5, 30.5), "F.Cu", Point2D(50.5, 30.5), "F.Cu", max_vias=1
        )
        is None
    )

    # max_vias=2: cleanly executes single L1 -> L4 -> L1 underpass using exactly 2 vias
    res = route_two_point_via_bounded(
        grid, Point2D(20.5, 30.5), "F.Cu", Point2D(50.5, 30.5), "F.Cu", max_vias=2
    )
    assert res is not None
    waypoints, via_tiles, final_vias, _ = res
    assert final_vias == 2
    assert len(via_tiles) == 2
    assert any(lyr == "B.Cu" for _, lyr in waypoints)


@pytest.mark.parametrize("topo_mode", ["fly_by", "t_topology"])
def test_global_routing_all_ddr_nets_and_meander_pockets(
    tmp_path: Path, topo_mode: str
) -> None:
    cfg = build_preset_config("JLC04161H-3313", "50_100", topo_mode)
    board = _load_synthetic_board(tmp_path, cfg)

    res = run_global_routing(board, cfg, tile_size_mm=1.0, max_iterations=8)
    assert res.unrouted_net_ids == []
    assert len(res.routes) > 0
    assert "CK" in res.diff_pair_routes
    assert "DQS0" in res.diff_pair_routes
    assert "DQS2" in res.diff_pair_routes

    # Every routed net must strictly obey <= 2 vias cap and never cross an L3 split on B.Cu
    for nid, route in res.routes.items():
        spec = board.ddr_groups.get(nid)
        assert route.total_vias <= cfg.max_vias_for_class(spec.signal_class.value)
        for lyr, u, v in route.used_edges:
            assert not res.grid.is_edge_split_blocked(lyr, u, v)
        assert len(route.corridor_polygons) >= 1

    # Meander pockets reserved for byte lanes 0 and 2 (outside BGA courtyards)
    assert 0 in res.meander_pockets and len(res.meander_pockets[0]) > 0
    assert 2 in res.meander_pockets and len(res.meander_pockets[2]) > 0
    for lane_id, tiles in res.meander_pockets.items():
        for gx, gy in tiles:
            assert not res.grid.bga_mask[gy, gx]


def test_stitching_via_co_placement_and_audit_coverage(tmp_path: Path) -> None:
    cfg = RouterConfig()
    board = _load_synthetic_board(tmp_path, cfg)

    # Create signal vias at varied locations:
    # 1) (20.0, 35.0) in open area -> must place a new GND stitching via within <= 1.5mm
    # 2) (20.6, 35.0) right next to #1 (diff-pair partner via) -> can share the placed GND via!
    # 3) (30.5, 32.0) right next to decoupling cap C1 at (30, 32) over VDD_DDR -> decap covered!
    # 4) (37.6, 44.0) near U1 BGA edge -> must avoid all BGA balls and place collision-free GND via!
    sig_vias = [
        Via(net_id=10, pos=Point2D(20.0, 35.0), pad_mm=0.40, drill_mm=0.20, role="signal"),
        Via(net_id=11, pos=Point2D(20.6, 35.0), pad_mm=0.40, drill_mm=0.20, role="signal"),
        Via(net_id=6, pos=Point2D(30.5, 32.0), pad_mm=0.40, drill_mm=0.20, role="signal"),
        Via(net_id=7, pos=Point2D(36.8, 44.0), pad_mm=0.40, drill_mm=0.20, role="signal"),
    ]
    # Add an existing copper segment passing near (20.0, 35.8) so stitching avoids it
    existing_segs = [
        TraceSegment(
            net_id=12,
            layer="F.Cu",
            start=Point2D(18.0, 35.8),
            end=Point2D(22.0, 35.8),
            width_mm=0.14,
        )
    ]

    report = plan_stitching_vias(
        board,
        cfg,
        sig_vias,
        existing_segments=existing_segs,
        allow_decap_coverage=True,
    )
    assert report.coverage_pct == 100.0
    assert report.unprotected_count == 0
    assert len(report.stitching_vias) >= 2

    # Verify every placed stitching via has GND net, <= 1.5mm distance, and zero copper overlap
    gnd_id = board.net_name_to_id["GND"]
    for pl in report.placements:
        if pl.status == "placed":
            sv = pl.stitching_via
            assert sv is not None
            assert sv.net_id == gnd_id
            assert sv.role == "stitching"
            assert pl.distance_mm <= cfg.via_rules.return_path.max_gnd_via_distance_mm
            # Verify no overlap with any signal via, BGA pad, or existing trace segment
            sv_poly = sv.to_copper_polygon()
            for ov in sig_vias:
                assert sv_poly.distance(ov.to_copper_polygon()) >= cfg.manufacturing.min_clearance_mm
            for seg in existing_segs:
                assert sv_poly.distance(seg.to_copper_polygon()) >= cfg.manufacturing.min_clearance_mm
            for fp in board.footprints.values():
                for pad in fp.pads:
                    assert sv_poly.distance(pad.to_copper_polygon()) >= cfg.manufacturing.min_clearance_mm

    # Confirm independent hs_auditor sees 0 return-path violations on these vias!
    board.vias.extend(sig_vias)
    board.vias.extend(report.stitching_vias)
    audit = audit_board(board, cfg)
    assert [v for v in audit.return_path_violations if v.kind == "missing_stitching_or_decap"] == []


def test_global_router_congestion_ripup_resolves_bottleneck(tmp_path: Path) -> None:
    cfg = RouterConfig()
    board = _load_synthetic_board(tmp_path, cfg)
    router = GlobalRouter(board, cfg, tile_size_mm=1.0, max_iterations=10)

    # Create a tight F.Cu horizontal bottleneck at gy=32 leaving only a 1-tile F.Cu gap at gx=35
    # (capacity 1.0mm < combined demand of multiple Byte 0 nets -> forces congestion rip-up / B.Cu offload)
    for gx in range(router.grid.nx):
        if gx != 35:
            router.grid.tile_valid["F.Cu"][32, gx] = False

    target_ids = {
        board.net_name_to_id["DDR_DQ0"],
        board.net_name_to_id["DDR_DQ1"],
        board.net_name_to_id["DDR_DM0"],
        board.net_name_to_id["DDR_DQS0_P"],
        board.net_name_to_id["DDR_DQS0_N"],
    }
    res = router.route_all(target_net_ids=target_ids, plan_stitching=True)
    assert res.unrouted_net_ids == []
    assert res.overflow_edges == 0
    for nid, route in res.routes.items():
        assert route.total_vias <= 2
    assert res.stitching_report.coverage_pct == 100.0

