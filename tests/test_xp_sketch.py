"""Unit tests for CDT free-space graph & multi-topology sketch corridor planner."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import pytest
from shapely.geometry import Point, Polygon

from ddr_router.config.presets import build_preset_config
from ddr_router.io.kicad_reader import read_kicad_pcb
from ddr_router.model.geometry import Point2D
from ddr_router.xp.sketch_planner import (
    build_cdt_free_space_graph,
    plan_sketch_corridors,
    required_corridor_width_mm,
    tight_3w_corridor_width_mm,
)
from ddr_router.xp.types import (
    BundleMember,
    TopologyMode,
    XPConfig,
    bend_angle_deg,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
REAL_BOARD_PATH = REPO_ROOT / "examples" / "zynq7020_ddr3_unrouted.kicad_pcb"
KINTEX7_BOARD_PATH = REPO_ROOT / "examples" / "kintex7_7k325t_4x_ddr3_unrouted.kicad_pcb"

ALL_TOPOLOGIES: tuple[TopologyMode, ...] = (
    "fly_by",
    "t_topology",
    "daisy_chain",
    "star",
    "multidrop",
)


def _load_real_board():
    cfg = build_preset_config("JLC04161H-3313", "50_100", "fly_by")
    board = read_kicad_pcb(REAL_BOARD_PATH, cfg)
    return board, cfg


def test_required_corridor_width_formula_exact():
    xcfg_3313 = XPConfig.from_router_config(build_preset_config("JLC04161H-3313"))
    xcfg_7628 = XPConfig.from_router_config(build_preset_config("JLC04161H-7628"))

    # 11-net byte lane: 9 SE + 1 diff pair (DQS)
    byte_members = tuple(
        BundleMember(
            member_id=f"DQ{i}",
            is_diff=False,
            net_ids=(i,),
            net_names=(f"DQ{i}",),
            width_mm=xcfg_3313.se_width_mm,
            outer_clearance_mm=xcfg_3313.intra_group_gap_mm,
            group_kind="BYTE0",
        )
        for i in range(9)
    ) + (
        BundleMember(
            member_id="DQS0",
            is_diff=True,
            net_ids=(10, 11),
            net_names=("DQS0_P", "DQS0_N"),
            width_mm=xcfg_3313.diff_width_mm,
            diff_gap_mm=xcfg_3313.diff_gap_mm,
            outer_clearance_mm=xcfg_3313.inter_group_gap_mm,
            group_kind="BYTE0",
        ),
    )

    expected_3313 = 9 * (0.140 + 3.0 * 0.140) + 1 * (2.0 * 0.120 + 0.180 + 5.0 * 0.140) + 1.2
    assert required_corridor_width_mm(byte_members, xcfg_3313, 1.2) == pytest.approx(expected_3313, abs=1e-4)

    expected_7628 = 9 * (0.340 + 3.0 * 0.340) + 1 * (2.0 * 0.200 + 0.180 + 5.0 * 0.340) + 1.2
    assert required_corridor_width_mm(byte_members, xcfg_7628, 1.2) == pytest.approx(expected_7628, abs=1e-4)
    assert tight_3w_corridor_width_mm(byte_members, xcfg_3313) < required_corridor_width_mm(byte_members, xcfg_3313, 0.0)


def test_cdt_free_space_graph_filters_obstacles_and_keepouts():
    board, cfg = _load_real_board()
    xcfg = XPConfig.from_router_config(cfg)
    keepout = Polygon([(32.0, 28.0), (40.0, 28.0), (40.0, 35.0), (32.0, 35.0)])

    cdt_f = build_cdt_free_space_graph(board, "F.Cu", xcfg, extra_keepouts=[keepout], include_passives=True)
    cdt_b = build_cdt_free_space_graph(board, "B.Cu", xcfg, extra_keepouts=[keepout], include_passives=False)

    assert cdt_f.triangle_count > 50
    assert cdt_f.free_edge_count > 50
    assert cdt_b.triangle_count > 50
    assert cdt_b.free_edge_count > 50

    # Centers of BGAs U1, U2, U3 and the explicit keepout must NOT be free
    for ref in ("U1", "U2", "U3"):
        c = board.bgas[ref].center
        assert not cdt_f.is_point_free(c)
        assert not cdt_b.is_point_free(c)
    assert not cdt_f.is_point_free(Point2D(36.0, 31.5))
    assert not cdt_b.is_point_free(Point2D(36.0, 31.5))

    # Open north highway directly above U2 must be free with exact DRAM-to-edge width (~12.45 mm)
    free_pt = Point2D(23.0, 8.0)
    assert cdt_b.is_point_free(free_pt)
    w_vert = cdt_b.free_width_at(free_pt, (1.0, 0.0))
    assert 10.0 < w_vert < 14.0  # DRAM top (13.2 - 0.25 margin) minus safe edge (0.5) => ~12.45 mm

    # Central gap between U2 and U3 shooting down hits the keepout at Y=28.0 => ~27.5 mm
    w_gap = cdt_b.free_width_at(Point2D(36.0, 8.0), (1.0, 0.0))
    assert 26.0 < w_gap < 29.0

    # Pathfinding around keepout must avoid the keepout interior
    path = cdt_b.find_channel_path(Point2D(29.0, 31.5), Point2D(43.0, 31.5), required_width_mm=2.0)
    assert len(path) >= 2
    assert path[0].distance_to(Point2D(29.0, 31.5)) < 1e-3
    assert path[-1].distance_to(Point2D(43.0, 31.5)) < 1e-3
    for pt in path[1:-1]:
        assert not keepout.contains(Point(pt.x, pt.y))


@pytest.mark.parametrize("mode", ALL_TOPOLOGIES)
def test_all_five_topologies_valid_non_overlapping_with_bays(mode: TopologyMode):
    board, cfg = _load_real_board()
    cfg.topology.addr_cmd_ctrl_clock.mode = mode
    xcfg = XPConfig.from_router_config(cfg)

    plan = plan_sketch_corridors(board, cfg, xcfg, topology_mode=mode)

    assert plan.topology_mode == mode
    assert plan.stackup_preset == "JLC04161H-3313"
    assert plan.cdt_triangle_count > 100
    assert plan.cdt_free_edges > 100

    # Zero significant same-layer corridor polygon overlaps
    assert plan.diagnostics["same_layer_overlap_pairs"] == [], (
        f"{mode} had same-layer corridor overlaps: {plan.diagnostics['same_layer_overlap_pairs']}"
    )

    by_id: Dict[str, object] = {c.corridor_id: c for c in plan.corridors}
    # All 4 byte lanes present, direct (NO giant outer-perimeter loops), non-overlapping
    for bid in ("BYTE0", "BYTE1", "BYTE2", "BYTE3"):
        assert bid in by_id
        bc = by_id[bid]
        assert bc.layer == "F.Cu"
        assert len(bc.polygon_xy) >= 4
        assert len(bc.accordion_bays) >= 1
        assert bc.slack_mm == pytest.approx(bc.available_width_mm - bc.required_width_mm, abs=1e-3)
        # Ensure direct U1 <-> DRAM routing (no wrap loops near board outer edges X<10 or X>62 or Y>45)
        for pt in bc.centerline:
            assert 12.0 <= pt.x <= 60.0, f"{bid} strayed horizontally to {pt}"
            assert 22.0 <= pt.y <= 42.0, f"{bid} strayed vertically to {pt}"

    # Verify every corridor polygon is valid and stays inside the 72x64 mm board outline
    assert board.outline is not None
    outline_buf = board.outline.buffer(0.05)
    for corr in plan.corridors:
        assert len(corr.polygon_xy) >= 4
        poly = Polygon(corr.polygon_xy)
        assert poly.is_valid and poly.area > 0.2
        assert outline_buf.covers(poly), f"{corr.corridor_id} extends outside board outline"
        assert len(corr.accordion_bays) >= 1
        # Check main trunk/branch centerlines use obtuse (>= 125 deg) chamfered bends
        if corr.branch_role in ("trunk", "u2_branch", "u3_branch", "spoke"):
            pts = corr.centerline
            for i in range(1, len(pts) - 1):
                ang = bend_angle_deg(pts[i - 1], pts[i], pts[i + 1])
                assert ang >= 120.0, f"{mode}/{corr.corridor_id} sharp bend {ang:.1f} deg at {pts[i]}"

    # Check topology-specific invariants
    acc_corrs = [c for c in plan.corridors if c.group_kind == "ACC"]
    assert len(acc_corrs) >= 1
    if mode == "fly_by":
        roles = {c.branch_role for c in acc_corrs}
        assert {"trunk", "drop_tap", "vtt_tail"}.issubset(roles)
        assert plan.diagnostics["topology"]["north_highway_y_mm"] < 13.0
    elif mode == "t_topology":
        td = plan.diagnostics["topology"]
        assert td["branch_mismatch_mm"] <= 0.50
        assert td["junction_m"][1] < 13.0
        assert abs(td["junction_m"][0] - 0.5 * (23.1 + 49.1)) < 0.5
    elif mode == "daisy_chain":
        assert plan.diagnostics["topology"]["stub_count"] == 0
        assert all(c.branch_role != "drop_tap" for c in acc_corrs)
        cy = plan.diagnostics["topology"]["chain_y_mm"]
        assert 13.5 <= cy <= 21.5
    elif mode == "star":
        sd = plan.diagnostics["topology"]
        assert sd["spoke_mismatch_mm"] <= 0.50
        hub_y = sd["hub_point"][1]
        assert 25.5 <= hub_y <= 38.5
    elif mode == "multidrop":
        md = plan.diagnostics["topology"]
        assert md["spine_y_mm"] > 25.2
        assert md["spine_y_mm"] < 39.2
        assert any(c.branch_role == "drop_tap" for c in acc_corrs)


def test_five_topologies_are_geometrically_distinct():
    board, cfg = _load_real_board()
    signatures = {}
    for mode in ALL_TOPOLOGIES:
        plan = plan_sketch_corridors(board, cfg, topology_mode=mode)
        acc_corrs = [c for c in plan.corridors if c.group_kind == "ACC"]
        sig = tuple(
            (
                c.branch_role,
                round(sum(p.y for p in c.centerline) / len(c.centerline), 1),
                round(sum(p.x for p in c.centerline) / len(c.centerline), 1),
            )
            for c in acc_corrs
        )
        signatures[mode] = sig

    # Every pair of topologies must produce a distinct geometric signature
    modes = list(ALL_TOPOLOGIES)
    for i in range(len(modes)):
        for j in range(i + 1, len(modes)):
            assert signatures[modes[i]] != signatures[modes[j]], (
                f"{modes[i]} and {modes[j]} produced identical ACC/CK signatures!"
            )


def test_jlc7628_honestly_flags_oversubscribed_corridors():
    cfg_7628 = build_preset_config("JLC04161H-7628", "50_100", "fly_by")
    board = read_kicad_pcb(REAL_BOARD_PATH, cfg_7628)
    plan = plan_sketch_corridors(board, cfg_7628)

    oversub = [c for c in plan.corridors if c.oversubscribed]
    assert len(oversub) >= 1
    assert any("OVERSUBSCRIBED" in w and "JLC04161H-7628" in w for w in plan.warnings)
    for c in oversub:
        assert c.slack_mm < 0.0
        assert c.required_width_mm > c.available_width_mm


def test_synthetic_arbitrary_board_works(tmp_path):
    from conftest import make_synthetic_ddr_pcb

    pcb_path = tmp_path / "synth_80x60.kicad_pcb"
    pcb_path.write_text(make_synthetic_ddr_pcb(), encoding="utf-8")
    cfg = build_preset_config("JLC04161H-3313", "50_100", "t_topology")
    board = read_kicad_pcb(pcb_path, cfg)

    plan = plan_sketch_corridors(board, cfg, topology_mode="t_topology")
    assert plan.cdt_triangle_count > 30
    assert len(plan.corridors) >= 3
    assert plan.diagnostics["same_layer_overlap_pairs"] == []
    assert plan.diagnostics["topology"]["branch_mismatch_mm"] <= 0.50


@pytest.mark.parametrize("mode", ALL_TOPOLOGIES)
def test_live_stage1_escape_to_stage2_sketch_seam(mode: TopologyMode):
    from ddr_router.xp.ordered_escape import run_ordered_escape

    board, cfg = _load_real_board()
    cfg.topology.addr_cmd_ctrl_clock.mode = mode
    xcfg = XPConfig.from_router_config(cfg)

    esc = run_ordered_escape(board, cfg, xcfg)
    assert len(esc.portals) >= 167
    assert esc.diff_pair_via_parity_ok

    plan = plan_sketch_corridors(board, cfg, xcfg, esc, topology_mode=mode)
    assert plan.diagnostics["same_layer_overlap_pairs"] == []

    seam = plan.diagnostics["portal_seam_alignment"]
    assert "ACC_CK@U1" in seam
    assert seam["ACC_CK@U1"]["centroid_to_endpoint_mm"] <= 1.0
    for key in ("BYTE0@U1", "BYTE1@U1", "BYTE2@U1", "BYTE3@U1"):
        assert key in seam
        assert seam[key]["centroid_to_endpoint_mm"] <= 1.0
        assert seam[key]["mean_portal_to_poly_mm"] <= 1.5

    if mode == "t_topology":
        assert plan.diagnostics["topology"]["branch_mismatch_mm"] <= 0.05
    elif mode == "star":
        assert plan.diagnostics["topology"]["spoke_mismatch_mm"] <= 0.05
    elif mode == "daisy_chain":
        assert plan.diagnostics["topology"]["stub_count"] == 0


def _load_kintex7_board(stackup: str = "JLC04161H-3313", mode: TopologyMode = "fly_by"):
    cfg = build_preset_config(stackup, "50_100", mode)  # type: ignore[arg-type]
    cfg.topology.addr_cmd_ctrl_clock.dram_order = ["U2", "U3", "U4", "U5"]
    board = read_kicad_pcb(KINTEX7_BOARD_PATH, cfg)
    return board, cfg


@pytest.mark.parametrize("mode", ALL_TOPOLOGIES)
def test_kintex7_4x_inline_all_five_topologies(mode: TopologyMode):
    board, cfg = _load_kintex7_board("JLC04161H-3313", mode)
    xcfg = XPConfig.from_router_config(cfg)

    plan = plan_sketch_corridors(board, cfg, xcfg, topology_mode=mode)
    assert plan.topology_mode == mode
    assert plan.cdt_triangle_count > 500
    assert plan.cdt_free_edges > 500
    assert plan.diagnostics["same_layer_overlap_pairs"] == [], (
        f"Kintex-7 {mode} overlaps: {plan.diagnostics['same_layer_overlap_pairs']}"
    )

    by_id = {c.corridor_id: c for c in plan.corridors}
    # All 8 byte lanes BYTE0..7 must be present, non-overlapping on F.Cu, with AccordionBays
    for i in range(8):
        bid = f"BYTE{i}"
        assert bid in by_id, f"Missing {bid} on Kintex-7 4x DDR3"
        bc = by_id[bid]
        assert bc.layer == "F.Cu"
        assert len(bc.polygon_xy) >= 4
        assert len(bc.accordion_bays) >= 1
        assert bc.slack_mm == pytest.approx(bc.available_width_mm - bc.required_width_mm, abs=1e-3)

    # All polygons valid and inside 108 x 80 mm outline
    assert board.outline is not None
    outline_buf = board.outline.buffer(0.05)
    for corr in plan.corridors:
        poly = Polygon(corr.polygon_xy)
        assert poly.is_valid and poly.area > 0.2
        assert outline_buf.covers(poly), f"{corr.corridor_id} outside 108x80 mm outline"
        assert len(corr.accordion_bays) >= 1

    td = plan.diagnostics["topology"]
    if mode == "fly_by":
        assert td["tap_count"] == 4
        assert td["dram_sequence"] == ["U2", "U3", "U4", "U5"]
        assert td["north_highway_y_mm"] < 15.0
    elif mode == "t_topology":
        assert td["levels"] == 2
        assert td["l1_mismatch_mm"] <= 0.50
        assert td["l2_mismatch_mm"] <= 0.50
        assert td["branch_mismatch_mm"] <= 0.50
        assert set(td["leaf_lengths_mm"].keys()) == {"U2", "U3", "U4", "U5"}
    elif mode == "daisy_chain":
        assert td["stub_count"] == 0
        assert td["dram_sequence"] == ["U2", "U3", "U4", "U5"]
        assert all(c.branch_role != "drop_tap" for c in plan.corridors if c.group_kind == "ACC")
    elif mode == "star":
        spokes = [c for c in plan.corridors if c.branch_role == "spoke" and c.corridor_id.startswith("ACC_CK_STAR_SPOKE_")]
        assert len(spokes) == 4
        assert td["spoke_mismatch_mm"] <= 0.50
        # Inner U3/U4 spokes get deeper accordion bays than outer U2/U5 spokes
        by_s = {c.corridor_id: c for c in spokes}
        assert by_s["ACC_CK_STAR_SPOKE_U3"].accordion_bays[0].available_depth_mm > by_s["ACC_CK_STAR_SPOKE_U2"].accordion_bays[0].available_depth_mm
    elif mode == "multidrop":
        taps = [c for c in plan.corridors if c.branch_role == "drop_tap"]
        assert len(taps) == 4
        assert 27.6 < td["spine_y_mm"] < 42.5


def test_kintex7_jlc7628_honestly_flags_oversubscribed():
    board, cfg = _load_kintex7_board("JLC04161H-7628", "fly_by")
    plan = plan_sketch_corridors(board, cfg, topology_mode="fly_by")
    assert plan.diagnostics["same_layer_overlap_pairs"] == []
    assert all(c.oversubscribed for c in plan.corridors)
    assert any("JLC04161H-7628" in w and "OVERSUBSCRIBED" in w for w in plan.warnings)
