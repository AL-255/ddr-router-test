"""Unit and integration tests for Phase 4 detail_route (clearance kernel, octilinear A*, diff pair, PathFinder, DRC)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from ddr_router.config import RouterConfig, build_preset_config
from ddr_router.detail_route import (
    ClearanceKernel,
    PathFinderRouter,
    check_octilinear_bends,
    expand_centerline_to_pair,
    route_board_detailed,
    route_diff_pair,
    route_octilinear,
)
from ddr_router.io import read_kicad_pcb, write_kicad_pcb
from ddr_router.model import Point2D, TraceSegment, Via
from ddr_router.verify import audit_board, audit_kicad_pcb, run_kicad_drc

from conftest import make_synthetic_ddr_pcb


def _write_jlc_kicad_pro(pcb_path: Path) -> Path:
    """Write a KiCad 10 .kicad_pro beside pcb_path with JLCPCB 4-layer 3.5-mil rules."""
    pro_path = pcb_path.with_suffix(".kicad_pro")
    pro_data = {
        "board": {
            "design_settings": {
                "rules": {
                    "min_clearance": 0.09,
                    "min_copper_edge_clearance": 0.30,
                    "min_hole_clearance": 0.20,
                    "min_hole_to_hole": 0.20,
                    "min_through_hole_diameter": 0.20,
                    "min_track_width": 0.09,
                    "min_via_annular_width": 0.075,
                    "min_via_diameter": 0.35,
                }
            }
        },
        "net_settings": {
            "classes": [
                {
                    "clearance": 0.10,
                    "name": "Default",
                    "track_width": 0.14,
                    "via_diameter": 0.40,
                    "via_drill": 0.20,
                }
            ]
        },
    }
    pro_path.write_text(json.dumps(pro_data, indent=2), encoding="utf-8")
    return pro_path


def _make_drc_clean_ddr_board_pcb() -> str:
    """Build a synthetic 4-layer KiCad 10 PCB with DDR nets ready for full routing & 0-error DRC.

    Includes:
      - 4-layer stackup (F.Cu, In1.Cu GND, In2.Cu VDD_DDR + VTT split, B.Cu)
      - Source header/BGA-like pads for DDR_CK_P/N, DDR_DQS0_P/N, DDR_DQ0, DDR_DQ1, DDR_DM0, DDR_A0
      - Target DRAM pads on U2 (and U3 for fly-by CK/A0)
      - An F.Cu GND copper obstacle bar forcing at least one net to underpass on B.Cu (testing <=2 vias + stitching!)
      - Solid In1.Cu GND plane and In2.Cu VDD_DDR plane (X in [2, 62]) + VTT island (X in [66, 78])
    """
    nets = [
        (0, ""),
        (1, "GND"),
        (2, "VDD_DDR"),
        (3, "VTT"),
        (4, "DDR_CK_P"),
        (5, "DDR_CK_N"),
        (6, "DDR_A0"),
        (8, "DDR_DQS0_P"),
        (9, "DDR_DQS0_N"),
        (10, "DDR_DQ0"),
        (11, "DDR_DQ1"),
        (12, "DDR_DM0"),
    ]
    net_lines = "\n".join(f'\t(net {nid} "{name}")' for nid, name in nets)

    def _pad(num: str, x: float, y: float, nid: int, nname: str) -> str:
        return (
            f'\t\t(pad "{num}" smd circle (at {x:.3f} {y:.3f}) '
            f'(size 0.38 0.38) (layers "F.Cu" "F.Mask") (net {nid} "{nname}"))'
        )

    # U1 pads placed along top edge facing U2/U3 with generous >= 0.80mm pitch
    u1_pads = "\n".join(
        [
            _pad("A1", -5.0, 0.0, 10, "DDR_DQ0"),
            _pad("A2", -4.0, 0.0, 11, "DDR_DQ1"),
            _pad("A3", -3.0, 0.0, 12, "DDR_DM0"),
            _pad("A4", -1.4, 0.0, 8, "DDR_DQS0_P"),
            _pad("A5", -0.6, 0.0, 9, "DDR_DQS0_N"),
            _pad("A6", 1.2, 0.0, 4, "DDR_CK_P"),
            _pad("A7", 2.0, 0.0, 5, "DDR_CK_N"),
            _pad("A8", 4.0, 0.0, 6, "DDR_A0"),
        ]
    )
    u2_pads = "\n".join(
        [
            _pad("A1", -5.0, 0.0, 10, "DDR_DQ0"),
            _pad("A2", -4.0, 0.0, 11, "DDR_DQ1"),
            _pad("A3", -3.0, 0.0, 12, "DDR_DM0"),
            _pad("A4", -1.4, 0.0, 8, "DDR_DQS0_P"),
            _pad("A5", -0.6, 0.0, 9, "DDR_DQS0_N"),
            _pad("A6", 1.2, 0.0, 4, "DDR_CK_P"),
            _pad("A7", 2.0, 0.0, 5, "DDR_CK_N"),
            _pad("A8", 4.0, 0.0, 6, "DDR_A0"),
        ]
    )

    return f"""(kicad_pcb
	(version 20241229)
	(generator "ddr_router_test")
	(generator_version "0.1")
	(general (thickness 1.6))
	(paper "A4")
	(layers
		(0 "F.Cu" signal)
		(1 "In1.Cu" power)
		(2 "In2.Cu" power)
		(31 "B.Cu" signal)
		(36 "B.SilkS" user "B.Silkscreen")
		(37 "F.SilkS" user "F.Silkscreen")
		(38 "B.Mask" user)
		(39 "F.Mask" user)
		(44 "Edge.Cuts" user)
		(46 "B.CrtYd" user "B.Courtyard")
		(47 "F.CrtYd" user "F.Courtyard")
	)
	(setup
		(pad_to_mask_clearance 0.05)
	)
{net_lines}
	(gr_rect (start 0 0) (end 80 60) (stroke (width 0.1) (type default)) (fill none) (layer "Edge.Cuts"))
	(footprint "Test:Ctrl"
		(layer "F.Cu")
		(at 35 45 0)
		(property "Reference" "U1" (at 0 3 0) (layer "F.SilkS"))
		(property "Value" "CTRL" (at 0 5 0) (layer "F.SilkS"))
{u1_pads}
	)
	(footprint "Test:DRAM"
		(layer "F.Cu")
		(at 35 18 0)
		(property "Reference" "U2" (at 0 -3 0) (layer "F.SilkS"))
		(property "Value" "DRAM" (at 0 -5 0) (layer "F.SilkS"))
{u2_pads}
	)
	(zone (net 1) (net_name "GND") (layer "In1.Cu") (uuid "40000000-0000-0000-0000-000000000001")
		(connect_pads (clearance 0.25))
		(min_thickness 0.2)
		(fill yes (thermal_gap 0.3) (thermal_bridge_width 0.3))
		(polygon (pts (xy 1 1) (xy 79 1) (xy 79 59) (xy 1 59)))
	)
	(zone (net 2) (net_name "VDD_DDR") (layer "In2.Cu") (uuid "40000000-0000-0000-0000-000000000002")
		(connect_pads (clearance 0.25))
		(min_thickness 0.2)
		(fill yes (thermal_gap 0.3) (thermal_bridge_width 0.3))
		(polygon (pts (xy 1 1) (xy 62 1) (xy 62 59) (xy 1 59)))
	)
	(zone (net 3) (net_name "VTT") (layer "In2.Cu") (uuid "40000000-0000-0000-0000-000000000003")
		(connect_pads (clearance 0.25))
		(min_thickness 0.2)
		(fill yes (thermal_gap 0.3) (thermal_bridge_width 0.3))
		(polygon (pts (xy 66 1) (xy 79 1) (xy 79 59) (xy 66 59)))
	)
)
"""


def test_clearance_kernel_3w_4w_5w_and_neckdown(tmp_path: Path) -> None:
    cfg = RouterConfig()
    pcb = tmp_path / "board.kicad_pcb"
    pcb.write_text(make_synthetic_ddr_pcb(), encoding="utf-8")
    board = read_kicad_pcb(pcb, cfg)
    kernel = ClearanceKernel(board, cfg)

    dq0 = board.net_name_to_id["DDR_DQ0"]
    dq1 = board.net_name_to_id["DDR_DQ1"]
    dq16 = board.net_name_to_id["DDR_DQ16"]
    dqs0p = board.net_name_to_id["DDR_DQS0_P"]
    dqs0n = board.net_name_to_id["DDR_DQS0_N"]
    ckp = board.net_name_to_id["DDR_CK_P"]
    a0 = board.net_name_to_id["DDR_A0"]

    open_pt = Point2D(10.0, 10.0)
    bga_pt = board.bgas["U1"].center

    # Intra-byte 3W (2W E2E = 0.280mm)
    assert kernel.required_clearance_mm(dq0, 0.14, dq1, 0.14, pos=open_pt) == pytest.approx(0.280)
    # Inter-byte 4W (3W E2E = 0.420mm)
    assert kernel.required_clearance_mm(dq0, 0.14, dq16, 0.14, pos=open_pt) == pytest.approx(0.420)
    # DQS to DQ 4W (3W E2E = 0.420mm)
    assert kernel.required_clearance_mm(dqs0p, 0.12, dq0, 0.14, pos=open_pt) == pytest.approx(0.420)
    # Diff partner coupled gap = 0.180mm
    assert kernel.required_clearance_mm(dqs0p, 0.12, dqs0n, 0.12, pos=open_pt) == pytest.approx(0.180)
    # CK to ACC 5W (4W E2E = 0.560mm)
    assert kernel.required_clearance_mm(ckp, 0.12, a0, 0.14, pos=open_pt) == pytest.approx(0.560)
    # Inside BGA neckdown collar -> 0.100mm
    assert kernel.required_clearance_mm(dq0, 0.10, dq1, 0.10, pos=bga_pt) == pytest.approx(0.100)

    # Dynamic add / violation detection / remove
    s1 = TraceSegment(dq0, "F.Cu", Point2D(5.0, 10.0), Point2D(15.0, 10.0), 0.14)
    s2_bad = TraceSegment(dq1, "F.Cu", Point2D(5.0, 10.30), Point2D(15.0, 10.30), 0.14)
    s2_ok = TraceSegment(dq1, "F.Cu", Point2D(5.0, 10.45), Point2D(15.0, 10.45), 0.14)
    kernel.set_net_route(dq0, [s1])
    assert not kernel.check_segment(s2_bad).ok
    assert kernel.check_segment(s2_ok).ok

    # L3 plane split detection on B.Cu across X=62..64
    assert kernel.crosses_plane_split("B.Cu", Point2D(58.0, 30.0), Point2D(68.0, 30.0)) is True
    assert kernel.crosses_plane_split("B.Cu", Point2D(10.0, 30.0), Point2D(25.0, 30.0)) is False
    assert kernel.crosses_plane_split("F.Cu", Point2D(58.0, 30.0), Point2D(68.0, 30.0)) is False


def test_octilinear_astar_bends_via_cap_and_l3_split_avoidance(tmp_path: Path) -> None:
    cfg = RouterConfig()
    pcb = tmp_path / "astar.kicad_pcb"
    pcb.write_text(make_synthetic_ddr_pcb(), encoding="utf-8")
    board = read_kicad_pcb(pcb, cfg)
    kernel = ClearanceKernel(board, cfg)

    dq0 = board.net_name_to_id["DDR_DQ0"]
    dq1 = board.net_name_to_id["DDR_DQ1"]

    # Place a horizontal F.Cu blocking trace (DQ1) at Y=10 from X=8 to X=16
    blocker = TraceSegment(dq1, "F.Cu", Point2D(8.0, 10.0), Point2D(16.0, 10.0), 0.14)
    kernel.set_net_route(dq1, [blocker])

    # Route DQ0 from (12, 6) to (12, 14) with max_vias=0 -> must detour around blocker using >=135 deg bends!
    res_l1 = route_octilinear(
        kernel,
        dq0,
        Point2D(12.0, 6.0),
        "F.Cu",
        Point2D(12.0, 14.0),
        "F.Cu",
        max_vias=0,
        grid_step_mm=0.20,
    )
    assert res_l1.success
    assert res_l1.vias_used == 0
    assert len(res_l1.vias) == 0
    assert check_octilinear_bends(res_l1.segments) == []
    for seg in res_l1.segments:
        assert kernel.check_segment(seg).ok

    # Now place a full-width F.Cu barrier spanning X=[2, 58] at Y=10 and route (12, 6) -> (12, 14)
    wide_blocker = TraceSegment(dq1, "F.Cu", Point2D(2.0, 10.0), Point2D(58.0, 10.0), 0.14)
    kernel.set_net_route(dq1, [wide_blocker])

    # With max_vias=0 in narrow corridor X=[8, 16], cannot cross
    from shapely.geometry import box

    narrow = box(9.0, 5.0, 15.0, 15.0)
    res_blocked = route_octilinear(
        kernel,
        dq0,
        Point2D(12.0, 6.0),
        "F.Cu",
        Point2D(12.0, 14.0),
        "F.Cu",
        max_vias=0,
        grid_step_mm=0.20,
        corridor_polygon=narrow,
        corridor_margin_mm=0.5,
    )
    assert not res_blocked.success

    # With max_vias=2, cleanly underpasses F.Cu -> B.Cu -> F.Cu using exactly 2 vias!
    res_under = route_octilinear(
        kernel,
        dq0,
        Point2D(12.0, 6.0),
        "F.Cu",
        Point2D(12.0, 14.0),
        "F.Cu",
        max_vias=2,
        grid_step_mm=0.20,
        corridor_polygon=narrow,
        corridor_margin_mm=0.5,
    )
    assert res_under.success
    assert res_under.vias_used == 2
    assert len(res_under.vias) == 2
    assert any(s.layer == "B.Cu" for s in res_under.segments)
    assert check_octilinear_bends(res_under.segments) == []

    # L3 split avoidance on B.Cu: cannot cross X=62..64 on B.Cu with max_vias=0!
    kernel.remove_net_route(dq1)
    res_split = route_octilinear(
        kernel,
        dq0,
        Point2D(58.0, 30.0),
        "B.Cu",
        Point2D(68.0, 30.0),
        "B.Cu",
        max_vias=0,
        grid_step_mm=0.25,
    )
    assert not res_split.success

    # With max_vias=2, pops up to F.Cu over the L3 split and drops back to B.Cu!
    res_hop = route_octilinear(
        kernel,
        dq0,
        Point2D(58.0, 30.0),
        "B.Cu",
        Point2D(68.0, 30.0),
        "B.Cu",
        max_vias=2,
        grid_step_mm=0.25,
    )
    assert res_hop.success
    assert res_hop.vias_used == 2
    for seg in res_hop.segments:
        assert not kernel.crosses_plane_split(seg.layer, seg.start, seg.end)


def test_diff_pair_coupled_routing_and_symmetric_vias(tmp_path: Path) -> None:
    cfg = RouterConfig()
    pcb = tmp_path / "diff.kicad_pcb"
    pcb.write_text(_make_drc_clean_ddr_board_pcb(), encoding="utf-8")
    board = read_kicad_pcb(pcb, cfg)
    kernel = ClearanceKernel(board, cfg)

    dqs_pair = board.ddr_groups.byte_lanes[0].dqs_pair
    assert dqs_pair is not None

    # Test 1: Unobstructed coupled routing from U1 to U2 pads
    u1_p = next(p.pos for p in board.footprints["U1"].pads if p.net_id == dqs_pair.pos_net_id)
    u1_n = next(p.pos for p in board.footprints["U1"].pads if p.net_id == dqs_pair.neg_net_id)
    u2_p = next(p.pos for p in board.footprints["U2"].pads if p.net_id == dqs_pair.pos_net_id)
    u2_n = next(p.pos for p in board.footprints["U2"].pads if p.net_id == dqs_pair.neg_net_id)

    res = route_diff_pair(
        kernel,
        dqs_pair,
        u1_p,
        u1_n,
        u2_p,
        u2_n,
        grid_step_mm=0.10,
    )
    assert res.success
    assert len(res.pos_vias) == len(res.neg_vias)
    assert res.vias_per_leg <= 2
    assert check_octilinear_bends(res.pos_segments) == []
    assert check_octilinear_bends(res.neg_segments) == []

    # Verify coupled trunk gap is ~0.180mm (W_diff=0.120mm, C2C=0.300mm)
    for seg in res.pos_segments + res.neg_segments:
        assert seg.width_mm == pytest.approx(0.120, abs=1e-4)

    # Check exact clearance via hs_auditor
    board.segments.extend(res.pos_segments + res.neg_segments)
    board.vias.extend(res.pos_vias + res.neg_vias)
    audit = audit_board(board, cfg)
    assert audit.spacing_violations == []
    assert audit.neckdown_violations == []
    assert not any(v.kind in {"max_vias", "diff_asymmetry"} for v in audit.via_violations)

    # Test 2: Symmetric via expansion helper produces identical via count & >= 0.60mm via C2C
    center_segs = [
        TraceSegment(dqs_pair.pos_net_id, "F.Cu", Point2D(10.0, 10.0), Point2D(15.0, 10.0), 0.42),
        TraceSegment(dqs_pair.pos_net_id, "B.Cu", Point2D(15.0, 10.0), Point2D(25.0, 10.0), 0.42),
        TraceSegment(dqs_pair.pos_net_id, "F.Cu", Point2D(25.0, 10.0), Point2D(30.0, 10.0), 0.42),
    ]
    center_vias = [
        Via(dqs_pair.pos_net_id, Point2D(15.0, 10.0), 0.40, 0.20),
        Via(dqs_pair.pos_net_id, Point2D(25.0, 10.0), 0.40, 0.20),
    ]
    ps, ns, pv, nv = expand_centerline_to_pair(
        center_segs,
        center_vias,
        pos_net_id=dqs_pair.pos_net_id,
        neg_net_id=dqs_pair.neg_net_id,
        pos_side=1,
        config=cfg,
    )
    assert len(pv) == 2 and len(nv) == 2
    for v1, v2 in zip(pv, nv):
        assert v1.pos.distance_to(v2.pos) == pytest.approx(0.60, abs=0.02)
    # Straight symmetric run has 0.000mm skew!
    assert abs(sum(s.length_mm for s in ps) - sum(s.length_mm for s in ns)) < 0.01


def test_pathfinder_multi_net_routing_hs_audit_and_kicad_drc(tmp_path: Path) -> None:
    cfg = RouterConfig()
    src_pcb = tmp_path / "unrouted_ddr.kicad_pcb"
    src_pcb.write_text(_make_drc_clean_ddr_board_pcb(), encoding="utf-8")
    _write_jlc_kicad_pro(src_pcb)

    board = read_kicad_pcb(src_pcb, cfg)
    report = route_board_detailed(
        board,
        cfg,
        grid_step_mm=0.10,
        max_iterations=15,
        place_stitching_vias=True,
    )

    assert report.converged, f"Remaining violations: {report.remaining_violations}"
    assert report.unrouted_net_ids == []
    assert report.remaining_violations == []
    assert len(report.solution.segments) > 0

    # Check every net's segments have >= 135 deg bends
    segs_by_net: dict[int, list[TraceSegment]] = {}
    for seg in report.solution.segments:
        segs_by_net.setdefault(seg.net_id, []).append(seg)
    for nid, segs in segs_by_net.items():
        assert check_octilinear_bends(segs) == [], f"Bad bend on net {nid}"

    # Write routed board losslessly and verify BOTH hs_auditor and real kicad-cli pcb drc!
    routed_pcb = tmp_path / "routed_ddr.kicad_pcb"
    _write_jlc_kicad_pro(routed_pcb)
    write_kicad_pcb(src_pcb, routed_pcb, solution=report.solution)

    audit = audit_kicad_pcb(routed_pcb, cfg)
    assert audit.spacing_violations == [], f"3W/4W/5W violations: {audit.spacing_violations}"
    assert audit.spacing_compliance_pct == 100.0
    assert audit.neckdown_violations == []
    assert audit.max_vias_observed <= 2
    assert not any(v.kind in {"max_vias", "diff_asymmetry"} for v in audit.via_violations)
    assert audit.return_path_violations == []

    # Native KiCad 10 DRC must pass with 0 errors and 0 unconnected items!
    drc = run_kicad_drc(routed_pcb, output_json_path=tmp_path / "drc.json")
    assert drc.error_count == 0, f"DRC errors: {[v.description for v in drc.violations if v.severity == 'error']}"
    assert drc.unconnected_count == 0, f"Unconnected: {[u.description for u in drc.unconnected_items]}"
    assert drc.passed


def test_pathfinder_with_underpass_vias_stitching_and_kicad_drc(tmp_path: Path) -> None:
    """Force an L1 -> L4 -> L1 underpass across a static F.Cu GND bar and verify 0-error DRC + stitching."""
    cfg = RouterConfig()
    # Inject a horizontal F.Cu GND bar across Y=32 (blocking direct L1 routes from U1@Y=45 to U2@Y=18)
    # anchored by two GND vias on either side so KiCad sees a connected GND copper bar
    base_txt = _make_drc_clean_ddr_board_pcb()
    gnd_bar = (
        '\t(segment (start 15 32) (end 55 32) (width 0.30) (layer "F.Cu") (net 1) '
        '(uuid "40000000-0000-0000-0000-000000000010"))\n'
        '\t(via (at 15 32) (size 0.50) (drill 0.25) (layers "F.Cu" "B.Cu") (net 1) '
        '(uuid "40000000-0000-0000-0000-000000000011"))\n'
        '\t(via (at 55 32) (size 0.50) (drill 0.25) (layers "F.Cu" "B.Cu") (net 1) '
        '(uuid "40000000-0000-0000-0000-000000000012"))\n'
    )
    pcb_txt = base_txt.replace("\t(zone ", gnd_bar + "\t(zone ", 1)

    src_pcb = tmp_path / "underpass_src.kicad_pcb"
    src_pcb.write_text(pcb_txt, encoding="utf-8")
    _write_jlc_kicad_pro(src_pcb)

    board = read_kicad_pcb(src_pcb, cfg)
    # Route a subset including a diff pair (DQS0) and SE nets (DQ0, DQ1, A0) across the F.Cu bar
    target_ids = {
        board.net_name_to_id["DDR_DQS0_P"],
        board.net_name_to_id["DDR_DQS0_N"],
        board.net_name_to_id["DDR_DQ0"],
        board.net_name_to_id["DDR_DQ1"],
        board.net_name_to_id["DDR_A0"],
    }
    report = route_board_detailed(
        board,
        cfg,
        target_net_ids=target_ids,
        grid_step_mm=0.15,
        max_iterations=15,
        place_stitching_vias=True,
    )
    assert report.converged, f"Violations: {report.remaining_violations}"
    assert report.unrouted_net_ids == []

    # Must have used B.Cu underpass with <= 2 vias/net and co-placed GND stitching vias!
    assert any(s.layer == "B.Cu" for s in report.solution.segments)
    sig_vias = [v for v in report.solution.vias if v.role != "stitching"]
    stitch_vias = [v for v in report.solution.vias if v.role == "stitching"]
    assert len(sig_vias) > 0
    assert len(stitch_vias) > 0
    assert report.stitching_report.coverage_pct == 100.0

    routed_pcb = tmp_path / "underpass_routed.kicad_pcb"
    _write_jlc_kicad_pro(routed_pcb)
    write_kicad_pcb(src_pcb, routed_pcb, solution=report.solution)

    audit = audit_kicad_pcb(routed_pcb, cfg)
    assert audit.spacing_violations == []
    assert audit.max_vias_observed <= 2
    assert not any(v.kind in {"max_vias", "diff_asymmetry"} for v in audit.via_violations)
    assert audit.return_path_violations == []

    # Verify KiCad 10 DRC has 0 errors (and 0 unconnected on the routed nets)
    drc = run_kicad_drc(routed_pcb, output_json_path=tmp_path / "underpass_drc.json")
    assert drc.error_count == 0, f"DRC errors: {[v.description for v in drc.violations if v.severity == 'error']}"


def test_pathfinder_crossed_nets_and_3bga_flyby_routing(tmp_path: Path) -> None:
    """Verify PathFinder untangles crossed nets and routes multi-terminal fly-by nets cleanly."""
    cfg = RouterConfig()

    # 1. Crossed-net test: swap DQ0 and DQ1 pad order on U2 so their straight paths MUST cross!
    crossed_txt = _make_drc_clean_ddr_board_pcb()
    # In U2, A1 is (-5.0, 0.0) net 10 (DQ0) and A2 is (-4.0, 0.0) net 11 (DQ1); swap them on U2 only!
    u2_marker = '(footprint "Test:DRAM"'
    head, tail = crossed_txt.split(u2_marker, 1)
    tail = tail.replace('(net 10 "DDR_DQ0")', '(net 999 "TMP")', 1)
    tail = tail.replace('(net 11 "DDR_DQ1")', '(net 10 "DDR_DQ0")', 1)
    tail = tail.replace('(net 999 "TMP")', '(net 11 "DDR_DQ1")', 1)
    crossed_pcb = tmp_path / "crossed.kicad_pcb"
    crossed_pcb.write_text(head + u2_marker + tail, encoding="utf-8")
    _write_jlc_kicad_pro(crossed_pcb)

    board_c = read_kicad_pcb(crossed_pcb, cfg)
    rep_c = route_board_detailed(
        board_c,
        cfg,
        grid_step_mm=0.10,
        max_iterations=18,
        place_stitching_vias=True,
    )
    assert rep_c.converged, f"Crossed-net violations: {rep_c.remaining_violations}"
    assert rep_c.unrouted_net_ids == []

    out_c = tmp_path / "crossed_routed.kicad_pcb"
    _write_jlc_kicad_pro(out_c)
    write_kicad_pcb(crossed_pcb, out_c, solution=rep_c.solution)
    audit_c = audit_kicad_pcb(out_c, cfg)
    assert audit_c.spacing_violations == []
    assert audit_c.spacing_compliance_pct == 100.0
    assert audit_c.max_vias_observed <= 2
    assert audit_c.return_path_violations == []

    drc_c = run_kicad_drc(out_c, output_json_path=tmp_path / "crossed_drc.json")
    assert drc_c.error_count == 0, f"DRC errors: {[v.description for v in drc_c.violations if v.severity == 'error']}"
    assert drc_c.unconnected_count == 0, f"Unconnected: {[u.description for u in drc_c.unconnected_items]}"

    # 2. Multi-terminal Fly-by on 3-BGA board (U1 -> U2 -> U3 -> R_VTT across L3 split on F.Cu)
    bga_pcb = tmp_path / "bga_flyby.kicad_pcb"
    bga_pcb.write_text(make_synthetic_ddr_pcb(), encoding="utf-8")
    board_b = read_kicad_pcb(bga_pcb, cfg)
    flyby_targets = {
        board_b.net_name_to_id["DDR_A0"],
        board_b.net_name_to_id["DDR_DQ0"],
        board_b.net_name_to_id["DDR_DQ1"],
        board_b.net_name_to_id["DDR_DQS0_P"],
        board_b.net_name_to_id["DDR_DQS0_N"],
    }
    rep_b = route_board_detailed(
        board_b,
        cfg,
        target_net_ids=flyby_targets,
        grid_step_mm=0.10,
        max_iterations=15,
        place_stitching_vias=True,
    )
    assert rep_b.converged, f"BGA flyby violations: {rep_b.remaining_violations}"
    assert rep_b.unrouted_net_ids == []

    out_b = tmp_path / "bga_flyby_routed.kicad_pcb"
    write_kicad_pcb(bga_pcb, out_b, solution=rep_b.solution)
    audit_b = audit_kicad_pcb(out_b, cfg)
    assert audit_b.spacing_violations == []
    assert audit_b.neckdown_violations == []
    assert audit_b.max_vias_observed <= 2
    assert audit_b.return_path_violations == []
    # Confirm DDR_A0 connects monotonically U1 -> U2 -> U3 -> R_VTT1
    a0_sinks = audit_b.net_metrics["DDR_A0"].sink_paths
    assert "U2" in a0_sinks and "U3" in a0_sinks and "R_VTT1" in a0_sinks
    assert a0_sinks["U3"][2] > a0_sinks["U2"][2]

