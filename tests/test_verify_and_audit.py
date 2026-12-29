"""Tests for high-speed DDR auditor (3W/4W/5W, vias, return-path, splits, stubs, skew), DRC, and rendering."""

from __future__ import annotations

from pathlib import Path

import pytest

from ddr_router.config import RouterConfig, build_preset_config
from ddr_router.io import read_kicad_pcb
from ddr_router.verify import (
    audit_board,
    audit_kicad_pcb,
    render_board_views,
    run_kicad_drc,
)

from conftest import make_synthetic_ddr_pcb


def _seg(net_id: int, x0: float, y0: float, x1: float, y1: float, w: float = 0.14, lyr: str = "F.Cu") -> str:
    return (
        f'(segment (start {x0:.4f} {y0:.4f}) (end {x1:.4f} {y1:.4f}) '
        f'(width {w:.4f}) (layer "{lyr}") (net {net_id}))'
    )


def _via(net_id: int, x: float, y: float, pad: float = 0.40, drill: float = 0.20) -> str:
    return (
        f'(via (at {x:.4f} {y:.4f}) (size {pad:.4f}) (drill {drill:.4f}) '
        f'(layers "F.Cu" "B.Cu") (net {net_id}))'
    )


def test_3w_4w_5w_spacing_pass_and_violation(tmp_path: Path) -> None:
    cfg = RouterConfig()

    # PASS case outside BGA collars (Y around 5..10):
    # DQ0 (y=5.00) & DQ1 (y=5.42) -> C2C=0.42mm, E2E=0.28mm (exact 3W PASS)
    # DQS0_P (y=6.00) & DQS0_N (y=6.30) -> W=0.12, gap=0.18mm (diff partner PASS)
    # DQS0_P (y=6.00) to DQ1 (y=5.42): E2E = 0.58 - 0.13 = 0.45mm >= 0.42mm (4W PASS)
    # CK_P (y=8.00) to DQS0_N (y=6.30): E2E = 1.58mm >= 0.56mm (5W PASS)
    pass_segs = [
        _seg(10, 5.0, 5.00, 18.0, 5.00, 0.14),  # DDR_DQ0
        _seg(11, 5.0, 5.42, 18.0, 5.42, 0.14),  # DDR_DQ1
        _seg(8, 5.0, 6.00, 18.0, 6.00, 0.12),   # DDR_DQS0_P
        _seg(9, 5.0, 6.30, 18.0, 6.30, 0.12),   # DDR_DQS0_N
        _seg(4, 5.0, 8.00, 18.0, 8.00, 0.12),   # DDR_CK_P
        _seg(5, 5.0, 8.30, 18.0, 8.30, 0.12),   # DDR_CK_N
    ]
    p_pass = tmp_path / "spacing_pass.kicad_pcb"
    p_pass.write_text(make_synthetic_ddr_pcb(extra_segments=pass_segs), encoding="utf-8")
    rep_pass = audit_kicad_pcb(p_pass, cfg)
    assert rep_pass.spacing_violations == []
    assert rep_pass.spacing_compliance_pct == 100.0
    assert rep_pass.neckdown_violations == []

    # VIOLATION case:
    # 1) DQ0 & DQ1 at C2C=0.34mm -> E2E=0.20mm < 0.28mm (3W fail)
    # 2) CK_P & A0 at C2C=0.55mm -> E2E=0.42mm < 0.56mm (5W fail)
    # 3) Neckdown width 0.10mm used outside BGA collar -> neckdown violation
    fail_segs = [
        _seg(10, 5.0, 5.00, 18.0, 5.00, 0.14),
        _seg(11, 5.0, 5.34, 18.0, 5.34, 0.14),
        _seg(4, 5.0, 8.00, 18.0, 8.00, 0.12),
        _seg(6, 5.0, 8.55, 18.0, 8.55, 0.14),
        _seg(7, 5.0, 12.00, 15.0, 12.00, 0.10),  # Illegal neckdown outside BGA
    ]
    p_fail = tmp_path / "spacing_fail.kicad_pcb"
    p_fail.write_text(make_synthetic_ddr_pcb(extra_segments=fail_segs), encoding="utf-8")
    rep_fail = audit_kicad_pcb(p_fail, cfg)
    assert len(rep_fail.spacing_violations) == 2
    assert rep_fail.spacing_compliance_pct < 100.0
    assert len(rep_fail.neckdown_violations) == 1
    assert not rep_fail.passed


def test_neckdown_exempt_inside_bga_collar(tmp_path: Path) -> None:
    # Two 0.10mm traces inside U1's BGA collar around (40, 44) separated by 0.12mm E2E (C2C=0.22mm)
    neck_segs = [
        _seg(10, 39.0, 43.00, 40.0, 43.00, 0.10),
        _seg(11, 39.0, 43.22, 40.0, 43.22, 0.10),
    ]
    p = tmp_path / "neck_ok.kicad_pcb"
    p.write_text(make_synthetic_ddr_pcb(extra_segments=neck_segs), encoding="utf-8")
    rep = audit_kicad_pcb(p, RouterConfig())
    assert rep.spacing_violations == []
    assert rep.neckdown_violations == []


def test_via_limits_symmetry_return_path_and_plane_split(tmp_path: Path) -> None:
    cfg = RouterConfig()

    # 3 vias on DDR_DQ0 (> limit 2), 1 via on DQS0_P vs 0 on DQS0_N (diff asymmetry),
    # signal via at (10, 10) with NO nearby GND via or decap (return-path fail),
    # signal via at (30.5, 32.0) near C1 decoupling cap (return-path PASS),
    # signal via at (20.0, 35.0) near GND via at (21.0, 35.0) (return-path PASS),
    # B.Cu segment crossing X=62..64 split between VDD_DDR and VTT on In2.Cu (plane-split fail).
    vias = [
        _via(10, 10.0, 10.0),  # DQ0 #1 - orphan (missing return path)
        _via(10, 30.5, 32.0),  # DQ0 #2 - near C1 at (30, 32)
        _via(10, 20.0, 35.0),  # DQ0 #3 - exceeds max 2 vias! Near GND via below
        _via(1, 21.0, 35.0),   # GND stitching via (1.0mm from DQ0 #3)
        _via(8, 20.5, 35.5),   # DQS0_P has 1 via while DQS0_N has 0 -> diff asymmetry
    ]
    segs = [
        _seg(6, 58.0, 30.0, 68.0, 30.0, 0.14, lyr="B.Cu"),  # Crosses In2.Cu VDD_DDR/VTT split!
        _seg(7, 10.0, 30.0, 25.0, 30.0, 0.14, lyr="B.Cu"),  # Entirely over In2.Cu VDD_DDR (PASS)
    ]
    p = tmp_path / "via_rp.kicad_pcb"
    p.write_text(make_synthetic_ddr_pcb(extra_segments=segs, extra_vias=vias), encoding="utf-8")
    rep = audit_kicad_pcb(p, cfg)

    assert rep.max_vias_observed == 3
    via_kinds = {v.kind for v in rep.via_violations}
    assert "max_vias" in via_kinds
    assert "diff_asymmetry" in via_kinds

    rp_kinds = [v.kind for v in rep.return_path_violations]
    assert rp_kinds.count("missing_stitching_or_decap") == 1  # Only the orphan via at (10,10)
    assert rp_kinds.count("plane_split_crossing") == 1        # Only DDR_A0 crossing X=62..64
    assert not rep.passed


def test_flight_time_skew_via_delay_and_flyby_stubs(tmp_path: Path) -> None:
    cfg = RouterConfig()
    # Read pad positions from base board so routes connect pad-to-pad accurately
    base_file = tmp_path / "base.kicad_pcb"
    base_file.write_text(make_synthetic_ddr_pcb(), encoding="utf-8")
    base = read_kicad_pcb(base_file, cfg)

    def _pad_xy(ref: str, net_name: str) -> tuple[float, float]:
        for p in base.footprints[ref].pads:
            if p.net_name == net_name:
                return (p.pos.x, p.pos.y)
        raise AssertionError(f"Missing {ref}.{net_name}")

    segs: list[str] = []
    vias: list[str] = []

    # Route Byte 0 (DQ0, DQS0_P, DQS0_N) from U1 to U2 directly on F.Cu (~25-27mm)
    for nname, nid, w in [("DDR_DQ0", 10, 0.14), ("DDR_DQS0_P", 8, 0.12), ("DDR_DQS0_N", 9, 0.12)]:
        x0, y0 = _pad_xy("U1", nname)
        x1, y1 = _pad_xy("U2", nname)
        # Route L-shaped on F.Cu with matched ~30mm path
        mx = x0 - 4.0
        segs.append(_seg(nid, x0, y0, mx, y0, w))
        segs.append(_seg(nid, mx, y0, mx, y1, w))
        segs.append(_seg(nid, mx, y1, x1, y1, w))

    # Route CK_P/CK_N fly-by U1 -> U2 -> U3 -> R_VTT2 (longer than DQS0 so write leveling CK >= DQS passes!)
    for nname, nid in [("DDR_CK_P", 4), ("DDR_CK_N", 5)]:
        ux, uy = _pad_xy("U1", nname)
        u2x, u2y = _pad_xy("U2", nname)
        u3x, u3y = _pad_xy("U3", nname)
        # Detour left so CK @ U2 is clearly > DQS0 (~40mm vs ~27mm)
        segs.append(_seg(nid, ux, uy, 14.0, uy, 0.12))
        segs.append(_seg(nid, 14.0, uy, 14.0, u2y, 0.12))
        segs.append(_seg(nid, 14.0, u2y, u2x, u2y, 0.12))
        # Fly-by U2 -> U3 (zero stub!)
        segs.append(_seg(nid, u2x, u2y, u3x, u3y, 0.12))
        if nname == "DDR_CK_P":
            vx, vy = _pad_xy("R_VTT2", nname)
            segs.append(_seg(nid, u3x, u3y, vx, vy, 0.12))

    # Route DDR_A0 fly-by U1 -> trunk near U2 with a 3.5mm STUB (> 2.0mm limit!) -> U3 -> R_VTT1
    ax0, ay0 = _pad_xy("U1", "DDR_A0")
    ax2, ay2 = _pad_xy("U2", "DDR_A0")
    ax3, ay3 = _pad_xy("U3", "DDR_A0")
    av, avy = _pad_xy("R_VTT1", "DDR_A0")
    trunk_y = ay2 - 3.5  # 3.5mm stub from trunk to U2 pad
    segs.append(_seg(6, ax0, ay0, ax2, ay0, 0.14))
    segs.append(_seg(6, ax2, ay0, ax2, trunk_y, 0.14))
    segs.append(_seg(6, ax2, trunk_y, ax2, ay2, 0.14))  # 3.5mm stub!
    segs.append(_seg(6, ax2, trunk_y, ax3, trunk_y, 0.14))
    segs.append(_seg(6, ax3, trunk_y, ax3, ay3, 0.14))
    segs.append(_seg(6, ax3, ay3, av, avy, 0.14))

    routed = tmp_path / "timing_test.kicad_pcb"
    routed.write_text(make_synthetic_ddr_pcb(extra_segments=segs, extra_vias=vias), encoding="utf-8")
    rep = audit_kicad_pcb(routed, cfg)

    # Check timing extracted for U2 and U3
    assert "U2" in rep.net_metrics["DDR_CK_P"].sink_paths
    assert "U3" in rep.net_metrics["DDR_CK_P"].sink_paths
    ck_u2_ps = rep.net_metrics["DDR_CK_P"].sink_paths["U2"][2]
    ck_u3_ps = rep.net_metrics["DDR_CK_P"].sink_paths["U3"][2]
    assert ck_u3_ps > ck_u2_ps  # Monotonic fly-by arrival order

    # Write leveling SK-4 (CK >= DQS0) must PASS
    sk4 = [c for c in rep.skew_checks if c.rule_id == "SK-4"]
    assert len(sk4) == 1 and sk4[0].passed

    # Stub violation on DDR_A0 (3.5mm > 2.0mm) must be caught
    stub_hits = [s for s in rep.stub_violations if s.net_name == "DDR_A0" and s.kind == "stub_length"]
    assert len(stub_hits) == 1
    assert stub_hits[0].actual_mm == pytest.approx(3.5, abs=0.15)

    # Verify JSON serialization works cleanly
    js = rep.to_json()
    assert '"stackup_preset": "JLC04161H-3313"' in js


def test_t_topology_branch_symmetry_check(tmp_path: Path) -> None:
    cfg = build_preset_config("JLC04161H-3313", "50_100", "t_topology")
    base_file = tmp_path / "base_t.kicad_pcb"
    base_file.write_text(make_synthetic_ddr_pcb(), encoding="utf-8")
    base = read_kicad_pcb(base_file, cfg)

    def _pad_xy(ref: str, net_name: str) -> tuple[float, float]:
        for p in base.footprints[ref].pads:
            if p.net_name == net_name:
                return (p.pos.x, p.pos.y)
        raise AssertionError

    u1x, u1y = _pad_xy("U1", "DDR_A0")
    u2x, u2y = _pad_xy("U2", "DDR_A0")
    u3x, u3y = _pad_xy("U3", "DDR_A0")
    # Asymmetric split at X=34 (much closer to U2 than U3 -> branch mismatch >> 0.5mm)
    mx, my = 34.0, u2y
    segs = [
        _seg(6, u1x, u1y, mx, u1y, 0.14),
        _seg(6, mx, u1y, mx, my, 0.14),
        _seg(6, mx, my, u2x, u2y, 0.14),
        _seg(6, mx, my, u3x, u3y, 0.14),
    ]
    p = tmp_path / "t_asym.kicad_pcb"
    p.write_text(make_synthetic_ddr_pcb(extra_segments=segs), encoding="utf-8")
    rep = audit_kicad_pcb(p, cfg)
    assert any(s.kind == "branch_mismatch" and s.net_name == "DDR_A0" for s in rep.stub_violations)


def test_kicad_cli_drc_and_svg_png_renderer(tmp_path: Path) -> None:
    # Minimal clean 4-layer board that passes kicad-cli pcb drc with 0 errors and 0 unconnected
    clean_pcb = """(kicad_pcb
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
		(37 "F.SilkS" user "F.Silkscreen")
		(39 "F.Mask" user)
		(44 "Edge.Cuts" user)
	)
	(setup
		(pad_to_mask_clearance 0.05)
	)
	(net 0 "")
	(net 1 "GND")
	(net 2 "DDR_DQ0")
	(gr_rect (start 0 0) (end 40 30) (stroke (width 0.1) (type default)) (fill none) (layer "Edge.Cuts"))
	(footprint "Test:Pad2"
		(layer "F.Cu")
		(at 10 15 0)
		(property "Reference" "J1" (at 0 -2 0) (layer "F.SilkS"))
		(property "Value" "SRC" (at 0 2 0) (layer "F.SilkS"))
		(pad "1" smd circle (at 0 0) (size 0.5 0.5) (layers "F.Cu" "F.Mask") (net 2 "DDR_DQ0"))
	)
	(footprint "Test:Pad2"
		(layer "F.Cu")
		(at 30 15 0)
		(property "Reference" "J2" (at 0 -2 0) (layer "F.SilkS"))
		(property "Value" "DST" (at 0 2 0) (layer "F.SilkS"))
		(pad "1" smd circle (at 0 0) (size 0.5 0.5) (layers "F.Cu" "F.Mask") (net 2 "DDR_DQ0"))
	)
	(segment (start 10 15) (end 30 15) (width 0.25) (layer "F.Cu") (net 2) (uuid "30000000-0000-0000-0000-000000000001"))
	(zone (net 1) (net_name "GND") (layer "In1.Cu") (uuid "30000000-0000-0000-0000-000000000002")
		(connect_pads (clearance 0.25))
		(min_thickness 0.2)
		(fill yes (thermal_gap 0.3) (thermal_bridge_width 0.3))
		(polygon (pts (xy 1 1) (xy 39 1) (xy 39 29) (xy 1 29)))
	)
)
"""
    pcb_file = tmp_path / "clean.kicad_pcb"
    pcb_file.write_text(clean_pcb, encoding="utf-8")

    drc = run_kicad_drc(pcb_file, output_json_path=tmp_path / "drc.json")
    assert drc.kicad_version
    assert drc.error_count == 0
    assert drc.unconnected_count == 0
    assert drc.passed

    renders = render_board_views(pcb_file, tmp_path / "renders", prefix="clean", zoom=2.0)
    assert {
        "composite",
        "l1_f_cu",
        "l4_b_cu",
        "by_layer",
        "by_group",
        "layer_vs_group",
        "fcu_bcu_by_group",
    }.issubset(set(renders.keys()))
    for png in renders.values():
        assert png.exists()
        assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_via_z_delay_and_package_delay_csv(tmp_path: Path) -> None:
    cfg = RouterConfig()
    base_file = tmp_path / "base_vd.kicad_pcb"
    base_file.write_text(make_synthetic_ddr_pcb(), encoding="utf-8")
    base = read_kicad_pcb(base_file, cfg)

    def _pad_xy(ref: str, net_name: str) -> tuple[float, float]:
        for p in base.footprints[ref].pads:
            if p.net_name == net_name:
                return (p.pos.x, p.pos.y)
        raise AssertionError

    # Route DQ0 with 2 vias (L1 -> L4 -> L1), DQS0_P/N with 0 vias on L1 of identical length
    x0, y0 = _pad_xy("U1", "DDR_DQ0")
    x1, y1 = _pad_xy("U2", "DDR_DQ0")
    v1x, v1y = x0 - 2.0, y0
    v2x, v2y = x1 + 2.0, y1
    segs = [
        _seg(10, x0, y0, v1x, v1y, 0.14, "F.Cu"),
        _seg(10, v1x, v1y, v1x, v2y, 0.14, "B.Cu"),
        _seg(10, v1x, v2y, v2x, v2y, 0.14, "B.Cu"),
        _seg(10, v2x, v2y, x1, y1, 0.14, "F.Cu"),
    ]
    vias = [
        _via(10, v1x, v1y),
        _via(10, v2x, v2y),
        _via(1, v1x + 0.8, v1y),
        _via(1, v2x + 0.8, v2y),
    ]
    p = tmp_path / "via_delay.kicad_pcb"
    p.write_text(make_synthetic_ddr_pcb(extra_segments=segs, extra_vias=vias), encoding="utf-8")

    csv_file = tmp_path / "pkg.csv"
    csv_file.write_text("net,delay_ps\nDDR_DQ0,15.5\n", encoding="utf-8")
    cfg.skew_budgets.package_delay_csv = str(csv_file)

    rep_with_via = audit_kicad_pcb(p, cfg)
    plen, pvias, delay_with_via = rep_with_via.net_metrics["DDR_DQ0"].sink_paths["U2"]
    assert pvias == 2

    cfg_no_via = RouterConfig()
    cfg_no_via.skew_budgets.include_via_z_delay = False
    rep_no_via = audit_kicad_pcb(p, cfg_no_via)
    _, _, delay_no_via = rep_no_via.net_metrics["DDR_DQ0"].sink_paths["U2"]

    # Difference must equal 2 * 10.5 ps (via z-delay) + 15.5 ps (package delay) = 36.5 ps
    assert (delay_with_via - delay_no_via) == pytest.approx(2 * 10.5 + 15.5, abs=0.05)


def test_arc_geometry_and_spatial_index() -> None:
    import math
    from ddr_router.model import Point2D, SpatialIndex, TraceArc, TraceSegment

    # Quarter circle of radius 10mm from (10, 0) through (10*cos45, 10*sin45) to (0, 10)
    r = 10.0
    arc = TraceArc(
        net_id=1,
        layer="F.Cu",
        start=Point2D(r, 0.0),
        mid=Point2D(r * math.sqrt(0.5), r * math.sqrt(0.5)),
        end=Point2D(0.0, r),
        width_mm=0.14,
    )
    assert arc.length_mm == pytest.approx(0.5 * math.pi * r, rel=1e-4)

    idx = SpatialIndex()
    s1 = TraceSegment(1, "F.Cu", Point2D(0.0, 0.0), Point2D(10.0, 0.0), 0.14)
    s2 = TraceSegment(2, "F.Cu", Point2D(0.0, 0.42), Point2D(10.0, 0.42), 0.14)
    idx.add_segment(s1)
    idx.add_segment(s2)
    clr = idx.min_clearance_mm("F.Cu", s1.to_copper_polygon(), exclude_net_id=1)
    assert clr == pytest.approx(0.28, abs=1e-3)

