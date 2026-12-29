"""Tests for XP Visual & SI Quality Gate Auditor (`G0`–`G6`)."""

from __future__ import annotations

from pathlib import Path

import pytest

from ddr_router.config import build_preset_config
from ddr_router.io import read_kicad_pcb
from ddr_router.verify.xp_gate import (
    XPGateThresholds,
    audit_bend_purity,
    build_profile_config,
    check_copper_graph_length_parity,
    check_same_net_self_shorts,
    detect_board_profile,
    evaluate_xp_gates,
    thresholds_for_profile,
)


def _mini_ddr_pcb(segments_sexp: str, vias_sexp: str = "") -> str:
    return f"""(kicad_pcb
\t(version 20241229)
\t(generator "xp_gate_test")
\t(general (thickness 1.6))
\t(layers
\t\t(0 "F.Cu" signal)
\t\t(1 "In1.Cu" power)
\t\t(2 "In2.Cu" power)
\t\t(31 "B.Cu" signal)
\t\t(37 "F.SilkS" user)
\t\t(39 "F.Mask" user)
\t\t(44 "Edge.Cuts" user)
\t\t(47 "F.CrtYd" user)
\t)
\t(net 0 "")
\t(net 1 "GND")
\t(net 2 "VDD_DDR")
\t(net 4 "DDR_CK_P")
\t(net 5 "DDR_CK_N")
\t(net 8 "DDR_DQS0_P")
\t(net 9 "DDR_DQS0_N")
\t(net 10 "DDR_DQ0")
\t(gr_rect (start 0 0) (end 50 40) (stroke (width 0.1) (type default)) (fill none) (layer "Edge.Cuts"))
\t(footprint "Test:U1"
\t\t(layer "F.Cu") (at 25 32 0)
\t\t(property "Reference" "U1" (at 0 3 0) (layer "F.SilkS"))
\t\t(property "Value" "SOC" (at 0 5 0) (layer "F.SilkS"))
\t\t(pad "1" smd circle (at -10 0) (size 0.4 0.4) (layers "F.Cu" "F.Mask") (net 10 "DDR_DQ0"))
\t\t(pad "2" smd circle (at -2 0) (size 0.4 0.4) (layers "F.Cu" "F.Mask") (net 8 "DDR_DQS0_P"))
\t\t(pad "3" smd circle (at -1.7 0) (size 0.4 0.4) (layers "F.Cu" "F.Mask") (net 9 "DDR_DQS0_N"))
\t\t(pad "4" smd circle (at 6 0) (size 0.4 0.4) (layers "F.Cu" "F.Mask") (net 4 "DDR_CK_P"))
\t\t(pad "5" smd circle (at 6.3 0) (size 0.4 0.4) (layers "F.Cu" "F.Mask") (net 5 "DDR_CK_N"))
\t)
\t(footprint "Test:U2"
\t\t(layer "F.Cu") (at 25 10 0)
\t\t(property "Reference" "U2" (at 0 -3 0) (layer "F.SilkS"))
\t\t(property "Value" "DRAM" (at 0 -5 0) (layer "F.SilkS"))
\t\t(pad "1" smd circle (at -10 0) (size 0.4 0.4) (layers "F.Cu" "F.Mask") (net 10 "DDR_DQ0"))
\t\t(pad "2" smd circle (at -2 0) (size 0.4 0.4) (layers "F.Cu" "F.Mask") (net 8 "DDR_DQS0_P"))
\t\t(pad "3" smd circle (at -1.7 0) (size 0.4 0.4) (layers "F.Cu" "F.Mask") (net 9 "DDR_DQS0_N"))
\t\t(pad "4" smd circle (at 6 0) (size 0.4 0.4) (layers "F.Cu" "F.Mask") (net 4 "DDR_CK_P"))
\t\t(pad "5" smd circle (at 6.3 0) (size 0.4 0.4) (layers "F.Cu" "F.Mask") (net 5 "DDR_CK_N"))
\t)
{segments_sexp}
{vias_sexp}
\t(zone (net 1) (net_name "GND") (layer "In1.Cu") (uuid "40000000-0000-0000-0000-000000000001")
\t\t(connect_pads (clearance 0.25)) (min_thickness 0.2) (fill yes (thermal_gap 0.3) (thermal_bridge_width 0.3))
\t\t(polygon (pts (xy 1 1) (xy 49 1) (xy 49 39) (xy 1 39))))
\t(zone (net 2) (net_name "VDD_DDR") (layer "In2.Cu") (uuid "40000000-0000-0000-0000-000000000002")
\t\t(connect_pads (clearance 0.25)) (min_thickness 0.2) (fill yes (thermal_gap 0.3) (thermal_bridge_width 0.3))
\t\t(polygon (pts (xy 1 1) (xy 49 1) (xy 49 39) (xy 1 39))))
)
"""


def _seg(nid: int, x0: float, y0: float, x1: float, y1: float, w: float = 0.14, lyr: str = "F.Cu") -> str:
    return (
        f'\t(segment (start {x0:.4f} {y0:.4f}) (end {x1:.4f} {y1:.4f}) '
        f'(width {w:.4f}) (layer "{lyr}") (net {nid}))'
    )


def _relaxed_thresholds() -> XPGateThresholds:
    return XPGateThresholds(
        expected_board_w_mm=None,
        expected_board_h_mm=None,
        expected_u1_xy_rot=None,
        expected_u2_xy_rot=None,
        expected_u3_xy_rot=None,
        expected_dram_c2c_mm=None,
        enforce_dram_collinear_y_mm=None,
        expected_hs_net_count=None,
        expected_diff_pair_count=None,
        verify_official_kicad_mods=False,
    )


def test_g1_bend_purity_catches_90_and_acute_passes_45(tmp_path: Path) -> None:
    cfg = build_preset_config("JLC04161H-3313", "50_100", "fly_by")
    th = _relaxed_thresholds()

    # Clean 45-degree chamfered dogleg on DQ0: (15,32) -> (15,24) -> (13,22) -> (13,18) -> (15,16) -> (15,10)
    clean_segs = "\n".join([
        _seg(10, 15.0, 32.0, 15.0, 24.0),
        _seg(10, 15.0, 24.0, 13.0, 22.0),
        _seg(10, 13.0, 22.0, 13.0, 18.0),
        _seg(10, 13.0, 18.0, 15.0, 16.0),
        _seg(10, 15.0, 16.0, 15.0, 10.0),
    ])
    p_clean = tmp_path / "clean45.kicad_pcb"
    p_clean.write_text(_mini_ddr_pcb(clean_segs), encoding="utf-8")
    g1_ok, inner = audit_bend_purity(read_kicad_pcb(p_clean, cfg), th)
    assert g1_ok["passed"] is True
    assert g1_ok["right_90_bends"] == 0
    assert g1_ok["acute_bends"] == 0
    assert g1_ok["obtuse_135_180_pct"] == 100.0
    assert inner == []

    # 90-degree square jog + 45-degree acute spike -> must FAIL
    bad_segs = "\n".join([
        _seg(10, 15.0, 32.0, 15.0, 24.0),
        _seg(10, 15.0, 24.0, 12.0, 24.0),  # 90 deg
        _seg(10, 12.0, 24.0, 14.0, 22.0),  # 45 deg acute!
        _seg(10, 14.0, 22.0, 15.0, 21.0),
        _seg(10, 15.0, 21.0, 15.0, 10.0),
    ])
    p_bad = tmp_path / "bad90.kicad_pcb"
    p_bad.write_text(_mini_ddr_pcb(bad_segs), encoding="utf-8")
    g1_bad, _ = audit_bend_purity(read_kicad_pcb(p_bad, cfg), th)
    assert g1_bad["passed"] is False
    assert g1_bad["right_90_bends"] >= 1
    assert g1_bad["acute_bends"] >= 1


def test_g6_catches_meander_self_short_and_dangling_stub(tmp_path: Path) -> None:
    cfg = build_preset_config("JLC04161H-3313", "50_100", "fly_by")

    # 1. Clean 45-degree meander with >= 0.40 mm finger spacing -> G6 PASS
    clean_meander = "\n".join([
        _seg(10, 15.0, 32.0, 15.0, 25.0),
        _seg(10, 15.0, 25.0, 14.6, 24.6),
        _seg(10, 14.6, 24.6, 12.4, 24.6),
        _seg(10, 12.4, 24.6, 12.0, 24.2),
        _seg(10, 12.0, 24.2, 12.0, 23.6),
        _seg(10, 12.0, 23.6, 12.4, 23.2),
        _seg(10, 12.4, 23.2, 14.6, 23.2),
        _seg(10, 14.6, 23.2, 15.0, 22.8),
        _seg(10, 15.0, 22.8, 15.0, 10.0),
    ])
    p_ok = tmp_path / "g6_ok.kicad_pcb"
    p_ok.write_text(_mini_ddr_pcb(clean_meander), encoding="utf-8")
    b_ok = read_kicad_pcb(p_ok, cfg)
    par_ok = check_copper_graph_length_parity(b_ok, cfg)
    ss_ok = check_same_net_self_shorts(b_ok, cfg)
    assert par_ok["passed"] is True
    assert par_ok["max_delta_mm"] < 0.05
    assert ss_ok["passed"] is True

    # 2. Short-circuited meander (pinched to 0.05 mm E2E + closed loop shortcut) -> BOTH fail!
    shorted = "\n".join([
        _seg(10, 15.0, 32.0, 15.0, 10.0),  # Direct trunk creating shortcut loop!
        _seg(10, 15.0, 25.0, 12.0, 25.0),
        _seg(10, 12.0, 25.0, 12.0, 24.81),  # 0.19 mm C2C -> 0.05 mm E2E < 0.140 mm!
        _seg(10, 12.0, 24.81, 15.0, 24.81),
    ])
    p_bad = tmp_path / "g6_bad.kicad_pcb"
    p_bad.write_text(_mini_ddr_pcb(shorted), encoding="utf-8")
    b_bad = read_kicad_pcb(p_bad, cfg)
    par_bad = check_copper_graph_length_parity(b_bad, cfg)
    ss_bad = check_same_net_self_shorts(b_bad, cfg)
    assert par_bad["passed"] is False
    assert par_bad["violations"][0]["net"] == "DDR_DQ0"
    assert ss_bad["passed"] is False
    assert ss_bad["violation_count"] >= 1

    # 3. Fused parallel meander legs (0.05 mm C2C on 0.120 mm trace -> 0.00 mm overlap)
    #    WITHOUT an explicit trunk segment -> G6 must STILL catch via copper-touch shortcut!
    fused_meander = "\n".join([
        _seg(10, 15.0, 32.0, 15.0, 25.0, 0.12),
        _seg(10, 15.0, 25.0, 15.0, 22.0, 0.12),
        _seg(10, 15.0, 22.0, 15.05, 22.0, 0.12),
        _seg(10, 15.05, 22.0, 15.05, 24.5, 0.12),
        _seg(10, 15.05, 24.5, 16.5, 24.5, 0.12),
        _seg(10, 16.5, 24.5, 16.5, 10.5, 0.12),
        _seg(10, 16.5, 10.5, 15.0, 10.0, 0.12),
    ])
    p_fused = tmp_path / "g6_fused.kicad_pcb"
    p_fused.write_text(_mini_ddr_pcb(fused_meander), encoding="utf-8")
    b_fused = read_kicad_pcb(p_fused, cfg)
    par_fused = check_copper_graph_length_parity(b_fused, cfg)
    ss_fused = check_same_net_self_shorts(b_fused, cfg)
    assert par_fused["passed"] is False
    assert par_fused["max_delta_mm"] > 1.0
    assert ss_fused["passed"] is False

    # 4. Short chamfered monotonic S-jog (0.071 mm 45-deg chamfers, 0.20 mm lateral shift)
    #    must produce ZERO false positives on G6!
    chamfer_sjog = "\n".join([
        _seg(10, 15.0, 32.0, 15.0, 22.0, 0.14),
        _seg(10, 15.0, 22.0, 14.95, 21.95, 0.14),
        _seg(10, 14.95, 21.95, 14.85, 21.95, 0.14),
        _seg(10, 14.85, 21.95, 14.80, 21.90, 0.14),
        _seg(10, 14.80, 21.90, 14.80, 10.20, 0.14),
        _seg(10, 14.80, 10.20, 15.0, 10.0, 0.14),
    ])
    p_sjog = tmp_path / "g6_sjog.kicad_pcb"
    p_sjog.write_text(_mini_ddr_pcb(chamfer_sjog), encoding="utf-8")
    b_sjog = read_kicad_pcb(p_sjog, cfg)
    assert check_copper_graph_length_parity(b_sjog, cfg)["passed"] is True
    assert check_same_net_self_shorts(b_sjog, cfg)["passed"] is True


def test_full_xp_gate_pass_on_clean_mini_board(tmp_path: Path) -> None:
    # Clean 0-via F.Cu board with coupled DQS0 (0.120/0.180mm), coupled CK (0.120/0.180mm),
    # and nominal 0.140mm DQ0, all straight/45-deg -> all gates G0..G6 PASS!
    segs = "\n".join([
        _seg(10, 15.0, 32.0, 15.0, 10.0, 0.14),
        _seg(8, 23.0, 32.0, 23.0, 10.0, 0.12),
        _seg(9, 23.3, 32.0, 23.3, 10.0, 0.12),
        _seg(4, 31.0, 32.0, 31.0, 10.0, 0.12),
        _seg(5, 31.3, 32.0, 31.3, 10.0, 0.12),
    ])
    pcb = tmp_path / "clean_full.kicad_pcb"
    pcb.write_text(_mini_ddr_pcb(segs), encoding="utf-8")

    rep = evaluate_xp_gates(
        pcb,
        thresholds=_relaxed_thresholds(),
        run_drc=False,
    )
    assert rep.overall_passed is True
    for gname, gdata in rep.gates.items():
        assert gdata["passed"] is True, f"{gname} failed: {gdata}"


def test_xp_gate_runs_on_committed_baseline_v2() -> None:
    baseline_pcb = Path(r"C:\Users\andy1\github\ddr-router-test\baseline\zynq7020_ddr3_baseline.kicad_pcb")
    if not baseline_pcb.exists():
        pytest.skip("baseline PCB not present")
    th = thresholds_for_profile("zynq7020_2x_ddr3", forbid_inner_plane_hs_traces=False)
    rep = evaluate_xp_gates(baseline_pcb, thresholds=th, run_drc=False)
    assert rep.profile == "zynq7020_2x_ddr3"
    assert set(rep.gates.keys()) == {
        "G0_layout_footprints",
        "G1_bend_purity",
        "G2_via_discipline",
        "G3_diff_pairs",
        "G4_impedance_width",
        "G5_drc_si_skews",
        "G6_anti_self_short",
    }
    assert rep.gates["G0_layout_footprints"]["passed"] is True
    assert rep.gates["G2_via_discipline"]["passed"] is True
    assert rep.gates["G4_impedance_width"]["passed"] is True
    assert rep.gates["G6_anti_self_short"]["passed"] is True
    assert rep.gates["G6_anti_self_short"]["length_parity"]["p2p_nets_checked"] == 44


def _build_kintex7_4x_stub_pcb(u4_y: float = 21.6) -> str:
    """Build a minimal 108x80 mm 4x inline DDR3L PCB with all 115 HS nets for Profile 2 tests."""
    nets = [(0, ""), (1, "GND"), (2, "VDD_DDR")]
    nid = 3
    net_ids: dict[str, int] = {}
    for name in (
        ["DDR_CK_P", "DDR_CK_N", "DDR_DRST_B"]
        + [f"DDR_A{i}" for i in range(15)]
        + [f"DDR_BA{i}" for i in range(3)]
        + ["DDR_RAS_B", "DDR_CAS_B", "DDR_WE_B", "DDR_CS_B", "DDR_CKE", "DDR_ODT"]
        + [f"DDR_DQ{i}" for i in range(64)]
        + [f"DDR_DM{i}" for i in range(8)]
        + [f"DDR_DQS{i}_{s}" for i in range(8) for s in ("P", "N")]
    ):
        nets.append((nid, name))
        net_ids[name] = nid
        nid += 1

    nets_sexp = "\n".join(f'\t(net {i} "{nm}")' for i, nm in nets)

    # Wire 9 coupled diff pairs (CK + DQS0..7) + 1 off-center-via DQ0 trace to exercise via.pad_mm
    u1_pads: list[str] = []
    dram_pads: dict[str, list[str]] = {r: [] for r in ("U2", "U3", "U4", "U5")}
    segs: list[str] = []
    vias: list[str] = []

    dram_x = {"U2": 20.4, "U3": 42.8, "U4": 65.2, "U5": 87.6}
    dram_y = {"U2": 21.6, "U3": 21.6, "U4": u4_y, "U5": 21.6}

    # Add DQ0 on U1 <-> U2 with an off-center via (0.05 mm offset -> tests via.pad_mm fallback)
    u1_pads.append(f'\t\t(pad "P_DQ0" smd circle (at 29.1 0) (size 0.53 0.53) (layers "F.Cu" "F.Mask") (net {net_ids["DDR_DQ0"]} "DDR_DQ0"))')
    dram_pads["U2"].append(f'\t\t(pad "P_DQ0" smd circle (at 0 0) (size 0.52 0.52) (layers "F.Cu" "F.Mask") (net {net_ids["DDR_DQ0"]} "DDR_DQ0"))')
    # U1 is at (49.5, 58.0, 180) so local (+29.1, 0) -> world (20.4, 58.0)
    segs.append(_seg(net_ids["DDR_DQ0"], 20.4, 58.0, 20.4, 40.0, 0.14, "F.Cu"))
    vias.append(f'\t(via (at 20.45 40.0) (size 0.40) (drill 0.20) (layers "F.Cu" "B.Cu") (net {net_ids["DDR_DQ0"]}))')
    segs.append(_seg(net_ids["DDR_DQ0"], 20.4, 40.0, 20.4, 23.0, 0.14, "B.Cu"))
    vias.append(f'\t(via (at 20.4 23.0) (size 0.40) (drill 0.20) (layers "F.Cu" "B.Cu") (net {net_ids["DDR_DQ0"]}))')
    segs.append(_seg(net_ids["DDR_DQ0"], 20.4, 23.0, 20.4, 21.6, 0.14, "F.Cu"))

    # Add all 9 coupled differential pairs (CK + DQS0..7) on F.Cu at 0.120/0.180 mm (0.300 mm C2C)
    pair_specs = [("DDR_CK_P", "DDR_CK_N", 49.5, "U3")] + [
        (f"DDR_DQS{i}_P", f"DDR_DQS{i}_N", 12.0 + i * 10.0, ["U2", "U2", "U3", "U3", "U4", "U4", "U5", "U5"][i])
        for i in range(8)
    ]
    for idx, (pn, nn, wx, dref) in enumerate(pair_specs):
        # Local X on 180-deg rotated footprint: world_x = fp_x - local_x
        u1_lx = 49.5 - wx
        d_lx = dram_x[dref] - wx
        u1_pads.append(f'\t\t(pad "PP{idx}" smd circle (at {u1_lx:.3f} 0) (size 0.53 0.53) (layers "F.Cu" "F.Mask") (net {net_ids[pn]} "{pn}"))')
        u1_pads.append(f'\t\t(pad "PN{idx}" smd circle (at {u1_lx - 0.3:.3f} 0) (size 0.53 0.53) (layers "F.Cu" "F.Mask") (net {net_ids[nn]} "{nn}"))')
        dram_pads[dref].append(f'\t\t(pad "PP{idx}" smd circle (at {d_lx:.3f} 0) (size 0.52 0.52) (layers "F.Cu" "F.Mask") (net {net_ids[pn]} "{pn}"))')
        dram_pads[dref].append(f'\t\t(pad "PN{idx}" smd circle (at {d_lx - 0.3:.3f} 0) (size 0.52 0.52) (layers "F.Cu" "F.Mask") (net {net_ids[nn]} "{nn}"))')
        segs.append(_seg(net_ids[pn], wx, 58.0, wx, dram_y[dref], 0.12, "F.Cu"))
        segs.append(_seg(net_ids[nn], wx + 0.3, 58.0, wx + 0.3, dram_y[dref], 0.12, "F.Cu"))

    fps_sexp = [
        f"""\t(footprint "Package_BGA:Xilinx_FFG900_FFG901"
\t\t(layer "F.Cu") (at 49.5 58.0 180)
\t\t(property "Reference" "U1" (at 0 3 0) (layer "F.SilkS"))
\t\t(property "Value" "XC7K325T-FFG900" (at 0 5 0) (layer "F.SilkS"))
{chr(10).join(u1_pads)}
\t)"""
    ]
    for r in ("U2", "U3", "U4", "U5"):
        fps_sexp.append(
            f"""\t(footprint "Package_BGA:Micron_FBGA-96_7.5x13.5mm_Layout9x16_P0.8mm"
\t\t(layer "F.Cu") (at {dram_x[r]} {dram_y[r]} 180)
\t\t(property "Reference" "{r}" (at 0 -3 0) (layer "F.SilkS"))
\t\t(property "Value" "MT41K256M16TW-107" (at 0 -5 0) (layer "F.SilkS"))
{chr(10).join(dram_pads[r])}
\t)"""
        )

    return f"""(kicad_pcb
\t(version 20241229)
\t(generator "xp_gate_profile2_test")
\t(general (thickness 1.6))
\t(layers
\t\t(0 "F.Cu" signal)
\t\t(1 "In1.Cu" power)
\t\t(2 "In2.Cu" power)
\t\t(31 "B.Cu" signal)
\t\t(37 "F.SilkS" user)
\t\t(39 "F.Mask" user)
\t\t(44 "Edge.Cuts" user)
\t\t(47 "F.CrtYd" user)
\t)
{nets_sexp}
\t(gr_rect (start 0 0) (end 108 80) (stroke (width 0.1) (type default)) (fill none) (layer "Edge.Cuts"))
{chr(10).join(fps_sexp)}
{chr(10).join(segs)}
{chr(10).join(vias)}
\t(zone (net 1) (net_name "GND") (layer "In1.Cu") (uuid "50000000-0000-0000-0000-000000000001")
\t\t(connect_pads (clearance 0.25)) (min_thickness 0.2) (fill yes (thermal_gap 0.3) (thermal_bridge_width 0.3))
\t\t(polygon (pts (xy 1 1) (xy 107 1) (xy 107 79) (xy 1 79))))
\t(zone (net 2) (net_name "VDD_DDR") (layer "In2.Cu") (uuid "50000000-0000-0000-0000-000000000002")
\t\t(connect_pads (clearance 0.25)) (min_thickness 0.2) (fill yes (thermal_gap 0.3) (thermal_bridge_width 0.3))
\t\t(polygon (pts (xy 1 1) (xy 107 1) (xy 107 79) (xy 1 79))))
)
"""


def test_profile2_kintex7_4x_ddr3_auto_detection_and_collinearity(tmp_path: Path) -> None:
    pcb_ok = tmp_path / "kintex7_4x_ok.kicad_pcb"
    pcb_ok.write_text(_build_kintex7_4x_stub_pcb(u4_y=21.6), encoding="utf-8")

    # Verify Profile 2 threshold & config presets
    th_p2 = thresholds_for_profile("kintex7_4x_ddr3")
    assert (th_p2.expected_board_w_mm, th_p2.expected_board_h_mm) == (108.0, 80.0)
    assert th_p2.expected_dram_refs == ("U2", "U3", "U4", "U5")
    assert th_p2.expected_dram_c2c_mm == 22.4
    assert th_p2.expected_hs_net_count == 115
    assert th_p2.expected_diff_pair_count == 9
    assert th_p2.max_total_ddr_vias == 310

    cfg_p2 = build_profile_config("kintex7_4x_ddr3")
    assert cfg_p2.topology.addr_cmd_ctrl_clock.dram_order == ["U2", "U3", "U4", "U5"]
    assert len(cfg_p2.net_groups.byte_lanes) == 8

    # Run gate with auto profile detection (skipping verbatim 900-pad mod match on stub)
    th_stub = XPGateThresholds(
        **{**th_p2.__dict__, "verify_official_kicad_mods": False}
    )
    rep = evaluate_xp_gates(pcb_ok, profile="auto", thresholds=th_stub, run_drc=False)
    assert rep.profile == "kintex7_4x_ddr3"
    assert rep.gates["G0_layout_footprints"]["passed"] is True
    assert rep.gates["G0_layout_footprints"]["dram_refs"] == ["U2", "U3", "U4", "U5"]
    assert rep.gates["G0_layout_footprints"]["dram_c2c_all_mm"] == [22.4, 22.4, 22.4]
    assert rep.gates["G0_layout_footprints"]["dram_y_spread_mm"] == 0.0
    assert rep.gates["G0_layout_footprints"]["ddr_hs_nets"] == 115
    assert rep.gates["G1_bend_purity"]["passed"] is True
    assert rep.gates["G2_via_discipline"]["passed"] is True
    assert rep.gates["G3_diff_pairs"]["passed"] is True
    assert rep.gates["G3_diff_pairs"]["pair_count"] == 9
    assert rep.gates["G4_impedance_width"]["passed"] is True
    assert rep.gates["G6_anti_self_short"]["passed"] is True

    # Non-collinear U4 (shifted +0.05 mm in Y >= 0.01 mm limit) MUST fail G0!
    pcb_bad_y = tmp_path / "kintex7_4x_bad_y.kicad_pcb"
    pcb_bad_y.write_text(_build_kintex7_4x_stub_pcb(u4_y=21.65), encoding="utf-8")
    rep_bad = evaluate_xp_gates(pcb_bad_y, profile="auto", thresholds=th_stub, run_drc=False)
    assert rep_bad.profile == "kintex7_4x_ddr3"
    assert rep_bad.gates["G0_layout_footprints"]["passed"] is False
    assert any("Y spread" in msg for msg in rep_bad.gates["G0_layout_footprints"]["layout_issues"])
