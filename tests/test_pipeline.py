"""End-to-end integration tests for the 7-stage DDR routing pipeline, CLI, and benchmark harness."""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Tuple

import pytest

from ddr_router import PipelineOptions, run_ddr_routing_pipeline, strip_ddr_copper_from_pcb
from ddr_router.cli import main as cli_main
from ddr_router.config import build_preset_config
from ddr_router.io import read_kicad_pcb
from ddr_router.verify import run_benchmark_suite


def _build_e2e_ddr_board() -> str:
    """Build a clean, DRC-friendly 4-layer KiCad 10 board for end-to-end pipeline sweeps.

    Includes:
      - U1 (SoC) at bottom, U2 & U3 (2x DRAMs) at top, R_VTT1..2 near U3, C1 decoupling cap
      - Byte 0 P2P: DDR_DQ0, DDR_DQ1, DDR_DM0, DDR_DQS0_P, DDR_DQS0_N (U1 -> U2)
      - Shared ACC/CK: DDR_A0, DDR_A1, DDR_CK_P, DDR_CK_N (U1 -> U2 -> U3 -> VTT)
      - In1.Cu solid GND plane, In2.Cu continuous VDD_DDR reference plane
    """
    nets: List[Tuple[int, str]] = [
        (0, ""),
        (1, "GND"),
        (2, "VDD_DDR"),
        (3, "VTT"),
        (4, "DDR_CK_P"),
        (5, "DDR_CK_N"),
        (6, "DDR_A0"),
        (7, "DDR_A1"),
        (8, "DDR_DQS0_P"),
        (9, "DDR_DQS0_N"),
        (10, "DDR_DQ0"),
        (11, "DDR_DQ1"),
        (12, "DDR_DM0"),
    ]
    net_lines = "\n".join(f'\t(net {nid} "{name}")' for nid, name in nets)

    # Space pads generously (>= 1.5mm) so all 5 topologies + 3W/4W/5W + 3313 preset route cleanly with 0 DRC
    return f"""(kicad_pcb
\t(version 20241229)
\t(generator "ddr_router_e2e_test")
\t(generator_version "0.1")
\t(general (thickness 1.6))
\t(paper "A4")
\t(layers
\t\t(0 "F.Cu" signal)
\t\t(1 "In1.Cu" power)
\t\t(2 "In2.Cu" power)
\t\t(31 "B.Cu" signal)
\t\t(37 "F.SilkS" user "F.Silkscreen")
\t\t(39 "F.Mask" user)
\t\t(44 "Edge.Cuts" user)
\t\t(47 "F.CrtYd" user "F.Courtyard")
\t)
\t(setup
\t\t(pad_to_mask_clearance 0.05)
\t)
{net_lines}
\t(gr_rect (start 0 0) (end 100 80) (stroke (width 0.1) (type default)) (fill none) (layer "Edge.Cuts"))
\t(footprint "Test:SoC_DDR"
\t\t(layer "F.Cu")
\t\t(at 50 62 0)
\t\t(property "Reference" "U1" (at 0 6 0) (layer "F.SilkS"))
\t\t(property "Value" "XC7Z020-CLG400" (at 0 8 0) (layer "F.SilkS"))
\t\t(fp_rect (start -16 -3) (end 16 3) (stroke (width 0.05) (type solid)) (fill none) (layer "F.CrtYd"))
\t\t(pad "1" smd circle (at -14 0) (size 0.5 0.5) (layers "F.Cu" "F.Mask") (net 10 "DDR_DQ0"))
\t\t(pad "2" smd circle (at -11 0) (size 0.5 0.5) (layers "F.Cu" "F.Mask") (net 11 "DDR_DQ1"))
\t\t(pad "3" smd circle (at -8 0) (size 0.5 0.5) (layers "F.Cu" "F.Mask") (net 12 "DDR_DM0"))
\t\t(pad "4" smd circle (at -4.5 0) (size 0.5 0.5) (layers "F.Cu" "F.Mask") (net 8 "DDR_DQS0_P"))
\t\t(pad "5" smd circle (at -3.5 0) (size 0.5 0.5) (layers "F.Cu" "F.Mask") (net 9 "DDR_DQS0_N"))
\t\t(pad "6" smd circle (at 2 0) (size 0.5 0.5) (layers "F.Cu" "F.Mask") (net 6 "DDR_A0"))
\t\t(pad "7" smd circle (at 6 0) (size 0.5 0.5) (layers "F.Cu" "F.Mask") (net 7 "DDR_A1"))
\t\t(pad "8" smd circle (at 11 0) (size 0.5 0.5) (layers "F.Cu" "F.Mask") (net 4 "DDR_CK_P"))
\t\t(pad "9" smd circle (at 12 0) (size 0.5 0.5) (layers "F.Cu" "F.Mask") (net 5 "DDR_CK_N"))
\t)
\t(footprint "Test:DRAM_U2"
\t\t(layer "F.Cu")
\t\t(at 30 22 0)
\t\t(property "Reference" "U2" (at 0 -6 0) (layer "F.SilkS"))
\t\t(property "Value" "MT41K256M16TW-107" (at 0 -8 0) (layer "F.SilkS"))
\t\t(fp_rect (start -13 -3) (end 13 3) (stroke (width 0.05) (type solid)) (fill none) (layer "F.CrtYd"))
\t\t(pad "1" smd circle (at -11 1.5) (size 0.5 0.5) (layers "F.Cu" "F.Mask") (net 10 "DDR_DQ0"))
\t\t(pad "2" smd circle (at -8 1.5) (size 0.5 0.5) (layers "F.Cu" "F.Mask") (net 11 "DDR_DQ1"))
\t\t(pad "3" smd circle (at -5 1.5) (size 0.5 0.5) (layers "F.Cu" "F.Mask") (net 12 "DDR_DM0"))
\t\t(pad "4" smd circle (at -1.5 1.5) (size 0.5 0.5) (layers "F.Cu" "F.Mask") (net 8 "DDR_DQS0_P"))
\t\t(pad "5" smd circle (at -0.5 1.5) (size 0.5 0.5) (layers "F.Cu" "F.Mask") (net 9 "DDR_DQS0_N"))
\t\t(pad "6" smd circle (at 3 -1.5) (size 0.5 0.5) (layers "F.Cu" "F.Mask") (net 6 "DDR_A0"))
\t\t(pad "7" smd circle (at 6.5 -1.5) (size 0.5 0.5) (layers "F.Cu" "F.Mask") (net 7 "DDR_A1"))
\t\t(pad "8" smd circle (at 10.5 -1.5) (size 0.5 0.5) (layers "F.Cu" "F.Mask") (net 4 "DDR_CK_P"))
\t\t(pad "9" smd circle (at 11.5 -1.5) (size 0.5 0.5) (layers "F.Cu" "F.Mask") (net 5 "DDR_CK_N"))
\t)
\t(footprint "Test:DRAM_U3"
\t\t(layer "F.Cu")
\t\t(at 70 22 0)
\t\t(property "Reference" "U3" (at 0 -6 0) (layer "F.SilkS"))
\t\t(property "Value" "MT41K256M16TW-107" (at 0 -8 0) (layer "F.SilkS"))
\t\t(fp_rect (start -10 -3) (end 10 3) (stroke (width 0.05) (type solid)) (fill none) (layer "F.CrtYd"))
\t\t(pad "6" smd circle (at -6 -1.5) (size 0.5 0.5) (layers "F.Cu" "F.Mask") (net 6 "DDR_A0"))
\t\t(pad "7" smd circle (at -2 -1.5) (size 0.5 0.5) (layers "F.Cu" "F.Mask") (net 7 "DDR_A1"))
\t\t(pad "8" smd circle (at 3 -1.5) (size 0.5 0.5) (layers "F.Cu" "F.Mask") (net 4 "DDR_CK_P"))
\t\t(pad "9" smd circle (at 4 -1.5) (size 0.5 0.5) (layers "F.Cu" "F.Mask") (net 5 "DDR_CK_N"))
\t)
\t(footprint "Resistor_SMD:R_0402"
\t\t(layer "F.Cu")
\t\t(at 64 15.5 0)
\t\t(property "Reference" "R_VTT1" (at 0 -1 0) (layer "F.SilkS"))
\t\t(property "Value" "49.9" (at 0 1 0) (layer "F.SilkS"))
\t\t(pad "1" smd rect (at 0 0.5) (size 0.5 0.5) (layers "F.Cu" "F.Mask") (net 6 "DDR_A0"))
\t\t(pad "2" smd rect (at 0 -0.5) (size 0.5 0.5) (layers "F.Cu" "F.Mask") (net 3 "VTT"))
\t)
\t(footprint "Resistor_SMD:R_0402"
\t\t(layer "F.Cu")
\t\t(at 68 15.5 0)
\t\t(property "Reference" "R_VTT2" (at 0 -1 0) (layer "F.SilkS"))
\t\t(property "Value" "49.9" (at 0 1 0) (layer "F.SilkS"))
\t\t(pad "1" smd rect (at 0 0.5) (size 0.5 0.5) (layers "F.Cu" "F.Mask") (net 7 "DDR_A1"))
\t\t(pad "2" smd rect (at 0 -0.5) (size 0.5 0.5) (layers "F.Cu" "F.Mask") (net 3 "VTT"))
\t)
\t(footprint "Resistor_SMD:R_0402"
\t\t(layer "F.Cu")
\t\t(at 73 15.5 0)
\t\t(property "Reference" "R_VTT3" (at 0 -1 0) (layer "F.SilkS"))
\t\t(property "Value" "49.9" (at 0 1 0) (layer "F.SilkS"))
\t\t(pad "1" smd rect (at 0 0.5) (size 0.5 0.5) (layers "F.Cu" "F.Mask") (net 4 "DDR_CK_P"))
\t\t(pad "2" smd rect (at 0 -0.5) (size 0.5 0.5) (layers "F.Cu" "F.Mask") (net 3 "VTT"))
\t)
\t(footprint "Resistor_SMD:R_0402"
\t\t(layer "F.Cu")
\t\t(at 74 15.5 0)
\t\t(property "Reference" "R_VTT4" (at 0 -1 0) (layer "F.SilkS"))
\t\t(property "Value" "49.9" (at 0 1 0) (layer "F.SilkS"))
\t\t(pad "1" smd rect (at 0 0.5) (size 0.5 0.5) (layers "F.Cu" "F.Mask") (net 5 "DDR_CK_N"))
\t\t(pad "2" smd rect (at 0 -0.5) (size 0.5 0.5) (layers "F.Cu" "F.Mask") (net 3 "VTT"))
\t)
\t(segment (start 64 15) (end 74 15) (width 0.3) (layer "F.Cu") (net 3) (uuid "40000000-0000-0000-0000-000000000009"))
\t(zone (net 1) (net_name "GND") (layer "In1.Cu") (uuid "40000000-0000-0000-0000-000000000001")
\t\t(connect_pads (clearance 0.25))
\t\t(min_thickness 0.2)
\t\t(fill yes (thermal_gap 0.3) (thermal_bridge_width 0.3))
\t\t(polygon (pts (xy 1 1) (xy 99 1) (xy 99 79) (xy 1 79)))
\t)
\t(zone (net 2) (net_name "VDD_DDR") (layer "In2.Cu") (uuid "40000000-0000-0000-0000-000000000002")
\t\t(connect_pads (clearance 0.25))
\t\t(min_thickness 0.2)
\t\t(fill yes (thermal_gap 0.3) (thermal_bridge_width 0.3))
\t\t(polygon (pts (xy 1 1) (xy 99 1) (xy 99 79) (xy 1 79)))
\t)
)
"""


def _write_e2e_board_with_jlc_pro(pcb_path: Path) -> None:
    """Write synthetic KiCad 10 board plus matching JLC 4-layer .kicad_pro DRC rules."""
    pcb_path.write_text(_build_e2e_ddr_board(), encoding="utf-8")
    pro = {
        "board": {
            "design_settings": {
                "rules": {
                    "min_clearance": 0.09,
                    "min_track_width": 0.09,
                    "min_via_diameter": 0.35,
                    "min_through_hole_diameter": 0.18,
                    "min_via_annular_width": 0.075,
                    "min_copper_edge_clearance": 0.3,
                    "min_hole_clearance": 0.2,
                }
            }
        },
        "net_settings": {
            "classes": [
                {
                    "name": "Default",
                    "clearance": 0.09,
                    "track_width": 0.14,
                    "via_diameter": 0.4,
                    "via_drill": 0.2,
                    "diff_pair_width": 0.12,
                    "diff_pair_gap": 0.18,
                }
            ]
        },
    }
    pcb_path.with_suffix(".kicad_pro").write_text(json.dumps(pro, indent=2), encoding="utf-8")


@pytest.mark.parametrize(
    "topology_mode",
    ["fly_by", "t_topology", "daisy_chain", "star", "multidrop"],
)
def test_end_to_end_pipeline_all_5_topologies(tmp_path: Path, topology_mode: str) -> None:
    in_pcb = tmp_path / f"in_{topology_mode}.kicad_pcb"
    out_pcb = tmp_path / f"out_{topology_mode}.kicad_pcb"
    _write_e2e_board_with_jlc_pro(in_pcb)

    cfg = build_preset_config("JLC04161H-3313", "50_100", topology_mode)  # type: ignore[arg-type]
    assert cfg.topology.addr_cmd_ctrl_clock.vtt_termination.enabled is True

    opts = PipelineOptions(
        enable_pin_swap=True,
        enable_bga_escape_plan=False,
        enable_length_tuning=True,
        run_drc=True,
        grid_step_mm=0.25,
        max_detail_iterations=15,
    )
    res = run_ddr_routing_pipeline(in_pcb, out_pcb, cfg, opts)

    assert out_pcb.exists()
    assert res.detail_report.unrouted_net_ids == []
    assert res.audit_report.ddr_net_count == 9
    assert res.audit_report.max_vias_observed <= 2
    assert res.audit_report.spacing_compliance_pct == 100.0
    assert res.audit_report.spacing_violations == []
    assert res.audit_report.return_path_violations == []
    assert res.audit_report.stub_violations == []
    assert res.audit_report.passed
    assert res.drc_report is not None
    assert res.drc_report.error_count == 0
    assert res.drc_report.unconnected_count == 0
    assert res.drc_report.passed
    assert res.passed

    summary = res.to_summary_dict()
    assert summary["topology_mode"] == topology_mode
    assert summary["stackup_preset"] == "JLC04161H-3313"


def test_pipeline_jlc3313_preset_and_cli_commands(tmp_path: Path) -> None:
    in_pcb = tmp_path / "in_3313.kicad_pcb"
    out_pcb = tmp_path / "out_3313.kicad_pcb"
    _write_e2e_board_with_jlc_pro(in_pcb)

    # Test CLI `route` with JLC04161H-3313 preset
    rep_json = tmp_path / "route_report.json"
    rc = cli_main(
        [
            "route",
            "--input",
            str(in_pcb),
            "--output",
            str(out_pcb),
            "--topology",
            "daisy_chain",
            "--stackup",
            "JLC04161H-3313",
            "--max-vias",
            "2",
            "--grid-step",
            "0.25",
            "--no-length-tune",
            "--skip-drc",
            "--report-json",
            str(rep_json),
        ]
    )
    assert out_pcb.exists()
    assert rep_json.exists()
    data = json.loads(rep_json.read_text(encoding="utf-8"))
    assert data["stackup_preset"] == "JLC04161H-3313"
    assert data["unrouted_nets"] == 0
    assert data["max_vias_per_net"] <= 2
    # Verify actual copper width emitted is JLC04161H-3313 SE width (0.140 mm)
    routed_board = read_kicad_pcb(out_pcb, build_preset_config("JLC04161H-3313", "50_100", "daisy_chain"))
    dq0_segs = routed_board.get_segments_by_net(routed_board.net_name_to_id["DDR_DQ0"])
    assert dq0_segs and dq0_segs[0].width_mm == pytest.approx(0.140)

    # Test CLI `verify`
    ver_json = tmp_path / "verify.json"
    cli_main(
        [
            "verify",
            "--input",
            str(out_pcb),
            "--stackup",
            "JLC04161H-3313",
            "--topology",
            "daisy_chain",
            "--out-json",
            str(ver_json),
            "--skip-drc",
        ]
    )
    assert ver_json.exists()
    vdata = json.loads(ver_json.read_text(encoding="utf-8"))
    assert vdata["audit"]["stackup_preset"] == "JLC04161H-3313"

    # Test CLI `render`
    ren_dir = tmp_path / "renders"
    rc_ren = cli_main(
        ["render", "--input", str(out_pcb), "--out-dir", str(ren_dir), "--prefix", "test3313", "--zoom", "2"]
    )
    assert rc_ren == 0
    assert (ren_dir / "test3313_composite.png").exists()


def test_benchmark_suite_strips_and_compares_topologies(tmp_path: Path) -> None:
    # First produce a valid routed "baseline" PCB, then benchmark stripping & re-routing it
    raw_pcb = tmp_path / "raw.kicad_pcb"
    baseline_pcb = tmp_path / "baseline_sim.kicad_pcb"
    _write_e2e_board_with_jlc_pro(raw_pcb)

    cfg = build_preset_config("JLC04161H-3313", "50_100", "fly_by")
    base_opts = PipelineOptions(
        enable_bga_escape_plan=False,
        enable_length_tuning=True,
        run_drc=False,
        grid_step_mm=0.25,
        max_detail_iterations=12,
    )
    run_ddr_routing_pipeline(raw_pcb, baseline_pcb, cfg, base_opts)

    # Verify strip helper removes DDR copper cleanly while preserving non-DDR copper (e.g. VTT bus)
    stripped = tmp_path / "stripped_check.kicad_pcb"
    strip_ddr_copper_from_pcb(baseline_pcb, stripped, cfg)
    b_stripped = read_kicad_pcb(stripped, cfg)
    ddr_segs_left = [s for s in b_stripped.segments if s.net_id in b_stripped.ddr_groups.all_ddr_net_ids]
    assert len(ddr_segs_left) == 0

    # Run benchmark suite comparing baseline vs fly_by and t_topology
    bench_dir = tmp_path / "bench_out"
    suite = run_benchmark_suite(
        baseline_pcb,
        bench_dir,
        topologies=("fly_by", "t_topology"),
        stackup_preset="JLC04161H-3313",
        base_config=cfg,
        run_drc=True,
        render_views=False,
        pipeline_options=base_opts,
    )

    assert len(suite.automated) == 2
    assert (bench_dir / "benchmark_scorecard.md").exists()
    assert (bench_dir / "benchmark_scorecard.json").exists()
    md = suite.to_markdown()
    assert "Manual Baseline" in md
    assert "Auto (fly_by)" in md
    assert "Auto (t_topology)" in md
    for entry in suite.automated:
        assert entry.drc_errors == 0
        assert entry.drc_unconnected == 0
        assert entry.max_vias_per_net <= 2


def _build_08mm_bga_e2e_board() -> str:
    """Build a 3x 6x6 0.80mm-pitch BGA board (U1 SoC + U2/U3 DRAMs) exercising L1+L4 escape."""
    nets: List[Tuple[int, str]] = [
        (0, ""),
        (1, "GND"),
        (2, "VDD_DDR"),
        (3, "VTT"),
        (4, "DDR_CK_P"),
        (5, "DDR_CK_N"),
        (6, "DDR_A0"),
        (7, "DDR_A1"),
        (8, "DDR_DQS0_P"),
        (9, "DDR_DQS0_N"),
        (10, "DDR_DQ0"),
        (11, "DDR_DQ1"),
        (12, "DDR_DQ2"),
        (13, "DDR_DM0"),
    ]
    net_map = dict(nets)
    net_lines = "\n".join(f'\t(net {nid} "{name}")' for nid, name in nets)
    rows = "ABCDEF"

    def _bga6x6(ref: str, val: str, cx: float, cy: float, assign: dict[Tuple[int, int], int]) -> str:
        pads: List[str] = []
        for r in range(6):
            for c in range(6):
                nid = assign.get((r, c), 0)
                lx = (c - 2.5) * 0.8
                ly = (r - 2.5) * 0.8
                pname = f"{rows[r]}{c + 1}"
                nclause = f' (net {nid} "{net_map[nid]}")' if nid > 0 else ""
                pads.append(
                    f'\t\t(pad "{pname}" smd circle (at {lx:.2f} {ly:.2f}) (size 0.38 0.38) '
                    f'(layers "F.Cu" "F.Mask"){nclause})'
                )
        half = 2.5 * 0.8 + 0.5
        return (
            f'\t(footprint "Package_BGA:BGA-36_6x6_P0.8mm"\n'
            f'\t\t(layer "F.Cu") (at {cx} {cy} 0)\n'
            f'\t\t(property "Reference" "{ref}" (at 0 {half + 2:.1f} 0) (layer "F.SilkS"))\n'
            f'\t\t(property "Value" "{val}" (at 0 {half + 4:.1f} 0) (layer "F.SilkS"))\n'
            f'\t\t(fp_rect (start {-half:.2f} {-half:.2f}) (end {half:.2f} {half:.2f}) '
            f'(stroke (width 0.05) (type solid)) (fill none) (layer "F.CrtYd"))\n'
            + "\n".join(pads)
            + "\n\t)"
        )

    u1_assign = {
        (0, 0): 8,   # DDR_DQS0_P
        (0, 1): 9,   # DDR_DQS0_N
        (2, 0): 10,  # DDR_DQ0
        (3, 0): 11,  # DDR_DQ1
        (2, 2): 12,  # DDR_DQ2 (inner ring depth 2 -> L4 dogbone via)
        (5, 0): 13,  # DDR_DM0
        (0, 3): 6,   # DDR_A0
        (2, 3): 7,   # DDR_A1 (inner ring depth 2 -> L4 dogbone via)
        (0, 4): 4,   # DDR_CK_P
        (0, 5): 5,   # DDR_CK_N
    }
    u2_assign = {
        (5, 0): 10,  # DDR_DQ0
        (4, 0): 11,  # DDR_DQ1
        (3, 2): 12,  # DDR_DQ2 (inner ring depth 2 -> L4 dogbone via)
        (3, 0): 13,  # DDR_DM0
        (5, 2): 8,   # DDR_DQS0_P
        (5, 3): 9,   # DDR_DQS0_N
        (0, 0): 6,   # DDR_A0
        (0, 2): 7,   # DDR_A1
        (5, 4): 4,   # DDR_CK_P
        (5, 5): 5,   # DDR_CK_N
    }
    u3_assign = {
        (0, 0): 6,   # DDR_A0
        (0, 2): 7,   # DDR_A1
        (5, 4): 4,   # DDR_CK_P
        (5, 5): 5,   # DDR_CK_N
    }
    return (
        '(kicad_pcb\n\t(version 20241229)\n\t(generator "ddr_router_bga_e2e_test")\n'
        '\t(general (thickness 1.6))\n'
        '\t(layers\n\t\t(0 "F.Cu" signal) (1 "In1.Cu" power) (2 "In2.Cu" power) (31 "B.Cu" signal)\n'
        '\t\t(37 "F.SilkS" user) (39 "F.Mask" user) (44 "Edge.Cuts" user) (47 "F.CrtYd" user)\n\t)\n'
        f"{net_lines}\n"
        '\t(gr_rect (start 0 0) (end 100 80) (stroke (width 0.1) (type default)) (fill none) (layer "Edge.Cuts"))\n'
        + _bga6x6("U1", "XC7Z020-CLG400", 50, 58, u1_assign)
        + "\n"
        + _bga6x6("U2", "MT41K256M16TW-107", 30, 22, u2_assign)
        + "\n"
        + _bga6x6("U3", "MT41K256M16TW-107", 70, 22, u3_assign)
        + '\n\t(zone (net 1) (net_name "GND") (layer "In1.Cu") (uuid "40000000-0000-0000-0000-000000000001")\n'
        '\t\t(connect_pads (clearance 0.25)) (min_thickness 0.2) (fill yes (thermal_gap 0.3) (thermal_bridge_width 0.3))\n'
        '\t\t(polygon (pts (xy 1 1) (xy 99 1) (xy 99 79) (xy 1 79))))\n'
        '\t(zone (net 2) (net_name "VDD_DDR") (layer "In2.Cu") (uuid "40000000-0000-0000-0000-000000000002")\n'
        '\t\t(connect_pads (clearance 0.25)) (min_thickness 0.2) (fill yes (thermal_gap 0.3) (thermal_bridge_width 0.3))\n'
        '\t\t(polygon (pts (xy 1 1) (xy 99 1) (xy 99 79) (xy 1 79))))\n)\n'
    )


def test_e2e_08mm_bga_escape_and_route(tmp_path: Path) -> None:
    """Verify Phase 2 BGA escape (L1 direct + L4 dogbone vias) integrates cleanly end-to-end."""
    in_pcb = tmp_path / "in_bga6x6.kicad_pcb"
    out_pcb = tmp_path / "out_bga6x6.kicad_pcb"
    in_pcb.write_text(_build_08mm_bga_e2e_board(), encoding="utf-8")
    pro = {
        "board": {
            "design_settings": {
                "rules": {
                    "min_clearance": 0.09,
                    "min_track_width": 0.09,
                    "min_via_diameter": 0.35,
                    "min_through_hole_diameter": 0.18,
                    "min_via_annular_width": 0.075,
                    "min_copper_edge_clearance": 0.3,
                    "min_hole_clearance": 0.2,
                }
            }
        },
        "net_settings": {
            "classes": [
                {
                    "name": "Default",
                    "clearance": 0.09,
                    "track_width": 0.14,
                    "via_diameter": 0.4,
                    "via_drill": 0.2,
                    "diff_pair_width": 0.12,
                    "diff_pair_gap": 0.18,
                }
            ]
        },
    }
    in_pcb.with_suffix(".kicad_pro").write_text(json.dumps(pro, indent=2), encoding="utf-8")

    cfg = build_preset_config("JLC04161H-3313", "50_100", "fly_by")
    cfg.topology.addr_cmd_ctrl_clock.vtt_termination.enabled = False
    opts = PipelineOptions(
        enable_pin_swap=True,
        enable_bga_escape_plan=True,
        enable_length_tuning=True,
        run_drc=True,
        grid_step_mm=0.20,
        max_detail_iterations=15,
    )
    res = run_ddr_routing_pipeline(in_pcb, out_pcb, cfg, opts)

    assert out_pcb.exists()
    assert res.escape_plan is not None
    assert len(res.escape_plan.escaped_pins) == 24
    assert res.escape_plan.l1_count > 0
    assert res.escape_plan.l4_count >= 3
    assert res.escape_plan.unrouted_pins == []
    assert res.detail_report.unrouted_net_ids == []
    assert res.audit_report.max_vias_observed <= 2
    assert res.audit_report.spacing_compliance_pct == 100.0
    assert res.audit_report.spacing_violations == []
    assert res.audit_report.neckdown_violations == []
    assert res.audit_report.return_path_violations == []
    assert res.audit_report.stub_violations == []
    assert res.audit_report.passed
    assert res.drc_report is not None
    assert res.drc_report.error_count == 0
    assert res.drc_report.unconnected_count == 0
    assert res.drc_report.passed
    assert res.passed


def test_multidrop_without_ck_vtt_and_t_topology_fine_grid(tmp_path: Path) -> None:
    """Regression test for #26 edge cases: multidrop without CK VTT and t_topology at 0.10mm grid."""
    # 1. Multidrop when ACC has VTT resistors but CK omits R_VTT3/R_VTT4
    pcb_txt = _build_e2e_ddr_board()
    cut = pcb_txt.index('\t(footprint "Resistor_SMD:R_0402"\n\t\t(layer "F.Cu")\n\t\t(at 73')
    end = pcb_txt.index('\t(segment (start 64 15)')
    pcb_no_ck_vtt = pcb_txt[:cut] + pcb_txt[end:]

    in_md = tmp_path / "in_md_nockvtt.kicad_pcb"
    out_md = tmp_path / "out_md_nockvtt.kicad_pcb"
    _write_e2e_board_with_jlc_pro(in_md)
    in_md.write_text(pcb_no_ck_vtt, encoding="utf-8")

    cfg_md = build_preset_config("JLC04161H-3313", "50_100", "multidrop")
    opts_md = PipelineOptions(
        enable_pin_swap=True,
        enable_bga_escape_plan=False,
        enable_length_tuning=True,
        run_drc=True,
        grid_step_mm=0.25,
        max_detail_iterations=15,
    )
    res_md = run_ddr_routing_pipeline(in_md, out_md, cfg_md, opts_md)
    assert res_md.detail_report.unrouted_net_ids == []
    assert res_md.audit_report.passed
    assert res_md.drc_report is not None and res_md.drc_report.passed
    assert res_md.passed

    # 2. T-topology at default 0.10mm fine grid closes SK-3 (<=10ps) and SK-9 (<=0.5mm)
    in_tt = tmp_path / "in_tt_010.kicad_pcb"
    out_tt = tmp_path / "out_tt_010.kicad_pcb"
    _write_e2e_board_with_jlc_pro(in_tt)

    cfg_tt = build_preset_config("JLC04161H-3313", "50_100", "t_topology")
    opts_tt = PipelineOptions(
        enable_pin_swap=True,
        enable_bga_escape_plan=False,
        enable_length_tuning=True,
        run_drc=True,
        grid_step_mm=0.10,
        max_detail_iterations=15,
    )
    res_tt = run_ddr_routing_pipeline(in_tt, out_tt, cfg_tt, opts_tt)
    assert res_tt.detail_report.unrouted_net_ids == []
    assert res_tt.audit_report.stub_violations == []
    assert res_tt.audit_report.passed
    assert res_tt.drc_report is not None and res_tt.drc_report.passed
    assert res_tt.passed
