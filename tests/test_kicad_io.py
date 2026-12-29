"""Tests for lossless KiCad 10 S-expression I/O, transforms, BGA detection, and net groups."""

from __future__ import annotations

from pathlib import Path

import pytest

from ddr_router.config import RouterConfig
from ddr_router.io import (
    deterministic_uuid,
    dumps_sexp,
    loads_sexp,
    read_kicad_pcb,
    transform_local_to_world,
    write_kicad_pcb,
)
from ddr_router.model import (
    PinSwapMap,
    Point2D,
    RoutingSolution,
    SignalClass,
    TraceSegment,
    Via,
)

from conftest import make_synthetic_ddr_pcb


def test_pad_world_transforms_match_kicad10_pcbnew() -> None:
    # Verified directly against KiCad 10 pcbnew:
    # fp=(50, 60), local=(2, -3): rot=270 -> (53, 62); rot=90 -> (47, 58)
    fp_pos = Point2D(50.0, 60.0)
    local = Point2D(2.0, -3.0)

    w0 = transform_local_to_world(fp_pos, 0.0, local)
    assert (w0.x, w0.y) == pytest.approx((52.0, 57.0))

    w90 = transform_local_to_world(fp_pos, 90.0, local)
    assert (w90.x, w90.y) == pytest.approx((47.0, 58.0))

    w180 = transform_local_to_world(fp_pos, 180.0, local)
    assert (w180.x, w180.y) == pytest.approx((48.0, 63.0))

    w270 = transform_local_to_world(fp_pos, 270.0, local)
    assert (w270.x, w270.y) == pytest.approx((53.0, 62.0))


def test_reader_bga_detection_and_net_classification(tmp_path: Path) -> None:
    pcb_file = tmp_path / "board.kicad_pcb"
    pcb_file.write_text(make_synthetic_ddr_pcb(), encoding="utf-8")

    cfg = RouterConfig()
    board = read_kicad_pcb(pcb_file, cfg)

    assert board.outline is not None
    assert board.outline.area == pytest.approx(80.0 * 60.0)
    assert set(board.footprints.keys()) == {"U1", "U2", "U3", "R_VTT1", "R_VTT2", "C1"}

    # Auto-detects the 3 BGAs (U1, U2, U3) and ignores 0402 passives
    assert set(board.bgas.keys()) == {"U1", "U2", "U3"}
    assert board.bgas["U1"].pitch_mm == pytest.approx(0.80, abs=0.01)
    assert board.bgas["U1"].pad_diameter_mm == pytest.approx(0.38, abs=0.01)
    assert (board.bgas["U1"].num_rows, board.bgas["U1"].num_cols) == (6, 6)
    assert (board.bgas["U2"].num_rows, board.bgas["U2"].num_cols) == (4, 4)

    # Check DDR net extraction
    groups = board.ddr_groups
    assert len(groups.clock_pairs) == 1
    assert groups.clock_pairs[0].pos_name == "DDR_CK_P"
    assert groups.clock_pairs[0].neg_name == "DDR_CK_N"
    assert 0 in groups.byte_lanes and 2 in groups.byte_lanes
    assert groups.specs_by_name["DDR_DQ0"].signal_class == SignalClass.DDR_DQ
    assert groups.specs_by_name["DDR_DM0"].signal_class == SignalClass.DDR_DM
    assert groups.specs_by_name["DDR_DQS0_P"].diff_partner_net_id == board.net_name_to_id["DDR_DQS0_N"]
    assert groups.specs_by_name["DDR_A0"].signal_class == SignalClass.DDR_ACC
    assert groups.specs_by_name["DDR_DRST_B"].signal_class == SignalClass.DDR_RST
    assert board.net_name_to_id["GND"] in groups.gnd_net_ids
    assert board.net_name_to_id["VDD_DDR"] in groups.power_net_ids
    assert board.net_name_to_id["VTT"] in groups.vtt_net_ids


def test_lossless_round_trip_and_routing_patch(tmp_path: Path) -> None:
    # Include a non-DDR segment (GND) and an old DDR_DQ0 segment to verify selective replacement
    init_segs = [
        '(segment (start 5 5) (end 15 5) (width 0.3) (layer "F.Cu") (net 1) (uuid "20000000-0000-0000-0000-000000000001"))',
        '(segment (start 10 30) (end 20 30) (width 0.14) (layer "F.Cu") (net 10) (uuid "20000000-0000-0000-0000-000000000002"))',
    ]
    src = tmp_path / "src.kicad_pcb"
    src.write_text(make_synthetic_ddr_pcb(extra_segments=init_segs), encoding="utf-8")

    # 1. Pure lossless round-trip (solution=None)
    rt = tmp_path / "rt.kicad_pcb"
    write_kicad_pcb(src, rt, solution=None)
    assert loads_sexp(rt.read_text(encoding="utf-8")) == loads_sexp(
        src.read_text(encoding="utf-8")
    )

    # 2. Patch DDR_DQ0 route + pin swap DDR_DQ0 <-> DDR_DQ1 on U2 pads A1/A2
    sol = RoutingSolution(
        routed_net_ids={10},
        segments=[
            TraceSegment(
                net_id=10,
                layer="F.Cu",
                start=Point2D(38.0, 42.0),
                end=Point2D(25.2, 21.2),
                width_mm=0.140,
            )
        ],
        vias=[
            Via(net_id=10, pos=Point2D(30.0, 32.0), pad_mm=0.40, drill_mm=0.20)
        ],
        pin_swaps=PinSwapMap(
            pad_net_swaps={
                ("U2", "A1"): ("DDR_DQ0", "DDR_DQ1"),
                ("U2", "A2"): ("DDR_DQ1", "DDR_DQ0"),
            }
        ),
    )
    out = tmp_path / "routed.kicad_pcb"
    write_kicad_pcb(src, out, solution=sol)

    board_out = read_kicad_pcb(out)
    # Non-DDR GND segment preserved intact
    gnd_segs = board_out.get_segments_by_net(1)
    assert len(gnd_segs) == 1
    assert gnd_segs[0].start == Point2D(5.0, 5.0)

    # Old DDR_DQ0 segment replaced by new segment + via
    dq0_segs = board_out.get_segments_by_net(10)
    assert len(dq0_segs) == 1
    assert dq0_segs[0].start == Point2D(38.0, 42.0)
    assert len(board_out.get_vias_by_net(10)) == 1

    # Zones & footprints preserved intact, and pin swap applied cleanly
    assert len(board_out.zones) == 3
    u2_pads = {p.number: p.net_name for p in board_out.footprints["U2"].pads}
    assert u2_pads["A1"] == "DDR_DQ1"
    assert u2_pads["A2"] == "DDR_DQ0"

    # Deterministic UUIDs on repeated writes
    out2 = tmp_path / "routed2.kicad_pcb"
    write_kicad_pcb(src, out2, solution=sol)
    assert out.read_text(encoding="utf-8") == out2.read_text(encoding="utf-8")
    assert deterministic_uuid("abc") == deterministic_uuid("abc")
    assert dumps_sexp(loads_sexp('(segment (layer "F.Cu") (net 1))')) == '(segment (layer "F.Cu") (net 1))'


def test_baseline_pinout_compatibility_400ball_and_96ball_byte_dram_autoresolve(tmp_path: Path) -> None:
    """Verify reader, net classifier, topology, and BGA escape match baseline CLG400+2xFBGA96 layout.

    Tests exact baseline conventions:
      - U1: 400-ball CLG400 (20x20, 0.80mm pitch, rot=270, Bank 502 facing -Y)
      - U2: 96-ball FBGA (16x9 w/ center alley, rot=180) owning Bytes 2 & 3 (DQ[31:16])
      - U3: 96-ball FBGA (16x9 w/ center alley, rot=180) owning Bytes 0 & 1 (DQ[15:0])
      - Exact 71 HS DDR nets + non-DDR calibration/power nets (DDR_VRN/VRP, U2_ZQ/U3_ZQ, VREF_DDR, VTT, VDD_DDR, GND)
      - R_VTT1..26 on ACC+CK, R_RST pull-down on DDR_DRST_B, R_ZQ1/R_ZQ2 on ZQ pins
    """
    from ddr_router.config import RouterConfig
    from ddr_router.escape import escape_all_bgas
    from ddr_router.topology import synthesize_topologies

    clg400_rows = [
        "A", "B", "C", "D", "E", "F", "G", "H", "J", "K",
        "L", "M", "N", "P", "R", "T", "U", "V", "W", "Y",
    ]
    fbga96_rows = [
        "A", "B", "C", "D", "E", "F", "G", "H",
        "J", "K", "L", "M", "N", "P", "R", "T",
    ]
    fbga96_cols = [1, 2, 3, 7, 8, 9]

    u1_hs = {
        "C3": "DDR_DQ0", "B3": "DDR_DQ1", "A2": "DDR_DQ2", "A4": "DDR_DQ3",
        "D3": "DDR_DQ4", "D1": "DDR_DQ5", "C1": "DDR_DQ6", "E1": "DDR_DQ7",
        "A1": "DDR_DM0", "C2": "DDR_DQS0_P", "B2": "DDR_DQS0_N",
        "E2": "DDR_DQ8", "E3": "DDR_DQ9", "G3": "DDR_DQ10", "H3": "DDR_DQ11",
        "J3": "DDR_DQ12", "H2": "DDR_DQ13", "H1": "DDR_DQ14", "J1": "DDR_DQ15",
        "F1": "DDR_DM1", "G2": "DDR_DQS1_P", "F2": "DDR_DQS1_N",
        "P1": "DDR_DQ16", "P3": "DDR_DQ17", "R3": "DDR_DQ18", "R1": "DDR_DQ19",
        "T4": "DDR_DQ20", "U4": "DDR_DQ21", "U2": "DDR_DQ22", "U3": "DDR_DQ23",
        "T1": "DDR_DM2", "R2": "DDR_DQS2_P", "T2": "DDR_DQS2_N",
        "V1": "DDR_DQ24", "Y3": "DDR_DQ25", "W1": "DDR_DQ26", "Y4": "DDR_DQ27",
        "Y2": "DDR_DQ28", "W3": "DDR_DQ29", "V2": "DDR_DQ30", "V3": "DDR_DQ31",
        "Y1": "DDR_DM3", "W5": "DDR_DQS3_P", "W4": "DDR_DQS3_N",
        "N2": "DDR_A0", "K2": "DDR_A1", "M3": "DDR_A2", "K3": "DDR_A3",
        "M4": "DDR_A4", "L1": "DDR_A5", "L4": "DDR_A6", "K4": "DDR_A7",
        "K1": "DDR_A8", "J4": "DDR_A9", "F5": "DDR_A10", "G4": "DDR_A11",
        "E4": "DDR_A12", "D4": "DDR_A13", "F4": "DDR_A14",
        "L5": "DDR_BA0", "R4": "DDR_BA1", "J5": "DDR_BA2",
        "P4": "DDR_RAS_B", "P5": "DDR_CAS_B", "M5": "DDR_WE_B",
        "N1": "DDR_CS_B", "N3": "DDR_CKE", "N5": "DDR_ODT",
        "B4": "DDR_DRST_B", "L2": "DDR_CK_P", "M2": "DDR_CK_N",
    }
    u1_pwr = {
        "A3": "VDD_DDR", "D2": "VDD_DDR", "H6": "VREF_DDR", "P6": "VREF_DDR",
        "G5": "DDR_VRN", "H5": "DDR_VRP", "B1": "GND", "C4": "GND",
    }
    dram_acc = {
        "N3": "DDR_A0", "P7": "DDR_A1", "P3": "DDR_A2", "N2": "DDR_A3",
        "P8": "DDR_A4", "P2": "DDR_A5", "R8": "DDR_A6", "R2": "DDR_A7",
        "T8": "DDR_A8", "R3": "DDR_A9", "L7": "DDR_A10", "R7": "DDR_A11",
        "N7": "DDR_A12", "T3": "DDR_A13", "T7": "DDR_A14",
        "M2": "DDR_BA0", "N8": "DDR_BA1", "M3": "DDR_BA2",
        "J3": "DDR_RAS_B", "K3": "DDR_CAS_B", "L3": "DDR_WE_B",
        "L2": "DDR_CS_B", "K9": "DDR_CKE", "K1": "DDR_ODT",
        "T2": "DDR_DRST_B", "J7": "DDR_CK_P", "K7": "DDR_CK_N",
        "H1": "VREF_DDR", "M8": "VREF_DDR",
    }
    u2_bytes = {
        "D3": "DDR_DM2", "C7": "DDR_DQS2_P", "B7": "DDR_DQS2_N",
        "A7": "DDR_DQ22", "B8": "DDR_DQ23", "C8": "DDR_DQ21", "D7": "DDR_DQ20",
        "A3": "DDR_DQ19", "A2": "DDR_DQ16", "C3": "DDR_DQ18", "C2": "DDR_DQ17",
        "E7": "DDR_DM3", "F3": "DDR_DQS3_P", "G3": "DDR_DQS3_N",
        "F8": "DDR_DQ26", "H8": "DDR_DQ28", "F7": "DDR_DQ24", "H7": "DDR_DQ30",
        "E3": "DDR_DQ25", "F2": "DDR_DQ27", "G2": "DDR_DQ29", "H3": "DDR_DQ31",
        "L8": "U2_ZQ",
    }
    u3_bytes = {
        "D3": "DDR_DM1", "C7": "DDR_DQS1_P", "B7": "DDR_DQS1_N",
        "A7": "DDR_DQ15", "B8": "DDR_DQ14", "C8": "DDR_DQ13", "D7": "DDR_DQ12",
        "A3": "DDR_DQ11", "A2": "DDR_DQ8", "C3": "DDR_DQ10", "C2": "DDR_DQ9",
        "E7": "DDR_DM0", "F3": "DDR_DQS0_P", "G3": "DDR_DQS0_N",
        "H8": "DDR_DQ7", "H7": "DDR_DQ6", "H3": "DDR_DQ5", "G2": "DDR_DQ2",
        "F8": "DDR_DQ4", "F7": "DDR_DQ1", "F2": "DDR_DQ3", "E3": "DDR_DQ0",
        "L8": "U3_ZQ",
    }

    all_net_names = [
        "", "GND", "VDD_DDR", "VTT", "VREF_DDR", "DDR_VRN", "DDR_VRP", "U2_ZQ", "U3_ZQ",
    ] + sorted(set(u1_hs.values()))
    nid_of = {n: i for i, n in enumerate(all_net_names)}
    net_decl = "\n".join(f'\t(net {i} "{n}")' for i, n in enumerate(all_net_names))

    u1_pads = []
    for r_idx, r_ch in enumerate(clg400_rows):
        for c_idx in range(20):
            ball = f"{r_ch}{c_idx + 1}"
            nname = u1_hs.get(ball, u1_pwr.get(ball, ""))
            nid = nid_of[nname]
            lx, ly = round(-7.6 + c_idx * 0.8, 4), round(-7.6 + r_idx * 0.8, 4)
            u1_pads.append(
                f'\t\t(pad "{ball}" smd circle (at {lx} {ly}) (size 0.38 0.38) '
                f'(layers "F.Cu" "F.Mask") (net {nid} "{nname}"))'
            )

    def _dram_fp(ref: str, cx: float, cy: float, byte_map: dict[str, str]) -> str:
        pads = []
        combined = {**dram_acc, **byte_map}
        for r_idx, r_ch in enumerate(fbga96_rows):
            for c_num in fbga96_cols:
                ball = f"{r_ch}{c_num}"
                nname = combined.get(ball, "GND" if (r_idx + c_num) % 2 == 0 else "VDD_DDR")
                nid = nid_of[nname]
                lx, ly = round(-3.2 + (c_num - 1) * 0.8, 4), round(-6.0 + r_idx * 0.8, 4)
                pads.append(
                    f'\t\t(pad "{ball}" smd circle (at {lx} {ly}) (size 0.38 0.38) '
                    f'(layers "F.Cu" "F.Mask") (net {nid} "{nname}"))'
                )
        return (
            f'\t(footprint "Package_BGA:Micron_FBGA-96_P0.8mm" (layer "F.Cu") (at {cx} {cy} 180)\n'
            f'\t\t(property "Reference" "{ref}" (at 0 -9 0) (layer "F.SilkS"))\n'
            f'\t\t(property "Value" "MT41K256M16TW-107" (at 0 -11 0) (layer "F.SilkS"))\n'
            f'\t\t(fp_rect (start -4.0 -7.0) (end 4.0 7.0) (stroke (width 0.05) (type solid)) (fill none) (layer "F.CrtYd"))\n'
            + "\n".join(pads)
            + "\n\t)"
        )

    # 26 VTT resistors + R_RST pull-down + R_ZQ1/R_ZQ2
    term_nets = [n for n in sorted(set(u1_hs.values())) if not n.startswith(("DDR_DQ", "DDR_DM", "DDR_DQS")) and n != "DDR_DRST_B"]
    assert len(term_nets) == 26
    passives = []
    for idx, tnet in enumerate(term_nets):
        rx = round(84.0 + (idx % 13) * 1.5, 2)
        ry = 16.0 if idx < 13 else 19.0
        passives.append(
            f'\t(footprint "Resistor_SMD:R_0402" (layer "F.Cu") (at {rx} {ry} 0)\n'
            f'\t\t(property "Reference" "R_VTT{idx + 1}" (at 0 -1 0) (layer "F.SilkS"))\n'
            f'\t\t(property "Value" "49.9" (at 0 1 0) (layer "F.SilkS"))\n'
            f'\t\t(pad "1" smd rect (at 0 0.5) (size 0.5 0.5) (layers "F.Cu" "F.Mask") (net {nid_of[tnet]} "{tnet}"))\n'
            f'\t\t(pad "2" smd rect (at 0 -0.5) (size 0.5 0.5) (layers "F.Cu" "F.Mask") (net {nid_of["VTT"]} "VTT"))\n\t)'
        )
    passives.append(
        f'\t(footprint "Resistor_SMD:R_0402" (layer "F.Cu") (at 82.0 25.0 0)\n'
        f'\t\t(property "Reference" "R_RST" (at 0 -1 0) (layer "F.SilkS"))\n'
        f'\t\t(property "Value" "4.7k" (at 0 1 0) (layer "F.SilkS"))\n'
        f'\t\t(pad "1" smd rect (at 0 0.5) (size 0.5 0.5) (layers "F.Cu" "F.Mask") (net {nid_of["DDR_DRST_B"]} "DDR_DRST_B"))\n'
        f'\t\t(pad "2" smd rect (at 0 -0.5) (size 0.5 0.5) (layers "F.Cu" "F.Mask") (net {nid_of["GND"]} "GND"))\n\t)'
    )
    for rref, zqnet, zx in (("R_ZQ1", "U2_ZQ", 26.0), ("R_ZQ2", "U3_ZQ", 84.0)):
        passives.append(
            f'\t(footprint "Resistor_SMD:R_0402" (layer "F.Cu") (at {zx} 32.0 0)\n'
            f'\t\t(property "Reference" "{rref}" (at 0 -1 0) (layer "F.SilkS"))\n'
            f'\t\t(property "Value" "240" (at 0 1 0) (layer "F.SilkS"))\n'
            f'\t\t(pad "1" smd rect (at 0 0.5) (size 0.5 0.5) (layers "F.Cu" "F.Mask") (net {nid_of[zqnet]} "{zqnet}"))\n'
            f'\t\t(pad "2" smd rect (at 0 -0.5) (size 0.5 0.5) (layers "F.Cu" "F.Mask") (net {nid_of["GND"]} "GND"))\n\t)'
        )

    pcb_text = (
        '(kicad_pcb\n\t(version 20241229)\n\t(generator "baseline_compat_test")\n\t(general (thickness 1.6))\n'
        '\t(layers\n\t\t(0 "F.Cu" signal) (1 "In1.Cu" power) (2 "In2.Cu" power) (31 "B.Cu" signal)\n'
        '\t\t(37 "F.SilkS" user) (39 "F.Mask" user) (44 "Edge.Cuts" user) (47 "F.CrtYd" user)\n\t)\n'
        + net_decl + "\n"
        '\t(gr_rect (start 0 0) (end 110 90) (stroke (width 0.1) (type default)) (fill none) (layer "Edge.Cuts"))\n'
        '\t(footprint "Package_BGA:Xilinx_CLG400_P0.8mm" (layer "F.Cu") (at 55 66 270)\n'
        '\t\t(property "Reference" "U1" (at 0 10 0) (layer "F.SilkS"))\n'
        '\t\t(property "Value" "XC7Z020-CLG400" (at 0 12 0) (layer "F.SilkS"))\n'
        '\t\t(fp_rect (start -8.5 -8.5) (end 8.5 8.5) (stroke (width 0.05) (type solid)) (fill none) (layer "F.CrtYd"))\n'
        + "\n".join(u1_pads) + "\n\t)\n"
        + _dram_fp("U2", 34.0, 32.0, u2_bytes) + "\n"
        + _dram_fp("U3", 76.0, 32.0, u3_bytes) + "\n"
        + "\n".join(passives) + "\n)\n"
    )
    pcb_file = tmp_path / "baseline_compat.kicad_pcb"
    pcb_file.write_text(pcb_text, encoding="utf-8")

    cfg = RouterConfig()
    board = read_kicad_pcb(pcb_file, cfg)

    # 1. Exact 71 high-speed DDR nets & non-DDR calibration/power isolation
    assert len(board.ddr_groups.all_ddr_net_ids) == 71
    for non_ddr in ("GND", "VDD_DDR", "VTT", "VREF_DDR", "DDR_VRN", "DDR_VRP", "U2_ZQ", "U3_ZQ"):
        assert board.net_name_to_id[non_ddr] not in board.ddr_groups.all_ddr_net_ids

    # 2. Byte-lane dram_ref auto-resolved from actual pads (Bytes 0/1 -> U3, Bytes 2/3 -> U2!)
    assert board.ddr_groups.byte_lanes[0].dram_ref == "U3"
    assert board.ddr_groups.byte_lanes[1].dram_ref == "U3"
    assert board.ddr_groups.byte_lanes[2].dram_ref == "U2"
    assert board.ddr_groups.byte_lanes[3].dram_ref == "U2"

    # 3. All 3 BGAs auto-detected with authentic 0.80mm geometry
    assert set(board.bgas.keys()) == {"U1", "U2", "U3"}
    assert board.bgas["U1"].num_rows == 20 and board.bgas["U1"].num_cols == 20
    assert board.bgas["U2"].num_rows == 16 and board.bgas["U2"].num_cols == 9
    assert board.bgas["U3"].num_rows == 16 and board.bgas["U3"].num_cols == 9

    # 4. Topologies include R_RST on DDR_DRST_B and R_VTT on all 26 ACC+CK nets
    trees = synthesize_topologies(board, board.ddr_groups, cfg)
    assert len(trees) == 71
    rst_tree = trees[board.net_name_to_id["DDR_DRST_B"]]
    assert "R_RST.1" in rst_tree.nodes
    for tnet in term_nets:
        ttree = trees[board.net_name_to_id[tnet]]
        assert any(nd.kind == "vtt_pin" for nd in ttree.nodes.values()), f"Missing VTT on {tnet}"

    # 5. Full 169-pin MCMF BGA escape succeeds 100% on authentic CLG400 + 2x FBGA96 layout
    plan = escape_all_bgas(board, cfg)
    assert plan.unrouted_pins == []
    assert len(plan.escaped_pins) == 71 + 49 + 49
