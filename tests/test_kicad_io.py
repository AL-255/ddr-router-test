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
