"""Tests for deterministic geometric byte-lane ribbon & crossbar synthesizer."""

from __future__ import annotations

from pathlib import Path

import pytest

from ddr_router.config import build_preset_config
from ddr_router.io import read_kicad_pcb
from ddr_router.model.board import BoardModel, Footprint, LayerInfo, NetInfo, Pad
from ddr_router.model.geometry import Point2D
from ddr_router.xp import EscapePortal, OrderedEscapeResult, XPConfig
from ddr_router.xp.ordered_escape import run_ordered_escape
from ddr_router.xp.ribbon_connector import (
    ByteLaneRibbonResult,
    synthesize_byte_lane_ribbons,
)
from ddr_router.xp.sketch_planner import plan_sketch_corridors
from shapely.geometry import box

REPO_ROOT = Path(__file__).resolve().parent.parent
ZYNQ_PCB = REPO_ROOT / "examples" / "zynq7020_ddr3_unrouted.kicad_pcb"
KINTEX_PCB = REPO_ROOT / "examples" / "kintex7_7k325t_4x_ddr3_unrouted.kicad_pcb"


def _make_synthetic_byte_board(n_se: int = 9) -> tuple[BoardModel, OrderedEscapeResult, XPConfig]:
    """Build a clean synthetic board with 1 controller + 1 DRAM and 11 unblocked portals."""
    from ddr_router.model.netlist import DDRNetGroups

    xcfg = XPConfig()
    nets: dict[int, NetInfo] = {0: NetInfo(0, ""), 1: NetInfo(1, "GND")}
    u1_pads: list[Pad] = []
    u2_pads: list[Pad] = []
    portals: dict[tuple[str, str], EscapePortal] = {}
    portals_by_net: dict[int, list[EscapePortal]] = {}

    xs_u1 = [20.0 + i * 0.80 for i in range(n_se + 2)]
    xs_u2 = [21.2 + i * 0.80 for i in range(n_se + 2)]
    for i in range(n_se + 2):
        nid = 10 + i
        is_diff = i >= n_se
        name = f"DDR_DQ{i}" if i < n_se - 1 else ("DDR_DM0" if i == n_se - 1 else ("DDR_DQS0_P" if i == n_se else "DDR_DQS0_N"))
        nets[nid] = NetInfo(nid, name)
        role = "P" if i == n_se else ("N" if i == n_se + 1 else None)
        partner = (10 + n_se + 1) if i == n_se else ((10 + n_se) if i == n_se + 1 else None)
        p1_pos = Point2D(xs_u1[i], 38.0)
        p2_pos = Point2D(xs_u2[i], 24.0)
        u1_pads.append(Pad("U1", f"A{i}", "smd", "circle", p1_pos, p1_pos, (0.38, 0.38), 0.0, ("F.Cu",), nid, name))
        u2_pads.append(Pad("U2", f"B{i}", "smd", "circle", p2_pos, p2_pos, (0.38, 0.38), 0.0, ("F.Cu",), nid, name))
        lyr1 = "F.Cu" if (is_diff or i % 2 == 0) else "B.Cu"
        lyr2 = "F.Cu" if (is_diff or i % 3 != 0) else "B.Cu"
        ep1 = EscapePortal(
            net_id=nid, net_name=name, bga_ref="U1", pad_number=f"A{i}",
            pad_pos=p1_pos, exit_pos=p1_pos, layer=lyr1, direction="NORTH", order_index=i,
            width_mm=0.120 if is_diff else 0.140, is_diff=is_diff, diff_role=role,
            diff_partner_net_id=partner, group_kind="BYTE0",
        )
        ep2 = EscapePortal(
            net_id=nid, net_name=name, bga_ref="U2", pad_number=f"B{i}",
            pad_pos=p2_pos, exit_pos=p2_pos, layer=lyr2, direction="SOUTH", order_index=i,
            width_mm=0.120 if is_diff else 0.140, is_diff=is_diff, diff_role=role,
            diff_partner_net_id=partner, group_kind="BYTE0",
        )
        portals[("U1", f"A{i}")] = ep1
        portals[("U2", f"B{i}")] = ep2
        portals_by_net[nid] = [ep1, ep2]

    # Add filler pads so U1 has >= 64 pads (recognized as controller ref dynamically)
    for k in range(60):
        fp = Point2D(15.0 + (k % 10) * 0.8, 42.0 + (k // 10) * 0.8)
        u1_pads.append(Pad("U1", f"Z{k}", "smd", "circle", fp, fp, (0.38, 0.38), 0.0, ("F.Cu",), 1, "GND"))

    fps = {
        "U1": Footprint("U1", "CTRL", "BGA", "F.Cu", Point2D(25.0, 44.0), 0.0, pads=u1_pads, courtyard=box(14.0, 37.5, 36.0, 50.0)),
        "U2": Footprint("U2", "DRAM", "BGA", "F.Cu", Point2D(25.0, 18.0), 0.0, pads=u2_pads, courtyard=box(18.0, 14.0, 34.0, 24.5)),
    }
    board = BoardModel(
        source_path=Path("synthetic.kicad_pcb"),
        outline=box(0.0, 0.0, 60.0, 60.0),
        layers={"F.Cu": LayerInfo(0, "F.Cu", "signal"), "B.Cu": LayerInfo(31, "B.Cu", "signal")},
        nets=nets,
        footprints=fps,
        ddr_groups=DDRNetGroups(),
    )
    esc = OrderedEscapeResult(portals=portals, portals_by_net=portals_by_net, segments=[], vias=[])
    return board, esc, xcfg


def test_synthetic_clean_11net_byte_lane_100pct_routed_zero_bad_bends():
    board, esc, xcfg = _make_synthetic_byte_board(n_se=9)
    res = synthesize_byte_lane_ribbons(board, esc, None, xcfg, add_stitching_vias=True)

    assert isinstance(res, ByteLaneRibbonResult)
    assert len(res.routed_net_ids) == 11
    assert res.failed_net_ids == []
    assert res.right_angle_count == 0
    assert res.obtuse_bend_pct == pytest.approx(100.0, abs=0.01)
    assert res.max_vias_per_net <= 2
    assert res.runtime_s < 1.0
    # Verify exact controlled-impedance widths across all emitted segments
    for seg in res.segments:
        assert seg.width_mm in (pytest.approx(0.140, abs=1e-6), pytest.approx(0.120, abs=1e-6))


def test_zynq7020_byte0_to_byte3_zero_bad_bends_and_max_2_vias():
    if not ZYNQ_PCB.exists():
        pytest.skip(f"Missing {ZYNQ_PCB}")
    cfg = build_preset_config("JLC04161H-3313", "50_100", "fly_by")
    xcfg = XPConfig.from_router_config(cfg)
    board = read_kicad_pcb(ZYNQ_PCB, cfg)
    esc = run_ordered_escape(board, cfg, xcfg, optimize_pin_swap=True)
    sketch = plan_sketch_corridors(board, cfg, xcfg, esc, topology_mode="fly_by")

    res = synthesize_byte_lane_ribbons(board, esc, sketch, xcfg, include_escape_copper=True)
    assert res.right_angle_count == 0
    assert res.obtuse_bend_pct == pytest.approx(100.0, abs=0.01)
    assert res.max_vias_per_net <= 2
    assert set(res.per_lane_stats.keys()) == {"BYTE0", "BYTE1", "BYTE2", "BYTE3"}
    assert len(res.routed_net_ids) >= 18
    # Trapped F.Cu DQS-pocket portals honestly reported for Stage 1 refinement
    trapped_names = {d["net"] for d in res.diagnostics["trapped_u1_pockets"]}
    assert {"DDR_DQ19", "DDR_DM1", "DDR_DQ6"}.issubset(trapped_names)


def test_kintex7_4x_ddr3_byte0_to_byte7_scaling():
    if not KINTEX_PCB.exists():
        pytest.skip(f"Missing {KINTEX_PCB}")
    cfg = build_preset_config("JLC04161H-3313", "50_100", "fly_by")
    xcfg = XPConfig.from_router_config(cfg)
    board = read_kicad_pcb(KINTEX_PCB, cfg)
    esc = run_ordered_escape(board, cfg, xcfg, optimize_pin_swap=True)

    res = synthesize_byte_lane_ribbons(board, esc, None, xcfg, include_escape_copper=False)
    assert set(res.per_lane_stats.keys()) == {f"BYTE{i}" for i in range(8)}
    assert res.diagnostics["dram_refs"] == ["U2", "U3", "U4", "U5"]
    assert res.right_angle_count == 0
    assert res.obtuse_bend_pct == pytest.approx(100.0, abs=0.01)
    assert res.max_vias_per_net <= 2
    assert len(res.routed_net_ids) > 0
