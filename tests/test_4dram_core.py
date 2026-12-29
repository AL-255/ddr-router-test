"""Tests for generalized 2x & 4x inline DDR3L schema, presets, topologies, and delay model."""

from __future__ import annotations

from pathlib import Path

import pytest

from ddr_router.config.presets import build_preset_config
from ddr_router.config.schema import RouterConfig
from ddr_router.io.kicad_reader import read_kicad_pcb
from ddr_router.length_tune.delay_model import BranchFlightTime, NetFlightTime
from ddr_router.model.netlist import SignalClass
from ddr_router.topology import resolve_dram_order, synthesize_topologies
from ddr_router.xp.types import XPConfig

REPO_ROOT = Path(__file__).resolve().parents[1]
ZYNQ_UNROUTED = REPO_ROOT / "examples" / "zynq7020_ddr3_unrouted.kicad_pcb"
KINTEX_UNROUTED = REPO_ROOT / "examples" / "kintex7_7k325t_4x_ddr3_unrouted.kicad_pcb"


def test_schema_default_byte_lanes_cover_64bit_without_breaking_32bit() -> None:
    cfg = RouterConfig()
    assert len(cfg.net_groups.byte_lanes) == 8
    assert [bl.id for bl in cfg.net_groups.byte_lanes] == list(range(8))

    # Zynq-7020 32-bit board auto-filters to 4 active byte lanes & 71 HS nets
    b_zynq = read_kicad_pcb(ZYNQ_UNROUTED, cfg)
    assert sorted(b_zynq.ddr_groups.byte_lanes) == [0, 1, 2, 3]
    assert len(b_zynq.ddr_groups.all_ddr_net_ids) == 71
    assert resolve_dram_order(b_zynq, cfg) == ["U2", "U3"]


@pytest.mark.skipif(not KINTEX_UNROUTED.exists(), reason="Kintex-7 4x DDR3L board not present")
def test_schema_and_all_5_topologies_auto_discover_kintex7_4x_ddr3() -> None:
    # Even with default 32-bit config, classify_ddr_nets + resolve_dram_order auto-discover U2..U5 & BYTE0..7!
    for topo in ("fly_by", "t_topology", "daisy_chain", "star", "multidrop"):
        cfg = build_preset_config("JLC04161H-3313", "50_100", topo)
        board = read_kicad_pcb(KINTEX_UNROUTED, cfg)
        drams = resolve_dram_order(board, cfg)
        assert drams == ["U2", "U3", "U4", "U5"]
        assert sorted(board.ddr_groups.byte_lanes) == list(range(8))
        assert len(board.ddr_groups.all_ddr_net_ids) == 115

        trees = synthesize_topologies(board, board.ddr_groups, cfg)
        assert len(trees) == 115

        # Inspect one shared address tree to confirm 4-DRAM topology geometry
        a0_id = board.net_name_to_id["DDR_A0"]
        t = trees[a0_id]
        dram_nodes = [n for n in t.nodes.values() if n.kind == "dram_pin"]
        assert {n.footprint_ref for n in dram_nodes} == {"U2", "U3", "U4", "U5"}
        if topo == "t_topology":
            split_nodes = [n for n in t.nodes.values() if n.kind == "steiner_branch"]
            # 2-level binary H/T-tree has 3 split nodes (M0, M_L, M_R)
            assert len(split_nodes) == 3
        elif topo == "star":
            hubs = [n for n in t.nodes.values() if n.kind == "steiner_branch"]
            assert len(hubs) == 1
        elif topo == "fly_by":
            taps = [n for n in t.nodes.values() if n.kind == "steiner_branch"]
            assert len(taps) == 4


def test_build_preset_config_dram_count_4_and_xp_config() -> None:
    cfg4 = build_preset_config("JLC04161H-3313", "50_100", "t_topology", dram_count=4)
    assert cfg4.topology.addr_cmd_ctrl_clock.dram_order == ["U2", "U3", "U4", "U5"]
    assert "kintex7_4x_ddr3l" in cfg4.project_name
    xcfg = XPConfig.from_router_config(cfg4)
    assert xcfg.topology_mode == "t_topology"
    assert xcfg.se_width_mm == pytest.approx(0.140)
    assert xcfg.diff_width_mm == pytest.approx(0.120)
    assert xcfg.diff_gap_mm == pytest.approx(0.180)


def test_delay_model_flyby_hops_4_drams() -> None:
    def _br(sink: str, segs: tuple[int, ...]) -> BranchFlightTime:
        return BranchFlightTime(
            net_id=1,
            net_name="DDR_A0",
            source_ref="U1",
            sink_ref=sink,
            length_mm=float(len(segs)),
            layer_lengths_mm={"B.Cu": float(len(segs))},
            via_count=1,
            trace_delay_ps=6.0 * len(segs),
            via_delay_ps=10.5,
            package_delay_ps=0.0,
            total_delay_ps=6.0 * len(segs) + 10.5,
            segment_indices=segs,
        )

    # Trunk segments 0 (U1->U2), 1 (U2->U3), 2 (U3->U4), 3 (U4->U5), 4 (U5->VTT)
    # Tap stubs: 10 (U2), 11 (U3), 12 (U4), 13 (U5)
    nft = NetFlightTime(
        net_id=1,
        net_name="DDR_A0",
        signal_class=SignalClass.DDR_ACC,
        is_diff=False,
        total_length_mm=20.0,
        branches={
            "U2": _br("U2", (0, 10)),
            "U3": _br("U3", (0, 1, 11)),
            "U4": _br("U4", (0, 1, 2, 12)),
            "U5": _br("U5", (0, 1, 2, 3, 13)),
            "R_VTT1": _br("R_VTT1", (0, 1, 2, 3, 4)),
        },
    )
    hops = nft.flyby_hop_segment_indices(["U2", "U3", "U4", "U5"], ["R_VTT1"])
    assert hops == {"U2": [0], "U3": [1], "U4": [2], "U5": [3]}
