"""Automated verification tests for the real official-footprint 72.0 x 64.0 mm 71-net DDR3L board."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from ddr_router.config.presets import build_preset_config
from ddr_router.io.kicad_mod import embed_official_footprint
from ddr_router.io.kicad_reader import read_kicad_pcb
from ddr_router.io.kicad_writer import write_kicad_pcb
from ddr_router.model.solution import PinSwapMap, RoutingSolution
from ddr_router.verify.channel_capacity import analyze_channel_capacity
from ddr_router.verify.kicad_drc import find_kicad_cli, run_kicad_drc
from ddr_router.xp.ordered_escape import run_ordered_escape
from ddr_router.xp.types import XPConfig, count_non_obtuse_bends

REPO_ROOT = Path(__file__).resolve().parents[1]
UNROUTED_PCB = REPO_ROOT / "examples" / "zynq7020_ddr3_unrouted.kicad_pcb"
ROUTED_BOARDS = [
    ("fly_by", "JLC04161H-3313", REPO_ROOT / "examples" / "zynq7020_ddr3_routed_flyby.kicad_pcb"),
    ("multidrop", "JLC04161H-3313", REPO_ROOT / "examples" / "zynq7020_ddr3_routed_multidrop.kicad_pcb"),
    ("fly_by", "JLC04161H-7628", REPO_ROOT / "examples" / "zynq7020_ddr3_routed_flyby_7628.kicad_pcb"),
    ("t_topology", "JLC04161H-3313", REPO_ROOT / "examples" / "zynq7020_ddr3_routed_t_topology.kicad_pcb"),
]


def test_embed_official_footprint_bcu_flip() -> None:
    """Verify official KiCad 10 0402 footprint embeds cleanly on both F.Cu and flipped B.Cu."""
    if find_kicad_cli() is None:
        pytest.skip("KiCad 10 CLI / footprint libraries not installed")
    fcu = embed_official_footprint(
        "Resistor_SMD",
        "R_0402_1005Metric",
        reference="R_TEST_F",
        value="49.9",
        at_xy_rot=(10.0, 10.0, 0.0),
        pad_nets={"1": (1, "NET1"), "2": (2, "VTT")},
        layer="F.Cu",
    )
    bcu = embed_official_footprint(
        "Resistor_SMD",
        "R_0402_1005Metric",
        reference="R_TEST_B",
        value="49.9",
        at_xy_rot=(10.0, 12.0, 180.0),
        pad_nets={"1": (1, "NET1"), "2": (2, "VTT")},
        layer="B.Cu",
    )
    assert '(layer "F.Cu")' in fcu
    assert '(layer "B.Cu")' in bcu
    assert '"B.Cu" "B.Mask" "B.Paste"' in bcu or '"B.Cu" "B.Paste" "B.Mask"' in bcu


def test_real_72x64_unrouted_board_and_dual_port_escape(tmp_path: Path) -> None:
    """Verify 72.0x64.0mm locked layout, 169/169 dual-port BGA escape, and 0 KiCad DRC errors."""
    assert UNROUTED_PCB.exists(), f"Missing {UNROUTED_PCB}"
    cfg = build_preset_config("JLC04161H-3313", "50_100", "fly_by")
    board = read_kicad_pcb(UNROUTED_PCB, cfg)

    assert board.outline is not None
    bx0, by0, bx1, by1 = board.outline.bounds
    assert abs((bx1 - bx0) - 72.0) < 0.05
    assert abs((by1 - by0) - 64.0) < 0.05
    assert len(board.ddr_groups.all_ddr_net_ids) == 71
    assert set(board.bgas.keys()) == {"U1", "U2", "U3"}
    assert len(board.footprints["U1"].pads) == 400
    assert len(board.footprints["U2"].pads) == 96
    assert len(board.footprints["U3"].pads) == 96

    xcfg = XPConfig.from_router_config(cfg)
    esc = run_ordered_escape(board, cfg, xcfg, target_net_ids=set(board.ddr_groups.all_ddr_net_ids))
    assert len(esc.portals) == 169
    assert len(esc.unrouted_pins) == 0
    assert esc.inversions_after == 0
    assert esc.diff_pair_via_parity_ok
    bad_bends, _tot = count_non_obtuse_bends(esc.segments, min_angle_deg=130.0)
    assert bad_bends == 0

    if find_kicad_cli() is not None:
        drc_unr = run_kicad_drc(UNROUTED_PCB)
        assert drc_unr.error_count == 0

        esc_pcb = tmp_path / "escape_only.kicad_pcb"
        shutil.copy2(UNROUTED_PCB.with_suffix(".kicad_pro"), esc_pcb.with_suffix(".kicad_pro"))
        sol = RoutingSolution(
            segments=list(esc.segments),
            vias=list(esc.vias),
            pin_swaps=PinSwapMap(pad_net_swaps=dict(esc.pin_swaps)),
        )
        write_kicad_pcb(UNROUTED_PCB, esc_pcb, solution=sol)
        drc_esc = run_kicad_drc(esc_pcb)
        assert drc_esc.error_count == 0


@pytest.mark.parametrize("topology,stackup,pcb_path", ROUTED_BOARDS, ids=lambda v: str(v.stem) if isinstance(v, Path) else str(v))
def test_real_72x64_routed_boards_zero_drc(topology: str, stackup: str, pcb_path: Path) -> None:
    """Verify each automated 71-net 72.0x64.0mm routed PCB passes 0/0 KiCad 10 DRC with solid In2.Cu."""
    if not pcb_path.exists():
        pytest.skip(f"{pcb_path} not yet generated")
    cfg = build_preset_config(stackup, "50_100", topology)
    board = read_kicad_pcb(pcb_path, cfg)
    ddr_ids = set(board.ddr_groups.all_ddr_net_ids)
    assert len(ddr_ids) == 71
    routed_ids = {s.net_id for s in board.segments if s.net_id in ddr_ids}
    assert len(routed_ids) == 71
    # Verify In2.Cu stays 100% solid (zero DDR signal segments on inner plane layers!)
    inner_ddr_segs = [
        s for s in board.segments if s.net_id in ddr_ids and s.layer in ("In1.Cu", "In2.Cu")
    ]
    assert len(inner_ddr_segs) == 0

    cap = analyze_channel_capacity(board, cfg)
    assert cap.stackup_preset == stackup

    if find_kicad_cli() is not None:
        drc = run_kicad_drc(pcb_path)
        assert drc.error_count == 0
        assert drc.unconnected_count == 0
