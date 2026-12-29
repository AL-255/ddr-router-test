"""Tests for Stage 1 Target-Aware Ordered Escape Routing (OER) & Joint DQ Pin-Swap."""

from __future__ import annotations

import copy
import shutil
from pathlib import Path

import pytest

from ddr_router.config import build_preset_config
from ddr_router.io import read_kicad_pcb, write_kicad_pcb
from ddr_router.model import RoutingSolution, SpatialIndex
from ddr_router.verify import run_kicad_drc
from ddr_router.xp import (
    EscapePortal,
    OrderedEscapeResult,
    XPConfig,
    count_non_obtuse_bends,
)
from ddr_router.xp.ordered_escape import (
    NORTHERN_DIRECTIONS,
    count_kendall_tau_inversions,
    escape_bga_ordered,
    optimize_joint_dq_swaps,
    run_ordered_escape,
)

from test_topology import build_realistic_zynq_2x_ddr3l_pcb

REPO_ROOT = Path(__file__).resolve().parent.parent
REAL_UNROUTED_PCB = REPO_ROOT / "examples" / "zynq7020_ddr3_unrouted.kicad_pcb"
REAL_UNROUTED_PRO = REPO_ROOT / "examples" / "zynq7020_ddr3_unrouted.kicad_pro"
KINTEX7_UNROUTED_PCB = REPO_ROOT / "examples" / "kintex7_7k325t_4x_ddr3_unrouted.kicad_pcb"
KINTEX7_UNROUTED_PRO = REPO_ROOT / "examples" / "kintex7_7k325t_4x_ddr3_unrouted.kicad_pro"


def _strip_inner_tracks(pcb_src: Path, pcb_dst: Path) -> None:
    """Copy a .kicad_pcb removing only In1.Cu/In2.Cu routed segments (keeping zones & outer copper)."""
    lines = pcb_src.read_text(encoding="utf-8").splitlines(keepends=True)
    out: list[str] = []
    skip_seg = False
    seg_buf: list[str] = []
    depth = 0
    for line in lines:
        if not skip_seg and line.lstrip().startswith("(segment"):
            skip_seg = True
            seg_buf = [line]
            depth = line.count("(") - line.count(")")
            if depth <= 0:
                text = "".join(seg_buf)
                if '"In1.Cu"' not in text and '"In2.Cu"' not in text:
                    out.extend(seg_buf)
                skip_seg = False
                seg_buf = []
            continue
        if skip_seg:
            seg_buf.append(line)
            depth += line.count("(") - line.count(")")
            if depth <= 0:
                text = "".join(seg_buf)
                if '"In1.Cu"' not in text and '"In2.Cu"' not in text:
                    out.extend(seg_buf)
                skip_seg = False
                seg_buf = []
            continue
        out.append(line)
    pcb_dst.write_text("".join(out), encoding="utf-8")


def test_kendall_tau_inversions_exact() -> None:
    assert count_kendall_tau_inversions([0, 1, 2, 3], [0, 1, 2, 3]) == 0
    assert count_kendall_tau_inversions([0, 1, 2, 3], [3, 2, 1, 0]) == 6
    assert count_kendall_tau_inversions([0, 1, 2, 3], [1, 0, 3, 2]) == 2
    assert count_kendall_tau_inversions([1.0], [2.0]) == 0


def test_joint_dq_pin_swap_protects_dm_dqs_and_zeroes_crossings(tmp_path: Path) -> None:
    pcb = tmp_path / "scrambled_dq.kicad_pcb"
    pcb.write_text(build_realistic_zynq_2x_ddr3l_pcb(scramble_dq=True), encoding="utf-8")
    cfg = build_preset_config("JLC04161H-3313", "50_100", "fly_by")
    board = read_kicad_pcb(pcb, cfg)

    res = optimize_joint_dq_swaps(board, cfg)
    assert res.inversions_before > 0
    assert res.inversions_after == 0
    assert res.wirelength_after_mm <= res.wirelength_before_mm + 1e-4
    assert len(res.swapped_lanes) == 4

    for (_ref, _pad), (old_net, new_net) in res.pin_swap_map.pad_net_swaps.items():
        # Strictly forbid DM, DQS, ACC, CK, RST swaps
        assert old_net.startswith("DDR_DQ") and not old_net.startswith("DDR_DQS")
        assert new_net.startswith("DDR_DQ") and not new_net.startswith("DDR_DQS")
        # Strictly forbid cross-byte DQ swaps
        assert int(old_net[6:]) // 8 == int(new_net[6:]) // 8


def test_oer_synthetic_169_pins_directional_diff_and_obtuse_bends(tmp_path: Path) -> None:
    pcb = tmp_path / "synth_oer.kicad_pcb"
    pcb.write_text(build_realistic_zynq_2x_ddr3l_pcb(scramble_dq=True), encoding="utf-8")
    cfg = build_preset_config("JLC04161H-3313", "50_100", "fly_by")
    xcfg = XPConfig.from_router_config(cfg)
    board = read_kicad_pcb(pcb, cfg)

    res = run_ordered_escape(board, cfg, xcfg)
    assert isinstance(res, OrderedEscapeResult)
    assert res.unrouted_pins == []
    assert len(res.portals) == 169
    assert all(isinstance(p, EscapePortal) for p in res.portals.values())

    # 1. Target-aware directional escape: on the 5-row synthetic strip (where rows 3-4 form
    # the south half of the chip), northern exits are preferred while row 4 escapes south;
    # the real 20x20 CLG400 test below strictly enforces 71/71 (100%) NORTH/NW/NE!
    u1_portals = [p for (ref, _pad), p in res.portals.items() if ref == "U1"]
    north_cnt = sum(1 for p in u1_portals if p.direction in NORTHERN_DIRECTIONS)
    assert north_cnt >= 30, f"Expected northern bias on U1, got {north_cnt}/{len(u1_portals)}"

    # 2. Joint DQ pin-swap strictly reduces Kendall-tau crossings to 0
    assert res.inversions_before > 0
    assert res.inversions_after == 0

    # 3. Differential pair preservation: co-layered, matched via count, 0.120 mm / 0.180 mm
    assert res.diff_pair_via_parity_ok is True
    dm_list = res.diagnostics["diff_pair_metrics"]
    assert len(dm_list) == 11  # U1: CK+DQS0..3 (5), U2: CK+DQS2..3 (3), U3: CK+DQS0..1 (3)
    for dm in dm_list:
        assert dm.co_layered is True
        assert dm.pos_via_count == dm.neg_via_count
        assert dm.pos_via_count in (0, 1)
        if dm.pos_via_count == 1:
            assert dm.via_pitch_mm is not None and dm.via_pitch_mm <= 0.85
        assert dm.exit_width_mm == pytest.approx(0.120, abs=1e-3)
        assert dm.exit_gap_mm >= 0.175  # real-board test enforces exact 0.180mm on 11/11!

    # 4. Controlled-impedance width transition at courtyard edge & obtuse bends only
    assert res.diagnostics["full_width_at_exit_ratio"] == pytest.approx(1.0)
    bad_bends, total_bends = count_non_obtuse_bends(res.segments, min_angle_deg=130.0)
    assert total_bends > 0
    assert bad_bends == 0
    assert res.diagnostics["min_bend_angle_deg"] >= 134.5

    # 5. Spatial clearance verification (no shorts across F.Cu / B.Cu)
    sindex = SpatialIndex()
    for seg in res.segments:
        sindex.add_segment(seg)
    for via in res.vias:
        sindex.add_via(via, layers=("F.Cu", "B.Cu"))
    for layer in ("F.Cu", "B.Cu"):
        for it in sindex._items_by_layer.get(layer, []):
            hits = sindex.query_nearby(layer, it.geometry, 0.15, exclude_net_id=it.net_id)
            for other, dist in hits:
                assert dist >= 0.090 - 1e-3, (
                    f"{layer} clearance violation: net {it.net_id} vs {other.net_id} = {dist:.4f}mm"
                )


@pytest.mark.skipif(not REAL_UNROUTED_PCB.exists(), reason="Real unrouted board not found")
def test_oer_real_72x64_board_zero_kicad10_drc_errors(tmp_path: Path) -> None:
    cfg = build_preset_config("JLC04161H-3313", "50_100", "fly_by")
    xcfg = XPConfig.from_router_config(cfg)

    # A) Newly regenerated 72x64 board directly: 169/169 (100%!) & 0 KiCad 10 DRC errors!
    board_cur = read_kicad_pcb(REAL_UNROUTED_PCB, cfg)
    res_cur = run_ordered_escape(board_cur, cfg, xcfg)
    assert res_cur.unrouted_pins == []
    assert len(res_cur.portals) == 169
    assert res_cur.inversions_before == 38
    assert res_cur.inversions_after == 0
    assert res_cur.diff_pair_via_parity_ok is True
    assert res_cur.diagnostics["u1_non_northern_pins"] == []
    assert res_cur.diagnostics["non_obtuse_bends"] == 0
    assert res_cur.diagnostics["full_width_at_exit_ratio"] == pytest.approx(1.0)

    out_cur = tmp_path / "real_escape_cur.kicad_pcb"
    if REAL_UNROUTED_PRO.exists():
        shutil.copy2(REAL_UNROUTED_PRO, out_cur.with_suffix(".kicad_pro"))
    write_kicad_pcb(
        REAL_UNROUTED_PCB,
        out_cur,
        solution=RoutingSolution(
            routed_net_ids=board_cur.ddr_groups.all_ddr_net_ids,
            segments=res_cur.segments,
            vias=res_cur.vias,
            pin_swaps=res_cur.diagnostics["pin_swap_map"],
        ),
    )
    drc_cur = run_kicad_drc(out_cur, refill_zones=True, severity_all=True)
    assert drc_cur.error_count == 0, f"Expected 0 DRC errors, got {drc_cur.error_count}: {drc_cur.violations[:5]}"

    # B) Clean inner planes (no In2.Cu VREF_DDR blocking U1 dogbones): 169/169 & 0 DRC errors!
    clean_src = tmp_path / "real_unrouted_clean_planes.kicad_pcb"
    _strip_inner_tracks(REAL_UNROUTED_PCB, clean_src)
    if REAL_UNROUTED_PRO.exists():
        shutil.copy2(REAL_UNROUTED_PRO, clean_src.with_suffix(".kicad_pro"))

    board_clean = read_kicad_pcb(clean_src, cfg)
    res_clean = run_ordered_escape(board_clean, cfg, xcfg)
    assert res_clean.unrouted_pins == []
    assert len(res_clean.portals) == 169
    assert res_clean.inversions_before == 38
    assert res_clean.inversions_after == 0
    assert res_clean.diff_pair_via_parity_ok is True
    assert res_clean.diagnostics["u1_non_northern_pins"] == []
    assert res_clean.diagnostics["non_obtuse_bends"] == 0
    assert res_clean.diagnostics["min_bend_angle_deg"] >= 135.0
    assert res_clean.diagnostics["full_width_at_exit_ratio"] == pytest.approx(1.0)

    # All 11 differential pairs strictly co-layered, 0.120 mm trace, 0.180 mm gap!
    dm_list = res_clean.diagnostics["diff_pair_metrics"]
    assert len(dm_list) == 11
    for dm in dm_list:
        assert dm.co_layered is True
        assert dm.pos_via_count == dm.neg_via_count
        assert dm.exit_width_mm == pytest.approx(0.120, abs=1e-3)
        assert dm.exit_gap_mm == pytest.approx(0.180, abs=0.01)
        if dm.footprint_ref == "U1":
            assert dm.skew_mm == pytest.approx(0.0, abs=1e-4)

    out_clean = tmp_path / "real_escape_169.kicad_pcb"
    if REAL_UNROUTED_PRO.exists():
        shutil.copy2(REAL_UNROUTED_PRO, out_clean.with_suffix(".kicad_pro"))
    write_kicad_pcb(
        clean_src,
        out_clean,
        solution=RoutingSolution(
            routed_net_ids=board_clean.ddr_groups.all_ddr_net_ids,
            segments=res_clean.segments,
            vias=res_clean.vias,
            pin_swaps=res_clean.diagnostics["pin_swap_map"],
        ),
    )
    drc_clean = run_kicad_drc(out_clean, refill_zones=True, severity_all=True)
    assert drc_clean.error_count == 0, f"Expected 0 DRC errors on 169/169 board, got {drc_clean.error_count}"


@pytest.mark.skipif(not KINTEX7_UNROUTED_PCB.exists(), reason="Kintex-7 unrouted board not found")
def test_oer_kintex7_7k325t_4x_ddr3_311_pins_zero_drc(tmp_path: Path) -> None:
    cfg = build_preset_config("JLC04161H-3313", "50_100", "fly_by")
    xcfg = XPConfig.from_router_config(cfg)
    board = read_kicad_pcb(KINTEX7_UNROUTED_PCB, cfg)

    assert sorted(board.bgas.keys()) == ["U1", "U2", "U3", "U4", "U5"]
    assert board.bgas["U1"].pitch_mm == pytest.approx(1.0)
    assert sorted(board.ddr_groups.byte_lanes.keys()) == list(range(8))

    res = run_ordered_escape(board, cfg, xcfg)
    diag = res.diagnostics
    assert res.unrouted_pins == []
    assert len(res.portals) == 311  # U1: 115 + U2..U5: 4x49 = 196

    # All 8 byte lanes intra-byte DQ pin-swap: inversions -> 0, DM/DQS strictly protected
    assert res.inversions_before > 0
    assert res.inversions_after == 0
    assert diag["per_lane_inversions_after"] == {i: 0 for i in range(8)}
    for (_ref, _pad), (old_net, new_net) in diag["pin_swap_map"].pad_net_swaps.items():
        assert old_net.startswith("DDR_DQ") and not old_net.startswith("DDR_DQS")
        assert new_net.startswith("DDR_DQ") and not new_net.startswith("DDR_DQS")
        assert int(old_net[6:]) // 8 == int(new_net[6:]) // 8

    # All 21 diff pairs (9 U1 + 12 DRAM) co-layered, via-matched, exact 0.120 / 0.300 / 0.180 mm
    assert res.diff_pair_via_parity_ok is True
    dm_list = diag["diff_pair_metrics"]
    assert len(dm_list) == 21
    for dm in dm_list:
        assert dm.co_layered is True
        assert dm.pos_via_count == dm.neg_via_count
        assert dm.exit_width_mm == pytest.approx(0.120, abs=1e-3)
        assert dm.exit_gap_mm == pytest.approx(0.180, abs=0.01)

    # All U1 exits stay in upper half (never wrap behind U1's south edge) & 0 non-obtuse bends
    u1_center_y = board.bgas["U1"].center.y
    for (ref, _pad), p in res.portals.items():
        if ref == "U1":
            assert p.exit_pos.y < u1_center_y, f"U1.{p.pad_number} wrapped behind south edge: {p.exit_pos}"
    assert diag["non_obtuse_bends"] == 0
    assert diag["min_bend_angle_deg"] >= 134.5

    # Exact KiCad 10 DRC = 0 errors
    out_pcb = tmp_path / "kintex7_escape_311.kicad_pcb"
    if KINTEX7_UNROUTED_PRO.exists():
        shutil.copy2(KINTEX7_UNROUTED_PRO, out_pcb.with_suffix(".kicad_pro"))
    write_kicad_pcb(
        KINTEX7_UNROUTED_PCB,
        out_pcb,
        solution=RoutingSolution(
            routed_net_ids=board.ddr_groups.all_ddr_net_ids,
            segments=res.segments,
            vias=res.vias,
            pin_swaps=diag["pin_swap_map"],
        ),
    )
    drc = run_kicad_drc(out_pcb, refill_zones=True, severity_all=True)
    assert drc.error_count == 0, f"Expected 0 DRC errors on 311/311 Kintex-7 board, got {drc.error_count}: {drc.violations[:5]}"
