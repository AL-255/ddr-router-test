"""Tests for generalized N-DRAM post_optimize (prune, widen, HiGHS LP spread, planes, dual-DRC)."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from ddr_router.config.presets import build_preset_config
from ddr_router.io.kicad_reader import read_kicad_pcb
from ddr_router.model.geometry import Point2D, TraceSegment, Via
from ddr_router.xp import XPConfig
from ddr_router.xp.post_optimize import (
    DualDrcReport,
    _expected_sink_count,
    lp_channel_spread_and_pretune,
    maximize_safe_trace_widths,
    prune_and_merge_barrels,
    require_connected_dual_drc,
    save_filled_planes,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
ZYNQ_UNROUTED = REPO_ROOT / "examples" / "zynq7020_ddr3_unrouted.kicad_pcb"
KINTEX_UNROUTED = REPO_ROOT / "examples" / "kintex7_7k325t_4x_ddr3_unrouted.kicad_pcb"
CODEX_MULTIDROP = REPO_ROOT / "baseline_codex" / "results" / "multidrop_routed.kicad_pcb"
CODEX_MULTIDROP_PRO = REPO_ROOT / "baseline_codex" / "results" / "multidrop_routed.kicad_pro"


def test_prune_and_merge_barrels_collapses_nearby_vias_and_dead_stubs() -> None:
    board = read_kicad_pcb(ZYNQ_UNROUTED)
    rcfg = build_preset_config("JLC04161H-3313", "50_100")
    xcfg = XPConfig.from_router_config(rcfg)

    # Pick a real DQ net (U1 -> U2/U3)
    lane0 = board.ddr_groups.byte_lanes[0]
    dq_nid = lane0.dq_net_ids[0]
    pads = {p.footprint_ref: p for p in board.get_pads_by_net(dq_nid)}
    p_src = pads["U1"].pos
    p_dst = pads[lane0.dram_ref].pos

    # Convert to 0.1 mm integer grid with TWO near-coincident barrels (< 0.5 mm) + a dead stub
    sx, sy = int(round(p_src.x * 10)), int(round(p_src.y * 10))
    dx, dy = int(round(p_dst.x * 10)), int(round(p_dst.y * 10))
    b1x, b1y = sx, sy - 5
    b2x, b2y = sx + 2, sy - 5  # 0.2 mm away (< 0.5 mm => MUST merge!)
    paths = {
        dq_nid: [
            [(sx, sy, 0), (b1x, b1y, 0), (b1x, b1y, 1), (dx, b1y, 1), (dx, dy, 1), (dx, dy, 0)],
            [(sx, sy, 0), (b2x, b2y, 0), (b2x, b2y, 1), (b2x + 30, b2y, 1)],  # dead stub!
        ]
    }
    segs, vias = prune_and_merge_barrels(paths, board, xcfg=xcfg, merge_radius_mm=0.50)
    assert len(segs) >= 2
    # Near-coincident barrels collapsed to <= 2 vias (src merged + dst layer transition)
    assert len(vias) == 2
    # Dead stub to (b2x + 30) pruned cleanly!
    max_x = max(max(s.start.x, s.end.x) for s in segs)
    assert max_x <= max(p_src.x, p_dst.x) + 0.5


def test_maximize_safe_trace_widths_restores_full_nominal_widths() -> None:
    board = read_kicad_pcb(ZYNQ_UNROUTED)
    rcfg = build_preset_config("JLC04161H-3313", "50_100")
    xcfg = XPConfig.from_router_config(rcfg)

    se_nid = board.ddr_groups.byte_lanes[0].dq_net_ids[0]
    ck = board.ddr_groups.clock_pairs[0]
    # Place two well-separated open-board tracks artificially necked down to 0.090 mm
    segs = [
        TraceSegment(se_nid, "F.Cu", Point2D(5.0, 58.0), Point2D(15.0, 58.0), 0.090),
        TraceSegment(ck.pos_net_id, "F.Cu", Point2D(5.0, 60.0), Point2D(15.0, 60.0), 0.090),
    ]
    widened = maximize_safe_trace_widths(segs, [], board, xcfg)
    w_by_net = {s.net_id: s.width_mm for s in widened}
    assert w_by_net[se_nid] == pytest.approx(0.140, abs=1e-4)
    assert w_by_net[ck.pos_net_id] == pytest.approx(0.120, abs=1e-4)


def test_lp_channel_spread_opens_tight_parallel_tracks_preserving_direction() -> None:
    board = read_kicad_pcb(ZYNQ_UNROUTED)
    rcfg = build_preset_config("JLC04161H-3313", "50_100")
    xcfg = XPConfig.from_router_config(rcfg)

    lane0 = board.ddr_groups.byte_lanes[0]
    n0, n1 = lane0.dq_net_ids[0], lane0.dq_net_ids[1]
    # Two parallel horizontal open-board tracks initially only 0.28 mm C2C (0.14 mm E2E < 3W)
    segs = [
        TraceSegment(n0, "B.Cu", Point2D(5.0, 58.00), Point2D(15.0, 58.00), 0.100),
        TraceSegment(n1, "B.Cu", Point2D(5.0, 58.28), Point2D(15.0, 58.28), 0.100),
    ]
    spread = lp_channel_spread_and_pretune(
        board, segs, [], xcfg, reach_mm=0.50, pretune_timing=False, widen_after=True
    )
    assert len(spread) == 2
    s0, s1 = sorted(spread, key=lambda s: s.start.y)
    # Direction strictly preserved (horizontal!) and gap expanded toward 3W (0.42 mm C2C)
    assert abs(s0.start.y - s0.end.y) < 1e-4
    assert abs(s1.start.y - s1.end.y) < 1e-4
    c2c_after = s1.start.y - s0.start.y
    assert c2c_after > 0.35, f"Expected spread > 0.35 mm C2C, got {c2c_after:.4f} mm"
    assert s0.width_mm == pytest.approx(0.140, abs=1e-4)
    assert s1.width_mm == pytest.approx(0.140, abs=1e-4)


def test_expected_sink_counts_zynq_and_kintex7() -> None:
    b_zynq = read_kicad_pcb(ZYNQ_UNROUTED)
    n_zynq, _ = _expected_sink_count(b_zynq)
    assert n_zynq == 125

    if KINTEX_UNROUTED.exists():
        b_k7 = read_kicad_pcb(KINTEX_UNROUTED)
        n_k7, _ = _expected_sink_count(b_k7)
        assert n_k7 == 223


def test_codex_multidrop_readonly_dual_drc_widen_and_save_planes(tmp_path: Path) -> None:
    """Read-only smoke test against baseline_codex/results/multidrop_routed.kicad_pcb."""
    if not CODEX_MULTIDROP.exists():
        pytest.skip(f"Missing reference board: {CODEX_MULTIDROP}")

    # 1. Dual-DRC gate (read-only!) verifies 0 errors, 0 opens BOTH as-saved & refilled + 125/125 paths!
    rep = require_connected_dual_drc(
        CODEX_MULTIDROP, expected_sink_paths=125, mode="multidrop", output_dir=tmp_path
    )
    assert isinstance(rep, DualDrcReport)
    assert rep.passed is True
    assert rep.as_saved["errors"] == 0 and rep.as_saved["opens"] == 0
    assert rep.refilled["errors"] == 0 and rep.refilled["opens"] == 0
    assert rep.measured_sink_paths == 125

    # 2. Idempotent save_filled_planes on a temp COPY (never modifies baseline_codex!)
    copy_pcb = tmp_path / "multidrop_copy.kicad_pcb"
    shutil.copy2(CODEX_MULTIDROP, copy_pcb)
    if CODEX_MULTIDROP_PRO.exists():
        shutil.copy2(CODEX_MULTIDROP_PRO, copy_pcb.with_suffix(".kicad_pro"))
    save_filled_planes(copy_pcb, temp_dir=tmp_path)
    save_filled_planes(copy_pcb, temp_dir=tmp_path)  # idempotent 2nd call
    txt = copy_pcb.read_text(encoding="utf-8")
    assert "(filled_polygon" in txt
    assert txt.count("(filled_areas_thickness no)") == txt.count("(zone\n") or txt.count("(filled_areas_thickness no)") >= 1

    # 3. Smoke-test maximize_safe_trace_widths on all 71 DDR nets of the real routed board
    b = read_kicad_pcb(CODEX_MULTIDROP)
    ddr_ids = b.ddr_groups.all_ddr_net_ids
    ddr_segs = [s for s in b.segments if s.net_id in ddr_ids]
    ddr_vias = [v for v in b.vias if v.net_id in ddr_ids]
    rcfg = build_preset_config("JLC04161H-3313", "50_100")
    xcfg = XPConfig.from_router_config(rcfg)
    widened = maximize_safe_trace_widths(ddr_segs, ddr_vias, b, xcfg)
    assert len(widened) > 0
    assert all(xcfg.dram_neck_width_mm - 1e-4 <= s.width_mm <= xcfg.se_width_mm + 1e-4 for s in widened)
