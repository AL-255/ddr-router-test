"""Unit and real-PCB integration tests for 3W/5W Routing Channel Heat Map & Vacancy Compaction."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from shapely.geometry import box

from ddr_router.eval.channel_heatmap import (
    VERDICT_CONGESTED,
    VERDICT_HIGH_VACANCY,
    analyze_board_channel_heatmap,
)
from ddr_router.model.board import BoardModel, Footprint, NetInfo, Pad
from ddr_router.model.geometry import Point2D, TraceSegment
from ddr_router.verify.renderer import render_pcb_channel_heatmap

REPO_ROOT = Path(__file__).resolve().parents[1]
ZYNQ_FLYBY_PCB = REPO_ROOT / "examples" / "zynq7020_ddr3_routed_flyby.kicad_pcb"
KINTEX_FLYBY_PCB = REPO_ROOT / "examples" / "kintex7_7k325t_4x_ddr3_routed_flyby.kicad_pcb"


def _make_synthetic_ic(ref: str, cx: float, cy: float, w: float = 8.0, h: float = 12.0) -> Footprint:
    pads = [
        Pad(
            footprint_ref=ref,
            number=f"P{i + 1}",
            pad_type="smd",
            shape="circle",
            pos=Point2D(cx - 0.3 * w + (i % 4) * 0.8, cy - 0.3 * h + (i // 4) * 0.8),
            local_pos=Point2D(-0.3 * w + (i % 4) * 0.8, -0.3 * h + (i // 4) * 0.8),
            size_mm=(0.40, 0.40),
            rotation_deg=0.0,
            layers=("F.Cu",),
            net_id=i + 1,
            net_name=f"DDR_A{i}",
        )
        for i in range(16)
    ]
    return Footprint(
        reference=ref,
        value="DDR3L",
        library_id="Package_BGA:DDR3_FBGA-96",
        pos=Point2D(cx, cy),
        rotation_deg=0.0,
        layer="F.Cu",
        pads=pads,
        courtyard=box(cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h),
    )


def test_synthetic_full_3w_bus_prevents_33pct_copper_fill_bug() -> None:
    """A full 3W-spaced parallel bus must register >= 85% utilization (< 15% vacancy), not 33%."""
    board = BoardModel(outline=box(0.0, 0.0, 20.0, 16.0))
    w_se = 0.140
    pitch_3w = 0.420

    ys = np.arange(0.70, 15.35, pitch_3w)
    nid = 1
    for lyr in ("F.Cu", "B.Cu"):
        for y in ys:
            board.nets[nid] = NetInfo(net_id=nid, name=f"DDR_DQ{nid % 32}")
            board.segments.append(
                TraceSegment(
                    net_id=nid,
                    layer=lyr,
                    start=Point2D(0.60, float(y)),
                    end=Point2D(19.40, float(y)),
                    width_mm=w_se,
                )
            )
            nid += 1

    hm = analyze_board_channel_heatmap(board, stackup="JLC04161H-3313", grid_mm=0.20)
    assert hm.pitch_3w_mm == pytest.approx(0.420)
    assert hm.mean_routable_utilization_pct >= 85.0
    assert hm.mean_routable_vacancy_pct < 15.0
    assert hm.middle_channel_vacancy_pct < 15.0
    assert hm.verdict == VERDICT_CONGESTED
    # Full 3W-pitched parallel bus must produce 0 interior GapRungs (fit_3w_wires == 0)
    assert len(hm.rungs_fcu) == 0
    assert len(hm.rungs_bcu) == 0
    assert len(hm.display_rungs_fcu) == 0
    assert len(hm.display_rungs_bcu) == 0

    # Sub-3W necked pinch (0.24 mm C2C = 1.71W < 3W) must exceed 100% (> 1.05) hot congestion
    pinched = BoardModel(outline=box(0.0, 0.0, 16.0, 12.0))
    for k, y in enumerate(np.arange(2.0, 10.0, 0.24), start=1):
        pinched.nets[k] = NetInfo(net_id=k, name=f"DDR_DQ{k % 32}")
        pinched.segments.append(
            TraceSegment(
                net_id=k,
                layer="F.Cu",
                start=Point2D(1.0, float(y)),
                end=Point2D(15.0, float(y)),
                width_mm=w_se,
            )
        )
    hm_pinch = analyze_board_channel_heatmap(pinched, stackup="JLC04161H-3313", grid_mm=0.20)
    core_u = hm_pinch.util_fcu[20:40, 25:55]
    assert float(np.nanmean(core_u)) > 1.05


def test_synthetic_bus_k_missing_lanes_perpendicular_gap_rungs() -> None:
    """Omitting k parallel 3W wire lanes yields 90-deg perpendicular GapRungs with fit_3w_wires == k."""
    w_se = 0.140
    pitch_3w = 0.420
    for k_missing in (1, 3, 5):
        board = BoardModel(outline=box(0.0, 0.0, 20.0, 20.0))
        ys = [2.0 + i * pitch_3w for i in range(6)] + [
            2.0 + (6 + k_missing) * pitch_3w + i * pitch_3w for i in range(6)
        ]
        for nid, y_val in enumerate(ys, start=1):
            board.nets[nid] = NetInfo(net_id=nid, name=f"DDR_DQ{nid % 32}")
            board.segments.append(
                TraceSegment(
                    net_id=nid,
                    layer="F.Cu",
                    start=Point2D(1.5, float(y_val)),
                    end=Point2D(18.5, float(y_val)),
                    width_mm=w_se,
                )
            )
        hm = analyze_board_channel_heatmap(board, stackup="JLC04161H-3313", grid_mm=0.20)
        assert len(hm.display_rungs_fcu) >= 6
        assert len(hm.display_rungs_bcu) == 0
        for rung in hm.display_rungs_fcu:
            assert rung.fit_3w_wires == k_missing
            assert abs(rung.angle_deg) == pytest.approx(90.0, abs=3.0)
            assert rung.wall_kinds == ("TRACE", "TRACE")


def test_synthetic_vacant_inter_dram_corridor_edt_and_push_closer() -> None:
    """Straight horizontal telescoping links consume 0 mm X-slack; open corridor yields >= 75% vacancy."""
    board = BoardModel(outline=box(0.0, 0.0, 48.0, 26.0))
    for i in range(1, 20):
        board.nets[i] = NetInfo(net_id=i, name=f"DDR_A{i - 1}")

    board.footprints["U2"] = _make_synthetic_ic("U2", cx=10.0, cy=13.0, w=8.0, h=14.0)
    board.footprints["U3"] = _make_synthetic_ic("U3", cx=38.0, cy=13.0, w=8.0, h=14.0)

    # Only 2 straight horizontal fly-by traces crossing U2 (x=14) -> U3 (x=34) (20.0 mm gap!)
    for idx, y_tr in enumerate((8.0, 18.0), start=1):
        board.segments.append(
            TraceSegment(
                net_id=idx,
                layer="F.Cu",
                start=Point2D(14.2, y_tr),
                end=Point2D(33.8, y_tr),
                width_mm=0.140,
            )
        )

    hm = analyze_board_channel_heatmap(board, stackup="JLC04161H-3313", grid_mm=0.20, elastic_buffer_mm=1.60)
    assert hm.middle_channel_vacancy_pct >= 75.0
    assert hm.verdict == VERDICT_HIGH_VACANCY
    assert len(hm.inter_dram_corridors) == 1
    corr = hm.inter_dram_corridors[0]
    assert corr.corridor_id == "U2<->U3"
    assert corr.squeeze_axis == "X"
    assert corr.ic_only_gap_mm == pytest.approx(20.0, abs=0.05)
    assert corr.max_physical_squeeze_mm == pytest.approx(19.5, abs=0.05)
    # Straight horizontal links consume 0.0 mm X-slack => p15_dual_cutline_slack == 20.0 mm => 20.0 - 1.6 = 18.4 mm
    assert hm.recommended_dram_push_closer_mm >= 15.0
    assert len(hm.vacant_regions) >= 1
    assert max(r.max_free_3w_tracks for r in hm.vacant_regions) >= 20

    # Verify 7628 stackup scales 3W pitch to 1.020 mm
    hm_7628 = analyze_board_channel_heatmap(board, stackup="JLC04161H-7628", grid_mm=0.20)
    assert hm_7628.pitch_3w_mm == pytest.approx(1.020)
    assert max(r.max_free_3w_tracks for r in hm_7628.vacant_regions) < max(
        r.max_free_3w_tracks for r in hm.vacant_regions
    )


def test_real_zynq7020_flyby_heatmap_and_kintex7_multi_corridor() -> None:
    if not ZYNQ_FLYBY_PCB.is_file():
        pytest.skip(f"Missing fixture: {ZYNQ_FLYBY_PCB}")

    hm = analyze_board_channel_heatmap(ZYNQ_FLYBY_PCB, stackup="JLC04161H-3313", grid_mm=0.20)
    assert hm.board_width_mm == pytest.approx(72.0)
    assert hm.board_height_mm == pytest.approx(64.0)
    assert hm.pitch_3w_mm == pytest.approx(0.420)
    assert hm.verdict == VERDICT_HIGH_VACANCY
    assert hm.middle_channel_vacancy_pct >= 35.0
    assert hm.recommended_dram_push_closer_mm >= 5.0

    assert len(hm.inter_dram_corridors) == 1
    u23 = hm.inter_dram_corridors[0]
    assert u23.corridor_id == "U2<->U3"
    assert u23.c2c_pitch_mm == pytest.approx(26.0, abs=0.05)
    assert u23.ic_only_gap_mm == pytest.approx(16.5, abs=0.05)
    assert u23.courtyard_gap_mm == pytest.approx(10.34, abs=0.05)
    assert u23.cluster_gap_mm == pytest.approx(9.80, abs=0.05)
    assert hm.ctrl_to_dram_corridor is not None
    assert hm.ctrl_to_dram_corridor.squeeze_axis == "Y"
    assert len(hm.vacant_regions) >= 2

    # Perpendicular 3W GapRungs & CorridorGaugeRungs checks (#395)
    assert hm.max_middle_gap_3w_fcu >= 4
    assert hm.max_middle_gap_3w_bcu >= 6
    assert hm.p15_corridor_free_3w_wires >= 10
    assert len(hm.display_rungs_fcu) >= 20
    assert len(hm.display_rungs_bcu) >= 20
    u23_gauges = [g for g in hm.corridor_gauge_rungs if g.corridor_id == "U2<->U3"]
    ctrl_gauges = [g for g in hm.corridor_gauge_rungs if g.corridor_id == "U1<->DRAM_ROW"]
    assert len(u23_gauges) == 6
    assert len(ctrl_gauges) == 7
    assert all(g.orientation == "H" and g.free_total_3w >= 10 for g in u23_gauges)
    assert all(g.orientation == "V" and g.cap_total_3w >= 20 for g in ctrl_gauges)

    if KINTEX_FLYBY_PCB.is_file():
        hm_k7 = analyze_board_channel_heatmap(KINTEX_FLYBY_PCB, stackup="JLC04161H-3313")
        assert [c.corridor_id for c in hm_k7.inter_dram_corridors] == [
            "U2<->U3",
            "U3<->U4",
            "U4<->U5",
        ]


def test_render_pcb_channel_heatmap_png(tmp_path: Path) -> None:
    if not ZYNQ_FLYBY_PCB.is_file():
        pytest.skip(f"Missing fixture: {ZYNQ_FLYBY_PCB}")

    out_png = tmp_path / "zynq_flyby_channel_heatmap.png"
    res_path = render_pcb_channel_heatmap(
        ZYNQ_FLYBY_PCB,
        out_png,
        stackup="JLC04161H-3313",
        dpi=220,
    )
    assert res_path == out_png
    assert out_png.is_file()
    assert out_png.stat().st_size > 50_000
    with Image.open(out_png) as img:
        w, h = img.size
        assert w > 1200
        assert h > 800
