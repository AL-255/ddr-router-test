"""Unit and real-PCB integration tests for 3W/5W Routing Channel Heat Map & Vacancy Compaction."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np
import pytest
from PIL import Image
from shapely import affinity
from shapely.geometry import Polygon, box

from ddr_router.eval.channel_heatmap import (
    ICClusterDiscovery,
    VERDICT_CONGESTED,
    VERDICT_HIGH_VACANCY,
    analyze_board_channel_heatmap,
    discover_ic_roles_and_clusters,
)
from ddr_router.eval.placement_density import classify_controller_and_drams
from ddr_router.io.kicad_reader import detect_bgas, read_kicad_pcb
from ddr_router.model.board import BoardModel, Footprint, NetInfo, Pad
from ddr_router.model.geometry import Point2D, TraceArc, TraceSegment, Via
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


def _transform_and_rename_board_model(
    src: BoardModel,
    *,
    rot_deg: int,
    shift_x: float = 0.0,
    shift_y: float = 0.0,
    ref_map: Dict[str, str] | None = None,
    net_prefix_swap: tuple[str, str] | None = None,
) -> BoardModel:
    """Rigidly rotate a BoardModel by 90/180/270 degrees + shift and rename refs/nets."""
    assert rot_deg in (0, 90, 180, 270)
    rmap = ref_map or {}

    def _xy(x: float, y: float) -> tuple[float, float]:
        if rot_deg == 0:
            rx, ry = x, y
        elif rot_deg == 90:
            rx, ry = -y, x
        elif rot_deg == 180:
            rx, ry = -x, -y
        else:
            rx, ry = y, -x
        return round(rx + shift_x, 6), round(ry + shift_y, 6)

    def _poly(p: Polygon | None) -> Polygon | None:
        if p is None or p.is_empty:
            return p
        rp = affinity.rotate(p, rot_deg, origin=(0.0, 0.0)) if rot_deg else p
        return affinity.translate(rp, xoff=shift_x, yoff=shift_y)

    def _nname(name: str) -> str:
        if net_prefix_swap and name.startswith(net_prefix_swap[0]):
            return net_prefix_swap[1] + name[len(net_prefix_swap[0]) :]
        return name

    nets = {nid: NetInfo(net_id=nid, name=_nname(info.name)) for nid, info in src.nets.items()}
    net_name_to_id = {info.name: nid for nid, info in nets.items()}

    fps: Dict[str, Footprint] = {}
    for old_ref, fp in src.footprints.items():
        new_ref = rmap.get(old_ref, old_ref)
        fx, fy = _xy(fp.pos.x, fp.pos.y)
        new_pads = []
        for pad in fp.pads:
            px, py = _xy(pad.pos.x, pad.pos.y)
            # KiCad pad angle is CCW in Y-down screen coordinates; world transform (x,y)->(-y,x) is +90 CW in Y-down (= -90 CCW)
            new_pad_rot = (float(pad.rotation_deg or 0.0) - rot_deg) % 360.0
            new_pads.append(
                Pad(
                    footprint_ref=new_ref,
                    number=pad.number,
                    pad_type=pad.pad_type,
                    shape=pad.shape,
                    pos=Point2D(px, py),
                    local_pos=pad.local_pos,
                    size_mm=pad.size_mm,
                    rotation_deg=new_pad_rot,
                    layers=pad.layers,
                    net_id=pad.net_id,
                    net_name=_nname(pad.net_name),
                    drill_mm=pad.drill_mm,
                )
            )
        fps[new_ref] = Footprint(
            reference=new_ref,
            value=fp.value,
            library_id=fp.library_id,
            layer=fp.layer,
            pos=Point2D(fx, fy),
            rotation_deg=(fp.rotation_deg - rot_deg) % 360.0,
            pads=new_pads,
            uuid=fp.uuid,
            courtyard=_poly(fp.courtyard),
        )

    segs = [
        TraceSegment(
            net_id=s.net_id,
            layer=s.layer,
            start=Point2D(*_xy(s.start.x, s.start.y)),
            end=Point2D(*_xy(s.end.x, s.end.y)),
            width_mm=s.width_mm,
            is_meander=s.is_meander,
        )
        for s in src.segments
    ]
    arcs = [
        TraceArc(
            net_id=a.net_id,
            layer=a.layer,
            start=Point2D(*_xy(a.start.x, a.start.y)),
            mid=Point2D(*_xy(a.mid.x, a.mid.y)),
            end=Point2D(*_xy(a.end.x, a.end.y)),
            width_mm=a.width_mm,
        )
        for a in src.arcs
    ]
    vias = [
        Via(
            net_id=v.net_id,
            pos=Point2D(*_xy(v.pos.x, v.pos.y)),
            drill_mm=v.drill_mm,
            pad_mm=v.pad_mm,
            layers=v.layers,
        )
        for v in src.vias
    ]

    return BoardModel(
        kicad_version=src.kicad_version,
        thickness_mm=src.thickness_mm,
        layers=dict(src.layers),
        nets=nets,
        net_name_to_id=net_name_to_id,
        outline=_poly(src.outline),
        footprints=fps,
        bgas=detect_bgas(fps),
        segments=segs,
        arcs=arcs,
        vias=vias,
    )


def test_universal_ic_discovery_electrical_affinity_and_via_scaling() -> None:
    """discover_ic_roles_and_clusters works with non-U designators, electrical affinity, and 2.5*pitch_3w vias."""
    board = BoardModel(outline=box(0.0, 0.0, 60.0, 60.0))
    # Nets: 1..16 shared HS bus, 17..24 byte0 (SOC_CTRL<->MEM_A), 25..32 byte1 (SOC_CTRL<->MEM_B),
    # 100 GND, 101 VDD_DDR, 102 VTT, 103 CTRL_VRN_LOCAL
    for nid in range(1, 17):
        board.nets[nid] = NetInfo(nid, f"/MEM/A{nid - 1}")
    for nid in range(17, 25):
        board.nets[nid] = NetInfo(nid, f"/MEM/DQ{nid - 17}")
    for nid in range(25, 33):
        board.nets[nid] = NetInfo(nid, f"/MEM/DQ{nid - 17}")
    board.nets[100] = NetInfo(100, "GND")
    board.nets[101] = NetInfo(101, "VDD_DDR")
    board.nets[102] = NetInfo(102, "VTT")
    board.nets[103] = NetInfo(103, "SOC_VRN_CAL")

    # Vertical DRAM column on East (x=42), Controller on West (x=14) — zero 'U*' designators!
    ctrl_pads = [
        Pad(
            footprint_ref="SOC_CTRL",
            number=f"B{i + 1}",
            pad_type="smd",
            shape="circle",
            pos=Point2D(10.0 + (i % 6) * 1.0, 24.0 + (i // 6) * 1.0),
            local_pos=Point2D(-2.5 + (i % 6) * 1.0, -3.0 + (i // 6) * 1.0),
            size_mm=(0.45, 0.45),
            rotation_deg=0.0,
            layers=("F.Cu",),
            net_id=(i + 1) if i < 32 else (103 if i == 32 else 100),
            net_name=board.nets[(i + 1) if i < 32 else (103 if i == 32 else 100)].name,
        )
        for i in range(36)
    ]
    board.footprints["SOC_CTRL"] = Footprint(
        reference="SOC_CTRL",
        value="XC7Z020",
        library_id="Custom:FBGA-400",
        layer="F.Cu",
        pos=Point2D(14.0, 30.0),
        rotation_deg=0.0,
        pads=ctrl_pads,
        courtyard=box(8.0, 21.0, 20.0, 39.0),
    )

    def _make_dram_vertical(ref: str, cy: float, dq_start: int) -> Footprint:
        net_seq = list(range(1, 17)) + list(range(dq_start, dq_start + 8))
        pads = [
            Pad(
                footprint_ref=ref,
                number=f"M{i + 1}",
                pad_type="smd",
                shape="circle",
                pos=Point2D(39.0 + (i % 6) * 0.8, cy - 2.0 + (i // 6) * 0.8),
                local_pos=Point2D(-2.0 + (i % 6) * 0.8, -2.0 + (i // 6) * 0.8),
                size_mm=(0.40, 0.40),
                rotation_deg=0.0,
                layers=("F.Cu",),
                net_id=net_seq[i],
                net_name=board.nets[net_seq[i]].name,
            )
            for i in range(24)
        ]
        return Footprint(
            reference=ref,
            value="MT41K256M16",
            library_id="Custom:MEM_CHIP_96",
            layer="F.Cu",
            pos=Point2D(42.0, cy),
            rotation_deg=90.0,
            pads=pads,
            courtyard=box(36.0, cy - 4.5, 48.0, cy + 4.5),
        )

    # Place MEM_A at North (y=14) and MEM_B at South (y=46), with VTT termination passives near MEM_B
    board.footprints["MEM_B"] = _make_dram_vertical("MEM_B", cy=46.0, dq_start=25)
    board.footprints["MEM_A"] = _make_dram_vertical("MEM_A", cy=14.0, dq_start=17)

    # Termination passive RN_TERM1 next to MEM_B -> MEM_B is fly-by end, so chain must be (MEM_A, MEM_B)
    board.footprints["RN_TERM1"] = Footprint(
        reference="RN_TERM1",
        value="40R",
        library_id="Passives:R0402",
        layer="F.Cu",
        pos=Point2D(42.0, 53.0),
        rotation_deg=0.0,
        pads=[
            Pad("RN_TERM1", "1", "smd", "rect", Point2D(41.7, 53.0), Point2D(-0.3, 0.0), (0.4, 0.4), 0.0, ("F.Cu",), 1, "/MEM/A0"),
            Pad("RN_TERM1", "2", "smd", "rect", Point2D(42.3, 53.0), Point2D(0.3, 0.0), (0.4, 0.4), 0.0, ("F.Cu",), 102, "VTT"),
        ],
        courtyard=box(41.3, 52.6, 42.7, 53.4),
    )

    # Electrical-affinity passive: physically slightly closer to MEM_A (dist ~ 7.5 mm vs 8.5 mm to SOC_CTRL),
    # but electrically wired exclusively to SOC_CTRL's local calibration net 103!
    board.footprints["RES_DCI"] = Footprint(
        reference="RES_DCI",
        value="240R",
        library_id="Passives:R0402",
        layer="F.Cu",
        pos=Point2D(28.5, 18.0),
        rotation_deg=0.0,
        pads=[
            Pad("RES_DCI", "1", "smd", "rect", Point2D(28.2, 18.0), Point2D(-0.3, 0.0), (0.4, 0.4), 0.0, ("F.Cu",), 103, "SOC_VRN_CAL"),
            Pad("RES_DCI", "2", "smd", "rect", Point2D(28.8, 18.0), Point2D(0.3, 0.0), (0.4, 0.4), 0.0, ("F.Cu",), 100, "GND"),
        ],
        courtyard=box(27.9, 17.6, 29.1, 18.4),
    )

    # Support via 1.80 mm from RN_TERM1 GND/VTT pad: outside 2.5*0.420=1.05 mm (3313), inside 2.5*1.020=2.55 mm (7628)
    board.vias.append(Via(net_id=102, pos=Point2D(44.1, 53.0), drill_mm=0.20, pad_mm=0.45, layers=("F.Cu", "B.Cu")))

    disc_3313 = discover_ic_roles_and_clusters(board, pitch_3w_mm=0.420)
    assert isinstance(disc_3313, ICClusterDiscovery)
    assert disc_3313.ctrl_ref == "SOC_CTRL"
    assert disc_3313.dram_refs == ("MEM_A", "MEM_B")
    assert disc_3313.hs_net_count_by_ic["SOC_CTRL"] == 32
    assert disc_3313.hs_net_count_by_ic["MEM_A"] == 24
    assert disc_3313.hs_net_count_by_ic["MEM_B"] == 24
    assert "RES_DCI" in disc_3313.cluster_fp_refs["SOC_CTRL"]
    assert "RN_TERM1" in disc_3313.cluster_fp_refs["MEM_B"]
    assert len(disc_3313.cluster_sup_vias["MEM_B"]) == 0

    disc_7628 = discover_ic_roles_and_clusters(board, pitch_3w_mm=1.020)
    assert len(disc_7628.cluster_sup_vias["MEM_B"]) == 1

    # placement_density.classify_controller_and_drams reuses connectivity-driven discovery
    ctrl_fp, dram_fps = classify_controller_and_drams(board.footprints, board=board)
    assert ctrl_fp is not None and ctrl_fp.reference == "SOC_CTRL"
    assert [d.reference for d in dram_fps] == ["MEM_A", "MEM_B"]


def test_90deg_rotated_renamed_caliper_and_corridor_invariance() -> None:
    """90-deg rotation + shift + renamed refs flips squeeze_axis & gauge orientation while preserving widths/capacities."""
    if not ZYNQ_FLYBY_PCB.is_file():
        pytest.skip(f"Missing fixture: {ZYNQ_FLYBY_PCB}")

    base_board = read_kicad_pcb(ZYNQ_FLYBY_PCB)
    ref_map = {"U1": "SOC_CTRL", "U2": "MEM_A", "U3": "MEM_B"}
    for i in range(1, 27):
        ref_map[f"R_VTT{i}"] = f"RN_TERM{i}"

    rot90_board = _transform_and_rename_board_model(
        base_board,
        rot_deg=90,
        shift_x=81.3,
        shift_y=23.7,
        ref_map=ref_map,
        net_prefix_swap=("DDR_", "/MEM/"),
    )
    rot180_board = _transform_and_rename_board_model(
        base_board,
        rot_deg=180,
        shift_x=90.0,
        shift_y=80.0,
        ref_map=ref_map,
        net_prefix_swap=("DDR_", "/MEM/"),
    )

    hm0 = analyze_board_channel_heatmap(base_board, stackup="JLC04161H-3313")
    hm90 = analyze_board_channel_heatmap(rot90_board, stackup="JLC04161H-3313")
    hm180 = analyze_board_channel_heatmap(rot180_board, stackup="JLC04161H-3313")

    # Board dimensions swap on 90 deg, stay invariant on 180 deg
    assert hm90.board_width_mm == pytest.approx(hm0.board_height_mm, abs=1e-3)
    assert hm90.board_height_mm == pytest.approx(hm0.board_width_mm, abs=1e-3)

    # Inter-DRAM corridor: U2<->U3 (squeeze_axis='X') -> MEM_A<->MEM_B (squeeze_axis='Y' on 90 deg, 'X' on 180 deg)
    assert len(hm90.inter_dram_corridors) == 1
    c0 = hm0.inter_dram_corridors[0]
    c90 = hm90.inter_dram_corridors[0]
    c180 = hm180.inter_dram_corridors[0]

    assert c90.corridor_id == "MEM_A<->MEM_B"
    assert c0.squeeze_axis == "X"
    assert c90.squeeze_axis == "Y"
    assert c180.squeeze_axis == "X"

    for c_rot in (c90, c180):
        assert c_rot.c2c_pitch_mm == pytest.approx(c0.c2c_pitch_mm, abs=0.05)
        assert c_rot.ic_only_gap_mm == pytest.approx(c0.ic_only_gap_mm, abs=0.05)
        assert c_rot.courtyard_gap_mm == pytest.approx(c0.courtyard_gap_mm, abs=0.05)
        assert c_rot.cluster_gap_mm == pytest.approx(c0.cluster_gap_mm, abs=0.05)
        assert c_rot.p15_dual_cutline_slack_mm == pytest.approx(c0.p15_dual_cutline_slack_mm, abs=0.20)
        assert c_rot.recommended_push_closer_mm == pytest.approx(c0.recommended_push_closer_mm, abs=0.25)
        assert c_rot.verdict == c0.verdict

    # Ctrl-to-DRAM corridor: U1<->DRAM_ROW (squeeze_axis='Y') -> SOC_CTRL<->DRAM_ROW (squeeze_axis='X' on 90 deg)
    assert hm0.ctrl_to_dram_corridor is not None
    assert hm90.ctrl_to_dram_corridor is not None
    assert hm180.ctrl_to_dram_corridor is not None
    cc0 = hm0.ctrl_to_dram_corridor
    cc90 = hm90.ctrl_to_dram_corridor
    cc180 = hm180.ctrl_to_dram_corridor

    assert cc90.corridor_id == "SOC_CTRL<->DRAM_ROW"
    assert cc0.squeeze_axis == "Y"
    assert cc90.squeeze_axis == "X"
    assert cc180.squeeze_axis == "Y"
    for cc_rot in (cc90, cc180):
        assert cc_rot.c2c_pitch_mm == pytest.approx(cc0.c2c_pitch_mm, abs=0.05)
        assert cc_rot.ic_only_gap_mm == pytest.approx(cc0.ic_only_gap_mm, abs=0.05)
        assert cc_rot.cluster_gap_mm == pytest.approx(cc0.cluster_gap_mm, abs=0.05)
        assert cc_rot.recommended_push_closer_mm == pytest.approx(cc0.recommended_push_closer_mm, abs=0.25)

    # CorridorGaugeRungs: orientations flip ("H" <-> "V") on 90 deg and capacities/free wires stay invariant
    g0_dram = [g for g in hm0.corridor_gauge_rungs if g.corridor_id == "U2<->U3"]
    g90_dram = [g for g in hm90.corridor_gauge_rungs if g.corridor_id == "MEM_A<->MEM_B"]
    g0_ctrl = [g for g in hm0.corridor_gauge_rungs if g.corridor_id == "U1<->DRAM_ROW"]
    g90_ctrl = [g for g in hm90.corridor_gauge_rungs if g.corridor_id == "SOC_CTRL<->DRAM_ROW"]

    assert len(g90_dram) == len(g0_dram) == 6
    assert len(g90_ctrl) == len(g0_ctrl) == 7
    assert all(g.orientation == "V" for g in g90_dram)
    assert all(g.orientation == "H" for g in g90_ctrl)
    assert sorted(g.cap_total_3w for g in g90_dram) == sorted(g.cap_total_3w for g in g0_dram)
    assert sorted(g.free_total_3w for g in g90_dram) == sorted(g.free_total_3w for g in g0_dram)
    assert sorted(g.cap_total_3w for g in g90_ctrl) == sorted(g.cap_total_3w for g in g0_ctrl)
    assert hm90.p15_corridor_free_3w_wires == hm0.p15_corridor_free_3w_wires
    assert abs(hm90.max_middle_gap_3w_fcu - hm0.max_middle_gap_3w_fcu) <= 1
    assert abs(hm90.max_middle_gap_3w_bcu - hm0.max_middle_gap_3w_bcu) <= 1


def test_2x2_dram_grid_mixed_squeeze_axes_and_stackup_autoscaling() -> None:
    """2x2 DRAM grid produces mixed X/Y inter-DRAM corridors; omitted grid/buffer/sigma auto-scale from pitch_3w."""
    board = BoardModel(outline=box(0.0, 0.0, 70.0, 80.0))
    for i in range(1, 25):
        board.nets[i] = NetInfo(i, f"/DDR/A{i - 1}")

    # Controller at South (35, 68) with 36 pads; 2x2 DRAM grid at (18, 38), (52, 38), (52, 14), (18, 14)
    ctrl_pads = [
        Pad(
            "HOST_SOC",
            f"P{i + 1}",
            "smd",
            "circle",
            Point2D(31.0 + (i % 6) * 1.2, 64.0 + (i // 6) * 1.2),
            Point2D(-3.0 + (i % 6) * 1.2, -3.0 + (i // 6) * 1.2),
            (0.45, 0.45),
            0.0,
            ("F.Cu",),
            (i % 24) + 1,
            f"/DDR/A{i % 24}",
        )
        for i in range(36)
    ]
    board.footprints["HOST_SOC"] = Footprint(
        reference="HOST_SOC",
        value="SOC",
        library_id="Custom:BGA",
        layer="F.Cu",
        pos=Point2D(35.0, 68.0),
        rotation_deg=0.0,
        pads=ctrl_pads,
        courtyard=box(27.0, 60.0, 43.0, 76.0),
    )
    for ref, (cx, cy) in (
        ("CHIP_SW", (18.0, 38.0)),
        ("CHIP_SE", (52.0, 38.0)),
        ("CHIP_NE", (52.0, 14.0)),
        ("CHIP_NW", (18.0, 14.0)),
    ):
        board.footprints[ref] = _make_synthetic_ic(ref, cx=cx, cy=cy, w=10.0, h=10.0)

    # Omitted grid_mm / elastic_buffer_mm / sigma_mm (= None) auto-scale across stackups:
    hm_3313 = analyze_board_channel_heatmap(board, stackup="JLC04161H-3313")
    assert hm_3313.pitch_3w_mm == pytest.approx(0.420)
    assert hm_3313.grid_mm == pytest.approx(0.200, abs=1e-3)
    assert hm_3313.elastic_buffer_mm == pytest.approx(3.81 * 0.420, abs=1e-3)

    axes = {c.squeeze_axis for c in hm_3313.inter_dram_corridors}
    assert len(hm_3313.inter_dram_corridors) == 3
    assert axes == {"X", "Y"}

    hm_7628 = analyze_board_channel_heatmap(board, stackup="JLC04161H-7628")
    assert hm_7628.pitch_3w_mm == pytest.approx(1.020)
    # 0.476 * 1.020 = 0.4855 -> clamped to 0.35 mm
    assert hm_7628.grid_mm == pytest.approx(0.350, abs=1e-3)
    assert hm_7628.elastic_buffer_mm == pytest.approx(3.81 * 1.020, abs=1e-3)

    # Narrow custom stackup (w_se = 0.090 -> pitch_3w = 0.270): 0.476 * 0.270 = 0.1285 -> clamped to 0.15 mm
    hm_thin = analyze_board_channel_heatmap(board, stackup="HDI-THIN", w_se_mm=0.090)
    assert hm_thin.pitch_3w_mm == pytest.approx(0.270)
    assert hm_thin.grid_mm == pytest.approx(0.150, abs=1e-3)
    assert hm_thin.elastic_buffer_mm == pytest.approx(3.81 * 0.270, abs=1e-3)
