"""Comprehensive unit & integration tests for Phase 5 (Length & Skew Tuning Engine)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import pytest
from shapely.geometry import Polygon

from ddr_router.config import RouterConfig, build_preset_config
from ddr_router.io import read_kicad_pcb, write_kicad_pcb
from ddr_router.length_tune import (
    DelayModel,
    ObstacleIndex,
    SkewSolver,
    compensate_diff_pair_skew,
    load_package_delays_csv,
    solution_from_board,
    synthesize_diff_pair_meander,
    synthesize_se_meander,
    tune_routing_solution,
)
from ddr_router.model import Point2D, RoutingSolution, TraceSegment, Via
from ddr_router.verify import audit_kicad_pcb, run_kicad_drc

from conftest import make_synthetic_ddr_pcb


def _seg_str(
    net_id: int,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    w: float = 0.14,
    lyr: str = "F.Cu",
) -> str:
    return (
        f'(segment (start {x0:.6f} {y0:.6f}) (end {x1:.6f} {y1:.6f}) '
        f'(width {w:.4f}) (layer "{lyr}") (net {net_id}))'
    )


def _via_str(net_id: int, x: float, y: float, pad: float = 0.40, drill: float = 0.20) -> str:
    return (
        f'(via (at {x:.6f} {y:.6f}) (size {pad:.4f}) (drill {drill:.4f}) '
        f'(layers "F.Cu" "B.Cu") (net {net_id}))'
    )


def _polyline_segs(
    net_id: int,
    pts: Sequence[Tuple[float, float]],
    width: float = 0.14,
    layer: str = "F.Cu",
) -> List[TraceSegment]:
    return [
        TraceSegment(
            net_id=net_id,
            layer=layer,
            start=Point2D(a[0], a[1]),
            end=Point2D(b[0], b[1]),
            width_mm=width,
        )
        for a, b in zip(pts[:-1], pts[1:])
        if math.hypot(b[0] - a[0], b[1] - a[1]) > 1e-6
    ]


def _check_all_bends_ge_135(segs: Sequence[TraceSegment]) -> None:
    """Assert every consecutive corner between meander segments has interior angle >= 134.5 deg."""
    for a, b in zip(segs[:-1], segs[1:]):
        if a.layer != b.layer or a.end.distance_to(b.start) > 1e-3:
            continue
        if a.length_mm < 1e-4 or b.length_mm < 1e-4:
            continue
        vx1, vy1 = (a.end.x - a.start.x) / a.length_mm, (a.end.y - a.start.y) / a.length_mm
        vx2, vy2 = (b.end.x - b.start.x) / b.length_mm, (b.end.y - b.start.y) / b.length_mm
        dot = max(-1.0, min(1.0, vx1 * vx2 + vy1 * vy2))
        turn_deg = math.degrees(math.acos(dot))
        interior_deg = 180.0 - turn_deg
        assert interior_deg >= 134.5, (
            f"Sharp corner detected: interior={interior_deg:.2f} deg between {a} and {b}"
        )


def _pad_xy(board, ref: str, net_name: str) -> Tuple[float, float]:
    for p in board.footprints[ref].pads:
        if p.net_name == net_name:
            return (p.pos.x, p.pos.y)
    raise AssertionError(f"Missing pad {ref}.{net_name}")


# =============================================================================
# 1. DelayModel Tests (SE vs diff, via z-delay, Xilinx CSV, per-branch parity)
# =============================================================================


def test_delay_model_vias_and_xilinx_package_csv(tmp_path: Path) -> None:
    cfg = RouterConfig()
    base_pcb = tmp_path / "base.kicad_pcb"
    base_pcb.write_text(make_synthetic_ddr_pcb(), encoding="utf-8")
    board = read_kicad_pcb(base_pcb, cfg)

    # Xilinx Vivado-style CSV with comment preamble + Min/Max Trace Delay columns
    csv_path = tmp_path / "xc7z020_clg400_pkg.csv"
    csv_path.write_text(
        "# Xilinx Vivado Package Pin Delay Export\n"
        "# Device: xc7z020clg400\n"
        "Pin,Pin Name,Min Trace Delay (ps),Max Trace Delay (ps)\n"
        "A1,DDR_DQ0,18.0,22.0\n"
        "A2,DDR_DQS0_P,14.5,15.5\n"
        "A3,DDR_DQS0_N,14.5,15.5\n",
        encoding="utf-8",
    )
    loaded = load_package_delays_csv(csv_path)
    assert loaded["DDR_DQ0"] == pytest.approx(20.0, abs=1e-6)
    assert loaded["DDR_DQS0_P"] == pytest.approx(15.0, abs=1e-6)

    # Route DDR_DQ0 with 2 vias (L1->L4->L1) and DDR_DQS0_P with 0 vias on L1
    x0, y0 = _pad_xy(board, "U1", "DDR_DQ0")
    x1, y1 = _pad_xy(board, "U2", "DDR_DQ0")
    v1x, v1y = x0 - 4.0, y0
    v2x, v2y = x1 + 4.0, y1
    dq0_segs = _polyline_segs(10, [(x0, y0), (v1x, v1y)], 0.14, "F.Cu") + _polyline_segs(
        10, [(v1x, v1y), (v1x, v2y), (v2x, v2y)], 0.14, "B.Cu"
    ) + _polyline_segs(10, [(v2x, v2y), (x1, y1)], 0.14, "F.Cu")
    dq0_vias = [
        Via(net_id=10, pos=Point2D(v1x, v1y), pad_mm=0.40, drill_mm=0.20),
        Via(net_id=10, pos=Point2D(v2x, v2y), pad_mm=0.40, drill_mm=0.20),
    ]

    px0, py0 = _pad_xy(board, "U1", "DDR_DQS0_P")
    px1, py1 = _pad_xy(board, "U2", "DDR_DQS0_P")
    dqs_segs = _polyline_segs(8, [(px0, py0), (px0 - 4.0, py0), (px0 - 4.0, py1), (px1, py1)], 0.12, "F.Cu")

    sol = RoutingSolution(
        routed_net_ids={8, 10},
        segments=dq0_segs + dqs_segs,
        vias=dq0_vias,
    )

    cfg.skew_budgets.package_delay_csv = str(csv_path)
    dm = DelayModel(cfg)
    fts = dm.compute_solution_flight_times(board, sol, net_ids=[8, 10])

    # Verify SE vs Diff ps/mm and exact 2 * 10.5 ps via z-delay + 20.0 ps package delay
    br_dq0 = fts[10].branches["U2"]
    expected_len_dq0 = sum(s.length_mm for s in dq0_segs)
    assert br_dq0.via_count == 2
    assert br_dq0.length_mm == pytest.approx(expected_len_dq0, abs=1e-4)
    assert br_dq0.via_delay_ps == pytest.approx(21.0, abs=1e-4)
    assert br_dq0.package_delay_ps == pytest.approx(20.0, abs=1e-4)
    assert br_dq0.total_delay_ps == pytest.approx(expected_len_dq0 * 6.06 + 21.0 + 20.0, abs=0.05)

    br_dqs = fts[8].branches["U2"]
    expected_len_dqs = sum(s.length_mm for s in dqs_segs)
    assert br_dqs.via_count == 0
    assert br_dqs.total_delay_ps == pytest.approx(expected_len_dqs * 5.90 + 15.0, abs=0.05)

    # Verify exact parity with verify/hs_auditor.py using standard net,delay_ps CSV
    std_csv = tmp_path / "std_pkg.csv"
    std_csv.write_text("net,delay_ps\nDDR_DQ0,20.0\nDDR_DQS0_P,15.0\n", encoding="utf-8")
    cfg_std = RouterConfig()
    cfg_std.skew_budgets.package_delay_csv = str(std_csv)
    out_pcb = tmp_path / "delay_check.kicad_pcb"
    write_kicad_pcb(base_pcb, out_pcb, sol)
    audit = audit_kicad_pcb(out_pcb, cfg_std)
    _, aud_vias, aud_ps = audit.net_metrics["DDR_DQ0"].sink_paths["U2"]
    assert aud_vias == 2
    assert aud_ps == pytest.approx(br_dq0.total_delay_ps, abs=0.05)

    # Verify 7628 preset switches propagation constants automatically
    cfg_7628 = build_preset_config("JLC04161H-7628", "50_100", "fly_by")
    dm_7628 = DelayModel(cfg_7628)
    assert dm_7628.delay_ps_per_mm("F.Cu", is_diff=False) == pytest.approx(6.20, abs=1e-6)
    assert dm_7628.delay_ps_per_mm("F.Cu", is_diff=True) == pytest.approx(6.04, abs=1e-6)


def test_delay_model_per_branch_flyby_and_t_topology_decomposition(tmp_path: Path) -> None:
    cfg = RouterConfig()
    base_pcb = tmp_path / "base_branch.kicad_pcb"
    base_pcb.write_text(make_synthetic_ddr_pcb(), encoding="utf-8")
    board = read_kicad_pcb(base_pcb, cfg)

    u1 = _pad_xy(board, "U1", "DDR_A0")
    u2 = _pad_xy(board, "U2", "DDR_A0")
    u3 = _pad_xy(board, "U3", "DDR_A0")
    vtt = _pad_xy(board, "R_VTT1", "DDR_A0")

    # Fly-by: U1 -> (u2.x, u2.y - 1.0) tap -> U2 (1.0 mm stub) and trunk -> U3 -> VTT
    tap_u2 = (u2[0], u2[1] - 1.0)
    flyby_segs = (
        _polyline_segs(6, [u1, (u2[0], u1[1]), tap_u2], 0.14)  # idx 0, 1 (hop U2 trunk)
        + _polyline_segs(6, [tap_u2, u2], 0.14)                # idx 2 (1.0 mm tap stub -> must NOT be in hop!)
        + _polyline_segs(6, [tap_u2, (u3[0], tap_u2[1]), u3], 0.14)  # idx 3, 4 (hop U3)
        + _polyline_segs(6, [u3, vtt], 0.14)                   # idx 5 (VTT tail)
    )
    dm = DelayModel(cfg)
    ft = dm.compute_net_flight_time(board, 6, flyby_segs)
    assert {"U2", "U3", "R_VTT1"}.issubset(ft.branches.keys())
    assert ft.branches["U3"].total_delay_ps > ft.branches["U2"].total_delay_ps
    hops = ft.flyby_hop_segment_indices(["U2", "U3"], vtt_refs=["R_VTT1"])
    assert 2 not in hops["U2"]  # Tap stub excluded!
    assert 0 in hops["U2"] and 1 in hops["U2"]
    assert 5 not in hops["U3"]  # VTT tail excluded!
    assert 3 in hops["U3"]


# =============================================================================
# 2. Phase Bump Tests (Localized <= +/-2 ps intra-pair closure, outward only)
# =============================================================================


def test_phase_bump_closes_diff_pair_skew_localized_and_clean(tmp_path: Path) -> None:
    cfg = RouterConfig()
    base_pcb = tmp_path / "base_pb.kicad_pcb"
    base_pcb.write_text(make_synthetic_ddr_pcb(), encoding="utf-8")
    board = read_kicad_pcb(base_pcb, cfg)

    # Create DQS0_P / DQS0_N routed in parallel with ~1.4 mm (~8.3 ps) initial asymmetry
    # at the U1 pad launch breakout, then coupled along a clean straight corridor.
    p_u1 = _pad_xy(board, "U1", "DDR_DQS0_P")
    n_u1 = _pad_xy(board, "U1", "DDR_DQS0_N")
    p_u2 = _pad_xy(board, "U2", "DDR_DQS0_P")
    n_u2 = _pad_xy(board, "U2", "DDR_DQS0_N")

    # Coupled vertical run at x = 14.30 (P, inner/right) and x = 14.00 (N, outer/left),
    # completely planar with U1 pads (P at (42.0,44.4) above N at (42.0,45.2)) and
    # U2 pads (P at (22.8,21.2) below N at (22.8,20.4)), with ~1.4 mm (~8.3 ps)
    # initial asymmetry at the U1 breakout!
    p_segs = _polyline_segs(
        8,
        [p_u1, (p_u1[0], 41.0), (14.30, 41.0), (14.30, p_u2[1]), p_u2],
        width=0.12,
    )
    n_segs = _polyline_segs(
        9,
        [n_u1, (n_u1[0] + 1.5, n_u1[1]), (n_u1[0] + 1.5, 49.0), (14.00, 49.0), (14.00, n_u2[1]), n_u2],
        width=0.12,
    )
    sol = RoutingSolution(routed_net_ids={8, 9}, segments=p_segs + n_segs)

    dm = DelayModel(cfg)
    obs = ObstacleIndex(board, sol, cfg)
    dqs0 = board.ddr_groups.byte_lanes[0].dqs_pair
    assert dqs0 is not None

    init_p = dm.compute_net_flight_time(board, 8, p_segs).delay_to("U2")
    init_n = dm.compute_net_flight_time(board, 9, n_segs).delay_to("U2")
    assert init_p is not None and init_n is not None
    assert abs(init_p - init_n) > 4.0  # Clearly violates +/-2 ps initially

    new_p, new_n, results = compensate_diff_pair_skew(
        board, dqs0, p_segs, n_segs, (), (), (), (), dm, obs, cfg,
        dram_refs=["U2"], topology_mode="point_to_point",
    )
    assert len(results) == 1
    assert results[0].passed
    assert abs(results[0].final_skew_ps) <= 2.0
    assert results[0].bumps_inserted >= 1

    # Verify independent timing & geometry
    fin_p = dm.compute_net_flight_time(board, 8, new_p).delay_to("U2")
    fin_n = dm.compute_net_flight_time(board, 9, new_n).delay_to("U2")
    assert fin_p is not None and fin_n is not None
    assert abs(fin_p - fin_n) <= 1.0  # Tightly closed well within +/-2 ps

    # All meander/bump bends must be >= 135 deg
    bump_segs = [s for s in (new_p + new_n) if s.is_meander]
    assert len(bump_segs) >= 3
    _check_all_bends_ge_135(bump_segs)

    # Verify through hs_auditor: 0 spacing violations, SK-1 PASS!
    tuned_sol = RoutingSolution(routed_net_ids={8, 9}, segments=new_p + new_n)
    out_pcb = tmp_path / "phase_bumped.kicad_pcb"
    write_kicad_pcb(base_pcb, out_pcb, tuned_sol)
    audit = audit_kicad_pcb(out_pcb, cfg)
    assert audit.spacing_violations == []
    sk1 = [c for c in audit.skew_checks if c.rule_id == "SK-1"]
    assert sk1 and all(c.passed for c in sk1)


# =============================================================================
# 3. Meander Synthesis Tests (SE, Diff Pair, 3W Obstacle Avoidance, L3 Plane Split)
# =============================================================================


def test_se_meander_exact_sizing_3w_obstacle_and_keepout_avoidance(tmp_path: Path) -> None:
    cfg = RouterConfig()
    base_pcb = tmp_path / "base_se.kicad_pcb"
    base_pcb.write_text(make_synthetic_ddr_pcb(), encoding="utf-8")
    board = read_kicad_pcb(base_pcb, cfg)

    # Target net DDR_DQ0 (10) horizontal straight at Y=8.0 from X=6 to X=26 (20 mm)
    # Blocking neighbor net DDR_DQ1 (11) tightly placed above at Y=7.50 (0.36 mm E2E -> blocks -Y side!)
    # Explicit keepout box blocking the right half on +Y side (X in [18, 25], Y in [8.2, 14.0])
    dq0_seg = TraceSegment(10, "F.Cu", Point2D(6.0, 8.0), Point2D(26.0, 8.0), 0.14)
    dq1_blocker = TraceSegment(11, "F.Cu", Point2D(6.0, 7.50), Point2D(26.0, 7.50), 0.14)
    keepout = Polygon([(18.0, 8.2), (25.0, 8.2), (25.0, 14.0), (18.0, 14.0)])

    sol = RoutingSolution(routed_net_ids={10, 11}, segments=[dq0_seg, dq1_blocker])
    obs = ObstacleIndex(board, sol, cfg, keepouts=[keepout])

    target_extra_mm = 6.50
    updated, res = synthesize_se_meander(
        [dq0_seg], [0], target_extra_mm, obs, cfg, max_amplitude_mm=4.5
    )

    assert res.success
    assert res.achieved_extra_mm == pytest.approx(target_extra_mm, abs=0.05)
    assert res.waves_inserted >= 1

    # All meander segments must respect >= 135 deg bends and never touch keepout
    _check_all_bends_ge_135(updated)
    for seg in updated:
        assert not seg.to_copper_polygon().intersects(keepout)
        # Must NOT swing into -Y toward DQ1 blocker (y < 7.99)
        assert seg.start.y >= 7.999 and seg.end.y >= 7.999

    # Independent hs_auditor must confirm 0 spacing violations (full 3W preserved)
    out_sol = RoutingSolution(routed_net_ids={10, 11}, segments=updated + [dq1_blocker])
    out_pcb = tmp_path / "se_meander.kicad_pcb"
    write_kicad_pcb(base_pcb, out_pcb, out_sol)
    audit = audit_kicad_pcb(out_pcb, cfg)
    assert audit.spacing_violations == []
    assert audit.spacing_compliance_pct == 100.0


def test_l4_meander_respects_l3_plane_split(tmp_path: Path) -> None:
    cfg = RouterConfig()
    base_pcb = tmp_path / "base_l4.kicad_pcb"
    base_pcb.write_text(make_synthetic_ddr_pcb(), encoding="utf-8")
    board = read_kicad_pcb(base_pcb, cfg)

    # In conftest.py, In2.Cu VDD_DDR covers X in [1, 62] and VTT covers X in [64, 79].
    # Place a B.Cu (L4) vertical trace for DDR_A0 at X=61.3, Y in [5, 25] — only 0.7mm
    # from the X=62 plane split! Meander MUST swing left (-X over VDD_DDR), NEVER right across X=62!
    a0_seg = TraceSegment(6, "B.Cu", Point2D(61.3, 5.0), Point2D(61.3, 25.0), 0.14)
    sol = RoutingSolution(routed_net_ids={6}, segments=[a0_seg])
    obs = ObstacleIndex(board, sol, cfg)

    updated, res = synthesize_se_meander([a0_seg], [0], 5.0, obs, cfg)
    assert res.success
    assert res.achieved_extra_mm == pytest.approx(5.0, abs=0.05)

    for seg in updated:
        assert seg.start.x <= 61.95 and seg.end.x <= 61.95

    # Verify independent hs_auditor reports 0 plane_split_crossing violations!
    out_pcb = tmp_path / "l4_meander.kicad_pcb"
    write_kicad_pcb(base_pcb, out_pcb, RoutingSolution(routed_net_ids={6}, segments=updated))
    audit = audit_kicad_pcb(out_pcb, cfg)
    assert audit.return_path_violations == []


def test_coupled_diff_pair_meander_preserves_gap_and_zero_skew(tmp_path: Path) -> None:
    cfg = RouterConfig()
    base_pcb = tmp_path / "base_diff.kicad_pcb"
    base_pcb.write_text(make_synthetic_ddr_pcb(), encoding="utf-8")
    board = read_kicad_pcb(base_pcb, cfg)

    # Coupled CK_P (4) and CK_N (5) running horizontally at Y=6.00 and Y=6.30 (W=0.12, S=0.18)
    # Plus a nearby ACC net DDR_A0 at Y=11.0 (plenty of 5W room) and a tight neighbor at Y=5.20
    p_seg = TraceSegment(4, "F.Cu", Point2D(6.0, 6.00), Point2D(32.0, 6.00), 0.12)
    n_seg = TraceSegment(5, "F.Cu", Point2D(6.0, 6.30), Point2D(32.0, 6.30), 0.12)
    blocker = TraceSegment(6, "F.Cu", Point2D(6.0, 5.20), Point2D(32.0, 5.20), 0.14)

    sol = RoutingSolution(routed_net_ids={4, 5, 6}, segments=[p_seg, n_seg, blocker])
    obs = ObstacleIndex(board, sol, cfg)

    target_extra_mm = 7.5
    new_p, new_n, res = synthesize_diff_pair_meander(
        [p_seg], [n_seg], target_extra_mm, obs, cfg, max_amplitude_mm=5.0
    )

    assert res.success
    gain_p = sum(s.length_mm for s in new_p) - p_seg.length_mm
    gain_n = sum(s.length_mm for s in new_n) - n_seg.length_mm
    assert gain_p == pytest.approx(target_extra_mm, abs=0.06)
    assert gain_n == pytest.approx(target_extra_mm, abs=0.06)
    # Coupled symmetric offset guarantees near-zero added intra-pair skew!
    assert abs(gain_p - gain_n) < 0.02

    _check_all_bends_ge_135(new_p)
    _check_all_bends_ge_135(new_n)

    # Verify full 5W clearance + diff gap integrity through hs_auditor
    out_pcb = tmp_path / "diff_meander.kicad_pcb"
    write_kicad_pcb(
        base_pcb,
        out_pcb,
        RoutingSolution(routed_net_ids={4, 5, 6}, segments=new_p + new_n + [blocker]),
    )
    audit = audit_kicad_pcb(out_pcb, cfg)
    assert audit.spacing_violations == []


# =============================================================================
# 4. Topology-Aware Skew Solver Tests (Fly-By, T-Topology, Starvation, KiCad DRC)
# =============================================================================


def _build_clean_flyby_board_and_solution(
    tmp_path: Path,
    *,
    make_ck_shorter_than_dqs: bool = True,
) -> Tuple[Path, object, RoutingSolution, RouterConfig]:
    """Build a realistic multi-net Fly-by board with deliberate SK-1..SK-4 skews.

    Includes:
      - Byte 0 on U2: DQ0 (short, 0 vias), DQ1 (2 vias!), DM0 (short), DQS0_P/N (skewed pair!)
      - Byte 2 on U3: DQ16 (short), DQS2_P/N (skewed pair!)
      - Fly-by ACC + CK: U1 -> U2 -> U3 -> R_VTT (A0, A1, CK_P/N with mismatch at BOTH U2 & U3,
        plus optional CK < DQS write-leveling violation so solver must tune CK + ACC together!)
    All routes placed in clean non-overlapping corridors respecting 3W/4W/5W spacing.
    """
    cfg = build_preset_config("JLC04161H-3313", "50_100", "fly_by")
    base_pcb = tmp_path / "flyby_base.kicad_pcb"
    base_pcb.write_text(make_synthetic_ddr_pcb(), encoding="utf-8")
    board = read_kicad_pcb(base_pcb, cfg)

    segs: List[TraceSegment] = []
    vias: List[Via] = []

    def _add_path(nid: int, pts: Sequence[Tuple[float, float]], w: float, lyr: str = "F.Cu") -> None:
        segs.extend(_polyline_segs(nid, pts, w, lyr))

    # --- Byte 0 (U1 -> U2, left side X in [4..20]) ---
    # DQ0 (10): straight short corridor at X=17.5 (needs significant lengthening)
    p0_1, p0_2 = _pad_xy(board, "U1", "DDR_DQ0"), _pad_xy(board, "U2", "DDR_DQ0")
    _add_path(10, [p0_1, (p0_1[0], 35.0), (17.5, 35.0), (17.5, 25.0), (p0_2[0], 25.0), p0_2], 0.14)

    # DQ1 (11): uses 2 vias (L1 -> L4 -> L1, adding 21 ps via z-delay!) with GND stitching vias
    p1_1, p1_2 = _pad_xy(board, "U1", "DDR_DQ1"), _pad_xy(board, "U2", "DDR_DQ1")
    v1 = (35.0, 39.0)
    v2 = (22.0, 27.0)
    _add_path(11, [p1_1, (p1_1[0], 39.0), v1], 0.14, "F.Cu")
    _add_path(11, [v1, (22.0, 39.0), v2], 0.14, "B.Cu")
    _add_path(11, [v2, (p1_2[0], 27.0), p1_2], 0.14, "F.Cu")
    vias.extend([
        Via(11, Point2D(*v1), 0.40, 0.20),
        Via(11, Point2D(*v2), 0.40, 0.20),
        Via(1, Point2D(v1[0] + 0.9, v1[1]), 0.40, 0.20, role="stitching"),
        Via(1, Point2D(v2[0] + 0.9, v2[1]), 0.40, 0.20, role="stitching"),
    ])

    # DM0 (12): medium corridor on B.Cu? Put on F.Cu at X=13.5 so plenty of meander room
    pm_1, pm_2 = _pad_xy(board, "U1", "DDR_DM0"), _pad_xy(board, "U2", "DDR_DM0")
    _add_path(12, [pm_1, (pm_1[0], 36.2), (13.5, 36.2), (13.5, 26.2), (pm_2[0], 26.2), pm_2], 0.14)

    # DQS0_P (8) / DQS0_N (9): coupled pair along X=11.0 / X=11.30, deliberately longer than DQ0
    # and longer than CK@U2 (triggering SK-4 write-leveling!), plus ~1.2 mm intra-pair breakout skew!
    dp_1, dp_2 = _pad_xy(board, "U1", "DDR_DQS0_P"), _pad_xy(board, "U2", "DDR_DQS0_P")
    dn_1, dn_2 = _pad_xy(board, "U1", "DDR_DQS0_N"), _pad_xy(board, "U2", "DDR_DQS0_N")
    dqs_x = 11.0 if make_ck_shorter_than_dqs else 15.0
    _add_path(8, [dp_1, (dp_1[0], 48.0), (dqs_x, 48.0), (dqs_x, 22.8), (dp_2[0], 22.8), dp_2], 0.12)
    _add_path(9, [dn_1, (dn_1[0], 46.9), (dqs_x + 0.30, 46.9), (dqs_x + 0.30, 23.1), (dn_2[0], 23.1), dn_2], 0.12)

    # --- Byte 2 (U1 -> U3, right side X in [64..74]) ---
    q16_1, q16_2 = _pad_xy(board, "U1", "DDR_DQ16"), _pad_xy(board, "U3", "DDR_DQ16")
    _add_path(15, [q16_1, (q16_1[0], 47.0), (65.0, 47.0), (65.0, 27.0), (q16_2[0], 27.0), q16_2], 0.14)

    d2p_1, d2p_2 = _pad_xy(board, "U1", "DDR_DQS2_P"), _pad_xy(board, "U3", "DDR_DQS2_P")
    d2n_1, d2n_2 = _pad_xy(board, "U1", "DDR_DQS2_N"), _pad_xy(board, "U3", "DDR_DQS2_N")
    _add_path(13, [d2p_1, (d2p_1[0], 51.0), (72.0, 51.0), (72.0, 24.5), (d2p_2[0], 24.5), d2p_2], 0.12)
    _add_path(14, [d2n_1, (d2n_1[0], 50.0), (72.30, 50.0), (72.30, 24.8), (d2n_2[0], 24.8), d2n_2], 0.12)

    # --- Fly-by ACC & CK (U1 -> U2 -> U3 -> R_VTT) ---
    # Enter U2 cleanly from below (south) and exit U2 out the top (north) toward U3 -> R_VTT
    # so there are zero 180-deg trace overlaps and zero tap stubs (SK-7 = 0 mm)!
    ckp_1, ckp_2, ckp_3 = _pad_xy(board, "U1", "DDR_CK_P"), _pad_xy(board, "U2", "DDR_CK_P"), _pad_xy(board, "U3", "DDR_CK_P")
    ckn_1, ckn_2, ckn_3 = _pad_xy(board, "U1", "DDR_CK_N"), _pad_xy(board, "U2", "DDR_CK_N"), _pad_xy(board, "U3", "DDR_CK_N")
    ckp_vtt = _pad_xy(board, "R_VTT2", "DDR_CK_P")

    # Hop 1 (U1 -> U2): coupled vertical trunk at X=33.0/33.3 entering U2 from south (Y=25.0/25.3)
    # Hop 2 (U2 -> U3 -> VTT): exiting U2 north to Y=10.5/10.8 -> U3 -> VTT
    _add_path(4, [ckp_1, (ckp_1[0], 35.0), (33.0, 35.0), (33.0, 25.0), (ckp_2[0], 25.0), ckp_2], 0.12)
    _add_path(4, [ckp_2, (ckp_2[0], 10.5), (ckp_3[0], 10.5), ckp_3, ckp_vtt], 0.12)
    _add_path(5, [ckn_1, (ckn_1[0], 35.3), (33.3, 35.3), (33.3, 25.3), (ckn_2[0], 25.3), ckn_2], 0.12)
    _add_path(5, [ckn_2, (ckn_2[0], 10.8), (ckn_3[0], 10.8), ckn_3], 0.12)

    # DDR_A0 (6): fly-by along X=43.0 entering U2 from south (Y=28.0) and exiting north to Y=6.0 -> U3 -> VTT
    a0_1, a0_2, a0_3 = _pad_xy(board, "U1", "DDR_A0"), _pad_xy(board, "U2", "DDR_A0"), _pad_xy(board, "U3", "DDR_A0")
    a0_vtt = _pad_xy(board, "R_VTT1", "DDR_A0")
    _add_path(6, [a0_1, (43.0, a0_1[1]), (43.0, 28.0), (a0_2[0], 28.0), a0_2], 0.14)
    _add_path(6, [a0_2, (a0_2[0], 6.0), (a0_3[0], 6.0), a0_3, a0_vtt], 0.14)

    # DDR_A1 (7): fly-by along X=48.0 entering U2 from south (Y=31.0) and exiting north to Y=3.5 -> U3
    a1_1, a1_2, a1_3 = _pad_xy(board, "U1", "DDR_A1"), _pad_xy(board, "U2", "DDR_A1"), _pad_xy(board, "U3", "DDR_A1")
    _add_path(7, [a1_1, (48.0, a1_1[1]), (48.0, 31.0), (a1_2[0], 31.0), a1_2], 0.14)
    _add_path(7, [a1_2, (a1_2[0], 3.5), (a1_3[0], 3.5), a1_3], 0.14)

    routed_ids = {4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}
    sol = RoutingSolution(routed_net_ids=routed_ids, segments=segs, vias=vias)
    return base_pcb, board, sol, cfg


def test_skew_solver_flyby_full_closure_and_hs_auditor(tmp_path: Path) -> None:
    base_pcb, board, init_sol, cfg = _build_clean_flyby_board_and_solution(
        tmp_path, make_ck_shorter_than_dqs=True
    )

    # Verify initial solution genuinely fails SK-1, SK-2, SK-3, and SK-4 before tuning
    dm = DelayModel(cfg)
    init_fts = dm.compute_solution_flight_times(board, init_sol)
    assert abs(init_fts[8].delay_to("U2") - init_fts[9].delay_to("U2")) > 2.0  # SK-1 initially fails
    init_dqs0 = 0.5 * (init_fts[8].delay_to("U2") + init_fts[9].delay_to("U2"))
    assert abs(init_fts[10].delay_to("U2") - init_dqs0) > 10.0  # SK-2 initially fails
    init_ck_u2 = 0.5 * (init_fts[4].delay_to("U2") + init_fts[5].delay_to("U2"))
    assert init_ck_u2 < init_dqs0  # SK-4 write-leveling initially fails (CK < DQS0)!

    # Run Phase 5 length & skew tuning engine!
    tuned_sol, report = tune_routing_solution(board, init_sol, cfg, max_meander_amplitude_mm=5.5)

    assert report.topology_mode == "fly_by"
    assert report.starved_nets == [], f"Unexpected starved nets: {report.starved_nets}"
    assert report.passed, f"Failed checks: {[c for c in report.checks if not c.passed]}"
    assert report.phase_bumps_inserted >= 1
    assert report.meanders_inserted >= 1

    # Verify JSON report serialization
    rep_json = report.to_json()
    assert '"topology_mode": "fly_by"' in rep_json

    # Write tuned board to disk and run INDEPENDENT verify/hs_auditor.py!
    tuned_pcb = tmp_path / "flyby_tuned.kicad_pcb"
    write_kicad_pcb(base_pcb, tuned_pcb, tuned_sol)
    audit = audit_kicad_pcb(tuned_pcb, cfg)

    assert audit.return_path_violations == []
    assert audit.stub_violations == []
    failed_skews = [sc for sc in audit.skew_checks if not sc.passed]
    assert failed_skews == [], f"hs_auditor skew failures: {failed_skews}"

    # Verify SK-1, SK-2, SK-3, SK-4, SK-5, SK-6 all present and passing
    rule_ids = {sc.rule_id for sc in audit.skew_checks}
    assert {"SK-1", "SK-2", "SK-3", "SK-4", "SK-5", "SK-6a", "SK-6b"}.issubset(rule_ids)

    # Confirm CK was lengthened above DQS0 at U2 (write-leveling SK-4!) AND A0/A1 matched CK at U2 & U3!
    for dref in ("U2", "U3"):
        ck_ps = 0.5 * (
            audit.net_metrics["DDR_CK_P"].sink_paths[dref][2]
            + audit.net_metrics["DDR_CK_N"].sink_paths[dref][2]
        )
        for aname in ("DDR_A0", "DDR_A1"):
            a_ps = audit.net_metrics[aname].sink_paths[dref][2]
            assert abs(a_ps - ck_ps) <= 10.0, f"{aname}@{dref}={a_ps} vs CK={ck_ps}"


def test_skew_solver_t_topology_branch_symmetry_and_trunk_matching(tmp_path: Path) -> None:
    cfg = build_preset_config("JLC04161H-3313", "50_100", "t_topology")
    base_pcb = tmp_path / "t_base.kicad_pcb"
    base_pcb.write_text(make_synthetic_ddr_pcb(), encoding="utf-8")
    board = read_kicad_pcb(base_pcb, cfg)

    segs: List[TraceSegment] = []

    def _add(nid: int, pts: Sequence[Tuple[float, float]], w: float) -> None:
        segs.extend(_polyline_segs(nid, pts, w, "F.Cu"))

    # T-topology with DELIBERATELY ASYMMETRIC split point M (closer to U2 than U3 -> violates SK-9!)
    # CK_P/N split at (36.0, 12.0) / (36.3, 12.3) -> M->U2 is ~12 mm, M->U3 is ~20 mm!
    ckp_1, ckp_2, ckp_3 = _pad_xy(board, "U1", "DDR_CK_P"), _pad_xy(board, "U2", "DDR_CK_P"), _pad_xy(board, "U3", "DDR_CK_P")
    ckn_1, ckn_2, ckn_3 = _pad_xy(board, "U1", "DDR_CK_N"), _pad_xy(board, "U2", "DDR_CK_N"), _pad_xy(board, "U3", "DDR_CK_N")
    mp = (36.0, 12.0)
    mn = (36.3, 12.3)
    # Shared trunk U1 -> M
    _add(4, [ckp_1, (36.0, ckp_1[1]), mp], 0.12)
    _add(5, [ckn_1, (36.3, ckn_1[1]), mn], 0.12)
    # Left branch M -> U2 (shorter! Needs coupled diff meander on M->U2 to close SK-9!)
    _add(4, [mp, (ckp_2[0], 12.0), ckp_2], 0.12)
    _add(5, [mn, (ckn_2[0], 12.3), ckn_2], 0.12)
    # Right branch M -> U3 (longer!)
    _add(4, [mp, (ckp_3[0], 12.0), ckp_3], 0.12)
    _add(5, [mn, (ckn_3[0], 12.3), ckn_3], 0.12)

    # DDR_A0 (6): T-split at (44.0, 6.0) (asymmetric in the OPPOSITE direction: closer to U3 than U2!)
    a0_1, a0_2, a0_3 = _pad_xy(board, "U1", "DDR_A0"), _pad_xy(board, "U2", "DDR_A0"), _pad_xy(board, "U3", "DDR_A0")
    ma0 = (44.0, 6.0)
    _add(6, [a0_1, (44.0, a0_1[1]), ma0], 0.14)
    _add(6, [ma0, (a0_2[0], 6.0), a0_2], 0.14)
    _add(6, [ma0, (a0_3[0], 6.0), a0_3], 0.14)

    # DDR_A1 (7): T-split at (49.0, 3.0) (shorter trunk & asymmetric branches!)
    a1_1, a1_2, a1_3 = _pad_xy(board, "U1", "DDR_A1"), _pad_xy(board, "U2", "DDR_A1"), _pad_xy(board, "U3", "DDR_A1")
    ma1 = (49.0, 3.0)
    _add(7, [a1_1, (49.0, a1_1[1]), ma1], 0.14)
    _add(7, [ma1, (a1_2[0], 3.0), a1_2], 0.14)
    _add(7, [ma1, (a1_3[0], 3.0), a1_3], 0.14)

    init_sol = RoutingSolution(routed_net_ids={4, 5, 6, 7}, segments=segs)

    # Verify initial board FAILS SK-9 branch symmetry in hs_auditor
    init_pcb = tmp_path / "t_init.kicad_pcb"
    write_kicad_pcb(base_pcb, init_pcb, init_sol)
    init_audit = audit_kicad_pcb(init_pcb, cfg)
    assert any(v.kind == "branch_mismatch" for v in init_audit.stub_violations)

    # Run T-topology skew solver!
    tuned_sol, report = tune_routing_solution(board, init_sol, cfg, max_meander_amplitude_mm=5.5)
    assert report.topology_mode == "t_topology"
    assert report.starved_nets == [], f"Unexpected starved nets: {report.starved_nets}"
    assert report.passed, f"Failed checks: {[c for c in report.checks if not c.passed]}"
    sk9 = [c for c in report.checks if c.rule_id == "SK-9"]
    assert sk9 and sk9[0].passed and sk9[0].measured_mm <= 0.50

    # Independent hs_auditor verification: 0 branch_mismatch violations & all SK-1/SK-3 PASS!
    tuned_pcb = tmp_path / "t_tuned.kicad_pcb"
    write_kicad_pcb(base_pcb, tuned_pcb, tuned_sol)
    audit = audit_kicad_pcb(tuned_pcb, cfg)
    assert audit.stub_violations == []
    failed = [sc for sc in audit.skew_checks if not sc.passed]
    assert failed == [], f"hs_auditor T-topology skew failures: {failed}"


def test_meander_starvation_reported_cleanly(tmp_path: Path) -> None:
    cfg = RouterConfig()
    base_pcb = tmp_path / "starve_base.kicad_pcb"
    base_pcb.write_text(make_synthetic_ddr_pcb(), encoding="utf-8")
    board = read_kicad_pcb(base_pcb, cfg)

    # Route DQ0 very short inside a tight keepout tunnel; DQS0 much longer -> DQ0 MUST starve!
    q0_1, q0_2 = _pad_xy(board, "U1", "DDR_DQ0"), _pad_xy(board, "U2", "DDR_DQ0")
    dp_1, dp_2 = _pad_xy(board, "U1", "DDR_DQS0_P"), _pad_xy(board, "U2", "DDR_DQS0_P")
    dn_1, dn_2 = _pad_xy(board, "U1", "DDR_DQS0_N"), _pad_xy(board, "U2", "DDR_DQS0_N")

    # Surround DQ0's entire outside-BGA corridor with keepout walls leaving only a 0.35 mm slot
    dq0_segs = _polyline_segs(
        10, [q0_1, (q0_1[0], 33.0), (22.0, 33.0), (22.0, 26.0), (q0_2[0], 26.0), q0_2], 0.14
    )
    from shapely.ops import unary_union
    dq0_corridor = unary_union([s.to_centerline().buffer(0.22) for s in dq0_segs])
    big_box = Polygon([(16.0, 22.0), (46.0, 22.0), (46.0, 42.0), (16.0, 42.0)])
    keepout_wall = big_box.difference(dq0_corridor)
    keepouts = [keepout_wall]
    segs = (
        dq0_segs
        + _polyline_segs(8, [dp_1, (dp_1[0], 54.0), (5.0, 54.0), (5.0, 22.8), (dp_2[0], 22.8), dp_2], 0.12)
        + _polyline_segs(9, [dn_1, (dn_1[0], 54.3), (5.3, 54.3), (5.3, 23.1), (dn_2[0], 23.1), dn_2], 0.12)
    )
    sol = RoutingSolution(routed_net_ids={8, 9, 10}, segments=segs)
    _, report = tune_routing_solution(board, sol, cfg, keepouts=keepouts)

    assert report.needs_detour
    assert any(s.net_name == "DDR_DQ0" and s.deficit_mm > 1.0 and s.deficit_ps > 6.0 for s in report.starved_nets)
    assert not report.passed


def test_tuned_board_passes_hs_auditor_and_kicad_cli_drc_zero_errors(tmp_path: Path) -> None:
    """End-to-end verification: tune a real 4-layer KiCad 10 PCB and verify 0 kicad-cli DRC errors."""
    # Build a clean 4-layer KiCad 10 board with realistic 0.80mm pad pitch (0.38mm NSMD pads,
    # clean 45-deg fan-in to coupled 0.12mm/0.18mm diff pairs) + JLCPCB 4-layer .kicad_pro rules.
    pcb_text = """(kicad_pcb
	(version 20241229)
	(generator "ddr_router_length_tune_test")
	(generator_version "0.1")
	(general (thickness 1.6))
	(paper "A4")
	(layers
		(0 "F.Cu" signal)
		(1 "In1.Cu" power)
		(2 "In2.Cu" power)
		(31 "B.Cu" signal)
		(37 "F.SilkS" user "F.Silkscreen")
		(39 "F.Mask" user)
		(44 "Edge.Cuts" user)
	)
	(setup
		(pad_to_mask_clearance 0.05)
	)
	(net 0 "")
	(net 1 "GND")
	(net 2 "VDD_DDR")
	(net 4 "DDR_CK_P")
	(net 5 "DDR_CK_N")
	(net 6 "DDR_A0")
	(net 8 "DDR_DQS0_P")
	(net 9 "DDR_DQS0_N")
	(net 10 "DDR_DQ0")
	(net 12 "DDR_DM0")
	(gr_rect (start 0 0) (end 80 60) (stroke (width 0.1) (type default)) (fill none) (layer "Edge.Cuts"))
	(footprint "Test:U1_HDR"
		(layer "F.Cu")
		(at 10 30 0)
		(property "Reference" "U1" (at 0 -22 0) (layer "F.SilkS"))
		(property "Value" "ZYNQ" (at 0 22 0) (layer "F.SilkS"))
		(pad "1" smd circle (at 0 -18) (size 0.38 0.38) (layers "F.Cu" "F.Mask") (net 10 "DDR_DQ0"))
		(pad "2" smd circle (at 0 -12) (size 0.38 0.38) (layers "F.Cu" "F.Mask") (net 12 "DDR_DM0"))
		(pad "3" smd circle (at 0 -5.4) (size 0.38 0.38) (layers "F.Cu" "F.Mask") (net 8 "DDR_DQS0_P"))
		(pad "4" smd circle (at 0 -4.6) (size 0.38 0.38) (layers "F.Cu" "F.Mask") (net 9 "DDR_DQS0_N"))
		(pad "5" smd circle (at 0 4.6) (size 0.38 0.38) (layers "F.Cu" "F.Mask") (net 4 "DDR_CK_P"))
		(pad "6" smd circle (at 0 5.4) (size 0.38 0.38) (layers "F.Cu" "F.Mask") (net 5 "DDR_CK_N"))
		(pad "7" smd circle (at 0 14) (size 0.38 0.38) (layers "F.Cu" "F.Mask") (net 6 "DDR_A0"))
	)
	(footprint "Test:U2_HDR"
		(layer "F.Cu")
		(at 65 30 0)
		(property "Reference" "U2" (at 0 -22 0) (layer "F.SilkS"))
		(property "Value" "DRAM" (at 0 22 0) (layer "F.SilkS"))
		(pad "1" smd circle (at 0 -18) (size 0.38 0.38) (layers "F.Cu" "F.Mask") (net 10 "DDR_DQ0"))
		(pad "2" smd circle (at 0 -12) (size 0.38 0.38) (layers "F.Cu" "F.Mask") (net 12 "DDR_DM0"))
		(pad "3" smd circle (at 0 -5.4) (size 0.38 0.38) (layers "F.Cu" "F.Mask") (net 8 "DDR_DQS0_P"))
		(pad "4" smd circle (at 0 -4.6) (size 0.38 0.38) (layers "F.Cu" "F.Mask") (net 9 "DDR_DQS0_N"))
		(pad "5" smd circle (at 0 4.6) (size 0.38 0.38) (layers "F.Cu" "F.Mask") (net 4 "DDR_CK_P"))
		(pad "6" smd circle (at 0 5.4) (size 0.38 0.38) (layers "F.Cu" "F.Mask") (net 5 "DDR_CK_N"))
		(pad "7" smd circle (at 0 14) (size 0.38 0.38) (layers "F.Cu" "F.Mask") (net 6 "DDR_A0"))
	)
	(zone (net 1) (net_name "GND") (layer "In1.Cu") (uuid "40000000-0000-0000-0000-000000000001")
		(connect_pads (clearance 0.25))
		(min_thickness 0.2)
		(fill yes (thermal_gap 0.3) (thermal_bridge_width 0.3))
		(polygon (pts (xy 1 1) (xy 79 1) (xy 79 59) (xy 1 59)))
	)
	(zone (net 2) (net_name "VDD_DDR") (layer "In2.Cu") (uuid "40000000-0000-0000-0000-000000000002")
		(connect_pads (clearance 0.25))
		(min_thickness 0.2)
		(fill yes (thermal_gap 0.3) (thermal_bridge_width 0.3))
		(polygon (pts (xy 1 1) (xy 79 1) (xy 79 59) (xy 1 59)))
	)
)
"""
    # Companion KiCad 10 project file with JLCPCB 4-layer 3313 manufacturing limits
    kicad_pro = """{
  "board": {
    "design_settings": {
      "rules": {
        "min_clearance": 0.09,
        "min_copper_edge_clearance": 0.3,
        "min_hole_clearance": 0.2,
        "min_hole_to_hole": 0.25,
        "min_through_hole_diameter": 0.2,
        "min_track_width": 0.09,
        "min_via_annular_width": 0.075,
        "min_via_diameter": 0.35,
        "solder_mask_min_width": 0.08
      }
    }
  },
  "net_settings": {
    "classes": [
      {
        "clearance": 0.10,
        "name": "Default",
        "track_width": 0.14,
        "via_diameter": 0.4,
        "via_drill": 0.2
      }
    ]
  }
}
"""
    cfg = RouterConfig()
    cfg.topology.addr_cmd_ctrl_clock.dram_order = ["U2"]

    src_pcb = tmp_path / "drc_src.kicad_pcb"
    src_pcb.write_text(pcb_text, encoding="utf-8")
    board = read_kicad_pcb(src_pcb, cfg)

    # Deliberately introduce skew with real JLC04161H-3313 0.14mm SE & 0.12mm/0.18mm diff traces:
    # - DQS0_P has a 2 mm detour (longer than DQS0_N -> SK-1 fail, AND longer than DQ0/DM0 -> SK-2 fail)
    # - CK_P/N is straight (shorter than DQS0 -> SK-4 write-leveling fail!)
    # - A0 is straight (needs to match lengthened CK -> SK-3!)
    segs: List[TraceSegment] = []
    segs.extend(_polyline_segs(10, [(10.0, 12.0), (65.0, 12.0)], 0.14))  # DQ0: 55 mm
    segs.extend(_polyline_segs(12, [(10.0, 18.0), (65.0, 18.0)], 0.14))  # DM0: 55 mm
    # DQS0_P/N: 0.80mm pad pitch (24.6/25.4) -> 45-deg fan-in to coupled 0.30mm C2C (24.85/25.15)
    # Give DQS0_P an asymmetric breakout detour so DQS0_P is ~1.5 mm (~8.8 ps) longer than DQS0_N!
    segs.extend(_polyline_segs(8, [(10.0, 24.6), (11.5, 24.6), (13.0, 23.1), (15.5, 23.1), (17.25, 24.85), (63.75, 24.85), (64.0, 24.6), (65.0, 24.6)], 0.12))
    segs.extend(_polyline_segs(9, [(10.0, 25.4), (11.5, 25.4), (11.75, 25.15), (63.75, 25.15), (64.0, 25.4), (65.0, 25.4)], 0.12))
    # CK_P/N: 0.80mm pad pitch (34.6/35.4) -> 45-deg fan-in to coupled 0.30mm C2C (34.85/35.15)
    segs.extend(_polyline_segs(4, [(10.0, 34.6), (11.5, 34.6), (11.75, 34.85), (63.75, 34.85), (64.0, 34.6), (65.0, 34.6)], 0.12))
    segs.extend(_polyline_segs(5, [(10.0, 35.4), (11.5, 35.4), (11.75, 35.15), (63.75, 35.15), (64.0, 35.4), (65.0, 35.4)], 0.12))
    # A0: 55 mm straight
    segs.extend(_polyline_segs(6, [(10.0, 44.0), (65.0, 44.0)], 0.14))

    init_sol = RoutingSolution(routed_net_ids={4, 5, 6, 8, 9, 10, 12}, segments=segs)
    tuned_sol, report = tune_routing_solution(board, init_sol, cfg, max_meander_amplitude_mm=3.5)

    assert report.passed, f"Failed tuning checks: {[c for c in report.checks if not c.passed]}"
    assert report.starved_nets == []
    assert report.phase_bumps_inserted >= 1
    assert report.meanders_inserted >= 1

    out_pcb = tmp_path / "drc_tuned.kicad_pcb"
    (tmp_path / "drc_tuned.kicad_pro").write_text(kicad_pro, encoding="utf-8")
    write_kicad_pcb(src_pcb, out_pcb, tuned_sol)

    # 1. Independent high-speed auditor check
    audit = audit_kicad_pcb(out_pcb, cfg)
    assert audit.spacing_violations == [], f"Spacing violations: {audit.spacing_violations}"
    assert audit.return_path_violations == []
    assert audit.passed, f"Audit failed: {[c for c in audit.skew_checks if not c.passed]}"

    # 2. Native KiCad 10 DRC check (`kicad-cli pcb drc --refill-zones`)
    drc = run_kicad_drc(out_pcb, output_json_path=tmp_path / "drc_tuned.json")
    assert drc.error_count == 0, f"KiCad DRC errors: {drc.violations}"
    assert drc.unconnected_count == 0, f"KiCad DRC unconnected: {drc.unconnected_items}"
    assert drc.passed


def test_phase_bump_multi_dram_ck_flyby_closes_both_loads(tmp_path: Path) -> None:
    """Multi-DRAM CK_P/N phase bumping must close SK-1 (<= +/-2 ps) at BOTH U2 and U3."""
    cfg = build_preset_config("JLC04161H-3313", "50_100", "fly_by")
    base_pcb = tmp_path / "base_ck_pb.kicad_pcb"
    base_pcb.write_text(make_synthetic_ddr_pcb(), encoding="utf-8")
    board = read_kicad_pcb(base_pcb, cfg)

    ckp_1, ckp_2, ckp_3 = _pad_xy(board, "U1", "DDR_CK_P"), _pad_xy(board, "U2", "DDR_CK_P"), _pad_xy(board, "U3", "DDR_CK_P")
    ckn_1, ckn_2, ckn_3 = _pad_xy(board, "U1", "DDR_CK_N"), _pad_xy(board, "U2", "DDR_CK_N"), _pad_xy(board, "U3", "DDR_CK_N")

    # Hop 1 (U1->U2): CK_P longer by ~1.2 mm; Hop 2 (U2->U3): CK_N longer by ~1.4 mm!
    p_segs = (
        _polyline_segs(4, [ckp_1, (ckp_1[0], 35.0), (33.0, 35.0), (33.0, 25.0), (ckp_2[0], 25.0), ckp_2], 0.12)
        + _polyline_segs(4, [ckp_2, (ckp_2[0], 11.5), (ckp_3[0], 11.5), ckp_3], 0.12)
    )
    n_segs = (
        _polyline_segs(5, [ckn_1, (ckn_1[0], 35.3), (33.3, 35.3), (33.3, 25.3), (ckn_2[0], 25.3), ckn_2], 0.12)
        + _polyline_segs(5, [ckn_2, (ckn_2[0], 10.5), (ckn_3[0], 10.5), ckn_3], 0.12)
    )
    sol = RoutingSolution(routed_net_ids={4, 5}, segments=p_segs + n_segs)
    dm = DelayModel(cfg)
    obs = ObstacleIndex(board, sol, cfg)
    ck_pair = board.ddr_groups.clock_pairs[0]

    new_p, new_n, results = compensate_diff_pair_skew(
        board, ck_pair, p_segs, n_segs, (), (), (), (), dm, obs, cfg,
        dram_refs=["U2", "U3"], topology_mode="fly_by",
    )
    assert len(results) == 2
    assert all(r.passed for r in results)

    ft_p = dm.compute_net_flight_time(board, 4, new_p)
    ft_n = dm.compute_net_flight_time(board, 5, new_n)
    for dref in ("U2", "U3"):
        skew_ps = abs(ft_p.delay_to(dref) - ft_n.delay_to(dref))
        assert skew_ps <= 2.0, f"CK@{dref} residual skew {skew_ps:.2f}ps > 2.0ps"


@pytest.mark.parametrize("topo_mode", ["daisy_chain", "star"])
def test_skew_solver_daisy_chain_and_star_topologies(tmp_path: Path, topo_mode: str) -> None:
    """Verify SkewSolver handles daisy_chain and star topologies cleanly through hs_auditor."""
    cfg = build_preset_config("JLC04161H-3313", "50_100", topo_mode)
    base_pcb = tmp_path / f"base_{topo_mode}.kicad_pcb"
    base_pcb.write_text(make_synthetic_ddr_pcb(), encoding="utf-8")
    board = read_kicad_pcb(base_pcb, cfg)

    ckp_1, ckp_2, ckp_3 = _pad_xy(board, "U1", "DDR_CK_P"), _pad_xy(board, "U2", "DDR_CK_P"), _pad_xy(board, "U3", "DDR_CK_P")
    ckn_1, ckn_2, ckn_3 = _pad_xy(board, "U1", "DDR_CK_N"), _pad_xy(board, "U2", "DDR_CK_N"), _pad_xy(board, "U3", "DDR_CK_N")
    a0_1, a0_2, a0_3 = _pad_xy(board, "U1", "DDR_A0"), _pad_xy(board, "U2", "DDR_A0"), _pad_xy(board, "U3", "DDR_A0")

    segs: List[TraceSegment] = []
    if topo_mode == "daisy_chain":
        # Direct zero-stub U1 -> U2 -> U3 chain
        segs.extend(_polyline_segs(4, [ckp_1, (34.0, ckp_1[1]), (34.0, 25.0), (ckp_2[0], 25.0), ckp_2], 0.12))
        segs.extend(_polyline_segs(4, [ckp_2, (ckp_2[0], 11.0), (ckp_3[0], 11.0), ckp_3], 0.12))
        segs.extend(_polyline_segs(5, [ckn_1, (34.3, ckn_1[1]), (34.3, 25.3), (ckn_2[0], 25.3), ckn_2], 0.12))
        segs.extend(_polyline_segs(5, [ckn_2, (ckn_2[0], 11.3), (ckn_3[0], 11.3), ckn_3], 0.12))
        segs.extend(_polyline_segs(6, [a0_1, (43.0, a0_1[1]), (43.0, 28.0), (a0_2[0], 28.0), a0_2], 0.14))
        segs.extend(_polyline_segs(6, [a0_2, (a0_2[0], 6.0), (a0_3[0], 6.0), a0_3], 0.14))
    else:
        # Star topology with asymmetric spokes from central hub H
        hp, hn, ha0 = (37.0, 12.0), (37.3, 12.3), (44.0, 6.0)
        segs.extend(_polyline_segs(4, [ckp_1, (37.0, ckp_1[1]), hp], 0.12))
        segs.extend(_polyline_segs(4, [hp, (ckp_2[0], 12.0), ckp_2], 0.12))
        segs.extend(_polyline_segs(4, [hp, (ckp_3[0], 12.0), ckp_3], 0.12))
        segs.extend(_polyline_segs(5, [ckn_1, (37.3, ckn_1[1]), hn], 0.12))
        segs.extend(_polyline_segs(5, [hn, (ckn_2[0], 12.3), ckn_2], 0.12))
        segs.extend(_polyline_segs(5, [hn, (ckn_3[0], 12.3), ckn_3], 0.12))
        segs.extend(_polyline_segs(6, [a0_1, (44.0, a0_1[1]), ha0], 0.14))
        segs.extend(_polyline_segs(6, [ha0, (a0_2[0], 6.0), a0_2], 0.14))
        segs.extend(_polyline_segs(6, [ha0, (a0_3[0], 6.0), a0_3], 0.14))

    init_sol = RoutingSolution(routed_net_ids={4, 5, 6}, segments=segs)
    tuned_sol, report = tune_routing_solution(board, init_sol, cfg, max_meander_amplitude_mm=5.5)
    assert report.topology_mode == topo_mode
    assert report.starved_nets == []
    assert report.passed, f"{topo_mode} failed checks: {[c for c in report.checks if not c.passed]}"

    out_pcb = tmp_path / f"tuned_{topo_mode}.kicad_pcb"
    write_kicad_pcb(base_pcb, out_pcb, tuned_sol)
    audit = audit_kicad_pcb(out_pcb, cfg)
    assert audit.stub_violations == []
    assert all(sc.passed for sc in audit.skew_checks)

