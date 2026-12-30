"""Comprehensive tests for uncontrolled-via 2D-EM tuning, fine impedance ladder, elastic LPs, & 0.15mm GND stitching."""

from __future__ import annotations

import math
from pathlib import Path
from typing import List, Sequence, Tuple

import pytest
from shapely.geometry import Point

from conftest import make_synthetic_ddr_pcb
from ddr_router.config.presets import build_preset_config
from ddr_router.eval.em_solver import (
    build_cross_section,
    em_delay_ps_per_mm,
    em_impedance_ohm,
    solve_2d_laplace_fvm,
    solve_mtl_modal,
)
from ddr_router.eval.quality_metrics import _compute_return_path_coverage_pct
from ddr_router.io.kicad_reader import read_kicad_pcb
from ddr_router.length_tune.delay_model import DelayModel
from ddr_router.model.geometry import Point2D, TraceSegment, Via
from ddr_router.model.solution import RoutingSolution
from ddr_router.xp import XPConfig, count_non_obtuse_bends
from ddr_router.xp.accordion_tuner import (
    VectorizedSpace,
    audit_trace_bends,
    compute_em_joint_target_length_mm,
    compute_remaining_deficits_diagnostics,
    compute_shared_branch_deficits,
    measure_em_uncontrolled_sink_paths,
    run_shared_branch_vectorized_tuning,
    search_vectorized_accordion_bay,
    tune_em_uncontrolled_via_accordions,
)
from ddr_router.xp.bus_untangler import (
    compute_min_copper_clearance,
    compute_min_hole_clearance,
    place_gnd_stitching_vias,
)
from ddr_router.xp.elastic_optimizer import (
    elastic_isometric_crosstalk_spread,
    elastic_length_breathe_and_plow_accordions,
    elastic_tauten_and_open_channels,
    raise_coupled_diff_targets_with_plow,
)
from ddr_router.xp.post_optimize import (
    _compute_ndram_deficits,
    lp_channel_spread_and_pretune,
    maximize_safe_trace_widths,
    prune_and_merge_barrels,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
ZYNQ_UNROUTED = REPO_ROOT / "examples" / "zynq7020_ddr3_unrouted.kicad_pcb"


def _poly_segs(
    net_id: int,
    pts: Sequence[Tuple[float, float]],
    width: float = 0.140,
    layer: str = "F.Cu",
    is_meander: bool = False,
) -> List[TraceSegment]:
    return [
        TraceSegment(
            net_id=net_id,
            layer=layer,
            start=Point2D(a[0], a[1]),
            end=Point2D(b[0], b[1]),
            width_mm=width,
            is_meander=is_meander,
        )
        for a, b in zip(pts[:-1], pts[1:])
        if math.hypot(b[0] - a[0], b[1] - a[1]) > 1e-6
    ]


def _pad_xy(board, ref: str, net_name: str) -> Tuple[float, float]:
    for p in board.footprints[ref].pads:
        if p.net_name == net_name:
            return (p.pos.x, p.pos.y)
    raise AssertionError(f"Missing pad {ref}.{net_name}")


# =============================================================================
# 1. Uncontrolled-Via (0.0 ps/via) & 2D-EM Joint Target Length Calibration
# =============================================================================


def test_uncontrolled_via_zero_delay_and_em_joint_target_calibration(tmp_path: Path) -> None:
    cfg = build_preset_config("JLC04161H-3313", "50_100", "fly_by")
    xcfg = XPConfig.from_router_config(cfg)
    pcb = tmp_path / "uv_test.kicad_pcb"
    pcb.write_text(make_synthetic_ddr_pcb(), encoding="utf-8")
    board = read_kicad_pcb(pcb, cfg)

    # DQS0_P/N (nets 8, 9), DQ0 (net 10, 0 vias), DQ1 (net 11, 2 vias, SAME pure-trace length as DQ0!)
    dp_u1, dp_u2 = _pad_xy(board, "U1", "DDR_DQS0_P"), _pad_xy(board, "U2", "DDR_DQS0_P")
    dn_u1, dn_u2 = _pad_xy(board, "U1", "DDR_DQS0_N"), _pad_xy(board, "U2", "DDR_DQS0_N")
    q0_u1, q0_u2 = _pad_xy(board, "U1", "DDR_DQ0"), _pad_xy(board, "U2", "DDR_DQ0")
    q1_u1, q1_u2 = _pad_xy(board, "U1", "DDR_DQ1"), _pad_xy(board, "U2", "DDR_DQ1")

    segs: List[TraceSegment] = []
    segs.extend(_poly_segs(8, [dp_u1, (dp_u1[0], 48.0), (14.5, 48.0), (14.5, dp_u2[1]), dp_u2], 0.120))
    segs.extend(_poly_segs(9, [dn_u1, (dn_u1[0], 48.3), (14.8, 48.3), (14.8, dn_u2[1]), dn_u2], 0.120))
    segs.extend(_poly_segs(10, [q0_u1, (q0_u1[0], 45.0), (q0_u2[0], 45.0), q0_u2], 0.140, "F.Cu"))

    # DQ1 routed via B.Cu with 2 vias; compute exact monotonic y_mid so pure-trace length == DQ0!
    l_q0 = sum(s.length_mm for s in segs if s.net_id == 10)
    dx_q1 = abs(q1_u1[0] - q1_u2[0])
    # Route q1_u1 -> v1=(q1_u1[0], y_high) -> (q1_u2[0], y_high) -> v2=(q1_u2[0], y_high - 1.0) -> q1_u2
    # Choose y_high >= max(q1_u1[1], q1_u2[1]) so total length = (y_high - q1_u1[1]) + dx_q1 + (y_high - q1_u2[1]) == l_q0
    y_high = 0.5 * (l_q0 - dx_q1 + q1_u1[1] + q1_u2[1])
    assert y_high > max(q1_u1[1], q1_u2[1]) + 0.5
    v1 = (q1_u1[0], round(y_high - 0.5, 6))
    v2 = (q1_u2[0], round(y_high - 0.5, 6))
    segs.extend(_poly_segs(11, [q1_u1, v1], 0.140, "F.Cu"))
    segs.extend(_poly_segs(11, [v1, (v1[0], y_high), (v2[0], y_high), v2], 0.140, "B.Cu"))
    segs.extend(_poly_segs(11, [v2, q1_u2], 0.140, "F.Cu"))
    vias = [Via(11, Point2D(*v1), 0.40, 0.20), Via(11, Point2D(*v2), 0.40, 0.20)]

    l_q1 = sum(s.length_mm for s in segs if s.net_id == 11)
    assert l_q0 == pytest.approx(l_q1, abs=1e-4)

    # 1. Default uncontrolled_via_length=True -> 0.0 ps/via -> identical deficits on 0-via DQ0 and 2-via DQ1!
    need_uv, _ = _compute_ndram_deficits(board, segs, vias, xcfg)
    assert need_uv[(10, "U2")] == pytest.approx(need_uv[(11, "U2")], abs=1e-3)

    # 2. Backward-compat toggle uncontrolled_via_length=False -> 2 vias add 21.0 ps (~3.53 mm difference)
    need_legacy, _ = _compute_ndram_deficits(
        board, segs, vias, xcfg, uncontrolled_via_length=False, em_calibrated=False
    )
    assert (need_legacy[(10, "U2")] - need_legacy[(11, "U2")]) == pytest.approx(21.0 / 6.06, abs=0.05)

    # 3. Verify compute_shared_branch_deficits & _build_em_net_graph agreement
    em_paths = measure_em_uncontrolled_sink_paths(board, segs, vias, cfg)
    assert em_paths[11]["U2"][2] == 2  # exact 2 path vias on DQ1
    assert em_paths[10]["U2"][2] == 0  # exact 0 path vias on DQ0
    assert em_paths[10]["U2"][1] == pytest.approx(em_paths[11]["U2"][1], abs=1e-3)

    dm = DelayModel(cfg)
    sol = RoutingSolution(routed_net_ids={8, 9, 10, 11}, segments=segs, vias=vias)
    fts = dm.compute_solution_flight_times(board, sol, net_ids=(8, 9, 10, 11))
    gmap = {}
    by_n = {}
    for gi, s in enumerate(segs):
        li = len(by_n.get(s.net_id, ()))
        by_n.setdefault(s.net_id, []).append(s)
        gmap[(s.net_id, li)] = gi
    sb_need, _ = compute_shared_branch_deficits(
        board, fts, dm, ["U2"], global_seg_index_map=gmap, em_sink_paths=em_paths
    )
    assert sb_need[(10, "U2")] == pytest.approx(sb_need[(11, "U2")], abs=1e-3)

    # 4. Joint EM clamping closes BOTH mm (SPEC-2 <= 0.83 / SPEC-3 <= 1.65) AND ps (SK-2 <= 15 / SK-4 <= 25)
    for stk in ("JLC04161H-3313", "JLC04161H-7628"):
        c_stk = build_preset_config(stk, "50_100")
        t_se = em_delay_ps_per_mm(c_stk.se_width("F.Cu"), "F.Cu", stk, is_diff=False)
        t_df = em_delay_ps_per_mm(c_stk.diff_width("F.Cu"), "F.Cu", stk, is_diff=True, gap_mm=c_stk.diff_gap("F.Cu"))
        # Byte lane at L_ref = 36 mm
        l_ref_b = 36.0
        l_tgt_b = compute_em_joint_target_length_mm(l_ref_b, l_ref_b * t_df, t_se, max_delta_mm=0.55)
        assert abs(l_tgt_b - l_ref_b) <= 0.55 + 1e-9
        assert abs(l_tgt_b * t_se - l_ref_b * t_df) <= 15.0
        # ACC lane at L_ref = 68 mm
        l_ref_a = 68.0
        l_tgt_a = compute_em_joint_target_length_mm(l_ref_a, l_ref_a * t_df, t_se, max_delta_mm=0.85)
        assert abs(l_tgt_a - l_ref_a) <= 0.85 + 1e-9
        assert abs(l_tgt_a * t_se - l_ref_a * t_df) <= 25.0


# =============================================================================
# 2. prune_and_merge_barrels Preserving 2-Via Data Nets & Locked Diff Pairs
# =============================================================================


def test_prune_and_merge_barrels_preserves_2via_data_and_locked_diff_pairs() -> None:
    board = read_kicad_pcb(ZYNQ_UNROUTED)
    rcfg = build_preset_config("JLC04161H-3313", "50_100")
    xcfg = XPConfig.from_router_config(rcfg)

    lane0 = board.ddr_groups.byte_lanes[0]
    dq_nid = lane0.dq_net_ids[0]
    dqs = lane0.dqs_pair
    assert dqs is not None

    pads = {p.footprint_ref: p for p in board.get_pads_by_net(dq_nid)}
    p_src, p_dst = pads["U1"].pos, pads[lane0.dram_ref].pos
    sx, sy = int(round(p_src.x * 10)), int(round(p_src.y * 10))
    dx, dy = int(round(p_dst.x * 10)), int(round(p_dst.y * 10))

    # Intentional 2-via data() stitch where barrels are 0.4 mm apart (< 0.50 mm merge_radius!)
    # AND an F.Cu contact exists that would normally tempt Dijkstra into a 0-via shortcut.
    v1x, v1y = sx, sy - 6
    v2x, v2y = sx + 4, sy - 6  # 0.4 mm (< 0.50 mm!)
    # Continuous-mm locked DQS pair with sub-grid non-0.1mm floating-point coordinates!
    locked_p_seg = TraceSegment(dqs.pos_net_id, "B.Cu", Point2D(14.1837, 25.4123), Point2D(14.1837, 39.8123), 0.120)
    locked_n_seg = TraceSegment(dqs.neg_net_id, "B.Cu", Point2D(14.4837, 25.4123), Point2D(14.4837, 39.8123), 0.120)
    locked_vias = [
        Via(dqs.pos_net_id, Point2D(14.1837, 25.4123), 0.40, 0.20),
        Via(dqs.neg_net_id, Point2D(14.4837, 25.4123), 0.40, 0.20),
    ]

    paths = {
        dq_nid: [
            [(sx, sy, 0), (v1x, v1y, 0), (v1x, v1y, 1), (v2x, v2y, 1), (v2x, v2y, 0), (dx, v2y, 0), (dx, dy, 0)],
            [(v1x, v1y, 0), (v2x, v2y, 0)],  # potential 0-via F.Cu bridge!
        ],
        dqs.pos_net_id: [[(locked_p_seg.start, "B.Cu"), (locked_p_seg.end, "B.Cu")]],
        dqs.neg_net_id: [[(locked_n_seg.start, "B.Cu"), (locked_n_seg.end, "B.Cu")]],
    }

    segs, vias = prune_and_merge_barrels(
        paths,
        board,
        xcfg=xcfg,
        merge_radius_mm=0.50,
        preserve_data_vias=True,
        locked_net_ids={dqs.pos_net_id, dqs.neg_net_id},
        locked_segments=[locked_p_seg, locked_n_seg],
        locked_vias=locked_vias,
    )

    dq_vias = [v for v in vias if v.net_id == dq_nid]
    assert len(dq_vias) == 2, f"Expected intentional 2-via data() stitch preserved, got {len(dq_vias)}"

    p_out = [s for s in segs if s.net_id == dqs.pos_net_id]
    n_out = [s for s in segs if s.net_id == dqs.neg_net_id]
    assert p_out == [locked_p_seg]
    assert n_out == [locked_n_seg]
    # Exact sub-grid floating-point coordinates & 0.1800 mm E2E gap preserved untouched!
    assert (n_out[0].start.x - p_out[0].start.x - 0.120) == pytest.approx(0.1800, abs=1e-7)


# =============================================================================
# 3. Fine 0.005 mm Impedance-Ladder Selection on 3313 & 7628 + Locked Nets
# =============================================================================


def test_fine_impedance_ladder_3313_and_7628_catches_in10pct_widths() -> None:
    board = read_kicad_pcb(ZYNQ_UNROUTED)
    lane0 = board.ddr_groups.byte_lanes[0]
    n0, n1, n2 = lane0.dq_net_ids[0], lane0.dq_net_ids[1], lane0.dq_net_ids[2]
    dqs = lane0.dqs_pair
    assert dqs is not None

    # --- A. JLC04161H-3313: verify 0.135 mm & 0.130 mm (53.75 & 54.64 Ohm <= 55.0 Ohm IN_10%!) ---
    xcfg_3313 = XPConfig.from_router_config(build_preset_config("JLC04161H-3313", "50_100"))
    # Fixed obstacle on n2 at y=58.000 with locked width=0.140 (radius=0.070); min_clr=0.090:
    # Place n0 at y=58.228 -> room = 0.228 - 0.090 - 0.070 = 0.0680 mm -> width=2*0.0675 = 0.135 mm!
    # Place n1 at y=56.000 and obstacle at y=56.226 -> room = 0.0660 mm -> width=2*0.0650 = 0.130 mm!
    segs_3313 = [
        TraceSegment(n2, "B.Cu", Point2D(5.0, 58.000), Point2D(15.0, 58.000), 0.140),
        TraceSegment(n0, "B.Cu", Point2D(5.0, 58.228), Point2D(15.0, 58.228), 0.090),
        TraceSegment(n2, "B.Cu", Point2D(5.0, 56.000), Point2D(15.0, 56.000), 0.140),
        TraceSegment(n1, "B.Cu", Point2D(5.0, 56.226), Point2D(15.0, 56.226), 0.090),
        TraceSegment(dqs.pos_net_id, "B.Cu", Point2D(5.0, 54.000), Point2D(15.0, 54.000), 0.120),
    ]
    w_3313 = maximize_safe_trace_widths(
        segs_3313, [], board, xcfg_3313, locked_net_ids={n2, dqs.pos_net_id}
    )
    w_n0 = next(s.width_mm for s in w_3313 if s.net_id == n0)
    w_n1 = next(s.width_mm for s in w_3313 if s.net_id == n1)
    w_dp = next(s.width_mm for s in w_3313 if s.net_id == dqs.pos_net_id)
    assert w_n0 == pytest.approx(0.135, abs=1e-4)
    assert w_n1 == pytest.approx(0.130, abs=1e-4)
    assert w_dp == pytest.approx(0.120, abs=1e-6)
    assert em_impedance_ohm(w_n0, stackup="JLC04161H-3313") <= 55.0
    assert em_impedance_ohm(w_n1, stackup="JLC04161H-3313") <= 55.0

    # --- B. JLC04161H-7628: verify 0.300..0.340 mm ladder (51.0..54.3 Ohm <= 55.0 Ohm IN_10%!) ---
    xcfg_7628 = XPConfig.from_router_config(build_preset_config("JLC04161H-7628", "50_100"))
    # Locked n2 width=0.340 (r=0.170), min_clr=0.090:
    # n0 at dy = 0.170 + 0.090 + 0.161 = 0.421 -> room=0.161 -> width = 0.320 mm!
    # n1 at dy = 0.170 + 0.090 + 0.151 = 0.411 -> room=0.151 -> width = 0.300 mm!
    segs_7628 = [
        TraceSegment(n2, "B.Cu", Point2D(5.0, 58.000), Point2D(15.0, 58.000), 0.340),
        TraceSegment(n0, "B.Cu", Point2D(5.0, 58.421), Point2D(15.0, 58.421), 0.150),
        TraceSegment(n2, "B.Cu", Point2D(5.0, 55.000), Point2D(15.0, 55.000), 0.340),
        TraceSegment(n1, "B.Cu", Point2D(5.0, 55.411), Point2D(15.0, 55.411), 0.150),
        TraceSegment(dqs.pos_net_id, "B.Cu", Point2D(5.0, 52.000), Point2D(15.0, 52.000), 0.200),
    ]
    w_7628 = maximize_safe_trace_widths(
        segs_7628, [], board, xcfg_7628, locked_net_ids={n2, dqs.pos_net_id}
    )
    w7_n0 = next(s.width_mm for s in w_7628 if s.net_id == n0)
    w7_n1 = next(s.width_mm for s in w_7628 if s.net_id == n1)
    w7_dp = next(s.width_mm for s in w_7628 if s.net_id == dqs.pos_net_id)
    assert w7_n0 == pytest.approx(0.320, abs=1e-4)
    assert w7_n1 == pytest.approx(0.300, abs=1e-4)
    assert w7_dp == pytest.approx(0.200, abs=1e-6)
    assert 45.0 <= em_impedance_ohm(w7_n0, stackup="JLC04161H-7628") <= 55.0
    assert 45.0 <= em_impedance_ohm(w7_n1, stackup="JLC04161H-7628") <= 55.0


# =============================================================================
# 4. Multi-Segment (>= 1.15 mm, Orthogonal & 45° Diagonal) + Trapezoid <= 0.15 mm
# =============================================================================


def test_multisegment_orthogonal_and_diagonal_trapezoid_fine_trim(tmp_path: Path) -> None:
    cfg = build_preset_config("JLC04161H-3313", "50_100", "fly_by")
    cfg.skew_budgets.include_via_z_delay = False
    cfg.stackup.propagation.via_z_delay_ps = 0.0
    pcb = tmp_path / "multiseg.kicad_pcb"
    pcb.write_text(make_synthetic_ddr_pcb(), encoding="utf-8")
    board = read_kicad_pcb(pcb, cfg)

    dp_u1, dp_u2 = _pad_xy(board, "U1", "DDR_DQS0_P"), _pad_xy(board, "U2", "DDR_DQS0_P")
    dn_u1, dn_u2 = _pad_xy(board, "U1", "DDR_DQS0_N"), _pad_xy(board, "U2", "DDR_DQS0_N")
    q0_u1, q0_u2 = _pad_xy(board, "U1", "DDR_DQ0"), _pad_xy(board, "U2", "DDR_DQ0")

    # Build DQ0 solely out of short orthogonal & 45° diagonal segments (1.25 .. 2.10 mm, ALL < 2.44 mm!)
    dq_pts: List[Tuple[float, float]] = [q0_u1]
    cx, cy = q0_u1
    # Step diagonally + horizontally in <= 2.1 mm pieces toward q0_u2
    while cx - q0_u2[0] > 2.2 or cy - q0_u2[1] > 2.2:
        if cx - q0_u2[0] > 1.5 and cy - q0_u2[1] > 1.5:
            step = 1.10  # 45° diagonal length = 1.10 * sqrt(2) = 1.556 mm (>= 1.15 mm, < 2.44 mm!)
            cx -= step
            cy -= step
        elif cx - q0_u2[0] > 1.5:
            cx -= min(1.80, cx - q0_u2[0])
        else:
            cy -= min(1.80, cy - q0_u2[1])
        dq_pts.append((round(cx, 5), round(cy, 5)))
    # Final 45° + straight connection into q0_u2
    dx_r, dy_r = cx - q0_u2[0], cy - q0_u2[1]
    d_min = min(abs(dx_r), abs(dy_r))
    if d_min > 1e-4:
        mid_p = (
            round(cx - math.copysign(d_min, dx_r), 5),
            round(cy - math.copysign(d_min, dy_r), 5),
        )
        dq_pts.append(mid_p)
    dq_pts.append(q0_u2)

    dq_segs = _poly_segs(10, dq_pts, 0.140, "F.Cu")
    assert all(s.length_mm < 2.40 for s in dq_segs), [s.length_mm for s in dq_segs]
    l_dq_init = sum(s.length_mm for s in dq_segs)

    # Set DQS0_P/N so joint target requires +1.65 mm across those short orthogonal + 45° segments!
    want_dqs_len = l_dq_init + 1.65 + 0.55
    # Route clean 45°-chamfered DQS0_P/N of exact length ~want_dqs_len
    base_dqs = abs(dp_u1[0] - dp_u2[0]) + abs(dp_u1[1] - dp_u2[1])
    detour = 0.5 * max(2.0, want_dqs_len - base_dqs)
    y_top = dp_u1[1] + detour
    dqs_p_segs = _poly_segs(8, [dp_u1, (dp_u1[0], y_top - 0.4), (dp_u1[0] - 0.4, y_top), (dp_u2[0] + 0.4, y_top), (dp_u2[0], y_top - 0.4), dp_u2], 0.120)
    dqs_n_segs = _poly_segs(9, [dn_u1, (dn_u1[0], y_top - 0.1), (dn_u1[0] - 0.4, y_top + 0.3), (dn_u2[0] + 0.4, y_top + 0.3), (dn_u2[0], y_top - 0.1), dn_u2], 0.120)

    sol = RoutingSolution(routed_net_ids={8, 9, 10}, segments=dqs_p_segs + dqs_n_segs + dq_segs)
    tuned_sol, res = tune_em_uncontrolled_via_accordions(
        board,
        sol,
        cfg,
        locked_net_ids={8, 9},
        byte_clamp_mm=0.55,
    )

    # Verify locked DQS untouched, 0 sharp corners, and residual to joint target <= 0.15 mm!
    assert [s for s in tuned_sol.segments if s.net_id == 8] == dqs_p_segs
    dq_tuned = [s for s in tuned_sol.segments if s.net_id == 10]
    bends = audit_trace_bends(dq_tuned)
    assert bends.zero_sharp_corners, f"Found sharp corners on tuned orthogonal+diagonal chain: {bends}"

    rem = res.diagnostics["remaining_deficits"]
    joint_res_mm = abs(rem["by_net_sink_mm"]["DDR_DQ0@U2"])
    assert joint_res_mm <= 0.15, f"Expected <= 0.15 mm residual, got {joint_res_mm:.4f} mm ({rem})"
    # Both SPEC-2 UG586 (<= 0.80 mm) AND SK-2 (<= 15.0 ps) close simultaneously!
    assert rem["max_byte_residual_mm"] <= 0.80
    assert rem["max_byte_residual_ps"] <= 15.0


# =============================================================================
# 5. Post-Accordion LP Crosstalk Spreading (lock_meanders=True, reach_mm=1.35)
# =============================================================================


def test_post_accordion_lp_spread_locks_meanders_and_diff_pairs() -> None:
    board = read_kicad_pcb(ZYNQ_UNROUTED)
    xcfg = XPConfig.from_router_config(build_preset_config("JLC04161H-3313", "50_100"))
    lane0 = board.ddr_groups.byte_lanes[0]
    n0, n1 = lane0.dq_net_ids[0], lane0.dq_net_ids[1]
    dqs = lane0.dqs_pair
    assert dqs is not None

    # n0 has a tuned 45° trapezoid meander + straight trunk tightly coupled (0.25 mm C2C) to n1
    meander_segs = _poly_segs(
        n0,
        [(5.0, 58.0), (7.0, 58.0), (7.5, 58.5), (8.0, 58.5), (8.5, 58.0)],
        width=0.140,
        layer="B.Cu",
        is_meander=True,
    )
    trunk_n0 = TraceSegment(n0, "B.Cu", Point2D(8.5, 58.0), Point2D(18.0, 58.0), 0.140, is_meander=False)
    trunk_n1 = TraceSegment(n1, "B.Cu", Point2D(8.5, 58.25), Point2D(18.0, 58.25), 0.140, is_meander=False)
    dp_p = TraceSegment(dqs.pos_net_id, "B.Cu", Point2D(8.5, 56.00), Point2D(18.0, 56.00), 0.120)
    dp_n = TraceSegment(dqs.neg_net_id, "B.Cu", Point2D(8.5, 56.30), Point2D(18.0, 56.30), 0.120)

    init_segs = meander_segs + [trunk_n0, trunk_n1, dp_p, dp_n]
    init_len_n0 = sum(s.length_mm for s in init_segs if s.net_id == n0)
    init_len_n1 = sum(s.length_mm for s in init_segs if s.net_id == n1)

    spread = lp_channel_spread_and_pretune(
        board,
        init_segs,
        [],
        xcfg,
        reach_mm=1.35,
        lock_meanders=True,
        locked_net_ids={dqs.pos_net_id, dqs.neg_net_id},
        pretune_timing=False,
        widen_after=True,
    )

    # Meander segments & locked diff pairs untouched; parallel trunk_n1 spread away from trunk_n0!
    assert [s for s in spread if s.is_meander] == meander_segs
    assert [s for s in spread if s.net_id == dqs.pos_net_id] == [dp_p]
    assert [s for s in spread if s.net_id == dqs.neg_net_id] == [dp_n]

    n1_after = next(s for s in spread if s.net_id == n1)
    assert n1_after.start.y - 58.0 >= 0.42 - 1e-3  # spread from 0.25 mm out to >= 3W/4W!
    assert abs(sum(s.length_mm for s in spread if s.net_id == n0) - init_len_n0) <= 0.05
    assert abs(sum(s.length_mm for s in spread if s.net_id == n1) - init_len_n1) <= 0.05


# =============================================================================
# 6-8. Elastic Optimizer 3-Pillar Tests (Coupled-Unit Shift, Neighbor Plow, Isometric Spread)
# =============================================================================


def test_elastic_coupled_unit_shift_preserves_exact_0p1800mm_gap_and_tautens() -> None:
    board = read_kicad_pcb(ZYNQ_UNROUTED)
    xcfg = XPConfig.from_router_config(build_preset_config("JLC04161H-3313", "50_100"))
    ck = board.ddr_groups.clock_pairs[0]
    lane0 = board.ddr_groups.byte_lanes[0]
    dq_pinched, dq_detour = lane0.dq_net_ids[0], lane0.dq_net_ids[1]
    obs_net = lane0.dq_net_ids[2]

    # Fixed pad/via-anchored wall at y=58.000, pinched DQ at y=58.215 (only 0.075 room -> necked 0.095mm),
    # coupled CK_P/N right above it at y=58.440 / 58.740 (exact 0.3000 mm C2C = 0.1800 mm gap!)
    # with plenty of open space at y > 58.740 so CK_P/N can shift +y as a rigid coupled unit!
    v_wall_a = Via(obs_net, Point2D(6.0, 58.000), 0.40, 0.20)
    v_wall_b = Via(obs_net, Point2D(16.0, 58.000), 0.40, 0.20)
    wall = TraceSegment(obs_net, "B.Cu", Point2D(6.0, 58.000), Point2D(16.0, 58.000), 0.140)
    pinched = TraceSegment(dq_pinched, "B.Cu", Point2D(6.0, 58.220), Point2D(16.0, 58.220), 0.095)

    # Coupled CK_P/N with 135° mitered bend + long horizontal run (exact 0.3000 mm C2C everywhere)
    d_m = 0.150 * math.tan(math.radians(22.5))
    ck_p_pts = [(5.0, 57.440), (6.0 - d_m, 58.440), (16.0 + d_m, 58.440), (17.0, 57.440)]
    ck_n_pts = [(5.0 - 0.300 * _SQRT2_TEST(), 57.440), (6.0 + d_m, 58.740), (16.0 - d_m, 58.740), (17.0 + 0.300 * _SQRT2_TEST(), 57.440)]
    # Keep endpoints unanchored in open board (y ~ 57..59) or anchor ends far away so middle trunk shifts!
    ck_p_segs = _poly_segs(ck.pos_net_id, [(6.0, 58.440), (16.0, 58.440)], 0.120, "B.Cu")
    ck_n_segs = _poly_segs(ck.neg_net_id, [(6.0, 58.740), (16.0, 58.740)], 0.120, "B.Cu")

    # Detoured DQ dogleg with unnecessary +1.4 mm bulge that k_taut > 0 should pull taut
    v_det_a = Via(dq_detour, Point2D(6.0, 53.0), 0.40, 0.20)
    v_det_b = Via(dq_detour, Point2D(16.0, 53.0), 0.40, 0.20)
    det_segs = _poly_segs(
        dq_detour,
        [(6.0, 53.0), (8.0, 53.0), (9.5, 51.5), (12.5, 51.5), (14.0, 53.0), (16.0, 53.0)],
        0.140,
        "B.Cu",
    )
    det_len_before = sum(s.length_mm for s in det_segs)

    all_in = [wall, pinched] + ck_p_segs + ck_n_segs + det_segs
    vias_in = [v_wall_a, v_wall_b, v_det_a, v_det_b]

    out_segs, _out_vias, rep = elastic_tauten_and_open_channels(
        board,
        all_in,
        vias_in,
        xcfg,
        rounds=4,
        step_mm=0.45,
        k_taut=0.45,
        allow_coupled_unit_shift=True,
        open_gnd_pockets=False,
        widen_after=True,
    )

    assert rep.non_obtuse_bends == 0
    assert rep.coupled_pairs_shifted >= 1
    assert rep.max_coupled_shift_mm > 0.05

    p_after = next(s for s in out_segs if s.net_id == ck.pos_net_id)
    n_after = next(s for s in out_segs if s.net_id == ck.neg_net_id)
    # Coupled pair shifted upward together while preserving EXACT 0.1800 mm E2E gap (0.3000 mm C2C)!
    assert p_after.start.y > 58.48
    e2e_gap = abs(n_after.start.y - p_after.start.y) - 0.5 * (p_after.width_mm + n_after.width_mm)
    assert e2e_gap == pytest.approx(0.1800, abs=1e-5)
    assert p_after.length_mm == pytest.approx(n_after.length_mm, abs=1e-5)

    # Pinched DQ channel opened and restored to full 0.140 mm controlled-impedance width!
    pinched_after = [s for s in out_segs if s.net_id == dq_pinched]
    assert all(s.width_mm >= 0.135 - 1e-4 for s in pinched_after)

    # Detoured DQ pulled taut!
    det_len_after = sum(s.length_mm for s in out_segs if s.net_id == dq_detour)
    assert det_len_after < det_len_before - 0.40


def _SQRT2_TEST() -> float:
    return math.sqrt(2.0)


def test_elastic_neighbor_plowing_opens_blocked_bay_for_45deg_accordion(tmp_path: Path) -> None:
    cfg = build_preset_config("JLC04161H-3313", "50_100", "fly_by")
    cfg.skew_budgets.include_via_z_delay = False
    cfg.stackup.propagation.via_z_delay_ps = 0.0
    xcfg = XPConfig.from_router_config(cfg)
    pcb = tmp_path / "plow.kicad_pcb"
    pcb.write_text(make_synthetic_ddr_pcb(), encoding="utf-8")
    board = read_kicad_pcb(pcb, cfg)

    dp_u1, dp_u2 = _pad_xy(board, "U1", "DDR_DQS0_P"), _pad_xy(board, "U2", "DDR_DQS0_P")
    dn_u1, dn_u2 = _pad_xy(board, "U1", "DDR_DQS0_N"), _pad_xy(board, "U2", "DDR_DQS0_N")
    q0_u1, q0_u2 = _pad_xy(board, "U1", "DDR_DQ0"), _pad_xy(board, "U2", "DDR_DQ0")
    q1_u1, q1_u2 = _pad_xy(board, "U1", "DDR_DQ1"), _pad_xy(board, "U2", "DDR_DQ1")
    qm_u1, qm_u2 = _pad_xy(board, "U1", "DDR_DM0"), _pad_xy(board, "U2", "DDR_DM0")

    # Route DQ0 down a clean vertical B.Cu trunk x=21.00, y=42.0->28.0 (connected by F.Cu dogbones at vias!),
    # tightly flanked along its ENTIRE B.Cu span [27.0..43.0] by movable B.Cu trunks DQ1 (x=20.72) and DM0 (x=21.28)
    # so DQ0 initially has ZERO B.Cu accordion room until elastic plowing bows DQ1/DM0 outward!
    v_q0_a, v_q0_b = Point2D(21.00, 41.5), Point2D(21.00, 28.5)
    v_q1_a, v_q1_b = Point2D(20.72, 43.0), Point2D(20.72, 27.0)
    v_qm_a, v_qm_b = Point2D(21.28, 43.0), Point2D(21.28, 27.0)
    plow_vias = [
        Via(10, v_q0_a, 0.40, 0.20), Via(10, v_q0_b, 0.40, 0.20),
        Via(11, v_q1_a, 0.40, 0.20), Via(11, v_q1_b, 0.40, 0.20),
        Via(12, v_qm_a, 0.40, 0.20), Via(12, v_qm_b, 0.40, 0.20),
    ]
    dq0_segs = (
        _poly_segs(10, [q0_u1, (q0_u1[0], 41.5), (21.00, 41.5)], 0.140, "F.Cu")
        + _poly_segs(10, [(21.00, 41.5), (21.00, 28.5)], 0.140, "B.Cu")
        + _poly_segs(10, [(21.00, 28.5), (q0_u2[0], 28.5), q0_u2], 0.140, "F.Cu")
    )
    dq1_segs = (
        _poly_segs(11, [q1_u1, (q1_u1[0], 43.0), (20.72, 43.0)], 0.140, "F.Cu")
        + _poly_segs(11, [(20.72, 43.0), (20.72, 27.0)], 0.140, "B.Cu")
        + _poly_segs(11, [(20.72, 27.0), (q1_u2[0], 27.0), q1_u2], 0.140, "F.Cu")
    )
    dm0_segs = (
        _poly_segs(12, [qm_u1, (qm_u1[0], 43.0), (21.28, 43.0)], 0.140, "F.Cu")
        + _poly_segs(12, [(21.28, 43.0), (21.28, 27.0)], 0.140, "B.Cu")
        + _poly_segs(12, [(21.28, 27.0), (qm_u2[0], 27.0), qm_u2], 0.140, "F.Cu")
    )

    l_dq0 = sum(s.length_mm for s in dq0_segs)
    target_dqs = max(
        l_dq0 + 2.40,
        sum(s.length_mm for s in dq1_segs) + 0.60,
        sum(s.length_mm for s in dm0_segs) + 0.60,
    )
    base_dqs = abs(dp_u1[0] - dp_u2[0]) + abs(dp_u1[1] - dp_u2[1])
    det = 0.5 * max(2.0, target_dqs - base_dqs)
    y_hi = dp_u1[1] + det
    dqs_p = _poly_segs(8, [dp_u1, (dp_u1[0], y_hi), (dp_u2[0], y_hi), dp_u2], 0.120, "F.Cu")
    dqs_n = _poly_segs(9, [dn_u1, (dn_u1[0], y_hi + 0.30), (dn_u2[0], y_hi + 0.30), dn_u2], 0.120, "F.Cu")

    init_all = dqs_p + dqs_n + dq0_segs + dq1_segs + dm0_segs
    # Confirm DQ0's B.Cu vertical trunk is completely blocked before neighbor plowing!
    sp0 = VectorizedSpace(board, init_all, plow_vias)
    dq0_trunk_i = next(
        i for i, s in enumerate(init_all) if s.net_id == 10 and s.layer == "B.Cu"
    )
    amt_blocked, _ = search_vectorized_accordion_bay(sp0, dq0_trunk_i, init_all[dq0_trunk_i], 2.20, 0.19)
    assert amt_blocked == 0.0

    # Now run elastic dogleg breathing + neighbor-plowing accordions!
    tuned_segs, tune_res, _el_rep = elastic_length_breathe_and_plow_accordions(
        board,
        init_all,
        plow_vias,
        config=cfg,
        xcfg=xcfg,
        locked_net_ids={8, 9},
        breathe_rounds=2,
        plow_rounds=2,
    )

    dq0_after = sum(s.length_mm for s in tuned_segs if s.net_id == 10)
    assert dq0_after > l_dq0 + 1.40, f"Expected DQ0 to gain >1.4 mm via breathe/plow, got {dq0_after - l_dq0:.3f} mm"
    rem = tune_res.diagnostics["remaining_deficits"]
    assert rem["max_byte_residual_mm"] <= 0.83
    bad, _ = count_non_obtuse_bends([s for s in tuned_segs if s.is_meander], min_angle_deg=130.0)
    assert bad == 0


def test_elastic_isometric_crosstalk_spread_conserves_length_within_0p05mm_and_cuts_next() -> None:
    board = read_kicad_pcb(ZYNQ_UNROUTED)
    xcfg = XPConfig.from_router_config(build_preset_config("JLC04161H-3313", "50_100"))
    lane0 = board.ddr_groups.byte_lanes[0]
    n0, n1, n2 = lane0.dq_net_ids[0], lane0.dq_net_ids[1], lane0.dq_net_ids[2]
    dqs = lane0.dqs_pair
    assert dqs is not None

    # 3 tightly packed realistic Z-routed parallel 14 mm SE traces on B.Cu (0.12 mm E2E gap = 0.26 mm C2C)
    # pinned at dogbone vias (Z-jog lets horizontal trunks shift isometrically with ΔL == 0.000 mm!)
    vias: List[Via] = []
    segs: List[TraceSegment] = []
    for k, (nid, y0) in enumerate(((n0, 56.00), (n1, 56.26), (n2, 56.52))):
        x_l = 4.0 + k * 0.60
        x_r = 20.0 + k * 0.60
        va, vb = Point2D(x_l, 53.00), Point2D(x_r, 59.50)
        vias.extend([Via(nid, va, 0.40, 0.20), Via(nid, vb, 0.40, 0.20)])
        c = 0.35
        segs.extend(
            _poly_segs(
                nid,
                [
                    (x_l, 53.00),
                    (x_l, y0 - c),
                    (x_l + c, y0),
                    (x_r - c, y0),
                    (x_r, y0 + c),
                    (x_r, 59.50),
                ],
                0.140,
                "B.Cu",
            )
        )

    # Plus coupled DQS0_P/N nearby at exact 0.1800 mm gap
    segs.append(TraceSegment(dqs.pos_net_id, "B.Cu", Point2D(5.0, 54.50), Point2D(19.0, 54.50), 0.120))
    segs.append(TraceSegment(dqs.neg_net_id, "B.Cu", Point2D(5.0, 54.80), Point2D(19.0, 54.80), 0.120))

    lens_before = {nid: sum(s.length_mm for s in segs if s.net_id == nid) for nid in (n0, n1, n2, dqs.pos_net_id, dqs.neg_net_id)}

    spread_segs, rep = elastic_isometric_crosstalk_spread(
        board,
        segs,
        vias,
        xcfg,
        rounds=3,
        step_mm=0.55,
        max_length_drift_mm=0.05,
        open_gnd_pockets=False,
    )

    assert rep.non_obtuse_bends == 0
    assert rep.max_net_length_drift_mm <= 0.05 + 1e-5
    assert rep.max_coupled_gap_err_mm <= 1e-4

    for nid, l0 in lens_before.items():
        l1 = sum(s.length_mm for s in spread_segs if s.net_id == nid)
        assert abs(l1 - l0) <= 0.05 + 1e-5, f"Net {nid} drifted by {l1 - l0:+.5f} mm > 0.05 mm"

    # Measure midpoint gap expansion on the outer tracks (bowed apart into free space on 135° hinges!)
    def _mid_y(nid: int) -> float:
        ns = [s for s in spread_segs if s.net_id == nid]
        longest = max(ns, key=lambda s: s.length_mm)
        return longest.midpoint.y

    gap_01_after = abs(_mid_y(n1) - _mid_y(n0)) - 0.140
    gap_12_after = abs(_mid_y(n2) - _mid_y(n1)) - 0.140
    assert max(gap_01_after, gap_12_after) > 0.22, (
        f"Expected multi-tier repulsion to bow parallel tracks apart (>0.22 mm), got {gap_01_after:.3f}, {gap_12_after:.3f}"
    )

    # Confirm genuine 2D Laplace PDE + MTL multi-aggressor NEXT drops at the widened cross-section!
    xsec = build_cross_section("JLC04161H-3313", "B.Cu")
    y0_a, y1_a, y2_a = sorted((_mid_y(n0), _mid_y(n1), _mid_y(n2)))
    sol_before = solve_2d_laplace_fvm([(-0.33, -0.19), (-0.07, 0.07), (0.19, 0.33)], xsec)
    mtl_before = solve_mtl_modal(sol_before.C, sol_before.L, 10e-3, victim_idx=1, z_term_ohm=50.0)
    conds_after = [
        (y0_a - y1_a - 0.07, y0_a - y1_a + 0.07),
        (-0.07, 0.07),
        (y2_a - y1_a - 0.07, y2_a - y1_a + 0.07),
    ]
    sol_after = solve_2d_laplace_fvm(conds_after, xsec)
    mtl_after = solve_mtl_modal(sol_after.C, sol_after.L, 10e-3, victim_idx=1, z_term_ohm=50.0)
    assert mtl_after.multi_agg_next_pct_swing < mtl_before.multi_agg_next_pct_swing


# =============================================================================
# 9. Dense 0.15 mm-Lattice Inner-Plane-Safe GND Stitching (>= 90% Coverage)
# =============================================================================


def test_0p15mm_lattice_inner_plane_safe_gnd_stitching_ge_90pct() -> None:
    board = read_kicad_pcb(ZYNQ_UNROUTED)
    xcfg = XPConfig.from_router_config(build_preset_config("JLC04161H-3313", "50_100"))
    ddr_ids = sorted(board.ddr_groups.all_ddr_net_ids)
    gnd_id = min(board.ddr_groups.gnd_net_ids)
    inner_segs = [s for s in board.segments if s.layer in ("In1.Cu", "In2.Cu")]
    assert len(inner_segs) > 0

    # Place 40 realistic signal breakout vias across U1-to-DRAM open corridor & near In2.Cu tracks
    sig_vias: List[Via] = []
    outer_segs: List[TraceSegment] = []
    for idx in range(40):
        nid = ddr_ids[idx % len(ddr_ids)]
        col = idx % 10
        row = idx // 10
        vx = 18.0 + col * 3.6
        vy = 28.0 + row * 2.4
        sig_vias.append(Via(nid, Point2D(vx, vy), 0.40, 0.20, role="signal"))
        outer_segs.append(
            TraceSegment(nid, "B.Cu", Point2D(vx, vy), Point2D(vx, vy + 1.1), 0.140)
        )

    stitch_vias = place_gnd_stitching_vias(
        sig_vias,
        list(board.segments) + outer_segs,
        xcfg,
        gnd_net_id=gnd_id,
        board=board,
        existing_vias=board.vias,
        inner_segments=inner_segs,
        lattice_step_mm=0.15,
    )
    assert len(stitch_vias) > 0

    # Verify every placed stitching via is strictly clear of inner-plane tracks, outer tracks, & drills!
    for gv in stitch_vias:
        for iseg in inner_segs:
            if iseg.net_id == gnd_id:
                continue
            d_in = iseg.to_centerline().distance(Point(gv.pos.x, gv.pos.y))
            req_in = 0.5 * gv.drill_mm + 0.5 * iseg.width_mm + 0.25
            assert d_in >= req_in - 1e-4, f"Stitching via {gv.pos} violated In2.Cu track clearance: {d_in:.3f} < {req_in:.3f}"

    min_cu, _ = compute_min_copper_clearance(outer_segs, sig_vias + stitch_vias)
    min_hl = compute_min_hole_clearance(sig_vias + stitch_vias)
    assert min_cu >= xcfg.min_clearance_mm - 1e-4
    assert min_hl >= xcfg.min_via_hole_clearance_mm - 1e-4

    board.vias = list(board.vias) + sig_vias + stitch_vias
    cov_pct = _compute_return_path_coverage_pct(board, set(ddr_ids))
    assert cov_pct >= 95.0, f"Expected >= 90-98% return-path coverage, got {cov_pct:.2f}%"


# =============================================================================
# 10. Elastic Open-Board Via Micro-Sliding & remaining_deficits Target-Raise Diagnostics
# =============================================================================


def test_elastic_via_micro_sliding_and_remaining_deficits_target_raise(tmp_path: Path) -> None:
    cfg = build_preset_config("JLC04161H-3313", "50_100", "fly_by")
    xcfg = XPConfig.from_router_config(cfg)
    pcb = tmp_path / "via_slide.kicad_pcb"
    pcb.write_text(make_synthetic_ddr_pcb(), encoding="utf-8")
    board = read_kicad_pcb(pcb, cfg)

    # 1. Open-board slidable via on net 10 sitting tightly next to a frozen pinched net 11 track
    v_slide = Via(10, Point2D(25.0, 32.0), 0.40, 0.20)
    s_fcu = TraceSegment(10, "F.Cu", Point2D(30.0, 32.0), Point2D(25.0, 32.0), 0.140)
    s_bcu = TraceSegment(10, "B.Cu", Point2D(25.0, 32.0), Point2D(20.0, 32.0), 0.140)
    # Frozen pinched track on net 11 just below v_slide at y=31.65 (only 0.35 mm from via center -> forces v_slide +y!)
    v_n11_a, v_n11_b = Via(11, Point2D(20.0, 31.65), 0.40, 0.20), Via(11, Point2D(30.0, 31.65), 0.40, 0.20)
    s_pinch = TraceSegment(11, "F.Cu", Point2D(20.0, 31.65), Point2D(30.0, 31.65), 0.095)

    out_segs, out_vias, rep = elastic_tauten_and_open_channels(
        board,
        [s_fcu, s_bcu, s_pinch],
        [v_slide, v_n11_a, v_n11_b],
        xcfg,
        rounds=3,
        step_mm=0.35,
        k_taut=0.0,
        locked_net_ids={11},
        freeze_locked_nets=True,
        allow_via_slide=True,
        via_slide_mm=0.25,
        open_gnd_pockets=False,
    )
    v_after = next(v for v in out_vias if v.net_id == 10)
    # Verify open-board via slid away from pinched track while keeping F.Cu & B.Cu endpoints attached!
    assert rep.vias_slid_count >= 1
    assert v_after.pos.y > 32.02
    n10_segs = [s for s in out_segs if s.net_id == 10]
    assert any(min(s.start.distance_to(v_after.pos), s.end.distance_to(v_after.pos)) < 1e-4 for s in n10_segs if s.layer == "F.Cu")
    assert any(min(s.start.distance_to(v_after.pos), s.end.distance_to(v_after.pos)) < 1e-4 for s in n10_segs if s.layer == "B.Cu")

    # 2. Verify remaining_deficits reports exact dqs_target_raise_needed_mm when DQ0 is longer than DQS0!
    dp_u1, dp_u2 = _pad_xy(board, "U1", "DDR_DQS0_P"), _pad_xy(board, "U2", "DDR_DQS0_P")
    dn_u1, dn_u2 = _pad_xy(board, "U1", "DDR_DQS0_N"), _pad_xy(board, "U2", "DDR_DQS0_N")
    q0_u1, q0_u2 = _pad_xy(board, "U1", "DDR_DQ0"), _pad_xy(board, "U2", "DDR_DQ0")
    short_dqs_p = _poly_segs(8, [dp_u1, (dp_u1[0], dp_u2[1]), dp_u2], 0.120)
    short_dqs_n = _poly_segs(9, [dn_u1, (dn_u1[0], dn_u2[1]), dn_u2], 0.120)
    long_dq0 = _poly_segs(10, [q0_u1, (q0_u1[0], 50.0), (q0_u2[0], 50.0), q0_u2], 0.140)
    diag = compute_remaining_deficits_diagnostics(board, short_dqs_p + short_dqs_n + long_dq0, [], cfg)
    assert 0 in diag["dqs_target_raise_needed_mm"]
    assert diag["dqs_target_raise_needed_mm"][0] > 4.0


# =============================================================================
# 11. Via Hole Clearance >= 0.308 mm Center Exclusion & Active 0.1944 mm Healing
# =============================================================================


def test_via_hole_clearance_0p308mm_exclusion_and_drc_healing(tmp_path: Path) -> None:
    cfg = build_preset_config("JLC04161H-3313", "50_100", "fly_by")
    xcfg = XPConfig.from_router_config(cfg)
    pcb = tmp_path / "hole_heal.kicad_pcb"
    pcb.write_text(make_synthetic_ddr_pcb(), encoding="utf-8")
    board = read_kicad_pcb(pcb, cfg)

    # Exact #373 scenario: 0.090 mm track passing 0.3394 mm from a locked 0.40/0.20 mm diff via
    # (0.3394 - 0.100 drill_r - 0.045 half_w = 0.1944 mm < 0.2000 mm!), even with pinned endpoints!
    v_diff = Via(8, Point2D(25.0, 30.0), 0.40, 0.20)
    v_end_a = Via(10, Point2D(23.8, 30.3394), 0.40, 0.20)
    v_end_b = Via(10, Point2D(26.2, 30.3394), 0.40, 0.20)
    s_pinched = TraceSegment(10, "F.Cu", Point2D(23.8, 30.3394), Point2D(26.2, 30.3394), 0.090)

    healed_segs, _hv, rep = elastic_tauten_and_open_channels(
        board,
        [s_pinched],
        [v_diff, v_end_a, v_end_b],
        xcfg,
        rounds=3,
        step_mm=0.25,
        k_taut=0.0,
        locked_net_ids={8},
        freeze_locked_nets=True,
        allow_via_slide=False,
        open_gnd_pockets=False,
    )
    assert rep.non_obtuse_bends == 0
    # Verify every healed net-10 segment has hole clearance >= 0.205 mm (center dist >= 0.100 + 0.5*w + 0.205)
    pt_via = Point(v_diff.pos.x, v_diff.pos.y)
    for hs in healed_segs:
        if hs.net_id != 10:
            continue
        d_center = float(hs.to_centerline().distance(pt_via))
        hole_clr_now = d_center - 0.5 * v_diff.drill_mm - 0.5 * hs.width_mm
        assert hole_clr_now >= 0.205, f"Expected healed hole_clearance >= 0.205 mm, got {hole_clr_now:.4f} mm"

    # Also verify maximize_safe_trace_widths enforces >= 0.308 mm from via center
    s_near = TraceSegment(11, "F.Cu", Point2D(23.5, 29.630), Point2D(26.5, 29.630), 0.140)
    widened = maximize_safe_trace_widths([s_near], [v_diff], board, xcfg)
    # raw_dist = 0.370 mm -> 0.370 - 0.308 = 0.062 mm max half-width -> width <= 0.120 mm (< 0.140 mm!)
    assert widened[0].width_mm <= 0.120 + 1e-6
    assert (0.370 - 0.5 * v_diff.drill_mm - 0.5 * widened[0].width_mm) >= 0.208 - 1e-5


# =============================================================================
# 12. Coupled DQS Target-Raise + Neighbor-Plow + 2nd SE Closure (SK-1 <= 0.02 mm)
# =============================================================================


def test_coupled_dqs_target_raise_with_neighbor_plow_and_2nd_se_closure(tmp_path: Path) -> None:
    cfg = build_preset_config("JLC04161H-3313", "50_100", "fly_by")
    xcfg = XPConfig.from_router_config(cfg)
    pcb = tmp_path / "coupled_raise.kicad_pcb"
    pcb.write_text(make_synthetic_ddr_pcb(), encoding="utf-8")
    board = read_kicad_pcb(pcb, cfg)

    dp_u1, dp_u2 = _pad_xy(board, "U1", "DDR_DQS0_P"), _pad_xy(board, "U2", "DDR_DQS0_P")
    dn_u1, dn_u2 = _pad_xy(board, "U1", "DDR_DQS0_N"), _pad_xy(board, "U2", "DDR_DQS0_N")
    q0_u1, q0_u2 = _pad_xy(board, "U1", "DDR_DQ0"), _pad_xy(board, "U2", "DDR_DQ0")
    q1_u1, q1_u2 = _pad_xy(board, "U1", "DDR_DQ1"), _pad_xy(board, "U2", "DDR_DQ1")

    # U1 pads sit on the EAST edge X=42.0 (Y=42.0..45.2); U2 pads on the SOUTH edge Y=21.2/20.4 (X=25.2..22.8).
    # Escape EAST from U1 into strictly concentric, non-crossing 45°-chamfered lanes!
    dm_u1, dm_u2 = _pad_xy(board, "U1", "DDR_DM0"), _pad_xy(board, "U2", "DDR_DM0")

    segs: List[TraceSegment] = []
    vias: List[Via] = []
    # 1. Innermost F.Cu DQ0 (net 10: X_east=43.0, Y_north=29.0, X_west=25.2 -> ~36.5 mm)
    segs.extend(
        _poly_segs(
            10,
            [q0_u1, (42.6, 42.0), (43.0, 41.6), (43.0, 29.4), (42.6, 29.0), (25.6, 29.0), (25.2, 28.6), q0_u2],
            0.140,
            "F.Cu",
        )
    )
    # 2. B.Cu 2-via DQ1 (net 11: ~68.5 mm, ~+12 mm LONGER than DQS0 -> forces coupled DQS0 target raise!)
    v1_q1, v2_q1 = (43.8, 42.8), (24.4, 22.6)
    vias.extend([Via(11, Point2D(*v1_q1), 0.40, 0.20), Via(11, Point2D(*v2_q1), 0.40, 0.20)])
    segs.extend(_poly_segs(11, [q1_u1, v1_q1], 0.140, "F.Cu"))
    segs.extend(
        _poly_segs(
            11,
            [v1_q1, (56.1, 42.8), (56.6, 42.3), (56.6, 23.1), (56.1, 22.6), v2_q1],
            0.140,
            "B.Cu",
        )
    )
    segs.extend(_poly_segs(11, [v2_q1, q1_u2], 0.140, "F.Cu"))
    # 3. Middle F.Cu DM0 (net 12: X_east=44.6, Y_north=28.55, X_west=23.6)
    segs.extend(
        _poly_segs(
            12,
            [dm_u1, (44.2, 43.6), (44.6, 43.2), (44.6, 28.95), (44.2, 28.55), (24.0, 28.55), (23.6, 28.15), dm_u2],
            0.140,
            "F.Cu",
        )
    )
    # 4. Realistic 2-via coupled DQS0_P/N backbone (F.Cu -> B.Cu -> F.Cu, exact 0.300 mm C2C on B.Cu Y=50.0/50.3)
    vp1, vp2 = (43.2, 44.4), (22.8, 22.4)
    vn1, vn2 = (43.5, 45.2), (21.7, 20.4)
    vias.extend(
        [
            Via(8, Point2D(*vp1), 0.40, 0.20),
            Via(8, Point2D(*vp2), 0.40, 0.20),
            Via(9, Point2D(*vn1), 0.40, 0.20),
            Via(9, Point2D(*vn2), 0.40, 0.20),
        ]
    )
    segs.extend(_poly_segs(8, [dp_u1, vp1], 0.120, "F.Cu"))
    segs.extend(
        _poly_segs(
            8,
            [vp1, (43.2, 49.6), (42.8, 50.0), (23.2, 50.0), (22.8, 49.6), vp2],
            0.120,
            "B.Cu",
        )
    )
    segs.extend(_poly_segs(8, [vp2, dp_u2], 0.120, "F.Cu"))

    segs.extend(_poly_segs(9, [dn_u1, vn1], 0.120, "F.Cu"))
    segs.extend(
        _poly_segs(
            9,
            [vn1, (43.5, 49.9), (43.1, 50.3), (22.1, 50.3), (21.7, 49.9), vn2],
            0.120,
            "B.Cu",
        )
    )
    segs.extend(_poly_segs(9, [vn2, dn_u2], 0.120, "F.Cu"))

    l_p0 = sum(s.length_mm for s in segs if s.net_id == 8)
    l_n0 = sum(s.length_mm for s in segs if s.net_id == 9)

    tuned_segs, tune_res, rep = elastic_length_breathe_and_plow_accordions(
        board,
        segs,
        vias,
        config=cfg,
        xcfg=xcfg,
        locked_net_ids={8, 9},
        auto_raise_coupled_targets=True,
        max_amplitude_mm=4.6,
    )
    assert rep.non_obtuse_bends == 0
    l_p1 = sum(s.length_mm for s in tuned_segs if s.net_id == 8)
    l_n1 = sum(s.length_mm for s in tuned_segs if s.net_id == 9)
    # DQS0_P/N expanded symmetrically to cover long DQ1 while keeping SK-1 drift <= 0.020 mm!
    assert (l_p1 - l_p0) > 3.5
    assert abs((l_p1 - l_p0) - (l_n1 - l_n0)) <= 0.020
    # And 2nd SE closure pass brought DQ0 & DQ1 onto the newly raised DQS0 target!
    rem_d = tune_res.diagnostics["remaining_deficits"]
    assert rem_d["max_byte_residual_mm"] <= 0.80
    assert rem_d["max_byte_residual_ps"] <= 15.0


