"""2-Stage 4-Layer Minimum-Area DDR PCB RL Environment (`JLC04161H-3313`).

Implements a fast two-stage evaluation environment coupling continuous 2D SoC-relative DDR
placement synthesis, routing-channel softbox/Steiner planning, and fan-out/routing strategy:

- **Stage-A Fast Placement & Channel Feasibility Surrogate (``< 0.35 s``):**
  Calls ``synthesize_4layer_soc_ddr_placement``, verifies ``courtyard_overlap_mm2 == 0.0``,
  valid ``VREF_DDR`` Steiner trunk routing, optional unrouted KiCad 10 DRC ``error_count == 0``,
  and 4-layer ``analyze_board_channel_heatmap`` corridor capacity ratio ``kappa_4l >= 0.32``.
  Immediately returns a smooth shaped negative surrogate reward when overlapping or choked,
  saving ~90 s of wasted C++ octilinear routing.
- **Stage-B Full 4-Layer Routing + Dual KiCad 10 DRC + Routing-Outline + 2D-Laplace EM Eval:**
  Executes ``run_xp_pipeline`` on ``JLC04161H-3313`` with ``auto_calibrate=False`` and a single
  deterministic seed applying all decoded placement, channel, and fan-out knobs; evaluates
  ``Edge.Cuts`` ``board_area_mm2``, ``alpha_outline_area_mm2``, ``convex_hull_area_mm2``,
  ``aabb_area_mm2``, ``placement_density_pct``, 2D-Laplace ``SE±10%``, ``Diff±10%``,
  ``worst_multi_next_pct``, ``EM_SI``, ``RQ``, ``total_hs_vias``, ``dual_drc_passed``, and
  ``sink_paths_connected``, computing the Area-Minimizing Constrained Reward.
"""

from __future__ import annotations

import inspect
import math
import re
import shutil
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple, Union

import numpy as np

from ..config.schema import RouterConfig
from ..eval.channel_heatmap import analyze_board_channel_heatmap
from ..eval.em_solver import evaluate_em_crosstalk_impedance
from ..eval.placement_density import evaluate_placement_density
from ..eval.quality_metrics import evaluate_routing_quality
from ..eval.routing_density import evaluate_routing_density
from ..eval.types import compute_composite_score_100
from ..io.kicad_reader import read_kicad_pcb
from ..io.sexp_codec import loads_sexp
from ..model.board import BoardModel
from ..rl_dataset.generator import cleanup_kicad_lock_and_prl_files, extract_rl_state_features
from ..rl_dataset.schema import RLStateFeatures
from ..topology import resolve_dram_order
from ..topology.base import resolve_source_ref
from ..verify.xp_gate import BoardProfileName, build_profile_config, detect_board_profile
from ..xp import placement_compactor as _pc_mod
from ..xp.pipeline_v2 import XPPipelineOptions, run_xp_pipeline
from ..xp.post_optimize import verify_sink_paths
from .policy_net import (
    DecodedRL4LayerAction,
    KINTEX7_PLACEMENT_BOUNDS,
    ZYNQ7020_PLACEMENT_BOUNDS,
)

ZYNQ7020_REF_BOARD_AREA_MM2: float = 1849.0
ZYNQ7020_REF_ALPHA_AREA_MM2: float = 1500.0
KINTEX7_REF_BOARD_AREA_MM2: float = 8640.0
KINTEX7_REF_ALPHA_AREA_MM2: float = 3285.0
DEFAULT_MIN_KAPPA_4L: float = 0.32
MAX_BACKSIDE_OVERSHOOT_MM: float = 6.35
_OVERLAP_EPS_MM2: float = 1e-4
_RE_FLOAT_MM2 = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*mm(?:\^2|²|2)", re.IGNORECASE)


def _finite(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val)
    except (TypeError, ValueError):
        return float(default)
    return f if math.isfinite(f) else float(default)


def measure_backside_overshoot_mm(
    pcb_or_board: Union[str, Path, BoardModel],
    *,
    cfg: Optional[RouterConfig] = None,
) -> float:
    """Measure routed DDR copper overshoot past ``max(n_ddr_pad)`` along DRAM->Controller ``\\hat{n}``.

    Prevents pathological backside detours around the empty non-DDR half of a controller BGA.
    """
    if isinstance(pcb_or_board, BoardModel):
        board = pcb_or_board
    else:
        pcb = Path(pcb_or_board)
        if cfg is None:
            _, cfg = detect_profile_and_config(pcb)
        board = read_kicad_pcb(pcb, cfg)

    ctrl_ref = resolve_source_ref(board)
    dram_refs = [r for r in resolve_dram_order(board) if r in board.footprints]
    if ctrl_ref not in board.footprints or not dram_refs:
        return 0.0

    def _ic_xy(ref: str) -> Tuple[float, float]:
        pt = board.bgas[ref].center if ref in board.bgas else board.footprints[ref].pos
        return (float(pt.x), float(pt.y))

    cx, cy = _ic_xy(ctrl_ref)
    d_pts = [_ic_xy(r) for r in dram_refs]
    dcx = sum(p[0] for p in d_pts) / len(d_pts)
    dcy = sum(p[1] for p in d_pts) / len(d_pts)
    vnx, vny = cx - dcx, cy - dcy
    vlen = math.hypot(vnx, vny)
    if len(d_pts) >= 2 and math.hypot(d_pts[-1][0] - d_pts[0][0], d_pts[-1][1] - d_pts[0][1]) > 1e-3:
        tdx = d_pts[-1][0] - d_pts[0][0]
        tdy = d_pts[-1][1] - d_pts[0][1]
        tlen = math.hypot(tdx, tdy)
        stx, sty = tdx / tlen, tdy / tlen
        snx, sny = -sty, stx
        if snx * vnx + sny * vny < 0.0:
            snx, sny = -snx, -sny
    elif vlen > 1e-3:
        snx, sny = vnx / vlen, vny / vlen
    else:
        return 0.0

    ddr_ids = set(board.ddr_groups.all_ddr_net_ids)
    if not ddr_ids:
        from ..eval.routing_density import extract_hs_net_ids

        ddr_ids = set(extract_hs_net_ids(board))
    if not ddr_ids:
        return 0.0

    pad_ns: List[float] = []
    for nid in ddr_ids:
        for p in board.get_pads_by_net(nid):
            pad_ns.append(float(p.pos.x) * snx + float(p.pos.y) * sny)
    if not pad_ns:
        return 0.0
    max_pad_n = max(pad_ns)

    trace_ns: List[float] = [max_pad_n]
    for s in board.segments:
        if s.net_id in ddr_ids:
            trace_ns.append(float(s.start.x) * snx + float(s.start.y) * sny)
            trace_ns.append(float(s.end.x) * snx + float(s.end.y) * sny)
    for v in board.vias:
        if v.net_id in ddr_ids:
            trace_ns.append(float(v.pos.x) * snx + float(v.pos.y) * sny)

    return round(max(0.0, max(trace_ns) - max_pad_n), 4)


def measure_reference_board_anchors(pcb_path: Union[str, Path]) -> Dict[str, float]:
    """Measure exact ``board_area_mm2``, ``alpha_outline_area_mm2``, ``hull``, and ``aabb`` on a reference PCB."""
    p = Path(pcb_path).resolve()
    pd = evaluate_placement_density(p)
    rd = evaluate_routing_density(p, placement=pd)
    return {
        "board_w_mm": round(_finite(pd.board_width_mm), 4),
        "board_h_mm": round(_finite(pd.board_height_mm), 4),
        "board_area_mm2": round(_finite(pd.board_area_mm2), 4),
        "alpha_outline_area_mm2": round(_finite(rd.routing_alpha_area_mm2), 4),
        "convex_hull_area_mm2": round(_finite(rd.routing_hull_area_mm2), 4),
        "aabb_area_mm2": round(_finite(rd.routing_aabb_area_mm2), 4),
        "placement_density_pct": round(_finite(pd.board_placement_density_pct), 4),
        "dram_c2c_pitch_mm": round(_finite(pd.dram_c2c_pitch_mm), 4),
        "ctrl_to_dram_min_gap_mm": round(_finite(pd.ctrl_to_dram_min_gap_mm), 4),
    }


def detect_profile_and_config(
    pcb_path: Union[str, Path],
    *,
    stackup_preset: str = "JLC04161H-3313",
    topology_mode: str = "fly_by",
) -> Tuple[BoardProfileName, RouterConfig]:
    """Auto-detect ``zynq7020_2x_ddr3`` vs ``kintex7_4x_ddr3`` and build matching ``RouterConfig``."""
    raw_ast = loads_sexp(Path(pcb_path).read_text(encoding="utf-8"))
    profile = detect_board_profile(raw_ast)
    eff_stackup = (
        stackup_preset
        if stackup_preset in ("JLC04161H-3313", "JLC04161H-7628")
        else "JLC04161H-3313"
    )
    cfg = build_profile_config(profile, eff_stackup, topology_mode)  # type: ignore[arg-type]
    return profile, cfg


def compute_4layer_channel_kappa(
    pcb_or_board: Union[str, Path, BoardModel],
    *,
    cfg: Optional[RouterConfig] = None,
    stackup: str = "JLC04161H-3313",
    grid_mm: float = 0.42,
) -> Tuple[float, float]:
    """Compute fast 4-layer corridor capacity ratio ``(kappa_4l, p15_free_3w_tracks)``."""
    if isinstance(pcb_or_board, BoardModel):
        board = pcb_or_board
    else:
        pcb = Path(pcb_or_board)
        if cfg is None:
            _, cfg = detect_profile_and_config(pcb, stackup_preset=stackup)
        board = read_kicad_pcb(pcb, cfg)

    n_hs = max(1, len(board.ddr_groups.all_ddr_net_ids))
    n_shared = (
        len(board.ddr_groups.acc_net_ids)
        + len(board.ddr_groups.reset_net_ids)
        + 2 * len(board.ddr_groups.clock_pairs)
    )
    eff_demand = max(float(max(8, n_shared)), 0.38 * float(n_hs))

    hm = analyze_board_channel_heatmap(board, stackup=stackup, grid_mm=grid_mm)
    ctrl_caps = [g.cap_total_3w for g in hm.corridor_gauge_rungs if "DRAM_ROW" in g.corridor_id]
    dram_caps = [g.cap_total_3w for g in hm.corridor_gauge_rungs if "DRAM_ROW" not in g.corridor_id]

    bottlenecks: List[float] = []
    if ctrl_caps:
        bottlenecks.append(float(np.percentile(ctrl_caps, 15)))
    if dram_caps:
        bottlenecks.append(float(np.percentile(dram_caps, 15)))
    if not bottlenecks and hm.p15_corridor_free_3w_wires > 0:
        bottlenecks.append(float(hm.p15_corridor_free_3w_wires))
    if not bottlenecks and hm.ctrl_to_dram_corridor is not None:
        bottlenecks.append(
            2.0 * float(hm.ctrl_to_dram_corridor.cluster_gap_mm) / max(float(hm.pitch_3w_mm), 0.15)
        )

    p15_tracks = float(hm.p15_corridor_free_3w_wires)
    if p15_tracks <= 0.0 and bottlenecks:
        p15_tracks = float(min(bottlenecks))

    if bottlenecks:
        kappa_4l = round(_finite(min(bottlenecks) / max(eff_demand, 1.0)), 4)
    else:
        kappa_4l = 0.0
    return kappa_4l, round(_finite(p15_tracks), 4)


def compute_stage_a_surrogate_reward(
    *,
    feasible_stage_a: bool,
    board_area_mm2: float,
    ref_board_area_mm2: float,
    kappa_4l: float,
    min_kappa_4l: float = DEFAULT_MIN_KAPPA_4L,
    courtyard_overlap_mm2: float = 0.0,
    vref_trunk_valid: bool = True,
    unrouted_drc_errors: int = 0,
    softbox_pad_lateral_mm: float = 4.0,
    softbox_pad_far_mm: float = 7.5,
) -> float:
    """Compute shaped Stage-A fast feasibility & area surrogate score."""
    area = max(100.0, _finite(board_area_mm2, ref_board_area_mm2))
    ref_area = max(100.0, _finite(ref_board_area_mm2, ZYNQ7020_REF_BOARD_AREA_MM2))

    if not feasible_stage_a:
        if courtyard_overlap_mm2 > _OVERLAP_EPS_MM2:
            ov = min(20.0, _finite(courtyard_overlap_mm2))
            return round(-165.0 - 15.0 * ov - 0.015 * area, 4)
        if not vref_trunk_valid:
            return round(-152.0 - 0.015 * area, 4)
        if unrouted_drc_errors > 0:
            return round(-145.0 - 8.0 * min(float(unrouted_drc_errors), 10.0) - 0.015 * area, 4)
        # Channel capacity ratio below min_kappa_4l
        k_ratio = max(0.0, min(1.0, _finite(kappa_4l) / max(_finite(min_kappa_4l, 0.32), 1e-3)))
        return round(-135.0 + 55.0 * k_ratio - 0.015 * area, 4)

    area_gain = (ref_area - area) / ref_area
    kappa_margin = min(0.35, max(0.0, _finite(kappa_4l) - _finite(min_kappa_4l, 0.32)))
    sb_lat_compact = max(0.0, min(1.0, (7.5 - _finite(softbox_pad_lateral_mm, 4.5)) / 5.9))
    sb_far_compact = max(0.0, min(1.0, (13.5 - _finite(softbox_pad_far_mm, 8.5)) / 9.7))
    score = 40.0 + 135.0 * area_gain + 26.0 * kappa_margin + 2.5 * sb_lat_compact + 2.0 * sb_far_compact
    return round(_finite(score), 4)


def compute_stage_b_area_reward(
    *,
    routed_nets: int,
    total_nets: int,
    sink_paths_connected: int,
    sink_paths_expected: int,
    native_conflicts: int,
    drc_errors: int,
    drc_unconnected: int,
    dual_drc_passed: bool,
    courtyard_overlap_mm2: float,
    se_within_10pct_pct: float,
    diff_within_10pct_pct: float,
    board_area_mm2: float,
    alpha_outline_area_mm2: float,
    em_si_score_100: float,
    routing_quality_score_100: float,
    total_hs_vias: int,
    max_byte_lane_vias: int = 0,
    max_acc_ck_vias: int = 0,
    backside_overshoot_mm: float = 0.0,
    max_backside_overshoot_mm: float = MAX_BACKSIDE_OVERSHOOT_MM,
    sk1_mm: Optional[float] = None,
    sk2_mm: Optional[float] = None,
    sk2_ug933_cnt: Optional[int] = None,
    sk2_jedec_cnt: Optional[int] = None,
    acc_ck_mm: Optional[float] = None,
    acc_ck_jedec_cnt: Optional[int] = None,
    wl_ug933_strict_pass: Optional[bool] = None,
    sk9_pass: Optional[bool] = None,
    meets_jedec_1066: Optional[bool] = None,
    enforce_length_matching: bool = False,
    min_se_within_10pct_pct: float = 88.0,
    min_diff_within_10pct_pct: float = 88.0,
    max_sk2_gate_mm: float = 7.5,
    min_acc_ck_jedec_cnt: int = 46,
    byte_count: int = 36,
    command_count: int = 48,
    ref_board_area_mm2: float = ZYNQ7020_REF_BOARD_AREA_MM2,
    ref_alpha_area_mm2: float = ZYNQ7020_REF_ALPHA_AREA_MM2,
) -> Tuple[bool, float]:
    """Compute ``(feasible, reward)`` using the Area-Minimizing Constrained Reward.

    - Infeasible (``unrouted > 0`` or ``conflicts > 0`` or ``drc_errors > 0`` or
      ``drc_unconnected > 0`` or ``SE±10% < 88%``, or failing strict ``0/0`` dual DRC /
      ``>= 90%`` impedance / ``<= 2`` byte & ``<= 4`` ACC via caps):
      ``-100.0 + 80.0 * completion - 12.0 * min(conflicts + drc_err + drc_unc, 10.0) - 0.025 * board_area_mm2``
    - Feasible (``100%`` routed, ``0/0`` dual KiCad 10 DRC, ``SE±10% >= 90%``, ``Diff±10% >= 90%``):
      ``+150.0 + 160.0 * (ref_board_area - board_area) / ref_board_area + 100.0 * (ref_alpha_area - alpha_area) / ref_alpha_area + 0.35 * em_si + 0.30 * rq - 0.10 * vias``
    """
    tot = max(1, int(total_nets))
    r_nets = max(0, min(tot, int(routed_nets)))
    if sink_paths_expected > 0 and sink_paths_connected < sink_paths_expected:
        path_frac = max(0.0, float(sink_paths_connected) / float(sink_paths_expected))
        r_nets = min(r_nets, int(math.floor(float(tot) * path_frac + 1e-6)))

    unrouted = max(0, tot - r_nets)
    completion = max(0.0, min(1.0, float(r_nets) / float(tot)))
    conflicts = max(0, int(native_conflicts))
    drc_err = max(0, int(drc_errors))
    drc_unc = max(0, int(drc_unconnected))
    se_ok = _finite(se_within_10pct_pct)
    diff_ok = _finite(diff_within_10pct_pct)
    b_area = max(1.0, _finite(board_area_mm2, ref_board_area_mm2))
    a_area = max(1.0, _finite(alpha_outline_area_mm2, ref_alpha_area_mm2))
    ref_b = max(1.0, _finite(ref_board_area_mm2, ZYNQ7020_REF_BOARD_AREA_MM2))
    ref_a = max(1.0, _finite(ref_alpha_area_mm2, ZYNQ7020_REF_ALPHA_AREA_MM2))

    via_caps_ok = int(max_byte_lane_vias) <= 2 and int(max_acc_ck_vias) <= 4
    paths_ok = sink_paths_expected <= 0 or int(sink_paths_connected) >= int(sink_paths_expected)
    overshoot_ok = _finite(backside_overshoot_mm) <= float(max_backside_overshoot_mm)
    lm_ok = True
    if enforce_length_matching:
        if sk1_mm is not None and _finite(sk1_mm, 99.0) > 0.25:
            lm_ok = False
        if sk2_mm is not None and _finite(sk2_mm, 99.0) > float(max_sk2_gate_mm):
            lm_ok = False
        if acc_ck_jedec_cnt is not None and int(acc_ck_jedec_cnt) < int(min_acc_ck_jedec_cnt):
            lm_ok = False
        if wl_ug933_strict_pass is not None and not bool(wl_ug933_strict_pass):
            lm_ok = False
        if sk9_pass is not None and not bool(sk9_pass):
            lm_ok = False

    feasible = bool(
        unrouted == 0
        and paths_ok
        and conflicts == 0
        and bool(dual_drc_passed)
        and drc_err == 0
        and drc_unc == 0
        and _finite(courtyard_overlap_mm2) <= _OVERLAP_EPS_MM2
        and se_ok >= float(min_se_within_10pct_pct)
        and diff_ok >= float(min_diff_within_10pct_pct)
        and via_caps_ok
        and overshoot_ok
        and lm_ok
    )

    # Lexicographic Tier Dominance + continuous LM gradient (#537)
    s2_v = _finite(sk2_mm, 99.0) if sk2_mm is not None else 99.0
    a_v = _finite(acc_ck_mm, 99.0) if acc_ck_mm is not None else 99.0
    u_cnt = int(sk2_ug933_cnt) if sk2_ug933_cnt is not None else (byte_count if s2_v <= 1.65 else 0)
    j_cnt = int(sk2_jedec_cnt) if sk2_jedec_cnt is not None else (byte_count if s2_v <= 4.13 else 0)
    ac_cnt = int(acc_ck_jedec_cnt) if acc_ck_jedec_cnt is not None else (command_count if a_v <= 20.0 else 0)

    tier_bonus = 0.0
    if bool(meets_jedec_1066) or (u_cnt >= byte_count > 0 and ac_cnt >= command_count > 0 and s2_v <= 1.65 and a_v <= 20.0):
        tier_bonus = 150.0  # Tier 1: full JEDEC DDR3L-1066 (36/36 UG933 + 48/48 ACC-CK)
    elif j_cnt >= byte_count > 0 and ac_cnt >= command_count > 0 and s2_v <= 4.13 and a_v <= 20.0:
        tier_bonus = 80.0   # Tier 2: 36/36 JEDEC SK2 + 48/48 ACC-CK
    elif ac_cnt >= command_count > 0 and a_v <= 20.0:
        tier_bonus = 40.0   # Tier 3: 48/48 ACC-CK

    lm_grad = (
        -8.0 * max(0.0, s2_v - 1.65)
        + 1.5 * float(u_cnt)
        + 1.0 * float(j_cnt)
        - 3.0 * max(0.0, a_v - 20.0)
        + 2.0 * float(ac_cnt)
    )

    if feasible:
        reward = (
            150.0
            + tier_bonus
            + lm_grad
            + 40.0 * (ref_b - b_area) / ref_b
            + 220.0 * (ref_a - a_area) / ref_a
            + 0.35 * _finite(em_si_score_100)
            + 0.30 * _finite(routing_quality_score_100)
            - 0.10 * float(max(0, int(total_hs_vias)))
        )
        return True, round(_finite(reward), 4)

    via_excess = max(0, int(max_byte_lane_vias) - 2) + max(0, int(max_acc_ck_vias) - 4)
    loop_excess = max(0.0, _finite(backside_overshoot_mm) - float(max_backside_overshoot_mm))
    lm_excess = 0.0
    if enforce_length_matching:
        if sk2_mm is not None and s2_v > float(max_sk2_gate_mm):
            lm_excess += 0.50 * (s2_v - float(max_sk2_gate_mm))
        if acc_ck_jedec_cnt is not None and ac_cnt < int(min_acc_ck_jedec_cnt):
            lm_excess += 1.2 * float(int(min_acc_ck_jedec_cnt) - ac_cnt)
        if sk1_mm is not None and _finite(sk1_mm, 99.0) > 0.25:
            lm_excess += 2.0 * (_finite(sk1_mm, 99.0) - 0.25)
    total_viol = float(conflicts + drc_err + drc_unc + via_excess) + 0.5 * loop_excess
    reward = -100.0 + 80.0 * completion - 12.0 * min(total_viol, 10.0) - 0.025 * b_area - 2.5 * lm_excess
    if total_viol == 0.0 and unrouted == 0:
        imp_gap = max(0.0, float(min_se_within_10pct_pct) - se_ok) + max(0.0, float(min_diff_within_10pct_pct) - diff_ok)
        reward -= 0.40 * imp_gap
    return False, round(_finite(reward), 4)


def build_xp_options_from_rl_action(
    action: DecodedRL4LayerAction,
    *,
    native_seed: int = 1,
    native_max_iters: int = 220,
    native_refine_rounds: int = 5,
    native_timeout_sec: float = 210.0,
    verbose: bool = False,
) -> XPPipelineOptions:
    """Translate ``DecodedRL4LayerAction`` channel & fan-out knobs into single-seed ``XPPipelineOptions``."""
    cp = action.channel_plan
    fr = action.fanout_route

    if fr.fanout_strategy == "coupled_2via":
        use_bb = True
        exact_dv: Optional[int] = 2
        pin_swap = True
        eff_max_iters = min(int(native_max_iters), 145)
        eff_refine_rounds = min(int(native_refine_rounds), 3)
        retry_seeds: Tuple[int, ...] = ()
        base_timeout = max(float(native_timeout_sec), 155.0)
    elif fr.fanout_strategy == "coupled_flex0via":
        use_bb = True
        exact_dv = 0
        pin_swap = True
        eff_max_iters = min(int(native_max_iters), 145)
        eff_refine_rounds = min(int(native_refine_rounds), 3)
        retry_seeds = ()
        base_timeout = max(float(native_timeout_sec), 155.0)
    elif fr.fanout_strategy == "oer_pinswap":
        use_bb = False
        exact_dv = 0
        pin_swap = True
        eff_max_iters = min(int(native_max_iters), 90)
        eff_refine_rounds = min(int(native_refine_rounds), 1)
        retry_seeds = ()
        base_timeout = float(native_timeout_sec)
    else:
        raise ValueError(f"Unsupported fanout_strategy={fr.fanout_strategy!r}")

    eff_timeout = base_timeout if abs(base_timeout - 160.0) > 1e-2 else 175.0
    reserve_bay_keepouts = bool(float(cp.softbox_pad_lateral_mm) >= 5.8)
    eff_open_r2 = 6  # Explicit open_r2=6 for 0/0-DRC C++17 LM meander packing (#539)

    raw_kwargs: Dict[str, Any] = {
        "enable_pin_swap": pin_swap,
        "enable_lp_spread": True,
        "enable_accordions": True,
        "enable_gnd_stitching": True,
        "persist_filled_planes": True,
        "run_drc": False,  # Executed once via SHA-256 cached dual-DRC inside evaluate_routing_quality
        "strict_dual_drc": False,
        "auto_calibrate": False,
        "native_style": str(fr.routing_style),
        "native_seed": int(native_seed),
        "native_retry_seeds": retry_seeds,
        "native_via_cost": int(fr.via_cost_int),
        "native_spread": int(fr.spread_cost_int),
        "native_ortho_bias": int(fr.ortho_layer_bias_int),
        "native_inner_bonus": 0,
        "max_pf_iters": eff_max_iters,
        "native_max_iters": eff_max_iters,
        "native_refine_rounds": eff_refine_rounds,
        "native_timeout_sec": eff_timeout,
        "use_sketch_guidance": True,
        "open_r2": eff_open_r2,
        "enable_coupled_diff_backbones": use_bb,
        "reserve_bay_keepouts": reserve_bay_keepouts,
        "exact_data_vias": exact_dv,
        "enable_elastic_opt": True,
        "avoid_in2_voids": True,
        "in2_void_penalty": int(cp.in2_void_penalty_int),
        "dqs_margin_mm": float(cp.dqs_margin_mm),
        "max_accordion_amplitude_mm": max(4.8, float(cp.max_accordion_amplitude_mm)),
        "byte_clamp_mm": 0.25,
        "acc_clamp_mm": 0.40,
        "elastic_tauten_rounds": int(fr.elastic_tauten_rounds_int),
        "elastic_breathe_rounds": 4,
        "elastic_plow_rounds": 4,
        "elastic_xtalk_rounds": 4,
        # RL Channel-Planning & Fan-Out hooks added in ddr_router.xp
        "softbox_pad_lateral_mm": float(cp.softbox_pad_lateral_mm),
        "softbox_pad_far_mm": float(cp.softbox_pad_far_mm),
        "softbox_out_penalty": int(cp.softbox_out_penalty_int),
        "hub_normal_offset_ratio": float(cp.hub_normal_offset_ratio),
        "corridor_penalty_scale": float(cp.corridor_penalty_scale),
        "neck_collar_scale": float(fr.neck_collar_scale),
        "fanout_strategy": str(fr.fanout_strategy),
        "verbose": bool(verbose),
    }

    allowed = {f.name for f in fields(XPPipelineOptions)}
    filtered = {k: v for k, v in raw_kwargs.items() if k in allowed}
    return XPPipelineOptions(**filtered)


@dataclass(frozen=True)
class StageASurrogateOutcome:
    """Result of Stage-A fast placement synthesis & 4-layer channel feasibility prescreen."""

    feasible_stage_a: bool
    reject_reason: str
    surrogate_reward: float
    board_w_mm: float
    board_h_mm: float
    board_area_mm2: float
    placement_hull_area_mm2: float
    placement_density_pct: float
    courtyard_overlap_mm2: float
    vref_trunk_valid: bool
    unrouted_drc_ran: bool
    unrouted_drc_errors: int
    unrouted_drc_unconnected: int
    kappa_4l: float
    p15_free_3w_tracks: float
    ctrl_to_dram_gap_mm: float
    dram_c2c_pitch_mm: float
    min_inter_cluster_gap_mm: float
    min_edge_clearance_mm: float
    unrouted_pcb_path: str
    state_after_placement: Optional[Dict[str, Any]] = None
    runtime_s: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "StageASurrogateOutcome":
        allowed = {f.name for f in fields(cls)}
        return cls(**{k: data[k] for k in data if k in allowed})


@dataclass(frozen=True)
class StageBFullOutcome:
    """Result of Stage-B full 4-layer C++ routing + dual KiCad 10 DRC + outlines + 2D-Laplace EM."""

    feasible: bool
    reward: float
    board_w_mm: float
    board_h_mm: float
    board_area_mm2: float
    alpha_outline_area_mm2: float
    convex_hull_area_mm2: float
    aabb_area_mm2: float
    placement_density_pct: float
    courtyard_overlap_mm2: float
    routed_nets: int
    total_nets: int
    completion_rate: float
    native_conflicts: int
    drc_errors: int
    drc_unconnected: int
    drc_as_saved_errors: int
    drc_as_saved_unconnected: int
    dual_drc_passed: bool
    sink_paths_connected: int
    sink_paths_expected: int
    se_within_10pct_pct: float
    diff_within_10pct_pct: float
    worst_multi_next_pct: float
    em_si_score_100: float
    routing_quality_score_100: float
    placement_density_score_100: float
    routing_density_score_100: float
    composite_score_100: float
    total_hs_vias: int
    max_byte_lane_vias: int
    max_acc_ck_vias: int
    non_obtuse_bends: int
    sk1_ps: float
    sk2_ps: float
    sk3_ps: float
    total_wirelength_mm: float
    kappa_4l: float
    unrouted_pcb_path: str
    routed_pcb_path: str
    runtime_s: float
    backside_overshoot_mm: float = 0.0
    sk2_worst_mm: float = 0.0
    sk2_ug933_cnt: int = 0
    sk2_jedec_cnt: int = 0
    acc_ck_worst_mm: float = 0.0
    acc_ck_jedec_cnt: int = 0
    sk2_total: int = 0
    acc_ck_total: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "StageBFullOutcome":
        allowed = {f.name for f in fields(cls)}
        return cls(**{k: data[k] for k in data if k in allowed})


@dataclass(frozen=True)
class RL4LayerEnvConfig:
    """Configuration for ``RL4LayerMinAreaEnv`` across Zynq-7020 and Kintex-7 4-layer PCBs."""

    source_unrouted_pcb: str
    topology_mode: str = "fly_by"
    stackup_preset: str = "JLC04161H-3313"
    ref_board_area_mm2: float = ZYNQ7020_REF_BOARD_AREA_MM2
    ref_alpha_area_mm2: float = ZYNQ7020_REF_ALPHA_AREA_MM2
    baseline_alpha_limit_mm2: Optional[float] = None
    min_kappa_4l: float = DEFAULT_MIN_KAPPA_4L
    run_unrouted_drc_stage_a: bool = False
    native_seed: int = 1
    native_max_iters: int = 185
    native_refine_rounds: int = 4
    native_timeout_sec: float = 140.0
    placement_bounds: Optional[Dict[str, Tuple[float, float]]] = None
    fixed_unrouted_pcb: Optional[str] = None

    @classmethod
    def for_zynq7020(
        cls,
        source_unrouted_pcb: Union[str, Path],
        *,
        topology_mode: str = "fly_by",
        baseline_43x43_routed_pcb: Optional[Union[str, Path]] = None,
        placement_bounds: Optional[Mapping[str, Tuple[float, float]]] = None,
        fixed_unrouted_pcb: Optional[Union[str, Path]] = None,
        run_unrouted_drc_stage_a: bool = False,
        native_seed: int = 1,
        native_max_iters: int = 185,
        native_refine_rounds: int = 4,
        native_timeout_sec: float = 140.0,
    ) -> "RL4LayerEnvConfig":
        alpha_lim: Optional[float] = None
        if baseline_43x43_routed_pcb is not None and Path(baseline_43x43_routed_pcb).is_file():
            anchors = measure_reference_board_anchors(baseline_43x43_routed_pcb)
            alpha_lim = anchors["alpha_outline_area_mm2"]
        eff_bounds = dict(ZYNQ7020_PLACEMENT_BOUNDS)
        if placement_bounds is not None:
            for k, v in placement_bounds.items():
                eff_bounds[k] = (float(v[0]), float(v[1]))
        return cls(
            source_unrouted_pcb=str(Path(source_unrouted_pcb).resolve()),
            topology_mode=topology_mode,
            stackup_preset="JLC04161H-3313",
            ref_board_area_mm2=ZYNQ7020_REF_BOARD_AREA_MM2,
            ref_alpha_area_mm2=ZYNQ7020_REF_ALPHA_AREA_MM2,
            baseline_alpha_limit_mm2=alpha_lim,
            min_kappa_4l=DEFAULT_MIN_KAPPA_4L,
            run_unrouted_drc_stage_a=run_unrouted_drc_stage_a,
            native_seed=native_seed,
            native_max_iters=native_max_iters,
            native_refine_rounds=native_refine_rounds,
            native_timeout_sec=native_timeout_sec,
            placement_bounds=eff_bounds,
            fixed_unrouted_pcb=str(Path(fixed_unrouted_pcb).resolve()) if fixed_unrouted_pcb else None,
        )

    @classmethod
    def for_kintex7(
        cls,
        source_unrouted_pcb: Union[str, Path],
        *,
        topology_mode: str = "fly_by",
        placement_bounds: Optional[Mapping[str, Tuple[float, float]]] = None,
        fixed_unrouted_pcb: Optional[Union[str, Path]] = None,
        run_unrouted_drc_stage_a: bool = False,
        native_seed: int = 1,
        native_max_iters: int = 200,
        native_refine_rounds: int = 4,
        native_timeout_sec: float = 230.0,
    ) -> "RL4LayerEnvConfig":
        eff_bounds = dict(KINTEX7_PLACEMENT_BOUNDS)
        if placement_bounds is not None:
            for k, v in placement_bounds.items():
                eff_bounds[k] = (float(v[0]), float(v[1]))
        return cls(
            source_unrouted_pcb=str(Path(source_unrouted_pcb).resolve()),
            topology_mode=topology_mode,
            stackup_preset="JLC04161H-3313",
            ref_board_area_mm2=KINTEX7_REF_BOARD_AREA_MM2,
            ref_alpha_area_mm2=KINTEX7_REF_ALPHA_AREA_MM2,
            baseline_alpha_limit_mm2=KINTEX7_REF_ALPHA_AREA_MM2,
            min_kappa_4l=DEFAULT_MIN_KAPPA_4L,
            run_unrouted_drc_stage_a=run_unrouted_drc_stage_a,
            native_seed=native_seed,
            native_max_iters=native_max_iters,
            native_refine_rounds=native_refine_rounds,
            native_timeout_sec=native_timeout_sec,
            placement_bounds=eff_bounds,
            fixed_unrouted_pcb=str(Path(fixed_unrouted_pcb).resolve()) if fixed_unrouted_pcb else None,
        )

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        if self.placement_bounds is not None:
            d["placement_bounds"] = {k: [float(v[0]), float(v[1])] for k, v in self.placement_bounds.items()}
        return d

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "RL4LayerEnvConfig":
        pb_raw = data.get("placement_bounds")
        pb = (
            {str(k): (float(v[0]), float(v[1])) for k, v in pb_raw.items()}
            if isinstance(pb_raw, Mapping)
            else None
        )
        return cls(
            source_unrouted_pcb=str(data["source_unrouted_pcb"]),
            topology_mode=str(data.get("topology_mode", "fly_by")),
            stackup_preset=str(data.get("stackup_preset", "JLC04161H-3313")),
            ref_board_area_mm2=float(data.get("ref_board_area_mm2", ZYNQ7020_REF_BOARD_AREA_MM2)),
            ref_alpha_area_mm2=float(data.get("ref_alpha_area_mm2", ZYNQ7020_REF_ALPHA_AREA_MM2)),
            baseline_alpha_limit_mm2=(
                float(data["baseline_alpha_limit_mm2"])
                if data.get("baseline_alpha_limit_mm2") is not None
                else None
            ),
            min_kappa_4l=float(data.get("min_kappa_4l", DEFAULT_MIN_KAPPA_4L)),
            run_unrouted_drc_stage_a=bool(data.get("run_unrouted_drc_stage_a", False)),
            native_seed=int(data.get("native_seed", 1)),
            native_max_iters=int(data.get("native_max_iters", 220)),
            native_refine_rounds=int(data.get("native_refine_rounds", 5)),
            native_timeout_sec=float(data.get("native_timeout_sec", 210.0)),
            placement_bounds=pb,
            fixed_unrouted_pcb=(
                str(data["fixed_unrouted_pcb"])
                if data.get("fixed_unrouted_pcb") is not None
                else None
            ),
        )


def _invoke_soc_ddr_placement_prescreen(
    source_pcb: Path,
    action: DecodedRL4LayerAction,
) -> Optional[Any]:
    """Invoke fast ``prescreen_soc_ddr_placement`` (~16 ms) if exposed by ``placement_compactor``."""
    prescreen_fn = getattr(_pc_mod, "prescreen_soc_ddr_placement", None)
    if prescreen_fn is None:
        return None
    pl = action.placement
    zone_clr = min(0.50, max(0.35, round(float(pl.edge_clearance_mm) - 0.07, 4)))
    cand_kwargs: Dict[str, Any] = {
        "dram_c2c_mm": float(pl.dram_c2c_mm),
        "ctrl_to_dram_dy_mm": float(pl.ctrl_to_dram_dy_mm),
        "ctrl_lateral_dx_mm": float(pl.ctrl_lateral_dx_mm),
        "dram_stagger_dy_mm": float(pl.dram_stagger_dy_mm),
        "edge_clearance_mm": float(pl.edge_clearance_mm),
        "zone_edge_clearance_mm": zone_clr,
        "snap_bga_grid_mm": 0.10,
    }
    sig = inspect.signature(prescreen_fn)
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    filtered = cand_kwargs if has_var_kw else {k: v for k, v in cand_kwargs.items() if k in sig.parameters}
    return prescreen_fn(source_pcb, **filtered)


def _invoke_soc_ddr_placement_synthesizer(
    source_pcb: Path,
    output_pcb: Path,
    action: DecodedRL4LayerAction,
    *,
    run_drc: bool,
) -> Any:
    """Invoke ``ddr_router.xp.placement_compactor.synthesize_4layer_soc_ddr_placement`` cleanly."""
    synth_fn = getattr(_pc_mod, "synthesize_4layer_soc_ddr_placement", None)
    if synth_fn is None:
        raise RuntimeError(
            "ddr_router.xp.placement_compactor.synthesize_4layer_soc_ddr_placement is not yet available"
        )
    pl = action.placement
    zone_clr = min(0.50, max(0.35, round(float(pl.edge_clearance_mm) - 0.07, 4)))
    cand_kwargs: Dict[str, Any] = {
        "dram_c2c_mm": float(pl.dram_c2c_mm),
        "ctrl_to_dram_dy_mm": float(pl.ctrl_to_dram_dy_mm),
        "ctrl_lateral_dx_mm": float(pl.ctrl_lateral_dx_mm),
        "dram_stagger_dy_mm": float(pl.dram_stagger_dy_mm),
        "edge_clearance_mm": float(pl.edge_clearance_mm),
        "zone_edge_clearance_mm": zone_clr,
        "snap_bga_grid_mm": 0.10,
        "run_drc": bool(run_drc),
    }
    sig = inspect.signature(synth_fn)
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    filtered = cand_kwargs if has_var_kw else {k: v for k, v in cand_kwargs.items() if k in sig.parameters}
    return synth_fn(source_pcb, output_pcb, **filtered)


class RL4LayerMinAreaEnv:
    """2-Stage 4-Layer (`JLC04161H-3313`) Minimum-Area DDR PCB Reinforcement Learning Environment."""

    def __init__(self, config: RL4LayerEnvConfig) -> None:
        self.config = config
        self.source_pcb = Path(config.source_unrouted_pcb).resolve()
        if not self.source_pcb.is_file():
            raise FileNotFoundError(f"Source unrouted PCB not found: {self.source_pcb}")
        self.profile, self.router_cfg = detect_profile_and_config(
            self.source_pcb,
            stackup_preset=config.stackup_preset,
            topology_mode=config.topology_mode,
        )
        self.expected_hs_nets = 115 if self.profile == "kintex7_4x_ddr3" else 71
        self.expected_sink_paths = 223 if self.profile == "kintex7_4x_ddr3" else 125
        self._initial_state: Optional[RLStateFeatures] = None

    def reset(self) -> RLStateFeatures:
        """Return initial 22-D ``RLStateFeatures`` observation of ``source_unrouted_pcb``."""
        if self._initial_state is None:
            self._initial_state = extract_rl_state_features(
                self.source_pcb,
                stackup_preset=self.config.stackup_preset,
            )
        return self._initial_state

    def evaluate_stage_a(
        self,
        action: DecodedRL4LayerAction,
        output_unrouted_pcb: Union[str, Path],
        *,
        run_unrouted_drc: Optional[bool] = None,
        extract_post_state: bool = False,
    ) -> StageASurrogateOutcome:
        """Run Stage-A fast placement synthesis & 4-layer channel feasibility check (``< 0.35 s``)."""
        t0 = time.perf_counter()
        out_pcb = Path(output_unrouted_pcb).resolve()
        out_pcb.parent.mkdir(parents=True, exist_ok=True)
        do_drc = (
            bool(run_unrouted_drc)
            if run_unrouted_drc is not None
            else bool(self.config.run_unrouted_drc_stage_a)
        )

        if self.config.fixed_unrouted_pcb is not None:
            fixed_src = Path(self.config.fixed_unrouted_pcb).resolve()
            if fixed_src != out_pcb:
                shutil.copy2(fixed_src, out_pcb)
                pro_f = fixed_src.with_suffix(".kicad_pro")
                if pro_f.is_file():
                    shutil.copy2(pro_f, out_pcb.with_suffix(".kicad_pro"))
            pm = evaluate_placement_density(out_pcb)
            b_w = round(_finite(pm.board_width_mm), 4)
            b_h = round(_finite(pm.board_height_mm), 4)
            b_area = round(_finite(pm.board_area_mm2, b_w * b_h), 4)
            ov_mm2 = round(_finite(pm.courtyard_overlap_mm2), 4)
            board_mdl = read_kicad_pcb(out_pcb, self.router_cfg)
            kappa_4l, p15_free = compute_4layer_channel_kappa(
                board_mdl,
                cfg=self.router_cfg,
                stackup=self.config.stackup_preset,
                grid_mm=0.35,
            )
            feasible_a = ov_mm2 <= _OVERLAP_EPS_MM2
            surr_rew = compute_stage_a_surrogate_reward(
                feasible_stage_a=feasible_a,
                board_area_mm2=b_area,
                ref_board_area_mm2=self.config.ref_board_area_mm2,
                kappa_4l=kappa_4l,
                min_kappa_4l=self.config.min_kappa_4l,
                courtyard_overlap_mm2=ov_mm2,
                vref_trunk_valid=True,
                unrouted_drc_errors=0,
                softbox_pad_lateral_mm=action.channel_plan.softbox_pad_lateral_mm,
                softbox_pad_far_mm=action.channel_plan.softbox_pad_far_mm,
            )
            post_state_dict = (
                extract_rl_state_features(board_mdl, stackup_preset=self.config.stackup_preset).to_dict()
                if extract_post_state
                else None
            )
            return StageASurrogateOutcome(
                feasible_stage_a=feasible_a,
                reject_reason="" if feasible_a else "courtyard_overlap",
                surrogate_reward=surr_rew,
                board_w_mm=b_w,
                board_h_mm=b_h,
                board_area_mm2=b_area,
                placement_hull_area_mm2=round(_finite(pm.placement_hull_area_mm2), 4),
                placement_density_pct=round(_finite(pm.board_placement_density_pct), 4),
                courtyard_overlap_mm2=ov_mm2,
                vref_trunk_valid=True,
                unrouted_drc_ran=False,
                unrouted_drc_errors=0,
                unrouted_drc_unconnected=0,
                kappa_4l=kappa_4l,
                p15_free_3w_tracks=p15_free,
                ctrl_to_dram_gap_mm=round(_finite(pm.ctrl_to_dram_min_gap_mm), 4),
                dram_c2c_pitch_mm=round(_finite(pm.dram_c2c_pitch_mm), 4),
                min_inter_cluster_gap_mm=round(_finite(pm.ctrl_to_dram_min_gap_mm), 4),
                min_edge_clearance_mm=round(float(action.placement.edge_clearance_mm), 4),
                unrouted_pcb_path=str(out_pcb),
                state_after_placement=post_state_dict,
                runtime_s=round(time.perf_counter() - t0, 4),
            )

        try:
            prescreen = _invoke_soc_ddr_placement_prescreen(self.source_pcb, action)
            if prescreen is not None and not bool(getattr(prescreen, "feasible", True)):
                elapsed = round(time.perf_counter() - t0, 4)
                ov_exact = max(
                    0.05,
                    _finite(getattr(prescreen, "courtyard_overlap_mm2", 0.5), 0.5),
                )
                pw = round(_finite(getattr(prescreen, "board_w_mm", 40.0), 40.0), 4)
                ph = round(_finite(getattr(prescreen, "board_h_mm", 42.0), 42.0), 4)
                p_area = round(_finite(getattr(prescreen, "board_area_mm2", pw * ph), pw * ph), 4)
                rew = compute_stage_a_surrogate_reward(
                    feasible_stage_a=False,
                    board_area_mm2=p_area,
                    ref_board_area_mm2=self.config.ref_board_area_mm2,
                    kappa_4l=0.0,
                    min_kappa_4l=self.config.min_kappa_4l,
                    courtyard_overlap_mm2=ov_exact,
                    vref_trunk_valid=True,
                    unrouted_drc_errors=0,
                    softbox_pad_lateral_mm=action.channel_plan.softbox_pad_lateral_mm,
                    softbox_pad_far_mm=action.channel_plan.softbox_pad_far_mm,
                )
                return StageASurrogateOutcome(
                    feasible_stage_a=False,
                    reject_reason="courtyard_overlap",
                    surrogate_reward=rew,
                    board_w_mm=pw,
                    board_h_mm=ph,
                    board_area_mm2=p_area,
                    placement_hull_area_mm2=0.0,
                    placement_density_pct=0.0,
                    courtyard_overlap_mm2=round(ov_exact, 4),
                    vref_trunk_valid=True,
                    unrouted_drc_ran=False,
                    unrouted_drc_errors=0,
                    unrouted_drc_unconnected=0,
                    kappa_4l=0.0,
                    p15_free_3w_tracks=0.0,
                    ctrl_to_dram_gap_mm=0.0,
                    dram_c2c_pitch_mm=round(float(action.placement.dram_c2c_mm), 4),
                    min_inter_cluster_gap_mm=round(
                        _finite(getattr(prescreen, "min_inter_cluster_gap_mm", 0.0)), 4
                    ),
                    min_edge_clearance_mm=round(
                        _finite(
                            getattr(prescreen, "min_edge_clearance_mm", action.placement.edge_clearance_mm)
                        ),
                        4,
                    ),
                    unrouted_pcb_path="",
                    state_after_placement=None,
                    runtime_s=elapsed,
                )

            comp_res = _invoke_soc_ddr_placement_synthesizer(
                self.source_pcb,
                out_pcb,
                action,
                run_drc=do_drc,
            )
        except (ValueError, RuntimeError) as exc:
            elapsed = round(time.perf_counter() - t0, 4)
            msg = str(exc)
            msg_low = msg.lower()
            is_vref_fail = (
                isinstance(exc, RuntimeError)
                or "vref" in msg_low
                or "steiner" in msg_low
                or "trunk" in msg_low
            ) and ("overlap" not in msg_low)

            m = _RE_FLOAT_MM2.search(msg)
            ov_est = float(m.group(1)) if m else (0.0 if is_vref_fail else 1.0)
            if not is_vref_fail and ov_est <= _OVERLAP_EPS_MM2:
                ov_est = 0.50

            # Approximate attempted board area for smooth penalty gradient
            n_drams = 4 if self.profile == "kintex7_4x_ddr3" else 2
            est_w = (n_drams - 1) * action.placement.dram_c2c_mm + (26.0 if n_drams == 4 else 22.0)
            est_h = action.placement.ctrl_to_dram_dy_mm + (36.0 if n_drams == 4 else 23.0)
            est_area = max(400.0, est_w * est_h)

            reason = "vref_trunk_blocked" if is_vref_fail else "courtyard_overlap"
            rew = compute_stage_a_surrogate_reward(
                feasible_stage_a=False,
                board_area_mm2=est_area,
                ref_board_area_mm2=self.config.ref_board_area_mm2,
                kappa_4l=0.0,
                min_kappa_4l=self.config.min_kappa_4l,
                courtyard_overlap_mm2=0.0 if is_vref_fail else ov_est,
                vref_trunk_valid=(not is_vref_fail),
                unrouted_drc_errors=0,
                softbox_pad_lateral_mm=action.channel_plan.softbox_pad_lateral_mm,
                softbox_pad_far_mm=action.channel_plan.softbox_pad_far_mm,
            )
            cleanup_kicad_lock_and_prl_files(out_pcb.parent)
            return StageASurrogateOutcome(
                feasible_stage_a=False,
                reject_reason=reason,
                surrogate_reward=rew,
                board_w_mm=round(_finite(est_w), 4),
                board_h_mm=round(_finite(est_h), 4),
                board_area_mm2=round(_finite(est_area), 4),
                placement_hull_area_mm2=0.0,
                placement_density_pct=0.0,
                courtyard_overlap_mm2=round(0.0 if is_vref_fail else ov_est, 4),
                vref_trunk_valid=(not is_vref_fail),
                unrouted_drc_ran=False,
                unrouted_drc_errors=0,
                unrouted_drc_unconnected=0,
                kappa_4l=0.0,
                p15_free_3w_tracks=0.0,
                ctrl_to_dram_gap_mm=0.0,
                dram_c2c_pitch_mm=round(float(action.placement.dram_c2c_mm), 4),
                min_inter_cluster_gap_mm=0.0,
                min_edge_clearance_mm=round(float(action.placement.edge_clearance_mm), 4),
                unrouted_pcb_path=str(out_pcb) if out_pcb.is_file() else "",
                state_after_placement=None,
                runtime_s=elapsed,
            )

        pm = comp_res.placement_metrics
        b_w = round(_finite(comp_res.board_w_mm), 4)
        b_h = round(_finite(comp_res.board_h_mm), 4)
        b_area = round(_finite(pm.board_area_mm2, b_w * b_h), 4)
        ov_mm2 = round(_finite(pm.courtyard_overlap_mm2), 4)
        vref_ok = bool(
            getattr(comp_res, "rerouted_trunks_count", 1) == 0
            or getattr(comp_res, "rerouted_segments_count", 1) > 0
        )
        drc_ran = comp_res.drc_errors is not None
        drc_err = int(comp_res.drc_errors or 0)
        drc_unc = int(comp_res.drc_unconnected or 0)

        board_mdl = read_kicad_pcb(out_pcb, self.router_cfg)
        kappa_4l, p15_free = compute_4layer_channel_kappa(
            board_mdl,
            cfg=self.router_cfg,
            stackup=self.config.stackup_preset,
            grid_mm=0.42,
        )

        reject_reason = ""
        if ov_mm2 > _OVERLAP_EPS_MM2:
            reject_reason = "courtyard_overlap"
        elif not vref_ok:
            reject_reason = "vref_trunk_blocked"
        elif drc_ran and drc_err > 0:
            reject_reason = "unrouted_drc_error"
        elif kappa_4l < float(self.config.min_kappa_4l):
            reject_reason = "low_channel_kappa"

        feasible_a = reject_reason == ""
        surr_rew = compute_stage_a_surrogate_reward(
            feasible_stage_a=feasible_a,
            board_area_mm2=b_area,
            ref_board_area_mm2=self.config.ref_board_area_mm2,
            kappa_4l=kappa_4l,
            min_kappa_4l=self.config.min_kappa_4l,
            courtyard_overlap_mm2=ov_mm2,
            vref_trunk_valid=vref_ok,
            unrouted_drc_errors=drc_err,
            softbox_pad_lateral_mm=action.channel_plan.softbox_pad_lateral_mm,
            softbox_pad_far_mm=action.channel_plan.softbox_pad_far_mm,
        )

        post_state_dict: Optional[Dict[str, Any]] = None
        if extract_post_state:
            st_post = extract_rl_state_features(
                board_mdl,
                stackup_preset=self.config.stackup_preset,
            )
            post_state_dict = st_post.to_dict()

        cleanup_kicad_lock_and_prl_files(out_pcb.parent)
        elapsed = round(time.perf_counter() - t0, 4)
        return StageASurrogateOutcome(
            feasible_stage_a=feasible_a,
            reject_reason=reject_reason,
            surrogate_reward=surr_rew,
            board_w_mm=b_w,
            board_h_mm=b_h,
            board_area_mm2=b_area,
            placement_hull_area_mm2=round(_finite(pm.placement_hull_area_mm2), 4),
            placement_density_pct=round(_finite(pm.board_placement_density_pct), 4),
            courtyard_overlap_mm2=ov_mm2,
            vref_trunk_valid=vref_ok,
            unrouted_drc_ran=drc_ran,
            unrouted_drc_errors=drc_err,
            unrouted_drc_unconnected=drc_unc,
            kappa_4l=kappa_4l,
            p15_free_3w_tracks=p15_free,
            ctrl_to_dram_gap_mm=round(_finite(comp_res.ctrl_to_dram_gap_mm), 4),
            dram_c2c_pitch_mm=round(_finite(comp_res.dram_c2c_pitch_mm), 4),
            min_inter_cluster_gap_mm=round(_finite(getattr(comp_res, "min_inter_cluster_gap_mm", 0.0)), 4),
            min_edge_clearance_mm=round(_finite(comp_res.min_edge_clearance_mm), 4),
            unrouted_pcb_path=str(out_pcb),
            state_after_placement=post_state_dict,
            runtime_s=elapsed,
        )

    def evaluate_stage_b(
        self,
        action: DecodedRL4LayerAction,
        unrouted_pcb: Union[str, Path],
        output_routed_pcb: Union[str, Path],
        *,
        kappa_4l_hint: float = 0.0,
        native_portfolio: int = 1,
        verbose: bool = False,
    ) -> StageBFullOutcome:
        """Run Stage-B full 4-layer routing + dual KiCad 10 DRC + outlines + 2D-Laplace EM eval."""
        t0 = time.perf_counter()
        in_pcb = Path(unrouted_pcb).resolve()
        out_pcb = Path(output_routed_pcb).resolve()
        out_pcb.parent.mkdir(parents=True, exist_ok=True)

        opts = build_xp_options_from_rl_action(
            action,
            native_seed=self.config.native_seed,
            native_max_iters=self.config.native_max_iters,
            native_refine_rounds=self.config.native_refine_rounds,
            native_timeout_sec=self.config.native_timeout_sec,
            verbose=verbose,
        )

        opts.native_portfolio = native_portfolio
        native_conflicts = 0
        pipe_routed: Optional[int] = None
        pipe_bad_bends: Optional[int] = None

        try:
            pipe_res = run_xp_pipeline(
                in_pcb,
                out_pcb,
                config=self.router_cfg,
                options=opts,
            )
            if pipe_res.native_result is not None:
                native_conflicts = int(pipe_res.native_result.conflict_count)
            pipe_routed = int(pipe_res.routed_net_count)
            pipe_bad_bends = int(pipe_res.non_obtuse_bends)
        except Exception:
            native_conflicts = self.expected_hs_nets
            pipe_routed = 0
            if not out_pcb.is_file():
                shutil.copy2(in_pcb, out_pcb)
                pro_in = in_pcb.with_suffix(".kicad_pro")
                if pro_in.is_file():
                    shutil.copy2(pro_in, out_pcb.with_suffix(".kicad_pro"))

        cleanup_kicad_lock_and_prl_files(out_pcb.parent)

        routed_board = read_kicad_pcb(out_pcb, self.router_cfg)
        pro_path = out_pcb.with_suffix(".kicad_pro")
        eff_pro = pro_path if pro_path.is_file() else None

        pd = evaluate_placement_density(out_pcb)
        rd = evaluate_routing_density(out_pcb, board=routed_board, placement=pd)
        em = evaluate_em_crosstalk_impedance(
            out_pcb,
            stackup=self.config.stackup_preset,
            board=routed_board,
        )
        rq = evaluate_routing_quality(
            out_pcb,
            stackup=self.config.stackup_preset,
            pro_path=eff_pro,
            run_drc=True,
            board=routed_board,
            spec=None,
            em_metrics=em,
        )
        cleanup_kicad_lock_and_prl_files(out_pcb.parent)

        comp_100 = compute_composite_score_100(
            placement_density_score_100=pd.placement_density_score_100,
            routing_density_score_100=rd.routing_density_score_100,
            routing_quality_score_100=rq.routing_quality_score_100,
            em_si_score_100=em.em_si_score_100,
        )

        total_nets = max(1, int(rq.hs_nets_expected or self.expected_hs_nets))
        if rq.paths_expected > 0 and rq.paths_found >= rq.paths_expected:
            routed_nets = min(total_nets, int(rq.hs_nets_routed))
        elif pipe_routed is not None:
            routed_nets = min(total_nets, int(pipe_routed))
        else:
            routed_nets = min(total_nets, int(rq.hs_nets_routed))

        sink_exp = int(rq.paths_expected or self.expected_sink_paths)
        sink_conn = int(rq.paths_found)
        if sink_exp > 0 and sink_conn < sink_exp:
            routed_nets = min(
                routed_nets,
                int(math.floor(float(total_nets) * float(sink_conn) / float(sink_exp) + 1e-6)),
            )

        comp_rate = round(max(0.0, min(1.0, float(routed_nets) / float(total_nets))), 4)
        drc_err = int(rq.drc_errors)
        drc_unc = int(rq.drc_unconnected)
        drc_saved_err = int(rq.drc_as_saved_errors)
        drc_saved_unc = int(rq.drc_as_saved_unconnected)

        no_inner_hs_plane_traces = _finite(rd.inner_layer_hs_length_mm) <= 1e-4
        dual_drc_ok = bool(
            rq.drc_ran
            and rq.drc_clean
            and drc_err == 0
            and drc_unc == 0
            and drc_saved_err == 0
            and drc_saved_unc == 0
            and rq.connectivity_complete
            and (sink_exp <= 0 or sink_conn >= sink_exp)
            and no_inner_hs_plane_traces
        )
        if dual_drc_ok:
            try:
                sink_conn, _, _ = verify_sink_paths(
                    routed_board,
                    expected_sink_paths=sink_exp if sink_exp > 0 else None,
                    config=self.router_cfg,
                )
            except ValueError:
                dual_drc_ok = False
            finally:
                cleanup_kicad_lock_and_prl_files(out_pcb.parent)

        se_10 = round(_finite(em.se_within_10pct_length_pct), 4)
        diff_10 = round(_finite(em.diff_within_10pct_length_pct), 4)
        worst_next = round(_finite(em.worst_victim_multi_next_pct), 4)
        em_si = round(_finite(em.em_si_score_100), 4)
        rq_s = round(_finite(rq.routing_quality_score_100), 4)
        pd_s = round(_finite(pd.placement_density_score_100), 4)
        rd_s = round(_finite(rd.routing_density_score_100), 4)
        comp_s = round(_finite(comp_100), 4)

        b_w = round(_finite(pd.board_width_mm), 4)
        b_h = round(_finite(pd.board_height_mm), 4)
        b_area = round(_finite(pd.board_area_mm2), 4)
        alpha_area = round(_finite(rd.routing_alpha_area_mm2), 4)
        hull_area = round(_finite(rd.routing_hull_area_mm2), 4)
        aabb_area = round(_finite(rd.routing_aabb_area_mm2), 4)
        pd_pct = round(_finite(pd.board_placement_density_pct), 4)
        ov_mm2 = round(_finite(pd.courtyard_overlap_mm2), 4)

        total_vias = int(rq.total_hs_vias)
        max_bl_vias = int(rq.sk2_max_byte_vias)
        max_acc_vias = int(rq.acc_ck_max_path_vias)
        rq_bad_bends = int(rq.bend_90_count) + int(rq.bend_acute_count)
        bad_bends = max(rq_bad_bends, int(pipe_bad_bends)) if pipe_bad_bends is not None else rq_bad_bends

        eff_err_for_pen = max(drc_err, drc_saved_err)
        eff_unc_for_pen = max(drc_unc, drc_saved_unc)
        backside_ov_mm = measure_backside_overshoot_mm(routed_board, cfg=self.router_cfg)

        feasible, reward = compute_stage_b_area_reward(
            routed_nets=routed_nets,
            total_nets=total_nets,
            sink_paths_connected=sink_conn,
            sink_paths_expected=sink_exp,
            native_conflicts=native_conflicts,
            drc_errors=eff_err_for_pen,
            drc_unconnected=eff_unc_for_pen,
            dual_drc_passed=dual_drc_ok,
            courtyard_overlap_mm2=ov_mm2,
            se_within_10pct_pct=se_10,
            diff_within_10pct_pct=diff_10,
            board_area_mm2=b_area,
            alpha_outline_area_mm2=alpha_area,
            em_si_score_100=em_si,
            routing_quality_score_100=rq_s,
            total_hs_vias=total_vias,
            max_byte_lane_vias=max_bl_vias,
            max_acc_ck_vias=max_acc_vias,
            backside_overshoot_mm=backside_ov_mm,
            sk1_mm=_finite(rq.sk1_worst_diff_pair_mm, 99.0),
            sk2_mm=_finite(rq.sk2_worst_byte_dq_dqs_mm, 99.0),
            sk2_ug933_cnt=int(rq.sk2_pass_ug933_1p65mm_count),
            sk2_jedec_cnt=int(rq.sk2_pass_jedec_4p13mm_count),
            acc_ck_mm=_finite(rq.acc_ck_worst_mm, 99.0),
            acc_ck_jedec_cnt=int(rq.acc_ck_pass_jedec_20mm_count),
            wl_ug933_strict_pass=bool(rq.wl_ug933_strict_pass),
            sk9_pass=bool(rq.sk9_pass),
            meets_jedec_1066=bool(rq.meets_jedec_ddr3l_1066_window),
            enforce_length_matching=True,
            byte_count=rq.sk2_total_signals,
            command_count=rq.sk4_total_paths,
            ref_board_area_mm2=self.config.ref_board_area_mm2,
            ref_alpha_area_mm2=self.config.ref_alpha_area_mm2,
        )

        elapsed = round(time.perf_counter() - t0, 3)
        return StageBFullOutcome(
            feasible=feasible,
            reward=reward,
            board_w_mm=b_w,
            board_h_mm=b_h,
            board_area_mm2=b_area,
            alpha_outline_area_mm2=alpha_area,
            convex_hull_area_mm2=hull_area,
            aabb_area_mm2=aabb_area,
            placement_density_pct=pd_pct,
            courtyard_overlap_mm2=ov_mm2,
            routed_nets=routed_nets,
            total_nets=total_nets,
            completion_rate=comp_rate,
            native_conflicts=native_conflicts,
            drc_errors=eff_err_for_pen,
            drc_unconnected=eff_unc_for_pen,
            drc_as_saved_errors=drc_saved_err,
            drc_as_saved_unconnected=drc_saved_unc,
            dual_drc_passed=dual_drc_ok,
            sink_paths_connected=sink_conn,
            sink_paths_expected=sink_exp,
            se_within_10pct_pct=se_10,
            diff_within_10pct_pct=diff_10,
            worst_multi_next_pct=worst_next,
            em_si_score_100=em_si,
            routing_quality_score_100=rq_s,
            placement_density_score_100=pd_s,
            routing_density_score_100=rd_s,
            composite_score_100=comp_s,
            total_hs_vias=total_vias,
            max_byte_lane_vias=max_bl_vias,
            max_acc_ck_vias=max_acc_vias,
            non_obtuse_bends=bad_bends,
            sk1_ps=round(_finite(rq.sk1_worst_diff_pair_ps), 4),
            sk2_ps=round(_finite(rq.sk2_worst_byte_dq_dqs_ps), 4),
            sk3_ps=round(_finite(rq.sk4_worst_acc_ck_ps), 4),
            total_wirelength_mm=round(_finite(rd.total_hs_wirelength_mm), 4),
            kappa_4l=round(_finite(kappa_4l_hint), 4),
            unrouted_pcb_path=str(in_pcb),
            routed_pcb_path=str(out_pcb),
            runtime_s=elapsed,
            backside_overshoot_mm=backside_ov_mm,
            sk2_total=rq.sk2_total_signals,
            acc_ck_total=rq.sk4_total_paths,
            sk2_worst_mm=round(_finite(rq.sk2_worst_byte_dq_dqs_mm, 99.0), 4),
            sk2_ug933_cnt=int(rq.sk2_pass_ug933_1p65mm_count),
            sk2_jedec_cnt=int(rq.sk2_pass_jedec_4p13mm_count),
            acc_ck_worst_mm=round(_finite(rq.acc_ck_worst_mm, 99.0), 4),
            acc_ck_jedec_cnt=int(rq.acc_ck_pass_jedec_20mm_count),
        )

    def step(
        self,
        action: DecodedRL4LayerAction,
        work_dir: Union[str, Path],
        *,
        candidate_tag: str = "cand",
    ) -> Tuple[StageASurrogateOutcome, Optional[StageBFullOutcome], float, bool]:
        """Execute full 2-stage episode step (Stage-A gate -> Stage-B full routing if feasible)."""
        wdir = Path(work_dir).resolve()
        wdir.mkdir(parents=True, exist_ok=True)
        unrouted_p = wdir / f"{candidate_tag}_unrouted.kicad_pcb"
        stage_a = self.evaluate_stage_a(action, unrouted_p)
        if not stage_a.feasible_stage_a:
            return stage_a, None, stage_a.surrogate_reward, False

        routed_p = wdir / f"{candidate_tag}_routed.kicad_pcb"
        stage_b = self.evaluate_stage_b(
            action,
            unrouted_p,
            routed_p,
            kappa_4l_hint=stage_a.kappa_4l,
        )
        return stage_a, stage_b, stage_b.reward, stage_b.feasible


def _stage_a_worker(job: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
    """Top-level picklable Stage-A worker for Windows ``spawn`` ``ProcessPoolExecutor``."""
    idx = int(job["index"])
    env = RL4LayerMinAreaEnv(RL4LayerEnvConfig.from_dict(job["env_config"]))
    action = DecodedRL4LayerAction.from_dict(job["action"])
    res = env.evaluate_stage_a(
        action,
        Path(job["output_unrouted_pcb"]),
        run_unrouted_drc=bool(job.get("run_unrouted_drc", False)),
        extract_post_state=bool(job.get("extract_post_state", False)),
    )
    return idx, res.to_dict()


def _stage_b_worker(job: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
    """Top-level picklable Stage-B worker for Windows ``spawn`` ``ProcessPoolExecutor``."""
    idx = int(job["index"])
    env = RL4LayerMinAreaEnv(RL4LayerEnvConfig.from_dict(job["env_config"]))
    action = DecodedRL4LayerAction.from_dict(job["action"])
    res = env.evaluate_stage_b(
        action,
        Path(job["unrouted_pcb"]),
        Path(job["output_routed_pcb"]),
        kappa_4l_hint=float(job.get("kappa_4l_hint", 0.0)),
        native_portfolio=int(job.get("native_portfolio", 1)),
        verbose=False,
    )
    return idx, res.to_dict()
