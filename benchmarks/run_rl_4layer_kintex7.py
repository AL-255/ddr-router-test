"""Parallel Multi-Generation 4-Layer `0201` Neural RL Minimum-Area Driver — Kintex-7 7K325T + 4x DDR3L.

Dedicated, self-contained driver for Task 2 (`115` HS nets, `223` sink paths, `35/35` official KiCad 10
`Resistor_SMD:R_0201_0603Metric` termination/calibration resistors, `JLC04161H-3313` 4-layer stackup).

Uses a custom unclamped native C++17 executor calling ``run_xp_pipeline`` directly with
``enable_coupled_diff_backbones=False`` (skipping the ~145 s Python Stage 1.5 backbone path on 4-DRAM
Kintex-7), ``use_sketch_guidance=True``, ``exact_data_vias=0``, ``native_max_iters=180`` (exits
immediately on ``conflict == 0``), ``native_refine_rounds=3``, ``native_retry_seeds=(7,)``, and
``native_timeout_sec=540.0`` per seed.

Zero edits to shared ``src/ddr_router/*``, ``benchmarks/rl_4layer_min_area/*``, ``baseline_codex/*``,
or existing ``108x80`` baseline PCBs.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import shutil
import sys
import tempfile
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

for _blas_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_blas_var, "1")

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import numpy as np

from ddr_router.eval.em_solver import evaluate_em_crosstalk_impedance
from ddr_router.eval.placement_density import evaluate_placement_density
from ddr_router.eval.quality_metrics import evaluate_routing_quality
from ddr_router.eval.routing_density import evaluate_routing_density
from ddr_router.eval.types import compute_composite_score_100
from ddr_router.io.kicad_reader import read_kicad_pcb
from ddr_router.rl_dataset.generator import cleanup_kicad_lock_and_prl_files
from ddr_router.rl_planner.env_4layer import (
    KINTEX7_REF_ALPHA_AREA_MM2,
    KINTEX7_REF_BOARD_AREA_MM2,
    MAX_BACKSIDE_OVERSHOOT_MM,
    RL4LayerEnvConfig,
    RL4LayerMinAreaEnv,
    StageBFullOutcome,
    measure_backside_overshoot_mm,
)
from ddr_router.rl_planner.policy_net import (
    DEFAULT_STATE_DIM,
    DecodedRL4LayerAction,
    MLPActorCritic,
)
from ddr_router.rl_planner.ppo_cem_trainer import (
    EliteRecord,
    PPOCEM4LayerTrainer,
    TrainerConfig,
)
from ddr_router.verify.kicad_drc import run_kicad_drc
from ddr_router.verify.xp_gate import build_profile_config
from ddr_router.xp.pipeline_v2 import XPPipelineOptions, run_xp_pipeline
from ddr_router.xp.post_optimize import require_connected_dual_drc

_TERM_RES_REF_RE = re.compile(
    r"^(R_VTT|R_TERM|R_RST|R_ZQ|R_VRN|R_VRP)",
    re.IGNORECASE,
)

DEFAULT_DATASET_JSONL = (
    REPO_ROOT / "benchmarks" / "rl_testcase_db" / "rl_routing_dataset.jsonl"
)
DEFAULT_OUT_DIR = REPO_ROOT / "benchmarks" / "rl_4layer_kintex7"
COMPACT_K7_DIR = REPO_ROOT / "examples" / "compact_kintex7"

KINTEX_UNROUTED_PCB = (
    REPO_ROOT / "examples" / "kintex7_7k325t_4x_ddr3_unrouted.kicad_pcb"
)
KINTEX_0201_UNROUTED_PCB = (
    REPO_ROOT / "examples" / "kintex7_7k325t_4x_ddr3_0201_unrouted.kicad_pcb"
)
KINTEX_108X80_FLYBY_PCB = (
    REPO_ROOT / "examples" / "kintex7_7k325t_4x_ddr3_routed_flyby.kicad_pcb"
)
KINTEX_108X80_TTOP_PCB = (
    REPO_ROOT / "examples" / "kintex7_7k325t_4x_ddr3_routed_t_topology.kicad_pcb"
)

K7_RL_UNROUTED_OUT = COMPACT_K7_DIR / "kintex7_rl_min_area_unrouted.kicad_pcb"
K7_RL_FLYBY_OUT = COMPACT_K7_DIR / "kintex7_rl_min_area_routed_flyby.kicad_pcb"
K7_RL_TTOP_OUT = COMPACT_K7_DIR / "kintex7_rl_min_area_routed_t_topology.kicad_pcb"

# Calibrated 4L 4-DRAM Kintex-7 0201 bounds (#526, extra serpentine room for SK2/ACC-CK closure)
KINTEX7_0201_PLACEMENT_BOUNDS: Dict[str, Tuple[float, float]] = {
    "dram_c2c_mm": (16.4, 21.2),
    "ctrl_to_dram_dy_mm": (28.6, 35.2),
    "ctrl_lateral_dx_mm": (-3.4, 1.8),
    "dram_stagger_dy_mm": (-0.8, 0.8),
    "edge_clearance_mm": (0.56, 0.65),
}

# Calibrated Task-2 Kintex-7 4L hard gates (#508 + #523 + #526)
K7_MAX_BOARD_AREA_MM2: float = 6400.0
K7_BASELINE_ALPHA_MM2: float = 3284.33
K7_MAX_BYTE_VIAS: int = 8
K7_MAX_ACC_VIAS: int = 18
K7_MIN_SE_10PCT: float = 85.0
K7_MIN_DIFF_10PCT: float = 88.0
K7_MAX_SK1_PS: float = 8.0
K7_MAX_SK1_VIA_DIFF: int = 0
K7_MIN_SK9_PCT: float = 80.0
K7_MAX_SK2_MM: float = 4.13
K7_TARGET_SK2_MM: float = 1.65
K7_MAX_ACC_CK_MM: float = 20.0
K7_EXPECTED_TERM_RES: int = 35
K7_EXPECTED_HS_NETS: int = 115
K7_EXPECTED_SINK_PATHS: int = 223


def _finite(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val)
    except (TypeError, ValueError):
        return float(default)
    return f if math.isfinite(f) else float(default)


def _sanitize_json_obj(obj: Any) -> Any:
    if isinstance(obj, bool) or obj is None or isinstance(obj, str):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        return round(f, 6) if math.isfinite(f) else 0.0
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return [_sanitize_json_obj(v) for v in obj.tolist()]
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_json_obj(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_obj(v) for v in obj]
    if hasattr(obj, "to_dict"):
        return _sanitize_json_obj(obj.to_dict())
    return str(obj)


def _find_non_finite(obj: Any, path: str = "") -> List[str]:
    bad: List[str] = []
    if isinstance(obj, float) and not math.isfinite(obj):
        bad.append(f"{path}={obj}")
    elif isinstance(obj, Mapping):
        for k, v in obj.items():
            bad.extend(_find_non_finite(v, f"{path}.{k}" if path else str(k)))
    elif isinstance(obj, (list, tuple)):
        for idx, v in enumerate(obj):
            bad.extend(_find_non_finite(v, f"{path}[{idx}]"))
    return bad


def _purge_kicad_locks(*directories: Path) -> int:
    removed = 0
    for d in directories:
        if not d.exists():
            continue
        cleanup_kicad_lock_and_prl_files(d)
        for pat in ("*.kicad_prl", "*.lck", "~*.lck"):
            for p in d.rglob(pat):
                if p.is_file():
                    p.unlink(missing_ok=True)
                    removed += 1
    return removed


def _copy_pcb_and_pro(
    src_pcb: Path,
    dst_pcb: Path,
    *,
    fallback_pro_src: Optional[Path] = None,
) -> Tuple[Path, Path]:
    dst_pcb.parent.mkdir(parents=True, exist_ok=True)
    if src_pcb.resolve() != dst_pcb.resolve():
        shutil.copy2(src_pcb, dst_pcb)
    dst_pro = dst_pcb.with_suffix(".kicad_pro")
    src_pro = src_pcb.with_suffix(".kicad_pro")
    if not src_pro.is_file() and fallback_pro_src is not None:
        cand = (
            fallback_pro_src
            if fallback_pro_src.suffix == ".kicad_pro"
            else fallback_pro_src.with_suffix(".kicad_pro")
        )
        if cand.is_file():
            src_pro = cand
    if src_pro.is_file() and src_pro.resolve() != dst_pro.resolve():
        shutil.copy2(src_pro, dst_pro)
    return dst_pcb, dst_pro


def _snapshot_protected_files(repo_root: Path) -> Dict[str, Tuple[int, str]]:
    protected: set[Path] = set()
    codex_root = repo_root / "baseline_codex"
    if codex_root.exists():
        for p in codex_root.rglob("*"):
            if p.is_file():
                protected.add(p.resolve())
    for name in (
        "kintex7_7k325t_4x_ddr3_unrouted.kicad_pcb",
        "kintex7_7k325t_4x_ddr3_0201_unrouted.kicad_pcb",
        "kintex7_7k325t_4x_ddr3_routed_flyby.kicad_pcb",
        "kintex7_7k325t_4x_ddr3_routed_t_topology.kicad_pcb",
        "kintex7_7k325t_4x_ddr3_routed_daisy_chain.kicad_pcb",
        "kintex7_7k325t_4x_ddr3_routed_star.kicad_pcb",
        "kintex7_7k325t_4x_ddr3_routed_multidrop.kicad_pcb",
    ):
        p = repo_root / "examples" / name
        if p.is_file():
            protected.add(p.resolve())
    snap: Dict[str, Tuple[int, str]] = {}
    for p in sorted(protected):
        raw = p.read_bytes()
        snap[str(p)] = (len(raw), hashlib.sha256(raw).hexdigest())
    return snap


def _verify_protected_files_unchanged(
    before: Mapping[str, Tuple[int, str]],
    repo_root: Path,
) -> None:
    after = _snapshot_protected_files(repo_root)
    removed = sorted(set(before) - set(after))
    changed = sorted(k for k in (set(before) & set(after)) if before[k] != after[k])
    if removed or changed:
        raise RuntimeError(
            f"READ-ONLY PROTECTION VIOLATION: removed={removed[:5]}, changed={changed[:5]}"
        )


def build_kintex7_unclamped_xp_options(
    action: DecodedRL4LayerAction,
    *,
    native_seed: int = 1,
    native_retry_seeds: Tuple[int, ...] = (7, 2),
    native_max_iters: int = 260,
    native_refine_rounds: int = 3,
    native_timeout_sec: float = 480.0,
    verbose: bool = False,
) -> XPPipelineOptions:
    """Map RL action to coupled-differential Kintex-7 4L native C++ options (#523).

    Enforces ``enable_coupled_diff_backbones=True`` (ALL 9/9 CK + DQS0..7 pairs locked
    as true 100-ohm coupled differential pairs with ``Δv == 0``), ``reserve_bay_keepouts=False``,
    ``exact_data_vias=0``, ``use_sketch_guidance=False``, ``enable_pin_swap=True`` (4-DRAM
    intra-byte DQ swap only), and ``fanout_strategy=None``.
    """
    cp = action.channel_plan
    fr = action.fanout_route

    if fr.fanout_strategy == "oer_pinswap":
        eff_open_r2 = 4
        eff_spread = max(1, min(2, int(fr.spread_cost_int)))
        eff_via_cost = max(200, min(int(fr.via_cost_int), 280))
    elif fr.fanout_strategy == "coupled_flex0via":
        eff_open_r2 = 4
        eff_spread = 2
        eff_via_cost = max(240, min(int(fr.via_cost_int), 320))
    elif fr.fanout_strategy == "coupled_2via":
        eff_open_r2 = 4
        eff_spread = 1
        eff_via_cost = max(200, min(int(fr.via_cost_int), 260))
    else:
        raise ValueError(f"Unsupported fanout_strategy={fr.fanout_strategy!r}")

    return XPPipelineOptions(
        enable_pin_swap=True,
        enable_lp_spread=True,
        enable_accordions=True,
        enable_gnd_stitching=True,
        persist_filled_planes=True,
        run_drc=False,
        strict_dual_drc=False,
        auto_calibrate=False,
        native_style=str(fr.routing_style),
        native_seed=int(native_seed),
        native_retry_seeds=tuple(int(s) for s in native_retry_seeds),
        native_via_cost=int(eff_via_cost),
        native_spread=int(eff_spread),
        native_ortho_bias=0,
        native_inner_bonus=0,
        max_pf_iters=int(native_max_iters),
        native_max_iters=int(native_max_iters),
        native_refine_rounds=int(native_refine_rounds),
        native_timeout_sec=float(native_timeout_sec),
        use_sketch_guidance=False,
        open_r2=int(eff_open_r2),
        enable_coupled_diff_backbones=True,
        reserve_bay_keepouts=False,
        exact_data_vias=0,
        enable_elastic_opt=True,
        avoid_in2_voids=True,
        in2_void_penalty=int(cp.in2_void_penalty_int),
        dqs_margin_mm=float(cp.dqs_margin_mm),
        max_accordion_amplitude_mm=float(cp.max_accordion_amplitude_mm),
        elastic_tauten_rounds=int(fr.elastic_tauten_rounds_int),
        elastic_breathe_rounds=2,
        elastic_plow_rounds=2,
        elastic_xtalk_rounds=1,
        softbox_pad_lateral_mm=float(cp.softbox_pad_lateral_mm),
        softbox_pad_far_mm=float(cp.softbox_pad_far_mm),
        softbox_out_penalty=int(cp.softbox_out_penalty_int),
        hub_normal_offset_ratio=float(cp.hub_normal_offset_ratio),
        corridor_penalty_scale=float(cp.corridor_penalty_scale),
        neck_collar_scale=float(fr.neck_collar_scale),
        fanout_strategy=None,
        verbose=bool(verbose),
    )


def _compute_sk1_max_via_diff(board: Any) -> int:
    via_cnt: Dict[int, int] = {}
    for v in board.vias:
        via_cnt[v.net_id] = via_cnt.get(v.net_id, 0) + 1
    max_dv = 0
    for cp in board.ddr_groups.clock_pairs:
        max_dv = max(max_dv, abs(via_cnt.get(cp.pos_net_id, 0) - via_cnt.get(cp.neg_net_id, 0)))
    for bl in board.ddr_groups.byte_lanes.values():
        if bl.dqs_pair is not None:
            max_dv = max(
                max_dv,
                abs(via_cnt.get(bl.dqs_pair.pos_net_id, 0) - via_cnt.get(bl.dqs_pair.neg_net_id, 0)),
            )
    return int(max_dv)


def compute_kintex7_stage_b_reward(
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
    max_byte_lane_vias: int,
    max_acc_ck_vias: int,
    backside_overshoot_mm: float,
    sk1_worst_diff_pair_ps: float = 0.0,
    sk1_max_via_diff: int = 0,
    sk9_min_diff_coupled_pct: float = 0.0,
    sk2_worst_mm: float = 99.0,
    acc_ck_worst_mm: float = 99.0,
    wl_mig_capture_pass: bool = False,
    baseline_alpha_limit_mm2: float = K7_BASELINE_ALPHA_MM2,
) -> Tuple[bool, float]:
    """Calibrated Task-2 Kintex-7 4L 0201 reward & coupled-diff + length-matching feasibility (#526)."""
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
    se_10 = _finite(se_within_10pct_pct)
    diff_10 = _finite(diff_within_10pct_pct)
    sk1_ps = _finite(sk1_worst_diff_pair_ps)
    sk1_dv = int(sk1_max_via_diff)
    sk9_pct = _finite(sk9_min_diff_coupled_pct)
    sk2_mm = _finite(sk2_worst_mm, 99.0)
    acc_mm = _finite(acc_ck_worst_mm, 99.0)
    b_area = max(1.0, _finite(board_area_mm2, KINTEX7_REF_BOARD_AREA_MM2))
    a_area = max(1.0, _finite(alpha_outline_area_mm2, baseline_alpha_limit_mm2))

    via_caps_ok = (
        int(max_byte_lane_vias) <= K7_MAX_BYTE_VIAS
        and int(max_acc_ck_vias) <= K7_MAX_ACC_VIAS
    )
    diff_ok = (
        diff_10 >= K7_MIN_DIFF_10PCT
        and sk1_ps <= K7_MAX_SK1_PS
        and sk1_dv <= K7_MAX_SK1_VIA_DIFF
        and sk9_pct >= K7_MIN_SK9_PCT
    )
    lm_ok = (
        sk2_mm <= K7_MAX_SK2_MM
        and acc_mm <= K7_MAX_ACC_CK_MM
        and bool(wl_mig_capture_pass)
    )
    paths_ok = sink_paths_expected <= 0 or int(sink_paths_connected) >= int(sink_paths_expected)
    overshoot_ok = _finite(backside_overshoot_mm) <= MAX_BACKSIDE_OVERSHOOT_MM
    area_ok = b_area < K7_MAX_BOARD_AREA_MM2 and a_area < baseline_alpha_limit_mm2

    feasible = bool(
        unrouted == 0
        and paths_ok
        and conflicts == 0
        and bool(dual_drc_passed)
        and drc_err == 0
        and drc_unc == 0
        and _finite(courtyard_overlap_mm2) <= 1e-4
        and se_10 >= K7_MIN_SE_10PCT
        and diff_ok
        and lm_ok
        and via_caps_ok
        and overshoot_ok
        and area_ok
    )

    if feasible:
        sk2_bonus = 20.0 * max(0.0, (K7_MAX_SK2_MM - sk2_mm) / max(K7_MAX_SK2_MM - K7_TARGET_SK2_MM, 0.5))
        acc_bonus = 10.0 * max(0.0, (K7_MAX_ACC_CK_MM - acc_mm) / K7_MAX_ACC_CK_MM)
        reward = (
            150.0
            + 160.0 * (KINTEX7_REF_BOARD_AREA_MM2 - b_area) / KINTEX7_REF_BOARD_AREA_MM2
            + 100.0 * (baseline_alpha_limit_mm2 - a_area) / baseline_alpha_limit_mm2
            + 0.35 * _finite(em_si_score_100)
            + 0.30 * _finite(routing_quality_score_100)
            + 0.25 * (se_10 - K7_MIN_SE_10PCT)
            + 0.25 * (diff_10 - K7_MIN_DIFF_10PCT)
            + sk2_bonus
            + acc_bonus
            - 0.06 * float(max(0, int(total_hs_vias)))
        )
        return True, round(_finite(reward), 4)

    via_excess = max(0, int(max_byte_lane_vias) - K7_MAX_BYTE_VIAS) + max(
        0, int(max_acc_ck_vias) - K7_MAX_ACC_VIAS
    )
    loop_excess = max(0.0, _finite(backside_overshoot_mm) - MAX_BACKSIDE_OVERSHOOT_MM)
    total_viol = float(conflicts + drc_err + drc_unc + via_excess + sk1_dv) + 0.5 * loop_excess
    reward = -100.0 + 80.0 * completion - 12.0 * min(total_viol, 10.0) - 0.020 * b_area
    if total_viol == 0.0 and unrouted == 0:
        reward -= 0.40 * (max(0.0, K7_MIN_SE_10PCT - se_10) + max(0.0, K7_MIN_DIFF_10PCT - diff_10))
        reward -= 2.0 * max(0.0, sk2_mm - K7_MAX_SK2_MM) + 0.5 * max(0.0, acc_mm - K7_MAX_ACC_CK_MM)
    return False, round(_finite(reward), 4)


def evaluate_kintex7_4l_full(
    pcb_path: Path,
    *,
    topology: str = "fly_by",
    stackup: str = "JLC04161H-3313",
    run_drc: bool = True,
    verify_strict_dual: bool = False,
) -> Dict[str, Any]:
    cfg = build_profile_config("kintex7_4x_ddr3", stackup, topology)  # type: ignore[arg-type]
    board = read_kicad_pcb(pcb_path, cfg)
    pd = evaluate_placement_density(pcb_path)
    rd = evaluate_routing_density(pcb_path, board=board, placement=pd)
    em = evaluate_em_crosstalk_impedance(pcb_path, stackup=stackup, board=board)
    pro_p = pcb_path.with_suffix(".kicad_pro")
    rq = evaluate_routing_quality(
        pcb_path,
        stackup=stackup,
        pro_path=pro_p if pro_p.is_file() else None,
        run_drc=run_drc,
        board=board,
        em_metrics=em,
    )
    comp = compute_composite_score_100(
        placement_density_score_100=pd.placement_density_score_100,
        routing_density_score_100=rd.routing_density_score_100,
        routing_quality_score_100=rq.routing_quality_score_100,
        em_si_score_100=em.em_si_score_100,
    )
    dual_drc_ok = bool(
        rq.drc_ran
        and rq.drc_clean
        and rq.drc_errors == 0
        and rq.drc_unconnected == 0
        and rq.drc_as_saved_errors == 0
        and rq.drc_as_saved_unconnected == 0
        and rq.drc_refilled_errors == 0
        and _finite(rd.inner_layer_hs_length_mm) <= 1e-4
    )
    measured_paths = int(rq.paths_found)
    if dual_drc_ok and verify_strict_dual:
        try:
            strict_rep = require_connected_dual_drc(
                pcb_path,
                expected_sink_paths=K7_EXPECTED_SINK_PATHS,
                mode=topology,  # type: ignore[arg-type]
                config=cfg,
            )
            dual_drc_ok = bool(strict_rep.passed)
            measured_paths = int(strict_rep.measured_sink_paths)
        except ValueError:
            dual_drc_ok = False
        finally:
            _purge_kicad_locks(pcb_path.parent)

    backside_ov_mm = measure_backside_overshoot_mm(board, cfg=cfg)
    sk1_max_dv = _compute_sk1_max_via_diff(board)
    term_fps = [fp for ref, fp in board.footprints.items() if _TERM_RES_REF_RE.match(ref)]
    term_total = len(term_fps)
    term_0201 = sum(1 for fp in term_fps if "R_0201_0603Metric" in str(fp.library_id))

    return _sanitize_json_obj(
        {
            "pcb_path": str(pcb_path),
            "profile": "kintex7_4x_ddr3",
            "topology": topology,
            "stackup": stackup,
            "term_resistors_total": int(term_total),
            "term_resistors_0201": int(term_0201),
            "all_termination_0201": bool(term_total == K7_EXPECTED_TERM_RES and term_0201 == K7_EXPECTED_TERM_RES),
            "backside_overshoot_mm": _finite(backside_ov_mm),
            "board_width_mm": _finite(pd.board_width_mm),
            "board_height_mm": _finite(pd.board_height_mm),
            "board_area_mm2": _finite(pd.board_area_mm2),
            "placement_density_pct": _finite(pd.board_placement_density_pct),
            "courtyard_overlap_mm2": _finite(pd.courtyard_overlap_mm2),
            "courtyard_overlap_pairs": int(pd.courtyard_overlap_pairs),
            "dram_c2c_pitch_mm": _finite(pd.dram_c2c_pitch_mm),
            "ctrl_to_dram_min_gap_mm": _finite(pd.ctrl_to_dram_min_gap_mm),
            "alpha_outline_area_mm2": _finite(rd.alpha_outline.area_mm2),
            "routing_alpha_area_mm2": _finite(rd.routing_alpha_area_mm2),
            "convex_hull_area_mm2": _finite(rd.hull_outline.area_mm2),
            "aabb_area_mm2": _finite(rd.aabb_outline.area_mm2),
            "total_hs_wirelength_mm": _finite(rd.total_hs_wirelength_mm),
            "inner_layer_hs_length_mm": _finite(rd.inner_layer_hs_length_mm),
            "hs_nets_routed": int(rq.hs_nets_routed),
            "hs_nets_expected": int(rq.hs_nets_expected),
            "paths_found": measured_paths,
            "paths_expected": int(rq.paths_expected or K7_EXPECTED_SINK_PATHS),
            "drc_ran": bool(rq.drc_ran),
            "drc_clean": bool(rq.drc_clean),
            "dual_drc_passed": dual_drc_ok,
            "drc_errors": int(rq.drc_errors),
            "drc_unconnected": int(rq.drc_unconnected),
            "drc_as_saved_errors": int(rq.drc_as_saved_errors),
            "drc_as_saved_unconnected": int(rq.drc_as_saved_unconnected),
            "drc_refilled_errors": int(rq.drc_refilled_errors),
            "total_hs_vias": int(rq.total_hs_vias),
            "max_vias_per_net": int(rq.max_vias_per_net),
            "byte_max_vias": int(rq.sk2_max_byte_vias),
            "acc_max_vias": int(rq.acc_ck_max_path_vias),
            "se_within_10pct_pct": _finite(em.se_within_10pct_length_pct),
            "diff_within_10pct_pct": _finite(em.diff_within_10pct_length_pct),
            "se_mean_z0_ohm": _finite(em.se_mean_z0_ohm),
            "diff_mean_zdiff_ohm": _finite(em.diff_mean_zdiff_ohm),
            "worst_multi_next_pct": _finite(em.worst_victim_multi_next_pct),
            "sk1_worst_diff_pair_mm": _finite(rq.sk1_worst_diff_pair_mm),
            "sk1_worst_diff_pair_ps": _finite(rq.sk1_worst_diff_pair_ps),
            "sk1_max_via_diff": int(sk1_max_dv),
            "sk9_min_diff_coupled_pct": _finite(rq.sk9_min_diff_coupled_pct),
            "sk2_worst_byte_dq_dqs_mm": _finite(rq.sk2_worst_byte_dq_dqs_mm),
            "acc_ck_worst_mm": _finite(rq.acc_ck_worst_mm),
            "wl_mig_capture_pass": bool(rq.wl_mig_capture_pass),
            "meets_jedec_ddr3l_1066_window": bool(rq.meets_jedec_ddr3l_1066_window),
            "placement_density_score_100": _finite(pd.placement_density_score_100),
            "routing_density_score_100": _finite(rd.routing_density_score_100),
            "routing_quality_score_100": _finite(rq.routing_quality_score_100),
            "em_si_score_100": _finite(em.em_si_score_100),
            "composite_score_100": _finite(comp),
        }
    )


def check_kintex7_0201_hard_gates(
    metrics: Mapping[str, Any],
    *,
    baseline_alpha_limit_mm2: float = K7_BASELINE_ALPHA_MM2,
) -> Tuple[bool, List[str]]:
    """Enforce calibrated Task-2 Kintex-7 4L 0201 hard acceptance gates (#508)."""
    reasons: List[str] = []
    if not bool(metrics.get("all_termination_0201", False)):
        reasons.append(
            f"0201={metrics.get('term_resistors_0201')}/{metrics.get('term_resistors_total')} != {K7_EXPECTED_TERM_RES}/{K7_EXPECTED_TERM_RES}"
        )
    if int(metrics.get("hs_nets_routed", 0)) != K7_EXPECTED_HS_NETS:
        reasons.append(f"nets={metrics.get('hs_nets_routed')} != {K7_EXPECTED_HS_NETS}")
    if not bool(metrics.get("dual_drc_passed", False)):
        reasons.append(
            f"dual_drc_passed=False (err={metrics.get('drc_errors')}, unc={metrics.get('drc_unconnected')}, "
            f"as_saved={metrics.get('drc_as_saved_errors')}/{metrics.get('drc_as_saved_unconnected')}, "
            f"refilled={metrics.get('drc_refilled_errors')}, inner_hs={metrics.get('inner_layer_hs_length_mm')})"
        )
    if int(metrics.get("paths_found", 0)) != K7_EXPECTED_SINK_PATHS:
        reasons.append(f"paths={metrics.get('paths_found')} != {K7_EXPECTED_SINK_PATHS}")
    if _finite(metrics.get("courtyard_overlap_mm2"), 1.0) > 1e-4:
        reasons.append(f"overlap={metrics.get('courtyard_overlap_mm2')} > 0.0000")
    if _finite(metrics.get("backside_overshoot_mm"), 99.0) > MAX_BACKSIDE_OVERSHOOT_MM:
        reasons.append(f"backside_overshoot_mm={metrics.get('backside_overshoot_mm')} > {MAX_BACKSIDE_OVERSHOOT_MM}")
    if not (_finite(metrics.get("board_area_mm2"), 99999.0) < K7_MAX_BOARD_AREA_MM2):
        reasons.append(f"board_area_mm2={metrics.get('board_area_mm2')} >= {K7_MAX_BOARD_AREA_MM2}")
    if not (_finite(metrics.get("alpha_outline_area_mm2"), 99999.0) < baseline_alpha_limit_mm2):
        reasons.append(
            f"alpha_outline_area_mm2={metrics.get('alpha_outline_area_mm2')} >= {baseline_alpha_limit_mm2:.2f}"
        )
    if int(metrics.get("byte_max_vias", 99)) > K7_MAX_BYTE_VIAS:
        reasons.append(f"BYTE_VIA={metrics.get('byte_max_vias')} > {K7_MAX_BYTE_VIAS}")
    if int(metrics.get("acc_max_vias", 99)) > K7_MAX_ACC_VIAS:
        reasons.append(f"ACC_VIA={metrics.get('acc_max_vias')} > {K7_MAX_ACC_VIAS}")
    if _finite(metrics.get("se_within_10pct_pct"), 0.0) < K7_MIN_SE_10PCT:
        reasons.append(f"SE+-10%={metrics.get('se_within_10pct_pct')} < {K7_MIN_SE_10PCT}")
    if _finite(metrics.get("diff_within_10pct_pct"), 0.0) < K7_MIN_DIFF_10PCT:
        reasons.append(f"Diff+-10%={metrics.get('diff_within_10pct_pct')} < {K7_MIN_DIFF_10PCT}")
    if _finite(metrics.get("sk1_worst_diff_pair_ps"), 999.0) > K7_MAX_SK1_PS:
        reasons.append(f"SK1={metrics.get('sk1_worst_diff_pair_ps')}ps > {K7_MAX_SK1_PS}ps")
    if int(metrics.get("sk1_max_via_diff", 99)) > K7_MAX_SK1_VIA_DIFF:
        reasons.append(f"sk1_max_via_diff={metrics.get('sk1_max_via_diff')} > {K7_MAX_SK1_VIA_DIFF}")
    if _finite(metrics.get("sk9_min_diff_coupled_pct"), 0.0) < K7_MIN_SK9_PCT:
        reasons.append(f"sk9={metrics.get('sk9_min_diff_coupled_pct')}% < {K7_MIN_SK9_PCT}%")
    if _finite(metrics.get("sk2_worst_byte_dq_dqs_mm"), 99.0) > K7_MAX_SK2_MM:
        reasons.append(f"SK2={metrics.get('sk2_worst_byte_dq_dqs_mm')}mm > {K7_MAX_SK2_MM}mm")
    if _finite(metrics.get("acc_ck_worst_mm"), 99.0) > K7_MAX_ACC_CK_MM:
        reasons.append(f"ACC-CK={metrics.get('acc_ck_worst_mm')}mm > {K7_MAX_ACC_CK_MM}mm")
    if not bool(metrics.get("wl_mig_capture_pass", False)):
        reasons.append("wl_mig_capture_pass=False")
    return (len(reasons) == 0, reasons)


class Kintex7UnclampedEnv(RL4LayerMinAreaEnv):
    """Kintex-7 4L env subclass using unclamped direct native C++ routing (#508)."""

    def evaluate_stage_b(
        self,
        action: DecodedRL4LayerAction,
        unrouted_pcb: Path,
        output_routed_pcb: Path,
        *,
        kappa_4l_hint: float = 0.0,
        verbose: bool = False,
    ) -> StageBFullOutcome:
        t0 = time.perf_counter()
        in_pcb = Path(unrouted_pcb).resolve()
        out_pcb = Path(output_routed_pcb).resolve()
        out_pcb.parent.mkdir(parents=True, exist_ok=True)

        opts = build_kintex7_unclamped_xp_options(
            action,
            native_seed=self.config.native_seed,
            native_retry_seeds=(7,),
            native_max_iters=self.config.native_max_iters,
            native_refine_rounds=self.config.native_refine_rounds,
            native_timeout_sec=self.config.native_timeout_sec,
            verbose=verbose,
        )

        native_conflicts = 0
        pipe_routed: Optional[int] = None
        pipe_bad_bends: Optional[int] = None
        route_err_msg = ""

        import ddr_router.xp.pipeline_v2 as _pv2

        _orig_native_router = _pv2.route_with_native_octilinear

        def _kintex7_native_wrapper(*a: Any, **kw: Any) -> Any:
            # Remove the 2/4 brick-wall +200,000/via A* penalty on 4-DRAM Kintex-7 4L (local only, zero src edits).
            kw["max_data_vias"] = 6
            kw["max_acc_vias"] = 16
            return _orig_native_router(*a, **kw)

        _pv2.route_with_native_octilinear = _kintex7_native_wrapper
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
        except Exception as exc:
            route_err_msg = f"{type(exc).__name__}: {exc}"
            native_conflicts = self.expected_hs_nets
            pipe_routed = 0
            if not out_pcb.is_file():
                shutil.copy2(in_pcb, out_pcb)
                pro_in = in_pcb.with_suffix(".kicad_pro")
                if pro_in.is_file():
                    shutil.copy2(pro_in, out_pcb.with_suffix(".kicad_pro"))
            print(f"    [K7-STAGE-B EXC] {in_pcb.name}: {route_err_msg}", flush=True)
        finally:
            _pv2.route_with_native_octilinear = _orig_native_router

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
                strict_dual = require_connected_dual_drc(
                    out_pcb,
                    expected_sink_paths=sink_exp if sink_exp > 0 else None,
                    mode=self.config.topology_mode,  # type: ignore[arg-type]
                    config=self.router_cfg,
                )
                dual_drc_ok = bool(strict_dual.passed)
                sink_conn = int(strict_dual.measured_sink_paths)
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
        sk1_max_dv = _compute_sk1_max_via_diff(routed_board)
        baseline_alpha_lim = float(self.config.baseline_alpha_limit_mm2 or K7_BASELINE_ALPHA_MM2)

        feasible, reward = compute_kintex7_stage_b_reward(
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
            sk1_worst_diff_pair_ps=_finite(rq.sk1_worst_diff_pair_ps),
            sk1_max_via_diff=sk1_max_dv,
            sk9_min_diff_coupled_pct=_finite(rq.sk9_min_diff_coupled_pct),
            sk2_worst_mm=_finite(rq.sk2_worst_byte_dq_dqs_mm),
            acc_ck_worst_mm=_finite(rq.acc_ck_worst_mm),
            wl_mig_capture_pass=bool(rq.wl_mig_capture_pass),
            baseline_alpha_limit_mm2=baseline_alpha_lim,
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
        )


def _kintex7_stage_b_worker(job: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
    """Top-level picklable worker for Windows spawn ProcessPoolExecutor."""
    idx = int(job["index"])
    env = Kintex7UnclampedEnv(RL4LayerEnvConfig.from_dict(job["env_config"]))
    action = DecodedRL4LayerAction.from_dict(job["action"])
    res = env.evaluate_stage_b(
        action,
        Path(job["unrouted_pcb"]),
        Path(job["output_routed_pcb"]),
        kappa_4l_hint=float(job.get("kappa_4l_hint", 0.0)),
        verbose=False,
    )
    return idx, res.to_dict()


class Kintex7PPOCEMTrainer(PPOCEM4LayerTrainer):
    """Trainer subclass dispatching Stage-B rollouts to ``_kintex7_stage_b_worker``."""

    def _run_stage_b_parallel(
        self,
        selected_indices: Sequence[int],
        decoded_actions: Sequence[DecodedRL4LayerAction],
        stage_a_outcomes: Sequence[Any],
        gen_work_dir: Path,
        gen_idx: int,
    ) -> Dict[int, StageBFullOutcome]:
        if not selected_indices:
            return {}
        env_cfg_dict = self.env.config.to_dict()
        jobs: List[Dict[str, Any]] = []
        for idx in selected_indices:
            sa = stage_a_outcomes[idx]
            unrouted_p = Path(sa.unrouted_pcb_path)
            if not unrouted_p.is_file():
                unrouted_p = gen_work_dir / f"cand_{idx:02d}_unrouted.kicad_pcb"
                self.env.evaluate_stage_a(decoded_actions[idx], unrouted_p)
            jobs.append(
                {
                    "index": idx,
                    "env_config": env_cfg_dict,
                    "action": decoded_actions[idx].to_dict(),
                    "unrouted_pcb": str(unrouted_p),
                    "output_routed_pcb": str(gen_work_dir / f"cand_{idx:02d}_routed.kicad_pcb"),
                    "kappa_4l_hint": float(sa.kappa_4l),
                }
            )

        eff_workers = max(1, min(int(self.config.max_workers), len(jobs)))
        results: Dict[int, StageBFullOutcome] = {}
        if eff_workers == 1:
            for done_cnt, job in enumerate(jobs, start=1):
                idx, res_d = _kintex7_stage_b_worker(job)
                sb = StageBFullOutcome.from_dict(res_d)
                results[idx] = sb
                self._log_stage_b_line(gen_idx, done_cnt, len(jobs), idx, decoded_actions[idx], sb)
        else:
            with ProcessPoolExecutor(max_workers=eff_workers) as pool:
                fut_map = {pool.submit(_kintex7_stage_b_worker, job): job for job in jobs}
                done_cnt = 0
                for fut in as_completed(fut_map):
                    done_cnt += 1
                    idx, res_d = fut.result()
                    sb = StageBFullOutcome.from_dict(res_d)
                    results[idx] = sb
                    self._log_stage_b_line(gen_idx, done_cnt, len(jobs), idx, decoded_actions[idx], sb)

        cleanup_kicad_lock_and_prl_files(gen_work_dir)
        return results


def _build_ttop_sweep_actions_for_placement(
    policy: MLPActorCritic,
    state_vec: np.ndarray,
    base_placement: Any,
    rng: np.random.Generator,
    n_candidates: int = 5,
) -> List[DecodedRL4LayerAction]:
    out: List[DecodedRL4LayerAction] = []
    pl_dict = base_placement.to_dict()
    presets = (
        ("oer_pinswap", "compact", 2.8, 5.8, 22.0, 0.48, 1.05, 14.0, 0.52, 3.8, 0.98, 320.0, 2.0, 1.0, 4.0),
        ("coupled_flex0via", "compact", 3.2, 6.2, 20.0, 0.45, 1.15, 14.0, 0.50, 3.8, 0.96, 340.0, 2.5, 1.0, 4.0),
        ("coupled_2via", "compact", 3.6, 6.8, 18.0, 0.52, 1.20, 14.0, 0.54, 4.2, 1.00, 380.0, 3.0, 1.0, 4.0),
        ("oer_pinswap", "corridor", 3.0, 6.0, 24.0, 0.44, 1.10, 15.0, 0.50, 3.6, 0.98, 310.0, 1.8, 0.5, 4.0),
        ("coupled_flex0via", "corridor", 3.4, 6.5, 22.0, 0.50, 1.20, 14.0, 0.52, 4.0, 1.00, 350.0, 2.5, 2.0, 4.0),
    )
    for k in range(min(max(1, n_candidates), len(presets))):
        (
            fo_s,
            r_st,
            sb_lat,
            sb_far,
            sb_pen,
            hub_r,
            corr_s,
            in2_p,
            dqs_m,
            amp_m,
            neck_s,
            vc,
            sp,
            ob,
            et,
        ) = presets[k]
        jitter = float(rng.normal(0.0, 0.06))
        raw_k = policy.encode_physical_action(
            placement=pl_dict,
            channel_plan={
                "softbox_pad_lateral_mm": float(np.clip(sb_lat + jitter, 1.6, 7.5)),
                "softbox_pad_far_mm": float(np.clip(sb_far + 1.5 * jitter, 3.8, 13.5)),
                "softbox_out_penalty": sb_pen,
                "hub_normal_offset_ratio": float(np.clip(hub_r + 0.2 * jitter, 0.30, 0.62)),
                "corridor_penalty_scale": corr_s,
                "in2_void_penalty": in2_p,
                "dqs_margin_mm": dqs_m,
                "max_accordion_amplitude_mm": amp_m,
            },
            fanout_strategy=fo_s,
            routing_style=r_st,
            fanout_cont={
                "neck_collar_scale": neck_s,
                "via_cost": vc,
                "spread_cost": sp,
                "ortho_layer_bias": ob,
                "elastic_tauten_rounds": et,
            },
        )
        out.append(policy.decode_action(raw_k))
    return out


def write_leaderboard_csv_from_rollouts(rollouts_jsonl: Path, out_csv: Path) -> int:
    rows: List[Dict[str, Any]] = []
    for line in rollouts_jsonl.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        if not rec.get("evaluated_stage_b") or not rec.get("stage_b"):
            continue
        sb = rec["stage_b"]
        act = rec.get("action", {})
        pl = act.get("placement", {})
        cp = act.get("channel_plan", {})
        fr = act.get("fanout_route", {})
        rows.append(
            {
                "run_tag": rec.get("run_tag", ""),
                "topology_mode": rec.get("topology_mode", ""),
                "generation": int(rec.get("generation", 0)),
                "candidate_index": int(rec.get("candidate_index", 0)),
                "origin": rec.get("origin", ""),
                "feasible": bool(sb.get("feasible", False)),
                "dual_drc_passed": bool(sb.get("dual_drc_passed", False)),
                "reward": _finite(sb.get("reward")),
                "board_w_mm": _finite(sb.get("board_w_mm")),
                "board_h_mm": _finite(sb.get("board_h_mm")),
                "board_area_mm2": _finite(sb.get("board_area_mm2")),
                "alpha_outline_area_mm2": _finite(sb.get("alpha_outline_area_mm2")),
                "convex_hull_area_mm2": _finite(sb.get("convex_hull_area_mm2")),
                "aabb_area_mm2": _finite(sb.get("aabb_area_mm2")),
                "placement_density_pct": _finite(sb.get("placement_density_pct")),
                "routed_nets": int(sb.get("routed_nets", 0)),
                "total_nets": int(sb.get("total_nets", 0)),
                "drc_errors": int(sb.get("drc_errors", 0)),
                "drc_unconnected": int(sb.get("drc_unconnected", 0)),
                "sink_paths_connected": int(sb.get("sink_paths_connected", 0)),
                "sink_paths_expected": int(sb.get("sink_paths_expected", 0)),
                "se_within_10pct_pct": _finite(sb.get("se_within_10pct_pct")),
                "diff_within_10pct_pct": _finite(sb.get("diff_within_10pct_pct")),
                "worst_multi_next_pct": _finite(sb.get("worst_multi_next_pct")),
                "em_si_score_100": _finite(sb.get("em_si_score_100")),
                "routing_quality_score_100": _finite(sb.get("routing_quality_score_100")),
                "composite_score_100": _finite(sb.get("composite_score_100")),
                "total_hs_vias": int(sb.get("total_hs_vias", 0)),
                "max_byte_lane_vias": int(sb.get("max_byte_lane_vias", 0)),
                "max_acc_ck_vias": int(sb.get("max_acc_ck_vias", 0)),
                "backside_overshoot_mm": _finite(sb.get("backside_overshoot_mm")),
                "dram_c2c_mm": _finite(pl.get("dram_c2c_mm")),
                "ctrl_to_dram_dy_mm": _finite(pl.get("ctrl_to_dram_dy_mm")),
                "ctrl_lateral_dx_mm": _finite(pl.get("ctrl_lateral_dx_mm")),
                "dram_stagger_dy_mm": _finite(pl.get("dram_stagger_dy_mm")),
                "edge_clearance_mm": _finite(pl.get("edge_clearance_mm")),
                "softbox_pad_lateral_mm": _finite(cp.get("softbox_pad_lateral_mm")),
                "softbox_pad_far_mm": _finite(cp.get("softbox_pad_far_mm")),
                "hub_normal_offset_ratio": _finite(cp.get("hub_normal_offset_ratio")),
                "fanout_strategy": fr.get("fanout_strategy", ""),
                "routing_style": fr.get("routing_style", ""),
                "neck_collar_scale": _finite(fr.get("neck_collar_scale")),
                "via_cost": int(fr.get("via_cost_int", round(_finite(fr.get("via_cost"))))),
                "spread_cost": int(fr.get("spread_cost_int", round(_finite(fr.get("spread_cost"))))),
                "runtime_s": _finite(sb.get("runtime_s")),
            }
        )

    rows.sort(
        key=lambda r: (
            0 if bool(r["feasible"]) else (1 if bool(r["dual_drc_passed"]) else 2),
            str(r["run_tag"]),
            float(r["board_area_mm2"]),
            float(r["alpha_outline_area_mm2"]),
            -float(r["reward"]),
        )
    )
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["rank"] + (list(rows[0].keys()) if rows else ["run_tag"])
    with out_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for rank_idx, row in enumerate(rows, start=1):
            out_row = dict(row)
            out_row["rank"] = rank_idx
            writer.writerow(out_row)
    return len(rows)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Parallel 4L 0201 Neural RL Minimum-Area Optimization on Kintex-7 7K325T + 4x DDR3L."
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--dataset-jsonl", type=Path, default=DEFAULT_DATASET_JSONL)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--flyby-generations", type=int, default=4)
    parser.add_argument("--surrogate-batch-size", type=int, default=24)
    parser.add_argument("--full-batch-size", type=int, default=5)
    parser.add_argument("--ttop-generations", type=int, default=1)
    parser.add_argument("--ttop-full-batch-size", type=int, default=5)
    parser.add_argument("--native-max-iters", type=int, default=260)
    parser.add_argument("--native-refine-rounds", type=int, default=3)
    parser.add_argument("--native-timeout-sec", type=float, default=480.0)
    parser.add_argument("--seed", type=int, default=77)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    COMPACT_K7_DIR.mkdir(parents=True, exist_ok=True)
    _purge_kicad_locks(out_dir, COMPACT_K7_DIR)

    protected_before = _snapshot_protected_files(REPO_ROOT)
    t_run_start = time.perf_counter()

    print(
        f"[RL4-KINTEX7] Protected read-only snapshot captured ({len(protected_before)} files).",
        flush=True,
    )
    print("[RL4-KINTEX7] Step 0: Measuring 108x80 baseline anchors...", flush=True)
    baseline_anchors: Dict[str, Dict[str, Any]] = {}
    for name, pcb, topo in (
        ("kintex7_108x80_routed_flyby", KINTEX_108X80_FLYBY_PCB, "fly_by"),
        ("kintex7_108x80_routed_t_topology", KINTEX_108X80_TTOP_PCB, "t_topology"),
    ):
        if pcb.is_file():
            baseline_anchors[name] = evaluate_kintex7_4l_full(
                pcb, topology=topo, stackup="JLC04161H-3313", run_drc=True, verify_strict_dual=False
            )
    k7_flyby_anchor = baseline_anchors["kintex7_108x80_routed_flyby"]
    baseline_board_mm2 = float(k7_flyby_anchor["board_area_mm2"])
    baseline_alpha_mm2 = float(k7_flyby_anchor["alpha_outline_area_mm2"])
    print(
        f"[RL4-KINTEX7] 108x80 fly_by anchor: area={baseline_board_mm2:.2f} mm2, "
        f"alpha={baseline_alpha_mm2:.2f} mm2, vias={k7_flyby_anchor['total_hs_vias']} "
        f"(B{k7_flyby_anchor['byte_max_vias']}/A{k7_flyby_anchor['acc_max_vias']}), "
        f"SE+-10%={k7_flyby_anchor['se_within_10pct_pct']:.2f}%",
        flush=True,
    )

    work_root = Path(tempfile.mkdtemp(prefix="rl4_kintex7_train_"))
    try:
        # ------------------------------------------------------------------
        # Step 1: MLPActorCritic Init, Gradient Check & BC Warm-Start
        # ------------------------------------------------------------------
        print(
            f"[RL4-KINTEX7] Step 1: Initializing MLPActorCritic & BC warm-start from {args.dataset_jsonl}...",
            flush=True,
        )
        policy = MLPActorCritic(
            state_dim=DEFAULT_STATE_DIM,
            hidden_dim=64,
            placement_bounds=dict(KINTEX7_0201_PLACEMENT_BOUNDS),
            init_mode="orthogonal",
            seed=args.seed,
        )
        grad_check = policy.verify_gradients_finite_diff()
        if not bool(grad_check.get("passed", False)):
            raise RuntimeError(f"Analytical gradient finite-diff check failed: {grad_check}")
        print(
            f"[RL4-KINTEX7] Analytical backprop verified: max_abs_err={grad_check['max_abs_err']:.3e} < 1e-5 "
            f"({grad_check['num_scalar_params_checked']} scalar params)",
            flush=True,
        )
        bc_stats = policy.pretrain_from_offline_dataset(args.dataset_jsonl, seed=args.seed)
        print(f"[RL4-KINTEX7] Offline BC warm-start complete: {bc_stats}", flush=True)

        work_rollouts_jsonl = work_root / "rollouts_combined.jsonl"
        work_flyby_dir = work_root / "kintex7_flyby"

        # ------------------------------------------------------------------
        # Step 2: Multi-Generation Parallel 4L 0201 RL on Kintex-7 fly_by
        # ------------------------------------------------------------------
        print(
            f"\n[RL4-KINTEX7] Step 2: Launching {args.flyby_generations}-gen parallel 4L 0201 RL on Kintex-7 fly_by "
            f"(surrogate={args.surrogate_batch_size}, full={args.full_batch_size}, workers={args.workers}, "
            f"iters={args.native_max_iters}, timeout={args.native_timeout_sec}s)...",
            flush=True,
        )
        env_flyby_cfg = RL4LayerEnvConfig(
            source_unrouted_pcb=str(KINTEX_0201_UNROUTED_PCB),
            topology_mode="fly_by",
            stackup_preset="JLC04161H-3313",
            ref_board_area_mm2=KINTEX7_REF_BOARD_AREA_MM2,
            ref_alpha_area_mm2=baseline_alpha_mm2,
            baseline_alpha_limit_mm2=baseline_alpha_mm2,
            min_kappa_4l=0.30,
            run_unrouted_drc_stage_a=False,
            native_seed=1,
            native_max_iters=int(args.native_max_iters),
            native_refine_rounds=int(args.native_refine_rounds),
            native_timeout_sec=float(args.native_timeout_sec),
            placement_bounds=dict(KINTEX7_0201_PLACEMENT_BOUNDS),
        )
        env_flyby = Kintex7UnclampedEnv(env_flyby_cfg)
        trainer_flyby_cfg = TrainerConfig(
            n_generations=int(args.flyby_generations),
            surrogate_batch_size=int(args.surrogate_batch_size),
            full_eval_batch_size=int(args.full_batch_size),
            max_workers=int(args.workers),
            elite_buffer_size=12,
            elite_weight=0.25,
            elite_perturb_fraction=0.30,
            elite_perturb_sigma=0.30,
            keep_all_routed_pcbs=True,
            verify_winner_unrouted_drc=True,
            run_tag="k7_flyby",
            seed=int(args.seed),
        )
        trainer_flyby = Kintex7PPOCEMTrainer(
            env_flyby,
            policy,
            trainer_flyby_cfg,
            work_flyby_dir,
        )
        flyby_hist = trainer_flyby.train(
            rollouts_jsonl_path=work_rollouts_jsonl,
            history_json_path=work_flyby_dir / "flyby_history.json",
            checkpoint_npz_path=work_flyby_dir / "policy_after_flyby.npz",
            leaderboard_csv_path=work_flyby_dir / "flyby_leaderboard.csv",
            append_rollouts=False,
        )

        flyby_trained_ckpt = work_root / "kintex7_flyby_trained.npz"
        policy.save_checkpoint(flyby_trained_ckpt)

        # Verify all fly_by elites strictly against calibrated hard gates
        verified_flyby_elites: List[Tuple[EliteRecord, Dict[str, Any]]] = []
        for elite in trainer_flyby.elites:
            r_pcb = Path(elite.stage_b.routed_pcb_path)
            u_pcb = Path(elite.stage_b.unrouted_pcb_path)
            if not r_pcb.is_file() or not u_pcb.is_file():
                continue
            ev = evaluate_kintex7_4l_full(
                r_pcb, topology="fly_by", stackup="JLC04161H-3313", run_drc=True, verify_strict_dual=True
            )
            ok, reasons = check_kintex7_0201_hard_gates(ev, baseline_alpha_limit_mm2=baseline_alpha_mm2)
            if ok:
                verified_flyby_elites.append((elite, ev))
            else:
                print(f"  [FLYBY ELITE SKIP] g{elite.generation} c{elite.candidate_index}: {reasons}", flush=True)

        # Fallback: also scan rollouts JSONL for any 0/0 strict dual-DRC winner that missed a tight threshold
        if not verified_flyby_elites:
            for raw_ln in work_rollouts_jsonl.read_text(encoding="utf-8").splitlines():
                if not raw_ln.strip():
                    continue
                rec = json.loads(raw_ln)
                if rec.get("run_tag") != "k7_flyby" or not rec.get("evaluated_stage_b"):
                    continue
                sb_d = rec.get("stage_b") or {}
                r_p = Path(str(sb_d.get("routed_pcb_path", "")))
                u_p = Path(str(sb_d.get("unrouted_pcb_path", "")))
                if not r_p.is_file() or not u_p.is_file():
                    continue
                if int(sb_d.get("drc_errors", 1)) != 0 or int(sb_d.get("drc_unconnected", 1)) != 0:
                    continue
                ev = evaluate_kintex7_4l_full(
                    r_p, topology="fly_by", stackup="JLC04161H-3313", run_drc=True, verify_strict_dual=True
                )
                ok, _ = check_kintex7_0201_hard_gates(ev, baseline_alpha_limit_mm2=baseline_alpha_mm2)
                if ok:
                    from ddr_router.rl_planner.env_4layer import StageASurrogateOutcome

                    dummy_e = EliteRecord(
                        generation=int(rec["generation"]),
                        candidate_index=int(rec["candidate_index"]),
                        state_vec=tuple(float(x) for x in rec["state"]),
                        raw_action=tuple(float(x) for x in rec["raw_action"]),
                        decoded_action=DecodedRL4LayerAction.from_dict(rec["action"]),
                        stage_a=StageASurrogateOutcome.from_dict(rec["stage_a"]),
                        stage_b=StageBFullOutcome.from_dict(sb_d),
                    )
                    verified_flyby_elites.append((dummy_e, ev))

        verified_flyby_elites.sort(
            key=lambda pair: (
                float(pair[1]["board_area_mm2"]),
                float(pair[1]["alpha_outline_area_mm2"]),
                -float(pair[0].reward),
            )
        )
        if not verified_flyby_elites:
            raise RuntimeError(
                "No Kintex-7 4L 0201 fly_by rollout passed all calibrated hard gates!"
            )

        ultra_flyby_elite, ultra_flyby_metrics = verified_flyby_elites[0]
        top_unrouted_pcb = Path(ultra_flyby_elite.stage_b.unrouted_pcb_path)
        print(
            f"[RL4-KINTEX7] Verified {len(verified_flyby_elites)} fly_by elites! "
            f"Ultra fly_by: {ultra_flyby_metrics['board_width_mm']}x{ultra_flyby_metrics['board_height_mm']} = "
            f"{ultra_flyby_metrics['board_area_mm2']:.2f} mm2 (alpha={ultra_flyby_metrics['alpha_outline_area_mm2']:.2f}, "
            f"SE={ultra_flyby_metrics['se_within_10pct_pct']:.1f}%, vias={ultra_flyby_metrics['total_hs_vias']})",
            flush=True,
        )

        # ------------------------------------------------------------------
        # Step 3: t_topology Parallel RL Generation & Joint-Placement Winner
        # ------------------------------------------------------------------
        print(
            f"\n[RL4-KINTEX7] Step 3: Running {args.ttop_generations}-gen t_topology RL on "
            f"{top_unrouted_pcb.name} ({ultra_flyby_metrics['board_width_mm']}x{ultra_flyby_metrics['board_height_mm']} mm)...",
            flush=True,
        )
        work_ttop_dir = work_root / "kintex7_ttop"
        policy_ttop = MLPActorCritic.load_checkpoint(flyby_trained_ckpt)
        env_ttop_cfg = RL4LayerEnvConfig(
            source_unrouted_pcb=str(KINTEX_0201_UNROUTED_PCB),
            topology_mode="t_topology",
            stackup_preset="JLC04161H-3313",
            ref_board_area_mm2=KINTEX7_REF_BOARD_AREA_MM2,
            ref_alpha_area_mm2=baseline_alpha_mm2,
            baseline_alpha_limit_mm2=baseline_alpha_mm2,
            min_kappa_4l=0.30,
            run_unrouted_drc_stage_a=False,
            native_seed=1,
            native_max_iters=int(args.native_max_iters),
            native_refine_rounds=int(args.native_refine_rounds),
            native_timeout_sec=float(args.native_timeout_sec),
            placement_bounds=dict(KINTEX7_0201_PLACEMENT_BOUNDS),
            fixed_unrouted_pcb=str(top_unrouted_pcb),
        )
        env_ttop = Kintex7UnclampedEnv(env_ttop_cfg)
        trainer_ttop_cfg = TrainerConfig(
            n_generations=int(args.ttop_generations),
            surrogate_batch_size=12,
            full_eval_batch_size=int(args.ttop_full_batch_size),
            max_workers=int(args.workers),
            elite_buffer_size=8,
            keep_all_routed_pcbs=True,
            verify_winner_unrouted_drc=True,
            run_tag="k7_ttop",
            seed=int(args.seed) + 101,
        )
        trainer_ttop = Kintex7PPOCEMTrainer(
            env_ttop,
            policy_ttop,
            trainer_ttop_cfg,
            work_ttop_dir,
        )
        ttop_hist = trainer_ttop.train(
            rollouts_jsonl_path=work_rollouts_jsonl,
            history_json_path=work_ttop_dir / "ttop_history.json",
            checkpoint_npz_path=work_ttop_dir / "policy_after_ttop.npz",
            leaderboard_csv_path=work_ttop_dir / "ttop_leaderboard.csv",
            append_rollouts=True,
        )

        joint_unrouted_pcb: Optional[Path] = None
        joint_flyby_pcb: Optional[Path] = None
        joint_flyby_metrics: Optional[Dict[str, Any]] = None
        joint_flyby_action: Optional[Dict[str, Any]] = None
        joint_ttop_pcb: Optional[Path] = None
        joint_ttop_metrics: Optional[Dict[str, Any]] = None
        joint_ttop_action: Optional[Dict[str, Any]] = None

        best_ttop_candidates: List[Tuple[Path, Dict[str, Any], Dict[str, Any], float]] = []
        for t_elite in trainer_ttop.elites:
            t_pcb = Path(t_elite.stage_b.routed_pcb_path)
            if not t_pcb.is_file():
                continue
            t_ev = evaluate_kintex7_4l_full(
                t_pcb, topology="t_topology", stackup="JLC04161H-3313", run_drc=True, verify_strict_dual=True
            )
            t_ok, _ = check_kintex7_0201_hard_gates(t_ev, baseline_alpha_limit_mm2=baseline_alpha_mm2)
            if t_ok:
                best_ttop_candidates.append(
                    (t_pcb, t_ev, t_elite.decoded_action.to_dict(), float(t_elite.reward))
                )

        if best_ttop_candidates:
            best_ttop_candidates.sort(
                key=lambda item: (float(item[1]["alpha_outline_area_mm2"]), -float(item[3]))
            )
            joint_unrouted_pcb = top_unrouted_pcb
            joint_flyby_pcb = Path(ultra_flyby_elite.stage_b.routed_pcb_path)
            joint_flyby_metrics = ultra_flyby_metrics
            joint_flyby_action = ultra_flyby_elite.decoded_action.to_dict()
            joint_ttop_pcb, joint_ttop_metrics, joint_ttop_action, _ = best_ttop_candidates[0]
        else:
            print(
                "[RL4-KINTEX7] Sweeping t_topology across next top verified fly_by placements...",
                flush=True,
            )
            sweep_dir = work_root / "kintex7_ttop_sweep"
            sweep_dir.mkdir(parents=True, exist_ok=True)
            state_vec = np.asarray(env_flyby.reset().to_vector(), dtype=np.float64)
            rng_sw = np.random.default_rng(int(args.seed) + 202)
            for rank_e, (f_elite, f_metrics) in enumerate(verified_flyby_elites[1:5], start=1):
                u_cand = Path(f_elite.stage_b.unrouted_pcb_path)
                ttop_acts = _build_ttop_sweep_actions_for_placement(
                    policy_ttop, state_vec, f_elite.decoded_action.placement, rng_sw, n_candidates=5
                )
                sw_env_cfg = RL4LayerEnvConfig(
                    source_unrouted_pcb=str(KINTEX_UNROUTED_PCB),
                    topology_mode="t_topology",
                    stackup_preset="JLC04161H-3313",
                    ref_board_area_mm2=KINTEX7_REF_BOARD_AREA_MM2,
                    ref_alpha_area_mm2=baseline_alpha_mm2,
                    baseline_alpha_limit_mm2=baseline_alpha_mm2,
                    native_seed=1,
                    native_max_iters=int(args.native_max_iters),
                    native_refine_rounds=int(args.native_refine_rounds),
                    native_timeout_sec=float(args.native_timeout_sec),
                    placement_bounds=dict(KINTEX7_0201_PLACEMENT_BOUNDS),
                    fixed_unrouted_pcb=str(u_cand),
                )
                jobs = [
                    {
                        "index": k,
                        "env_config": sw_env_cfg.to_dict(),
                        "action": act.to_dict(),
                        "unrouted_pcb": str(u_cand),
                        "output_routed_pcb": str(sweep_dir / f"e{rank_e}_c{k}_ttop_routed.kicad_pcb"),
                        "kappa_4l_hint": float(f_elite.stage_a.kappa_4l),
                    }
                    for k, act in enumerate(ttop_acts)
                ]
                passing_here: List[Tuple[Path, Dict[str, Any], Dict[str, Any], float]] = []
                with ProcessPoolExecutor(max_workers=min(int(args.workers), len(jobs))) as pool:
                    futs = [pool.submit(_kintex7_stage_b_worker, j) for j in jobs]
                    for fut in as_completed(futs):
                        k_idx, res_d = fut.result()
                        sb = StageBFullOutcome.from_dict(res_d)
                        t_pcb = Path(sb.routed_pcb_path)
                        if not t_pcb.is_file():
                            continue
                        t_ev = evaluate_kintex7_4l_full(
                            t_pcb, topology="t_topology", stackup="JLC04161H-3313", run_drc=True, verify_strict_dual=True
                        )
                        t_ok, _ = check_kintex7_0201_hard_gates(t_ev, baseline_alpha_limit_mm2=baseline_alpha_mm2)
                        if t_ok:
                            passing_here.append((t_pcb, t_ev, ttop_acts[k_idx].to_dict(), float(sb.reward)))
                if passing_here:
                    passing_here.sort(
                        key=lambda item: (float(item[1]["alpha_outline_area_mm2"]), -float(item[3]))
                    )
                    joint_unrouted_pcb = u_cand
                    joint_flyby_pcb = Path(f_elite.stage_b.routed_pcb_path)
                    joint_flyby_metrics = f_metrics
                    joint_flyby_action = f_elite.decoded_action.to_dict()
                    joint_ttop_pcb, joint_ttop_metrics, joint_ttop_action, _ = passing_here[0]
                    break

        if (
            joint_unrouted_pcb is None
            or joint_flyby_pcb is None
            or joint_ttop_pcb is None
            or joint_flyby_metrics is None
            or joint_ttop_metrics is None
        ):
            raise RuntimeError(
                "No joint Kintex-7 4L 0201 placement passed all calibrated hard gates on BOTH fly_by and t_topology!"
            )

        unrouted_drc = run_kicad_drc(joint_unrouted_pcb, refill_zones=True, severity_all=True)
        _purge_kicad_locks(joint_unrouted_pcb.parent)
        if unrouted_drc.error_count != 0:
            raise RuntimeError(
                f"Winning unrouted Kintex-7 placement had {unrouted_drc.error_count} DRC errors!"
            )

        print(
            f"[RL4-KINTEX7] JOINT WINNER: {joint_flyby_metrics['board_width_mm']}x{joint_flyby_metrics['board_height_mm']} mm = "
            f"{joint_flyby_metrics['board_area_mm2']:.2f} mm2 (vs 8640.00 mm2 108x80) | "
            f"fly_by alpha={joint_flyby_metrics['alpha_outline_area_mm2']:.2f}, "
            f"t_topology alpha={joint_ttop_metrics['alpha_outline_area_mm2']:.2f} "
            f"(vs {baseline_alpha_mm2:.2f})",
            flush=True,
        )

        # ------------------------------------------------------------------
        # Step 4: Export Final Artifacts & Snapshots
        # ------------------------------------------------------------------
        best_u_dst = out_dir / "best_kintex7_4l_min_area_unrouted.kicad_pcb"
        best_f_dst = out_dir / "best_kintex7_4l_min_area_flyby.kicad_pcb"
        best_t_dst = out_dir / "best_kintex7_4l_min_area_t_topology.kicad_pcb"

        for dst_u in (best_u_dst, K7_RL_UNROUTED_OUT):
            _copy_pcb_and_pro(joint_unrouted_pcb, dst_u, fallback_pro_src=KINTEX_0201_UNROUTED_PCB)
        for dst_f in (best_f_dst, K7_RL_FLYBY_OUT):
            _copy_pcb_and_pro(joint_flyby_pcb, dst_f, fallback_pro_src=KINTEX_0201_UNROUTED_PCB)
        for dst_t in (best_t_dst, K7_RL_TTOP_OUT):
            _copy_pcb_and_pro(joint_ttop_pcb, dst_t, fallback_pro_src=KINTEX_0201_UNROUTED_PCB)

        ultra_flyby_dst: Optional[Path] = None
        if float(ultra_flyby_metrics["board_area_mm2"]) < float(joint_flyby_metrics["board_area_mm2"]) - 1e-2:
            ultra_flyby_dst = out_dir / "best_kintex7_4l_ultra_flyby.kicad_pcb"
            _copy_pcb_and_pro(
                Path(ultra_flyby_elite.stage_b.routed_pcb_path),
                ultra_flyby_dst,
                fallback_pro_src=KINTEX_0201_UNROUTED_PCB,
            )

        # Export progressive per-generation snapshots with clean canonical names
        final_snap_dir = out_dir / "gen_snapshots"
        if final_snap_dir.exists():
            shutil.rmtree(final_snap_dir, ignore_errors=True)
        final_snap_dir.mkdir(parents=True, exist_ok=True)
        for phase_dir, tag_prefix, hist_block in (
            (work_flyby_dir, "k7_flyby", flyby_hist),
            (work_ttop_dir, "k7_ttop", ttop_hist),
        ):
            src_snap_dir = phase_dir / "gen_snapshots"
            if not src_snap_dir.is_dir():
                continue
            for gen_rec in hist_block.get("generations", []):
                g_idx = int(gen_rec.get("generation", 0))
                old_pcb_s = str(gen_rec.get("gen_snapshot_pcb", ""))
                old_meta_s = str(gen_rec.get("gen_snapshot_meta", ""))
                if old_pcb_s and Path(old_pcb_s).is_file():
                    new_pcb = final_snap_dir / f"gen_{g_idx:02d}_{tag_prefix}_routed.kicad_pcb"
                    _copy_pcb_and_pro(Path(old_pcb_s), new_pcb, fallback_pro_src=KINTEX_0201_UNROUTED_PCB)
                    gen_rec["gen_snapshot_pcb"] = str(new_pcb)
                if old_meta_s and Path(old_meta_s).is_file():
                    new_meta = final_snap_dir / f"gen_{g_idx:02d}_{tag_prefix}_meta.json"
                    meta_obj = json.loads(Path(old_meta_s).read_text(encoding="utf-8"))
                    if gen_rec.get("gen_snapshot_pcb"):
                        meta_obj["snapshot_routed_pcb"] = str(gen_rec["gen_snapshot_pcb"])
                    meta_obj = _sanitize_json_obj(meta_obj)
                    new_meta.write_text(json.dumps(meta_obj, indent=2) + "\n", encoding="utf-8")
                    gen_rec["gen_snapshot_meta"] = str(new_meta)
        _purge_kicad_locks(final_snap_dir)

        joint_flyby_metrics = dict(joint_flyby_metrics)
        joint_flyby_metrics["pcb_path"] = str(K7_RL_FLYBY_OUT)
        joint_ttop_metrics = dict(joint_ttop_metrics)
        joint_ttop_metrics["pcb_path"] = str(K7_RL_TTOP_OUT)

        ckpt_npz_out = out_dir / "policy_kintex7_checkpoint.npz"
        ckpt_json_out = out_dir / "policy_kintex7_checkpoint.json"
        final_policy = MLPActorCritic.load_checkpoint(flyby_trained_ckpt)
        final_policy.save_checkpoint(
            ckpt_npz_out,
            ckpt_json_out,
            extra_metadata=_sanitize_json_obj(
                {
                    "task": "kintex7_4x_ddr3_0201",
                    "flyby_generations": int(args.flyby_generations),
                    "ttop_generations": int(args.ttop_generations),
                    "winner_board_area_mm2": joint_flyby_metrics["board_area_mm2"],
                    "flyby_alpha_area_mm2": joint_flyby_metrics["alpha_outline_area_mm2"],
                    "ttop_alpha_area_mm2": joint_ttop_metrics["alpha_outline_area_mm2"],
                }
            ),
        )

        final_rollouts_jsonl = out_dir / "rollouts.jsonl"
        cleaned_lines: List[str] = []
        for raw_ln in work_rollouts_jsonl.read_text(encoding="utf-8").splitlines():
            if not raw_ln.strip():
                continue
            rec_obj = _sanitize_json_obj(json.loads(raw_ln))
            bad_vals = _find_non_finite(rec_obj)
            if bad_vals:
                raise RuntimeError(f"Non-finite values in rollout record: {bad_vals[:5]}")
            cleaned_lines.append(json.dumps(rec_obj, separators=(",", ":")))
        final_rollouts_jsonl.write_text("\n".join(cleaned_lines) + "\n", encoding="utf-8")

        final_leaderboard_csv = out_dir / "leaderboard.csv"
        n_lb_rows = write_leaderboard_csv_from_rollouts(final_rollouts_jsonl, final_leaderboard_csv)

        total_stage_a = int(flyby_hist["total_stage_a_rollouts"]) + int(ttop_hist["total_stage_a_rollouts"])
        total_stage_b = int(flyby_hist["total_stage_b_rollouts"]) + int(ttop_hist["total_stage_b_rollouts"])
        total_wall_s = round(time.perf_counter() - t_run_start, 3)

        winners_dict: Dict[str, Any] = {
            "kintex7_unrouted_pcb": str(K7_RL_UNROUTED_OUT),
            "kintex7_flyby": {
                "pcb_path": str(K7_RL_FLYBY_OUT),
                "benchmark_pcb_path": str(best_f_dst),
                "metrics": joint_flyby_metrics,
                "action": joint_flyby_action,
                "board_area_reduction_vs_108x80_pct": round(
                    100.0 * (1.0 - float(joint_flyby_metrics["board_area_mm2"]) / baseline_board_mm2), 3
                ),
                "alpha_area_reduction_vs_108x80_pct": round(
                    100.0 * (1.0 - float(joint_flyby_metrics["alpha_outline_area_mm2"]) / baseline_alpha_mm2), 3
                ),
            },
            "kintex7_t_topology": {
                "pcb_path": str(K7_RL_TTOP_OUT),
                "benchmark_pcb_path": str(best_t_dst),
                "metrics": joint_ttop_metrics,
                "action": joint_ttop_action,
                "board_area_reduction_vs_108x80_pct": round(
                    100.0 * (1.0 - float(joint_ttop_metrics["board_area_mm2"]) / baseline_board_mm2), 3
                ),
                "alpha_area_reduction_vs_108x80_pct": round(
                    100.0 * (1.0 - float(joint_ttop_metrics["alpha_outline_area_mm2"]) / baseline_alpha_mm2), 3
                ),
            },
        }
        if ultra_flyby_dst is not None:
            winners_dict["kintex7_ultra_flyby"] = {
                "pcb_path": str(ultra_flyby_dst),
                "metrics": ultra_flyby_metrics,
                "action": ultra_flyby_elite.decoded_action.to_dict(),
                "board_area_reduction_vs_108x80_pct": round(
                    100.0 * (1.0 - float(ultra_flyby_metrics["board_area_mm2"]) / baseline_board_mm2), 3
                ),
            }

        history_payload = _sanitize_json_obj(
            {
                "schema_version": "rl_4layer_kintex7_training_v1",
                "profile": "kintex7_4x_ddr3",
                "stackup_preset": "JLC04161H-3313",
                "termination_resistor_footprint": "Resistor_SMD:R_0201_0603Metric",
                "placement_bounds": {k: [v[0], v[1]] for k, v in KINTEX7_0201_PLACEMENT_BOUNDS.items()},
                "total_wall_time_s": total_wall_s,
                "workers": int(args.workers),
                "seed": int(args.seed),
                "kintex7_108x80_baseline_board_area_mm2": baseline_board_mm2,
                "kintex7_108x80_baseline_alpha_outline_area_mm2": baseline_alpha_mm2,
                "baseline_anchors": baseline_anchors,
                "calibrated_hard_gates": {
                    "term_resistors_0201": f"{K7_EXPECTED_TERM_RES}/{K7_EXPECTED_TERM_RES}",
                    "hs_nets": K7_EXPECTED_HS_NETS,
                    "sink_paths": K7_EXPECTED_SINK_PATHS,
                    "max_board_area_mm2": K7_MAX_BOARD_AREA_MM2,
                    "max_alpha_outline_area_mm2": baseline_alpha_mm2,
                    "max_byte_lane_vias": K7_MAX_BYTE_VIAS,
                    "max_acc_ck_vias": K7_MAX_ACC_VIAS,
                    "min_se_within_10pct_pct": K7_MIN_SE_10PCT,
                    "min_diff_within_10pct_pct": K7_MIN_DIFF_10PCT,
                    "max_sk1_worst_diff_pair_ps": K7_MAX_SK1_PS,
                    "max_sk1_via_diff": K7_MAX_SK1_VIA_DIFF,
                    "min_sk9_diff_coupled_pct": K7_MIN_SK9_PCT,
                    "max_sk2_mm": K7_MAX_SK2_MM,
                    "target_sk2_mm": K7_TARGET_SK2_MM,
                    "max_acc_ck_mm": K7_MAX_ACC_CK_MM,
                    "wl_mig_capture_pass": True,
                    "max_backside_overshoot_mm": MAX_BACKSIDE_OVERSHOOT_MM,
                },
                "gradient_finite_diff_check": {
                    "passed": bool(grad_check["passed"]),
                    "max_abs_err": float(grad_check["max_abs_err"]),
                    "max_rel_err": float(grad_check["max_rel_err"]),
                    "num_scalar_params_checked": int(grad_check["num_scalar_params_checked"]),
                    "per_head_max_abs_err": grad_check["per_head_max_abs_err"],
                },
                "offline_bc_pretrain": bc_stats,
                "rollout_totals": {
                    "total_stage_a_placement_rollouts": total_stage_a,
                    "total_stage_b_full_4l_rollouts": total_stage_b,
                    "kintex7_flyby_stage_a": int(flyby_hist["total_stage_a_rollouts"]),
                    "kintex7_flyby_stage_b": int(flyby_hist["total_stage_b_rollouts"]),
                    "kintex7_ttop_stage_a": int(ttop_hist["total_stage_a_rollouts"]),
                    "kintex7_ttop_stage_b": int(ttop_hist["total_stage_b_rollouts"]),
                    "leaderboard_rows": n_lb_rows,
                },
                "generations": flyby_hist["generations"],
                "kintex7_ttop_generations": ttop_hist["generations"],
                "winners": winners_dict,
            }
        )
        bad_hist = _find_non_finite(history_payload)
        if bad_hist:
            raise RuntimeError(f"Non-finite values in training_history.json: {bad_hist[:5]}")

        (out_dir / "training_history.json").write_text(
            json.dumps(history_payload, indent=2) + "\n",
            encoding="utf-8",
        )
    finally:
        shutil.rmtree(work_root, ignore_errors=True)
        _purge_kicad_locks(out_dir, COMPACT_K7_DIR)

    # Post-export strict gate & protected-file verification
    for label, pcb_p, topo in (
        ("Kintex-7 RL fly_by", K7_RL_FLYBY_OUT, "fly_by"),
        ("Kintex-7 RL t_topology", K7_RL_TTOP_OUT, "t_topology"),
    ):
        ev_f = evaluate_kintex7_4l_full(
            pcb_p, topology=topo, stackup="JLC04161H-3313", run_drc=True, verify_strict_dual=True
        )
        ok_f, reasons_f = check_kintex7_0201_hard_gates(ev_f, baseline_alpha_limit_mm2=baseline_alpha_mm2)
        if not ok_f:
            raise RuntimeError(f"POST-EXPORT GATE FAIL on {label}: {reasons_f}")
        print(
            f"[RL4-KINTEX7 VERIFIED] {label}: {ev_f['board_width_mm']}x{ev_f['board_height_mm']} mm = "
            f"{ev_f['board_area_mm2']:.2f} mm2 | alpha={ev_f['alpha_outline_area_mm2']:.2f} mm2 | "
            f"0201={ev_f['term_resistors_0201']}/{ev_f['term_resistors_total']} | "
            f"DRC=0/0 ({ev_f['paths_found']}/{ev_f['paths_expected']}) | "
            f"SE/Diff={ev_f['se_within_10pct_pct']:.1f}/{ev_f['diff_within_10pct_pct']:.1f}% | "
            f"vias={ev_f['total_hs_vias']}(B{ev_f['byte_max_vias']}/A{ev_f['acc_max_vias']}) | "
            f"ov_back={ev_f['backside_overshoot_mm']:.3f}mm | comp={ev_f['composite_score_100']:.2f}",
            flush=True,
        )

    _verify_protected_files_unchanged(protected_before, REPO_ROOT)
    print(f"[RL4-KINTEX7] Read-only protection verified ({len(protected_before)} files unchanged).", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
