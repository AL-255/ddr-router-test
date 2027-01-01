"""Parallel single-shot feed-forward RL runner and 4D outcome/reward evaluator.

Wraps the XP routing pipeline in deterministic single-shot feed-forward mode
(``auto_calibrate=False``, ``native_seed=1``, ``native_retry_seeds=()``) so every
``(RLStateFeatures, RLActionParams)`` pair yields a clean causal ``RLOutcomeMetrics``
and ``RLTrajectoryRecord`` transition across all 2/4/6/8-layer stackups.
"""

from __future__ import annotations

import csv
import json
import math
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import fields, replace
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

from ..config.presets import build_preset_config
from ..config.schema import RouterConfig
from ..eval.em_solver import evaluate_em_crosstalk_impedance
from ..eval.placement_density import evaluate_placement_density
from ..eval.quality_metrics import evaluate_routing_quality
from ..eval.routing_density import evaluate_routing_density, extract_hs_net_ids
from ..eval.types import compute_composite_score_100
from ..io.kicad_reader import read_kicad_pcb
from ..model.board import BoardModel
from ..xp.pipeline_v2 import XPPipelineOptions, run_xp_pipeline
from .generator import cleanup_kicad_lock_and_prl_files, extract_rl_state_features
from .schema import (
    RLActionParams,
    RLOutcomeMetrics,
    RLStateFeatures,
    RLTestcaseManifest,
    RLTestcaseSpec,
    RLTrajectoryRecord,
    save_trajectories_jsonl,
)

REGIME_ORDER: Tuple[str, ...] = (
    "2L_same",
    "2L_rot90",
    "2L_reversed",
    "2L_randomized",
    "4L_condensed",
    "6L_condensed",
    "8L_ultra_condensed",
)

SIGNAL_LAYER_REPORT_ORDER: Tuple[str, ...] = (
    "F.Cu",
    "In2.Cu",
    "In3.Cu",
    "In5.Cu",
    "B.Cu",
)


def _finite(val: Any, default: float = 0.0) -> float:
    """Coerce ``val`` to a finite float, replacing NaN/Inf with ``default``."""
    try:
        f = float(val)
    except (TypeError, ValueError):
        return float(default)
    return f if math.isfinite(f) else float(default)


def is_bus2l_testcase(spec: RLTestcaseSpec) -> bool:
    """Return True if ``spec`` is one of the 16 2-layer bus-to-bus permutation testcases."""
    return (
        spec.family == "bus_2l"
        or spec.case_id.startswith("bus2l_")
        or int(spec.num_copper_layers) == 2
    )


def classify_testcase_regime(spec: RLTestcaseSpec) -> str:
    """Partition any ``RLTestcaseSpec`` into one of the 7 structural RL regimes."""
    if is_bus2l_testcase(spec):
        tier = spec.tier.lower()
        if "t1_2l_same" in tier:
            return "2L_same"
        if "t2_2l_ortho90" in tier:
            return "2L_rot90"
        if "t3_2l_reversed" in tier:
            return "2L_reversed"
        if "t4_2l_random" in tier:
            return "2L_randomized"
        cid = spec.case_id.lower()
        if "random" in cid:
            return "2L_randomized"
        if "reversed" in cid:
            return "2L_reversed"
        if "rot90" in cid:
            return "2L_rot90"
        if "same" in cid:
            return "2L_same"
        return "2L_randomized"

    ncu = int(spec.num_copper_layers)
    if ncu <= 4:
        return "4L_condensed"
    if ncu == 6:
        return "6L_condensed"
    return "8L_ultra_condensed"


def build_pass1_baseline_action(
    spec: RLTestcaseSpec,
    *,
    pass_name: str = "pass1_baseline",
) -> RLActionParams:
    """Build the uniform untuned Pass-1 baseline ``RLActionParams`` for ``spec``."""
    use_coupled_bb = bool(
        int(spec.expected_hs_nets) >= 15
        and int(spec.num_signal_layers) == 2
        and int(spec.num_copper_layers) >= 4
    )
    return RLActionParams(
        pass_name=pass_name,
        via_cost=420,
        spread_cost=6,
        ortho_layer_bias=0.0,
        inner_layer_bonus=0.0,
        open_r2=6,
        exact_data_vias=0,
        use_coupled_diff_backbones=use_coupled_bb,
        native_max_iters=140,
        native_refine_rounds=0,
        dqs_margin_mm=0.55,
        ck_margin_mm=0.85,
        max_accordion_amplitude_mm=4.8,
        elastic_tauten_rounds=2,
        elastic_xtalk_rounds=2,
    )


def build_router_config_for_testcase(spec: RLTestcaseSpec) -> RouterConfig:
    """Construct the stackup- and topology-matched ``RouterConfig`` for ``spec``."""
    dram_count = 4 if int(spec.expected_hs_nets) >= 100 else 2
    return build_preset_config(
        stackup_preset=spec.stackup_preset,  # type: ignore[arg-type]
        impedance_profile="50_100",
        topology_mode=spec.topology_mode,  # type: ignore[arg-type]
        dram_count=dram_count,
    )


def build_pipeline_options_for_action(
    spec: RLTestcaseSpec,
    action: RLActionParams,
    *,
    native_timeout_sec: float = 210.0,
    verbose: bool = False,
) -> XPPipelineOptions:
    """Translate ``RLActionParams`` into single-shot deterministic ``XPPipelineOptions``.

    Enforces ``enable_pin_swap=False`` across ALL ``bus2l_*`` testcases in every pass
    so reversed and randomized pinouts are genuinely routed without pin-swap shortcuts.
    Uses ``native_timeout_sec != 160.0`` so ``pipeline_v2`` respects ``native_max_iters``
    and ``native_refine_rounds`` verbatim without default override clamping.
    """
    bus2l = is_bus2l_testcase(spec)
    # Disable pin-swap on all 16 bus2l_* cases (fairness rule) and on renamed non-DDR_DQ layouts
    allow_pin_swap = (not bus2l) and ("renamed" not in spec.orientation_tag.lower())
    return options_for_action(action, num_copper_layers=spec.num_copper_layers,
                              allow_pin_swap=allow_pin_swap, native_timeout_sec=native_timeout_sec,
                              verbose=verbose)


def options_for_action(
    action: RLActionParams, *, num_copper_layers: int, allow_pin_swap: bool = False,
    native_timeout_sec: float = 210.0, verbose: bool = False,
) -> XPPipelineOptions:
    """Translate a learned action without requiring a benchmark manifest or part profile."""
    has_planes = num_copper_layers > 2
    eff_timeout = (
        float(native_timeout_sec)
        if abs(float(native_timeout_sec) - 160.0) > 1e-2
        else 210.0
    )

    opt_kwargs: Dict[str, Any] = {
        "enable_pin_swap": allow_pin_swap,
        "enable_lp_spread": True,
        "enable_accordions": True,
        "enable_gnd_stitching": has_planes,
        "persist_filled_planes": has_planes,
        # Dual-mode KiCad 10 DRC is executed once by evaluate_routing_quality via %TEMP% SHA-256 cache.
        "run_drc": False,
        "strict_dual_drc": False,
        "auto_calibrate": False,
        "native_seed": action.native_seed,
        "native_retry_seeds": (),
        "native_via_cost": int(action.via_cost),
        "native_spread": int(action.spread_cost),
        "max_pf_iters": int(action.native_max_iters),
        "native_max_iters": int(action.native_max_iters),
        "native_refine_rounds": int(action.native_refine_rounds),
        "native_timeout_sec": eff_timeout,
        "open_r2": action.open_r2,
        "exact_data_vias": action.exact_data_vias,
        "enable_coupled_diff_backbones": bool(action.use_coupled_diff_backbones),
        "enable_elastic_opt": True,
        "avoid_in2_voids": num_copper_layers == 4,
        "dqs_margin_mm": float(action.dqs_margin_mm),
        "ck_margin_mm": action.ck_margin_mm,
        "max_accordion_amplitude_mm": float(action.max_accordion_amplitude_mm),
        "elastic_tauten_rounds": int(action.elastic_tauten_rounds),
        "elastic_xtalk_rounds": int(action.elastic_xtalk_rounds),
        "verbose": bool(verbose),
    }

    allowed_fields = {f.name for f in fields(XPPipelineOptions)}
    if "native_ortho_bias" in allowed_fields:
        opt_kwargs["native_ortho_bias"] = int(round(float(action.ortho_layer_bias)))
    if "native_inner_bonus" in allowed_fields:
        opt_kwargs["native_inner_bonus"] = int(round(float(action.inner_layer_bonus)))

    filtered_kwargs = {k: v for k, v in opt_kwargs.items() if k in allowed_fields}
    return XPPipelineOptions(**filtered_kwargs)


def compute_layer_wirelength_breakdown(
    board: BoardModel,
    cfg: RouterConfig,
) -> Tuple[Dict[str, float], float, float]:
    """Compute ``(layer_wirelength_mm, total_wirelength_mm, inner_stripline_share_pct)``."""
    hs_ids = extract_hs_net_ids(board)
    if not hs_ids:
        hs_ids = set(board.ddr_groups.all_ddr_net_ids)

    layer_wl: Dict[str, float] = {lyr: 0.0 for lyr in SIGNAL_LAYER_REPORT_ORDER}
    for seg in board.segments:
        if seg.net_id in hs_ids and seg.length_mm > 1e-6:
            layer_wl[seg.layer] = layer_wl.get(seg.layer, 0.0) + float(seg.length_mm)
    for arc in board.arcs:
        if arc.net_id in hs_ids and arc.length_mm > 1e-6:
            layer_wl[arc.layer] = layer_wl.get(arc.layer, 0.0) + float(arc.length_mm)

    cleaned: Dict[str, float] = {}
    for lyr in SIGNAL_LAYER_REPORT_ORDER:
        cleaned[lyr] = round(_finite(layer_wl.get(lyr, 0.0)), 4)
    for lyr, val in sorted(layer_wl.items()):
        if lyr not in cleaned and val > 1e-6:
            cleaned[lyr] = round(_finite(val), 4)

    total_wl = round(sum(cleaned.values()), 4)
    inner_stripline_layers = {
        lyr for lyr in cfg.stackup.signal_layers if lyr.startswith("In")
    }
    inner_wl = sum(cleaned.get(lyr, 0.0) for lyr in inner_stripline_layers)
    inner_share_pct = (
        round(100.0 * inner_wl / total_wl, 4) if total_wl > 1e-9 else 0.0
    )
    return cleaned, _finite(total_wl), _finite(inner_share_pct)


def compute_rl_reward(
    *,
    routed_nets: int,
    total_nets: int,
    completion_rate: float,
    native_conflicts: int,
    drc_errors: int,
    drc_unconnected: int,
    drc_clean: bool,
    total_hs_vias: int,
    vias_per_net: float,
    inner_stripline_share_pct: float,
    non_obtuse_bends: int,
    se_within_10pct_pct: float,
    diff_within_10pct_pct: float,
    worst_multi_next_pct: float,
    sk1_ps: float,
    sk2_ps: float,
    sk3_ps: float,
    composite_score_100: float,
    num_signal_layers: int,
    has_diff_pairs: bool,
) -> float:
    """Compute the deterministic scalar ``rl_reward`` combining DRC, 4D quality, SI, vias, and stripline usage.

    Reward decomposition:
      1. Completion & DRC cleanliness:
         ``+40 * completion_rate + (25 if full_clean else 0) - min(180, 8*unrouted + 4*conflicts + 5*drc_err + 4.5*drc_unc)``
      2. Composite 4D engineering score:
         ``+0.60 * composite_score_100`` (up to ``+60`` pts across PD, RD, RQ, EM)
      3. Efficiency, SI & Multi-Layer Stripline Utilization:
         - Via efficiency: ``12 * exp(-0.55 * vias_per_net) + (2 if total_hs_vias == 0 else 0)``
         - Bend purity: ``+5`` at ``0`` non-obtuse bends, ``-1.5`` per violation (clamped ``>= -10``)
         - Crosstalk margin: ``12 * exp(-0.08 * worst_multi_next_pct)``
         - Impedance accuracy: ``10 * (weighted SE/Diff ±10% compliance / 100)``
         - Timing skew closure: ``3*exp(-0.20*sk1) + 3*exp(-0.05*sk2) + 3*exp(-0.04*sk3)``
         - Stripline utilization (``num_signal_layers > 2`` on 6L/8L): ``-6`` if ``<= 0.05%``,
           else up to ``+14 * min(1, inner_stripline_share_pct / target_share)``.
    """
    comp_rate = max(0.0, min(1.0, _finite(completion_rate)))
    unrouted = max(0, int(total_nets) - int(routed_nets))
    conflicts = max(0, int(native_conflicts))
    drc_err = max(0, int(drc_errors))
    drc_unc = max(0, int(drc_unconnected))

    full_clean = (
        bool(drc_clean)
        and conflicts == 0
        and unrouted == 0
        and drc_err == 0
        and drc_unc == 0
    )
    completion_term = 40.0 * comp_rate
    clean_bonus = 25.0 if full_clean else 0.0
    violation_penalty = min(
        180.0,
        8.0 * float(unrouted)
        + 4.0 * float(conflicts)
        + 5.0 * float(drc_err)
        + 4.5 * float(drc_unc),
    )

    score_4d_term = 0.60 * max(0.0, min(100.0, _finite(composite_score_100)))

    vpn = max(0.0, _finite(vias_per_net))
    via_term = 12.0 * math.exp(-0.55 * vpn) + (
        2.0 if int(total_hs_vias) == 0 and unrouted == 0 else 0.0
    )

    bad_bends = max(0, int(non_obtuse_bends))
    bend_term = (
        5.0 if bad_bends == 0 else max(-10.0, 5.0 - 1.5 * float(bad_bends))
    )

    xtalk_pct = max(0.0, _finite(worst_multi_next_pct))
    xtalk_term = 12.0 * math.exp(-0.08 * xtalk_pct)

    se_ok = max(0.0, min(100.0, _finite(se_within_10pct_pct)))
    diff_ok = max(0.0, min(100.0, _finite(diff_within_10pct_pct)))
    eff_imp_pct = 0.65 * se_ok + 0.35 * diff_ok if has_diff_pairs else se_ok
    imp_term = 10.0 * (eff_imp_pct / 100.0)

    s1 = max(0.0, _finite(sk1_ps))
    s2 = max(0.0, _finite(sk2_ps))
    s3 = max(0.0, _finite(sk3_ps))
    skew_term = (
        3.0 * math.exp(-0.20 * s1)
        + 3.0 * math.exp(-0.05 * s2)
        + 3.0 * math.exp(-0.04 * s3)
    )

    if int(num_signal_layers) > 2:
        sl_share = max(0.0, _finite(inner_stripline_share_pct))
        if sl_share <= 0.05:
            stripline_term = -6.0
        else:
            target_share = 35.0 if int(num_signal_layers) == 4 else 42.0
            stripline_term = 14.0 * min(1.0, sl_share / target_share)
    else:
        stripline_term = 0.0

    reward = (
        completion_term
        + clean_bonus
        - violation_penalty
        + score_4d_term
        + via_term
        + bend_term
        + xtalk_term
        + imp_term
        + skew_term
        + stripline_term
    )
    return round(_finite(reward), 4)


def _copy_unrouted_fallback(unrouted_pcb: Path, output_pcb: Path) -> None:
    """Ensure ``output_pcb`` exists as a valid KiCad PCB if routing aborts on timeout."""
    output_pcb.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(unrouted_pcb, output_pcb)
    src_pro = unrouted_pcb.with_suffix(".kicad_pro")
    if src_pro.is_file():
        shutil.copy2(src_pro, output_pcb.with_suffix(".kicad_pro"))


def evaluate_routed_testcase_4d(
    spec: RLTestcaseSpec,
    routed_pcb: Path,
    *,
    cfg: Optional[RouterConfig] = None,
    native_conflicts: int = 0,
    pipeline_routed_nets: Optional[int] = None,
    pipeline_non_obtuse_bends: Optional[int] = None,
    runtime_s: float = 0.0,
    run_drc: bool = True,
    has_diff_pairs: bool = True,
) -> RLOutcomeMetrics:
    """Run full 4D evaluation (PD + RD + EM + RQ/DRC) on ``routed_pcb`` and compute ``RLOutcomeMetrics``."""
    eff_cfg = cfg if cfg is not None else build_router_config_for_testcase(spec)
    routed_board = read_kicad_pcb(routed_pcb, eff_cfg)
    pro_path = routed_pcb.with_suffix(".kicad_pro")
    eff_pro = pro_path if pro_path.is_file() else None

    pd = evaluate_placement_density(routed_pcb)
    rd = evaluate_routing_density(routed_pcb, board=routed_board, placement=pd)
    em = evaluate_em_crosstalk_impedance(
        routed_pcb,
        stackup=spec.stackup_preset,
        board=routed_board,
    )
    rq = evaluate_routing_quality(
        routed_pcb,
        stackup=spec.stackup_preset,
        pro_path=eff_pro,
        run_drc=run_drc,
        board=routed_board,
        spec=None,
        em_metrics=em,
    )

    comp_100 = compute_composite_score_100(
        placement_density_score_100=pd.placement_density_score_100,
        routing_density_score_100=rd.routing_density_score_100,
        routing_quality_score_100=rq.routing_quality_score_100,
        em_si_score_100=em.em_si_score_100,
    )

    layer_wl, total_wl, inner_share_pct = compute_layer_wirelength_breakdown(
        routed_board,
        eff_cfg,
    )

    total_nets = max(1, int(spec.expected_hs_nets))
    if rq.paths_expected > 0 and rq.paths_found >= rq.paths_expected:
        routed_nets = min(total_nets, int(rq.hs_nets_routed))
    elif pipeline_routed_nets is not None:
        routed_nets = min(total_nets, int(pipeline_routed_nets))
    else:
        routed_nets = min(total_nets, int(rq.hs_nets_routed))

    # Account for disconnected sink paths so partial traces don't claim 100% completion
    if rq.paths_expected > 0 and rq.paths_found < rq.paths_expected:
        path_frac = float(rq.paths_found) / float(rq.paths_expected)
        routed_nets = min(routed_nets, int(math.floor(total_nets * path_frac + 1e-6)))

    comp_rate = round(
        max(0.0, min(1.0, float(routed_nets) / float(total_nets))),
        4,
    )

    drc_err = int(rq.drc_errors)
    drc_unc = int(rq.drc_unconnected)
    drc_clean = bool(
        rq.drc_ran
        and rq.drc_clean
        and drc_err == 0
        and drc_unc == 0
        and rq.connectivity_complete
    )

    total_vias = int(rq.total_hs_vias)
    vias_per_net = round(float(total_vias) / float(total_nets), 4)
    rq_bad_bends = int(rq.bend_90_count) + int(rq.bend_acute_count)
    bad_bends = (
        max(rq_bad_bends, int(pipeline_non_obtuse_bends))
        if pipeline_non_obtuse_bends is not None
        else rq_bad_bends
    )

    se_10 = round(_finite(em.se_within_10pct_length_pct), 4)
    diff_10 = round(
        _finite(em.diff_within_10pct_length_pct) if has_diff_pairs else se_10,
        4,
    )
    worst_next = round(_finite(em.worst_victim_multi_next_pct), 4)
    sk1_ps = round(_finite(rq.sk1_worst_diff_pair_ps), 4)
    sk2_ps = round(_finite(rq.sk2_worst_byte_dq_dqs_ps), 4)
    # sk4_worst_acc_ck_ps is true ACC-to-CK pure-trace skew (0.0 ps on 2L buses without ACC/CK)
    sk3_ps = round(_finite(rq.sk4_worst_acc_ck_ps), 4)

    pd_s = round(_finite(pd.placement_density_score_100), 4)
    rd_s = round(_finite(rd.routing_density_score_100), 4)
    rq_s = round(_finite(rq.routing_quality_score_100), 4)
    em_s = round(_finite(em.em_si_score_100), 4)
    comp_s = round(_finite(comp_100), 4)
    rt_s = round(_finite(runtime_s), 3)

    reward = compute_rl_reward(
        routed_nets=routed_nets,
        total_nets=total_nets,
        completion_rate=comp_rate,
        native_conflicts=int(native_conflicts),
        drc_errors=drc_err,
        drc_unconnected=drc_unc,
        drc_clean=drc_clean,
        total_hs_vias=total_vias,
        vias_per_net=vias_per_net,
        inner_stripline_share_pct=inner_share_pct,
        non_obtuse_bends=bad_bends,
        se_within_10pct_pct=se_10,
        diff_within_10pct_pct=diff_10,
        worst_multi_next_pct=worst_next,
        sk1_ps=sk1_ps,
        sk2_ps=sk2_ps,
        sk3_ps=sk3_ps,
        composite_score_100=comp_s,
        num_signal_layers=int(spec.num_signal_layers),
        has_diff_pairs=has_diff_pairs,
    )

    return RLOutcomeMetrics(
        routed_nets=routed_nets,
        total_nets=total_nets,
        completion_rate=comp_rate,
        native_conflicts=int(native_conflicts),
        drc_errors=drc_err,
        drc_unconnected=drc_unc,
        drc_clean=drc_clean,
        total_hs_vias=total_vias,
        vias_per_net=vias_per_net,
        total_wirelength_mm=total_wl,
        layer_wirelength_mm=layer_wl,
        inner_stripline_share_pct=inner_share_pct,
        non_obtuse_bends=bad_bends,
        se_within_10pct_pct=se_10,
        diff_within_10pct_pct=diff_10,
        worst_multi_next_pct=worst_next,
        sk1_ps=sk1_ps,
        sk2_ps=sk2_ps,
        sk3_ps=sk3_ps,
        placement_density_score_100=pd_s,
        routing_density_score_100=rd_s,
        routing_quality_score_100=rq_s,
        em_si_score_100=em_s,
        composite_score_100=comp_s,
        runtime_s=rt_s,
        rl_reward=reward,
    )


def run_single_feedforward_case(
    spec: RLTestcaseSpec,
    action: RLActionParams,
    output_pcb: Union[str, Path],
    *,
    pass_id: Union[str, int] = "pass1_baseline",
    repo_root: Optional[Union[str, Path]] = None,
    precomputed_state: Optional[RLStateFeatures] = None,
    pass1_baseline_reward: Optional[float] = None,
    record_routed_path: bool = True,
    run_drc: bool = True,
    native_timeout_sec: float = 210.0,
    verbose: bool = False,
) -> RLTrajectoryRecord:
    """Execute one single-shot feed-forward routing + 4D evaluation episode."""
    t0 = time.perf_counter()
    root = (
        Path(repo_root).resolve()
        if repo_root is not None
        else Path(__file__).resolve().parents[3]
    )
    in_pcb = spec.resolve_pcb_path(root)
    out_pcb = Path(output_pcb).resolve()
    out_pcb.parent.mkdir(parents=True, exist_ok=True)

    state = (
        precomputed_state
        if precomputed_state is not None
        else extract_rl_state_features(in_pcb, stackup_preset=spec.stackup_preset)
    )

    cfg = build_router_config_for_testcase(spec)
    opts = build_pipeline_options_for_action(
        spec,
        action,
        native_timeout_sec=native_timeout_sec,
        verbose=verbose,
    )

    if is_bus2l_testcase(spec) and opts.enable_pin_swap:
        raise AssertionError(
            f"CRITICAL FAIRNESS VIOLATION: enable_pin_swap must be False on {spec.case_id}"
        )

    native_conflicts = 0
    pipe_routed: Optional[int] = None
    pipe_bad_bends: Optional[int] = None

    try:
        pipe_res = run_xp_pipeline(
            in_pcb,
            out_pcb,
            config=cfg,
            options=opts,
        )
        if is_bus2l_testcase(spec) and pipe_res.solution.pin_swaps.pad_net_swaps:
            raise AssertionError(
                f"CRITICAL FAIRNESS VIOLATION: non-empty pin swaps applied on {spec.case_id}"
            )
        if pipe_res.native_result is not None:
            native_conflicts = int(pipe_res.native_result.conflict_count)
        pipe_routed = int(pipe_res.routed_net_count)
        pipe_bad_bends = int(pipe_res.non_obtuse_bends)
    except Exception:
        native_conflicts = max(1, int(spec.expected_hs_nets))
        pipe_routed = 0
        if not out_pcb.is_file():
            _copy_unrouted_fallback(in_pcb, out_pcb)

    route_and_pipe_s = time.perf_counter() - t0
    outcome = evaluate_routed_testcase_4d(
        spec,
        out_pcb,
        cfg=cfg,
        native_conflicts=native_conflicts,
        pipeline_routed_nets=pipe_routed,
        pipeline_non_obtuse_bends=pipe_bad_bends,
        runtime_s=route_and_pipe_s,
        run_drc=run_drc,
        has_diff_pairs=(int(state.diff_pair_count) > 0),
    )
    total_elapsed_s = round(_finite(time.perf_counter() - t0), 3)
    outcome = replace(outcome, runtime_s=total_elapsed_s)

    cleanup_kicad_lock_and_prl_files(out_pcb.parent)

    adv = (
        round(_finite(outcome.rl_reward - float(pass1_baseline_reward)), 4)
        if pass1_baseline_reward is not None
        else 0.0
    )

    if record_routed_path:
        try:
            rel_out = out_pcb.relative_to(root).as_posix()
        except ValueError:
            rel_out = str(out_pcb)
    else:
        rel_out = ""

    return RLTrajectoryRecord(
        case_id=spec.case_id,
        pass_id=pass_id,
        state=state,
        action=action,
        outcome=outcome,
        counterfactual_advantage_vs_pass1=adv,
        routed_pcb_path=rel_out,
    )


def _feedforward_worker(job: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
    """Top-level picklable worker entry point for Windows ``spawn`` multiprocessing."""
    idx = int(job["index"])
    spec = RLTestcaseSpec.from_dict(job["spec"])
    action = RLActionParams.from_dict(job["action"])
    state = (
        RLStateFeatures.from_dict(job["state"])
        if job.get("state") is not None
        else None
    )
    rec = run_single_feedforward_case(
        spec=spec,
        action=action,
        output_pcb=Path(job["output_pcb"]),
        pass_id=job["pass_id"],
        repo_root=Path(job["repo_root"]),
        precomputed_state=state,
        pass1_baseline_reward=job.get("pass1_baseline_reward"),
        record_routed_path=bool(job.get("record_routed_path", True)),
        run_drc=bool(job.get("run_drc", True)),
        native_timeout_sec=float(job.get("native_timeout_sec", 210.0)),
        verbose=False,
    )
    return idx, rec.to_dict()


def default_rl_workers() -> int:
    """Return balanced worker count (`6..8` on multi-core hosts) saturating CPU cores safely."""
    cpus = os.cpu_count() or 4
    if cpus >= 12:
        return min(8, max(6, cpus // 2))
    return max(2, min(6, cpus))


def extract_all_states(
    manifest: RLTestcaseManifest,
    *,
    repo_root: Optional[Union[str, Path]] = None,
) -> Dict[str, RLStateFeatures]:
    """Pre-extract ``RLStateFeatures`` once for every testcase in ``manifest``."""
    root = (
        Path(repo_root).resolve()
        if repo_root is not None
        else Path(__file__).resolve().parents[3]
    )
    out: Dict[str, RLStateFeatures] = {}
    for spec in manifest.cases:
        pcb = spec.resolve_pcb_path(root)
        out[spec.case_id] = extract_rl_state_features(
            pcb,
            stackup_preset=spec.stackup_preset,
        )
    return out


def run_feedforward_pass(
    manifest: RLTestcaseManifest,
    actions_by_case: Mapping[str, RLActionParams],
    output_dir: Union[str, Path],
    *,
    pass_id: str,
    repo_root: Optional[Union[str, Path]] = None,
    precomputed_states: Optional[Mapping[str, RLStateFeatures]] = None,
    pass1_rewards_by_case: Optional[Mapping[str, float]] = None,
    workers: Optional[int] = None,
    run_drc: bool = True,
    native_timeout_sec: float = 210.0,
    record_routed_path: bool = True,
    progress_prefix: str = "",
) -> List[RLTrajectoryRecord]:
    """Run a full feed-forward pass across ``manifest.cases`` in parallel via ``ProcessPoolExecutor``."""
    root = (
        Path(repo_root).resolve()
        if repo_root is not None
        else Path(__file__).resolve().parents[3]
    )
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    eff_workers = max(1, min(int(workers or default_rl_workers()), len(manifest.cases)))
    jobs: List[Dict[str, Any]] = []
    for idx, spec in enumerate(manifest.cases):
        if spec.case_id not in actions_by_case:
            raise KeyError(f"Missing RLActionParams for case_id={spec.case_id!r}")
        act = actions_by_case[spec.case_id]
        st = precomputed_states.get(spec.case_id) if precomputed_states else None
        p1_rew = (
            float(pass1_rewards_by_case[spec.case_id])
            if pass1_rewards_by_case and spec.case_id in pass1_rewards_by_case
            else None
        )
        jobs.append(
            {
                "index": idx,
                "spec": spec.to_dict(),
                "action": act.to_dict(),
                "state": st.to_dict() if st is not None else None,
                "output_pcb": str(out_dir / f"{spec.case_id}.kicad_pcb"),
                "pass_id": pass_id,
                "repo_root": str(root),
                "pass1_baseline_reward": p1_rew,
                "record_routed_path": record_routed_path,
                "run_drc": run_drc,
                "native_timeout_sec": float(native_timeout_sec),
            }
        )

    ordered: List[Optional[RLTrajectoryRecord]] = [None] * len(jobs)
    prefix = f"[{progress_prefix}] " if progress_prefix else f"[{pass_id}] "

    if eff_workers == 1:
        for done_cnt, job in enumerate(jobs, start=1):
            idx, rec_dict = _feedforward_worker(job)
            rec = RLTrajectoryRecord.from_dict(rec_dict)
            ordered[idx] = rec
            o = rec.outcome
            print(
                f"{prefix}({done_cnt:2d}/{len(jobs):2d}) {rec.case_id:38s} | "
                f"routed={o.routed_nets:3d}/{o.total_nets:3d} | DRC={o.drc_errors}/{o.drc_unconnected} | "
                f"vias={o.total_hs_vias:3d} | sl={o.inner_stripline_share_pct:5.1f}% | "
                f"NEXT={o.worst_multi_next_pct:5.2f}% | cmp={o.composite_score_100:5.1f} | "
                f"R={o.rl_reward:7.2f} ({o.runtime_s:.1f}s)",
                flush=True,
            )
    else:
        with ProcessPoolExecutor(max_workers=eff_workers) as pool:
            fut_map = {pool.submit(_feedforward_worker, job): job for job in jobs}
            done_cnt = 0
            for fut in as_completed(fut_map):
                done_cnt += 1
                idx, rec_dict = fut.result()
                rec = RLTrajectoryRecord.from_dict(rec_dict)
                ordered[idx] = rec
                o = rec.outcome
                print(
                    f"{prefix}({done_cnt:2d}/{len(jobs):2d}) {rec.case_id:38s} | "
                    f"routed={o.routed_nets:3d}/{o.total_nets:3d} | DRC={o.drc_errors}/{o.drc_unconnected} | "
                    f"vias={o.total_hs_vias:3d} | sl={o.inner_stripline_share_pct:5.1f}% | "
                    f"NEXT={o.worst_multi_next_pct:5.2f}% | cmp={o.composite_score_100:5.1f} | "
                    f"R={o.rl_reward:7.2f} ({o.runtime_s:.1f}s)",
                    flush=True,
                )

    cleanup_kicad_lock_and_prl_files(out_dir)
    return [r for r in ordered if r is not None]


def summarize_records(
    records: Sequence[RLTrajectoryRecord],
    specs_by_id: Mapping[str, RLTestcaseSpec],
) -> Dict[str, Any]:
    """Compute aggregate & per-regime summary statistics across ``records``."""

    def _agg(subset: Sequence[RLTrajectoryRecord]) -> Dict[str, Any]:
        n = len(subset)
        if n == 0:
            return {
                "case_count": 0,
                "full_completion_count": 0,
                "mean_completion_rate": 0.0,
                "drc_clean_count": 0,
                "drc_clean_rate": 0.0,
                "mean_total_hs_vias": 0.0,
                "mean_vias_per_net": 0.0,
                "mean_inner_stripline_share_pct": 0.0,
                "mean_worst_multi_next_pct": 0.0,
                "mean_composite_score_100": 0.0,
                "mean_rl_reward": 0.0,
                "mean_counterfactual_advantage_vs_pass1": 0.0,
                "sum_runtime_s": 0.0,
            }
        full_comp = sum(
            1 for r in subset if r.outcome.routed_nets >= r.outcome.total_nets
        )
        drc_ok = sum(1 for r in subset if r.outcome.drc_clean)
        return {
            "case_count": n,
            "full_completion_count": full_comp,
            "mean_completion_rate": round(
                sum(r.outcome.completion_rate for r in subset) / n, 4
            ),
            "drc_clean_count": drc_ok,
            "drc_clean_rate": round(float(drc_ok) / float(n), 4),
            "mean_total_hs_vias": round(
                sum(float(r.outcome.total_hs_vias) for r in subset) / n, 3
            ),
            "mean_vias_per_net": round(
                sum(r.outcome.vias_per_net for r in subset) / n, 4
            ),
            "mean_inner_stripline_share_pct": round(
                sum(r.outcome.inner_stripline_share_pct for r in subset) / n, 4
            ),
            "mean_worst_multi_next_pct": round(
                sum(r.outcome.worst_multi_next_pct for r in subset) / n, 4
            ),
            "mean_composite_score_100": round(
                sum(r.outcome.composite_score_100 for r in subset) / n, 4
            ),
            "mean_rl_reward": round(
                sum(r.outcome.rl_reward for r in subset) / n, 4
            ),
            "mean_counterfactual_advantage_vs_pass1": round(
                sum(r.counterfactual_advantage_vs_pass1 for r in subset) / n, 4
            ),
            "sum_runtime_s": round(
                sum(r.outcome.runtime_s for r in subset), 3
            ),
        }

    overall = _agg(records)
    multilayer_6l_8l = [
        r
        for r in records
        if int(specs_by_id[r.case_id].num_copper_layers) in (6, 8)
    ]
    only_6l = [
        r for r in records if int(specs_by_id[r.case_id].num_copper_layers) == 6
    ]
    only_8l = [
        r for r in records if int(specs_by_id[r.case_id].num_copper_layers) == 8
    ]
    overall["mean_inner_stripline_share_6l_8l_pct"] = (
        round(
            sum(r.outcome.inner_stripline_share_pct for r in multilayer_6l_8l)
            / len(multilayer_6l_8l),
            4,
        )
        if multilayer_6l_8l
        else 0.0
    )
    overall["mean_inner_stripline_share_6l_pct"] = (
        round(
            sum(r.outcome.inner_stripline_share_pct for r in only_6l) / len(only_6l),
            4,
        )
        if only_6l
        else 0.0
    )
    overall["mean_inner_stripline_share_8l_pct"] = (
        round(
            sum(r.outcome.inner_stripline_share_pct for r in only_8l) / len(only_8l),
            4,
        )
        if only_8l
        else 0.0
    )

    by_regime: Dict[str, Any] = {}
    for regime in REGIME_ORDER:
        reg_subset = [
            r
            for r in records
            if classify_testcase_regime(specs_by_id[r.case_id]) == regime
        ]
        by_regime[regime] = _agg(reg_subset)

    return {
        "aggregate": overall,
        "by_regime": by_regime,
    }


def save_pass_results_json_and_csv(
    records: Sequence[RLTrajectoryRecord],
    manifest: RLTestcaseManifest,
    json_path: Union[str, Path],
    csv_path: Union[str, Path],
    *,
    pass_id: str,
    wall_time_s: float = 0.0,
    workers: int = 1,
    extra_metadata: Optional[Mapping[str, Any]] = None,
) -> Tuple[Path, Path]:
    """Export complete pass summary JSON and flat scalar CSV for ``records``."""
    specs_by_id = manifest.by_id()
    summary = summarize_records(records, specs_by_id)

    enriched_items: List[Dict[str, Any]] = []
    csv_rows: List[Dict[str, Any]] = []

    for rec in records:
        spec = specs_by_id[rec.case_id]
        regime = classify_testcase_regime(spec)
        enable_pin_swap = not is_bus2l_testcase(spec)
        item = rec.to_dict()
        item["regime"] = regime
        item["family"] = spec.family
        item["tier"] = spec.tier
        item["stackup_preset"] = spec.stackup_preset
        item["topology_mode"] = spec.topology_mode
        item["orientation_tag"] = spec.orientation_tag
        item["enable_pin_swap"] = enable_pin_swap
        item["rl_reward"] = rec.outcome.rl_reward
        item["composite_score_100"] = rec.outcome.composite_score_100
        enriched_items.append(item)

        o = rec.outcome
        a = rec.action
        s = rec.state
        lw = o.layer_wirelength_mm
        csv_rows.append(
            {
                "case_id": rec.case_id,
                "pass_id": str(rec.pass_id),
                "regime": regime,
                "family": spec.family,
                "tier": spec.tier,
                "stackup_preset": spec.stackup_preset,
                "num_copper_layers": spec.num_copper_layers,
                "num_signal_layers": spec.num_signal_layers,
                "topology_mode": spec.topology_mode,
                "orientation_tag": spec.orientation_tag,
                "board_w_mm": spec.board_w_mm,
                "board_h_mm": spec.board_h_mm,
                "board_area_mm2": spec.board_area_mm2,
                "enable_pin_swap": enable_pin_swap,
                "routed_nets": o.routed_nets,
                "total_nets": o.total_nets,
                "completion_rate": o.completion_rate,
                "native_conflicts": o.native_conflicts,
                "drc_errors": o.drc_errors,
                "drc_unconnected": o.drc_unconnected,
                "drc_clean": o.drc_clean,
                "total_hs_vias": o.total_hs_vias,
                "vias_per_net": o.vias_per_net,
                "total_wirelength_mm": o.total_wirelength_mm,
                "wl_f_cu_mm": lw.get("F.Cu", 0.0),
                "wl_in2_cu_mm": lw.get("In2.Cu", 0.0),
                "wl_in3_cu_mm": lw.get("In3.Cu", 0.0),
                "wl_in5_cu_mm": lw.get("In5.Cu", 0.0),
                "wl_b_cu_mm": lw.get("B.Cu", 0.0),
                "inner_stripline_share_pct": o.inner_stripline_share_pct,
                "non_obtuse_bends": o.non_obtuse_bends,
                "se_within_10pct_pct": o.se_within_10pct_pct,
                "diff_within_10pct_pct": o.diff_within_10pct_pct,
                "worst_multi_next_pct": o.worst_multi_next_pct,
                "sk1_ps": o.sk1_ps,
                "sk2_ps": o.sk2_ps,
                "sk3_ps": o.sk3_ps,
                "placement_density_score_100": o.placement_density_score_100,
                "routing_density_score_100": o.routing_density_score_100,
                "routing_quality_score_100": o.routing_quality_score_100,
                "em_si_score_100": o.em_si_score_100,
                "composite_score_100": o.composite_score_100,
                "rl_reward": o.rl_reward,
                "counterfactual_advantage_vs_pass1": rec.counterfactual_advantage_vs_pass1,
                "runtime_s": o.runtime_s,
                "act_via_cost": a.via_cost,
                "act_spread_cost": a.spread_cost,
                "act_ortho_layer_bias": a.ortho_layer_bias,
                "act_inner_layer_bonus": a.inner_layer_bonus,
                "act_open_r2": a.open_r2 if a.open_r2 is not None else "",
                "act_exact_data_vias": (
                    a.exact_data_vias if a.exact_data_vias is not None else ""
                ),
                "act_use_coupled_diff_backbones": a.use_coupled_diff_backbones,
                "act_native_max_iters": a.native_max_iters,
                "act_native_refine_rounds": a.native_refine_rounds,
                "act_dqs_margin_mm": a.dqs_margin_mm,
                "act_ck_margin_mm": a.ck_margin_mm if a.ck_margin_mm is not None else "",
                "act_max_accordion_amplitude_mm": a.max_accordion_amplitude_mm,
                "act_elastic_tauten_rounds": a.elastic_tauten_rounds,
                "act_elastic_xtalk_rounds": a.elastic_xtalk_rounds,
                "state_placement_density_pct": s.placement_density_pct,
                "state_kendall_tau_inversion_ratio": s.kendall_tau_inversion_ratio,
                "state_orientation_angle_delta_deg": s.orientation_angle_delta_deg,
                "state_channel_capacity_ratio_kappa": s.channel_capacity_ratio_kappa,
                "state_p15_free_3w_tracks": s.p15_free_3w_tracks,
                "routed_pcb_path": rec.routed_pcb_path,
            }
        )

    payload: Dict[str, Any] = {
        "schema_version": "rl_pass_results_v1",
        "dataset_name": manifest.dataset_name,
        "pass_id": pass_id,
        "total_cases": len(records),
        "wall_time_s": round(_finite(wall_time_s), 3),
        "workers": int(workers),
        "metadata": dict(extra_metadata) if extra_metadata else {},
        "aggregate": summary["aggregate"],
        "by_regime": summary["by_regime"],
        "results": enriched_items,
    }

    out_json = Path(json_path).resolve()
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    out_csv = Path(csv_path).resolve()
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    if csv_rows:
        fieldnames = list(csv_rows[0].keys())
        with out_csv.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(csv_rows)
    else:
        out_csv.write_text("", encoding="utf-8")

    return out_json, out_csv


__all__ = [
    "REGIME_ORDER",
    "SIGNAL_LAYER_REPORT_ORDER",
    "build_pass1_baseline_action",
    "build_pipeline_options_for_action",
    "build_router_config_for_testcase",
    "classify_testcase_regime",
    "compute_layer_wirelength_breakdown",
    "compute_rl_reward",
    "default_rl_workers",
    "evaluate_routed_testcase_4d",
    "extract_all_states",
    "is_bus2l_testcase",
    "run_feedforward_pass",
    "run_single_feedforward_case",
    "save_pass_results_json_and_csv",
    "save_trajectories_jsonl",
    "summarize_records",
]
