"""Parallel 2-Stage PPO + Elite-Replay CEM Trainer for 4-Layer Minimum-Area DDR PCBs.

Executes ``n_generations`` of parallel ``ProcessPoolExecutor`` rollouts:
  1. Sample ``surrogate_batch_size`` full actions from ``MLPActorCritic`` (plus local elite
     perturbations on ``gen >= 1`` for tight minimum-area boundary exploration).
  2. Evaluate Stage-A fast placement & 4-layer channel feasibility surrogate in parallel.
  3. Select top ``full_eval_batch_size`` Stage-A feasible candidates — stratified for diversity
     across placement coordinates and ``fanout_strategy`` — and run Stage-B full 4-layer C++
     routing + dual KiCad 10 DRC + routing outlines + 2D-Laplace EM in parallel.
  4. Perform ``ppo_update`` with Elite-Replay anchor on verified rollouts, update the best
     ``0/0``-DRC minimum-area winner & checkpoint, and persist ``rollouts.jsonl`` +
     ``training_history.json``.
"""

from __future__ import annotations

import csv
import json
import math
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from ..rl_dataset.generator import cleanup_kicad_lock_and_prl_files
from ..verify.kicad_drc import run_kicad_drc
from .env_4layer import (
    RL4LayerEnvConfig,
    RL4LayerMinAreaEnv,
    StageASurrogateOutcome,
    StageBFullOutcome,
    _finite,
    _stage_a_worker,
    _stage_b_worker,
)
from .policy_net import (
    DecodedRL4LayerAction,
    FANOUT_STRATEGIES,
    IDX_FANOUT_STRATEGY,
    IDX_ROUTING_STYLE,
    MLPActorCritic,
    RAW_ACTION_DIM,
    ROUTING_STYLES,
    SLICE_CHANNEL,
    SLICE_FANOUT_CONT,
    SLICE_PLACEMENT,
)


def default_trainer_workers() -> int:
    """Return balanced worker count (`6..8` on multi-core hosts) for parallel 4-layer rollouts."""
    cpus = os.cpu_count() or 4
    if cpus >= 12:
        return min(8, max(6, cpus // 2))
    return max(2, min(6, cpus))


def compute_straggler_threads(
    active_jobs: int, *, total_cores: Optional[int] = None, max_threads_per_job: int = 2,
) -> int:
    """Budget spare CPU cores among concurrently routing candidates."""
    cores = total_cores if total_cores is not None else os.cpu_count() or 1
    return max(1, min(max_threads_per_job, cores // max(1, active_jobs)))


def _sanitize_json_tree(obj: Any) -> Any:
    """Recursively guarantee all numeric entries in JSON/JSONL records are finite."""
    if isinstance(obj, float):
        return round(obj, 6) if math.isfinite(obj) else 0.0
    if isinstance(obj, (int, str, bool)) or obj is None:
        return obj
    if isinstance(obj, np.floating):
        f = float(obj)
        return round(f, 6) if math.isfinite(f) else 0.0
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return [_sanitize_json_tree(x) for x in obj.tolist()]
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_json_tree(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_tree(x) for x in obj]
    return str(obj)


@dataclass
class TrainerConfig:
    """Hyperparameters for ``PPOCEM4LayerTrainer``."""

    n_generations: int = 8
    surrogate_batch_size: int = 32
    full_eval_batch_size: int = 7
    max_workers: int = field(default_factory=default_trainer_workers)
    clip_eps: float = 0.20
    entropy_coef: float = 0.015
    vf_coef: float = 0.50
    ppo_epochs: int = 6
    elite_buffer_size: int = 8
    elite_weight: float = 0.25
    elite_perturb_fraction: float = 0.28
    elite_perturb_sigma: float = 0.32
    max_stage_a_rejects_in_ppo: int = 8
    keep_all_routed_pcbs: bool = False
    verify_winner_unrouted_drc: bool = True
    run_tag: str = "zynq7020_4l_flyby"
    seed: int = 42

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class EliteRecord:
    """Verified ``0/0``-DRC feasible minimum-area elite rollout stored in the replay buffer."""

    generation: int
    candidate_index: int
    state_vec: Tuple[float, ...]
    raw_action: Tuple[float, ...]
    decoded_action: DecodedRL4LayerAction
    stage_a: StageASurrogateOutcome
    stage_b: StageBFullOutcome
    unrouted_pcb_saved: str = ""
    routed_pcb_saved: str = ""

    @property
    def reward(self) -> float:
        return float(self.stage_b.reward)

    @property
    def board_area_mm2(self) -> float:
        return float(self.stage_b.board_area_mm2)

    @property
    def alpha_outline_area_mm2(self) -> float:
        return float(self.stage_b.alpha_outline_area_mm2)

    def rank_key(
        self,
        *,
        ref_board_area_mm2: float,
        baseline_alpha_limit_mm2: Optional[float],
    ) -> Tuple[Any, ...]:
        """Lexicographic winner rank key: beat reference board & alpha outline, then minimize area & maximize reward."""
        beats_board = 1 if self.board_area_mm2 < ref_board_area_mm2 - 1e-3 else 0
        beats_alpha = (
            1
            if (
                baseline_alpha_limit_mm2 is None
                or self.alpha_outline_area_mm2 < baseline_alpha_limit_mm2 - 1e-3
            )
            else 0
        )
        return (
            beats_board and beats_alpha,
            beats_board,
            beats_alpha,
            -round(self.alpha_outline_area_mm2, 3),
            -round(self.board_area_mm2, 3),
            round(self.reward, 4),
        )

    def to_dict(self) -> Dict[str, Any]:
        return _sanitize_json_tree(
            {
                "generation": self.generation,
                "candidate_index": self.candidate_index,
                "reward": self.reward,
                "board_w_mm": self.stage_b.board_w_mm,
                "board_h_mm": self.stage_b.board_h_mm,
                "board_area_mm2": self.board_area_mm2,
                "alpha_outline_area_mm2": self.alpha_outline_area_mm2,
                "convex_hull_area_mm2": self.stage_b.convex_hull_area_mm2,
                "aabb_area_mm2": self.stage_b.aabb_area_mm2,
                "placement_density_pct": self.stage_b.placement_density_pct,
                "se_within_10pct_pct": self.stage_b.se_within_10pct_pct,
                "diff_within_10pct_pct": self.stage_b.diff_within_10pct_pct,
                "worst_multi_next_pct": self.stage_b.worst_multi_next_pct,
                "em_si_score_100": self.stage_b.em_si_score_100,
                "routing_quality_score_100": self.stage_b.routing_quality_score_100,
                "composite_score_100": self.stage_b.composite_score_100,
                "total_hs_vias": self.stage_b.total_hs_vias,
                "max_byte_lane_vias": self.stage_b.max_byte_lane_vias,
                "max_acc_ck_vias": self.stage_b.max_acc_ck_vias,
                "dual_drc_passed": self.stage_b.dual_drc_passed,
                "sink_paths_connected": self.stage_b.sink_paths_connected,
                "sink_paths_expected": self.stage_b.sink_paths_expected,
                "decoded_action": self.decoded_action.to_dict(),
                "raw_action": list(self.raw_action),
                "unrouted_pcb_saved": self.unrouted_pcb_saved,
                "routed_pcb_saved": self.routed_pcb_saved,
            }
        )


def select_diverse_stage_b_candidates(
    stage_a_outcomes: Sequence[StageASurrogateOutcome],
    decoded_actions: Sequence[DecodedRL4LayerAction],
    *,
    full_eval_batch_size: int,
    ref_board_area_mm2: float,
) -> List[int]:
    """Select top ``full_eval_batch_size`` Stage-A candidates stratified across area, ``kappa_4l``, and fan-out.

    Ensures the Stage-B parallel batch simultaneously probes:
      1. The ultra-tight minimum-area Stage-A feasible frontier,
      2. A safe-margin compact anchor (``kappa_4l >= 0.35`` and ``board_area < ref_board_area``)
         so early generations reliably bank ``0/0``-DRC feasible anchors,
      3. Distinct ``fanout_strategy`` choices and non-duplicate ``(dram_c2c_mm, ctrl_to_dram_dy_mm)`` cells.
    """
    k_target = max(1, min(int(full_eval_batch_size), len(stage_a_outcomes)))
    feasible_idxs = [i for i, out in enumerate(stage_a_outcomes) if out.feasible_stage_a]

    if not feasible_idxs:
        # Fallback: pick least-infeasible overlap-free candidates sorted by surrogate_reward descending
        ranked_all = sorted(
            range(len(stage_a_outcomes)),
            key=lambda i: (
                stage_a_outcomes[i].courtyard_overlap_mm2 <= 1e-4,
                stage_a_outcomes[i].surrogate_reward,
            ),
            reverse=True,
        )
        return ranked_all[:k_target]

    if len(feasible_idxs) <= k_target:
        return sorted(feasible_idxs, key=lambda i: stage_a_outcomes[i].surrogate_reward, reverse=True)

    # Sort feasible pool primarily by smallest board_area_mm2, breaking ties by higher surrogate_reward
    by_min_area = sorted(
        feasible_idxs,
        key=lambda i: (round(stage_a_outcomes[i].board_area_mm2, 2), -stage_a_outcomes[i].surrogate_reward),
    )
    by_surrogate = sorted(
        feasible_idxs,
        key=lambda i: stage_a_outcomes[i].surrogate_reward,
        reverse=True,
    )

    selected: List[int] = []

    def _placement_far_enough(cand_idx: int, min_dist_mm: float = 0.25) -> bool:
        cp = decoded_actions[cand_idx].placement
        c_strat = decoded_actions[cand_idx].fanout_route.fanout_strategy
        for s_idx in selected:
            sp = decoded_actions[s_idx].placement
            dist = math.hypot(
                cp.dram_c2c_mm - sp.dram_c2c_mm,
                cp.ctrl_to_dram_dy_mm - sp.ctrl_to_dram_dy_mm,
                0.5 * (cp.ctrl_lateral_dx_mm - sp.ctrl_lateral_dx_mm),
            )
            if dist < min_dist_mm and decoded_actions[s_idx].fanout_route.fanout_strategy == c_strat:
                return False
        return True

    # Area-bucket stratification on Zynq-7020-scale boards (< 2000 mm2) so Stage-B always evaluates
    # roomy 0/0-DRC-capable open_r2=6 placements alongside tighter ones (#539).
    if ref_board_area_mm2 <= 2000.0:
        for lo_a, hi_a in ((1700.0, 1848.0), (1610.0, 1700.0), (1520.0, 1610.0)):
            if len(selected) >= k_target:
                break
            bucket_cands = [
                i
                for i in by_surrogate
                if i not in selected
                and lo_a <= stage_a_outcomes[i].board_area_mm2 < hi_a
                and _placement_far_enough(i, 0.20)
            ]
            if not bucket_cands:
                bucket_cands = [
                    i
                    for i in by_surrogate
                    if i not in selected and lo_a <= stage_a_outcomes[i].board_area_mm2 < hi_a
                ]
            if bucket_cands:
                selected.append(bucket_cands[0])

    # Slot 1: Tightest minimum-area feasible placement
    if by_min_area[0] not in selected and len(selected) < k_target:
        selected.append(by_min_area[0])

    # Slot 2: Highest surrogate-score compact candidate with comfortable channel headroom (kappa_4l >= 0.355)
    safe_compact = [
        i
        for i in by_surrogate
        if i not in selected
        and stage_a_outcomes[i].board_area_mm2 < ref_board_area_mm2 - 1.0
        and stage_a_outcomes[i].kappa_4l >= 0.355
        and _placement_far_enough(i, 0.20)
    ]
    if safe_compact and len(selected) < k_target:
        selected.append(safe_compact[0])

    # Slots 3..: Ensure each represented fanout_strategy present in feasible pool gets at least 1 trial
    seen_strats = {decoded_actions[i].fanout_route.fanout_strategy for i in selected}
    for strat in FANOUT_STRATEGIES:
        if len(selected) >= k_target or strat in seen_strats:
            continue
        strat_cands = [
            i
            for i in by_surrogate
            if i not in selected
            and decoded_actions[i].fanout_route.fanout_strategy == strat
            and _placement_far_enough(i, 0.15)
        ]
        if strat_cands:
            selected.append(strat_cands[0])
            seen_strats.add(strat)

    # Fill remaining slots alternating min-area frontier and top surrogate score with placement diversity
    interleaved: List[int] = []
    for a_i, s_i in zip(by_min_area, by_surrogate):
        interleaved.extend((a_i, s_i))
    for idx in interleaved:
        if len(selected) >= k_target:
            break
        if idx not in selected and _placement_far_enough(idx, 0.22):
            selected.append(idx)

    # Final fill if strict spacing left slots open
    for idx in by_surrogate:
        if len(selected) >= k_target:
            break
        if idx not in selected:
            selected.append(idx)

    return selected


class PPOCEM4LayerTrainer:
    """Parallel 2-Stage Actor-Critic PPO + Elite-Replay CEM Trainer for 4-Layer Minimum-Area PCBs."""

    def __init__(
        self,
        env: RL4LayerMinAreaEnv,
        policy: MLPActorCritic,
        config: TrainerConfig,
        output_dir: Union[str, Path],
    ) -> None:
        self.env = env
        self.policy = policy
        self.config = config
        self.output_dir = Path(output_dir).resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        if self.env.config.placement_bounds is not None:
            self.policy.set_placement_bounds(self.env.config.placement_bounds)

        self.initial_placement: Optional[Mapping[str, float]] = None
        self.elites: List[EliteRecord] = []
        self.best_winner: Optional[EliteRecord] = None
        self.generation_summaries: List[Dict[str, Any]] = []
        self.rollout_count_stage_a: int = 0
        self.rollout_count_stage_b: int = 0

    def _sample_generation_batch(
        self,
        state_vec: np.ndarray,
        gen_idx: int,
        rng: np.random.Generator,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[DecodedRL4LayerAction], List[str]]:
        """Sample ``surrogate_batch_size`` actions combining on-policy samples + local elite shrink perturbations."""
        bsz = max(2, int(self.config.surrogate_batch_size))
        states_batch = np.repeat(state_vec.reshape(1, -1), bsz, axis=0)
        p_bounds = self.env.config.placement_bounds

        n_perturb = 0
        if gen_idx >= 1 and self.elites and float(self.config.elite_perturb_fraction) > 0.0:
            n_perturb = min(bsz // 2, max(2, int(round(bsz * float(self.config.elite_perturb_fraction)))))
        n_policy = bsz - n_perturb

        raw_pol, _, _, _ = self.policy.sample_actions(
            states_batch[:n_policy],
            deterministic=False,
            rng=rng,
            placement_bounds=p_bounds,
        )
        origins = ["policy"] * n_policy
        raw_parts = [raw_pol]

        # On Gen >= 1, include deterministic policy mean as candidate 0 so current mode is always evaluated
        raw_det, _, _, _ = self.policy.sample_action(
            state_vec,
            deterministic=True,
            placement_bounds=p_bounds,
        )
        raw_pol[0] = raw_det
        origins[0] = "policy_mean"
        if gen_idx == 0 and self.initial_placement is not None:
            raw_pol[0, SLICE_PLACEMENT] = self.policy.placement_head.encode_physical(
                self.initial_placement, bounds_override=p_bounds,
            )
            origins[0] = "seed_placement"

        if n_perturb > 0:
            sigma = float(self.config.elite_perturb_sigma) * (0.88 ** max(0, gen_idx - 1))
            raw_elites = np.empty((n_perturb, RAW_ACTION_DIM), dtype=np.float64)
            for k in range(n_perturb):
                parent = self.elites[k % len(self.elites)]
                base = np.asarray(parent.raw_action, dtype=np.float64).copy()
                # Bias half of elite perturbations slightly downward in C2C / Ctrl-DRAM dY to probe tighter area!
                noise_p = rng.normal(loc=-0.18 if (k % 2 == 0) else 0.0, scale=sigma, size=5)
                noise_c = rng.normal(loc=-0.10 if (k % 2 == 0) else 0.0, scale=sigma, size=8)
                noise_rc = rng.normal(loc=0.0, scale=sigma, size=5)
                base[SLICE_PLACEMENT] += noise_p
                base[SLICE_CHANNEL] += noise_c
                base[SLICE_FANOUT_CONT] += noise_rc
                if rng.random() < 0.22:
                    base[IDX_FANOUT_STRATEGY] = float(rng.integers(0, len(FANOUT_STRATEGIES)))
                if rng.random() < 0.15:
                    base[IDX_ROUTING_STYLE] = float(rng.integers(0, len(ROUTING_STYLES)))
                raw_elites[k] = base
                origins.append(f"elite_perturb_g{parent.generation}")
            raw_parts.append(raw_elites)

        raw_all = np.concatenate(raw_parts, axis=0)
        # Evaluate exact log_probs and values under current policy so PPO importance ratios start at 1.0
        lp_all, _, vals_all = self.policy.evaluate_actions(states_batch, raw_all)
        decoded_all = [self.policy.decode_action(raw_all[i], placement_bounds=p_bounds) for i in range(bsz)]
        return raw_all, lp_all, vals_all, decoded_all, origins

    _route_worker = staticmethod(_stage_b_worker)
    _pool: Optional[ProcessPoolExecutor] = None

    def _workers(self, count: int):
        if self._pool is not None:
            return nullcontext(self._pool)
        return ProcessPoolExecutor(max_workers=count)

    def _run_stage_a_parallel(
        self,
        decoded_actions: Sequence[DecodedRL4LayerAction],
        gen_work_dir: Path,
    ) -> List[StageASurrogateOutcome]:
        jobs: List[Dict[str, Any]] = []
        env_cfg_dict = self.env.config.to_dict()
        for idx, act in enumerate(decoded_actions):
            jobs.append(
                {
                    "index": idx,
                    "env_config": env_cfg_dict,
                    "action": act.to_dict(),
                    "output_unrouted_pcb": str(gen_work_dir / f"cand_{idx:02d}_unrouted.kicad_pcb"),
                    "run_unrouted_drc": bool(self.env.config.run_unrouted_drc_stage_a),
                    "extract_post_state": False,
                }
            )

        eff_workers = max(1, min(int(self.config.max_workers), len(jobs)))
        ordered: List[Optional[StageASurrogateOutcome]] = [None] * len(jobs)

        if eff_workers == 1:
            for job in jobs:
                idx, res_d = _stage_a_worker(job)
                ordered[idx] = StageASurrogateOutcome.from_dict(res_d)
        else:
            with self._workers(eff_workers) as pool:
                futs = [pool.submit(_stage_a_worker, job) for job in jobs]
                for fut in as_completed(futs):
                    idx, res_d = fut.result()
                    ordered[idx] = StageASurrogateOutcome.from_dict(res_d)

        cleanup_kicad_lock_and_prl_files(gen_work_dir)
        return [r for r in ordered if r is not None]

    def _run_stage_b_parallel(
        self,
        selected_indices: Sequence[int],
        decoded_actions: Sequence[DecodedRL4LayerAction],
        stage_a_outcomes: Sequence[StageASurrogateOutcome],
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
                # Re-synthesize if Stage-A fell back without writing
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
        for i, job in enumerate(jobs):
            job["native_portfolio"] = compute_straggler_threads(min(eff_workers, len(jobs) - i))
        results: Dict[int, StageBFullOutcome] = {}

        if eff_workers == 1:
            for done_cnt, job in enumerate(jobs, start=1):
                idx, res_d = self._route_worker(job)
                sb = StageBFullOutcome.from_dict(res_d)
                results[idx] = sb
                self._log_stage_b_line(gen_idx, done_cnt, len(jobs), idx, decoded_actions[idx], sb)
        else:
            with self._workers(eff_workers) as pool:
                fut_map = {pool.submit(self._route_worker, job): job for job in jobs}
                done_cnt = 0
                for fut in as_completed(fut_map):
                    done_cnt += 1
                    idx, res_d = fut.result()
                    sb = StageBFullOutcome.from_dict(res_d)
                    results[idx] = sb
                    self._log_stage_b_line(gen_idx, done_cnt, len(jobs), idx, decoded_actions[idx], sb)

        cleanup_kicad_lock_and_prl_files(gen_work_dir)
        return results

    def _log_stage_b_line(
        self,
        gen_idx: int,
        done_cnt: int,
        total_cnt: int,
        cand_idx: int,
        act: DecodedRL4LayerAction,
        sb: StageBFullOutcome,
    ) -> None:
        tag = "FEASIBLE" if sb.feasible else "REJECT  "
        print(
            f"  [Gen {gen_idx:02d} B {done_cnt}/{total_cnt} c{cand_idx:02d}] {tag} | "
            f"{sb.board_w_mm:4.1f}x{sb.board_h_mm:4.1f}={sb.board_area_mm2:7.2f}mm2 "
            f"(alpha={sb.alpha_outline_area_mm2:7.2f}) | "
            f"nets={sb.routed_nets}/{sb.total_nets} DRC={sb.drc_errors}/{sb.drc_unconnected} "
            f"paths={sb.sink_paths_connected}/{sb.sink_paths_expected} | "
            f"SE/Diff={sb.se_within_10pct_pct:5.1f}/{sb.diff_within_10pct_pct:5.1f}% "
            f"SK2={sb.sk2_worst_mm:5.2f}(u{sb.sk2_ug933_cnt}/{sb.sk2_total},j{sb.sk2_jedec_cnt}/{sb.sk2_total}) "
            f"ACC={sb.acc_ck_worst_mm:5.2f}({sb.acc_ck_jedec_cnt}/{sb.acc_ck_total}) "
            f"vias={sb.total_hs_vias:3d}(b{sb.max_byte_lane_vias}/a{sb.max_acc_ck_vias}) | "
            f"fo={act.fanout_route.fanout_strategy:16s} R={sb.reward:7.2f} ({sb.runtime_s:.1f}s)",
            flush=True,
        )

    def _register_elite_if_feasible(
        self,
        *,
        gen_idx: int,
        cand_idx: int,
        state_vec: np.ndarray,
        raw_action: np.ndarray,
        decoded_action: DecodedRL4LayerAction,
        stage_a: StageASurrogateOutcome,
        stage_b: StageBFullOutcome,
    ) -> None:
        if not stage_b.feasible:
            return

        unrouted_src = Path(stage_b.unrouted_pcb_path)
        routed_src = Path(stage_b.routed_pcb_path)
        if self.config.verify_winner_unrouted_drc and unrouted_src.is_file():
            u_drc = run_kicad_drc(unrouted_src, refill_zones=True, severity_all=True)
            cleanup_kicad_lock_and_prl_files(unrouted_src.parent)
            if u_drc.error_count > 0:
                return

        rec = EliteRecord(
            generation=gen_idx,
            candidate_index=cand_idx,
            state_vec=tuple(float(x) for x in state_vec.reshape(-1)),
            raw_action=tuple(float(x) for x in raw_action.reshape(-1)),
            decoded_action=decoded_action,
            stage_a=stage_a,
            stage_b=stage_b,
        )

        ref_b = self.env.config.ref_board_area_mm2
        alpha_lim = self.env.config.baseline_alpha_limit_mm2

        is_new_best = (
            self.best_winner is None
            or rec.rank_key(ref_board_area_mm2=ref_b, baseline_alpha_limit_mm2=alpha_lim)
            > self.best_winner.rank_key(ref_board_area_mm2=ref_b, baseline_alpha_limit_mm2=alpha_lim)
        )
        if is_new_best:
            best_unrouted = self.output_dir / f"best_{self.config.run_tag}_unrouted.kicad_pcb"
            best_routed = self.output_dir / f"best_{self.config.run_tag}_routed.kicad_pcb"
            self._copy_pcb_with_pro(unrouted_src, best_unrouted)
            self._copy_pcb_with_pro(routed_src, best_routed)
            rec.unrouted_pcb_saved = str(best_unrouted)
            rec.routed_pcb_saved = str(best_routed)
            self.best_winner = rec

        self.elites.append(rec)
        self.elites.sort(
            key=lambda e: e.rank_key(ref_board_area_mm2=ref_b, baseline_alpha_limit_mm2=alpha_lim),
            reverse=True,
        )
        del self.elites[max(1, int(self.config.elite_buffer_size)) :]

    @staticmethod
    def _copy_pcb_with_pro(src_pcb: Path, dst_pcb: Path) -> None:
        if not src_pcb.is_file():
            return
        dst_pcb.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_pcb, dst_pcb)
        src_pro = src_pcb.with_suffix(".kicad_pro")
        if src_pro.is_file():
            shutil.copy2(src_pro, dst_pcb.with_suffix(".kicad_pro"))

    def train(
        self,
        *,
        rollouts_jsonl_path: Optional[Union[str, Path]] = None,
        history_json_path: Optional[Union[str, Path]] = None,
        checkpoint_npz_path: Optional[Union[str, Path]] = None,
        leaderboard_csv_path: Optional[Union[str, Path]] = None,
        append_rollouts: bool = False,
        extra_history_metadata: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Execute ``n_generations`` of 2-stage parallel Actor-Critic RL minimum-area optimization."""
        workers = min(self.config.max_workers, self.config.surrogate_batch_size)
        # Shutdown is guaranteed even if routing or checkpointing fails.
        with ProcessPoolExecutor(max_workers=workers) if workers > 1 else nullcontext() as pool:
            self._pool = pool
            try:
                return self._train(
                    rollouts_jsonl_path=rollouts_jsonl_path,
                    history_json_path=history_json_path,
                    checkpoint_npz_path=checkpoint_npz_path,
                    leaderboard_csv_path=leaderboard_csv_path,
                    append_rollouts=append_rollouts,
                    extra_history_metadata=extra_history_metadata,
                )
            finally:
                self._pool = None

    def _train(
        self,
        *,
        rollouts_jsonl_path: Optional[Union[str, Path]] = None,
        history_json_path: Optional[Union[str, Path]] = None,
        checkpoint_npz_path: Optional[Union[str, Path]] = None,
        leaderboard_csv_path: Optional[Union[str, Path]] = None,
        append_rollouts: bool = False,
        extra_history_metadata: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        t_train_start = time.perf_counter()
        rollouts_path = (
            Path(rollouts_jsonl_path).resolve()
            if rollouts_jsonl_path is not None
            else (self.output_dir / "rollouts.jsonl")
        )
        history_path = (
            Path(history_json_path).resolve()
            if history_json_path is not None
            else (self.output_dir / "training_history.json")
        )
        ckpt_npz = (
            Path(checkpoint_npz_path).resolve()
            if checkpoint_npz_path is not None
            else (self.output_dir / "policy_checkpoint.npz")
        )
        leaderboard_path = (
            Path(leaderboard_csv_path).resolve()
            if leaderboard_csv_path is not None
            else (self.output_dir / "leaderboard.csv")
        )

        if not append_rollouts and rollouts_path.is_file():
            rollouts_path.unlink()

        init_state = self.env.reset()
        state_vec = np.asarray(init_state.to_vector(), dtype=np.float64)
        rng = np.random.default_rng(int(self.config.seed))

        work_root = self.output_dir / f"_work_{self.config.run_tag}"
        work_root.mkdir(parents=True, exist_ok=True)
        stage_b_leaderboard_rows: List[Dict[str, Any]] = []

        for gen_idx in range(int(self.config.n_generations)):
            t_gen = time.perf_counter()
            gen_dir = work_root / f"gen_{gen_idx:02d}"
            gen_dir.mkdir(parents=True, exist_ok=True)

            raw_acts, old_lps, pred_vals, decoded_acts, origins = self._sample_generation_batch(
                state_vec,
                gen_idx,
                rng,
            )

            # 1. Stage-A parallel placement + 4L channel prescreen
            stage_a_list = self._run_stage_a_parallel(decoded_acts, gen_dir)
            self.rollout_count_stage_a += len(stage_a_list)
            stage_a_feas_cnt = sum(1 for sa in stage_a_list if sa.feasible_stage_a)

            # 2. Diverse Stage-B selection & parallel full C++ routing + dual DRC + 2D-Laplace EM
            selected_b_idxs = select_diverse_stage_b_candidates(
                stage_a_list,
                decoded_acts,
                full_eval_batch_size=self.config.full_eval_batch_size,
                ref_board_area_mm2=self.env.config.ref_board_area_mm2,
            )
            if (origins[0] == "seed_placement" and stage_a_list[0].feasible_stage_a
                    and selected_b_idxs and 0 not in selected_b_idxs):
                selected_b_idxs[-1] = 0
            print(
                f"[RL-4L {self.config.run_tag} Gen {gen_idx:02d}] Stage-A feasible={stage_a_feas_cnt}/{len(stage_a_list)} "
                f"-> running Stage-B on {len(selected_b_idxs)} diverse candidates (workers={self.config.max_workers})...",
                flush=True,
            )
            stage_b_map = self._run_stage_b_parallel(
                selected_b_idxs,
                decoded_acts,
                stage_a_list,
                gen_dir,
                gen_idx,
            )
            self.rollout_count_stage_b += len(stage_b_map)

            # 3. Update Elite Replay buffer & best feasible winner BEFORE deleting temp files
            for b_idx, sb in stage_b_map.items():
                self._register_elite_if_feasible(
                    gen_idx=gen_idx,
                    cand_idx=b_idx,
                    state_vec=state_vec,
                    raw_action=raw_acts[b_idx],
                    decoded_action=decoded_acts[b_idx],
                    stage_a=stage_a_list[b_idx],
                    stage_b=sb,
                )

            # 4. Assemble verified PPO update batch (all Stage-B rollouts + boundary Stage-A rejects)
            ppo_indices: List[int] = list(selected_b_idxs)
            ppo_rewards_list: List[float] = [float(stage_b_map[i].reward) for i in selected_b_idxs]

            infeas_a_idxs = sorted(
                [i for i, sa in enumerate(stage_a_list) if (not sa.feasible_stage_a) and (i not in stage_b_map)],
                key=lambda i: stage_a_list[i].surrogate_reward,
                reverse=True,
            )[: max(0, int(self.config.max_stage_a_rejects_in_ppo))]
            for a_idx in infeas_a_idxs:
                ppo_indices.append(a_idx)
                ppo_rewards_list.append(float(stage_a_list[a_idx].surrogate_reward))

            ppo_states = np.repeat(state_vec.reshape(1, -1), len(ppo_indices), axis=0)
            ppo_actions = raw_acts[ppo_indices]
            ppo_old_lps = old_lps[ppo_indices]
            ppo_rewards = np.asarray(ppo_rewards_list, dtype=np.float64)

            if self.elites:
                e_states = np.asarray([e.state_vec for e in self.elites], dtype=np.float64)
                e_actions = np.asarray([e.raw_action for e in self.elites], dtype=np.float64)
            else:
                e_states = None
                e_actions = None

            ppo_stats = self.policy.ppo_update(
                ppo_states,
                ppo_actions,
                ppo_old_lps,
                ppo_rewards,
                clip_eps=self.config.clip_eps,
                entropy_coef=self.config.entropy_coef,
                vf_coef=self.config.vf_coef,
                epochs=self.config.ppo_epochs,
                elite_states=e_states,
                elite_actions=e_actions,
                elite_weight=self.config.elite_weight,
            )

            # 5. Append all candidate rollout records (finite tensors guaranteed) to rollouts.jsonl
            rollout_lines: List[str] = []
            for idx in range(len(stage_a_list)):
                sa = stage_a_list[idx]
                sb_opt = stage_b_map.get(idx)
                rec_payload = _sanitize_json_tree(
                    {
                        "run_tag": self.config.run_tag,
                        "topology_mode": self.env.config.topology_mode,
                        "stackup_preset": self.env.config.stackup_preset,
                        "generation": gen_idx,
                        "candidate_index": idx,
                        "origin": origins[idx],
                        "evaluated_stage_b": sb_opt is not None,
                        "feasible": bool(sb_opt.feasible) if sb_opt is not None else False,
                        "final_reward": float(sb_opt.reward) if sb_opt is not None else float(sa.surrogate_reward),
                        "old_log_prob": float(old_lps[idx]),
                        "value_estimate": float(pred_vals[idx]),
                        "state": [float(x) for x in state_vec],
                        "raw_action": [float(x) for x in raw_acts[idx]],
                        "action": decoded_acts[idx].to_dict(),
                        "stage_a": sa.to_dict(),
                        "stage_b": sb_opt.to_dict() if sb_opt is not None else None,
                    }
                )
                rollout_lines.append(json.dumps(rec_payload, separators=(",", ":")))

                if sb_opt is not None:
                    flat_act = decoded_acts[idx].to_flat_dict()
                    stage_b_leaderboard_rows.append(
                        _sanitize_json_tree(
                            {
                                "run_tag": self.config.run_tag,
                                "topology_mode": self.env.config.topology_mode,
                                "generation": gen_idx,
                                "candidate_index": idx,
                                "feasible": sb_opt.feasible,
                                "reward": sb_opt.reward,
                                "board_w_mm": sb_opt.board_w_mm,
                                "board_h_mm": sb_opt.board_h_mm,
                                "board_area_mm2": sb_opt.board_area_mm2,
                                "alpha_outline_area_mm2": sb_opt.alpha_outline_area_mm2,
                                "convex_hull_area_mm2": sb_opt.convex_hull_area_mm2,
                                "aabb_area_mm2": sb_opt.aabb_area_mm2,
                                "placement_density_pct": sb_opt.placement_density_pct,
                                "routed_nets": sb_opt.routed_nets,
                                "total_nets": sb_opt.total_nets,
                                "drc_errors": sb_opt.drc_errors,
                                "drc_unconnected": sb_opt.drc_unconnected,
                                "dual_drc_passed": sb_opt.dual_drc_passed,
                                "sink_paths_connected": sb_opt.sink_paths_connected,
                                "se_within_10pct_pct": sb_opt.se_within_10pct_pct,
                                "diff_within_10pct_pct": sb_opt.diff_within_10pct_pct,
                                "worst_multi_next_pct": sb_opt.worst_multi_next_pct,
                                "em_si_score_100": sb_opt.em_si_score_100,
                                "routing_quality_score_100": sb_opt.routing_quality_score_100,
                                "total_hs_vias": sb_opt.total_hs_vias,
                                "max_byte_lane_vias": sb_opt.max_byte_lane_vias,
                                "max_acc_ck_vias": sb_opt.max_acc_ck_vias,
                                "dram_c2c_mm": flat_act["dram_c2c_mm"],
                                "ctrl_to_dram_dy_mm": flat_act["ctrl_to_dram_dy_mm"],
                                "ctrl_lateral_dx_mm": flat_act["ctrl_lateral_dx_mm"],
                                "dram_stagger_dy_mm": flat_act["dram_stagger_dy_mm"],
                                "edge_clearance_mm": flat_act["edge_clearance_mm"],
                                "softbox_pad_lateral_mm": flat_act["softbox_pad_lateral_mm"],
                                "softbox_pad_far_mm": flat_act["softbox_pad_far_mm"],
                                "fanout_strategy": flat_act["fanout_strategy"],
                                "routing_style": flat_act["routing_style"],
                                "via_cost": flat_act["via_cost_int"],
                                "spread_cost": flat_act["spread_cost_int"],
                            }
                        )
                    )

            rollouts_path.parent.mkdir(parents=True, exist_ok=True)
            with rollouts_path.open("a", encoding="utf-8") as fh:
                fh.write("\n".join(rollout_lines) + "\n")

            # 5b. Persist per-generation progressive PCB snapshot BEFORE deleting gen_dir
            snap_pcb_saved = ""
            snap_meta_saved = ""
            if stage_b_map:
                feas_items = [(i, sb) for i, sb in stage_b_map.items() if sb.feasible]
                if feas_items:
                    snap_cand_idx, snap_sb = min(
                        feas_items,
                        key=lambda pair: (
                            round(pair[1].board_area_mm2, 3),
                            round(pair[1].alpha_outline_area_mm2, 3),
                            -round(pair[1].reward, 4),
                        ),
                    )
                else:
                    snap_cand_idx, snap_sb = max(
                        stage_b_map.items(),
                        key=lambda pair: (
                            bool(pair[1].dual_drc_passed),
                            int(pair[1].routed_nets),
                            round(pair[1].reward, 4),
                        ),
                    )

                snap_dir = self.output_dir / "gen_snapshots"
                snap_dir.mkdir(parents=True, exist_ok=True)
                snap_routed_dst = (
                    snap_dir / f"{self.config.run_tag}_gen{gen_idx:02d}_routed.kicad_pcb"
                )
                snap_meta_dst = (
                    snap_dir / f"{self.config.run_tag}_gen{gen_idx:02d}_meta.json"
                )
                src_routed_p = Path(snap_sb.routed_pcb_path)
                if src_routed_p.is_file():
                    self._copy_pcb_with_pro(src_routed_p, snap_routed_dst)
                    snap_pcb_saved = str(snap_routed_dst)

                snap_meta_payload = _sanitize_json_tree(
                    {
                        "run_tag": self.config.run_tag,
                        "topology_mode": self.env.config.topology_mode,
                        "stackup_preset": self.env.config.stackup_preset,
                        "generation": gen_idx,
                        "candidate_index": snap_cand_idx,
                        "origin": origins[snap_cand_idx],
                        "snapshot_routed_pcb": snap_pcb_saved,
                        "feasible": snap_sb.feasible,
                        "reward": snap_sb.reward,
                        "board_w_mm": snap_sb.board_w_mm,
                        "board_h_mm": snap_sb.board_h_mm,
                        "board_area_mm2": snap_sb.board_area_mm2,
                        "alpha_outline_area_mm2": snap_sb.alpha_outline_area_mm2,
                        "convex_hull_area_mm2": snap_sb.convex_hull_area_mm2,
                        "aabb_area_mm2": snap_sb.aabb_area_mm2,
                        "placement_density_pct": snap_sb.placement_density_pct,
                        "routed_nets": snap_sb.routed_nets,
                        "total_nets": snap_sb.total_nets,
                        "drc_errors": snap_sb.drc_errors,
                        "drc_unconnected": snap_sb.drc_unconnected,
                        "dual_drc_passed": snap_sb.dual_drc_passed,
                        "sink_paths_connected": snap_sb.sink_paths_connected,
                        "sink_paths_expected": snap_sb.sink_paths_expected,
                        "se_within_10pct_pct": snap_sb.se_within_10pct_pct,
                        "diff_within_10pct_pct": snap_sb.diff_within_10pct_pct,
                        "worst_multi_next_pct": snap_sb.worst_multi_next_pct,
                        "em_si_score_100": snap_sb.em_si_score_100,
                        "routing_quality_score_100": snap_sb.routing_quality_score_100,
                        "composite_score_100": snap_sb.composite_score_100,
                        "total_hs_vias": snap_sb.total_hs_vias,
                        "max_byte_lane_vias": snap_sb.max_byte_lane_vias,
                        "max_acc_ck_vias": snap_sb.max_acc_ck_vias,
                        "decoded_action": decoded_acts[snap_cand_idx].to_dict(),
                        "stage_a": stage_a_list[snap_cand_idx].to_dict(),
                        "cumulative_best_winner": (
                            self.best_winner.to_dict()
                            if self.best_winner is not None
                            else None
                        ),
                    }
                )
                snap_meta_dst.write_text(
                    json.dumps(snap_meta_payload, indent=2) + "\n",
                    encoding="utf-8",
                )
                snap_meta_saved = str(snap_meta_dst)
                cleanup_kicad_lock_and_prl_files(snap_dir)

            if not self.config.keep_all_routed_pcbs and gen_dir.is_dir():
                shutil.rmtree(gen_dir, ignore_errors=True)

            # 6. Record generation summary + save live checkpoint & training_history.json
            sb_vals = list(stage_b_map.values())
            sb_feas = [s for s in sb_vals if s.feasible]
            pol_dist = self.policy.policy_distribution_summary(
                state_vec,
                placement_bounds=self.env.config.placement_bounds,
            )
            gen_elapsed = round(time.perf_counter() - t_gen, 3)

            gen_summary = _sanitize_json_tree(
                {
                    "generation": gen_idx,
                    "run_tag": self.config.run_tag,
                    "topology_mode": self.env.config.topology_mode,
                    "stage_a_total": len(stage_a_list),
                    "stage_a_feasible": stage_a_feas_cnt,
                    "stage_b_total": len(sb_vals),
                    "stage_b_feasible": len(sb_feas),
                    "gen_snapshot_pcb": snap_pcb_saved,
                    "gen_snapshot_meta": snap_meta_saved,
                    "mean_stage_a_surrogate_reward": (
                        float(np.mean([s.surrogate_reward for s in stage_a_list])) if stage_a_list else 0.0
                    ),
                    "mean_stage_b_reward": float(np.mean([s.reward for s in sb_vals])) if sb_vals else 0.0,
                    "max_stage_b_reward": float(max((s.reward for s in sb_vals), default=-200.0)),
                    "gen_min_feasible_board_area_mm2": (
                        float(min(s.board_area_mm2 for s in sb_feas)) if sb_feas else None
                    ),
                    "gen_min_feasible_alpha_area_mm2": (
                        float(min(s.alpha_outline_area_mm2 for s in sb_feas)) if sb_feas else None
                    ),
                    "cumulative_best_board_area_mm2": (
                        self.best_winner.board_area_mm2 if self.best_winner is not None else None
                    ),
                    "cumulative_best_board_w_mm": (
                        self.best_winner.stage_b.board_w_mm if self.best_winner is not None else None
                    ),
                    "cumulative_best_board_h_mm": (
                        self.best_winner.stage_b.board_h_mm if self.best_winner is not None else None
                    ),
                    "cumulative_best_alpha_area_mm2": (
                        self.best_winner.alpha_outline_area_mm2 if self.best_winner is not None else None
                    ),
                    "cumulative_best_reward": (
                        self.best_winner.reward if self.best_winner is not None else None
                    ),
                    "cumulative_best_placement": (
                        self.best_winner.decoded_action.placement.to_dict()
                        if self.best_winner is not None
                        else None
                    ),
                    "policy_distribution": pol_dist,
                    "ppo_update": ppo_stats,
                    "elite_count": len(self.elites),
                    "elapsed_s": gen_elapsed,
                }
            )
            self.generation_summaries.append(gen_summary)

            self.policy.save_checkpoint(
                ckpt_npz,
                extra_metadata={
                    "run_tag": self.config.run_tag,
                    "completed_generations": len(self.generation_summaries),
                    "best_board_area_mm2": (
                        self.best_winner.board_area_mm2 if self.best_winner is not None else None
                    ),
                },
            )
            self._write_history_json(
                history_path,
                total_elapsed_s=round(time.perf_counter() - t_train_start, 3),
                extra_metadata=extra_history_metadata,
            )
            if stage_b_leaderboard_rows:
                self._write_leaderboard_csv(leaderboard_path, stage_b_leaderboard_rows)

            best_str = (
                f"{self.best_winner.stage_b.board_w_mm:.1f}x{self.best_winner.stage_b.board_h_mm:.1f}="
                f"{self.best_winner.board_area_mm2:.2f}mm2 (alpha={self.best_winner.alpha_outline_area_mm2:.2f}, "
                f"R={self.best_winner.reward:.2f})"
                if self.best_winner is not None
                else "none_yet"
            )
            print(
                f"[RL-4L {self.config.run_tag} Gen {gen_idx:02d} DONE in {gen_elapsed:.1f}s] "
                f"B_feas={len(sb_feas)}/{len(sb_vals)} | mean_R={gen_summary['mean_stage_b_reward']:.2f} | "
                f"best={best_str}",
                flush=True,
            )

        if not self.config.keep_all_routed_pcbs and work_root.is_dir():
            shutil.rmtree(work_root, ignore_errors=True)
        cleanup_kicad_lock_and_prl_files(self.output_dir)

        return self._build_history_payload(
            total_elapsed_s=round(time.perf_counter() - t_train_start, 3),
            extra_metadata=extra_history_metadata,
        )

    def _build_history_payload(
        self,
        *,
        total_elapsed_s: float,
        extra_metadata: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "schema_version": "rl_4layer_min_area_history_v1",
            "run_tag": self.config.run_tag,
            "profile": self.env.profile,
            "topology_mode": self.env.config.topology_mode,
            "stackup_preset": self.env.config.stackup_preset,
            "ref_board_area_mm2": self.env.config.ref_board_area_mm2,
            "ref_alpha_area_mm2": self.env.config.ref_alpha_area_mm2,
            "baseline_alpha_limit_mm2": self.env.config.baseline_alpha_limit_mm2,
            "n_generations_completed": len(self.generation_summaries),
            "total_stage_a_rollouts": self.rollout_count_stage_a,
            "total_stage_b_rollouts": self.rollout_count_stage_b,
            "total_elapsed_s": total_elapsed_s,
            "trainer_config": self.config.to_dict(),
            "env_config": self.env.config.to_dict(),
            "best_winner": self.best_winner.to_dict() if self.best_winner is not None else None,
            "elites": [e.to_dict() for e in self.elites],
            "generations": list(self.generation_summaries),
        }
        if extra_metadata:
            payload["extra_metadata"] = dict(extra_metadata)
        return _sanitize_json_tree(payload)

    def _write_history_json(
        self,
        history_path: Path,
        *,
        total_elapsed_s: float,
        extra_metadata: Optional[Mapping[str, Any]] = None,
    ) -> None:
        payload = self._build_history_payload(
            total_elapsed_s=total_elapsed_s,
            extra_metadata=extra_metadata,
        )
        history_path.parent.mkdir(parents=True, exist_ok=True)
        history_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    @staticmethod
    def _write_leaderboard_csv(csv_path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
        if not rows:
            return
        sorted_rows = sorted(
            rows,
            key=lambda r: (bool(r["feasible"]), -float(r["board_area_mm2"]), float(r["reward"])),
            reverse=True,
        )
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = list(sorted_rows[0].keys())
        with csv_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(sorted_rows)
