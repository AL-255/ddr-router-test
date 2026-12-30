"""End-to-end Pass-1 (baseline), Per-Regime Fine-Tuning, and Pass-2 (fine-tuned) RL sweep runner.

Executes across all 26 testcases in ``benchmarks/rl_testcase_db/manifest.json``:
  1. **Pass 1 (`pass1_baseline`)**: Uniform untuned baseline ``RLActionParams`` ->
     ``routed_pass1/*.kicad_pcb``, ``pass1_results.json``, ``pass1_results.csv``.
  2. **Per-Regime Fine-Tuning**: Parallel exploration trials across all 7 structural regimes ->
     ``fine_tuned_policy.json``.
  3. **Pass 2 (`pass2_finetuned`)**: Fine-tuned feed-forward pass ->
     ``routed_pass2/*.kicad_pcb``, ``pass2_results.json``, ``pass2_results.csv``.
  4. **RL Dataset Export**: Writes all Pass-1 + fine-tuning + Pass-2 trajectories with
     ``counterfactual_advantage_vs_pass1 = R_trial - R_pass1`` to ``rl_routing_dataset.jsonl``,
     verifies zero NaN/Inf values and strict read-only safety on ``baseline_codex/`` and
     ``unrouted/``, and purges any ``.kicad_prl`` or ``.lck`` files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from ddr_router.rl_dataset.feedforward_runner import (
    REGIME_ORDER,
    build_pass1_baseline_action,
    classify_testcase_regime,
    default_rl_workers,
    extract_all_states,
    is_bus2l_testcase,
    run_feedforward_pass,
    save_pass_results_json_and_csv,
    summarize_records,
)
from ddr_router.rl_dataset.fine_tuner import (
    fine_tune_per_regime_policy,
    load_finetuned_actions_for_manifest,
)
from ddr_router.rl_dataset.generator import cleanup_kicad_lock_and_prl_files
from ddr_router.rl_dataset.schema import (
    RLTestcaseManifest,
    RLTrajectoryRecord,
    load_trajectories_jsonl,
    save_trajectories_jsonl,
)

DEFAULT_DB_DIR = REPO_ROOT / "benchmarks" / "rl_testcase_db"
BASELINE_CODEX_DIR = REPO_ROOT / "baseline_codex" / "results"
EXPECTED_CASE_COUNT = 26


def _snapshot_dir(directory: Path) -> Dict[str, str]:
    """Capture SHA-256 hashes of all files in ``directory`` for read-only verification."""
    snap: Dict[str, str] = {}
    if not directory.exists():
        return snap
    for p in sorted(directory.iterdir()):
        if p.is_file():
            snap[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
    return snap


def _verify_snapshot_unchanged(
    before: Mapping[str, str],
    after: Mapping[str, str],
    label: str,
) -> None:
    if dict(before) != dict(after):
        added = sorted(set(after) - set(before))
        removed = sorted(set(before) - set(after))
        changed = sorted(k for k in set(before) & set(after) if before[k] != after[k])
        raise RuntimeError(
            f"READ-ONLY VIOLATION in {label}: added={added}, removed={removed}, changed={changed}"
        )


def _find_non_finite(obj: Any, path: str = "") -> List[str]:
    bad: List[str] = []
    if isinstance(obj, float):
        if not math.isfinite(obj):
            bad.append(f"{path}={obj}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            bad.extend(_find_non_finite(v, f"{path}.{k}" if path else str(k)))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            bad.extend(_find_non_finite(v, f"{path}[{i}]"))
    return bad


def _print_comparison_table(
    manifest: RLTestcaseManifest,
    pass1_records: Sequence[RLTrajectoryRecord],
    pass2_records: Sequence[RLTrajectoryRecord],
    total_trajectories: int,
) -> None:
    specs_by_id = manifest.by_id()
    s1 = summarize_records(pass1_records, specs_by_id)
    s2 = summarize_records(pass2_records, specs_by_id)

    print("\n" + "=" * 116)
    print(
        "PASS 1 (UNIFORM BASELINE) vs PASS 2 (PER-REGIME FINE-TUNED) SUMMARY ACROSS 7 REGIMES"
    )
    print("=" * 116)
    hdr = (
        f"{'Regime':20s} {'N':>2s} | {'P1 DRC':>6s} {'P2 DRC':>6s} | "
        f"{'P1 Vias':>7s} {'P2 Vias':>7s} | {'P1 SL%':>6s} {'P2 SL%':>6s} | "
        f"{'P1 Cmp':>6s} {'P2 Cmp':>6s} | {'P1 Rew':>7s} {'P2 Rew':>7s} {'dRew':>7s}"
    )
    print(hdr)
    print("-" * len(hdr))
    for reg in REGIME_ORDER:
        r1 = s1["by_regime"][reg]
        r2 = s2["by_regime"][reg]
        n = int(r1["case_count"])
        d_rew = float(r2["mean_rl_reward"]) - float(r1["mean_rl_reward"])
        print(
            f"{reg:20s} {n:2d} | "
            f"{r1['drc_clean_count']:2d}/{n:<3d} {r2['drc_clean_count']:2d}/{n:<3d} | "
            f"{r1['mean_total_hs_vias']:7.2f} {r2['mean_total_hs_vias']:7.2f} | "
            f"{r1['mean_inner_stripline_share_pct']:6.1f} {r2['mean_inner_stripline_share_pct']:6.1f} | "
            f"{r1['mean_composite_score_100']:6.2f} {r2['mean_composite_score_100']:6.2f} | "
            f"{r1['mean_rl_reward']:7.2f} {r2['mean_rl_reward']:7.2f} {d_rew:+7.2f}"
        )
    print("-" * len(hdr))
    a1 = s1["aggregate"]
    a2 = s2["aggregate"]
    n_all = int(a1["case_count"])
    d_all = float(a2["mean_rl_reward"]) - float(a1["mean_rl_reward"])
    print(
        f"{'ALL 26 TESTCASES':20s} {n_all:2d} | "
        f"{a1['drc_clean_count']:2d}/{n_all:<3d} {a2['drc_clean_count']:2d}/{n_all:<3d} | "
        f"{a1['mean_total_hs_vias']:7.2f} {a2['mean_total_hs_vias']:7.2f} | "
        f"{a1['mean_inner_stripline_share_6l_8l_pct']:6.1f} {a2['mean_inner_stripline_share_6l_8l_pct']:6.1f} | "
        f"{a1['mean_composite_score_100']:6.2f} {a2['mean_composite_score_100']:6.2f} | "
        f"{a1['mean_rl_reward']:7.2f} {a2['mean_rl_reward']:7.2f} {d_all:+7.2f}"
    )
    print(
        f"  (Note: ALL row SL% shows mean inner-stripline wirelength share across the 7 6L/8L condensed boards; "
        f"total JSONL trajectories = {total_trajectories})"
    )
    print("=" * 116 + "\n")


def _validate_all_outputs(
    manifest: RLTestcaseManifest,
    db_dir: Path,
    pass1_json: Path,
    pass2_json: Path,
    policy_json: Path,
    dataset_jsonl: Path,
) -> List[str]:
    """Run strict integrity assertions across Pass 1, Policy, Pass 2, and JSONL outputs."""
    issues: List[str] = []

    for jp in (pass1_json, pass2_json, policy_json):
        if not jp.is_file():
            issues.append(f"Missing output file: {jp}")
            continue
        payload = json.loads(jp.read_text(encoding="utf-8"))
        bad = _find_non_finite(payload)
        if bad:
            issues.append(f"Non-finite floats in {jp.name}: {bad[:10]}")

    p1_payload = json.loads(pass1_json.read_text(encoding="utf-8"))
    p2_payload = json.loads(pass2_json.read_text(encoding="utf-8"))
    p1_items = p1_payload.get("results", [])
    p2_items = p2_payload.get("results", [])

    if len(p1_items) != EXPECTED_CASE_COUNT:
        issues.append(f"Pass 1 count {len(p1_items)} != {EXPECTED_CASE_COUNT}")
    if len(p2_items) != EXPECTED_CASE_COUNT:
        issues.append(f"Pass 2 count {len(p2_items)} != {EXPECTED_CASE_COUNT}")

    mean_r1 = float(p1_payload["aggregate"]["mean_rl_reward"])
    mean_r2 = float(p2_payload["aggregate"]["mean_rl_reward"])
    if not (mean_r2 > mean_r1):
        issues.append(
            f"Expected mean(rl_reward_pass2) > mean(rl_reward_pass1), got {mean_r2:.4f} <= {mean_r1:.4f}"
        )

    specs_by_id = manifest.by_id()
    for item in p2_items:
        cid = str(item["case_id"])
        spec = specs_by_id[cid]
        pcb_p2 = db_dir / "routed_pass2" / f"{cid}.kicad_pcb"
        pcb_p1 = db_dir / "routed_pass1" / f"{cid}.kicad_pcb"
        if not pcb_p1.is_file():
            issues.append(f"Missing Pass 1 routed PCB: {pcb_p1}")
        if not pcb_p2.is_file():
            issues.append(f"Missing Pass 2 routed PCB: {pcb_p2}")
        if is_bus2l_testcase(spec) and item.get("enable_pin_swap") is not False:
            issues.append(f"{cid}: enable_pin_swap must be False on bus2l")
        if int(spec.num_copper_layers) in (6, 8):
            sl_pct = float(item["outcome"]["inner_stripline_share_pct"])
            if sl_pct <= 0.0:
                issues.append(
                    f"{cid} ({spec.stackup_preset}): Pass-2 inner_stripline_share_pct={sl_pct:.4f}% <= 0%"
                )

    traj_records = load_trajectories_jsonl(dataset_jsonl)
    if len(traj_records) < 2 * EXPECTED_CASE_COUNT:
        issues.append(
            f"Expected >= {2 * EXPECTED_CASE_COUNT} trajectories in JSONL, got {len(traj_records)}"
        )
    for idx, tr in enumerate(traj_records):
        bad_tr = _find_non_finite(tr.to_dict())
        if bad_tr:
            issues.append(f"Trajectory line {idx + 1} ({tr.case_id}) has non-finite values: {bad_tr[:5]}")
            break

    # Verify zero leftover .kicad_prl / .lck files
    stray = [
        p
        for pat in ("*.kicad_prl", "*.lck", "~*.lck")
        for p in db_dir.rglob(pat)
        if p.is_file()
    ]
    if stray:
        issues.append(f"Stray lock/.kicad_prl files remaining: {[str(p) for p in stray]}")

    return issues


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run Pass 1 (baseline), Per-Regime Fine-Tuning, and Pass 2 (fine-tuned) across the 26 RL testcases."
    )
    parser.add_argument(
        "--db-dir",
        type=Path,
        default=DEFAULT_DB_DIR,
        help="RL testcase database directory containing manifest.json.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=default_rl_workers(),
        help="Parallel worker processes (default: 6-8).",
    )
    parser.add_argument(
        "--skip-finetune",
        action="store_true",
        help="Reuse existing fine_tuned_policy.json instead of running tuning trials.",
    )
    parser.add_argument(
        "--reuse-pass1",
        action="store_true",
        help="Reuse existing pass1_results.json instead of re-running Pass 1.",
    )
    parser.add_argument(
        "--no-drc",
        action="store_true",
        help="Skip KiCad 10 DRC (for dry-run smoke checks only).",
    )
    parser.add_argument(
        "--timeout-sec",
        type=float,
        default=360.0,
        help="Per-board native octilinear timeout in seconds (must differ from 160.0).",
    )
    args = parser.parse_args()

    db_dir = args.db_dir.resolve()
    manifest_path = db_dir / "manifest.json"
    manifest = RLTestcaseManifest.load_json(manifest_path)
    if manifest.total_cases != EXPECTED_CASE_COUNT:
        raise RuntimeError(
            f"Expected {EXPECTED_CASE_COUNT} cases in {manifest_path}, got {manifest.total_cases}"
        )

    unrouted_dir = db_dir / "unrouted"
    cleanup_kicad_lock_and_prl_files(db_dir)
    before_codex = _snapshot_dir(BASELINE_CODEX_DIR)
    before_unrouted = _snapshot_dir(unrouted_dir)

    pass1_dir = db_dir / "routed_pass1"
    pass2_dir = db_dir / "routed_pass2"
    pass1_json = db_dir / "pass1_results.json"
    pass1_csv = db_dir / "pass1_results.csv"
    pass2_json = db_dir / "pass2_results.json"
    pass2_csv = db_dir / "pass2_results.csv"
    policy_json = db_dir / "fine_tuned_policy.json"
    dataset_jsonl = db_dir / "rl_routing_dataset.jsonl"

    t_global = time.perf_counter()
    print(f"Extracting 22-D pre-routing RLStateFeatures across {manifest.total_cases} testcases...")
    states_by_case = extract_all_states(manifest, repo_root=REPO_ROOT)

    # ------------------------------------------------------------------
    # Step 1: Pass 1 — Uniform Baseline Parameters
    # ------------------------------------------------------------------
    if args.reuse_pass1 and pass1_json.is_file():
        print(f"Reusing existing Pass 1 results from {pass1_json}...")
        raw_p1 = json.loads(pass1_json.read_text(encoding="utf-8"))
        pass1_records = [
            RLTrajectoryRecord.from_dict(item) for item in raw_p1["results"]
        ]
    else:
        print(
            f"\n=== Running Pass 1 (`pass1_baseline`) across {manifest.total_cases} cases "
            f"(workers={args.workers}, enable_pin_swap=False on all 16 bus2l_*) ==="
        )
        t_p1 = time.perf_counter()
        pass1_actions = {
            spec.case_id: build_pass1_baseline_action(spec, pass_name="pass1_baseline")
            for spec in manifest.cases
        }
        pass1_records = run_feedforward_pass(
            manifest,
            pass1_actions,
            pass1_dir,
            pass_id="pass1_baseline",
            repo_root=REPO_ROOT,
            precomputed_states=states_by_case,
            pass1_rewards_by_case=None,
            workers=args.workers,
            run_drc=not args.no_drc,
            native_timeout_sec=args.timeout_sec,
            record_routed_path=True,
            progress_prefix="PASS-1",
        )
        p1_wall_s = time.perf_counter() - t_p1
        save_pass_results_json_and_csv(
            pass1_records,
            manifest,
            pass1_json,
            pass1_csv,
            pass_id="pass1_baseline",
            wall_time_s=p1_wall_s,
            workers=args.workers,
            extra_metadata={"bus2l_enable_pin_swap": False},
        )
        print(f"Saved Pass 1 results -> {pass1_json} & {pass1_csv} ({p1_wall_s:.2f}s wall)")

    pass1_rewards = {
        rec.case_id: float(rec.outcome.rl_reward) for rec in pass1_records
    }

    # ------------------------------------------------------------------
    # Step 2: Per-Regime Parameter Fine-Tuning
    # ------------------------------------------------------------------
    tuning_trajectories: List[RLTrajectoryRecord] = []
    if args.skip_finetune and policy_json.is_file():
        print(f"\nReusing existing fine-tuned policy from {policy_json}...")
        _policies_by_reg, pass2_actions = load_finetuned_actions_for_manifest(
            manifest,
            policy_json,
        )
    else:
        print(
            f"\n=== Running Per-Regime Fine-Tuning across 7 structural regimes "
            f"(workers={args.workers}) ==="
        )
        ft_res = fine_tune_per_regime_policy(
            manifest,
            pass1_records,
            policy_output_path=policy_json,
            repo_root=REPO_ROOT,
            precomputed_states=states_by_case,
            workers=args.workers,
            run_drc=not args.no_drc,
            native_timeout_sec=args.timeout_sec,
            promote_top_k=2,
        )
        pass2_actions = ft_res.actions_by_case
        tuning_trajectories = ft_res.tuning_trajectories
        print(
            f"Saved fine-tuned policy -> {policy_json} "
            f"({len(tuning_trajectories)} exploration trajectories in {ft_res.wall_time_s:.2f}s wall)"
        )

    # ------------------------------------------------------------------
    # Step 3: Pass 2 — Fine-Tuned Feed-Forward Pass
    # ------------------------------------------------------------------
    print(
        f"\n=== Running Pass 2 (`pass2_finetuned`) across {manifest.total_cases} cases "
        f"(workers={args.workers}, enable_pin_swap=False on all 16 bus2l_*) ==="
    )
    t_p2 = time.perf_counter()
    pass2_records = run_feedforward_pass(
        manifest,
        pass2_actions,
        pass2_dir,
        pass_id="pass2_finetuned",
        repo_root=REPO_ROOT,
        precomputed_states=states_by_case,
        pass1_rewards_by_case=pass1_rewards,
        workers=args.workers,
        run_drc=not args.no_drc,
        native_timeout_sec=args.timeout_sec,
        record_routed_path=True,
        progress_prefix="PASS-2",
    )
    p2_wall_s = time.perf_counter() - t_p2
    save_pass_results_json_and_csv(
        pass2_records,
        manifest,
        pass2_json,
        pass2_csv,
        pass_id="pass2_finetuned",
        wall_time_s=p2_wall_s,
        workers=args.workers,
        extra_metadata={
            "bus2l_enable_pin_swap": False,
            "policy_file": str(policy_json),
        },
    )
    print(f"Saved Pass 2 results -> {pass2_json} & {pass2_csv} ({p2_wall_s:.2f}s wall)")

    # ------------------------------------------------------------------
    # Step 4: Write Complete RL Trajectory Dataset JSONL & Cleanup Locks
    # ------------------------------------------------------------------
    all_trajectories: List[RLTrajectoryRecord] = (
        list(pass1_records) + list(tuning_trajectories) + list(pass2_records)
    )
    save_trajectories_jsonl(all_trajectories, dataset_jsonl)
    removed_locks = cleanup_kicad_lock_and_prl_files(db_dir)

    _verify_snapshot_unchanged(before_codex, _snapshot_dir(BASELINE_CODEX_DIR), "baseline_codex/results")
    _verify_snapshot_unchanged(before_unrouted, _snapshot_dir(unrouted_dir), "rl_testcase_db/unrouted")

    total_wall_s = time.perf_counter() - t_global
    print(
        f"\nWrote {len(all_trajectories)} total RL trajectories -> {dataset_jsonl} "
        f"(cleaned {len(removed_locks)} stray lock/.prl files; total wall time {total_wall_s:.2f}s)"
    )
    _print_comparison_table(
        manifest,
        pass1_records,
        pass2_records,
        len(all_trajectories),
    )

    issues = _validate_all_outputs(
        manifest,
        db_dir,
        pass1_json,
        pass2_json,
        policy_json,
        dataset_jsonl,
    )
    if issues:
        print("VALIDATION ISSUES DETECTED:")
        for msg in issues:
            print(f"  - {msg}")
        return 1

    print("ALL RL DATABASE PASSES & INTEGRITY CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
