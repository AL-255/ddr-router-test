"""Parallel batch evaluation runner for Task 2 (Kintex-7 7K325T 4x inline DDR3L, 21 boards).

Evaluates all 21 routed Kintex-7 boards discovered via ``ddr_router.eval.catalog.list_boards(task="kintex7")``
using the unified evaluation engine (``ddr_router.eval.evaluator``) with full KiCad 10 DRC
(``--refill-zones`` via read-only ``%TEMP%`` cache) and genuine 2D Laplace PDE EM simulation.

Strictly read-only with respect to ``baseline_codex\\``.

Outputs:
  - C:\\Users\\andy1\\github\\ddr-router-test\\benchmarks\\eval_task2_kintex7.json
  - C:\\Users\\andy1\\github\\ddr-router-test\\benchmarks\\eval_task2_kintex7.csv
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

# Ensure single-threaded BLAS per worker process when parallelizing across cores.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ddr_router.eval.catalog import list_boards
from ddr_router.eval.types import BoardEvaluationResult, BoardSpec

DEFAULT_JSON_OUT = REPO_ROOT / "benchmarks" / "eval_task2_kintex7.json"
DEFAULT_CSV_OUT = REPO_ROOT / "benchmarks" / "eval_task2_kintex7.csv"
READONLY_BOARD_DIRS = (
    REPO_ROOT / "baseline_codex" / "kintex7" / "results",
    REPO_ROOT / "baseline_codex" / "kintex7" / "compact" / "results",
)


def snapshot_dirs(directories: Sequence[Path]) -> Tuple[int, int, float]:
    """Return ``(file_count, total_bytes, max_mtime)`` across read-only input dirs."""
    total_files = 0
    total_bytes = 0
    max_mtime = 0.0
    for directory in directories:
        if not directory.exists():
            continue
        for p in directory.rglob("*"):
            if not p.is_file():
                continue
            st = p.stat()
            total_files += 1
            total_bytes += st.st_size
            if st.st_mtime > max_mtime:
                max_mtime = st.st_mtime
    return (total_files, total_bytes, max_mtime)


def _check_finite(obj: object, path: str, issues: List[str]) -> None:
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            issues.append(f"non-finite float at {path}: {obj}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _check_finite(v, f"{path}.{k}", issues)
    elif isinstance(obj, list):
        for idx, v in enumerate(obj):
            _check_finite(v, f"{path}[{idx}]", issues)


def validate_results(results: Sequence[BoardEvaluationResult]) -> List[str]:
    """Run Task 2 sanity and physical-invariant checks on the evaluated dataset."""
    issues: List[str] = []
    if len(results) != 21:
        issues.append(f"Expected 21 Kintex-7 boards, got {len(results)}")

    by_id: Dict[str, BoardEvaluationResult] = {}
    for r in results:
        by_id[r.spec.board_id] = r
        if r.errors:
            issues.append(f"{r.spec.board_id}: errors={list(r.errors)}")
        _check_finite(r.to_dict(include_rings=False), r.spec.board_id, issues)
        if not r.routing_density.alpha_outline.rings:
            issues.append(f"{r.spec.board_id}: missing alpha_outline polygon rings")
        if not r.routing_density.hull_outline.rings:
            issues.append(f"{r.spec.board_id}: missing hull_outline polygon rings")
        if not r.routing_density.aabb_outline.rings:
            issues.append(f"{r.spec.board_id}: missing aabb_outline polygon rings")
        if r.em_crosstalk_impedance.se_mean_z0_ohm <= 0.0:
            issues.append(f"{r.spec.board_id}: invalid se_mean_z0_ohm={r.em_crosstalk_impedance.se_mean_z0_ohm}")
        if r.em_crosstalk_impedance.diff_mean_zdiff_ohm <= 0.0:
            issues.append(f"{r.spec.board_id}: invalid diff_mean_zdiff_ohm={r.em_crosstalk_impedance.diff_mean_zdiff_ohm}")
        if r.routing_quality.via_controlled_length_assumed is not False:
            issues.append(f"{r.spec.board_id}: via_controlled_length_assumed must be False (uncontrolled via length)")
        if r.routing_quality.paths_found != r.routing_quality.paths_expected:
            issues.append(
                f"{r.spec.board_id}: incomplete paths {r.routing_quality.paths_found}/{r.routing_quality.paths_expected}"
            )

    # Monotonicity check: placement density 58x55 > 72x64 > 80x68 > 108x80
    mono_ids = [
        "kintex7_compact_58x55_routed",
        "kintex7_compact_72x64_routed",
        "kintex7_compact_80x68_routed",
        "kintex7_xp_flyby",
    ]
    if all(bid in by_id for bid in mono_ids):
        vals = [by_id[bid].placement_density.board_placement_density_pct for bid in mono_ids]
        if not (vals[0] > vals[1] > vals[2] > vals[3]):
            issues.append(f"board_placement_density_pct monotonicity failed: {dict(zip(mono_ids, vals))}")
        scores = [by_id[bid].placement_density_score_100 for bid in mono_ids]
        if not (scores[0] > scores[1] > scores[2] > scores[3]):
            issues.append(f"placement_density_score_100 monotonicity failed: {dict(zip(mono_ids, scores))}")
    else:
        missing = [bid for bid in mono_ids if bid not in by_id]
        issues.append(f"Missing boards for monotonicity check: {missing}")

    return issues


def print_summary_table(results: Sequence[BoardEvaluationResult]) -> None:
    hdr = (
        f"{'board_id':36s} | {'dim':7s} | {'PD%':5s} | {'PD':4s} | {'RD':4s} | "
        f"{'RQ':4s} | {'EM':4s} | {'TOT':4s} | {'DRC':5s} | {'vias':4s} | "
        f"{'SK1 mm/Δv':10s} | {'SK2 mm/Δv':10s} | {'ACC mm/Δv':10s} | "
        f"{'NEXT%':5s} | {'Z0':4s} | {'Zd':5s} | {'Spec':5s} | {'P':1s}"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in results:
        pd = r.placement_density
        rq = r.routing_quality
        em = r.em_crosstalk_impedance
        dim = f"{pd.board_width_mm:.0f}x{pd.board_height_mm:.0f}"
        drc = f"{rq.drc_errors}/{rq.drc_unconnected}" if rq.drc_ran else "skip"
        sk1 = f"{rq.sk1_worst_diff_pair_mm:5.2f}/{rq.sk1_worst_via_diff}"
        sk2 = f"{rq.sk2_worst_byte_dq_dqs_mm:5.2f}/{rq.sk2_worst_via_diff}"
        acc = f"{rq.acc_ck_worst_mm:5.2f}/{rq.acc_ck_worst_via_diff}"
        spec = "ST" if rq.meets_ug933_ug586_strict_spec else ("JD" if rq.meets_jedec_ddr3l_1066_window else "FAIL")
        pflag = "*" if r.pareto_optimal else ""
        print(
            f"{r.spec.board_id:36s} | {dim:7s} | "
            f"{pd.board_placement_density_pct:5.1f} | "
            f"{r.placement_density_score_100:4.1f} | "
            f"{r.routing_density_score_100:4.1f} | "
            f"{r.routing_quality_score_100:4.1f} | "
            f"{r.em_si_score_100:4.1f} | "
            f"{r.composite_score_100:4.1f} | "
            f"{drc:5s} | {rq.total_hs_vias:4d} | "
            f"{sk1:10s} | {sk2:10s} | {acc:10s} | "
            f"{em.worst_victim_multi_next_pct:5.2f} | "
            f"{em.se_mean_z0_ohm:4.1f} | "
            f"{em.diff_mean_zdiff_ohm:5.1f} | {spec:5s} | {pflag:1s}"
        )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    default_workers = max(2, min(8, (os.cpu_count() or 4) // 2))
    parser = argparse.ArgumentParser(description="Run Task 2 (Kintex-7, 21 boards) evaluation.")
    parser.add_argument("--workers", type=int, default=default_workers, help=f"Parallel worker count (default: {default_workers})")
    parser.add_argument("--no-drc", action="store_true", help="Skip KiCad 10 DRC (fast dry-run only)")
    parser.add_argument("--json-out", type=Path, default=DEFAULT_JSON_OUT, help="Output JSON path")
    parser.add_argument("--csv-out", type=Path, default=DEFAULT_CSV_OUT, help="Output CSV path")
    parser.add_argument("--list-only", action="store_true", help="List the 21 cataloged boards and exit")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    specs: List[BoardSpec] = list_boards(task="kintex7")
    if args.list_only:
        print(f"Task 2 (kintex7) boards: {len(specs)}")
        for i, s in enumerate(specs, 1):
            print(f"{i:2d}. {s.board_id:40s} | tier={s.tier:28s} | ro={s.readonly} | {s.pcb_path}")
        return 0

    if len(specs) != 21:
        print(f"ERROR: expected 21 kintex7 specs from catalog, got {len(specs)}", file=sys.stderr)
        return 2

    from ddr_router.eval.evaluator import evaluate_boards, write_evaluation_csv, write_evaluation_json

    bc_before = snapshot_dirs(READONLY_BOARD_DIRS)
    print(f"Evaluating {len(specs)} Task 2 (kintex7) boards with workers={args.workers}, run_drc={not args.no_drc}...")
    print(f"baseline_codex kintex7 results snapshot BEFORE: files={bc_before[0]}, bytes={bc_before[1]}, max_mtime={bc_before[2]:.3f}")

    t0 = time.perf_counter()
    results = evaluate_boards(specs, workers=args.workers, run_drc=not args.no_drc, rank_pareto_by_task=True)
    elapsed = time.perf_counter() - t0

    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.csv_out.parent.mkdir(parents=True, exist_ok=True)
    write_evaluation_json(results, args.json_out)
    write_evaluation_csv(results, args.csv_out)

    bc_after = snapshot_dirs(READONLY_BOARD_DIRS)
    print(f"\nCompleted {len(results)} boards in {elapsed:.1f}s")
    print(f"baseline_codex kintex7 results snapshot AFTER:  files={bc_after[0]}, bytes={bc_after[1]}, max_mtime={bc_after[2]:.3f}")
    if bc_after != bc_before:
        print("CRITICAL ERROR: baseline_codex kintex7 results changed during evaluation!", file=sys.stderr)
        return 3
    print("OK: baseline_codex kintex7 results directories are completely untouched.")

    print(f"\nJSON: {args.json_out} ({args.json_out.stat().st_size:,} bytes)")
    print(f"CSV:  {args.csv_out} ({args.csv_out.stat().st_size:,} bytes)\n")
    print_summary_table(results)

    issues = validate_results(results)
    if issues:
        print("\nVALIDATION ISSUES:")
        for msg in issues:
            print(f"  - {msg}")
        return 1

    pareto_ids = [r.spec.board_id for r in results if r.pareto_optimal]
    print(f"\nValidation PASSED (0 issues). Pareto-optimal ({len(pareto_ids)}): {pareto_ids}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
