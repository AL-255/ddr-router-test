"""Parallel batch evaluation runner for Task 1 (Zynq-7020 2x DDR3L, 25 routed boards).

Uses ``ddr_router.eval.catalog.list_boards(task="zynq7020")`` and
``ddr_router.eval.evaluator.evaluate_boards(...)`` to evaluate all 25 Task 1
boards in parallel with full KiCad 10 DRC (via read-only ``%TEMP%`` SHA-256
cache) and full 2D inhomogeneous Laplace EM + MTL modal crosstalk simulation.

Outputs:
  - ``benchmarks/eval_task1_zynq7020.json``
  - ``benchmarks/eval_task1_zynq7020.csv``

Strictly read-only with respect to ``baseline_codex/`` and all input boards.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from ddr_router.eval.catalog import list_boards
from ddr_router.eval.evaluator import (
    evaluate_boards,
    write_evaluation_csv,
    write_evaluation_json,
)
from ddr_router.eval.types import BoardEvaluationResult

DEFAULT_OUT_JSON = REPO_ROOT / "benchmarks" / "eval_task1_zynq7020.json"
DEFAULT_OUT_CSV = REPO_ROOT / "benchmarks" / "eval_task1_zynq7020.csv"
BASELINE_CODEX_DIR = REPO_ROOT / "baseline_codex" / "results"
EXPECTED_BOARD_COUNT = 25


def _snapshot_dir(directory: Path) -> Dict[str, Dict[str, Any]]:
    """Capture SHA-256, size, and mtime for every file in ``directory``."""
    snap: Dict[str, Dict[str, Any]] = {}
    if not directory.exists():
        return snap
    for p in sorted(directory.iterdir()):
        if p.is_file():
            st = p.stat()
            snap[p.name] = {
                "size": st.st_size,
                "mtime": round(st.st_mtime, 6),
                "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            }
    return snap


def _verify_snapshot_unchanged(
    before: Dict[str, Dict[str, Any]],
    after: Dict[str, Dict[str, Any]],
    label: str,
) -> None:
    """Abort loudly if any file in a read-only directory changed."""
    if before != after:
        added = sorted(set(after) - set(before))
        removed = sorted(set(before) - set(after))
        changed = sorted(
            k for k in set(before) & set(after) if before[k] != after[k]
        )
        raise RuntimeError(
            f"READ-ONLY VIOLATION in {label}: "
            f"added={added}, removed={removed}, changed={changed}"
        )


def _find_non_finite(obj: Any, path: str = "") -> List[str]:
    """Recursively locate any NaN or Inf float values in serialized JSON data."""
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


def _validate_outputs(
    results: Sequence[BoardEvaluationResult],
    out_json: Path,
    out_csv: Path,
    *,
    expect_drc: bool,
) -> List[str]:
    """Validate serialized JSON/CSV outputs against all Task 1 integrity checks."""
    issues: List[str] = []

    if len(results) != EXPECTED_BOARD_COUNT:
        issues.append(f"Expected {EXPECTED_BOARD_COUNT} results, got {len(results)}")

    raw_text = out_json.read_text(encoding="utf-8")
    payload = json.loads(raw_text)
    if payload.get("board_count") != EXPECTED_BOARD_COUNT:
        issues.append(f"JSON board_count={payload.get('board_count')} != {EXPECTED_BOARD_COUNT}")
    records = payload.get("results", [])
    if len(records) != EXPECTED_BOARD_COUNT:
        issues.append(f"JSON results length={len(records)} != {EXPECTED_BOARD_COUNT}")

    non_finite = _find_non_finite(payload)
    if non_finite:
        issues.append(f"Non-finite values in JSON: {non_finite[:10]}")

    with out_csv.open("r", encoding="utf-8", newline="") as fh:
        csv_rows = list(csv.DictReader(fh))
    if len(csv_rows) != EXPECTED_BOARD_COUNT:
        issues.append(f"CSV row count={len(csv_rows)} != {EXPECTED_BOARD_COUNT}")

    seen_ids: set[str] = set()
    for r in results:
        bid = r.spec.board_id
        if bid in seen_ids:
            issues.append(f"Duplicate board_id: {bid}")
        seen_ids.add(bid)

        if r.errors:
            issues.append(f"{bid}: unexpected errors={r.errors}")

        pd = r.placement_density
        rd = r.routing_density
        em = r.em_crosstalk_impedance
        rq = r.routing_quality

        if pd.board_area_mm2 <= 0 or pd.board_placement_density_pct <= 0:
            issues.append(f"{bid}: invalid placement density ({pd.board_area_mm2}, {pd.board_placement_density_pct})")
        if rd.hs_net_count != 71:
            issues.append(f"{bid}: hs_net_count={rd.hs_net_count} != 71")
        if not rd.aabb_outline.rings or not rd.hull_outline.rings or not rd.alpha_outline.rings:
            issues.append(f"{bid}: missing outline polygon rings")
        if rd.routing_alpha_area_mm2 <= 0 or rd.total_hs_wirelength_mm <= 0:
            issues.append(f"{bid}: invalid routing density area/length")
        if em.se_mean_z0_ohm <= 0 or em.diff_mean_zdiff_ohm <= 0:
            issues.append(f"{bid}: invalid EM Z0/Zdiff ({em.se_mean_z0_ohm}, {em.diff_mean_zdiff_ohm})")
        if em.worst_pair_next_mv <= 0 or em.worst_pair_fext_mv < 0:
            issues.append(f"{bid}: invalid EM NEXT/FEXT ({em.worst_pair_next_mv}, {em.worst_pair_fext_mv})")
        if em.nominal_se_delay_ps_per_mm <= 0 or em.nominal_diff_odd_delay_ps_per_mm <= 0:
            issues.append(f"{bid}: invalid EM delay ps/mm")
        if expect_drc and not rq.drc_ran:
            issues.append(f"{bid}: DRC did not run (drc_ran=False)")
        if rq.total_hs_vias <= 0:
            issues.append(f"{bid}: total_hs_vias={rq.total_hs_vias}")
        if rq.paths_expected != 125:
            issues.append(f"{bid}: paths_expected={rq.paths_expected} != 125")
        if rq.via_controlled_length_assumed is not False:
            issues.append(f"{bid}: via_controlled_length_assumed={rq.via_controlled_length_assumed} != False")
        if not rq.memory_spec_summary:
            issues.append(f"{bid}: empty memory_spec_summary")

    return issues


def _print_summary_table(results: Sequence[BoardEvaluationResult]) -> None:
    """Print crisp summary table across all evaluated Task 1 boards (incl. #326 trace+via specs)."""
    header = (
        f"{'Board ID':34s} {'Tier':18s} {'Stk':4s} {'PD%':>5s} {'RD_A':>6s} {'RD':>5s} "
        f"{'Vias':>4s} {'DRC':>9s} {'S1mm/dV':>9s} {'S2mm/dV':>9s} {'S3mm/dV':>10s} "
        f"{'WL(mm)':>12s} {'UG':>2s} {'JD':>2s} {'NEXT%':>6s} {'Z0%':>5s} {'EM':>5s} {'RQ':>5s} {'Cmp':>5s} {'P'}"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        stk = "7628" if "7628" in r.spec.stackup else "3313"
        pd = r.placement_density
        rd = r.routing_density
        rq = r.routing_quality
        em = r.em_crosstalk_impedance
        drc_s = f"{rq.drc_errors}/{rq.drc_unconnected}" if rq.drc_ran else "skip"
        s1_s = f"{rq.sk1_worst_diff_pair_mm:4.2f}/{rq.sk1_worst_via_diff}"
        s2_s = f"{rq.sk2_worst_byte_dq_dqs_mm:5.2f}/{rq.sk2_worst_via_diff}"
        s3_s = f"{rq.acc_ck_worst_mm:5.2f}/{rq.acc_ck_worst_via_diff}"
        wl_s = f"{rq.wl_min_ck_minus_dqs_mm:5.1f}..{rq.wl_max_ck_minus_dqs_mm:4.1f}"
        ug_s = "Y" if rq.meets_ug933_ug586_strict_spec else "N"
        jd_s = "Y" if rq.meets_jedec_ddr3l_1066_window else "N"
        p_flag = "*" if r.pareto_optimal else f"{r.pareto_rank}"
        print(
            f"{r.spec.board_id:34s} {r.spec.tier:18s} {stk:4s} "
            f"{pd.board_placement_density_pct:5.1f} {rd.routing_alpha_area_mm2:6.0f} "
            f"{rd.routing_density_score_100:5.1f} {rq.total_hs_vias:4d} {drc_s:>9s} "
            f"{s1_s:>9s} {s2_s:>9s} {s3_s:>10s} {wl_s:>12s} {ug_s:>2s} {jd_s:>2s} "
            f"{em.worst_victim_multi_next_pct:6.2f} {em.se_within_10pct_length_pct:5.1f} "
            f"{em.em_si_score_100:5.1f} {rq.routing_quality_score_100:5.1f} "
            f"{r.composite_score_100:5.1f} {p_flag}"
        )


def _default_workers() -> int:
    """Balanced worker count on 20-core ARM64 without thrashing KiCad DRC."""
    cpus = os.cpu_count() or 4
    return max(2, min(8, cpus // 2))


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run comprehensive DDR evaluation across all 25 Task 1 (Zynq-7020) boards."
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=_default_workers(),
        help="Parallel worker count (default: min(8, cpus//2)).",
    )
    parser.add_argument(
        "--no-drc",
        action="store_true",
        help="Skip KiCad 10 DRC (for fast dry-runs only).",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=DEFAULT_OUT_JSON,
    )
    parser.add_argument(
        "--out-csv",
        type=Path,
        default=DEFAULT_OUT_CSV,
    )
    args = parser.parse_args()

    specs = list_boards(task="zynq7020")
    if len(specs) != EXPECTED_BOARD_COUNT:
        raise RuntimeError(
            f"Expected {EXPECTED_BOARD_COUNT} zynq7020 boards from catalog, got {len(specs)}"
        )

    before_codex = _snapshot_dir(BASELINE_CODEX_DIR)
    t0 = time.perf_counter()

    print(
        f"Evaluating {len(specs)} Task 1 (zynq7020) boards with "
        f"workers={args.workers}, run_drc={not args.no_drc}..."
    )
    results = evaluate_boards(
        specs,
        workers=args.workers,
        run_drc=not args.no_drc,
        rank_pareto_by_task=True,
    )
    wall_s = time.perf_counter() - t0

    meta = {
        "task": "zynq7020",
        "runner": str(Path(__file__).resolve()),
        "workers": args.workers,
        "run_drc": not args.no_drc,
        "wall_time_s": round(wall_s, 3),
        "sum_board_runtime_s": round(sum(r.runtime_s for r in results), 3),
        "cpu_count": os.cpu_count() or 0,
    }
    write_evaluation_json(results, args.out_json, include_rings=True, extra_metadata=meta)
    write_evaluation_csv(results, args.out_csv)

    after_codex = _snapshot_dir(BASELINE_CODEX_DIR)
    _verify_snapshot_unchanged(before_codex, after_codex, str(BASELINE_CODEX_DIR))

    issues = _validate_outputs(
        results,
        args.out_json,
        args.out_csv,
        expect_drc=not args.no_drc,
    )

    print(f"\nCompleted {len(results)} boards in {wall_s:.2f}s wall "
          f"(sum runtime {meta['sum_board_runtime_s']:.2f}s).")
    print(f"Wrote JSON: {args.out_json.resolve()}")
    print(f"Wrote CSV:  {args.out_csv.resolve()}")
    print(f"baseline_codex\\results\\ verified UNCHANGED ({len(after_codex)} files).\n")
    _print_summary_table(results)

    if issues:
        print("\nVALIDATION ISSUES:")
        for msg in issues:
            print(f"  - {msg}")
        return 1

    pareto_ids = [r.spec.board_id for r in results if r.pareto_optimal]
    print(f"\nValidation: ALL CHECKS PASSED ({EXPECTED_BOARD_COUNT}/{EXPECTED_BOARD_COUNT} records, 0 non-finite, 0 errors).")
    print(f"Pareto-optimal ({len(pareto_ids)}): {', '.join(pareto_ids)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
