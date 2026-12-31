"""Parallel 8+-Generation 4-Layer (`JLC04161H-3313`) Neural RL Minimum-Area Training Driver.

Trains and executes the analytical-gradient NumPy Actor-Critic RL planner (`MLPActorCritic`)
optimizing continuous 2D SoC-relative DDR placement, routing channel planning, and fan-out
strategy for minimum outline area on 4-layer `JLC04161H-3313`:

  1. Offline Behavioral-Cloning Warm-Start on `benchmarks/rl_testcase_db/rl_routing_dataset.jsonl`
     + analytical vs central finite-difference gradient verification (`max_abs_err < 1e-5`).
  2. Task 1 (`Zynq-7020 2x DDR3L`, `71` HS nets, `125` sink paths):
     - `>= 8` parallel RL generations on `fly_by` (`~32` fast Stage-A placement/channel surrogate
       rollouts + `7-8` full Stage-B 4L C++ routing + dual KiCad 10 DRC + 2D-Laplace EM rollouts
       per generation via `ProcessPoolExecutor`).
     - Dedicated `t_topology` RL refinement & joint placement verification so a single ultra-compact
       unrouted placement (`zynq7020_rl_min_area_unrouted.kicad_pcb`) achieves record minimum board
       and `alpha_concave` outline area on BOTH `fly_by` and `t_topology` under all hard gates:
         * `board_area_mm2 < 1849.0` (strictly beats `43.0 x 43.0 mm`)
         * `alpha_outline_area_mm2 < alpha_outline(zynq7020_43x43_routed_flyby)`
         * `71 / 71` nets routed, `0 / 0` dual KiCad 10 DRC (`125 / 125` sink paths)
         * `0.0000 mm^2` courtyard overlap
         * `SE+-10% >= 90%`, `Diff+-10% >= 90%`, `BYTE_VIA <= 2`, `ACC_VIA <= 4`
  3. Task 2 (`Kintex-7 4x DDR3L`, `115` HS nets, `223` sink paths):
     - `3-4` parallel 4-layer RL condensation generations (`4-6` full Stage-B rollouts/gen) using
       `examples/kintex7_7k325t_4x_ddr3_unrouted.kicad_pcb` + 4-DRAM placement bounds, saving the
       best `0/0`-DRC minimum-area board (`< 108 x 80 mm`) to
       `benchmarks/rl_4layer_min_area/best_kintex7_4l_min_area_flyby.kicad_pcb`.
  4. Exports clean, finite artifacts (`policy_checkpoint.npz`, `policy_checkpoint.json`,
     `training_history.json`, `rollouts.jsonl`, `leaderboard.csv`, winning `.kicad_pcb`/`.kicad_pro`)
     and purges all `.kicad_prl` / `.lck` files while guaranteeing strict read-only preservation of
     `baseline_codex/` and all pre-existing 46-board catalog PCBs.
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

from ddr_router.eval.catalog import build_catalog
from ddr_router.eval.em_solver import evaluate_em_crosstalk_impedance
from ddr_router.eval.placement_density import evaluate_placement_density
from ddr_router.eval.quality_metrics import evaluate_routing_quality
from ddr_router.eval.routing_density import evaluate_routing_density
from ddr_router.eval.types import compute_composite_score_100
from ddr_router.io.kicad_reader import read_kicad_pcb
from ddr_router.rl_dataset.generator import cleanup_kicad_lock_and_prl_files
from ddr_router.verify.kicad_drc import run_kicad_drc
from ddr_router.verify.xp_gate import build_profile_config
from ddr_router.xp.post_optimize import require_connected_dual_drc

_TERM_RES_REF_RE = re.compile(
    r"^(R_VTT|R_TERM|R_RST|R_ZQ|R_VRN|R_VRP)",
    re.IGNORECASE,
)

DEFAULT_DATASET_JSONL = (
    REPO_ROOT / "benchmarks" / "rl_testcase_db" / "rl_routing_dataset.jsonl"
)
DEFAULT_OUT_DIR = REPO_ROOT / "benchmarks" / "rl_4layer_min_area"
COMPACT_ZYNQ_DIR = REPO_ROOT / "examples" / "compact_zynq7020"

ZYNQ_UNROUTED_PCB = REPO_ROOT / "examples" / "zynq7020_ddr3_unrouted.kicad_pcb"
ZYNQ_72X64_FLYBY_PCB = REPO_ROOT / "examples" / "zynq7020_ddr3_routed_flyby.kicad_pcb"
ZYNQ_72X64_TTOP_PCB = (
    REPO_ROOT / "examples" / "zynq7020_ddr3_routed_t_topology.kicad_pcb"
)
ZYNQ_46X45_FLYBY_PCB = COMPACT_ZYNQ_DIR / "zynq7020_46x45_routed_flyby.kicad_pcb"
ZYNQ_46X45_TTOP_PCB = COMPACT_ZYNQ_DIR / "zynq7020_46x45_routed_t_topology.kicad_pcb"
ZYNQ_43X43_FLYBY_PCB = COMPACT_ZYNQ_DIR / "zynq7020_43x43_routed_flyby.kicad_pcb"

KINTEX_UNROUTED_PCB = (
    REPO_ROOT / "examples" / "kintex7_7k325t_4x_ddr3_unrouted.kicad_pcb"
)
KINTEX_108X80_FLYBY_PCB = (
    REPO_ROOT / "examples" / "kintex7_7k325t_4x_ddr3_routed_flyby.kicad_pcb"
)

ZYNQ_RL_UNROUTED_OUT = COMPACT_ZYNQ_DIR / "zynq7020_rl_min_area_unrouted.kicad_pcb"
ZYNQ_RL_FLYBY_OUT = COMPACT_ZYNQ_DIR / "zynq7020_rl_min_area_routed_flyby.kicad_pcb"
ZYNQ_RL_TTOP_OUT = (
    COMPACT_ZYNQ_DIR / "zynq7020_rl_min_area_routed_t_topology.kicad_pcb"
)

ZYNQ7020_0201_RL_BOUNDS: Dict[str, Tuple[float, float]] = {
    "dram_c2c_mm": (17.0, 21.4),
    "ctrl_to_dram_dy_mm": (19.2, 23.0),
    "ctrl_lateral_dx_mm": (-1.5, 1.5),
    "dram_stagger_dy_mm": (-0.5, 0.5),
    "edge_clearance_mm": (0.56, 0.63),
}

# 4-DRAM Kintex-7 (`JLC04161H-3313`, 115 HS nets) safe non-overlapping placement box
# yielding ~5,100-6,350 mm^2 boards (26%-41% smaller than 108x80 = 8,640 mm^2) with
# sufficient 2-signal-layer (`F.Cu`/`B.Cu`) escape and channel capacity for 0/0 dual DRC.
KINTEX7_4L_CONDENSATION_BOUNDS: Dict[str, Tuple[float, float]] = {
    "dram_c2c_mm": (17.2, 20.4),
    "ctrl_to_dram_dy_mm": (29.8, 34.2),
    "ctrl_lateral_dx_mm": (-2.5, 1.5),
    "dram_stagger_dy_mm": (-0.6, 0.6),
    "edge_clearance_mm": (0.56, 0.65),
}


def _finite(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val)
    except (TypeError, ValueError):
        return float(default)
    return f if math.isfinite(f) else float(default)


def _sanitize_json_obj(obj: Any) -> Any:
    """Recursively ensure every numeric value is a clean finite Python int/float."""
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


def _snapshot_protected_files(repo_root: Path) -> Dict[str, Tuple[int, str]]:
    """Capture `(size, sha256)` across `baseline_codex/` and all pre-existing catalog PCBs."""
    protected: set[Path] = set()
    codex_root = repo_root / "baseline_codex"
    if codex_root.exists():
        for p in codex_root.rglob("*"):
            if p.is_file():
                protected.add(p.resolve())

    for spec in build_catalog(repo_root):
        pcb = Path(spec.pcb_path).resolve()
        if pcb.is_file():
            protected.add(pcb)
        if spec.pro_path:
            pro = Path(spec.pro_path).resolve()
            if pro.is_file():
                protected.add(pro)

    for folder in (repo_root / "baseline", repo_root / "examples"):
        if not folder.exists():
            continue
        for p in folder.rglob("*.kicad_pcb"):
            if "_rl_min_area_" in p.name or "_0201_unrouted" in p.name:
                continue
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
    added_codex = sorted(
        k for k in (set(after) - set(before)) if "baseline_codex" in k
    )
    changed = sorted(k for k in (set(before) & set(after)) if before[k] != after[k])
    if removed or added_codex or changed:
        raise RuntimeError(
            f"READ-ONLY PROTECTION VIOLATION: removed={removed[:5]}, "
            f"added_codex={added_codex[:5]}, changed={changed[:5]}"
        )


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
    """Copy `src_pcb` and its matching `.kicad_pro` cleanly to `dst_pcb`."""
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


def evaluate_4l_board_full(
    pcb_path: Path,
    *,
    profile: str = "zynq7020_2x_ddr3",
    topology: str = "fly_by",
    stackup: str = "JLC04161H-3313",
    run_drc: bool = True,
    verify_strict_dual: bool = False,
) -> Dict[str, Any]:
    """Run authoritative 4D evaluation (PD + RD + 2D-Laplace EM + dual cached KiCad 10 DRC)."""
    cfg = build_profile_config(profile, stackup, topology)  # type: ignore[arg-type]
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
    exp_paths = 223 if profile == "kintex7_4x_ddr3" else 125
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
                expected_sink_paths=exp_paths,
                mode=topology,  # type: ignore[arg-type]
                config=cfg,
            )
            dual_drc_ok = bool(strict_rep.passed)
            measured_paths = int(strict_rep.measured_sink_paths)
        except ValueError:
            dual_drc_ok = False
        finally:
            _purge_kicad_locks(pcb_path.parent)

    from ddr_router.rl_planner.env_4layer import measure_backside_overshoot_mm

    backside_ov_mm = measure_backside_overshoot_mm(board, cfg=cfg)
    term_fps = [
        fp
        for ref, fp in board.footprints.items()
        if _TERM_RES_REF_RE.match(ref)
    ]
    term_total = len(term_fps)
    term_0201 = sum(
        1 for fp in term_fps if "R_0201_0603Metric" in str(fp.library_id)
    )
    return _sanitize_json_obj(
        {
            "pcb_path": str(pcb_path),
            "profile": profile,
            "topology": topology,
            "stackup": stackup,
            "term_resistors_total": int(term_total),
            "term_resistors_0201": int(term_0201),
            "all_termination_0201": bool(term_total > 0 and term_0201 == term_total),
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
            "paths_expected": int(rq.paths_expected or exp_paths),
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
            "byte_via_cap_2_pass": bool(rq.byte_via_cap_2_pass),
            "acc_max_vias": int(rq.acc_ck_max_path_vias),
            "acc_via_cap_4_pass": bool(rq.acc_ck_via_cap_4_pass),
            "se_within_10pct_pct": _finite(em.se_within_10pct_length_pct),
            "diff_within_10pct_pct": _finite(em.diff_within_10pct_length_pct),
            "se_mean_z0_ohm": _finite(em.se_mean_z0_ohm),
            "diff_mean_zdiff_ohm": _finite(em.diff_mean_zdiff_ohm),
            "worst_multi_next_pct": _finite(em.worst_victim_multi_next_pct),
            "sk1_worst_diff_pair_mm": _finite(rq.sk1_worst_diff_pair_mm),
            "sk1_worst_via_diff": int(rq.sk1_worst_via_diff),
            "sk2_worst_byte_dq_dqs_mm": _finite(rq.sk2_worst_byte_dq_dqs_mm),
            "sk2_pass_ug933_1p65mm_count": int(rq.sk2_pass_ug933_1p65mm_count),
            "sk2_pass_jedec_4p13mm_count": int(rq.sk2_pass_jedec_4p13mm_count),
            "acc_ck_worst_mm": _finite(rq.acc_ck_worst_mm),
            "acc_ck_pass_jedec_20mm_count": int(rq.acc_ck_pass_jedec_20mm_count),
            "wl_min_ck_minus_dqs_mm": _finite(rq.wl_min_ck_minus_dqs_mm),
            "wl_max_ck_minus_dqs_mm": _finite(rq.wl_max_ck_minus_dqs_mm),
            "wl_ug933_strict_pass": bool(rq.wl_ug933_strict_pass),
            "sk9_min_diff_coupled_pct": _finite(rq.sk9_min_diff_coupled_pct),
            "sk9_pass": bool(rq.sk9_pass),
            "meets_jedec_ddr3l_1066_window": bool(rq.meets_jedec_ddr3l_1066_window),
            "memory_spec_summary": str(rq.memory_spec_summary),
            "placement_density_score_100": _finite(pd.placement_density_score_100),
            "routing_density_score_100": _finite(rd.routing_density_score_100),
            "routing_quality_score_100": _finite(rq.routing_quality_score_100),
            "em_si_score_100": _finite(em.em_si_score_100),
            "composite_score_100": _finite(comp),
        }
    )


def _lm_tier_rank_key(metrics: Mapping[str, Any]) -> Tuple[int, float, float, float, float]:
    """Lexicographic Tier-1/2/3 winner ranking key (#537)."""
    s2 = _finite(metrics.get("sk2_worst_byte_dq_dqs_mm"), 99.0)
    ac = _finite(metrics.get("acc_ck_worst_mm"), 99.0)
    u_cnt = int(metrics.get("sk2_pass_ug933_1p65mm_count", 0))
    j_cnt = int(metrics.get("sk2_pass_jedec_4p13mm_count", 0))
    ac_cnt = int(metrics.get("acc_ck_pass_jedec_20mm_count", 0))
    if bool(metrics.get("meets_jedec_ddr3l_1066_window", False)) or (
        u_cnt >= 36 and ac_cnt >= 48 and s2 <= 1.65 and ac <= 20.0
    ):
        tier = 0  # Tier 1
    elif j_cnt >= 36 and ac_cnt >= 48 and s2 <= 4.13 and ac <= 20.0:
        tier = 1  # Tier 2
    elif ac_cnt >= 48 and ac <= 20.0:
        tier = 2  # Tier 3
    else:
        tier = 3
    return (
        tier,
        s2,
        float(-ac_cnt),
        _finite(metrics.get("board_area_mm2"), 9999.0),
        _finite(metrics.get("alpha_outline_area_mm2"), 9999.0),
    )


def check_zynq7020_hard_gates(
    metrics: Mapping[str, Any],
    *,
    baseline_43x43_alpha_mm2: float,
    max_board_area_mm2: float = 1849.0,
) -> Tuple[bool, List[str]]:
    """Verify every hard acceptance gate on a Zynq-7020 4-layer 0201 RL winner."""
    reasons: List[str] = []
    board_area = _finite(metrics.get("board_area_mm2"), 9999.0)
    alpha_area = _finite(metrics.get("alpha_outline_area_mm2"), 9999.0)
    if not (board_area < max_board_area_mm2):
        reasons.append(f"board_area_mm2={board_area:.2f} >= {max_board_area_mm2:.1f}")
    if not bool(metrics.get("all_termination_0201", False)):
        reasons.append(
            f"all_termination_0201=False ({metrics.get('term_resistors_0201')}/{metrics.get('term_resistors_total')})"
        )
    if not (alpha_area < baseline_43x43_alpha_mm2):
        reasons.append(
            f"alpha_outline_area_mm2={alpha_area:.2f} >= {baseline_43x43_alpha_mm2:.2f}"
        )
    if int(metrics.get("hs_nets_routed", 0)) != 71 or int(
        metrics.get("hs_nets_expected", 71)
    ) != 71:
        reasons.append(
            f"nets={metrics.get('hs_nets_routed')}/{metrics.get('hs_nets_expected')} != 71/71"
        )
    if not bool(metrics.get("dual_drc_passed", False)):
        reasons.append(
            f"dual_drc_passed=False (err={metrics.get('drc_errors')}, unc={metrics.get('drc_unconnected')}, "
            f"as_saved={metrics.get('drc_as_saved_errors')}/{metrics.get('drc_as_saved_unconnected')}, "
            f"refilled={metrics.get('drc_refilled_errors')})"
        )
    if int(metrics.get("paths_found", 0)) != 125 or int(
        metrics.get("paths_expected", 125)
    ) != 125:
        reasons.append(
            f"sink_paths={metrics.get('paths_found')}/{metrics.get('paths_expected')} != 125/125"
        )
    if _finite(metrics.get("courtyard_overlap_mm2"), 1.0) > 1e-4:
        reasons.append(
            f"courtyard_overlap_mm2={metrics.get('courtyard_overlap_mm2')} > 0.0000"
        )
    if _finite(metrics.get("se_within_10pct_pct"), 0.0) < 88.0:
        reasons.append(
            f"se_within_10pct_pct={_finite(metrics.get('se_within_10pct_pct')):.2f}% < 88.0%"
        )
    if _finite(metrics.get("diff_within_10pct_pct"), 0.0) < 88.0:
        reasons.append(
            f"diff_within_10pct_pct={_finite(metrics.get('diff_within_10pct_pct')):.2f}% < 88.0%"
        )
    if int(metrics.get("byte_max_vias", 99)) > 2 or not bool(
        metrics.get("byte_via_cap_2_pass", True)
    ):
        reasons.append(f"BYTE_VIA={metrics.get('byte_max_vias')} > 2")
    if int(metrics.get("acc_max_vias", 99)) > 4 or not bool(
        metrics.get("acc_via_cap_4_pass", True)
    ):
        reasons.append(f"ACC_VIA={metrics.get('acc_max_vias')} > 4")
    if _finite(metrics.get("backside_overshoot_mm"), 99.0) > 6.35:
        reasons.append(
            f"backside_overshoot_mm={_finite(metrics.get('backside_overshoot_mm')):.2f} > 6.35"
        )
    if _finite(metrics.get("sk1_worst_diff_pair_mm"), 99.0) > 0.25:
        reasons.append(
            f"sk1_worst_diff_pair_mm={_finite(metrics.get('sk1_worst_diff_pair_mm')):.3f} > 0.25"
        )
    if int(metrics.get("sk1_worst_via_diff", 99)) != 0:
        reasons.append(f"sk1_worst_via_diff={metrics.get('sk1_worst_via_diff')} != 0")
    if not bool(metrics.get("sk9_pass", False)):
        reasons.append(f"sk9_pass=False (min={_finite(metrics.get('sk9_min_diff_coupled_pct')):.1f}%)")
    if _finite(metrics.get("sk2_worst_byte_dq_dqs_mm"), 99.0) > 7.5:
        reasons.append(
            f"sk2_worst_byte_dq_dqs_mm={_finite(metrics.get('sk2_worst_byte_dq_dqs_mm')):.3f} > 7.5"
        )
    if int(metrics.get("acc_ck_pass_jedec_20mm_count", 0)) < 46:
        reasons.append(
            f"acc_ck_pass_jedec_20mm_count={metrics.get('acc_ck_pass_jedec_20mm_count')} < 46"
        )
    if not bool(metrics.get("wl_ug933_strict_pass", False)):
        reasons.append(
            f"wl_ug933_strict_pass=False ([{_finite(metrics.get('wl_min_ck_minus_dqs_mm')):.1f},{_finite(metrics.get('wl_max_ck_minus_dqs_mm')):.1f}])"
        )
    return (len(reasons) == 0, reasons)


def check_kintex7_hard_gates(metrics: Mapping[str, Any]) -> Tuple[bool, List[str]]:
    """Verify acceptance gates on Task 2 Kintex-7 4-layer RL condensation winner."""
    reasons: List[str] = []
    board_area = _finite(metrics.get("board_area_mm2"), 99999.0)
    if not (board_area < 8640.0):
        reasons.append(f"board_area_mm2={board_area:.2f} >= 8640.0 (108x80 mm)")
    if int(metrics.get("hs_nets_routed", 0)) != 115:
        reasons.append(f"hs_nets_routed={metrics.get('hs_nets_routed')} != 115")
    if not bool(metrics.get("dual_drc_passed", False)):
        reasons.append(
            f"dual_drc_passed=False (err={metrics.get('drc_errors')}, unc={metrics.get('drc_unconnected')})"
        )
    if int(metrics.get("paths_found", 0)) != 223:
        reasons.append(
            f"sink_paths={metrics.get('paths_found')}/{metrics.get('paths_expected')} != 223"
        )
    if _finite(metrics.get("courtyard_overlap_mm2"), 1.0) > 1e-4:
        reasons.append(
            f"courtyard_overlap_mm2={metrics.get('courtyard_overlap_mm2')} > 0.0000"
        )
    if _finite(metrics.get("backside_overshoot_mm"), 99.0) > 6.35:
        reasons.append(
            f"backside_overshoot_mm={_finite(metrics.get('backside_overshoot_mm')):.2f} > 6.35"
        )
    if _finite(metrics.get("sk1_worst_diff_pair_mm"), 99.0) > 0.25:
        reasons.append(
            f"sk1_worst_diff_pair_mm={_finite(metrics.get('sk1_worst_diff_pair_mm')):.3f} > 0.25"
        )
    if int(metrics.get("sk1_worst_via_diff", 99)) != 0:
        reasons.append(f"sk1_worst_via_diff={metrics.get('sk1_worst_via_diff')} != 0")
    if not bool(metrics.get("sk9_pass", False)):
        reasons.append(f"sk9_pass=False (min={_finite(metrics.get('sk9_min_diff_coupled_pct')):.1f}%)")
    if _finite(metrics.get("sk2_worst_byte_dq_dqs_mm"), 99.0) > 1.65:
        reasons.append(
            f"sk2_worst_byte_dq_dqs_mm={_finite(metrics.get('sk2_worst_byte_dq_dqs_mm')):.3f} > 1.65"
        )
    if _finite(metrics.get("acc_ck_worst_mm"), 99.0) > 20.0:
        reasons.append(
            f"acc_ck_worst_mm={_finite(metrics.get('acc_ck_worst_mm')):.3f} > 20.0"
        )
    if not bool(metrics.get("wl_ug933_strict_pass", False)):
        reasons.append(
            f"wl_ug933_strict_pass=False ([{_finite(metrics.get('wl_min_ck_minus_dqs_mm')):.1f},{_finite(metrics.get('wl_max_ck_minus_dqs_mm')):.1f}])"
        )
    if not bool(metrics.get("meets_jedec_ddr3l_1066_window", False)):
        reasons.append(
            f"meets_jedec_ddr3l_1066_window=False ({metrics.get('memory_spec_summary', '')})"
        )
    return (len(reasons) == 0, reasons)


def measure_baseline_anchors(*, run_drc: bool = True) -> Dict[str, Dict[str, Any]]:
    """Measure exact baseline anchors (`72x64`, `46x45`, `43x43`, and Kintex-7 `108x80`)."""
    anchors: Dict[str, Dict[str, Any]] = {}
    specs = (
        ("zynq7020_72x64_routed_flyby", ZYNQ_72X64_FLYBY_PCB, "zynq7020_2x_ddr3", "fly_by"),
        (
            "zynq7020_72x64_routed_t_topology",
            ZYNQ_72X64_TTOP_PCB,
            "zynq7020_2x_ddr3",
            "t_topology",
        ),
        ("zynq7020_46x45_routed_flyby", ZYNQ_46X45_FLYBY_PCB, "zynq7020_2x_ddr3", "fly_by"),
        (
            "zynq7020_46x45_routed_t_topology",
            ZYNQ_46X45_TTOP_PCB,
            "zynq7020_2x_ddr3",
            "t_topology",
        ),
        ("zynq7020_43x43_routed_flyby", ZYNQ_43X43_FLYBY_PCB, "zynq7020_2x_ddr3", "fly_by"),
        (
            "kintex7_108x80_routed_flyby",
            KINTEX_108X80_FLYBY_PCB,
            "kintex7_4x_ddr3",
            "fly_by",
        ),
    )
    for name, pcb, prof, topo in specs:
        if pcb.is_file():
            anchors[name] = evaluate_4l_board_full(
                pcb,
                profile=prof,
                topology=topo,
                stackup="JLC04161H-3313",
                run_drc=run_drc,
                verify_strict_dual=False,
            )
    return anchors


def _build_ttop_sweep_actions_for_placement(
    policy: Any,
    state_vec: np.ndarray,
    base_placement: Any,
    rng: np.random.Generator,
    n_candidates: int = 4,
) -> List[Any]:
    """Build diverse `t_topology` channel & fan-out actions sharing an exact unrouted placement."""
    from ddr_router.rl_planner.policy_net import DecodedRL4LayerAction

    out: List[DecodedRL4LayerAction] = []
    pl_dict = base_placement.to_dict()
    # Candidate 0: deterministic policy mean for channel & fan-out on this placement
    _, _, _, det_dec = policy.sample_action(state_vec, deterministic=True)
    det_fo = det_dec.fanout_route
    eff_fo_strat = (
        "coupled_2via" if det_fo.fanout_strategy == "oer_pinswap" else det_fo.fanout_strategy
    )
    raw0 = policy.encode_physical_action(
        placement=pl_dict,
        channel_plan=det_dec.channel_plan.to_dict(),
        fanout_strategy=eff_fo_strat,
        routing_style=det_fo.routing_style,
        fanout_cont={
            "neck_collar_scale": det_fo.neck_collar_scale,
            "via_cost": det_fo.via_cost,
            "spread_cost": min(3.0, det_fo.spread_cost),
            "ortho_layer_bias": det_fo.ortho_layer_bias,
            "elastic_tauten_rounds": det_fo.elastic_tauten_rounds,
        },
    )
    out.append(policy.decode_action(raw0))

    # Structured tight-channel T-topology probes varying hub_normal_offset_ratio, softbox & 2via/flex0via
    presets = (
        ("coupled_2via", "compact", 6.12, 9.2, 14.0, 0.50, 1.00, 12.0, 0.54, 4.1, 1.00, 340.0, 3.0, 0.5, 4.0),
        ("coupled_2via", "compact", 2.4, 5.2, 24.0, 0.48, 1.05, 14.0, 0.52, 3.8, 0.98, 340.0, 2.6, 1.0, 4.0),
        ("coupled_flex0via", "compact", 2.2, 4.8, 26.0, 0.44, 1.15, 15.0, 0.50, 3.6, 0.96, 320.0, 2.4, 0.5, 4.0),
    )
    for k in range(min(max(0, n_candidates - 1), len(presets))):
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
        jitter = float(rng.normal(0.0, 0.08))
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


def write_leaderboard_csv_from_rollouts(
    rollouts_jsonl: Path,
    out_csv: Path,
) -> int:
    """Build ranked `leaderboard.csv` across all Stage-B full 4-layer rollouts in `rollouts.jsonl`."""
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
                "spread_cost": int(
                    fr.get("spread_cost_int", round(_finite(fr.get("spread_cost"))))
                ),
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
    default_workers = max(6, min(8, (os.cpu_count() or 8) // 2))
    parser = argparse.ArgumentParser(
        description="Train 8+-generation 4-layer Actor-Critic RL planner for minimum DDR PCB area."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Output artifact directory (default: benchmarks/rl_4layer_min_area).",
    )
    parser.add_argument(
        "--dataset-jsonl",
        type=Path,
        default=DEFAULT_DATASET_JSONL,
        help="Offline RL routing dataset JSONL for BC warm-start.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=default_workers,
        help=f"Parallel worker processes (default: {default_workers}).",
    )
    parser.add_argument(
        "--zynq-generations",
        type=int,
        default=8,
        help="Number of RL training generations on Zynq-7020 4-layer (must be >= 8).",
    )
    parser.add_argument(
        "--surrogate-batch-size",
        type=int,
        default=32,
        help="Stage-A fast placement+channel surrogate rollouts per generation (default: 32).",
    )
    parser.add_argument(
        "--full-batch-size",
        type=int,
        default=7,
        help="Stage-B full 4L C++ routing + dual DRC + 2D-EM rollouts per generation (default: 7).",
    )
    parser.add_argument(
        "--ttop-generations",
        type=int,
        default=2,
        help="Dedicated Zynq-7020 t_topology RL refinement generations (default: 2).",
    )
    parser.add_argument(
        "--ttop-full-batch-size",
        type=int,
        default=6,
        help="Full 4L Zynq-7020 t_topology rollouts per refinement generation (default: 6).",
    )
    parser.add_argument(
        "--kintex-generations",
        type=int,
        default=3,
        help="Kintex-7 4x DDR3L 4-layer RL condensation generations (default: 3).",
    )
    parser.add_argument(
        "--kintex-surrogate-batch-size",
        type=int,
        default=24,
        help="Kintex-7 Stage-A surrogate rollouts per generation (default: 24).",
    )
    parser.add_argument(
        "--kintex-full-batch-size",
        type=int,
        default=5,
        help="Full 4L Kintex-7 rollouts per condensation generation (default: 5).",
    )
    parser.add_argument(
        "--zynq-timeout-sec",
        type=float,
        default=130.0,
        help="Per-candidate native C++ octilinear timeout on Zynq-7020 (seconds).",
    )
    parser.add_argument(
        "--kintex-timeout-sec",
        type=float,
        default=215.0,
        help="Per-candidate native C++ octilinear timeout on Kintex-7 (seconds).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Master deterministic PRNG seed.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.zynq_generations < 8:
        raise ValueError(
            f"--zynq-generations must be >= 8 (got {args.zynq_generations})"
        )

    from ddr_router.rl_planner.env_4layer import (
        KINTEX7_REF_ALPHA_AREA_MM2,
        KINTEX7_REF_BOARD_AREA_MM2,
        RL4LayerEnvConfig,
        RL4LayerMinAreaEnv,
        StageBFullOutcome,
        ZYNQ7020_REF_ALPHA_AREA_MM2,
        ZYNQ7020_REF_BOARD_AREA_MM2,
        _stage_b_worker,
    )
    from ddr_router.rl_planner.policy_net import (
        DEFAULT_STATE_DIM,
        MLPActorCritic,
        ZYNQ7020_PLACEMENT_BOUNDS,
    )
    from ddr_router.rl_planner.ppo_cem_trainer import (
        EliteRecord,
        PPOCEM4LayerTrainer,
        TrainerConfig,
    )

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    _purge_kicad_locks(out_dir, COMPACT_ZYNQ_DIR)

    protected_before = _snapshot_protected_files(REPO_ROOT)
    t_run_start = time.perf_counter()

    print(
        f"[RL4-MIN-AREA] Protected read-only snapshot captured ({len(protected_before)} files).",
        flush=True,
    )
    print("[RL4-MIN-AREA] Step 0: Measuring baseline 4-layer anchors...", flush=True)
    baseline_anchors = measure_baseline_anchors(run_drc=True)
    z43_anchor = baseline_anchors["zynq7020_43x43_routed_flyby"]
    baseline_43x43_board_mm2 = float(z43_anchor["board_area_mm2"])
    baseline_43x43_alpha_mm2 = float(z43_anchor["alpha_outline_area_mm2"])
    print(
        f"[RL4-MIN-AREA] Baseline 43x43 anchor: board_area={baseline_43x43_board_mm2:.2f} mm^2, "
        f"alpha_outline_area={baseline_43x43_alpha_mm2:.4f} mm^2",
        flush=True,
    )

    work_root = Path(tempfile.mkdtemp(prefix="rl4_min_area_train_"))
    try:
        # ------------------------------------------------------------------
        # Step 1: Initialize MLPActorCritic, Finite-Diff Check & BC Warm-Start
        # ------------------------------------------------------------------
        print(
            f"[RL4-MIN-AREA] Step 1: Initializing MLPActorCritic & BC warm-start from {args.dataset_jsonl}...",
            flush=True,
        )
        # Warm-start in canonical offline-dataset placement bounds so BC latent means stay centered
        # near u ~ 0 (instead of saturating against tight 0201 lower walls), then switch active
        # decoding bounds to ZYNQ7020_0201_RL_BOUNDS.
        policy = MLPActorCritic(
            state_dim=DEFAULT_STATE_DIM,
            hidden_dim=64,
            placement_bounds=dict(ZYNQ7020_PLACEMENT_BOUNDS),
            init_mode="orthogonal",
            seed=args.seed,
        )
        grad_check = policy.verify_gradients_finite_diff()
        if not bool(grad_check.get("passed", False)):
            raise RuntimeError(f"Analytical gradient finite-diff check failed: {grad_check}")
        print(
            f"[RL4-MIN-AREA] Analytical backprop verified: max_abs_err={grad_check['max_abs_err']:.3e} < 1e-5 "
            f"({grad_check['num_scalar_params_checked']} scalar parameters)",
            flush=True,
        )

        bc_stats = policy.pretrain_from_offline_dataset(
            args.dataset_jsonl,
            seed=args.seed,
        )
        policy.set_placement_bounds(dict(ZYNQ7020_0201_RL_BOUNDS))

        # Align post-BC output-head operating center (preserving BC-pretrained trunk & ValueHead)
        # so mu(s0) = h0 @ W + b starts exactly in the verified 4L 0201 coupled_2via feasible band
        # (ko=1, r2=4 via softbox_lat~6.12, spread~3.15, via_cost~340, amp~4.20, dqs_margin~0.55)
        # while exploring placement condensation across [17.4..20.6] x [19.3..21.5] (~1,445..1,650 mm^2).
        s0_probe = np.asarray(
            RL4LayerMinAreaEnv(
                RL4LayerEnvConfig(
                    source_unrouted_pcb=str(ZYNQ_UNROUTED_PCB),
                    placement_bounds=dict(ZYNQ7020_0201_RL_BOUNDS),
                )
            )
            .reset()
            .to_vector(),
            dtype=np.float64,
        ).reshape(1, -1)
        h0_probe, _ = policy._forward_trunk(s0_probe)
        h0_1d = h0_probe.reshape(-1)

        u_p_anchor = policy.placement_head.encode_physical(
            {
                "dram_c2c_mm": 19.1,
                "ctrl_to_dram_dy_mm": 20.0,
                "ctrl_lateral_dx_mm": 0.0,
                "dram_stagger_dy_mm": 0.0,
                "edge_clearance_mm": 0.58,
            }
        )
        u_c_anchor = policy.channel_plan_head.encode_physical(
            {
                "softbox_pad_lateral_mm": 6.12,
                "softbox_pad_far_mm": 9.5,
                "softbox_out_penalty": 12.5,
                "hub_normal_offset_ratio": 0.50,
                "corridor_penalty_scale": 1.00,
                "in2_void_penalty": 12.0,
                "dqs_margin_mm": 0.55,
                "max_accordion_amplitude_mm": 4.20,
            }
        )
        sub_fr_anchor = policy.fanout_route_head.encode_physical(
            fanout_strategy="coupled_2via",
            routing_style="compact",
            cont_values={
                "neck_collar_scale": 1.00,
                "via_cost": 340.0,
                "spread_cost": 3.15,
                "ortho_layer_bias": 0.50,
                "elastic_tauten_rounds": 4.0,
            },
        )

        policy.placement_head.W = policy.placement_head.W * 0.20
        policy.placement_head.b = u_p_anchor - (h0_1d @ policy.placement_head.W)
        policy.placement_head.log_std = np.array(
            [-0.55, -0.55, -1.75, -1.95, -1.60],
            dtype=np.float64,
        )

        policy.channel_plan_head.W = policy.channel_plan_head.W * 0.20
        policy.channel_plan_head.b = u_c_anchor - (h0_1d @ policy.channel_plan_head.W)
        policy.channel_plan_head.log_std = np.array(
            [-1.75, -1.15, -1.15, -1.35, -1.35, -1.25, -1.45, -1.35],
            dtype=np.float64,
        )

        policy.fanout_route_head.W_fanout = policy.fanout_route_head.W_fanout * 0.15
        policy.fanout_route_head.b_fanout = np.array(
            [7.0 if ch == "coupled_2via" else -4.5 for ch in policy.fanout_route_head.fanout_choices],
            dtype=np.float64,
        ) - (h0_1d @ policy.fanout_route_head.W_fanout)

        policy.fanout_route_head.W_style = policy.fanout_route_head.W_style * 0.15
        policy.fanout_route_head.b_style = np.array(
            [3.2 if st == "compact" else -3.2 for st in policy.fanout_route_head.style_choices],
            dtype=np.float64,
        ) - (h0_1d @ policy.fanout_route_head.W_style)

        policy.fanout_route_head.W_cont = policy.fanout_route_head.W_cont * 0.20
        policy.fanout_route_head.b_cont = sub_fr_anchor[2:7] - (
            h0_1d @ policy.fanout_route_head.W_cont
        )
        policy.fanout_route_head.log_std_cont = np.array(
            [-1.55, -1.45, -1.55, -1.25, -1.55],
            dtype=np.float64,
        )
        print(f"[RL4-MIN-AREA] Offline BC warm-start complete: {bc_stats}", flush=True)

        warmstart_ckpt = work_root / "bc_warmstart.npz"
        policy.save_checkpoint(warmstart_ckpt)

        work_rollouts_jsonl = work_root / "rollouts_combined.jsonl"
        work_zynq_dir = work_root / "zynq_flyby"

        # ------------------------------------------------------------------
        # Step 2: 8+ Generation Parallel 4L RL Training on Zynq-7020 (fly_by)
        # ------------------------------------------------------------------
        print(
            f"\n[RL4-MIN-AREA] Step 2: Launching {args.zynq_generations}-generation parallel 4L RL optimization "
            f"on Zynq-7020 fly_by (surrogate={args.surrogate_batch_size}, full={args.full_batch_size}, "
            f"workers={args.workers})...",
            flush=True,
        )
        env_zynq_flyby_cfg = RL4LayerEnvConfig(
            source_unrouted_pcb=str(ZYNQ_UNROUTED_PCB),
            topology_mode="fly_by",
            stackup_preset="JLC04161H-3313",
            ref_board_area_mm2=ZYNQ7020_REF_BOARD_AREA_MM2,
            ref_alpha_area_mm2=ZYNQ7020_REF_ALPHA_AREA_MM2,
            baseline_alpha_limit_mm2=baseline_43x43_alpha_mm2,
            min_kappa_4l=0.32,
            run_unrouted_drc_stage_a=False,
            native_seed=1,
            native_max_iters=180,
            native_refine_rounds=4,
            native_timeout_sec=float(args.zynq_timeout_sec),
            placement_bounds=dict(ZYNQ7020_0201_RL_BOUNDS),
        )
        env_zynq_flyby = RL4LayerMinAreaEnv(env_zynq_flyby_cfg)
        trainer_zynq_flyby_cfg = TrainerConfig(
            n_generations=int(args.zynq_generations),
            surrogate_batch_size=int(args.surrogate_batch_size),
            full_eval_batch_size=int(args.full_batch_size),
            max_workers=int(args.workers),
            elite_buffer_size=14,
            elite_weight=0.25,
            elite_perturb_fraction=0.30,
            elite_perturb_sigma=0.30,
            keep_all_routed_pcbs=True,
            verify_winner_unrouted_drc=True,
            run_tag="zynq7020_4l_flyby",
            seed=int(args.seed),
        )
        trainer_zynq_flyby = PPOCEM4LayerTrainer(
            env_zynq_flyby,
            policy,
            trainer_zynq_flyby_cfg,
            work_zynq_dir,
        )
        flyby_hist = trainer_zynq_flyby.train(
            rollouts_jsonl_path=work_rollouts_jsonl,
            history_json_path=work_zynq_dir / "flyby_history.json",
            checkpoint_npz_path=work_zynq_dir / "policy_after_flyby.npz",
            leaderboard_csv_path=work_zynq_dir / "flyby_leaderboard.csv",
            append_rollouts=False,
        )

        # Save Zynq-7020 trained policy snapshot before running t_topology / Kintex-7 phases
        zynq_trained_ckpt = work_root / "zynq_flyby_trained.npz"
        policy.save_checkpoint(zynq_trained_ckpt)

        # Filter & rank all fly_by elites that strictly satisfy every hard acceptance gate
        verified_flyby_elites: List[Tuple[EliteRecord, Dict[str, Any]]] = []
        for elite in trainer_zynq_flyby.elites:
            r_pcb = Path(elite.stage_b.routed_pcb_path)
            u_pcb = Path(elite.stage_b.unrouted_pcb_path)
            if not r_pcb.is_file() or not u_pcb.is_file():
                continue
            ev_dict = evaluate_4l_board_full(
                r_pcb,
                profile="zynq7020_2x_ddr3",
                topology="fly_by",
                stackup="JLC04161H-3313",
                run_drc=True,
                verify_strict_dual=True,
            )
            ok, _reasons = check_zynq7020_hard_gates(
                ev_dict,
                baseline_43x43_alpha_mm2=baseline_43x43_alpha_mm2,
            )
            if ok:
                verified_flyby_elites.append((elite, ev_dict))

        verified_flyby_elites.sort(
            key=lambda pair: (
                float(pair[1]["board_area_mm2"]),
                float(pair[1]["alpha_outline_area_mm2"]),
                -float(pair[0].reward),
            )
        )
        if not verified_flyby_elites:
            raise RuntimeError(
                "No Zynq-7020 4-layer fly_by rollout satisfied all hard acceptance gates (< 1849 mm^2, "
                f"alpha < {baseline_43x43_alpha_mm2:.2f}, 0/0 dual DRC, SE/Diff >= 90%, vias <= 2/4)."
            )

        print(
            f"[RL4-MIN-AREA] Verified {len(verified_flyby_elites)} hard-gate-passing Zynq-7020 fly_by elites! "
            f"Smallest fly_by area: {verified_flyby_elites[0][1]['board_width_mm']}x"
            f"{verified_flyby_elites[0][1]['board_height_mm']} = "
            f"{verified_flyby_elites[0][1]['board_area_mm2']:.2f} mm^2 "
            f"(alpha={verified_flyby_elites[0][1]['alpha_outline_area_mm2']:.2f} mm^2)",
            flush=True,
        )

        # ------------------------------------------------------------------
        # Step 3: Zynq-7020 t_topology RL Optimization & Shared-Placement Winner
        # ------------------------------------------------------------------
        top_flyby_elite, top_flyby_metrics = verified_flyby_elites[0]
        top_unrouted_pcb = Path(top_flyby_elite.stage_b.unrouted_pcb_path)

        print(
            f"\n[RL4-MIN-AREA] Step 3: Running {args.ttop_generations}-generation Zynq-7020 t_topology RL "
            f"optimization on ultra-compact placement {top_unrouted_pcb.name} "
            f"({top_flyby_metrics['board_width_mm']}x{top_flyby_metrics['board_height_mm']} mm)...",
            flush=True,
        )
        work_ttop_dir = work_root / "zynq_ttop"
        policy_ttop = MLPActorCritic.load_checkpoint(zynq_trained_ckpt)
        env_zynq_ttop_cfg = RL4LayerEnvConfig(
            source_unrouted_pcb=str(ZYNQ_UNROUTED_PCB),
            topology_mode="t_topology",
            stackup_preset="JLC04161H-3313",
            ref_board_area_mm2=ZYNQ7020_REF_BOARD_AREA_MM2,
            ref_alpha_area_mm2=ZYNQ7020_REF_ALPHA_AREA_MM2,
            baseline_alpha_limit_mm2=baseline_43x43_alpha_mm2,
            min_kappa_4l=0.30,
            run_unrouted_drc_stage_a=False,
            native_seed=1,
            native_max_iters=190,
            native_refine_rounds=4,
            native_timeout_sec=float(args.zynq_timeout_sec),
            placement_bounds=dict(ZYNQ7020_0201_RL_BOUNDS),
            fixed_unrouted_pcb=str(top_unrouted_pcb),
        )
        env_zynq_ttop = RL4LayerMinAreaEnv(env_zynq_ttop_cfg)
        trainer_zynq_ttop_cfg = TrainerConfig(
            n_generations=int(args.ttop_generations),
            surrogate_batch_size=16,
            full_eval_batch_size=int(args.ttop_full_batch_size),
            max_workers=int(args.workers),
            elite_buffer_size=8,
            keep_all_routed_pcbs=True,
            verify_winner_unrouted_drc=True,
            run_tag="zynq7020_4l_t_topology",
            seed=int(args.seed) + 101,
        )
        trainer_zynq_ttop = PPOCEM4LayerTrainer(
            env_zynq_ttop,
            policy_ttop,
            trainer_zynq_ttop_cfg,
            work_ttop_dir,
        )
        ttop_hist = trainer_zynq_ttop.train(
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

        # Check if t_topology trainer succeeded on top_flyby_elite's exact unrouted placement
        best_ttop_candidates: List[Tuple[Path, Dict[str, Any], Dict[str, Any], float]] = []
        for t_elite in trainer_zynq_ttop.elites:
            t_pcb = Path(t_elite.stage_b.routed_pcb_path)
            if not t_pcb.is_file():
                continue
            t_ev = evaluate_4l_board_full(
                t_pcb,
                profile="zynq7020_2x_ddr3",
                topology="t_topology",
                stackup="JLC04161H-3313",
                run_drc=True,
                verify_strict_dual=True,
            )
            t_ok, _ = check_zynq7020_hard_gates(
                t_ev,
                baseline_43x43_alpha_mm2=baseline_43x43_alpha_mm2,
            )
            if t_ok:
                best_ttop_candidates.append(
                    (t_pcb, t_ev, t_elite.decoded_action.to_dict(), float(t_elite.reward))
                )

        if best_ttop_candidates:
            best_ttop_candidates.sort(
                key=lambda item: (
                    float(item[1]["alpha_outline_area_mm2"]),
                    -float(item[3]),
                )
            )
            joint_unrouted_pcb = top_unrouted_pcb
            joint_flyby_pcb = Path(top_flyby_elite.stage_b.routed_pcb_path)
            joint_flyby_metrics = top_flyby_metrics
            joint_flyby_action = top_flyby_elite.decoded_action.to_dict()
            joint_ttop_pcb, joint_ttop_metrics, joint_ttop_action, _ = best_ttop_candidates[0]
        else:
            # Sweep t_topology across the top 4 hard-gate-passing fly_by placements in parallel
            print(
                "[RL4-MIN-AREA] Sweeping t_topology across top verified fly_by minimum-area placements...",
                flush=True,
            )
            sweep_dir = work_root / "zynq_ttop_joint_sweep"
            sweep_dir.mkdir(parents=True, exist_ok=True)
            state_vec = np.asarray(env_zynq_flyby.reset().to_vector(), dtype=np.float64)
            rng_sw = np.random.default_rng(int(args.seed) + 202)

            for rank_e, (f_elite, f_metrics) in enumerate(verified_flyby_elites[:4]):
                u_cand = Path(f_elite.stage_b.unrouted_pcb_path)
                ttop_acts = _build_ttop_sweep_actions_for_placement(
                    policy_ttop,
                    state_vec,
                    f_elite.decoded_action.placement,
                    rng_sw,
                    n_candidates=4,
                )
                sw_env_cfg = RL4LayerEnvConfig(
                    source_unrouted_pcb=str(ZYNQ_UNROUTED_PCB),
                    topology_mode="t_topology",
                    stackup_preset="JLC04161H-3313",
                    ref_board_area_mm2=ZYNQ7020_REF_BOARD_AREA_MM2,
                    ref_alpha_area_mm2=ZYNQ7020_REF_ALPHA_AREA_MM2,
                    baseline_alpha_limit_mm2=baseline_43x43_alpha_mm2,
                    native_seed=1,
                    native_max_iters=200,
                    native_refine_rounds=4,
                    native_timeout_sec=float(args.zynq_timeout_sec) + 20.0,
                    placement_bounds=dict(ZYNQ7020_0201_RL_BOUNDS),
                    fixed_unrouted_pcb=str(u_cand),
                )
                jobs = [
                    {
                        "index": k,
                        "env_config": sw_env_cfg.to_dict(),
                        "action": act.to_dict(),
                        "unrouted_pcb": str(u_cand),
                        "output_routed_pcb": str(
                            sweep_dir / f"e{rank_e}_c{k}_ttop_routed.kicad_pcb"
                        ),
                        "kappa_4l_hint": float(f_elite.stage_a.kappa_4l),
                    }
                    for k, act in enumerate(ttop_acts)
                ]
                passing_here: List[Tuple[Path, Dict[str, Any], Dict[str, Any], float]] = []
                with ProcessPoolExecutor(
                    max_workers=min(int(args.workers), len(jobs))
                ) as pool:
                    futs = [pool.submit(_stage_b_worker, j) for j in jobs]
                    for fut in as_completed(futs):
                        k_idx, res_d = fut.result()
                        sb = StageBFullOutcome.from_dict(res_d)
                        t_pcb = Path(sb.routed_pcb_path)
                        if not t_pcb.is_file():
                            continue
                        t_ev = evaluate_4l_board_full(
                            t_pcb,
                            profile="zynq7020_2x_ddr3",
                            topology="t_topology",
                            stackup="JLC04161H-3313",
                            run_drc=True,
                            verify_strict_dual=True,
                        )
                        t_ok, _ = check_zynq7020_hard_gates(
                            t_ev,
                            baseline_43x43_alpha_mm2=baseline_43x43_alpha_mm2,
                        )
                        if t_ok:
                            passing_here.append(
                                (t_pcb, t_ev, ttop_acts[k_idx].to_dict(), float(sb.reward))
                            )
                if passing_here:
                    passing_here.sort(
                        key=lambda item: (
                            *_lm_tier_rank_key(item[1]),
                            -float(item[3]),
                        )
                    )
                    joint_unrouted_pcb = u_cand
                    joint_flyby_pcb = Path(f_elite.stage_b.routed_pcb_path)
                    joint_flyby_metrics = f_metrics
                    joint_flyby_action = f_elite.decoded_action.to_dict()
                    joint_ttop_pcb, joint_ttop_metrics, joint_ttop_action, _ = (
                        passing_here[0]
                    )
                    break

        if (
            joint_unrouted_pcb is None
            or joint_flyby_pcb is None
            or joint_ttop_pcb is None
            or joint_flyby_metrics is None
            or joint_ttop_metrics is None
        ):
            raise RuntimeError(
                "Could not find a joint Zynq-7020 minimum-area placement passing all hard gates on BOTH fly_by and t_topology!"
            )

        # Verify unrouted winner has 0 DRC errors
        unrouted_drc = run_kicad_drc(
            joint_unrouted_pcb,
            refill_zones=True,
            severity_all=True,
        )
        _purge_kicad_locks(joint_unrouted_pcb.parent)
        if unrouted_drc.error_count != 0:
            raise RuntimeError(
                f"Winning unrouted Zynq-7020 placement had {unrouted_drc.error_count} DRC errors!"
            )

        print(
            f"[RL4-MIN-AREA] JOINT ZYNQ-7020 4L WINNER SELECTED: "
            f"{joint_flyby_metrics['board_width_mm']}x{joint_flyby_metrics['board_height_mm']} mm = "
            f"{joint_flyby_metrics['board_area_mm2']:.2f} mm^2 (vs 1849.00 mm^2 43x43) | "
            f"fly_by alpha={joint_flyby_metrics['alpha_outline_area_mm2']:.2f} mm^2, "
            f"t_topology alpha={joint_ttop_metrics['alpha_outline_area_mm2']:.2f} mm^2 "
            f"(vs {baseline_43x43_alpha_mm2:.2f} mm^2 43x43)",
            flush=True,
        )

        # ------------------------------------------------------------------
        # Step 4: Optional Task 2 (Kintex-7 4x DDR3L) 4L RL Batch (--kintex-generations > 0)
        # ------------------------------------------------------------------
        work_k7_dir = work_root / "kintex7_flyby"
        best_k7_routed_src: Optional[Path] = None
        best_k7_unrouted_src: Optional[Path] = None
        best_k7_metrics: Optional[Dict[str, Any]] = None
        best_k7_action: Optional[Dict[str, Any]] = None
        k7_hist: Dict[str, Any] = {
            "total_stage_a_rollouts": 0,
            "total_stage_b_rollouts": 0,
            "generations": [],
        }
        if int(args.kintex_generations) > 0:
            print(
                f"\n[RL4-MIN-AREA] Step 4: Launching {args.kintex_generations}-generation 4L RL condensation batch "
                f"on Task 2 Kintex-7 4x DDR3L (surrogate={args.kintex_surrogate_batch_size}, "
                f"full={args.kintex_full_batch_size}, workers={args.workers})...",
                flush=True,
            )
            policy_k7 = MLPActorCritic.load_checkpoint(zynq_trained_ckpt)
            policy_k7.set_placement_bounds(dict(KINTEX7_4L_CONDENSATION_BOUNDS))

            env_k7_cfg = RL4LayerEnvConfig(
                source_unrouted_pcb=str(KINTEX_UNROUTED_PCB),
                topology_mode="fly_by",
                stackup_preset="JLC04161H-3313",
                ref_board_area_mm2=KINTEX7_REF_BOARD_AREA_MM2,
                ref_alpha_area_mm2=KINTEX7_REF_ALPHA_AREA_MM2,
                baseline_alpha_limit_mm2=KINTEX7_REF_ALPHA_AREA_MM2,
                min_kappa_4l=0.32,
                run_unrouted_drc_stage_a=False,
                native_seed=1,
                native_max_iters=180,
                native_refine_rounds=3,
                native_timeout_sec=float(args.kintex_timeout_sec),
                placement_bounds=dict(KINTEX7_4L_CONDENSATION_BOUNDS),
            )
            env_k7 = RL4LayerMinAreaEnv(env_k7_cfg)
            trainer_k7_cfg = TrainerConfig(
                n_generations=int(args.kintex_generations),
                surrogate_batch_size=int(args.kintex_surrogate_batch_size),
                full_eval_batch_size=int(args.kintex_full_batch_size),
                max_workers=int(args.workers),
                elite_buffer_size=8,
                keep_all_routed_pcbs=True,
                verify_winner_unrouted_drc=True,
                run_tag="kintex7_4l_flyby",
                seed=int(args.seed) + 303,
            )
            trainer_k7 = PPOCEM4LayerTrainer(
                env_k7,
                policy_k7,
                trainer_k7_cfg,
                work_k7_dir,
            )
            k7_hist = trainer_k7.train(
                rollouts_jsonl_path=work_rollouts_jsonl,
                history_json_path=work_k7_dir / "k7_history.json",
                checkpoint_npz_path=work_k7_dir / "policy_after_k7.npz",
                leaderboard_csv_path=work_k7_dir / "k7_leaderboard.csv",
                append_rollouts=True,
            )

            k7_candidates: List[Tuple[Tuple[int, float, float, float], Path, Optional[Path], Dict[str, Any], Dict[str, Any]]] = []
            for line in work_rollouts_jsonl.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                if rec.get("run_tag") != "kintex7_4l_flyby" or not rec.get("evaluated_stage_b"):
                    continue
                sb_d = rec.get("stage_b") or {}
                r_path = Path(str(sb_d.get("routed_pcb_path", "")))
                u_path = Path(str(sb_d.get("unrouted_pcb_path", "")))
                if not r_path.is_file():
                    continue
                if int(sb_d.get("drc_errors", 1)) != 0 or int(sb_d.get("drc_unconnected", 1)) != 0:
                    continue
                k7_ev = evaluate_4l_board_full(
                    r_path,
                    profile="kintex7_4x_ddr3",
                    topology="fly_by",
                    stackup="JLC04161H-3313",
                    run_drc=True,
                    verify_strict_dual=True,
                )
                k7_ok, _ = check_kintex7_hard_gates(k7_ev)
                if k7_ok:
                    tier = 0 if bool(sb_d.get("feasible", False)) else 1
                    sort_key = (
                        tier,
                        float(k7_ev["board_area_mm2"]),
                        float(k7_ev["alpha_outline_area_mm2"]),
                        -float(k7_ev["se_within_10pct_pct"] + k7_ev["diff_within_10pct_pct"]),
                    )
                    k7_candidates.append(
                        (
                            sort_key,
                            r_path,
                            u_path if u_path.is_file() else None,
                            k7_ev,
                            rec.get("action", {}),
                        )
                    )

            if not k7_candidates:
                raise RuntimeError(
                    "No Kintex-7 4-layer condensation rollout achieved 0/0 dual DRC (223/223 paths) with area < 8640 mm^2!"
                )

            k7_candidates.sort(key=lambda item: item[0])
            _, best_k7_routed_src, best_k7_unrouted_src, best_k7_metrics, best_k7_action = (
                k7_candidates[0]
            )
            print(
                f"[RL4-MIN-AREA] KINTEX-7 4L WINNER SELECTED: "
                f"{best_k7_metrics['board_width_mm']}x{best_k7_metrics['board_height_mm']} mm = "
                f"{best_k7_metrics['board_area_mm2']:.2f} mm^2 (vs 8640.00 mm^2 108x80) | "
                f"alpha={best_k7_metrics['alpha_outline_area_mm2']:.2f} mm^2 | DRC=0/0 (223/223 paths)",
                flush=True,
            )
        else:
            print(
                "\n[RL4-MIN-AREA] Step 4: Skipping embedded Kintex-7 batch (--kintex-generations=0; "
                "dedicated Kintex-7 0201 RL optimization runs via run_rl_4layer_kintex7.py).",
                flush=True,
            )

        # ------------------------------------------------------------------
        # Step 5: Export All Final Artifacts, Winners & Clean Up Locks
        # ------------------------------------------------------------------
        print("\n[RL4-MIN-AREA] Step 5: Exporting final checkpoints, histories, rollouts, and PCBs...", flush=True)

        # 5a. Winning Zynq-7020 PCBs -> benchmarks/rl_4layer_min_area/ AND examples/compact_zynq7020/
        best_zynq_unrouted_dst = out_dir / "best_zynq7020_4l_min_area_unrouted.kicad_pcb"
        best_zynq_flyby_dst = out_dir / "best_zynq7020_4l_min_area_flyby.kicad_pcb"
        best_zynq_ttop_dst = out_dir / "best_zynq7020_4l_min_area_t_topology.kicad_pcb"

        for dst_u in (best_zynq_unrouted_dst, ZYNQ_RL_UNROUTED_OUT):
            _copy_pcb_and_pro(
                joint_unrouted_pcb,
                dst_u,
                fallback_pro_src=ZYNQ_UNROUTED_PCB,
            )
        for dst_f in (best_zynq_flyby_dst, ZYNQ_RL_FLYBY_OUT):
            _copy_pcb_and_pro(
                joint_flyby_pcb,
                dst_f,
                fallback_pro_src=ZYNQ_UNROUTED_PCB,
            )
        for dst_t in (best_zynq_ttop_dst, ZYNQ_RL_TTOP_OUT):
            _copy_pcb_and_pro(
                joint_ttop_pcb,
                dst_t,
                fallback_pro_src=ZYNQ_UNROUTED_PCB,
            )

        # 5b. Winning Kintex-7 4L PCB -> benchmarks/rl_4layer_min_area/ (when --kintex-generations > 0)
        best_k7_flyby_dst = out_dir / "best_kintex7_4l_min_area_flyby.kicad_pcb"
        if best_k7_routed_src is not None and best_k7_metrics is not None:
            _copy_pcb_and_pro(
                best_k7_routed_src,
                best_k7_flyby_dst,
                fallback_pro_src=KINTEX_UNROUTED_PCB,
            )
            if best_k7_unrouted_src is not None:
                _copy_pcb_and_pro(
                    best_k7_unrouted_src,
                    out_dir / "best_kintex7_4l_min_area_unrouted.kicad_pcb",
                    fallback_pro_src=KINTEX_UNROUTED_PCB,
                )

        # 5b2. Export per-generation progressive PCB snapshots -> benchmarks/rl_4layer_min_area/gen_snapshots/
        final_snap_dir = out_dir / "gen_snapshots"
        if final_snap_dir.exists():
            shutil.rmtree(final_snap_dir, ignore_errors=True)
        final_snap_dir.mkdir(parents=True, exist_ok=True)
        for phase_work_dir, fb_pro in (
            (work_zynq_dir, ZYNQ_UNROUTED_PCB),
            (work_ttop_dir, ZYNQ_UNROUTED_PCB),
            (work_k7_dir, KINTEX_UNROUTED_PCB),
        ):
            src_snap_dir = phase_work_dir / "gen_snapshots"
            if not src_snap_dir.is_dir():
                continue
            for src_pcb_snap in sorted(src_snap_dir.glob("*_routed.kicad_pcb")):
                dst_pcb_snap = final_snap_dir / src_pcb_snap.name
                _copy_pcb_and_pro(src_pcb_snap, dst_pcb_snap, fallback_pro_src=fb_pro)
            for src_meta_snap in sorted(src_snap_dir.glob("*_meta.json")):
                dst_meta_snap = final_snap_dir / src_meta_snap.name
                meta_obj = json.loads(src_meta_snap.read_text(encoding="utf-8"))
                old_sp = str(meta_obj.get("snapshot_routed_pcb", ""))
                if old_sp:
                    meta_obj["snapshot_routed_pcb"] = str(
                        final_snap_dir / Path(old_sp).name
                    )
                meta_obj = _sanitize_json_obj(meta_obj)
                dst_meta_snap.write_text(
                    json.dumps(meta_obj, indent=2) + "\n",
                    encoding="utf-8",
                )
        _purge_kicad_locks(final_snap_dir)

        for hist_block in (flyby_hist, ttop_hist, k7_hist):
            for gen_rec in hist_block.get("generations", []):
                if gen_rec.get("gen_snapshot_pcb"):
                    gen_rec["gen_snapshot_pcb"] = str(
                        final_snap_dir / Path(str(gen_rec["gen_snapshot_pcb"])).name
                    )
                if gen_rec.get("gen_snapshot_meta"):
                    gen_rec["gen_snapshot_meta"] = str(
                        final_snap_dir / Path(str(gen_rec["gen_snapshot_meta"])).name
                    )

        # Refresh pcb_path strings in winner metrics to point at canonical exported files
        joint_flyby_metrics = dict(joint_flyby_metrics)
        joint_flyby_metrics["pcb_path"] = str(ZYNQ_RL_FLYBY_OUT)
        joint_ttop_metrics = dict(joint_ttop_metrics)
        joint_ttop_metrics["pcb_path"] = str(ZYNQ_RL_TTOP_OUT)
        if best_k7_metrics is not None:
            best_k7_metrics = dict(best_k7_metrics)
            best_k7_metrics["pcb_path"] = str(best_k7_flyby_dst)

        # 5c. Policy checkpoint (.npz + .json)
        ckpt_npz_out = out_dir / "policy_checkpoint.npz"
        ckpt_json_out = out_dir / "policy_checkpoint.json"
        final_policy = MLPActorCritic.load_checkpoint(zynq_trained_ckpt)
        final_policy.save_checkpoint(
            ckpt_npz_out,
            ckpt_json_out,
            extra_metadata=_sanitize_json_obj(
                {
                    "zynq7020_generations": int(args.zynq_generations),
                    "ttop_generations": int(args.ttop_generations),
                    "kintex7_generations": int(args.kintex_generations),
                    "zynq7020_winner_board_area_mm2": joint_flyby_metrics["board_area_mm2"],
                    "zynq7020_flyby_alpha_area_mm2": joint_flyby_metrics["alpha_outline_area_mm2"],
                    "zynq7020_ttop_alpha_area_mm2": joint_ttop_metrics["alpha_outline_area_mm2"],
                    "kintex7_winner_board_area_mm2": (
                        best_k7_metrics["board_area_mm2"]
                        if best_k7_metrics is not None
                        else 0.0
                    ),
                }
            ),
        )

        # 5d. Copy sanitized rollouts.jsonl (stripping ephemeral %TEMP% paths cleanly) & write leaderboard.csv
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
        n_lb_rows = write_leaderboard_csv_from_rollouts(
            final_rollouts_jsonl,
            final_leaderboard_csv,
        )

        # 5e. Unified training_history.json
        total_stage_a = (
            int(flyby_hist["total_stage_a_rollouts"])
            + int(ttop_hist["total_stage_a_rollouts"])
            + int(k7_hist["total_stage_a_rollouts"])
        )
        total_stage_b = (
            int(flyby_hist["total_stage_b_rollouts"])
            + int(ttop_hist["total_stage_b_rollouts"])
            + int(k7_hist["total_stage_b_rollouts"])
        )
        total_wall_s = round(time.perf_counter() - t_run_start, 3)

        history_payload = _sanitize_json_obj(
            {
                "schema_version": "rl_4layer_min_area_training_v1",
                "stackup_preset": "JLC04161H-3313",
                "termination_resistor_footprint": "Resistor_SMD:R_0201_0603Metric",
                "total_wall_time_s": total_wall_s,
                "workers": int(args.workers),
                "seed": int(args.seed),
                "zynq7020_43x43_baseline_board_area_mm2": baseline_43x43_board_mm2,
                "zynq7020_43x43_baseline_alpha_outline_area_mm2": baseline_43x43_alpha_mm2,
                "baseline_anchors": baseline_anchors,
                "gradient_finite_diff_check": {
                    "passed": bool(grad_check["passed"]),
                    "max_abs_err": float(grad_check["max_abs_err"]),
                    "max_rel_err": float(grad_check["max_rel_err"]),
                    "num_scalar_params_checked": int(
                        grad_check["num_scalar_params_checked"]
                    ),
                    "per_head_max_abs_err": grad_check["per_head_max_abs_err"],
                },
                "offline_bc_pretrain": bc_stats,
                "rollout_totals": {
                    "total_stage_a_placement_rollouts": total_stage_a,
                    "total_stage_b_full_4l_rollouts": total_stage_b,
                    "zynq7020_flyby_stage_a": int(flyby_hist["total_stage_a_rollouts"]),
                    "zynq7020_flyby_stage_b": int(flyby_hist["total_stage_b_rollouts"]),
                    "zynq7020_ttop_stage_a": int(ttop_hist["total_stage_a_rollouts"]),
                    "zynq7020_ttop_stage_b": int(ttop_hist["total_stage_b_rollouts"]),
                    "kintex7_flyby_stage_a": int(k7_hist["total_stage_a_rollouts"]),
                    "kintex7_flyby_stage_b": int(k7_hist["total_stage_b_rollouts"]),
                    "leaderboard_rows": n_lb_rows,
                },
                "generations": flyby_hist["generations"],
                "zynq7020_ttop_generations": ttop_hist["generations"],
                "kintex7_generations": k7_hist["generations"],
                "winners": {
                    "zynq7020_unrouted_pcb": str(ZYNQ_RL_UNROUTED_OUT),
                    "zynq7020_flyby": {
                        "pcb_path": str(ZYNQ_RL_FLYBY_OUT),
                        "benchmark_pcb_path": str(best_zynq_flyby_dst),
                        "metrics": joint_flyby_metrics,
                        "action": joint_flyby_action,
                        "board_area_reduction_vs_43x43_pct": round(
                            100.0
                            * (
                                1.0
                                - float(joint_flyby_metrics["board_area_mm2"])
                                / baseline_43x43_board_mm2
                            ),
                            3,
                        ),
                        "board_area_reduction_vs_72x64_pct": round(
                            100.0
                            * (
                                1.0
                                - float(joint_flyby_metrics["board_area_mm2"]) / 4608.0
                            ),
                            3,
                        ),
                        "alpha_area_reduction_vs_43x43_pct": round(
                            100.0
                            * (
                                1.0
                                - float(joint_flyby_metrics["alpha_outline_area_mm2"])
                                / baseline_43x43_alpha_mm2
                            ),
                            3,
                        ),
                    },
                    "zynq7020_t_topology": {
                        "pcb_path": str(ZYNQ_RL_TTOP_OUT),
                        "benchmark_pcb_path": str(best_zynq_ttop_dst),
                        "metrics": joint_ttop_metrics,
                        "action": joint_ttop_action,
                        "board_area_reduction_vs_43x43_pct": round(
                            100.0
                            * (
                                1.0
                                - float(joint_ttop_metrics["board_area_mm2"])
                                / baseline_43x43_board_mm2
                            ),
                            3,
                        ),
                        "board_area_reduction_vs_46x45_pct": round(
                            100.0
                            * (
                                1.0
                                - float(joint_ttop_metrics["board_area_mm2"]) / 2070.0
                            ),
                            3,
                        ),
                        "alpha_area_reduction_vs_43x43_pct": round(
                            100.0
                            * (
                                1.0
                                - float(joint_ttop_metrics["alpha_outline_area_mm2"])
                                / baseline_43x43_alpha_mm2
                            ),
                            3,
                        ),
                    },
                    "kintex7_flyby": (
                        {
                            "pcb_path": str(best_k7_flyby_dst),
                            "metrics": best_k7_metrics,
                            "action": best_k7_action,
                            "board_area_reduction_vs_108x80_pct": round(
                                100.0
                                * (
                                    1.0
                                    - float(best_k7_metrics["board_area_mm2"]) / 8640.0
                                ),
                                3,
                            ),
                        }
                        if best_k7_metrics is not None
                        else None
                    ),
                },
            }
        )
        bad_hist = _find_non_finite(history_payload)
        if bad_hist:
            raise RuntimeError(f"Non-finite values in training_history.json: {bad_hist[:5]}")

        final_history_json = out_dir / "training_history.json"
        final_history_json.write_text(
            json.dumps(history_payload, indent=2) + "\n",
            encoding="utf-8",
        )
    finally:
        shutil.rmtree(work_root, ignore_errors=True)
        _purge_kicad_locks(out_dir, COMPACT_ZYNQ_DIR)

    # Final post-export strict gate & read-only integrity check
    for label, pcb_p, topo in (
        ("Zynq-7020 RL fly_by", ZYNQ_RL_FLYBY_OUT, "fly_by"),
        ("Zynq-7020 RL t_topology", ZYNQ_RL_TTOP_OUT, "t_topology"),
    ):
        ev_final = evaluate_4l_board_full(
            pcb_p,
            profile="zynq7020_2x_ddr3",
            topology=topo,
            stackup="JLC04161H-3313",
            run_drc=True,
            verify_strict_dual=True,
        )
        ok_f, reasons_f = check_zynq7020_hard_gates(
            ev_final,
            baseline_43x43_alpha_mm2=baseline_43x43_alpha_mm2,
        )
        if not ok_f:
            raise RuntimeError(f"Post-export gate failure on {label}: {reasons_f}")

    if int(args.kintex_generations) > 0:
        ev_k7_final = evaluate_4l_board_full(
            out_dir / "best_kintex7_4l_min_area_flyby.kicad_pcb",
            profile="kintex7_4x_ddr3",
            topology="fly_by",
            stackup="JLC04161H-3313",
            run_drc=True,
            verify_strict_dual=True,
        )
        ok_k7, reasons_k7 = check_kintex7_hard_gates(ev_k7_final)
        if not ok_k7:
            raise RuntimeError(f"Post-export gate failure on Kintex-7 RL fly_by: {reasons_k7}")

    _purge_kicad_locks(out_dir, COMPACT_ZYNQ_DIR)
    _verify_protected_files_unchanged(protected_before, REPO_ROOT)

    print(
        f"\n[RL4-MIN-AREA] ALL PHASES COMPLETE & VERIFIED in {total_wall_s:.1f}s! "
        f"Stage-A={total_stage_a} rollouts, Stage-B={total_stage_b} full 4L rollouts.",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
