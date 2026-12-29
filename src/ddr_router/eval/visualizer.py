"""Dark-theme publication-quality visualization suite for the DDR PCB evaluation engine.

Generates four high-DPI dark-theme analytical and geometric figures:
  1. ``task1_zynq7020_dashboard.png`` — All 20 Zynq-7020 boards compared across
     Placement Density, Routing Density (concave alpha-outline area & wirelength density),
     HS Vias, EM-velocity Skew (SK-1/SK-2/SK-4), 2D EM Crosstalk (NEXT/FEXT mV & % swing),
     2D Laplace Impedance (% within ±10%), Composite Score, and KiCad 10 DRC status.
  2. ``task2_kintex7_dashboard.png`` — All 21 Kintex-7 boards across the same metric
     families plus bottom trend panels highlighting the 108×80 → 58×55 (-63.1% area)
     compaction sweep monotonicity vs Hybrid XP multi-topology routing.
  3. ``task2_density_vs_em_pareto.png`` — 2×2 multi-objective scatter & 2D Pareto
     frontier dashboard comparing Placement & Routing Density against 2D EM Crosstalk
     and EM-velocity Skew (marker size = HS vias, color = tier, gold halo = Pareto-optimal),
     with deterministic bounding-box collision avoidance for zero overlapping labels.
  4. ``routing_area_outlines_gallery.png`` — 2×3 side-by-side whole-routing-area PCB
     geometry gallery overlaying ``Edge.Cuts``, component courtyards, HS copper silhouette,
     AABB (dashed), convex hull (dot-dash), and concave alpha-outline polygon (solid bright)
     across representative boards from both Task 1 (Zynq-7020) and Task 2 (Kintex-7).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection, PatchCollection
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch, Polygon as MplPolygon
from shapely.geometry import MultiPolygon, Point, Polygon
from shapely.ops import unary_union

from ..io.kicad_reader import read_kicad_pcb
from ..model.board import BoardModel
from ..verify.renderer import classify_ddr_signal_group
from .types import BoardEvaluationResult, OutlinePolygon

# ---------------------------------------------------------------------------
# Unified Dark Theme Palette (aligned with em_solver.py & verify/renderer.py)
# ---------------------------------------------------------------------------

BG_COLOR = "#0d1117"
PANEL_COLOR = "#161b22"
PANEL_ALT_COLOR = "#1c222b"
PCB_SUBSTRATE = "#11161d"
BORDER_COLOR = "#30363d"
GRID_COLOR = "#21262d"
TEXT_PRIMARY = "#e6edf3"
TEXT_MUTED = "#8b949e"

ACCENT_BLUE = "#58a6ff"
ACCENT_CYAN = "#00f5ff"
ACCENT_TEAL = "#2dd4bf"
ACCENT_GREEN = "#3fb950"
ACCENT_GOLD = "#fbbf24"
ACCENT_ORANGE = "#f0883e"
ACCENT_PURPLE = "#bc8cff"
ACCENT_PINK = "#f778ba"
ACCENT_RED = "#ff7b72"

TIER_STYLES: Dict[str, Tuple[str, str, int]] = {
    # tier_key -> (hex_color, display_label, sort_rank)
    "xp": (ACCENT_BLUE, "Hybrid XP", 0),
    "baseline_codex": (ACCENT_PURPLE, "Codex (72×64)", 1),
    "baseline_codex_108x80": (ACCENT_PURPLE, "Codex (108×80)", 1),
    "baseline_codex_compact": (ACCENT_TEAL, "Codex Compact Sweep", 2),
    "baseline_codex_compact_58x55": (ACCENT_GREEN, "Codex Ultra-Compact 58×55", 3),
    "manual_baseline": (ACCENT_GOLD, "Manual Baseline", 4),
    "legacy_v1_matched": (ACCENT_ORANGE, "Legacy v1 (Matched)", 5),
    "legacy_v1_orig": (ACCENT_RED, "Legacy v1 (Orig)", 6),
    "adhoc": ("#94a3b8", "Ad-hoc Board", 7),
}

DEFAULT_GALLERY_BOARD_IDS: Tuple[str, ...] = (
    "zynq_baseline",
    "zynq_codex_flyby_tuned",
    "zynq_xp_flyby",
    "kintex7_xp_flyby",
    "kintex7_codex_108x80_guided_tuned",
    "kintex7_compact_58x55_guided_tuned",
)

_DARK_RC: Dict[str, Any] = {
    "figure.facecolor": BG_COLOR,
    "axes.facecolor": PANEL_COLOR,
    "axes.edgecolor": BORDER_COLOR,
    "axes.labelcolor": TEXT_PRIMARY,
    "axes.titlecolor": TEXT_PRIMARY,
    "xtick.color": TEXT_MUTED,
    "ytick.color": TEXT_PRIMARY,
    "text.color": TEXT_PRIMARY,
    "grid.color": GRID_COLOR,
    "grid.alpha": 0.75,
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Segoe UI", "Arial"],
    "font.size": 8.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
}


# ---------------------------------------------------------------------------
# Data Loading & Formatting Helpers
# ---------------------------------------------------------------------------


def _coerce_results(
    results: Sequence[Union[BoardEvaluationResult, Mapping[str, Any]]],
) -> List[BoardEvaluationResult]:
    out: List[BoardEvaluationResult] = []
    for item in results:
        if isinstance(item, BoardEvaluationResult):
            out.append(item)
        elif isinstance(item, Mapping):
            out.append(BoardEvaluationResult.from_dict(dict(item)))
        else:
            raise TypeError(f"Unsupported result element type: {type(item)!r}")
    return out


def load_evaluation_results(
    *json_paths: Union[str, Path],
) -> List[BoardEvaluationResult]:
    """Load and deduplicate ``BoardEvaluationResult`` records from JSON files."""
    seen: Dict[str, BoardEvaluationResult] = {}
    order: List[str] = []
    for jp in json_paths:
        p = Path(jp)
        payload = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(payload, list):
            raw_list = payload
        elif isinstance(payload, dict):
            raw_list = (
                payload.get("results")
                or payload.get("boards")
                or payload.get("evaluations")
                or []
            )
        else:
            raise ValueError(f"Unexpected JSON structure in {p}")
        for entry in raw_list:
            res = BoardEvaluationResult.from_dict(entry)
            bid = res.spec.board_id
            if bid not in seen:
                order.append(bid)
            seen[bid] = res
    return [seen[bid] for bid in order]


def _tier_color(tier: str) -> str:
    return TIER_STYLES.get(tier, ("#94a3b8", tier, 9))[0]


def _tier_label(tier: str) -> str:
    return TIER_STYLES.get(tier, ("#94a3b8", tier, 9))[1]


def _short_board_label(res: BoardEvaluationResult, *, include_star: bool = True) -> str:
    """Create a concise, unambiguous human-readable row/point label for a board."""
    bid = res.spec.board_id
    for prefix in ("zynq_", "kintex7_"):
        if bid.startswith(prefix):
            bid = bid[len(prefix) :]
            break
    bid = (
        bid.replace("xp_", "xp_")
        .replace("codex_108x80_", "codex_108_")
        .replace("compact_", "")
        .replace("_routed", "_rtd")
        .replace("t_topology", "t_topo")
        .replace("daisy_chain", "daisy")
    )
    if res.spec.stackup == "JLC04161H-7628" and "7628" not in bid:
        bid = f"{bid} [7628]"
    star = "★ " if (include_star and res.pareto_optimal) else ""
    return f"{star}{bid}"


def _sort_task1_boards(results: Sequence[BoardEvaluationResult]) -> List[BoardEvaluationResult]:
    """Order Task 1 boards by tier family then descending composite score."""
    return sorted(
        results,
        key=lambda r: (
            TIER_STYLES.get(r.spec.tier, ("", "", 9))[2],
            -r.composite_score_100,
            r.spec.board_id,
        ),
    )


def _sort_task2_boards(results: Sequence[BoardEvaluationResult]) -> List[BoardEvaluationResult]:
    """Order Task 2 boards cleanly: 108x80 XP -> 108x80 Codex -> Compact sweep -> 58x55."""
    tier_order = {
        "xp": 0,
        "baseline_codex_108x80": 1,
        "baseline_codex_compact": 2,
        "baseline_codex_compact_58x55": 3,
    }
    return sorted(
        results,
        key=lambda r: (
            tier_order.get(r.spec.tier, 8),
            -r.placement_density.board_area_mm2
            if r.spec.tier == "baseline_codex_compact"
            else 0.0,
            -r.composite_score_100,
            r.spec.board_id,
        ),
    )


# ---------------------------------------------------------------------------
# Shared 7-Column Horizontal Multi-Metric Matrix Renderer
# ---------------------------------------------------------------------------


def _eff_skew_mm(rq: Any) -> Tuple[float, float, float]:
    """Return (sk1_diff_mm, sk2_byte_mm, acc_ck_mm) using pure-trace uncontrolled-via lengths."""
    s1 = abs(float(getattr(rq, "sk1_worst_diff_pair_mm", 0.0)))
    if s1 <= 0.0 and abs(float(rq.sk1_worst_diff_pair_ps)) > 0.0:
        s1 = abs(float(rq.sk1_worst_diff_pair_ps)) / 6.0
    s2 = abs(float(getattr(rq, "sk2_worst_byte_dq_dqs_mm", 0.0)))
    if s2 <= 0.0 and abs(float(rq.sk2_worst_byte_dq_dqs_ps)) > 0.0:
        s2 = abs(float(rq.sk2_worst_byte_dq_dqs_ps)) / 6.0
    s3 = abs(float(getattr(rq, "acc_ck_worst_mm", 0.0)))
    if s3 <= 0.0 and abs(float(rq.sk4_worst_acc_ck_ps)) > 0.0:
        s3 = abs(float(rq.sk4_worst_acc_ck_ps)) / 6.0
    return s1, s2, s3


def _render_7col_board_matrix(
    axes: Sequence[plt.Axes],
    boards: Sequence[BoardEvaluationResult],
    *,
    task_tag: str,
) -> None:
    """Populate a 7-column shared-Y horizontal bar matrix with zero overlapping labels.

    Columns:
      0: Placement Density (% board & hull marker)
      1: Routing Density (Alpha-outline area mm² & Wirelength/Alpha mm/mm²)
      2: HS Vias & Uncontrolled-Via Parity (Total HS vias | Δv Diff/Byte/ACC)
      3: Trace-Length Skew ΔL (mm, 0.0 mm/via) vs UG933/UG586/JEDEC thresholds
      4: 2D EM Crosstalk (Multi-agg NEXT & FEXT mV + dual % DDR3L swing axis)
      5: 2D Laplace Impedance (% length within ±10% target, SE & Diff markers)
      6: Composite Score (0..100), KiCad 10 DRC & Memory Spec Verdict
    """
    n = len(boards)
    ys = np.arange(n, dtype=float)
    colors = [_tier_color(b.spec.tier) for b in boards]
    row_labels = [_short_board_label(b, include_star=True) for b in boards]

    # Alternating row shading + tier divider lines across all 7 columns
    tier_breaks: List[float] = []
    for idx in range(1, n):
        if boards[idx].spec.tier != boards[idx - 1].spec.tier:
            tier_breaks.append(idx - 0.5)

    for col_idx, ax in enumerate(axes):
        ax.set_ylim(n - 0.45, -0.55)  # top-to-bottom row ordering
        for i in range(n):
            if i % 2 == 1:
                ax.axhspan(i - 0.48, i + 0.48, color=PANEL_ALT_COLOR, alpha=0.55, zorder=0)
        for brk in tier_breaks:
            ax.axhline(brk, color="#3b434d", lw=0.9, ls="--", alpha=0.85, zorder=1)
        ax.grid(axis="x", linestyle=":", linewidth=0.65, color=GRID_COLOR, zorder=0)
        ax.set_axisbelow(True)
        if col_idx == 0:
            ax.set_yticks(ys)
            ax.set_yticklabels(row_labels, fontsize=8.4, fontweight="normal")
            for tick_lbl, b in zip(ax.get_yticklabels(), boards):
                if b.pareto_optimal:
                    tick_lbl.set_color(ACCENT_GOLD)
                    tick_lbl.set_fontweight("bold")
                else:
                    tick_lbl.set_color(TEXT_PRIMARY)
        else:
            ax.set_yticks(ys)
            ax.set_yticklabels([])
            ax.tick_params(axis="y", length=0)

    label_fs = 7.2 if n >= 18 else 7.9

    # --- Column 0: Placement Density ---
    ax0 = axes[0]
    pd_board = np.array([b.placement_density.board_placement_density_pct for b in boards])
    pd_hull = np.array([b.placement_density.placement_hull_density_pct for b in boards])
    ax0.barh(ys, pd_board, height=0.60, color=colors, alpha=0.86, edgecolor="#0d1117", lw=0.5, zorder=3)
    ax0.scatter(
        pd_hull,
        ys,
        s=24,
        marker="D",
        color=ACCENT_GOLD,
        edgecolors="#0d1117",
        linewidths=0.6,
        zorder=5,
        label="Hull %",
    )
    max_pd = max(float(np.max(np.maximum(pd_board, pd_hull))) if n else 50.0, 25.0)
    ax0.set_xlim(0.0, max_pd * 1.54)
    for i, (bv, hv) in enumerate(zip(pd_board, pd_hull)):
        anchor = max(bv, hv)
        ax0.text(
            anchor + max_pd * 0.025,
            ys[i],
            f"{bv:.1f}% (H:{hv:.0f}%)",
            va="center",
            ha="left",
            fontsize=label_fs,
            color=TEXT_PRIMARY,
        )
    ax0.set_title("1. Placement Density\n(Board % bar | ◆ Hull %)", fontsize=8.8, fontweight="bold", pad=8)
    ax0.set_xlabel("Courtyard Density (%)", fontsize=7.8)

    # --- Column 1: Routing Density (Alpha Outline Area & WL/Alpha Density) ---
    ax1 = axes[1]
    alpha_area = np.array([b.routing_density.routing_alpha_area_mm2 for b in boards])
    wl_alpha = np.array([b.routing_density.wirelength_per_alpha_area_mm_per_mm2 for b in boards])
    ax1.barh(
        ys,
        alpha_area,
        height=0.60,
        color=colors,
        alpha=0.82,
        edgecolor="#0d1117",
        lw=0.5,
        zorder=3,
    )
    max_aa = max(float(np.max(alpha_area)) if n else 1000.0, 100.0)
    ax1.set_xlim(0.0, max_aa * 1.58)
    for i, (aa, wld) in enumerate(zip(alpha_area, wl_alpha)):
        ax1.text(
            aa + max_aa * 0.025,
            ys[i],
            f"{aa:.0f} mm² | {wld:.2f}/mm",
            va="center",
            ha="left",
            fontsize=label_fs,
            color=TEXT_PRIMARY,
        )
    ax1.set_title("2. Routing Alpha Area\n& Wirelength Density", fontsize=8.8, fontweight="bold", pad=8)
    ax1.set_xlabel("Concave Alpha Area (mm²)", fontsize=7.8)

    # --- Column 2: HS Vias & Uncontrolled-Via Parity (Δvias) ---
    ax2 = axes[2]
    vias = np.array([float(b.routing_quality.total_hs_vias) for b in boards])
    ax2.barh(ys, vias, height=0.60, color=colors, alpha=0.84, edgecolor="#0d1117", lw=0.5, zorder=3)
    max_vias_x = max(float(np.max(vias)) if n else 100.0, 50.0)
    ax2.set_xlim(0.0, max_vias_x * 1.66)
    for i, b in enumerate(boards):
        rq = b.routing_quality
        v_tot = int(round(vias[i]))
        dv1 = int(getattr(rq, "sk1_worst_via_diff", 0))
        dv2 = int(getattr(rq, "sk2_worst_via_diff", 0))
        dv3 = int(getattr(rq, "acc_ck_worst_via_diff", 0))
        in_tag = " In2!" if rq.inner_plane_hs_mm > 1.0 else ""
        if rq.inner_plane_hs_mm > 1.0:
            txt_col = ACCENT_GOLD
        elif dv1 == 0 and dv2 == 0 and rq.byte_via_cap_2_pass:
            txt_col = ACCENT_GREEN
        else:
            txt_col = TEXT_PRIMARY
        ax2.text(
            vias[i] + max_vias_x * 0.025,
            ys[i],
            f"{v_tot} | Δv:{dv1}/{dv2}/{dv3}{in_tag}",
            va="center",
            ha="left",
            fontsize=label_fs - 0.15,
            color=txt_col,
        )
    ax2.set_title("3. HS Vias & ΔVias\n(Tot | Δv Diff/Byte/ACC)", fontsize=8.8, fontweight="bold", pad=8)
    ax2.set_xlabel("Total HS Vias (0.0 mm/via)", fontsize=7.8)

    # --- Column 3: Pure-Trace Skew ΔL (mm, 0.0 mm/via) vs UG933/UG586/JEDEC ---
    ax3 = axes[3]
    sk_tuples = [_eff_skew_mm(b.routing_quality) for b in boards]
    sk1_mm = np.array([t[0] for t in sk_tuples])
    sk2_mm = np.array([t[1] for t in sk_tuples])
    acc_mm = np.array([t[2] for t in sk_tuples])

    ax3.set_xscale("symlog", linthresh=2.0, linscale=0.95)
    ax3.barh(ys - 0.23, sk1_mm, height=0.21, color=ACCENT_CYAN, alpha=0.92, zorder=3, label="SPEC-1 Diff")
    ax3.barh(ys, sk2_mm, height=0.21, color=ACCENT_GOLD, alpha=0.88, zorder=3, label="SPEC-2 Byte")
    ax3.barh(ys + 0.23, acc_mm, height=0.21, color=ACCENT_PURPLE, alpha=0.88, zorder=3, label="SPEC-3 ACC")
    # UG933 / UG586 / JEDEC specification lines in mm
    ax3.axvline(0.25, color=ACCENT_CYAN, lw=0.9, ls="--", alpha=0.78)
    ax3.axvline(1.65, color=ACCENT_GOLD, lw=0.9, ls="--", alpha=0.82)
    ax3.axvline(20.0, color=ACCENT_PURPLE, lw=0.9, ls=":", alpha=0.78)

    max_sk_mm = max(float(np.max(np.maximum(np.maximum(sk1_mm, sk2_mm), acc_mm))) if n else 25.0, 6.0)
    ax3.set_xlim(0.0, max_sk_mm * 13.5)
    ax3.set_xticks([0, 0.25, 1.65, 4.13, 20, 80])
    ax3.set_xticklabels(["0", ".25", "1.65", "4.1", "20", "80"], fontsize=7.2)
    for i, (s1, s2, s3) in enumerate(zip(sk1_mm, sk2_mm, acc_mm)):
        rmax = max(s1, s2, s3)
        x_txt = rmax * 1.15 if rmax >= 1.8 else rmax + 0.22
        rq = boards[i].routing_quality
        if rq.meets_ug933_ug586_strict_spec:
            scol = ACCENT_GREEN
        elif rq.meets_jedec_ddr3l_1066_window:
            scol = ACCENT_TEAL
        else:
            scol = TEXT_PRIMARY
        ax3.text(
            x_txt,
            ys[i],
            f"{s1:.2f}/{s2:.1f}/{s3:.1f}mm",
            va="center",
            ha="left",
            fontsize=label_fs - 0.2,
            color=scol,
        )
    ax3.set_title("4. Trace Skew ΔL (0mm/via)\n(Diff .25 | Byte 1.65 | ACC 20)", fontsize=8.7, fontweight="bold", pad=8)
    ax3.set_xlabel("Pure-Trace Skew ΔL (mm, symlog)", fontsize=7.8)

    # --- Column 4: 2D EM Crosstalk (Multi-Agg NEXT & FEXT mV & % Swing) ---
    ax4 = axes[4]
    next_mv = np.array([b.em_crosstalk_impedance.worst_victim_multi_next_mv for b in boards])
    fext_mv = np.array([b.em_crosstalk_impedance.worst_victim_multi_fext_mv for b in boards])
    pair_mv = np.array([b.em_crosstalk_impedance.worst_pair_next_mv for b in boards])
    next_pct = np.array([b.em_crosstalk_impedance.worst_victim_multi_next_pct for b in boards])

    ax4.barh(ys - 0.17, next_mv, height=0.30, color=ACCENT_RED, alpha=0.88, zorder=3, label="Multi NEXT")
    ax4.barh(ys + 0.17, fext_mv, height=0.30, color=ACCENT_BLUE, alpha=0.86, zorder=3, label="Multi FEXT")
    ax4.scatter(
        pair_mv,
        ys - 0.17,
        s=18,
        marker="o",
        color=ACCENT_GOLD,
        edgecolors="#0d1117",
        linewidths=0.5,
        zorder=5,
        label="Pair NEXT",
    )
    max_xt = max(float(np.max(np.maximum(next_mv, fext_mv))) if n else 250.0, 80.0)
    ax4.set_xlim(0.0, max_xt * 1.64)
    sec_x = ax4.secondary_xaxis(
        "top",
        functions=(lambda mv: mv / 13.5, lambda pct: pct * 13.5),
    )
    sec_x.tick_params(labelsize=7.0, colors=TEXT_MUTED, pad=1)
    sec_x.spines["top"].set_color(BORDER_COLOR)
    sec_x.set_xlabel("% of 1.35V Swing", fontsize=7.1, color=TEXT_MUTED, labelpad=3)

    for i, (nmv, fmv, npct) in enumerate(zip(next_mv, fext_mv, next_pct)):
        anchor = max(nmv, fmv)
        ax4.text(
            anchor + max_xt * 0.025,
            ys[i],
            f"{nmv:.0f}/{fmv:.0f}mV ({npct:.1f}%)",
            va="center",
            ha="left",
            fontsize=label_fs - 0.2,
            color=TEXT_PRIMARY,
        )
    ax4.set_title("5. 2D EM Crosstalk\n(NEXT/FEXT mV & %)", fontsize=8.8, fontweight="bold", pad=16)
    ax4.set_xlabel("Peak Crosstalk (mV)", fontsize=7.8)

    # --- Column 5: 2D Laplace Impedance (% within ±10% of 50Ω SE / 100Ω Diff) ---
    ax5 = axes[5]
    z_ov = np.array([b.em_crosstalk_impedance.overall_impedance_within_10pct_pct for b in boards])
    z_se = np.array([b.em_crosstalk_impedance.se_within_10pct_length_pct for b in boards])
    z_dp = np.array([b.em_crosstalk_impedance.diff_within_10pct_length_pct for b in boards])

    ax5.barh(ys, z_ov, height=0.58, color=ACCENT_TEAL, alpha=0.82, edgecolor="#0d1117", lw=0.5, zorder=3)
    ax5.scatter(z_se, ys - 0.14, s=16, marker="o", color=ACCENT_BLUE, edgecolors="#0d1117", linewidths=0.4, zorder=5)
    ax5.scatter(z_dp, ys + 0.14, s=18, marker="D", color=ACCENT_PINK, edgecolors="#0d1117", linewidths=0.4, zorder=5)
    ax5.set_xlim(0.0, 160.0)
    ax5.set_xticks([0, 25, 50, 75, 100])
    ax5.axvline(100.0, color=BORDER_COLOR, lw=0.8, ls=":")
    for i, (ov, se_v, dp_v) in enumerate(zip(z_ov, z_se, z_dp)):
        anchor = max(ov, se_v, dp_v)
        ax5.text(
            anchor + 2.6,
            ys[i],
            f"{ov:.0f}% (S:{se_v:.0f}/D:{dp_v:.0f})",
            va="center",
            ha="left",
            fontsize=label_fs - 0.2,
            color=TEXT_PRIMARY,
        )
    ax5.set_title("6. 2D PDE Impedance\n(% Length in ±10%)", fontsize=8.8, fontweight="bold", pad=8)
    ax5.set_xlabel("In-Spec Length (%)", fontsize=7.8)

    # --- Column 6: Composite Score (0..100), KiCad 10 DRC & Memory Spec Verdict ---
    ax6 = axes[6]
    comp = np.array([b.composite_score_100 for b in boards])
    ax6.barh(ys, comp, height=0.60, color=colors, alpha=0.90, edgecolor="#0d1117", lw=0.5, zorder=3)
    ax6.set_xlim(0.0, 178.0)
    ax6.set_xticks([0, 25, 50, 75, 100])
    ax6.axvline(100.0, color=BORDER_COLOR, lw=0.8, ls=":")
    for i, b in enumerate(boards):
        rq = b.routing_quality
        if not rq.drc_ran:
            drc_str = "DRC:skip"
            drc_col = TEXT_MUTED
        elif rq.drc_clean and rq.drc_errors == 0 and rq.drc_unconnected == 0:
            drc_str = "✓0/0"
            drc_col = ACCENT_GREEN
        else:
            drc_str = f"✗{rq.drc_errors}"
            drc_col = ACCENT_RED

        if rq.meets_ug933_ug586_strict_spec:
            spec_str = "UG933✓"
            drc_col = ACCENT_GREEN
        elif rq.meets_jedec_ddr3l_1066_window:
            spec_str = "JEDEC✓"
            if rq.drc_clean:
                drc_col = ACCENT_TEAL
        else:
            spec_str = "SPEC✗"

        ax6.text(
            comp[i] + 2.2,
            ys[i],
            f"{comp[i]:.1f} {drc_str} {spec_str}",
            va="center",
            ha="left",
            fontsize=label_fs - 0.15,
            fontweight="bold" if (b.pareto_optimal or rq.meets_jedec_ddr3l_1066_window) else "normal",
            color=drc_col,
        )
    ax6.set_title(f"7. Score, DRC & Mem Spec\n({task_tag} Verdict)", fontsize=8.8, fontweight="bold", pad=8)
    ax6.set_xlabel("Composite Score (0–100)", fontsize=7.8)


def _build_tier_legend_handles(boards: Sequence[BoardEvaluationResult]) -> List[Any]:
    seen_tiers: List[str] = []
    for b in boards:
        if b.spec.tier not in seen_tiers:
            seen_tiers.append(b.spec.tier)
    handles: List[Any] = [
        Patch(facecolor=_tier_color(t), edgecolor="#0d1117", label=_tier_label(t))
        for t in seen_tiers
    ]
    handles.extend(
        [
            Line2D(
                [0],
                [0],
                marker="*",
                color="none",
                markerfacecolor=ACCENT_GOLD,
                markeredgecolor="#0d1117",
                markersize=10,
                label="★ Pareto-Optimal",
            ),
            Patch(facecolor=ACCENT_CYAN, label="SPEC-1 Diff ΔL (≤0.25 mm, Δv=0)"),
            Patch(facecolor=ACCENT_GOLD, label="SPEC-2 Byte ΔL (≤1.65 mm, Δv=0)"),
            Patch(facecolor=ACCENT_PURPLE, label="SPEC-3 ACC-CK ΔL (≤1.65/20 mm)"),
            Patch(facecolor=ACCENT_RED, label="EM Multi-NEXT"),
            Patch(facecolor=ACCENT_BLUE, label="EM Multi-FEXT"),
            Line2D(
                [0],
                [0],
                marker="o",
                color="none",
                markerfacecolor=ACCENT_BLUE,
                markersize=6,
                label="SE Z0 ±10%",
            ),
            Line2D(
                [0],
                [0],
                marker="D",
                color="none",
                markerfacecolor=ACCENT_PINK,
                markersize=6,
                label="Diff Zdiff ±10%",
            ),
        ]
    )
    return handles


# ---------------------------------------------------------------------------
# Figure 1: Task 1 Zynq-7020 20-Board Multi-Metric Dashboard
# ---------------------------------------------------------------------------


def plot_task1_zynq7020_dashboard(
    results: Sequence[Union[BoardEvaluationResult, Mapping[str, Any]]],
    output_path: Union[str, Path],
    *,
    dpi: int = 200,
) -> Path:
    """Render Task 1 (Zynq-7020, all 20 routed boards) 7-family dark-theme dashboard."""
    coerced = _coerce_results(results)
    t1 = [r for r in coerced if r.spec.task == "zynq7020"] or coerced
    if not t1:
        raise ValueError("plot_task1_zynq7020_dashboard requires at least one board result")
    boards = _sort_task1_boards(t1)
    n = len(boards)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig_h = max(8.2, 3.2 + 0.45 * n)
    with matplotlib.rc_context(_DARK_RC):
        fig = plt.figure(figsize=(24.5, fig_h), dpi=dpi)
        try:
            fig.patch.set_facecolor(BG_COLOR)
            gs = GridSpec(
                1,
                7,
                figure=fig,
                left=0.115,
                right=0.988,
                top=0.808,
                bottom=0.065,
                wspace=0.10,
            )
            axes = [fig.add_subplot(gs[0, c]) for c in range(7)]
            _render_7col_board_matrix(axes, boards, task_tag="Zynq-7020")

            drc_clean_cnt = sum(
                1
                for b in boards
                if b.routing_quality.drc_clean
                and b.routing_quality.drc_errors == 0
                and b.routing_quality.drc_unconnected == 0
            )
            ug_cnt = sum(1 for b in boards if b.routing_quality.meets_ug933_ug586_strict_spec)
            jedec_cnt = sum(1 for b in boards if b.routing_quality.meets_jedec_ddr3l_1066_window)
            pareto_cnt = sum(1 for b in boards if b.pareto_optimal)

            fig.suptitle(
                f"Task 1 Evaluation Dashboard — Zynq-7020 2× DDR3L ({n} Routed Boards, 71 HS Nets, 125 Paths)",
                fontsize=14.5,
                fontweight="bold",
                y=0.972,
                color=TEXT_PRIMARY,
            )
            fig.text(
                0.5,
                0.936,
                f"KiCad 10 DRC Clean: {drc_clean_cnt}/{n}  |  UG933 Strict: {ug_cnt}/{n}  |  "
                f"JEDEC DDR3L-1066 Window: {jedec_cnt}/{n}  |  Pareto (★): {pareto_cnt}/{n}  |  "
                "Uncontrolled Vias (0.0 mm/via): Pure-Trace ΔL (mm) + ΔVias & 2D Laplace/MTL EM",
                ha="center",
                fontsize=9.1,
                color=TEXT_MUTED,
            )

            handles = _build_tier_legend_handles(boards)
            fig.legend(
                handles=handles,
                loc="upper center",
                bbox_to_anchor=(0.53, 0.918),
                ncol=min(len(handles), 8),
                frameon=True,
                facecolor=PANEL_COLOR,
                edgecolor=BORDER_COLOR,
                fontsize=8.0,
                handlelength=1.4,
                columnspacing=1.2,
            )

            fig.savefig(out, dpi=dpi, facecolor=BG_COLOR)
        finally:
            plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 2: Task 2 Kintex-7 21-Board Dashboard + Compaction vs Topology Trends
# ---------------------------------------------------------------------------


def plot_task2_kintex7_dashboard(
    results: Sequence[Union[BoardEvaluationResult, Mapping[str, Any]]],
    output_path: Union[str, Path],
    *,
    dpi: int = 200,
) -> Path:
    """Render Task 2 (Kintex-7 7K325T 4× DDR3L, 21 boards) dashboard & compaction analysis."""
    coerced = _coerce_results(results)
    t2 = [r for r in coerced if r.spec.task == "kintex7"] or coerced
    if not t2:
        raise ValueError("plot_task2_kintex7_dashboard requires at least one board result")
    boards = _sort_task2_boards(t2)
    n = len(boards)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig_h = max(11.5, 6.8 + 0.43 * n)
    with matplotlib.rc_context(_DARK_RC):
        fig = plt.figure(figsize=(24.5, fig_h), dpi=dpi)
        try:
            fig.patch.set_facecolor(BG_COLOR)
            gs = GridSpec(
                2,
                7,
                figure=fig,
                height_ratios=[max(2.6, 0.16 * n), 1.08],
                left=0.125,
                right=0.988,
                top=0.832,
                bottom=0.058,
                wspace=0.10,
                hspace=0.24,
            )
            top_axes = [fig.add_subplot(gs[0, c]) for c in range(7)]
            _render_7col_board_matrix(top_axes, boards, task_tag="Kintex-7")

            gs_bot = gs[1, :].subgridspec(1, 2, width_ratios=[1.34, 1.0], wspace=0.19)
            # --- Bottom Left: Compaction Sweep Monotonicity (108x80 -> 58x55) ---
            ax_bl = fig.add_subplot(gs_bot[0, 0])
            sweep_candidates: Dict[str, BoardEvaluationResult] = {}
            for b in boards:
                w_int = int(round(b.placement_density.board_width_mm))
                h_int = int(round(b.placement_density.board_height_mm))
                dim_key = f"{w_int}×{h_int}"
                prev = sweep_candidates.get(dim_key)
                # Prefer baseline_codex / compact multidrop/guided_tuned representative per size
                if prev is None or (
                    b.spec.readonly and not prev.spec.readonly
                ) or (
                    b.spec.readonly == prev.spec.readonly
                    and b.composite_score_100 > prev.composite_score_100
                ):
                    sweep_candidates[dim_key] = b

            sweep_sorted = sorted(
                sweep_candidates.items(),
                key=lambda kv: -kv[1].placement_density.board_area_mm2,
            )
            sx = np.arange(len(sweep_sorted), dtype=float)
            s_labels = [
                f"{dim}\n({b.placement_density.board_area_mm2:.0f}mm²)"
                for dim, b in sweep_sorted
            ]
            s_pd = [b.placement_density.board_placement_density_pct for _, b in sweep_sorted]
            s_hull = [b.placement_density.placement_hull_density_pct for _, b in sweep_sorted]
            s_alpha = [b.routing_density.routing_alpha_area_mm2 for _, b in sweep_sorted]
            s_board_a = [b.placement_density.board_area_mm2 for _, b in sweep_sorted]

            ax_bl.grid(True, linestyle=":", linewidth=0.7, color=GRID_COLOR)
            l1 = ax_bl.plot(
                sx,
                s_pd,
                marker="o",
                lw=2.2,
                ms=6.5,
                color=ACCENT_GREEN,
                label="Board Placement Density (%)",
                zorder=4,
            )
            l2 = ax_bl.plot(
                sx,
                s_hull,
                marker="D",
                lw=1.7,
                ms=5.2,
                ls="--",
                color=ACCENT_GOLD,
                label="Placement Hull Density (%)",
                zorder=4,
            )
            for xi, yv in zip(sx, s_pd):
                ax_bl.annotate(
                    f"{yv:.1f}%",
                    (xi, yv),
                    textcoords="offset points",
                    xytext=(0, 8),
                    ha="center",
                    fontsize=7.6,
                    fontweight="bold",
                    color=ACCENT_GREEN,
                )
            ax_bl.set_xticks(sx)
            ax_bl.set_xticklabels(s_labels, fontsize=7.8)
            ax_bl.set_ylabel("Placement Density (%)", fontsize=8.5, color=ACCENT_GREEN)
            max_s_y = max(max(s_pd + s_hull) if s_pd else 60.0, 40.0)
            ax_bl.set_ylim(0.0, max_s_y * 1.24)

            ax_bl_r = ax_bl.twinx()
            ax_bl_r.spines["top"].set_visible(False)
            ax_bl_r.spines["right"].set_color(BORDER_COLOR)
            l3 = ax_bl_r.fill_between(
                sx,
                0,
                s_board_a,
                color=ACCENT_BLUE,
                alpha=0.11,
                label="Edge.Cuts Board Area (mm²)",
            )
            l4 = ax_bl_r.plot(
                sx,
                s_alpha,
                marker="s",
                lw=1.9,
                ms=5.2,
                color=ACCENT_CYAN,
                label="Routing Concave Alpha Area (mm²)",
                zorder=3,
            )
            ax_bl_r.set_ylabel("Area (mm²)", fontsize=8.5, color=ACCENT_CYAN)
            ax_bl_r.tick_params(colors=TEXT_MUTED, labelsize=7.8)
            ax_bl_r.set_ylim(0.0, max(max(s_board_a) if s_board_a else 8640.0, 1000.0) * 1.30)

            comb_handles = l1 + l2 + [l3] + l4
            comb_labels = [h.get_label() for h in comb_handles]
            ax_bl.legend(
                comb_handles,
                comb_labels,
                loc="upper left",
                frameon=True,
                facecolor=BG_COLOR,
                edgecolor=BORDER_COLOR,
                fontsize=7.7,
                ncol=2,
            )
            ax_bl.set_title(
                "Compaction Sweep Monotonicity (108×80 → 58×55 mm: −63.1% Area, Strictly Monotonic Placement Density)",
                fontsize=9.5,
                fontweight="bold",
                pad=8,
            )

            # --- Bottom Right: Hybrid XP Topologies vs Codex Guided/Tuned ---
            ax_br = fig.add_subplot(gs_bot[0, 1])
            focus_ids = [
                "kintex7_xp_flyby",
                "kintex7_xp_t_topology",
                "kintex7_xp_daisy_chain",
                "kintex7_xp_star",
                "kintex7_xp_multidrop",
                "kintex7_codex_108x80_guided_tuned",
                "kintex7_compact_58x55_tap_tuned",
                "kintex7_compact_58x55_guided_tuned",
            ]
            by_id = {b.spec.board_id: b for b in boards}
            focus_boards = [by_id[fid] for fid in focus_ids if fid in by_id]
            if not focus_boards:
                focus_boards = list(boards[: min(8, len(boards))])

            fx = np.arange(len(focus_boards), dtype=float)
            bw = 0.26
            f_rq = [b.routing_quality_score_100 for b in focus_boards]
            f_em = [b.em_si_score_100 for b in focus_boards]
            f_pd = [b.placement_density_score_100 for b in focus_boards]

            ax_br.grid(axis="y", linestyle=":", linewidth=0.7, color=GRID_COLOR)
            ax_br.bar(fx - bw, f_pd, width=bw, color=ACCENT_GREEN, alpha=0.88, label="Placement Score")
            ax_br.bar(fx, f_rq, width=bw, color=ACCENT_BLUE, alpha=0.88, label="Routing Quality Score")
            ax_br.bar(fx + bw, f_em, width=bw, color=ACCENT_PURPLE, alpha=0.88, label="2D EM SI Score")
            ax_br.set_xticks(fx)
            ax_br.set_xticklabels(
                [_short_board_label(b, include_star=True) for b in focus_boards],
                rotation=18,
                ha="right",
                fontsize=7.6,
            )
            ax_br.set_ylim(0.0, 116.0)
            ax_br.set_ylabel("Dimension Score (0–100)", fontsize=8.4)
            ax_br.legend(
                loc="upper left",
                ncol=3,
                frameon=True,
                facecolor=BG_COLOR,
                edgecolor=BORDER_COLOR,
                fontsize=7.6,
            )
            ax_br.set_title(
                "Hybrid XP 5-Topology Suite (108×80) vs Codex Tuned (108×80 & 58×55)",
                fontsize=9.5,
                fontweight="bold",
                pad=8,
            )

            drc_clean_cnt = sum(
                1
                for b in boards
                if b.routing_quality.drc_clean
                and b.routing_quality.drc_errors == 0
                and b.routing_quality.drc_unconnected == 0
            )
            ug_cnt = sum(1 for b in boards if b.routing_quality.meets_ug933_ug586_strict_spec)
            jedec_cnt = sum(1 for b in boards if b.routing_quality.meets_jedec_ddr3l_1066_window)
            pareto_cnt = sum(1 for b in boards if b.pareto_optimal)

            fig.suptitle(
                f"Task 2 Evaluation Dashboard — Kintex-7 XC7K325T 4× DDR3L ({n} Routed Boards, 115 HS Nets, 223 Paths)",
                fontsize=14.5,
                fontweight="bold",
                y=0.976,
                color=TEXT_PRIMARY,
            )
            fig.text(
                0.5,
                0.946,
                f"KiCad 10 DRC Clean: {drc_clean_cnt}/{n}  |  UG586 Strict: {ug_cnt}/{n}  |  "
                f"JEDEC DDR3L-1066 Window: {jedec_cnt}/{n}  |  Pareto (★): {pareto_cnt}/{n}  |  "
                "Uncontrolled Vias (0.0 mm/via): 108×80 Topologies vs 108×80 → 58×55 (−63.1% Area) Compaction",
                ha="center",
                fontsize=9.1,
                color=TEXT_MUTED,
            )

            handles = _build_tier_legend_handles(boards)
            fig.legend(
                handles=handles,
                loc="upper center",
                bbox_to_anchor=(0.53, 0.928),
                ncol=min(len(handles), 9),
                frameon=True,
                facecolor=PANEL_COLOR,
                edgecolor=BORDER_COLOR,
                fontsize=7.9,
                handlelength=1.4,
                columnspacing=1.15,
            )

            fig.savefig(out, dpi=dpi, facecolor=BG_COLOR)
        finally:
            plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 3: Task 2 Density vs 2D EM Crosstalk & Skew Pareto Frontier
# ---------------------------------------------------------------------------


def _pareto_2d_indices(
    xs: Sequence[float],
    ys: Sequence[float],
    *,
    x_dir: str = "max",
    y_dir: str = "min",
) -> List[int]:
    """Return indices on the 2D non-dominated Pareto frontier sorted by ascending X."""
    n = len(xs)
    front: List[int] = []
    for i in range(n):
        xi, yi = xs[i], ys[i]
        dominated = False
        for j in range(n):
            if i == j:
                continue
            xj, yj = xs[j], ys[j]
            better_eq_x = (xj >= xi - 1e-9) if x_dir == "max" else (xj <= xi + 1e-9)
            better_eq_y = (yj <= yi + 1e-9) if y_dir == "min" else (yj >= yi - 1e-9)
            strict_x = (xj > xi + 1e-9) if x_dir == "max" else (xj < xi - 1e-9)
            strict_y = (yj < yi - 1e-9) if y_dir == "min" else (yj > yi + 1e-9)
            if better_eq_x and better_eq_y and (strict_x or strict_y):
                dominated = True
                break
        if not dominated:
            front.append(i)
    front.sort(key=lambda idx: (xs[idx], ys[idx]))
    return front


def _boxes_overlap(
    a: Tuple[float, float, float, float],
    b: Tuple[float, float, float, float],
    pad: float = 4.0,
) -> bool:
    return not (
        a[2] + pad < b[0]
        or b[2] + pad < a[0]
        or a[3] + pad < b[1]
        or b[3] + pad < a[1]
    )


def _place_non_overlapping_annotations(
    fig: plt.Figure,
    ax: plt.Axes,
    all_xy: Sequence[Tuple[float, float]],
    marker_radii_px: Sequence[float],
    items: Sequence[Tuple[int, str, str, bool]],
    reserved_artists: Sequence[Any] = (),
) -> List[Tuple[float, float, float, float]]:
    """Deterministically place callout annotations with zero bbox/marker collisions.

    ``items`` is a sequence of ``(point_idx, label_text, hex_color, is_pareto)``.
    Returns the final placed pixel bounding boxes ``(x0, y0, x1, y1)`` for verification.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    ax_bb = ax.get_window_extent(renderer)
    ax_box = (ax_bb.x0 + 8.0, ax_bb.y0 + 8.0, ax_bb.x1 - 8.0, ax_bb.y1 - 8.0)

    pts_px = [ax.transData.transform((x, y)) for x, y in all_xy]
    marker_boxes: List[Tuple[float, float, float, float]] = []
    for (px, py), r in zip(pts_px, marker_radii_px):
        rr = max(r, 7.5)
        marker_boxes.append((px - rr, py - rr, px + rr, py + rr))

    # Candidate radial offsets in display pixels (wide multi-ring search)
    candidates_px: List[Tuple[float, float]] = []
    angles_deg = [
        25, -25, 155, -155, 55, -55, 125, -125, 0, 180,
        82, -82, 98, -98, 14, -14, 166, -166, 40, -40, 140, -140, 68, -68, 112, -112,
    ]
    for dist in (34.0, 50.0, 68.0, 88.0, 112.0, 140.0, 172.0, 208.0, 248.0, 290.0):
        for ang in angles_deg:
            rad = math.radians(ang)
            candidates_px.append((dist * math.cos(rad), dist * math.sin(rad)))

    placed_boxes: List[Tuple[float, float, float, float]] = []
    reserved_boxes: List[Tuple[float, float, float, float]] = []
    for art in reserved_artists:
        if art is None:
            continue
        art_patch = getattr(art, "get_bbox_patch", lambda: None)()
        abb = art_patch.get_window_extent(renderer) if art_patch is not None else art.get_window_extent(renderer)
        reserved_boxes.append((abb.x0, abb.y0, abb.x1, abb.y1))

    # Measure text + FancyBboxPatch dimensions accurately
    cx_mid = 0.5 * (ax_box[0] + ax_box[2])
    cy_mid = 0.5 * (ax_box[1] + ax_box[3])

    for pt_idx, label, col, is_par in items:
        px, py = pts_px[pt_idx]
        probe = ax.text(
            0.5,
            0.5,
            label,
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=7.6 if is_par else 7.2,
            fontweight="bold" if is_par else "normal",
            bbox=dict(
                boxstyle="round,pad=0.22",
                facecolor="#0d1117",
                edgecolor=col,
                lw=1.0 if is_par else 0.7,
                alpha=0.92,
            ),
        )
        fig.canvas.draw()
        patch = probe.get_bbox_patch()
        tbb = patch.get_window_extent(renderer) if patch is not None else probe.get_window_extent(renderer)
        tw = tbb.width + 2.0
        th = tbb.height + 2.0
        probe.remove()

        best_score = float("inf")
        best_offset_pt = (14.0, 12.0)

        px_per_pt = fig.dpi / 72.0
        for dx_px, dy_px in candidates_px:
            # Anchor text box center at (px + dx_px, py + dy_px)
            bx0 = px + dx_px - 0.5 * tw
            by0 = py + dy_px - 0.5 * th
            bx1 = bx0 + tw
            by1 = by0 + th
            cbox = (bx0, by0, bx1, by1)

            penalty = 0.0
            # Keep strictly inside axes frame (higher priority than marker avoidance)
            if bx0 < ax_box[0]:
                penalty += 2e8 + 20000.0 * (ax_box[0] - bx0)
            if bx1 > ax_box[2]:
                penalty += 2e8 + 20000.0 * (bx1 - ax_box[2])
            if by0 < ax_box[1]:
                penalty += 2e8 + 20000.0 * (ax_box[1] - by0)
            if by1 > ax_box[3]:
                penalty += 2e8 + 20000.0 * (by1 - ax_box[3])

            # Hard penalty for overlapping any already placed callout box or reserved badge
            for pbox in (*placed_boxes, *reserved_boxes):
                if _boxes_overlap(cbox, pbox, pad=5.0):
                    ox = max(0.0, min(bx1, pbox[2]) - max(bx0, pbox[0]) + 5.0)
                    oy = max(0.0, min(by1, pbox[3]) - max(by0, pbox[1]) + 5.0)
                    penalty += 1e9 + 5000.0 * ox * oy

            # Penalty for covering any scatter marker
            for mbox in marker_boxes:
                if _boxes_overlap(cbox, mbox, pad=3.0):
                    penalty += 5e6

            # Distance & gentle bias away from axes center clutter
            dist = math.hypot(dx_px, dy_px)
            away_bonus = -2.0 if ((px - cx_mid) * dx_px + (py - cy_mid) * dy_px) > 0 else 0.0
            score = penalty + dist * 1.0 + away_bonus
            if score < best_score:
                best_score = score
                best_offset_pt = ((bx0 + 0.5 * tw - px) / px_per_pt, (by0 + 0.5 * th - py) / px_per_pt)
                if penalty == 0.0 and dist <= 48.0:
                    break

        ann = ax.annotate(
            label,
            xy=all_xy[pt_idx],
            xycoords="data",
            xytext=best_offset_pt,
            textcoords="offset points",
            ha="center",
            va="center",
            fontsize=7.6 if is_par else 7.2,
            fontweight="bold" if is_par else "normal",
            color=ACCENT_GOLD if is_par else TEXT_PRIMARY,
            bbox=dict(
                boxstyle="round,pad=0.22",
                facecolor="#0d1117",
                edgecolor=ACCENT_GOLD if is_par else col,
                lw=1.0 if is_par else 0.7,
                alpha=0.93,
            ),
            arrowprops=dict(
                arrowstyle="-",
                color=ACCENT_GOLD if is_par else col,
                lw=0.85,
                alpha=0.78,
                shrinkA=2,
                shrinkB=5,
            ),
            zorder=8,
        )
        fig.canvas.draw()
        ann_patch = ann.get_bbox_patch()
        actual_bb = (
            ann_patch.get_window_extent(renderer)
            if ann_patch is not None
            else ann.get_window_extent(renderer)
        )
        placed_boxes.append((actual_bb.x0, actual_bb.y0, actual_bb.x1, actual_bb.y1))

    return placed_boxes


def plot_task2_density_vs_em_pareto(
    results: Sequence[Union[BoardEvaluationResult, Mapping[str, Any]]],
    output_path: Union[str, Path],
    *,
    dpi: int = 200,
) -> Path:
    """Render Task 2 2×2 Placement/Routing Density vs 2D EM Crosstalk & Skew Pareto plot."""
    coerced = _coerce_results(results)
    boards = [r for r in coerced if r.spec.task == "kintex7"] or coerced
    if not boards:
        raise ValueError("plot_task2_density_vs_em_pareto requires at least one board result")

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    vias = np.array([float(b.routing_quality.total_hs_vias) for b in boards])
    v_min = float(np.min(vias)) if len(vias) else 200.0
    v_max = max(float(np.max(vias)) if len(vias) else 500.0, v_min + 1.0)
    # Bubble area (pt^2) scales cleanly from 55 to 175 with via count
    sizes_pt2 = 55.0 + 120.0 * (vias - v_min) / (v_max - v_min)
    colors = [_tier_color(b.spec.tier) for b in boards]

    with matplotlib.rc_context(_DARK_RC):
        fig, axes_2d = plt.subplots(2, 2, figsize=(19.2, 11.8), dpi=dpi)
        try:
            fig.patch.set_facecolor(BG_COLOR)
            fig.subplots_adjust(left=0.06, right=0.955, top=0.855, bottom=0.075, wspace=0.20, hspace=0.25)

            px_per_pt = fig.dpi / 72.0
            radii_px = [math.sqrt(s / math.pi) * px_per_pt + 3.0 for s in sizes_pt2]

            panel_specs = [
                (
                    axes_2d[0, 0],
                    [b.placement_density.board_placement_density_pct for b in boards],
                    [b.em_crosstalk_impedance.worst_victim_multi_next_pct for b in boards],
                    "max",
                    "min",
                    "Board Placement Density (%)",
                    "2D EM Worst Multi-Agg NEXT (% of 1.35V Swing)",
                    "A. Placement Density vs 2D EM Worst Crosstalk (Multi-Agg NEXT)",
                    False,
                    True,
                ),
                (
                    axes_2d[0, 1],
                    [b.routing_density.wirelength_per_alpha_area_mm_per_mm2 for b in boards],
                    [b.em_crosstalk_impedance.worst_pair_next_mv for b in boards],
                    "max",
                    "min",
                    "Routing Wirelength Density in Alpha Outline (mm / mm²)",
                    "2D EM Worst Single-Pair NEXT (mV)",
                    "B. Routing Packing Density vs 2D EM Pair Crosstalk (mV)",
                    False,
                    False,
                ),
                (
                    axes_2d[1, 0],
                    [b.placement_density.board_placement_density_pct for b in boards],
                    [max(0.03, _eff_skew_mm(b.routing_quality)[1]) for b in boards],
                    "max",
                    "min",
                    "Board Placement Density (%)",
                    "Pure-Trace Byte DQ-DQS Skew ΔL (mm, 0.0 mm/via, log scale)",
                    "C. Placement Density vs Uncontrolled-Via Byte Trace Skew ΔL (mm) & ΔVias",
                    True,
                    False,
                ),
                (
                    axes_2d[1, 1],
                    [
                        0.55 * b.placement_density_score_100 + 0.45 * b.routing_density_score_100
                        for b in boards
                    ],
                    [
                        0.50 * b.em_si_score_100 + 0.50 * b.routing_quality_score_100
                        for b in boards
                    ],
                    "max",
                    "max",
                    "Combined Placement & Routing Density Score (0–100, Higher = Denser)",
                    "Combined 2D EM SI & Routing Quality Score (0–100, Higher = Cleaner)",
                    "D. Multi-Objective Density Score vs Signal-Integrity & Quality Frontier",
                    False,
                    False,
                ),
            ]

            key_landmarks = {
                "kintex7_xp_flyby",
                "kintex7_xp_star",
                "kintex7_codex_108x80_guided_tuned",
                "kintex7_compact_80x68_routed",
                "kintex7_compact_72x64_routed",
                "kintex7_compact_58x55_routed",
                "kintex7_compact_58x55_tap_tuned",
                "kintex7_compact_58x55_guided_tuned",
            }

            for (
                ax,
                xs_raw,
                ys_raw,
                x_dir,
                y_dir,
                xlab,
                ylab,
                ptitle,
                log_y,
                add_mv_rhs,
            ) in panel_specs:
                ax.grid(True, linestyle=":", linewidth=0.7, color=GRID_COLOR, zorder=0)
                reserved_art: List[Any] = []
                # Pad axis ranges generously so callouts fit inside frame with zero clipping
                x_min, x_max = min(xs_raw), max(xs_raw)
                x_span = max(x_max - x_min, 5.0)
                ax.set_xlim(x_min - 0.24 * x_span, x_max + 0.25 * x_span)

                if log_y:
                    ax.set_yscale("log")
                    y_lo = min(0.55, max(0.05, min(ys_raw) * 0.45))
                    y_hi = max(max(ys_raw) * 3.0, 20.0)
                    ax.set_ylim(y_lo, y_hi)
                    x_lbl = x_max + 0.23 * x_span
                    ax.axhline(0.83, color=ACCENT_CYAN, lw=1.0, ls="--", alpha=0.82, zorder=2)
                    reserved_art.append(
                        ax.text(
                            x_lbl,
                            0.90,
                            "UG586-1600 ≤ 0.83 mm (±5 ps)",
                            ha="right",
                            fontsize=7.3,
                            color=ACCENT_CYAN,
                        )
                    )
                    ax.axhline(1.65, color=ACCENT_GOLD, lw=1.0, ls="--", alpha=0.85, zorder=2)
                    reserved_art.append(
                        ax.text(
                            x_lbl,
                            1.80,
                            "UG933/UG586-1066 ≤ 1.65 mm (±10 ps, Δv=0)",
                            ha="right",
                            fontsize=7.3,
                            color=ACCENT_GOLD,
                        )
                    )
                    ax.axhline(4.13, color=ACCENT_PURPLE, lw=0.95, ls=":", alpha=0.85, zorder=2)
                    reserved_art.append(
                        ax.text(
                            x_lbl,
                            4.55,
                            "JEDEC Per-Bit Deskew ≤ 4.13 mm (±25 ps)",
                            ha="right",
                            fontsize=7.3,
                            color=ACCENT_PURPLE,
                        )
                    )
                else:
                    y_min, y_max = min(ys_raw), max(ys_raw)
                    y_span = max(y_max - y_min, 5.0)
                    ax.set_ylim(max(0.0, y_min - 0.20 * y_span), y_max + 0.25 * y_span)

                if add_mv_rhs:
                    sec_y = ax.secondary_yaxis(
                        "right",
                        functions=(lambda pct: pct * 13.5, lambda mv: mv / 13.5),
                    )
                    sec_y.tick_params(labelsize=7.8, colors=TEXT_MUTED)
                    sec_y.spines["right"].set_color(BORDER_COLOR)
                    sec_y.set_ylabel("Multi-Agg NEXT (mV)", fontsize=8.1, color=TEXT_MUTED)

                # 2D Pareto staircase / piecewise frontier curve
                front_idx = _pareto_2d_indices(xs_raw, ys_raw, x_dir=x_dir, y_dir=y_dir)
                if len(front_idx) >= 2:
                    fx = [xs_raw[i] for i in front_idx]
                    fy = [ys_raw[i] for i in front_idx]
                    ax.plot(
                        fx,
                        fy,
                        color=ACCENT_GOLD,
                        lw=1.8,
                        ls="--",
                        alpha=0.88,
                        zorder=3,
                        label="2D Pareto Frontier",
                    )

                # Base scatter bubbles (size = vias, color = tier)
                ax.scatter(
                    xs_raw,
                    ys_raw,
                    s=sizes_pt2,
                    c=colors,
                    alpha=0.88,
                    edgecolors="#0d1117",
                    linewidths=0.9,
                    zorder=5,
                )

                # Gold outer halo + star center on multi-objective Pareto-optimal boards
                par_indices = [i for i, b in enumerate(boards) if b.pareto_optimal]
                if par_indices:
                    ax.scatter(
                        [xs_raw[i] for i in par_indices],
                        [ys_raw[i] for i in par_indices],
                        s=[sizes_pt2[i] * 1.75 + 45.0 for i in par_indices],
                        facecolors="none",
                        edgecolors=ACCENT_GOLD,
                        linewidths=1.8,
                        zorder=6,
                    )

                # Ideal direction corner indicator
                ideal_txt = (
                    "↘ Ideal (Denser + Lower Noise/Skew)"
                    if y_dir == "min"
                    else "↗ Ideal (Denser + Higher SI/Quality)"
                )
                ideal_art = ax.text(
                    0.98,
                    0.03 if y_dir == "min" else 0.96,
                    ideal_txt,
                    transform=ax.transAxes,
                    ha="right",
                    va="bottom" if y_dir == "min" else "top",
                    fontsize=7.8,
                    fontweight="bold",
                    color=ACCENT_GREEN,
                    bbox=dict(
                        boxstyle="round,pad=0.25",
                        facecolor=BG_COLOR,
                        edgecolor=BORDER_COLOR,
                        alpha=0.88,
                    ),
                    zorder=7,
                )
                reserved_art.append(ideal_art)

                ax.set_xlabel(xlab, fontsize=8.8)
                ax.set_ylabel(ylab, fontsize=8.8)
                ax.set_title(ptitle, fontsize=10.0, fontweight="bold", pad=8)

                # Select boards to annotate: all 2D frontier + diverse tier/size landmarks (up to 9)
                selected: List[int] = []
                x_bucket_counts: Dict[int, int] = {}

                def _try_select(idx: int, max_per_xbucket: int = 3, cap: int = 9) -> None:
                    if idx in selected or len(selected) >= cap:
                        return
                    xb = int(round(xs_raw[idx] * 2.0))
                    if x_bucket_counts.get(xb, 0) >= max_per_xbucket:
                        return
                    selected.append(idx)
                    x_bucket_counts[xb] = x_bucket_counts.get(xb, 0) + 1

                for idx in front_idx:
                    _try_select(idx, max_per_xbucket=4, cap=9)
                for idx, b in enumerate(boards):
                    if b.spec.board_id in key_landmarks:
                        _try_select(idx, max_per_xbucket=3, cap=9)
                for idx, b in enumerate(boards):
                    if b.pareto_optimal:
                        _try_select(idx, max_per_xbucket=2, cap=9)

                ann_items = [
                    (
                        idx,
                        (
                            f"{_short_board_label(boards[idx], include_star=True)} "
                            f"(Δv={boards[idx].routing_quality.sk2_worst_via_diff})"
                            if log_y
                            else _short_board_label(boards[idx], include_star=True)
                        ),
                        colors[idx],
                        boards[idx].pareto_optimal or (idx in front_idx),
                    )
                    for idx in selected
                ]
                _place_non_overlapping_annotations(
                    fig,
                    ax,
                    list(zip(xs_raw, ys_raw)),
                    radii_px,
                    ann_items,
                    reserved_artists=reserved_art,
                )

            # Unified header & tier + via-size legend
            fig.suptitle(
                "Task 2 Multi-Objective Trade-Off & Pareto Frontier — Kintex-7 Placement/Routing Density vs 2D EM SI & Skew",
                fontsize=14.0,
                fontweight="bold",
                y=0.972,
                color=TEXT_PRIMARY,
            )
            fig.text(
                0.5,
                0.938,
                f"All {len(boards)} Kintex-7 4× DDR3L Boards  |  Color = Tier  |  "
                f"Bubble Size = Total HS Vias ({int(round(v_min))}–{int(round(v_max))})  |  "
                "Gold Halo (★) = Multi-Objective Pareto-Optimal  |  Dashed Gold = 2D Sub-Space Frontier",
                ha="center",
                fontsize=9.2,
                color=TEXT_MUTED,
            )

            seen_tiers: List[str] = []
            for b in boards:
                if b.spec.tier not in seen_tiers:
                    seen_tiers.append(b.spec.tier)
            leg_handles: List[Any] = [
                Line2D(
                    [0],
                    [0],
                    marker="o",
                    color="none",
                    markerfacecolor=_tier_color(t),
                    markeredgecolor="#0d1117",
                    markersize=8.5,
                    label=_tier_label(t),
                )
                for t in seen_tiers
            ]
            leg_handles.extend(
                [
                    Line2D(
                        [0],
                        [0],
                        marker="o",
                        color="none",
                        markerfacecolor="none",
                        markeredgecolor=ACCENT_GOLD,
                        markeredgewidth=1.8,
                        markersize=10.5,
                        label="★ Multi-Objective Pareto-Optimal",
                    ),
                    Line2D([0], [0], color=ACCENT_GOLD, lw=1.8, ls="--", label="2D Pareto Frontier"),
                    Line2D(
                        [0],
                        [0],
                        marker="o",
                        color="none",
                        markerfacecolor="#64748b",
                        markersize=6.2,
                        label=f"Min Vias ({int(round(v_min))})",
                    ),
                    Line2D(
                        [0],
                        [0],
                        marker="o",
                        color="none",
                        markerfacecolor="#64748b",
                        markersize=10.8,
                        label=f"Max Vias ({int(round(v_max))})",
                    ),
                ]
            )
            fig.legend(
                handles=leg_handles,
                loc="upper center",
                bbox_to_anchor=(0.5, 0.916),
                ncol=min(len(leg_handles), 8),
                frameon=True,
                facecolor=PANEL_COLOR,
                edgecolor=BORDER_COLOR,
                fontsize=8.2,
            )

            fig.savefig(out, dpi=dpi, facecolor=BG_COLOR)
        finally:
            plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 4: Whole-Routing-Area Outlines Gallery (Both Tasks, 2x3 PCB Overlays)
# ---------------------------------------------------------------------------


def _hs_net_ids_for_board(board: BoardModel) -> set[int]:
    hs_ids = set(board.ddr_groups.all_ddr_net_ids)
    for nid, info in board.nets.items():
        if nid > 0 and classify_ddr_signal_group(info.name) != "PWR/SUP":
            hs_ids.add(nid)
    return hs_ids


def _fallback_rings_from_board(
    board: BoardModel,
    hs_ids: set[int],
) -> Tuple[
    List[List[Tuple[float, float]]],
    List[List[Tuple[float, float]]],
    List[List[Tuple[float, float]]],
]:
    """Compute fallback (AABB, Convex Hull, Concave Alpha) rings if absent in JSON."""
    geoms = []
    for seg in board.segments:
        if seg.net_id in hs_ids and seg.length_mm > 1e-5:
            geoms.append(seg.to_copper_polygon(cap_resolution=4))
    for via in board.vias:
        if via.net_id in hs_ids:
            geoms.append(Point(via.pos.x, via.pos.y).buffer(via.pad_mm * 0.5, quad_segs=6))
    for fp in board.footprints.values():
        for pad in fp.pads:
            if pad.net_id in hs_ids:
                geoms.append(pad.to_copper_polygon(quad_segs=6))
    if not geoms:
        return [], [], []
    cu_union = unary_union(geoms)

    def _to_rings(g: Any) -> List[List[Tuple[float, float]]]:
        if g is None or g.is_empty:
            return []
        if isinstance(g, Polygon):
            return [[(float(x), float(y)) for x, y in g.exterior.coords]]
        if isinstance(g, MultiPolygon):
            polys = sorted(g.geoms, key=lambda p: p.area, reverse=True)
            return [[(float(x), float(y)) for x, y in p.exterior.coords] for p in polys]
        return []

    aabb_g = cu_union.envelope
    hull_g = cu_union.convex_hull
    alpha_g = cu_union.buffer(2.5, quad_segs=4).buffer(-2.0, quad_segs=4)
    return _to_rings(aabb_g), _to_rings(hull_g), _to_rings(alpha_g)


def _outline_rings(outline: OutlinePolygon) -> List[List[Tuple[float, float]]]:
    return [[(float(pt[0]), float(pt[1])) for pt in ring] for ring in outline.rings if len(ring) >= 3]


def _select_gallery_boards(
    results: Sequence[BoardEvaluationResult],
    board_ids: Optional[Sequence[str]] = None,
) -> List[BoardEvaluationResult]:
    by_id = {r.spec.board_id: r for r in results}
    wanted = list(board_ids) if board_ids is not None else list(DEFAULT_GALLERY_BOARD_IDS)
    chosen: List[BoardEvaluationResult] = []
    for bid in wanted:
        if bid in by_id:
            chosen.append(by_id[bid])
    if len(chosen) < min(6, len(results)):
        for r in results:
            if r not in chosen:
                chosen.append(r)
            if len(chosen) >= 6:
                break
    return chosen[:6]


def plot_routing_area_outlines_gallery(
    results: Sequence[Union[BoardEvaluationResult, Mapping[str, Any]]],
    output_path: Union[str, Path],
    *,
    board_ids: Optional[Sequence[str]] = None,
    dpi: int = 200,
) -> Path:
    """Render side-by-side whole-routing-area PCB outline overlays across both tasks."""
    coerced = _coerce_results(results)
    if not coerced:
        raise ValueError("plot_routing_area_outlines_gallery requires at least one board result")

    gallery = _select_gallery_boards(coerced, board_ids=board_ids)
    n_panels = len(gallery)
    ncols = min(3, max(1, n_panels))
    nrows = int(math.ceil(n_panels / ncols))

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    with matplotlib.rc_context(_DARK_RC):
        fig, axes = plt.subplots(
            nrows,
            ncols,
            figsize=(7.0 * ncols, 6.45 * nrows + 1.15),
            dpi=dpi,
            squeeze=False,
        )
        try:
            fig.patch.set_facecolor(BG_COLOR)
            fig.subplots_adjust(
                left=0.038,
                right=0.985,
                top=0.865,
                bottom=0.048,
                wspace=0.14,
                hspace=0.25,
            )

            flat_axes = [axes[r, c] for r in range(nrows) for c in range(ncols)]
            for idx, ax in enumerate(flat_axes):
                if idx >= n_panels:
                    ax.set_visible(False)
                    continue

                res = gallery[idx]
                board = read_kicad_pcb(res.spec.pcb_path)
                hs_ids = _hs_net_ids_for_board(board)

                ax.set_facecolor(BG_COLOR)
                for sp_name in ("top", "right", "bottom", "left"):
                    ax.spines[sp_name].set_visible(True)
                    ax.spines[sp_name].set_color(BORDER_COLOR)

                # 1. Board Edge.Cuts polygon
                if board.outline is not None and not board.outline.is_empty:
                    minx, miny, maxx, maxy = board.outline.bounds
                    ext_xy = np.asarray(board.outline.exterior.coords, dtype=float)
                    ax.add_patch(
                        MplPolygon(
                            ext_xy,
                            closed=True,
                            facecolor=PCB_SUBSTRATE,
                            edgecolor="#e2e8f0",
                            linewidth=1.65,
                            zorder=1,
                        )
                    )
                else:
                    minx, miny = 0.0, 0.0
                    maxx = res.placement_density.board_width_mm or 72.0
                    maxy = res.placement_density.board_height_mm or 64.0
                    rect_xy = np.array(
                        [[minx, miny], [maxx, miny], [maxx, maxy], [minx, maxy]],
                        dtype=float,
                    )
                    ax.add_patch(
                        MplPolygon(
                            rect_xy,
                            closed=True,
                            facecolor=PCB_SUBSTRATE,
                            edgecolor="#e2e8f0",
                            linewidth=1.65,
                            zorder=1,
                        )
                    )

                # 2. Component courtyards (F.Cu vs B.Cu) + U1..U5 IC labels
                fcu_patches = []
                bcu_patches = []
                ic_labels: List[Tuple[str, float, float]] = []
                for ref, fp in sorted(board.footprints.items()):
                    cy = fp.courtyard
                    if cy is None or cy.is_empty or not isinstance(cy, Polygon):
                        continue
                    c_xy = np.asarray(cy.exterior.coords, dtype=float)
                    if "B." in fp.layer:
                        bcu_patches.append(MplPolygon(c_xy, closed=True))
                    else:
                        fcu_patches.append(MplPolygon(c_xy, closed=True))
                    if ref.upper().startswith("U"):
                        pt_c = cy.centroid
                        ic_labels.append((ref, float(pt_c.x), float(pt_c.y)))

                if fcu_patches:
                    ax.add_collection(
                        PatchCollection(
                            fcu_patches,
                            facecolor="#1e293b",
                            edgecolor="#64748b",
                            linewidths=0.85,
                            alpha=0.82,
                            zorder=2,
                        )
                    )
                if bcu_patches:
                    ax.add_collection(
                        PatchCollection(
                            bcu_patches,
                            facecolor="#0f2937",
                            edgecolor="#38bdf8",
                            linewidths=0.75,
                            linestyles=":",
                            alpha=0.65,
                            zorder=2,
                        )
                    )

                # 3. HS Copper Silhouette (F.Cu red, B.Cu blue, In1/In2 gold, vias gold dots)
                segs_by_lyr: Dict[str, List[Tuple[Tuple[float, float], Tuple[float, float]]]] = {
                    "In": [],
                    "B.Cu": [],
                    "F.Cu": [],
                }
                for seg in board.segments:
                    if seg.net_id not in hs_ids or seg.length_mm <= 1e-5:
                        continue
                    p0 = (seg.start.x, seg.start.y)
                    p1 = (seg.end.x, seg.end.y)
                    if seg.layer == "F.Cu":
                        segs_by_lyr["F.Cu"].append((p0, p1))
                    elif seg.layer == "B.Cu":
                        segs_by_lyr["B.Cu"].append((p0, p1))
                    else:
                        segs_by_lyr["In"].append((p0, p1))

                if segs_by_lyr["In"]:
                    ax.add_collection(
                        LineCollection(
                            segs_by_lyr["In"],
                            colors="#f59e0b",
                            linewidths=0.75,
                            alpha=0.80,
                            zorder=3,
                        )
                    )
                if segs_by_lyr["B.Cu"]:
                    ax.add_collection(
                        LineCollection(
                            segs_by_lyr["B.Cu"],
                            colors="#3b82f6",
                            linewidths=0.68,
                            alpha=0.78,
                            zorder=3,
                        )
                    )
                if segs_by_lyr["F.Cu"]:
                    ax.add_collection(
                        LineCollection(
                            segs_by_lyr["F.Cu"],
                            colors="#e04644",
                            linewidths=0.72,
                            alpha=0.84,
                            zorder=4,
                        )
                    )

                hs_vias = [v for v in board.vias if v.net_id in hs_ids]
                if hs_vias:
                    ax.scatter(
                        [v.pos.x for v in hs_vias],
                        [v.pos.y for v in hs_vias],
                        s=3.5,
                        color="#d4af37",
                        alpha=0.80,
                        linewidths=0.0,
                        zorder=5,
                    )

                # 4. Three Whole-Routing-Area Outlines: AABB, Convex Hull, Concave Alpha
                rd = res.routing_density
                aabb_rings = _outline_rings(rd.aabb_outline)
                hull_rings = _outline_rings(rd.hull_outline)
                alpha_rings = _outline_rings(rd.alpha_outline)
                if not aabb_rings or not hull_rings or not alpha_rings:
                    fb_aabb, fb_hull, fb_alpha = _fallback_rings_from_board(board, hs_ids)
                    aabb_rings = aabb_rings or fb_aabb
                    hull_rings = hull_rings or fb_hull
                    alpha_rings = alpha_rings or fb_alpha

                for ring in aabb_rings:
                    arr = np.asarray(ring, dtype=float)
                    ax.add_patch(
                        MplPolygon(
                            arr,
                            closed=True,
                            facecolor="none",
                            edgecolor=ACCENT_ORANGE,
                            linewidth=1.55,
                            linestyle="--",
                            zorder=6,
                        )
                    )
                for ring in hull_rings:
                    arr = np.asarray(ring, dtype=float)
                    ax.add_patch(
                        MplPolygon(
                            arr,
                            closed=True,
                            facecolor="none",
                            edgecolor=ACCENT_PURPLE,
                            linewidth=1.70,
                            linestyle="-.",
                            zorder=7,
                        )
                    )
                for ring in alpha_rings:
                    arr = np.asarray(ring, dtype=float)
                    ax.add_patch(
                        MplPolygon(
                            arr,
                            closed=True,
                            facecolor=(0.0, 0.96, 1.0, 0.09),
                            edgecolor=ACCENT_CYAN,
                            linewidth=2.30,
                            linestyle="-",
                            zorder=8,
                        )
                    )

                # 5. Crisp IC reference badges (U1..U5) centered inside each IC courtyard
                for ref_txt, cx, cy in ic_labels:
                    txt_artist = ax.text(
                        cx,
                        cy,
                        ref_txt,
                        ha="center",
                        va="center",
                        fontsize=7.8,
                        fontweight="bold",
                        color="#f8fafc",
                        bbox=dict(
                            boxstyle="round,pad=0.18",
                            facecolor="#0d1117",
                            edgecolor="#94a3b8",
                            lw=0.75,
                            alpha=0.88,
                        ),
                        zorder=9,
                    )
                    txt_artist.set_path_effects([pe.withStroke(linewidth=1.2, foreground="#0d1117")])

                bw_mm = maxx - minx
                bh_mm = maxy - miny
                pad_x = max(2.5, 0.045 * bw_mm)
                pad_y = max(2.5, 0.045 * bh_mm)
                ax.set_xlim(minx - pad_x, maxx + pad_x)
                ax.set_ylim(maxy + pad_y, miny - pad_y)  # KiCad +Y down orientation
                ax.set_aspect("equal", adjustable="box")
                ax.tick_params(labelsize=7.4, colors=TEXT_MUTED)
                ax.set_xlabel("X (mm)", fontsize=7.8, color=TEXT_MUTED, labelpad=2)
                ax.set_ylabel("Y (mm)", fontsize=7.8, color=TEXT_MUTED, labelpad=2)

                task_badge = "Task 1 · Zynq-7020" if res.spec.task == "zynq7020" else "Task 2 · Kintex-7"
                star_str = " ★" if res.pareto_optimal else ""
                dim_str = f"{bw_mm:.0f}×{bh_mm:.0f} mm"
                title_line1 = f"{task_badge} — {_short_board_label(res, include_star=False)}{star_str} ({dim_str})"
                title_line2 = (
                    f"Board: {rd.board_area_mm2:.0f} mm²  |  AABB: {rd.routing_aabb_area_mm2:.0f}  |  "
                    f"Hull: {rd.routing_hull_area_mm2:.0f}  |  "
                    f"Alpha: {rd.routing_alpha_area_mm2:.0f} mm² ({rd.routing_board_utilization_pct:.1f}%)  |  "
                    f"WL/α: {rd.wirelength_per_alpha_area_mm_per_mm2:.2f}"
                )
                ax.set_title(
                    f"{title_line1}\n{title_line2}",
                    fontsize=8.6,
                    fontweight="bold",
                    pad=7,
                    color=TEXT_PRIMARY,
                )

            fig.suptitle(
                "Whole-Routing-Area Geometry & Outline Gallery — Edge.Cuts, Courtyards, HS Copper & AABB / Hull / Concave Alpha Polygons",
                fontsize=13.8,
                fontweight="bold",
                y=0.974,
                color=TEXT_PRIMARY,
            )
            fig.text(
                0.5,
                0.941,
                "Row 1: Task 1 Zynq-7020 2× DDR3L (72×64 mm, 71 HS Nets)  |  "
                "Row 2: Task 2 Kintex-7 4× DDR3L (108×80 mm Full vs 58×55 mm −63.1% Ultra-Compact, 115 HS Nets)  |  "
                "Alpha-Shape = Copper Union ⊕ +2.5 mm ⊖ −2.0 mm",
                ha="center",
                fontsize=9.1,
                color=TEXT_MUTED,
            )

            legend_handles = [
                Line2D([0], [0], color="#e2e8f0", lw=1.8, label="Edge.Cuts Outline"),
                Patch(facecolor="#1e293b", edgecolor="#64748b", label="Component Courtyards"),
                Line2D([0], [0], color="#e04644", lw=2.0, label="HS F.Cu Copper"),
                Line2D([0], [0], color="#3b82f6", lw=2.0, label="HS B.Cu Copper"),
                Line2D([0], [0], color="#f59e0b", lw=2.0, label="HS Inner-Layer Copper"),
                Line2D([0], [0], color=ACCENT_ORANGE, lw=1.8, ls="--", label="Routing AABB (dashed)"),
                Line2D([0], [0], color=ACCENT_PURPLE, lw=1.9, ls="-.", label="Convex Hull (dot-dash)"),
                Line2D([0], [0], color=ACCENT_CYAN, lw=2.5, ls="-", label="Concave Alpha-Outline (solid)"),
            ]
            fig.legend(
                handles=legend_handles,
                loc="upper center",
                bbox_to_anchor=(0.5, 0.919),
                ncol=8,
                frameon=True,
                facecolor=PANEL_COLOR,
                edgecolor=BORDER_COLOR,
                fontsize=8.0,
                handlelength=1.8,
                columnspacing=1.15,
            )

            fig.savefig(out, dpi=dpi, facecolor=BG_COLOR)
        finally:
            plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Frozen Public Orchestrator Entry Point (expected by evaluator.py & CLI)
# ---------------------------------------------------------------------------


def generate_evaluation_plots(
    results: Sequence[Union[BoardEvaluationResult, Mapping[str, Any]]],
    output_dir: Union[str, Path],
    *,
    dpi: int = 200,
) -> Dict[str, Path]:
    """Generate all applicable dark-theme evaluation dashboards into ``output_dir``."""
    coerced = _coerce_results(results)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: Dict[str, Path] = {}
    if not coerced:
        return written

    t1 = [r for r in coerced if r.spec.task == "zynq7020"]
    t2 = [r for r in coerced if r.spec.task == "kintex7"]

    if t1:
        written["task1_zynq7020_dashboard"] = plot_task1_zynq7020_dashboard(
            t1,
            out_dir / "task1_zynq7020_dashboard.png",
            dpi=dpi,
        )
    if t2:
        written["task2_kintex7_dashboard"] = plot_task2_kintex7_dashboard(
            t2,
            out_dir / "task2_kintex7_dashboard.png",
            dpi=dpi,
        )
        written["task2_density_vs_em_pareto"] = plot_task2_density_vs_em_pareto(
            t2,
            out_dir / "task2_density_vs_em_pareto.png",
            dpi=dpi,
        )
    written["routing_area_outlines_gallery"] = plot_routing_area_outlines_gallery(
        coerced,
        out_dir / "routing_area_outlines_gallery.png",
        dpi=dpi,
    )
    return written


__all__ = [
    "BG_COLOR",
    "PANEL_COLOR",
    "TIER_STYLES",
    "DEFAULT_GALLERY_BOARD_IDS",
    "load_evaluation_results",
    "plot_task1_zynq7020_dashboard",
    "plot_task2_kintex7_dashboard",
    "plot_task2_density_vs_em_pareto",
    "plot_routing_area_outlines_gallery",
    "generate_evaluation_plots",
]
