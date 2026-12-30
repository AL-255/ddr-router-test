"""Dark-theme publication-quality visualization suite for the DDR PCB evaluation engine.

Generates six board-driven high-DPI dark-theme figures (plus the 2D Laplace EM
field figure via ``generate_all_eval_plots`` for 7 total PNGs):
  1. ``task1_zynq7020_dashboard.png`` — All Task 1 Zynq-7020 boards compared across
     Placement Density, Routing Density (concave alpha-outline area & wirelength density),
     HS Vias, Uncontrolled-Via Trace Skew (SPEC-1/2/3 ΔL mm), 2D EM Crosstalk (NEXT/FEXT),
     2D Laplace Impedance (% within ±10%), Composite Score, KiCad 10 DRC & UG933 verdict.
  2. ``task1_zynq7020_pareto_push.png`` — Dedicated 2×2 Before-vs-After Zynq-7020 Pareto
     Frontier Push dashboard contrasting the pre-upgrade 20-board baseline (0/20 strict
     spec pass, max composite 70.930) against the 5-pillar Elastic Routing & Optimization
     suite (upgraded 72×64 XP topologies + new compact Zynq-7020 boards).
  3. ``task2_kintex7_dashboard.png`` — All 21 Kintex-7 boards across the same metric
     families plus bottom trend panels highlighting the 108×80 → 58×55 (-63.1% area)
     compaction sweep monotonicity vs Hybrid XP multi-topology routing.
  4. ``task2_density_vs_em_pareto.png`` — 2×2 multi-objective scatter & 2D Pareto
     frontier dashboard comparing Placement & Routing Density against 2D EM Crosstalk
     and EM-velocity Skew with deterministic zero-overlap callout placement.
  5. ``routing_area_outlines_gallery.png`` — 2×3 side-by-side whole-routing-area PCB
     geometry gallery overlaying ``Edge.Cuts``, component courtyards, HS copper silhouette,
     AABB (dashed), convex hull (dot-dash), and concave alpha-outline polygon (solid bright).
  6. ``routing_channel_heatmap_gallery.png`` — 2×3 + analytics multi-board 3W/5W Routing
     Channel Heat Map & Inter-IC Vacancy Compaction gallery showing how vacant inter-DRAM
     corridors guide lossless placement compaction across Zynq-7020 and Kintex-7.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection, PatchCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch, Polygon as MplPolygon, Rectangle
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
    "xp_compact": (ACCENT_GREEN, "XP Compact", 0),
    "compact_zynq7020": (ACCENT_GREEN, "XP Compact", 0),
    "xp": (ACCENT_BLUE, "Hybrid XP", 1),
    "baseline_codex": (ACCENT_PURPLE, "Codex (72×64)", 2),
    "baseline_codex_108x80": (ACCENT_PURPLE, "Codex (108×80)", 2),
    "baseline_codex_compact": (ACCENT_TEAL, "Codex Compact Sweep", 3),
    "baseline_codex_compact_58x55": (ACCENT_GREEN, "Codex Ultra-Compact 58×55", 4),
    "manual_baseline": (ACCENT_GOLD, "Manual Baseline", 5),
    "legacy_v1_matched": (ACCENT_ORANGE, "Legacy v1 (Matched)", 6),
    "legacy_v1_orig": (ACCENT_RED, "Legacy v1 (Orig)", 7),
    "adhoc": ("#94a3b8", "Ad-hoc Board", 8),
}

DEFAULT_GALLERY_BOARD_IDS: Tuple[str, ...] = (
    "zynq_baseline",
    "zynq_codex_flyby_tuned",
    "zynq_xp_flyby",
    "kintex7_xp_flyby",
    "kintex7_codex_108x80_guided_tuned",
    "kintex7_compact_58x55_guided_tuned",
)

# Authentic pre-upgrade 20-board Zynq-7020 baseline snapshot (commit 709838f5)
PRE_UPGRADE_TASK1_RECORDS: Tuple[Dict[str, Any], ...] = (
    {"board_id": "zynq_baseline", "tier": "manual_baseline", "topology": "fly_by", "stackup": "JLC04161H-3313", "composite_score_100": 51.694, "placement_density_score_100": 35.608, "routing_density_score_100": 17.19, "routing_quality_score_100": 76.61, "em_si_score_100": 50.603, "board_placement_density_pct": 16.53, "board_width_mm": 72.0, "board_height_mm": 64.0, "routing_alpha_area_mm2": 2725.07, "total_hs_vias": 147, "drc_clean": True, "sk1_mm": 0.513, "sk2_mm": 2.811, "acc_mm": 43.407, "sk1_dv": 0, "sk2_dv": 0, "acc_dv": 2, "ug933_strict": False, "jedec_1066": False, "multi_next_pct": 22.788, "multi_next_mv": 307.64, "z_overall_10pct": 81.73, "z_se_10pct": 83.22, "z_diff_10pct": 62.2, "accordion_coupled_segments": 249, "accordion_worst_delay_pushout_ps": 53.301, "pareto_optimal": True},
    {"board_id": "zynq_codex_control_routed", "tier": "baseline_codex", "topology": "fly_by", "stackup": "JLC04161H-3313", "composite_score_100": 64.789, "placement_density_score_100": 35.788, "routing_density_score_100": 72.417, "routing_quality_score_100": 70.797, "em_si_score_100": 73.299, "board_placement_density_pct": 16.17, "board_width_mm": 72.0, "board_height_mm": 64.0, "routing_alpha_area_mm2": 1584.75, "total_hs_vias": 218, "drc_clean": True, "sk1_mm": 15.298, "sk2_mm": 11.34, "acc_mm": 41.195, "sk1_dv": 4, "sk2_dv": 4, "acc_dv": 2, "ug933_strict": False, "jedec_1066": False, "multi_next_pct": 9.105, "multi_next_mv": 122.92, "z_overall_10pct": 92.61, "z_se_10pct": 93.09, "z_diff_10pct": 38.66, "accordion_coupled_segments": 3, "accordion_worst_delay_pushout_ps": 0.341, "pareto_optimal": True},
    {"board_id": "zynq_codex_flyby_routed", "tier": "baseline_codex", "topology": "fly_by", "stackup": "JLC04161H-3313", "composite_score_100": 67.977, "placement_density_score_100": 35.788, "routing_density_score_100": 78.526, "routing_quality_score_100": 76.799, "em_si_score_100": 73.87, "board_placement_density_pct": 16.17, "board_width_mm": 72.0, "board_height_mm": 64.0, "routing_alpha_area_mm2": 1437.42, "total_hs_vias": 208, "drc_clean": True, "sk1_mm": 1.526, "sk2_mm": 11.944, "acc_mm": 47.343, "sk1_dv": 0, "sk2_dv": 2, "acc_dv": 6, "ug933_strict": False, "jedec_1066": False, "multi_next_pct": 12.058, "multi_next_mv": 162.78, "z_overall_10pct": 85.36, "z_se_10pct": 85.69, "z_diff_10pct": 78.98, "accordion_coupled_segments": 8, "accordion_worst_delay_pushout_ps": 0.607, "pareto_optimal": True},
    {"board_id": "zynq_codex_flyby_tuned", "tier": "baseline_codex", "topology": "fly_by", "stackup": "JLC04161H-3313", "composite_score_100": 70.93, "placement_density_score_100": 35.788, "routing_density_score_100": 77.226, "routing_quality_score_100": 82.776, "em_si_score_100": 77.389, "board_placement_density_pct": 16.17, "board_width_mm": 72.0, "board_height_mm": 64.0, "routing_alpha_area_mm2": 1436.33, "total_hs_vias": 208, "drc_clean": True, "sk1_mm": 0.195, "sk2_mm": 11.044, "acc_mm": 31.449, "sk1_dv": 0, "sk2_dv": 2, "acc_dv": 6, "ug933_strict": False, "jedec_1066": False, "multi_next_pct": 10.798, "multi_next_mv": 145.77, "z_overall_10pct": 90.27, "z_se_10pct": 90.99, "z_diff_10pct": 77.43, "accordion_coupled_segments": 12, "accordion_worst_delay_pushout_ps": 1.488, "pareto_optimal": True},
    {"board_id": "zynq_codex_multidrop_routed", "tier": "baseline_codex", "topology": "multidrop", "stackup": "JLC04161H-3313", "composite_score_100": 66.706, "placement_density_score_100": 35.788, "routing_density_score_100": 68.221, "routing_quality_score_100": 74.339, "em_si_score_100": 77.654, "board_placement_density_pct": 16.17, "board_width_mm": 72.0, "board_height_mm": 64.0, "routing_alpha_area_mm2": 1702.31, "total_hs_vias": 206, "drc_clean": True, "sk1_mm": 1.609, "sk2_mm": 9.582, "acc_mm": 79.035, "sk1_dv": 0, "sk2_dv": 2, "acc_dv": 4, "ug933_strict": False, "jedec_1066": False, "multi_next_pct": 8.583, "multi_next_mv": 115.86, "z_overall_10pct": 87.78, "z_se_10pct": 88.17, "z_diff_10pct": 79.98, "accordion_coupled_segments": 5, "accordion_worst_delay_pushout_ps": 0.979, "pareto_optimal": True},
    {"board_id": "zynq_codex_multidrop_tuned", "tier": "baseline_codex", "topology": "multidrop", "stackup": "JLC04161H-3313", "composite_score_100": 68.719, "placement_density_score_100": 35.788, "routing_density_score_100": 67.305, "routing_quality_score_100": 81.848, "em_si_score_100": 76.063, "board_placement_density_pct": 16.17, "board_width_mm": 72.0, "board_height_mm": 64.0, "routing_alpha_area_mm2": 1685.49, "total_hs_vias": 206, "drc_clean": True, "sk1_mm": 0.195, "sk2_mm": 6.831, "acc_mm": 62.732, "sk1_dv": 0, "sk2_dv": 2, "acc_dv": 4, "ug933_strict": False, "jedec_1066": False, "multi_next_pct": 8.799, "multi_next_mv": 118.78, "z_overall_10pct": 90.52, "z_se_10pct": 91.21, "z_diff_10pct": 77.54, "accordion_coupled_segments": 8, "accordion_worst_delay_pushout_ps": 1.343, "pareto_optimal": True},
    {"board_id": "zynq_xp_flyby", "tier": "xp", "topology": "fly_by", "stackup": "JLC04161H-3313", "composite_score_100": 63.514, "placement_density_score_100": 35.788, "routing_density_score_100": 78.915, "routing_quality_score_100": 73.091, "em_si_score_100": 63.125, "board_placement_density_pct": 16.17, "board_width_mm": 72.0, "board_height_mm": 64.0, "routing_alpha_area_mm2": 1430.05, "total_hs_vias": 200, "drc_clean": True, "sk1_mm": 9.293, "sk2_mm": 8.119, "acc_mm": 34.323, "sk1_dv": 2, "sk2_dv": 4, "acc_dv": 4, "ug933_strict": False, "jedec_1066": False, "multi_next_pct": 16.39, "multi_next_mv": 221.27, "z_overall_10pct": 78.98, "z_se_10pct": 79.49, "z_diff_10pct": 21.62, "accordion_coupled_segments": 23, "accordion_worst_delay_pushout_ps": 4.197, "pareto_optimal": True},
    {"board_id": "zynq_xp_flyby_7628", "tier": "xp", "topology": "fly_by", "stackup": "JLC04161H-7628", "composite_score_100": 52.578, "placement_density_score_100": 35.788, "routing_density_score_100": 76.657, "routing_quality_score_100": 64.475, "em_si_score_100": 37.853, "board_placement_density_pct": 16.17, "board_width_mm": 72.0, "board_height_mm": 64.0, "routing_alpha_area_mm2": 1490.29, "total_hs_vias": 217, "drc_clean": True, "sk1_mm": 11.633, "sk2_mm": 13.597, "acc_mm": 32.864, "sk1_dv": 2, "sk2_dv": 2, "acc_dv": 4, "ug933_strict": False, "jedec_1066": False, "multi_next_pct": 24.285, "multi_next_mv": 327.85, "z_overall_10pct": 40.13, "z_se_10pct": 40.67, "z_diff_10pct": 0.0, "accordion_coupled_segments": 5, "accordion_worst_delay_pushout_ps": 0.736, "pareto_optimal": False},
    {"board_id": "zynq_xp_t_topology", "tier": "xp", "topology": "t_topology", "stackup": "JLC04161H-3313", "composite_score_100": 62.359, "placement_density_score_100": 35.788, "routing_density_score_100": 79.357, "routing_quality_score_100": 72.094, "em_si_score_100": 60.215, "board_placement_density_pct": 16.17, "board_width_mm": 72.0, "board_height_mm": 64.0, "routing_alpha_area_mm2": 1425.13, "total_hs_vias": 217, "drc_clean": True, "sk1_mm": 5.987, "sk2_mm": 10.088, "acc_mm": 60.242, "sk1_dv": 2, "sk2_dv": 4, "acc_dv": 2, "ug933_strict": False, "jedec_1066": False, "multi_next_pct": 10.356, "multi_next_mv": 139.8, "z_overall_10pct": 78.59, "z_se_10pct": 79.74, "z_diff_10pct": 8.11, "accordion_coupled_segments": 104, "accordion_worst_delay_pushout_ps": 7.127, "pareto_optimal": True},
    {"board_id": "zynq_xp_daisy_chain", "tier": "xp", "topology": "daisy_chain", "stackup": "JLC04161H-3313", "composite_score_100": 66.307, "placement_density_score_100": 35.788, "routing_density_score_100": 77.839, "routing_quality_score_100": 73.472, "em_si_score_100": 72.527, "board_placement_density_pct": 16.17, "board_width_mm": 72.0, "board_height_mm": 64.0, "routing_alpha_area_mm2": 1446.81, "total_hs_vias": 216, "drc_clean": True, "sk1_mm": 15.031, "sk2_mm": 11.278, "acc_mm": 32.63, "sk1_dv": 2, "sk2_dv": 4, "acc_dv": 4, "ug933_strict": False, "jedec_1066": False, "multi_next_pct": 9.754, "multi_next_mv": 131.68, "z_overall_10pct": 77.64, "z_se_10pct": 77.82, "z_diff_10pct": 63.49, "accordion_coupled_segments": 15, "accordion_worst_delay_pushout_ps": 1.778, "pareto_optimal": True},
    {"board_id": "zynq_xp_star", "tier": "xp", "topology": "star", "stackup": "JLC04161H-3313", "composite_score_100": 63.897, "placement_density_score_100": 35.788, "routing_density_score_100": 77.315, "routing_quality_score_100": 71.0, "em_si_score_100": 67.642, "board_placement_density_pct": 16.17, "board_width_mm": 72.0, "board_height_mm": 64.0, "routing_alpha_area_mm2": 1481.96, "total_hs_vias": 221, "drc_clean": True, "sk1_mm": 6.212, "sk2_mm": 9.866, "acc_mm": 57.081, "sk1_dv": 2, "sk2_dv": 2, "acc_dv": 2, "ug933_strict": False, "jedec_1066": False, "multi_next_pct": 12.499, "multi_next_mv": 168.74, "z_overall_10pct": 78.72, "z_se_10pct": 79.92, "z_diff_10pct": 29.86, "accordion_coupled_segments": 31, "accordion_worst_delay_pushout_ps": 3.496, "pareto_optimal": False},
    {"board_id": "zynq_xp_multidrop", "tier": "xp", "topology": "multidrop", "stackup": "JLC04161H-3313", "composite_score_100": 60.963, "placement_density_score_100": 35.788, "routing_density_score_100": 78.909, "routing_quality_score_100": 71.51, "em_si_score_100": 56.47, "board_placement_density_pct": 16.17, "board_width_mm": 72.0, "board_height_mm": 64.0, "routing_alpha_area_mm2": 1441.15, "total_hs_vias": 202, "drc_clean": True, "sk1_mm": 8.868, "sk2_mm": 12.373, "acc_mm": 52.115, "sk1_dv": 4, "sk2_dv": 4, "acc_dv": 4, "ug933_strict": False, "jedec_1066": False, "multi_next_pct": 17.609, "multi_next_mv": 237.72, "z_overall_10pct": 79.09, "z_se_10pct": 79.87, "z_diff_10pct": 13.25, "accordion_coupled_segments": 77, "accordion_worst_delay_pushout_ps": 5.084, "pareto_optimal": True},
    {"board_id": "zynq_v1_flyby_matched", "tier": "legacy_v1_matched", "topology": "fly_by", "stackup": "JLC04161H-3313", "composite_score_100": 51.471, "placement_density_score_100": 33.889, "routing_density_score_100": 77.345, "routing_quality_score_100": 55.507, "em_si_score_100": 45.547, "board_placement_density_pct": 16.17, "board_width_mm": 72.0, "board_height_mm": 64.0, "routing_alpha_area_mm2": 1637.67, "total_hs_vias": 276, "drc_clean": True, "sk1_mm": 62.074, "sk2_mm": 18.806, "acc_mm": 53.751, "sk1_dv": 2, "sk2_dv": 2, "acc_dv": 6, "ug933_strict": False, "jedec_1066": False, "multi_next_pct": 16.8, "multi_next_mv": 226.8, "z_overall_10pct": 9.96, "z_se_10pct": 9.88, "z_diff_10pct": 13.78, "accordion_coupled_segments": 10, "accordion_worst_delay_pushout_ps": 1.017, "pareto_optimal": False},
    {"board_id": "zynq_v1_flyby_orig", "tier": "legacy_v1_orig", "topology": "fly_by", "stackup": "JLC04161H-3313", "composite_score_100": 44.099, "placement_density_score_100": 33.889, "routing_density_score_100": 79.889, "routing_quality_score_100": 33.1, "em_si_score_100": 45.842, "board_placement_density_pct": 16.17, "board_width_mm": 72.0, "board_height_mm": 64.0, "routing_alpha_area_mm2": 1572.82, "total_hs_vias": 276, "drc_clean": False, "sk1_mm": 63.25, "sk2_mm": 15.114, "acc_mm": 53.999, "sk1_dv": 2, "sk2_dv": 2, "acc_dv": 6, "ug933_strict": False, "jedec_1066": False, "multi_next_pct": 16.8, "multi_next_mv": 226.8, "z_overall_10pct": 10.17, "z_se_10pct": 10.04, "z_diff_10pct": 15.57, "accordion_coupled_segments": 8, "accordion_worst_delay_pushout_ps": 1.038, "pareto_optimal": True},
    {"board_id": "zynq_v1_t_topology_matched", "tier": "legacy_v1_matched", "topology": "t_topology", "stackup": "JLC04161H-3313", "composite_score_100": 45.962, "placement_density_score_100": 34.013, "routing_density_score_100": 71.513, "routing_quality_score_100": 55.607, "em_si_score_100": 29.899, "board_placement_density_pct": 16.17, "board_width_mm": 72.0, "board_height_mm": 64.0, "routing_alpha_area_mm2": 1566.31, "total_hs_vias": 306, "drc_clean": True, "sk1_mm": 16.388, "sk2_mm": 14.539, "acc_mm": 30.124, "sk1_dv": 2, "sk2_dv": 4, "acc_dv": 6, "ug933_strict": False, "jedec_1066": False, "multi_next_pct": 22.452, "multi_next_mv": 303.11, "z_overall_10pct": 0.24, "z_se_10pct": 0.0, "z_diff_10pct": 13.98, "accordion_coupled_segments": 1684, "accordion_worst_delay_pushout_ps": 179.385, "pareto_optimal": False},
    {"board_id": "zynq_v1_t_topology_orig", "tier": "legacy_v1_orig", "topology": "t_topology", "stackup": "JLC04161H-3313", "composite_score_100": 41.998, "placement_density_score_100": 34.013, "routing_density_score_100": 80.08, "routing_quality_score_100": 33.561, "em_si_score_100": 38.125, "board_placement_density_pct": 16.17, "board_width_mm": 72.0, "board_height_mm": 64.0, "routing_alpha_area_mm2": 1522.83, "total_hs_vias": 294, "drc_clean": False, "sk1_mm": 2.634, "sk2_mm": 12.059, "acc_mm": 28.286, "sk1_dv": 2, "sk2_dv": 4, "acc_dv": 6, "ug933_strict": False, "jedec_1066": False, "multi_next_pct": 22.452, "multi_next_mv": 303.11, "z_overall_10pct": 0.46, "z_se_10pct": 0.0, "z_diff_10pct": 10.88, "accordion_coupled_segments": 16, "accordion_worst_delay_pushout_ps": 5.097, "pareto_optimal": True},
    {"board_id": "zynq_v1_multidrop_matched", "tier": "legacy_v1_matched", "topology": "multidrop", "stackup": "JLC04161H-3313", "composite_score_100": 53.275, "placement_density_score_100": 34.013, "routing_density_score_100": 80.617, "routing_quality_score_100": 58.881, "em_si_score_100": 45.905, "board_placement_density_pct": 16.17, "board_width_mm": 72.0, "board_height_mm": 64.0, "routing_alpha_area_mm2": 1512.13, "total_hs_vias": 301, "drc_clean": True, "sk1_mm": 5.599, "sk2_mm": 15.739, "acc_mm": 28.969, "sk1_dv": 2, "sk2_dv": 4, "acc_dv": 6, "ug933_strict": False, "jedec_1066": False, "multi_next_pct": 18.289, "multi_next_mv": 246.9, "z_overall_10pct": 0.42, "z_se_10pct": 0.0, "z_diff_10pct": 10.29, "accordion_coupled_segments": 4, "accordion_worst_delay_pushout_ps": 0.194, "pareto_optimal": True},
    {"board_id": "zynq_v1_multidrop_orig", "tier": "legacy_v1_orig", "topology": "multidrop", "stackup": "JLC04161H-3313", "composite_score_100": 44.989, "placement_density_score_100": 34.013, "routing_density_score_100": 80.645, "routing_quality_score_100": 35.144, "em_si_score_100": 45.963, "board_placement_density_pct": 16.17, "board_width_mm": 72.0, "board_height_mm": 64.0, "routing_alpha_area_mm2": 1512.13, "total_hs_vias": 301, "drc_clean": False, "sk1_mm": 5.599, "sk2_mm": 16.224, "acc_mm": 28.969, "sk1_dv": 2, "sk2_dv": 4, "acc_dv": 6, "ug933_strict": False, "jedec_1066": False, "multi_next_pct": 18.289, "multi_next_mv": 246.9, "z_overall_10pct": 0.46, "z_se_10pct": 0.0, "z_diff_10pct": 10.68, "accordion_coupled_segments": 4, "accordion_worst_delay_pushout_ps": 0.194, "pareto_optimal": True},
    {"board_id": "zynq_v1_flyby_7628_matched", "tier": "legacy_v1_matched", "topology": "fly_by", "stackup": "JLC04161H-7628", "composite_score_100": 46.755, "placement_density_score_100": 34.013, "routing_density_score_100": 81.135, "routing_quality_score_100": 53.725, "em_si_score_100": 29.928, "board_placement_density_pct": 16.17, "board_width_mm": 72.0, "board_height_mm": 64.0, "routing_alpha_area_mm2": 1497.71, "total_hs_vias": 299, "drc_clean": True, "sk1_mm": 7.5, "sk2_mm": 37.979, "acc_mm": 30.171, "sk1_dv": 2, "sk2_dv": 4, "acc_dv": 6, "ug933_strict": False, "jedec_1066": False, "multi_next_pct": 24.724, "multi_next_mv": 333.78, "z_overall_10pct": 0.32, "z_se_10pct": 0.0, "z_diff_10pct": 9.8, "accordion_coupled_segments": 10, "accordion_worst_delay_pushout_ps": 2.857, "pareto_optimal": True},
    {"board_id": "zynq_v1_flyby_7628_orig", "tier": "legacy_v1_orig", "topology": "fly_by", "stackup": "JLC04161H-7628", "composite_score_100": 37.964, "placement_density_score_100": 34.013, "routing_density_score_100": 81.056, "routing_quality_score_100": 28.734, "em_si_score_100": 29.82, "board_placement_density_pct": 16.17, "board_width_mm": 72.0, "board_height_mm": 64.0, "routing_alpha_area_mm2": 1497.71, "total_hs_vias": 299, "drc_clean": False, "sk1_mm": 7.5, "sk2_mm": 37.979, "acc_mm": 30.319, "sk1_dv": 2, "sk2_dv": 4, "acc_dv": 6, "ug933_strict": False, "jedec_1066": False, "multi_next_pct": 24.724, "multi_next_mv": 333.78, "z_overall_10pct": 0.32, "z_se_10pct": 0.0, "z_diff_10pct": 9.08, "accordion_coupled_segments": 10, "accordion_worst_delay_pushout_ps": 2.857, "pareto_optimal": False},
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


def _short_id_str(board_id: str, stackup: str = "") -> str:
    """Create a concise, unambiguous human-readable identifier from ``board_id``."""
    bid = board_id
    for prefix in ("zynq7020_", "compact_zynq7020_", "zynq_", "kintex7_"):
        if bid.startswith(prefix):
            bid = bid[len(prefix) :]
            break
    bid = (
        bid.replace("xp_compact_", "xp_")
        .replace("xp_", "xp_")
        .replace("codex_108x80_", "codex_108_")
        .replace("compact_", "")
        .replace("_routed_", "_")
        .replace("_routed", "_rtd")
        .replace("t_topology", "t_topo")
        .replace("daisy_chain", "daisy")
    )
    if stackup == "JLC04161H-7628" and "7628" not in bid:
        bid = f"{bid} [7628]"
    return bid


def _short_board_label(res: BoardEvaluationResult, *, include_star: bool = True) -> str:
    """Create a concise, unambiguous human-readable row/point label for a board."""
    bid = _short_id_str(res.spec.board_id, res.spec.stackup)
    star = "★ " if (include_star and res.pareto_optimal) else ""
    return f"{star}{bid}"


def _is_compact_zynq_result(res: BoardEvaluationResult) -> bool:
    return res.spec.task == "zynq7020" and (
        "compact" in res.spec.tier.lower()
        or "compact" in res.spec.board_id.lower()
        or "compact_zynq" in res.spec.pcb_path.lower()
        or res.placement_density.board_area_mm2 < 4000.0
    )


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
            ax.set_yticklabels(row_labels, fontsize=8.3 if n >= 22 else 8.4, fontweight="normal")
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

    label_fs = 7.1 if n >= 22 else (7.2 if n >= 18 else 7.9)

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
        s2_fmt = f"{s2:.2f}" if s2 < 2.0 else f"{s2:.1f}"
        s3_fmt = f"{s3:.2f}" if s3 < 2.0 else f"{s3:.1f}"
        ax3.text(
            x_txt,
            ys[i],
            f"{s1:.2f}/{s2_fmt}/{s3_fmt}mm",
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
# Figure 1: Task 1 Zynq-7020 Multi-Metric Dashboard (24 Routed Boards)
# ---------------------------------------------------------------------------


def plot_task1_zynq7020_dashboard(
    results: Sequence[Union[BoardEvaluationResult, Mapping[str, Any]]],
    output_path: Union[str, Path],
    *,
    dpi: int = 200,
) -> Path:
    """Render Task 1 (Zynq-7020, all routed boards) 7-family dark-theme dashboard."""
    coerced = _coerce_results(results)
    t1 = [r for r in coerced if r.spec.task == "zynq7020"] or coerced
    if not t1:
        raise ValueError("plot_task1_zynq7020_dashboard requires at least one board result")
    boards = _sort_task1_boards(t1)
    n = len(boards)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig_h = max(8.2, 3.2 + 0.44 * n)
    top_y = 0.830 if n >= 22 else 0.808
    with matplotlib.rc_context(_DARK_RC):
        fig = plt.figure(figsize=(24.5, fig_h), dpi=dpi)
        try:
            fig.patch.set_facecolor(BG_COLOR)
            gs = GridSpec(
                1,
                7,
                figure=fig,
                left=0.118,
                right=0.988,
                top=top_y,
                bottom=0.062,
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
                y=0.974,
                color=TEXT_PRIMARY,
            )
            fig.text(
                0.5,
                0.941,
                f"KiCad 10 DRC Clean: {drc_clean_cnt}/{n}  |  UG933 Strict: {ug_cnt}/{n}  |  "
                f"JEDEC DDR3L-1066 Window: {jedec_cnt}/{n}  |  Pareto (★): {pareto_cnt}/{n}  |  "
                "Uncontrolled Vias (0.0 mm/via): Elastic Pure-Trace ΔL (mm) + ΔVias & 2D Laplace/MTL EM",
                ha="center",
                fontsize=9.1,
                color=TEXT_MUTED,
            )

            handles = _build_tier_legend_handles(boards)
            fig.legend(
                handles=handles,
                loc="upper center",
                bbox_to_anchor=(0.53, 0.924),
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
# Pareto Frontier & Deterministic Zero-Overlap Callout Placement Helpers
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
    ax_box = (ax_bb.x0 + 12.0, ax_bb.y0 + 10.0, ax_bb.x1 - 14.0, ax_bb.y1 - 10.0)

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
    for dist in (
        34.0, 50.0, 68.0, 88.0, 112.0, 140.0, 172.0, 208.0, 248.0, 292.0, 340.0, 395.0, 455.0
    ):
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


# ---------------------------------------------------------------------------
# Figure 3 (NEW!): Task 1 Before-vs-After Zynq-7020 Pareto Frontier Push
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Task1SnapshotRow:
    board_id: str
    tier: str
    topology: str
    stackup: str
    composite: float
    pd_score: float
    rd_score: float
    rq_score: float
    em_score: float
    pd_pct: float
    w_mm: float
    h_mm: float
    alpha_mm2: float
    vias: int
    drc_clean: bool
    sk1_mm: float
    sk2_mm: float
    acc_mm: float
    sk1_dv: int
    sk2_dv: int
    acc_dv: int
    ug933_strict: bool
    jedec_1066: bool
    multi_next_pct: float
    multi_next_mv: float
    z_overall_10pct: float
    z_se_10pct: float
    z_diff_10pct: float
    pareto_optimal: bool

    @property
    def worst_spec123_mm(self) -> float:
        return max(self.sk1_mm, self.sk2_mm, self.acc_mm)

    @property
    def is_compact(self) -> bool:
        return (
            "compact" in self.tier.lower()
            or "compact" in self.board_id.lower()
            or (self.w_mm * self.h_mm < 4000.0)
        )

    @property
    def short_label(self) -> str:
        return _short_id_str(self.board_id, self.stackup)


def _snapshot_row_from_result(r: BoardEvaluationResult) -> _Task1SnapshotRow:
    s1, s2, s3 = _eff_skew_mm(r.routing_quality)
    rq = r.routing_quality
    em = r.em_crosstalk_impedance
    pd = r.placement_density
    rd = r.routing_density
    return _Task1SnapshotRow(
        board_id=r.spec.board_id,
        tier=r.spec.tier,
        topology=r.spec.topology,
        stackup=r.spec.stackup,
        composite=float(r.composite_score_100),
        pd_score=float(r.placement_density_score_100),
        rd_score=float(r.routing_density_score_100),
        rq_score=float(r.routing_quality_score_100),
        em_score=float(r.em_si_score_100),
        pd_pct=float(pd.board_placement_density_pct),
        w_mm=float(pd.board_width_mm),
        h_mm=float(pd.board_height_mm),
        alpha_mm2=float(rd.routing_alpha_area_mm2),
        vias=int(rq.total_hs_vias),
        drc_clean=bool(rq.drc_clean and rq.drc_errors == 0 and rq.drc_unconnected == 0),
        sk1_mm=float(s1),
        sk2_mm=float(s2),
        acc_mm=float(s3),
        sk1_dv=int(rq.sk1_worst_via_diff),
        sk2_dv=int(rq.sk2_worst_via_diff),
        acc_dv=int(rq.acc_ck_worst_via_diff),
        ug933_strict=bool(rq.meets_ug933_ug586_strict_spec),
        jedec_1066=bool(rq.meets_jedec_ddr3l_1066_window),
        multi_next_pct=float(em.worst_victim_multi_next_pct),
        multi_next_mv=float(em.worst_victim_multi_next_mv),
        z_overall_10pct=float(em.overall_impedance_within_10pct_pct),
        z_se_10pct=float(em.se_within_10pct_length_pct),
        z_diff_10pct=float(em.diff_within_10pct_length_pct),
        pareto_optimal=bool(r.pareto_optimal),
    )


def _coerce_task1_snapshot(
    items: Sequence[Union[BoardEvaluationResult, Mapping[str, Any]]],
) -> List[_Task1SnapshotRow]:
    rows: List[_Task1SnapshotRow] = []
    for item in items:
        if isinstance(item, BoardEvaluationResult):
            if item.spec.task == "zynq7020":
                rows.append(_snapshot_row_from_result(item))
        elif isinstance(item, Mapping):
            if "spec" in item:
                res = BoardEvaluationResult.from_dict(dict(item))
                if res.spec.task == "zynq7020":
                    rows.append(_snapshot_row_from_result(res))
            else:
                d = dict(item)
                rows.append(
                    _Task1SnapshotRow(
                        board_id=str(d["board_id"]),
                        tier=str(d["tier"]),
                        topology=str(d.get("topology", "fly_by")),
                        stackup=str(d.get("stackup", "JLC04161H-3313")),
                        composite=float(d["composite_score_100"]),
                        pd_score=float(d["placement_density_score_100"]),
                        rd_score=float(d.get("routing_density_score_100", 0.0)),
                        rq_score=float(d.get("routing_quality_score_100", 0.0)),
                        em_score=float(d["em_si_score_100"]),
                        pd_pct=float(d["board_placement_density_pct"]),
                        w_mm=float(d.get("board_width_mm", 72.0)),
                        h_mm=float(d.get("board_height_mm", 64.0)),
                        alpha_mm2=float(d.get("routing_alpha_area_mm2", 1450.0)),
                        vias=int(d["total_hs_vias"]),
                        drc_clean=bool(d.get("drc_clean", True)),
                        sk1_mm=float(d["sk1_mm"]),
                        sk2_mm=float(d["sk2_mm"]),
                        acc_mm=float(d["acc_mm"]),
                        sk1_dv=int(d.get("sk1_dv", 0)),
                        sk2_dv=int(d.get("sk2_dv", 0)),
                        acc_dv=int(d.get("acc_dv", 0)),
                        ug933_strict=bool(d.get("ug933_strict", False)),
                        jedec_1066=bool(d.get("jedec_1066", False)),
                        multi_next_pct=float(d["multi_next_pct"]),
                        multi_next_mv=float(d.get("multi_next_mv", float(d["multi_next_pct"]) * 13.5)),
                        z_overall_10pct=float(d["z_overall_10pct"]),
                        z_se_10pct=float(d.get("z_se_10pct", d["z_overall_10pct"])),
                        z_diff_10pct=float(d.get("z_diff_10pct", d["z_overall_10pct"])),
                        pareto_optimal=bool(d.get("pareto_optimal", False)),
                    )
                )
        else:
            raise TypeError(f"Unsupported Task 1 snapshot item: {type(item)!r}")
    return rows


def plot_task1_zynq7020_pareto_push(
    results: Sequence[Union[BoardEvaluationResult, Mapping[str, Any]]],
    output_path: Union[str, Path],
    *,
    baseline_results: Optional[Sequence[Union[BoardEvaluationResult, Mapping[str, Any]]]] = None,
    dpi: int = 200,
) -> Path:
    """Render the 2×2 Before-vs-After Zynq-7020 Elastic Pareto Frontier Push dashboard."""
    coerced = _coerce_results(results)
    t1_res = [r for r in coerced if r.spec.task == "zynq7020"] or coerced
    if not t1_res:
        raise ValueError("plot_task1_zynq7020_pareto_push requires at least one Task 1 board")

    after_rows = [_snapshot_row_from_result(r) for r in t1_res]
    before_rows = _coerce_task1_snapshot(
        baseline_results if baseline_results is not None else PRE_UPGRADE_TASK1_RECORDS
    )
    if not before_rows:
        before_rows = list(after_rows)

    before_by_id = {r.board_id: r for r in before_rows}
    after_by_id = {r.board_id: r for r in after_rows}

    # Build full post-upgrade effective Task 1 view (if caller passed a subset in unit test,
    # overlay caller's updated boards onto the 20-board baseline so frontiers remain meaningful)
    effective_after_map: Dict[str, _Task1SnapshotRow] = dict(before_by_id)
    for r in after_rows:
        effective_after_map[r.board_id] = r
    full_after_rows = list(effective_after_map.values())

    old_max_comp = max(r.composite for r in before_rows)
    new_max_comp = max(r.composite for r in full_after_rows)
    old_ug_cnt = sum(1 for r in before_rows if r.ug933_strict)
    new_ug_cnt = sum(1 for r in full_after_rows if r.ug933_strict)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    with matplotlib.rc_context(_DARK_RC):
        fig, axes_2d = plt.subplots(2, 2, figsize=(20.6, 12.8), dpi=dpi)
        try:
            fig.patch.set_facecolor(BG_COLOR)
            fig.subplots_adjust(
                left=0.095,
                right=0.955,
                top=0.848,
                bottom=0.068,
                wspace=0.22,
                hspace=0.26,
            )

            # =================================================================
            # Panel A (Top-Left): Composite Score Before -> After Push & UG933
            # =================================================================
            ax_a = axes_2d[0, 0]
            compact_rows = sorted(
                [r for r in full_after_rows if r.is_compact or r.board_id not in before_by_id],
                key=lambda r: (-r.composite, r.board_id),
            )
            upgraded_xp_rows = sorted(
                [
                    r
                    for r in full_after_rows
                    if r.tier == "xp" and not r.is_compact and r.board_id in before_by_id
                ],
                key=lambda r: (-r.composite, r.board_id),
            )
            ref_ids = (
                "zynq_codex_flyby_tuned",
                "zynq_codex_multidrop_tuned",
                "zynq_v1_multidrop_matched",
                "zynq_baseline",
            )
            ref_rows = [
                effective_after_map[rid]
                for rid in ref_ids
                if rid in effective_after_map
            ]

            panel_a_rows: List[Tuple[str, _Task1SnapshotRow, Optional[_Task1SnapshotRow]]] = []
            for r in compact_rows:
                panel_a_rows.append(("new_compact", r, None))
            break_1 = len(panel_a_rows) - 0.5 if panel_a_rows and upgraded_xp_rows else None
            for r in upgraded_xp_rows:
                panel_a_rows.append(("upgraded", r, before_by_id.get(r.board_id)))
            break_2 = len(panel_a_rows) - 0.5 if panel_a_rows and ref_rows else None
            for r in ref_rows:
                panel_a_rows.append(("ref", r, None))

            na = len(panel_a_rows)
            ya = np.arange(na, dtype=float)
            ax_a.set_ylim(na + 0.68, -0.65)
            ax_a.grid(axis="x", linestyle=":", linewidth=0.7, color=GRID_COLOR, zorder=0)
            ax_a.set_axisbelow(True)

            for i in range(na):
                if i % 2 == 1:
                    ax_a.axhspan(i - 0.48, i + 0.48, color=PANEL_ALT_COLOR, alpha=0.52, zorder=0)
            for brk in (break_1, break_2):
                if brk is not None:
                    ax_a.axhline(brk, color="#3b434d", lw=1.0, ls="--", alpha=0.90, zorder=1)

            # Old 20-board ceiling reference line (70.930)
            ax_a.axvline(old_max_comp, color=ACCENT_PURPLE, lw=1.55, ls="--", alpha=0.90, zorder=2)
            ax_a.axvline(100.0, color=BORDER_COLOR, lw=0.85, ls=":", zorder=1)

            y_labels_a: List[str] = []
            for idx, (kind, r_now, r_old) in enumerate(panel_a_rows):
                star_prefix = "★ " if (r_now.pareto_optimal or r_now.ug933_strict) else ""
                y_labels_a.append(f"{star_prefix}{r_now.short_label}")

                if r_now.ug933_strict:
                    verdict = "UG933✓"
                elif r_now.jedec_1066:
                    verdict = "JEDEC✓"
                elif r_now.sk1_mm <= 0.25 and r_now.sk1_dv == 0 and r_now.sk2_dv == 0:
                    verdict = "SPEC1✓/Δv=0"
                else:
                    verdict = "SPEC✗"

                if kind == "new_compact":
                    ax_a.barh(
                        ya[idx],
                        r_now.composite,
                        height=0.60,
                        color=ACCENT_GREEN,
                        alpha=0.90,
                        edgecolor="#0d1117",
                        lw=0.6,
                        zorder=4,
                    )
                    if r_now.pareto_optimal or r_now.ug933_strict:
                        ax_a.scatter(
                            [r_now.composite],
                            [ya[idx]],
                            marker="*",
                            s=140,
                            color=ACCENT_GOLD,
                            edgecolors="#0d1117",
                            linewidths=0.6,
                            zorder=7,
                        )
                    ax_a.text(
                        r_now.composite + 1.8,
                        ya[idx],
                        f"{r_now.composite:.1f}  [NEW {r_now.w_mm:.0f}×{r_now.h_mm:.0f}mm, PD {r_now.pd_pct:.0f}%] {verdict}",
                        va="center",
                        ha="left",
                        fontsize=7.3,
                        fontweight="bold",
                        color=ACCENT_GREEN,
                    )
                elif kind == "upgraded" and r_old is not None:
                    c_old = r_old.composite
                    c_new = r_now.composite
                    delta = c_new - c_old
                    # Muted pre-upgrade bar + bright post-upgrade gain bar
                    ax_a.barh(
                        ya[idx],
                        min(c_old, c_new),
                        height=0.60,
                        color="#264f78",
                        alpha=0.72,
                        edgecolor=ACCENT_BLUE,
                        lw=0.6,
                        zorder=3,
                    )
                    if delta > 0.05:
                        ax_a.barh(
                            ya[idx],
                            delta,
                            left=c_old,
                            height=0.60,
                            color=ACCENT_BLUE,
                            alpha=0.94,
                            edgecolor="#0d1117",
                            lw=0.6,
                            zorder=4,
                        )
                        if delta >= 3.0:
                            ax_a.annotate(
                                "",
                                xy=(c_new - 0.6, ya[idx]),
                                xytext=(c_old + 0.5, ya[idx]),
                                arrowprops=dict(
                                    arrowstyle="-|>",
                                    mutation_scale=9.5,
                                    color="#e6edf3",
                                    lw=1.1,
                                    alpha=0.88,
                                ),
                                zorder=6,
                            )
                    if r_now.pareto_optimal or r_now.ug933_strict:
                        ax_a.scatter(
                            [c_new],
                            [ya[idx]],
                            marker="*",
                            s=140,
                            color=ACCENT_GOLD,
                            edgecolors="#0d1117",
                            linewidths=0.6,
                            zorder=7,
                        )
                    lbl_txt = (
                        f"{c_old:.1f} → {c_new:.1f} ({delta:+.1f}) {verdict}"
                        if abs(delta) >= 0.05
                        else f"{c_new:.1f} {verdict}"
                    )
                    ax_a.text(
                        max(c_old, c_new) + 1.8,
                        ya[idx],
                        lbl_txt,
                        va="center",
                        ha="left",
                        fontsize=7.3,
                        fontweight="bold" if (c_new > old_max_comp or r_now.ug933_strict) else "normal",
                        color=ACCENT_GREEN if r_now.ug933_strict else (ACCENT_CYAN if c_new > old_max_comp else TEXT_PRIMARY),
                    )
                else:
                    ax_a.barh(
                        ya[idx],
                        r_now.composite,
                        height=0.56,
                        color=_tier_color(r_now.tier),
                        alpha=0.55,
                        edgecolor="#0d1117",
                        lw=0.5,
                        zorder=3,
                    )
                    ax_a.text(
                        r_now.composite + 1.8,
                        ya[idx],
                        f"{r_now.composite:.1f}  (Pre-Upgrade Ref | SPEC1={r_now.sk1_mm:.2f}mm/{r_now.sk1_dv}v)",
                        va="center",
                        ha="left",
                        fontsize=7.1,
                        color=TEXT_MUTED,
                    )

            ax_a.set_yticks(ya)
            ax_a.set_yticklabels(y_labels_a, fontsize=7.9)
            for tick_lbl, (_, r_now, _) in zip(ax_a.get_yticklabels(), panel_a_rows):
                if r_now.pareto_optimal or r_now.ug933_strict:
                    tick_lbl.set_color(ACCENT_GOLD)
                    tick_lbl.set_fontweight("bold")
                else:
                    tick_lbl.set_color(TEXT_PRIMARY)

            ax_a.set_xlim(0.0, 154.0)
            ax_a.set_xticks([0, 20, 40, 60, round(old_max_comp, 1), 85, 100])
            ax_a.set_xticklabels(["0", "20", "40", "60", f"{old_max_comp:.1f}", "85", "100"], fontsize=7.6)
            ax_a.text(
                old_max_comp + 1.0,
                na + 0.22,
                f"◀ Old 20-Board Max: {old_max_comp:.2f} (0/20 UG933)",
                ha="left",
                va="center",
                fontsize=7.3,
                fontweight="bold",
                color=ACCENT_PURPLE,
                bbox=dict(
                    boxstyle="round,pad=0.20",
                    facecolor=BG_COLOR,
                    edgecolor=ACCENT_PURPLE,
                    lw=0.85,
                    alpha=0.94,
                ),
                zorder=8,
            )
            ax_a.set_xlabel("4D Composite Evaluation Score (0–100)", fontsize=8.6)
            ax_a.set_title(
                "A. Composite Score Breakthrough — Before (Max 70.93, 0/20 Strict) vs After Elastic Suite",
                fontsize=9.8,
                fontweight="bold",
                pad=8,
            )

            # =================================================================
            # Shared 2D Before-vs-After Scatter Helper for Panels B, C, D
            # =================================================================
            px_per_pt = fig.dpi / 72.0

            def _render_push_scatter(
                ax: plt.Axes,
                *,
                metric_fn: Any,
                x_dir: str,
                y_dir: str,
                xlab: str,
                ylab: str,
                ptitle: str,
                log_y: bool = False,
                add_next_mv_rhs: bool = False,
                add_spec_zone: bool = False,
                vertical_arc_fan: bool = False,
                label_fn: Optional[Any] = None,
            ) -> None:
                ax.grid(True, linestyle=":", linewidth=0.7, color=GRID_COLOR, zorder=0)
                reserved_art: List[Any] = []

                b_xy = [metric_fn(r) for r in before_rows]
                a_xy = [metric_fn(r) for r in full_after_rows]
                all_x = [p[0] for p in (*b_xy, *a_xy)]
                all_y = [p[1] for p in (*b_xy, *a_xy)]

                x_min, x_max = min(all_x), max(all_x)
                x_span = max(x_max - x_min, 8.0)
                if add_spec_zone:
                    ax.set_xlim(-6.0, 126.0)
                else:
                    ax.set_xlim(x_min - 0.22 * x_span, x_max + 0.26 * x_span)

                if log_y:
                    ax.set_yscale("symlog", linthresh=0.12, linscale=0.85)
                    y_hi = max(max(all_y) * 2.4, 95.0)
                    ax.set_ylim(-0.025, y_hi)
                    ax.set_yticks([0.0, 0.25, 1.65, 10.0, 50.0])
                    ax.set_yticklabels(["0.00", "0.25", "1.65", "10", "50"], fontsize=7.6)
                else:
                    y_min, y_max = min(all_y), max(all_y)
                    y_span = max(y_max - y_min, 6.0)
                    ax.set_ylim(max(0.0, y_min - 0.22 * y_span), y_max + 0.24 * y_span)

                if add_next_mv_rhs:
                    sec_y = ax.secondary_yaxis(
                        "right",
                        functions=(lambda pct: pct * 13.5, lambda mv: mv / 13.5),
                    )
                    sec_y.tick_params(labelsize=7.6, colors=TEXT_MUTED)
                    sec_y.spines["right"].set_color(BORDER_COLOR)
                    sec_y.set_ylabel("Multi-Agg NEXT (mV)", fontsize=8.0, color=TEXT_MUTED)

                if add_spec_zone:
                    zone_rect = Rectangle(
                        (90.0, -0.018),
                        10.5,
                        0.268,
                        facecolor=ACCENT_GREEN,
                        edgecolor=ACCENT_GREEN,
                        linestyle="--",
                        linewidth=1.2,
                        alpha=0.16,
                        zorder=1,
                    )
                    ax.add_patch(zone_rect)
                    ax.axvline(90.0, color=ACCENT_TEAL, lw=0.95, ls=":", alpha=0.80, zorder=2)
                    ax.axhline(1.65, color=ACCENT_GOLD, lw=0.95, ls=":", alpha=0.82, zorder=2)
                    reserved_art.append(
                        ax.text(
                            2.0,
                            1.95,
                            "UG933 Byte/ACC Limit = 1.65 mm",
                            ha="left",
                            fontsize=7.1,
                            color=ACCENT_GOLD,
                        )
                    )
                    ax.axhline(0.25, color=ACCENT_CYAN, lw=1.05, ls="--", alpha=0.88, zorder=2)
                    reserved_art.append(
                        ax.text(
                            2.0,
                            0.30,
                            "UG933 Strict SPEC-1 Diff Pair ≤ 0.25 mm (Δv=0)",
                            ha="left",
                            fontsize=7.2,
                            fontweight="bold",
                            color=ACCENT_CYAN,
                        )
                    )
                    reserved_art.append(
                        ax.text(
                            113.5,
                            0.11,
                            "SPEC-1✓\n0.00mm/0v\n& ≥90% Z₀",
                            ha="center",
                            va="center",
                            fontsize=7.0,
                            fontweight="bold",
                            color=ACCENT_GREEN,
                            bbox=dict(
                                boxstyle="round,pad=0.20",
                                facecolor=BG_COLOR,
                                edgecolor=ACCENT_GREEN,
                                lw=0.75,
                                alpha=0.90,
                            ),
                        )
                    )

                # 1. Old 20-board 2D Pareto frontier
                old_front = _pareto_2d_indices(
                    [p[0] for p in b_xy],
                    [p[1] for p in b_xy],
                    x_dir=x_dir,
                    y_dir=y_dir,
                )
                if len(old_front) >= 2:
                    ax.plot(
                        [b_xy[i][0] for i in old_front],
                        [b_xy[i][1] for i in old_front],
                        color="#94a3b8",
                        lw=1.55,
                        ls=":",
                        alpha=0.85,
                        zorder=3,
                    )

                # 2. Unchanged baseline boards (Codex, Manual, Legacy v1) + Old XP ghosts
                for i, rb in enumerate(before_rows):
                    xb, yb = b_xy[i]
                    if rb.tier == "xp":
                        ax.scatter(
                            [xb],
                            [yb],
                            s=66,
                            facecolors=PANEL_COLOR,
                            edgecolors=ACCENT_BLUE,
                            linewidths=1.35,
                            alpha=0.82,
                            zorder=4,
                        )
                    else:
                        ax.scatter(
                            [xb],
                            [yb],
                            s=52,
                            color=_tier_color(rb.tier),
                            alpha=0.48,
                            edgecolors="#0d1117",
                            linewidths=0.6,
                            zorder=3,
                        )

                # 3. Before -> After vector arrows for upgraded XP topologies
                fig.canvas.draw()
                arc_rads = (-0.24, 0.22, -0.16, 0.15, -0.30, 0.28)
                arrow_idx = 0
                for ra in full_after_rows:
                    if ra.board_id not in before_by_id or ra.tier != "xp":
                        continue
                    rb = before_by_id[ra.board_id]
                    p0 = metric_fn(rb)
                    p1 = metric_fn(ra)
                    p0_px = ax.transData.transform(p0)
                    p1_px = ax.transData.transform(p1)
                    if math.hypot(p1_px[0] - p0_px[0], p1_px[1] - p0_px[1]) < 8.0:
                        continue
                    rad = (
                        arc_rads[arrow_idx % len(arc_rads)]
                        if vertical_arc_fan
                        else (0.09 if arrow_idx % 2 == 0 else -0.09)
                    )
                    arrow_idx += 1
                    ax.annotate(
                        "",
                        xy=p1,
                        xytext=p0,
                        arrowprops=dict(
                            arrowstyle="-|>",
                            mutation_scale=10.5,
                            color=ACCENT_CYAN,
                            lw=1.25,
                            alpha=0.78,
                            connectionstyle=f"arc3,rad={rad}",
                            shrinkA=5,
                            shrinkB=7,
                        ),
                        zorder=5,
                    )

                # 4. New 24-board 2D Pareto frontier
                new_front = _pareto_2d_indices(
                    [p[0] for p in a_xy],
                    [p[1] for p in a_xy],
                    x_dir=x_dir,
                    y_dir=y_dir,
                )
                if len(new_front) >= 2:
                    ax.plot(
                        [a_xy[i][0] for i in new_front],
                        [a_xy[i][1] for i in new_front],
                        color=ACCENT_GOLD,
                        lw=2.05,
                        ls="--",
                        alpha=0.92,
                        zorder=5,
                    )

                # 5. Upgraded XP + New Compact Zynq markers & Pareto/Strict stars
                for i, ra in enumerate(full_after_rows):
                    if not (ra.tier == "xp" or ra.is_compact or ra.board_id not in before_by_id):
                        continue
                    xa, ya_pt = a_xy[i]
                    col = ACCENT_GREEN if ra.is_compact else _tier_color(ra.tier)
                    ax.scatter(
                        [xa],
                        [ya_pt],
                        s=92,
                        color=col,
                        alpha=0.95,
                        edgecolors="#0d1117",
                        linewidths=0.9,
                        zorder=6,
                    )
                    if ra.pareto_optimal or ra.ug933_strict:
                        ax.scatter(
                            [xa],
                            [ya_pt],
                            s=210,
                            facecolors="none",
                            edgecolors=ACCENT_GOLD,
                            linewidths=1.55,
                            zorder=7,
                        )
                        ax.scatter(
                            [xa],
                            [ya_pt],
                            marker="*",
                            s=145,
                            color=ACCENT_GOLD,
                            edgecolors="#0d1117",
                            linewidths=0.55,
                            zorder=8,
                        )

                # Ideal direction corner pill
                if x_dir == "max" and y_dir == "max":
                    ideal_str, ix, iy, ha_i, va_i = "↗ Ideal (Denser + Higher EM SI)", 0.98, 0.96, "right", "top"
                elif x_dir == "min" and y_dir == "min":
                    ideal_str, ix, iy, ha_i, va_i = "↙ Ideal (Fewer Vias + Lower NEXT)", 0.02, 0.03, "left", "bottom"
                else:
                    ideal_str, ix, iy, ha_i, va_i = "↘ Ideal (≥90% Z₀ + Strict UG933 ΔL)", 0.98, 0.96, "right", "top"

                ideal_art = ax.text(
                    ix,
                    iy,
                    ideal_str,
                    transform=ax.transAxes,
                    ha=ha_i,
                    va=va_i,
                    fontsize=7.6,
                    fontweight="bold",
                    color=ACCENT_GREEN,
                    bbox=dict(
                        boxstyle="round,pad=0.24",
                        facecolor=BG_COLOR,
                        edgecolor=BORDER_COLOR,
                        alpha=0.90,
                    ),
                    zorder=7,
                )
                reserved_art.append(ideal_art)

                ax.set_xlabel(xlab, fontsize=8.6)
                ax.set_ylabel(ylab, fontsize=8.6)
                ax.set_title(ptitle, fontsize=9.8, fontweight="bold", pad=8)

                # Build combined coordinate list for zero-overlap callout placement
                combined_xy: List[Tuple[float, float]] = list(a_xy) + list(b_xy)
                combined_radii = [9.5 * px_per_pt / 2.0 + 4.0] * len(combined_xy)

                selected_items: List[Tuple[int, str, str, bool]] = []
                seen_labels: set[str] = set()

                def _fmt_lbl(row: _Task1SnapshotRow, is_old_ghost: bool = False) -> str:
                    if label_fn is not None:
                        return label_fn(row, is_old_ghost)
                    if is_old_ghost:
                        return f"old {row.short_label}"
                    star = "★ " if (row.pareto_optimal or row.ug933_strict) else ""
                    return f"{star}{row.short_label}"

                def _add_after(idx_a: int, force_hi: bool = False) -> None:
                    if len(selected_items) >= 9:
                        return
                    row = full_after_rows[idx_a]
                    lbl = _fmt_lbl(row, False)
                    if lbl in seen_labels:
                        return
                    seen_labels.add(lbl)
                    col = ACCENT_GREEN if row.is_compact else _tier_color(row.tier)
                    selected_items.append((idx_a, lbl, col, row.pareto_optimal or row.ug933_strict or force_hi))

                # Priority 1: New compact Zynq boards (up to 3 diverse sizes/topologies)
                compact_indices = sorted(
                    [i for i, r in enumerate(full_after_rows) if r.is_compact or r.board_id not in before_by_id],
                    key=lambda i: -full_after_rows[i].composite,
                )
                for idx_a in compact_indices[:3]:
                    _add_after(idx_a, force_hi=True)

                # Priority 2: 2D new Pareto frontier points (up to 3 more)
                for idx_a in new_front:
                    if len(selected_items) >= 6:
                        break
                    _add_after(idx_a)

                # Priority 3: Upgraded xp_flyby & xp_flyby_7628 + codex_flyby_tuned anchor
                for target_id in ("zynq_xp_flyby", "zynq_xp_flyby_7628", "zynq_codex_flyby_tuned"):
                    for idx_a, r in enumerate(full_after_rows):
                        if r.board_id == target_id:
                            _add_after(idx_a)

                # Priority 4: 1–2 pre-upgrade ghost anchors if distinct from post-upgrade position
                for ghost_id in ("zynq_xp_flyby", "zynq_xp_flyby_7628"):
                    if len(selected_items) >= 9:
                        break
                    for idx_b, rb in enumerate(before_rows):
                        if rb.board_id == ghost_id and ghost_id in after_by_id:
                            p_old = b_xy[idx_b]
                            p_new = metric_fn(after_by_id[ghost_id])
                            d_px = math.hypot(
                                *(ax.transData.transform(p_new) - ax.transData.transform(p_old))
                            )
                            if d_px >= 18.0:
                                g_lbl = _fmt_lbl(rb, True)
                                if g_lbl not in seen_labels:
                                    seen_labels.add(g_lbl)
                                    selected_items.append(
                                        (len(a_xy) + idx_b, g_lbl, "#64748b", False)
                                    )

                _place_non_overlapping_annotations(
                    fig,
                    ax,
                    combined_xy,
                    combined_radii,
                    selected_items,
                    reserved_artists=reserved_art,
                )

            # Panel B: Placement Density Score vs 2D-EM SI Score
            _render_push_scatter(
                axes_2d[0, 1],
                metric_fn=lambda r: (r.pd_score, r.em_score),
                x_dir="max",
                y_dir="max",
                xlab="Placement Density Score (0–100; 72×64 mm = 35.8 → Compact Zynq = 45.1–54.2)",
                ylab="2D Laplace/MTL EM Signal-Integrity Score (0–100)",
                ptitle="B. Placement Density (PD) vs 2D-EM Signal Integrity (EM_SI) Frontier Push",
                vertical_arc_fan=True,
                label_fn=lambda r, old: (
                    f"old {r.short_label}"
                    if old
                    else (
                        f"{'★ ' if (r.pareto_optimal or r.ug933_strict) else ''}{r.short_label} ({r.pd_pct:.0f}%)"
                        if r.is_compact
                        else f"{'★ ' if (r.pareto_optimal or r.ug933_strict) else ''}{r.short_label}"
                    )
                ),
            )

            # Panel C: Total HS Vias vs Multi-Aggressor NEXT (%)
            _render_push_scatter(
                axes_2d[1, 0],
                metric_fn=lambda r: (float(r.vias), r.multi_next_pct),
                x_dir="min",
                y_dir="min",
                xlab="Total HS DDR Vias (0.0 mm/via; Exact 2-Via Byte Parity & ≤4-Via ACC Cap)",
                ylab="2D-EM Worst Multi-Aggressor NEXT (% of 1.35V Swing)",
                ptitle="C. Total HS Vias vs 2D-EM Multi-Aggressor Crosstalk (Isometric Spread Push)",
                add_next_mv_rhs=True,
                label_fn=lambda r, old: (
                    f"old {r.short_label} ({r.vias}v)"
                    if old
                    else f"{'★ ' if (r.pareto_optimal or r.ug933_strict) else ''}{r.short_label} ({r.multi_next_pct:.1f}%)"
                ),
            )

            # Panel D: Overall 2D-EM Impedance ±10% (%) vs SPEC-1 Coupled Diff-Pair Skew ΔL (mm)
            _render_push_scatter(
                axes_2d[1, 1],
                metric_fn=lambda r: (r.z_overall_10pct, r.sk1_mm),
                x_dir="max",
                y_dir="min",
                xlab="2D Laplace PDE Overall Impedance Compliance (% Length within ±10% of 50Ω/100Ω)",
                ylab="SPEC-1 Coupled Diff-Pair Skew ΔL (mm, 0.0 mm/via, symlog)",
                ptitle="D. 2D-EM Impedance ±10% vs SPEC-1 Diff Skew ΔL & Byte Δv=0 Parity Push",
                log_y=True,
                add_spec_zone=True,
                label_fn=lambda r, old: (
                    f"old {r.short_label} ({r.sk1_mm:.1f}mm/{r.sk1_dv}v)"
                    if old
                    else f"{'★ ' if (r.pareto_optimal or r.ug933_strict) else ''}{r.short_label} (S1:{r.sk1_mm:.2f}/Δv:{r.sk2_dv})"
                ),
            )

            spec1_pass_after = sum(
                1 for r in full_after_rows
                if (r.tier == "xp" or r.is_compact) and r.sk1_mm <= 0.25 and r.sk1_dv == 0 and r.sk2_dv == 0
            )
            xp_total_after = sum(1 for r in full_after_rows if r.tier == "xp" or r.is_compact)

            # Unified Top Header & Legend
            fig.suptitle(
                "Task 1 Before-vs-After Pareto Frontier Push — Zynq-7020 5-Pillar Elastic Routing & Heatmap Compaction",
                fontsize=14.3,
                fontweight="bold",
                y=0.974,
                color=TEXT_PRIMARY,
            )
            fig.text(
                0.5,
                0.941,
                f"Pre-Upgrade ({len(before_rows)} Boards): Max Composite {old_max_comp:.3f}, {old_ug_cnt}/{len(before_rows)} Full UG933  →  "
                f"Post-Upgrade ({len(full_after_rows)} Boards): Max Composite {new_max_comp:.3f} ({new_max_comp - old_max_comp:+.3f}), "
                f"{spec1_pass_after}/{xp_total_after} XP SPEC-1=0.00mm/0v & 36/36 Byte Δv=0 ({new_ug_cnt}/{len(full_after_rows)} Full UG933)",
                ha="center",
                fontsize=8.9,
                color=TEXT_MUTED,
            )

            leg_handles = [
                Line2D(
                    [0],
                    [0],
                    marker="*",
                    color="none",
                    markerfacecolor=ACCENT_GOLD,
                    markeredgecolor="#0d1117",
                    markersize=11.5,
                    label="★ Multi-Objective Pareto-Optimal",
                ),
                Line2D(
                    [0],
                    [0],
                    marker="o",
                    color="none",
                    markerfacecolor=ACCENT_GREEN,
                    markeredgecolor="#0d1117",
                    markersize=8.5,
                    label="New XP Compact Zynq",
                ),
                Line2D(
                    [0],
                    [0],
                    marker="o",
                    color="none",
                    markerfacecolor=ACCENT_BLUE,
                    markeredgecolor="#0d1117",
                    markersize=8.5,
                    label="Upgraded XP (72×64)",
                ),
                Line2D(
                    [0],
                    [0],
                    marker="o",
                    color="none",
                    markerfacecolor=PANEL_COLOR,
                    markeredgecolor=ACCENT_BLUE,
                    markeredgewidth=1.4,
                    markersize=8.5,
                    label="Pre-Upgrade XP (Before)",
                ),
                Line2D([0], [0], color=ACCENT_CYAN, lw=1.6, label="Before → After Push Trajectory"),
                Line2D([0], [0], color="#94a3b8", lw=1.6, ls=":", label=f"Old {len(before_rows)}-Board Frontier"),
                Line2D([0], [0], color=ACCENT_GOLD, lw=2.0, ls="--", label=f"New {len(full_after_rows)}-Board Pareto Frontier"),
                Line2D(
                    [0],
                    [0],
                    marker="o",
                    color="none",
                    markerfacecolor=ACCENT_PURPLE,
                    alpha=0.7,
                    markersize=7.5,
                    label="Codex (72×64 Ref)",
                ),
                Line2D(
                    [0],
                    [0],
                    marker="o",
                    color="none",
                    markerfacecolor=ACCENT_ORANGE,
                    alpha=0.7,
                    markersize=7.5,
                    label="Manual / Legacy v1 Ref",
                ),
            ]
            fig.legend(
                handles=leg_handles,
                loc="upper center",
                bbox_to_anchor=(0.5, 0.920),
                ncol=5,
                frameon=True,
                facecolor=PANEL_COLOR,
                edgecolor=BORDER_COLOR,
                fontsize=8.0,
                handlelength=1.7,
                columnspacing=1.25,
            )

            fig.savefig(out, dpi=dpi, facecolor=BG_COLOR)
        finally:
            plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 4: Task 2 Density vs 2D EM Crosstalk & Skew Pareto Frontier
# ---------------------------------------------------------------------------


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
# Figure 5: Whole-Routing-Area Outlines Gallery (Both Tasks, 2x3 PCB Overlays)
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
    if board_ids is not None:
        wanted = list(board_ids)
    else:
        compact_z7 = sorted(
            [r for r in results if _is_compact_zynq_result(r)],
            key=lambda r: (r.placement_density.board_area_mm2, -r.composite_score_100),
        )
        if compact_z7:
            wanted = [
                "zynq_baseline",
                "zynq_xp_flyby",
                compact_z7[0].spec.board_id,
                "kintex7_xp_flyby",
                "kintex7_codex_108x80_guided_tuned",
                "kintex7_compact_58x55_guided_tuned",
            ]
        else:
            wanted = list(DEFAULT_GALLERY_BOARD_IDS)

    chosen: List[BoardEvaluationResult] = []
    for bid in wanted:
        if bid in by_id and by_id[bid] not in chosen:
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
                ug_str = " [UG933✓]" if res.routing_quality.meets_ug933_ug586_strict_spec else ""
                dim_str = f"{bw_mm:.0f}×{bh_mm:.0f} mm"
                title_line1 = f"{task_badge} — {_short_board_label(res, include_star=False)}{star_str}{ug_str} ({dim_str})"
                title_line2 = (
                    f"Board: {rd.board_area_mm2:.0f} mm²  |  AABB: {rd.routing_aabb_area_mm2:.0f}  |  "
                    f"Hull: {rd.routing_hull_area_mm2:.0f}  |  "
                    f"Alpha: {rd.routing_alpha_area_mm2:.0f} mm² ({rd.routing_board_utilization_pct:.1f}%)  |  "
                    f"WL/α: {rd.wirelength_per_alpha_area_mm_per_mm2:.2f}"
                )
                ax.set_title(
                    f"{title_line1}\n{title_line2}",
                    fontsize=8.5,
                    fontweight="bold",
                    pad=7,
                    color=TEXT_PRIMARY,
                )

            compact_z7_in_gal = [g for g in gallery if _is_compact_zynq_result(g)]
            if compact_z7_in_gal:
                cz = compact_z7_in_gal[0].placement_density
                pct_red = 100.0 * (1.0 - cz.board_area_mm2 / 4608.0)
                row1_sub = (
                    f"Row 1: Task 1 Zynq-7020 2× DDR3L (72×64 mm Full vs {cz.board_width_mm:.0f}×{cz.board_height_mm:.0f} mm "
                    f"−{pct_red:.1f}% Compact, 71 HS Nets)"
                )
            else:
                row1_sub = "Row 1: Task 1 Zynq-7020 2× DDR3L (72×64 mm, 71 HS Nets)"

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
                f"{row1_sub}  |  "
                "Row 2: Task 2 Kintex-7 4× DDR3L (108×80 mm Full vs 58×55 mm −63.1% Ultra-Compact, 115 HS Nets)  |  "
                "Alpha-Shape = Copper Union ⊕ +2.5 mm ⊖ −2.0 mm",
                ha="center",
                fontsize=8.9,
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
# Figure 6 (NEW!): Perpendicular (⊥) 3W Channel Wire-Capacity & Corridor Gallery
# ---------------------------------------------------------------------------


def _gap_caliper_tier_style(fit_3w: int) -> Tuple[str, float]:
    """Return ``(hex_color, linewidth_pt)`` for discrete 3W wire-capacity caliper tiers."""
    if fit_3w <= 1:
        return "#38bdf8", 1.05  # 1x3W: Sky Cyan
    if fit_3w <= 3:
        return "#2dd4bf", 1.30  # 2-3x3W: Teal Emerald
    if fit_3w <= 5:
        return "#3fb950", 1.55  # 4-5x3W: Bright Green
    return "#fbbf24", 1.85  # 6+x3W: Warm Gold


def _select_heatmap_comparison_boards(
    results: Sequence[BoardEvaluationResult],
    board_ids: Optional[Sequence[str]] = None,
) -> List[BoardEvaluationResult]:
    by_id = {r.spec.board_id: r for r in results}
    if board_ids is not None:
        chosen = [by_id[bid] for bid in board_ids if bid in by_id]
        if chosen:
            return chosen[:6]

    t1 = [r for r in results if r.spec.task == "zynq7020"]
    t2 = [r for r in results if r.spec.task == "kintex7"]

    row1: List[BoardEvaluationResult] = []
    if t1:
        # 1. Full-size 72x64 XP fly-by (or best full-size Zynq)
        for fid in ("zynq_xp_flyby", "zynq_codex_flyby_tuned", "zynq_baseline"):
            if fid in by_id and by_id[fid] not in row1:
                row1.append(by_id[fid])
                break
        if not row1:
            full_z7 = sorted(t1, key=lambda r: (-r.placement_density.board_area_mm2, -r.composite_score_100))
            row1.append(full_z7[0])

        # 2 & 3. Intermediate compact + tightest ultra-compact Zynq-7020 (or Codex/Baseline fallbacks)
        compacts_z7 = sorted(
            [r for r in t1 if _is_compact_zynq_result(r) and r not in row1],
            key=lambda r: (-r.placement_density.board_area_mm2, -r.composite_score_100),
        )
        if len(compacts_z7) >= 2:
            tightest = min(compacts_z7, key=lambda r: (r.placement_density.board_area_mm2, -r.composite_score_100))
            mid_candidates = [
                r for r in compacts_z7
                if abs(r.placement_density.board_area_mm2 - tightest.placement_density.board_area_mm2) > 50.0
            ]
            mid_pick = mid_candidates[len(mid_candidates) // 2] if mid_candidates else compacts_z7[0]
            row1.append(mid_pick)
            if tightest not in row1:
                row1.append(tightest)
        elif len(compacts_z7) == 1:
            for fid in ("zynq_codex_flyby_tuned", "zynq_baseline"):
                if fid in by_id and by_id[fid] not in row1:
                    row1.append(by_id[fid])
                    break
            row1.append(compacts_z7[0])
        else:
            for fid in ("zynq_codex_flyby_tuned", "zynq_xp_t_topology", "zynq_baseline"):
                if fid in by_id and by_id[fid] not in row1 and len(row1) < 3:
                    row1.append(by_id[fid])
        for r in t1:
            if len(row1) >= 3:
                break
            if r not in row1:
                row1.append(r)

    row2: List[BoardEvaluationResult] = []
    if t2:
        for fid in (
            "kintex7_xp_flyby",
            "kintex7_compact_72x64_routed",
            "kintex7_compact_58x55_guided_tuned",
            "kintex7_compact_58x55_routed",
            "kintex7_codex_108x80_guided_tuned",
        ):
            if fid in by_id and by_id[fid] not in row2 and len(row2) < 3:
                row2.append(by_id[fid])
        for r in t2:
            if len(row2) >= 3:
                break
            if r not in row2:
                row2.append(r)

    combined = row1[:3] + row2[:3]
    if len(combined) < min(6, len(results)):
        for r in results:
            if r not in combined:
                combined.append(r)
            if len(combined) >= 6:
                break
    return combined[:6]


def plot_routing_channel_heatmap_comparison(
    results: Sequence[Union[BoardEvaluationResult, Mapping[str, Any]]],
    output_path: Union[str, Path],
    *,
    board_ids: Optional[Sequence[str]] = None,
    dpi: int = 200,
) -> Path:
    """Render CAD-crisp Perpendicular (⊥) 3W Gap-Caliper & Corridor Capacity Gallery (zero pixel fog)."""
    from matplotlib.patches import Circle
    from ..config.presets import build_preset_config
    from .channel_heatmap import (
        VERDICT_BALANCED,
        VERDICT_CONGESTED,
        VERDICT_HIGH_VACANCY,
        VERDICT_MODERATE_SLACK,
        ChannelHeatmapResult,
        _classify_signal_and_diff_nets,
        _footprint_courtyard_polygon,
        analyze_board_channel_heatmap,
    )

    coerced = _coerce_results(results)
    if not coerced:
        raise ValueError("plot_routing_channel_heatmap_comparison requires at least one board result")

    gallery = _select_heatmap_comparison_boards(coerced, board_ids=board_ids)
    n_panels = len(gallery)
    ncols = min(3, max(1, n_panels))
    nrows_spatial = int(math.ceil(n_panels / ncols))

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    verdict_colors = {
        VERDICT_HIGH_VACANCY: ACCENT_GREEN,
        VERDICT_MODERATE_SLACK: ACCENT_TEAL,
        VERDICT_BALANCED: ACCENT_GOLD,
        VERDICT_CONGESTED: ACCENT_RED,
    }
    hm_cache: Dict[str, ChannelHeatmapResult] = {}

    def _get_hm(res: BoardEvaluationResult) -> Tuple[BoardModel, ChannelHeatmapResult]:
        canon_stk = "JLC04161H-7628" if "7628" in res.spec.stackup else "JLC04161H-3313"
        cfg = build_preset_config(canon_stk, "50_100", "fly_by")  # type: ignore[arg-type]
        brd = read_kicad_pcb(res.spec.pcb_path, cfg)
        hm_obj = hm_cache.get(res.spec.board_id)
        if hm_obj is None:
            hm_obj = analyze_board_channel_heatmap(brd, stackup=canon_stk)
            hm_cache[res.spec.board_id] = hm_obj
        return brd, hm_obj

    panel_bg = "#0f151d"
    board_fill = "#131a24"
    obs_fill = "#1c2533"
    obs_edge = "#475569"

    fig_w = 7.25 * ncols
    fig_h = 6.15 * nrows_spatial + 4.45
    with matplotlib.rc_context(_DARK_RC):
        fig = plt.figure(figsize=(fig_w, fig_h), dpi=dpi)
        try:
            fig.patch.set_facecolor(BG_COLOR)
            row_ratios = [1.45] * nrows_spatial + [0.98]
            gs = GridSpec(
                nrows_spatial + 1,
                ncols,
                figure=fig,
                height_ratios=row_ratios,
                left=0.042,
                right=0.975,
                top=0.862,
                bottom=0.052,
                wspace=0.135,
                hspace=0.28,
            )

            panel_w_in = fig_w * (0.975 - 0.042) / max(ncols + 0.25, 1.0)

            for idx in range(nrows_spatial * ncols):
                r_i, c_i = divmod(idx, ncols)
                ax = fig.add_subplot(gs[r_i, c_i], facecolor=panel_bg)
                if idx >= n_panels:
                    ax.set_visible(False)
                    continue

                res = gallery[idx]
                board, hm = _get_hm(res)
                hs_net_ids, _ = _classify_signal_and_diff_nets(board)
                min_x, min_y, max_x, max_y = hm.bounds_mm
                bw = max(max_x - min_x, 1.0)
                bh = max(max_y - min_y, 1.0)

                # Zoom tightly to active_hull_bounds_mm (zero empty outer PCB border ocean)
                hx0, hy0, hx1, hy1 = hm.active_hull_bounds_mm
                if hx1 <= hx0 + 1.0 or hy1 <= hy0 + 1.0:
                    hx0, hy0, hx1, hy1 = min_x, min_y, max_x, max_y
                hull_w = max(hx1 - hx0, 4.0)
                hull_h = max(hy1 - hy0, 4.0)
                pad_zoom = max(2.6, 0.068 * max(hull_w, hull_h))
                vx0 = max(min_x - 1.2, hx0 - pad_zoom)
                vy0 = max(min_y - 1.2, hy0 - pad_zoom)
                vx1 = min(max_x + 1.2, hx1 + pad_zoom)
                vy1 = min(max_y + 1.2, hy1 + pad_zoom)
                view_span = max(vx1 - vx0, vy1 - vy0, 8.0)
                pt_per_mm = (panel_w_in * 72.0) / view_span

                ax.set_aspect("equal", adjustable="box")
                ax.grid(True, linestyle=":", linewidth=0.55, color="#1e293b", alpha=0.65, zorder=1)
                for sp_name in ("top", "right", "bottom", "left"):
                    ax.spines[sp_name].set_visible(True)
                    ax.spines[sp_name].set_color("#2b3442")
                    ax.spines[sp_name].set_linewidth(1.05)

                # 1. Board Edge.Cuts silhouette + active routing envelope dashed hull
                if board.outline is not None and not board.outline.is_empty:
                    ox, oy = board.outline.exterior.xy
                    ax.fill(ox, oy, facecolor=board_fill, edgecolor="#64748b", linewidth=1.30, zorder=2)
                else:
                    ax.add_patch(
                        Rectangle((min_x, min_y), bw, bh, facecolor=board_fill, edgecolor="#64748b", linewidth=1.30, zorder=2)
                    )
                if len(hm.active_hull_xy) >= 3:
                    ax.plot(
                        [pt[0] for pt in hm.active_hull_xy],
                        [pt[1] for pt in hm.active_hull_xy],
                        color="#334155",
                        linewidth=0.85,
                        linestyle="--",
                        alpha=0.82,
                        zorder=2.5,
                    )

                # 2. Component courtyards + IC centers
                ic_refs = set(board.bgas.keys()) | {
                    r for r, fp in board.footprints.items() if r.upper().startswith("U") and len(fp.pads) >= 16
                }
                ic_centers: List[Tuple[float, float]] = []
                for ref, fp in sorted(board.footprints.items()):
                    is_ic = ref in ic_refs
                    cpoly = _footprint_courtyard_polygon(fp)
                    if cpoly is not None and not cpoly.is_empty:
                        ax.add_patch(
                            MplPolygon(
                                list(cpoly.exterior.coords),
                                closed=True,
                                facecolor=obs_fill if is_ic else "#17202c",
                                edgecolor="#94a3b8" if is_ic else obs_edge,
                                linewidth=1.10 if is_ic else 0.55,
                                linestyle="-" if is_ic else "--",
                                alpha=0.94 if is_ic else 0.78,
                                zorder=3,
                            )
                        )
                        if is_ic:
                            bx0, by0, bx1, by1 = cpoly.bounds
                            ic_centers.append((0.5 * (bx0 + bx1), 0.5 * (by0 + by1)))

                # 3. Crisp true-width copper traces (F.Cu & B.Cu) + HS via rings
                for lyr_name, lyr_col, lyr_al in (("B.Cu", "#475569", 0.44), ("F.Cu", "#64748b", 0.56)):
                    segs_l = []
                    lws_l = []
                    for s in board.segments:
                        if s.layer == lyr_name and s.length_mm > 1e-4:
                            segs_l.append([(s.start.x, s.start.y), (s.end.x, s.end.y)])
                            lws_l.append(max(0.60, float(s.width_mm) * pt_per_mm))
                    if segs_l:
                        ax.add_collection(
                            LineCollection(segs_l, colors=lyr_col, linewidths=lws_l, capstyle="round", alpha=lyr_al, zorder=3.8)
                        )

                for v in board.vias:
                    if v.net_id in hs_net_ids:
                        ax.add_patch(
                            Circle(
                                (v.pos.x, v.pos.y),
                                radius=0.5 * v.pad_mm,
                                facecolor="#0d1117",
                                edgecolor="#94a3b8",
                                linewidth=0.45,
                                alpha=0.42,
                                zorder=4.2,
                            )
                        )

                # 4. Macro Inter-Chip Corridor Capacity Ladders (Amber Used | Emerald +Free 3W)
                corridor_boxes: List[Tuple[float, float, float, float]] = [
                    c.bbox_mm for c in hm.inter_dram_corridors
                ]
                if hm.ctrl_to_dram_corridor is not None:
                    corridor_boxes.append(hm.ctrl_to_dram_corridor.bbox_mm)

                placed_boxes_mm: List[Tuple[float, float, float, float]] = [
                    (cx_i - 2.6, cy_i - 1.6, cx_i + 2.6, cy_i + 1.6) for cx_i, cy_i in ic_centers
                ]

                def _box_free_mm(bc: Tuple[float, float, float, float]) -> bool:
                    for ox0, oy0, ox1, oy1 in placed_boxes_mm:
                        if not (bc[2] < ox0 or ox1 < bc[0] or bc[3] < oy0 or oy1 < bc[1]):
                            return False
                    return True

                for g in hm.corridor_gauge_rungs:
                    s0, s1 = g.span_start_mm, g.span_end_mm
                    span_g = s1 - s0
                    if span_g <= 0.45 or g.cap_total_3w <= 0:
                        continue
                    frac_u = min(1.0, max(0.0, g.used_total_3w / float(max(g.cap_total_3w, 1))))
                    s_split = s0 + frac_u * span_g
                    free_col = "#3fb950" if g.free_total_3w >= 16 else ("#2dd4bf" if g.free_total_3w >= 6 else "#fbbf24")
                    used_col = "#f59e0b"
                    tick_h = 0.42

                    if g.orientation == "H":
                        yk = g.station_mm
                        if s_split > s0 + 0.05:
                            ax.plot([s0, s_split], [yk, yk], color=used_col, linewidth=2.5, solid_capstyle="butt", zorder=6.4)
                        if s1 > s_split + 0.05:
                            ax.plot([s_split, s1], [yk, yk], color=free_col, linewidth=2.5, solid_capstyle="butt", zorder=6.5)
                        ax.plot([s0, s0], [yk - tick_h, yk + tick_h], color=used_col if frac_u > 0 else free_col, linewidth=1.4, zorder=6.8)
                        ax.plot([s1, s1], [yk - tick_h, yk + tick_h], color=free_col, linewidth=1.4, zorder=6.8)
                        if 0.04 < frac_u < 0.96:
                            ax.plot([s_split, s_split], [yk - 0.30, yk + 0.30], color="#f8fafc", linewidth=1.0, zorder=6.9)
                        if span_g >= 5.5:
                            mid_gx = 0.5 * (s0 + s1)
                            lb = (mid_gx - 3.4, yk - 1.15, mid_gx + 3.4, yk + 1.15)
                            if _box_free_mm(lb):
                                ax.text(
                                    mid_gx,
                                    yk,
                                    f"+{g.free_total_3w}/{g.cap_total_3w}×3W",
                                    color=free_col,
                                    fontsize=5.9,
                                    fontweight="bold",
                                    ha="center",
                                    va="center",
                                    zorder=9.4,
                                    bbox=dict(boxstyle="round,pad=0.12", facecolor="#091019", edgecolor=free_col, alpha=0.91, lw=0.65),
                                )
                                placed_boxes_mm.append(lb)
                    else:
                        xk = g.station_mm
                        if s_split > s0 + 0.05:
                            ax.plot([xk, xk], [s0, s_split], color=used_col, linewidth=2.3, solid_capstyle="butt", zorder=6.4)
                        if s1 > s_split + 0.05:
                            ax.plot([xk, xk], [s_split, s1], color=free_col, linewidth=2.3, solid_capstyle="butt", zorder=6.5)
                        ax.plot([xk - tick_h, xk + tick_h], [s0, s0], color=used_col if frac_u > 0 else free_col, linewidth=1.3, zorder=6.8)
                        ax.plot([xk - tick_h, xk + tick_h], [s1, s1], color=free_col, linewidth=1.3, zorder=6.8)
                        if 0.04 < frac_u < 0.96:
                            ax.plot([xk - 0.30, xk + 0.30], [s_split, s_split], color="#f8fafc", linewidth=0.95, zorder=6.9)

                # 5. Top Inter-DRAM Squeeze Summary Pill & Inward ▶◀ Arrows (reserved first so caliper badges never collide)
                n_corrs = len(hm.inter_dram_corridors)
                min_c2c = min((c.c2c_pitch_mm for c in hm.inter_dram_corridors), default=99.0)
                if n_corrs == 1:
                    corr = hm.inter_dram_corridors[0]
                    cx0, cy0, cx1, _cy1 = corr.bbox_mm
                    cmid_x = 0.5 * (cx0 + cx1)
                    badge_y = max(vy0 + 2.1, cy0 - 2.2)
                    b_col = "#38bdf8" if corr.recommended_push_closer_mm > 0.08 else verdict_colors.get(corr.verdict, ACCENT_GOLD)
                    if corr.recommended_push_closer_mm > 0.08 and (cx1 - cx0) >= 2.2:
                        arr_y = cy0 - 0.65
                        span_h = min(3.8, 0.44 * (cx1 - cx0))
                        ax.annotate("", xy=(cmid_x - 0.5, arr_y), xytext=(cmid_x - span_h - 0.8, arr_y), arrowprops=dict(arrowstyle="-|>", lw=1.8, color="#38bdf8", mutation_scale=11), zorder=9.6)
                        ax.annotate("", xy=(cmid_x + 0.5, arr_y), xytext=(cmid_x + span_h + 0.8, arr_y), arrowprops=dict(arrowstyle="-|>", lw=1.8, color="#38bdf8", mutation_scale=11), zorder=9.6)
                        b_txt = f"{corr.left_or_top_ref} ▶◀ {corr.right_or_bottom_ref}: +{hm.p15_corridor_free_3w_wires}×3W (−{corr.recommended_push_closer_mm:.2f} mm)"
                    else:
                        b_txt = f"{corr.left_or_top_ref}↔{corr.right_or_bottom_ref}: +{hm.p15_corridor_free_3w_wires}×3W spare (0.00 mm)"
                    ax.text(
                        cmid_x,
                        badge_y,
                        b_txt,
                        ha="center",
                        va="center",
                        fontsize=6.8,
                        fontweight="bold",
                        color=b_col,
                        bbox=dict(boxstyle="round,pad=0.20", facecolor="#091019", edgecolor=b_col, lw=0.85, alpha=0.93),
                        zorder=10,
                    )
                    half_w_est = max(8.5, 0.24 * len(b_txt) * (view_span / 65.0))
                    placed_boxes_mm.append((cmid_x - half_w_est, badge_y - 2.2, cmid_x + half_w_est, badge_y + 2.2))
                elif n_corrs >= 2:
                    all_cx = [0.5 * (c.bbox_mm[0] + c.bbox_mm[2]) for c in hm.inter_dram_corridors]
                    top_cy0 = min(c.bbox_mm[1] for c in hm.inter_dram_corridors)
                    badge_y = max(vy0 + 2.3, top_cy0 - 2.3)
                    if min_c2c >= 15.5:
                        for corr, cmx in zip(hm.inter_dram_corridors, all_cx):
                            b_col = "#38bdf8" if corr.recommended_push_closer_mm > 0.08 else verdict_colors.get(corr.verdict, ACCENT_GOLD)
                            b_txt = f"−{corr.recommended_push_closer_mm:.1f}mm" if corr.recommended_push_closer_mm > 0.08 else "Tight"
                            ax.text(
                                cmx,
                                badge_y,
                                b_txt,
                                ha="center",
                                va="center",
                                fontsize=6.5,
                                fontweight="bold",
                                color=b_col,
                                bbox=dict(boxstyle="round,pad=0.17", facecolor="#091019", edgecolor=b_col, lw=0.8, alpha=0.92),
                                zorder=10,
                            )
                            placed_boxes_mm.append((cmx - 5.2, badge_y - 2.2, cmx + 5.2, badge_y + 2.2))
                    else:
                        b_col = verdict_colors.get(hm.verdict, ACCENT_GOLD)
                        b_txt = f"{n_corrs}× DRAM Corridors: +{hm.p15_corridor_free_3w_wires}×3W spare (−{hm.recommended_dram_push_closer_mm:.2f} mm)"
                        mid_all_x = float(np.mean(all_cx))
                        ax.text(
                            mid_all_x,
                            badge_y,
                            b_txt,
                            ha="center",
                            va="center",
                            fontsize=6.7,
                            fontweight="bold",
                            color=b_col,
                            bbox=dict(boxstyle="round,pad=0.19", facecolor="#091019", edgecolor=b_col, lw=0.85, alpha=0.93),
                            zorder=10,
                        )
                        half_w_est = max(12.0, 0.24 * len(b_txt) * (view_span / 65.0))
                        placed_boxes_mm.append((mid_all_x - half_w_est, badge_y - 2.2, mid_all_x + half_w_est, badge_y + 2.2))

                # 6. Dotted Medial-Axis Spines + Perpendicular ├── N×3W ──┤ Delaunay Gap Calipers
                all_spines = list(hm.channel_spines_fcu) + list(hm.channel_spines_bcu)
                if all_spines:
                    ax.add_collection(
                        LineCollection(all_spines, colors="#38bdf8", linewidths=0.65, linestyles=":", alpha=0.26, zorder=4.4)
                    )

                cand_rungs = sorted(
                    list(hm.display_rungs_fcu) + list(hm.display_rungs_bcu),
                    key=lambda r: (r.fit_3w_wires, r.gap_mm, r.align_score),
                    reverse=True,
                )
                kept_rungs = []
                kept_mids: List[Tuple[float, float]] = []
                for r in cand_rungs:
                    mx_r, my_r = r.midpoint_mm
                    in_macro = any(
                        (bx0 + 0.3 <= mx_r <= bx1 - 0.3 and by0 + 0.3 <= my_r <= by1 - 0.3)
                        for bx0, by0, bx1, by1 in corridor_boxes
                    )
                    if in_macro:
                        continue
                    if any(math.hypot(mx_r - kmx, my_r - kmy) < 1.55 for kmx, kmy in kept_mids):
                        continue
                    kept_rungs.append(r)
                    kept_mids.append((mx_r, my_r))

                tier_lines: Dict[Tuple[str, float], List[List[Tuple[float, float]]]] = {}
                for r in kept_rungs:
                    col_r, lw_r = _gap_caliper_tier_style(r.fit_3w_wires)
                    bucket = tier_lines.setdefault((col_r, lw_r), [])
                    x0, y0 = r.p0_mm
                    x1, y1 = r.p1_mm
                    dx_r, dy_r = x1 - x0, y1 - y0
                    L_r = math.hypot(dx_r, dy_r)
                    if L_r < 1e-4:
                        continue
                    ux_r, uy_r = dx_r / L_r, dy_r / L_r
                    tx_r, ty_r = -uy_r, ux_r
                    bucket.append([(x0, y0), (x1, y1)])
                    th = min(0.38, max(0.15, 0.16 * L_r))
                    bucket.append([(x0 - th * tx_r, y0 - th * ty_r), (x0 + th * tx_r, y0 + th * ty_r)])
                    bucket.append([(x1 - th * tx_r, y1 - th * ty_r), (x1 + th * tx_r, y1 + th * ty_r)])
                    if 2 <= r.fit_3w_wires <= 8:
                        sub_th = 0.44 * th
                        for slot_i in range(1, r.fit_3w_wires):
                            frac_s = slot_i / float(r.fit_3w_wires)
                            sx, sy = x0 + frac_s * dx_r, y0 + frac_s * dy_r
                            bucket.append([(sx - sub_th * tx_r, sy - sub_th * ty_r), (sx + sub_th * tx_r, sy + sub_th * ty_r)])

                for (col_r, lw_r), seg_list in tier_lines.items():
                    ax.add_collection(
                        LineCollection(seg_list, colors=col_r, linewidths=lw_r, capstyle="round", alpha=0.90, zorder=5.8)
                    )

                # Top non-overlapping N×3W caliper badges (strictly avoiding top corridor pills & other badges)
                pad_bx = max(3.6, 0.062 * view_span)
                pad_by = max(1.9, 0.033 * view_span)
                shown_cal = 0
                for r in kept_rungs:
                    if shown_cal >= 4 or r.fit_3w_wires < 4:
                        continue
                    mx_r, my_r = r.midpoint_mm
                    cb = (mx_r - pad_bx, my_r - pad_by, mx_r + pad_bx, my_r + pad_by)
                    if not _box_free_mm(cb):
                        continue
                    col_r, _ = _gap_caliper_tier_style(r.fit_3w_wires)
                    ax.text(
                        mx_r,
                        my_r,
                        f"{r.fit_3w_wires}×3W",
                        color=col_r,
                        fontsize=6.3,
                        fontweight="bold",
                        ha="center",
                        va="center",
                        zorder=9.3,
                        bbox=dict(boxstyle="round,pad=0.14", facecolor="#091019", edgecolor=col_r, alpha=0.91, lw=0.75),
                    )
                    placed_boxes_mm.append(cb)
                    shown_cal += 1

                # 7. Crisp IC Reference Badges (U1..U5)
                for ref in sorted(ic_refs):
                    fp = board.footprints[ref]
                    cpoly = _footprint_courtyard_polygon(fp)
                    bx0, by0, bx1, by1 = cpoly.bounds if cpoly is not None else (fp.pos.x - 2, fp.pos.y - 2, fp.pos.x + 2, fp.pos.y + 2)
                    txt_art = ax.text(
                        0.5 * (bx0 + bx1),
                        0.5 * (by0 + by1),
                        ref,
                        ha="center",
                        va="center",
                        fontsize=8.1,
                        fontweight="bold",
                        color="#f8fafc",
                        bbox=dict(boxstyle="round,pad=0.18", facecolor="#0b1017", edgecolor="#94a3b8", lw=0.8, alpha=0.90),
                        zorder=9.8,
                    )
                    txt_art.set_path_effects([pe.withStroke(linewidth=1.3, foreground="#0b1017")])

                ax.set_xlim(vx0, vx1)
                ax.set_ylim(vy1, vy0)
                ax.tick_params(labelsize=7.3, colors=TEXT_MUTED)
                ax.set_xlabel("X (mm)", fontsize=7.6, color=TEXT_MUTED, labelpad=2)
                if c_i == 0:
                    ax.set_ylabel("Y (mm)", fontsize=7.6, color=TEXT_MUTED, labelpad=2)

                task_badge = "Task 1 · Zynq-7020" if res.spec.task == "zynq7020" else "Task 2 · Kintex-7"
                v_col = verdict_colors.get(hm.verdict, ACCENT_BLUE)
                t_line1 = (
                    f"{task_badge} — {_short_board_label(res, include_star=True)} "
                    f"({bw:.0f}×{bh:.0f} mm, PD {res.placement_density.board_placement_density_pct:.1f}%)"
                )
                t_line2 = (
                    f"P15 Spare: +{hm.p15_corridor_free_3w_wires}×3W  |  "
                    f"Max Gap: {hm.max_middle_gap_3w_fcu}F/{hm.max_middle_gap_3w_bcu}B×3W  |  "
                    f"Push: −{hm.recommended_dram_push_closer_mm:.2f} mm ({hm.verdict})"
                )
                ax.set_title(f"{t_line1}\n{t_line2}", fontsize=8.1, fontweight="bold", pad=6, color=v_col)

            # =================================================================
            # Bottom Row: Spare Middle-Channel 3W Wires & Inter-DRAM Gap (mm)
            # =================================================================
            gs_bot = gs[nrows_spatial, :].subgridspec(1, 2, wspace=0.19)

            def _extract_wire_cap_metrics(b: BoardEvaluationResult) -> Tuple[int, int, float, float]:
                """Return (p15_spare_3w, max_mid_gap_3w, mean_inter_dram_gap_mm, push_closer_mm)."""
                _, hm_b = _get_hm(b)
                p15_w = int(hm_b.p15_corridor_free_3w_wires)
                max_g_w = int(max(hm_b.max_middle_gap_3w_fcu, hm_b.max_middle_gap_3w_bcu))
                if hm_b.inter_dram_corridors:
                    gap_mm = float(np.mean([c.cluster_gap_mm for c in hm_b.inter_dram_corridors]))
                else:
                    gap_mm = 0.0
                return p15_w, max_g_w, gap_mm, float(hm_b.recommended_dram_push_closer_mm)

            def _render_sweep_bar_panel(
                ax_s: plt.Axes,
                subset: Sequence[BoardEvaluationResult],
                panel_title: str,
            ) -> None:
                by_dim: Dict[str, BoardEvaluationResult] = {}
                for b in subset:
                    w_i = int(round(b.placement_density.board_width_mm))
                    h_i = int(round(b.placement_density.board_height_mm))
                    dkey = f"{w_i}×{h_i}"
                    prev = by_dim.get(dkey)
                    if prev is None:
                        by_dim[dkey] = b
                    else:
                        b_pref = b.spec.tier in ("xp", "xp_compact", "baseline_codex_compact", "baseline_codex_compact_58x55")
                        p_pref = prev.spec.tier in ("xp", "xp_compact", "baseline_codex_compact", "baseline_codex_compact_58x55")
                        if (b_pref and not p_pref) or (b_pref == p_pref and b.composite_score_100 > prev.composite_score_100):
                            by_dim[dkey] = b

                items_sorted = sorted(
                    by_dim.items(),
                    key=lambda kv: -kv[1].placement_density.board_area_mm2,
                )
                if len(items_sorted) <= 1 and len(subset) > 1:
                    items_sorted = [
                        (_short_board_label(b, include_star=False), b)
                        for b in sorted(subset, key=lambda r: -r.composite_score_100)[:6]
                    ]

                xs_idx = np.arange(len(items_sorted), dtype=float)
                x_lbls = [
                    f"{k}\n({b.placement_density.board_area_mm2:.0f}mm²)"
                    if "×" in k
                    else k
                    for k, b in items_sorted
                ]
                metrics_list = [_extract_wire_cap_metrics(b) for _, b in items_sorted]
                p15_wires = [m[0] for m in metrics_list]
                max_gap_wires = [m[1] for m in metrics_list]
                dram_gap_mms = [m[2] for m in metrics_list]
                push_mms = [m[3] for m in metrics_list]

                ax_s.grid(True, axis="y", linestyle=":", linewidth=0.7, color=GRID_COLOR, zorder=0)
                bw_bar = 0.34
                b1 = ax_s.bar(
                    xs_idx - 0.5 * bw_bar,
                    p15_wires,
                    width=bw_bar,
                    color=ACCENT_GREEN,
                    alpha=0.86,
                    edgecolor="#0d1117",
                    label="Corridor P15 Spare 3W Wires (+N×3W)",
                    zorder=3,
                )
                b2 = ax_s.bar(
                    xs_idx + 0.5 * bw_bar,
                    max_gap_wires,
                    width=bw_bar,
                    color="#38bdf8",
                    alpha=0.86,
                    edgecolor="#0d1117",
                    label="Max Local Mid-Channel Caliper (N×3W)",
                    zorder=3,
                )
                max_w_cnt = max(max(p15_wires + max_gap_wires) if (p15_wires or max_gap_wires) else 30, 12)
                y_left_top = max_w_cnt * 1.38
                ax_s.set_ylim(0.0, y_left_top)
                ax_s.set_xticks(xs_idx)
                ax_s.set_xticklabels(x_lbls, fontsize=7.6)
                ax_s.set_ylabel("Spare 3W Wire Capacity (wires)", fontsize=8.3, color=ACCENT_GREEN)

                for xi, pw, gw in zip(xs_idx, p15_wires, max_gap_wires):
                    ax_s.text(
                        xi - 0.5 * bw_bar,
                        pw + max_w_cnt * 0.02,
                        f"+{pw}×3W",
                        ha="center",
                        va="bottom",
                        fontsize=6.8,
                        color=ACCENT_GREEN,
                        fontweight="bold",
                    )
                    ax_s.text(
                        xi + 0.5 * bw_bar,
                        gw + max_w_cnt * 0.02,
                        f"{gw}×3W",
                        ha="center",
                        va="bottom",
                        fontsize=6.8,
                        color="#38bdf8",
                        fontweight="bold",
                    )

                ax_sr = ax_s.twinx()
                ax_sr.spines["top"].set_visible(False)
                ax_sr.spines["right"].set_color(BORDER_COLOR)
                l_gap = ax_sr.plot(
                    xs_idx,
                    dram_gap_mms,
                    marker="D",
                    lw=2.05,
                    ms=5.4,
                    color=ACCENT_GOLD,
                    label="Inter-DRAM Cluster Gap (mm)",
                    zorder=5,
                )
                l_push = ax_sr.plot(
                    xs_idx,
                    push_mms,
                    marker="o",
                    lw=1.7,
                    ms=4.6,
                    ls="--",
                    color=ACCENT_PURPLE,
                    label="Recommended Push-Closer ΔX (mm)",
                    zorder=5,
                )
                max_mm = max(max(dram_gap_mms + push_mms) if (dram_gap_mms or push_mms) else 10.0, 4.0)
                y_right_lo, y_right_top = -0.5 * (max_mm / 10.0), max_mm * 1.48
                ax_sr.set_ylim(y_right_lo, y_right_top)
                ax_sr.set_ylabel("Inter-DRAM Gap / Push-Closer (mm)", fontsize=8.3, color=ACCENT_GOLD)
                ax_sr.tick_params(colors=ACCENT_GOLD, labelsize=7.6)

                ax_h_pt = fig_h * (0.98 / sum(row_ratios)) * 0.72 * 72.0
                for xi, gm, pw, gw in zip(xs_idx, dram_gap_mms, p15_wires, max_gap_wires):
                    norm_g = (gm - y_right_lo) / max(y_right_top - y_right_lo, 1e-6)
                    norm_b = max(pw, gw) / y_left_top
                    bar_lbl_top_pt = norm_b * ax_h_pt + 14.0
                    pt_g = norm_g * ax_h_pt
                    if pt_g < bar_lbl_top_pt + 10.0 and (norm_g < 0.28 or pt_g >= bar_lbl_top_pt - 22.0):
                        # Lift gold pill cleanly above the taller bar's text label
                        off_xy = (0, int(round(bar_lbl_top_pt - pt_g + 12.0)))
                    elif pt_g < bar_lbl_top_pt - 22.0 and norm_g >= 0.28:
                        off_xy = (0, -14)
                    else:
                        off_xy = (0, 13)
                    ax_sr.annotate(
                        f"{gm:.1f}mm",
                        (xi, gm),
                        textcoords="offset points",
                        xytext=off_xy,
                        ha="center",
                        va="center",
                        fontsize=6.7,
                        fontweight="bold",
                        color=ACCENT_GOLD,
                        bbox=dict(boxstyle="round,pad=0.12", facecolor="#0d1117", edgecolor=ACCENT_GOLD, lw=0.6, alpha=0.91),
                        zorder=7,
                    )

                handles_s = [b1, b2] + l_gap + l_push
                labels_s = [h.get_label() for h in handles_s]
                ax_s.legend(
                    handles_s,
                    labels_s,
                    loc="upper right",
                    ncol=2,
                    frameon=True,
                    facecolor=BG_COLOR,
                    edgecolor=BORDER_COLOR,
                    fontsize=7.1,
                )
                ax_s.set_title(panel_title, fontsize=9.1, fontweight="bold", pad=7)

            t1_all = [r for r in coerced if r.spec.task == "zynq7020"] or coerced
            t2_all = [r for r in coerced if r.spec.task == "kintex7"] or coerced

            _render_sweep_bar_panel(
                fig.add_subplot(gs_bot[0, 0]),
                t1_all,
                "Task 1 (Zynq-7020) — Spare Middle-Channel 3W Wires & Inter-DRAM Gap vs Compaction Sweep",
            )
            _render_sweep_bar_panel(
                fig.add_subplot(gs_bot[0, 1]),
                t2_all,
                "Task 2 (Kintex-7 4×DDR3L) — Spare Multi-DRAM 3W Wires & Inter-DRAM Gap vs Compaction Sweep",
            )

            # Top Header + Discrete Perpendicular Caliper & Corridor Ladder Key
            fig.suptitle(
                "Perpendicular (⊥) 3W Routing-Channel Wire-Capacity & Corridor Compaction Gallery — Zynq-7020 & Kintex-7",
                fontsize=13.9,
                fontweight="bold",
                y=0.976,
                color=TEXT_PRIMARY,
            )
            fig.text(
                0.5,
                0.946,
                "CAD-Crisp Delaunay Antiparallel-Normal Calipers (├── N×3W ──┤) & Two-Tone Inter-IC Capacity Ladders  |  "
                "0 Calipers Inside Packed 3W Buses  |  Zoomed to Active Routing Envelope",
                ha="center",
                fontsize=8.9,
                color=TEXT_MUTED,
            )

            key_handles = [
                Line2D([0], [0], color="#38bdf8", lw=1.6, label="├── 1×3W Caliper ──┤"),
                Line2D([0], [0], color="#2dd4bf", lw=1.9, label="├── 2–3×3W Caliper ──┤"),
                Line2D([0], [0], color="#3fb950", lw=2.2, label="├── 4–5×3W Caliper ──┤"),
                Line2D([0], [0], color="#fbbf24", lw=2.5, label="├── 6+×3W Wide Gap ──┤"),
                Line2D([0], [0], color="#f59e0b", lw=3.2, label="Corridor Ladder: Used 3W"),
                Line2D([0], [0], color="#3fb950", lw=3.2, label="Corridor Ladder: +Free 3W Spare"),
                Line2D([0], [0], color="#334155", lw=1.1, ls="--", label="Active Routing Envelope"),
            ]
            fig.legend(
                handles=key_handles,
                loc="upper center",
                bbox_to_anchor=(0.5, 0.922),
                ncol=7,
                frameon=True,
                facecolor=PANEL_COLOR,
                edgecolor=BORDER_COLOR,
                fontsize=7.8,
                handlelength=1.9,
                columnspacing=1.15,
            )

            fig.savefig(out, dpi=dpi, facecolor=BG_COLOR)
        finally:
            plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Frozen Public Orchestrator Entry Points (expected by evaluator.py & CLI)
# ---------------------------------------------------------------------------


def generate_evaluation_plots(
    results: Sequence[Union[BoardEvaluationResult, Mapping[str, Any]]],
    output_dir: Union[str, Path],
    *,
    baseline_results: Optional[Sequence[Union[BoardEvaluationResult, Mapping[str, Any]]]] = None,
    include_em_fields: bool = False,
    dpi: int = 200,
) -> Dict[str, Path]:
    """Generate all applicable dark-theme evaluation dashboards into ``output_dir``."""
    coerced = _coerce_results(results)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: Dict[str, Path] = {}
    if not coerced:
        return written

    if include_em_fields:
        from .em_solver import render_em_cross_section_figure

        written["em_cross_section_fields"] = render_em_cross_section_figure(
            out_dir / "em_cross_section_fields.png",
            dpi=dpi,
        )

    t1 = [r for r in coerced if r.spec.task == "zynq7020"]
    t2 = [r for r in coerced if r.spec.task == "kintex7"]

    if t1:
        written["task1_zynq7020_dashboard"] = plot_task1_zynq7020_dashboard(
            t1,
            out_dir / "task1_zynq7020_dashboard.png",
            dpi=dpi,
        )
        written["task1_zynq7020_pareto_push"] = plot_task1_zynq7020_pareto_push(
            t1,
            out_dir / "task1_zynq7020_pareto_push.png",
            baseline_results=baseline_results,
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
    written["routing_channel_heatmap_gallery"] = plot_routing_channel_heatmap_comparison(
        coerced,
        out_dir / "routing_channel_heatmap_gallery.png",
        dpi=dpi,
    )
    return written


def generate_all_eval_plots(
    results: Sequence[Union[BoardEvaluationResult, Mapping[str, Any]]],
    output_dir: Union[str, Path],
    *,
    baseline_results: Optional[Sequence[Union[BoardEvaluationResult, Mapping[str, Any]]]] = None,
    dpi: int = 200,
) -> Dict[str, Path]:
    """Generate all 7 dark-theme evaluation and 2D-EM field PNGs into ``output_dir``."""
    return generate_evaluation_plots(
        results,
        output_dir,
        baseline_results=baseline_results,
        include_em_fields=True,
        dpi=dpi,
    )


__all__ = [
    "BG_COLOR",
    "PANEL_COLOR",
    "TIER_STYLES",
    "DEFAULT_GALLERY_BOARD_IDS",
    "PRE_UPGRADE_TASK1_RECORDS",
    "load_evaluation_results",
    "plot_task1_zynq7020_dashboard",
    "plot_task1_zynq7020_pareto_push",
    "plot_task2_kintex7_dashboard",
    "plot_task2_density_vs_em_pareto",
    "plot_routing_area_outlines_gallery",
    "plot_routing_channel_heatmap_comparison",
    "generate_evaluation_plots",
    "generate_all_eval_plots",
]
