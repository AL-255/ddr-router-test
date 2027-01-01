"""Stage 6 — Unified Hybrid XP + 5-Pillar Elastic DDR3/DDR3L routing pipeline.

Orchestrates the 6-stage Hybrid XP + Elastic Spring LP engine across ALL 5 topologies
(``fly_by``, ``t_topology``, ``daisy_chain``, ``star``, ``multidrop``) for BOTH:
  - Profile 1: Zynq-7020 (``XC7Z020-CLG400`` + 2× DDR3L ``U2..U3``, 71 HS nets, ``BYTE0..3``)
  - Profile 2: Kintex-7 (``XC7K325T-FFG900`` + 4× inline DDR3L ``U2..U5``, 115 HS nets, ``BYTE0..7``)

Zero legacy ``grid_pathfinder`` fallback:
  1.   ``ordered_escape.run_ordered_escape``        — Target-aware OER + joint intra-byte DQ pin-swap
  1.5. ``diff_pair_backbone.synthesize_coupled_diff_backbones`` — Continuous-mm atomic coupled
       ``CK`` & ``DQS0..3`` diff-pair backbones (``0.120/0.180 mm`` ``3313``, ``0.200/0.180 mm``
       ``7628``) with paired symmetric dogbone vias and pre-reserved trombone bays
  2.   ``sketch_planner.plan_sketch_corridors``     — CDT free-space graph & 5-topology corridors/bays
  3/4. ``native_router.route_with_native_octilinear`` — Generalized C++17 ARM64 Dial-bucket octilinear
       corridor & atomic 2-6 net neighborhood rip-up router with elastic search forces,
       ``--exact-data-vias 2``, ``--open-r2 6/16``, and ``In2.Cu`` macro-void avoidance
  4.5/5. 4-Step Elastic Spring LP & Uncontrolled-Via (``0.0 ps/via``) 2D-EM Tuning Loop:
       - ``prune_and_merge_barrels`` (4-state data-via preservation + locked diff protection)
       - ``elastic_tauten_and_open_channels`` (pre-target tautening, channel opening, via micro-slide)
       - ``retune_coupled_diff_backbones`` (longitudinal trombone breathing + ``<= 0.02 mm`` phase trim)
       - ``elastic_length_breathe_and_plow_accordions`` (``45°`` dogleg breathing + neighbor-plowing
         ``>= 3.5W`` accordions + sub-mm ``45°`` trapezoid fine-trim)
       - ``elastic_isometric_crosstalk_spread`` (multi-tier ``<2W..7W`` EM repulsion under hard
         ``|ΔL_net| <= 0.05 mm`` length conservation & rigid-unit coupled diff shift)
       - ``maximize_safe_trace_widths`` (fine ``0.005 mm`` impedance ladder) + ``0.15 mm``-lattice
         inner-plane-safe ``place_gnd_stitching_vias`` (``<= 1.48 mm``, ``>= 90-98%`` coverage)
  6.   Lossless KiCad 10 writer -> ``save_filled_planes`` -> ``require_connected_dual_drc``
       (0/0 DRC BOTH as-saved & refilled, 125/125 or 223/223 sink paths) -> ``hs_auditor`` ->
       dual/split-layer renders (``by_layer``, ``by_group``, ``layer_vs_group``, ``fcu_bcu_by_group``).
"""

from __future__ import annotations

import math
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

import numpy as np
from shapely import STRtree, affinity, distance
from shapely.geometry import LineString, Point, box
from shapely.geometry.base import BaseGeometry

from ..config.presets import build_preset_config
from ..config.schema import RouterConfig
from ..escape.pin_swap import apply_pin_swaps_to_board
from ..eval.channel_heatmap import analyze_board_channel_heatmap
from ..io.kicad_reader import read_kicad_pcb
from ..io.kicad_writer import write_kicad_pcb
from ..length_tune.delay_model import DelayModel
from ..length_tune.meander_synth import ObstacleIndex
from ..model.board import BoardModel, Pad
from ..model.geometry import Point2D, TraceSegment, Via
from ..model.netlist import SignalClass
from ..model.solution import PinSwapMap, RoutingSolution
from ..pipeline import _sync_kicad_project_file
from ..topology import resolve_dram_order, synthesize_topologies
from ..topology.base import is_vtt_termination_passive, resolve_source_ref
from ..verify.channel_capacity import analyze_channel_capacity
from ..verify.hs_auditor import HighSpeedAuditReport, audit_kicad_pcb
from ..verify.kicad_drc import DRCReport
from ..verify.renderer import render_board_views
from .accordion_tuner import (
    equalize_diff_pair_phase,
    synthesize_diff_pair_accordion,
    synthesize_se_accordion,
    tune_em_uncontrolled_via_accordions,
    tune_xp_accordions,
)
from .bus_untangler import place_gnd_stitching_vias
from .diff_pair_backbone import (
    DiffBackbonePlan,
    assign_strobe_layers,
    retune_coupled_diff_backbones,
    synthesize_coupled_diff_backbones,
)
from .elastic_optimizer import (
    ElasticOptimizationReport,
    elastic_isometric_crosstalk_spread,
    elastic_length_breathe_and_plow_accordions,
    elastic_tauten_and_open_channels,
    raise_coupled_diff_targets_with_plow,
)
from .native_router import NativeRouteResult, route_with_native_octilinear
from .ordered_escape import run_ordered_escape
from .spatial import BoundsIndex
from .sink_trim import trim_sink_lengths
from .impedance_trim import adjust_se_widths
from .local_detour import repair_crossings
from .clock_trim import recenter_clock
from .local_bridge import repair_bridges
from .clearance_repair import repair_clearance
from .post_optimize import (
    DualDrcReport,
    NON_CU_LAYER,
    THROUGH_ALL_LAYERS,
    _LAYERS,
    _LAYER_IDX,
    _board_plane_layers,
    _board_signal_layers,
    _expand_vias_for_delay_model,
    _nominal_width_for_net,
    _pad_layer_code,
    lp_channel_spread_and_pretune,
    maximize_safe_trace_widths,
    prune_and_merge_barrels,
    check_connected_dual_drc,
    save_filled_planes,
)
from .sketch_planner import plan_sketch_corridors
from .types import (
    AccordionBay,
    AccordionTuningResult,
    BundleMember,
    OrderedEscapeResult,
    SketchCorridor,
    SketchPlan,
    XPConfig,
    count_non_obtuse_bends,
)


@dataclass
class XPPipelineOptions:
    """Runtime parameters for ``run_xp_pipeline``."""

    enable_pin_swap: bool = True
    optimize_dq_assignment: bool = False
    enable_lp_spread: bool = True
    enable_accordions: bool = True
    trim_byte_limit_mm: float = 1.65
    trim_command_limit_mm: float = 20.0
    trim_pair_limit_mm: float = 0.25
    trim_byte_limit_ps: Optional[float] = None
    trim_command_limit_ps: Optional[float] = None
    trim_pair_limit_ps: Optional[float] = None
    trim_min_coupled_pct: float = 80.0
    trim_min_se_pct: float = 0.0
    repair_crossings: bool = False
    skip_unroutable_tuning: bool = False
    enable_clock_recenter: bool = False
    enable_gnd_stitching: bool = True
    persist_filled_planes: bool = True
    run_drc: bool = True
    strict_dual_drc: bool = False  # If True, raises ValueError when dual-DRC fails
    grid_step_mm: float = 0.10
    max_pf_iters: int = 160  # Forwarded as native C++ max_iters when >= 60
    max_exp_per_edge: int = 35000  # Retained for backwards API compatibility
    h_weight: float = 1.20  # Retained for backwards API compatibility
    native_style: str = "compact"
    native_seed: int = 1
    native_portfolio: int = 1
    max_byte_vias: Optional[int] = None
    max_acc_vias: Optional[int] = None
    per_net_corridors: Optional[Dict[int, List[Tuple[float, float, float, float, int, int]]]] = None
    native_retry_seeds: Tuple[int, ...] = (7, 19)
    native_via_cost: int = 420
    native_spread: int = 6
    native_ortho_bias: int = 0
    native_inner_bonus: int = 0
    data_inner_cost: int = 0
    strobe_layers: Optional[Dict[int, str]] = None
    compact_escapes: bool = False
    native_max_iters: int = 150
    native_refine_rounds: int = 0
    native_timeout_sec: float = 160.0
    use_sketch_guidance: bool = True
    max_accordion_amplitude_mm: float = 4.8
    render_dir: Optional[Path] = None
    render_prefix: Optional[str] = None
    render_zoom: float = 4.0
    kicad_cli: Optional[Path] = None
    verbose: bool = True

    # 5-Pillar Elastic, Self-Calibration & Continuous-mm Coupled Diff-Backbone Controls
    auto_calibrate: bool = True
    enable_coupled_diff_backbones: Optional[bool] = None  # None = auto for >= 1 DRAM & >= 15 HS nets
    enable_elastic_opt: bool = True
    exact_data_vias: Optional[int] = None  # None = auto (2 when diff backbones active, else 0)
    open_r2: Optional[int] = None  # None = auto-calibrated from (w_se + 2 * min_clr) / 0.10
    avoid_in2_voids: bool = True
    in2_void_penalty: int = 12
    backbone_extra_slack_mm: Optional[Union[float, Dict[str, float]]] = None
    reserve_bay_keepouts: bool = True
    dqs_margin_mm: float = 0.55
    ck_margin_mm: Optional[float] = None  # None = auto (1.10 for 7628, 0.40 for 3313)
    byte_clamp_mm: float = 0.25
    acc_clamp_mm: Optional[float] = None  # None = auto (1.10 for 7628, 0.40 for 3313)
    elastic_tauten_rounds: int = 4
    elastic_breathe_rounds: int = 4
    elastic_plow_rounds: int = 4
    elastic_xtalk_rounds: int = 4

    # RL Channel-Planning & Fan-Out Strategy Hooks (all backward-compatible defaults)
    softbox_pad_lateral_mm: Optional[float] = None
    softbox_pad_far_mm: Optional[float] = None
    softbox_out_penalty: int = 8
    hub_normal_offset_ratio: float = 0.50
    corridor_penalty_scale: float = 1.0
    neck_collar_scale: float = 1.0
    fanout_strategy: Optional[str] = None
    enable_two_phase_length_matching: bool = False
    enable_auto_dqs_pre_expansion: bool = False
    enable_joint_per_net_corridors: bool = False


@dataclass
class XPPipelineResult:
    """Complete verified result bundle from ``run_xp_pipeline``."""

    input_pcb: Path
    output_pcb: Path
    topology_mode: str
    stackup_preset: str
    runtime_s: float
    stage_timings_s: Dict[str, float]
    escape_result: Optional[OrderedEscapeResult]
    sketch_plan: Optional[SketchPlan]
    solution: RoutingSolution
    audit_report: HighSpeedAuditReport
    native_result: Optional[NativeRouteResult] = None
    tuning_result: Optional[AccordionTuningResult] = None
    drc_report: Optional[DRCReport] = None
    dual_drc_report: Optional[DualDrcReport] = None
    rendered_views: Dict[str, Path] = field(default_factory=dict)
    routed_net_count: int = 0
    total_net_count: int = 0
    non_obtuse_bends: int = 0
    total_bends: int = 0
    total_ddr_vias: int = 0
    max_byte_lane_vias: int = 0
    gnd_stitching_vias_added: int = 0
    cap_warnings: List[str] = field(default_factory=list)
    backbone_plan: Optional[DiffBackbonePlan] = None
    elastic_reports: Dict[str, ElasticOptimizationReport] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        drc_ok = True if self.drc_report is None else self.drc_report.passed
        dual_ok = True if self.dual_drc_report is None else self.dual_drc_report.passed
        return (
            self.routed_net_count == self.total_net_count > 0
            and (self.native_result is None or self.native_result.conflict_count == 0)
            and drc_ok
            and dual_ok
        )

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "engine": "xp_hybrid",
            "input_pcb": str(self.input_pcb),
            "output_pcb": str(self.output_pcb),
            "stackup_preset": self.stackup_preset,
            "topology_mode": self.topology_mode,
            "runtime_s": round(self.runtime_s, 2),
            "stage_timings_s": {k: round(v, 2) for k, v in self.stage_timings_s.items()},
            "routed": self.routed_net_count,
            "total": self.total_net_count,
            "unrouted_nets": max(0, self.total_net_count - self.routed_net_count),
            "total_ddr_vias": self.total_ddr_vias,
            "max_byte_lane_vias": self.max_byte_lane_vias,
            "gnd_stitching_vias_added": self.gnd_stitching_vias_added,
            "max_vias": self.audit_report.max_vias_observed,
            "max_vias_per_net": self.audit_report.max_vias_observed,
            "mean_vias": round(self.audit_report.mean_vias_observed, 2),
            "non_obtuse_bends": self.non_obtuse_bends,
            "total_bends": self.total_bends,
            "spacing_pct": round(self.audit_report.spacing_compliance_pct, 2),
            "audit_passed": self.audit_report.passed,
            "drc_errors": self.drc_report.error_count if self.drc_report else None,
            "drc_warnings": self.drc_report.warning_count if self.drc_report else None,
            "drc_unconnected": self.drc_report.unconnected_count if self.drc_report else None,
            "drc_passed": self.drc_report.passed if self.drc_report else None,
            "dual_drc_passed": self.dual_drc_report.passed if self.dual_drc_report else None,
            "sink_paths_reconstructed": (
                self.dual_drc_report.measured_sink_paths
                if self.dual_drc_report
                else None
            ),
            "sink_paths_expected": (
                self.dual_drc_report.expected_sink_paths
                if self.dual_drc_report
                else None
            ),
            "coupled_diff_backbone_active": self.backbone_plan is not None,
            "elastic_stages": list(self.elastic_reports.keys()),
            "cap_warnings": self.cap_warnings,
            "overall_passed": self.passed,
        }


# ---------------------------------------------------------------------------
# Geometry Hygiene, Exact Pad Geometry & Inner-Plane-Safe GND Stitching
# ---------------------------------------------------------------------------


def _iter_board_pads(board: BoardModel) -> List[Pad]:
    """Return every pad across all footprints on ``board``."""
    return [pad for fp in board.footprints.values() for pad in fp.pads]


def _deduplicate_segments(segments: Sequence[TraceSegment]) -> List[TraceSegment]:
    """Drop zero-length and exact/reversed duplicate segments while preserving order."""
    out: List[TraceSegment] = []
    seen: Set[Tuple[int, str, Tuple[int, int], Tuple[int, int]]] = set()
    for s in segments:
        if s.start.distance_to(s.end) < 1e-4:
            continue
        p0 = (int(round(s.start.x * 100000.0)), int(round(s.start.y * 100000.0)))
        p1 = (int(round(s.end.x * 100000.0)), int(round(s.end.y * 100000.0)))
        key = (s.net_id, s.layer, min(p0, p1), max(p0, p1))
        if key in seen:
            continue
        seen.add(key)
        out.append(s)
    return out


def _deduplicate_vias(vias: Sequence[Via], tol_mm: float = 0.02) -> List[Via]:
    """Drop duplicate colocated vias on the same net."""
    out: List[Via] = []
    scale = 1.0 / max(tol_mm, 1e-4)
    seen: Set[Tuple[int, int, int]] = set()
    for v in vias:
        key = (v.net_id, int(round(v.pos.x * scale)), int(round(v.pos.y * scale)))
        if key in seen:
            continue
        seen.add(key)
        out.append(v)
    return out


def _point_seg_dist(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    dx, dy = bx - ax, by - ay
    l2 = dx * dx + dy * dy
    if l2 <= 1e-12:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / l2))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def _pad_exact_geometry(pad: Pad, fp_rot_deg: float = 0.0) -> BaseGeometry:
    """Build exact rotated Shapely geometry for a BGA circle or rectangular SMD pad.

    KiCad 10 ``.kicad_pcb`` stores absolute world pad rotation in ``pad.rotation_deg``,
    so avoid double-adding ``fp_rot_deg`` when ``pad.rotation_deg`` is present.
    """
    w, h = pad.size_mm
    if getattr(pad, "shape", "circle") == "circle" or (abs(w - h) < 1e-4 and w <= 0.56):
        return Point(pad.pos.x, pad.pos.y).buffer(0.5 * max(w, h))
    rect = box(-0.5 * w, -0.5 * h, 0.5 * w, 0.5 * h)
    rot = float(getattr(pad, "rotation_deg", 0.0) or 0.0) % 360.0
    if abs(rot) > 1e-4:
        rect = affinity.rotate(rect, -rot, origin=(0.0, 0.0))
    return affinity.translate(rect, xoff=pad.pos.x, yoff=pad.pos.y)


def _detect_stackup_preset_from_board(
    board: BoardModel,
) -> str:
    """Use the copper count and declared outer dielectric gaps to infer a preset."""
    cu_layers = [
        name
        for name in board.layers
        if name in ("F.Cu", "B.Cu") or (name.startswith("In") and name.endswith(".Cu"))
    ]
    n_cu = len(cu_layers)
    if n_cu > 0 and n_cu <= 2:
        return "JLC02161H-2L"
    if n_cu == 4 and len(board.dielectric_gaps_mm) == 3:
        if all(abs(gap - 0.2104) <= 0.01 for gap in board.dielectric_gaps_mm[::2]):
            raise ValueError("This four-layer dielectric is outside the 3313 routing targets")
    if n_cu == 6:
        return "JLC06161H-3313"
    if n_cu >= 8:
        return "JLC08161H-3313"
    return "JLC04161H-3313"


def _is_planeless_2l_board(
    board: BoardModel,
    cfg: Optional[RouterConfig] = None,
) -> bool:
    """Return True when ``board`` is a 2-layer board with no inner power planes and 0 GND plane zones."""
    has_inner_cu = any(
        name.startswith("In") and name.endswith(".Cu") for name in board.layers
    )
    gnd_ids = set(board.ddr_groups.gnd_net_ids)
    has_gnd_zone = any(
        (
            z.net_id in gnd_ids
            or "GND" in (z.net_name or "").upper()
            or "VSS" in (z.net_name or "").upper()
        )
        for z in board.zones
    )
    if len(board.layers) > 0 and not has_inner_cu and not has_gnd_zone:
        return True
    if cfg is not None and (cfg.stackup.preset == "JLC02161H-2L" or not cfg.stackup.plane_layers) and not has_gnd_zone:
        return True
    return False


def _iter_board_pads_with_rot(board: BoardModel) -> List[Tuple[Pad, float]]:
    out: List[Tuple[Pad, float]] = []
    for fp in board.footprints.values():
        rot = float(getattr(fp, "rotation_deg", 0.0) or 0.0)
        for pad in fp.pads:
            out.append((pad, rot))
    return out


def _filter_clean_stitching_vias(
    stitching_vias: Sequence[Via],
    board: BoardModel,
    signal_segments: Sequence[TraceSegment],
    signal_vias: Sequence[Via],
    xcfg: XPConfig,
    *,
    enforce_mutual_spacing: bool = True,
    allow_outer_neckdown: bool = False,
    locked_net_ids: Optional[Set[int]] = None,
) -> List[Via]:
    """Keep only GND stitching vias strictly clear of outer copper, exact pads, vias, AND inner-plane tracks."""
    if not stitching_vias:
        return []
    locked_set = locked_net_ids or set()
    gnd_ids = set(board.ddr_groups.gnd_net_ids) | {v.net_id for v in stitching_vias}
    min_clr = xcfg.min_clearance_mm + 0.006
    min_hole_clr = xcfg.min_via_hole_clearance_mm + 0.006
    inner_hole_clr = 0.265  # >= 0.25 mm JLC inner-plane hole clearance + safety margin
    min_outer_hw = 0.5 * max(0.090, min(xcfg.dram_neck_width_mm, xcfg.u1_neck_width_mm))

    all_existing_vias = list(board.vias) + list(signal_vias)
    all_existing_segs = list(board.segments) + list(signal_segments)
    pads_with_rot = _iter_board_pads_with_rot(board)
    foreign_pads: List[Tuple[Pad, Optional[BaseGeometry], float, Tuple[float, float, float, float]]] = []
    for pad, frot in pads_with_rot:
        if pad.net_id in gnd_ids:
            continue
        w, h = pad.size_mm
        is_circ = getattr(pad, "shape", "") == "circle" or (abs(w - h) < 1e-4 and w <= 0.56)
        if is_circ:
            r = 0.5 * max(w, h)
            foreign_pads.append((pad, None, r, (pad.pos.x - r, pad.pos.y - r, pad.pos.x + r, pad.pos.y + r)))
        else:
            pgeom = _pad_exact_geometry(pad, frot)
            foreign_pads.append((pad, pgeom, 0.5 * math.hypot(w, h), pgeom.bounds))

    pad_index, via_index, seg_index = BoundsIndex(), BoundsIndex(), BoundsIndex()
    for i, (_, _, _, bounds) in enumerate(foreign_pads):
        pad_index.add(i, *bounds)
    for i, ov in enumerate(all_existing_vias):
        via_index.add_via(i, ov)
    for i, seg in enumerate(all_existing_segs):
        seg_index.add_segment(i, seg, 2.0 * min_outer_hw)
    actual_plane_layers = _board_plane_layers(board)
    kept: List[Via] = []
    dedup_tol = 0.10 if enforce_mutual_spacing else 0.03
    for sv in _deduplicate_vias(stitching_vias, tol_mm=dedup_tol):
        vr = 0.5 * sv.pad_mm
        dr = 0.5 * sv.drill_mm
        ok = True

        # Board outline inset (0.30 mm edge clearance + 0.20 mm via radius + 0.05 mm margin = 0.55 mm)
        if board.outline is not None:
            ox0, oy0, ox1, oy1 = board.outline.bounds
            if (
                sv.pos.x < ox0 + 0.56
                or sv.pos.x > ox1 - 0.56
                or sv.pos.y < oy0 + 0.56
                or sv.pos.y > oy1 - 0.56
            ):
                continue

        # Exact circle or rotated-rect distance to foreign pads
        sv_pt: Optional[Point] = None
        xy = (sv.pos.x, sv.pos.y, sv.pos.x, sv.pos.y)
        reach = max(vr, dr) + max(min_clr, min_hole_clr, inner_hole_clr)
        for i in pad_index.query(*xy, reach + 0.10):
            pad, pgeom, r_bound, (px0, py0, px1, py1) = foreign_pads[i]
            # Through-hole GND via touches all copper layers, so check pads on any copper layer;
            # also enforce drill-to-pad-hole clearance if pad has a drill hole
            pad_dr = 0.5 * float(getattr(pad, "drill_mm", 0.0) or 0.0)
            req_copper = vr + min_clr
            if sv.pos.x < px0 - req_copper - 0.10 or sv.pos.x > px1 + req_copper + 0.10:
                continue
            if sv.pos.y < py0 - req_copper - 0.10 or sv.pos.y > py1 + req_copper + 0.10:
                continue
            if pad_dr > 0.0 and sv.pos.distance_to(pad.pos) < dr + pad_dr + min_hole_clr:
                ok = False
                break
            if pgeom is None:
                if sv.pos.distance_to(pad.pos) < max(vr + min_clr, dr + min_hole_clr) + r_bound:
                    ok = False
                    break
            else:
                if sv_pt is None:
                    sv_pt = Point(sv.pos.x, sv.pos.y)
                if float(sv_pt.distance(pgeom)) < max(req_copper, dr + min_hole_clr):
                    ok = False
                    break
        if not ok:
            continue

        # Existing signal / support vias (both copper, drill-to-drill, and drill-to-pad hole clearance)
        for i in via_index.query(*xy, reach):
            ov = all_existing_vias[i]
            d = sv.pos.distance_to(ov.pos)
            if d < dr + 0.5 * ov.drill_mm + min_hole_clr:
                ok = False
                break
            if ov.net_id not in gnd_ids and d < max(
                vr + 0.5 * ov.pad_mm + min_clr,
                dr + 0.5 * ov.pad_mm + min_hole_clr,
                vr + 0.5 * ov.drill_mm + min_hole_clr,
            ):
                ok = False
                break
        if not ok:
            continue

        # Already-kept stitching vias (skipped when pre-filtering independent set-cover candidates)
        if enforce_mutual_spacing:
            for kv in kept:
                if sv.pos.distance_to(kv.pos) < max(sv.drill_mm + min_hole_clr, sv.pad_mm + 0.04):
                    ok = False
                    break
            if not ok:
                continue

        # All copper segments: inner plane tracks use inner_hole_clr; outer & inner SIGNAL layers
        # (F.Cu, In2.Cu, In3.Cu, In5.Cu, B.Cu) enforce full via copper pad + drill hole clearance!
        for i in seg_index.query(*xy, reach):
            seg = all_existing_segs[i]
            if seg.net_id in gnd_ids:
                continue
            if seg.layer in actual_plane_layers:
                req = dr + 0.5 * seg.width_mm + inner_hole_clr
            else:
                eff_hw = (
                    min_outer_hw
                    if (allow_outer_neckdown and seg.net_id not in locked_set and seg.net_id > 0)
                    else (0.5 * seg.width_mm)
                )
                req = max(vr + min_clr, dr + min_hole_clr) + eff_hw
            if (
                sv.pos.x < min(seg.start.x, seg.end.x) - req
                or sv.pos.x > max(seg.start.x, seg.end.x) + req
                or sv.pos.y < min(seg.start.y, seg.end.y) - req
                or sv.pos.y > max(seg.start.y, seg.end.y) + req
            ):
                continue
            d = _point_seg_dist(
                sv.pos.x, sv.pos.y, seg.start.x, seg.start.y, seg.end.x, seg.end.y
            )
            if d < req:
                ok = False
                break
        if ok:
            kept.append(sv)
    return kept


def _rescue_uncovered_signal_vias_gnd_stitch(
    board: BoardModel,
    signal_segments: Sequence[TraceSegment],
    signal_vias: Sequence[Via],
    existing_clean_stitch: Sequence[Via],
    xcfg: XPConfig,
    *,
    gnd_net_id: int,
    max_dist_mm: float = 1.49,
    locked_net_ids: Optional[Set[int]] = None,
) -> List[Via]:
    """Two-tier polar-ring set-cover pass covering remaining uncovered HS signal vias (<= 1.49 mm)."""
    ddr_ids = set(board.ddr_groups.all_ddr_net_ids)
    gnd_ids = set(board.ddr_groups.gnd_net_ids) | {gnd_net_id}

    def _run_polar_set_cover(
        cur_stitch: Sequence[Via],
        *,
        allow_neck: bool,
    ) -> List[Via]:
        existing_gnd_pts: List[Point2D] = [
            v.pos for v in list(board.vias) + list(cur_stitch) if v.net_id in gnd_ids
        ]
        for fp in board.footprints.values():
            for pad in fp.pads:
                if pad.net_id in gnd_ids and getattr(pad, "pad_type", "") == "thru_hole":
                    existing_gnd_pts.append(pad.pos)

        uncovered: List[Via] = [
            sv
            for sv in signal_vias
            if sv.net_id in ddr_ids
            and all(sv.pos.distance_to(gp) > max_dist_mm for gp in existing_gnd_pts)
        ]
        if not uncovered:
            return list(cur_stitch)

        raw_cands: List[Via] = []
        radii = (0.508, 0.53, 0.57, 0.62, 0.69, 0.77, 0.86, 0.96, 1.07, 1.18, 1.29, 1.39, 1.485)
        for sv in uncovered:
            for r in radii:
                n_ang = max(28, int(round(2.0 * math.pi * r / 0.075)))
                for k in range(n_ang):
                    ang = (2.0 * math.pi * k) / n_ang
                    cx = round(sv.pos.x + r * math.cos(ang), 4)
                    cy = round(sv.pos.y + r * math.sin(ang), 4)
                    raw_cands.append(
                        Via(
                            net_id=gnd_net_id,
                            pos=Point2D(cx, cy),
                            pad_mm=xcfg.via_pad_mm,
                            drill_mm=xcfg.via_drill_mm,
                            layers=("F.Cu", "B.Cu"),
                            role="stitching",
                        )
                    )

        combined_sig_vias = list(signal_vias) + list(cur_stitch)
        valid_cands = _filter_clean_stitching_vias(
            raw_cands,
            board,
            signal_segments,
            combined_sig_vias,
            xcfg,
            enforce_mutual_spacing=False,
            allow_outer_neckdown=allow_neck,
            locked_net_ids=locked_net_ids,
        )
        if not valid_cands:
            return list(cur_stitch)

        rem_uncov = list(uncovered)
        added: List[Via] = []
        min_self_sep = max(xcfg.via_drill_mm + xcfg.min_via_hole_clearance_mm + 0.015, xcfg.via_pad_mm + 0.04)
        while rem_uncov and valid_cands:
            best_v: Optional[Via] = None
            best_score = (-1, -1e9)
            for cv in valid_cands:
                if any(cv.pos.distance_to(av.pos) < min_self_sep for av in added):
                    continue
                cov_dists = [cv.pos.distance_to(uv.pos) for uv in rem_uncov if cv.pos.distance_to(uv.pos) <= max_dist_mm]
                if not cov_dists:
                    continue
                sc = (len(cov_dists), -min(cov_dists))
                if sc > best_score:
                    best_score = sc
                    best_v = cv
            if best_v is None:
                break
            added.append(best_v)
            rem_uncov = [uv for uv in rem_uncov if best_v.pos.distance_to(uv.pos) > max_dist_mm]
        return list(cur_stitch) + added

    # Pass 1: zero trace neckdown; Pass 2: allow local 0.090 mm neckdown on adjacent outer unlocked segments
    after_p1 = _run_polar_set_cover(existing_clean_stitch, allow_neck=False)
    return _run_polar_set_cover(after_p1, allow_neck=True)


def _segments_vias_to_path_map(
    segments: Sequence[TraceSegment],
    vias: Sequence[Via],
) -> Dict[int, List[List[Tuple[Point2D, str]]]]:
    """Convert flat segments + vias into ``prune_and_merge_barrels`` path map format."""
    paths: Dict[int, List[List[Tuple[Point2D, str]]]] = {}
    layers_by_net: Dict[int, Set[str]] = defaultdict(set)
    for s in segments:
        if s.layer not in _LAYER_IDX:
            continue
        layers_by_net[s.net_id].add(s.layer)
        paths.setdefault(s.net_id, []).append([(s.start, s.layer), (s.end, s.layer)])
    for v in vias:
        v_lyrs = sorted(
            layers_by_net.get(v.net_id, set()) | set(v.layers),
            key=lambda lyr: _LAYER_IDX.get(lyr, 0),
        )
        for i_l in range(len(v_lyrs)):
            for j_l in range(i_l + 1, len(v_lyrs)):
                paths.setdefault(v.net_id, []).append([(v.pos, v_lyrs[i_l]), (v.pos, v_lyrs[j_l])])
    return paths


def _snap_endpoints_to_pad_centers(
    segments: Sequence[TraceSegment],
    board: BoardModel,
    snap_tol_mm: float = 0.08,
    *,
    locked_net_ids: Optional[Set[int]] = None,
) -> List[TraceSegment]:
    """Split colinear pass-through segments right at same-net pad projections.

    Guarantees 100% exact sink-path graph reconstruction (e.g. colinear segments passing
    straight across 0402 pads like ``R_VTT14@(44.60, 10.91)``) with ZERO added bends!
    """
    locked_set = locked_net_ids or set()
    sig_set = set(_board_signal_layers(board))
    pads_by_net: Dict[int, List[Pad]] = {}
    for pad in _iter_board_pads(board):
        if pad.net_id > 0:
            pads_by_net.setdefault(pad.net_id, []).append(pad)

    split_segs: List[TraceSegment] = []
    for s in segments:
        if s.layer not in sig_set or s.net_id in locked_set:
            split_segs.append(s)
            continue
        dx, dy = s.end.x - s.start.x, s.end.y - s.start.y
        l2 = dx * dx + dy * dy
        if l2 <= 1e-10:
            continue
        cuts: List[Tuple[float, Point2D]] = []
        for pad in pads_by_net.get(s.net_id, ()):
            if s.layer not in pad.layers and "*.Cu" not in pad.layers:
                continue
            t = ((pad.pos.x - s.start.x) * dx + (pad.pos.y - s.start.y) * dy) / l2
            if 1e-4 < t < 1.0 - 1e-4:
                proj = Point2D(round(s.start.x + t * dx, 5), round(s.start.y + t * dy, 5))
                if proj.distance_to(pad.pos) <= max(snap_tol_mm, 0.25 * min(pad.size_mm)):
                    cuts.append((t, proj))
        if not cuts:
            split_segs.append(s)
        else:
            cuts.sort(key=lambda item: item[0])
            pts = [s.start] + [pt for _, pt in cuts] + [s.end]
            for a, b in zip(pts, pts[1:]):
                if a.distance_to(b) >= 1e-4:
                    split_segs.append(
                        TraceSegment(
                            net_id=s.net_id,
                            layer=s.layer,
                            start=a,
                            end=b,
                            width_mm=s.width_mm,
                            is_neckdown=s.is_neckdown,
                            is_meander=s.is_meander,
                        )
                    )
    return _deduplicate_segments(split_segs)


def _pin_terminal_endpoints_to_pads(
    segments: Sequence[TraceSegment],
    board: BoardModel,
    *,
    snap_tol_mm: float = 0.085,
    locked_net_ids: Optional[Set[int]] = None,
) -> List[TraceSegment]:
    """Ensure 0.10 mm-grid quantized pad endpoints (e.g. 55.80 -> 55.79 on R_VTT 0402) anchor at exact pad centers."""
    locked_set = locked_net_ids or set()
    sig_layers = _board_signal_layers(board)
    sig_set = set(sig_layers)
    segs = list(_snap_endpoints_to_pad_centers(segments, board, snap_tol_mm=snap_tol_mm, locked_net_ids=locked_set))
    by_nl: Dict[Tuple[int, str], List[int]] = defaultdict(list)
    for idx, s in enumerate(segs):
        if s.layer in sig_set and s.net_id not in locked_set:
            by_nl[(s.net_id, s.layer)].append(idx)

    anchors: List[TraceSegment] = []
    for fp in board.footprints.values():
        fp_lyr = fp.layer if fp.layer in sig_set else "F.Cu"
        for pad in fp.pads:
            if pad.net_id <= 0 or pad.net_id in locked_set:
                continue
            cand_lyrs = [
                l for l in sig_layers if (l in pad.layers or "*.Cu" in pad.layers)
            ] or [fp_lyr]
            for lyr in cand_lyrs:
                idxs = by_nl.get((pad.net_id, lyr))
                if not idxs:
                    continue
                best_pt: Optional[Point2D] = None
                best_w = 0.090
                best_d = 1e9
                already_exact = False
                for i in idxs:
                    sg = segs[i]
                    for pt in (sg.start, sg.end):
                        d = pt.distance_to(pad.pos)
                        if d < 1e-4:
                            already_exact = True
                            break
                        if d < best_d:
                            best_d = d
                            best_pt = pt
                            best_w = sg.width_mm
                    if already_exact:
                        break
                if already_exact or best_pt is None or best_d > max(snap_tol_mm, 0.30 * min(pad.size_mm)):
                    continue
                if best_d <= 0.028:
                    # Direct coordinate snap (<= 0.028 mm, e.g. 55.80 -> 55.79) adds ZERO 0.007 mm 90-deg stubs!
                    for i in idxs:
                        sg = segs[i]
                        ns = pad.pos if sg.start.distance_to(best_pt) < 1e-4 else sg.start
                        ne = pad.pos if sg.end.distance_to(best_pt) < 1e-4 else sg.end
                        if ns != sg.start or ne != sg.end:
                            segs[i] = TraceSegment(
                                sg.net_id, sg.layer, ns, ne, sg.width_mm,
                                is_neckdown=sg.is_neckdown, is_meander=sg.is_meander,
                            )
                    continue
                dx = pad.pos.x - best_pt.x
                dy = pad.pos.y - best_pt.y
                adx, ady = abs(dx), abs(dy)
                if adx < 1e-4 or ady < 1e-4 or abs(adx - ady) < 1e-4:
                    anchors.append(TraceSegment(pad.net_id, lyr, best_pt, pad.pos, best_w, is_neckdown=True))
                else:
                    diag = min(adx, ady)
                    sx = 1.0 if dx >= 0 else -1.0
                    sy = 1.0 if dy >= 0 else -1.0
                    mid = Point2D(round(best_pt.x + sx * diag, 5), round(best_pt.y + sy * diag, 5))
                    if best_pt.distance_to(mid) >= 1e-4:
                        anchors.append(TraceSegment(pad.net_id, lyr, best_pt, mid, best_w, is_neckdown=True))
                    if mid.distance_to(pad.pos) >= 1e-4:
                        anchors.append(TraceSegment(pad.net_id, lyr, mid, pad.pos, best_w, is_neckdown=True))

    if anchors:
        segs.extend(anchors)
    return _deduplicate_segments(segs)


def _collapse_degenerate_micro_segments(
    segments: Sequence[TraceSegment],
    vias: Sequence[Via],
    board: BoardModel,
    *,
    min_len_mm: float = 0.018,
    locked_net_ids: Optional[Set[int]] = None,
) -> List[TraceSegment]:
    """Collapse tiny (< 0.018 mm) interior LP hinge dust segments into their midpoint to keep 100% obtuse bends."""
    locked_set = locked_net_ids or set()
    segs = list(segments)
    fixed_pts: List[Point2D] = [p.pos for p in _iter_board_pads(board)] + [v.pos for v in list(board.vias) + list(vias)]

    def _is_fixed(pt: Point2D) -> bool:
        return any(pt.distance_to(fp) < 0.025 for fp in fixed_pts)

    sig_set = set(_board_signal_layers(board))
    for _ in range(2):
        changed = False
        for idx, s in enumerate(list(segs)):
            if s.net_id in locked_set or s.layer not in sig_set:
                continue
            cur = segs[idx]
            if cur.length_mm < 1e-6 or cur.length_mm >= min_len_mm:
                continue
            a_fix = _is_fixed(cur.start)
            b_fix = _is_fixed(cur.end)
            if a_fix and b_fix:
                continue
            target = cur.start if a_fix else (cur.end if b_fix else Point2D(round(0.5 * (cur.start.x + cur.end.x), 5), round(0.5 * (cur.start.y + cur.end.y), 5)))
            for j, osg in enumerate(segs):
                if j == idx or osg.net_id != cur.net_id or osg.layer != cur.layer:
                    continue
                ns = target if (osg.start.distance_to(cur.start) < 1e-4 or osg.start.distance_to(cur.end) < 1e-4) else osg.start
                ne = target if (osg.end.distance_to(cur.start) < 1e-4 or osg.end.distance_to(cur.end) < 1e-4) else osg.end
                if ns != osg.start or ne != osg.end:
                    segs[j] = TraceSegment(
                        osg.net_id, osg.layer, ns, ne, osg.width_mm,
                        is_neckdown=osg.is_neckdown, is_meander=osg.is_meander,
                    )
            segs[idx] = TraceSegment(cur.net_id, cur.layer, target, target, cur.width_mm)
            changed = True
        segs = _deduplicate_segments(segs)
        if not changed:
            break
    return segs


def _heal_broken_same_layer_micro_gaps(
    segments: Sequence[TraceSegment],
    vias: Sequence[Via],
    board: BoardModel,
    xcfg: XPConfig,
    *,
    locked_net_ids: Optional[Set[int]] = None,
    max_gap_mm: float = 2.60,
) -> List[TraceSegment]:
    """Reconnect any pair of non-terminal degree-1 endpoints on the same (net_id, layer) with a 135-deg octilinear bridge."""
    locked_set = locked_net_ids or set()
    segs = list(segments)
    all_vias = list(board.vias) + list(vias)
    pads_with_rot = _iter_board_pads_with_rot(board)
    pad_geoms = [_pad_exact_geometry(p, frot) for p, frot in pads_with_rot]
    min_clr = xcfg.min_clearance_mm + 0.002
    min_hole = xcfg.min_via_hole_clearance_mm + 0.002
    min_w = max(0.090, min(xcfg.dram_neck_width_mm, xcfg.u1_neck_width_mm))

    sig_layers = _board_signal_layers(board)
    sig_set = set(sig_layers)
    anchors_by_nl: Dict[Tuple[int, str], List[Tuple[Point2D, float]]] = defaultdict(list)
    for pad, _ in pads_with_rot:
        r_tol = max(0.08, 0.48 * min(pad.size_mm))
        for lyr in sig_layers:
            if lyr in pad.layers or "*.Cu" in pad.layers or board.footprints[pad.footprint_ref].layer == lyr:
                anchors_by_nl[(pad.net_id, lyr)].append((pad.pos, r_tol))
    for v in vias:
        for lyr in sig_layers:
            anchors_by_nl[(v.net_id, lyr)].append((v.pos, 0.06))

    def _vk(pt: Point2D) -> Tuple[int, int]:
        return (int(round(pt.x * 200.0)), int(round(pt.y * 200.0)))

    by_nl: Dict[Tuple[int, str], List[TraceSegment]] = defaultdict(list)
    for s in segs:
        if s.layer in sig_set and s.net_id not in locked_set and s.length_mm >= 1e-4:
            by_nl[(s.net_id, s.layer)].append(s)

    bridges: List[TraceSegment] = []
    for (nid, lyr), nsegs in by_nl.items():
        deg: Dict[Tuple[int, int], int] = defaultdict(int)
        pt_of: Dict[Tuple[int, int], Point2D] = {}
        for s in nsegs:
            ks, ke = _vk(s.start), _vk(s.end)
            deg[ks] += 1
            deg[ke] += 1
            pt_of[ks] = s.start
            pt_of[ke] = s.end

        anchors = anchors_by_nl.get((nid, lyr), ())
        dangling: List[Point2D] = []
        for k, cnt in deg.items():
            if cnt != 1:
                continue
            pt = pt_of[k]
            if any(pt.distance_to(ap) <= atol for ap, atol in anchors):
                continue
            on_interior = any(
                pt.distance_to(osg.start) > 0.02
                and pt.distance_to(osg.end) > 0.02
                and _point_seg_dist(pt.x, pt.y, osg.start.x, osg.start.y, osg.end.x, osg.end.y) <= 0.025
                for osg in nsegs
            )
            if not on_interior:
                dangling.append(pt)

        used: Set[int] = set()
        for i in range(len(dangling)):
            if i in used:
                continue
            pa = dangling[i]
            best_j = -1
            best_d = max_gap_mm
            for j in range(i + 1, len(dangling)):
                if j in used:
                    continue
                d = pa.distance_to(dangling[j])
                if d < best_d:
                    best_d = d
                    best_j = j
            if best_j < 0:
                continue
            pb = dangling[best_j]
            used.update((i, best_j))

            dx, dy = pb.x - pa.x, pb.y - pa.y
            adx, ady = abs(dx), abs(dy)
            cands: List[List[Point2D]] = []
            if adx < 1e-4 or ady < 1e-4 or abs(adx - ady) < 1e-4:
                cands.append([pa, pb])
            else:
                diag = min(adx, ady)
                sx = 1.0 if dx >= 0.0 else -1.0
                sy = 1.0 if dy >= 0.0 else -1.0
                m1 = Point2D(round(pa.x + sx * diag, 6), round(pa.y + sy * diag, 6))
                m2 = Point2D(round(pb.x - sx * diag, 6), round(pb.y - sy * diag, 6))
                cands.append([pa, m1, pb])
                cands.append([pa, m2, pb])

            for pts in cands:
                bsegs = [
                    TraceSegment(nid, lyr, a, b, min_w, is_neckdown=True)
                    for a, b in zip(pts, pts[1:])
                    if a.distance_to(b) >= 1e-4
                ]
                ok = True
                for bs in bsegs:
                    hw = 0.5 * bs.width_mm
                    ls = LineString([(bs.start.x, bs.start.y), (bs.end.x, bs.end.y)])
                    for ov in all_vias:
                        if ov.net_id == nid:
                            continue
                        if _point_seg_dist(ov.pos.x, ov.pos.y, bs.start.x, bs.start.y, bs.end.x, bs.end.y) < hw + max(0.5 * ov.pad_mm + min_clr, 0.5 * ov.drill_mm + min_hole) - 1e-4:
                            ok = False
                            break
                    if not ok:
                        break
                    for (pad, _), pgeom in zip(pads_with_rot, pad_geoms):
                        if pad.net_id == nid or (lyr not in pad.layers and "*.Cu" not in pad.layers):
                            continue
                        if float(ls.distance(pgeom)) < hw + min_clr - 1e-4:
                            ok = False
                            break
                    if not ok:
                        break
                    for osg in segs:
                        if osg.layer != lyr or osg.net_id == nid:
                            continue
                        req = hw + 0.5 * osg.width_mm + min_clr
                        if (
                            max(bs.start.x, bs.end.x) < min(osg.start.x, osg.end.x) - req
                            or min(bs.start.x, bs.end.x) > max(osg.start.x, osg.end.x) + req
                            or max(bs.start.y, bs.end.y) < min(osg.start.y, osg.end.y) - req
                            or min(bs.start.y, bs.end.y) > max(osg.start.y, osg.end.y) + req
                        ):
                            continue
                        if float(ls.distance(LineString([(osg.start.x, osg.start.y), (osg.end.x, osg.end.y)]))) < req - 1e-4:
                            ok = False
                            break
                    if not ok:
                        break
                if ok:
                    bridges.extend(bsegs)
                    break

    if bridges:
        segs.extend(bridges)
    return _deduplicate_segments(segs)


def _subdivide_necked_long_segments(
    segments: Sequence[TraceSegment],
    xcfg: XPConfig,
    *,
    board: Optional[BoardModel] = None,
    locked_net_ids: Optional[Set[int]] = None,
    chunk_mm: float = 0.26,
) -> List[TraceSegment]:
    """Split necked colinear segments into <= 0.26 mm pieces so open-board runs widen back to nominal Z0."""
    locked_set = locked_net_ids or set()
    sig_set = set(_board_signal_layers(board)) if board is not None else set(_LAYER_IDX.keys())
    out: List[TraceSegment] = []
    min_split_len = max(0.42, 1.55 * chunk_mm)
    for s in segments:
        nom_w = (
            _nominal_width_for_net(board, s.net_id, xcfg, s.layer)
            if board is not None
            else xcfg.se_width_mm
        )
        if (
            s.net_id in locked_set
            or s.layer not in sig_set
            or s.width_mm >= nom_w - 1e-4
            or s.length_mm <= min_split_len
        ):
            out.append(s)
            continue
        n_chunks = max(2, int(math.ceil(s.length_mm / chunk_mm)))
        dx = (s.end.x - s.start.x) / n_chunks
        dy = (s.end.y - s.start.y) / n_chunks
        pts = (
            [s.start]
            + [Point2D(round(s.start.x + k * dx, 5), round(s.start.y + k * dy, 5)) for k in range(1, n_chunks)]
            + [s.end]
        )
        for a, b in zip(pts, pts[1:]):
            if a.distance_to(b) >= 1e-4:
                out.append(
                    TraceSegment(
                        s.net_id,
                        s.layer,
                        a,
                        b,
                        s.width_mm,
                        is_neckdown=s.is_neckdown,
                        is_meander=s.is_meander,
                    )
                )
    return out


def _prune_dangling_outer_stubs(
    segments: Sequence[TraceSegment],
    vias: Sequence[Via],
    board: BoardModel,
    *,
    locked_net_ids: Optional[Set[int]] = None,
) -> List[TraceSegment]:
    """Iteratively drop any degree-1 unlocked outer-layer segment endpoint not touching a pad, via, or T-junction."""
    locked_set = locked_net_ids or set()
    segs = list(segments)
    if not segs:
        return segs

    sig_layers = _board_signal_layers(board)
    sig_set = set(sig_layers)
    anchors_by_nl: Dict[Tuple[int, str], List[Tuple[Point2D, float]]] = defaultdict(list)
    for fp in board.footprints.values():
        fp_lyr = fp.layer if fp.layer in sig_set else "F.Cu"
        for pad in fp.pads:
            r_tol = max(0.085, 0.48 * min(pad.size_mm) + 0.025)
            for lyr in sig_layers:
                if lyr in pad.layers or "*.Cu" in pad.layers or fp_lyr == lyr:
                    anchors_by_nl[(pad.net_id, lyr)].append((pad.pos, r_tol))
    for v in list(board.vias) + list(vias):
        for lyr in sig_layers:
            anchors_by_nl[(v.net_id, lyr)].append((v.pos, 0.065))

    def _vk(pt: Point2D) -> Tuple[int, int]:
        return (int(round(pt.x * 200.0)), int(round(pt.y * 200.0)))

    for _pass in range(6):
        by_nl: Dict[Tuple[int, str], List[int]] = defaultdict(list)
        for idx, s in enumerate(segs):
            if s.layer in sig_set and s.net_id not in locked_set and s.length_mm >= 1e-5:
                by_nl[(s.net_id, s.layer)].append(idx)

        drop_indices: Set[int] = set()
        for (nid, lyr), idxs in by_nl.items():
            anchors = anchors_by_nl.get((nid, lyr), ())
            for idx in idxs:
                sg = segs[idx]
                for ep in (sg.start, sg.end):
                    if any(ep.distance_to(ap) <= atol for ap, atol in anchors):
                        continue
                    # Endpoint is connected if ANY other segment on (nid, lyr) touches it (endpoint or T-junction)
                    connected = any(
                        j != idx
                        and _point_seg_dist(
                            ep.x, ep.y, segs[j].start.x, segs[j].start.y, segs[j].end.x, segs[j].end.y
                        )
                        <= max(0.032, 0.5 * segs[j].width_mm)
                        for j in idxs
                    )
                    if not connected:
                        drop_indices.add(idx)
                        break
        if not drop_indices:
            break
        segs = [s for i, s in enumerate(segs) if i not in drop_indices]
    return _deduplicate_segments(segs)


def _flip_clean_same_layer_via_bridges(
    segments: Sequence[TraceSegment],
    vias: Sequence[Via],
    board: BoardModel,
    xcfg: XPConfig,
    *,
    locked_net_ids: Optional[Set[int]] = None,
    preserve_exact_data_vias: bool = True,
) -> Tuple[List[TraceSegment], List[Via], int]:
    """Flip collision-free via-to-via single-layer ACC/RESET bridges onto the opposite layer (-2 vias/bridge, ΔL=0)."""
    locked_set = set(locked_net_ids or ())
    if preserve_exact_data_vias:
        for bl in board.ddr_groups.byte_lanes.values():
            locked_set.update(bl.dq_net_ids)
            if bl.dm_net_id is not None:
                locked_set.add(bl.dm_net_id)

    cur_segs = list(segments)
    cur_vias = list(vias)
    if not cur_segs or len(cur_vias) < 2:
        return cur_segs, cur_vias, 0

    pads_with_rot = _iter_board_pads_with_rot(board)
    pad_geoms = [_pad_exact_geometry(p, frot) for p, frot in pads_with_rot]
    pads_by_net: Dict[int, List[Pad]] = defaultdict(list)
    for p, _ in pads_with_rot:
        if p.net_id > 0:
            pads_by_net[p.net_id].append(p)

    min_clr = xcfg.min_clearance_mm + 0.008
    min_hole = xcfg.min_via_hole_clearance_mm + 0.008
    w_flip = max(0.095, min(xcfg.dram_neck_width_mm, xcfg.u1_neck_width_mm))

    def _vk(pt: Point2D) -> Tuple[int, int]:
        return (int(round(pt.x * 200.0)), int(round(pt.y * 200.0)))

    ddr_nids = sorted(set(board.ddr_groups.all_ddr_net_ids) - locked_set)
    vias_removed_total = 0

    for nid in ddr_nids:
        for _attempt in range(3):
            net_via_idxs = [i for i, v in enumerate(cur_vias) if v.net_id == nid]
            if len(net_via_idxs) < 2:
                break
            via_by_vk: Dict[Tuple[int, int], int] = {_vk(cur_vias[vi].pos): vi for vi in net_via_idxs}
            net_seg_idxs = [i for i, s in enumerate(cur_segs) if s.net_id == nid and s.layer in ("F.Cu", "B.Cu")]
            if not net_seg_idxs:
                break

            net_pads = pads_by_net.get(nid, ())
            flipped_one = False

            for l_from, l_to in (("B.Cu", "F.Cu"), ("F.Cu", "B.Cu")):
                from_idxs = [i for i in net_seg_idxs if cur_segs[i].layer == l_from]
                to_idxs = [i for i in net_seg_idxs if cur_segs[i].layer == l_to]
                if not from_idxs or not to_idxs:
                    continue

                adj_from: Dict[Tuple[int, int], List[int]] = defaultdict(list)
                for si in from_idxs:
                    sg = cur_segs[si]
                    adj_from[_vk(sg.start)].append(si)
                    adj_from[_vk(sg.end)].append(si)

                adj_to: Dict[Tuple[int, int], List[int]] = defaultdict(list)
                for si in to_idxs:
                    sg = cur_segs[si]
                    adj_to[_vk(sg.start)].append(si)
                    adj_to[_vk(sg.end)].append(si)

                visited_segs: Set[int] = set()
                for start_vk, start_vi in list(via_by_vk.items()):
                    if len(adj_from.get(start_vk, ())) != 1:
                        continue
                    s0 = adj_from[start_vk][0]
                    if s0 in visited_segs:
                        continue
                    chain: List[int] = [s0]
                    visited_segs.add(s0)
                    sg_cur = cur_segs[s0]
                    cur_k = _vk(sg_cur.end) if _vk(sg_cur.start) == start_vk else _vk(sg_cur.start)
                    valid_chain = True
                    while cur_k not in via_by_vk:
                        inc = [x for x in adj_from.get(cur_k, ()) if x not in visited_segs]
                        if len(adj_from.get(cur_k, ())) != 2 or len(inc) != 1:
                            valid_chain = False
                            break
                        nxt_s = inc[0]
                        visited_segs.add(nxt_s)
                        chain.append(nxt_s)
                        sg_nxt = cur_segs[nxt_s]
                        cur_k = _vk(sg_nxt.end) if _vk(sg_nxt.start) == cur_k else _vk(sg_nxt.start)
                    if not valid_chain or cur_k == start_vk or cur_k not in via_by_vk:
                        continue
                    end_vi = via_by_vk[cur_k]
                    if len(adj_from.get(cur_k, ())) != 1:
                        continue

                    # Verify no pad on l_from attaches anywhere along chain or requires start_vi / end_vi
                    va_pt, vb_pt = cur_vias[start_vi].pos, cur_vias[end_vi].pos
                    pad_blocks = False
                    for p in net_pads:
                        fp_l = board.footprints[p.footprint_ref].layer if p.footprint_ref in board.footprints else "F.Cu"
                        on_from_only = (l_from in p.layers or fp_l == l_from) and (l_to not in p.layers and "*.Cu" not in p.layers)
                        if on_from_only and (p.pos.distance_to(va_pt) <= 0.45 or p.pos.distance_to(vb_pt) <= 0.45):
                            pad_blocks = True
                            break
                        for c_si in chain:
                            csg = cur_segs[c_si]
                            if _point_seg_dist(p.pos.x, p.pos.y, csg.start.x, csg.start.y, csg.end.x, csg.end.y) <= 0.45 * max(p.size_mm) + 0.04:
                                if on_from_only:
                                    pad_blocks = True
                                    break
                        if pad_blocks:
                            break
                    if pad_blocks:
                        continue

                    # Build candidate flipped segments on l_to and verify angle >= 134.5 deg + strict DRC
                    flipped_segs = [
                        TraceSegment(nid, l_to, cur_segs[si].start, cur_segs[si].end, min(w_flip, cur_segs[si].width_mm), is_neckdown=True, is_meander=cur_segs[si].is_meander)
                        for si in chain
                    ]
                    other_vias = [v for idx_v, v in enumerate(cur_vias) if idx_v not in (start_vi, end_vi)] + list(board.vias)
                    chain_set = set(chain)
                    clear = True
                    for fsg in flipped_segs:
                        hw = 0.5 * fsg.width_mm
                        fls = LineString([(fsg.start.x, fsg.start.y), (fsg.end.x, fsg.end.y)])
                        for ov in other_vias:
                            if ov.net_id == nid:
                                continue
                            req_v = hw + max(0.5 * ov.pad_mm + min_clr, 0.5 * ov.drill_mm + min_hole)
                            if _point_seg_dist(ov.pos.x, ov.pos.y, fsg.start.x, fsg.start.y, fsg.end.x, fsg.end.y) < req_v:
                                clear = False
                                break
                        if not clear:
                            break
                        for (pad, _), pgeom in zip(pads_with_rot, pad_geoms):
                            if pad.net_id == nid or (l_to not in pad.layers and "*.Cu" not in pad.layers):
                                continue
                            if float(fls.distance(pgeom)) < hw + min_clr:
                                clear = False
                                break
                        if not clear:
                            break
                        for o_idx, osg in enumerate(cur_segs):
                            if o_idx in chain_set or osg.layer != l_to:
                                continue
                            if osg.net_id == nid:
                                # Same-net non-adjacent clearance check
                                shares_ep = (
                                    fsg.start.distance_to(osg.start) < 0.03
                                    or fsg.start.distance_to(osg.end) < 0.03
                                    or fsg.end.distance_to(osg.start) < 0.03
                                    or fsg.end.distance_to(osg.end) < 0.03
                                )
                                if not shares_ep:
                                    d_same = float(fls.distance(LineString([(osg.start.x, osg.start.y), (osg.end.x, osg.end.y)])))
                                    if d_same < hw + 0.5 * osg.width_mm + 0.145:
                                        clear = False
                                        break
                                continue
                            req_t = hw + 0.5 * osg.width_mm + min_clr
                            if (
                                max(fsg.start.x, fsg.end.x) < min(osg.start.x, osg.end.x) - req_t
                                or min(fsg.start.x, fsg.end.x) > max(osg.start.x, osg.end.x) + req_t
                                or max(fsg.start.y, fsg.end.y) < min(osg.start.y, osg.end.y) - req_t
                                or min(fsg.start.y, fsg.end.y) > max(osg.start.y, osg.end.y) + req_t
                            ):
                                continue
                            if float(fls.distance(LineString([(osg.start.x, osg.start.y), (osg.end.x, osg.end.y)]))) < req_t:
                                clear = False
                                break
                        if not clear:
                            break
                    if not clear:
                        continue

                    pre_net_segs = [cur_segs[i] for i in net_seg_idxs]
                    cand_net_segs = [cur_segs[i] for i in net_seg_idxs if i not in chain_set] + flipped_segs
                    cand_net_vias = [cur_vias[vi] for vi in net_via_idxs if vi not in (start_vi, end_vi)]
                    bad_pre, _ = count_non_obtuse_bends(pre_net_segs)
                    bad_post, _ = count_non_obtuse_bends(cand_net_segs)
                    if bad_post > bad_pre:
                        continue
                    if not _net_touches_all_pads_and_vias(nid, pre_net_segs, cand_net_segs, net_pads, cand_net_vias, board):
                        continue

                    # Commit bridge flip (-2 vias!)
                    for c_si, fsg in zip(chain, flipped_segs):
                        cur_segs[c_si] = fsg
                    cur_vias = [v for idx_v, v in enumerate(cur_vias) if idx_v not in (start_vi, end_vi)]
                    vias_removed_total += 2
                    flipped_one = True
                    break
                if flipped_one:
                    break
            if not flipped_one:
                break

    return _deduplicate_segments(cur_segs), _deduplicate_vias(cur_vias), vias_removed_total


def _auto_compute_dqs_pre_expansion_slack(
    board: BoardModel,
    *,
    max_slack_mm: float = 4.0,
    pad_over_octi_mm: float = 2.0,
) -> Dict[str, float]:
    """Pre-expand DQS0..K trombones slightly above max(DQ_octi) in Stage 1.5 while keeping CK unexpanded."""
    out: Dict[str, float] = {"CK_HOP0": 0.0, "CK_HOP1": 0.0}
    ctrl_ref = resolve_source_ref(board)
    for lid, bl in sorted(board.ddr_groups.byte_lanes.items()):
        if bl.dqs_pair is None:
            continue
        dref = bl.dram_ref
        dp_c = next((p for p in board.get_pads_by_net(bl.dqs_pair.pos_net_id) if p.footprint_ref == ctrl_ref), None)
        dp_d = next((p for p in board.get_pads_by_net(bl.dqs_pair.pos_net_id) if p.footprint_ref == dref), None)
        if dp_c is None or dp_d is None:
            continue
        dqs_octi = max(abs(dp_c.pos.x - dp_d.pos.x), abs(dp_c.pos.y - dp_d.pos.y)) + 0.4142 * min(abs(dp_c.pos.x - dp_d.pos.x), abs(dp_c.pos.y - dp_d.pos.y))
        max_dq_octi = dqs_octi
        for nid in list(bl.dq_net_ids) + ([bl.dm_net_id] if bl.dm_net_id is not None else []):
            pc = next((p for p in board.get_pads_by_net(nid) if p.footprint_ref == ctrl_ref), None)
            pd = next((p for p in board.get_pads_by_net(nid) if p.footprint_ref == dref), None)
            if pc is None or pd is None:
                continue
            dx, dy = abs(pc.pos.x - pd.pos.x), abs(pc.pos.y - pd.pos.y)
            max_dq_octi = max(max_dq_octi, max(dx, dy) + 0.4142 * min(dx, dy))
        want = min(max_slack_mm, max(0.0, (max_dq_octi + pad_over_octi_mm) - dqs_octi))
        if want >= 0.40:
            out[f"DQS{lid}"] = round(want, 3)
    return out


def _build_byte_lane_corridors(
    board: BoardModel,
    backbone_plan: DiffBackbonePlan,
    *,
    pad_mm: float = 2.4,
    penalty: int = 36,
) -> Dict[int, List[Tuple[float, float, float, float, int, int]]]:
    """Tight per-byte-lane corridors: (ctrl byte pads U DQS trunk U DRAM byte pads) + pad_mm."""
    out: Dict[int, List[Tuple[float, float, float, float, int, int]]] = {}
    for lid, bl in sorted(board.ddr_groups.byte_lanes.items()):
        xs: List[float] = []
        ys: List[float] = []
        members = [nid for nid in list(bl.dq_net_ids) + ([bl.dm_net_id] if bl.dm_net_id is not None else []) if nid in board.nets]
        if not members:
            continue
        for nid in members:
            for p in board.get_pads_by_net(nid):
                xs.append(float(p.pos.x))
                ys.append(float(p.pos.y))
        if bl.dqs_pair is not None:
            dqs_ids = {bl.dqs_pair.pos_net_id, bl.dqs_pair.neg_net_id}
            for s in backbone_plan.segments:
                if s.net_id in dqs_ids:
                    xs.extend([float(s.start.x), float(s.end.x)])
                    ys.extend([float(s.start.y), float(s.end.y)])
        if not xs or not ys:
            continue
        box = (min(xs) - pad_mm, min(ys) - pad_mm, max(xs) + pad_mm, max(ys) + pad_mm, -1, int(penalty))
        for nid in members:
            out[nid] = [box]
    return out


def _build_acc_anti_wrap_corridors(
    board: BoardModel,
    *,
    pad_mm: float = 3.2,
    penalty: int = 30,
) -> Dict[int, List[Tuple[float, float, float, float, int, int]]]:
    """Per-net ACC/RST anti-wrap corridors: (ctrl pad U DRAM pads U R_VTT) + pad_mm."""
    out: Dict[int, List[Tuple[float, float, float, float, int, int]]] = {}
    acc_ids = set(board.ddr_groups.acc_net_ids) | set(board.ddr_groups.reset_net_ids)
    for nid in sorted(acc_ids):
        if nid not in board.nets:
            continue
        pads = board.get_pads_by_net(nid)
        if not pads:
            continue
        xs = [float(p.pos.x) for p in pads]
        ys = [float(p.pos.y) for p in pads]
        out[nid] = [(min(xs) - pad_mm, min(ys) - pad_mm, max(xs) + pad_mm, max(ys) + pad_mm, -1, int(penalty))]
    return out


def _stage45_taut_locks(
    board: BoardModel,
    locked_net_ids: Set[int],
    sink_paths: Mapping[int, Mapping[str, Tuple[float, float, int]]],
    dram_refs: Sequence[str],
    *,
    cpp_length_match_ran: bool,
) -> Set[int]:
    """Keep short detours and the native matcher's near-maximum DQ/DM traces intact."""
    frozen = set(locked_net_ids)
    for lane in board.ddr_groups.byte_lanes.values():
        members = list(lane.dq_net_ids)
        if lane.dm_net_id is not None:
            members.append(lane.dm_net_id)
        # The native pass tunes up to the lane ceiling. Freezing only traces
        # below vmax - 0.50 would release precisely the newly matched traces.
        if cpp_length_match_ran:
            frozen.update(members)
            continue
        lengths = {
            n: sink_paths[n][lane.dram_ref][1] for n in members
            if lane.dram_ref in sink_paths.get(n, {})
        }
        if lengths:
            floor = max(lengths.values()) - 0.50
            frozen.update(n for n, length in lengths.items() if length < floor)
    acc = set(board.ddr_groups.acc_net_ids) - set(board.ddr_groups.reset_net_ids)
    for ref in dram_refs:
        lengths = {n: sink_paths[n][ref][1] for n in acc if ref in sink_paths.get(n, {})}
        if lengths:
            floor = max(lengths.values()) - 0.50
            frozen.update(n for n, length in lengths.items() if length < floor)
    return frozen


def _compute_minimax_diff_targets(
    board: BoardModel,
    se_segments: Sequence[TraceSegment],
    se_vias: Sequence[Via],
    cfg: RouterConfig,
    *,
    dqs_margin_mm: float = 0.45,
    ck_margin_mm: float = 0.85,
    post_accordion_midpoint: bool = False,
) -> Tuple[Dict[int, float], Dict[str, float]]:
    """Compute minimax DQS & CK target lengths balancing short-starved vs long SE outliers."""
    from .accordion_tuner import measure_em_uncontrolled_sink_paths

    sp = measure_em_uncontrolled_sink_paths(board, list(se_segments), list(se_vias), cfg)
    dqs_targets: Dict[int, float] = {}
    dqs_by_dram: Dict[str, List[float]] = defaultdict(list)

    for lid, bl in sorted(board.ddr_groups.byte_lanes.items()):
        dref = bl.dram_ref
        members = list(bl.dq_net_ids) + ([bl.dm_net_id] if bl.dm_net_id is not None else [])
        vals = [sp[nid][dref][1] for nid in members if dref in sp.get(nid, {})]
        if not vals:
            continue
        vmin, vmax = min(vals), max(vals)
        if post_accordion_midpoint:
            # True minimax midpoint after Stage 5A accordions minimizes max(|DQ - DQS|)
            tgt = 0.5 * (vmin + vmax)
        elif vmax - vmin > 3.2:
            # Pre-accordion target when spread > 3.2 mm: center DQS near midpoint before Stage 5A
            tgt = min(vmax + 0.15, 0.5 * (vmin + vmax) + 0.75)
        else:
            # Pre-accordion target: leave room for SE accordions without stranding long DQ outliers
            tgt = (vmax + 0.15) if (vmax - vmin <= 2.8) else max(vmin + 0.40, vmax - 0.85)
        dqs_targets[lid] = round(tgt, 4)
        dqs_by_dram[dref].append(tgt)

    dram_refs = [r for r in resolve_dram_order(board, cfg) if r in board.footprints]
    if not dram_refs:
        dram_refs = list(
            dict.fromkeys(
                bl.dram_ref
                for bl in sorted(board.ddr_groups.byte_lanes.values(), key=lambda b: b.lane_id)
                if bl.dram_ref in board.footprints
            )
        )
    rst_ids = set(board.ddr_groups.reset_net_ids)
    acc_ids = [nid for nid in board.ddr_groups.acc_net_ids if nid not in rst_ids]
    ck_targets: Dict[str, float] = {}
    for dref in dram_refs:
        avals = [sp[nid][dref][1] for nid in acc_ids if dref in sp.get(nid, {})]
        if not avals:
            continue
        amin, amax = min(avals), max(avals)
        wl_floor = max(dqs_by_dram.get(dref, [0.0])) + 0.60
        wl_ceil = min(dqs_by_dram.get(dref, [110.0])) + 83.00
        if post_accordion_midpoint:
            # True minimax midpoint after Stage 5A accordions minimizes max(|ACC - CK|)
            atgt = 0.5 * (amin + amax)
        else:
            # Pre-accordion target clamped to WL window balancing JEDEC ±20 mm window
            atgt = max(amin + 18.0, amax - 17.5)
        ck_targets[dref] = round(max(wl_floor, min(wl_ceil, atgt)), 4)

    return dqs_targets, ck_targets


def _widen_7628_coupled_diff_in_place(
    segments: Sequence[TraceSegment],
    vias: Sequence[Via],
    board: BoardModel,
    xcfg: XPConfig,
    diff_net_ids: Set[int],
) -> List[TraceSegment]:
    """On JLC04161H-7628, widen c2c=0.300 mm coupled diff segments from 0.120 mm to 0.145..0.160 mm (Zdiff=100.8 Ohm)."""
    if not segments or not diff_net_ids:
        return list(segments)

    partners = _diff_partner_map(board)
    pads_with_rot = _iter_board_pads_with_rot(board)
    pad_geoms = [_pad_exact_geometry(p, frot) for p, frot in pads_with_rot]
    all_vias = list(board.vias) + list(vias)
    min_cu = max(0.104, xcfg.min_clearance_mm + 0.004)
    min_hl = max(0.205, xcfg.min_via_hole_clearance_mm + 0.005)
    min_partner_gap = 0.136
    min_self_gap = 0.130

    cur = list(segments)
    lines = [LineString([(s.start.x, s.start.y), (s.end.x, s.end.y)]) for s in cur]
    for idx, s in enumerate(cur):
        if s.net_id not in diff_net_ids or s.layer not in ("F.Cu", "B.Cu") or s.width_mm >= 0.159:
            continue
        pnid = partners.get(s.net_id)
        ls = lines[idx]
        sx0, sx1 = min(s.start.x, s.end.x), max(s.start.x, s.end.x)
        sy0, sy1 = min(s.start.y, s.end.y), max(s.start.y, s.end.y)
        for w_try in (0.160, 0.155, 0.150, 0.145, 0.140, 0.135):
            if w_try <= s.width_mm + 1e-5:
                break
            hw = 0.5 * w_try
            ok = True
            for ov in all_vias:
                if ov.net_id == s.net_id:
                    continue
                req_v = hw + max(0.5 * ov.pad_mm + min_cu, 0.5 * ov.drill_mm + min_hl)
                if ov.pos.x < sx0 - req_v or ov.pos.x > sx1 + req_v or ov.pos.y < sy0 - req_v or ov.pos.y > sy1 + req_v:
                    continue
                if _point_seg_dist(ov.pos.x, ov.pos.y, s.start.x, s.start.y, s.end.x, s.end.y) < req_v:
                    ok = False
                    break
            if not ok:
                continue
            for (pad, _), pgeom in zip(pads_with_rot, pad_geoms):
                if pad.net_id == s.net_id or (s.layer not in pad.layers and "*.Cu" not in pad.layers):
                    continue
                if float(ls.distance(pgeom)) < hw + min_cu:
                    ok = False
                    break
            if not ok:
                continue
            for j, osg in enumerate(cur):
                if j == idx or osg.layer != s.layer:
                    continue
                if osg.net_id == s.net_id:
                    if (
                        s.start.distance_to(osg.start) < 0.03
                        or s.start.distance_to(osg.end) < 0.03
                        or s.end.distance_to(osg.start) < 0.03
                        or s.end.distance_to(osg.end) < 0.03
                    ):
                        continue
                    req_s = hw + 0.5 * osg.width_mm + min_self_gap
                elif pnid is not None and osg.net_id == pnid:
                    req_s = hw + 0.5 * osg.width_mm + min_partner_gap
                else:
                    req_s = hw + 0.5 * osg.width_mm + min_cu
                if (
                    sx1 < min(osg.start.x, osg.end.x) - req_s
                    or sx0 > max(osg.start.x, osg.end.x) + req_s
                    or sy1 < min(osg.start.y, osg.end.y) - req_s
                    or sy0 > max(osg.start.y, osg.end.y) + req_s
                ):
                    continue
                if float(ls.distance(lines[j])) < req_s:
                    ok = False
                    break
            if ok:
                cur[idx] = TraceSegment(s.net_id, s.layer, s.start, s.end, w_try, is_neckdown=w_try < 0.160, is_meander=s.is_meander)
                break
    return _deduplicate_segments(cur)


def _enforce_pairwise_clearance_widths(
    segs: Sequence[TraceSegment],
    vias: Sequence[Via],
    board: BoardModel,
    xcfg: XPConfig,
    *,
    locked_net_ids: Optional[Set[int]] = None,
    min_clr_mm: Optional[float] = None,
    min_hole_clr_mm: Optional[float] = None,
    width_step_mm: float = 0.005,
) -> List[TraceSegment]:
    """Eliminate synchronous Jacobi width oscillation and maximize symmetric 2D-EM widths cleanly."""
    if not segs:
        return []
    locked_set = locked_net_ids or set()
    tr_clr = (xcfg.min_clearance_mm + 0.006) if min_clr_mm is None else min_clr_mm
    hole_clr = (xcfg.min_via_hole_clearance_mm + 0.008) if min_hole_clr_mm is None else min_hole_clr_mm
    r_step = max(0.0005, 0.5 * float(width_step_mm))
    r_floor = 0.5 * max(0.090, min(xcfg.dram_neck_width_mm, xcfg.u1_neck_width_mm))
    sig_set = set(_board_signal_layers(board))
    plane_set = _board_plane_layers(board)
    n_cu = len(_LAYERS)
    ddr_net_ids = {s.net_id for s in segs} | {v.net_id for v in vias}

    obj_nets: List[int] = []
    obj_layers: List[int] = []
    obj_geos: List[Any] = []
    obj_radii: List[float] = []
    obj_is_via: List[bool] = []
    obj_drill_r: List[float] = []

    for fp in board.footprints.values():
        fp_rot = float(getattr(fp, "rotation_deg", 0.0) or 0.0)
        for p in fp.pads:
            pgeom = _pad_exact_geometry(p, fp_rot)
            lcode = _pad_layer_code(p, fp.layer)
            is_pth = getattr(p, "pad_type", "") in ("thru_hole", "np_thru_hole")
            p_dr = 0.5 * float(getattr(p, "drill_mm", 0.0) or 0.0) if is_pth else 0.0
            obj_nets.append(p.net_id)
            obj_layers.append(lcode)
            obj_geos.append(pgeom)
            obj_radii.append(0.0)
            obj_is_via.append(is_pth)
            obj_drill_r.append(p_dr)

    for s in board.segments:
        if s.net_id in ddr_net_ids or s.layer in plane_set:
            continue
        obj_nets.append(-1)
        obj_layers.append(_LAYER_IDX.get(s.layer, NON_CU_LAYER))
        obj_geos.append(s.to_centerline())
        obj_radii.append(0.5 * s.width_mm)
        obj_is_via.append(False)
        obj_drill_r.append(0.0)

    for v in list(board.vias) + list(vias):
        v_nid = v.net_id if v.net_id in ddr_net_ids else -1
        obj_nets.append(v_nid)
        obj_layers.append(THROUGH_ALL_LAYERS)
        obj_geos.append(Point(v.pos.x, v.pos.y))
        obj_radii.append(0.5 * v.pad_mm)
        obj_is_via.append(True)
        obj_drill_r.append(0.5 * v.drill_mm)

    cut = len(obj_geos)
    n_segs = len(segs)
    is_locked = np.array([s.net_id in locked_set or s.layer not in sig_set for s in segs], dtype=bool)
    cur_r = np.array([0.5 * s.width_mm for s in segs], dtype=float)

    for s, cr in zip(segs, cur_r):
        obj_nets.append(s.net_id)
        obj_layers.append(_LAYER_IDX.get(s.layer, NON_CU_LAYER))
        obj_geos.append(s.to_centerline())
        obj_radii.append(float(cr))
        obj_is_via.append(False)
        obj_drill_r.append(0.0)

    nets_arr = np.asarray(obj_nets, dtype=int)
    layers_arr = np.asarray(obj_layers, dtype=int)
    geos_arr = np.asarray(obj_geos, dtype=object)
    radii_arr = np.asarray(obj_radii, dtype=float)
    via_arr = np.asarray(obj_is_via, dtype=bool)
    drill_arr = np.asarray(obj_drill_r, dtype=float)

    tree = STRtree(geos_arr)
    q_s, q_j = tree.query(geos_arr[cut:], predicate="dwithin", distance=max(0.85, 2.2 * xcfg.se_width_mm + 0.35))
    q_i = q_s + cut

    layer_conflict = (
        ((layers_arr[q_i] == layers_arr[q_j]) & (layers_arr[q_i] < n_cu))
        | ((layers_arr[q_j] == THROUGH_ALL_LAYERS) & (layers_arr[q_i] < n_cu))
    )
    mask = layer_conflict & (nets_arr[q_i] != nets_arr[q_j])
    q_i, q_j = q_i[mask], q_j[mask]
    if len(q_i) == 0:
        return list(segs)

    raw_d = distance(geos_arr[q_i], geos_arr[q_j])

    # Pass 1: Hard caps against fixed obstacles (pads, vias, support traces, locked diff backbones)
    cap_r = cur_r.copy()
    for idx_pair in range(len(q_i)):
        si = int(q_i[idx_pair]) - cut
        if is_locked[si]:
            continue
        j = int(q_j[idx_pair])
        j_is_fixed = (j < cut) or bool(is_locked[j - cut])
        if not j_is_fixed:
            continue
        d = float(raw_d[idx_pair])
        req_other = float(radii_arr[j]) + tr_clr
        if via_arr[j]:
            req_other = max(req_other, float(drill_arr[j]) + hole_clr)
        avail = d - req_other
        q_avail = max(r_floor, math.floor((avail + 1e-7) / r_step) * r_step)
        if q_avail < cap_r[si]:
            cap_r[si] = q_avail

    # Pass 2: Symmetric budget split for every unlocked-unlocked segment pair still tighter than tr_clr
    for idx_pair in range(len(q_i)):
        i_abs = int(q_i[idx_pair])
        j_abs = int(q_j[idx_pair])
        if j_abs <= i_abs or j_abs < cut:
            continue
        si = i_abs - cut
        sj = j_abs - cut
        if is_locked[si] or is_locked[sj]:
            continue
        avail_sum = float(raw_d[idx_pair]) - tr_clr
        if cap_r[si] + cap_r[sj] <= avail_sum + 1e-7:
            continue
        half_sum = 0.5 * avail_sum
        if min(cap_r[si], cap_r[sj]) < half_sum:
            if cap_r[si] <= cap_r[sj]:
                rem = avail_sum - cap_r[si]
                cap_r[sj] = min(cap_r[sj], max(r_floor, math.floor((rem + 1e-7) / r_step) * r_step))
            else:
                rem = avail_sum - cap_r[sj]
                cap_r[si] = min(cap_r[si], max(r_floor, math.floor((rem + 1e-7) / r_step) * r_step))
        else:
            sym = max(r_floor, math.floor((half_sum + 1e-7) / r_step) * r_step)
            cap_r[si] = min(cap_r[si], sym)
            cap_r[sj] = min(cap_r[sj], sym)

    out: List[TraceSegment] = []
    for si in range(n_segs):
        s = segs[si]
        if is_locked[si]:
            out.append(s)
            continue
        nw = round(float(2.0 * cap_r[si]), 4)
        if abs(nw - s.width_mm) <= 1e-5:
            out.append(s)
        else:
            out.append(
                TraceSegment(
                    net_id=s.net_id,
                    layer=s.layer,
                    start=s.start,
                    end=s.end,
                    width_mm=nw,
                    is_neckdown=nw < xcfg.se_width_mm - 1e-4,
                    is_meander=s.is_meander,
                )
            )
    return out


def _nudge_segments_clear_of_via_holes(
    segments: Sequence[TraceSegment],
    vias: Sequence[Via],
    board: BoardModel,
    xcfg: XPConfig,
    *,
    locked_net_ids: Optional[Set[int]] = None,
) -> List[TraceSegment]:
    """Micro-nudge any unlocked interior vertex whose incident segment grazes a foreign via drill (< 0.204 mm)."""
    locked_set = locked_net_ids or set()
    segs = list(segments)
    all_vias = list(board.vias) + list(vias)
    if not segs or not all_vias:
        return segs

    pads_with_rot = _iter_board_pads_with_rot(board)
    pad_geoms = [_pad_exact_geometry(p, frot) for p, frot in pads_with_rot]
    min_clr = xcfg.min_clearance_mm + 0.003
    min_hole = xcfg.min_via_hole_clearance_mm + 0.007

    via_index, pad_index = BoundsIndex(), BoundsIndex()
    for idx, via in enumerate(all_vias):
        via_index.add_via(idx, via)
    for idx, geom in enumerate(pad_geoms):
        pad_index.add(idx, *geom.bounds)
    via_gap = max(min_clr, min_hole)

    sig_layers = _board_signal_layers(board)
    sig_set = set(sig_layers)
    fixed_vkeys: Set[Tuple[int, str, Tuple[int, int]]] = set()
    for pad, _ in pads_with_rot:
        pk = (int(round(pad.pos.x * 1000)), int(round(pad.pos.y * 1000)))
        for lyr in sig_layers:
            if lyr in pad.layers or "*.Cu" in pad.layers or board.footprints[pad.footprint_ref].layer == lyr:
                fixed_vkeys.add((pad.net_id, lyr, pk))
    for v in all_vias:
        vk = (int(round(v.pos.x * 1000)), int(round(v.pos.y * 1000)))
        for lyr in sig_layers:
            fixed_vkeys.add((v.net_id, lyr, vk))

    def _vk(pt: Point2D) -> Tuple[int, int]:
        return (int(round(pt.x * 1000)), int(round(pt.y * 1000)))

    def _is_interior_tjunction(nid: int, lyr: str, pt: Point2D) -> bool:
        for osg in segs:
            if osg.net_id != nid or osg.layer != lyr:
                continue
            if osg.start.distance_to(pt) <= 0.022 or osg.end.distance_to(pt) <= 0.022:
                continue
            if _point_seg_dist(pt.x, pt.y, osg.start.x, osg.start.y, osg.end.x, osg.end.y) <= 0.025:
                return True
        return False

    min_w_v = max(0.090, min(xcfg.dram_neck_width_mm, xcfg.u1_neck_width_mm))

    for _pass in range(12):
        dirty_nets: Set[int] = set()
        extra_tail: List[TraceSegment] = []
        moved_any = False
        n_base = len(segs)
        for idx in range(n_base):
            s = segs[idx]
            if s.net_id in dirty_nets or s.layer not in sig_set or s.net_id in locked_set:
                continue
            cur_s = segs[idx]
            hw = 0.5 * cur_s.width_mm
            hit_via: Optional[Via] = None
            hit_deficit = 0.0
            for vi in via_index.near_segment(cur_s, via_gap):
                ov = all_vias[vi]
                if ov.net_id == cur_s.net_id:
                    continue
                req = hw + max(0.5 * ov.drill_mm + min_hole, 0.5 * ov.pad_mm + min_clr)
                if (
                    ov.pos.x < min(cur_s.start.x, cur_s.end.x) - req
                    or ov.pos.x > max(cur_s.start.x, cur_s.end.x) + req
                    or ov.pos.y < min(cur_s.start.y, cur_s.end.y) - req
                    or ov.pos.y > max(cur_s.start.y, cur_s.end.y) + req
                ):
                    continue
                d = _point_seg_dist(ov.pos.x, ov.pos.y, cur_s.start.x, cur_s.start.y, cur_s.end.x, cur_s.end.y)
                if d < req - 1e-4 and (req - d) > hit_deficit:
                    hit_deficit = req - d
                    hit_via = ov
            if hit_via is None:
                continue

            # Outward unit vector perpendicular to cur_s pointing away from hit_via
            sdx, sdy = cur_s.end.x - cur_s.start.x, cur_s.end.y - cur_s.start.y
            slen = math.hypot(sdx, sdy)
            if slen < 1e-5:
                continue
            nx, ny = -sdy / slen, sdx / slen
            mx, my = 0.5 * (cur_s.start.x + cur_s.end.x), 0.5 * (cur_s.start.y + cur_s.end.y)
            if (mx - hit_via.pos.x) * nx + (my - hit_via.pos.y) * ny < 0.0:
                nx, ny = -nx, -ny

            k_start = (cur_s.net_id, cur_s.layer, _vk(cur_s.start))
            k_end = (cur_s.net_id, cur_s.layer, _vk(cur_s.end))
            def _is_v_anchor(pt: Point2D) -> bool:
                return (
                    any(pad.pos.distance_to(pt) <= 0.014 for pad, _ in pads_with_rot if pad.net_id == cur_s.net_id)
                    or any(v.pos.distance_to(pt) <= 0.014 for v in all_vias if v.net_id == cur_s.net_id)
                )

            free_start = (
                k_start not in fixed_vkeys
                and not _is_interior_tjunction(cur_s.net_id, cur_s.layer, cur_s.start)
                and not _is_v_anchor(cur_s.start)
            )
            free_end = (
                k_end not in fixed_vkeys
                and not _is_interior_tjunction(cur_s.net_id, cur_s.layer, cur_s.end)
                and not _is_v_anchor(cur_s.end)
            )
            inc_start = [
                (si_o, is_st)
                for si_o in range(n_base)
                if segs[si_o].net_id == cur_s.net_id and segs[si_o].layer == cur_s.layer
                for is_st, ept in ((True, segs[si_o].start), (False, segs[si_o].end))
                if ept.distance_to(cur_s.start) <= 0.008 and not _is_v_anchor(ept)
            ]
            inc_end = [
                (si_o, is_st)
                for si_o in range(n_base)
                if segs[si_o].net_id == cur_s.net_id and segs[si_o].layer == cur_s.layer
                for is_st, ept in ((True, segs[si_o].start), (False, segs[si_o].end))
                if ept.distance_to(cur_s.end) <= 0.008 and not _is_v_anchor(ept)
            ]
            if any(segs[si_o].net_id in dirty_nets for si_o, _ in inc_start + inc_end):
                continue

            shift_modes: List[Tuple[bool, bool]] = []
            if free_start and free_end:
                shift_modes.append((True, True))
            if free_start:
                shift_modes.append((True, False))
            if free_end:
                shift_modes.append((False, True))

            def _cand_segs_clear(cand_list: Sequence[TraceSegment], ignore_indices: Set[int]) -> bool:
                for c_sg in cand_list:
                    if c_sg.length_mm < 0.02:
                        return False
                    chw = 0.5 * c_sg.width_mm
                    cls = LineString([(c_sg.start.x, c_sg.start.y), (c_sg.end.x, c_sg.end.y)])
                    for vi in via_index.near_segment(c_sg, via_gap):
                        ov = all_vias[vi]
                        if ov.net_id == c_sg.net_id:
                            continue
                        req_v = chw + max(0.5 * ov.drill_mm + min_hole, 0.5 * ov.pad_mm + min_clr)
                        if _point_seg_dist(ov.pos.x, ov.pos.y, c_sg.start.x, c_sg.start.y, c_sg.end.x, c_sg.end.y) < req_v - 1e-4:
                            return False
                    for pi in pad_index.near_segment(c_sg, min_clr):
                        pad, pgeom = pads_with_rot[pi][0], pad_geoms[pi]
                        if pad.net_id == c_sg.net_id or (c_sg.layer not in pad.layers and "*.Cu" not in pad.layers):
                            continue
                        if float(cls.distance(pgeom)) < chw + min_clr - 1e-4:
                            return False
                    for o_idx, o_sg in enumerate(segs):
                        if o_idx in ignore_indices or o_sg.layer != c_sg.layer or o_sg.net_id == c_sg.net_id or o_sg.length_mm < 1e-4:
                            continue
                        eff_ohw = (0.5 * o_sg.width_mm) if (o_sg.net_id in locked_set) else min(0.5 * o_sg.width_mm, 0.5 * min_w_v)
                        req_t = chw + eff_ohw + min_clr
                        if (
                            max(c_sg.start.x, c_sg.end.x) < min(o_sg.start.x, o_sg.end.x) - req_t
                            or min(c_sg.start.x, c_sg.end.x) > max(o_sg.start.x, o_sg.end.x) + req_t
                            or max(c_sg.start.y, c_sg.end.y) < min(o_sg.start.y, o_sg.end.y) - req_t
                            or min(c_sg.start.y, c_sg.end.y) > max(o_sg.start.y, o_sg.end.y) + req_t
                        ):
                            continue
                        if float(cls.distance(LineString([(o_sg.start.x, o_sg.start.y), (o_sg.end.x, o_sg.end.y)]))) < req_t - 1e-4:
                            return False
                    for o_sg in extra_tail:
                        if o_sg.layer != c_sg.layer or o_sg.net_id == c_sg.net_id:
                            continue
                        eff_ohw = (0.5 * o_sg.width_mm) if (o_sg.net_id in locked_set) else min(0.5 * o_sg.width_mm, 0.5 * min_w_v)
                        req_t = chw + eff_ohw + min_clr
                        if float(cls.distance(LineString([(o_sg.start.x, o_sg.start.y), (o_sg.end.x, o_sg.end.y)]))) < req_t - 1e-4:
                            return False
                return True

            # Neck cur_s first if width > min_w_v reduces or clears via deficit
            if cur_s.width_mm > min_w_v + 1e-4:
                gain = 0.5 * (cur_s.width_mm - min_w_v)
                if gain >= hit_deficit - 1e-5:
                    segs[idx] = TraceSegment(
                        cur_s.net_id, cur_s.layer, cur_s.start, cur_s.end, min_w_v,
                        is_neckdown=True, is_meander=cur_s.is_meander,
                    )
                    dirty_nets.add(cur_s.net_id)
                    moved_any = True
                    continue
                cur_s = TraceSegment(
                    cur_s.net_id, cur_s.layer, cur_s.start, cur_s.end, min_w_v,
                    is_neckdown=True, is_meander=cur_s.is_meander,
                )
                segs[idx] = cur_s
                hw = 0.5 * min_w_v
                hit_deficit = max(0.002, hit_deficit - gain)

            applied = False
            for mv_s, mv_e in shift_modes:
                for step in (hit_deficit + 0.008, hit_deficit + 0.016, 2.0 * hit_deficit + 0.012, hit_deficit + 0.028):
                    if step > 0.110:
                        continue
                    aff: Dict[int, TraceSegment] = {}
                    new_s_pt = Point2D(round(cur_s.start.x + nx * step, 5), round(cur_s.start.y + ny * step, 5)) if mv_s else cur_s.start
                    new_e_pt = Point2D(round(cur_s.end.x + nx * step, 5), round(cur_s.end.y + ny * step, 5)) if mv_e else cur_s.end
                    if mv_s:
                        for si_inc, is_st in inc_start:
                            base_sg = aff.get(si_inc, segs[si_inc])
                            aff[si_inc] = TraceSegment(
                                base_sg.net_id,
                                base_sg.layer,
                                new_s_pt if is_st else base_sg.start,
                                base_sg.end if is_st else new_s_pt,
                                min(base_sg.width_mm, min_w_v),
                                is_neckdown=True,
                                is_meander=base_sg.is_meander,
                            )
                    if mv_e:
                        for si_inc, is_st in inc_end:
                            base_sg = aff.get(si_inc, segs[si_inc])
                            aff[si_inc] = TraceSegment(
                                base_sg.net_id,
                                base_sg.layer,
                                new_e_pt if is_st else base_sg.start,
                                base_sg.end if is_st else new_e_pt,
                                min(base_sg.width_mm, min_w_v),
                                is_neckdown=True,
                                is_meander=base_sg.is_meander,
                            )
                    if idx not in aff:
                        continue
                    if _cand_segs_clear(list(aff.values()), set(aff.keys())):
                        for si_inc, new_sg in aff.items():
                            segs[si_inc] = new_sg
                        dirty_nets.add(cur_s.net_id)
                        moved_any = True
                        applied = True
                        break
                if applied:
                    break

            # 2D lattice fallback on free endpoint(s) when 1D perpendicular shift hits an adjacent BGA pad
            if not applied and shift_modes:
                for mv_s, mv_e in shift_modes:
                    for kx in range(-6, 7):
                        ddx = kx * 0.020
                        for ky in range(-6, 7):
                            ddy = ky * 0.020
                            if (ddx * nx + ddy * ny) <= 0.004:
                                continue
                            aff = {}
                            new_s_pt = Point2D(round(cur_s.start.x + ddx, 5), round(cur_s.start.y + ddy, 5)) if mv_s else cur_s.start
                            new_e_pt = Point2D(round(cur_s.end.x + ddx, 5), round(cur_s.end.y + ddy, 5)) if mv_e else cur_s.end
                            if mv_s:
                                for si_inc, is_st in inc_start:
                                    base_sg = aff.get(si_inc, segs[si_inc])
                                    aff[si_inc] = TraceSegment(
                                        base_sg.net_id, base_sg.layer,
                                        new_s_pt if is_st else base_sg.start,
                                        base_sg.end if is_st else new_s_pt,
                                        min(base_sg.width_mm, min_w_v),
                                        is_neckdown=True, is_meander=base_sg.is_meander,
                                    )
                            if mv_e:
                                for si_inc, is_st in inc_end:
                                    base_sg = aff.get(si_inc, segs[si_inc])
                                    aff[si_inc] = TraceSegment(
                                        base_sg.net_id, base_sg.layer,
                                        new_e_pt if is_st else base_sg.start,
                                        base_sg.end if is_st else new_e_pt,
                                        min(base_sg.width_mm, min_w_v),
                                        is_neckdown=True, is_meander=base_sg.is_meander,
                                    )
                            if idx in aff and _cand_segs_clear(list(aff.values()), set(aff.keys())):
                                for si_inc, new_sg in aff.items():
                                    segs[si_inc] = new_sg
                                dirty_nets.add(cur_s.net_id)
                                moved_any = True
                                applied = True
                                break
                        if applied:
                            break
                    if applied:
                        break

            # Fallback: local 135-deg octilinear trapezoid bypass right opposite hit_via (leaves endpoints pinned!)
            if not applied and slen >= 0.08:
                tx, ty = sdx / slen, sdy / slen
                s_v = (hit_via.pos.x - cur_s.start.x) * tx + (hit_via.pos.y - cur_s.start.y) * ty
                w_byp = min_w_v
                for half_flat in (0.14, 0.10, 0.06, 0.03, 0.18, 0.24):
                    for h in (hit_deficit + 0.006, hit_deficit + 0.012, hit_deficit + 0.020, hit_deficit + 0.028):
                        h_eff = max(0.014, h)
                        s0 = max(0.0, s_v - half_flat - h_eff)
                        s3 = min(slen, s_v + half_flat + h_eff)
                        if s0 < 0.022:
                            s0 = 0.0
                        if slen - s3 < 0.022:
                            s3 = slen
                        q0_s = s0 + h_eff
                        q1_s = s3 - h_eff
                        if q1_s - q0_s < 0.022:
                            continue
                        p0 = Point2D(round(cur_s.start.x + tx * s0, 5), round(cur_s.start.y + ty * s0, 5))
                        q0 = Point2D(round(cur_s.start.x + tx * q0_s + nx * h_eff, 5), round(cur_s.start.y + ty * q0_s + ny * h_eff, 5))
                        q1 = Point2D(round(cur_s.start.x + tx * q1_s + nx * h_eff, 5), round(cur_s.start.y + ty * q1_s + ny * h_eff, 5))
                        p1 = Point2D(round(cur_s.start.x + tx * s3, 5), round(cur_s.start.y + ty * s3, 5))
                        byp_segs: List[TraceSegment] = []
                        if s0 > 1e-4:
                            byp_segs.append(TraceSegment(cur_s.net_id, cur_s.layer, cur_s.start, p0, w_byp, is_neckdown=True, is_meander=cur_s.is_meander))
                        byp_segs.append(TraceSegment(cur_s.net_id, cur_s.layer, p0, q0, w_byp, is_neckdown=True, is_meander=cur_s.is_meander))
                        byp_segs.append(TraceSegment(cur_s.net_id, cur_s.layer, q0, q1, w_byp, is_neckdown=True, is_meander=cur_s.is_meander))
                        byp_segs.append(TraceSegment(cur_s.net_id, cur_s.layer, q1, p1, w_byp, is_neckdown=True, is_meander=cur_s.is_meander))
                        if slen - s3 > 1e-4:
                            byp_segs.append(TraceSegment(cur_s.net_id, cur_s.layer, p1, cur_s.end, w_byp, is_neckdown=True, is_meander=cur_s.is_meander))
                        if _cand_segs_clear(byp_segs, {idx}):
                            segs[idx] = byp_segs[0]
                            extra_tail.extend(byp_segs[1:])
                            dirty_nets.add(cur_s.net_id)
                            moved_any = True
                            applied = True
                            break
                    if applied:
                        break
        if extra_tail:
            segs.extend(extra_tail)
        if not moved_any:
            break
    return _deduplicate_segments(segs)


def _center_offgrid_bga_vias(
    board: BoardModel,
    segments: Sequence[TraceSegment],
    vias: Sequence[Via],
    xcfg: XPConfig,
    *,
    locked_net_ids: Optional[Set[int]] = None,
) -> Tuple[List[TraceSegment], List[Via]]:
    """Center 0.10 mm-quantized signal vias onto exact continuous-mm max-min clearance centroids.

    Only triggers on vias whose clearance to a foreign pad, via, or track is ``< min_clr + 0.003``
    (or hole clearance ``< min_hole_clr + 0.003``), making it a 100% no-op on on-grid 4-layer
    catalog boards while restoring full ``>= 0.095..0.105 mm`` copper clearance on off-grid
    compacted BGAs AFTER ``prune_and_merge_barrels``.
    """
    if not vias:
        return list(segments), list(vias)

    locked_set = locked_net_ids or set()
    min_clr = xcfg.min_clearance_mm
    min_hole = xcfg.min_via_hole_clearance_mm
    sig_layers = _board_signal_layers(board)
    sig_set = set(sig_layers)
    plane_set = _board_plane_layers(board)
    min_neck_r = 0.5 * max(0.090, min(xcfg.dram_neck_width_mm, xcfg.u1_neck_width_mm))

    pads_with_rot = _iter_board_pads_with_rot(board)
    pad_records: List[Tuple[Pad, bool, float, BaseGeometry, Tuple[float, float, float, float], bool, float]] = []
    for pad, frot in pads_with_rot:
        w, h = pad.size_mm
        is_circ = getattr(pad, "shape", "circle") == "circle" or (abs(w - h) < 1e-4 and w <= 0.56)
        prad = 0.5 * max(w, h)
        pgeom = _pad_exact_geometry(pad, frot)
        is_pth = getattr(pad, "pad_type", "") in ("thru_hole", "np_thru_hole")
        p_dr = 0.5 * float(getattr(pad, "drill_mm", 0.0) or 0.0) if is_pth else 0.0
        pad_records.append((pad, is_circ, prad, pgeom, pgeom.bounds, is_pth, p_dr))

    ddr_ids = {s.net_id for s in segments} | {v.net_id for v in vias}
    support_vias = list(board.vias)
    support_segs = [s for s in board.segments if s.net_id not in ddr_ids]

    cur_segs = list(segments)
    updated_vias = list(vias)
    via_shifts: List[Tuple[int, Point2D, Point2D]] = []

    for idx_v, v in enumerate(updated_vias):
        if v.net_id in locked_set:
            continue
        vr = 0.5 * v.pad_mm
        dr = 0.5 * v.drill_mm
        vx0, vy0 = v.pos.x, v.pos.y

        near_pads = [
            rec
            for rec in pad_records
            if rec[0].net_id != v.net_id
            and rec[4][2] >= vx0 - 1.35
            and rec[4][0] <= vx0 + 1.35
            and rec[4][3] >= vy0 - 1.35
            and rec[4][1] <= vy0 + 1.35
        ]
        near_sig_segs = [
            osg
            for osg in cur_segs
            if osg.net_id != v.net_id
            and osg.layer in sig_set
            and max(osg.start.x, osg.end.x) >= vx0 - 1.35
            and min(osg.start.x, osg.end.x) <= vx0 + 1.35
            and max(osg.start.y, osg.end.y) >= vy0 - 1.35
            and min(osg.start.y, osg.end.y) <= vy0 + 1.35
        ]
        near_sup_segs = [
            ssg
            for ssg in support_segs
            if (ssg.layer in sig_set or ssg.layer in plane_set)
            and max(ssg.start.x, ssg.end.x) >= vx0 - 1.35
            and min(ssg.start.x, ssg.end.x) <= vx0 + 1.35
            and max(ssg.start.y, ssg.end.y) >= vy0 - 1.35
            and min(ssg.start.y, ssg.end.y) <= vy0 + 1.35
        ]

        def _eval_at(cx: float, cy: float) -> Tuple[float, float]:
            fixed_w = 99.0
            unlocked_w = 99.0
            pt_obj: Optional[Point] = None
            for pad, is_circ, prad, pgeom, _pb, is_pth, p_dr in near_pads:
                if is_circ:
                    d_center = math.hypot(cx - pad.pos.x, cy - pad.pos.y)
                    d_edge = d_center - prad
                else:
                    if pt_obj is None:
                        pt_obj = Point(cx, cy)
                    d_edge = float(pt_obj.distance(pgeom))
                    d_center = math.hypot(cx - pad.pos.x, cy - pad.pos.y)
                fixed_w = min(fixed_w, d_edge - vr - min_clr, d_edge - dr - min_hole)
                if is_pth:
                    fixed_w = min(fixed_w, d_center - dr - p_dr - min_hole)
            for j_v, ov in enumerate(updated_vias):
                if j_v == idx_v or abs(ov.pos.x - cx) > 1.35 or abs(ov.pos.y - cy) > 1.35:
                    continue
                d = math.hypot(cx - ov.pos.x, cy - ov.pos.y)
                fixed_w = min(fixed_w, d - dr - 0.5 * ov.drill_mm - min_hole)
                if ov.net_id != v.net_id:
                    fixed_w = min(
                        fixed_w,
                        d - vr - 0.5 * ov.pad_mm - min_clr,
                        d - dr - 0.5 * ov.pad_mm - min_hole,
                        d - vr - 0.5 * ov.drill_mm - min_hole,
                    )
            for ov in support_vias:
                if abs(ov.pos.x - cx) > 1.35 or abs(ov.pos.y - cy) > 1.35:
                    continue
                d = math.hypot(cx - ov.pos.x, cy - ov.pos.y)
                fixed_w = min(fixed_w, d - dr - 0.5 * ov.drill_mm - min_hole)
                if ov.net_id != v.net_id:
                    fixed_w = min(
                        fixed_w,
                        d - vr - 0.5 * ov.pad_mm - min_clr,
                        d - dr - 0.5 * ov.pad_mm - min_hole,
                        d - vr - 0.5 * ov.drill_mm - min_hole,
                    )
            pv_w = fixed_w
            req_v_cu = max(vr + min_clr, dr + min_hole)
            for osg in near_sig_segs:
                d = _point_seg_dist(cx, cy, osg.start.x, osg.start.y, osg.end.x, osg.end.y)
                if osg.net_id in locked_set:
                    fixed_w = min(fixed_w, d - 0.5 * osg.width_mm - req_v_cu)
                else:
                    eff_r = min(0.5 * osg.width_mm, min_neck_r)
                    m_hard = d - eff_r - req_v_cu
                    m_soft = m_hard - 0.02 * max(0.0, 0.5 * osg.width_mm - eff_r)
                    unlocked_w = min(unlocked_w, m_hard if m_hard < 0.003 else max(0.003, m_soft))
            for ssg in near_sup_segs:
                d = _point_seg_dist(cx, cy, ssg.start.x, ssg.start.y, ssg.end.x, ssg.end.y)
                if ssg.layer in plane_set:
                    fixed_w = min(fixed_w, d - 0.5 * ssg.width_mm - dr - 0.255)
                else:
                    fixed_w = min(fixed_w, d - 0.5 * ssg.width_mm - req_v_cu)
            return fixed_w, unlocked_w, pv_w

        def _score_from(fw: float, uw: float) -> Tuple[int, float, float]:
            # Tier 2: clears all immovable pads/vias (>= +0.002 mm) AND all unlocked tracks (>= +0.001 mm)
            # Tier 1: clears all immovable pads/vias (>= +0.002 mm), leaving <= 0.035 mm nudge for _nudge_segments_clear_of_via_holes
            # Tier 0: fallback maximizing worst immovable margin
            if fw >= 0.002 and uw >= 0.001:
                return (2, min(fw, uw), fw)
            if fw >= 0.002 and uw >= -0.038:
                return (1, uw, fw)
            return (0, min(fw, uw), fw)

        cur_fw, cur_uw, cur_pv = _eval_at(vx0, vy0)
        if min(cur_fw, cur_uw) >= 0.003:
            continue

        min_cand_fw = 0.002 if cur_fw >= 0.002 else cur_fw - 1e-4
        min_cand_pv = 0.002 if cur_pv >= 0.002 else cur_pv - 1e-4
        best_x, best_y = vx0, vy0
        init_sc = _score_from(cur_fw, cur_uw)
        best_sc = init_sc
        for k_step in range(-13, 14):
            cx = vx0 + k_step * 0.010
            for m_step in range(-13, 14):
                cy = vy0 + m_step * 0.010
                cand_fw, cand_uw, cand_pv = _eval_at(cx, cy)
                if cand_fw < min_cand_fw or cand_pv < min_cand_pv:
                    continue
                sc = _score_from(cand_fw, cand_uw)
                if sc > best_sc:
                    best_x, best_y, best_sc = cx, cy, sc
        cx0, cy0 = best_x, best_y
        for k_step in range(-5, 6):
            cx = cx0 + k_step * 0.002
            for m_step in range(-5, 6):
                cy = cy0 + m_step * 0.002
                cand_fw, cand_uw, cand_pv = _eval_at(cx, cy)
                if cand_fw < min_cand_fw or cand_pv < min_cand_pv:
                    continue
                sc = _score_from(cand_fw, cand_uw)
                if sc > best_sc:
                    best_x, best_y, best_sc = cx, cy, sc

        new_pos = Point2D(round(best_x, 5), round(best_y, 5))
        new_fw, _, new_pv = _eval_at(new_pos.x, new_pos.y)
        if (
            new_pos.distance_to(v.pos) > 1e-4
            and best_sc > init_sc
            and new_fw >= (0.002 if cur_fw >= 0.002 else cur_fw)
            and new_pv >= (0.002 if cur_pv >= 0.002 else cur_pv)
        ):
            via_shifts.append((v.net_id, v.pos, new_pos))
            updated_vias[idx_v] = Via(
                net_id=v.net_id,
                pos=new_pos,
                pad_mm=v.pad_mm,
                drill_mm=v.drill_mm,
                layers=v.layers,
                role=v.role,
            )

    if not via_shifts:
        return cur_segs, updated_vias

    # Split any interior pass-through segment at old via center so T-junction vias never detach
    shifts_by_net: Dict[int, List[Tuple[Point2D, Point2D]]] = defaultdict(list)
    for nid_v, old_p, new_p in via_shifts:
        shifts_by_net[nid_v].append((old_p, new_p))

    split_segs: List[TraceSegment] = []
    for s in cur_segs:
        net_sh = shifts_by_net.get(s.net_id)
        if not net_sh or s.layer not in sig_set or s.net_id in locked_set:
            split_segs.append(s)
            continue
        dx_s, dy_s = s.end.x - s.start.x, s.end.y - s.start.y
        l2_s = dx_s * dx_s + dy_s * dy_s
        if l2_s <= 1e-10:
            continue
        cuts: List[Tuple[float, Point2D]] = []
        for old_p, _new_p in net_sh:
            if s.start.distance_to(old_p) < 0.015 or s.end.distance_to(old_p) < 0.015:
                continue
            if _point_seg_dist(old_p.x, old_p.y, s.start.x, s.start.y, s.end.x, s.end.y) < 0.015:
                t = ((old_p.x - s.start.x) * dx_s + (old_p.y - s.start.y) * dy_s) / l2_s
                if 1e-4 < t < 1.0 - 1e-4:
                    cuts.append((t, old_p))
        if not cuts:
            split_segs.append(s)
        else:
            cuts.sort(key=lambda it: it[0])
            pts_c = [s.start] + [pt for _, pt in cuts] + [s.end]
            for pa, pb in zip(pts_c, pts_c[1:]):
                if pa.distance_to(pb) >= 1e-4:
                    split_segs.append(
                        TraceSegment(s.net_id, s.layer, pa, pb, s.width_mm, is_neckdown=s.is_neckdown, is_meander=s.is_meander)
                    )

    all_check_vias = list(support_vias) + list(updated_vias)

    def _score_cand_chain(chain: Sequence[TraceSegment]) -> float:
        worst_c = 99.0
        for csg in chain:
            chw = min(0.5 * csg.width_mm, min_neck_r)
            cls = LineString([(csg.start.x, csg.start.y), (csg.end.x, csg.end.y)])
            cx0, cx1 = min(csg.start.x, csg.end.x) - 0.9, max(csg.start.x, csg.end.x) + 0.9
            cy0, cy1 = min(csg.start.y, csg.end.y) - 0.9, max(csg.start.y, csg.end.y) + 0.9
            for pad, _ic, _pr, pgeom, pb, _ip, _pdr in pad_records:
                if pad.net_id == csg.net_id or (csg.layer not in pad.layers and "*.Cu" not in pad.layers):
                    continue
                if pb[2] < cx0 or pb[0] > cx1 or pb[3] < cy0 or pb[1] > cy1:
                    continue
                worst_c = min(worst_c, float(cls.distance(pgeom)) - chw - min_clr)
            for ov in all_check_vias:
                if ov.net_id == csg.net_id:
                    continue
                if ov.pos.x < cx0 or ov.pos.x > cx1 or ov.pos.y < cy0 or ov.pos.y > cy1:
                    continue
                d_v = _point_seg_dist(ov.pos.x, ov.pos.y, csg.start.x, csg.start.y, csg.end.x, csg.end.y)
                worst_c = min(worst_c, d_v - chw - max(0.5 * ov.pad_mm + min_clr, 0.5 * ov.drill_mm + min_hole))
        return worst_c

    def _octilinear_reanchor(p_from: Point2D, p_to: Point2D, nid: int, lyr: str, w: float) -> List[TraceSegment]:
        dx, dy = p_to.x - p_from.x, p_to.y - p_from.y
        adx, ady = abs(dx), abs(dy)
        if math.hypot(dx, dy) < 1e-5:
            return []
        w_eff = min(w, 2.0 * min_neck_r)
        if adx < 1e-4 or ady < 1e-4 or abs(adx - ady) < 1e-4 or min(adx, ady) < 0.013:
            return [TraceSegment(nid, lyr, p_from, p_to, w_eff, is_neckdown=True)]
        diag = min(adx, ady)
        sx = 1.0 if dx >= 0 else -1.0
        sy = 1.0 if dy >= 0 else -1.0
        mid1 = Point2D(round(p_from.x + sx * diag, 5), round(p_from.y + sy * diag, 5))
        mid2 = Point2D(round(p_to.x - sx * diag, 5), round(p_to.y - sy * diag, 5))
        c1 = [
            TraceSegment(nid, lyr, a, b, w_eff, is_neckdown=True)
            for a, b in ((p_from, mid1), (mid1, p_to))
            if a.distance_to(b) >= 1e-4
        ]
        c2 = [
            TraceSegment(nid, lyr, a, b, w_eff, is_neckdown=True)
            for a, b in ((p_from, mid2), (mid2, p_to))
            if a.distance_to(b) >= 1e-4
        ]
        return c1 if _score_cand_chain(c1) >= _score_cand_chain(c2) else c2

    reanchored: List[TraceSegment] = []
    for s in split_segs:
        net_sh = shifts_by_net.get(s.net_id)
        if not net_sh or s.layer not in sig_set or s.net_id in locked_set:
            reanchored.append(s)
            continue
        new_s, new_e = s.start, s.end
        for old_p, new_p in net_sh:
            if new_s.distance_to(old_p) < 0.015:
                new_s = new_p
            if new_e.distance_to(old_p) < 0.015:
                new_e = new_p
        if new_s == s.start and new_e == s.end:
            reanchored.append(s)
        else:
            reanchored.extend(_octilinear_reanchor(new_s, new_e, s.net_id, s.layer, s.width_mm))

    return _deduplicate_segments(reanchored), updated_vias


def _nudge_segments_clear_of_foreign_pads(
    segments: Sequence[TraceSegment],
    vias: Sequence[Via],
    board: BoardModel,
    xcfg: XPConfig,
    *,
    locked_net_ids: Optional[Set[int]] = None,
) -> List[TraceSegment]:
    """Micro-nudge or octilinear-bypass any unlocked segment grazing a foreign pad (< min_clr + 0.0015 mm).

    100% no-op on boards whose segments already satisfy ``>= min_clr + 0.0015 mm`` pad clearance,
    while centering 0.10 mm-grid BGA escape & channel segments onto off-grid BGA channel midpoints.
    """
    locked_set = locked_net_ids or set()
    segs = list(segments)
    if not segs:
        return segs

    all_vias = list(board.vias) + list(vias)
    pads_with_rot = _iter_board_pads_with_rot(board)
    pad_geoms = [_pad_exact_geometry(p, frot) for p, frot in pads_with_rot]
    pad_bounds = [g.bounds for g in pad_geoms]
    pad_index, via_index = BoundsIndex(), BoundsIndex()
    for i, bounds in enumerate(pad_bounds):
        pad_index.add(i, *bounds)
    for i, via in enumerate(all_vias):
        via_index.add_via(i, via)
    trigger_clr = xcfg.min_clearance_mm + 0.0004
    min_clr = xcfg.min_clearance_mm + 0.0018
    min_hole = xcfg.min_via_hole_clearance_mm + 0.0020
    min_w = max(0.090, min(xcfg.dram_neck_width_mm, xcfg.u1_neck_width_mm))

    sig_layers = _board_signal_layers(board)
    sig_set = set(sig_layers)

    same_net_anchors: Dict[Tuple[int, str], List[Point2D]] = defaultdict(list)
    for pad, _ in pads_with_rot:
        fp_lyr = board.footprints[pad.footprint_ref].layer if pad.footprint_ref in board.footprints else "F.Cu"
        for lyr in sig_layers:
            if lyr in pad.layers or "*.Cu" in pad.layers or lyr == fp_lyr:
                same_net_anchors[(pad.net_id, lyr)].append(pad.pos)
    for v in all_vias:
        for lyr in sig_layers:
            same_net_anchors[(v.net_id, lyr)].append(v.pos)

    def _vk(pt: Point2D) -> Tuple[int, int]:
        return (int(round(pt.x * 1000)), int(round(pt.y * 1000)))

    def _is_pin_or_via(nid: int, lyr: str, pt: Point2D) -> bool:
        return any(pt.distance_to(ap) <= 0.014 for ap in same_net_anchors.get((nid, lyr), ()))

    def _is_true_anchor(nid: int, lyr: str, pt: Point2D) -> bool:
        if _is_pin_or_via(nid, lyr, pt):
            return True
        # Protect interior T-junction taps onto colinear fly-by trunks from detaching
        for osg in segs:
            if osg.net_id != nid or osg.layer != lyr:
                continue
            if osg.start.distance_to(pt) <= 0.014 or osg.end.distance_to(pt) <= 0.014:
                continue
            if _point_seg_dist(pt.x, pt.y, osg.start.x, osg.start.y, osg.end.x, osg.end.y) <= 0.025:
                return True
        return False

    for _pass in range(8):
        dirty_nets: Set[int] = set()
        extra_tail: List[TraceSegment] = []
        moved_any = False
        n_base = len(segs)
        seg_index = BoundsIndex()
        for i, seg in enumerate(segs):
            seg_index.add_segment(i, seg)
        for idx in range(n_base):
            s = segs[idx]
            if s.net_id in dirty_nets or s.layer not in sig_set or s.net_id in locked_set or s.length_mm < 1e-4:
                continue
            cur_s = segs[idx]
            hw = 0.5 * cur_s.width_mm
            ls_cur = LineString([(cur_s.start.x, cur_s.start.y), (cur_s.end.x, cur_s.end.y)])
            sx0, sx1 = min(cur_s.start.x, cur_s.end.x), max(cur_s.start.x, cur_s.end.x)
            sy0, sy1 = min(cur_s.start.y, cur_s.end.y), max(cur_s.start.y, cur_s.end.y)

            hit_pad: Optional[Pad] = None
            hit_deficit = 0.0
            actual_gap = 99.0
            for pi in pad_index.query(sx0, sy0, sx1, sy1, hw + trigger_clr):
                pad, pgeom, pb = pads_with_rot[pi][0], pad_geoms[pi], pad_bounds[pi]
                if pad.net_id == cur_s.net_id or (cur_s.layer not in pad.layers and "*.Cu" not in pad.layers):
                    continue
                req_trig = hw + trigger_clr
                if pb[2] < sx0 - req_trig or pb[0] > sx1 + req_trig or pb[3] < sy0 - req_trig or pb[1] > sy1 + req_trig:
                    continue
                d_edge = float(ls_cur.distance(pgeom))
                if d_edge < req_trig - 1e-5 and (d_edge - hw) < actual_gap:
                    actual_gap = d_edge - hw
                    hit_deficit = (hw + min_clr) - d_edge
                    hit_pad = pad
            if hit_pad is None:
                continue

            # If necking down to min_w (0.090 mm) alone resolves pad clearance, neck first!
            if cur_s.width_mm > min_w + 1e-4 and (0.5 * cur_s.width_mm - 0.5 * min_w) >= hit_deficit - 1e-5:
                segs[idx] = TraceSegment(
                    cur_s.net_id, cur_s.layer, cur_s.start, cur_s.end, min_w,
                    is_neckdown=True, is_meander=cur_s.is_meander,
                )
                dirty_nets.add(cur_s.net_id)
                moved_any = True
                continue

            if cur_s.width_mm > min_w + 1e-4:
                cur_s = TraceSegment(
                    cur_s.net_id, cur_s.layer, cur_s.start, cur_s.end, min_w,
                    is_neckdown=True, is_meander=cur_s.is_meander,
                )
                segs[idx] = cur_s
                hw = 0.5 * min_w
                hit_deficit = max(0.002, hit_deficit - 0.5 * (s.width_mm - min_w))

            sdx, sdy = cur_s.end.x - cur_s.start.x, cur_s.end.y - cur_s.start.y
            slen = math.hypot(sdx, sdy)
            if slen < 1e-5:
                continue
            nx, ny = -sdy / slen, sdx / slen
            mx, my = 0.5 * (cur_s.start.x + cur_s.end.x), 0.5 * (cur_s.start.y + cur_s.end.y)
            if (mx - hit_pad.pos.x) * nx + (my - hit_pad.pos.y) * ny < 0.0:
                nx, ny = -nx, -ny

            # Outward directions: perpendicular, radial from hit_pad, and cardinal X/Y channel slides!
            t_cl = max(0.0, min(1.0, ((hit_pad.pos.x - cur_s.start.x) * sdx + (hit_pad.pos.y - cur_s.start.y) * sdy) / (slen * slen)))
            cpx, cpy = cur_s.start.x + t_cl * sdx, cur_s.start.y + t_cl * sdy
            rdx, rdy = cpx - hit_pad.pos.x, cpy - hit_pad.pos.y
            rlen = math.hypot(rdx, rdy)
            dirs = [(nx, ny)]
            if rlen > 1e-5:
                rx, ry = rdx / rlen, rdy / rlen
                if abs(rx - nx) > 0.08 or abs(ry - ny) > 0.08:
                    dirs.append((rx, ry))
            for cx_d, cy_d in ((1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)):
                if (cx_d * nx + cy_d * ny) > 0.25 and all(abs(cx_d - dx0) > 0.08 or abs(cy_d - dy0) > 0.08 for dx0, dy0 in dirs):
                    dirs.append((cx_d, cy_d))

            free_start = not _is_true_anchor(cur_s.net_id, cur_s.layer, cur_s.start)
            free_end = not _is_true_anchor(cur_s.net_id, cur_s.layer, cur_s.end)
            inc_start = [
                (si_o, is_st)
                for si_o in range(n_base)
                if segs[si_o].net_id == cur_s.net_id and segs[si_o].layer == cur_s.layer
                for is_st, ept in ((True, segs[si_o].start), (False, segs[si_o].end))
                if ept.distance_to(cur_s.start) <= 0.008 and not _is_pin_or_via(cur_s.net_id, cur_s.layer, ept)
            ]
            inc_end = [
                (si_o, is_st)
                for si_o in range(n_base)
                if segs[si_o].net_id == cur_s.net_id and segs[si_o].layer == cur_s.layer
                for is_st, ept in ((True, segs[si_o].start), (False, segs[si_o].end))
                if ept.distance_to(cur_s.end) <= 0.008 and not _is_pin_or_via(cur_s.net_id, cur_s.layer, ept)
            ]
            if any(segs[si_o].net_id in dirty_nets for si_o, _ in inc_start + inc_end):
                continue

            shift_modes: List[Tuple[bool, bool]] = []
            if free_start and free_end:
                shift_modes.append((True, True))
            if free_start:
                shift_modes.append((True, False))
            if free_end:
                shift_modes.append((False, True))

            def _cand_margin(
                cand_list: Sequence[TraceSegment],
                ignore_indices: Set[int],
                *,
                pad_floor_cutoff: float = -0.0001,
                clr_override: Optional[float] = None,
                hole_override: Optional[float] = None,
            ) -> float:
                eff_clr = min_clr if clr_override is None else clr_override
                eff_hole = min_hole if hole_override is None else hole_override
                worst_m = 99.0
                for c_sg in cand_list:
                    if c_sg.length_mm < 0.015:
                        return -99.0
                    chw = 0.5 * c_sg.width_mm
                    cls = LineString([(c_sg.start.x, c_sg.start.y), (c_sg.end.x, c_sg.end.y)])
                    cx0, cx1 = min(c_sg.start.x, c_sg.end.x), max(c_sg.start.x, c_sg.end.x)
                    cy0, cy1 = min(c_sg.start.y, c_sg.end.y), max(c_sg.start.y, c_sg.end.y)
                    reach = chw + max(eff_hole, eff_clr) + 0.1
                    for vi in via_index.query(cx0, cy0, cx1, cy1, reach):
                        ov = all_vias[vi]
                        if ov.net_id == c_sg.net_id:
                            continue
                        req_v = chw + max(0.5 * ov.drill_mm + eff_hole, 0.5 * ov.pad_mm + eff_clr)
                        if ov.pos.x < cx0 - req_v - 0.1 or ov.pos.x > cx1 + req_v + 0.1 or ov.pos.y < cy0 - req_v - 0.1 or ov.pos.y > cy1 + req_v + 0.1:
                            continue
                        m_v = _point_seg_dist(ov.pos.x, ov.pos.y, c_sg.start.x, c_sg.start.y, c_sg.end.x, c_sg.end.y) - req_v
                        if m_v < -0.0001:
                            return -99.0
                        worst_m = min(worst_m, m_v)
                    for pi in pad_index.query(cx0, cy0, cx1, cy1, reach):
                        pad_o, pgeom_o, pb_o = pads_with_rot[pi][0], pad_geoms[pi], pad_bounds[pi]
                        if pad_o.net_id == c_sg.net_id or (c_sg.layer not in pad_o.layers and "*.Cu" not in pad_o.layers):
                            continue
                        req_p = chw + eff_clr
                        if pb_o[2] < cx0 - req_p - 0.1 or pb_o[0] > cx1 + req_p + 0.1 or pb_o[3] < cy0 - req_p - 0.1 or pb_o[1] > cy1 + req_p + 0.1:
                            continue
                        m_p = float(cls.distance(pgeom_o)) - req_p
                        if m_p < pad_floor_cutoff:
                            return -99.0
                        worst_m = min(worst_m, m_p)
                    for o_idx in seg_index.query(cx0, cy0, cx1, cy1, reach):
                        o_sg = segs[o_idx]
                        if o_idx in ignore_indices or o_sg.layer != c_sg.layer or o_sg.net_id == c_sg.net_id or o_sg.length_mm < 1e-4:
                            continue
                        eff_ohw = (0.5 * o_sg.width_mm) if (o_sg.net_id in locked_set) else min(0.5 * o_sg.width_mm, 0.5 * min_w)
                        req_t = chw + eff_ohw + eff_clr
                        if (
                            cx1 < min(o_sg.start.x, o_sg.end.x) - req_t - 0.1
                            or cx0 > max(o_sg.start.x, o_sg.end.x) + req_t + 0.1
                            or cy1 < min(o_sg.start.y, o_sg.end.y) - req_t - 0.1
                            or cy0 > max(o_sg.start.y, o_sg.end.y) + req_t + 0.1
                        ):
                            continue
                        m_t = float(cls.distance(LineString([(o_sg.start.x, o_sg.start.y), (o_sg.end.x, o_sg.end.y)]))) - req_t
                        if m_t < -0.0001:
                            return -99.0
                        worst_m = min(worst_m, m_t)
                    for o_sg in extra_tail:
                        if o_sg.layer != c_sg.layer or o_sg.net_id == c_sg.net_id or o_sg.length_mm < 1e-4:
                            continue
                        eff_ohw = (0.5 * o_sg.width_mm) if (o_sg.net_id in locked_set) else min(0.5 * o_sg.width_mm, 0.5 * min_w)
                        req_t = chw + eff_ohw + eff_clr
                        m_t = float(cls.distance(LineString([(o_sg.start.x, o_sg.start.y), (o_sg.end.x, o_sg.end.y)]))) - req_t
                        if m_t < -0.0001:
                            return -99.0
                        worst_m = min(worst_m, m_t)
                return worst_m

            def _build_aff(mv_s: bool, mv_e: bool, ddx: float, ddy: float) -> Dict[int, TraceSegment]:
                aff_loc: Dict[int, TraceSegment] = {}
                new_s_pt = Point2D(round(cur_s.start.x + ddx, 5), round(cur_s.start.y + ddy, 5)) if mv_s else cur_s.start
                new_e_pt = Point2D(round(cur_s.end.x + ddx, 5), round(cur_s.end.y + ddy, 5)) if mv_e else cur_s.end
                if mv_s:
                    for si_inc, is_st in inc_start:
                        base_sg = aff_loc.get(si_inc, segs[si_inc])
                        aff_loc[si_inc] = TraceSegment(
                            base_sg.net_id,
                            base_sg.layer,
                            new_s_pt if is_st else base_sg.start,
                            base_sg.end if is_st else new_s_pt,
                            min(base_sg.width_mm, min_w),
                            is_neckdown=True,
                            is_meander=base_sg.is_meander,
                        )
                if mv_e:
                    for si_inc, is_st in inc_end:
                        base_sg = aff_loc.get(si_inc, segs[si_inc])
                        aff_loc[si_inc] = TraceSegment(
                            base_sg.net_id,
                            base_sg.layer,
                            new_e_pt if is_st else base_sg.start,
                            base_sg.end if is_st else new_e_pt,
                            min(base_sg.width_mm, min_w),
                            is_neckdown=True,
                            is_meander=base_sg.is_meander,
                        )
                return aff_loc

            best_aff: Optional[Dict[int, TraceSegment]] = None
            best_aff_m = -1.0
            for clr_1d, hole_1d, deltas_1d in (
                (min_clr, min_hole, (0.002, 0.006, 0.011, 0.018, 0.028, 0.042, 0.058)),
                (
                    xcfg.min_clearance_mm + 0.0005,
                    xcfg.min_via_hole_clearance_mm + 0.0005,
                    (-0.0012, -0.0006, 0.0, 0.0006, 0.0012, 0.0022, 0.004, 0.008, 0.014, 0.022),
                ),
            ):
                for mv_s, mv_e in shift_modes:
                    for ux, uy in dirs:
                        proj_scale = max(0.35, ux * nx + uy * ny)
                        req_step = hit_deficit / proj_scale
                        for delta_s in deltas_1d:
                            step = req_step + delta_s
                            if step <= 0.0005 or step > 0.135:
                                continue
                            aff = _build_aff(mv_s, mv_e, ux * step, uy * step)
                            if idx not in aff:
                                continue
                            cm = _cand_margin(list(aff.values()), set(aff.keys()), clr_override=clr_1d, hole_override=hole_1d)
                            if cm >= 0.0 and cm > best_aff_m:
                                best_aff_m = cm
                                best_aff = aff
                    if best_aff is not None:
                        break
                if best_aff is not None:
                    break

            # 2D elbow lattice search when 1D shift is pinched between two BGA pads (e.g. channel + 45-deg turn)
            if best_aff is None and shift_modes:
                for clr_try, hole_try in (
                    (min_clr, min_hole),
                    (xcfg.min_clearance_mm + 0.0006, xcfg.min_via_hole_clearance_mm + 0.0006),
                ):
                    for mv_s, mv_e in shift_modes:
                        base_aff = _build_aff(mv_s, mv_e, 0.0, 0.0)
                        if idx not in base_aff:
                            continue
                        best_ddx, best_ddy = 0.0, 0.0
                        found_clean = False
                        for kx in range(-7, 8):
                            ddx = kx * 0.020
                            for ky in range(-7, 8):
                                ddy = ky * 0.020
                                if kx == 0 and ky == 0:
                                    continue
                                aff = _build_aff(mv_s, mv_e, ddx, ddy)
                                cm = _cand_margin(list(aff.values()), set(aff.keys()), clr_override=clr_try, hole_override=hole_try)
                                if cm >= 0.0 and cm > best_aff_m:
                                    best_aff_m = cm
                                    best_aff = aff
                                    best_ddx, best_ddy = ddx, ddy
                                    found_clean = True
                        if found_clean:
                            for fx_k in (-3, -2, -1, 0, 1, 2, 3):
                                for fy_k in (-3, -2, -1, 0, 1, 2, 3):
                                    if fx_k == 0 and fy_k == 0:
                                        continue
                                    aff = _build_aff(mv_s, mv_e, best_ddx + fx_k * 0.003, best_ddy + fy_k * 0.003)
                                    cm = _cand_margin(list(aff.values()), set(aff.keys()), clr_override=clr_try, hole_override=hole_try)
                                    if cm > best_aff_m:
                                        best_aff_m = cm
                                        best_aff = aff
                            break
                    if best_aff is not None:
                        break

                # Compact Joint 2-endpoint 2D solve (+/-0.18 mm, 8 best start candidates x 11x11 end grid)
                if best_aff is None and free_start and free_end:
                    inc_s_only = [(si_o, is_st) for si_o, is_st in inc_start if si_o != idx]
                    s_cands: List[Tuple[float, float, float]] = []
                    d0_pad = cur_s.start.distance_to(hit_pad.pos)
                    tight_clr = xcfg.min_clearance_mm + 0.0006
                    tight_hole = xcfg.min_via_hole_clearance_mm + 0.0006
                    for kx in range(-5, 6):
                        ddx1 = kx * 0.032
                        for ky in range(-5, 6):
                            ddy1 = ky * 0.032
                            ns1 = Point2D(round(cur_s.start.x + ddx1, 5), round(cur_s.start.y + ddy1, 5))
                            s_list = [
                                TraceSegment(
                                    segs[si_o].net_id, segs[si_o].layer,
                                    ns1 if is_st else segs[si_o].start,
                                    segs[si_o].end if is_st else ns1,
                                    min(segs[si_o].width_mm, min_w),
                                    is_neckdown=True, is_meander=segs[si_o].is_meander,
                                )
                                for si_o, is_st in inc_s_only
                            ]
                            sm = 0.05 if not s_list else _cand_margin(
                                s_list, {si_o for si_o, _ in inc_s_only} | {idx},
                                clr_override=tight_clr, hole_override=tight_hole,
                            )
                            if sm >= 0.0:
                                pad_gain = ns1.distance_to(hit_pad.pos) - d0_pad + 0.5 * (ddx1 * nx + ddy1 * ny)
                                s_cands.append((pad_gain + 0.25 * min(sm, 0.05), ddx1, ddy1))
                    s_cands.sort(key=lambda it: -it[0])
                    for _sc_s, ddx1, ddy1 in s_cands[:8]:
                        ns1 = Point2D(round(cur_s.start.x + ddx1, 5), round(cur_s.start.y + ddy1, 5))
                        for kx2 in range(-5, 6):
                            ddx2 = kx2 * 0.032
                            for ky2 in range(-5, 6):
                                ddy2 = ky2 * 0.032
                                ne2 = Point2D(round(cur_s.end.x + ddx2, 5), round(cur_s.end.y + ddy2, 5))
                                aff_j: Dict[int, TraceSegment] = {}
                                for si_o, is_st in inc_start:
                                    bsg = aff_j.get(si_o, segs[si_o])
                                    aff_j[si_o] = TraceSegment(
                                        bsg.net_id, bsg.layer,
                                        ns1 if is_st else bsg.start,
                                        bsg.end if is_st else ns1,
                                        min(bsg.width_mm, min_w),
                                        is_neckdown=True, is_meander=bsg.is_meander,
                                    )
                                for si_o, is_st in inc_end:
                                    bsg = aff_j.get(si_o, segs[si_o])
                                    aff_j[si_o] = TraceSegment(
                                        bsg.net_id, bsg.layer,
                                        ne2 if is_st else bsg.start,
                                        bsg.end if is_st else ne2,
                                        min(bsg.width_mm, min_w),
                                        is_neckdown=True, is_meander=bsg.is_meander,
                                    )
                                if idx not in aff_j:
                                    continue
                                cm = _cand_margin(list(aff_j.values()), set(aff_j.keys()), clr_override=tight_clr, hole_override=tight_hole)
                                if cm >= 0.0 and cm > best_aff_m:
                                    best_aff_m = cm
                                    best_aff = aff_j
                        if best_aff is not None:
                            break

            if best_aff is not None:
                for si_inc, new_sg in best_aff.items():
                    segs[si_inc] = new_sg
                    seg_index.add_segment(si_inc, new_sg)
                dirty_nets.add(cur_s.net_id)
                moved_any = True
                continue

            # Fallback 0: 2-hop / 3-hop chain octilinear re-knee (e.g. early 45-deg turn cutting a BGA pad corner
            # before entering the net's own adjacent BGA pad -> re-knee through exact quad center!)
            applied = False
            chain_trials: List[Tuple[Point2D, Point2D, Set[int]]] = []
            prev_only = [(si_o, is_st) for si_o, is_st in inc_start if si_o != idx] if free_start else []
            next_only = [(si_o, is_st) for si_o, is_st in inc_end if si_o != idx] if free_end else []
            p_prev_pt: Optional[Point2D] = None
            prev_si = -1
            if len(prev_only) == 1:
                prev_si, prev_is_st = prev_only[0]
                p_prev_pt = segs[prev_si].end if prev_is_st else segs[prev_si].start
                chain_trials.append((p_prev_pt, cur_s.end, {prev_si, idx}))
            p_next_pt: Optional[Point2D] = None
            next_si = -1
            if len(next_only) == 1:
                next_si, next_is_st = next_only[0]
                p_next_pt = segs[next_si].end if next_is_st else segs[next_si].start
                chain_trials.append((cur_s.start, p_next_pt, {idx, next_si}))
            if p_prev_pt is not None and p_next_pt is not None and prev_si != next_si:
                chain_trials.insert(0, (p_prev_pt, p_next_pt, {prev_si, idx, next_si}))

            for pa_c, pb_c, rem_set in chain_trials:
                cdx, cdy = pb_c.x - pa_c.x, pb_c.y - pa_c.y
                cadx, cady = abs(cdx), abs(cdy)
                if math.hypot(cdx, cdy) < 0.05 or math.hypot(cdx, cdy) > 2.40:
                    continue
                cand_knees: List[List[Point2D]] = [[pa_c, pb_c]]
                if cadx > 0.015 and cady > 0.015:
                    cdiag = min(cadx, cady)
                    csx = 1.0 if cdx >= 0 else -1.0
                    csy = 1.0 if cdy >= 0 else -1.0
                    ck1 = Point2D(round(pa_c.x + csx * cdiag, 5), round(pa_c.y + csy * cdiag, 5))
                    ck2 = Point2D(round(pb_c.x - csx * cdiag, 5), round(pb_c.y - csy * cdiag, 5))
                    for base_k in (ck1, ck2):
                        for jx in (0.0, -0.025, 0.025, -0.050, 0.050):
                            for jy in (0.0, -0.025, 0.025, -0.050, 0.050):
                                cand_knees.append([pa_c, Point2D(round(base_k.x + jx, 5), round(base_k.y + jy, 5)), pb_c])
                best_chain_segs: Optional[List[TraceSegment]] = None
                best_chain_m = -1.0
                for pts_ck in cand_knees:
                    ck_segs = [
                        TraceSegment(cur_s.net_id, cur_s.layer, a_p, b_p, min_w, is_neckdown=True, is_meander=cur_s.is_meander)
                        for a_p, b_p in zip(pts_ck, pts_ck[1:])
                        if a_p.distance_to(b_p) >= 0.016
                    ]
                    if not ck_segs:
                        continue
                    cm = _cand_margin(ck_segs, rem_set)
                    if cm >= 0.0 and cm > best_chain_m:
                        best_chain_m = cm
                        best_chain_segs = ck_segs
                if best_chain_segs is not None:
                    rem_sorted = sorted(rem_set)
                    segs[rem_sorted[0]] = best_chain_segs[0]
                    seg_index.add_segment(rem_sorted[0], best_chain_segs[0])
                    for r_drop in rem_sorted[1:]:
                        # Zero-length placeholder dropped by _deduplicate_segments at end
                        segs[r_drop] = TraceSegment(cur_s.net_id, cur_s.layer, pa_c, pa_c, min_w)
                    extra_tail.extend(best_chain_segs[1:])
                    dirty_nets.add(cur_s.net_id)
                    moved_any = True
                    applied = True
                    break

            if applied:
                continue

            # Fallback 0.5: 1-hop unlocked neighbor track micro-plow across ALL outward dirs (including cardinal
            # channel slides like DDR_A11/DDR_A6 and DDR_DQ19/DDR_DQ17 inside a 4-ball BGA quad!), moving ONLY
            # the colliding vertices of blk_nid so far channel vertices stay centered!
            if shift_modes:
                tight_clr = xcfg.min_clearance_mm + 0.0003
                tight_hole = xcfg.min_via_hole_clearance_mm + 0.0004
                plow_vecs: List[Tuple[float, float]] = []
                for ux_p, uy_p in dirs:
                    ps = max(0.35, ux_p * nx + uy_p * ny)
                    rs = hit_deficit / ps
                    for ds_p in (0.004, 0.015, 0.030, 0.050, 0.075, 0.105, 0.140):
                        st_p = rs + ds_p
                        if st_p <= 0.240:
                            for orth_off in (0.0, -0.006, 0.006, -0.016, 0.016, -0.026, 0.026):
                                plow_vecs.append((ux_p * st_p - orth_off * uy_p, uy_p * st_p + orth_off * ux_p))
                for mv_s, mv_e in shift_modes:
                    for ddx_c, ddy_c in plow_vecs:
                        aff_c = _build_aff(mv_s, mv_e, ddx_c, ddy_c)
                        if idx not in aff_c:
                            continue
                        pads_vias_ok = True
                        blocking_indices: List[int] = []
                        for c_sg in aff_c.values():
                            if c_sg.length_mm < 0.015:
                                pads_vias_ok = False
                                break
                            chw = 0.5 * c_sg.width_mm
                            cls = LineString([(c_sg.start.x, c_sg.start.y), (c_sg.end.x, c_sg.end.y)])
                            for ov in all_vias:
                                if ov.net_id != c_sg.net_id and _point_seg_dist(ov.pos.x, ov.pos.y, c_sg.start.x, c_sg.start.y, c_sg.end.x, c_sg.end.y) < chw + max(0.5 * ov.drill_mm + tight_hole, 0.5 * ov.pad_mm + tight_clr) - 1e-4:
                                    pads_vias_ok = False
                                    break
                            if not pads_vias_ok:
                                break
                            for (pad_o, _), pgeom_o, pb_o in zip(pads_with_rot, pad_geoms, pad_bounds):
                                if pad_o.net_id == c_sg.net_id or (c_sg.layer not in pad_o.layers and "*.Cu" not in pad_o.layers):
                                    continue
                                if pb_o[2] < min(c_sg.start.x, c_sg.end.x) - 0.3 or pb_o[0] > max(c_sg.start.x, c_sg.end.x) + 0.3 or pb_o[3] < min(c_sg.start.y, c_sg.end.y) - 0.3 or pb_o[1] > max(c_sg.start.y, c_sg.end.y) + 0.3:
                                    continue
                                if float(cls.distance(pgeom_o)) < chw + tight_clr - 1e-4:
                                    pads_vias_ok = False
                                    break
                            if not pads_vias_ok:
                                break
                            for o_idx, o_sg in enumerate(segs):
                                if o_idx in aff_c or o_sg.layer != c_sg.layer or o_sg.net_id == c_sg.net_id or o_sg.length_mm < 1e-4:
                                    continue
                                eff_ohw = (0.5 * o_sg.width_mm) if (o_sg.net_id in locked_set) else min(0.5 * o_sg.width_mm, 0.5 * min_w)
                                req_t = chw + eff_ohw + tight_clr
                                if (
                                    max(c_sg.start.x, c_sg.end.x) < min(o_sg.start.x, o_sg.end.x) - req_t
                                    or min(c_sg.start.x, c_sg.end.x) > max(o_sg.start.x, o_sg.end.x) + req_t
                                    or max(c_sg.start.y, c_sg.end.y) < min(o_sg.start.y, o_sg.end.y) - req_t
                                    or min(c_sg.start.y, c_sg.end.y) > max(o_sg.start.y, o_sg.end.y) + req_t
                                ):
                                    continue
                                if float(cls.distance(LineString([(o_sg.start.x, o_sg.start.y), (o_sg.end.x, o_sg.end.y)]))) < req_t - 1e-4:
                                    if o_sg.net_id in locked_set or o_sg.net_id in dirty_nets:
                                        pads_vias_ok = False
                                        break
                                    blocking_indices.append(o_idx)
                            if not pads_vias_ok:
                                break
                        if not pads_vias_ok or not blocking_indices:
                            continue
                        blk_nets = {segs[bi].net_id for bi in blocking_indices}
                        if len(blk_nets) != 1:
                            continue
                        blk_nid = next(iter(blk_nets))
                        cand_blk_pts: List[Point2D] = []
                        for bi in set(blocking_indices):
                            for bpt in (segs[bi].start, segs[bi].end):
                                if not _is_true_anchor(blk_nid, cur_s.layer, bpt) and all(bpt.distance_to(ep0) > 0.008 for ep0 in cand_blk_pts):
                                    cand_blk_pts.append(bpt)
                        if not cand_blk_pts:
                            continue
                        blk_set = set(blocking_indices)
                        for b_ux, b_uy in dirs:
                            for p_step in (0.020, 0.038, 0.060, 0.085, 0.115):
                                active_blk_pts: List[Point2D] = []
                                for bpt in cand_blk_pts:
                                    bpt_new = Point2D(round(bpt.x + b_ux * p_step, 5), round(bpt.y + b_uy * p_step, 5))
                                    bpt_ok = True
                                    for si_nb in range(n_base):
                                        if si_nb in blk_set:
                                            continue
                                        nbsg = segs[si_nb]
                                        if nbsg.net_id != blk_nid or nbsg.layer != cur_s.layer or nbsg.length_mm < 1e-4:
                                            continue
                                        if nbsg.start.distance_to(bpt) <= 0.008:
                                            t_ls = LineString([(bpt_new.x, bpt_new.y), (nbsg.end.x, nbsg.end.y)])
                                        elif nbsg.end.distance_to(bpt) <= 0.008:
                                            t_ls = LineString([(nbsg.start.x, nbsg.start.y), (bpt_new.x, bpt_new.y)])
                                        else:
                                            continue
                                        for (pad_o, _), pgeom_o, pb_o in zip(pads_with_rot, pad_geoms, pad_bounds):
                                            if pad_o.net_id == blk_nid or (cur_s.layer not in pad_o.layers and "*.Cu" not in pad_o.layers):
                                                continue
                                            if pb_o[2] < bpt_new.x - 0.6 or pb_o[0] > bpt_new.x + 0.6 or pb_o[3] < bpt_new.y - 0.6 or pb_o[1] > bpt_new.y + 0.6:
                                                continue
                                            if float(t_ls.distance(pgeom_o)) < 0.5 * min_w + tight_clr - 1e-4:
                                                bpt_ok = False
                                                break
                                        if not bpt_ok:
                                            break
                                    if bpt_ok:
                                        active_blk_pts.append(bpt)
                                if not active_blk_pts:
                                    continue
                                comb_aff = dict(aff_c)
                                for si_b in range(n_base):
                                    bsg = segs[si_b]
                                    if bsg.net_id != blk_nid or bsg.layer != cur_s.layer:
                                        continue
                                    ns_b = Point2D(round(bsg.start.x + b_ux * p_step, 5), round(bsg.start.y + b_uy * p_step, 5)) if any(bsg.start.distance_to(bp) <= 0.008 for bp in active_blk_pts) else bsg.start
                                    ne_b = Point2D(round(bsg.end.x + b_ux * p_step, 5), round(bsg.end.y + b_uy * p_step, 5)) if any(bsg.end.distance_to(bp) <= 0.008 for bp in active_blk_pts) else bsg.end
                                    if ns_b != bsg.start or ne_b != bsg.end:
                                        comb_aff[si_b] = TraceSegment(
                                            bsg.net_id, bsg.layer, ns_b, ne_b, min(bsg.width_mm, min_w),
                                            is_neckdown=True, is_meander=bsg.is_meander,
                                        )
                                if _cand_margin(list(comb_aff.values()), set(comb_aff.keys()), clr_override=tight_clr, hole_override=tight_hole) >= 0.0:
                                    cross_ok = True
                                    cur_vals = [sg_x for sg_x in comb_aff.values() if sg_x.net_id == cur_s.net_id]
                                    blk_vals = [sg_x for sg_x in comb_aff.values() if sg_x.net_id == blk_nid]
                                    for sg_a in cur_vals:
                                        lsa = LineString([(sg_a.start.x, sg_a.start.y), (sg_a.end.x, sg_a.end.y)])
                                        for sg_b in blk_vals:
                                            if float(lsa.distance(LineString([(sg_b.start.x, sg_b.start.y), (sg_b.end.x, sg_b.end.y)]))) < 0.5 * (sg_a.width_mm + sg_b.width_mm) + tight_clr - 1e-4:
                                                cross_ok = False
                                                break
                                        if not cross_ok:
                                            break
                                    if cross_ok:
                                        for si_inc, new_sg in comb_aff.items():
                                            segs[si_inc] = new_sg
                                            seg_index.add_segment(si_inc, new_sg)
                                        dirty_nets.add(cur_s.net_id)
                                        dirty_nets.add(blk_nid)
                                        moved_any = True
                                        applied = True
                                        break
                            if applied:
                                break
                        if applied:
                            break
                    if applied:
                        break

            if applied:
                continue

            # Fallback 0.6: 1-hop unlocked signal-via micro-plow when cur_s is pinched between immovable
            # hit_pad and a single unlocked signal via (e.g. VIA [DDR_A13] at 0.742 mm from Pad T2)!
            if isinstance(vias, list) and slen >= 0.10:
                tight_clr_v = xcfg.min_clearance_mm + 0.0005
                tight_hole_v = xcfg.min_via_hole_clearance_mm + 0.0005
                n_board_vias = len(board.vias)
                via_plow_cands: List[Tuple[Dict[int, TraceSegment], List[TraceSegment]]] = []
                tx_v, ty_v = sdx / slen, sdy / slen
                # Prefer pinned-endpoint 135-deg octilinear trapezoid on cur_s first (zero neighbor-segment disturbance!)
                for h_tv in (max(0.013, hit_deficit + 0.003), max(0.016, hit_deficit + 0.009), max(0.022, hit_deficit + 0.016)):
                    if slen >= 2.0 * h_tv + 0.025:
                        q0_tv = Point2D(round(cur_s.start.x + tx_v * h_tv + nx * h_tv, 5), round(cur_s.start.y + ty_v * h_tv + ny * h_tv, 5))
                        q1_tv = Point2D(round(cur_s.start.x + tx_v * (slen - h_tv) + nx * h_tv, 5), round(cur_s.start.y + ty_v * (slen - h_tv) + ny * h_tv, 5))
                        t1 = TraceSegment(cur_s.net_id, cur_s.layer, cur_s.start, q0_tv, min_w, is_neckdown=True, is_meander=cur_s.is_meander)
                        t2 = TraceSegment(cur_s.net_id, cur_s.layer, q0_tv, q1_tv, min_w, is_neckdown=True, is_meander=cur_s.is_meander)
                        t3 = TraceSegment(cur_s.net_id, cur_s.layer, q1_tv, cur_s.end, min_w, is_neckdown=True, is_meander=cur_s.is_meander)
                        via_plow_cands.append(({idx: t1}, [t2, t3]))
                for mv_s, mv_e in shift_modes:
                    for step_cv in (hit_deficit + 0.003, hit_deficit + 0.010):
                        aff_cv = _build_aff(mv_s, mv_e, nx * step_cv, ny * step_cv)
                        if idx in aff_cv:
                            via_plow_cands.append((aff_cv, []))

                for aff_cv, extra_cv in via_plow_cands:
                    cand_segs_cv = list(aff_cv.values()) + extra_cv
                    pt_ok = True
                    hit_sig_vi: Set[int] = set()
                    for c_sg in cand_segs_cv:
                        if c_sg.length_mm < 0.015:
                            pt_ok = False
                            break
                        chw = 0.5 * c_sg.width_mm
                        cls = LineString([(c_sg.start.x, c_sg.start.y), (c_sg.end.x, c_sg.end.y)])
                        for (pad_o, _), pgeom_o, pb_o in zip(pads_with_rot, pad_geoms, pad_bounds):
                            if pad_o.net_id == c_sg.net_id or (c_sg.layer not in pad_o.layers and "*.Cu" not in pad_o.layers):
                                continue
                            if pb_o[2] < min(c_sg.start.x, c_sg.end.x) - 0.3 or pb_o[0] > max(c_sg.start.x, c_sg.end.x) + 0.3 or pb_o[3] < min(c_sg.start.y, c_sg.end.y) - 0.3 or pb_o[1] > max(c_sg.start.y, c_sg.end.y) + 0.3:
                                continue
                            if float(cls.distance(pgeom_o)) < chw + tight_clr_v - 1e-4:
                                pt_ok = False
                                break
                        if not pt_ok:
                            break
                        for o_idx, o_sg in enumerate(segs):
                            if o_idx in aff_cv or o_sg.layer != c_sg.layer or o_sg.net_id == c_sg.net_id or o_sg.length_mm < 1e-4:
                                continue
                            eff_ohw = (0.5 * o_sg.width_mm) if (o_sg.net_id in locked_set) else min(0.5 * o_sg.width_mm, 0.5 * min_w)
                            if float(cls.distance(LineString([(o_sg.start.x, o_sg.start.y), (o_sg.end.x, o_sg.end.y)]))) < chw + eff_ohw + tight_clr_v - 1e-4:
                                pt_ok = False
                                break
                        if not pt_ok:
                            break
                        for idx_av, ov in enumerate(all_vias):
                            if ov.net_id == c_sg.net_id:
                                continue
                            req_v = chw + max(0.5 * ov.drill_mm + tight_hole_v, 0.5 * ov.pad_mm + tight_clr_v)
                            if _point_seg_dist(ov.pos.x, ov.pos.y, c_sg.start.x, c_sg.start.y, c_sg.end.x, c_sg.end.y) < req_v - 1e-4:
                                if idx_av < n_board_vias or ov.net_id in locked_set or ov.net_id in dirty_nets or ov.net_id in board.ddr_groups.gnd_net_ids:
                                    pt_ok = False
                                    break
                                hit_sig_vi.add(idx_av - n_board_vias)
                        if not pt_ok:
                            break
                    if not pt_ok or len(hit_sig_vi) != 1:
                        continue
                    svi = next(iter(hit_sig_vi))
                    bv = vias[svi]
                    bvr, bdr = 0.5 * bv.pad_mm, 0.5 * bv.drill_mm
                    for v_step in (0.022, 0.036, 0.052):
                        nv_pos = Point2D(round(bv.pos.x + nx * v_step, 5), round(bv.pos.y + ny * v_step, 5))
                        nv_pt = Point(nv_pos.x, nv_pos.y)
                        v_ok = True
                        for (pad_o, _), pgeom_o, pb_o in zip(pads_with_rot, pad_geoms, pad_bounds):
                            if pad_o.net_id == bv.net_id:
                                continue
                            if pb_o[2] < nv_pos.x - 0.6 or pb_o[0] > nv_pos.x + 0.6 or pb_o[3] < nv_pos.y - 0.6 or pb_o[1] > nv_pos.y + 0.6:
                                continue
                            de = float(nv_pt.distance(pgeom_o))
                            if de < max(bvr + tight_clr_v, bdr + tight_hole_v) - 1e-4:
                                v_ok = False
                                break
                        if not v_ok:
                            continue
                        for idx_av, ov in enumerate(all_vias):
                            if idx_av == n_board_vias + svi:
                                continue
                            dv = nv_pos.distance_to(ov.pos)
                            if dv < bdr + 0.5 * ov.drill_mm + tight_hole_v - 1e-4:
                                v_ok = False
                                break
                            if ov.net_id != bv.net_id and dv < max(bvr + 0.5 * ov.pad_mm + tight_clr_v, bdr + 0.5 * ov.pad_mm + tight_hole_v, bvr + 0.5 * ov.drill_mm + tight_hole_v) - 1e-4:
                                v_ok = False
                                break
                        if not v_ok:
                            continue
                        via_stubs: List[TraceSegment] = []
                        touched_lyrs = {
                            bsg.layer
                            for bsg in segs
                            if bsg.net_id == bv.net_id
                            and bsg.layer in sig_set
                            and _point_seg_dist(bv.pos.x, bv.pos.y, bsg.start.x, bsg.start.y, bsg.end.x, bsg.end.y) <= 0.025
                        }
                        for t_lyr in sorted(touched_lyrs):
                            via_stubs.append(TraceSegment(bv.net_id, t_lyr, bv.pos, nv_pos, min_w, is_neckdown=True))
                        for o_idx, o_sg in enumerate(segs):
                            if o_idx in aff_cv:
                                continue
                            if o_sg.net_id == bv.net_id or o_sg.layer not in sig_set or o_sg.length_mm < 1e-4:
                                continue
                            eff_ohw = (0.5 * o_sg.width_mm) if (o_sg.net_id in locked_set) else min(0.5 * o_sg.width_mm, 0.5 * min_w)
                            if _point_seg_dist(nv_pos.x, nv_pos.y, o_sg.start.x, o_sg.start.y, o_sg.end.x, o_sg.end.y) < eff_ohw + max(bvr + tight_clr_v, bdr + tight_hole_v) - 1e-4:
                                v_ok = False
                                break
                        if not v_ok:
                            continue
                        for c_sg in cand_segs_cv:
                            if _point_seg_dist(nv_pos.x, nv_pos.y, c_sg.start.x, c_sg.start.y, c_sg.end.x, c_sg.end.y) < 0.5 * c_sg.width_mm + max(bvr + tight_clr_v, bdr + tight_hole_v) - 1e-4:
                                v_ok = False
                                break
                        if not v_ok:
                            continue
                        old_v_obj = vias[svi]
                        new_v_obj = Via(bv.net_id, nv_pos, bv.pad_mm, bv.drill_mm, bv.layers, bv.role)
                        all_vias[n_board_vias + svi] = new_v_obj
                        via_index.add_via(n_board_vias + svi, new_v_obj)
                        cm_v = _cand_margin(cand_segs_cv + via_stubs, set(aff_cv.keys()), clr_override=tight_clr_v, hole_override=tight_hole_v)
                        if cm_v >= 0.0:
                            vias[svi] = new_v_obj
                            for lyr_u in sig_layers:
                                same_net_anchors[(bv.net_id, lyr_u)].append(nv_pos)
                            for si_inc, new_sg in aff_cv.items():
                                segs[si_inc] = new_sg
                                seg_index.add_segment(si_inc, new_sg)
                            extra_tail.extend(extra_cv)
                            extra_tail.extend(via_stubs)
                            dirty_nets.add(cur_s.net_id)
                            dirty_nets.add(bv.net_id)
                            moved_any = True
                            applied = True
                            break
                        else:
                            all_vias[n_board_vias + svi] = old_v_obj
                    if applied:
                        break

            if applied:
                continue
            adx, ady = abs(sdx), abs(sdy)
            if adx > 0.018 and ady > 0.018 and abs(adx - ady) > 0.018:
                diag = min(adx, ady)
                sx_k = 1.0 if sdx >= 0 else -1.0
                sy_k = 1.0 if sdy >= 0 else -1.0
                k1 = Point2D(round(cur_s.start.x + sx_k * diag, 5), round(cur_s.start.y + sy_k * diag, 5))
                k2 = Point2D(round(cur_s.end.x - sx_k * diag, 5), round(cur_s.end.y - sy_k * diag, 5))
                for knee in (k1, k2):
                    k_segs = [
                        TraceSegment(cur_s.net_id, cur_s.layer, cur_s.start, knee, min_w, is_neckdown=True, is_meander=cur_s.is_meander),
                        TraceSegment(cur_s.net_id, cur_s.layer, knee, cur_s.end, min_w, is_neckdown=True, is_meander=cur_s.is_meander),
                    ]
                    if _cand_margin(k_segs, {idx}) >= 0.0:
                        segs[idx] = k_segs[0]
                        seg_index.add_segment(idx, k_segs[0])
                        extra_tail.extend(k_segs[1:])
                        dirty_nets.add(cur_s.net_id)
                        moved_any = True
                        applied = True
                        break

            # Fallback B: local 135-deg octilinear trapezoid bypass around hit_pad (leaves endpoints 100% pinned!)
            if not applied and slen >= 0.08:
                tx, ty = sdx / slen, sdy / slen
                s_p = (hit_pad.pos.x - cur_s.start.x) * tx + (hit_pad.pos.y - cur_s.start.y) * ty
                best_byp: Optional[List[TraceSegment]] = None
                best_byp_m = -1.0
                for half_flat in (0.12, 0.08, 0.05, 0.03, 0.16, 0.22):
                    for h in (
                        hit_deficit + 0.003,
                        hit_deficit + 0.007,
                        hit_deficit + 0.013,
                        hit_deficit + 0.021,
                        hit_deficit + 0.032,
                        hit_deficit + 0.045,
                    ):
                        h_eff = max(0.013, h)
                        s0 = max(0.0, s_p - half_flat - h_eff)
                        s3 = min(slen, s_p + half_flat + h_eff)
                        if s0 < 0.020:
                            s0 = 0.0
                        if slen - s3 < 0.020:
                            s3 = slen
                        q0_s = s0 + h_eff
                        q1_s = s3 - h_eff
                        if q1_s - q0_s < 0.020:
                            continue
                        p0 = Point2D(round(cur_s.start.x + tx * s0, 5), round(cur_s.start.y + ty * s0, 5))
                        q0 = Point2D(round(cur_s.start.x + tx * q0_s + nx * h_eff, 5), round(cur_s.start.y + ty * q0_s + ny * h_eff, 5))
                        q1 = Point2D(round(cur_s.start.x + tx * q1_s + nx * h_eff, 5), round(cur_s.start.y + ty * q1_s + ny * h_eff, 5))
                        p1 = Point2D(round(cur_s.start.x + tx * s3, 5), round(cur_s.start.y + ty * s3, 5))
                        byp_segs = []
                        if s0 > 1e-4:
                            byp_segs.append(TraceSegment(cur_s.net_id, cur_s.layer, cur_s.start, p0, min_w, is_neckdown=True, is_meander=cur_s.is_meander))
                        byp_segs.append(TraceSegment(cur_s.net_id, cur_s.layer, p0, q0, min_w, is_neckdown=True, is_meander=cur_s.is_meander))
                        byp_segs.append(TraceSegment(cur_s.net_id, cur_s.layer, q0, q1, min_w, is_neckdown=True, is_meander=cur_s.is_meander))
                        byp_segs.append(TraceSegment(cur_s.net_id, cur_s.layer, q1, p1, min_w, is_neckdown=True, is_meander=cur_s.is_meander))
                        if slen - s3 > 1e-4:
                            byp_segs.append(TraceSegment(cur_s.net_id, cur_s.layer, p1, cur_s.end, min_w, is_neckdown=True, is_meander=cur_s.is_meander))
                        cm = _cand_margin(byp_segs, {idx})
                        if cm >= 0.0 and cm > best_byp_m:
                            best_byp_m = cm
                            best_byp = byp_segs
                    if best_byp is not None:
                        break
                if best_byp is not None:
                    segs[idx] = best_byp[0]
                    seg_index.add_segment(idx, best_byp[0])
                    extra_tail.extend(best_byp[1:])
                    dirty_nets.add(cur_s.net_id)
                    moved_any = True
                    applied = True

            # Fallback C: gentle 2-segment bow at hit_pad projection (threads staggered via + pad squeezes!)
            if not applied and slen >= 0.12:
                tx, ty = sdx / slen, sdy / slen
                s_p = max(0.25 * slen, min(0.75 * slen, (hit_pad.pos.x - cur_s.start.x) * tx + (hit_pad.pos.y - cur_s.start.y) * ty))
                tight_c = xcfg.min_clearance_mm + 0.0005
                tight_h = xcfg.min_via_hole_clearance_mm + 0.0005
                best_bow: Optional[List[TraceSegment]] = None
                best_bow_m = -1.0
                for s_piv in (s_p, 0.35 * slen, 0.50 * slen, 0.65 * slen):
                    for h_b in (hit_deficit + 0.0015, hit_deficit + 0.004, hit_deficit + 0.008, hit_deficit + 0.015, hit_deficit + 0.025):
                        piv = Point2D(
                            round(cur_s.start.x + tx * s_piv + nx * h_b, 5),
                            round(cur_s.start.y + ty * s_piv + ny * h_b, 5),
                        )
                        bow_segs = [
                            TraceSegment(cur_s.net_id, cur_s.layer, cur_s.start, piv, min_w, is_neckdown=True, is_meander=cur_s.is_meander),
                            TraceSegment(cur_s.net_id, cur_s.layer, piv, cur_s.end, min_w, is_neckdown=True, is_meander=cur_s.is_meander),
                        ]
                        cm = _cand_margin(bow_segs, {idx}, clr_override=tight_c, hole_override=tight_h)
                        if cm >= 0.0 and cm > best_bow_m:
                            best_bow_m = cm
                            best_bow = bow_segs
                    if best_bow is not None:
                        break
                if best_bow is not None:
                    segs[idx] = best_bow[0]
                    seg_index.add_segment(idx, best_bow[0])
                    extra_tail.extend(best_bow[1:])
                    dirty_nets.add(cur_s.net_id)
                    moved_any = True
                    applied = True
        if extra_tail:
            segs.extend(extra_tail)
        if not moved_any:
            break
    return _deduplicate_segments(segs)


def _clamp_same_net_meander_widths(
    segments: Sequence[TraceSegment],
    *,
    min_e2e_mm: float = 0.155,
    min_width_mm: float = 0.090,
    locked_net_ids: Optional[Set[int]] = None,
) -> List[TraceSegment]:
    """Ensure non-adjacent same-net meander segments keep ``>= min_e2e_mm`` edge-to-edge clearance."""
    locked_set = locked_net_ids or set()
    segs = list(segments)
    by_nl: Dict[Tuple[int, str], List[int]] = defaultdict(list)
    for idx, s in enumerate(segs):
        if s.layer in _LAYER_IDX and s.net_id not in locked_set and s.length_mm >= 1e-4:
            by_nl[(s.net_id, s.layer)].append(idx)

    width_caps: Dict[int, float] = {}
    for (_nid, _lyr), idxs in by_nl.items():
        n = len(idxs)
        if n < 4:
            continue
        lsegs = [segs[i] for i in idxs]
        lines = [LineString([(s.start.x, s.start.y), (s.end.x, s.end.y)]) for s in lsegs]
        adj: List[List[int]] = [[] for _ in range(n)]
        for i in range(n):
            si = lsegs[i]
            for j in range(i + 1, n):
                sj = lsegs[j]
                if (
                    si.start.distance_to(sj.start) < 0.03
                    or si.start.distance_to(sj.end) < 0.03
                    or si.end.distance_to(sj.start) < 0.03
                    or si.end.distance_to(sj.end) < 0.03
                ):
                    adj[i].append(j)
                    adj[j].append(i)

        for i in range(n):
            hop_dist: Dict[int, int] = {i: 0}
            q: deque[int] = deque([i])
            while q:
                u = q.popleft()
                du = hop_dist[u]
                if du >= 5:
                    continue
                for nb in adj[u]:
                    if nb not in hop_dist:
                        hop_dist[nb] = du + 1
                        q.append(nb)

            si = lsegs[i]
            for j in range(i + 1, n):
                if j in hop_dist:
                    continue
                sj = lsegs[j]
                d_c = float(lines[i].distance(lines[j]))
                e2e = d_c - 0.5 * (si.width_mm + sj.width_mm)
                if e2e < min_e2e_mm - 1e-4:
                    max_each = max(min_width_mm, round(math.floor((d_c - min_e2e_mm) * 200.0) / 200.0, 4))
                    gi, gj = idxs[i], idxs[j]
                    width_caps[gi] = min(width_caps.get(gi, si.width_mm), max_each)
                    width_caps[gj] = min(width_caps.get(gj, sj.width_mm), max_each)

    if not width_caps:
        return segs
    out: List[TraceSegment] = []
    for idx, s in enumerate(segs):
        cap = width_caps.get(idx)
        if cap is not None and cap < s.width_mm - 1e-5:
            out.append(
                TraceSegment(
                    net_id=s.net_id,
                    layer=s.layer,
                    start=s.start,
                    end=s.end,
                    width_mm=cap,
                    is_neckdown=True,
                    is_meander=s.is_meander,
                )
            )
        else:
            out.append(s)
    return out


def _close_diff_pair_sk1_with_accordions(
    board: BoardModel,
    solution: RoutingSolution,
    cfg: RouterConfig,
    keepouts: Sequence[BaseGeometry],
    *,
    max_amplitude_mm: float = 5.0,
) -> RoutingSolution:
    """Equalize intra-pair SK-1 skew (<= 2.0 ps) on CK & DQS0..7 when coupled backbones are not used."""
    dm = DelayModel(cfg)
    sk1_lim = cfg.skew_budgets.intra_pair_diff_ps
    tpd_diff = cfg.delay_ps_per_mm("F.Cu", is_diff=True)
    dram_refs = resolve_dram_order(board, cfg)
    src_ref = resolve_source_ref(board, cfg)
    vtt_refs = [
        r
        for r, fp in board.footprints.items()
        if is_vtt_termination_passive(
            fp, board, cfg, src_ref=src_ref, dram_refs=set(dram_refs)
        )
    ]

    segs_by_net: Dict[int, List[TraceSegment]] = {}
    for s in solution.segments:
        segs_by_net.setdefault(s.net_id, []).append(s)

    sol_work = RoutingSolution(
        routed_net_ids=set(solution.routed_net_ids),
        segments=list(solution.segments),
        vias=list(solution.vias),
        pin_swaps=solution.pin_swaps,
        topologies=solution.topologies,
    )
    obs = ObstacleIndex(board, sol_work, cfg, keepouts=keepouts)

    def _apply_leg_accordion(nid: int, cand_indices: Sequence[int], extra_mm: float, scls: SignalClass) -> bool:
        if extra_mm < 0.08 or not cand_indices:
            return False
        cur_segs = segs_by_net.get(nid, [])
        if not cur_segs:
            return False
        new_segs, wave_res = synthesize_se_accordion(
            cur_segs,
            list(cand_indices),
            extra_mm,
            obs,
            cfg,
            signal_class=scls,
            max_amplitude_mm=max_amplitude_mm,
            tolerance_mm=0.025,
        )
        if wave_res.achieved_extra_mm > 0.05:
            segs_by_net[nid] = list(new_segs)
            obs.update_net_segments(nid, new_segs)
            return True
        return False

    for bl in board.ddr_groups.byte_lanes.values():
        pair = bl.dqs_pair
        if pair is None:
            continue
        pair_segs = segs_by_net.get(pair.pos_net_id, []) + segs_by_net.get(pair.neg_net_id, [])
        pair_vias = _expand_vias_for_delay_model(
            board,
            pair_segs,
            [v for v in solution.vias if v.net_id in (pair.pos_net_id, pair.neg_net_id)],
        )
        fts = dm.compute_solution_flight_times(
            board,
            RoutingSolution(
                routed_net_ids={pair.pos_net_id, pair.neg_net_id},
                segments=pair_segs,
                vias=pair_vias,
            ),
            net_ids=(pair.pos_net_id, pair.neg_net_id),
        )
        dp = fts[pair.pos_net_id].delay_to()
        dn = fts[pair.neg_net_id].delay_to()
        if dp is None or dn is None or abs(dp - dn) <= sk1_lim:
            continue
        short_nid = pair.pos_net_id if dp < dn else pair.neg_net_id
        extra_mm = abs(dp - dn) / tpd_diff
        cand_idx = list(range(len(segs_by_net.get(short_nid, []))))
        _apply_leg_accordion(short_nid, cand_idx, extra_mm, SignalClass.DDR_DQS)

    for pair in board.ddr_groups.clock_pairs:
        for dref in dram_refs:
            pair_segs = segs_by_net.get(pair.pos_net_id, []) + segs_by_net.get(pair.neg_net_id, [])
            pair_vias = _expand_vias_for_delay_model(
                board,
                pair_segs,
                [v for v in solution.vias if v.net_id in (pair.pos_net_id, pair.neg_net_id)],
            )
            fts = dm.compute_solution_flight_times(
                board,
                RoutingSolution(
                    routed_net_ids={pair.pos_net_id, pair.neg_net_id},
                    segments=pair_segs,
                    vias=pair_vias,
                ),
                net_ids=(pair.pos_net_id, pair.neg_net_id),
            )
            dp = fts[pair.pos_net_id].delay_to(dref)
            dn = fts[pair.neg_net_id].delay_to(dref)
            if dp is None or dn is None or abs(dp - dn) <= sk1_lim:
                continue
            short_nid = pair.pos_net_id if dp < dn else pair.neg_net_id
            hops = fts[short_nid].flyby_hop_segment_indices(dram_refs, vtt_refs)
            cand_idx = hops.get(dref, [])
            if not cand_idx:
                br = fts[short_nid].branches.get(dref)
                cand_idx = list(br.segment_indices) if br is not None else []
            extra_mm = abs(dp - dn) / tpd_diff
            _apply_leg_accordion(short_nid, cand_idx, extra_mm, SignalClass.DDR_CK)

    flat_segs: List[TraceSegment] = []
    for nid in sorted(segs_by_net):
        flat_segs.extend(segs_by_net[nid])
    return RoutingSolution(
        routed_net_ids=set(solution.routed_net_ids),
        segments=_deduplicate_segments(flat_segs),
        vias=list(solution.vias),
        pin_swaps=solution.pin_swaps,
        topologies=solution.topologies,
    )


def _find_gnd_net_id(board: BoardModel) -> Optional[int]:
    for cand in ("GND", "DGND", "AGND", "VSS"):
        if cand in board.net_name_to_id:
            return board.net_name_to_id[cand]
    for name, nid in board.net_name_to_id.items():
        if "GND" in name.upper():
            return nid
    return None


def _build_via_keepouts_for_accordions(
    board: BoardModel,
    signal_vias: Sequence[Via],
    xcfg: XPConfig,
) -> List[BaseGeometry]:
    """Conservative circular keepouts around every board/signal via so accordions never hit hole/pad clearance."""
    keepouts: List[BaseGeometry] = []
    for v in list(board.vias) + list(signal_vias):
        r_pad = 0.5 * v.pad_mm + xcfg.min_clearance_mm + 0.03
        r_hole = 0.5 * v.drill_mm + xcfg.min_via_hole_clearance_mm + 0.03
        keepouts.append(Point(v.pos.x, v.pos.y).buffer(max(r_pad, r_hole)))
    return keepouts


def _bevel_residual_right_angle_bends(
    segments: Sequence[TraceSegment],
    vias: Sequence[Via],
    board: BoardModel,
    xcfg: XPConfig,
    *,
    bevel_mm: float = 0.16,
    locked_net_ids: Optional[Set[int]] = None,
) -> List[TraceSegment]:
    """Safely bevel any isolated 90-deg degree-2 bends into two 135-deg bends if copper-clear."""
    locked_set = locked_net_ids or set()
    segs = list(segments)
    if len(segs) < 2:
        return segs

    sig_layers = _board_signal_layers(board)
    sig_set = set(sig_layers)
    fixed_pts: Set[Tuple[int, str, Tuple[int, int]]] = set()
    for pad in _iter_board_pads(board):
        pk = (int(round(pad.pos.x * 200)), int(round(pad.pos.y * 200)))
        for lyr in sig_layers:
            if lyr in pad.layers or "*.Cu" in pad.layers:
                fixed_pts.add((pad.net_id, lyr, pk))
    for v in vias:
        vk = (int(round(v.pos.x * 200)), int(round(v.pos.y * 200)))
        for lyr in sig_layers:
            fixed_pts.add((v.net_id, lyr, vk))

    def _vkey(pt: Point2D) -> Tuple[int, int]:
        return (int(round(pt.x * 200)), int(round(pt.y * 200)))

    adj: Dict[Tuple[int, str, Tuple[int, int]], List[Tuple[int, bool]]] = defaultdict(list)
    for idx, s in enumerate(segs):
        if s.layer not in sig_set or s.net_id in locked_set:
            continue
        adj[(s.net_id, s.layer, _vkey(s.start))].append((idx, True))
        adj[(s.net_id, s.layer, _vkey(s.end))].append((idx, False))

    all_vias = list(board.vias) + list(vias)
    pads_with_rot = _iter_board_pads_with_rot(board)
    pad_geoms = [_pad_exact_geometry(p, frot) for p, frot in pads_with_rot]
    min_clr = xcfg.min_clearance_mm + 0.005
    min_hole = xcfg.min_via_hole_clearance_mm + 0.005

    replaced: Dict[int, TraceSegment] = {}
    added: List[TraceSegment] = []

    for (nid, lyr, vk), inc in adj.items():
        if len(inc) != 2 or (nid, lyr, vk) in fixed_pts:
            continue
        (i1, s1_is_start), (i2, s2_is_start) = inc
        if i1 in replaced or i2 in replaced:
            continue
        s1, s2 = segs[i1], segs[i2]
        vpt = s1.start if s1_is_start else s1.end
        p1 = s1.end if s1_is_start else s1.start
        p2 = s2.end if s2_is_start else s2.start
        dx1, dy1 = p1.x - vpt.x, p1.y - vpt.y
        dx2, dy2 = p2.x - vpt.x, p2.y - vpt.y
        l1, l2 = math.hypot(dx1, dy1), math.hypot(dx2, dy2)
        if l1 < 0.055 or l2 < 0.055:
            continue
        cos_a = max(-1.0, min(1.0, (dx1 * dx2 + dy1 * dy2) / (l1 * l2)))
        ang = math.degrees(math.acos(cos_a))
        if ang >= 134.5:
            continue
        min_w_bevel = max(0.090, min(xcfg.dram_neck_width_mm, xcfg.u1_neck_width_mm))
        chosen_bevel: Optional[Tuple[Point2D, Point2D, float]] = None
        for bevel_try in (bevel_mm, 0.12, 0.085, 0.060):
            leg = min(bevel_try, 0.42 * l1, 0.42 * l2)
            if leg < 0.032:
                continue
            q1 = Point2D(round(vpt.x + (dx1 / l1) * leg, 5), round(vpt.y + (dy1 / l1) * leg, 5))
            q2 = Point2D(round(vpt.x + (dx2 / l2) * leg, 5), round(vpt.y + (dy2 / l2) * leg, 5))
            chord_ls = LineString([(q1.x, q1.y), (q2.x, q2.y)])
            for w_cand in (min(s1.width_mm, s2.width_mm), min_w_bevel):
                hw = 0.5 * w_cand
                clear = True
                for ov in all_vias:
                    if ov.net_id == nid:
                        continue
                    d = _point_seg_dist(ov.pos.x, ov.pos.y, q1.x, q1.y, q2.x, q2.y)
                    if d < max(hw + 0.5 * ov.pad_mm + min_clr, hw + 0.5 * ov.drill_mm + min_hole):
                        clear = False
                        break
                if not clear:
                    continue
                for (pad, _frot), pgeom in zip(pads_with_rot, pad_geoms):
                    if pad.net_id == nid or (lyr not in pad.layers and "*.Cu" not in pad.layers):
                        continue
                    if float(chord_ls.distance(pgeom)) < hw + min_clr:
                        clear = False
                        break
                if not clear:
                    continue
                for oseg in segs:
                    if oseg.layer != lyr:
                        continue
                    if oseg.net_id == nid:
                        if oseg is s1 or oseg is s2:
                            continue
                        if (
                            oseg.start.distance_to(vpt) < 0.03
                            or oseg.end.distance_to(vpt) < 0.03
                            or oseg.start.distance_to(p1) < 0.03
                            or oseg.end.distance_to(p1) < 0.03
                            or oseg.start.distance_to(p2) < 0.03
                            or oseg.end.distance_to(p2) < 0.03
                        ):
                            continue
                        if float(chord_ls.distance(LineString([(oseg.start.x, oseg.start.y), (oseg.end.x, oseg.end.y)]))) < hw + 0.5 * oseg.width_mm + 0.135:
                            clear = False
                            break
                        continue
                    if (
                        max(q1.x, q2.x) < min(oseg.start.x, oseg.end.x) - hw - oseg.width_mm - min_clr
                        or min(q1.x, q2.x) > max(oseg.start.x, oseg.end.x) + hw + oseg.width_mm + min_clr
                        or max(q1.y, q2.y) < min(oseg.start.y, oseg.end.y) - hw - oseg.width_mm - min_clr
                        or min(q1.y, q2.y) > max(oseg.start.y, oseg.end.y) + hw + oseg.width_mm + min_clr
                    ):
                        continue
                    if float(chord_ls.distance(LineString([(oseg.start.x, oseg.start.y), (oseg.end.x, oseg.end.y)]))) < hw + 0.5 * oseg.width_mm + min_clr:
                        clear = False
                        break
                if clear:
                    chosen_bevel = (q1, q2, w_cand)
                    break
            if chosen_bevel is not None:
                break
        if chosen_bevel is None:
            continue
        q1, q2, w = chosen_bevel

        replaced[i1] = TraceSegment(
            net_id=nid,
            layer=lyr,
            start=q1 if s1_is_start else s1.start,
            end=s1.end if s1_is_start else q1,
            width_mm=s1.width_mm,
            is_neckdown=s1.is_neckdown,
            is_meander=s1.is_meander,
        )
        replaced[i2] = TraceSegment(
            net_id=nid,
            layer=lyr,
            start=q2 if s2_is_start else s2.start,
            end=s2.end if s2_is_start else q2,
            width_mm=s2.width_mm,
            is_neckdown=s2.is_neckdown,
            is_meander=s2.is_meander,
        )
        added.append(TraceSegment(net_id=nid, layer=lyr, start=q1, end=q2, width_mm=w, is_meander=s1.is_meander or s2.is_meander))

    out = [replaced.get(i, s) for i, s in enumerate(segs)]
    out.extend(added)
    return _deduplicate_segments(out)


def _net_touches_all_pads_and_vias(
    nid: int,
    pre_segs: Sequence[TraceSegment],
    post_segs: Sequence[TraceSegment],
    pads_for_net: Sequence[Pad],
    vias_for_net: Sequence[Via],
    board: BoardModel,
) -> bool:
    """Return True iff every pad & signal via attached in ``pre_segs`` remains attached AND in ONE connected graph."""

    sig_layers = _board_signal_layers(board)
    sig_set = set(sig_layers)

    def _pad_matching_seg_indices(pad: Pad, segs: Sequence[TraceSegment], strict_post: bool) -> List[int]:
        fp_lyr = board.footprints[pad.footprint_ref].layer if pad.footprint_ref in board.footprints else "F.Cu"
        tol = (0.44 * min(pad.size_mm)) if strict_post else (0.50 * min(pad.size_mm) + 0.03)
        hits: List[int] = []
        for idx, s in enumerate(segs):
            if s.layer not in sig_set:
                continue
            if s.layer not in pad.layers and "*.Cu" not in pad.layers and s.layer != fp_lyr:
                continue
            if _point_seg_dist(pad.pos.x, pad.pos.y, s.start.x, s.start.y, s.end.x, s.end.y) <= tol:
                hits.append(idx)
        return hits

    active_pads: List[Pad] = []
    post_pad_hits: List[List[int]] = []
    for pad in pads_for_net:
        if _pad_matching_seg_indices(pad, pre_segs, False):
            ph = _pad_matching_seg_indices(pad, post_segs, True)
            if not ph:
                return False
            active_pads.append(pad)
            post_pad_hits.append(ph)

    for v in vias_for_net:
        for lyr in sig_layers:
            pre_has = any(
                s.layer == lyr and _point_seg_dist(v.pos.x, v.pos.y, s.start.x, s.start.y, s.end.x, s.end.y) <= 0.045
                for s in pre_segs
            )
            if not pre_has:
                continue
            post_has = any(
                s.layer == lyr and _point_seg_dist(v.pos.x, v.pos.y, s.start.x, s.start.y, s.end.x, s.end.y) <= 0.035
                for s in post_segs
            )
            if not post_has:
                return False

    # Full copper-graph BFS check: all active pads AND all signal-layer segments must form 1 connected component
    outer_post = [s for s in post_segs if s.layer in sig_set]
    n_out = len(outer_post)
    if n_out == 0:
        return len(active_pads) == 0

    lines = [LineString([(s.start.x, s.start.y), (s.end.x, s.end.y)]) for s in outer_post]
    adj: List[List[int]] = [[] for _ in range(n_out)]
    for i in range(n_out):
        si = outer_post[i]
        xi0, xi1 = min(si.start.x, si.end.x) - 0.035, max(si.start.x, si.end.x) + 0.035
        yi0, yi1 = min(si.start.y, si.end.y) - 0.035, max(si.start.y, si.end.y) + 0.035
        for j in range(i + 1, n_out):
            sj = outer_post[j]
            if si.layer != sj.layer:
                continue
            if (
                max(sj.start.x, sj.end.x) < xi0
                or min(sj.start.x, sj.end.x) > xi1
                or max(sj.start.y, sj.end.y) < yi0
                or min(sj.start.y, sj.end.y) > yi1
            ):
                continue
            if float(lines[i].distance(lines[j])) <= 0.028:
                adj[i].append(j)
                adj[j].append(i)

    # Bridge across vias and same-pad touches
    for v in vias_for_net:
        v_touch = [
            i
            for i, s in enumerate(outer_post)
            if _point_seg_dist(v.pos.x, v.pos.y, s.start.x, s.start.y, s.end.x, s.end.y) <= 0.038
        ]
        for a_idx in range(len(v_touch)):
            for b_idx in range(a_idx + 1, len(v_touch)):
                u, w = v_touch[a_idx], v_touch[b_idx]
                adj[u].append(w)
                adj[w].append(u)

    outer_idx_map = {orig_i: new_i for new_i, (orig_i, s) in enumerate((k, s) for k, s in enumerate(post_segs) if s.layer in sig_set)}
    for ph in post_pad_hits:
        mapped = [outer_idx_map[k] for k in ph if k in outer_idx_map]
        for a_idx in range(len(mapped)):
            for b_idx in range(a_idx + 1, len(mapped)):
                u, w = mapped[a_idx], mapped[b_idx]
                adj[u].append(w)
                adj[w].append(u)

    seed_idx = outer_idx_map[post_pad_hits[0][0]] if (post_pad_hits and post_pad_hits[0][0] in outer_idx_map) else 0
    seen: Set[int] = {seed_idx}
    q: deque[int] = deque([seed_idx])
    while q:
        u = q.popleft()
        for nb in adj[u]:
            if nb not in seen:
                seen.add(nb)
                q.append(nb)

    # Every segment and every pad must belong to the single connected component (0 broken chains / islands!)
    if len(seen) != n_out:
        return False
    for ph in post_pad_hits:
        if not any((k in outer_idx_map and outer_idx_map[k] in seen) for k in ph):
            return False
    return True


def _diff_partner_map(board: BoardModel) -> Dict[int, int]:
    """Return bidirectional ``{pos_net_id: neg_net_id, neg_net_id: pos_net_id}`` map for CK & DQS."""
    partners: Dict[int, int] = {}
    for ck in board.ddr_groups.clock_pairs:
        partners[ck.pos_net_id] = ck.neg_net_id
        partners[ck.neg_net_id] = ck.pos_net_id
    for bl in board.ddr_groups.byte_lanes.values():
        if bl.dqs_pair is not None:
            partners[bl.dqs_pair.pos_net_id] = bl.dqs_pair.neg_net_id
            partners[bl.dqs_pair.neg_net_id] = bl.dqs_pair.pos_net_id
    return partners


def _guard_lp_spread_connectivity(
    pre_segs: Sequence[TraceSegment],
    post_segs: Sequence[TraceSegment],
    board: BoardModel,
    min_clr_mm: float = 0.092,
    vias: Sequence[Via] = (),
) -> Tuple[List[TraceSegment], int]:
    """Revert any net whose LP spread pulled a segment off a pad or via, plus any LP-moved neighbor colliding with it."""
    pre_by_net: Dict[int, List[TraceSegment]] = {}
    for s in pre_segs:
        pre_by_net.setdefault(s.net_id, []).append(s)
    post_by_net: Dict[int, List[TraceSegment]] = {}
    for s in post_segs:
        post_by_net.setdefault(s.net_id, []).append(s)

    pads_by_net: Dict[int, List[Pad]] = {}
    for pad in _iter_board_pads(board):
        if pad.net_id > 0:
            pads_by_net.setdefault(pad.net_id, []).append(pad)
    vias_by_net: Dict[int, List[Via]] = {}
    for v in vias:
        vias_by_net.setdefault(v.net_id, []).append(v)
    partners = _diff_partner_map(board)

    reverted_nets: Set[int] = set()
    for nid, post in post_by_net.items():
        pre = pre_by_net.get(nid, [])
        if not pre:
            continue
        if not _net_touches_all_pads_and_vias(
            nid, pre, post, pads_by_net.get(nid, ()), vias_by_net.get(nid, ()), board
        ):
            reverted_nets.add(nid)
            if nid in partners and partners[nid] in pre_by_net:
                reverted_nets.add(partners[nid])

    if reverted_nets:
        sig_set = set(_board_signal_layers(board))
        frontier: Set[int] = set(reverted_nets)
        while frontier:
            check_segs = [
                (nid, s, LineString([(s.start.x, s.start.y), (s.end.x, s.end.y)]))
                for nid in frontier
                for s in pre_by_net.get(nid, ())
                if s.layer in sig_set
            ]
            check_vias = [v for nid in frontier for v in vias_by_net.get(nid, ())]
            next_frontier: Set[int] = set()
            for onid, osegs in post_by_net.items():
                if onid in reverted_nets or onid not in pre_by_net:
                    continue
                hit = False
                for osg in osegs:
                    if osg.layer not in sig_set:
                        continue
                    ohw = 0.5 * osg.width_mm
                    ox0, ox1 = min(osg.start.x, osg.end.x), max(osg.start.x, osg.end.x)
                    oy0, oy1 = min(osg.start.y, osg.end.y), max(osg.start.y, osg.end.y)
                    for rv in check_vias:
                        req_v = ohw + max(0.5 * rv.pad_mm + min_clr_mm, 0.5 * rv.drill_mm + 0.203)
                        if rv.pos.x < ox0 - req_v or rv.pos.x > ox1 + req_v or rv.pos.y < oy0 - req_v or rv.pos.y > oy1 + req_v:
                            continue
                        if _point_seg_dist(rv.pos.x, rv.pos.y, osg.start.x, osg.start.y, osg.end.x, osg.end.y) < req_v - 1e-4:
                            hit = True
                            break
                    if hit:
                        break
                    ols: Optional[LineString] = None
                    for _rnid, rsg, rls in check_segs:
                        if rsg.layer != osg.layer:
                            continue
                        req = ohw + 0.5 * rsg.width_mm + min_clr_mm
                        if (
                            ox1 < min(rsg.start.x, rsg.end.x) - req
                            or ox0 > max(rsg.start.x, rsg.end.x) + req
                            or oy1 < min(rsg.start.y, rsg.end.y) - req
                            or oy0 > max(rsg.start.y, rsg.end.y) + req
                        ):
                            continue
                        if ols is None:
                            ols = LineString([(osg.start.x, osg.start.y), (osg.end.x, osg.end.y)])
                        if float(ols.distance(rls)) < req - 1e-4:
                            hit = True
                            break
                    if hit:
                        break
                if hit:
                    reverted_nets.add(onid)
                    next_frontier.add(onid)
                    pnid = partners.get(onid)
                    if pnid is not None and pnid not in reverted_nets and pnid in pre_by_net:
                        reverted_nets.add(pnid)
                        next_frontier.add(pnid)
            frontier = next_frontier

    out: List[TraceSegment] = []
    for nid in sorted(post_by_net):
        if nid in reverted_nets and nid in pre_by_net:
            out.extend(pre_by_net[nid])
        else:
            out.extend(post_by_net[nid])
    return _deduplicate_segments(out), len(reverted_nets)


def _seg_geom_key(s: TraceSegment) -> Tuple[str, Tuple[int, int], Tuple[int, int]]:
    p0 = (int(round(s.start.x * 10000.0)), int(round(s.start.y * 10000.0)))
    p1 = (int(round(s.end.x * 10000.0)), int(round(s.end.y * 10000.0)))
    return (s.layer, min(p0, p1), max(p0, p1))


def _guard_accordions_against_drc(
    pre_segs: Sequence[TraceSegment],
    post_segs: Sequence[TraceSegment],
    vias: Sequence[Via],
    board: BoardModel,
    xcfg: XPConfig,
    *,
    locked_net_ids: Optional[Set[int]] = None,
) -> Tuple[List[TraceSegment], int]:
    """Neck down or revert ONLY nets whose newly added/modified accordion segments violate DRC or self-short.

    Tries local neckdown (down to ``xcfg.dram_neck_width_mm = 0.090 mm``) on slightly tight
    new accordion segments BEFORE reverting a net, preserving 100% of tuned length wherever
    centerline clearance is legal at neckdown width.
    """
    locked_set = locked_net_ids or set()
    pre_by_net: Dict[int, List[TraceSegment]] = {}
    for s in pre_segs:
        pre_by_net.setdefault(s.net_id, []).append(s)
    post_by_net: Dict[int, List[TraceSegment]] = {}
    for s in post_segs:
        post_by_net.setdefault(s.net_id, []).append(s)

    all_vias = list(board.vias) + list(vias)
    pads_with_rot = _iter_board_pads_with_rot(board)
    all_pads = [p for p, _ in pads_with_rot]
    pad_geoms = [_pad_exact_geometry(p, frot) for p, frot in pads_with_rot]
    pad_bounds = [g.bounds for g in pad_geoms]
    sig_set = set(_board_signal_layers(board))
    support_segs = [s for s in board.segments if s.layer in sig_set]

    min_clr = xcfg.min_clearance_mm + 0.001
    min_hole = xcfg.min_via_hole_clearance_mm + 0.001
    min_w = max(0.090, xcfg.dram_neck_width_mm)
    pads_by_net: Dict[int, List[Pad]] = {}
    for p in all_pads:
        if p.net_id > 0:
            pads_by_net.setdefault(p.net_id, []).append(p)
    vias_by_net: Dict[int, List[Via]] = {}
    for v in vias:
        vias_by_net.setdefault(v.net_id, []).append(v)

    via_index, pad_index, trace_index = BoundsIndex(), BoundsIndex(), BoundsIndex()
    for idx, via in enumerate(all_vias):
        via_index.add_via(idx, via)
    for idx, bounds in enumerate(pad_bounds):
        pad_index.add(idx, *bounds)
    # A restored or necked net supersedes its old entries. The index stores
    # references to the live set so a stale bin never blocks a later edit.
    indexed: List[Optional[TraceSegment]] = []
    live: Dict[int, List[int]] = {}

    def _index_net(nid: int, edges: Sequence[TraceSegment]) -> None:
        for index in live.get(nid, ()):
            indexed[index] = None
        keys = live[nid] = []
        for edge in edges:
            keys.append(len(indexed))
            trace_index.add_segment(len(indexed), edge)
            indexed.append(edge)

    for edge in support_segs:
        trace_index.add_segment(len(indexed), edge)
        indexed.append(edge)
    for nid, edges in post_by_net.items():
        _index_net(nid, edges)

    def _net_new_segs_clean_or_necked(
        nid: int,
        nsegs: List[TraceSegment],
        pre_keys: Set[Tuple[str, Tuple[int, int], Tuple[int, int]]],
    ) -> Tuple[bool, List[TraceSegment]]:
        new_indices: Set[int] = set()
        for idx, s in enumerate(nsegs):
            if s.layer in sig_set and _seg_geom_key(s) not in pre_keys:
                new_indices.add(idx)
        if not new_indices:
            return True, nsegs

        adjusted = list(nsegs)
        for idx in new_indices:
            s = adjusted[idx]
            hw = 0.5 * s.width_mm
            max_hw = hw
            s_xmin, s_xmax = min(s.start.x, s.end.x), max(s.start.x, s.end.x)
            s_ymin, s_ymax = min(s.start.y, s.end.y), max(s.start.y, s.end.y)
            ls_s = LineString([(s.start.x, s.start.y), (s.end.x, s.end.y)])

            for vi in via_index.near_segment(s, max(min_clr, min_hole)):
                v = all_vias[vi]
                if v.net_id == nid:
                    continue
                req_base = max(0.5 * v.pad_mm + min_clr, 0.5 * v.drill_mm + min_hole)
                req = hw + req_base
                if v.pos.x < s_xmin - req or v.pos.x > s_xmax + req or v.pos.y < s_ymin - req or v.pos.y > s_ymax + req:
                    continue
                d = _point_seg_dist(v.pos.x, v.pos.y, s.start.x, s.start.y, s.end.x, s.end.y)
                if d < req - 1e-4:
                    avail_hw = d - req_base
                    if avail_hw < 0.5 * min_w - 1e-4:
                        return False, nsegs
                    max_hw = min(max_hw, avail_hw)

            for pi in pad_index.near_segment(s, min_clr):
                pad, pgeom = all_pads[pi], pad_geoms[pi]
                px0, py0, px1, py1 = pad_bounds[pi]
                if pad.net_id == nid or (s.layer not in pad.layers and "*.Cu" not in pad.layers):
                    continue
                req = hw + min_clr
                if px1 < s_xmin - req or px0 > s_xmax + req or py1 < s_ymin - req or py0 > s_ymax + req:
                    continue
                d = float(ls_s.distance(pgeom))
                if d < req - 1e-4:
                    avail_hw = d - min_clr
                    if avail_hw < 0.5 * min_w - 1e-4:
                        return False, nsegs
                    max_hw = min(max_hw, avail_hw)

            for oi in trace_index.near_segment(s, min_clr):
                osg = indexed[oi]
                if osg is None or osg.layer != s.layer or osg.net_id == nid:
                    continue
                req_base = 0.5 * osg.width_mm + min_clr
                req = hw + req_base
                if (
                    s_xmax < min(osg.start.x, osg.end.x) - req
                    or s_xmin > max(osg.start.x, osg.end.x) + req
                    or s_ymax < min(osg.start.y, osg.end.y) - req
                    or s_ymin > max(osg.start.y, osg.end.y) + req
                ):
                    continue
                d = float(ls_s.distance(LineString([(osg.start.x, osg.start.y), (osg.end.x, osg.end.y)])))
                if d < req - 1e-4:
                    avail_hw = d - req_base
                    if avail_hw < 0.5 * min_w - 1e-4:
                        return False, nsegs
                    max_hw = min(max_hw, avail_hw)

            if max_hw < hw - 1e-5:
                new_w = max(min_w, round(math.floor(2.0 * max_hw * 200.0) / 200.0, 4))
                adjusted[idx] = TraceSegment(
                    net_id=s.net_id,
                    layer=s.layer,
                    start=s.start,
                    end=s.end,
                    width_mm=new_w,
                    is_neckdown=True,
                    is_meander=s.is_meander,
                )

        # Same-net clearance involving newly added segments; skip <= 5 graph hops unless crossing/overlapping
        by_lyr: Dict[str, List[Tuple[int, TraceSegment]]] = {}
        for idx, s in enumerate(adjusted):
            if s.layer in sig_set:
                by_lyr.setdefault(s.layer, []).append((idx, s))

        for litems in by_lyr.values():
            n = len(litems)
            if n < 2:
                continue
            lsegs = [s for _, s in litems]
            is_new = [orig_i in new_indices for orig_i, _ in litems]
            if not any(is_new):
                continue
            lines = [LineString([(s.start.x, s.start.y), (s.end.x, s.end.y)]) for s in lsegs]
            adj_idx: List[List[int]] = [[] for _ in range(n)]
            for i in range(n):
                si = lsegs[i]
                for j in range(i + 1, n):
                    sj = lsegs[j]
                    if (
                        si.start.distance_to(sj.start) < 0.03
                        or si.start.distance_to(sj.end) < 0.03
                        or si.end.distance_to(sj.start) < 0.03
                        or si.end.distance_to(sj.end) < 0.03
                    ):
                        adj_idx[i].append(j)
                        adj_idx[j].append(i)

            for i in range(n):
                if not is_new[i]:
                    continue
                hop_dist: Dict[int, int] = {i: 0}
                q: deque[int] = deque([i])
                while q:
                    u = q.popleft()
                    du = hop_dist[u]
                    if du >= 5:
                        continue
                    for nb in adj_idx[u]:
                        if nb not in hop_dist:
                            hop_dist[nb] = du + 1
                            q.append(nb)

                si = lsegs[i]
                for j in range(n):
                    if j == i or (is_new[j] and j < i):
                        continue
                    sj = lsegs[j]
                    d_center = float(lines[i].distance(lines[j]))
                    if j in hop_dist:
                        if hop_dist[j] >= 2 and d_center < 0.005:
                            return False, nsegs
                        continue
                    e2e = d_center - 0.5 * (si.width_mm + sj.width_mm)
                    if e2e < xcfg.min_clearance_mm + 0.008:
                        return False, nsegs
        return True, adjusted

    reverted_nets: Set[int] = set()
    current: Dict[int, List[TraceSegment]] = {nid: list(segs) for nid, segs in post_by_net.items()}
    for nid, segs in list(current.items()):
        if nid in locked_set:
            continue
        pre = pre_by_net.get(nid)
        if pre is None:
            continue
        if not _net_touches_all_pads_and_vias(
            nid, pre, segs, pads_by_net.get(nid, ()), vias_by_net.get(nid, ()), board
        ):
            current[nid] = list(pre)
            reverted_nets.add(nid)
            _index_net(nid, current[nid])
            continue
        pre_keys = {_seg_geom_key(s) for s in pre}
        if all(_seg_geom_key(s) in pre_keys for s in segs):
            continue
        ok, fixed_segs = _net_new_segs_clean_or_necked(nid, segs, pre_keys)
        if ok:
            current[nid] = fixed_segs
        else:
            current[nid] = list(pre)
            reverted_nets.add(nid)
        _index_net(nid, current[nid])

    # Fixed-point neighbor cascade: if Net B reverted to pre[B] after Net A plowed into B's old lane,
    # revert any modified Net A whose current[A] collides with pre[B] (and couple P/N diff partners!)
    partners = _diff_partner_map(board)
    for rnid in list(reverted_nets):
        pnid = partners.get(rnid)
        if pnid is not None and pnid not in reverted_nets and pnid in pre_by_net:
            current[pnid] = list(pre_by_net[pnid])
            reverted_nets.add(pnid)
    if reverted_nets:
        frontier: Set[int] = set(reverted_nets)
        cascade_clr = xcfg.min_clearance_mm + 0.002
        while frontier:
            check_segs = [
                (rnid, rsg, LineString([(rsg.start.x, rsg.start.y), (rsg.end.x, rsg.end.y)]))
                for rnid in frontier
                for rsg in current.get(rnid, ())
                if rsg.layer in sig_set
            ]
            next_frontier: Set[int] = set()
            for onid, osegs in list(current.items()):
                if onid in reverted_nets or onid in locked_set or onid not in pre_by_net:
                    continue
                pre_keys = {_seg_geom_key(s) for s in pre_by_net[onid]}
                if all(_seg_geom_key(s) in pre_keys for s in osegs):
                    continue
                hit = False
                for osg in osegs:
                    if osg.layer not in sig_set:
                        continue
                    ohw = 0.5 * osg.width_mm
                    ox0, ox1 = min(osg.start.x, osg.end.x), max(osg.start.x, osg.end.x)
                    oy0, oy1 = min(osg.start.y, osg.end.y), max(osg.start.y, osg.end.y)
                    ols: Optional[LineString] = None
                    for _rnid, rsg, rls in check_segs:
                        if rsg.layer != osg.layer:
                            continue
                        req = ohw + 0.5 * rsg.width_mm + cascade_clr
                        if (
                            ox1 < min(rsg.start.x, rsg.end.x) - req
                            or ox0 > max(rsg.start.x, rsg.end.x) + req
                            or oy1 < min(rsg.start.y, rsg.end.y) - req
                            or oy0 > max(rsg.start.y, rsg.end.y) + req
                        ):
                            continue
                        if ols is None:
                            ols = LineString([(osg.start.x, osg.start.y), (osg.end.x, osg.end.y)])
                        if float(ols.distance(rls)) < req - 1e-4:
                            hit = True
                            break
                    if hit:
                        break
                if hit:
                    current[onid] = list(pre_by_net[onid])
                    reverted_nets.add(onid)
                    next_frontier.add(onid)
            frontier = next_frontier

    out: List[TraceSegment] = []
    for nid in sorted(current):
        out.extend(current[nid])
    return _deduplicate_segments(out), len(reverted_nets)


def _preserve_exact_data_via_nets_on_prune(
    board: BoardModel,
    raw_segs: Sequence[TraceSegment],
    raw_vias: Sequence[Via],
    pruned_segs: Sequence[TraceSegment],
    pruned_vias: Sequence[Via],
    *,
    exact_data_vias: int,
    locked_net_ids: Set[int],
) -> Tuple[List[TraceSegment], List[Via]]:
    """Keep pre-prune 2-via native geometry for any unlocked data net whose via count changed."""
    if exact_data_vias <= 0:
        return list(pruned_segs), list(pruned_vias)

    data_nids: Set[int] = set()
    for bl in board.ddr_groups.byte_lanes.values():
        for nid in bl.dq_net_ids:
            if nid not in locked_net_ids:
                data_nids.add(nid)
        if bl.dm_net_id is not None and bl.dm_net_id not in locked_net_ids:
            data_nids.add(bl.dm_net_id)

    raw_v_cnt: Dict[int, int] = defaultdict(int)
    for v in raw_vias:
        if v.net_id in data_nids:
            raw_v_cnt[v.net_id] += 1
    prn_v_cnt: Dict[int, int] = defaultdict(int)
    for v in pruned_vias:
        if v.net_id in data_nids:
            prn_v_cnt[v.net_id] += 1

    restore_nids = {
        nid
        for nid in data_nids
        if raw_v_cnt.get(nid, 0) == exact_data_vias and prn_v_cnt.get(nid, 0) != exact_data_vias
    }
    if not restore_nids:
        return list(pruned_segs), list(pruned_vias)

    out_segs = [s for s in pruned_segs if s.net_id not in restore_nids] + [
        s for s in raw_segs if s.net_id in restore_nids
    ]
    out_vias = [v for v in pruned_vias if v.net_id not in restore_nids] + [
        v for v in raw_vias if v.net_id in restore_nids
    ]
    return out_segs, out_vias


def add_ground_stitches(
    board: BoardModel, solution: RoutingSolution, xcfg: XPConfig, locked_net_ids: Set[int],
) -> int:
    """Add nearby return vias, preserving the clearances of locked traces."""
    gnd_stitch_added = 0
    if solution.vias:
        gnd_nid = _find_gnd_net_id(board)
        if gnd_nid is not None:
            bounds_hint = board.outline.bounds if board.outline is not None else None
            plane_lyrs = _board_plane_layers(board)
            inner_segs = [s for s in board.segments if s.layer in plane_lyrs]
            cand_stitch = place_gnd_stitching_vias(
                solution.vias,
                list(board.segments) + list(solution.segments),
                xcfg,
                gnd_net_id=gnd_nid,
                max_dist_mm=min(1.48, xcfg.stitching_max_dist_mm),
                bounds_hint=bounds_hint,
                board=board,
                existing_vias=list(board.vias) + list(solution.vias),
                inner_segments=inner_segs,
                lattice_step_mm=0.15,
            )
            clean_stitch = _filter_clean_stitching_vias(
                cand_stitch, board, solution.segments, solution.vias, xcfg
            )
            clean_stitch = _rescue_uncovered_signal_vias_gnd_stitch(
                board,
                solution.segments,
                solution.vias,
                clean_stitch,
                xcfg,
                gnd_net_id=gnd_nid,
                max_dist_mm=min(1.495, xcfg.stitching_max_dist_mm),
                locked_net_ids=locked_net_ids,
            )
            gnd_stitch_added = len(clean_stitch)
            if clean_stitch:
                solution.vias = list(solution.vias) + clean_stitch
                # Neck any unlocked outer trace adjacent to a Pass-2 rescue GND via to >= 0.095 mm clearance
                solution.segments = _deduplicate_segments(
                    _enforce_pairwise_clearance_widths(
                        solution.segments,
                        solution.vias,
                        board,
                        xcfg,
                        locked_net_ids=locked_net_ids,
                        width_step_mm=0.005,
                    )
                )
    return gnd_stitch_added


def _compute_backbone_dq_pin_swaps(
    board: BoardModel, cfg: RouterConfig,
) -> Dict[Tuple[str, str], Tuple[str, str]]:
    """Assign interchangeable DQ pins within each lane on the memory side."""
    from scipy.optimize import linear_sum_assignment

    src = resolve_source_ref(board, cfg)
    swaps = {}
    for lane in board.ddr_groups.byte_lanes.values():
        if lane.dqs_pair is None or len(lane.dq_net_ids) < 2:
            continue

        def pad(nid, ref):
            return next(p for p in board.get_pads_by_net(nid) if p.footprint_ref == ref)

        def octile(a, b):
            dx, dy = abs(a.pos.x - b.pos.x), abs(a.pos.y - b.pos.y)
            return max(dx, dy) + (math.sqrt(2.0) - 1.0) * min(dx, dy)

        def flight(a, b):
            offsets = cfg.flight_time.pads_ps
            extra = sum(offsets.get(p.footprint_ref, {}).get(p.number, 0.0) for p in (a, b))
            return octile(a, b) + extra / cfg.delay_ps_per_mm("F.Cu")

        source = [pad(nid, src) for nid in lane.dq_net_ids]
        memory = [pad(nid, lane.dram_ref) for nid in lane.dq_net_ids]
        cp = pad(lane.dqs_pair.pos_net_id, src)
        dp = pad(lane.dqs_pair.pos_net_id, lane.dram_ref)
        dx, dy = dp.pos.x - cp.pos.x, dp.pos.y - cp.pos.y
        span = max(1e-6, math.hypot(dx, dy))

        def across(p, origin):
            return (dx * (p.pos.y - origin.pos.y) - dy * (p.pos.x - origin.pos.x)) / span

        a = np.array([across(p, cp) for p in source])
        b = np.array([across(p, dp) for p in memory])
        ranks = np.abs(a.argsort().argsort()[:, None] - b.argsort().argsort())
        crossing = a[:, None] * b < -0.04
        lengths = np.array([[flight(p, q) for q in memory] for p in source])
        # The shortest path of the most constrained pin is a lower bound
        # on the attainable common flight time for this lane.
        target = max(flight(cp, dp), lengths.min(axis=1).max(), lengths.min(axis=0).max())
        error = lengths - target
        cost = 1.35 * crossing + 0.42 * ranks + 0.3 * lengths
        cost += np.where(error > 0, 1.20, 0.35) * error**2
        cost -= 0.1 * np.eye(len(memory))
        for i, j in zip(*linear_sum_assignment(cost)):
            p, q = source[i], memory[j]
            if p.net_id != q.net_id:
                swaps[(lane.dram_ref, q.number)] = (q.net_name, p.net_name)
    return swaps


def _build_active_ddr_perimeter_penalties(
    board: BoardModel,
    locked_segments: Optional[Sequence[TraceSegment]] = None,
) -> List[Tuple[int, float, float, float, float, int]]:
    """Build strong outer-perimeter walls preventing board-wide ACC wraparounds outside active DDR copper."""
    if board.outline is None:
        return []
    bx0, by0, bx1, by1 = board.outline.bounds
    ddr_ids = set(board.ddr_groups.all_ddr_net_ids)
    ddr_pads = [p for nid in ddr_ids for p in board.get_pads_by_net(nid)]
    if not ddr_pads:
        return []

    xs = [p.pos.x for p in ddr_pads] + [s.start.x for s in (locked_segments or ())] + [s.end.x for s in (locked_segments or ())]
    ys = [p.pos.y for p in ddr_pads] + [s.start.y for s in (locked_segments or ())] + [s.end.y for s in (locked_segments or ())]
    px0, px1 = min(xs), max(xs)
    py0, py1 = min(ys), max(ys)

    rects: List[Tuple[int, float, float, float, float, int]] = []
    w_lim = px0 - 2.6
    e_lim = px1 + 2.4
    n_lim = py0 - 2.4
    s_lim = py1 + 2.6

    for li in (0, 1):
        if w_lim > bx0 + 0.8:
            rects.append((li, bx0, by0, w_lim, by1, 55))
        if e_lim < bx1 - 0.8:
            rects.append((li, e_lim, by0, bx1, by1, 55))
        if n_lim > by0 + 0.8:
            rects.append((li, bx0, by0, bx1, n_lim, 55))
        if s_lim < by1 - 0.8:
            rects.append((li, bx0, s_lim, bx1, by1, 75))
    return rects


def _build_pad_bbox_corridor_sketch(
    board: BoardModel,
    locked_net_ids: Set[int],
    *,
    locked_segments: Optional[Sequence[TraceSegment]] = None,
    topology_mode: str = "fly_by",
    stackup_preset: str = "JLC04161H-3313",
) -> SketchPlan:
    """Build conflict-free, layer-neutral (``lpref=-1``) pad-bbox corridors per BYTE lane and ACC group."""
    corridors: List[SketchCorridor] = []
    locked_by_net: Dict[int, List[TraceSegment]] = defaultdict(list)
    for s in locked_segments or ():
        locked_by_net[s.net_id].append(s)

    # 1. Per-byte-lane pad+DQS bounding box (+2.5 mm margin, layer="" -> lpref=-1)
    bl_net_union: Set[int] = set()
    for lid, bl in sorted(board.ddr_groups.byte_lanes.items()):
        se_nids = [
            nid
            for nid in (list(bl.dq_net_ids) + ([bl.dm_net_id] if bl.dm_net_id is not None else []))
            if nid not in locked_net_ids and nid in board.nets
        ]
        bl_net_union.update(bl.all_net_ids)
        if not se_nids:
            continue
        pts_x: List[float] = []
        pts_y: List[float] = []
        for nid in bl.all_net_ids:
            for p in board.get_pads_by_net(nid):
                pts_x.append(p.pos.x)
                pts_y.append(p.pos.y)
            for s in locked_by_net.get(nid, ()):
                pts_x.extend((s.start.x, s.end.x))
                pts_y.extend((s.start.y, s.end.y))
        if not pts_x:
            continue
        # _extract_sketch_guidance adds pad = max(1.8, 0.5*req_w + 1.0); with req_w=1.0, pad=1.8 mm.
        # Expand centerline endpoints by +0.7 mm so total box margin is 1.8 + 0.7 = 2.5 mm!
        extra = 0.70
        c0 = Point2D(min(pts_x) - extra, min(pts_y) - extra)
        c1 = Point2D(max(pts_x) + extra, max(pts_y) + extra)
        bkind = f"BYTE{min(7, max(0, lid))}"
        members = tuple(
            BundleMember(
                member_id=board.nets[nid].name,
                is_diff=False,
                net_ids=(nid,),
                net_names=(board.nets[nid].name,),
                width_mm=0.140,
                group_kind=bkind,  # type: ignore[arg-type]
            )
            for nid in se_nids
        )
        corridors.append(
            SketchCorridor(
                corridor_id=f"PADBOX_BYTE{lid}",
                group_kind=bkind,  # type: ignore[arg-type]
                topology_mode=topology_mode,
                layer="",
                centerline=(c0, c1),
                members=members,
                required_width_mm=1.0,
                available_width_mm=10.0,
                slack_mm=9.0,
                oversubscribed=False,
            )
        )

    # 2. ACC + RST pad bounding box (+1.3 mm margin -> shrink by -0.5 mm relative to 1.8 mm pad!)
    acc_nids = [
        nid
        for nid in sorted(board.ddr_groups.all_ddr_net_ids)
        if nid not in bl_net_union and nid not in locked_net_ids and nid in board.nets
    ]
    if acc_nids:
        ax: List[float] = []
        ay: List[float] = []
        for nid in acc_nids:
            for p in board.get_pads_by_net(nid):
                ax.append(p.pos.x)
                ay.append(p.pos.y)
        if ax:
            c0 = Point2D(min(ax) + 0.45, min(ay) + 0.55)
            c1 = Point2D(max(ax) - 0.55, max(ay) - 0.35)
            if c0.x >= c1.x:
                c0, c1 = Point2D(min(ax), c0.y), Point2D(max(ax), c1.y)
            if c0.y >= c1.y:
                c0, c1 = Point2D(c0.x, min(ay)), Point2D(c1.x, max(ay))
            acc_members = tuple(
                BundleMember(
                    member_id=board.nets[nid].name,
                    is_diff=False,
                    net_ids=(nid,),
                    net_names=(board.nets[nid].name,),
                    width_mm=0.140,
                    group_kind="ACC",
                )
                for nid in acc_nids
            )
            corridors.append(
                SketchCorridor(
                    corridor_id="PADBOX_ACC",
                    group_kind="ACC",
                    topology_mode=topology_mode,
                    layer="",
                    centerline=(c0, c1),
                    members=acc_members,
                    required_width_mm=1.0,
                    available_width_mm=20.0,
                    slack_mm=19.0,
                    oversubscribed=False,
                )
            )

    return SketchPlan(
        topology_mode=topology_mode,
        stackup_preset=stackup_preset,
        corridors=corridors,
    )


def _filter_sketch_for_coupled_backbones(
    sketch: Optional[SketchPlan],
    board: BoardModel,
    locked_net_ids: Set[int],
) -> Optional[SketchPlan]:
    """Keep layer-neutral ACC/RST corridors (and Steiner hubs) while freeing BYTE0..3 F.Cu/B.Cu lanes."""
    if sketch is None:
        return None
    bl_net_ids = {
        nid
        for bl in board.ddr_groups.byte_lanes.values()
        for nid in bl.all_net_ids
    }
    exclude = bl_net_ids | locked_net_ids
    acc_corridors = []
    for corr in sketch.corridors:
        kind = str(getattr(corr, "bundle_kind", "")).upper()
        if kind.startswith("BYTE") or kind == "CK":
            continue
        c_nids: Set[int] = set()
        for m in getattr(corr, "members", ()) or ():
            c_nids.update(getattr(m, "net_ids", ()) or ())
        if c_nids and c_nids.issubset(exclude):
            continue
        acc_corridors.append(replace(corr, layer=""))
    return replace(sketch, corridors=acc_corridors)


# ---------------------------------------------------------------------------
# Main End-to-End Hybrid XP + 5-Pillar Elastic Pipeline (Stages 1-6)
# ---------------------------------------------------------------------------


def _sync_topology_refs_on_config(board: BoardModel, cfg: RouterConfig) -> Tuple[str, List[str]]:
    """Sync dynamic controller ``source_ref``, ``dram_order``, and VTT passive prefix onto ``cfg``."""
    source_ref = resolve_source_ref(board, cfg)
    if source_ref:
        cfg.topology.addr_cmd_ctrl_clock.source_ref = source_ref
    resolved_drams = resolve_dram_order(board, cfg)
    if resolved_drams:
        cfg.topology.addr_cmd_ctrl_clock.dram_order = resolved_drams

    vtt_cfg = cfg.topology.addr_cmd_ctrl_clock.vtt_termination
    cur_pfx = vtt_cfg.resistor_prefix.upper()
    if vtt_cfg.enabled and not any(r.upper().startswith(cur_pfx) for r in board.footprints):
        dram_set = set(resolved_drams)
        vtt_refs = [
            r
            for r, fp in board.footprints.items()
            if is_vtt_termination_passive(
                fp, board, cfg, src_ref=source_ref, dram_refs=dram_set
            )
        ]
        if vtt_refs:
            import re as _re

            prefixes = [
                _re.sub(r"\d+$", "", r).rstrip("_") or r[:1]
                for r in vtt_refs
            ]
            best_pfx = max(set(prefixes), key=prefixes.count)
            if best_pfx:
                vtt_cfg.resistor_prefix = best_pfx
    return source_ref, resolved_drams


def _derive_open_r2_from_stackup(
    w_se_mm: float,
    min_clr_mm: float,
    grid_step_mm: float = 0.10,
) -> int:
    """Derive ``native_octilinear`` ``open_r2`` from ``(w_se + 2 * min_clr) / 0.10``."""
    step = max(0.05, float(grid_step_mm))
    r_bilateral = (float(w_se_mm) + 2.0 * float(min_clr_mm)) / step
    r_excl = 0.77 * r_bilateral
    return max(4, min(25, int(round(r_excl * r_excl))))


def _calibrate_native_router_params(
    board: BoardModel,
    cfg: RouterConfig,
    xcfg: XPConfig,
    opts: XPPipelineOptions,
) -> Tuple[int, int, int, float, List[Tuple[int, int]]]:
    """Deterministically self-calibrate ``(open_r2, sp0, via_cost, kappa, retry_schedule)``."""
    derived_r2 = _derive_open_r2_from_stackup(
        xcfg.se_width_mm,
        xcfg.min_clearance_mm,
        grid_step_mm=opts.grid_step_mm,
    )
    is_7628 = "7628" in cfg.stackup.preset
    eff_open_r2 = (
        opts.open_r2
        if opts.open_r2 is not None
        else (derived_r2 if opts.auto_calibrate else (16 if is_7628 else 6))
    )

    if not opts.auto_calibrate:
        seeds = [opts.native_seed] + [s for s in opts.native_retry_seeds if s != opts.native_seed]
        sp_fixed = 1 if (opts.open_r2 is None and eff_open_r2 >= 12) else opts.native_spread
        return (
            eff_open_r2,
            sp_fixed,
            opts.native_via_cost,
            1.50,
            [(s, sp_fixed) for s in seeds],
        )

    # Pre-route 3W channel capacity ratio kappa from analyze_board_channel_heatmap
    n_hs = max(1, len(board.ddr_groups.all_ddr_net_ids))
    n_shared = (
        len(board.ddr_groups.acc_net_ids)
        + len(board.ddr_groups.reset_net_ids)
        + 2 * len(board.ddr_groups.clock_pairs)
    )
    eff_demand = max(float(max(8, n_shared)), 0.38 * float(n_hs))
    kappa = 1.50
    try:
        hm = analyze_board_channel_heatmap(board, stackup=cfg.stackup.preset)
        ctrl_caps = [
            g.cap_total_3w
            for g in hm.corridor_gauge_rungs
            if "DRAM_ROW" in g.corridor_id
        ]
        dram_caps = [
            g.cap_total_3w
            for g in hm.corridor_gauge_rungs
            if "DRAM_ROW" not in g.corridor_id
        ]
        bottlenecks: List[float] = []
        if ctrl_caps:
            bottlenecks.append(float(np.percentile(ctrl_caps, 15)))
        if dram_caps:
            bottlenecks.append(float(np.percentile(dram_caps, 15)))
        if not bottlenecks and hm.p15_corridor_free_3w_wires > 0:
            bottlenecks.append(float(hm.p15_corridor_free_3w_wires))
        if not bottlenecks and hm.ctrl_to_dram_corridor is not None:
            bottlenecks.append(
                2.0 * hm.ctrl_to_dram_corridor.cluster_gap_mm / max(hm.pitch_3w_mm, 0.15)
            )
        if bottlenecks:
            kappa = round(min(bottlenecks) / max(eff_demand, 1.0), 3)
    except Exception:
        kappa = 1.50

    if kappa >= 1.45:
        cal_sp0, cal_via = 6, 420
    elif kappa >= 1.05:
        cal_sp0, cal_via = 4, 400
    elif kappa >= 0.80:
        cal_sp0, cal_via = 3, 360
    else:
        cal_sp0, cal_via = 2, 340

    sp0 = opts.native_spread if opts.native_spread != 6 else cal_sp0
    via_cost = opts.native_via_cost if opts.native_via_cost != 420 else cal_via

    if opts.native_seed == 1 and opts.native_retry_seeds == (7, 19):
        schedule: List[Tuple[int, int]] = [
            (1, sp0),
            (7, sp0),
            (2, max(2, sp0 - 2)),
            (11, max(2, sp0 - 3)),
        ]
    else:
        custom_seeds = [opts.native_seed] + [
            s for s in opts.native_retry_seeds if s != opts.native_seed
        ]
        sp_regimes = (sp0, sp0, max(2, sp0 - 2), max(2, sp0 - 3))
        schedule = [
            (sd, sp_regimes[min(idx, len(sp_regimes) - 1)])
            for idx, sd in enumerate(custom_seeds)
        ]

    return eff_open_r2, sp0, via_cost, kappa, schedule


def run_xp_pipeline(
    input_pcb: Union[str, Path],
    output_pcb: Union[str, Path],
    config: Optional[RouterConfig] = None,
    options: Optional[XPPipelineOptions] = None,
) -> XPPipelineResult:
    """Run the 6-stage Hybrid XP + 5-Pillar Elastic DDR routing pipeline."""
    t_start = time.perf_counter()
    in_path = Path(input_pcb)
    out_path = Path(output_pcb)
    opts = options if options is not None else XPPipelineOptions()
    if opts.fanout_strategy is not None:
        if opts.fanout_strategy == "coupled_2via":
            opts = replace(
                opts,
                enable_coupled_diff_backbones=True,
                exact_data_vias=2,
            )
        elif opts.fanout_strategy == "coupled_flex0via":
            opts = replace(
                opts,
                enable_coupled_diff_backbones=True,
                exact_data_vias=0,
            )
        elif opts.fanout_strategy == "oer_pinswap":
            opts = replace(
                opts,
                enable_coupled_diff_backbones=False,
                enable_pin_swap=True,
                use_sketch_guidance=True,
                exact_data_vias=(0 if opts.exact_data_vias is None else opts.exact_data_vias),
            )
        else:
            raise ValueError(
                f"Unsupported fanout_strategy: {opts.fanout_strategy!r}; expected one of "
                f"('coupled_2via', 'coupled_flex0via', 'oer_pinswap') or None"
            )
    if isinstance(opts.elastic_tauten_rounds, float):
        opts = replace(opts, elastic_tauten_rounds=int(round(opts.elastic_tauten_rounds)))
    timings: Dict[str, float] = {}
    elastic_reports: Dict[str, ElasticOptimizationReport] = {}

    # Stage 0: Load board & auto-resolve stackup preset (when config=None), dynamic source_ref, DRAM chain, VTT prefix
    t0 = time.perf_counter()
    if config is not None:
        cfg = config.model_copy(deep=True)
        board = read_kicad_pcb(in_path, cfg)
    else:
        board = read_kicad_pcb(in_path)
        detected_preset = _detect_stackup_preset_from_board(board)
        cfg = build_preset_config(detected_preset)  # type: ignore[arg-type]
    is_2l_board = _is_planeless_2l_board(board, cfg)
    eff_avoid_in2_voids = False if is_2l_board else opts.avoid_in2_voids
    source_ref, resolved_drams = _sync_topology_refs_on_config(board, cfg)
    xcfg = XPConfig.from_router_config(cfg)
    topo = cfg.topology.addr_cmd_ctrl_clock.mode
    is_7628 = "7628" in cfg.stackup.preset
    cap_report = analyze_channel_capacity(board, cfg)
    cap_warnings = list(cap_report.warnings)
    eff_open_r2, cal_sp0, eff_via_cost, cap_kappa, retry_schedule = _calibrate_native_router_params(
        board, cfg, xcfg, opts
    )
    timings["stage_0_load"] = time.perf_counter() - t0
    if opts.verbose:
        print(
            f"[XP-HYBRID] Loaded {in_path.name}: {len(board.ddr_groups.all_ddr_net_ids)} HS nets, "
            f"{len(board.ddr_groups.byte_lanes)} byte lanes, src={source_ref}, DRAMs={resolved_drams}, "
            f"topo={topo}, stackup={cfg.stackup.preset}, sig_layers={cfg.stackup.signal_layers}, "
            f"kappa={cap_kappa:.2f}, open_r2={eff_open_r2}, sp0={cal_sp0}, via_cost={eff_via_cost}",
            flush=True,
        )

    use_diff_backbones = (
        opts.enable_coupled_diff_backbones
        if opts.enable_coupled_diff_backbones is not None
        else (
            not is_2l_board
            and len(cfg.stackup.signal_layers) == 2
            and len(resolved_drams) >= 1
            and len(board.ddr_groups.all_ddr_net_ids) >= 15
        )
    )

    # Stage 1: Target-Aware Ordered BGA Escape + Joint Intra-Byte DQ Pin-Swap
    t0 = time.perf_counter()
    if opts.enable_pin_swap and opts.optimize_dq_assignment:
        pin_swap_map = PinSwapMap(pad_net_swaps=_compute_backbone_dq_pin_swaps(board, cfg))
        board = apply_pin_swaps_to_board(board, pin_swap_map)
        esc = run_ordered_escape(
            board, cfg, xcfg, optimize_pin_swap=False, extend_to_courtyard_width=True,
        )
    elif use_diff_backbones:
        # Leave 2-DRAM pad assignments planar around coupled DQS dogbones; enable
        # intra-byte DQ pin-swap (never touching CK/DQS) for 4+-DRAM boards.
        do_dq_swap = bool(opts.enable_pin_swap and len(resolved_drams) > 2)
        esc = run_ordered_escape(
            board,
            cfg,
            xcfg,
            optimize_pin_swap=do_dq_swap,
            extend_to_courtyard_width=True,
        )
        pin_swap_map = (
            PinSwapMap(pad_net_swaps=dict(esc.pin_swaps))
            if (do_dq_swap and esc.pin_swaps)
            else PinSwapMap()
        )
        if do_dq_swap and esc.pin_swaps:
            board = apply_pin_swaps_to_board(board, pin_swap_map)
    else:
        esc = run_ordered_escape(
            board,
            cfg,
            xcfg,
            optimize_pin_swap=opts.enable_pin_swap,
            extend_to_courtyard_width=True,
        )
        pin_swap_map = (
            PinSwapMap(pad_net_swaps=dict(esc.pin_swaps)) if esc.pin_swaps else PinSwapMap()
        )
        if esc.pin_swaps:
            board = apply_pin_swaps_to_board(board, pin_swap_map)
    timings["stage_1_ordered_escape"] = time.perf_counter() - t0
    if opts.verbose:
        print(
            f"[XP-HYBRID] Stage 1 OER: {len(esc.portals)} portals, "
            f"unrouted={len(esc.unrouted_pins)}, pin_swaps={len(pin_swap_map.pad_net_swaps)}, "
            f"pad inversions={esc.inversions_before}, portal inversions={esc.inversions_after} "
            f"({timings['stage_1_ordered_escape']:.2f}s)",
            flush=True,
        )

    topologies = synthesize_topologies(board, board.ddr_groups, cfg)

    # Stage 1.5: Continuous-mm Atomic Coupled Differential-Pair Backbones (CK + DQSx)
    backbone_plan: Optional[DiffBackbonePlan] = None
    if opts.per_net_corridors:
        for nid, boxes in opts.per_net_corridors.items():
            if not board.ddr_groups.get(nid).signal_class.is_differential:
                continue
            xcfg.pair_guides[nid] = [
                (x0, y0, x1, y1, cfg.stackup.signal_layers[z] if z >= 0 else None, penalty)
                for x0, y0, x1, y1, z, penalty in boxes
            ]
    eff_backbone_slack = opts.backbone_extra_slack_mm
    if (
        eff_backbone_slack is None
        and use_diff_backbones
        and opts.enable_accordions
        and opts.enable_auto_dqs_pre_expansion
        and not is_7628
    ):
        eff_backbone_slack = _auto_compute_dqs_pre_expansion_slack(board)
    if use_diff_backbones:
        t0 = time.perf_counter()
        try:
            cand_bb = synthesize_coupled_diff_backbones(
                board,
                xcfg,
                topology_mode=topo,
                stackup_preset=cfg.stackup.preset,
                extra_slack_mm=eff_backbone_slack,
                compact_escapes=opts.compact_escapes and opts.enable_accordions,
                reserve_bay_keepouts=opts.reserve_bay_keepouts,
                max_byte_vias=opts.max_byte_vias,
                max_acc_vias=opts.max_acc_vias,
            )
            if cand_bb is not None and cand_bb.locked_net_ids:
                backbone_plan = cand_bb
            timings["stage_15_diff_backbones"] = time.perf_counter() - t0
            if opts.verbose and backbone_plan is not None:
                print(
                    f"[XP-HYBRID] Stage 1.5 Coupled Diff Backbones: "
                    f"pairs={len(backbone_plan.pairs)}, locked_nets={len(backbone_plan.locked_net_ids)}, "
                    f"segs={len(backbone_plan.segments)}, vias={len(backbone_plan.vias)}, "
                    f"keepouts={len(backbone_plan.reserved_keepout_segments)}, "
                    f"intra_skew={backbone_plan.diagnostics.get('worst_intra_pair_skew_mm', 0.0):.4f}mm "
                    f"({timings['stage_15_diff_backbones']:.2f}s)",
                    flush=True,
                )
        except Exception as exc:
            backbone_plan = None
            if opts.verbose:
                print(
                    f"[XP-HYBRID] Stage 1.5 Coupled Diff Backbones fallback ({exc}); "
                    f"routing diff pairs via native router",
                    flush=True,
                )
        if backbone_plan is None and opts.enable_pin_swap and not opts.optimize_dq_assignment:
            esc = run_ordered_escape(
                board,
                cfg,
                xcfg,
                optimize_pin_swap=True,
                extend_to_courtyard_width=True,
            )
            pin_swap_map = (
                PinSwapMap(pad_net_swaps=dict(esc.pin_swaps)) if esc.pin_swaps else PinSwapMap()
            )
            if esc.pin_swaps:
                board = apply_pin_swaps_to_board(board, pin_swap_map)
                topologies = synthesize_topologies(board, board.ddr_groups, cfg)

    if backbone_plan is not None and opts.strobe_layers:
        backbone_plan = assign_strobe_layers(
            board, backbone_plan, xcfg, {int(k): v for k, v in opts.strobe_layers.items()},
        )
        if opts.verbose:
            print(f"[XP-HYBRID] Assigned strobe layers {backbone_plan.diagnostics.get('strobe_layers')}")
    locked_net_ids: Set[int] = set(backbone_plan.locked_net_ids) if backbone_plan is not None else set()

    # Stage 2: CDT Free-Space Graph & Multi-Topology Sketch Corridors
    t0 = time.perf_counter()
    sketch = plan_sketch_corridors(
        board,
        cfg,
        xcfg,
        esc,
        topology_mode=topo,
        hub_normal_offset_ratio=opts.hub_normal_offset_ratio,
    )
    timings["stage_2_sketch_cdt"] = time.perf_counter() - t0
    if opts.verbose:
        print(
            f"[XP-HYBRID] Stage 2 Sketch/CDT: {len(sketch.corridors)} corridors, "
            f"CDT triangles={sketch.cdt_triangle_count} ({timings['stage_2_sketch_cdt']:.2f}s)",
            flush=True,
        )

    # Stage 3/4: Generalized C++17 ARM64 Dial-Bucket Octilinear Corridor & Group Rip-Up Router
    t0 = time.perf_counter()
    is_full_bus_bb = backbone_plan is not None and len(board.ddr_groups.all_ddr_net_ids) >= 15
    custom_timeout = abs(opts.native_timeout_sec - 160.0) > 1e-3
    eff_iters = (
        opts.native_max_iters
        if custom_timeout
        else max(
            200 if (is_full_bus_bb and opts.native_max_iters >= 100) else 0,
            opts.native_max_iters,
            opts.max_pf_iters,
        )
    )
    eff_refine_rounds = (
        opts.native_refine_rounds
        if custom_timeout
        else (
            max(4, opts.native_refine_rounds)
            if (is_full_bus_bb and opts.native_max_iters >= 100)
            else opts.native_refine_rounds
        )
    )
    eff_timeout_sec = (
        opts.native_timeout_sec
        if custom_timeout
        else (240.0 if is_full_bus_bb else opts.native_timeout_sec)
    )
    is_universal_bb_init = bool(
        backbone_plan is not None
        and not backbone_plan.diagnostics.get("used_fast_zynq_scaffold", True)
    )
    eff_exact_data_vias = (
        opts.exact_data_vias
        if opts.exact_data_vias is not None
        else (2 if (backbone_plan is not None and not is_universal_bb_init) else 0)
    )
    eff_max_acc_vias = (
        max(4, xcfg.max_vias_acc)
        if len(board.ddr_groups.all_ddr_net_ids) >= 15
        else xcfg.max_vias_acc
    )

    if opts.max_acc_vias is not None:
        eff_max_acc_vias = opts.max_acc_vias
    eff_max_byte_vias = opts.max_byte_vias if opts.max_byte_vias is not None else xcfg.max_vias_byte_lane

    def _native_rank_key(nr: NativeRouteResult) -> Tuple[Any, ...]:
        bad_dv = int(nr.diagnostics.get("bad_data_via_count", 0) or 0)
        acc_pv = int(nr.diagnostics.get("acc_max_path_vias", 0) or 0)
        acc_over = max(0, acc_pv - eff_max_acc_vias)
        return (
            nr.success,
            -len(nr.unrouted_net_ids),
            -nr.conflict_count,
            -bad_dv,
            -acc_over,
            -nr.via_count,
        )

    best_native: Optional[NativeRouteResult] = None
    used_two_phase = False
    p1_tuned_byte_ids: Set[int] = set()
    p1_locked_dqs_targets: Dict[int, float] = {}
    wide_open_pitch = eff_open_r2 >= 12
    # When wide-pitch open-channel stamping (open_r2 >= 12, e.g. 7628) is active, try wide pitch
    # first; if dense BGA escape corridors jam, fall back cleanly to fine escape + Stage 4.5 inflation.
    stage34_trials: List[Tuple[Optional[DiffBackbonePlan], int, List[Tuple[int, int]], int, int, float]] = []
    if wide_open_pitch and opts.open_r2 is None and backbone_plan is not None:
        stage34_trials.append((backbone_plan, eff_open_r2, [(retry_schedule[0][0], 1)], 80, 0, 45.0))
        try:
            bb_3313_escape = synthesize_coupled_diff_backbones(
                board,
                None,
                topology_mode=topo,
                stackup_preset="JLC04161H-3313",
                extra_slack_mm=opts.backbone_extra_slack_mm,
                reserve_bay_keepouts=opts.reserve_bay_keepouts,
            )
            stage34_trials.append((bb_3313_escape, 6, retry_schedule, eff_iters, eff_refine_rounds, eff_timeout_sec))
        except Exception:
            pass
    else:
        tr_sched = (
            [(sd, 1) for sd, _sp in retry_schedule]
            if wide_open_pitch
            else retry_schedule
        )
        stage34_trials.append((backbone_plan, eff_open_r2, tr_sched, eff_iters, eff_refine_rounds, eff_timeout_sec))

    perimeter_penalties = None
    used_7628_escape_fallback = False
    user_overrode_seeds_or_spread = (
        opts.native_seed != 1
        or opts.native_retry_seeds != (7, 19)
        or opts.native_spread != 6
    )
    user_overrode_via_cost = opts.native_via_cost != 420
    eff_ck_margin = opts.ck_margin_mm if opts.ck_margin_mm is not None else (1.10 if is_7628 else 0.85)
    eff_acc_clamp = opts.acc_clamp_mm if opts.acc_clamp_mm is not None else (1.10 if is_7628 else 0.40)

    use_two_phase_lm = bool(
        backbone_plan is not None
        and opts.enable_accordions
        and opts.enable_two_phase_length_matching
        and not is_7628
        and not wide_open_pitch
    )
    if use_two_phase_lm and backbone_plan is not None:
        t_2p = time.perf_counter()
        bb_locked_ids = set(backbone_plan.locked_net_ids)
        acc_and_rst_ids = (
            set(board.ddr_groups.acc_net_ids) | set(board.ddr_groups.reset_net_ids)
        ) - bb_locked_ids
        byte_se_ids = {
            nid
            for bl in board.ddr_groups.byte_lanes.values()
            for nid in list(bl.dq_net_ids) + ([bl.dm_net_id] if bl.dm_net_id is not None else [])
        } - bb_locked_ids
        byte_corridors = _build_byte_lane_corridors(board, backbone_plan, pad_mm=2.4, penalty=36)
        acc_corridors = _build_acc_anti_wrap_corridors(board, pad_mm=3.2, penalty=30)
        p1_is_univ = not backbone_plan.diagnostics.get("used_fast_zynq_scaffold", True)
        p1_exact_dv = (
            opts.exact_data_vias
            if opts.exact_data_vias is not None
            else (0 if p1_is_univ else 2)
        )
        p1_via_cost = eff_via_cost if user_overrode_via_cost else min(eff_via_cost, 340)
        p1_best: Optional[NativeRouteResult] = None
        for p1_seed, p1_sp in ((retry_schedule[0][0], min(3, retry_schedule[0][1])), (7, 2)):
            try:
                cand_p1 = route_with_native_octilinear(
                    board,
                    portfolio=opts.native_portfolio,
                    signal_layers=cfg.stackup.signal_layers,
                    ortho_bias=opts.native_ortho_bias,
                    inner_bonus=opts.native_inner_bonus,
                    data_inner_cost=opts.data_inner_cost,
                    xcfg=xcfg,
                    locked_segments=backbone_plan.segments,
                    locked_vias=backbone_plan.vias,
                    locked_net_ids=bb_locked_ids,
                    exclude_net_ids=acc_and_rst_ids,
                    per_net_corridors={**byte_corridors, **(opts.per_net_corridors or {})},
                    topology_mode=topo,
                    style="compact",
                    seed=p1_seed,
                    via_cost=p1_via_cost,
                    spread=p1_sp,
                    max_iters=min(eff_iters, 145),
                    refine_rounds=min(eff_refine_rounds, 3),
                    max_data_vias=eff_max_byte_vias,
                    max_acc_vias=eff_max_acc_vias,
                    exact_data_vias=p1_exact_dv,
                    open_r2=min(eff_open_r2, 4) if not p1_is_univ else eff_open_r2,
                    avoid_in2_voids=eff_avoid_in2_voids,
                    in2_void_penalty=opts.in2_void_penalty,
                    softbox_pad_lateral_mm=opts.softbox_pad_lateral_mm,
                    softbox_pad_far_mm=opts.softbox_pad_far_mm,
                    softbox_out_penalty=opts.softbox_out_penalty,
                    hub_normal_offset_ratio=opts.hub_normal_offset_ratio,
                    corridor_penalty_scale=opts.corridor_penalty_scale,
                    neck_collar_scale=opts.neck_collar_scale,
                    timeout_sec=min(eff_timeout_sec, 110.0),
                )
            except Exception:
                continue
            if p1_best is None or _native_rank_key(cand_p1) > _native_rank_key(p1_best):
                p1_best = cand_p1
            if (
                cand_p1.success
                and cand_p1.conflict_count == 0
                and not cand_p1.unrouted_net_ids
                and int(cand_p1.diagnostics.get("bad_data_via_count", 0) or 0) == 0
            ):
                break

        if (
            p1_best is not None
            and p1_best.success
            and p1_best.conflict_count == 0
            and not p1_best.unrouted_net_ids
        ):
            # Phase 1B: Retune DQS0..K trombones to vmax + 0.20 mm on the empty Phase-1 board
            p1_se_segs = [s for s in p1_best.segments if s.net_id not in bb_locked_ids]
            p1_se_vias = [v for v in p1_best.vias if v.net_id not in bb_locked_ids]
            p1_se_segs = _pin_terminal_endpoints_to_pads(p1_se_segs, board, locked_net_ids=bb_locked_ids)
            p1_dqs_tgts, _ = _compute_minimax_diff_targets(
                board,
                p1_se_segs,
                p1_se_vias,
                cfg,
                dqs_margin_mm=max(0.20, opts.dqs_margin_mm),
                ck_margin_mm=eff_ck_margin,
                post_accordion_midpoint=False,
            )
            p1_dqs_tgts = {k: round(v + 0.05, 4) for k, v in p1_dqs_tgts.items()}
            try:
                p1_bb_retuned = retune_coupled_diff_backbones(
                    board,
                    backbone_plan,
                    p1_se_segs,
                    p1_se_vias,
                    xcfg,
                    dqs_targets_mm=p1_dqs_tgts or None,
                    ck_targets_mm=None,
                    dqs_margin_mm=max(0.20, opts.dqs_margin_mm),
                    ck_margin_mm=eff_ck_margin,
                    phase_trim_tol_mm=0.018,
                )
            except Exception:
                p1_bb_retuned = backbone_plan
            p1_all_segs = list(p1_bb_retuned.segments) + p1_se_segs
            p1_all_vias = list(p1_bb_retuned.vias) + p1_se_vias

            # Phase 1C: Tune DQ+DM SE dogleg breathing + plowed accordions directly to actual L_DQS
            p1_pre_tune = list(p1_all_segs)
            try:
                p1_via_kos = _build_via_keepouts_for_accordions(board, p1_all_vias, xcfg)
                p1_eff_amp = min(opts.max_accordion_amplitude_mm, round(11.5 * 3.0 * xcfg.se_width_mm, 4))
                p1_tuned, _p1_tr, p1_rep = elastic_length_breathe_and_plow_accordions(
                    board,
                    p1_all_segs,
                    p1_all_vias,
                    config=cfg,
                    xcfg=xcfg,
                    locked_net_ids=bb_locked_ids,
                    max_amplitude_mm=p1_eff_amp,
                    breathe_rounds=max(4, opts.elastic_breathe_rounds),
                    plow_rounds=max(4, opts.elastic_plow_rounds),
                    allow_coupled_unit_shift=False,
                    freeze_locked_nets=True,
                    auto_raise_coupled_targets=True,
                    uncontrolled_via_length=True,
                    em_calibrated=True,
                    byte_clamp_mm=min(0.25, opts.byte_clamp_mm),
                    acc_clamp_mm=eff_acc_clamp,
                    keepouts=p1_via_kos,
                )
                p1_tuned = _heal_broken_same_layer_micro_gaps(
                    p1_tuned, p1_all_vias, board, xcfg, locked_net_ids=bb_locked_ids
                )
                p1_tuned = _enforce_pairwise_clearance_widths(
                    p1_tuned, p1_all_vias, board, xcfg, locked_net_ids=bb_locked_ids, width_step_mm=0.005
                )
                p1_tuned = _nudge_segments_clear_of_via_holes(
                    p1_tuned, p1_all_vias, board, xcfg, locked_net_ids=bb_locked_ids
                )
                p1_guarded, p1_rev = _guard_accordions_against_drc(
                    p1_pre_tune, p1_tuned, p1_all_vias, board, xcfg, locked_net_ids=bb_locked_ids
                )
                if opts.verbose:
                    rd1 = p1_rep.remaining_deficits or {}
                    print(
                        f"[XP-HYBRID] Phase-1 Byte Closure: SK2={rd1.get('max_byte_residual_mm', -1)}mm "
                        f"({rd1.get('ug586_byte_pass_count', 0)}/{rd1.get('byte_signal_total', 0)}<=0.83), "
                        f"dogleg={p1_rep.dogleg_extra_mm:.1f}mm, acc={p1_rep.accordions_inserted}, rev={p1_rev} "
                        f"({time.perf_counter() - t_2p:.1f}s)",
                        flush=True,
                    )
            except Exception as exc:
                p1_guarded = p1_pre_tune
                if opts.verbose:
                    print(f"[XP-HYBRID] Phase-1 Byte Closure tune skipped ({exc})", flush=True)

            # Record achieved DQS lengths so Stage 4.5B does not shrink/overwrite them
            from .accordion_tuner import measure_em_uncontrolled_sink_paths as _meas_sp

            p1_sp = _meas_sp(board, p1_guarded, p1_all_vias, cfg, via_delay_ps=0.0)
            for lid_p1, bl_p1 in sorted(board.ddr_groups.byte_lanes.items()):
                if bl_p1.dqs_pair is None:
                    continue
                pp_l = p1_sp.get(bl_p1.dqs_pair.pos_net_id, {}).get(bl_p1.dram_ref)
                pn_l = p1_sp.get(bl_p1.dqs_pair.neg_net_id, {}).get(bl_p1.dram_ref)
                if pp_l and pn_l:
                    p1_locked_dqs_targets[lid_p1] = round(0.5 * (pp_l[1] + pn_l[1]), 4)

            # Phase 2: Lock DRC-clean CK+DQS+tuned DQ+DM and route ACC+RST with anti-wrap corridors
            p2_locked_ids = bb_locked_ids | (set(p1_best.routed_net_ids) & byte_se_ids)
            p2_best: Optional[NativeRouteResult] = None
            for p2_seed, p2_sp in ((retry_schedule[0][0], min(3, retry_schedule[0][1])), (7, 2), (19, 2)):
                try:
                    cand_p2 = route_with_native_octilinear(
                        board,
                        portfolio=opts.native_portfolio,
                        signal_layers=cfg.stackup.signal_layers,
                        ortho_bias=opts.native_ortho_bias,
                        inner_bonus=opts.native_inner_bonus,
                        data_inner_cost=opts.data_inner_cost,
                        xcfg=xcfg,
                        locked_segments=p1_guarded,
                        locked_vias=p1_all_vias,
                        locked_net_ids=p2_locked_ids,
                        per_net_corridors={**acc_corridors, **(opts.per_net_corridors or {})},
                        topology_mode=topo,
                        style=opts.native_style,
                        seed=p2_seed,
                        via_cost=p1_via_cost,
                        spread=p2_sp,
                        max_iters=eff_iters,
                        refine_rounds=eff_refine_rounds,
                        max_data_vias=eff_max_byte_vias,
                        max_acc_vias=eff_max_acc_vias,
                        exact_data_vias=p1_exact_dv,
                        open_r2=min(eff_open_r2, 4) if not p1_is_univ else eff_open_r2,
                        avoid_in2_voids=eff_avoid_in2_voids,
                        in2_void_penalty=opts.in2_void_penalty,
                        softbox_pad_lateral_mm=opts.softbox_pad_lateral_mm,
                        softbox_pad_far_mm=opts.softbox_pad_far_mm,
                        softbox_out_penalty=opts.softbox_out_penalty,
                        hub_normal_offset_ratio=opts.hub_normal_offset_ratio,
                        corridor_penalty_scale=opts.corridor_penalty_scale,
                        neck_collar_scale=opts.neck_collar_scale,
                        timeout_sec=eff_timeout_sec,
                    )
                except Exception:
                    continue
                if p2_best is None or _native_rank_key(cand_p2) > _native_rank_key(p2_best):
                    p2_best = cand_p2
                if (
                    cand_p2.success
                    and cand_p2.conflict_count == 0
                    and not cand_p2.unrouted_net_ids
                    and int(cand_p2.diagnostics.get("acc_max_path_vias", 0) or 0) <= eff_max_acc_vias
                ):
                    break

            if (
                p2_best is not None
                and p2_best.success
                and p2_best.conflict_count == 0
                and not p2_best.unrouted_net_ids
            ):
                best_native = p2_best
                backbone_plan = p1_bb_retuned
                locked_net_ids = bb_locked_ids
                eff_exact_data_vias = p1_exact_dv
                p1_tuned_byte_ids = set(p1_best.routed_net_ids) & byte_se_ids
                used_two_phase = True
                if opts.verbose:
                    print(
                        f"[XP-HYBRID] Phase-2 ACC Closure OK: routed={len(p2_best.routed_net_ids)}/"
                        f"{len(board.ddr_groups.all_ddr_net_ids)}, conflicts=0, vias={p2_best.via_count} "
                        f"({time.perf_counter() - t_2p:.1f}s total)",
                        flush=True,
                    )
            elif opts.verbose:
                print(
                    f"[XP-HYBRID] Phase-2 ACC jammed (conflicts={p2_best.conflict_count if p2_best else -1}); "
                    f"falling back to joint corridor-guided Stage 3/4...",
                    flush=True,
                )
        elif opts.verbose:
            print(
                f"[XP-HYBRID] Phase-1 Byte jammed (conflicts={p1_best.conflict_count if p1_best else -1}); "
                f"falling back to joint corridor-guided Stage 3/4...",
                flush=True,
            )

    joint_corridors: Optional[Dict[int, List[Tuple[float, float, float, float, int, int]]]] = None
    if (
        not used_two_phase
        and backbone_plan is not None
        and opts.enable_accordions
        and opts.enable_joint_per_net_corridors
    ):
        joint_corridors = {}
        joint_corridors.update(_build_byte_lane_corridors(board, backbone_plan, pad_mm=2.8, penalty=20))
        joint_corridors.update(_build_acc_anti_wrap_corridors(board, pad_mm=3.6, penalty=18))

    if opts.per_net_corridors:
        joint_corridors = {**(joint_corridors or {}), **opts.per_net_corridors}

    for tr_idx, (tr_bb, tr_r2, tr_schedule, tr_iters, tr_rr, tr_timeout) in enumerate(stage34_trials):
        if used_two_phase:
            break
        tr_locked_ids = set(tr_bb.locked_net_ids) if tr_bb is not None else set()
        tr_is_universal_bb = bool(
            tr_bb is not None
            and not tr_bb.diagnostics.get("used_fast_zynq_scaffold", True)
        )
        if tr_is_universal_bb:
            keepout_modes: List[Optional[Sequence[TraceSegment]]] = [None]
            eff_tr_schedule = (
                tr_schedule
                if user_overrode_seeds_or_spread
                else [(1, 2), (2, 2), (7, 2)]
            )
            tr_via_cost = eff_via_cost if user_overrode_via_cost else min(eff_via_cost, 340)
            tr_exact_data_vias = opts.exact_data_vias if opts.exact_data_vias is not None else 0
        else:
            keepout_modes = (
                [tr_bb.reserved_keepout_segments, None]
                if (tr_bb is not None and tr_bb.reserved_keepout_segments)
                else [None]
            )
            eff_tr_schedule = tr_schedule
            tr_via_cost = eff_via_cost
            tr_exact_data_vias = (
                opts.exact_data_vias
                if opts.exact_data_vias is not None
                else (2 if tr_bb is not None else 0)
            )
        for k_idx, eff_extra_fixed in enumerate(keepout_modes):
            for idx_seed, (seed, tr_spread) in enumerate(eff_tr_schedule):
                try:
                    eff_esc = esc if tr_bb is None else None
                    eff_sketch = (
                        sketch
                        if (opts.use_sketch_guidance and tr_bb is None)
                        else None
                    )
                    nres = route_with_native_octilinear(
                        board,
                        portfolio=opts.native_portfolio,
                        signal_layers=cfg.stackup.signal_layers,
                        ortho_bias=opts.native_ortho_bias,
                        inner_bonus=opts.native_inner_bonus,
                        data_inner_cost=opts.data_inner_cost,
                        escape_result=eff_esc,
                        sketch_plan=eff_sketch,
                        xcfg=xcfg,
                        locked_segments=tr_bb.segments if tr_bb is not None else None,
                        locked_vias=tr_bb.vias if tr_bb is not None else None,
                        locked_net_ids=tr_locked_ids if tr_locked_ids else None,
                        extra_fixed_segments=eff_extra_fixed,
                        extra_soft_penalties=perimeter_penalties,
                        per_net_corridors=joint_corridors,
                        enable_cpp_length_match=bool(tr_bb is not None and opts.enable_accordions),
                        topology_mode=topo,
                        style=opts.native_style,
                        seed=seed,
                        via_cost=tr_via_cost,
                        spread=tr_spread,
                        max_iters=tr_iters,
                        refine_rounds=tr_rr,
                        max_data_vias=eff_max_byte_vias,
                        max_acc_vias=eff_max_acc_vias,
                        exact_data_vias=tr_exact_data_vias,
                        open_r2=tr_r2,
                        avoid_in2_voids=eff_avoid_in2_voids,
                        in2_void_penalty=opts.in2_void_penalty,
                        softbox_pad_lateral_mm=opts.softbox_pad_lateral_mm,
                        softbox_pad_far_mm=opts.softbox_pad_far_mm,
                        softbox_out_penalty=opts.softbox_out_penalty,
                        hub_normal_offset_ratio=opts.hub_normal_offset_ratio,
                        corridor_penalty_scale=opts.corridor_penalty_scale,
                        neck_collar_scale=opts.neck_collar_scale,
                        timeout_sec=tr_timeout,
                    )
                except Exception as exc:
                    if opts.verbose:
                        print(
                            f"[XP-HYBRID] Stage 3/4 seed={seed}, spread={tr_spread} (r2={tr_r2}) timed out or failed ({exc}); trying next...",
                            flush=True,
                        )
                    continue
                if best_native is None or _native_rank_key(nres) > _native_rank_key(best_native):
                    best_native = nres
                    backbone_plan = tr_bb
                    locked_net_ids = tr_locked_ids
                    eff_open_r2 = tr_r2
                    eff_exact_data_vias = tr_exact_data_vias
                    used_7628_escape_fallback = is_7628 and tr_idx > 0
                bad_dv = int(nres.diagnostics.get("bad_data_via_count", 0) or 0)
                acc_pv = int(nres.diagnostics.get("acc_max_path_vias", 0) or 0)
                if (
                    nres.success
                    and nres.conflict_count == 0
                    and not nres.unrouted_net_ids
                    and bad_dv == 0
                    and (acc_pv <= eff_max_acc_vias or tr_is_universal_bb)
                ):
                    break
                if opts.verbose and idx_seed + 1 < len(eff_tr_schedule):
                    nxt_sd, nxt_sp = eff_tr_schedule[idx_seed + 1]
                    print(
                        f"[XP-HYBRID] Stage 3/4 seed={seed}, spread={tr_spread} (r2={tr_r2}, keepouts={eff_extra_fixed is not None}) finished with "
                        f"conflicts={nres.conflict_count}, unrouted={len(nres.unrouted_net_ids)}, "
                        f"bad_data_vias={bad_dv}, acc_max_pv={acc_pv}; "
                        f"retrying seed={nxt_sd}, spread={nxt_sp}...",
                        flush=True,
                    )
            if (
                best_native is not None
                and best_native.success
                and best_native.conflict_count == 0
                and not best_native.unrouted_net_ids
            ):
                if k_idx > 0 and backbone_plan is not None:
                    backbone_plan.reserved_keepout_segments = []
                break
            if wide_open_pitch and tr_r2 >= 12 and len(stage34_trials) > 1:
                break
            if opts.verbose and k_idx + 1 < len(keepout_modes):
                print(
                    "[XP-HYBRID] Stage 3/4 relaxing reserved trombone keepouts (retaining actual coupled diff trombones)...",
                    flush=True,
                )
        if (
            best_native is not None
            and best_native.success
            and best_native.conflict_count == 0
            and not best_native.unrouted_net_ids
        ):
            break

    if best_native is None:
        raise RuntimeError("Stage 3/4 native router timed out across all candidate seeds")
    timings["stage_34_native_octilinear"] = time.perf_counter() - t0
    if opts.verbose:
        print(
            f"[XP-HYBRID] Stage 3/4 Native C++17 ({topo}, open_r2={eff_open_r2}, exact_dv={eff_exact_data_vias}): "
            f"routed={len(best_native.routed_net_ids)}/{len(board.ddr_groups.all_ddr_net_ids)}, "
            f"conflicts={best_native.conflict_count}, vias={best_native.via_count}, "
            f"bad_bends={best_native.non_obtuse_bend_count}/{best_native.total_bend_count} "
            f"({timings['stage_34_native_octilinear']:.2f}s)",
            flush=True,
        )

    # -----------------------------------------------------------------------
    # Stage 4.5 & Stage 5: 4-Step Elastic Spring LP & 2D-EM Tuning Pipeline
    # -----------------------------------------------------------------------
    t0 = time.perf_counter()
    # Large residual conflicts cannot be resolved by the bounded local
    # repair pass. Keep the copper for diagnosis without tuning every net.
    skip_tuning = opts.skip_unroutable_tuning and (
        bool(best_native.unrouted_net_ids) or best_native.conflict_count > 4
    )
    if skip_tuning:
        cap_warnings.append("Skipped length tuning because the native route has unresolved conflicts.")
    signal_segs = list(best_native.segments)
    signal_vias = list(best_native.vias)
    eff_ck_margin = opts.ck_margin_mm if opts.ck_margin_mm is not None else (1.10 if is_7628 else 0.85)
    eff_acc_clamp = opts.acc_clamp_mm if opts.acc_clamp_mm is not None else (1.10 if is_7628 else 0.40)

    if signal_segs:
        eff_s45_lock = (locked_net_ids | p1_tuned_byte_ids) if used_two_phase else locked_net_ids
        # Step E0: Prune breakout barrels while preserving 2-via data nets & continuous-mm diff backbones
        try:
            se_path_map = _segments_vias_to_path_map(
                [s for s in signal_segs if s.net_id not in eff_s45_lock],
                [v for v in signal_vias if v.net_id not in eff_s45_lock],
            )
            locked_segs_init = [s for s in signal_segs if s.net_id in eff_s45_lock]
            locked_vias_init = [v for v in signal_vias if v.net_id in eff_s45_lock]
            pruned_segs, pruned_vias = prune_and_merge_barrels(
                se_path_map,
                board,
                xcfg=xcfg,
                via_cost=30.0,
                preserve_data_vias=(eff_exact_data_vias > 0),
                locked_net_ids=eff_s45_lock if eff_s45_lock else None,
                locked_segments=locked_segs_init if eff_s45_lock else None,
                locked_vias=locked_vias_init if eff_s45_lock else None,
            )
            if pruned_segs:
                signal_segs, signal_vias = _preserve_exact_data_via_nets_on_prune(
                    board,
                    signal_segs,
                    signal_vias,
                    pruned_segs,
                    pruned_vias,
                    exact_data_vias=eff_exact_data_vias,
                    locked_net_ids=eff_s45_lock,
                )
        except Exception as exc:
            if opts.verbose:
                print(
                    f"[XP-HYBRID] Stage 4.5 prune_and_merge_barrels skipped ({exc}); "
                    f"continuing with native segments",
                    flush=True,
                )

        # Center any off-grid BGA vias AFTER prune_and_merge_barrels (zero re-quantization!)
        signal_segs, signal_vias = _center_offgrid_bga_vias(
            board,
            signal_segs,
            signal_vias,
            xcfg,
            locked_net_ids=locked_net_ids,
        )

        # Pin 0.10 mm-grid terminal endpoints onto exact off-grid pad centers (e.g. R_VTT 0402) BEFORE LP!
        signal_segs = _pin_terminal_endpoints_to_pads(
            signal_segs,
            board,
            locked_net_ids=locked_net_ids,
        )
        signal_segs = maximize_safe_trace_widths(
            signal_segs,
            signal_vias,
            board,
            xcfg,
            rounds=3,
            trace_clearance_mm=xcfg.min_clearance_mm + 0.006,
            via_clearance_mm=0.108,
            locked_net_ids=locked_net_ids if locked_net_ids else None,
            width_step_mm=0.005,
        )
        signal_segs = _enforce_pairwise_clearance_widths(
            signal_segs,
            signal_vias,
            board,
            xcfg,
            locked_net_ids=locked_net_ids,
            width_step_mm=0.005,
        )
        signal_segs = _nudge_segments_clear_of_foreign_pads(
            signal_segs,
            signal_vias,
            board,
            xcfg,
            locked_net_ids=locked_net_ids,
        )

        # Step E1: Pre-Target Elastic Tautening & Channel Opening (vias fixed to preserve 100% connectivity)
        taut_lock_ids = set(eff_s45_lock)
        if opts.enable_elastic_opt and opts.enable_lp_spread and opts.enable_accordions:
            from .accordion_tuner import measure_em_uncontrolled_sink_paths

            paths = measure_em_uncontrolled_sink_paths(board, signal_segs, signal_vias, cfg, via_delay_ps=0.0)
            taut_lock_ids = _stage45_taut_locks(
                board, eff_s45_lock, paths, resolved_drams,
                cpp_length_match_ran=bool(best_native.diagnostics.get("cpp_length_match_ran")),
            )
        if opts.enable_elastic_opt and opts.enable_lp_spread and opts.elastic_tauten_rounds > 0:
            orig_board_segs = list(board.segments)
            try:
                if backbone_plan is not None and backbone_plan.reserved_keepout_segments:
                    temp_keepout_segs = [
                        TraceSegment(
                            net_id=-999,
                            layer=ks.layer,
                            start=ks.start,
                            end=ks.end,
                            width_mm=ks.width_mm,
                        )
                        for ks in backbone_plan.reserved_keepout_segments
                    ]
                    board.segments = orig_board_segs + temp_keepout_segs
                pre_taut_segs = list(signal_segs)
                taut_segs, _taut_vias, taut_rep = elastic_tauten_and_open_channels(
                    board,
                    signal_segs,
                    signal_vias,
                    xcfg=xcfg,
                    rounds=opts.elastic_tauten_rounds,
                    k_taut=0.35,
                    allow_coupled_unit_shift=(backbone_plan is None),
                    freeze_locked_nets=(backbone_plan is not None or used_two_phase or len(taut_lock_ids) > 0),
                    locked_net_ids=taut_lock_ids if taut_lock_ids else None,
                    allow_via_slide=False,
                    open_gnd_pockets=True,
                    widen_after=True,
                )
                taut_segs = _heal_broken_same_layer_micro_gaps(
                    taut_segs, signal_vias, board, xcfg, locked_net_ids=taut_lock_ids
                )
                guarded_taut, taut_rev = _guard_lp_spread_connectivity(
                    pre_taut_segs,
                    taut_segs,
                    board,
                    min_clr_mm=xcfg.min_clearance_mm + 0.003,
                    vias=signal_vias,
                )
                signal_segs = guarded_taut
                elastic_reports["tauten"] = taut_rep
                if opts.verbose:
                    print(
                        f"[XP-HYBRID] Stage 4.5A Elastic Tauten: ΔWL={taut_rep.length_delta_mm:+.2f}mm, "
                        f"vias_slid={taut_rep.vias_slid_count}, hinges={taut_rep.hinges_inserted}, "
                        f"rev={taut_rev} ({taut_rep.runtime_s:.2f}s)",
                        flush=True,
                    )
            except Exception as exc:
                if opts.verbose:
                    print(
                        f"[XP-HYBRID] Stage 4.5A Elastic Tauten fallback ({exc}); trying LP pre-spread",
                        flush=True,
                    )
            finally:
                board.segments = orig_board_segs
        elif opts.enable_lp_spread and backbone_plan is None:
            try:
                pre_lp_segs = list(signal_segs)
                lp_segs = lp_channel_spread_and_pretune(
                    board,
                    signal_segs,
                    signal_vias,
                    xcfg,
                    lock_diff_pairs=True,
                    pretune_timing=True,
                    widen_after=True,
                )
                signal_segs, _ = _guard_lp_spread_connectivity(
                    pre_lp_segs, lp_segs, board, min_clr_mm=xcfg.min_clearance_mm + 0.003
                )
            except Exception:
                pass

        # Step E2: Pure-45° Coupled Diff-Pair Trombone Retuning & Phase Trim (|L_P - L_N| <= 0.02 mm, 97%+ 2D-EM Diff Z0)
        if backbone_plan is not None:
            t_retune = time.perf_counter()
            try:
                se_only_segs = [s for s in signal_segs if s.net_id not in locked_net_ids]
                se_only_vias = [v for v in signal_vias if v.net_id not in locked_net_ids]

                # Step E1.5: Virtual fat-trunk LP bay inflation so SE neighbors bow clear of DQS/CK trombone bays
                if opts.enable_elastic_opt and opts.enable_lp_spread:
                    try:
                        fat_w = 0.95 if is_7628 else 0.72
                        fat_locked = [
                            TraceSegment(
                                s.net_id,
                                s.layer,
                                s.start,
                                s.end,
                                s.width_mm if board.segment_in_bga_neckdown_collar(s) else fat_w,
                                is_neckdown=s.is_neckdown,
                                is_meander=s.is_meander,
                            )
                            for s in backbone_plan.segments
                        ]
                        pre_bay_segs = list(backbone_plan.segments) + se_only_segs
                        bay_taut, _, _ = elastic_tauten_and_open_channels(
                            board,
                            fat_locked + se_only_segs,
                            list(backbone_plan.vias) + se_only_vias,
                            xcfg=xcfg,
                            rounds=2,
                            k_taut=0.10,
                            allow_coupled_unit_shift=False,
                            freeze_locked_nets=True,
                            locked_net_ids=taut_lock_ids,
                            allow_via_slide=False,
                            open_gnd_pockets=False,
                            widen_after=False,
                        )
                        cand_bay_segs = list(backbone_plan.segments) + [
                            s for s in bay_taut if s.net_id not in locked_net_ids
                        ]
                        cand_bay_segs = _heal_broken_same_layer_micro_gaps(
                            cand_bay_segs, list(backbone_plan.vias) + se_only_vias, board, xcfg, locked_net_ids=taut_lock_ids
                        )
                        guarded_bay, _ = _guard_lp_spread_connectivity(
                            pre_bay_segs,
                            cand_bay_segs,
                            board,
                            min_clr_mm=xcfg.min_clearance_mm + 0.002,
                            vias=list(backbone_plan.vias) + se_only_vias,
                        )
                        se_only_segs = [s for s in guarded_bay if s.net_id not in locked_net_ids]
                    except Exception:
                        pass

                # If 7628 used 3313-pitch escape in Stage 3/4, upgrade clean pairs to 7628 0.200/0.180 mm backbones!
                if used_7628_escape_fallback:
                    try:
                        from .diff_pair_backbone import _BackboneCollisionChecker

                        bb_7628_cand = synthesize_coupled_diff_backbones(
                            board,
                            xcfg,
                            topology_mode=topo,
                            stackup_preset=cfg.stackup.preset,
                            extra_slack_mm=opts.backbone_extra_slack_mm,
                            reserve_bay_keepouts=False,
                        )
                        # Neck SE neighbors to >= 0.095 mm first so 0.200/0.180 mm pairs fit wherever geometrically legal
                        se_necked_for_7628 = _enforce_pairwise_clearance_widths(
                            list(bb_7628_cand.segments) + se_only_segs,
                            list(bb_7628_cand.vias) + se_only_vias,
                            board,
                            xcfg,
                            locked_net_ids=set(bb_7628_cand.locked_net_ids),
                            width_step_mm=0.005,
                        )
                        se_necked_only = [s for s in se_necked_for_7628 if s.net_id not in bb_7628_cand.locked_net_ids]
                        chk_7628 = _BackboneCollisionChecker(
                            board,
                            xcfg,
                            extra_segments=se_necked_only,
                            extra_vias=se_only_vias,
                            exclude_net_ids=set(bb_7628_cand.locked_net_ids),
                        )
                        all_pairs_clean = True
                        for pr in bb_7628_cand.pairs.values():
                            if not all(
                                chk_7628.via_is_clean(
                                    v.pos,
                                    v.net_id,
                                    extra_vias=[ov for ov in bb_7628_cand.vias if ov is not v],
                                )[0]
                                for v in pr.vias
                            ):
                                all_pairs_clean = False
                                break
                            psegs = [s for s in pr.segments if s.net_id == pr.pos_net_id]
                            nsegs = [s for s in pr.segments if s.net_id == pr.neg_net_id]
                            if not (
                                chk_7628.segments_are_clean(psegs, partner_net_id=pr.neg_net_id)[0]
                                and chk_7628.segments_are_clean(nsegs, partner_net_id=pr.pos_net_id)[0]
                            ):
                                all_pairs_clean = False
                                break
                        if all_pairs_clean:
                            backbone_plan = bb_7628_cand
                            se_only_segs = se_necked_only
                        else:
                            # Hybrid per-pair upgrade: upgrade every clean pair (CK, DQSx) to 0.200/0.180 mm!
                            upgraded_segs: List[TraceSegment] = []
                            upgraded_vias: List[Via] = []
                            upgraded_cnt = 0
                            for pname, pr7 in bb_7628_cand.pairs.items():
                                pr3 = backbone_plan.pairs.get(pname)
                                other_diff_s = [
                                    s for k_p, pr_o in backbone_plan.pairs.items() if k_p != pname for s in pr_o.segments
                                ]
                                other_diff_v = [
                                    v for k_p, pr_o in backbone_plan.pairs.items() if k_p != pname for v in pr_o.vias
                                ]
                                chk_p = _BackboneCollisionChecker(
                                    board,
                                    xcfg,
                                    extra_segments=se_necked_only + other_diff_s,
                                    extra_vias=se_only_vias + other_diff_v,
                                    exclude_net_ids={pr7.pos_net_id, pr7.neg_net_id},
                                )
                                psegs = [s for s in pr7.segments if s.net_id == pr7.pos_net_id]
                                nsegs = [s for s in pr7.segments if s.net_id == pr7.neg_net_id]
                                v_ok = all(
                                    chk_p.via_is_clean(
                                        v.pos,
                                        v.net_id,
                                        extra_vias=[ov for ov in pr7.vias if ov is not v],
                                    )[0]
                                    for v in pr7.vias
                                )
                                if (
                                    v_ok
                                    and chk_p.segments_are_clean(psegs, partner_net_id=pr7.neg_net_id)[0]
                                    and chk_p.segments_are_clean(nsegs, partner_net_id=pr7.pos_net_id)[0]
                                ):
                                    backbone_plan.pairs[pname] = pr7
                                    upgraded_segs.extend(pr7.segments)
                                    upgraded_vias.extend(pr7.vias)
                                    upgraded_cnt += 1
                                elif pr3 is not None:
                                    upgraded_segs.extend(pr3.segments)
                                    upgraded_vias.extend(pr3.vias)
                            if upgraded_cnt > 0:
                                backbone_plan.segments = upgraded_segs
                                backbone_plan.vias = upgraded_vias
                                se_only_segs = se_necked_only
                    except Exception:
                        pass

                mm_dqs_targets, mm_ck_targets = _compute_minimax_diff_targets(
                    board,
                    se_only_segs,
                    se_only_vias,
                    cfg,
                    dqs_margin_mm=opts.dqs_margin_mm,
                    ck_margin_mm=eff_ck_margin,
                    post_accordion_midpoint=False,
                )
                if used_two_phase and p1_locked_dqs_targets:
                    mm_dqs_targets = dict(p1_locked_dqs_targets)
                backbone_plan = retune_coupled_diff_backbones(
                    board,
                    backbone_plan,
                    se_only_segs,
                    se_only_vias,
                    xcfg,
                    dqs_targets_mm=mm_dqs_targets or None,
                    ck_targets_mm=mm_ck_targets or None,
                    dqs_margin_mm=opts.dqs_margin_mm,
                    ck_margin_mm=eff_ck_margin,
                    phase_trim_tol_mm=0.018,
                )
                signal_segs = list(backbone_plan.segments) + se_only_segs
                signal_vias = list(backbone_plan.vias) + se_only_vias
                timings["stage_45b_diff_retune"] = time.perf_counter() - t_retune
                if opts.verbose:
                    print(
                        f"[XP-HYBRID] Stage 4.5B Coupled Diff Retune: "
                        f"DQS={backbone_plan.diagnostics.get('resolved_dqs_targets_mm')}, "
                        f"CK={backbone_plan.diagnostics.get('resolved_ck_targets_mm')}, "
                        f"intra_skew={backbone_plan.diagnostics.get('worst_intra_pair_skew_mm', 0.0):.4f}mm "
                        f"({timings['stage_45b_diff_retune']:.2f}s)",
                        flush=True,
                    )
            except Exception as exc:
                if opts.verbose:
                    print(
                        f"[XP-HYBRID] Stage 4.5B Coupled Diff Retune warning ({exc}); keeping initial backbones",
                        flush=True,
                    )

    signal_segs = _deduplicate_segments(signal_segs)
    signal_vias = _deduplicate_vias(signal_vias)
    timings["stage_45_post_optimize"] = time.perf_counter() - t0

    routed_net_ids = set(best_native.routed_net_ids) | locked_net_ids
    solution = RoutingSolution(
        routed_net_ids=routed_net_ids,
        segments=signal_segs,
        vias=signal_vias,
        pin_swaps=pin_swap_map,
        topologies=topologies,
    )

    # Step E3: Elastic 45° Dogleg Breathing + Vectorized Shared-Branch Accordions (zero-revert!)
    t0 = time.perf_counter()
    tuning_result: Optional[AccordionTuningResult] = None
    pitch_3w = 3.0 * xcfg.se_width_mm
    eff_max_amp = min(opts.max_accordion_amplitude_mm, round(11.5 * pitch_3w, 4))
    if not skip_tuning and opts.enable_accordions and solution.segments:
        pre_accordion_segs = list(solution.segments)
        via_keepouts = _build_via_keepouts_for_accordions(board, solution.vias, xcfg)

        if opts.enable_elastic_opt:
            # A policy that already expanded the clock gets a measured local
            # correction below. Avoid moving every neighbor in a second global LP.
            allow_guarded_step4 = bool(backbone_plan is None or use_diff_backbones)
            if (opts.enable_clock_recenter and isinstance(opts.backbone_extra_slack_mm, dict)
                    and opts.backbone_extra_slack_mm.get("CK_STEM", 0) > 0
                    and not opts.per_net_corridors and len(resolved_drams) >= 2):
                allow_guarded_step4 = False
            stage5_lock_ids = set(locked_net_ids)
            if used_two_phase and p1_tuned_byte_ids:
                # Preserve already-closed Phase-1 byte lanes unless a lane still exceeds 1.50 mm SK2
                from .accordion_tuner import measure_em_uncontrolled_sink_paths as _meas_sp5

                sp5 = _meas_sp5(board, solution.segments, solution.vias, cfg, via_delay_ps=0.0)
                for bl5 in board.ddr_groups.byte_lanes.values():
                    if bl5.dqs_pair is None:
                        continue
                    pp5 = sp5.get(bl5.dqs_pair.pos_net_id, {}).get(bl5.dram_ref)
                    if pp5 is None:
                        continue
                    l_dqs5 = pp5[1]
                    mems5 = [
                        nid for nid in list(bl5.dq_net_ids) + ([bl5.dm_net_id] if bl5.dm_net_id is not None else [])
                        if nid in p1_tuned_byte_ids
                    ]
                    if mems5 and max(
                        (abs(sp5[nid][bl5.dram_ref][1] - l_dqs5) for nid in mems5 if bl5.dram_ref in sp5.get(nid, {})),
                        default=99.0,
                    ) <= 1.50:
                        stage5_lock_ids.update(mems5)
            breathed_segs, tuning_result, breathe_rep = elastic_length_breathe_and_plow_accordions(
                board,
                solution.segments,
                solution.vias,
                config=cfg,
                xcfg=xcfg,
                locked_net_ids=stage5_lock_ids if stage5_lock_ids else None,
                max_amplitude_mm=eff_max_amp,
                breathe_rounds=opts.elastic_breathe_rounds,
                plow_rounds=opts.elastic_plow_rounds,
                allow_coupled_unit_shift=(backbone_plan is None),
                freeze_locked_nets=(backbone_plan is not None),
                auto_raise_coupled_targets=allow_guarded_step4,
                uncontrolled_via_length=True,
                em_calibrated=True,
                byte_clamp_mm=opts.byte_clamp_mm,
                acc_clamp_mm=eff_acc_clamp,
                keepouts=via_keepouts,
            )
            elastic_reports["breathe_plow"] = breathe_rep
            breathed_segs = _heal_broken_same_layer_micro_gaps(
                breathed_segs, solution.vias, board, xcfg, locked_net_ids=locked_net_ids
            )
            breathed_segs = maximize_safe_trace_widths(
                breathed_segs,
                solution.vias,
                board,
                xcfg,
                rounds=3,
                trace_clearance_mm=xcfg.min_clearance_mm + 0.006,
                via_clearance_mm=0.108,
                locked_net_ids=locked_net_ids if locked_net_ids else None,
                width_step_mm=0.005,
            )
            breathed_segs = _enforce_pairwise_clearance_widths(
                breathed_segs,
                solution.vias,
                board,
                xcfg,
                locked_net_ids=locked_net_ids,
                width_step_mm=0.005,
            )
            breathed_segs = _nudge_segments_clear_of_via_holes(
                breathed_segs,
                solution.vias,
                board,
                xcfg,
                locked_net_ids=locked_net_ids,
            )
            breathed_segs = _clamp_same_net_meander_widths(
                breathed_segs,
                min_e2e_mm=0.145,
                min_width_mm=max(0.090, xcfg.dram_neck_width_mm),
                locked_net_ids=locked_net_ids,
            )
            guarded_segs, reverted_cnt = _guard_accordions_against_drc(
                pre_accordion_segs,
                breathed_segs,
                solution.vias,
                board,
                xcfg,
                locked_net_ids=locked_net_ids,
            )

            # Pass-2 TRUE Minimax Midpoint Coupled Diff Retune — ALWAYS run after Stage 5A SE accordions,
            # verifying 0 collisions and strict worst-spec improvement (never overwrite with full-target SE pass!).
            if (
                backbone_plan is not None
                and not used_7628_escape_fallback
                and not used_two_phase
            ):
                try:
                    from .accordion_tuner import measure_em_uncontrolled_sink_paths as _meas_sp_p2
                    from .diff_pair_backbone import _BackboneCollisionChecker

                    def _lm_obj_key(segs_eval: Sequence[TraceSegment]) -> Tuple[float, float, float, float]:
                        sp_e = _meas_sp_p2(board, list(segs_eval), solution.vias, cfg, via_delay_ps=0.0)
                        w_sk2 = 0.0
                        for bl_e in board.ddr_groups.byte_lanes.values():
                            if bl_e.dqs_pair is None:
                                continue
                            pe = sp_e.get(bl_e.dqs_pair.pos_net_id, {}).get(bl_e.dram_ref)
                            ne = sp_e.get(bl_e.dqs_pair.neg_net_id, {}).get(bl_e.dram_ref)
                            if pe is None or ne is None:
                                continue
                            for nid_e in list(bl_e.dq_net_ids) + ([bl_e.dm_net_id] if bl_e.dm_net_id is not None else []):
                                if bl_e.dram_ref in sp_e.get(nid_e, {}):
                                    w_sk2 = max(w_sk2, abs(sp_e[nid_e][bl_e.dram_ref][1] - 0.5 * (pe[1] + ne[1])))
                        w_acc = 0.0
                        if board.ddr_groups.clock_pairs:
                            ck_e = board.ddr_groups.clock_pairs[0]
                            rst_e = set(board.ddr_groups.reset_net_ids)
                            acc_e = [nid_e for nid_e in board.ddr_groups.acc_net_ids if nid_e not in rst_e]
                            for dr_e in resolved_drams:
                                ce = sp_e.get(ck_e.pos_net_id, {}).get(dr_e)
                                cn = sp_e.get(ck_e.neg_net_id, {}).get(dr_e)
                                if ce is None or cn is None:
                                    continue
                                for nid_e in acc_e:
                                    if dr_e in sp_e.get(nid_e, {}):
                                        w_acc = max(w_acc, abs(sp_e[nid_e][dr_e][1] - 0.5 * (ce[1] + cn[1])))
                        return (max(0.0, w_sk2 - 1.65), max(0.0, w_acc - 20.0), w_sk2, w_acc)

                    pre_p2_key = _lm_obj_key(guarded_segs)
                    se_final1 = [s for s in guarded_segs if s.net_id not in locked_net_ids]
                    se_v_final1 = [v for v in solution.vias if v.net_id not in locked_net_ids]
                    dqs_mid, ck_mid = _compute_minimax_diff_targets(
                        board,
                        se_final1,
                        se_v_final1,
                        cfg,
                        dqs_margin_mm=opts.dqs_margin_mm,
                        ck_margin_mm=eff_ck_margin,
                        post_accordion_midpoint=True,
                    )
                    cand_bb2 = retune_coupled_diff_backbones(
                        board,
                        backbone_plan,
                        se_final1,
                        se_v_final1,
                        xcfg,
                        dqs_targets_mm=dqs_mid or None,
                        ck_targets_mm=ck_mid or None,
                        dqs_margin_mm=opts.dqs_margin_mm,
                        ck_margin_mm=eff_ck_margin,
                        phase_trim_tol_mm=0.018,
                    )
                    chk_p2 = _BackboneCollisionChecker(
                        board,
                        xcfg,
                        extra_segments=se_final1,
                        extra_vias=se_v_final1,
                        exclude_net_ids=locked_net_ids,
                    )
                    bb2_clean = True
                    for pr2 in cand_bb2.pairs.values():
                        ps2 = [s for s in pr2.segments if s.net_id == pr2.pos_net_id]
                        ns2 = [s for s in pr2.segments if s.net_id == pr2.neg_net_id]
                        if (
                            not chk_p2.segments_are_clean(ps2, partner_net_id=pr2.neg_net_id)[0]
                            or not chk_p2.segments_are_clean(ns2, partner_net_id=pr2.pos_net_id)[0]
                        ):
                            bb2_clean = False
                            break
                    if bb2_clean:
                        cand_p2_segs = list(cand_bb2.segments) + se_final1
                        cand_p2_key = _lm_obj_key(cand_p2_segs)
                        if cand_p2_key <= pre_p2_key:
                            backbone_plan = cand_bb2
                            guarded_segs = cand_p2_segs
                            if opts.verbose:
                                print(
                                    f"[XP-HYBRID] Pass-2 Midpoint Retune ACCEPTED: "
                                    f"SK2 {pre_p2_key[2]:.2f}->{cand_p2_key[2]:.2f}mm, "
                                    f"ACC {pre_p2_key[3]:.2f}->{cand_p2_key[3]:.2f}mm",
                                    flush=True,
                                )
                except Exception:
                    pass
            if opts.verbose:
                print(
                    f"[XP-HYBRID] Stage 5A Elastic Breathe+Plow: dogleg={breathe_rep.dogleg_extra_mm:.2f}mm, "
                    f"plowed_bays={breathe_rep.plowed_bays_opened}, accordions={breathe_rep.accordions_inserted}, "
                    f"reverted={reverted_cnt}, SK1={tuning_result.sk1_max_ps:.2f}ps, "
                    f"SK2={tuning_result.sk2_max_ps:.2f}ps, SK3={tuning_result.sk3_max_ps:.2f}ps "
                    f"({breathe_rep.runtime_s:.2f}s)",
                    flush=True,
                )
            solution.segments = _deduplicate_segments(guarded_segs)
        else:
            sk1_sol = (
                solution
                if backbone_plan is not None
                else _close_diff_pair_sk1_with_accordions(
                    board, solution, cfg, via_keepouts, max_amplitude_mm=eff_max_amp
                )
            )
            tuned_sol, tuning_result = tune_em_uncontrolled_via_accordions(
                board,
                sk1_sol,
                config=cfg,
                xp_config=xcfg,
                keepouts=via_keepouts,
                max_amplitude_mm=eff_max_amp,
                uncontrolled_via_length=True,
                em_calibrated=True,
                locked_net_ids=locked_net_ids if locked_net_ids else None,
                byte_clamp_mm=opts.byte_clamp_mm,
                acc_clamp_mm=eff_acc_clamp,
            )
            guarded_segs, reverted_cnt = _guard_accordions_against_drc(
                pre_accordion_segs,
                tuned_sol.segments,
                tuned_sol.vias,
                board,
                xcfg,
                locked_net_ids=locked_net_ids,
            )
            if opts.verbose and reverted_cnt:
                print(
                    f"[XP-HYBRID] Stage 5A DRC/G6 guard reverted {reverted_cnt} colliding accordion net(s)",
                    flush=True,
                )
            solution.segments = _deduplicate_segments(guarded_segs)
            solution.vias = _deduplicate_vias(tuned_sol.vias)

    # Step E4: Post-Tuning Isometric Multi-Tier Crosstalk Spreading (|ΔL_net| <= 0.05 mm)
    if (
        opts.enable_elastic_opt
        and opts.enable_lp_spread
        and opts.elastic_xtalk_rounds > 0
        and solution.segments
        and len(solution.segments) <= 4200
    ):
        try:
            pre_xtalk_segs = list(solution.segments)
            if is_7628:
                eff_xt_rounds = min(1, opts.elastic_xtalk_rounds)
            else:
                eff_xt_rounds = min(3, opts.elastic_xtalk_rounds) if len(solution.segments) > 3800 else opts.elastic_xtalk_rounds
            xtalk_segs, xtalk_rep = elastic_isometric_crosstalk_spread(
                board,
                solution.segments,
                solution.vias,
                xcfg=xcfg,
                rounds=eff_xt_rounds,
                max_length_drift_mm=0.05,
                lock_meanders=True,
                allow_coupled_unit_shift=(backbone_plan is None),
                freeze_locked_nets=(backbone_plan is not None),
                locked_net_ids=locked_net_ids if locked_net_ids else None,
                open_gnd_pockets=True,
                widen_after=True,
            )
            xtalk_segs = _heal_broken_same_layer_micro_gaps(
                xtalk_segs, solution.vias, board, xcfg, locked_net_ids=locked_net_ids
            )
            guarded_xtalk, xtalk_rev = _guard_lp_spread_connectivity(
                pre_xtalk_segs,
                xtalk_segs,
                board,
                min_clr_mm=xcfg.min_clearance_mm + 0.002,
                vias=solution.vias,
            )
            solution.segments = guarded_xtalk
            elastic_reports["isometric_xtalk"] = xtalk_rep
            if opts.verbose:
                print(
                    f"[XP-HYBRID] Stage 5A.2 Isometric Crosstalk Spread: "
                    f"max_drift={xtalk_rep.max_net_length_drift_mm:.4f}mm, "
                    f"cp_shifted={xtalk_rep.coupled_pairs_shifted}, gap_err={xtalk_rep.max_coupled_gap_err_mm:.5f}mm, "
                    f"rev={xtalk_rev} ({xtalk_rep.runtime_s:.2f}s)",
                    flush=True,
                )
        except Exception as exc:
            if opts.verbose:
                print(f"[XP-HYBRID] Stage 5A.2 Isometric Crosstalk Spread skipped ({exc})", flush=True)

    # Step E5: Symmetric Pair Clamp (necks BGA escapes first!) -> Hole Nudge -> Fine 0.005 mm Ladder -> Bevel -> Pad Pin
    if solution.segments:
        pre_necked_segs = _enforce_pairwise_clearance_widths(
            solution.segments,
            solution.vias,
            board,
            xcfg,
            locked_net_ids=locked_net_ids,
            width_step_mm=0.005,
        )
        nudged_segs = _nudge_segments_clear_of_via_holes(
            pre_necked_segs,
            solution.vias,
            board,
            xcfg,
            locked_net_ids=locked_net_ids,
        )
        nudged_segs = _nudge_segments_clear_of_foreign_pads(
            nudged_segs,
            solution.vias,
            board,
            xcfg,
            locked_net_ids=locked_net_ids,
        )
        subdiv_segs = _subdivide_necked_long_segments(
            nudged_segs,
            xcfg,
            board=board,
            locked_net_ids=locked_net_ids,
            chunk_mm=0.26,
        )
        widened_segs = maximize_safe_trace_widths(
            subdiv_segs,
            solution.vias,
            board,
            xcfg,
            rounds=3,
            trace_clearance_mm=xcfg.min_clearance_mm + 0.006,
            via_clearance_mm=0.108,
            locked_net_ids=locked_net_ids if locked_net_ids else None,
            width_step_mm=0.005,
        )
        sym_segs = _enforce_pairwise_clearance_widths(
            widened_segs,
            solution.vias,
            board,
            xcfg,
            locked_net_ids=locked_net_ids,
            width_step_mm=0.005,
        )
        meander_safe_segs = _clamp_same_net_meander_widths(
            sym_segs,
            min_e2e_mm=0.145,
            min_width_mm=max(0.090, xcfg.dram_neck_width_mm),
            locked_net_ids=locked_net_ids,
        )
        beveled_segs = _collapse_degenerate_micro_segments(
            meander_safe_segs,
            solution.vias,
            board,
            locked_net_ids=locked_net_ids,
        )
        for _ in range(3):
            beveled_segs = _bevel_residual_right_angle_bends(
                beveled_segs,
                solution.vias,
                board,
                xcfg,
                locked_net_ids=locked_net_ids,
            )
        snapped_segs = _pin_terminal_endpoints_to_pads(
            beveled_segs,
            board,
            locked_net_ids=locked_net_ids,
        )
        snapped_segs = _prune_dangling_outer_stubs(
            snapped_segs,
            solution.vias,
            board,
            locked_net_ids=locked_net_ids,
        )
        snapped_segs = _collapse_degenerate_micro_segments(
            snapped_segs,
            solution.vias,
            board,
            locked_net_ids=locked_net_ids,
        )
        for _ in range(3):
            snapped_segs = _bevel_residual_right_angle_bends(
                snapped_segs,
                solution.vias,
                board,
                xcfg,
                locked_net_ids=locked_net_ids,
            )
        final_safe_segs = _enforce_pairwise_clearance_widths(
            snapped_segs,
            solution.vias,
            board,
            xcfg,
            locked_net_ids=locked_net_ids,
            width_step_mm=0.005,
        )
        final_safe_segs, solution.vias = _center_offgrid_bga_vias(
            board,
            final_safe_segs,
            solution.vias,
            xcfg,
            locked_net_ids=locked_net_ids,
        )
        final_safe_segs = _collapse_degenerate_micro_segments(
            final_safe_segs,
            solution.vias,
            board,
            min_len_mm=0.026,
            locked_net_ids=locked_net_ids,
        )
        final_safe_segs = _pin_terminal_endpoints_to_pads(
            final_safe_segs,
            board,
            locked_net_ids=locked_net_ids,
        )
        final_safe_segs = _subdivide_necked_long_segments(
            final_safe_segs,
            xcfg,
            board=board,
            locked_net_ids=locked_net_ids,
            chunk_mm=0.26,
        )
        final_safe_segs = _nudge_segments_clear_of_via_holes(
            final_safe_segs,
            solution.vias,
            board,
            xcfg,
            locked_net_ids=locked_net_ids,
        )
        final_safe_segs = _nudge_segments_clear_of_foreign_pads(
            final_safe_segs,
            solution.vias,
            board,
            xcfg,
            locked_net_ids=locked_net_ids,
        )
        final_safe_segs = _enforce_pairwise_clearance_widths(
            final_safe_segs,
            solution.vias,
            board,
            xcfg,
            locked_net_ids=locked_net_ids,
            width_step_mm=0.005,
        )
        if is_7628 and locked_net_ids:
            final_safe_segs = _widen_7628_coupled_diff_in_place(
                final_safe_segs,
                solution.vias,
                board,
                xcfg,
                locked_net_ids,
            )
        solution.segments = _deduplicate_segments(final_safe_segs)
        solution.vias = _deduplicate_vias(solution.vias)

    timings["stage_5a_accordions"] = time.perf_counter() - t0

    if not skip_tuning and opts.enable_accordions and not is_2l_board:
        t0 = time.perf_counter()
        if opts.repair_crossings and best_native is not None and best_native.conflict_count:
            solution.segments = repair_crossings(
                board, solution.segments, solution.vias, xcfg, locked=locked_net_ids,
            )
        solution.segments, solution.vias = repair_clearance(
            board, solution.segments, solution.vias, xcfg, locked=locked_net_ids,
        )
        solution.segments = trim_sink_lengths(
            board, solution.segments, solution.vias, cfg,
            byte_limit_mm=opts.trim_byte_limit_mm, command_limit_mm=opts.trim_command_limit_mm,
            pair_limit_mm=opts.trim_pair_limit_mm, byte_limit_ps=opts.trim_byte_limit_ps,
            pair_limit_ps=opts.trim_pair_limit_ps, command_limit_ps=opts.trim_command_limit_ps,
            min_coupled_pct=opts.trim_min_coupled_pct,
        )
        if opts.enable_clock_recenter and len(resolved_drams) >= 2 and not opts.per_net_corridors:
            solution.segments = trim_sink_lengths(
                board, solution.segments, solution.vias, cfg,
                command_limit_mm=opts.trim_command_limit_mm, command_limit_ps=opts.trim_command_limit_ps,
                pair_limit_mm=opts.trim_pair_limit_mm, pair_limit_ps=opts.trim_pair_limit_ps,
                min_coupled_pct=opts.trim_min_coupled_pct, commands_only=True, rounds=16,
            )
            solution.segments = recenter_clock(
                board, solution.segments, solution.vias, cfg,
                command_limit_mm=opts.trim_command_limit_mm, command_limit_ps=opts.trim_command_limit_ps,
                pair_limit_mm=opts.trim_pair_limit_mm, pair_limit_ps=opts.trim_pair_limit_ps,
                min_coupled_pct=opts.trim_min_coupled_pct,
            )
        if not opts.per_net_corridors and len(cfg.stackup.signal_layers) == 2:
            solution.segments, solution.vias = repair_bridges(
                board, solution.segments, solution.vias, cfg,
                byte_limit_mm=opts.trim_byte_limit_mm, byte_limit_ps=opts.trim_byte_limit_ps,
            )
        timings["stage_5a_sink_trim"] = time.perf_counter() - t0

    # Step E6 (Stage 5B): Dense 0.15 mm-Lattice + Polar-Rescue Inner-Plane-Safe GND Stitching Vias
    # Automatically skipped on 2-layer boards with 0 GND reference planes (zero floating GND vias!).
    t0 = time.perf_counter()
    gnd_stitch_added = 0
    if opts.enable_gnd_stitching and not is_2l_board:
        gnd_stitch_added = add_ground_stitches(board, solution, xcfg, locked_net_ids)
    timings["stage_5b_gnd_stitch"] = time.perf_counter() - t0

    # Stitching may narrow an entire trace for clearance at one point.
    # Restore controlled impedance on the clear sections after adding vias.
    if opts.trim_min_se_pct and not is_2l_board:
        t0 = time.perf_counter()
        solution.segments = adjust_se_widths(
            board, solution.segments, solution.vias, cfg, target_pct=opts.trim_min_se_pct, fine=True,
        )
        timings["stage_5c_impedance"] = time.perf_counter() - t0

    # Stage 6A: Lossless KiCad 10 Write-Back & Inner-Plane Fill Persistence
    t0 = time.perf_counter()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_kicad_pcb(in_path, out_path, solution=solution)
    _sync_kicad_project_file(in_path, out_path)
    if opts.persist_filled_planes:
        save_filled_planes(out_path, kicad_cli=opts.kicad_cli)
    timings["stage_6a_write_planes"] = time.perf_counter() - t0

    # Stage 6B: Dual-DRC Gate (As-Saved & Refilled + Sink Paths), HS Audit & Dual/Split Renders
    t0 = time.perf_counter()
    drc_report: Optional[DRCReport] = None
    dual_drc_report: Optional[DualDrcReport] = None
    if opts.run_drc:
        drc_report, dual_drc_report = check_connected_dual_drc(
            out_path,
            kicad_cli=opts.kicad_cli,
            mode=topo,
            config=cfg,
            strict=opts.strict_dual_drc,
        )

    audit_report = audit_kicad_pcb(out_path, cfg)
    rendered_views: Dict[str, Path] = {}
    if opts.render_dir is not None:
        rendered_views = render_board_views(
            out_path,
            opts.render_dir,
            prefix=opts.render_prefix or out_path.stem,
            zoom=opts.render_zoom,
            kicad_cli=opts.kicad_cli,
        )
    timings["stage_6b_verify"] = time.perf_counter() - t0

    non_obtuse, total_bends = count_non_obtuse_bends(solution.segments)
    ddr_net_set = set(board.ddr_groups.all_ddr_net_ids)
    ddr_vias = [v for v in solution.vias if v.net_id in ddr_net_set]
    bl_net_set = {
        nid
        for bl in board.ddr_groups.byte_lanes.values()
        for nid in bl.all_net_ids
    }
    bl_via_counts: Dict[int, int] = {nid: 0 for nid in bl_net_set}
    for v in ddr_vias:
        if v.net_id in bl_via_counts:
            bl_via_counts[v.net_id] += 1
    max_bl_vias = max(bl_via_counts.values(), default=0)

    total_runtime = time.perf_counter() - t_start
    if opts.verbose:
        drc_str = (
            f"DRC err={drc_report.error_count} unc={drc_report.unconnected_count}"
            if drc_report is not None
            else "DRC skipped"
        )
        dual_str = (
            f"dualDRC=PASS({dual_drc_report.measured_sink_paths}/{dual_drc_report.expected_sink_paths})"
            if dual_drc_report is not None and dual_drc_report.passed
            else "dualDRC=FAIL/SKIP"
        )
        print(
            f"[XP-HYBRID] DONE in {total_runtime:.2f}s | {len(routed_net_ids)}/{len(ddr_net_set)} nets | "
            f"DDR vias={len(ddr_vias)} (max BL={max_bl_vias}, +{gnd_stitch_added} GND stitch) | "
            f"bends bad={non_obtuse}/{total_bends} | {drc_str} | {dual_str}",
            flush=True,
        )

    return XPPipelineResult(
        input_pcb=in_path,
        output_pcb=out_path,
        topology_mode=topo,
        stackup_preset=cfg.stackup.preset,
        runtime_s=total_runtime,
        stage_timings_s=timings,
        escape_result=esc,
        sketch_plan=sketch,
        solution=solution,
        audit_report=audit_report,
        native_result=best_native,
        tuning_result=tuning_result,
        drc_report=drc_report,
        dual_drc_report=dual_drc_report,
        rendered_views=rendered_views,
        routed_net_count=len(routed_net_ids),
        total_net_count=len(ddr_net_set),
        non_obtuse_bends=non_obtuse,
        total_bends=total_bends,
        total_ddr_vias=len(ddr_vias),
        max_byte_lane_vias=max_bl_vias,
        gnd_stitching_vias_added=gnd_stitch_added,
        cap_warnings=cap_warnings,
        backbone_plan=backbone_plan,
        elastic_reports=elastic_reports,
    )


def _extract_pin_swaps_between_boards(
    unrouted_board: BoardModel,
    routed_board: BoardModel,
) -> PinSwapMap:
    """Recover exact ``PinSwapMap`` by diffing pad net assignments between unrouted & routed boards."""
    swaps: Dict[Tuple[str, str], Tuple[int, str]] = {}
    for ref, fp_r in routed_board.footprints.items():
        fp_u = unrouted_board.footprints.get(ref)
        if fp_u is None:
            continue
        u_by_num = {p.number: p for p in fp_u.pads}
        for pr in fp_r.pads:
            pu = u_by_num.get(pr.number)
            if pu is not None and pu.net_id != pr.net_id:
                nname = (
                    unrouted_board.nets[pr.net_id].name
                    if pr.net_id in unrouted_board.nets
                    else pr.net_name
                )
                swaps[(ref, pr.number)] = (pr.net_id, nname)
    return PinSwapMap(pad_net_swaps=swaps)


def tune_routed_pcb_inplace(
    unrouted_pcb: Union[str, Path],
    routed_pcb: Union[str, Path],
    output_pcb: Union[str, Path],
    config: Optional[RouterConfig] = None,
    options: Optional[XPPipelineOptions] = None,
    *,
    render_prefix: Optional[str] = None,
) -> XPPipelineResult:
    """Fast (< 25s) Stage 4.5 + Stage 5 + Stage 6 Elastic & 2D-EM tuning pass on an already-routed PCB."""
    t_start = time.perf_counter()
    in_unrouted = Path(unrouted_pcb)
    in_routed = Path(routed_pcb)
    out_path = Path(output_pcb)
    opts = options if options is not None else XPPipelineOptions()
    timings: Dict[str, float] = {}
    elastic_reports: Dict[str, ElasticOptimizationReport] = {}

    t0 = time.perf_counter()
    if config is not None:
        cfg = config.model_copy(deep=True)
        unrouted_board = read_kicad_pcb(in_unrouted, cfg)
    else:
        unrouted_board = read_kicad_pcb(in_unrouted)
        cfg = build_preset_config(_detect_stackup_preset_from_board(unrouted_board))  # type: ignore[arg-type]
    is_2l_board = _is_planeless_2l_board(unrouted_board, cfg)
    _sync_topology_refs_on_config(unrouted_board, cfg)
    routed_board = read_kicad_pcb(in_routed, cfg)
    pin_swap_map = _extract_pin_swaps_between_boards(unrouted_board, routed_board)
    clean_board = (
        apply_pin_swaps_to_board(unrouted_board, pin_swap_map)
        if pin_swap_map.pad_net_swaps
        else unrouted_board
    )
    xcfg = XPConfig.from_router_config(cfg)
    pitch_3w_tune = 3.0 * xcfg.se_width_mm
    eff_max_amp_tune = min(opts.max_accordion_amplitude_mm, round(10.5 * pitch_3w_tune, 4))
    topo = cfg.topology.addr_cmd_ctrl_clock.mode
    is_7628 = "7628" in cfg.stackup.preset
    eff_acc_clamp = opts.acc_clamp_mm if opts.acc_clamp_mm is not None else (1.10 if is_7628 else 0.85)
    cap_warnings = list(analyze_channel_capacity(clean_board, cfg).warnings)

    ddr_net_set = set(clean_board.ddr_groups.all_ddr_net_ids)
    diff_net_ids: Set[int] = set()
    for ck in clean_board.ddr_groups.clock_pairs:
        diff_net_ids.update((ck.pos_net_id, ck.neg_net_id))
    for bl in clean_board.ddr_groups.byte_lanes.values():
        if bl.dqs_pair is not None:
            diff_net_ids.update((bl.dqs_pair.pos_net_id, bl.dqs_pair.neg_net_id))

    signal_segs = _deduplicate_segments(
        [s for s in routed_board.segments if s.net_id in ddr_net_set]
    )
    signal_vias = _deduplicate_vias(
        [v for v in routed_board.vias if v.net_id in ddr_net_set]
    )
    routed_net_ids = {s.net_id for s in signal_segs} & ddr_net_set
    topologies = synthesize_topologies(clean_board, clean_board.ddr_groups, cfg)
    timings["stage_0_load"] = time.perf_counter() - t0

    if opts.verbose:
        print(
            f"[XP-TUNE] Loaded {in_routed.name}: {len(routed_net_ids)}/{len(ddr_net_set)} DDR nets, "
            f"segs={len(signal_segs)}, vias={len(signal_vias)}, swaps={len(pin_swap_map.pad_net_swaps)}, "
            f"topo={topo}, stackup={cfg.stackup.preset}",
            flush=True,
        )

    # Stage 4.5: Pre-tuning channel opening & width restoration (merge subdivided colinear runs first!)
    t0 = time.perf_counter()
    if signal_segs:
        signal_segs = maximize_safe_trace_widths(
            signal_segs,
            signal_vias,
            clean_board,
            xcfg,
            rounds=1,
            trace_clearance_mm=xcfg.min_clearance_mm + 0.005,
            via_clearance_mm=0.106,
            locked_net_ids=diff_net_ids,
            width_step_mm=0.005,
            merge_colinear=True,
        )
        signal_segs = _pin_terminal_endpoints_to_pads(signal_segs, clean_board, locked_net_ids=diff_net_ids)
    if opts.enable_lp_spread and signal_segs:
        if opts.enable_elastic_opt and opts.elastic_tauten_rounds > 0 and len(signal_segs) <= 3200:
            try:
                pre_taut = list(signal_segs)
                taut_segs, _taut_vias, taut_rep = elastic_tauten_and_open_channels(
                    clean_board,
                    signal_segs,
                    signal_vias,
                    xcfg=xcfg,
                    rounds=opts.elastic_tauten_rounds,
                    k_taut=0.20,
                    allow_coupled_unit_shift=True,
                    freeze_locked_nets=False,
                    locked_net_ids=diff_net_ids,
                    allow_via_slide=False,
                    open_gnd_pockets=True,
                    widen_after=True,
                )
                guarded_taut, _rev_t = _guard_lp_spread_connectivity(
                    pre_taut,
                    taut_segs,
                    clean_board,
                    min_clr_mm=xcfg.min_clearance_mm + 0.002,
                    vias=signal_vias,
                )
                signal_segs = guarded_taut
                elastic_reports["tauten"] = taut_rep
            except Exception:
                pass
        elif not opts.enable_elastic_opt:
            try:
                pre_lp_segs = list(signal_segs)
                lp_segs = lp_channel_spread_and_pretune(
                    clean_board,
                    signal_segs,
                    signal_vias,
                    xcfg,
                    lock_diff_pairs=True,
                    pretune_timing=True,
                    widen_after=True,
                )
                signal_segs, _ = _guard_lp_spread_connectivity(
                    pre_lp_segs,
                    lp_segs,
                    clean_board,
                    min_clr_mm=xcfg.min_clearance_mm + 0.003,
                    vias=signal_vias,
                )
            except Exception:
                pass
    signal_segs = maximize_safe_trace_widths(
        signal_segs,
        signal_vias,
        clean_board,
        xcfg,
        rounds=3,
        trace_clearance_mm=xcfg.min_clearance_mm + 0.005,
        via_clearance_mm=0.106,
        locked_net_ids=diff_net_ids,
        width_step_mm=0.005,
    )
    signal_segs = _enforce_pairwise_clearance_widths(
        signal_segs, signal_vias, clean_board, xcfg, locked_net_ids=diff_net_ids, width_step_mm=0.005
    )
    signal_segs = _deduplicate_segments(signal_segs)
    timings["stage_45_lp_spread"] = time.perf_counter() - t0

    solution = RoutingSolution(
        routed_net_ids=routed_net_ids,
        segments=signal_segs,
        vias=signal_vias,
        pin_swaps=pin_swap_map,
        topologies=topologies,
    )

    # Stage 5A: Elastic breathing + neighbor-plowing accordions + isometric crosstalk spread
    t0 = time.perf_counter()
    tuning_result: Optional[AccordionTuningResult] = None
    if opts.enable_accordions and solution.segments:
        pre_accordion_segs = list(solution.segments)
        via_keepouts = _build_via_keepouts_for_accordions(clean_board, solution.vias, xcfg)
        if opts.enable_elastic_opt:
            breathed_segs, tuning_result, breathe_rep = elastic_length_breathe_and_plow_accordions(
                clean_board,
                solution.segments,
                solution.vias,
                config=cfg,
                xcfg=xcfg,
                locked_net_ids=diff_net_ids,
                max_amplitude_mm=eff_max_amp_tune,
                breathe_rounds=opts.elastic_breathe_rounds,
                plow_rounds=opts.elastic_plow_rounds,
                allow_coupled_unit_shift=True,
                freeze_locked_nets=False,
                uncontrolled_via_length=True,
                em_calibrated=True,
                byte_clamp_mm=opts.byte_clamp_mm,
                acc_clamp_mm=eff_acc_clamp,
                keepouts=via_keepouts,
            )
            elastic_reports["breathe_plow"] = breathe_rep
            rem_t = breathe_rep.remaining_deficits or {}
            if rem_t.get("dqs_target_raise_needed_mm") or rem_t.get("ck_target_raise_needed_mm"):
                try:
                    raised_t, ach_t = raise_coupled_diff_targets_with_plow(
                        clean_board,
                        breathed_segs,
                        solution.vias,
                        config=cfg,
                        xcfg=xcfg,
                        max_amplitude_mm=opts.max_accordion_amplitude_mm,
                        plow_rounds=3,
                        plow_step_mm=0.75,
                        byte_clamp_mm=opts.byte_clamp_mm,
                        acc_clamp_mm=eff_acc_clamp,
                        keepouts=via_keepouts,
                    )
                    if ach_t:
                        breathed_segs, tuning_result, breathe_rep2 = elastic_length_breathe_and_plow_accordions(
                            clean_board,
                            raised_t,
                            solution.vias,
                            config=cfg,
                            xcfg=xcfg,
                            locked_net_ids=diff_net_ids,
                            max_amplitude_mm=opts.max_accordion_amplitude_mm,
                            breathe_rounds=1,
                            plow_rounds=max(2, opts.elastic_plow_rounds),
                            allow_coupled_unit_shift=True,
                            freeze_locked_nets=False,
                            uncontrolled_via_length=True,
                            em_calibrated=True,
                            byte_clamp_mm=opts.byte_clamp_mm,
                            acc_clamp_mm=eff_acc_clamp,
                            keepouts=via_keepouts,
                        )
                        elastic_reports["breathe_plow_pass2"] = breathe_rep2
                except Exception:
                    pass
            breathed_segs = maximize_safe_trace_widths(
                breathed_segs,
                solution.vias,
                clean_board,
                xcfg,
                rounds=3,
                trace_clearance_mm=xcfg.min_clearance_mm + 0.006,
                via_clearance_mm=0.108,
                locked_net_ids=diff_net_ids,
                width_step_mm=0.005,
            )
            breathed_segs = _enforce_pairwise_clearance_widths(
                breathed_segs, solution.vias, clean_board, xcfg, locked_net_ids=diff_net_ids, width_step_mm=0.005
            )
            breathed_segs = _clamp_same_net_meander_widths(
                breathed_segs, min_e2e_mm=0.155, min_width_mm=max(0.090, xcfg.dram_neck_width_mm), locked_net_ids=diff_net_ids
            )
            guarded_segs, _ = _guard_accordions_against_drc(
                pre_accordion_segs, breathed_segs, solution.vias, clean_board, xcfg, locked_net_ids=diff_net_ids
            )
            solution.segments = _deduplicate_segments(guarded_segs)
        else:
            sk1_sol = _close_diff_pair_sk1_with_accordions(
                clean_board, solution, cfg, via_keepouts, max_amplitude_mm=opts.max_accordion_amplitude_mm
            )
            tuned_sol, tuning_result = tune_xp_accordions(
                clean_board,
                sk1_sol,
                cfg,
                xp_config=xcfg,
                keepouts=via_keepouts,
                accordion_bays=(),
                max_amplitude_mm=opts.max_accordion_amplitude_mm,
            )
            guarded_segs, _ = _guard_accordions_against_drc(
                pre_accordion_segs, tuned_sol.segments, tuned_sol.vias, clean_board, xcfg
            )
            solution.segments = _deduplicate_segments(guarded_segs)
            solution.vias = _deduplicate_vias(tuned_sol.vias)

    if opts.enable_elastic_opt and opts.enable_lp_spread and opts.elastic_xtalk_rounds > 0 and solution.segments and len(solution.segments) <= 3200:
        try:
            pre_xt = list(solution.segments)
            eff_xt_r = min(2, opts.elastic_xtalk_rounds) if len(solution.segments) > 2200 else opts.elastic_xtalk_rounds
            xt_segs, xt_rep = elastic_isometric_crosstalk_spread(
                clean_board,
                solution.segments,
                solution.vias,
                xcfg=xcfg,
                rounds=eff_xt_r,
                max_length_drift_mm=0.05,
                lock_meanders=True,
                allow_coupled_unit_shift=True,
                freeze_locked_nets=False,
                locked_net_ids=diff_net_ids,
                open_gnd_pockets=True,
                widen_after=True,
            )
            xt_segs = _heal_broken_same_layer_micro_gaps(
                xt_segs, solution.vias, clean_board, xcfg, locked_net_ids=diff_net_ids
            )
            solution.segments, _ = _guard_lp_spread_connectivity(
                pre_xt,
                xt_segs,
                clean_board,
                min_clr_mm=xcfg.min_clearance_mm + 0.002,
                vias=solution.vias,
            )
            elastic_reports["isometric_xtalk"] = xt_rep
        except Exception:
            pass

    if solution.segments:
        pre_necked_segs = _enforce_pairwise_clearance_widths(
            solution.segments, solution.vias, clean_board, xcfg, locked_net_ids=diff_net_ids, width_step_mm=0.005
        )
        nudged_segs = _nudge_segments_clear_of_via_holes(
            pre_necked_segs, solution.vias, clean_board, xcfg, locked_net_ids=diff_net_ids
        )
        eff_nudge_locked = diff_net_ids if len(cfg.stackup.signal_layers) == 2 else set()
        nudged_segs = _nudge_segments_clear_of_foreign_pads(
            nudged_segs, solution.vias, clean_board, xcfg, locked_net_ids=eff_nudge_locked
        )
        subdiv_segs = _subdivide_necked_long_segments(
            nudged_segs,
            xcfg,
            board=clean_board,
            locked_net_ids=diff_net_ids,
            chunk_mm=0.26,
        )
        widened_segs = maximize_safe_trace_widths(
            subdiv_segs,
            solution.vias,
            clean_board,
            xcfg,
            rounds=3,
            trace_clearance_mm=xcfg.min_clearance_mm + 0.006,
            via_clearance_mm=0.108,
            locked_net_ids=diff_net_ids,
            width_step_mm=0.005,
        )
        sym_segs = _enforce_pairwise_clearance_widths(
            widened_segs, solution.vias, clean_board, xcfg, locked_net_ids=diff_net_ids, width_step_mm=0.005
        )
        meander_safe = _clamp_same_net_meander_widths(
            sym_segs, min_e2e_mm=0.145, min_width_mm=max(0.090, xcfg.dram_neck_width_mm), locked_net_ids=diff_net_ids
        )
        beveled_segs = _collapse_degenerate_micro_segments(
            meander_safe, solution.vias, clean_board, locked_net_ids=diff_net_ids
        )
        for _ in range(3):
            beveled_segs = _bevel_residual_right_angle_bends(
                beveled_segs, solution.vias, clean_board, xcfg, locked_net_ids=diff_net_ids
            )
        snapped_segs = _pin_terminal_endpoints_to_pads(beveled_segs, clean_board, locked_net_ids=diff_net_ids)
        snapped_segs = _prune_dangling_outer_stubs(
            snapped_segs, solution.vias, clean_board, locked_net_ids=diff_net_ids
        )
        snapped_segs = _collapse_degenerate_micro_segments(
            snapped_segs, solution.vias, clean_board, locked_net_ids=diff_net_ids
        )
        for _ in range(3):
            snapped_segs = _bevel_residual_right_angle_bends(
                snapped_segs, solution.vias, clean_board, xcfg, locked_net_ids=diff_net_ids
            )
        final_safe = _enforce_pairwise_clearance_widths(
            snapped_segs, solution.vias, clean_board, xcfg, locked_net_ids=diff_net_ids, width_step_mm=0.005
        )
        if is_7628 and diff_net_ids:
            final_safe = _widen_7628_coupled_diff_in_place(
                final_safe,
                solution.vias,
                clean_board,
                xcfg,
                diff_net_ids,
            )
        solution.segments = _deduplicate_segments(final_safe)
    timings["stage_5a_accordions"] = time.perf_counter() - t0

    if opts.enable_accordions and not is_2l_board:
        t0 = time.perf_counter()
        solution.segments, solution.vias = repair_clearance(
            clean_board, solution.segments, solution.vias, xcfg, locked=diff_net_ids,
        )
        solution.segments = trim_sink_lengths(
            clean_board, solution.segments, solution.vias, cfg,
            byte_limit_mm=opts.trim_byte_limit_mm, command_limit_mm=opts.trim_command_limit_mm,
            pair_limit_mm=opts.trim_pair_limit_mm, byte_limit_ps=opts.trim_byte_limit_ps,
            pair_limit_ps=opts.trim_pair_limit_ps, command_limit_ps=opts.trim_command_limit_ps,
            min_coupled_pct=opts.trim_min_coupled_pct,
        )
        timings["stage_5a_sink_trim"] = time.perf_counter() - t0

    # Stage 5B: Clean inner-plane-safe GND stitching vias (skipped on 2-layer planeless boards)
    t0 = time.perf_counter()
    gnd_stitch_added = 0
    if opts.enable_gnd_stitching and (not is_2l_board) and solution.vias:
        gnd_nid = _find_gnd_net_id(clean_board)
        if gnd_nid is not None:
            bounds_hint = clean_board.outline.bounds if clean_board.outline is not None else None
            plane_lyrs = _board_plane_layers(clean_board)
            inner_segs = [s for s in clean_board.segments if s.layer in plane_lyrs]
            cand_stitch = place_gnd_stitching_vias(
                solution.vias,
                list(clean_board.segments) + list(solution.segments),
                xcfg,
                gnd_net_id=gnd_nid,
                max_dist_mm=min(1.48, xcfg.stitching_max_dist_mm),
                bounds_hint=bounds_hint,
                board=clean_board,
                existing_vias=list(clean_board.vias) + list(solution.vias),
                inner_segments=inner_segs,
                lattice_step_mm=0.15,
            )
            clean_stitch = _filter_clean_stitching_vias(
                cand_stitch, clean_board, solution.segments, solution.vias, xcfg
            )
            clean_stitch = _rescue_uncovered_signal_vias_gnd_stitch(
                clean_board,
                solution.segments,
                solution.vias,
                clean_stitch,
                xcfg,
                gnd_net_id=gnd_nid,
                max_dist_mm=min(1.496, xcfg.stitching_max_dist_mm),
                locked_net_ids=diff_net_ids,
            )
            gnd_stitch_added = len(clean_stitch)
            if clean_stitch:
                solution.vias = list(solution.vias) + clean_stitch
                solution.segments = _deduplicate_segments(
                    _enforce_pairwise_clearance_widths(
                        solution.segments,
                        solution.vias,
                        clean_board,
                        xcfg,
                        locked_net_ids=diff_net_ids,
                        width_step_mm=0.005,
                    )
                )
    timings["stage_5b_gnd_stitch"] = time.perf_counter() - t0

    # Stage 6: Write KiCad 10 PCB + filled planes + dual-DRC + audit + dual/split renders
    t0 = time.perf_counter()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_kicad_pcb(in_unrouted, out_path, solution=solution)
    _sync_kicad_project_file(in_unrouted, out_path)
    if opts.persist_filled_planes:
        save_filled_planes(out_path, kicad_cli=opts.kicad_cli)
    timings["stage_6a_write_planes"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    drc_report: Optional[DRCReport] = None
    dual_drc_report: Optional[DualDrcReport] = None
    if opts.run_drc:
        drc_report, dual_drc_report = check_connected_dual_drc(
            out_path,
            kicad_cli=opts.kicad_cli,
            mode=topo,
            config=cfg,
            strict=opts.strict_dual_drc,
        )

    audit_report = audit_kicad_pcb(out_path, cfg)
    rendered_views: Dict[str, Path] = {}
    if opts.render_dir is not None:
        rendered_views = render_board_views(
            out_path,
            opts.render_dir,
            prefix=render_prefix or opts.render_prefix or out_path.stem,
            zoom=opts.render_zoom,
            kicad_cli=opts.kicad_cli,
        )
    timings["stage_6b_verify"] = time.perf_counter() - t0

    non_obtuse, total_bends = count_non_obtuse_bends(solution.segments)
    ddr_vias = [v for v in solution.vias if v.net_id in ddr_net_set]
    bl_net_set = {
        nid
        for bl in clean_board.ddr_groups.byte_lanes.values()
        for nid in bl.all_net_ids
    }
    bl_via_counts: Dict[int, int] = {nid: 0 for nid in bl_net_set}
    for v in ddr_vias:
        if v.net_id in bl_via_counts:
            bl_via_counts[v.net_id] += 1
    max_bl_vias = max(bl_via_counts.values(), default=0)

    total_runtime = time.perf_counter() - t_start
    if opts.verbose:
        drc_str = (
            f"DRC err={drc_report.error_count} unc={drc_report.unconnected_count}"
            if drc_report is not None
            else "DRC skipped"
        )
        dual_str = (
            f"dualDRC=PASS({dual_drc_report.measured_sink_paths}/{dual_drc_report.expected_sink_paths})"
            if dual_drc_report is not None and dual_drc_report.passed
            else "dualDRC=FAIL/SKIP"
        )
        print(
            f"[XP-TUNE] DONE in {total_runtime:.2f}s | {len(routed_net_ids)}/{len(ddr_net_set)} nets | "
            f"DDR vias={len(ddr_vias)} (max BL={max_bl_vias}, +{gnd_stitch_added} GND stitch) | "
            f"bends bad={non_obtuse}/{total_bends} | {drc_str} | {dual_str}",
            flush=True,
        )

    return XPPipelineResult(
        input_pcb=in_routed,
        output_pcb=out_path,
        topology_mode=topo,
        stackup_preset=cfg.stackup.preset,
        runtime_s=total_runtime,
        stage_timings_s=timings,
        escape_result=None,
        sketch_plan=None,
        solution=solution,
        audit_report=audit_report,
        native_result=None,
        tuning_result=tuning_result,
        drc_report=drc_report,
        dual_drc_report=dual_drc_report,
        rendered_views=rendered_views,
        routed_net_count=len(routed_net_ids),
        total_net_count=len(ddr_net_set),
        non_obtuse_bends=non_obtuse,
        total_bends=total_bends,
        total_ddr_vias=len(ddr_vias),
        max_byte_lane_vias=max_bl_vias,
        gnd_stitching_vias_added=gnd_stitch_added,
        cap_warnings=cap_warnings,
        backbone_plan=None,
        elastic_reports=elastic_reports,
    )
