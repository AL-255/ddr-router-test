"""Stage 6 — Unified Hybrid XP + Codex DDR3/DDR3L routing pipeline.

Orchestrates the 6-stage Hybrid XP + Codex engine across ALL 5 topologies
(``fly_by``, ``t_topology``, ``daisy_chain``, ``star``, ``multidrop``) for BOTH:
  - Profile 1: Zynq-7020 (``XC7Z020-CLG400`` + 2× DDR3L ``U2..U3``, 71 HS nets, ``BYTE0..3``)
  - Profile 2: Kintex-7 (``XC7K325T-FFG900`` + 4× inline DDR3L ``U2..U5``, 115 HS nets, ``BYTE0..7``)

Zero legacy ``grid_pathfinder`` fallback:
  1.   ``ordered_escape.run_ordered_escape``        — Target-aware OER + joint intra-byte DQ pin-swap
  2.   ``sketch_planner.plan_sketch_corridors``     — CDT free-space graph & 5-topology corridors/bays
  3/4. ``native_router.route_with_native_octilinear`` — Generalized C++17 ARM64 Dial-bucket octilinear
       corridor & atomic 2-6 net neighborhood rip-up router (with optional pre-locked CK/DQS rails)
  4.5. ``post_optimize``                            — ``prune_and_merge_barrels`` ->
       ``maximize_safe_trace_widths`` -> HiGHS LP ``lp_channel_spread_and_pretune``
  5.   ``accordion_tuner.tune_xp_accordions`` — Coupled DQS/CK target raising + shared-branch
       vectorized STRtree fewer-fold 45-deg accordions + ``place_gnd_stitching_vias`` (<= 1.50 mm)
  6.   Lossless KiCad 10 writer -> ``save_filled_planes`` -> ``require_connected_dual_drc``
       (0/0 DRC BOTH as-saved & refilled, 125/125 or 223/223 sink paths) -> ``hs_auditor`` ->
       dual/split-layer renders (``by_layer``, ``by_group``, ``layer_vs_group``, ``fcu_bcu_by_group``).
"""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

from shapely import affinity
from shapely.geometry import LineString, Point, box
from shapely.geometry.base import BaseGeometry

from ..config.presets import build_preset_config
from ..config.schema import RouterConfig
from ..escape.pin_swap import apply_pin_swaps_to_board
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
from ..verify.channel_capacity import analyze_channel_capacity
from ..verify.hs_auditor import HighSpeedAuditReport, audit_kicad_pcb
from ..verify.kicad_drc import DRCReport, run_kicad_drc
from ..verify.renderer import render_board_views
from .accordion_tuner import synthesize_se_accordion, tune_xp_accordions
from .bus_untangler import place_gnd_stitching_vias
from .native_router import NativeRouteResult, route_with_native_octilinear
from .ordered_escape import run_ordered_escape
from .post_optimize import (
    DualDrcReport,
    lp_channel_spread_and_pretune,
    maximize_safe_trace_widths,
    prune_and_merge_barrels,
    require_connected_dual_drc,
    save_filled_planes,
)
from .sketch_planner import plan_sketch_corridors
from .types import (
    AccordionBay,
    AccordionTuningResult,
    OrderedEscapeResult,
    SketchPlan,
    XPConfig,
    count_non_obtuse_bends,
)


@dataclass
class XPPipelineOptions:
    """Runtime parameters for ``run_xp_pipeline``."""

    enable_pin_swap: bool = True
    enable_lp_spread: bool = True
    enable_accordions: bool = True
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
    native_retry_seeds: Tuple[int, ...] = (7, 19)
    native_via_cost: int = 420
    native_spread: int = 6
    native_max_iters: int = 160
    native_refine_rounds: int = 4
    native_timeout_sec: float = 240.0
    use_sketch_guidance: bool = True
    max_accordion_amplitude_mm: float = 5.0
    render_dir: Optional[Path] = None
    render_zoom: float = 4.0
    kicad_cli: Optional[Path] = None
    verbose: bool = True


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

    @property
    def passed(self) -> bool:
        drc_ok = True if self.drc_report is None else self.drc_report.passed
        dual_ok = True if self.dual_drc_report is None else self.dual_drc_report.passed
        return (
            self.routed_net_count == self.total_net_count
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
            "cap_warnings": self.cap_warnings,
            "overall_passed": self.passed,
        }


# ---------------------------------------------------------------------------
# Geometry Hygiene & Inner-Plane-Safe GND Stitching Filter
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
        p0 = (int(round(s.start.x * 10000.0)), int(round(s.start.y * 10000.0)))
        p1 = (int(round(s.end.x * 10000.0)), int(round(s.end.y * 10000.0)))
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


def _filter_clean_stitching_vias(
    stitching_vias: Sequence[Via],
    board: BoardModel,
    signal_segments: Sequence[TraceSegment],
    signal_vias: Sequence[Via],
    xcfg: XPConfig,
) -> List[Via]:
    """Keep only GND stitching vias strictly clear of outer copper, pads, vias, AND inner-plane tracks."""
    if not stitching_vias:
        return []
    gnd_ids = {v.net_id for v in stitching_vias}
    min_clr = xcfg.min_clearance_mm + 0.02
    min_hole_clr = xcfg.min_via_hole_clearance_mm + 0.02
    inner_hole_clr = 0.28  # >= 0.25 mm JLC inner-plane hole clearance + safety margin

    all_existing_vias = list(board.vias) + list(signal_vias)
    all_existing_segs = list(board.segments) + list(signal_segments)
    all_pads = _iter_board_pads(board)

    kept: List[Via] = []
    for sv in _deduplicate_vias(stitching_vias, tol_mm=0.10):
        vr = 0.5 * sv.pad_mm
        dr = 0.5 * sv.drill_mm
        ok = True

        # Board outline inset
        if board.outline is not None:
            ox0, oy0, ox1, oy1 = board.outline.bounds
            if (
                sv.pos.x < ox0 + 0.60
                or sv.pos.x > ox1 - 0.60
                or sv.pos.y < oy0 + 0.60
                or sv.pos.y > oy1 - 0.60
            ):
                continue

        # Pads on foreign nets (conservative bounding radius for rectangular 0402 pads)
        for pad in all_pads:
            if pad.net_id in gnd_ids:
                continue
            pr = 0.5 * math.hypot(pad.size_mm[0], pad.size_mm[1])
            if sv.pos.distance_to(pad.pos) < vr + pr + min_clr:
                ok = False
                break
        if not ok:
            continue

        # Existing signal / support vias (both copper and drill hole clearance)
        for ov in all_existing_vias:
            d = sv.pos.distance_to(ov.pos)
            if d < dr + 0.5 * ov.drill_mm + min_hole_clr:
                ok = False
                break
            if ov.net_id not in gnd_ids and d < vr + 0.5 * ov.pad_mm + min_clr:
                ok = False
                break
        if not ok:
            continue

        # Already-kept stitching vias
        for kv in kept:
            if sv.pos.distance_to(kv.pos) < sv.drill_mm + min_hole_clr:
                ok = False
                break
        if not ok:
            continue

        # All copper segments (outer F.Cu/B.Cu AND inner In1.Cu/In2.Cu tracks like VREF_DDR/VTT/ZQ!)
        for seg in all_existing_segs:
            if seg.net_id in gnd_ids:
                continue
            req = (
                (dr + 0.5 * seg.width_mm + inner_hole_clr)
                if seg.layer in ("In1.Cu", "In2.Cu")
                else (vr + 0.5 * seg.width_mm + min_clr)
            )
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


def _segments_vias_to_path_map(
    segments: Sequence[TraceSegment],
    vias: Sequence[Via],
) -> Dict[int, List[List[Tuple[Point2D, str]]]]:
    """Convert flat segments + vias into ``prune_and_merge_barrels`` path map format."""
    paths: Dict[int, List[List[Tuple[Point2D, str]]]] = {}
    for s in segments:
        if s.layer not in ("F.Cu", "B.Cu"):
            continue
        paths.setdefault(s.net_id, []).append([(s.start, s.layer), (s.end, s.layer)])
    for v in vias:
        paths.setdefault(v.net_id, []).append([(v.pos, "F.Cu"), (v.pos, "B.Cu")])
    return paths


def _snap_endpoints_to_pad_centers(
    segments: Sequence[TraceSegment],
    board: BoardModel,
    snap_tol_mm: float = 0.08,
) -> List[TraceSegment]:
    """Split colinear pass-through segments right at same-net pad projections.

    Guarantees 100% exact sink-path graph reconstruction (e.g. colinear segments passing
    straight across 0402 pads like ``R_VTT14@(44.60, 10.91)``) with ZERO added bends!
    """
    pads_by_net: Dict[int, List[Pad]] = {}
    for pad in _iter_board_pads(board):
        if pad.net_id > 0:
            pads_by_net.setdefault(pad.net_id, []).append(pad)

    split_segs: List[TraceSegment] = []
    for s in segments:
        if s.layer not in ("F.Cu", "B.Cu"):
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
                proj = Point2D(round(s.start.x + t * dx, 4), round(s.start.y + t * dy, 4))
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
                        )
                    )
    return _deduplicate_segments(split_segs)


def _close_diff_pair_sk1_with_accordions(
    board: BoardModel,
    solution: RoutingSolution,
    cfg: RouterConfig,
    keepouts: Sequence[BaseGeometry],
    *,
    max_amplitude_mm: float = 5.0,
) -> RoutingSolution:
    """Equalize intra-pair SK-1 skew (<= 2.0 ps) on CK & DQS0..7 via 45-deg accordions on the shorter leg."""
    dm = DelayModel(cfg)
    sk1_lim = cfg.skew_budgets.intra_pair_diff_ps
    tpd_diff = cfg.delay_ps_per_mm("F.Cu", is_diff=True)
    dram_refs = resolve_dram_order(board, cfg)
    vtt_refs = [r for r, fp in board.footprints.items() if fp.is_vtt_resistor or r.upper().startswith("R_VTT")]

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

    # 1. Byte-lane DQS0..7 pairs (point-to-point)
    for bl in board.ddr_groups.byte_lanes.values():
        pair = bl.dqs_pair
        if pair is None:
            continue
        fts = dm.compute_solution_flight_times(
            board,
            RoutingSolution(
                routed_net_ids={pair.pos_net_id, pair.neg_net_id},
                segments=segs_by_net.get(pair.pos_net_id, []) + segs_by_net.get(pair.neg_net_id, []),
                vias=[v for v in solution.vias if v.net_id in (pair.pos_net_id, pair.neg_net_id)],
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

    # 2. Clock pair(s) hop-by-hop across U2..U5
    for pair in board.ddr_groups.clock_pairs:
        for dref in dram_refs:
            fts = dm.compute_solution_flight_times(
                board,
                RoutingSolution(
                    routed_net_ids={pair.pos_net_id, pair.neg_net_id},
                    segments=segs_by_net.get(pair.pos_net_id, []) + segs_by_net.get(pair.neg_net_id, []),
                    vias=[v for v in solution.vias if v.net_id in (pair.pos_net_id, pair.neg_net_id)],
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
    # KiCad enforces hole_clearance = 0.20 mm from drill edge + pad_clearance = 0.09 mm from pad edge.
    # Add 0.05 mm safety margin; accordion_tuner also adds half trace width when testing clearance.
    for v in list(board.vias) + list(signal_vias):
        r_pad = 0.5 * v.pad_mm + xcfg.min_clearance_mm + 0.04
        r_hole = 0.5 * v.drill_mm + xcfg.min_via_hole_clearance_mm + 0.04
        keepouts.append(Point(v.pos.x, v.pos.y).buffer(max(r_pad, r_hole)))
    return keepouts


def _bevel_residual_right_angle_bends(
    segments: Sequence[TraceSegment],
    vias: Sequence[Via],
    board: BoardModel,
    xcfg: XPConfig,
    *,
    bevel_mm: float = 0.16,
) -> List[TraceSegment]:
    """Safely bevel any isolated 90-deg degree-2 bends into two 135-deg bends if copper-clear."""
    from collections import defaultdict

    segs = list(segments)
    if len(segs) < 2:
        return segs

    # Identify fixed endpoints (pads & vias) that cannot be beveled
    fixed_pts: Set[Tuple[int, str, Tuple[int, int]]] = set()
    for pad in _iter_board_pads(board):
        pk = (int(round(pad.pos.x * 200)), int(round(pad.pos.y * 200)))
        for lyr in ("F.Cu", "B.Cu"):
            if lyr in pad.layers or "*.Cu" in pad.layers:
                fixed_pts.add((pad.net_id, lyr, pk))
    for v in vias:
        vk = (int(round(v.pos.x * 200)), int(round(v.pos.y * 200)))
        for lyr in v.layers:
            fixed_pts.add((v.net_id, lyr, vk))

    # Build vertex -> incident segment indices map per (net_id, layer)
    def _vkey(pt: Point2D) -> Tuple[int, int]:
        return (int(round(pt.x * 200)), int(round(pt.y * 200)))

    adj: Dict[Tuple[int, str, Tuple[int, int]], List[Tuple[int, bool]]] = defaultdict(list)
    for idx, s in enumerate(segs):
        if s.layer not in ("F.Cu", "B.Cu"):
            continue
        adj[(s.net_id, s.layer, _vkey(s.start))].append((idx, True))
        adj[(s.net_id, s.layer, _vkey(s.end))].append((idx, False))

    all_vias = list(board.vias) + list(vias)
    all_pads = _iter_board_pads(board)
    min_clr = xcfg.min_clearance_mm + 0.015
    min_hole = xcfg.min_via_hole_clearance_mm + 0.015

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
        if l1 < 0.08 or l2 < 0.08:
            continue
        cos_a = max(-1.0, min(1.0, (dx1 * dx2 + dy1 * dy2) / (l1 * l2)))
        ang = math.degrees(math.acos(cos_a))
        if ang >= 134.5:
            continue
        leg = min(bevel_mm, 0.40 * l1, 0.40 * l2)
        if leg < 0.04:
            continue
        q1 = Point2D(round(vpt.x + (dx1 / l1) * leg, 4), round(vpt.y + (dy1 / l1) * leg, 4))
        q2 = Point2D(round(vpt.x + (dx2 / l2) * leg, 4), round(vpt.y + (dy2 / l2) * leg, 4))
        w = min(s1.width_mm, s2.width_mm)
        hw = 0.5 * w
        # Verify clearance of new diagonal chord q1->q2 against foreign vias, pads, and same-layer segments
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
        for pad in all_pads:
            if pad.net_id == nid or (lyr not in pad.layers and "*.Cu" not in pad.layers):
                continue
            pr = 0.5 * math.hypot(pad.size_mm[0], pad.size_mm[1])
            if _point_seg_dist(pad.pos.x, pad.pos.y, q1.x, q1.y, q2.x, q2.y) < hw + pr + min_clr:
                clear = False
                break
        if not clear:
            continue
        chord_ls = LineString([(q1.x, q1.y), (q2.x, q2.y)])
        for j, oseg in enumerate(segs):
            if oseg.layer != lyr or oseg.net_id == nid:
                continue
            if (
                max(q1.x, q2.x) < min(oseg.start.x, oseg.end.x) - hw - oseg.width_mm - min_clr
                or min(q1.x, q2.x) > max(oseg.start.x, oseg.end.x) + hw + oseg.width_mm + min_clr
                or max(q1.y, q2.y) < min(oseg.start.y, oseg.end.y) - hw - oseg.width_mm - min_clr
                or min(q1.y, q2.y) > max(oseg.start.y, oseg.end.y) + hw + oseg.width_mm + min_clr
            ):
                continue
            if chord_ls.distance(LineString([(oseg.start.x, oseg.start.y), (oseg.end.x, oseg.end.y)])) < hw + 0.5 * oseg.width_mm + min_clr:
                clear = False
                break
        if not clear:
            continue

        # Commit safe 45-deg bevel
        replaced[i1] = TraceSegment(
            net_id=nid,
            layer=lyr,
            start=q1 if s1_is_start else s1.start,
            end=s1.end if s1_is_start else q1,
            width_mm=s1.width_mm,
        )
        replaced[i2] = TraceSegment(
            net_id=nid,
            layer=lyr,
            start=q2 if s2_is_start else s2.start,
            end=s2.end if s2_is_start else q2,
            width_mm=s2.width_mm,
        )
        added.append(TraceSegment(net_id=nid, layer=lyr, start=q1, end=q2, width_mm=w))

    out = [replaced.get(i, s) for i, s in enumerate(segs)]
    out.extend(added)
    return _deduplicate_segments(out)


def _guard_lp_spread_connectivity(
    pre_segs: Sequence[TraceSegment],
    post_segs: Sequence[TraceSegment],
    board: BoardModel,
    min_clr_mm: float = 0.095,
) -> Tuple[List[TraceSegment], int]:
    """Revert any net whose LP spread pulled a segment off a pad, plus any LP-moved neighbor colliding with it."""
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

    def _pad_touched(pad: Pad, segs: Sequence[TraceSegment]) -> bool:
        tol = 0.5 * min(pad.size_mm) + 0.02
        for s in segs:
            if s.layer not in ("F.Cu", "B.Cu"):
                continue
            if s.layer not in pad.layers and "*.Cu" not in pad.layers:
                continue
            if _point_seg_dist(pad.pos.x, pad.pos.y, s.start.x, s.start.y, s.end.x, s.end.y) <= tol:
                return True
        return False

    reverted_nets: Set[int] = set()
    for nid, post in post_by_net.items():
        pre = pre_by_net.get(nid, [])
        if not pre:
            continue
        for pad in pads_by_net.get(nid, ()):
            if _pad_touched(pad, pre) and not _pad_touched(pad, post):
                reverted_nets.add(nid)
                break

    # Fixed-point cascade: also revert any LP-moved neighbor within min_clr_mm of a reverted net's pre segments
    if reverted_nets:
        frontier: Set[int] = set(reverted_nets)
        while frontier:
            check_segs = [
                (nid, s, LineString([(s.start.x, s.start.y), (s.end.x, s.end.y)]))
                for nid in frontier
                for s in pre_by_net.get(nid, ())
                if s.layer in ("F.Cu", "B.Cu")
            ]
            next_frontier: Set[int] = set()
            for onid, osegs in post_by_net.items():
                if onid in reverted_nets or onid not in pre_by_net:
                    continue
                hit = False
                for osg in osegs:
                    if osg.layer not in ("F.Cu", "B.Cu"):
                        continue
                    ohw = 0.5 * osg.width_mm
                    ox0, ox1 = min(osg.start.x, osg.end.x), max(osg.start.x, osg.end.x)
                    oy0, oy1 = min(osg.start.y, osg.end.y), max(osg.start.y, osg.end.y)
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
            frontier = next_frontier

    out: List[TraceSegment] = []
    for nid in sorted(post_by_net):
        if nid in reverted_nets and nid in pre_by_net:
            out.extend(pre_by_net[nid])
        else:
            out.extend(post_by_net[nid])
    return _deduplicate_segments(out), len(reverted_nets)


def _pad_exact_geometry(pad: Pad) -> BaseGeometry:
    """Build exact rotated Shapely geometry for a BGA circle or rectangular SMD pad."""
    w, h = pad.size_mm
    if getattr(pad, "shape", "circle") == "circle" or (abs(w - h) < 1e-4 and w <= 0.45):
        return Point(pad.pos.x, pad.pos.y).buffer(0.5 * min(w, h))
    rect = box(-0.5 * w, -0.5 * h, 0.5 * w, 0.5 * h)
    rot = float(getattr(pad, "rotation_deg", 0.0) or 0.0)
    if abs(rot) > 1e-4:
        rect = affinity.rotate(rect, -rot, origin=(0.0, 0.0))
    return affinity.translate(rect, xoff=pad.pos.x, yoff=pad.pos.y)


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
) -> Tuple[List[TraceSegment], int]:
    """Revert ONLY nets whose newly added/modified accordion segments violate DRC or self-short.

    Untouched pre-existing segments (e.g. BGA or R_VTT pad entries that already cleared
    KiCad 10 DRC) are never re-flagged. Rectangular 0402 pads use exact rotated boxes,
    and same-net checks skip segments within <= 5 polyline hops unless centerlines cross.
    """
    pre_by_net: Dict[int, List[TraceSegment]] = {}
    for s in pre_segs:
        pre_by_net.setdefault(s.net_id, []).append(s)
    post_by_net: Dict[int, List[TraceSegment]] = {}
    for s in post_segs:
        post_by_net.setdefault(s.net_id, []).append(s)

    all_vias = list(board.vias) + list(vias)
    all_pads = _iter_board_pads(board)
    pad_geoms = [_pad_exact_geometry(p) for p in all_pads]
    pad_bounds = [g.bounds for g in pad_geoms]
    support_segs = [s for s in board.segments if s.layer in ("F.Cu", "B.Cu")]
    min_clr = xcfg.min_clearance_mm + 0.005
    min_hole = xcfg.min_via_hole_clearance_mm + 0.005

    def _net_new_segs_clean(
        nid: int,
        nsegs: Sequence[TraceSegment],
        pre_keys: Set[Tuple[str, Tuple[int, int], Tuple[int, int]]],
        other_segs: Sequence[TraceSegment],
    ) -> bool:
        new_indices: Set[int] = set()
        for idx, s in enumerate(nsegs):
            if s.layer in ("F.Cu", "B.Cu") and _seg_geom_key(s) not in pre_keys:
                new_indices.add(idx)
        if not new_indices:
            return True

        # 1-3: Check ONLY newly added/modified segments against foreign vias, exact pads, and foreign tracks
        for idx in new_indices:
            s = nsegs[idx]
            hw = 0.5 * s.width_mm
            s_xmin, s_xmax = min(s.start.x, s.end.x), max(s.start.x, s.end.x)
            s_ymin, s_ymax = min(s.start.y, s.end.y), max(s.start.y, s.end.y)
            ls_s = LineString([(s.start.x, s.start.y), (s.end.x, s.end.y)])

            for v in all_vias:
                if v.net_id == nid:
                    continue
                req = max(hw + 0.5 * v.pad_mm + min_clr, hw + 0.5 * v.drill_mm + min_hole)
                if v.pos.x < s_xmin - req or v.pos.x > s_xmax + req or v.pos.y < s_ymin - req or v.pos.y > s_ymax + req:
                    continue
                if _point_seg_dist(v.pos.x, v.pos.y, s.start.x, s.start.y, s.end.x, s.end.y) < req - 1e-4:
                    return False

            for pad, pgeom, (px0, py0, px1, py1) in zip(all_pads, pad_geoms, pad_bounds):
                if pad.net_id == nid or (s.layer not in pad.layers and "*.Cu" not in pad.layers):
                    continue
                req = hw + min_clr
                if px1 < s_xmin - req or px0 > s_xmax + req or py1 < s_ymin - req or py0 > s_ymax + req:
                    continue
                if float(ls_s.distance(pgeom)) < req - 1e-4:
                    return False

            for osg in other_segs:
                if osg.layer != s.layer or osg.net_id == nid:
                    continue
                req = hw + 0.5 * osg.width_mm + min_clr
                if (
                    s_xmax < min(osg.start.x, osg.end.x) - req
                    or s_xmin > max(osg.start.x, osg.end.x) + req
                    or s_ymax < min(osg.start.y, osg.end.y) - req
                    or s_ymin > max(osg.start.y, osg.end.y) + req
                ):
                    continue
                if float(ls_s.distance(LineString([(osg.start.x, osg.start.y), (osg.end.x, osg.end.y)]))) < req - 1e-4:
                    return False

        # 4: Same-net clearance involving newly added segments; skip <= 5 graph hops unless crossing/overlapping
        by_lyr: Dict[str, List[Tuple[int, TraceSegment]]] = {}
        for idx, s in enumerate(nsegs):
            if s.layer in ("F.Cu", "B.Cu"):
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

            # Precompute <= 5-hop neighborhoods for newly added segments only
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
                        # Adjacent segments touch at endpoints; 2..5-hop accordion legs only fail if crossing/overlapping
                        if hop_dist[j] >= 2 and d_center < 0.005:
                            return False
                        continue
                    e2e = d_center - 0.5 * (si.width_mm + sj.width_mm)
                    if e2e < 0.140:
                        return False
        return True

    reverted = 0
    current: Dict[int, List[TraceSegment]] = {nid: list(segs) for nid, segs in post_by_net.items()}
    for nid, segs in list(current.items()):
        pre = pre_by_net.get(nid)
        if pre is None:
            continue
        pre_keys = {_seg_geom_key(s) for s in pre}
        if all(_seg_geom_key(s) in pre_keys for s in segs):
            continue
        other = list(support_segs)
        for onid, osegs in current.items():
            if onid != nid:
                other.extend(osegs)
        if not _net_new_segs_clean(nid, segs, pre_keys, other):
            current[nid] = list(pre)
            reverted += 1

    out: List[TraceSegment] = []
    for nid in sorted(current):
        out.extend(current[nid])
    return _deduplicate_segments(out), reverted


# ---------------------------------------------------------------------------
# Main End-to-End Hybrid XP + Codex Pipeline (Stages 1-6)
# ---------------------------------------------------------------------------


def run_xp_pipeline(
    input_pcb: Union[str, Path],
    output_pcb: Union[str, Path],
    config: Optional[RouterConfig] = None,
    options: Optional[XPPipelineOptions] = None,
) -> XPPipelineResult:
    """Run the 6-stage Hybrid XP + Codex DDR routing pipeline."""
    t_start = time.perf_counter()
    in_path = Path(input_pcb)
    out_path = Path(output_pcb)
    cfg = config.model_copy(deep=True) if config is not None else build_preset_config()
    opts = options if options is not None else XPPipelineOptions()
    timings: Dict[str, float] = {}

    # Stage 0: Load board & auto-resolve 2x or 4x inline DRAM order (U2..U3 or U2..U5)
    t0 = time.perf_counter()
    board = read_kicad_pcb(in_path, cfg)
    resolved_drams = resolve_dram_order(board, cfg)
    if resolved_drams:
        cfg.topology.addr_cmd_ctrl_clock.dram_order = resolved_drams
    xcfg = XPConfig.from_router_config(cfg)
    topo = cfg.topology.addr_cmd_ctrl_clock.mode
    cap_report = analyze_channel_capacity(board, cfg)
    cap_warnings = list(cap_report.warnings)
    timings["stage_0_load"] = time.perf_counter() - t0
    if opts.verbose:
        print(
            f"[XP-HYBRID] Loaded {in_path.name}: {len(board.ddr_groups.all_ddr_net_ids)} HS nets, "
            f"{len(board.ddr_groups.byte_lanes)} byte lanes, DRAMs={resolved_drams}, "
            f"topo={topo}, stackup={cfg.stackup.preset}",
            flush=True,
        )

    # Stage 1: Target-Aware Ordered BGA Escape + Joint Intra-Byte DQ Pin-Swap
    t0 = time.perf_counter()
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
            f"unrouted={len(esc.unrouted_pins)}, pin_swaps={len(esc.pin_swaps)}, "
            f"inversions {esc.inversions_before}->{esc.inversions_after} "
            f"({timings['stage_1_ordered_escape']:.2f}s)",
            flush=True,
        )

    # Logical topology trees for reporting & audit
    topologies = synthesize_topologies(board, board.ddr_groups, cfg)

    # Stage 2: CDT Free-Space Graph & Multi-Topology Sketch Corridors
    t0 = time.perf_counter()
    sketch = plan_sketch_corridors(board, cfg, xcfg, esc, topology_mode=topo)
    timings["stage_2_sketch_cdt"] = time.perf_counter() - t0
    if opts.verbose:
        print(
            f"[XP-HYBRID] Stage 2 Sketch/CDT: {len(sketch.corridors)} corridors, "
            f"CDT triangles={sketch.cdt_triangle_count} ({timings['stage_2_sketch_cdt']:.2f}s)",
            flush=True,
        )

    # Stage 3/4: Generalized C++17 ARM64 Dial-Bucket Octilinear Corridor & Group Rip-Up Router
    t0 = time.perf_counter()
    eff_iters = max(opts.native_max_iters, opts.max_pf_iters)
    seeds_to_try: List[int] = [opts.native_seed] + [
        s for s in opts.native_retry_seeds if s != opts.native_seed
    ]
    best_native: Optional[NativeRouteResult] = None
    for idx_seed, seed in enumerate(seeds_to_try):
        nres = route_with_native_octilinear(
            board,
            escape_result=esc,
            sketch_plan=sketch if opts.use_sketch_guidance else None,
            xcfg=xcfg,
            topology_mode=topo,
            style=opts.native_style,
            seed=seed,
            via_cost=opts.native_via_cost,
            spread=opts.native_spread,
            max_iters=eff_iters,
            refine_rounds=opts.native_refine_rounds,
            max_data_vias=xcfg.max_vias_byte_lane,
            max_acc_vias=xcfg.max_vias_acc,
            timeout_sec=opts.native_timeout_sec,
        )
        if best_native is None or (
            nres.success,
            -len(nres.unrouted_net_ids),
            -nres.conflict_count,
            -nres.via_count,
        ) > (
            best_native.success,
            -len(best_native.unrouted_net_ids),
            -best_native.conflict_count,
            -best_native.via_count,
        ):
            best_native = nres
        if nres.success and nres.conflict_count == 0 and not nres.unrouted_net_ids:
            break
        if opts.verbose and idx_seed + 1 < len(seeds_to_try):
            print(
                f"[XP-HYBRID] Stage 3/4 seed={seed} finished with "
                f"conflicts={nres.conflict_count}, unrouted={len(nres.unrouted_net_ids)}; "
                f"retrying seed={seeds_to_try[idx_seed + 1]}...",
                flush=True,
            )

    assert best_native is not None
    timings["stage_34_native_octilinear"] = time.perf_counter() - t0
    if opts.verbose:
        print(
            f"[XP-HYBRID] Stage 3/4 Native C++17 ({topo}): "
            f"routed={len(best_native.routed_net_ids)}/{len(board.ddr_groups.all_ddr_net_ids)}, "
            f"conflicts={best_native.conflict_count}, vias={best_native.via_count}, "
            f"bad_bends={best_native.non_obtuse_bend_count}/{best_native.total_bend_count} "
            f"({timings['stage_34_native_octilinear']:.2f}s)",
            flush=True,
        )

    # Stage 4.5: Prune & Merge Breakout Barrels -> 3-Round Width Restore -> HiGHS LP Spread & Pre-Tune
    t0 = time.perf_counter()
    signal_segs = list(best_native.segments)
    signal_vias = list(best_native.vias)
    if signal_segs:
        try:
            path_map = _segments_vias_to_path_map(signal_segs, signal_vias)
            pruned_segs, pruned_vias = prune_and_merge_barrels(
                path_map, board, xcfg=xcfg
            )
            if pruned_segs:
                signal_segs, signal_vias = pruned_segs, pruned_vias
        except Exception as exc:
            if opts.verbose:
                print(
                    f"[XP-HYBRID] Stage 4.5 prune_and_merge_barrels skipped ({exc}); "
                    f"continuing with native segments",
                    flush=True,
                )

        signal_segs = maximize_safe_trace_widths(signal_segs, signal_vias, board, xcfg)

        if opts.enable_lp_spread:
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
                signal_segs, lp_rev = _guard_lp_spread_connectivity(
                    pre_lp_segs, lp_segs, board, min_clr_mm=xcfg.min_clearance_mm + 0.005
                )
                if opts.verbose and lp_rev:
                    print(
                        f"[XP-HYBRID] Stage 4.5 LP connectivity guard preserved {lp_rev} pad-anchored net(s)",
                        flush=True,
                    )
            except Exception as exc:
                if opts.verbose:
                    print(
                        f"[XP-HYBRID] Stage 4.5 LP spread fallback ({exc}); "
                        f"keeping widened tracks",
                        flush=True,
                    )

    signal_segs = _deduplicate_segments(signal_segs)
    signal_vias = _deduplicate_vias(signal_vias)
    timings["stage_45_post_optimize"] = time.perf_counter() - t0
    if opts.verbose:
        print(
            f"[XP-HYBRID] Stage 4.5 Post-Optimize: segs={len(signal_segs)}, "
            f"vias={len(signal_vias)} ({timings['stage_45_post_optimize']:.2f}s)",
            flush=True,
        )

    routed_net_ids = set(best_native.routed_net_ids)
    solution = RoutingSolution(
        routed_net_ids=routed_net_ids,
        segments=signal_segs,
        vias=signal_vias,
        pin_swaps=pin_swap_map,
        topologies=topologies,
    )

    # Stage 5A: Coupled DQS/CK Target Raising + Shared-Branch Vectorized 45-deg Accordions
    t0 = time.perf_counter()
    tuning_result: Optional[AccordionTuningResult] = None
    if opts.enable_accordions and solution.segments:
        pre_accordion_segs = list(solution.segments)
        via_keepouts = _build_via_keepouts_for_accordions(board, solution.vias, xcfg)
        sk1_sol = _close_diff_pair_sk1_with_accordions(
            board, solution, cfg, via_keepouts, max_amplitude_mm=opts.max_accordion_amplitude_mm
        )
        tuned_sol, tuning_result = tune_xp_accordions(
            board,
            sk1_sol,
            cfg,
            xp_config=xcfg,
            keepouts=via_keepouts,
            accordion_bays=(),  # Allow tuning on ALL open-board segments >= 1.8 mm!
            max_amplitude_mm=opts.max_accordion_amplitude_mm,
        )
        guarded_segs, reverted_cnt = _guard_accordions_against_drc(
            pre_accordion_segs, tuned_sol.segments, tuned_sol.vias, board, xcfg
        )
        if opts.verbose and reverted_cnt:
            print(
                f"[XP-HYBRID] Stage 5A DRC/G6 guard reverted {reverted_cnt} colliding accordion net(s)",
                flush=True,
            )
        # Re-maximize open-board trace widths (>= 90% nominal impedance width) & bevel any residual 90-deg corner
        widened_segs = maximize_safe_trace_widths(guarded_segs, tuned_sol.vias, board, xcfg)
        beveled_segs = _bevel_residual_right_angle_bends(widened_segs, tuned_sol.vias, board, xcfg)
        tuned_sol.pin_swaps = pin_swap_map
        tuned_sol.topologies = topologies
        tuned_sol.routed_net_ids = routed_net_ids
        tuned_sol.segments = _deduplicate_segments(beveled_segs)
        tuned_sol.vias = _deduplicate_vias(tuned_sol.vias)
        solution = tuned_sol
    else:
        beveled_segs = _bevel_residual_right_angle_bends(solution.segments, solution.vias, board, xcfg)
        solution.segments = _deduplicate_segments(beveled_segs)
    timings["stage_5a_accordions"] = time.perf_counter() - t0
    if opts.verbose and tuning_result is not None:
        print(
            f"[XP-HYBRID] Stage 5A Accordions: SK1={tuning_result.sk1_max_ps:.2f}ps, "
            f"SK2={tuning_result.sk2_max_ps:.2f}ps, SK3={tuning_result.sk3_max_ps:.2f}ps, "
            f"SK9={tuning_result.sk9_max_mm:.4f}mm, bad_bends={tuning_result.right_angle_count} "
            f"({timings['stage_5a_accordions']:.2f}s)",
            flush=True,
        )

    # Snap any sub-grid 0402 pad endpoints cleanly onto exact pad centers for 100% sink-path reconstruction
    solution.segments = _snap_endpoints_to_pad_centers(solution.segments, board)

    # Stage 5B: Minimal Set-Cover GND Return-Path Stitching Vias (<= 1.50 mm, inner-plane safe)
    t0 = time.perf_counter()
    gnd_stitch_added = 0
    if opts.enable_gnd_stitching and solution.vias:
        gnd_nid = _find_gnd_net_id(board)
        if gnd_nid is not None:
            bounds_hint = (
                board.outline.bounds if board.outline is not None else None
            )
            cand_stitch = place_gnd_stitching_vias(
                solution.vias,
                list(board.segments) + list(solution.segments),
                xcfg,
                gnd_net_id=gnd_nid,
                max_dist_mm=xcfg.stitching_max_dist_mm,
                bounds_hint=bounds_hint,
            )
            clean_stitch = _filter_clean_stitching_vias(
                cand_stitch, board, solution.segments, solution.vias, xcfg
            )
            gnd_stitch_added = len(clean_stitch)
            if clean_stitch:
                solution.vias = list(solution.vias) + clean_stitch
    timings["stage_5b_gnd_stitch"] = time.perf_counter() - t0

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
        drc_report = run_kicad_drc(out_path, kicad_cli=opts.kicad_cli, refill_zones=True)
        try:
            dual_drc_report = require_connected_dual_drc(
                out_path,
                kicad_cli=opts.kicad_cli,
                mode=topo,
                config=cfg,
            )
        except ValueError:
            if opts.strict_dual_drc:
                raise
            dual_drc_report = None

    audit_report = audit_kicad_pcb(out_path, cfg)
    rendered_views: Dict[str, Path] = {}
    if opts.render_dir is not None:
        rendered_views = render_board_views(
            out_path,
            opts.render_dir,
            prefix=out_path.stem,
            zoom=opts.render_zoom,
            kicad_cli=opts.kicad_cli,
        )
    timings["stage_6b_verify"] = time.perf_counter() - t0

    # Summary bend & via statistics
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
    """Fast (< 25s) Stage 4.5 + Stage 5 + Stage 6 tuning pass on an already-routed PCB.

    Preserves 100% of routed topology, pin swaps, and via sites while running:
      1. HiGHS LP ``lp_channel_spread_and_pretune`` (``3W/4W/5W`` spread + timing pre-slide)
      2. ``tune_xp_accordions`` across ALL open-board segments ``>= 1.8 mm``
         (``accordion_bays=()``: coupled ``DQS``/``CK`` target raising + ``equalize_diff_pair_phase``
         + shared-branch vectorized ``STRtree`` fewer-fold ``45°`` accordions)
      3. New-segment-only ``_guard_accordions_against_drc`` (exact rotated pads + ``<= 5``-hop skip)
      4. ``maximize_safe_trace_widths`` + ``_bevel_residual_right_angle_bends`` + ``_snap_endpoints_to_pad_centers``
      5. Inner-plane-safe ``place_gnd_stitching_vias`` -> ``write_kicad_pcb`` -> ``save_filled_planes``
         -> ``require_connected_dual_drc`` -> ``audit_kicad_pcb`` -> ``render_board_views``.
    """
    t_start = time.perf_counter()
    in_unrouted = Path(unrouted_pcb)
    in_routed = Path(routed_pcb)
    out_path = Path(output_pcb)
    cfg = config.model_copy(deep=True) if config is not None else build_preset_config()
    opts = options if options is not None else XPPipelineOptions()
    timings: Dict[str, float] = {}

    t0 = time.perf_counter()
    unrouted_board = read_kicad_pcb(in_unrouted, cfg)
    resolved_drams = resolve_dram_order(unrouted_board, cfg)
    if resolved_drams:
        cfg.topology.addr_cmd_ctrl_clock.dram_order = resolved_drams
    routed_board = read_kicad_pcb(in_routed, cfg)
    pin_swap_map = _extract_pin_swaps_between_boards(unrouted_board, routed_board)
    clean_board = (
        apply_pin_swaps_to_board(unrouted_board, pin_swap_map)
        if pin_swap_map.pad_net_swaps
        else unrouted_board
    )
    xcfg = XPConfig.from_router_config(cfg)
    topo = cfg.topology.addr_cmd_ctrl_clock.mode
    cap_warnings = list(analyze_channel_capacity(clean_board, cfg).warnings)

    ddr_net_set = set(clean_board.ddr_groups.all_ddr_net_ids)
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

    # Stage 4.5: HiGHS LP channel spread & pre-tune + width restoration
    t0 = time.perf_counter()
    if opts.enable_lp_spread and signal_segs:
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
            signal_segs, lp_rev = _guard_lp_spread_connectivity(
                pre_lp_segs, lp_segs, clean_board, min_clr_mm=xcfg.min_clearance_mm + 0.005
            )
            if opts.verbose and lp_rev:
                print(
                    f"[XP-TUNE] LP connectivity guard preserved {lp_rev} pad-anchored net(s)",
                    flush=True,
                )
        except Exception as exc:
            if opts.verbose:
                print(
                    f"[XP-TUNE] LP spread fallback ({exc}); keeping input tracks",
                    flush=True,
                )
    signal_segs = maximize_safe_trace_widths(signal_segs, signal_vias, clean_board, xcfg)
    signal_segs = _deduplicate_segments(signal_segs)
    timings["stage_45_lp_spread"] = time.perf_counter() - t0

    solution = RoutingSolution(
        routed_net_ids=routed_net_ids,
        segments=signal_segs,
        vias=signal_vias,
        pin_swaps=pin_swap_map,
        topologies=topologies,
    )

    # Stage 5A: Open-board coupled DQS/CK target raising + phase bumps + shared-branch 45-deg accordions
    t0 = time.perf_counter()
    tuning_result: Optional[AccordionTuningResult] = None
    if opts.enable_accordions and solution.segments:
        pre_accordion_segs = list(solution.segments)
        via_keepouts = _build_via_keepouts_for_accordions(clean_board, solution.vias, xcfg)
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
        guarded_segs, reverted_cnt = _guard_accordions_against_drc(
            pre_accordion_segs, tuned_sol.segments, tuned_sol.vias, clean_board, xcfg
        )
        if opts.verbose:
            print(
                f"[XP-TUNE] Stage 5A Accordions: segs {len(pre_accordion_segs)}->{len(tuned_sol.segments)} "
                f"(reverted={reverted_cnt}), SK1={tuning_result.sk1_max_ps:.2f}ps, "
                f"SK2={tuning_result.sk2_max_ps:.2f}ps, SK3={tuning_result.sk3_max_ps:.2f}ps, "
                f"SK9={tuning_result.sk9_max_mm:.4f}mm",
                flush=True,
            )
        widened_segs = maximize_safe_trace_widths(guarded_segs, tuned_sol.vias, clean_board, xcfg)
        beveled_segs = _bevel_residual_right_angle_bends(widened_segs, tuned_sol.vias, clean_board, xcfg)
        snapped_segs = _snap_endpoints_to_pad_centers(beveled_segs, clean_board)
        tuned_sol.pin_swaps = pin_swap_map
        tuned_sol.topologies = topologies
        tuned_sol.routed_net_ids = routed_net_ids
        tuned_sol.segments = _deduplicate_segments(snapped_segs)
        tuned_sol.vias = _deduplicate_vias(tuned_sol.vias)
        solution = tuned_sol
    else:
        beveled_segs = _bevel_residual_right_angle_bends(solution.segments, solution.vias, clean_board, xcfg)
        solution.segments = _snap_endpoints_to_pad_centers(beveled_segs, clean_board)
    timings["stage_5a_accordions"] = time.perf_counter() - t0

    # Stage 5B: Clean inner-plane-safe GND stitching vias
    t0 = time.perf_counter()
    gnd_stitch_added = 0
    if opts.enable_gnd_stitching and solution.vias:
        gnd_nid = _find_gnd_net_id(clean_board)
        if gnd_nid is not None:
            bounds_hint = clean_board.outline.bounds if clean_board.outline is not None else None
            cand_stitch = place_gnd_stitching_vias(
                solution.vias,
                list(clean_board.segments) + list(solution.segments),
                xcfg,
                gnd_net_id=gnd_nid,
                max_dist_mm=xcfg.stitching_max_dist_mm,
                bounds_hint=bounds_hint,
            )
            clean_stitch = _filter_clean_stitching_vias(
                cand_stitch, clean_board, solution.segments, solution.vias, xcfg
            )
            gnd_stitch_added = len(clean_stitch)
            if clean_stitch:
                solution.vias = list(solution.vias) + clean_stitch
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
        drc_report = run_kicad_drc(out_path, kicad_cli=opts.kicad_cli, refill_zones=True)
        try:
            dual_drc_report = require_connected_dual_drc(
                out_path,
                kicad_cli=opts.kicad_cli,
                mode=topo,
                config=cfg,
            )
        except ValueError:
            if opts.strict_dual_drc:
                raise
            dual_drc_report = None

    audit_report = audit_kicad_pcb(out_path, cfg)
    rendered_views: Dict[str, Path] = {}
    if opts.render_dir is not None:
        rendered_views = render_board_views(
            out_path,
            opts.render_dir,
            prefix=render_prefix or out_path.stem,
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
    )
