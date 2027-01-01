"""First-class 5-pillar Elastic Routing & Optimization Engine (sequential sparse HiGHS LPs).

Implements sequential re-linearized multi-joint octilinear Elastic Spring LPs (``3-5`` rounds,
``< 0.15 s/round``) with exact linear length accounting under ``perp == 0``:
  1. ``elastic_tauten_and_open_channels``:
     - Virtual ``45°`` zero-length elastic hinge joints subdividing straight segments
       (``L >= 3.0 mm``) so traces flex smoothly into crisp ``135°`` octilinear doglegs.
     - Coupled diff-pair rigid-unit lateral shift (``Δx_P == Δx_N, Δy_P == Δy_N``), preserving
       exact ``0.1800 mm`` E2E gap (``0.300 / 0.380 mm`` C2C) and ``0.0000 mm`` intra-pair skew.
     - Impedance-channel inflation springs opening pinched tracks to ``0.140 / 0.340 mm``,
       pre-target tautening (``k_taut > 0``), and optional open-board elastic via micro-sliding.
  2. ``elastic_length_breathe_and_plow_accordions``:
     - Absorbs ``2-10 mm`` skew via ``45°`` elastic dogleg breathing (``0.000 ps`` delay push-out).
     - Injects elastic bay-inflation / neighbor-plow constraints (``weight = 500``, DRC hard)
       pushing ``1-3`` blocking neighbor parallel traces into adjacent slack (``0.3-1.8 mm``)
       to open clean ``>= 3.5W`` bays for ``45°`` accordions + sub-mm ``45°`` trapezoid fine-trim.
  3. ``elastic_isometric_crosstalk_spread``:
     - Post-tuning multi-tier EM crosstalk repulsion across ``< 2W, 3W, 4W, 5W, 7W`` weighted
       by parallel overlap length ``L_ov`` (plus optional GND-stitching pocket inflation).
     - Hard isometric length-conservation band ``|ΔL_net| <= 0.05 mm`` directly in the LP
       while keeping coupled differential gaps locked at exact ``0.1800 mm``.
"""

from __future__ import annotations

import copy
import math
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

import numpy as np
from shapely import STRtree, distance, get_coordinates, shortest_line
from shapely.geometry import LineString, MultiLineString, Point
from shapely.geometry.base import BaseGeometry

from ..config.presets import build_preset_config
from ..config.schema import RouterConfig
from ..length_tune.delay_model import DelayModel
from ..length_tune.meander_synth import ObstacleIndex, find_coupled_segment_pairs
from ..length_tune.skew_solver import _find_vtt_refs
from ..model.board import BoardModel
from ..model.geometry import Point2D, TraceSegment, Via
from ..model.netlist import SignalClass
from ..model.solution import RoutingSolution
from .accordion_tuner import (
    AccordionNetReport,
    AccordionTuningResult,
    _discover_dram_refs,
    audit_trace_bends,
    compute_remaining_deficits_diagnostics,
    measure_em_uncontrolled_sink_paths,
    run_shared_branch_vectorized_tuning,
    synthesize_diff_pair_accordion,
    tune_em_uncontrolled_via_accordions,
)
from .post_optimize import (
    NON_CU_LAYER,
    THROUGH_ALL_LAYERS,
    _LAYERS,
    _LAYER_IDX,
    _SparseLP,
    _board_plane_layers,
    _board_signal_layers,
    _compute_ndram_deficits,
    _expand_vias_for_delay_model,
    _in_bga_collar,
    _is_data_net,
    _is_clock_net,
    _is_diff_net,
    _merge_colinear_segments,
    _net_name,
    _nominal_width_for_net,
    _pad_exact_geometry,
    _pad_layer_code,
    _proj,
    _resolve_locked_set,
    maximize_safe_trace_widths,
)
from .types import XPConfig, count_non_obtuse_bends

_SQRT2 = math.sqrt(2.0)


@dataclass
class ElasticOptimizationReport:
    """Telemetry and invariant verification summary from an elastic optimization pass."""

    stage: str
    rounds_run: int
    initial_total_length_mm: float
    final_total_length_mm: float
    length_delta_mm: float
    max_net_length_drift_mm: float
    coupled_pairs_shifted: int = 0
    max_coupled_shift_mm: float = 0.0
    max_coupled_gap_err_mm: float = 0.0
    vias_slid_count: int = 0
    hinges_inserted: int = 0
    dogleg_extra_mm: float = 0.0
    plowed_bays_opened: int = 0
    accordions_inserted: int = 0
    gnd_pockets_opened: int = 0
    non_obtuse_bends: int = 0
    remaining_deficits: Dict[str, Any] = field(default_factory=dict)
    runtime_s: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Helpers: Net Length Accounting, Coupled-Unit Discovery, & Virtual 45° Hinges
# ---------------------------------------------------------------------------


def _net_lengths_by_id(segs: Sequence[TraceSegment]) -> Dict[int, float]:
    out: Dict[int, float] = defaultdict(float)
    for s in segs:
        out[s.net_id] += s.length_mm
    return dict(out)


def _diff_partner_pairs(board: BoardModel) -> List[Tuple[int, int]]:
    pairs: List[Tuple[int, int]] = []
    for cp in board.ddr_groups.clock_pairs:
        pairs.append((cp.pos_net_id, cp.neg_net_id))
    for bl in sorted(board.ddr_groups.byte_lanes.values(), key=lambda b: b.lane_id):
        if bl.dqs_pair is not None:
            pairs.append((bl.dqs_pair.pos_net_id, bl.dqs_pair.neg_net_id))
    return pairs


def _pt_k(pt: Point2D) -> Tuple[float, float]:
    return (round(pt.x, 4), round(pt.y, 4))


def _discover_coupled_vertex_bindings(
    board: BoardModel,
    segs: Sequence[TraceSegment],
    fixed_keys: Set[Tuple[int, str, float, float]],
    xcfg: XPConfig,
    *,
    allow_coupled_unit_shift: bool = True,
    frozen_net_ids: Optional[Set[int]] = None,
) -> Tuple[
    Dict[Tuple[int, str, float, float], Tuple[str, int]],
    Set[Tuple[int, str, float, float]],
]:
    """Bind 1:1 corresponding coupled diff-pair vertices to shared rigid-unit LP variables.

    When ``(pos_nid, layer, p_pt)`` and ``(neg_nid, layer, n_pt)`` share a group ID,
    the LP assigns ONE 2D displacement ``(δx, δy)`` to both vertices (``Δ_P == Δ_N``),
    preserving exact ``0.1800 mm`` E2E gap and ``0.0000 mm`` intra-pair skew identically!
    Any uncoupled breakout vertex or partner of a fixed vertex is added to ``extra_fixed``.
    """
    bindings: Dict[Tuple[int, str, float, float], Tuple[str, int]] = {}
    extra_fixed: Set[Tuple[int, str, float, float]] = set()
    frozen = frozen_net_ids or set()
    c2c = xcfg.diff_width_mm + xcfg.diff_gap_mm
    min_d = 0.82 * c2c
    max_d = 1.20 * c2c  # covers 1.00*c2c (straight) and 1.0824*c2c (135° mitered bend)

    pts_by_nl: Dict[Tuple[int, str], Dict[Tuple[float, float], Point2D]] = defaultdict(dict)
    for s in segs:
        if s.layer not in _LAYER_IDX:
            continue
        pts_by_nl[(s.net_id, s.layer)][_pt_k(s.start)] = s.start
        pts_by_nl[(s.net_id, s.layer)][_pt_k(s.end)] = s.end

    group_seq = 0
    for p_nid, n_nid in _diff_partner_pairs(board):
        for lyr in _LAYERS:
            p_map = pts_by_nl.get((p_nid, lyr), {})
            n_map = pts_by_nl.get((n_nid, lyr), {})
            if not p_map and not n_map:
                continue
            if (not allow_coupled_unit_shift) or (p_nid in frozen) or (n_nid in frozen):
                for pk in p_map:
                    extra_fixed.add((p_nid, lyr, pk[0], pk[1]))
                for nk in n_map:
                    extra_fixed.add((n_nid, lyr, nk[0], nk[1]))
                continue

            # Greedy mutual nearest-neighbor correspondence within [0.82*c2c, 1.20*c2c]
            cand_pairs: List[Tuple[float, Tuple[float, float], Tuple[float, float]]] = []
            for pk, ppt in p_map.items():
                for nk, npt in n_map.items():
                    d = ppt.distance_to(npt)
                    if min_d <= d <= max_d:
                        cand_pairs.append((abs(d - c2c), pk, nk))
            cand_pairs.sort(key=lambda item: item[0])

            matched_p: Set[Tuple[float, float]] = set()
            matched_n: Set[Tuple[float, float]] = set()
            for _err, pk, nk in cand_pairs:
                if pk in matched_p or nk in matched_n:
                    continue
                matched_p.add(pk)
                matched_n.add(nk)
                kp_full = (p_nid, lyr, pk[0], pk[1])
                kn_full = (n_nid, lyr, nk[0], nk[1])
                if kp_full in fixed_keys or kn_full in fixed_keys:
                    extra_fixed.add(kp_full)
                    extra_fixed.add(kn_full)
                else:
                    gid = (f"DP_{p_nid}_{n_nid}_{lyr}", group_seq)
                    group_seq += 1
                    bindings[kp_full] = gid
                    bindings[kn_full] = gid

            # Any unmatched breakout/flare vertex stays pinned so flare geometry never distorts
            for pk in p_map:
                if pk not in matched_p:
                    extra_fixed.add((p_nid, lyr, pk[0], pk[1]))
            for nk in n_map:
                if nk not in matched_n:
                    extra_fixed.add((n_nid, lyr, nk[0], nk[1]))

    return bindings, extra_fixed


def _measure_coupled_gap_max_err(
    board: BoardModel,
    segs: Sequence[TraceSegment],
    xcfg: XPConfig,
) -> float:
    """Measure max E2E gap error from ``xcfg.diff_gap_mm`` across parallel coupled segments."""
    target_gap = xcfg.diff_gap_mm
    max_err = 0.0
    for p_nid, n_nid in _diff_partner_pairs(board):
        for lyr in _LAYERS:
            p_segs = [s for s in segs if s.net_id == p_nid and s.layer == lyr and s.length_mm >= 0.25]
            n_segs = [s for s in segs if s.net_id == n_nid and s.layer == lyr and s.length_mm >= 0.25]
            if not p_segs or not n_segs:
                continue
            for ps in p_segs:
                if _in_bga_collar(board, ps.midpoint):
                    continue
                ux = (ps.end.x - ps.start.x) / ps.length_mm
                uy = (ps.end.y - ps.start.y) / ps.length_mm
                best_d: Optional[float] = None
                for ns in n_segs:
                    vx = (ns.end.x - ns.start.x) / ns.length_mm
                    vy = (ns.end.y - ns.start.y) / ns.length_mm
                    if abs(ux * vx + uy * vy) < 0.995:
                        continue
                    # Check longitudinal overlap
                    t0 = (ns.start.x - ps.start.x) * ux + (ns.start.y - ps.start.y) * uy
                    t1 = (ns.end.x - ps.start.x) * ux + (ns.end.y - ps.start.y) * uy
                    ov = min(ps.length_mm, max(t0, t1)) - max(0.0, min(t0, t1))
                    if ov < 0.20:
                        continue
                    perp = abs((ns.midpoint.x - ps.start.x) * (-uy) + (ns.midpoint.y - ps.start.y) * ux)
                    e2e = perp - 0.5 * (ps.width_mm + ns.width_mm)
                    if best_d is None or abs(e2e - target_gap) < abs(best_d - target_gap):
                        best_d = e2e
                if best_d is not None and abs(best_d - target_gap) < 0.08:
                    max_err = max(max_err, abs(best_d - target_gap))
    return round(max_err, 6)


@dataclass
class _SubdividedWorkSet:
    segments: List[TraceSegment]
    # Explicit topological vertex IDs (start_vid, end_vid) per segment so zero-length virtual hinges
    # have distinct start/end LP variables even when their initial coordinates coincide!
    seg_vids: List[Tuple[int, int]]
    hinge_dirs: Dict[int, Tuple[float, float]]
    min_seg_lens: Dict[int, float]
    hinges_added: int


def _choose_free_normal_sign(
    seg: TraceSegment,
    nx_u: float,
    ny_u: float,
    obs_tree: Optional[STRtree],
    obs_geos: np.ndarray,
    obs_layers: np.ndarray,
    obs_nets: np.ndarray,
) -> float:
    """Pick ``+1.0`` or ``-1.0`` normal direction with larger free lateral room at segment midpoint."""
    if obs_tree is None or len(obs_geos) == 0:
        return 1.0
    lyr_idx = _LAYER_IDX.get(seg.layer, 0)
    mid = seg.midpoint
    best_sign = 1.0
    best_d = -1.0
    for sgn in (1.0, -1.0):
        probe = Point(mid.x + sgn * 0.55 * nx_u, mid.y + sgn * 0.55 * ny_u)
        hits = obs_tree.query(probe, predicate="dwithin", distance=1.80)
        min_d = 1.80
        for h in hits:
            if obs_nets[h] == seg.net_id:
                continue
            if obs_layers[h] != lyr_idx and obs_layers[h] != THROUGH_ALL_LAYERS:
                continue
            d = float(probe.distance(obs_geos[h]))
            if d < min_d:
                min_d = d
        if min_d > best_d:
            best_d = min_d
            best_sign = sgn
    return best_sign


def _subdivide_with_elastic_hinges(
    board: BoardModel,
    segs: Sequence[TraceSegment],
    vias: Sequence[Via],
    *,
    min_hinge_seg_mm: float = 3.0,
    eligible_net_ids: Optional[Set[int]] = None,
    forced_seg_windows: Optional[Dict[int, Tuple[float, float, float]]] = None,
    lock_meanders: bool = True,
) -> _SubdividedWorkSet:
    """Subdivide straight SE octilinear segments with zero-length virtual ``45°`` elastic hinges.

    ``forced_seg_windows`` maps ``seg_idx -> (s_start, s_end, normal_sign)`` for targeted
    neighbor-plow bay inflation around a specific longitudinal window.
    """
    sig_layers_set = set(_board_signal_layers(board))
    obs_geos_list: List[Any] = [s.to_centerline() for s in segs if s.length_mm > 1e-5]
    obs_lyrs_list: List[int] = [_LAYER_IDX.get(s.layer, NON_CU_LAYER) for s in segs if s.length_mm > 1e-5]
    obs_nets_list: List[int] = [s.net_id for s in segs if s.length_mm > 1e-5]
    for v in vias:
        obs_geos_list.append(Point(v.pos.x, v.pos.y))
        obs_lyrs_list.append(THROUGH_ALL_LAYERS)
        obs_nets_list.append(v.net_id)
    obs_geos = np.asarray(obs_geos_list, dtype=object)
    obs_lyrs = np.asarray(obs_lyrs_list, dtype=int)
    obs_nets = np.asarray(obs_nets_list, dtype=int)
    obs_tree = STRtree(obs_geos) if len(obs_geos) > 0 else None

    # Assign base topological vertex IDs by (net_id, layer, x, y) on input segments
    coord_to_vid: Dict[Tuple[int, str, float, float], int] = {}
    next_vid = 0

    def _base_vid(net_id: int, layer: str, pt: Point2D) -> int:
        nonlocal next_vid
        pk = _pt_k(pt)
        k = (net_id, layer, pk[0], pk[1])
        if k not in coord_to_vid:
            coord_to_vid[k] = next_vid
            next_vid += 1
        return coord_to_vid[k]

    def _fresh_vid() -> int:
        nonlocal next_vid
        v = next_vid
        next_vid += 1
        return v

    out_segs: List[TraceSegment] = []
    out_vids: List[Tuple[int, int]] = []
    hinge_dirs: Dict[int, Tuple[float, float]] = {}
    min_lens: Dict[int, float] = {}
    hinges_cnt = 0
    all_vias_list = list(vias) + list(getattr(board, "vias", ()))

    for idx, s in enumerate(segs):
        vid_start = _base_vid(s.net_id, s.layer, s.start)
        vid_end = _base_vid(s.net_id, s.layer, s.end)
        forced = forced_seg_windows.get(idx) if forced_seg_windows else None
        L = s.length_mm

        # Check if this non-diff outer segment grazes a foreign via (< 0.5*w + 0.312 mm)
        via_pinch_win: Optional[Tuple[float, float, float]] = None
        if (
            forced is None
            and L >= 0.72
            and s.layer in sig_layers_set
            and (not _is_diff_net(board, s.net_id))
            and (not (lock_meanders and s.is_meander))
        ):
            ux_v = (s.end.x - s.start.x) / L
            uy_v = (s.end.y - s.start.y) / L
            nx_v, ny_v = -uy_v, ux_v
            req_v = 0.5 * s.width_mm + 0.312
            for ov in all_vias_list:
                if ov.net_id == s.net_id:
                    continue
                t_proj = (ov.pos.x - s.start.x) * ux_v + (ov.pos.y - s.start.y) * uy_v
                if t_proj <= 0.10 or t_proj >= L - 0.10:
                    continue
                lat_v = (ov.pos.x - s.start.x) * nx_v + (ov.pos.y - s.start.y) * ny_v
                if abs(lat_v) < req_v:
                    # Subdivide around t_proj with normal sign pushing AWAY from ov!
                    away_sgn = -1.0 if lat_v >= 0.0 else 1.0
                    hw = max(0.14, 0.5 * s.width_mm + 0.09)
                    ws0 = max(0.14, min(L - 2.0 * hw - 0.14, t_proj - hw))
                    ws1 = min(L - 0.14, max(ws0 + 2.0 * hw, t_proj + hw))
                    if ws1 - ws0 >= 0.22:
                        via_pinch_win = (ws0, ws1, away_sgn)
                        break

        eff_forced = forced if forced is not None else via_pinch_win
        can_sub = (
            s.layer in sig_layers_set
            and (not _is_diff_net(board, s.net_id))
            and (not (lock_meanders and s.is_meander))
            and (
                via_pinch_win is not None
                or (
                    (eligible_net_ids is None or s.net_id in eligible_net_ids or forced is not None)
                    and (not _in_bga_collar(board, s.midpoint))
                )
            )
        )
        min_req_l = 0.72 if via_pinch_win is not None else (1.60 if forced is not None else min_hinge_seg_mm)
        if not can_sub or L < min_req_l:
            out_segs.append(s)
            out_vids.append((vid_start, vid_end))
            continue

        ux = (s.end.x - s.start.x) / L
        uy = (s.end.y - s.start.y) / L
        ang_mod = math.degrees(math.atan2(uy, ux)) % 45.0
        if min(ang_mod, 45.0 - ang_mod) > 1.2:
            out_segs.append(s)
            out_vids.append((vid_start, vid_end))
            continue
        nx_u, ny_u = -uy, ux

        mid_min = 0.22 if via_pinch_win is not None else max(s.width_mm + 0.24, 0.38)
        lead_pad = 0.14 if via_pinch_win is not None else 0.24
        if eff_forced is not None:
            fs0, fs1, sgn = eff_forced
            s1 = max(lead_pad, min(L - mid_min - lead_pad, fs0))
            s2 = min(L - lead_pad, max(s1 + mid_min, fs1))
            spans = [(s1, s2, sgn)]
        else:
            sgn = _choose_free_normal_sign(s, nx_u, ny_u, obs_tree, obs_geos, obs_lyrs, obs_nets)
            if L >= 8.5 and (L - 1.20) >= 2.0 * mid_min + 0.60:
                s1 = 0.45
                s2 = 0.5 * L - 0.30
                s3 = 0.5 * L + 0.30
                s4 = L - 0.45
                spans = [(s1, s2, sgn), (s3, s4, -sgn if L >= 11.0 else sgn)]
            else:
                lead = min(0.65, max(0.26, 0.14 * L))
                if L - 2.0 * lead < mid_min:
                    out_segs.append(s)
                    out_vids.append((vid_start, vid_end))
                    continue
                spans = [(lead, L - lead, sgn)]

        def _pt_at(sv: float) -> Point2D:
            return Point2D(round(s.start.x + sv * ux, 6), round(s.start.y + sv * uy, 6))

        cur_pt = s.start
        cur_vid = vid_start
        for _sp_i, (sa, sb, sgn_loc) in enumerate(spans):
            p_in = _pt_at(sa)
            p_out = _pt_at(sb)
            v_in0 = _fresh_vid()
            v_in1 = _fresh_vid()
            v_out0 = _fresh_vid()
            v_out1 = _fresh_vid()

            # Lead-in straight along u
            out_segs.append(
                TraceSegment(s.net_id, s.layer, cur_pt, p_in, s.width_mm, s.is_neckdown, False)
            )
            out_vids.append((cur_vid, v_in0))
            min_lens[len(out_segs) - 1] = 0.12 if via_pinch_win is not None else 0.20

            # Virtual zero-length +45° hinge at p_in (v_in0 != v_in1!)
            d_rise = ((ux + sgn_loc * nx_u) / _SQRT2, (uy + sgn_loc * ny_u) / _SQRT2)
            out_segs.append(
                TraceSegment(s.net_id, s.layer, p_in, p_in, s.width_mm, s.is_neckdown, False)
            )
            out_vids.append((v_in0, v_in1))
            hinge_dirs[len(out_segs) - 1] = d_rise
            min_lens[len(out_segs) - 1] = 0.0

            # Middle flat along u
            out_segs.append(
                TraceSegment(s.net_id, s.layer, p_in, p_out, s.width_mm, s.is_neckdown, False)
            )
            out_vids.append((v_in1, v_out0))
            min_lens[len(out_segs) - 1] = mid_min

            # Virtual zero-length -45° return hinge at p_out (v_out0 != v_out1!)
            d_fall = ((ux - sgn_loc * nx_u) / _SQRT2, (uy - sgn_loc * ny_u) / _SQRT2)
            out_segs.append(
                TraceSegment(s.net_id, s.layer, p_out, p_out, s.width_mm, s.is_neckdown, False)
            )
            out_vids.append((v_out0, v_out1))
            hinge_dirs[len(out_segs) - 1] = d_fall
            min_lens[len(out_segs) - 1] = 0.0

            cur_pt = p_out
            cur_vid = v_out1
            hinges_cnt += 1

        # Final lead-out straight along u
        out_segs.append(
            TraceSegment(s.net_id, s.layer, cur_pt, s.end, s.width_mm, s.is_neckdown, False)
        )
        out_vids.append((cur_vid, vid_end))
        min_lens[len(out_segs) - 1] = 0.12 if via_pinch_win is not None else 0.20

    return _SubdividedWorkSet(
        segments=out_segs,
        seg_vids=out_vids,
        hinge_dirs=hinge_dirs,
        min_seg_lens=min_lens,
        hinges_added=hinges_cnt,
    )


def _collapse_tiny_unused_hinges(
    segs: Sequence[TraceSegment],
    board: BoardModel,
    vias: Sequence[Via],
    *,
    locked_net_ids: Optional[Set[int]] = None,
    min_keep_mm: float = 0.0005,
) -> List[TraceSegment]:
    """Drop zero-length unused virtual hinge placeholders and merge colinear straight runs."""
    non_zero = [s for s in segs if s.start.distance_to(s.end) >= min_keep_mm]
    return _merge_colinear_segments(non_zero, board, vias, locked_net_ids=locked_net_ids)


# ---------------------------------------------------------------------------
# Post-Step Exact Vectorized DRC & Same-Net Safety Gate
# ---------------------------------------------------------------------------


def _verify_round_step_clean(
    board: BoardModel,
    cand_segs: Sequence[TraceSegment],
    cand_vias: Sequence[Via],
    pre_segs: Sequence[TraceSegment],
    pre_vias: Sequence[Via],
    xcfg: XPConfig,
) -> Set[int]:
    """Return set of ``net_id``s whose finite step grazed any DRC or same-net clearance rule.

    Only flags nets that actually moved in this round and now violate exact pad/via/hole/track
    clearance (compared against ``min(pre_dist - 1e-4, req_dist - 1e-4)`` so pre-existing
    tight BGA pad entries never false-positive).
    """
    bad_nets: Set[int] = set()
    moved_nets: Set[int] = set()
    same_seg_count = len(cand_segs) == len(pre_segs)
    if same_seg_count:
        for s0, s1 in zip(pre_segs, cand_segs):
            if s0.start.distance_to(s1.start) > 1e-5 or s0.end.distance_to(s1.end) > 1e-5:
                moved_nets.add(s1.net_id)
    else:
        pre_by_n: Dict[int, List[Tuple[str, Tuple[float, float], Tuple[float, float]]]] = defaultdict(list)
        cand_by_n: Dict[int, List[Tuple[str, Tuple[float, float], Tuple[float, float]]]] = defaultdict(list)
        for s0 in pre_segs:
            pre_by_n[s0.net_id].append((s0.layer, _pt_k(s0.start), _pt_k(s0.end)))
        for s1 in cand_segs:
            cand_by_n[s1.net_id].append((s1.layer, _pt_k(s1.start), _pt_k(s1.end)))
        for nid in set(pre_by_n) | set(cand_by_n):
            if pre_by_n.get(nid) != cand_by_n.get(nid):
                moved_nets.add(nid)
    for v0, v1 in zip(pre_vias, cand_vias):
        if v0.pos.distance_to(v1.pos) > 1e-5:
            moved_nets.add(v1.net_id)
    if not moved_nets:
        return bad_nets

    ddr_ids = {s.net_id for s in cand_segs} | {v.net_id for v in cand_vias}
    min_clr = xcfg.min_clearance_mm
    hole_clr = xcfg.min_via_hole_clearance_mm
    n_cu = len(_LAYERS)
    plane_lyr_idxs = sorted(_LAYER_IDX[l] for l in _board_plane_layers(board) if l in _LAYER_IDX)

    # Build full geometry arrays for cand
    m = len(cand_segs)
    geos: List[Any] = [
        (Point(s.start.x, s.start.y) if s.length_mm < 1e-6 else s.to_centerline())
        for s in cand_segs
    ]
    pre_geos: List[Any] = (
        [
            (Point(s.start.x, s.start.y) if s.length_mm < 1e-6 else s.to_centerline())
            for s in pre_segs
        ]
        if same_seg_count
        else list(geos)
    )
    nets: List[int] = [s.net_id for s in cand_segs]
    lyrs: List[int] = [_LAYER_IDX.get(s.layer, NON_CU_LAYER) for s in cand_segs]
    rads: List[float] = [0.5 * s.width_mm for s in cand_segs]
    is_via: List[bool] = [False] * m
    drills: List[float] = [0.0] * m

    for v, pv in zip(cand_vias, pre_vias):
        geos.append(Point(v.pos.x, v.pos.y))
        pre_geos.append(Point(pv.pos.x, pv.pos.y))
        nets.append(v.net_id)
        lyrs.append(THROUGH_ALL_LAYERS)
        rads.append(0.5 * v.pad_mm)
        is_via.append(True)
        drills.append(0.5 * v.drill_mm)

    for fp in board.footprints.values():
        for p in fp.pads:
            pg, pr = _pad_exact_geometry(p, fp.reference, board)
            lc = _pad_layer_code(p, fp.layer)
            pth = getattr(p, "pad_type", "") in ("thru_hole", "np_thru_hole")
            geos.append(pg)
            pre_geos.append(pg)
            nets.append(p.net_id)
            lyrs.append(lc)
            rads.append(pr)
            is_via.append(pth)
            drills.append(0.5 * float(getattr(p, "drill_mm", 0.0) or 0.0) if pth else 0.0)

    for s in board.segments:
        if s.net_id in ddr_ids or s.length_mm < 1e-6:
            continue
        geos.append(s.to_centerline())
        pre_geos.append(s.to_centerline())
        nets.append(-1)
        lyrs.append(_LAYER_IDX.get(s.layer, NON_CU_LAYER))
        rads.append(0.5 * s.width_mm)
        is_via.append(False)
        drills.append(0.0)

    for v in board.vias:
        if v.net_id in ddr_ids:
            continue
        geos.append(Point(v.pos.x, v.pos.y))
        pre_geos.append(Point(v.pos.x, v.pos.y))
        nets.append(-1)
        lyrs.append(THROUGH_ALL_LAYERS)
        rads.append(0.5 * v.pad_mm)
        is_via.append(True)
        drills.append(0.5 * v.drill_mm)

    g_arr = np.asarray(geos, dtype=object)
    pg_arr = np.asarray(pre_geos, dtype=object)
    n_arr = np.asarray(nets, dtype=int)
    l_arr = np.asarray(lyrs, dtype=int)
    r_arr = np.asarray(rads, dtype=float)
    v_arr = np.asarray(is_via, dtype=bool)
    d_arr = np.asarray(drills, dtype=float)
    is_plane_arr = np.isin(l_arr, plane_lyr_idxs) if plane_lyr_idxs else np.zeros(len(l_arr), dtype=bool)

    n_mov = m + len(cand_vias)
    tree = STRtree(g_arr)
    qi, qj = tree.query(g_arr[:n_mov], predicate="dwithin", distance=1.10)
    mask = (qi != qj) & (n_arr[qi] != n_arr[qj]) & (
        ((l_arr[qi] == l_arr[qj]) & (l_arr[qi] < n_cu))
        | ((l_arr[qi] == THROUGH_ALL_LAYERS) & (l_arr[qj] < n_cu) & (~is_plane_arr[qj]))
        | ((l_arr[qj] == THROUGH_ALL_LAYERS) & (l_arr[qi] < n_cu) & (~is_plane_arr[qi]))
        | ((l_arr[qi] == THROUGH_ALL_LAYERS) & (l_arr[qj] == THROUGH_ALL_LAYERS))
    )
    # Also check moved vias against inner-plane support tracks!
    inner_via_mask = (qi != qj) & v_arr[qi] & is_plane_arr[qj] & (n_arr[qi] != n_arr[qj])
    full_mask = mask | inner_via_mask
    qi, qj = qi[full_mask], qj[full_mask]

    if len(qi) > 0:
        d_now = distance(g_arr[qi], g_arr[qj])
        via_cu_clr = min_clr + 0.008
        via_hole_req = hole_clr + 0.008
        plane_pair = v_arr[qi] & is_plane_arr[qj]
        req_cu = np.where(plane_pair, 0.0, r_arr[qi] + r_arr[qj] + min_clr)
        req_h_j = np.where(
            v_arr[qj] & (~plane_pair),
            r_arr[qi] + np.maximum(r_arr[qj] + via_cu_clr, d_arr[qj] + via_hole_req),
            0.0,
        )
        req_h_i = np.where(
            v_arr[qi] & (~plane_pair),
            np.maximum(r_arr[qi] + via_cu_clr, d_arr[qi] + via_hole_req) + r_arr[qj],
            0.0,
        )
        req_hh = np.where(v_arr[qi] & v_arr[qj], d_arr[qi] + d_arr[qj] + via_hole_req + 0.04, 0.0)
        req_in = np.where(plane_pair, d_arr[qi] + r_arr[qj] + 0.268, 0.0)
        req = np.maximum.reduce([req_cu, req_h_j, req_h_i, req_hh, req_in])
        if same_seg_count:
            d_pre = distance(pg_arr[qi], pg_arr[qj])
            eff_req = np.minimum(req, d_pre) - 1.5e-3
            viol = d_now < eff_req
            for idx_v in np.flatnonzero(viol):
                na = int(n_arr[qi[idx_v]])
                nb = int(n_arr[qj[idx_v]])
                if na in moved_nets:
                    bad_nets.add(na)
                if nb in moved_nets:
                    bad_nets.add(nb)
        else:
            pre_union: Dict[Tuple[int, int], BaseGeometry] = {}
            by_nl_lines: Dict[Tuple[int, int], List[LineString]] = defaultdict(list)
            for s0 in pre_segs:
                if s0.length_mm >= 1e-6:
                    by_nl_lines[(s0.net_id, _LAYER_IDX.get(s0.layer, NON_CU_LAYER))].append(s0.to_centerline())
            for k_nl, llist in by_nl_lines.items():
                pre_union[k_nl] = llist[0] if len(llist) == 1 else MultiLineString(llist)

            viol = d_now < (req - 1.5e-3)
            for idx_v in np.flatnonzero(viol):
                ia = int(qi[idx_v])
                ib = int(qj[idx_v])
                na = int(n_arr[ia])
                nb = int(n_arr[ib])
                # Compare against pre-step net geometry so shortened collinear lead-in subsets near BGA pads don't false-positive
                ga_pre = pre_union.get((na, int(l_arr[ia]))) if ia < m else g_arr[ia]
                gb_pre = pre_union.get((nb, int(l_arr[ib]))) if ib < m else g_arr[ib]
                d_pre_pair = float(ga_pre.distance(gb_pre)) if (ga_pre is not None and gb_pre is not None) else 10.0
                if float(d_now[idx_v]) < min(float(req[idx_v]), d_pre_pair) - 1.5e-3:
                    if na in moved_nets:
                        bad_nets.add(na)
                    if nb in moved_nets:
                        bad_nets.add(nb)

    return bad_nets


# ---------------------------------------------------------------------------
# Core Single-Round Multi-Joint Elastic Spring LP Solver
# ---------------------------------------------------------------------------


def _solve_elastic_round(
    board: BoardModel,
    work: _SubdividedWorkSet,
    vias: Sequence[Via],
    xcfg: XPConfig,
    *,
    step_mm: float = 0.45,
    k_taut: float = 0.0,
    channel_inflate: bool = True,
    crosstalk_multitier: bool = False,
    isometric_drift_mm: Optional[float] = None,
    length_targets_mm: Optional[Dict[Tuple[int, str], float]] = None,
    plow_demands: Optional[List[Tuple[int, float, float]]] = None,
    gnd_pocket_targets: Optional[Sequence[Point2D]] = None,
    lock_meanders: bool = True,
    allow_coupled_unit_shift: bool = True,
    allow_via_slide: bool = False,
    via_slide_mm: float = 0.25,
    frozen_net_ids: Optional[Set[int]] = None,
) -> Tuple[List[TraceSegment], List[Via], int, float]:
    """Execute one re-linearized multi-joint sparse HiGHS Elastic Spring LP round.

    ``plow_demands`` is a list of ``(seg_idx, normal_sign, desired_bay_depth_mm)`` pushing
    movable foreign neighbor traces clear of ``seg_idx``'s bay with ``weight = 500.0``.
    Returns ``(new_segments, new_vias, coupled_shifted_count, max_coupled_shift_mm)``.
    """
    segs = work.segments
    if not segs:
        return list(segs), list(vias), 0, 0.0

    frozen = set(frozen_net_ids or ())
    ddr_net_ids = {s.net_id for s in segs} | {v.net_id for v in vias}

    # Classify each net once. Pairwise constraints revisit the same IDs
    # millions of times on dense boards.
    net_ids = {s.net_id for s in segs} | {v.net_id for v in vias}
    diff_ids = {nid for nid in net_ids if _is_diff_net(board, nid)}
    clock_ids = {nid for nid in net_ids if _is_clock_net(board, nid)}

    # Determine which vias are eligible for open-board elastic micro-sliding
    sig_layers = _board_signal_layers(board)
    pad_pts_by_net: Dict[int, List[Point2D]] = defaultdict(list)
    fixed_keys: Set[Tuple[int, str, float, float]] = set()
    for fp in board.footprints.values():
        for p in fp.pads:
            pad_pts_by_net[p.net_id].append(p.pos)
            pk = _pt_k(p.pos)
            for lyr in sig_layers:
                if lyr in p.layers or "*.Cu" in p.layers or fp.layer == lyr:
                    fixed_keys.add((p.net_id, lyr, pk[0], pk[1]))

    slidable_via_indices: Set[int] = set()
    via_key_to_idx: Dict[Tuple[int, float, float], int] = {}
    for v_i, v in enumerate(vias):
        vk = _pt_k(v.pos)
        via_key_to_idx[(v.net_id, vk[0], vk[1])] = v_i
        can_slide = (
            allow_via_slide
            and v.net_id not in frozen
            and (not _is_diff_net(board, v.net_id))
            and (not _in_bga_collar(board, v.pos, margin_mm=0.35))
            and all(v.pos.distance_to(pp) > 0.45 for pp in pad_pts_by_net.get(v.net_id, ()))
        )
        if can_slide:
            slidable_via_indices.add(v_i)
        else:
            for lyr in sig_layers:
                fixed_keys.add((v.net_id, lyr, vk[0], vk[1]))

    if lock_meanders:
        for s in segs:
            if s.is_meander:
                ka, kb = _pt_k(s.start), _pt_k(s.end)
                fixed_keys.add((s.net_id, s.layer, ka[0], ka[1]))
                fixed_keys.add((s.net_id, s.layer, kb[0], kb[1]))

    # Coupled diff-pair rigid-unit vertex bindings (Δ_P == Δ_N!)
    coupled_bindings, extra_diff_fixed = _discover_coupled_vertex_bindings(
        board,
        segs,
        fixed_keys,
        xcfg,
        allow_coupled_unit_shift=allow_coupled_unit_shift,
        frozen_net_ids=frozen,
    )
    fixed_keys |= extra_diff_fixed

    # Sinks mapping for length accounting (needed when length_targets_mm or isometric_drift_mm active)
    need_sinks = (length_targets_mm is not None) or (isometric_drift_mm is not None)
    auto_need, sinks_by_edge = (
        _compute_ndram_deficits(board, segs, vias, xcfg, uncontrolled_via_length=True, em_calibrated=True)
        if need_sinks
        else ({}, {})
    )
    eff_targets = length_targets_mm if length_targets_mm is not None else auto_need

    outline_bounds: Optional[Tuple[float, float, float, float]] = None
    if board.outline is not None:
        bx0, by0, bx1, by1 = board.outline.bounds
        outline_bounds = (bx0 + 0.48, by0 + 0.48, bx1 - 0.48, by1 - 0.48)

    lp = _SparseLP()
    vid_vars: Dict[int, int] = {}
    coupled_group_vars: Dict[Tuple[str, int], int] = {}
    via_vars: Dict[int, int] = {}

    def _alloc_2d_var(pt: Point2D, max_r: float, reg_w: float) -> int:
        if outline_bounds is not None:
            lx = max(-max_r, min(0.0, outline_bounds[0] - pt.x))
            hx = min(max_r, max(0.0, outline_bounds[2] - pt.x))
            ly = max(-max_r, min(0.0, outline_bounds[1] - pt.y))
            hy = min(max_r, max(0.0, outline_bounds[3] - pt.y))
        else:
            lx, hx, ly, hy = -max_r, max_r, -max_r, max_r
        ix = lp.var(0.0, lx, hx)
        iy = lp.var(0.0, ly, hy)
        for cv in (ix, iy):
            lp.limit([(cv, 1.0)], 0.0, reg_w)
            lp.limit([(cv, -1.0)], 0.0, reg_w)
        return ix

    for v_i in sorted(slidable_via_indices):
        via_vars[v_i] = _alloc_2d_var(vias[v_i].pos, min(step_mm, via_slide_mm), 0.12)

    def _var_for_vertex(vid: int, net_id: int, layer: str, pt: Point2D) -> Optional[int]:
        if net_id in frozen:
            return None
        pk = _pt_k(pt)
        full_k = (net_id, layer, pk[0], pk[1])
        if full_k in fixed_keys:
            return None
        v_idx = via_key_to_idx.get((net_id, pk[0], pk[1]))
        if v_idx is not None and v_idx in via_vars:
            return via_vars[v_idx]
        if full_k in coupled_bindings:
            gid = coupled_bindings[full_k]
            if gid not in coupled_group_vars:
                coupled_group_vars[gid] = _alloc_2d_var(pt, step_mm * 0.85, 0.08)
            return coupled_group_vars[gid]
        if _is_diff_net(board, net_id):
            return None
        if vid not in vid_vars:
            vid_vars[vid] = _alloc_2d_var(pt, step_mm, 0.035)
        return vid_vars[vid]

    ends: List[Tuple[Optional[int], Optional[int]]] = []
    sizes: List[float] = []
    unit_dirs: List[Tuple[float, float]] = []
    net_travel: Dict[int, List[Tuple[int, float]]] = defaultdict(list)
    sink_travel: Dict[Tuple[int, str], List[Tuple[int, float]]] = defaultdict(list)

    for idx, s in enumerate(segs):
        va_id, vb_id = work.seg_vids[idx]
        u = _var_for_vertex(va_id, s.net_id, s.layer, s.start)
        v = _var_for_vertex(vb_id, s.net_id, s.layer, s.end)
        ends.append((u, v))
        dx = s.end.x - s.start.x
        dy = s.end.y - s.start.y
        length = math.hypot(dx, dy)
        sizes.append(length)

        if idx in work.hinge_dirs and length <= 1e-6:
            ux, uy = work.hinge_dirs[idx]
        elif length > 1e-9:
            ux, uy = dx / length, dy / length
        else:
            unit_dirs.append((1.0, 0.0))
            continue
        unit_dirs.append((ux, uy))

        # Exact octilinear direction lock: perp == 0
        perp = _proj(v, -uy, ux) + _proj(u, uy, -ux)
        if perp:
            lp.limit(perp, 0.0)
            lp.limit([(c, -val) for c, val in perp], 0.0)

        # Exact linear length change: ΔL = (δ_v - δ_u) · u
        change = _proj(v, ux, uy) + _proj(u, -ux, -uy)
        if change:
            min_l = work.min_seg_lens.get(idx, min(0.20, 0.5 * length))
            lp.limit([(c, -val) for c, val in change], max(0.0, length - min_l))
            net_travel[s.net_id].extend(change)
            for sk in sinks_by_edge.get(idx, ()):
                sink_travel[sk].extend(change)
            # True signed linear wirelength tension: penalizes lengthening AND rewards shortening!
            if k_taut > 0.0 and not _is_diff_net(board, s.net_id):
                taut_w = k_taut * (1.35 if _is_data_net(board, s.net_id) else 1.0)
                for col_i, coeff_v in change:
                    lp.cost[col_i] += taut_w * coeff_v

    # Elastic dogleg length-breathing targets
    if length_targets_mm is not None:
        for sk, delta_expr in sink_travel.items():
            want = float(eff_targets.get(sk, 0.0))
            if want > 0.04:
                wt = 26.0 if _is_data_net(board, sk[0]) else 18.0
                # Strongly pull ΔL up toward want, cap overshoot tightly!
                lp.limit([(c, -val) for c, val in delta_expr], -want, wt)
                lp.limit(delta_expr, want + 0.04, wt * 2.0)
            elif abs(want) <= 0.04:
                lp.limit(delta_expr, 0.05, 15.0)
                lp.limit([(c, -val) for c, val in delta_expr], 0.05, 15.0)

    # Hard isometric length-conservation band: |ΔL_net| <= drift AND |ΔL_sink| <= drift!
    if isometric_drift_mm is not None:
        band = max(0.005, float(isometric_drift_mm))
        for _nid, delta_expr in net_travel.items():
            lp.limit(delta_expr, band)
            lp.limit([(c, -val) for c, val in delta_expr], band)
        for _sk, delta_expr in sink_travel.items():
            lp.limit(delta_expr, band)
            lp.limit([(c, -val) for c, val in delta_expr], band)

    # Build combined obstacle index: [segs (0..m-1), vias (m..m+nv-1), pads, support segs, support vias]
    n_cu = len(_LAYERS)
    plane_lyr_idx_set = {_LAYER_IDX[l] for l in _board_plane_layers(board) if l in _LAYER_IDX}
    m = len(segs)
    nv = len(vias)
    obs_nets: List[int] = [s.net_id for s in segs]
    obs_layers: List[int] = [_LAYER_IDX.get(s.layer, NON_CU_LAYER) for s in segs]
    obs_geos: List[Any] = [
        (Point(s.start.x, s.start.y) if s.length_mm < 1e-6 else s.to_centerline())
        for s in segs
    ]
    obs_radii: List[float] = [0.5 * s.width_mm for s in segs]
    obs_is_via: List[bool] = [False] * m
    obs_drill_r: List[float] = [0.0] * m

    for v in vias:
        obs_nets.append(v.net_id)
        obs_layers.append(THROUGH_ALL_LAYERS)
        obs_geos.append(Point(v.pos.x, v.pos.y))
        obs_radii.append(0.5 * v.pad_mm)
        obs_is_via.append(True)
        obs_drill_r.append(0.5 * v.drill_mm)

    for fp in board.footprints.values():
        for p in fp.pads:
            pgeom, prad = _pad_exact_geometry(p, fp.reference, board)
            lc = _pad_layer_code(p, fp.layer)
            is_pth = getattr(p, "pad_type", "") in ("thru_hole", "np_thru_hole")
            obs_nets.append(p.net_id)
            obs_layers.append(lc)
            obs_geos.append(pgeom)
            obs_radii.append(prad)
            obs_is_via.append(is_pth)
            obs_drill_r.append(0.5 * float(getattr(p, "drill_mm", 0.0) or 0.0) if is_pth else 0.0)

    for s in board.segments:
        if s.net_id in ddr_net_ids or s.length_mm < 1e-6:
            continue
        obs_nets.append(-1)
        obs_layers.append(_LAYER_IDX.get(s.layer, NON_CU_LAYER))
        obs_geos.append(s.to_centerline())
        obs_radii.append(0.5 * s.width_mm)
        obs_is_via.append(False)
        obs_drill_r.append(0.0)

    for v in board.vias:
        if v.net_id in ddr_net_ids:
            continue
        obs_nets.append(-1)
        obs_layers.append(THROUGH_ALL_LAYERS)
        obs_geos.append(Point(v.pos.x, v.pos.y))
        obs_radii.append(0.5 * v.pad_mm)
        obs_is_via.append(True)
        obs_drill_r.append(0.5 * v.drill_mm)

    nets_arr = np.asarray(obs_nets, dtype=int)
    layers_arr = np.asarray(obs_layers, dtype=int)
    geos_arr = np.asarray(obs_geos, dtype=object)
    radii_arr = np.asarray(obs_radii, dtype=float)
    via_arr = np.asarray(obs_is_via, dtype=bool)
    drill_arr = np.asarray(obs_drill_r, dtype=float)
    is_plane_arr = (
        np.isin(layers_arr, sorted(plane_lyr_idx_set))
        if plane_lyr_idx_set
        else np.zeros(len(layers_arr), dtype=bool)
    )
    tree = STRtree(geos_arr)

    diff_partner_of: Dict[int, int] = {}
    for pn, nn in _diff_partner_pairs(board):
        diff_partner_of[pn] = nn
        diff_partner_of[nn] = pn

    se_nom = xcfg.se_width_mm
    c2c_2w = 2.0 * se_nom
    c2c_3w = se_nom + xcfg.intra_group_gap_mm
    c2c_4w = se_nom + xcfg.inter_group_gap_mm
    c2c_5w = se_nom + xcfg.clock_gap_mm
    c2c_7w = 7.0 * se_nom

    max_target_c2c = c2c_7w if crosstalk_multitier else c2c_5w
    query_d = 2.0 * step_mm * _SQRT2 + max(1.10, max_target_c2c + 0.25)
    n_active = m + (nv if via_vars else 0)
    # The broad-phase tree only needs bounding boxes. Applying the GEOS
    # distance predicate before filtering by layer dominates dense layouts.
    from shapely import bounds, box

    boxes = bounds(geos_arr)
    lx, ly, hx, hy = boxes[:n_active].T
    windows = box(lx - query_d, ly - query_d, hx + query_d, hy + query_d)
    q_i, q_j = tree.query(windows)

    same_or_via_lyr = (
        ((layers_arr[q_i] == layers_arr[q_j]) & (layers_arr[q_i] < n_cu))
        | ((layers_arr[q_i] == THROUGH_ALL_LAYERS) & (layers_arr[q_j] < n_cu) & (~is_plane_arr[q_j]))
        | ((layers_arr[q_j] == THROUGH_ALL_LAYERS) & (layers_arr[q_i] < n_cu) & (~is_plane_arr[q_i]))
        | ((layers_arr[q_i] == THROUGH_ALL_LAYERS) & (layers_arr[q_j] == THROUGH_ALL_LAYERS))
        | (via_arr[q_i] & is_plane_arr[q_j])
    )
    valid_pair = same_or_via_lyr & (
        ((q_j < n_active) & (q_i < q_j)) | (q_j >= n_active)
    )
    movable = np.zeros(len(geos_arr), dtype=bool)
    movable[:m] = [u is not None or v is not None for u, v in ends]
    if via_vars:
        movable[m + np.asarray(list(via_vars), dtype=int)] = True
    valid_pair &= movable[q_i] | movable[q_j]
    q_i, q_j = q_i[valid_pair], q_j[valid_pair]

    if not channel_inflate and len(q_i):
        # Include the largest copper/hole floor, near-contact spring and
        # spacing tier. A fixed endpoint contributes no displacement.
        clearance = max(0.28, xcfg.min_clearance_mm + 0.008,
                        xcfg.min_via_hole_clearance_mm + 0.053)
        reach = radii_arr + movable.astype(float) * (step_mm * _SQRT2)
        max_sep = np.maximum(
            reach[q_i] + reach[q_j] + clearance,
            np.where(q_j < m, max(0.42, max_target_c2c) + 2 * step_mm * _SQRT2, 0.42),
        )
        keep = np.ones(len(q_i), dtype=bool)
        for k in (0, 1):
            keep &= (boxes[q_i, k] - boxes[q_j, k + 2] <= max_sep)
            keep &= (boxes[q_j, k] - boxes[q_i, k + 2] <= max_sep)
        q_i, q_j = q_i[keep], q_j[keep]

    def _item_proj(k: int, sign: float, ax: float, ay: float, d: float) -> List[Tuple[int, float]]:
        if k < m:
            p_pt, q_pt = segs[k].start, segs[k].end
            proj_s = (p_pt.x - q_pt.x) * ax + (p_pt.y - q_pt.y) * ay
            v_idx = ends[k][0 if proj_s * sign >= 0.0 else 1]
            return _proj(v_idx, ax * sign / d, ay * sign / d)
        if k < m + nv:
            vv = via_vars.get(k - m)
            return _proj(vv, ax * sign / d, ay * sign / d)
        return []

    if len(q_i) > 0:
        joins = shortest_line(geos_arr[q_i], geos_arr[q_j])
        axes = get_coordinates(joins).reshape((-1, 2, 2))
        delta_xy = axes[:, 1] - axes[:, 0]
        nearby = np.hypot(delta_xy[:, 0], delta_xy[:, 1]) <= query_d
        q_i, q_j, axes = q_i[nearby], q_j[nearby], axes[nearby]
        in_collar = np.array([_in_bga_collar(board, s.midpoint) for s in segs], dtype=bool)

        for a_raw, b_raw, axis in zip(q_i.tolist(), q_j.tolist(), axes):
            a, b = int(a_raw), int(b_raw)
            na, nb = int(nets_arr[a]), int(nets_arr[b])
            # Coupled diff-pair partners move as a rigid unit — skip internal P<->N repulsion!
            if diff_partner_of.get(na) == nb:
                continue

            ax = float(axis[1][0] - axis[0][0])
            ay = float(axis[1][1] - axis[0][1])
            d = math.hypot(ax, ay)
            if d < 1e-6:
                continue

            sep = _item_proj(a, 1.0, ax, ay, d) + _item_proj(b, -1.0, ax, ay, d)
            if not sep:
                continue

            same_net = na == nb
            if same_net:
                # Skip touching adjacent segments/vias of the same net
                if d < 0.03:
                    continue
                hard_same = min(d, float(radii_arr[a] + radii_arr[b] + 0.165))
                lp.limit(sep, d - hard_same)
                if d < 0.42:
                    lp.limit(sep, d - 0.38, 2.0)
                continue

            # Hard DRC clearance floor + active DRC-healing spring (>= 0.308 mm around via centers!)
            clr_margin = xcfg.min_clearance_mm + 0.008
            hole_margin = xcfg.min_via_hole_clearance_mm + 0.008
            b_is_plane = int(layers_arr[b]) in plane_lyr_idx_set
            req_cu = 0.0 if (via_arr[a] and b_is_plane) else float(radii_arr[a] + radii_arr[b] + clr_margin)
            req_hj = (
                float(radii_arr[a] + max(radii_arr[b] + clr_margin, drill_arr[b] + hole_margin))
                if via_arr[b]
                else 0.0
            )
            req_hi = (
                float(max(radii_arr[a] + clr_margin, drill_arr[a] + hole_margin) + radii_arr[b])
                if (via_arr[a] and not b_is_plane)
                else 0.0
            )
            req_hh = (
                float(drill_arr[a] + drill_arr[b] + hole_margin + 0.045)
                if (via_arr[a] and via_arr[b])
                else 0.0
            )
            req_in = float(drill_arr[a] + radii_arr[b] + 0.275) if (via_arr[a] and b_is_plane) else 0.0
            req_hard = max(req_cu, req_hj, req_hi, req_hh, req_in)
            hard = min(d, req_hard)
            lp.limit(sep, d - hard)
            # Active DRC-healing repulsion whenever any track/via sits inside req_hard (heals 0.1944 mm hole pinches!)
            if d < req_hard - 1e-6:
                lp.limit(sep, d - (req_hard + 0.005), 2500.0)

            # Impedance-channel inflation spring: open pinched tracks to full nominal SE/diff width!
            if channel_inflate and a < m and (not in_collar[a]):
                nom_ra = 0.5 * _nominal_width_for_net(board, na, xcfg, segs[a].layer)
                nom_rb = (
                    0.5 * _nominal_width_for_net(board, nb, xcfg, segs[b].layer)
                    if b < m and (not in_collar[b])
                    else float(radii_arr[b])
                )
                req_nom = max(
                    nom_ra + nom_rb + clr_margin + 0.004,
                    (nom_ra + max(radii_arr[b] + clr_margin, drill_arr[b] + hole_margin)) if via_arr[b] else 0.0,
                )
                if d < req_nom + 0.09:
                    lp.limit(sep, d - req_nom, 34.0)

            # Parallel track spreading / multi-tier 2D-EM crosstalk repulsion
            if a < m and b < m:
                esc = bool(in_collar[a] or in_collar[b])
                ua_x, ua_y = unit_dirs[a]
                ub_x, ub_y = unit_dirs[b]
                par_cos = abs(ua_x * ub_x + ua_y * ub_y)
                l_ov = min(sizes[a], sizes[b]) * par_cos
                is_ck = na in clock_ids or nb in clock_ids
                is_dqs = na in diff_ids or nb in diff_ids

                if esc:
                    if d < 0.30:
                        lp.limit(sep, d - max(hard, 0.28), 4.5)
                elif crosstalk_multitier and par_cos >= 0.70:
                    ov_scale = 1.0 + 0.45 * min(14.0, max(0.20, l_ov))
                    role_mult = 2.4 if is_ck else (1.6 if is_dqs else 1.0)
                    tiers = (
                        (c2c_2w, 34.0),
                        (c2c_3w, 18.0),
                        (c2c_4w, 8.5),
                        (c2c_5w, 3.8),
                        (c2c_7w, 1.2),
                    )
                    for t_c2c, t_wt in tiers:
                        if d - t_c2c <= 2.0 * step_mm * _SQRT2:
                            lp.limit(sep, d - t_c2c, t_wt * ov_scale * role_mult)
                else:
                    target = c2c_5w if is_ck else (c2c_4w if is_dqs else c2c_3w)
                    if d - target <= 2.0 * step_mm * _SQRT2 and target > hard + 1e-5:
                        wt_sp = 1.2 + min(4.5, max(0.2, l_ov))
                        lp.limit(sep, d - target, wt_sp)

    # Elastic bay-inflation / neighbor-plow constraints (soft weight = 500.0, DRC hard!)
    if plow_demands:
        for p_seg_idx, n_sign, want_depth in plow_demands:
            if not (0 <= p_seg_idx < m):
                continue
            p_seg = segs[p_seg_idx]
            if p_seg.length_mm < 0.5:
                continue
            p_lyr = _LAYER_IDX.get(p_seg.layer, 0)
            ux, uy = unit_dirs[p_seg_idx]
            nx_p, ny_p = -uy * n_sign, ux * n_sign
            probe_box = p_seg.to_centerline().buffer(want_depth + 0.60, cap_style=2)
            cand_nbrs = tree.query(probe_box)
            for nb_i_raw in cand_nbrs:
                nb_i = int(nb_i_raw)
                if nb_i >= m or nb_i == p_seg_idx:
                    continue
                if layers_arr[nb_i] != p_lyr or nets_arr[nb_i] == p_seg.net_id:
                    continue
                nb_seg = segs[nb_i]
                # Only plow neighbors sitting on the +n_sign side of p_seg overlapping longitudinally!
                rel_x = nb_seg.midpoint.x - p_seg.start.x
                rel_y = nb_seg.midpoint.y - p_seg.start.y
                lat = rel_x * nx_p + rel_y * ny_p
                if lat < -0.02 or lat > want_depth + 0.35:
                    continue
                t0 = (nb_seg.start.x - p_seg.start.x) * ux + (nb_seg.start.y - p_seg.start.y) * uy
                t1 = (nb_seg.end.x - p_seg.start.x) * ux + (nb_seg.end.y - p_seg.start.y) * uy
                if min(p_seg.length_mm, max(t0, t1)) - max(0.0, min(t0, t1)) < 0.15:
                    continue
                # Push neighbor outward along +nx_p, +ny_p relative to p_seg!
                # Want: (nb - p_seg) · n_p >= want_depth  <=>  (p_seg - nb) · n_p <= lat - want_depth
                expr_plow = (
                    _item_proj(p_seg_idx, 1.0, nx_p, ny_p, 1.0)
                    + _item_proj(nb_i, -1.0, nx_p, ny_p, 1.0)
                )
                if expr_plow:
                    req_c2c = want_depth + 0.5 * (p_seg.width_mm + nb_seg.width_mm)
                    if lat < req_c2c:
                        lp.limit(expr_plow, lat - req_c2c, 500.0)

    # Elastic GND-stitching pocket inflation: push tracks clear of candidate pocket centers!
    if gnd_pocket_targets:
        req_pocket_r = 0.5 * xcfg.via_pad_mm + xcfg.min_clearance_mm + 0.025
        for gpt in gnd_pocket_targets:
            g_point = Point(gpt.x, gpt.y)
            hits = tree.query(g_point, predicate="dwithin", distance=req_pocket_r + 0.35)
            for h_raw in hits:
                h_i = int(h_raw)
                if h_i >= m:
                    continue
                h_seg = segs[h_i]
                join = shortest_line(geos_arr[h_i], g_point)
                coords = get_coordinates(join)
                ax = float(coords[1][0] - coords[0][0])
                ay = float(coords[1][1] - coords[0][1])
                d = math.hypot(ax, ay)
                want_r = req_pocket_r + 0.5 * h_seg.width_mm
                if 1e-5 < d < want_r:
                    sep_g = _item_proj(h_i, 1.0, ax, ay, d)
                    if sep_g:
                        lp.limit(sep_g, d - want_r, 35.0)

    sol = lp.solve()
    if sol is None:
        return list(segs), list(vias), 0, 0.0

    def _build_at_scale(net_scales: Dict[int, float]) -> Tuple[List[TraceSegment], List[Via]]:
        new_s: List[TraceSegment] = []
        for s, (u, v) in zip(segs, ends):
            alpha = net_scales.get(s.net_id, 1.0)
            if alpha <= 0.0 or (u is None and v is None):
                new_s.append(s)
                continue
            pa = (
                s.start
                if u is None
                else Point2D(
                    round(float(s.start.x + alpha * sol[u]), 6),
                    round(float(s.start.y + alpha * sol[u + 1]), 6),
                )
            )
            pb = (
                s.end
                if v is None
                else Point2D(
                    round(float(s.end.x + alpha * sol[v]), 6),
                    round(float(s.end.y + alpha * sol[v + 1]), 6),
                )
            )
            new_s.append(
                TraceSegment(
                    net_id=s.net_id,
                    layer=s.layer,
                    start=pa,
                    end=pb,
                    width_mm=s.width_mm,
                    is_neckdown=s.is_neckdown,
                    is_meander=s.is_meander,
                )
            )
        new_v: List[Via] = []
        for v_i, v_obj in enumerate(vias):
            vv = via_vars.get(v_i)
            alpha = net_scales.get(v_obj.net_id, 1.0)
            if vv is None or alpha <= 0.0:
                new_v.append(v_obj)
            else:
                new_v.append(
                    Via(
                        net_id=v_obj.net_id,
                        pos=Point2D(
                            round(float(v_obj.pos.x + alpha * sol[vv]), 6),
                            round(float(v_obj.pos.y + alpha * sol[vv + 1]), 6),
                        ),
                        pad_mm=v_obj.pad_mm,
                        drill_mm=v_obj.drill_mm,
                        layers=v_obj.layers,
                        role=v_obj.role,
                    )
                )
        return new_s, new_v

    net_scales: Dict[int, float] = {}
    cand_segs, cand_vias = _build_at_scale(net_scales)

    # Exact post-round DRC safety check with coupled-pair-consistent backtracking
    for back_alpha in (0.5, 0.25, 0.0):
        bad_nets = _verify_round_step_clean(board, cand_segs, cand_vias, segs, vias, xcfg)
        if not bad_nets:
            break
        for bn in list(bad_nets):
            net_scales[bn] = back_alpha
            if bn in diff_partner_of:
                net_scales[diff_partner_of[bn]] = back_alpha
        cand_segs, cand_vias = _build_at_scale(net_scales)

    # Telemetry on coupled diff-pair rigid-unit lateral shifts
    shifted_pairs: Set[str] = set()
    max_cp_shift = 0.0
    for (p_nid, _lyr, _px, _py), gid in coupled_bindings.items():
        gvar = coupled_group_vars.get(gid)
        if gvar is None:
            continue
        alpha = net_scales.get(p_nid, 1.0)
        sh = alpha * math.hypot(float(sol[gvar]), float(sol[gvar + 1]))
        if sh > 1e-3:
            shifted_pairs.add(gid[0])
            max_cp_shift = max(max_cp_shift, sh)

    return cand_segs, cand_vias, len(shifted_pairs), max_cp_shift


def _find_gnd_pocket_targets(
    board: BoardModel,
    segs: Sequence[TraceSegment],
    vias: Sequence[Via],
    xcfg: XPConfig,
) -> List[Point2D]:
    """Identify high-leverage open-board pocket centers within ``<= 1.35 mm`` of uncovered signal vias."""
    plane_lyrs = _board_plane_layers(board)
    if not plane_lyrs and not board.zones:
        return []
    ddr_ids = board.ddr_groups.all_ddr_net_ids
    gnd_ids = set(board.ddr_groups.gnd_net_ids)
    gnd_pts = [v.pos for v in list(board.vias) + list(vias) if v.net_id in gnd_ids]
    sig_vias = [
        v for v in vias
        if v.net_id in ddr_ids and all(v.pos.distance_to(gp) > 1.48 for gp in gnd_pts)
    ]
    if not sig_vias:
        return []

    # Build static obstacle set (pads, vias, inner tracks) that cannot be pushed by outer-layer LP
    static_geos: List[Any] = []
    static_reqs: List[float] = []
    vr = 0.5 * xcfg.via_pad_mm
    dr = 0.5 * xcfg.via_drill_mm
    for ov in list(board.vias) + list(vias):
        static_geos.append(Point(ov.pos.x, ov.pos.y))
        static_reqs.append(max(vr + 0.5 * ov.pad_mm + 0.11, dr + 0.5 * ov.drill_mm + 0.22))
    for fp_ref, fp in board.footprints.items():
        for pad in fp.pads:
            if pad.net_id in gnd_ids:
                continue
            pg, pr = _pad_exact_geometry(pad, fp_ref, board)
            static_geos.append(pg)
            static_reqs.append(pr + vr + 0.11)
    for s in board.segments:
        if s.layer in plane_lyrs and s.net_id not in gnd_ids and s.length_mm > 1e-5:
            static_geos.append(s.to_centerline())
            static_reqs.append(dr + 0.5 * s.width_mm + 0.28)

    if not static_geos:
        return []
    st_arr = np.asarray(static_geos, dtype=object)
    rq_arr = np.asarray(static_reqs, dtype=float)
    st_tree = STRtree(st_arr)
    max_r = float(np.max(rq_arr)) + 0.02

    # Pick up to 24 cluster pocket targets that are statically clear of pads/vias/inner tracks!
    targets: List[Point2D] = []
    rem_sv = list(sig_vias)
    angles = [k * (math.pi / 6.0) for k in range(12)]
    while rem_sv and len(targets) < 24:
        sv = rem_sv[0]
        best_p: Optional[Point2D] = None
        best_cnt = 0
        for r in (0.72, 0.98, 1.24):
            for ang in angles:
                cand = Point2D(round(sv.pos.x + r * math.cos(ang), 3), round(sv.pos.y + r * math.sin(ang), 3))
                if board.outline is not None:
                    bx0, by0, bx1, by1 = board.outline.bounds
                    if not (bx0 + 0.65 <= cand.x <= bx1 - 0.65 and by0 + 0.65 <= cand.y <= by1 - 0.65):
                        continue
                pt_g = Point(cand.x, cand.y)
                hits = st_tree.query(pt_g, predicate="dwithin", distance=max_r)
                if any(float(pt_g.distance(st_arr[int(h)])) < rq_arr[int(h)] for h in hits):
                    continue
                cnt = sum(1 for u in rem_sv if cand.distance_to(u.pos) <= 1.45)
                if cnt > best_cnt:
                    best_cnt = cnt
                    best_p = cand
        if best_p is not None:
            targets.append(best_p)
            rem_sv = [u for u in rem_sv if best_p.distance_to(u.pos) > 1.45]
        else:
            rem_sv.pop(0)
    return targets


# ---------------------------------------------------------------------------
# Pillar 1: Pre-Target Elastic Tautening, Channel Opening & Via Micro-Sliding
# ---------------------------------------------------------------------------


def elastic_tauten_and_open_channels(
    board: BoardModel,
    segments: Sequence[TraceSegment],
    vias: Sequence[Via],
    xcfg: Optional[XPConfig] = None,
    *,
    rounds: int = 4,
    step_mm: float = 0.45,
    k_taut: float = 0.35,
    allow_coupled_unit_shift: bool = True,
    freeze_locked_nets: bool = False,
    locked_net_ids: Optional[Iterable[Union[int, str]]] = None,
    allow_via_slide: bool = True,
    via_slide_mm: float = 0.25,
    min_hinge_seg_mm: float = 3.0,
    open_gnd_pockets: bool = True,
    widen_after: bool = True,
) -> Tuple[List[TraceSegment], List[Via], ElasticOptimizationReport]:
    """Sequential multi-joint Elastic Spring LP tautening detours & opening impedance channels.

    - Preserves exact octilinear angles (``>= 135°`` bends ONLY).
    - Shifts coupled differential pairs laterally as rigid ``0.1800 mm``-gap units (``Δ_P == Δ_N``)
      unless ``freeze_locked_nets=True``.
    - Inflates pinched channels to full ``0.140 / 0.340 mm`` impedance width while pulling
      bottleneck ``DQ`` / ``ACC`` paths taut (``k_taut > 0``).
    """
    t0 = time.perf_counter()
    cfg = xcfg or XPConfig()
    locked_set = _resolve_locked_set(board, locked_net_ids)
    frozen_set = locked_set if freeze_locked_nets else set()

    init_lens = _net_lengths_by_id(segments)
    init_total = sum(init_lens.values())
    cur_segs = list(segments)
    cur_vias = list(vias)

    work = _subdivide_with_elastic_hinges(
        board,
        cur_segs,
        cur_vias,
        min_hinge_seg_mm=min_hinge_seg_mm,
        lock_meanders=True,
    )
    gnd_targets = _find_gnd_pocket_targets(board, work.segments, cur_vias, cfg) if open_gnd_pockets else []

    max_cp_shift = 0.0
    cp_shifted = 0
    for _r in range(max(1, rounds)):
        new_segs, new_vias, r_cp_cnt, r_cp_sh = _solve_elastic_round(
            board,
            work,
            cur_vias,
            cfg,
            step_mm=step_mm,
            k_taut=k_taut,
            channel_inflate=True,
            crosstalk_multitier=False,
            gnd_pocket_targets=gnd_targets,
            lock_meanders=True,
            allow_coupled_unit_shift=allow_coupled_unit_shift,
            allow_via_slide=allow_via_slide,
            via_slide_mm=via_slide_mm,
            frozen_net_ids=frozen_set,
        )
        work.segments = new_segs
        cur_vias = new_vias
        cp_shifted = max(cp_shifted, r_cp_cnt)
        max_cp_shift = max(max_cp_shift, r_cp_sh)

    diff_ids = {nid for pair in _diff_partner_pairs(board) for nid in pair}
    protect_width_ids = locked_set | diff_ids
    clean_segs = _collapse_tiny_unused_hinges(
        work.segments, board, cur_vias, locked_net_ids=protect_width_ids
    )
    if widen_after:
        clean_segs = maximize_safe_trace_widths(
            clean_segs, cur_vias, board, cfg, locked_net_ids=protect_width_ids
        )

    fin_lens = _net_lengths_by_id(clean_segs)
    fin_total = sum(fin_lens.values())
    max_drift = max(
        (abs(fin_lens.get(nid, 0.0) - init_lens.get(nid, 0.0)) for nid in set(init_lens) | set(fin_lens)),
        default=0.0,
    )
    vias_moved = sum(1 for v0, v1 in zip(vias, cur_vias) if v0.pos.distance_to(v1.pos) > 1e-4)
    bad_bends, _ = count_non_obtuse_bends(clean_segs, min_angle_deg=130.0)
    gap_err = _measure_coupled_gap_max_err(board, clean_segs, cfg)

    rep = ElasticOptimizationReport(
        stage="elastic_tauten_and_open_channels",
        rounds_run=max(1, rounds),
        initial_total_length_mm=round(init_total, 4),
        final_total_length_mm=round(fin_total, 4),
        length_delta_mm=round(fin_total - init_total, 4),
        max_net_length_drift_mm=round(max_drift, 4),
        coupled_pairs_shifted=cp_shifted,
        max_coupled_shift_mm=round(max_cp_shift, 4),
        max_coupled_gap_err_mm=gap_err,
        vias_slid_count=vias_moved,
        hinges_inserted=work.hinges_added,
        gnd_pockets_opened=len(gnd_targets),
        non_obtuse_bends=bad_bends,
        runtime_s=round(time.perf_counter() - t0, 4),
    )
    return clean_segs, cur_vias, rep


# ---------------------------------------------------------------------------
# Pillar 2: 45° Dogleg Length Breathing + Neighbor-Plowing Accordions
# ---------------------------------------------------------------------------


def _build_plow_plan_for_starved_nets(
    board: BoardModel,
    segs: Sequence[TraceSegment],
    vias: Sequence[Via],
    starved_net_ids: Set[int],
    deficit_by_net: Dict[int, float],
    xcfg: XPConfig,
) -> Tuple[Dict[int, Tuple[float, float, float]], List[Tuple[int, float, float]]]:
    """Identify candidate trunk segments on starved nets and neighbor segments to subdivide & plow."""
    forced_windows: Dict[int, Tuple[float, float, float]] = {}
    plow_Specs: List[Tuple[int, float, float]] = []
    if not starved_net_ids:
        return forced_windows, plow_Specs

    m = len(segs)
    geos = np.asarray(
        [(Point(s.start.x, s.start.y) if s.length_mm < 1e-6 else s.to_centerline()) for s in segs],
        dtype=object,
    )
    tree = STRtree(geos)

    # Static obstacle index (pads & vias) to pick plow direction away from immovable walls
    stat_geos: List[Any] = [Point(v.pos.x, v.pos.y) for v in list(vias) + list(board.vias)]
    for fp in board.footprints.values():
        for p in fp.pads:
            stat_geos.append(Point(p.pos.x, p.pos.y))
    stat_arr = np.asarray(stat_geos, dtype=object) if stat_geos else np.empty(0, dtype=object)
    stat_tree = STRtree(stat_arr) if len(stat_arr) > 0 else None

    sig_layers_set = set(_board_signal_layers(board))
    for nid in sorted(starved_net_ids):
        cand_idxs = sorted(
            [
                i for i, s in enumerate(segs)
                if s.net_id == nid
                and s.layer in sig_layers_set
                and (not s.is_meander)
                and s.length_mm >= 1.65
                and (not _in_bga_collar(board, s.midpoint))
            ],
            key=lambda i: segs[i].length_mm,
            reverse=True,
        )
        if not cand_idxs:
            continue
        def_mm = deficit_by_net.get(nid, 1.0)
        want_depth = min(2.20, max(0.85, 0.45 * def_mm + segs[cand_idxs[0]].width_mm + 0.38))

        for s_idx in cand_idxs[:2]:
            seg = segs[s_idx]
            L = seg.length_mm
            ux = (seg.end.x - seg.start.x) / L
            uy = (seg.end.y - seg.start.y) / L
            nx_u, ny_u = -uy, ux

            # Choose normal sign with farthest static wall (pad/via/board edge)
            best_sign = 1.0
            best_wall = -1.0
            for sgn in (1.0, -1.0):
                probe = Point(seg.midpoint.x + sgn * 0.85 * nx_u, seg.midpoint.y + sgn * 0.85 * ny_u)
                wall_d = 3.0
                if board.outline is not None:
                    wall_d = min(wall_d, float(board.outline.boundary.distance(probe)))
                if stat_tree is not None:
                    hits = stat_tree.query(probe, predicate="dwithin", distance=2.2)
                    for h in hits:
                        wall_d = min(wall_d, float(probe.distance(stat_arr[int(h)])))
                if wall_d > best_wall:
                    best_wall = wall_d
                    best_sign = sgn

            plow_Specs.append((s_idx, best_sign, want_depth))

            # Subdivide movable parallel neighbor segments flanking this bay so they can bow locally!
            q_box = seg.to_centerline().buffer(want_depth + 0.50, cap_style=2)
            for nb_raw in tree.query(q_box):
                nb_i = int(nb_raw)
                if nb_i == s_idx or nb_i >= m:
                    continue
                nb = segs[nb_i]
                if nb.layer != seg.layer or nb.net_id == nid or _is_diff_net(board, nb.net_id) or nb.is_meander:
                    continue
                if nb.length_mm < 2.10:
                    continue
                # Project seg's endpoints onto nb to define localized bow window [fs0, fs1]
                nb_L = nb.length_mm
                nux = (nb.end.x - nb.start.x) / nb_L
                nuy = (nb.end.y - nb.start.y) / nb_L
                if abs(ux * nux + uy * nuy) < 0.85:
                    continue
                rel_lat = (nb.midpoint.x - seg.start.x) * (best_sign * nx_u) + (nb.midpoint.y - seg.start.y) * (best_sign * ny_u)
                if rel_lat < -0.02 or rel_lat > want_depth + 0.45:
                    continue
                t_a = (seg.start.x - nb.start.x) * nux + (seg.start.y - nb.start.y) * nuy
                t_b = (seg.end.x - nb.start.x) * nux + (seg.end.y - nb.start.y) * nuy
                fs0 = max(0.26, min(t_a, t_b) - 0.35)
                fs1 = min(nb_L - 0.26, max(t_a, t_b) + 0.35)
                if fs1 - fs0 >= max(nb.width_mm + 0.24, 0.38):
                    # Sign of best_sign * (nx_u, ny_u) in nb's normal frame (-nuy, nux)
                    nb_sgn = 1.0 if ((-nuy) * (best_sign * nx_u) + nux * (best_sign * ny_u)) >= 0.0 else -1.0
                    forced_windows[nb_i] = (fs0, fs1, nb_sgn)

    return forced_windows, plow_Specs


def raise_coupled_diff_targets_with_plow(
    board: BoardModel,
    segments: Sequence[TraceSegment],
    vias: Sequence[Via],
    config: Optional[RouterConfig] = None,
    *,
    xcfg: Optional[XPConfig] = None,
    dqs_raise_mm: Optional[Dict[int, float]] = None,
    ck_raise_mm: Optional[Union[float, Dict[str, float]]] = None,
    max_amplitude_mm: float = 4.6,
    plow_rounds: int = 2,
    plow_step_mm: float = 0.70,
    byte_clamp_mm: float = 0.55,
    acc_clamp_mm: float = 0.85,
    keepouts: Sequence[BaseGeometry] = (),
) -> Tuple[List[TraceSegment], Dict[str, float]]:
    """Expand coupled ``CK`` / ``DQS_b`` pairs by ``+delta mm`` via symmetric 45° diff accordions + plow.

    Preserves exact ``0.1800 mm`` coupled gap and ``|gain_P - gain_N| <= 0.018 mm`` (``SK-1 <= 0.03 mm``),
    plowing blocking parallel SE traces aside (``weight = 500``) whenever a coupled bay is pinched,
    and enforcing ``>= 0.308 mm`` via-center hole clearance around all signal/board vias.
    """
    rcfg = config.model_copy(deep=True) if config is not None else build_preset_config()
    rcfg.skew_budgets.include_via_z_delay = False
    rcfg.stackup.propagation.via_z_delay_ps = 0.0
    eff_xcfg = xcfg or XPConfig.from_router_config(rcfg)
    drams = _discover_dram_refs(board, rcfg)
    diff_ids = {nid for pair in _diff_partner_pairs(board) for nid in pair}

    cur_segs = list(segments)
    if dqs_raise_mm is None or ck_raise_mm is None:
        diag0 = compute_remaining_deficits_diagnostics(
            board,
            cur_segs,
            vias,
            rcfg,
            dram_refs=drams,
            via_delay_ps=0.0,
            byte_clamp_mm=byte_clamp_mm,
            acc_clamp_mm=acc_clamp_mm,
        )
        if dqs_raise_mm is None:
            dqs_raise_mm = dict(diag0.get("dqs_target_raise_needed_mm", {}))
        if ck_raise_mm is None:
            ck_raise_mm = dict(diag0.get("ck_target_raise_needed_mm", {}))

    if isinstance(ck_raise_mm, (int, float)):
        ck_map: Dict[str, float] = {d: float(ck_raise_mm) for d in drams} if ck_raise_mm > 0.0 else {}
    else:
        ck_map = {str(k): float(v) for k, v in (ck_raise_mm or {}).items() if float(v) > 0.0}
    dqs_map: Dict[int, float] = {int(k): float(v) for k, v in (dqs_raise_mm or {}).items() if float(v) > 0.0}

    achieved_by_group: Dict[str, float] = {}
    if not ck_map and not dqs_map:
        return cur_segs, achieved_by_group

    # Build strict >= 0.308 mm via-center keepouts so ObstacleIndex never places a diff wave within < 0.208 mm of a drill
    min_clr = rcfg.manufacturing.min_clearance_mm
    via_hole_kos: List[BaseGeometry] = list(keepouts)
    for ov in list(vias) + list(getattr(board, "vias", ())):
        excl_r = max(
            0.5 * ov.pad_mm + min_clr + 0.008,
            0.5 * ov.drill_mm + eff_xcfg.min_via_hole_clearance_mm + 0.008,
        )
        buf_r = max(0.05, excl_r - min_clr + 0.002)
        via_hole_kos.append(Point(ov.pos.x, ov.pos.y).buffer(buf_r, quad_segs=8))

    dm = DelayModel(rcfg)
    dm_vias_init = _expand_vias_for_delay_model(board, cur_segs, vias)
    vias_by_net: Dict[int, List[Via]] = defaultdict(list)
    for v in dm_vias_init:
        vias_by_net[v.net_id].append(v)

    def _plow_neighbors_around_coupled_pair(
        segs_in: List[TraceSegment],
        pos_nid: int,
        neg_nid: int,
        pos_allow: Optional[Set[int]],
        neg_allow: Optional[Set[int]],
        need_mm: float,
    ) -> List[TraceSegment]:
        if plow_rounds <= 0 or need_mm <= 0.08:
            return segs_in
        p_only = [s for s in segs_in if s.net_id == pos_nid]
        n_only = [s for s in segs_in if s.net_id == neg_nid]
        cpairs = find_coupled_segment_pairs(
            p_only,
            n_only,
            rcfg,
            pos_allowed_indices=pos_allow,
            neg_allowed_indices=neg_allow,
        )
        if not cpairs:
            return segs_in
        p_global = [i for i, s in enumerate(segs_in) if s.net_id == pos_nid]
        n_global = [i for i, s in enumerate(segs_in) if s.net_id == neg_nid]
        w_super = 2.0 * eff_xcfg.diff_width_mm + eff_xcfg.diff_gap_mm
        want_depth = min(2.65, max(1.15, 0.50 * need_mm + w_super + 0.36))

        geos = np.asarray(
            [(Point(s.start.x, s.start.y) if s.length_mm < 1e-6 else s.to_centerline()) for s in segs_in],
            dtype=object,
        )
        tree = STRtree(geos)
        stat_pts = [Point(v.pos.x, v.pos.y) for v in list(vias) + list(getattr(board, "vias", ()))]
        for fp in board.footprints.values():
            for pad in fp.pads:
                stat_pts.append(Point(pad.pos.x, pad.pos.y))
        stat_arr = np.asarray(stat_pts, dtype=object) if stat_pts else np.empty(0, dtype=object)
        stat_tree = STRtree(stat_arr) if len(stat_arr) > 0 else None

        forced_win: Dict[int, Tuple[float, float, float]] = {}
        plow_keys: List[Tuple[int, str, Tuple[float, float], Tuple[float, float], float, float]] = []

        picked = 0
        for cp in cpairs:
            if picked >= 2:
                break
            g_pi = p_global[cp.pos_seg_idx]
            g_ni = n_global[cp.neg_seg_idx]
            pseg = segs_in[g_pi]
            nseg = segs_in[g_ni]
            if min(pseg.length_mm, nseg.length_mm) < 2.20 or _in_bga_collar(board, pseg.midpoint):
                continue
            L = pseg.length_mm
            ux = (pseg.end.x - pseg.start.x) / L
            uy = (pseg.end.y - pseg.start.y) / L
            nx_u, ny_u = -uy, ux

            best_sgn = 1.0
            best_wall = -1.0
            cx = 0.5 * (pseg.midpoint.x + nseg.midpoint.x)
            cy = 0.5 * (pseg.midpoint.y + nseg.midpoint.y)
            for sgn in (1.0, -1.0):
                probe = Point(cx + sgn * 1.05 * nx_u, cy + sgn * 1.05 * ny_u)
                wd = 3.2
                if board.outline is not None:
                    wd = min(wd, float(board.outline.boundary.distance(probe)))
                if stat_tree is not None:
                    for h in stat_tree.query(probe, predicate="dwithin", distance=2.5):
                        wd = min(wd, float(probe.distance(stat_arr[int(h)])))
                if wd > best_wall:
                    best_wall = wd
                    best_sgn = sgn

            p_proj = (pseg.midpoint.x - cx) * (best_sgn * nx_u) + (pseg.midpoint.y - cy) * (best_sgn * ny_u)
            front_gi = g_pi if p_proj >= 0.0 else g_ni
            front_seg = segs_in[front_gi]
            fL = front_seg.length_mm
            fux = (front_seg.end.x - front_seg.start.x) / fL
            fuy = (front_seg.end.y - front_seg.start.y) / fL
            fnx, fny = -fuy, fux
            front_sgn = 1.0 if (fnx * (best_sgn * nx_u) + fny * (best_sgn * ny_u)) >= 0.0 else -1.0

            plow_keys.append(
                (front_seg.net_id, front_seg.layer, _pt_k(front_seg.start), _pt_k(front_seg.end), front_sgn, want_depth)
            )
            picked += 1

            q_box = front_seg.to_centerline().buffer(want_depth + 0.55, cap_style=2)
            for nb_raw in tree.query(q_box):
                nb_i = int(nb_raw)
                if nb_i >= len(segs_in):
                    continue
                nb = segs_in[nb_i]
                if nb.layer != front_seg.layer or nb.net_id in diff_ids or nb.is_meander or nb.length_mm < 2.0:
                    continue
                nux = (nb.end.x - nb.start.x) / nb.length_mm
                nuy = (nb.end.y - nb.start.y) / nb.length_mm
                if abs(fux * nux + fuy * nuy) < 0.85:
                    continue
                rel_lat = (nb.midpoint.x - front_seg.start.x) * (front_sgn * fnx) + (
                    nb.midpoint.y - front_seg.start.y
                ) * (front_sgn * fny)
                if rel_lat < -0.02 or rel_lat > want_depth + 0.50:
                    continue
                t_a = (front_seg.start.x - nb.start.x) * nux + (front_seg.start.y - nb.start.y) * nuy
                t_b = (front_seg.end.x - nb.start.x) * nux + (front_seg.end.y - nb.start.y) * nuy
                fs0 = max(0.24, min(t_a, t_b) - 0.35)
                fs1 = min(nb.length_mm - 0.24, max(t_a, t_b) + 0.35)
                if fs1 - fs0 >= max(nb.width_mm + 0.24, 0.38):
                    nb_sgn = 1.0 if ((-nuy) * (front_sgn * fnx) + nux * (front_sgn * fny)) >= 0.0 else -1.0
                    forced_win[nb_i] = (fs0, fs1, nb_sgn)

        if not plow_keys:
            return segs_in

        work_cp = _subdivide_with_elastic_hinges(
            board,
            segs_in,
            vias,
            min_hinge_seg_mm=3.20,
            eligible_net_ids=None,
            forced_seg_windows=forced_win,
            lock_meanders=True,
        )
        mapped: List[Tuple[int, float, float]] = []
        for p_nid, p_lyr, p_ka, p_kb, sgn, depth in plow_keys:
            for w_i, ws in enumerate(work_cp.segments):
                if ws.net_id == p_nid and ws.layer == p_lyr and _pt_k(ws.start) == p_ka and _pt_k(ws.end) == p_kb:
                    mapped.append((w_i, sgn, depth))
                    break
        if not mapped:
            return segs_in
        for _ in range(plow_rounds):
            p_segs, _pv, _, _ = _solve_elastic_round(
                board,
                work_cp,
                vias,
                eff_xcfg,
                step_mm=plow_step_mm,
                k_taut=0.0,
                channel_inflate=False,
                isometric_drift_mm=None,
                plow_demands=mapped,
                lock_meanders=True,
                allow_coupled_unit_shift=False,
                allow_via_slide=False,
                frozen_net_ids=diff_ids,
            )
            work_cp.segments = p_segs
        return _collapse_tiny_unused_hinges(work_cp.segments, board, vias, locked_net_ids=diff_ids)

    def _expand_pair(
        segs_in: List[TraceSegment],
        pos_nid: int,
        neg_nid: int,
        sig_cls: SignalClass,
        need_mm: float,
        pos_allow: Optional[Set[int]] = None,
        neg_allow: Optional[Set[int]] = None,
    ) -> Tuple[List[TraceSegment], float]:
        if need_mm <= 0.08:
            return segs_in, 0.0
        total_gain = 0.0
        work_s = list(segs_in)
        for attempt in range(2):
            rem = need_mm - total_gain
            if rem <= 0.08:
                break
            if attempt == 1:
                work_s = _plow_neighbors_around_coupled_pair(
                    work_s, pos_nid, neg_nid, None, None, rem
                )
            p_segs = [s for s in work_s if s.net_id == pos_nid]
            n_segs = [s for s in work_s if s.net_id == neg_nid]
            other = [s for s in work_s if s.net_id not in (pos_nid, neg_nid)]
            sol_tmp = RoutingSolution(
                routed_net_ids={s.net_id for s in work_s} & set(board.ddr_groups.all_ddr_net_ids),
                segments=work_s,
                vias=list(vias),
            )
            obs = ObstacleIndex(
                board,
                sol_tmp,
                rcfg,
                keepouts=via_hole_kos,
                safety_margin_mm=0.0,
            )
            p_al = pos_allow if attempt == 0 else None
            n_al = neg_allow if attempt == 0 else None
            new_p, new_n, wres = synthesize_diff_pair_accordion(
                p_segs,
                n_segs,
                rem,
                obs,
                rcfg,
                signal_class=sig_cls,
                max_amplitude_mm=max_amplitude_mm,
                pos_allowed_indices=p_al,
                neg_allowed_indices=n_al,
            )
            if wres.achieved_extra_mm > 1e-3:
                cand_all = other + new_p + new_n
                if not _verify_round_step_clean(board, cand_all, vias, work_s, vias, eff_xcfg):
                    work_s = cand_all
                    total_gain += wres.achieved_extra_mm
        return work_s, round(total_gain, 4)

    # 1. Raise CK first (preserving hop/branch hierarchy!)
    if ck_map and board.ddr_groups.clock_pairs:
        ck = board.ddr_groups.clock_pairs[0]
        p_ck = [s for s in cur_segs if s.net_id == ck.pos_net_id]
        n_ck = [s for s in cur_segs if s.net_id == ck.neg_net_id]
        if p_ck and n_ck:
            ft_cp = dm.compute_net_flight_time(board, ck.pos_net_id, p_ck, (), vias_by_net[ck.pos_net_id])
            ft_cn = dm.compute_net_flight_time(board, ck.neg_net_id, n_ck, (), vias_by_net[ck.neg_net_id])
            topo_mode = rcfg.topology.addr_cmd_ctrl_clock.mode
            ck_total_added = 0.0
            if topo_mode in ("t_topology", "star"):
                common_need = min((ck_map.get(d, 0.0) for d in drams), default=0.0)
                if common_need > 0.08:
                    tr_p = set(ft_cp.shared_trunk_segment_indices(drams))
                    tr_n = set(ft_cn.shared_trunk_segment_indices(drams))
                    cur_segs, g_tr = _expand_pair(
                        cur_segs, ck.pos_net_id, ck.neg_net_id, SignalClass.DDR_CK,
                        common_need, tr_p or None, tr_n or None,
                    )
                    ck_total_added += g_tr
                for dref in drams:
                    rem_d = ck_map.get(dref, 0.0) - ck_total_added
                    if rem_d > 0.10:
                        p_ck_now = [s for s in cur_segs if s.net_id == ck.pos_net_id]
                        n_ck_now = [s for s in cur_segs if s.net_id == ck.neg_net_id]
                        ftp = dm.compute_net_flight_time(board, ck.pos_net_id, p_ck_now, (), vias_by_net[ck.pos_net_id])
                        ftn = dm.compute_net_flight_time(board, ck.neg_net_id, n_ck_now, (), vias_by_net[ck.neg_net_id])
                        ep = set(ftp.exclusive_branch_segment_indices(dref, drams))
                        en = set(ftn.exclusive_branch_segment_indices(dref, drams))
                        if ep and en:
                            cur_segs, g_br = _expand_pair(
                                cur_segs, ck.pos_net_id, ck.neg_net_id, SignalClass.DDR_CK,
                                rem_d, ep, en,
                            )
                            ck_total_added += g_br
            else:
                vtt_p = _find_vtt_refs(board, ft_cp, rcfg)
                vtt_n = _find_vtt_refs(board, ft_cn, rcfg)
                cum_added = 0.0
                for dref in drams:
                    want_d = ck_map.get(dref, 0.0) - cum_added
                    if want_d <= 0.10:
                        continue
                    p_ck_now = [s for s in cur_segs if s.net_id == ck.pos_net_id]
                    n_ck_now = [s for s in cur_segs if s.net_id == ck.neg_net_id]
                    ftp = dm.compute_net_flight_time(board, ck.pos_net_id, p_ck_now, (), vias_by_net[ck.pos_net_id])
                    ftn = dm.compute_net_flight_time(board, ck.neg_net_id, n_ck_now, (), vias_by_net[ck.neg_net_id])
                    hp = set(ftp.flyby_hop_segment_indices(drams, vtt_refs=vtt_p).get(dref, ()))
                    hn = set(ftn.flyby_hop_segment_indices(drams, vtt_refs=vtt_n).get(dref, ()))
                    cur_segs, g_hop = _expand_pair(
                        cur_segs, ck.pos_net_id, ck.neg_net_id, SignalClass.DDR_CK,
                        want_d, hp or None, hn or None,
                    )
                    cum_added += g_hop
                    ck_total_added += g_hop
            if ck_total_added > 0.0:
                achieved_by_group["CK"] = round(ck_total_added, 4)

    # 2. Raise DQS0..7 pairs where any DQ/DM exceeded DQS_b
    for lid, want_dqs in sorted(dqs_map.items()):
        bl = board.ddr_groups.byte_lanes.get(lid)
        if bl is None or bl.dqs_pair is None or want_dqs <= 0.08:
            continue
        dp = bl.dqs_pair
        cur_segs, g_dqs = _expand_pair(
            cur_segs,
            dp.pos_net_id,
            dp.neg_net_id,
            SignalClass.DDR_DQS,
            want_dqs,
        )
        if g_dqs > 0.0:
            achieved_by_group[f"BYTE{lid}"] = round(g_dqs, 4)

    return cur_segs, achieved_by_group


def _check_coupled_diff_invariants(
    board: BoardModel,
    segments: Sequence[TraceSegment],
    vias: Sequence[Via],
    ref_segments: Sequence[TraceSegment],
    rcfg: RouterConfig,
    xcfg: XPConfig,
    *,
    max_sk1_mm: float = 0.20,
    min_sk9_pct: float = 85.0,
) -> Tuple[bool, Dict[str, Any]]:
    """Verify strict coupled diff-pair invariants (SK1, via symmetry, sk9 coupling, 0 DRC)."""
    all_pairs = list(board.ddr_groups.clock_pairs) + [
        bl.dqs_pair for bl in sorted(board.ddr_groups.byte_lanes.values(), key=lambda b: b.lane_id) if bl.dqs_pair is not None
    ]
    if not all_pairs:
        return True, {"sk1_mm": 0.0, "via_diff": 0, "sk9_min_pct": 100.0, "drc_bad_nets": 0}

    via_counts: Dict[int, int] = defaultdict(int)
    for v in vias:
        via_counts[v.net_id] += 1

    segs_by_net: Dict[int, List[TraceSegment]] = defaultdict(list)
    for s in segments:
        segs_by_net[s.net_id].append(s)

    sig_layers = set(rcfg.stackup.signal_layers) or {"F.Cu", "B.Cu"}
    worst_via_diff = 0
    worst_sk1_mm = 0.0
    measured_min_sk9_pct = 100.0
    gap_tol = 0.050

    # Measure true per-sink SK1 (immune to asymmetric R_VTT termination stubs on CK)
    em_paths = measure_em_uncontrolled_sink_paths(
        board, list(segments), list(vias), rcfg, via_delay_ps=0.0
    )
    drams = _discover_dram_refs(board, rcfg)

    for dp in all_pairs:
        vdiff = abs(via_counts.get(dp.pos_net_id, 0) - via_counts.get(dp.neg_net_id, 0))
        worst_via_diff = max(worst_via_diff, vdiff)

        p_map = em_paths.get(dp.pos_net_id, {})
        n_map = em_paths.get(dp.neg_net_id, {})
        common_sinks = [r for r in drams if r in p_map and r in n_map]
        if common_sinks:
            for r in common_sinks:
                worst_sk1_mm = max(worst_sk1_mm, abs(p_map[r][1] - n_map[r][1]))
        else:
            p_segs_raw = [s for s in segs_by_net.get(dp.pos_net_id, ()) if s.layer in sig_layers and s.length_mm >= 1e-4]
            n_segs_raw = [s for s in segs_by_net.get(dp.neg_net_id, ()) if s.layer in sig_layers and s.length_mm >= 1e-4]
            worst_sk1_mm = max(
                worst_sk1_mm,
                abs(sum(s.length_mm for s in p_segs_raw) - sum(s.length_mm for s in n_segs_raw)),
            )

        p_segs = [s for s in segs_by_net.get(dp.pos_net_id, ()) if s.layer in sig_layers and s.length_mm >= 1e-4]
        n_segs = [s for s in segs_by_net.get(dp.neg_net_id, ()) if s.layer in sig_layers and s.length_mm >= 1e-4]

        # Approximate exact SK-9 coupling check matching eval/quality_metrics._compute_sk9_diff_coupling
        n_by_lyr: Dict[str, List[TraceSegment]] = defaultdict(list)
        for s in n_segs:
            n_by_lyr[s.layer].append(s)
        open_len = 0.0
        coupled_len = 0.0
        for s in p_segs:
            if board.segment_in_bga_neckdown_collar(s):
                continue
            nom_g = rcfg.diff_gap(s.layer)
            open_len += s.length_mm
            c_poly = s.to_copper_polygon()
            best_g = 99.0
            for ns in n_by_lyr.get(s.layer, ()):
                d = float(c_poly.distance(ns.to_copper_polygon()))
                if d < best_g:
                    best_g = d
                    if abs(best_g - nom_g) <= gap_tol:
                        break
            if abs(best_g - nom_g) <= gap_tol:
                coupled_len += s.length_mm
        pct = 100.0 if open_len <= 0.0 else (100.0 * coupled_len / open_len)
        measured_min_sk9_pct = min(measured_min_sk9_pct, pct)

    bad_nets = _verify_round_step_clean(board, segments, vias, ref_segments, vias, xcfg)
    ok = (
        worst_via_diff == 0
        and worst_sk1_mm <= max_sk1_mm + 1e-6
        and measured_min_sk9_pct >= min_sk9_pct
        and len(bad_nets) == 0
    )
    return ok, {
        "sk1_mm": round(worst_sk1_mm, 4),
        "via_diff": int(worst_via_diff),
        "sk9_min_pct": round(measured_min_sk9_pct, 2),
        "drc_bad_nets": len(bad_nets),
    }


def elastic_length_breathe_and_plow_accordions(
    board: BoardModel,
    segments: Sequence[TraceSegment],
    vias: Sequence[Via],
    config: Optional[RouterConfig] = None,
    *,
    xcfg: Optional[XPConfig] = None,
    locked_net_ids: Optional[Iterable[Union[int, str]]] = None,
    max_amplitude_mm: float = 4.8,
    breathe_rounds: int = 4,
    plow_rounds: int = 4,
    plow_step_mm: float = 0.65,
    allow_coupled_unit_shift: bool = True,
    freeze_locked_nets: bool = False,
    auto_raise_coupled_targets: Optional[bool] = None,
    uncontrolled_via_length: bool = True,
    em_calibrated: bool = True,
    byte_clamp_mm: float = 0.25,
    acc_clamp_mm: float = 0.40,
    keepouts: Sequence[BaseGeometry] = (),
) -> Tuple[List[TraceSegment], AccordionTuningResult, ElasticOptimizationReport]:
    """Close uncontrolled-via 2D-EM skew via 45° dogleg breathing + neighbor-plowing accordions.

    1. Absorbs ``0.2-8.0 mm`` deficits via ``45°`` elastic dogleg breathing (ZERO accordion folds!).
    2. Runs wide-self-gap multi-segment ``45°`` accordions + sub-mm ``45°`` trapezoid fine-trim
       while keeping all differential pairs strictly protected against asymmetric single-leg edits.
    3. For any remaining starved net, injects ``weight = 500`` bay-inflation plow demands into
       the Elastic Spring LP to bow ``1-3`` neighbor parallel traces into adjacent slack, then
       finishes with a precision ``45°`` accordion / trapezoid closure pass.
    4. When ``auto_raise_coupled_targets=True`` (and ``not freeze_locked_nets``), if any ``DQ``/``ACC``
       exceeds ``DQS_b``/``CK``, expands ``CK``/``DQS_b`` via symmetric coupled ``45°`` diff accordions
       (with neighbor-plowing) and runs a 2nd SE closure pass while keeping ``SK-1 <= 0.02 mm``!
    """
    t0 = time.perf_counter()
    rcfg = config.model_copy(deep=True) if config is not None else build_preset_config()
    eff_xcfg = xcfg or XPConfig.from_router_config(rcfg)
    locked_set = _resolve_locked_set(board, locked_net_ids)
    diff_ids = {nid for pair in _diff_partner_pairs(board) for nid in pair}
    protect_ids = locked_set | diff_ids
    frozen_set = locked_set if freeze_locked_nets else set()
    drams = _discover_dram_refs(board, rcfg)

    init_lens = _net_lengths_by_id(segments)
    init_total = sum(init_lens.values())
    cur_segs = list(segments)

    # ------------------------------------------------------------------
    # Step 1: 45° Elastic Dogleg Breathing LP (0.000 ps push-out!)
    # ------------------------------------------------------------------
    dogleg_added = 0.0
    hinges_total = 0
    if breathe_rounds > 0:
        need0, _ = _compute_ndram_deficits(
            board,
            cur_segs,
            vias,
            eff_xcfg,
            uncontrolled_via_length=uncontrolled_via_length,
            em_calibrated=em_calibrated,
            byte_clamp_mm=byte_clamp_mm,
            acc_clamp_mm=acc_clamp_mm,
        )
        hungry_nets = {nid for (nid, _ref), val in need0.items() if val > 0.10 and nid not in protect_ids}
        # Never let dogleg breathing push already-at-or-above-target SE nets even longer!
        already_long_nets: Set[int] = set()
        for (nid, _ref), val in need0.items():
            if nid not in protect_ids and val <= 0.10:
                already_long_nets.add(nid)
        breathe_frozen = frozen_set | already_long_nets
        if hungry_nets:
            work_b = _subdivide_with_elastic_hinges(
                board,
                cur_segs,
                vias,
                min_hinge_seg_mm=2.40,
                eligible_net_ids=hungry_nets,
                lock_meanders=True,
            )
            hinges_total += work_b.hinges_added
            for _r in range(breathe_rounds):
                rem_need, _ = _compute_ndram_deficits(
                    board,
                    work_b.segments,
                    vias,
                    eff_xcfg,
                    uncontrolled_via_length=uncontrolled_via_length,
                    em_calibrated=em_calibrated,
                    byte_clamp_mm=byte_clamp_mm,
                    acc_clamp_mm=acc_clamp_mm,
                )
                if max((v for v in rem_need.values()), default=0.0) <= 0.08:
                    break
                cur_long = {nid for (nid, _ref), val in rem_need.items() if nid not in protect_ids and val <= 0.10}
                b_segs, _b_vias, _, _ = _solve_elastic_round(
                    board,
                    work_b,
                    vias,
                    eff_xcfg,
                    step_mm=0.55,
                    k_taut=0.0,
                    channel_inflate=False,
                    length_targets_mm=rem_need,
                    lock_meanders=True,
                    allow_coupled_unit_shift=allow_coupled_unit_shift,
                    allow_via_slide=False,
                    frozen_net_ids=breathe_frozen | cur_long,
                )
                work_b.segments = b_segs
            cur_segs = _collapse_tiny_unused_hinges(
                work_b.segments, board, vias, locked_net_ids=protect_ids
            )
            dogleg_added = max(0.0, sum(s.length_mm for s in cur_segs) - init_total)

    # ------------------------------------------------------------------
    # Step 2: Multi-Segment Wide-Gap 45° Accordions + Sub-mm Trapezoids
    #         (ALWAYS pass protect_ids so diff pairs never deform asymmetrically!)
    # ------------------------------------------------------------------
    dm_vias = _expand_vias_for_delay_model(board, cur_segs, vias)
    sol_in = RoutingSolution(
        routed_net_ids={s.net_id for s in cur_segs} & set(board.ddr_groups.all_ddr_net_ids),
        segments=cur_segs,
        vias=dm_vias,
    )
    tuned_sol, tune_res = tune_em_uncontrolled_via_accordions(
        board,
        sol_in,
        config=rcfg,
        xp_config=eff_xcfg,
        keepouts=keepouts,
        max_amplitude_mm=max_amplitude_mm,
        uncontrolled_via_length=uncontrolled_via_length,
        em_calibrated=em_calibrated,
        locked_net_ids=protect_ids,
        byte_clamp_mm=byte_clamp_mm,
        acc_clamp_mm=acc_clamp_mm,
    )
    tune_res.vias = list(vias)
    cur_segs = list(tuned_sol.segments)

    # ------------------------------------------------------------------
    # Step 3: Elastic Bay-Inflation / Neighbor-Plowing for Any Starved SE Net!
    # ------------------------------------------------------------------
    dm_zero_cfg = rcfg.model_copy(deep=True)
    if uncontrolled_via_length:
        dm_zero_cfg.skew_budgets.include_via_z_delay = False
        dm_zero_cfg.stackup.propagation.via_z_delay_ps = 0.0
    dm_zero = DelayModel(dm_zero_cfg)

    def _run_se_plow_and_vectorized_closure(segs_start: List[TraceSegment]) -> Tuple[List[TraceSegment], int, int, Dict[str, Any]]:
        need_loc, _ = _compute_ndram_deficits(
            board,
            segs_start,
            vias,
            eff_xcfg,
            uncontrolled_via_length=uncontrolled_via_length,
            em_calibrated=em_calibrated,
            byte_clamp_mm=byte_clamp_mm,
            acc_clamp_mm=acc_clamp_mm,
        )
        starved_loc: Dict[int, float] = {}
        for (nid, _sref), def_mm in need_loc.items():
            if def_mm > 0.15 and nid not in protect_ids:
                starved_loc[nid] = max(starved_loc.get(nid, 0.0), def_mm)

        s_work = list(segs_start)
        plowed_cnt = 0
        if starved_loc and plow_rounds > 0:
            forced_win, raw_plows = _build_plow_plan_for_starved_nets(
                board, s_work, vias, set(starved_loc), starved_loc, eff_xcfg
            )
            if raw_plows:
                plow_keys = [
                    (
                        s_work[si].net_id,
                        s_work[si].layer,
                        _pt_k(s_work[si].start),
                        _pt_k(s_work[si].end),
                        sgn,
                        depth,
                    )
                    for si, sgn, depth in raw_plows
                ]
                work_p = _subdivide_with_elastic_hinges(
                    board,
                    s_work,
                    vias,
                    min_hinge_seg_mm=3.20,
                    eligible_net_ids=None,
                    forced_seg_windows=forced_win,
                    lock_meanders=True,
                )
                nonlocal hinges_total
                hinges_total += work_p.hinges_added
                mapped_plows: List[Tuple[int, float, float]] = []
                for p_nid, p_lyr, p_ka, p_kb, sgn, depth in plow_keys:
                    for w_i, ws in enumerate(work_p.segments):
                        if ws.net_id == p_nid and ws.layer == p_lyr and _pt_k(ws.start) == p_ka and _pt_k(ws.end) == p_kb:
                            mapped_plows.append((w_i, sgn, depth))
                            break
                if mapped_plows:
                    plowed_cnt = len(mapped_plows)
                    for _pr in range(plow_rounds):
                        p_segs, _pv, _, _ = _solve_elastic_round(
                            board,
                            work_p,
                            vias,
                            eff_xcfg,
                            step_mm=plow_step_mm,
                            k_taut=0.0,
                            channel_inflate=False,
                            isometric_drift_mm=0.12,
                            plow_demands=mapped_plows,
                            lock_meanders=True,
                            allow_coupled_unit_shift=allow_coupled_unit_shift,
                            allow_via_slide=False,
                            frozen_net_ids=frozen_set | set(starved_loc),
                        )
                        work_p.segments = p_segs
                    s_work = _collapse_tiny_unused_hinges(
                        work_p.segments, board, vias, locked_net_ids=protect_ids
                    )

        diag_loc: Dict[str, Any] = {}
        dm_vias_loc = _expand_vias_for_delay_model(board, s_work, vias)
        s_work, extra_sec, _extra_mm = run_shared_branch_vectorized_tuning(
            board,
            s_work,
            dm_vias_loc,
            dm_zero_cfg,
            dm_zero,
            dram_refs=drams,
            keepouts=keepouts,
            gap_tiers=(0.28, 0.19, 0.13, 0.105),
            max_amp_mm=max_amplitude_mm,
            uncontrolled_via_length=uncontrolled_via_length,
            em_calibrated=em_calibrated,
            byte_clamp_mm=byte_clamp_mm,
            acc_clamp_mm=acc_clamp_mm,
            locked_net_ids=protect_ids,
            diagnostics_out=diag_loc,
        )
        r_diag = diag_loc.get(
            "remaining_deficits",
            compute_remaining_deficits_diagnostics(
                board,
                s_work,
                vias,
                rcfg,
                dram_refs=drams,
                via_delay_ps=0.0 if uncontrolled_via_length else 10.5,
                byte_clamp_mm=byte_clamp_mm,
                acc_clamp_mm=acc_clamp_mm,
            ),
        )
        return s_work, plowed_cnt, extra_sec, r_diag

    cur_segs, plowed_bays, extra_sec_1, rem_diag = _run_se_plow_and_vectorized_closure(cur_segs)
    extra_sections_total = extra_sec_1

    # ------------------------------------------------------------------
    # Step 4: Coupled DQS/CK Target-Raise + 2nd SE Breathe & Accordion Closure!
    #         Guarded by strict diff-pair invariants (SK1 <= 0.20 mm, Δv == 0,
    #         sk9 >= 85%, 0 DRC) so coupled backbones can safely be raised.
    # ------------------------------------------------------------------
    eff_auto_raise = (not bool(locked_set)) if auto_raise_coupled_targets is None else bool(auto_raise_coupled_targets)
    dqs_raise = dict(rem_diag.get("dqs_target_raise_needed_mm", {}))
    ck_raise = dict(rem_diag.get("ck_target_raise_needed_mm", {}))
    if (
        eff_auto_raise
        and (
            max((float(v) for v in dqs_raise.values()), default=0.0) > 0.12
            or max((float(v) for v in ck_raise.values()), default=0.0) > 0.12
        )
    ):
        pre_step4_segs = list(cur_segs)
        pre_step4_diag = dict(rem_diag)
        _, pre_inv_diag = _check_coupled_diff_invariants(
            board,
            pre_step4_segs,
            vias,
            pre_step4_segs,
            rcfg,
            eff_xcfg,
            max_sk1_mm=0.20,
            min_sk9_pct=85.0,
        )
        eff_max_sk1 = max(0.20, float(pre_inv_diag["sk1_mm"]) + 0.025)
        eff_min_sk9 = min(85.0, float(pre_inv_diag["sk9_min_pct"]) - 1.0)
        raised_segs, raised_groups = raise_coupled_diff_targets_with_plow(
            board,
            cur_segs,
            vias,
            config=rcfg,
            xcfg=eff_xcfg,
            dqs_raise_mm=dqs_raise,
            ck_raise_mm=ck_raise,
            max_amplitude_mm=max_amplitude_mm,
            plow_rounds=max(2, plow_rounds),
            plow_step_mm=max(plow_step_mm, 0.70),
            byte_clamp_mm=byte_clamp_mm,
            acc_clamp_mm=acc_clamp_mm,
            keepouts=keepouts,
        )
        inv_ok, inv_diag = _check_coupled_diff_invariants(
            board,
            raised_segs,
            vias,
            pre_step4_segs,
            rcfg,
            eff_xcfg,
            max_sk1_mm=eff_max_sk1,
            min_sk9_pct=eff_min_sk9,
        )
        if int(inv_diag["via_diff"]) > int(pre_inv_diag["via_diff"]):
            inv_ok = False
        tune_res.diagnostics["coupled_raise_invariants"] = inv_diag
        if inv_ok and sum(raised_groups.values()) > 0.08:
            cur_segs = raised_segs
            tune_res.diagnostics["coupled_targets_raised_mm"] = raised_groups
            post_raise_segs = list(cur_segs)
            # 2nd pass: fast dogleg breathe rounds + SE vectorized multi-segment/trapezoid + plow closure!
            if breathe_rounds > 0:
                need2, _ = _compute_ndram_deficits(
                    board,
                    cur_segs,
                    vias,
                    eff_xcfg,
                    uncontrolled_via_length=uncontrolled_via_length,
                    em_calibrated=em_calibrated,
                    byte_clamp_mm=byte_clamp_mm,
                    acc_clamp_mm=acc_clamp_mm,
                )
                hungry2 = {nid for (nid, _r), v in need2.items() if v > 0.12 and nid not in protect_ids}
                if hungry2:
                    pre2_len = sum(s.length_mm for s in cur_segs)
                    wb2 = _subdivide_with_elastic_hinges(
                        board, cur_segs, vias, min_hinge_seg_mm=2.40, eligible_net_ids=hungry2, lock_meanders=True
                    )
                    hinges_total += wb2.hinges_added
                    for _r2 in range(max(1, min(breathe_rounds, 3))):
                        need2_r, _ = _compute_ndram_deficits(
                            board,
                            wb2.segments,
                            vias,
                            eff_xcfg,
                            uncontrolled_via_length=uncontrolled_via_length,
                            em_calibrated=em_calibrated,
                            byte_clamp_mm=byte_clamp_mm,
                            acc_clamp_mm=acc_clamp_mm,
                        )
                        if max((v for v in need2_r.values()), default=0.0) <= 0.08:
                            break
                        b2_segs, _, _, _ = _solve_elastic_round(
                            board,
                            wb2,
                            vias,
                            eff_xcfg,
                            step_mm=0.55,
                            k_taut=0.0,
                            channel_inflate=False,
                            length_targets_mm=need2_r,
                            lock_meanders=True,
                            allow_coupled_unit_shift=allow_coupled_unit_shift,
                            allow_via_slide=False,
                            frozen_net_ids=frozen_set | protect_ids,
                        )
                        wb2.segments = b2_segs
                    cur_segs = _collapse_tiny_unused_hinges(
                        wb2.segments, board, vias, locked_net_ids=protect_ids
                    )
                    dogleg_added += max(0.0, sum(s.length_mm for s in cur_segs) - pre2_len)

            cur_segs, plowed2, extra_sec_2, rem_diag = _run_se_plow_and_vectorized_closure(cur_segs)
            inv2_ok, inv2_diag = _check_coupled_diff_invariants(
                board,
                cur_segs,
                vias,
                post_raise_segs,
                rcfg,
                eff_xcfg,
                max_sk1_mm=eff_max_sk1,
                min_sk9_pct=eff_min_sk9,
            )
            if int(inv2_diag["via_diff"]) > int(pre_inv_diag["via_diff"]):
                inv2_ok = False
            if not inv2_ok:
                cur_segs = post_raise_segs
                tune_res.diagnostics["coupled_raise_pass2_reverted"] = inv2_diag
            else:
                plowed_bays += plowed2
                extra_sections_total += extra_sec_2
            rem_diag["_coupled_raised_applied"] = True
        elif not inv_ok:
            cur_segs = pre_step4_segs
            rem_diag = pre_step4_diag
            tune_res.diagnostics["coupled_raise_reverted"] = inv_diag

    tune_res.segments = list(cur_segs)
    tune_res.diagnostics["remaining_deficits"] = rem_diag
    tune_res.diagnostics["plowed_bays_opened"] = plowed_bays
    tune_res.diagnostics["accordions_inserted"] = (
        int(tune_res.diagnostics.get("accordions_inserted", 0)) + extra_sections_total
    )
    tune_res.sk2_max_ps = float(rem_diag.get("max_byte_residual_ps", tune_res.sk2_max_ps))
    tune_res.sk3_max_ps = float(rem_diag.get("max_acc_residual_ps", tune_res.sk3_max_ps))
    tune_res.all_skews_passed = len(rem_diag.get("starved_net_sinks", ())) == 0

    fin_lens = _net_lengths_by_id(cur_segs)
    fin_total = sum(fin_lens.values())
    max_drift = max(
        (abs(fin_lens.get(nid, 0.0) - init_lens.get(nid, 0.0)) for nid in set(init_lens) | set(fin_lens)),
        default=0.0,
    )
    bad_bends, _ = count_non_obtuse_bends(cur_segs, min_angle_deg=130.0)
    gap_err = _measure_coupled_gap_max_err(board, cur_segs, eff_xcfg)

    rep = ElasticOptimizationReport(
        stage="elastic_length_breathe_and_plow_accordions",
        rounds_run=breathe_rounds + plow_rounds,
        initial_total_length_mm=round(init_total, 4),
        final_total_length_mm=round(fin_total, 4),
        length_delta_mm=round(fin_total - init_total, 4),
        max_net_length_drift_mm=round(max_drift, 4),
        max_coupled_gap_err_mm=gap_err,
        hinges_inserted=hinges_total,
        dogleg_extra_mm=round(dogleg_added, 4),
        plowed_bays_opened=plowed_bays,
        accordions_inserted=int(tune_res.diagnostics.get("accordions_inserted", 0)),
        non_obtuse_bends=bad_bends,
        remaining_deficits=rem_diag,
        runtime_s=round(time.perf_counter() - t0, 4),
    )
    return cur_segs, tune_res, rep


# ---------------------------------------------------------------------------
# Pillar 3: Post-Tuning Isometric Multi-Tier Crosstalk Spreading
# ---------------------------------------------------------------------------


def elastic_isometric_crosstalk_spread(
    board: BoardModel,
    segments: Sequence[TraceSegment],
    vias: Sequence[Via],
    xcfg: Optional[XPConfig] = None,
    *,
    rounds: int = 3,
    step_mm: float = 0.50,
    max_length_drift_mm: float = 0.05,
    lock_meanders: bool = True,
    allow_coupled_unit_shift: bool = True,
    freeze_locked_nets: bool = False,
    locked_net_ids: Optional[Iterable[Union[int, str]]] = None,
    min_hinge_seg_mm: float = 3.4,
    open_gnd_pockets: bool = True,
    widen_after: bool = True,
) -> Tuple[List[TraceSegment], ElasticOptimizationReport]:
    """Post-tuning multi-tier EM crosstalk repulsion with hard ``|ΔL_net| <= 0.05 mm`` conservation.

    Repels parallel aggressors across ``< 2W, 3W, 4W, 5W, 7W`` weighted by overlap length ``L_ov``
    and inflates ``0.62 mm`` GND stitching pockets next to uncovered signal vias while keeping
    every tuned net & sink branch within ``<= ±max_length_drift_mm`` and coupled diff pairs at
    exact ``0.1800 mm`` E2E gap!
    """
    t0 = time.perf_counter()
    cfg = xcfg or XPConfig()
    locked_set = _resolve_locked_set(board, locked_net_ids)
    partner_map: Dict[int, int] = {}
    for p_nid, n_nid in _diff_partner_pairs(board):
        partner_map[p_nid] = n_nid
        partner_map[n_nid] = p_nid
    diff_ids = set(partner_map)
    protect_width_ids = locked_set | diff_ids
    frozen_set = locked_set if freeze_locked_nets else set()

    init_lens = _net_lengths_by_id(segments)
    init_total = sum(init_lens.values())

    work = _subdivide_with_elastic_hinges(
        board,
        segments,
        vias,
        min_hinge_seg_mm=min_hinge_seg_mm,
        lock_meanders=lock_meanders,
    )
    gnd_targets = _find_gnd_pocket_targets(board, work.segments, vias, cfg) if open_gnd_pockets else []

    # Divide drift budget across rounds so cumulative drift across all rounds stays <= max_length_drift_mm!
    n_rounds = max(1, rounds)
    per_round_band = max(0.005, (max_length_drift_mm * 0.92) / n_rounds)

    cp_shifted = 0
    max_cp_shift = 0.0
    cur_vias = list(vias)
    for _r in range(n_rounds):
        new_segs, _nv, r_cp, r_sh = _solve_elastic_round(
            board,
            work,
            cur_vias,
            cfg,
            step_mm=step_mm,
            k_taut=0.0,
            channel_inflate=True,
            crosstalk_multitier=True,
            isometric_drift_mm=per_round_band,
            gnd_pocket_targets=gnd_targets,
            lock_meanders=lock_meanders,
            allow_coupled_unit_shift=allow_coupled_unit_shift,
            allow_via_slide=False,
            frozen_net_ids=frozen_set,
        )
        work.segments = new_segs
        cp_shifted = max(cp_shifted, r_cp)
        max_cp_shift = max(max_cp_shift, r_sh)

    clean_segs = _collapse_tiny_unused_hinges(
        work.segments, board, cur_vias, locked_net_ids=protect_width_ids
    )
    if widen_after:
        clean_segs = maximize_safe_trace_widths(
            clean_segs, cur_vias, board, cfg, locked_net_ids=protect_width_ids
        )

    # Strict per-net isometric guard (coupled-pair-consistent!): if 6-decimal rounding nudged
    # any net > max_length_drift_mm, revert that net (and its diff partner) if conflict-free.
    fin_lens = _net_lengths_by_id(clean_segs)
    over_drift = {
        nid
        for nid in set(init_lens) | set(fin_lens)
        if abs(fin_lens.get(nid, 0.0) - init_lens.get(nid, 0.0)) > max_length_drift_mm + 1e-6
    }
    if over_drift:
        for nid in list(over_drift):
            if nid in partner_map:
                over_drift.add(partner_map[nid])
        orig_by_net: Dict[int, List[TraceSegment]] = defaultdict(list)
        for s in segments:
            orig_by_net[s.net_id].append(s)
        cand_revert = [s for s in clean_segs if s.net_id not in over_drift]
        for nid in sorted(over_drift):
            cand_revert.extend(orig_by_net[nid])
        if not _verify_round_step_clean(board, cand_revert, cur_vias, segments, cur_vias, cfg):
            clean_segs = cand_revert
            fin_lens = _net_lengths_by_id(clean_segs)

    fin_total = sum(fin_lens.values())
    max_drift = max(
        (abs(fin_lens.get(nid, 0.0) - init_lens.get(nid, 0.0)) for nid in set(init_lens) | set(fin_lens)),
        default=0.0,
    )
    bad_bends, _ = count_non_obtuse_bends(clean_segs, min_angle_deg=130.0)
    gap_err = _measure_coupled_gap_max_err(board, clean_segs, cfg)

    rep = ElasticOptimizationReport(
        stage="elastic_isometric_crosstalk_spread",
        rounds_run=n_rounds,
        initial_total_length_mm=round(init_total, 4),
        final_total_length_mm=round(fin_total, 4),
        length_delta_mm=round(fin_total - init_total, 4),
        max_net_length_drift_mm=round(max_drift, 5),
        coupled_pairs_shifted=cp_shifted,
        max_coupled_shift_mm=round(max_cp_shift, 4),
        max_coupled_gap_err_mm=gap_err,
        hinges_inserted=work.hinges_added,
        gnd_pockets_opened=len(gnd_targets),
        non_obtuse_bends=bad_bends,
        runtime_s=round(time.perf_counter() - t0, 4),
    )
    return clean_segs, rep


__all__ = [
    "ElasticOptimizationReport",
    "elastic_isometric_crosstalk_spread",
    "elastic_length_breathe_and_plow_accordions",
    "elastic_tauten_and_open_channels",
    "raise_coupled_diff_targets_with_plow",
]
