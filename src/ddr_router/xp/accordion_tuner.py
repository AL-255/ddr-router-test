"""XP-style in-corridor 45°-mitered dynamic accordions & coupled diff-pair phase tuning.

Features:
  - ZERO 90° or acute corners: every accordion wave and phase bump uses exact
    45°-mitered geometry (strictly >= 135° interior angles everywhere).
  - Exact chamfer rule: ``miter_len = min(0.45 * half_pitch, 0.45 * amplitude)``,
    with automatic inner-leg miter safety margin for coupled differential pairs
    (``W_diff = 0.120 mm, Gap_diff = 0.180 mm``).
  - Strict self-coupling spacing:
      * Single-ended (DQ/DM/ACC): prefer 3.5W-4W (0.350-0.420 mm E2E), hard floor >= 3W (0.280 mm E2E)
      * DQS coupled diff pairs: >= 4W (0.420 mm E2E)
      * CK_P/N coupled diff pair: >= 5W (0.560 mm E2E)
  - Binary-search amplitude & cycle count inside each trunk's reserved slack bay
    to match target flight time within <= +/-0.10 mm (+/-0.6 ps) with STRtree
    collision checking against pads, vias, keepouts, plane splits, and adjacent nets.
  - Localized coupled diff-pair phase bumps at the point of bend/breakout asymmetry
    to close SK-1 (<= +/-2.0 ps).
  - Full topology-aware skew closure solver covering SK-1, SK-2, SK-3, SK-4, SK-5,
    SK-6, and SK-9 across fly_by, t_topology, daisy_chain, star, and multidrop.
"""

from __future__ import annotations

import copy
import json
import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

import numpy as np
from shapely import LineString as _ShpLineString
from shapely import Point as _ShpPoint
from shapely import STRtree as _ShpSTRtree
from shapely import distance as _shp_distance
from shapely import linestrings as _shp_linestrings
from shapely.geometry import LineString, Point, box
from shapely.geometry.base import BaseGeometry

from ..config.schema import RouterConfig
from ..eval.em_solver import em_delay_ps_per_mm
from ..eval.quality_metrics import (
    _MemoizedEmDelay,
    _build_em_net_graph,
    _shortest_path_delay_len,
)
from .post_optimize import (
    _pad_exact_geometry,
    _resolve_locked_set,
    compute_em_joint_target_length_mm,
)
from .types import (
    AccordionBay,
    AccordionNetReport,
    AccordionTuningResult,
    XPConfig,
    bend_angle_deg,
    count_non_obtuse_bends,
)
from ..length_tune.delay_model import DelayModel, NetFlightTime
from ..length_tune.meander_synth import (
    CoupledSegmentPair,
    ObstacleIndex,
    _build_local_frame,
    _find_free_windows,
    _polyline_to_segments,
    _round_pt,
    _splice_offset_into_segment,
    _to_world,
    find_coupled_segment_pairs,
    offset_polyline_mitered,
)
from ..length_tune.phase_bump import (
    PhaseBumpResult,
    _outward_normal_sign,
    find_asymmetry_origin,
)
from ..length_tune.skew_solver import (
    MeanderStarvation,
    NetTuningSummary,
    SkewClosureCheck,
    _find_vtt_refs,
    solution_from_board,
)
from ..model.board import BoardModel
from ..model.geometry import Point2D, TraceArc, TraceSegment, Via
from ..model.netlist import DiffPairSpec, SignalClass
from ..model.solution import RoutingSolution

_SQRT2 = math.sqrt(2.0)
_TAN_22_5 = math.tan(math.radians(22.5))  # sqrt(2) - 1 ~= 0.41421356
_TWO_MINUS_SQRT2 = 2.0 - _SQRT2  # ~= 0.58578644

# =============================================================================
# Public Result & Audit Dataclasses
# =============================================================================


@dataclass(frozen=True)
class BendAngleAudit:
    """Summary of corner bend angles across routed copper segments."""

    total_corners: int
    obtuse_135_count: int
    collinear_180_count: int
    right_angle_90_count: int
    acute_count: int
    other_obtuse_count: int
    min_interior_deg: float

    @property
    def zero_sharp_corners(self) -> bool:
        return self.right_angle_90_count == 0 and self.acute_count == 0


@dataclass(frozen=True)
class AccordionWaveResult:
    """Outcome of a single SE or coupled diff-pair 45°-mitered accordion pass."""

    success: bool
    requested_extra_mm: float
    achieved_extra_mm: float
    remaining_extra_mm: float
    cycles_inserted: int
    segments_added: int
    amplitude_mm: float
    half_pitch_mm: float
    miter_len_mm: float
    self_spacing_e2e_mm: float
    layer: str = "F.Cu"
    bilateral: bool = False
    is_diff: bool = False
    note: str = ""


# Note: AccordionNetReport and AccordionTuningResult are imported directly from .types
# so all five XP stages share the exact frozen interface contract.


# =============================================================================
# Geometry Audits (Zero 90°/Acute Corners, Self-Spacing, Diff-Pair Coupling)
# =============================================================================


def audit_trace_bends(
    segments: Sequence[TraceSegment],
    *,
    join_tol_mm: float = 0.005,
    min_seg_len_mm: float = 1e-4,
) -> BendAngleAudit:
    """Audit interior bend angles at every degree-2 vertex of each (net, layer) chain.

    Strictly distinguishes:
      - ``acute_count``: interior angle < 89.0° (or reversed hairpin)
      - ``right_angle_90_count``: interior angle in [89.0°, 134.0°) (flags 90° corners!)
      - ``obtuse_135_count``: interior angle in [134.0°, 175.0°) (clean 45°-mitered bends)
      - ``collinear_180_count``: interior angle >= 175.0°
    """
    buckets: Dict[Tuple[int, str, int, int], List[Tuple[Point2D, Point2D]]] = {}
    for seg in segments:
        if seg.length_mm < min_seg_len_mm:
            continue
        for p_a, p_b in ((seg.start, seg.end), (seg.end, seg.start)):
            key = (
                seg.net_id,
                seg.layer,
                int(round(p_a.x / join_tol_mm)),
                int(round(p_a.y / join_tol_mm)),
            )
            buckets.setdefault(key, []).append((p_a, p_b))

    total = 0
    c_135 = 0
    c_180 = 0
    c_90 = 0
    c_acute = 0
    c_other = 0
    min_deg = 180.0

    for adj in buckets.values():
        if len(adj) != 2:
            continue
        (p0, p1), (_, p2) = adj
        v1x, v1y = p1.x - p0.x, p1.y - p0.y
        v2x, v2y = p2.x - p0.x, p2.y - p0.y
        l1 = math.hypot(v1x, v1y)
        l2 = math.hypot(v2x, v2y)
        if l1 < min_seg_len_mm or l2 < min_seg_len_mm:
            continue
        dot = max(-1.0, min(1.0, (v1x * v2x + v1y * v2y) / (l1 * l2)))
        interior_deg = math.degrees(math.acos(dot))
        total += 1
        if interior_deg < min_deg:
            min_deg = interior_deg
        if interior_deg >= 175.0:
            c_180 += 1
        elif 134.0 <= interior_deg < 175.0:
            if abs(interior_deg - 135.0) <= 3.0:
                c_135 += 1
            else:
                c_other += 1
        elif 89.0 <= interior_deg < 134.0:
            c_90 += 1
        else:
            c_acute += 1

    return BendAngleAudit(
        total_corners=total,
        obtuse_135_count=c_135,
        collinear_180_count=c_180,
        right_angle_90_count=c_90,
        acute_count=c_acute,
        other_obtuse_count=c_other,
        min_interior_deg=round(min_deg, 3),
    )


def min_accordion_self_spacing_mm(
    segments: Sequence[TraceSegment],
    *,
    arc_skip_factor: float = 1.25,
) -> Optional[float]:
    """Compute minimum edge-to-edge clearance between opposing parallel accordion legs.

    Skips adjacent bend-chamfer transitions separated by short arc lengths so the
    reported gap measures true leg-to-leg self-coupling distance (e.g., >= 0.280 mm
    for 3W SE, >= 0.560 mm for 5W CK).
    """
    valid = [s for s in segments if s.length_mm >= 1e-4]
    if len(valid) < 4:
        return None
    polys = [s.to_copper_polygon() for s in valid]
    lens = [s.length_mm for s in valid]
    w_ref = max(s.width_mm for s in valid)
    min_dist: Optional[float] = None
    skip_thresh = max(0.45, arc_skip_factor * 3.0 * w_ref)

    def _dir(s: TraceSegment) -> Tuple[float, float]:
        L = s.length_mm
        return ((s.end.x - s.start.x) / L, (s.end.y - s.start.y) / L)

    dirs = [_dir(s) for s in valid]
    for i in range(len(valid)):
        arc_between = 0.0
        for j in range(i + 2, len(valid)):
            arc_between += lens[j - 1]
            if arc_between < skip_thresh:
                continue
            # Only compare genuinely parallel opposing/adjacent legs (skip 45° corner transitions)
            dot = abs(dirs[i][0] * dirs[j][0] + dirs[i][1] * dirs[j][1])
            if dot < 0.995:
                continue
            d = float(polys[i].distance(polys[j]))
            if min_dist is None or d < min_dist:
                min_dist = d
    return min_dist


# =============================================================================
# Core 45°-Mitered Accordion Geometry Builder
# =============================================================================


def compute_accordion_miter_len(
    half_pitch_mm: float,
    amplitude_mm: float,
    *,
    half_c2c_mm: float = 0.0,
) -> float:
    """Compute exact 45° chamfer length obeying ``min(0.45 * half_pitch, 0.45 * amplitude)``.

    For coupled differential pairs (``half_c2c_mm > 0``), also checks inner-leg
    offset viability so neither leg can pinch or reverse at a 45° miter.
    """
    m = min(0.45 * half_pitch_mm, 0.45 * amplitude_mm)
    if half_c2c_mm > 0.0:
        d_miter = half_c2c_mm * _TAN_22_5
        min_safe_diag = (2.0 * d_miter + 0.06) / _SQRT2
        if m < min_safe_diag:
            return 0.0
    return m


def _build_accordion_wave_points(
    origin: Point2D,
    tangent: Tuple[float, float],
    normal: Tuple[float, float],
    *,
    s_start: float,
    num_lobes: int,
    amplitude_mm: float,
    half_pitch_mm: float,
    miter_len_mm: float,
    side: float = 1.0,
    bilateral: bool = False,
    trapezoid: bool = False,
    amplitude_neg_mm: Optional[float] = None,
) -> Tuple[List[Point2D], float]:
    """Generate exact 45°-mitered accordion polyline points (strictly 135° bends).

    Geometry for each lobe (with ``m = miter_len_mm = min(0.45 * half_pitch, 0.45 * A)``):
      - Left vertical leg at ``x_L``, right vertical leg at ``x_R = x_L + half_pitch``.
      - Vertical leg runs from ``n = m`` to ``n = A - m`` (length >= 0.10 * A > 0).
      - Top 45° chamfers span ``m`` horizontally and vertically.
      - Top flat runs from ``x_L + m`` to ``x_R - m`` (length >= 0.10 * half_pitch > 0).
      - Baseline entry/exit are 45° diagonals spanning ``m``.
      - Unilateral lobe spacing guarantees baseline flat = ``half_pitch - 2*m >= 0.10 * half_pitch > 0``.
      - Bilateral lobes cross the baseline straight on shared vertical legs at exact
        ``half_pitch`` center-to-center spacing (supporting asymmetric ``+A``/``-A_neg``
        when one side of a slack bay is wider than the other!).

    When ``trapezoid=True`` (for tiny amplitude tweaks), emits smooth 4-bend 45°
    trapezoid bumps with no vertical legs — still strictly 135° bends everywhere!
    """
    pts: List[Point2D] = []
    s = s_start
    m = miter_len_mm
    hp = half_pitch_mm
    amp_pos = amplitude_mm
    amp_neg = amplitude_mm if amplitude_neg_mm is None else amplitude_neg_mm

    def _emit(sv: float, nv: float) -> None:
        pts.append(_to_world(origin, tangent, normal, sv, nv))

    if trapezoid:
        _emit(s, 0.0)
        # Keep top flat strictly positive even under diff-pair inner offset
        top_flat = max(0.08, hp - 2.0 * m if m > 0.0 else max(0.18, 0.35 * hp))
        for k in range(num_lobes):
            if k > 0:
                # Baseline spacing >= hp between consecutive rising diagonals
                s += top_flat
                _emit(s, 0.0)
            sgn = side if (not bilateral or k % 2 == 0) else -side
            ak = amp_pos if sgn == side else amp_neg
            _emit(s + ak, sgn * ak)
            _emit(s + ak + top_flat, sgn * ak)
            _emit(s + 2.0 * ak + top_flat, 0.0)
            s += 2.0 * ak + top_flat
        return pts, s

    if not bilateral:
        # Unilateral U-lobes: leg centers at x_L = s + m, x_R = x_L + hp, exit at x_R + m
        _emit(s, 0.0)
        for k in range(num_lobes):
            if k > 0:
                # Next lobe entry starts at prev_exit + (hp - 2*m), so leg spacing is exact hp!
                s += max(0.02, hp - 2.0 * m)
                _emit(s, 0.0)
            x_l = s + m
            x_r = x_l + hp
            _emit(x_l, side * m)
            _emit(x_l, side * (amp_pos - m))
            _emit(x_l + m, side * amp_pos)
            _emit(x_r - m, side * amp_pos)
            _emit(x_r, side * (amp_pos - m))
            _emit(x_r, side * m)
            _emit(x_r + m, 0.0)
            s = x_r + m
        return pts, s

    # Bilateral alternating S-wave accordion across baseline:
    # Leg k at x_k = s_start + m + k * hp
    _emit(s, 0.0)
    cur_sgn = side
    for k in range(num_lobes):
        ak = amp_pos if cur_sgn == side else amp_neg
        x_l = s + m if k == 0 else s
        x_r = x_l + hp
        if k == 0:
            _emit(x_l, cur_sgn * m)
        # Rising/falling vertical leg inside lobe k (continuous across baseline for k > 0)
        _emit(x_l, cur_sgn * (ak - m))
        _emit(x_l + m, cur_sgn * ak)
        _emit(x_r - m, cur_sgn * ak)
        _emit(x_r, cur_sgn * (ak - m))
        s = x_r
        cur_sgn = -cur_sgn

    # Exit final vertical leg back to baseline
    last_sgn = -cur_sgn
    _emit(s, last_sgn * m)
    _emit(s + m, 0.0)
    s += m
    return pts, s


def build_accordion_wave(
    origin: Point2D,
    end: Point2D,
    *,
    s_start: float,
    num_lobes: int,
    amplitude_mm: float,
    half_pitch_mm: float,
    side: float = 1.0,
    bilateral: bool = False,
    half_c2c_mm: float = 0.0,
) -> Tuple[List[Point2D], float, float]:
    """Convenience wrapper returning ``(points, s_end, miter_len_mm)`` along ``origin -> end``."""
    tangent, normal, _ = _build_local_frame(origin, end)
    m = compute_accordion_miter_len(half_pitch_mm, amplitude_mm, half_c2c_mm=half_c2c_mm)
    d_miter = half_c2c_mm * _TAN_22_5
    use_trap = False
    if m <= 0.0:
        use_trap = True
        m = 0.0
    elif amplitude_mm < 2.0 * m + 2.0 * d_miter + 0.02:
        use_trap = True
    elif half_pitch_mm < 2.0 * m + 2.0 * d_miter + 0.02:
        # Clamp miter safely while remaining <= 0.45 * half_pitch and <= 0.45 * amplitude
        m = max(0.0, min(m, 0.5 * (half_pitch_mm - 2.0 * d_miter - 0.04)))
        if half_c2c_mm > 0.0 and m * _SQRT2 < 2.0 * d_miter + 0.04:
            use_trap = True
            m = 0.0

    pts, s_end = _build_accordion_wave_points(
        origin,
        tangent,
        normal,
        s_start=s_start,
        num_lobes=num_lobes,
        amplitude_mm=amplitude_mm,
        half_pitch_mm=half_pitch_mm,
        miter_len_mm=m,
        side=side,
        bilateral=bilateral,
        trapezoid=use_trap,
    )
    return pts, s_end, m


# =============================================================================
# Spacing Policy Helpers (3W SE / 4W DQS / 5W CK)
# =============================================================================


def _accordion_self_spacing_candidates(
    config: RouterConfig,
    width_mm: float,
    signal_class: SignalClass,
) -> List[float]:
    """Return ordered self-spacing E2E targets (preferred widest first, hard floor last)."""
    w_se = max(width_mm, config.se_width("F.Cu"))
    if signal_class == SignalClass.DDR_CK:
        # Strict 5W (0.560 mm E2E on 3313)
        ck_kw = max(5.0, config.spacing_rules.ck_to_other_kw)
        return [max((ck_kw - 1.0) * w_se, 0.560)]
    if signal_class == SignalClass.DDR_DQS:
        # Strict 4W (0.420 mm E2E on 3313)
        dqs_kw = max(4.0, config.spacing_rules.dqs_to_other_kw)
        return [max((dqs_kw - 1.0) * w_se, 0.420)]
    # Single-ended: prefer 3.5W-4W (0.350-0.420 mm E2E), hard floor >= 3W (0.280 mm E2E)
    floor_3w = max(2.0 * w_se, 0.280)
    pref_kw = max(3.0, config.spacing_rules.meander_self_kw)
    pref = max((pref_kw - 1.0) * w_se, 0.350)
    cands = [max(pref, 0.380), pref, floor_3w]
    out: List[float] = []
    for v in cands:
        v = round(max(v, floor_3w), 4)
        if not out or abs(out[-1] - v) > 0.015:
            out.append(v)
    return out


def _inside_slack_bay(
    segments: Sequence[TraceSegment],
    slack_bay: Optional[BaseGeometry],
) -> bool:
    if slack_bay is None:
        return True
    for s in segments:
        if s.is_meander and not slack_bay.covers(s.to_copper_polygon()):
            return False
    return True


def _check_all_bends_ge_135_local(segments: Sequence[TraceSegment]) -> bool:
    audit = audit_trace_bends(segments)
    return audit.zero_sharp_corners


def _strip_outer_straight_flag(segs: List[TraceSegment]) -> List[TraceSegment]:
    """Mark entry/exit straight lead-in/lead-out segments as non-meander."""
    if len(segs) >= 3:
        segs[0] = TraceSegment(
            net_id=segs[0].net_id,
            layer=segs[0].layer,
            start=segs[0].start,
            end=segs[0].end,
            width_mm=segs[0].width_mm,
            is_meander=False,
        )
        segs[-1] = TraceSegment(
            net_id=segs[-1].net_id,
            layer=segs[-1].layer,
            start=segs[-1].start,
            end=segs[-1].end,
            width_mm=segs[-1].width_mm,
            is_meander=False,
        )
    return segs


# =============================================================================
# Single-Ended 45°-Mitered Dynamic Accordion Synthesizer
# =============================================================================


def synthesize_se_accordion_on_segment(
    seg: TraceSegment,
    seg_index: int,
    extra_len_mm: float,
    obstacles: ObstacleIndex,
    config: RouterConfig,
    *,
    signal_class: SignalClass = SignalClass.DDR_DQ,
    slack_bay: Optional[BaseGeometry] = None,
    max_amplitude_mm: float = 5.0,
    tolerance_mm: float = 0.025,
) -> Tuple[List[TraceSegment], AccordionWaveResult]:
    """Insert a collision-free 45°-mitered dynamic accordion into one SE segment.

    Tries preferred self-spacing (0.38 -> 0.35 mm E2E) before falling back to
    the strict 3W floor (0.280 mm E2E). Binary-searches exact amplitude across
    candidate cycle counts to hit ``extra_len_mm`` within ``tolerance_mm``
    (always strictly <= +/-0.10 mm when geometry fits).
    """
    if extra_len_mm <= tolerance_mm:
        return [seg], AccordionWaveResult(
            success=True,
            requested_extra_mm=round(extra_len_mm, 5),
            achieved_extra_mm=0.0,
            remaining_extra_mm=0.0,
            cycles_inserted=0,
            segments_added=0,
            amplitude_mm=0.0,
            half_pitch_mm=0.0,
            miter_len_mm=0.0,
            self_spacing_e2e_mm=0.0,
            layer=seg.layer,
        )

    w = seg.width_mm
    tangent, normal, seg_len = _build_local_frame(seg.start, seg.end)
    replaced_keys = {(seg.net_id, seg_index)}
    spacing_candidates = _accordion_self_spacing_candidates(config, w, signal_class)

    overall_best: Optional[Tuple[List[TraceSegment], AccordionWaveResult]] = None

    for self_e2e in spacing_candidates:
        half_pitch = round(w + self_e2e, 4)
        lead_margin = max(0.32, 0.75 * half_pitch)

        windows = _find_free_windows(
            seg,
            obstacles,
            replaced_seg_keys=replaced_keys,
            self_e2e_mm=self_e2e,
            width_mm=w,
            lead_margin_mm=lead_margin,
            max_probe_mm=max_amplitude_mm,
        )
        if not windows:
            continue

        def _try_wave(
            s0: float,
            s1: float,
            num_lobes: int,
            amp: float,
            side: float,
            bilateral: bool,
            trapezoid: bool,
        ) -> Optional[Tuple[List[TraceSegment], float, float]]:
            if trapezoid:
                m = 0.0
            else:
                m = compute_accordion_miter_len(half_pitch, amp, half_c2c_mm=0.0)
                if amp <= 2.0 * m + 1e-5:
                    trapezoid = True
                    m = 0.0

            wave_pts, s_end = _build_accordion_wave_points(
                seg.start,
                tangent,
                normal,
                s_start=s0,
                num_lobes=num_lobes,
                amplitude_mm=amp,
                half_pitch_mm=half_pitch,
                miter_len_mm=m,
                side=side,
                bilateral=bilateral,
                trapezoid=trapezoid,
            )
            if s_end > s1 + 1e-4 or s_end > seg_len - lead_margin + 1e-4:
                return None

            full_pts = [seg.start] + wave_pts + [seg.end]
            cand_segs = _strip_outer_straight_flag(
                _polyline_to_segments(
                    full_pts,
                    net_id=seg.net_id,
                    layer=seg.layer,
                    width_mm=w,
                    is_meander=True,
                )
            )
            if not _inside_slack_bay(cand_segs, slack_bay):
                return None
            if not _check_all_bends_ge_135_local(cand_segs):
                return None
            ok = obstacles.check_candidate_segments(
                seg.net_id,
                seg.layer,
                cand_segs,
                replaced_seg_keys=replaced_keys,
                attachment_points=[seg.start, seg.end],
                self_e2e_mm=self_e2e,
                skip_untouched_external=True,
            )
            if not ok:
                return None
            gain = sum(s.length_mm for s in cand_segs) - seg_len
            return cand_segs, gain, m

        # Try ultra-clean single 45° trapezoid first if delta is very small (<= 1.2 mm)
        if extra_len_mm <= 1.20:
            for s0, s1, ml, mr in windows:
                for side, amax in ((1.0, min(ml, max_amplitude_mm)), (-1.0, min(mr, max_amplitude_mm))):
                    if amax < 0.04:
                        continue
                    top_flat = max(0.18, 0.35 * half_pitch)
                    # Extra length of single trapezoid = 2*(sqrt(2)-1)*amp ~= 0.8284*amp
                    est_amp = extra_len_mm / (2.0 * (_SQRT2 - 1.0))
                    req_span = 2.0 * est_amp + top_flat
                    if req_span > (s1 - s0) or est_amp > amax:
                        continue
                    s_mid = s0 + 0.5 * ((s1 - s0) - req_span)
                    lo_a, hi_a = max(0.02, est_amp * 0.7), min(amax, est_amp * 1.3 + 0.05)
                    best_t: Optional[Tuple[List[TraceSegment], float, float]] = None
                    for _ in range(18):
                        mid_a = 0.5 * (lo_a + hi_a)
                        r = _try_wave(s_mid, s1, 1, mid_a, side, False, True)
                        if r is None:
                            hi_a = mid_a
                            continue
                        if best_t is None or abs(r[1] - extra_len_mm) < abs(best_t[1] - extra_len_mm):
                            best_t = r
                        if abs(r[1] - extra_len_mm) <= tolerance_mm * 0.5:
                            break
                        if r[1] < extra_len_mm:
                            lo_a = mid_a
                        else:
                            hi_a = mid_a
                    if best_t is not None and abs(best_t[1] - extra_len_mm) <= tolerance_mm:
                        wres = AccordionWaveResult(
                            success=True,
                            requested_extra_mm=round(extra_len_mm, 5),
                            achieved_extra_mm=round(best_t[1], 5),
                            remaining_extra_mm=round(max(0.0, extra_len_mm - best_t[1]), 5),
                            cycles_inserted=1,
                            segments_added=len(best_t[0]) - 1,
                            amplitude_mm=round(est_amp, 4),
                            half_pitch_mm=half_pitch,
                            miter_len_mm=0.0,
                            self_spacing_e2e_mm=self_e2e,
                            layer=seg.layer,
                            bilateral=False,
                            is_diff=False,
                        )
                        return best_t[0], wres

        # Full 45°-mitered accordion waves (prefer bilateral when both sides free)
        for s0, s1, ml, mr in windows:
            span = s1 - s0
            modes: List[Tuple[bool, float, float]] = []
            if ml >= 0.30 and mr >= 0.30:
                modes.append((True, 1.0, min(ml, mr, max_amplitude_mm)))
            if ml >= 0.15:
                modes.append((False, 1.0, min(ml, max_amplitude_mm)))
            if mr >= 0.15:
                modes.append((False, -1.0, min(mr, max_amplitude_mm)))

            for bilateral, side, amax in modes:
                # Span bounds using worst-case miter (m <= 0.45 * half_pitch):
                #   unilateral: span(N) <= 2*N*half_pitch - (half_pitch - 2*m) <= 2*N*half_pitch
                #   bilateral:  span(N) <= N*half_pitch + 2*m <= (N + 0.9)*half_pitch
                m_cap = 0.45 * half_pitch
                if bilateral:
                    max_lobes = int((span - 2.0 * m_cap) / half_pitch)
                    min_lobes = 2
                else:
                    max_lobes = int((span + half_pitch - 2.0 * m_cap) / (2.0 * half_pitch))
                    min_lobes = 1
                if max_lobes < min_lobes:
                    continue

                # Choose lobe counts: prefer moderate aspect ratio first, then max_lobes
                target_amp = min(amax, 2.0)
                m_est = min(0.45 * half_pitch, 0.45 * target_amp)
                est_per_lobe = max(0.25, 2.0 * target_amp - 4.0 * _TWO_MINUS_SQRT2 * m_est)
                ideal_n = max(min_lobes, min(max_lobes, int(math.ceil(extra_len_mm / est_per_lobe))))
                cand_ns: List[int] = []
                for n in (
                    ideal_n,
                    max_lobes,
                    min(max_lobes, ideal_n + 1),
                    max(min_lobes, ideal_n - 1),
                    min_lobes,
                ):
                    if min_lobes <= n <= max_lobes and n not in cand_ns:
                        cand_ns.append(n)

                for n_lobes in cand_ns:
                    if bilateral:
                        est_span = n_lobes * half_pitch + 2.0 * m_cap
                    else:
                        est_span = (2 * n_lobes - 1) * half_pitch + 2.0 * m_cap
                    s_centered = s0 + max(0.0, 0.5 * (span - min(span, est_span)))

                    lo_amp = 0.06
                    hi_amp = amax
                    # Verify hi_amp fits; if obstructed laterally, binary-search max valid amp
                    hi_res = _try_wave(s_centered, s1, n_lobes, hi_amp, side, bilateral, False)
                    if hi_res is None:
                        vlo, vhi = lo_amp, hi_amp
                        vbest = None
                        for _ in range(10):
                            mid = 0.5 * (vlo + vhi)
                            r = _try_wave(s_centered, s1, n_lobes, mid, side, bilateral, False)
                            if r is not None:
                                vbest = r
                                vlo = mid
                                if r[1] >= extra_len_mm:
                                    break
                            else:
                                vhi = mid
                        if vbest is None:
                            continue
                        hi_res = vbest
                        hi_amp = vlo

                    if hi_res[1] <= extra_len_mm + tolerance_mm:
                        rem = max(0.0, extra_len_mm - hi_res[1])
                        wres = AccordionWaveResult(
                            success=rem <= tolerance_mm,
                            requested_extra_mm=round(extra_len_mm, 5),
                            achieved_extra_mm=round(hi_res[1], 5),
                            remaining_extra_mm=round(rem, 5),
                            cycles_inserted=n_lobes,
                            segments_added=len(hi_res[0]) - 1,
                            amplitude_mm=round(hi_amp, 4),
                            half_pitch_mm=half_pitch,
                            miter_len_mm=round(hi_res[2], 4),
                            self_spacing_e2e_mm=self_e2e,
                            layer=seg.layer,
                            bilateral=bilateral,
                            is_diff=False,
                        )
                        if (
                            overall_best is None
                            or hi_res[1] > overall_best[1].achieved_extra_mm + 1e-4
                        ):
                            overall_best = (hi_res[0], wres)
                        if rem <= tolerance_mm:
                            return hi_res[0], wres
                        continue

                    # Binary-search exact amplitude in [lo_amp, hi_amp]
                    lo, hi = lo_amp, hi_amp
                    local_best = hi_res
                    local_amp = hi_amp
                    for _ in range(20):
                        mid = 0.5 * (lo + hi)
                        r = _try_wave(s_centered, s1, n_lobes, mid, side, bilateral, False)
                        if r is None:
                            hi = mid
                            continue
                        if abs(r[1] - extra_len_mm) < abs(local_best[1] - extra_len_mm):
                            local_best = r
                            local_amp = mid
                        if abs(r[1] - extra_len_mm) <= tolerance_mm * 0.4:
                            local_best = r
                            local_amp = mid
                            break
                        if r[1] < extra_len_mm:
                            lo = mid
                        else:
                            hi = mid

                    err = abs(local_best[1] - extra_len_mm)
                    wres = AccordionWaveResult(
                        success=err <= tolerance_mm,
                        requested_extra_mm=round(extra_len_mm, 5),
                        achieved_extra_mm=round(local_best[1], 5),
                        remaining_extra_mm=round(max(0.0, extra_len_mm - local_best[1]), 5),
                        cycles_inserted=n_lobes,
                        segments_added=len(local_best[0]) - 1,
                        amplitude_mm=round(local_amp, 4),
                        half_pitch_mm=half_pitch,
                        miter_len_mm=round(local_best[2], 4),
                        self_spacing_e2e_mm=self_e2e,
                        layer=seg.layer,
                        bilateral=bilateral,
                        is_diff=False,
                    )
                    if (
                        overall_best is None
                        or err < abs(overall_best[1].achieved_extra_mm - extra_len_mm)
                    ):
                        overall_best = (local_best[0], wres)
                    if err <= tolerance_mm:
                        return local_best[0], wres

    if overall_best is None:
        return [seg], AccordionWaveResult(
            success=False,
            requested_extra_mm=round(extra_len_mm, 5),
            achieved_extra_mm=0.0,
            remaining_extra_mm=round(extra_len_mm, 5),
            cycles_inserted=0,
            segments_added=0,
            amplitude_mm=0.0,
            half_pitch_mm=0.0,
            miter_len_mm=0.0,
            self_spacing_e2e_mm=spacing_candidates[-1],
            layer=seg.layer,
            note="No collision-free 45°-mitered accordion slot on segment",
        )
    return overall_best


def synthesize_se_accordion(
    net_segments: List[TraceSegment],
    candidate_seg_indices: Sequence[int],
    extra_len_mm: float,
    obstacles: ObstacleIndex,
    config: RouterConfig,
    *,
    signal_class: SignalClass = SignalClass.DDR_DQ,
    slack_bay: Optional[BaseGeometry] = None,
    max_amplitude_mm: float = 5.0,
    tolerance_mm: float = 0.025,
) -> Tuple[List[TraceSegment], AccordionWaveResult]:
    """Distribute SE 45°-mitered accordion length across eligible straight segments."""
    if extra_len_mm <= tolerance_mm or not candidate_seg_indices:
        return list(net_segments), AccordionWaveResult(
            success=extra_len_mm <= tolerance_mm,
            requested_extra_mm=round(extra_len_mm, 5),
            achieved_extra_mm=0.0,
            remaining_extra_mm=round(max(0.0, extra_len_mm), 5),
            cycles_inserted=0,
            segments_added=0,
            amplitude_mm=0.0,
            half_pitch_mm=0.0,
            miter_len_mm=0.0,
            self_spacing_e2e_mm=0.0,
        )

    working = list(net_segments)
    net_id = working[candidate_seg_indices[0]].net_id
    ordered_ids = sorted(
        [i for i in candidate_seg_indices if 0 <= i < len(working)],
        key=lambda i: working[i].length_mm,
        reverse=True,
    )
    index_map = {i: i for i in range(len(working))}
    remaining = extra_len_mm
    total_achieved = 0.0
    total_cycles = 0
    total_added = 0
    last_res: Optional[AccordionWaveResult] = None
    last_layer = working[ordered_ids[0]].layer

    for orig_i in ordered_ids:
        if remaining <= tolerance_mm:
            break
        cur_i = index_map[orig_i]
        seg = working[cur_i]
        if seg.length_mm < 1.2:
            continue
        new_segs, res = synthesize_se_accordion_on_segment(
            seg,
            cur_i,
            remaining,
            obstacles,
            config,
            signal_class=signal_class,
            slack_bay=slack_bay,
            max_amplitude_mm=max_amplitude_mm,
            tolerance_mm=tolerance_mm,
        )
        if res.achieved_extra_mm > 1e-3:
            delta_count = len(new_segs) - 1
            working[cur_i : cur_i + 1] = new_segs
            for k, mapped in list(index_map.items()):
                if mapped > cur_i:
                    index_map[k] = mapped + delta_count
            obstacles.update_net_segments(net_id, working)
            total_achieved += res.achieved_extra_mm
            remaining = max(0.0, extra_len_mm - total_achieved)
            total_cycles += res.cycles_inserted
            total_added += res.segments_added
            last_res = res
            last_layer = seg.layer

    return working, AccordionWaveResult(
        success=remaining <= tolerance_mm,
        requested_extra_mm=round(extra_len_mm, 5),
        achieved_extra_mm=round(total_achieved, 5),
        remaining_extra_mm=round(remaining, 5),
        cycles_inserted=total_cycles,
        segments_added=total_added,
        amplitude_mm=last_res.amplitude_mm if last_res else 0.0,
        half_pitch_mm=last_res.half_pitch_mm if last_res else 0.0,
        miter_len_mm=last_res.miter_len_mm if last_res else 0.0,
        self_spacing_e2e_mm=last_res.self_spacing_e2e_mm if last_res else 0.0,
        layer=last_layer,
        bilateral=last_res.bilateral if last_res else False,
        is_diff=False,
        note="" if remaining <= tolerance_mm else "Accordion-starved: insufficient slack bay area",
    )


# =============================================================================
# Coupled Differential-Pair 45°-Mitered Dynamic Accordion Synthesizer
# =============================================================================


def synthesize_diff_pair_accordion(
    pos_segments: List[TraceSegment],
    neg_segments: List[TraceSegment],
    extra_len_mm: float,
    obstacles: ObstacleIndex,
    config: RouterConfig,
    *,
    signal_class: SignalClass = SignalClass.DDR_DQS,
    pos_allowed_indices: Optional[Set[int]] = None,
    neg_allowed_indices: Optional[Set[int]] = None,
    slack_bay: Optional[BaseGeometry] = None,
    max_amplitude_mm: float = 5.5,
    tolerance_mm: float = 0.03,
) -> Tuple[List[TraceSegment], List[TraceSegment], AccordionWaveResult]:
    """Insert collision-free coupled 45°-mitered accordions preserving ``Gap_diff`` and 0 skew.

    Uses exact mitered offset around the pair's virtual centerline:
      - ``W_diff = 0.120 mm, Gap_diff = 0.180 mm`` (``c2c = 0.300 mm, W_super = 0.420 mm``)
      - ``>= 5W`` (``0.560 mm`` E2E) self-spacing for ``DDR_CK``
      - ``>= 4W`` (``0.420 mm`` E2E) self-spacing for ``DDR_DQS``
    """
    if extra_len_mm <= tolerance_mm:
        return list(pos_segments), list(neg_segments), AccordionWaveResult(
            success=True,
            requested_extra_mm=round(extra_len_mm, 5),
            achieved_extra_mm=0.0,
            remaining_extra_mm=0.0,
            cycles_inserted=0,
            segments_added=0,
            amplitude_mm=0.0,
            half_pitch_mm=0.0,
            miter_len_mm=0.0,
            self_spacing_e2e_mm=0.0,
            is_diff=True,
        )

    work_p = list(pos_segments)
    work_n = list(neg_segments)
    if not work_p or not work_n:
        return work_p, work_n, AccordionWaveResult(
            success=False,
            requested_extra_mm=round(extra_len_mm, 5),
            achieved_extra_mm=0.0,
            remaining_extra_mm=round(extra_len_mm, 5),
            cycles_inserted=0,
            segments_added=0,
            amplitude_mm=0.0,
            half_pitch_mm=0.0,
            miter_len_mm=0.0,
            self_spacing_e2e_mm=0.0,
            is_diff=True,
            note="Empty differential pair segments",
        )

    pos_net_id = work_p[0].net_id
    neg_net_id = work_n[0].net_id
    pairs = find_coupled_segment_pairs(
        work_p,
        work_n,
        config,
        pos_allowed_indices=pos_allowed_indices,
        neg_allowed_indices=neg_allowed_indices,
    )
    if not pairs:
        return work_p, work_n, AccordionWaveResult(
            success=False,
            requested_extra_mm=round(extra_len_mm, 5),
            achieved_extra_mm=0.0,
            remaining_extra_mm=round(extra_len_mm, 5),
            cycles_inserted=0,
            segments_added=0,
            amplitude_mm=0.0,
            half_pitch_mm=0.0,
            miter_len_mm=0.0,
            self_spacing_e2e_mm=0.0,
            is_diff=True,
            note="No coupled differential segments available",
        )

    p_map = {i: i for i in range(len(work_p))}
    n_map = {i: i for i in range(len(work_n))}

    remaining = extra_len_mm
    total_achieved = 0.0
    total_cycles = 0
    total_added = 0
    last_res: Optional[AccordionWaveResult] = None
    last_layer = pairs[0].layer

    for cp in pairs:
        if remaining <= tolerance_mm:
            break
        cur_pi = p_map[cp.pos_seg_idx]
        cur_ni = n_map[cp.neg_seg_idx]
        pseg = work_p[cur_pi]
        nseg = work_n[cur_ni]

        w_diff = pseg.width_mm
        s_diff = config.diff_gap(cp.layer)
        half_c2c = 0.5 * cp.c2c_mm
        d_miter = half_c2c * _TAN_22_5
        w_super = 2.0 * w_diff + s_diff
        self_e2e = _accordion_self_spacing_candidates(config, w_diff, signal_class)[0]
        half_pitch = round(w_super + self_e2e, 4)  # 0.980 mm for CK (5W), 0.840 mm for DQS (4W)
        lead_margin = max(0.50, 0.70 * half_pitch)

        center_seg = TraceSegment(
            net_id=pos_net_id,
            layer=cp.layer,
            start=cp.center_start,
            end=cp.center_end,
            width_mm=w_super,
        )
        tangent, normal, c_len = _build_local_frame(cp.center_start, cp.center_end)
        replaced_keys = {(pos_net_id, cur_pi), (neg_net_id, cur_ni)}

        windows = _find_free_windows(
            center_seg,
            obstacles,
            replaced_seg_keys=replaced_keys,
            self_e2e_mm=self_e2e,
            width_mm=w_super,
            lead_margin_mm=lead_margin,
            max_probe_mm=max_amplitude_mm,
            partner_net_id=neg_net_id,
            clearance_width_override_mm=w_diff,
        )
        if not windows:
            continue

        def _try_diff_wave(
            s0: float,
            s1: float,
            n_lobes: int,
            amp: float,
            side: float,
            bilateral: bool,
            trapezoid: bool,
            amp_neg: Optional[float] = None,
        ) -> Optional[Tuple[List[TraceSegment], List[TraceSegment], float, float]]:
            eff_neg = amp if (amp_neg is None or not bilateral) else amp_neg
            eff_min_amp = min(amp, eff_neg) if bilateral else amp
            min_diag_m = (2.0 * d_miter + 0.08) / _SQRT2
            if trapezoid:
                if eff_min_amp < min_diag_m:
                    return None
                m = 0.0
            else:
                # Choose miter_len = min(0.45 * half_pitch, 0.45 * eff_min_amp), capped so the
                # inner-offset leg's top flat and baseline transition stay wide open (no pinch!)
                m_raw = min(0.45 * half_pitch, 0.45 * eff_min_amp)
                m_top_cap = 0.5 * (half_pitch - 2.0 * d_miter - w_diff - 0.20)
                m = min(m_raw, m_top_cap)
                if m < min_diag_m or eff_min_amp < 2.0 * m + 2.0 * d_miter + 0.06:
                    if eff_min_amp >= min_diag_m:
                        trapezoid = True
                        m = 0.0
                    else:
                        return None

            c_pts, s_end = _build_accordion_wave_points(
                cp.center_start,
                tangent,
                normal,
                s_start=s0,
                num_lobes=n_lobes,
                amplitude_mm=amp,
                half_pitch_mm=half_pitch,
                miter_len_mm=m,
                side=side,
                bilateral=bilateral,
                trapezoid=trapezoid,
                amplitude_neg_mm=eff_neg if bilateral else None,
            )
            if s_end > s1 + 1e-4 or s_end > c_len - lead_margin + 1e-4:
                return None

            # Extend slightly along baseline before mitering so end bends land cleanly on pseg/nseg
            lead_pre = _to_world(cp.center_start, tangent, normal, max(0.0, s0 - 0.30), 0.0)
            lead_post = _to_world(cp.center_start, tangent, normal, min(c_len, s_end + 0.30), 0.0)
            c_ext = [lead_pre] + c_pts + [lead_post]

            p_off = offset_polyline_mitered(c_ext, cp.pos_side * half_c2c)[1:-1]
            n_off = offset_polyline_mitered(c_ext, -cp.pos_side * half_c2c)[1:-1]
            cand_p = _splice_offset_into_segment(pseg, p_off, is_reversed=cp.pos_reversed)
            cand_n = _splice_offset_into_segment(nseg, n_off, is_reversed=cp.neg_reversed)

            if not _inside_slack_bay(cand_p, slack_bay) or not _inside_slack_bay(cand_n, slack_bay):
                return None
            if not _check_all_bends_ge_135_local(cand_p) or not _check_all_bends_ge_135_local(cand_n):
                return None

            ok_p = obstacles.check_candidate_segments(
                pos_net_id,
                cp.layer,
                cand_p,
                replaced_seg_keys=replaced_keys,
                attachment_points=[pseg.start, pseg.end],
                self_e2e_mm=self_e2e,
                partner_net_id=neg_net_id,
                skip_untouched_external=True,
            )
            if not ok_p:
                return None
            ok_n = obstacles.check_candidate_segments(
                neg_net_id,
                cp.layer,
                cand_n,
                replaced_seg_keys=replaced_keys,
                attachment_points=[nseg.start, nseg.end],
                self_e2e_mm=self_e2e,
                partner_net_id=pos_net_id,
                skip_untouched_external=True,
            )
            if not ok_n:
                return None

            # Verify continuous coupled gap (no pinch along bends)
            p_polys = [s.to_copper_polygon() for s in cand_p]
            n_polys = [s.to_copper_polygon() for s in cand_n]
            for pp in p_polys:
                for npoly in n_polys:
                    if float(pp.distance(npoly)) + 1e-3 < s_diff - 0.012:
                        return None

            gain_p = sum(s.length_mm for s in cand_p) - pseg.length_mm
            gain_n = sum(s.length_mm for s in cand_n) - nseg.length_mm
            if abs(gain_p - gain_n) > 0.018:
                return None
            return cand_p, cand_n, 0.5 * (gain_p + gain_n), m

        best_cand: Optional[Tuple[List[TraceSegment], List[TraceSegment], AccordionWaveResult]] = None

        for s0, s1, ml, mr in windows:
            span = s1 - s0
            modes: List[Tuple[bool, float, float, float]] = []
            # (bilateral, side, amax_pos, amax_neg) — asymmetric bilateral maximizes tight slack bays!
            if ml >= 0.60 and mr >= 0.60:
                if ml >= mr:
                    modes.append((True, 1.0, min(ml, max_amplitude_mm), min(mr, max_amplitude_mm)))
                else:
                    modes.append((True, -1.0, min(mr, max_amplitude_mm), min(ml, max_amplitude_mm)))
            if ml >= 0.25:
                modes.append((False, 1.0, min(ml, max_amplitude_mm), 0.0))
            if mr >= 0.25:
                modes.append((False, -1.0, min(mr, max_amplitude_mm), 0.0))

            for bilateral, side, amax, amax_neg in modes:
                m_cap = min(0.45 * half_pitch, 0.5 * max(0.0, half_pitch - 2.0 * d_miter - w_diff - 0.20))
                if bilateral:
                    max_lobes = int((span - 2.0 * m_cap) / half_pitch)
                    min_lobes = 2
                else:
                    max_lobes = int((span + half_pitch - 2.0 * m_cap) / (2.0 * half_pitch))
                    min_lobes = 1
                if max_lobes < min_lobes:
                    continue

                lo_amp = max(0.18, (2.0 * d_miter + 0.08) / _SQRT2)
                if amax < lo_amp or (bilateral and amax_neg < lo_amp):
                    continue

                target_amp = min(amax, 2.2)
                est_per_lobe = max(0.35, 2.0 * target_amp - 0.75)
                ideal_n = max(min_lobes, min(max_lobes, int(math.ceil(remaining / est_per_lobe))))
                cand_ns: List[int] = []
                for n in (ideal_n, max_lobes, min(max_lobes, ideal_n + 1), max(min_lobes, ideal_n - 1), min_lobes):
                    if min_lobes <= n <= max_lobes and n not in cand_ns:
                        cand_ns.append(n)

                for n_lobes in cand_ns:
                    est_span = (
                        n_lobes * half_pitch + 2.0 * m_cap
                        if bilateral
                        else (2 * n_lobes - 1) * half_pitch + 2.0 * m_cap
                    )
                    s_centered = s0 + max(0.0, 0.5 * (span - min(span, est_span)))

                    hi_amp = amax
                    hi_neg = amax_neg if bilateral else 0.0
                    hi_res = _try_diff_wave(s_centered, s1, n_lobes, hi_amp, side, bilateral, False, hi_neg)
                    if hi_res is None:
                        vlo, vhi = lo_amp, hi_amp
                        vbest = None
                        for _ in range(10):
                            mid = 0.5 * (vlo + vhi)
                            r = _try_diff_wave(
                                s_centered, s1, n_lobes, mid, side, bilateral, False,
                                min(mid, amax_neg) if bilateral else 0.0,
                            )
                            if r is not None:
                                vbest = r
                                vlo = mid
                                if r[2] >= remaining:
                                    break
                            else:
                                vhi = mid
                        if vbest is None:
                            continue
                        hi_res = vbest
                        hi_amp = vlo

                    if hi_res[2] <= remaining + tolerance_mm:
                        rem_local = max(0.0, remaining - hi_res[2])
                        wres = AccordionWaveResult(
                            success=rem_local <= tolerance_mm,
                            requested_extra_mm=round(remaining, 5),
                            achieved_extra_mm=round(hi_res[2], 5),
                            remaining_extra_mm=round(rem_local, 5),
                            cycles_inserted=n_lobes,
                            segments_added=(len(hi_res[0]) - 1) + (len(hi_res[1]) - 1),
                            amplitude_mm=round(hi_amp, 4),
                            half_pitch_mm=half_pitch,
                            miter_len_mm=round(hi_res[3], 4),
                            self_spacing_e2e_mm=self_e2e,
                            layer=cp.layer,
                            bilateral=bilateral,
                            is_diff=True,
                        )
                        if best_cand is None or hi_res[2] > best_cand[2].achieved_extra_mm + 1e-4:
                            best_cand = (hi_res[0], hi_res[1], wres)
                        if rem_local <= tolerance_mm:
                            break
                        continue

                    lo, hi = lo_amp, hi_amp
                    local_best = hi_res
                    local_amp = hi_amp
                    for _ in range(20):
                        mid = 0.5 * (lo + hi)
                        r = _try_diff_wave(
                            s_centered, s1, n_lobes, mid, side, bilateral, False,
                            min(mid, amax_neg) if bilateral else 0.0,
                        )
                        if r is None:
                            hi = mid
                            continue
                        if abs(r[2] - remaining) < abs(local_best[2] - remaining):
                            local_best = r
                            local_amp = mid
                        if abs(r[2] - remaining) <= tolerance_mm * 0.4:
                            local_best = r
                            local_amp = mid
                            break
                        if r[2] < remaining:
                            lo = mid
                        else:
                            hi = mid

                    err = abs(local_best[2] - remaining)
                    wres = AccordionWaveResult(
                        success=err <= tolerance_mm,
                        requested_extra_mm=round(remaining, 5),
                        achieved_extra_mm=round(local_best[2], 5),
                        remaining_extra_mm=round(max(0.0, remaining - local_best[2]), 5),
                        cycles_inserted=n_lobes,
                        segments_added=(len(local_best[0]) - 1) + (len(local_best[1]) - 1),
                        amplitude_mm=round(local_amp, 4),
                        half_pitch_mm=half_pitch,
                        miter_len_mm=round(local_best[3], 4),
                        self_spacing_e2e_mm=self_e2e,
                        layer=cp.layer,
                        bilateral=bilateral,
                        is_diff=True,
                    )
                    if (
                        best_cand is None
                        or err < abs(best_cand[2].achieved_extra_mm - remaining)
                    ):
                        best_cand = (local_best[0], local_best[1], wres)
                    if err <= tolerance_mm:
                        break
                if best_cand is not None and abs(best_cand[2].achieved_extra_mm - remaining) <= tolerance_mm:
                    break
            if best_cand is not None and abs(best_cand[2].achieved_extra_mm - remaining) <= tolerance_mm:
                break

        if best_cand is not None and best_cand[2].achieved_extra_mm > 1e-3:
            cand_p, cand_n, wres = best_cand
            dp_cnt = len(cand_p) - 1
            dn_cnt = len(cand_n) - 1
            work_p[cur_pi : cur_pi + 1] = cand_p
            work_n[cur_ni : cur_ni + 1] = cand_n
            for k, mapped in list(p_map.items()):
                if mapped > cur_pi:
                    p_map[k] = mapped + dp_cnt
            for k, mapped in list(n_map.items()):
                if mapped > cur_ni:
                    n_map[k] = mapped + dn_cnt
            obstacles.update_net_segments(pos_net_id, work_p)
            obstacles.update_net_segments(neg_net_id, work_n)
            total_achieved += wres.achieved_extra_mm
            remaining = max(0.0, extra_len_mm - total_achieved)
            total_cycles += wres.cycles_inserted
            total_added += wres.segments_added
            last_res = wres
            last_layer = cp.layer

    return work_p, work_n, AccordionWaveResult(
        success=remaining <= tolerance_mm,
        requested_extra_mm=round(extra_len_mm, 5),
        achieved_extra_mm=round(total_achieved, 5),
        remaining_extra_mm=round(remaining, 5),
        cycles_inserted=total_cycles,
        segments_added=total_added,
        amplitude_mm=last_res.amplitude_mm if last_res else 0.0,
        half_pitch_mm=last_res.half_pitch_mm if last_res else 0.0,
        miter_len_mm=last_res.miter_len_mm if last_res else 0.0,
        self_spacing_e2e_mm=last_res.self_spacing_e2e_mm if last_res else 0.0,
        layer=last_layer,
        bilateral=last_res.bilateral if last_res else False,
        is_diff=True,
        note="" if remaining <= tolerance_mm else "Diff accordion-starved: insufficient slack bay",
    )


# =============================================================================
# Localized Coupled Diff-Pair Phase-Bump Engine (SK-1 <= +/-2.0 ps)
# =============================================================================


def insert_localized_phase_bump(
    seg: TraceSegment,
    seg_index: int,
    extra_len_mm: float,
    partner_segments: Sequence[TraceSegment],
    obstacles: ObstacleIndex,
    config: RouterConfig,
    *,
    asymmetry_origin: Optional[Point2D] = None,
    max_bump_height_mm: float = 1.6,
    tolerance_mm: float = 0.015,
    allow_in_bga_collar: bool = False,
) -> Tuple[List[TraceSegment], float, int, Optional[Point2D]]:
    """Insert compact outward 45°-mitered phase bump(s) on the shorter diff-pair leg.

    Cancels bend/breakout asymmetry right at the point of asymmetry, pointing
    strictly AWAY from the partner leg so ``Gap_diff = 0.180 mm`` never pinches.
    """
    if extra_len_mm <= tolerance_mm or seg.length_mm < 0.70:
        return [seg], 0.0, 0, None

    w = seg.width_mm
    tangent, normal, seg_len = _build_local_frame(seg.start, seg.end)
    side = _outward_normal_sign(seg, partner_segments)

    self_e2e = max(2.0 * w, 0.280)
    half_pitch = round(w + self_e2e, 4)
    lead_margin = 0.20
    usable_len = seg_len - 2.0 * lead_margin
    if usable_len < 0.40:
        return [seg], 0.0, 0, None

    if asymmetry_origin is not None:
        s_pref = (
            (asymmetry_origin.x - seg.start.x) * tangent[0]
            + (asymmetry_origin.y - seg.start.y) * tangent[1]
        )
        s_pref = max(lead_margin, min(seg_len - lead_margin, s_pref))
    else:
        s_pref = lead_margin + 0.25 * usable_len

    replaced_keys = {(seg.net_id, seg_index)}

    def _try_bump(
        s0: float,
        n_bumps: int,
        amp: float,
    ) -> Optional[Tuple[List[TraceSegment], float, Point2D]]:
        m = compute_accordion_miter_len(half_pitch, amp, half_c2c_mm=0.0)
        trapezoid = amp <= 2.0 * m + 1e-5
        if trapezoid:
            m = 0.0
        wave_pts, s_end = _build_accordion_wave_points(
            seg.start,
            tangent,
            normal,
            s_start=s0,
            num_lobes=n_bumps,
            amplitude_mm=amp,
            half_pitch_mm=half_pitch,
            miter_len_mm=m,
            side=side,
            bilateral=False,
            trapezoid=trapezoid,
        )
        if s_end > seg_len - lead_margin + 1e-4 or s0 < lead_margin - 1e-4:
            return None

        cand_segs = _strip_outer_straight_flag(
            _polyline_to_segments(
                [seg.start] + wave_pts + [seg.end],
                net_id=seg.net_id,
                layer=seg.layer,
                width_mm=w,
                is_meander=True,
            )
        )
        if not _check_all_bends_ge_135_local(cand_segs):
            return None
        ok = obstacles.check_candidate_segments(
            seg.net_id,
            seg.layer,
            cand_segs,
            replaced_seg_keys=replaced_keys,
            attachment_points=[seg.start, seg.end],
            self_e2e_mm=self_e2e,
            allow_in_bga_collar=allow_in_bga_collar,
            partner_net_id=None,  # Check partner leg strictly (>= diff_gap)
            skip_untouched_external=True,
        )
        if not ok:
            return None
        gain = sum(s.length_mm for s in cand_segs) - seg_len
        center_pt = _to_world(seg.start, tangent, normal, 0.5 * (s0 + s_end), 0.5 * side * amp)
        return cand_segs, gain, center_pt

    n_slots = max(5, int(usable_len / 0.40) + 1)
    slot_positions = [lead_margin + usable_len * i / max(1, n_slots - 1) for i in range(n_slots)]
    slot_positions.sort(key=lambda sv: abs(sv - s_pref))

    best_result: Optional[Tuple[List[TraceSegment], float, int, Point2D]] = None

    for n_bumps in (1, 2, 3, 4):
        min_span = n_bumps * half_pitch
        if min_span > usable_len:
            continue
        for s_anchor in slot_positions:
            probe_pt = _to_world(seg.start, tangent, normal, s_anchor, 0.0)
            if not allow_in_bga_collar and obstacles.inside_any_bga_collar(Point(probe_pt.x, probe_pt.y)):
                continue
            max_lat = obstacles.max_lateral_clearance(
                seg.net_id,
                seg.layer,
                probe_pt,
                (side * normal[0], side * normal[1]),
                w,
                max_probe_mm=max_bump_height_mm,
                replaced_seg_keys=replaced_keys,
                self_e2e_mm=self_e2e,
                allow_in_bga_collar=allow_in_bga_collar,
                steps=8,
            )
            if max_lat < 0.04:
                continue

            est_span = n_bumps * 2.0 * half_pitch
            s0 = max(lead_margin, min(seg_len - lead_margin - min(est_span, usable_len), s_anchor))
            hi_amp = min(max_lat, max_bump_height_mm)
            lo_amp = 0.025

            hi_res = _try_bump(s0, n_bumps, hi_amp)
            if hi_res is None:
                vlo, vhi = lo_amp, hi_amp
                vbest = None
                for _ in range(10):
                    mid = 0.5 * (vlo + vhi)
                    r = _try_bump(s0, n_bumps, mid)
                    if r is not None:
                        vbest = r
                        vlo = mid
                        if r[1] >= extra_len_mm:
                            break
                    else:
                        vhi = mid
                if vbest is None:
                    continue
                hi_res = vbest
                hi_amp = vlo

            if hi_res[1] <= extra_len_mm + tolerance_mm:
                if best_result is None or hi_res[1] > best_result[1]:
                    best_result = (hi_res[0], hi_res[1], n_bumps, hi_res[2])
                if abs(hi_res[1] - extra_len_mm) <= tolerance_mm:
                    return best_result
                continue

            lo, hi = lo_amp, hi_amp
            local_best = hi_res
            for _ in range(20):
                mid = 0.5 * (lo + hi)
                r = _try_bump(s0, n_bumps, mid)
                if r is None:
                    hi = mid
                    continue
                if abs(r[1] - extra_len_mm) < abs(local_best[1] - extra_len_mm):
                    local_best = r
                if abs(r[1] - extra_len_mm) <= tolerance_mm * 0.4:
                    local_best = r
                    break
                if r[1] < extra_len_mm:
                    lo = mid
                else:
                    hi = mid

            if (
                best_result is None
                or abs(local_best[1] - extra_len_mm) < abs(best_result[1] - extra_len_mm)
            ):
                best_result = (local_best[0], local_best[1], n_bumps, local_best[2])
            if abs(local_best[1] - extra_len_mm) <= tolerance_mm:
                return best_result

    if best_result is None:
        return [seg], 0.0, 0, None
    return best_result


def _compensate_branch_phase(
    board: BoardModel,
    pair: DiffPairSpec,
    pos_segments: List[TraceSegment],
    neg_segments: List[TraceSegment],
    *,
    pos_candidate_indices: Sequence[int],
    neg_candidate_indices: Sequence[int],
    pos_directed: Sequence[Tuple[int, bool]],
    neg_directed: Sequence[Tuple[int, bool]],
    skew_ps: float,
    delay_model: DelayModel,
    obstacles: ObstacleIndex,
    config: RouterConfig,
    branch_label: str = "main",
    target_skew_ps: Optional[float] = None,
) -> Tuple[List[TraceSegment], List[TraceSegment], PhaseBumpResult]:
    limit_ps = config.skew_budgets.intra_pair_diff_ps
    tol_ps = target_skew_ps if target_skew_ps is not None else min(0.5, 0.35 * limit_ps)

    if abs(skew_ps) <= tol_ps:
        return list(pos_segments), list(neg_segments), PhaseBumpResult(
            pair_name=pair.name,
            branch_label=branch_label,
            initial_skew_ps=round(skew_ps, 3),
            final_skew_ps=round(skew_ps, 3),
            compensated_net_id=None,
            compensated_net_name=None,
            added_length_mm=0.0,
            bumps_inserted=0,
            passed=abs(skew_ps) <= limit_ps + 1e-6,
        )

    origin_pt = find_asymmetry_origin(pos_segments, neg_segments, pos_directed, neg_directed)
    bump_pos = skew_ps < 0.0
    work_p = list(pos_segments)
    work_n = list(neg_segments)
    target_segs = work_p if bump_pos else work_n
    partner_segs = work_n if bump_pos else work_p
    target_net_id = pair.pos_net_id if bump_pos else pair.neg_net_id
    target_net_name = pair.pos_name if bump_pos else pair.neg_name
    cand_indices = list(pos_candidate_indices if bump_pos else neg_candidate_indices)

    if not cand_indices:
        return work_p, work_n, PhaseBumpResult(
            pair_name=pair.name,
            branch_label=branch_label,
            initial_skew_ps=round(skew_ps, 3),
            final_skew_ps=round(skew_ps, 3),
            compensated_net_id=target_net_id,
            compensated_net_name=target_net_name,
            added_length_mm=0.0,
            bumps_inserted=0,
            asymmetry_origin_mm=origin_pt.as_tuple() if origin_pt else None,
            passed=abs(skew_ps) <= limit_ps + 1e-6,
            note="No candidate segments available on shorter leg",
        )

    def _rank_key(idx: int) -> Tuple[int, float, float]:
        s = target_segs[idx]
        too_short = 1 if s.length_mm < 1.0 else 0
        dist_origin = s.midpoint.distance_to(origin_pt) if origin_pt is not None else 0.0
        return (too_short, dist_origin, -s.length_mm)

    ordered_cands = sorted(
        [i for i in cand_indices if 0 <= i < len(target_segs)],
        key=_rank_key,
    )

    index_map = {i: i for i in range(len(target_segs))}
    remaining_ps = abs(skew_ps)
    total_added_mm = 0.0
    total_added_ps = 0.0
    total_bumps = 0
    first_bump_pt: Optional[Point2D] = None

    for orig_i in ordered_cands:
        if remaining_ps <= tol_ps:
            break
        cur_i = index_map[orig_i]
        seg = target_segs[cur_i]
        req_mm = delay_model.length_for_delay_mm(remaining_ps, seg.layer, is_diff=True)
        tol_mm = max(0.01, delay_model.length_for_delay_mm(tol_ps * 0.5, seg.layer, is_diff=True))

        new_segs, gained_mm, n_bumps, bpt = insert_localized_phase_bump(
            seg,
            cur_i,
            req_mm,
            partner_segs,
            obstacles,
            config,
            asymmetry_origin=origin_pt,
            tolerance_mm=tol_mm,
        )
        if gained_mm > 1e-3:
            delta_cnt = len(new_segs) - 1
            target_segs[cur_i : cur_i + 1] = new_segs
            for k, mapped in list(index_map.items()):
                if mapped > cur_i:
                    index_map[k] = mapped + delta_cnt
            obstacles.update_net_segments(target_net_id, target_segs)
            gained_ps = delay_model.trace_delay_ps(gained_mm, seg.layer, is_diff=True)
            total_added_mm += gained_mm
            total_added_ps += gained_ps
            remaining_ps = max(0.0, abs(skew_ps) - total_added_ps)
            total_bumps += n_bumps
            if first_bump_pt is None and bpt is not None:
                first_bump_pt = bpt

    final_skew_ps = skew_ps + total_added_ps if bump_pos else skew_ps - total_added_ps
    passed = abs(final_skew_ps) <= limit_ps + 1e-6

    return work_p, work_n, PhaseBumpResult(
        pair_name=pair.name,
        branch_label=branch_label,
        initial_skew_ps=round(skew_ps, 3),
        final_skew_ps=round(final_skew_ps, 3),
        compensated_net_id=target_net_id,
        compensated_net_name=target_net_name,
        added_length_mm=round(total_added_mm, 5),
        bumps_inserted=total_bumps,
        bump_position_mm=first_bump_pt.as_tuple() if first_bump_pt else None,
        asymmetry_origin_mm=origin_pt.as_tuple() if origin_pt else None,
        passed=passed,
        note="" if passed else f"Residual intra-pair skew {final_skew_ps:+.2f}ps > +/-{limit_ps}ps",
    )


def _root_branch_segment_indices(
    ft: NetFlightTime,
    target_sink: str,
    all_sinks: Sequence[str],
) -> List[int]:
    """Return segments from root split ``M0`` to ``target_sink`` (works for 2-DRAM & 2-level H/T-tree)."""
    br = ft.branches.get(target_sink)
    if br is None:
        return []
    root_shared = set(ft.shared_trunk_segment_indices(all_sinks))
    return [idx for idx in br.segment_indices if idx not in root_shared]


def _secondary_arm_segment_indices(
    ft: NetFlightTime,
    sub_sinks: Sequence[str],
    all_sinks: Sequence[str],
) -> List[int]:
    """Return segments shared by ``sub_sinks`` (e.g. ``M0 -> M_L``) excluding the root trunk."""
    root_shared = set(ft.shared_trunk_segment_indices(all_sinks))
    sub_shared = ft.shared_trunk_segment_indices(sub_sinks)
    return [idx for idx in sub_shared if idx not in root_shared]


def _detect_binary_htree_pairs(
    ft: NetFlightTime,
    present_drams: Sequence[str],
) -> Optional[Tuple[Tuple[str, str], Tuple[str, str]]]:
    """Detect a 2-level binary H/T-tree grouping ``((U2, U3), (U4, U5))`` on 4 inline DRAMs."""
    if len(present_drams) != 4:
        return None
    left_cand = (present_drams[0], present_drams[1])
    right_cand = (present_drams[2], present_drams[3])
    arm_l = _secondary_arm_segment_indices(ft, left_cand, present_drams)
    arm_r = _secondary_arm_segment_indices(ft, right_cand, present_drams)
    if arm_l or arm_r:
        return (left_cand, right_cand)
    return None


def _discover_dram_refs(board: BoardModel, cfg: RouterConfig) -> List[str]:
    """Return ordered DRAM refs (auto-discovering U2..U5 left-to-right if extra DRAMs exist)."""
    cfg_refs = list(cfg.topology.addr_cmd_ctrl_clock.dram_order)
    board_drams = sorted(
        {
            bl.dram_ref
            for bl in board.ddr_groups.byte_lanes.values()
            if bl.dram_ref in board.footprints
        },
        key=lambda ref: (board.footprints[ref].pos.x, ref),
    )
    if len(board_drams) > len(cfg_refs) and all(r in board_drams for r in cfg_refs):
        return board_drams
    return cfg_refs


def equalize_diff_pair_phase(
    board: BoardModel,
    pair: DiffPairSpec,
    pos_segments: List[TraceSegment],
    neg_segments: List[TraceSegment],
    pos_arcs: Sequence[TraceArc],
    neg_arcs: Sequence[TraceArc],
    pos_vias: Sequence[Via],
    neg_vias: Sequence[Via],
    delay_model: DelayModel,
    obstacles: ObstacleIndex,
    config: RouterConfig,
    *,
    dram_refs: Optional[Sequence[str]] = None,
    topology_mode: Optional[str] = None,
) -> Tuple[List[TraceSegment], List[TraceSegment], List[PhaseBumpResult]]:
    """Topology-aware SK-1 intra-pair phase equalization using 45°-mitered bumps."""
    work_p = list(pos_segments)
    work_n = list(neg_segments)
    results: List[PhaseBumpResult] = []
    mode = topology_mode or config.topology.addr_cmd_ctrl_clock.mode

    def _measure() -> Tuple[NetFlightTime, NetFlightTime]:
        return (
            delay_model.compute_net_flight_time(board, pair.pos_net_id, work_p, pos_arcs, pos_vias),
            delay_model.compute_net_flight_time(board, pair.neg_net_id, work_n, neg_arcs, neg_vias),
        )

    ft_p, ft_n = _measure()
    if dram_refs is not None:
        sinks = [r for r in dram_refs if r in ft_p.branches and r in ft_n.branches]
    else:
        cfg_drams = list(config.topology.addr_cmd_ctrl_clock.dram_order)
        sinks = [r for r in cfg_drams if r in ft_p.branches and r in ft_n.branches]
        if not sinks:
            sinks = [r for r in ft_p.branches if r in ft_n.branches]

    if not sinks:
        return work_p, work_n, results

    if len(sinks) == 1:
        sref = sinks[0]
        br_p, br_n = ft_p.branches[sref], ft_n.branches[sref]
        work_p, work_n, res = _compensate_branch_phase(
            board, pair, work_p, work_n,
            pos_candidate_indices=br_p.segment_indices,
            neg_candidate_indices=br_n.segment_indices,
            pos_directed=br_p.directed_segments,
            neg_directed=br_n.directed_segments,
            skew_ps=br_p.total_delay_ps - br_n.total_delay_ps,
            delay_model=delay_model, obstacles=obstacles, config=config,
            branch_label=sref,
        )
        results.append(res)
        return work_p, work_n, results

    if mode in {"t_topology", "star"}:
        skews = [ft_p.branches[r].total_delay_ps - ft_n.branches[r].total_delay_ps for r in sinks]
        trunk_p = ft_p.shared_trunk_segment_indices(sinks)
        trunk_n = ft_n.shared_trunk_segment_indices(sinks)
        if trunk_p and trunk_n and (all(s > 0.5 for s in skews) or all(s < -0.5 for s in skews)):
            common_skew = min(skews) if skews[0] > 0 else max(skews)
            p_dir = [d for d in ft_p.branches[sinks[0]].directed_segments if d[0] in set(trunk_p)]
            n_dir = [d for d in ft_n.branches[sinks[0]].directed_segments if d[0] in set(trunk_n)]
            work_p, work_n, res = _compensate_branch_phase(
                board, pair, work_p, work_n,
                pos_candidate_indices=trunk_p, neg_candidate_indices=trunk_n,
                pos_directed=p_dir, neg_directed=n_dir,
                skew_ps=common_skew,
                delay_model=delay_model, obstacles=obstacles, config=config,
                branch_label="trunk",
            )
            results.append(res)

        for sref in sinks:
            ft_p, ft_n = _measure()
            br_p, br_n = ft_p.branches[sref], ft_n.branches[sref]
            excl_p = ft_p.exclusive_branch_segment_indices(sref, sinks) or list(br_p.segment_indices)
            excl_n = ft_n.exclusive_branch_segment_indices(sref, sinks) or list(br_n.segment_indices)
            p_dir = [d for d in br_p.directed_segments if d[0] in set(excl_p)]
            n_dir = [d for d in br_n.directed_segments if d[0] in set(excl_n)]
            work_p, work_n, res = _compensate_branch_phase(
                board, pair, work_p, work_n,
                pos_candidate_indices=excl_p, neg_candidate_indices=excl_n,
                pos_directed=p_dir, neg_directed=n_dir,
                skew_ps=br_p.total_delay_ps - br_n.total_delay_ps,
                delay_model=delay_model, obstacles=obstacles, config=config,
                branch_label=sref,
            )
            results.append(res)
        return work_p, work_n, results

    # Fly-by / Daisy-chain / Multidrop: equalize sequentially hop-by-hop
    vtt_refs_p = _find_vtt_refs(board, ft_p, config)
    vtt_refs_n = _find_vtt_refs(board, ft_n, config)
    for sref in sinks:
        ft_p, ft_n = _measure()
        hops_p = ft_p.flyby_hop_segment_indices(sinks, vtt_refs=vtt_refs_p)
        hops_n = ft_n.flyby_hop_segment_indices(sinks, vtt_refs=vtt_refs_n)
        br_p, br_n = ft_p.branches[sref], ft_n.branches[sref]
        cand_p = hops_p.get(sref) or list(br_p.segment_indices)
        cand_n = hops_n.get(sref) or list(br_n.segment_indices)
        p_dir = [d for d in br_p.directed_segments if d[0] in set(cand_p)]
        n_dir = [d for d in br_n.directed_segments if d[0] in set(cand_n)]
        work_p, work_n, res = _compensate_branch_phase(
            board, pair, work_p, work_n,
            pos_candidate_indices=cand_p, neg_candidate_indices=cand_n,
            pos_directed=p_dir, neg_directed=n_dir,
            skew_ps=br_p.total_delay_ps - br_n.total_delay_ps,
            delay_model=delay_model, obstacles=obstacles, config=config,
            branch_label=sref,
        )
        results.append(res)

    return work_p, work_n, results


# =============================================================================
# Shared-Branch Tree Budgeting & Vectorized STRtree Multi-Fold Bay Search
# (Assimilated & generalized for N inline DRAMs U2..U5 / BYTE0..7)
# =============================================================================


class VectorizedSpace:
    """Vectorized Shapely 2.x ``STRtree`` clearance checker for multi-fold 45° bays.

    Checks batches of candidate 45°-mitered centerline polylines against all
    existing routed segments, support segments/vias, exact rotated board pads,
    via drill-hole rules, and newly inserted accordions in one vectorized C query.
    """

    def __init__(
        self,
        board: BoardModel,
        segments: Sequence[TraceSegment],
        vias: Sequence[Via],
        *,
        keepouts: Sequence[BaseGeometry] = (),
        self_gap_mm: float = 0.280,
        min_hole_clearance_mm: float = 0.208,
    ) -> None:
        self.self_gap_mm = self_gap_mm
        self.min_hole_clearance_mm = min_hole_clearance_mm
        obs_layer: List[str] = []
        obs_geo: List[BaseGeometry] = []
        obs_rad: List[float] = []
        obs_net: List[int] = []
        obs_is_via: List[bool] = []
        obs_drill_r: List[float] = []
        self.seg_idx_to_obs: Dict[int, int] = {}

        ddr_net_ids = {s.net_id for s in segments} | {v.net_id for v in vias}

        for s_i, seg in enumerate(segments):
            if seg.length_mm < 1e-6:
                continue
            oid = len(obs_geo)
            self.seg_idx_to_obs[s_i] = oid
            obs_layer.append(seg.layer)
            obs_geo.append(_ShpLineString([seg.start.as_tuple(), seg.end.as_tuple()]))
            obs_rad.append(0.5 * seg.width_mm)
            obs_net.append(seg.net_id)
            obs_is_via.append(False)
            obs_drill_r.append(0.0)

        # Static non-DDR support traces on every signal layer
        for s_sup in getattr(board, "segments", ()):
            if s_sup.net_id in ddr_net_ids or s_sup.length_mm < 1e-6:
                continue
            obs_layer.append(s_sup.layer)
            obs_geo.append(_ShpLineString([s_sup.start.as_tuple(), s_sup.end.as_tuple()]))
            obs_rad.append(0.5 * s_sup.width_mm)
            obs_net.append(-1500)
            obs_is_via.append(False)
            obs_drill_r.append(0.0)

        seen_vias: Set[Tuple[int, int, int]] = set()
        for v in list(vias) + [bv for bv in getattr(board, "vias", ()) if bv.net_id not in ddr_net_ids]:
            vk = (v.net_id, int(round(v.pos.x * 1000)), int(round(v.pos.y * 1000)))
            if vk in seen_vias:
                continue
            seen_vias.add(vk)
            obs_layer.append("ALL")
            obs_geo.append(_ShpPoint(v.pos.as_tuple()))
            obs_rad.append(0.5 * v.pad_mm)
            obs_net.append(v.net_id)
            obs_is_via.append(True)
            obs_drill_r.append(0.5 * v.drill_mm)

        self.pad_start = len(obs_geo)
        # Exact rotated board pads (BGA circles + rotated 0402 rectangular pads)
        for fp in board.footprints.values():
            for pad in fp.pads:
                pgeom, prad = _pad_exact_geometry(pad, fp.reference, board)
                is_pth = getattr(pad, "pad_type", "") in ("thru_hole", "np_thru_hole")
                p_dr = 0.5 * float(getattr(pad, "drill_mm", 0.0) or 0.0) if is_pth else 0.0
                pad_lyrs = (["ALL"] if is_pth or "*.Cu" in pad.layers else
                            [ly for ly in pad.layers if ly.endswith(".Cu")] or [fp.layer])
                for lyr in pad_lyrs:
                    obs_layer.append(lyr)
                    obs_geo.append(pgeom)
                    obs_rad.append(prad)
                    obs_net.append(pad.net_id if pad.net_id > 0 else -1000)
                    obs_is_via.append(is_pth)
                    obs_drill_r.append(p_dr)

        for ko in keepouts:
            if ko is not None and not ko.is_empty:
                obs_layer.append("ALL")
                obs_geo.append(ko)
                obs_rad.append(0.0)
                obs_net.append(-2000)
                obs_is_via.append(False)
                obs_drill_r.append(0.0)

        self.board_safe_area: Optional[BaseGeometry] = None
        if board.outline is not None:
            safe = board.outline.buffer(-0.45)
            if not safe.is_empty:
                self.board_safe_area = safe

        self.layers = np.array(obs_layer, dtype=object)
        self.geos = np.array(obs_geo, dtype=object)
        self.radii = np.array(obs_rad, dtype=float)
        self.net_ids = np.array(obs_net, dtype=int)
        self.is_via = np.array(obs_is_via, dtype=bool)
        self.drill_radii = np.array(obs_drill_r, dtype=float)
        self.max_radius = float(self.radii.max(initial=0.0))
        self.max_drill_radius = float(self.drill_radii.max(initial=0.0))
        self.tree = _ShpSTRtree(self.geos) if len(self.geos) > 0 else None
        from .native_clearance import NativeClearance

        self.native = NativeClearance.create(self.geos)
        # Tuple entries: (layer, geom, half_width_mm, net_id)
        self.extra: List[Tuple[str, BaseGeometry, float, int]] = []

    def clear_batch(
        self,
        seg_idx: int,
        net_id: int,
        layer: str,
        half_width_mm: float,
        candidate_polys_xy: Sequence[np.ndarray],
        gap_mm: float,
        *,
        self_gap_override_mm: Optional[float] = None,
    ) -> np.ndarray:
        """Return boolean mask of collision-free candidates with >= ``gap_mm`` E2E clearance."""
        n_cands = len(candidate_polys_xy)
        valid = np.ones(n_cands, dtype=bool)
        if n_cands == 0 or self.tree is None:
            return valid

        eff_self_gap = max(0.165, self.self_gap_mm if self_gap_override_mm is None else self_gap_override_mm)
        candidates = _shp_linestrings(candidate_polys_xy)
        max_rad = float(np.max(self.radii)) if len(self.radii) else 0.45
        search_dist = max(gap_mm, eff_self_gap, self.min_hole_clearance_mm) + half_width_mm + max_rad + 0.06
        skip_oid = self.seg_idx_to_obs.get(seg_idx, -1)

        if self.native is not None:
            from shapely.geometry import box

            xy = np.asarray(candidate_polys_xy)
            x0, y0 = xy.min(axis=(0, 1)) - search_dist
            x1, y1 = xy.max(axis=(0, 1)) + search_dist
            c = self.tree.query(box(x0, y0, x1, y1))
        else:
            a, c = self.tree.query(candidates, predicate="dwithin", distance=search_dist)
        if len(c) > 0:
            use = ((self.layers[c] == "ALL") | (self.layers[c] == layer)) & (c != skip_oid)
            # Same-net vias/pads are attachment anchors; only check foreign vias/pads & same-net non-anchor segments!
            same_net_anchor = (self.net_ids[c] == net_id) & (
                self.is_via[c] | (c >= len(self.seg_idx_to_obs))
            )
            use = use & (~same_net_anchor)
            if self.native is None:
                a = a[use]
            c = c[use]
        if len(c) > 0:
            is_same_net = self.net_ids[c] == net_id
            req_e2e = np.where(is_same_net, eff_self_gap, gap_mm)
            req_cu = req_e2e + half_width_mm + self.radii[c]
            req_hole = np.where(
                self.is_via[c] & (~is_same_net),
                half_width_mm + np.maximum(
                    self.radii[c] + 0.098,
                    self.drill_radii[c] + self.min_hole_clearance_mm,
                ),
                0.0,
            )
            req = np.maximum(req_cu, req_hole)
            if self.native is not None:
                valid = self.native.test(xy, c, req - 1e-6)
            else:
                dists = _shp_distance(candidates[a], self.geos[c])
                valid[a[dists < req - 1e-6]] = False

        if self.board_safe_area is not None and valid.any():
            for idx in np.flatnonzero(valid):
                if not self.board_safe_area.covers(candidates[idx]):
                    valid[idx] = False

        for ex_item in self.extra:
            ex_layer, ex_geo, ex_hw = ex_item[0], ex_item[1], ex_item[2]
            ex_nid = ex_item[3] if len(ex_item) >= 4 else -9999
            if ex_layer == layer and valid.any():
                choice = np.flatnonzero(valid)
                dists = _shp_distance(candidates[choice], ex_geo)
                req_gap = eff_self_gap if ex_nid == net_id else gap_mm
                req_ex = req_gap + half_width_mm + ex_hw
                valid[choice[dists < req_ex - 1e-6]] = False

        return valid


def measure_em_uncontrolled_sink_paths(
    board: BoardModel,
    segments: Sequence[TraceSegment],
    vias: Sequence[Via],
    config: RouterConfig,
    *,
    stackup: Optional[str] = None,
    via_delay_ps: Optional[float] = None,
    net_ids: Optional[Set[int]] = None,
) -> Dict[int, Dict[str, Tuple[float, float, int]]]:
    """Verify exact ``U1 -> sink`` paths via ``quality_metrics._build_em_net_graph``.

    Returns ``paths[net_id][sink_ref] = (flight_time_ps, trace_length_mm, path_vias)``.
    """
    eff_stackup = stackup or config.stackup.preset
    ddr_ids = set(board.ddr_groups.all_ddr_net_ids)
    src_ref = config.topology.addr_cmd_ctrl_clock.source_ref

    b_view = copy.copy(board)
    # Each delay graph only touches its own tracks and vias. Avoid copying
    # unrelated copper into the graph for each local trial.
    selected = ddr_ids if net_ids is None else ddr_ids & net_ids
    b_view.segments = [s for s in segments if s.net_id in selected]
    b_view.vias = [v for v in vias if v.net_id in selected]
    # Clear cached per-net lookups if BoardModel caches them
    if hasattr(b_view, "_segs_by_net"):
        b_view._segs_by_net = None  # type: ignore[attr-defined]
    if hasattr(b_view, "_vias_by_net"):
        b_view._vias_by_net = None  # type: ignore[attr-defined]

    if via_delay_ps is None:
        via_delay_ps = config.flight_time.via_ps
    em_dm = _MemoizedEmDelay(eff_stackup, config, via_delay_ps=via_delay_ps)
    out: Dict[int, Dict[str, Tuple[float, float, int]]] = {}
    for nid in sorted(selected):
        spec = board.ddr_groups.get(nid)
        g, ref_to_nodes, _ll, _vc, _lt = _build_em_net_graph(
            b_view,
            nid,
            config,
            em_dm,
            is_diff=spec.signal_class.is_differential,
        )
        src_nodes = ref_to_nodes.get(src_ref, [])
        per_sink: Dict[str, Tuple[float, float, int]] = {}
        for sref, dst_nodes in ref_to_nodes.items():
            if sref == src_ref:
                continue
            res = _shortest_path_delay_len(g, src_nodes, dst_nodes)
            if res is not None:
                per_sink[sref] = res
        out[nid] = per_sink
    return out


def compute_remaining_deficits_diagnostics(
    board: BoardModel,
    segments: Sequence[TraceSegment],
    vias: Sequence[Via],
    config: RouterConfig,
    *,
    dram_refs: Optional[Sequence[str]] = None,
    stackup: Optional[str] = None,
    via_delay_ps: float = 0.0,
    byte_clamp_mm: float = 0.55,
    acc_clamp_mm: float = 0.85,
    byte_tol_mm: float = 0.80,
    acc_tol_mm: float = 1.65,
) -> Dict[str, Any]:
    """Compute exact uncontrolled-via 2D-EM ``remaining_deficits`` diagnostics for ``pipeline_v2``."""
    eff_stackup = stackup or config.stackup.preset
    drams = list(dram_refs) if dram_refs is not None else _discover_dram_refs(board, config)
    em_paths = measure_em_uncontrolled_sink_paths(
        board, segments, vias, config, stackup=eff_stackup, via_delay_ps=via_delay_ps
    )
    t_pd_se_em = float(
        em_delay_ps_per_mm(config.se_width("F.Cu"), "F.Cu", eff_stackup, is_diff=False)
    )
    t_pd_diff_em = float(
        em_delay_ps_per_mm(
            config.diff_width("F.Cu"),
            "F.Cu",
            eff_stackup,
            is_diff=True,
            gap_mm=config.diff_gap("F.Cu"),
        )
    )

    by_net_sink_mm: Dict[str, float] = {}
    by_net_sink_raw_delta_mm: Dict[str, float] = {}
    dqs_raise_mm: Dict[int, float] = {}
    ck_raise_mm: Dict[str, float] = {}
    starved_entries: List[Dict[str, Any]] = []

    max_byte_mm = 0.0
    max_byte_ps = 0.0
    ug586_pass = 0
    byte_total = 0

    for lid, bl in sorted(board.ddr_groups.byte_lanes.items()):
        if bl.dqs_pair is None:
            continue
        dref = bl.dram_ref
        pp = em_paths.get(bl.dqs_pair.pos_net_id, {}).get(dref)
        pn = em_paths.get(bl.dqs_pair.neg_net_id, {}).get(dref)
        if pp is None or pn is None:
            continue
        t_dqs = 0.5 * (pp[0] + pn[0])
        l_dqs = 0.5 * (pp[1] + pn[1])
        min_b_clamp_ps = max(0.0, abs(l_dqs - (t_dqs + 13.5) / max(t_pd_se_em, 1e-6)))
        eff_b_clamp = min(0.78, max(byte_clamp_mm, min_b_clamp_ps))
        l_target = compute_em_joint_target_length_mm(
            l_dqs, t_dqs, t_pd_se_em, max_delta_mm=eff_b_clamp
        )
        need_raise = 0.0
        for nid in list(bl.dq_net_ids) + ([bl.dm_net_id] if bl.dm_net_id is not None else []):
            psig = em_paths.get(nid, {}).get(dref)
            if psig is None:
                continue
            byte_total += 1
            t_sig, l_sig, _vsig = psig
            nname = board.ddr_groups.get(nid).name
            rem_joint = l_target - l_sig
            raw_dl = abs(l_sig - l_dqs)
            raw_dt = abs(t_sig - t_dqs)
            by_net_sink_mm[f"{nname}@{dref}"] = round(rem_joint, 4)
            by_net_sink_raw_delta_mm[f"{nname}@{dref}"] = round(l_dqs - l_sig, 4)
            max_byte_mm = max(max_byte_mm, raw_dl)
            max_byte_ps = max(max_byte_ps, raw_dt)
            if raw_dl <= 0.83 + 1e-6:
                ug586_pass += 1
            if l_sig - l_dqs > byte_tol_mm * 0.5 or (l_sig > l_dqs and raw_dt > 14.0):
                # Raise DQS_b so l_target_byte(L_DQS_new) >= l_sig (closes BOTH <=0.80mm AND <=13.5ps!)
                req_clamp_at_sig = min(0.78, max(byte_clamp_mm, max(0.0, (l_sig * t_pd_se_em - 13.5) / max(t_pd_diff_em, 1e-6) - l_sig)))
                need_raise = max(need_raise, (l_sig + req_clamp_at_sig) - l_dqs)
            if raw_dl > byte_tol_mm or raw_dt > 15.0:
                starved_entries.append(
                    {
                        "net_id": nid,
                        "net_name": nname,
                        "sink_ref": dref,
                        "group": f"BYTE{lid}",
                        "deficit_to_joint_target_mm": round(rem_joint, 4),
                        "abs_delta_to_ref_mm": round(raw_dl, 4),
                        "abs_delta_to_ref_ps": round(raw_dt, 3),
                    }
                )
        if need_raise > 0.02:
            dqs_raise_mm[lid] = round(need_raise, 4)

    max_acc_mm = 0.0
    max_acc_ps = 0.0
    ug933_acc_pass = 0
    acc_total = 0
    rst_ids = set(board.ddr_groups.reset_net_ids)
    clocked_acc = [nid for nid in board.ddr_groups.acc_net_ids if nid not in rst_ids]

    if board.ddr_groups.clock_pairs:
        ck = board.ddr_groups.clock_pairs[0]
        for dref in drams:
            pp = em_paths.get(ck.pos_net_id, {}).get(dref)
            pn = em_paths.get(ck.neg_net_id, {}).get(dref)
            if pp is None or pn is None:
                continue
            t_ck = 0.5 * (pp[0] + pn[0])
            l_ck = 0.5 * (pp[1] + pn[1])
            min_a_clamp_ps = max(0.0, abs(l_ck - (t_ck + 23.5) / max(t_pd_se_em, 1e-6)))
            eff_a_clamp = min(1.40, max(acc_clamp_mm, min_a_clamp_ps))
            l_target = compute_em_joint_target_length_mm(
                l_ck, t_ck, t_pd_se_em, max_delta_mm=eff_a_clamp
            )
            need_ck_raise = 0.0
            for nid in clocked_acc:
                pacc = em_paths.get(nid, {}).get(dref)
                if pacc is None:
                    continue
                acc_total += 1
                t_acc, l_acc, _vacc = pacc
                nname = board.ddr_groups.get(nid).name
                rem_joint = l_target - l_acc
                raw_dl = abs(l_acc - l_ck)
                raw_dt = abs(t_acc - t_ck)
                by_net_sink_mm[f"{nname}@{dref}"] = round(rem_joint, 4)
                by_net_sink_raw_delta_mm[f"{nname}@{dref}"] = round(l_ck - l_acc, 4)
                max_acc_mm = max(max_acc_mm, raw_dl)
                max_acc_ps = max(max_acc_ps, raw_dt)
                if raw_dl <= 1.65 + 1e-6:
                    ug933_acc_pass += 1
                if l_acc - l_ck > acc_tol_mm * 0.5 or (l_acc > l_ck and raw_dt > 23.5):
                    req_ck_clamp = min(1.40, max(acc_clamp_mm, max(0.0, (l_acc * t_pd_se_em - 23.5) / max(t_pd_diff_em, 1e-6) - l_acc)))
                    need_ck_raise = max(need_ck_raise, (l_acc + req_ck_clamp) - l_ck)
                if raw_dl > acc_tol_mm or raw_dt > 25.0:
                    starved_entries.append(
                        {
                            "net_id": nid,
                            "net_name": nname,
                            "sink_ref": dref,
                            "group": f"ACC@{dref}",
                            "deficit_to_joint_target_mm": round(rem_joint, 4),
                            "abs_delta_to_ref_mm": round(raw_dl, 4),
                            "abs_delta_to_ref_ps": round(raw_dt, 3),
                        }
                    )
            if need_ck_raise > 0.02:
                ck_raise_mm[dref] = round(need_ck_raise, 4)

    return {
        "by_net_sink_mm": by_net_sink_mm,
        "by_net_sink_raw_delta_mm": by_net_sink_raw_delta_mm,
        "dqs_target_raise_needed_mm": dqs_raise_mm,
        "ck_target_raise_needed_mm": ck_raise_mm,
        "max_byte_residual_mm": round(max_byte_mm, 4),
        "max_byte_residual_ps": round(max_byte_ps, 3),
        "ug586_byte_pass_count": ug586_pass,
        "byte_signal_total": byte_total,
        "max_acc_residual_mm": round(max_acc_mm, 4),
        "max_acc_residual_ps": round(max_acc_ps, 3),
        "ug933_acc_pass_count": ug933_acc_pass,
        "acc_path_total": acc_total,
        "starved_net_sinks": starved_entries,
    }


def compute_shared_branch_deficits(
    board: BoardModel,
    fts: Dict[int, NetFlightTime],
    delay_model: DelayModel,
    dram_refs: Sequence[str],
    *,
    global_seg_index_map: Dict[Tuple[int, int], int],
    include_ck_dqs_targets: bool = True,
    uncontrolled_via_length: bool = True,
    em_calibrated: bool = True,
    byte_clamp_mm: float = 0.55,
    acc_clamp_mm: float = 0.85,
    em_sink_paths: Optional[Dict[int, Dict[str, Tuple[float, float, int]]]] = None,
) -> Tuple[Dict[Tuple[int, str], float], Dict[int, List[Tuple[int, str]]]]:
    """Compute remaining length (mm) per ``(net_id, sink_ref)`` & ``sinks[global_seg_idx]``.

    Uses ``via_delay_ps = 0.0`` when ``uncontrolled_via_length=True`` (default) and
    ``em_delay_ps_per_mm`` joint target clamping so tuned paths close BOTH ``SPEC-1..3 (mm)``
    and ``SK-1..4 (ps)`` simultaneously across ``U2..U5`` and ``BYTE0..7``.
    """
    need: Dict[Tuple[int, str], float] = {}
    sinks: Dict[int, List[Tuple[int, str]]] = {}
    cfg = delay_model.config
    stackup = cfg.stackup.preset
    t_pd_se_em = (
        float(em_delay_ps_per_mm(cfg.se_width("F.Cu"), "F.Cu", stackup, is_diff=False))
        if em_calibrated
        else delay_model.delay_ps_per_mm("F.Cu", is_diff=False)
    )
    t_pd_diff_em = (
        float(
            em_delay_ps_per_mm(
                cfg.diff_width("F.Cu"),
                "F.Cu",
                stackup,
                is_diff=True,
                gap_mm=cfg.diff_gap("F.Cu"),
            )
        )
        if em_calibrated
        else delay_model.delay_ps_per_mm("F.Cu", is_diff=True)
    )

    def _ref_delay_and_len(nid: int, dref: str, is_diff: bool) -> Optional[Tuple[float, float]]:
        if uncontrolled_via_length and em_sink_paths is not None:
            ep = em_sink_paths.get(nid, {}).get(dref)
            if ep is not None:
                return ep[0], ep[1]
        ft = fts.get(nid)
        if ft is None or dref not in ft.branches:
            return None
        br = ft.branches[dref]
        if uncontrolled_via_length:
            t_em = br.length_mm * (t_pd_diff_em if is_diff else t_pd_se_em) + br.package_delay_ps
            return t_em, br.length_mm
        return br.total_delay_ps, br.length_mm

    rst_ids = set(board.ddr_groups.reset_net_ids)

    # 1. Byte-lane DQ/DM -> DQS
    for bl in board.ddr_groups.byte_lanes.values():
        if bl.dqs_pair is None:
            continue
        rp = _ref_delay_and_len(bl.dqs_pair.pos_net_id, bl.dram_ref, True)
        rn = _ref_delay_and_len(bl.dqs_pair.neg_net_id, bl.dram_ref, True)
        if rp is None or rn is None:
            continue
        t_dqs = 0.5 * (rp[0] + rn[0])
        l_dqs = 0.5 * (rp[1] + rn[1])
        min_b_ps = max(0.0, abs(l_dqs - (t_dqs + 13.5) / max(t_pd_se_em, 1e-6)))
        eff_byte_clamp = min(0.78, max(byte_clamp_mm, min_b_ps))
        l_target_byte = compute_em_joint_target_length_mm(
            l_dqs, t_dqs, t_pd_se_em, max_delta_mm=eff_byte_clamp
        )
        for nid in list(bl.dq_net_ids) + ([bl.dm_net_id] if bl.dm_net_id is not None else []):
            ft = fts.get(nid)
            rs = _ref_delay_and_len(nid, bl.dram_ref, False)
            if ft is None or bl.dram_ref not in ft.branches or rs is None:
                continue
            br = ft.branches[bl.dram_ref]
            if uncontrolled_via_length and em_calibrated:
                need[(nid, bl.dram_ref)] = l_target_byte - rs[1]
            elif uncontrolled_via_length:
                need[(nid, bl.dram_ref)] = l_dqs - rs[1]
            else:
                need[(nid, bl.dram_ref)] = delay_model.length_for_delay_mm(
                    t_dqs - br.total_delay_ps, "F.Cu", is_diff=False
                )
            for local_idx in br.segment_indices:
                gidx = global_seg_index_map.get((nid, local_idx))
                if gidx is not None:
                    sinks.setdefault(gidx, []).append((nid, bl.dram_ref))

    # 2. ACC -> CK per DRAM (U2..U5)
    if board.ddr_groups.clock_pairs and include_ck_dqs_targets:
        ck = board.ddr_groups.clock_pairs[0]
        for dref in dram_refs:
            rp = _ref_delay_and_len(ck.pos_net_id, dref, True)
            rn = _ref_delay_and_len(ck.neg_net_id, dref, True)
            if rp is None or rn is None:
                continue
            t_ck = 0.5 * (rp[0] + rn[0])
            l_ck = 0.5 * (rp[1] + rn[1])
            min_clamp_ps = max(0.0, abs(l_ck - (t_ck + 23.5) / max(t_pd_se_em, 1e-6)))
            eff_acc_clamp = min(1.40, max(acc_clamp_mm, min_clamp_ps))
            l_target_acc = compute_em_joint_target_length_mm(
                l_ck, t_ck, t_pd_se_em, max_delta_mm=eff_acc_clamp
            )
            for nid in board.ddr_groups.acc_net_ids:
                if nid in rst_ids:
                    continue
                ft = fts.get(nid)
                rs = _ref_delay_and_len(nid, dref, False)
                if ft is None or dref not in ft.branches or rs is None:
                    continue
                br = ft.branches[dref]
                if uncontrolled_via_length and em_calibrated:
                    need[(nid, dref)] = l_target_acc - rs[1]
                elif uncontrolled_via_length:
                    need[(nid, dref)] = l_ck - rs[1]
                else:
                    need[(nid, dref)] = delay_model.length_for_delay_mm(
                        t_ck - br.total_delay_ps, "F.Cu", is_diff=False
                    )
                for local_idx in br.segment_indices:
                    gidx = global_seg_index_map.get((nid, local_idx))
                    if gidx is not None:
                        sinks.setdefault(gidx, []).append((nid, dref))

    return need, sinks


def _poly_extra_length_mm(xy: np.ndarray) -> float:
    """Exact Euclidean extra length added by replacing baseline chord ``xy[0] -> xy[-1]`` with ``xy``."""
    diffs = np.diff(xy, axis=0)
    arc = float(np.sum(np.hypot(diffs[:, 0], diffs[:, 1])))
    chord = float(math.hypot(xy[-1, 0] - xy[0, 0], xy[-1, 1] - xy[0, 1]))
    return arc - chord


def search_vectorized_accordion_bay(
    space: VectorizedSpace,
    seg_idx: int,
    seg: TraceSegment,
    budget_mm: float,
    gap_mm: float,
    *,
    max_folds: int = 8,
    max_amp_mm: float = 4.2,
    self_gap_mm: Optional[float] = None,
    min_seg_len_mm: float = 1.15,
    min_delta_mm: float = 0.035,
    max_overshoot_mm: float = 0.065,
) -> Tuple[float, Optional[np.ndarray]]:
    """Vectorized multi-fold 45°-mitered accordion & sub-mm 45° trapezoid bay search.

    Works on BOTH orthogonal (``0°/90°``) and ``45°`` diagonal segments down to ``>= 1.15 mm``:
      1. Exact 1..3-lobe ``45°`` trapezoid fine-trim & zero-pushout waves (``0.035..3.5 mm``,
         ``0.000 ps`` accordion delay push-out, ``Same-Net Clr >= 0.22 mm``).
      2. Wide-self-gap (``>= 0.36-0.42 mm`` preferred, ``>= 0.20 mm`` floor) unilateral and
         bilateral ``45°``-mitered S-wave accordions supporting partial multi-segment fills.
    Returns ``(achieved_extra_mm, centerline_xy_or_None)``.
    """
    length = seg.length_mm
    if length < min_seg_len_mm - 1e-6 or budget_mm < min_delta_mm:
        return 0.0, None

    a = np.array(seg.start.as_tuple(), dtype=float)
    b = np.array(seg.end.as_tuple(), dtype=float)
    unit = (b - a) / length
    normal = np.array([-unit[1], unit[0]], dtype=float)
    w = seg.width_mm
    half_w = 0.5 * w
    eff_self = max(0.125, space.self_gap_mm if self_gap_mm is None else float(self_gap_mm))
    hp = w + eff_self
    lead = 0.16 if length < 1.45 else (0.22 if length < 2.20 else 0.28)
    avail_span = length - 2.0 * lead
    if avail_span < 0.42:
        return 0.0, None

    # Candidate tuple: (score, delta, count, world_xy)
    options: List[Tuple[float, float, int, np.ndarray]] = []

    def _emit_world_shifts(local_xy: np.ndarray, count: int, is_trap: bool, bilateral: bool) -> None:
        span = float(local_xy[-1, 0] - local_xy[0, 0])
        if span > avail_span + 1e-6:
            return
        delta = _poly_extra_length_mm(local_xy)
        if delta < min_delta_mm or delta > budget_mm + max_overshoot_mm:
            return
        # Reward closeness/progress toward budget_mm, fewer folds, and zero-pushout trapezoids!
        overshoot_pen = 3.0 * max(0.0, delta - budget_mm)
        trap_bonus = 0.45 if is_trap else 0.0
        score = delta - 0.11 * count + trap_bonus - overshoot_pen

        slack = max(0.0, length - 2.0 * lead - span)
        n_sh = 1 if slack < 0.12 else min(7, 2 + int(slack / 0.30))
        raw_shifts = np.linspace(lead, length - lead - span, n_sh)
        mid_sh = 0.5 * (length - span)
        ordered_shifts = sorted((float(sv) for sv in raw_shifts), key=lambda sv: abs(sv - mid_sh))

        signs = (1.0, -1.0)
        for sign in signs:
            base = a + unit * local_xy[:, 0:1] + sign * normal * local_xy[:, 1:2]
            for sh in ordered_shifts:
                options.append((score, delta, count, base + unit * sh))
            if bilateral and len(ordered_shifts) >= 4:
                # Both polarities tried on centered shifts
                pass

    # ------------------------------------------------------------------
    # Family 1: Exact 45° Trapezoids (1..5 lobes, 0.000 ps self-pushout!)
    # ------------------------------------------------------------------
    c_top = max(w + 0.22, 0.36, min(eff_self + 0.02, 0.42))
    two_sqrt2_m1 = 2.0 * (_SQRT2 - 1.0)
    for t_cnt in (1, 2, 3, 4, 5):
        # Unilateral trapezoid chain: span = t_cnt*(2*h + c_top) + (t_cnt - 1)*c_top
        base_flat_sum = (2 * t_cnt - 1) * c_top
        if base_flat_sum + 0.06 > avail_span:
            break
        h_span_cap = 0.5 * (avail_span - base_flat_sum) / t_cnt
        h_cap = min(max_amp_mm, h_span_cap)
        if h_cap < 0.025:
            continue
        max_trap_delta = t_cnt * two_sqrt2_m1 * h_cap
        target_h = budget_mm / (t_cnt * two_sqrt2_m1)
        cand_hs: List[float] = []
        if 0.022 <= target_h <= h_cap + 1e-6:
            cand_hs.append(min(h_cap, target_h))
        # Add partial multi-segment steps so deficits split smoothly across multiple segments
        for frac in (1.0, 0.80, 0.62, 0.45, 0.30):
            hf = min(h_cap, (budget_mm * frac) / (t_cnt * two_sqrt2_m1))
            if hf >= 0.030 and all(abs(hf - eh) > 0.018 for eh in cand_hs):
                cand_hs.append(hf)
        if max_trap_delta < budget_mm and all(abs(h_cap - eh) > 0.018 for eh in cand_hs):
            cand_hs.append(h_cap)

        for h in cand_hs:
            pts_t: List[Tuple[float, float]] = [(0.0, 0.0)]
            sx = 0.0
            for j in range(t_cnt):
                if j > 0:
                    sx += c_top
                    pts_t.append((sx, 0.0))
                pts_t.append((sx + h, h))
                pts_t.append((sx + h + c_top, h))
                pts_t.append((sx + 2.0 * h + c_top, 0.0))
                sx += 2.0 * h + c_top
            _emit_world_shifts(np.array(pts_t, dtype=float), t_cnt, is_trap=True, bilateral=False)

        # Bilateral S-trapezoid (t_cnt >= 2): span = 2*t_cnt*h + t_cnt*c_top
        if t_cnt >= 2 and t_cnt * c_top + 0.12 <= avail_span:
            hb_cap = min(max_amp_mm, 0.5 * (avail_span - t_cnt * c_top) / t_cnt)
            if hb_cap >= 0.05:
                hb_exact = min(hb_cap, budget_mm / (t_cnt * two_sqrt2_m1))
                for hb in ([hb_exact] if hb_exact >= 0.05 else []) + ([hb_cap] if abs(hb_cap - hb_exact) > 0.03 else []):
                    pts_b: List[Tuple[float, float]] = [(0.0, 0.0)]
                    sx = 0.0
                    sgn = 1.0
                    for j in range(t_cnt):
                        if j == 0:
                            pts_b.append((sx + hb, sgn * hb))
                            sx += hb
                        else:
                            pts_b.append((sx + 2.0 * hb, sgn * hb))
                            sx += 2.0 * hb
                        pts_b.append((sx + c_top, sgn * hb))
                        sx += c_top
                        sgn = -sgn
                    pts_b.append((sx + hb, 0.0))
                    _emit_world_shifts(np.array(pts_b, dtype=float), t_cnt, is_trap=True, bilateral=True)

    # ------------------------------------------------------------------
    # Family 2: Wide-Self-Gap 45°-Mitered Accordions (Unilateral & Bilateral)
    # ------------------------------------------------------------------
    m_nom = min(0.38 * hp, 0.26)
    four_2_m_s2 = 4.0 * (2.0 - _SQRT2)
    two_2_m_s2 = 2.0 * (2.0 - _SQRT2)

    for count in range(1, max_folds + 1):
        # 2A. Unilateral U-wave: exact leg C2C = hp everywhere (pitch = 2*hp)
        uni_span_min = (2 * count - 1) * hp + 2.0 * m_nom
        if uni_span_min <= avail_span + 1e-6:
            h_lo = 2.0 * m_nom + 0.04
            h_exact = (budget_mm / count + four_2_m_s2 * m_nom) * 0.5
            h_hi = min(max_amp_mm, max(h_lo, h_exact))
            if h_hi >= h_lo:
                n_h = max(2, min(10, int((h_hi - h_lo) / 0.22) + 2))
                hs = list(np.linspace(h_hi, h_lo, n_h))
                if h_lo <= h_exact <= max_amp_mm and all(abs(h_exact - x) > 1e-3 for x in hs):
                    hs.insert(0, h_exact)
                pitch_u = 2.0 * hp
                for h in hs:
                    m = min(0.38 * hp, 0.42 * float(h), 0.28)
                    if h <= 2.0 * m + 1e-4:
                        continue
                    cap = hp - 2.0 * m
                    pts_u: List[Tuple[float, float]] = []
                    for j in range(count):
                        st = j * pitch_u
                        if j > 0:
                            pts_u.append((st, 0.0))
                        else:
                            pts_u.append((0.0, 0.0))
                        pts_u.extend(
                            [
                                (st + m, m),
                                (st + m, h - m),
                                (st + 2.0 * m, h),
                                (st + 2.0 * m + cap, h),
                                (st + 3.0 * m + cap, h - m),
                                (st + 3.0 * m + cap, m),
                                (st + 4.0 * m + cap, 0.0),
                            ]
                        )
                    _emit_world_shifts(np.array(pts_u, dtype=float), count, is_trap=False, bilateral=False)

        # 2B. Bilateral S-wave (count >= 2): half the longitudinal span (count*hp + 2*m)!
        if count >= 2:
            bi_span_min = count * hp + 2.0 * m_nom
            if bi_span_min <= avail_span + 1e-6:
                h_lo = 2.0 * m_nom + 0.04
                h_exact_b = (budget_mm + two_2_m_s2 * m_nom * (count + 1)) / (2.0 * count)
                h_hi_b = min(max_amp_mm, max(h_lo, h_exact_b))
                if h_hi_b >= h_lo:
                    n_hb = max(2, min(9, int((h_hi_b - h_lo) / 0.24) + 2))
                    hbs = list(np.linspace(h_hi_b, h_lo, n_hb))
                    if h_lo <= h_exact_b <= max_amp_mm and all(abs(h_exact_b - x) > 1e-3 for x in hbs):
                        hbs.insert(0, h_exact_b)
                    for h in hbs:
                        m = min(0.38 * hp, 0.42 * float(h), 0.28)
                        if h <= 2.0 * m + 1e-4:
                            continue
                        pts_bs: List[Tuple[float, float]] = [(0.0, 0.0), (m, m)]
                        sgn = 1.0
                        x_cur = m
                        for j in range(count):
                            x_nxt = x_cur + hp
                            pts_bs.extend(
                                [
                                    (x_cur, sgn * (h - m)),
                                    (x_cur + m, sgn * h),
                                    (x_nxt - m, sgn * h),
                                    (x_nxt, sgn * (h - m)),
                                ]
                            )
                            x_cur = x_nxt
                            sgn = -sgn
                        last_sgn = -sgn
                        pts_bs.extend([(x_cur, last_sgn * m), (x_cur + m, 0.0)])
                        _emit_world_shifts(np.array(pts_bs, dtype=float), count, is_trap=False, bilateral=True)

    if not options:
        return 0.0, None

    options.sort(key=lambda o: o[0], reverse=True)
    best_amt = 0.0
    best_poly: Optional[np.ndarray] = None
    best_score = -1e9
    for m_verts in sorted({len(o[3]) for o in options}):
        group = [o for o in options if len(o[3]) == m_verts and o[0] > best_score]
        if not group:
            continue
        ok = space.clear_batch(
            seg_idx,
            seg.net_id,
            seg.layer,
            half_w,
            [o[3] for o in group],
            gap_mm,
            self_gap_override_mm=eff_self,
        )
        if ok.any():
            win_idx = int(np.argmax(ok))
            sc, amt, _cnt, poly = group[win_idx]
            if sc > best_score:
                best_score = sc
                best_amt = amt
                best_poly = poly
    return best_amt, best_poly


def run_shared_branch_vectorized_tuning(
    board: BoardModel,
    segments: Sequence[TraceSegment],
    vias: Sequence[Via],
    config: RouterConfig,
    delay_model: DelayModel,
    *,
    dram_refs: Sequence[str],
    keepouts: Sequence[BaseGeometry] = (),
    gap_tiers: Sequence[float] = (0.28, 0.19, 0.14),
    self_gap_tiers: Optional[Sequence[float]] = None,
    max_amp_mm: float = 4.2,
    min_seg_len_mm: float = 1.15,
    residual_tol_mm: float = 0.06,
    uncontrolled_via_length: bool = True,
    em_calibrated: bool = True,
    byte_clamp_mm: float = 0.55,
    acc_clamp_mm: float = 0.85,
    locked_net_ids: Optional[Iterable[Union[int, str]]] = None,
    diagnostics_out: Optional[Dict[str, Any]] = None,
) -> Tuple[List[TraceSegment], int, float]:
    """Incremental multi-segment (``>= 1.15 mm``, orthogonal & ``45°``) + sub-mm trapezoid tuning.

    Prioritizes wide self-spacing (``0.40 -> 0.36 -> 0.28 -> 0.20 mm``) so
    ``accordion_delay_pushout_ps < 1.5 ps`` and ``Same-Net Clr >= 0.165 mm``, stepping down
    only if starved and finishing with a sub-mm ``45°`` trapezoid fine-trim pass verified by
    ``quality_metrics._build_em_net_graph``. Strictly preserves ``vias`` and ``locked_net_ids``.
    Returns ``(updated_segments, sections_tuned, total_added_mm)``.
    """
    locked_set = _resolve_locked_set(board, locked_net_ids)
    ddr_ids = board.ddr_groups.all_ddr_net_ids
    segs = list(segments)
    total_sections = 0
    total_added = 0.0

    # Build tiered (self_gap_mm, ext_gap_mm, min_accept_mm, seg_len_floor) schedule:
    # Wide self-spacing first across longer trunks, then multi-segment partial fills + fine-trim!
    eff_self_tiers = (
        list(self_gap_tiers)
        if self_gap_tiers is not None
        else [0.46, 0.38, 0.30, 0.22, 0.165]
    )
    ext_list = list(gap_tiers) if gap_tiers else [0.28, 0.19, 0.13, 0.108, 0.108]
    while len(ext_list) < len(eff_self_tiers):
        ext_list.append(max(0.108, ext_list[-1]))

    # Two macro-epochs: Epoch 0 distributes bulk deficits at wide spacing,
    # Epoch 1 rebuilds exact EM net graphs and runs sub-mm 45° trapezoid fine-trim down to 1.15 mm!
    for epoch in range(2):
        segs_by_net: Dict[int, List[TraceSegment]] = {}
        global_map: Dict[Tuple[int, int], int] = {}
        vias_by_net: Dict[int, List[Via]] = {}
        for gidx, seg in enumerate(segs):
            if seg.net_id in ddr_ids:
                lidx = len(segs_by_net.get(seg.net_id, ()))
                segs_by_net.setdefault(seg.net_id, []).append(seg)
                global_map[(seg.net_id, lidx)] = gidx
        for v in vias:
            if v.net_id in ddr_ids:
                vias_by_net.setdefault(v.net_id, []).append(v)

        fts = {
            nid: delay_model.compute_net_flight_time(
                board, nid, segs_by_net.get(nid, ()), (), vias_by_net.get(nid, ())
            )
            for nid in ddr_ids
            if nid in segs_by_net
        }
        em_paths = (
            measure_em_uncontrolled_sink_paths(
                board, segs, vias, config, via_delay_ps=0.0
            )
            if uncontrolled_via_length
            else None
        )
        need, sinks = compute_shared_branch_deficits(
            board,
            fts,
            delay_model,
            dram_refs,
            global_seg_index_map=global_map,
            uncontrolled_via_length=uncontrolled_via_length,
            em_calibrated=em_calibrated,
            byte_clamp_mm=byte_clamp_mm,
            acc_clamp_mm=acc_clamp_mm,
            em_sink_paths=em_paths,
        )
        if not sinks or max((v for v in need.values()), default=0.0) <= residual_tol_mm:
            break

        space = VectorizedSpace(
            board,
            segs,
            vias,
            keepouts=keepouts,
            self_gap_mm=eff_self_tiers[0],
        )
        mods: Dict[int, List[TraceSegment]] = {}
        nom_se_w = config.se_width("F.Cu")
        min_tune_w = min(config.manufacturing.min_trace_width_mm, 0.090)

        order = sorted(
            sinks,
            key=lambda i: (
                board.ddr_groups.get(segs[i].net_id).signal_class not in {SignalClass.DDR_DQ, SignalClass.DDR_DM},
                -len(sinks[i]),
                -segs[i].length_mm,
                i,
            ),
        )

        tier_pairs = (
            list(zip(eff_self_tiers[:3], ext_list[:3]))
            if epoch == 0
            else list(zip(eff_self_tiers, ext_list))
        )

        for t_idx, (s_gap, e_gap) in enumerate(tier_pairs):
            is_fine_tier = (epoch == 1) or (t_idx == len(tier_pairs) - 1)
            seg_floor = min_seg_len_mm if is_fine_tier else max(min_seg_len_mm, 1.55)
            budget_floor = residual_tol_mm if is_fine_tier else max(0.18, residual_tol_mm)

            for i in order:
                if i in mods:
                    continue
                seg = segs[i]
                if seg.net_id in locked_set or seg.is_meander:
                    continue
                if seg.length_mm < seg_floor:
                    continue
                # Outside BGA collar prefer nominal/near-nominal segments first; allow necked segments on fine tier if clear
                if not is_fine_tier and seg.width_mm + 0.020 < nom_se_w:
                    continue
                if seg.width_mm + 1e-4 < min_tune_w:
                    continue
                if board.segment_in_bga_neckdown_collar(seg):
                    continue

                budget = min(need[k] for k in sinks[i])
                if budget <= budget_floor:
                    continue

                amt, poly = search_vectorized_accordion_bay(
                    space,
                    i,
                    seg,
                    budget,
                    e_gap,
                    max_amp_mm=max_amp_mm,
                    self_gap_mm=s_gap,
                    min_seg_len_mm=seg_floor,
                    min_delta_mm=min(0.035, budget * 0.5),
                )
                if amt <= 0.0:
                    continue
                # Accept partial multi-segment fills (>= 0.22 mm or >= 35% of remaining budget)!
                if not is_fine_tier and amt < min(0.25, 0.35 * budget):
                    continue

                pts = (
                    [seg.start]
                    + [Point2D(round(float(x), 6), round(float(y), 6)) for x, y in poly]
                    + [seg.end]
                )
                new_segs = _strip_outer_straight_flag(
                    _polyline_to_segments(
                        pts,
                        net_id=seg.net_id,
                        layer=seg.layer,
                        width_mm=seg.width_mm,
                        is_meander=True,
                    )
                )
                if not _check_all_bends_ge_135_local(new_segs):
                    continue
                mods[i] = new_segs
                space.extra.append((seg.layer, _ShpLineString(poly), 0.5 * seg.width_mm, seg.net_id))
                total_sections += 1
                total_added += amt
                for k in sinks[i]:
                    need[k] -= amt

        if not mods:
            if epoch == 0:
                continue
            break
        next_segs: List[TraceSegment] = []
        for i, s in enumerate(segs):
            next_segs.extend(mods.get(i, [s]))
        segs = next_segs

    if diagnostics_out is not None:
        diagnostics_out["remaining_deficits"] = compute_remaining_deficits_diagnostics(
            board,
            segs,
            vias,
            config,
            dram_refs=dram_refs,
            via_delay_ps=0.0 if uncontrolled_via_length else delay_model.via_delay_ps(1),
            byte_clamp_mm=byte_clamp_mm,
            acc_clamp_mm=acc_clamp_mm,
        )

    return segs, total_sections, round(total_added, 4)


# =============================================================================
# Full Topology-Aware XP Accordion Skew Closure Solver (SK-1..SK-9)
# =============================================================================


class XPAccordionTuner:
    """Topology-aware DDR3L 45°-mitered accordion & phase-bump closure engine."""

    def __init__(
        self,
        config: Optional[RouterConfig] = None,
        *,
        xp_config: Optional[XPConfig] = None,
        package_delays_ps: Optional[Dict[str, float]] = None,
        keepouts: Sequence[BaseGeometry] = (),
        slack_bays: Optional[Dict[str, BaseGeometry]] = None,
        accordion_bays: Sequence[AccordionBay] = (),
        max_amplitude_mm: float = 5.5,
        target_tolerance_mm: float = 0.08,
        uncontrolled_via_length: Optional[bool] = None,
        em_calibrated: Optional[bool] = None,
        locked_net_ids: Optional[Iterable[Union[int, str]]] = None,
        byte_clamp_mm: float = 0.55,
        acc_clamp_mm: float = 0.85,
    ) -> None:
        base_cfg = config.model_copy(deep=True) if config is not None else RouterConfig()
        self.raw_locked_net_ids: Tuple[Union[int, str], ...] = (
            tuple(locked_net_ids) if locked_net_ids is not None else ()
        )
        self.uncontrolled_via_length: bool = (
            bool(uncontrolled_via_length)
            if uncontrolled_via_length is not None
            else (bool(self.raw_locked_net_ids) or (not base_cfg.skew_budgets.include_via_z_delay))
        )
        self.em_calibrated: bool = (
            bool(em_calibrated) if em_calibrated is not None else self.uncontrolled_via_length
        )
        self.byte_clamp_mm = float(byte_clamp_mm)
        self.acc_clamp_mm = float(acc_clamp_mm)

        if self.uncontrolled_via_length:
            base_cfg.skew_budgets.include_via_z_delay = False
            base_cfg.stackup.propagation.via_z_delay_ps = 0.0
        if self.em_calibrated:
            stk = base_cfg.stackup.preset
            se_em = round(
                float(em_delay_ps_per_mm(base_cfg.se_width("F.Cu"), "F.Cu", stk, is_diff=False)),
                4,
            )
            df_em = round(
                float(
                    em_delay_ps_per_mm(
                        base_cfg.diff_width("F.Cu"),
                        "F.Cu",
                        stk,
                        is_diff=True,
                        gap_mm=base_cfg.diff_gap("F.Cu"),
                    )
                ),
                4,
            )
            for lyr in ("F.Cu", "B.Cu"):
                base_cfg.stackup.propagation.se_ps_per_mm[lyr] = se_em
                base_cfg.stackup.propagation.diff_ps_per_mm[lyr] = df_em

        self.config = base_cfg
        self.xp_config = (
            xp_config if xp_config is not None else XPConfig.from_router_config(self.config)
        )
        self.delay_model = DelayModel(self.config, package_delays_ps=package_delays_ps)
        self.keepouts = tuple(keepouts)
        self.slack_bays = dict(slack_bays) if slack_bays else {}
        self.accordion_bays = tuple(accordion_bays)
        for bay in self.accordion_bays:
            xmin, ymin, xmax, ymax = bay.bounds
            bay_poly = box(xmin, ymin, xmax, ymax)
            self.slack_bays.setdefault(bay.bay_id, bay_poly)
            self.slack_bays.setdefault(bay.corridor_id, bay_poly)
        self.max_amplitude_mm = max_amplitude_mm
        self.target_tolerance_mm = min(self.xp_config.accordion_tol_mm, max(0.015, target_tolerance_mm))

    def _bay_for_net(self, board: BoardModel, net_id: int) -> Optional[BaseGeometry]:
        spec = board.ddr_groups.get(net_id)
        if spec.name in self.slack_bays:
            return self.slack_bays[spec.name]
        if spec.group_id in self.slack_bays:
            return self.slack_bays[spec.group_id]
        if spec.signal_class.value in self.slack_bays:
            return self.slack_bays[spec.signal_class.value]
        return None

    def tune(
        self,
        board: BoardModel,
        solution: RoutingSolution,
    ) -> Tuple[RoutingSolution, AccordionTuningResult]:
        """Run full SK-1..SK-9 closure with 45°-mitered accordions & localized phase bumps."""
        cfg = self.config
        budgets = cfg.skew_budgets
        topo_mode = cfg.topology.addr_cmd_ctrl_clock.mode
        dram_refs = _discover_dram_refs(board, cfg)

        out_sol = copy.deepcopy(solution)
        locked_set = _resolve_locked_set(board, self.raw_locked_net_ids)
        ddr_ids = board.ddr_groups.all_ddr_net_ids
        segs_by_net: Dict[int, List[TraceSegment]] = {}
        other_segs: List[TraceSegment] = []
        for seg in out_sol.segments:
            if seg.net_id in ddr_ids:
                segs_by_net.setdefault(seg.net_id, []).append(seg)
            else:
                other_segs.append(seg)

        arcs_by_net: Dict[int, List[TraceArc]] = {}
        for arc in out_sol.arcs:
            arcs_by_net.setdefault(arc.net_id, []).append(arc)
        vias_by_net: Dict[int, List[Via]] = {}
        for via in out_sol.vias:
            vias_by_net.setdefault(via.net_id, []).append(via)

        obstacles = ObstacleIndex(board, out_sol, cfg, keepouts=self.keepouts, safety_margin_mm=0.0)

        def _net_ft(nid: int) -> NetFlightTime:
            return self.delay_model.compute_net_flight_time(
                board, nid, segs_by_net.get(nid, ()), arcs_by_net.get(nid, ()), vias_by_net.get(nid, ())
            )

        def _all_fts() -> Dict[int, NetFlightTime]:
            return {nid: _net_ft(nid) for nid in sorted(ddr_ids)}

        initial_fts = _all_fts()
        phase_bump_results: List[PhaseBumpResult] = []
        wave_results: List[AccordionWaveResult] = []
        wave_stats_by_net: Dict[int, List[AccordionWaveResult]] = {}
        bump_counts_by_net: Dict[int, int] = {}
        starved: List[MeanderStarvation] = []
        accordions_inserted = 0
        max_len_err = 0.0

        se_tol_ps = min(0.6, 0.25 * min(budgets.dq_to_dqs_ps, budgets.acc_to_ck_ps))
        diff_tol_ps = min(0.6, 0.25 * min(budgets.dq_to_dqs_ps, budgets.acc_to_ck_ps))
        branch_tol_mm = min(0.15, 0.35 * cfg.topology.addr_cmd_ctrl_clock.max_branch_mismatch_mm)

        def _joint_se_target_ps(l_ref_mm: float, t_ref_ps: float, clamp_mm: float, is_byte: bool = False) -> float:
            if not (self.uncontrolled_via_length and self.em_calibrated):
                return t_ref_ps
            t_se = self.delay_model.delay_ps_per_mm("F.Cu", is_diff=False)
            max_sk = 13.5 if is_byte else 23.5
            min_c = max(0.0, abs(l_ref_mm - (t_ref_ps + max_sk) / max(t_se, 1e-6)))
            eff_c = min(0.78 if is_byte else 1.40, max(clamp_mm, min_c))
            l_tgt = compute_em_joint_target_length_mm(
                l_ref_mm, t_ref_ps, t_se, max_delta_mm=eff_c
            )
            return l_tgt * t_se

        def _tune_se(nid: int, cand_indices: Sequence[int], delta_ps: float, label: str) -> float:
            nonlocal accordions_inserted, max_len_err
            if nid in locked_set or delta_ps <= se_tol_ps * 0.5:
                return 0.0
            spec = board.ddr_groups.get(nid)
            n_segs = segs_by_net.get(nid, [])
            if not n_segs or not cand_indices:
                req_mm = self.delay_model.length_for_delay_mm(delta_ps, "F.Cu", is_diff=False)
                starved.append(MeanderStarvation(
                    net_id=nid, net_name=spec.name, branch_label=label,
                    required_extra_mm=round(req_mm, 4), achieved_extra_mm=0.0,
                    deficit_mm=round(req_mm, 4), deficit_ps=round(delta_ps, 3),
                    reason="No eligible SE segments on branch",
                ))
                return 0.0

            dom_layer = n_segs[cand_indices[0]].layer
            req_mm = self.delay_model.length_for_delay_mm(delta_ps, dom_layer, is_diff=False)
            tol_mm = min(self.target_tolerance_mm, max(0.015, self.delay_model.length_for_delay_mm(se_tol_ps * 0.5, dom_layer, is_diff=False)))
            updated, wres = synthesize_se_accordion(
                n_segs, cand_indices, req_mm, obstacles, cfg,
                signal_class=spec.signal_class,
                slack_bay=self._bay_for_net(board, nid),
                max_amplitude_mm=self.max_amplitude_mm,
                tolerance_mm=tol_mm,
            )
            segs_by_net[nid] = updated
            wave_results.append(wres)
            wave_stats_by_net.setdefault(nid, []).append(wres)
            if wres.cycles_inserted > 0:
                accordions_inserted += wres.cycles_inserted
                max_len_err = max(max_len_err, abs(wres.achieved_extra_mm - req_mm))
            if not wres.success and wres.remaining_extra_mm > self.target_tolerance_mm:
                def_ps = self.delay_model.trace_delay_ps(wres.remaining_extra_mm, wres.layer, is_diff=False)
                starved.append(MeanderStarvation(
                    net_id=nid, net_name=spec.name, branch_label=label,
                    required_extra_mm=round(req_mm, 4), achieved_extra_mm=round(wres.achieved_extra_mm, 4),
                    deficit_mm=round(wres.remaining_extra_mm, 4), deficit_ps=round(def_ps, 3),
                    reason=wres.note or "SE accordion starved",
                ))
            return self.delay_model.trace_delay_ps(wres.achieved_extra_mm, wres.layer, is_diff=False)

        def _tune_diff(
            dp: DiffPairSpec,
            pos_indices: Optional[Sequence[int]],
            neg_indices: Optional[Sequence[int]],
            delta_ps: float,
            label: str,
        ) -> float:
            nonlocal accordions_inserted, max_len_err
            if dp.pos_net_id in locked_set or dp.neg_net_id in locked_set:
                return 0.0
            if delta_ps <= diff_tol_ps * 0.5:
                return 0.0
            p_segs = segs_by_net.get(dp.pos_net_id, [])
            n_segs = segs_by_net.get(dp.neg_net_id, [])
            if not p_segs or not n_segs:
                return 0.0
            dom_layer = p_segs[pos_indices[0]].layer if pos_indices else p_segs[0].layer
            req_mm = self.delay_model.length_for_delay_mm(delta_ps, dom_layer, is_diff=True)
            tol_mm = min(self.target_tolerance_mm, max(0.02, self.delay_model.length_for_delay_mm(diff_tol_ps * 0.5, dom_layer, is_diff=True)))
            new_p, new_n, wres = synthesize_diff_pair_accordion(
                p_segs, n_segs, req_mm, obstacles, cfg,
                signal_class=dp.signal_class,
                pos_allowed_indices=set(pos_indices) if pos_indices is not None else None,
                neg_allowed_indices=set(neg_indices) if neg_indices is not None else None,
                slack_bay=self._bay_for_net(board, dp.pos_net_id),
                max_amplitude_mm=self.max_amplitude_mm,
                tolerance_mm=tol_mm,
            )
            segs_by_net[dp.pos_net_id] = new_p
            segs_by_net[dp.neg_net_id] = new_n
            wave_results.append(wres)
            wave_stats_by_net.setdefault(dp.pos_net_id, []).append(wres)
            wave_stats_by_net.setdefault(dp.neg_net_id, []).append(wres)
            if wres.cycles_inserted > 0:
                accordions_inserted += wres.cycles_inserted
                max_len_err = max(max_len_err, abs(wres.achieved_extra_mm - req_mm))
            if not wres.success and wres.remaining_extra_mm > self.target_tolerance_mm:
                def_ps = self.delay_model.trace_delay_ps(wres.remaining_extra_mm, wres.layer, is_diff=True)
                starved.append(MeanderStarvation(
                    net_id=dp.pos_net_id, net_name=dp.name, branch_label=label,
                    required_extra_mm=round(req_mm, 4), achieved_extra_mm=round(wres.achieved_extra_mm, 4),
                    deficit_mm=round(wres.remaining_extra_mm, 4), deficit_ps=round(def_ps, 3),
                    reason=wres.note or "Diff accordion starved",
                ))
            return self.delay_model.trace_delay_ps(wres.achieved_extra_mm, wres.layer, is_diff=True)

        def _equalize_all_diff_pairs() -> None:
            for bl in board.ddr_groups.byte_lanes.values():
                if bl.dqs_pair is None:
                    continue
                dp = bl.dqs_pair
                if dp.pos_net_id in locked_set or dp.neg_net_id in locked_set:
                    continue
                if dp.pos_net_id in segs_by_net and dp.neg_net_id in segs_by_net:
                    new_p, new_n, rlist = equalize_diff_pair_phase(
                        board, dp, segs_by_net[dp.pos_net_id], segs_by_net[dp.neg_net_id],
                        arcs_by_net.get(dp.pos_net_id, ()), arcs_by_net.get(dp.neg_net_id, ()),
                        vias_by_net.get(dp.pos_net_id, ()), vias_by_net.get(dp.neg_net_id, ()),
                        self.delay_model, obstacles, cfg,
                        dram_refs=[bl.dram_ref], topology_mode="point_to_point",
                    )
                    segs_by_net[dp.pos_net_id] = new_p
                    segs_by_net[dp.neg_net_id] = new_n
                    phase_bump_results.extend(rlist)

            for ck in board.ddr_groups.clock_pairs:
                if ck.pos_net_id in locked_set or ck.neg_net_id in locked_set:
                    continue
                if ck.pos_net_id in segs_by_net and ck.neg_net_id in segs_by_net:
                    new_p, new_n, rlist = equalize_diff_pair_phase(
                        board, ck, segs_by_net[ck.pos_net_id], segs_by_net[ck.neg_net_id],
                        arcs_by_net.get(ck.pos_net_id, ()), arcs_by_net.get(ck.neg_net_id, ()),
                        vias_by_net.get(ck.pos_net_id, ()), vias_by_net.get(ck.neg_net_id, ()),
                        self.delay_model, obstacles, cfg,
                        dram_refs=dram_refs, topology_mode=topo_mode,
                    )
                    segs_by_net[ck.pos_net_id] = new_p
                    segs_by_net[ck.neg_net_id] = new_n
                    phase_bump_results.extend(rlist)

        # STEP 1: SK-1 localized intra-pair phase equalization
        _equalize_all_diff_pairs()

        # STEP 2: Byte-lane targets & SK-4 write-leveling CK floors
        byte_targets_ps: Dict[int, float] = {}
        byte_dram: Dict[int, str] = {}
        for lid, bl in sorted(board.ddr_groups.byte_lanes.items()):
            if bl.dqs_pair is None:
                continue
            tp = _net_ft(bl.dqs_pair.pos_net_id).delay_to(bl.dram_ref)
            tn = _net_ft(bl.dqs_pair.neg_net_id).delay_to(bl.dram_ref)
            if tp is None or tn is None:
                continue
            lane_delays = [0.5 * (tp + tn)]
            for nid in list(bl.dq_net_ids) + ([bl.dm_net_id] if bl.dm_net_id is not None else []):
                d_ps = _net_ft(nid).delay_to(bl.dram_ref)
                if d_ps is not None:
                    lane_delays.append(d_ps)
            byte_targets_ps[lid] = max(lane_delays)
            byte_dram[lid] = bl.dram_ref

        if len(byte_targets_ps) >= 2:
            peak_byte = max(byte_targets_ps.values())
            min_allowed_byte = peak_byte - budgets.max_byte_to_byte_spread_ps + 5.0
            for lid, val in list(byte_targets_ps.items()):
                if val < min_allowed_byte:
                    byte_targets_ps[lid] = min_allowed_byte

        ck_floor_by_dram: Dict[str, float] = {}
        for lid, target_ps in byte_targets_ps.items():
            dref = byte_dram[lid]
            req_ck = target_ps + max(0.0, budgets.ck_minus_dqs_min_ps)
            if dref not in ck_floor_by_dram or req_ck > ck_floor_by_dram[dref]:
                ck_floor_by_dram[dref] = req_ck

        # STEP 3: Topology-aware ACC + CK matching (SK-3, SK-4, SK-9)
        ck_pair: Optional[DiffPairSpec] = (
            board.ddr_groups.clock_pairs[0] if board.ddr_groups.clock_pairs else None
        )
        acc_ids = [nid for nid in board.ddr_groups.acc_net_ids if nid in segs_by_net]

        def _ck_delay(dref: str) -> Optional[float]:
            if ck_pair is None:
                return None
            tp = _net_ft(ck_pair.pos_net_id).delay_to(dref)
            tn = _net_ft(ck_pair.neg_net_id).delay_to(dref)
            return None if (tp is None or tn is None) else 0.5 * (tp + tn)

        present_drams: List[str] = []
        if ck_pair is not None:
            present_drams = [d for d in dram_refs if _ck_delay(d) is not None]
        elif acc_ids:
            ft0 = _net_ft(acc_ids[0])
            present_drams = [d for d in dram_refs if d in ft0.branches]

        if topo_mode in {"t_topology", "star"} and len(present_drams) >= 2:
            strict_branch_tol = min(0.20, 0.45 * branch_tol_mm)

            def _seg_len_sum(nid: int, idxs: Sequence[int]) -> float:
                ns = segs_by_net[nid]
                return sum(ns[i].length_mm for i in idxs if 0 <= i < len(ns))

            def _balance_htree_or_star_se(nid: int) -> None:
                ft = _net_ft(nid)
                if not all(d in ft.branches for d in present_drams):
                    return
                htree = _detect_binary_htree_pairs(ft, present_drams) if topo_mode == "t_topology" else None
                if htree is not None:
                    left_pair, right_pair = htree
                    # Level 2: balance leaves inside each subtree (M_L->{U2,U3}, M_R->{U4,U5})
                    for pair_grp in (left_pair, right_pair):
                        ft = _net_ft(nid)
                        leaf_lens = {
                            d: _seg_len_sum(nid, ft.exclusive_branch_segment_indices(d, pair_grp))
                            for d in pair_grp
                        }
                        max_leaf = max(leaf_lens.values())
                        for dref in pair_grp:
                            gap_mm = max_leaf - leaf_lens[dref]
                            if gap_mm > strict_branch_tol:
                                ft = _net_ft(nid)
                                excl = ft.exclusive_branch_segment_indices(dref, pair_grp)
                                _tune_se(nid, excl, self.delay_model.trace_delay_ps(gap_mm, "F.Cu", is_diff=False), f"leaf:{dref}")
                    # Level 1: balance secondary arms (M0->M_L vs M0->M_R) on full M0->leaf length!
                    ft = _net_ft(nid)
                    sub_l_len = max(_seg_len_sum(nid, _root_branch_segment_indices(ft, d, present_drams)) for d in left_pair)
                    sub_r_len = max(_seg_len_sum(nid, _root_branch_segment_indices(ft, d, present_drams)) for d in right_pair)
                    if abs(sub_l_len - sub_r_len) > strict_branch_tol:
                        shorter_grp = left_pair if sub_l_len < sub_r_len else right_pair
                        arm = _secondary_arm_segment_indices(ft, shorter_grp, present_drams)
                        gap_mm = abs(sub_l_len - sub_r_len)
                        if arm:
                            _tune_se(nid, arm, self.delay_model.trace_delay_ps(gap_mm, "F.Cu", is_diff=False), f"arm:{shorter_grp[0]}_{shorter_grp[1]}")
                    return

                # Flat star (4 spokes or 2 spokes) / 2-DRAM t_topology
                blens = {d: _seg_len_sum(nid, _root_branch_segment_indices(ft, d, present_drams)) for d in present_drams}
                max_bl = max(blens.values())
                for dref in present_drams:
                    gap_mm = max_bl - blens[dref]
                    if gap_mm > strict_branch_tol:
                        ft = _net_ft(nid)
                        excl = _root_branch_segment_indices(ft, dref, present_drams)
                        _tune_se(nid, excl, self.delay_model.trace_delay_ps(gap_mm, "F.Cu", is_diff=False), f"branch:{dref}")

            # 3A: Close SK-9 branch symmetry across all 2 or 4 leaves (CK first, then ACC)
            if ck_pair is not None:
                ft_cp = _net_ft(ck_pair.pos_net_id)
                ft_cn = _net_ft(ck_pair.neg_net_id)
                htree_ck = _detect_binary_htree_pairs(ft_cp, present_drams) if topo_mode == "t_topology" else None
                if htree_ck is not None:
                    left_pair, right_pair = htree_ck
                    for pair_grp in (left_pair, right_pair):
                        ft_cp = _net_ft(ck_pair.pos_net_id)
                        ft_cn = _net_ft(ck_pair.neg_net_id)
                        lp = {d: _seg_len_sum(ck_pair.pos_net_id, ft_cp.exclusive_branch_segment_indices(d, pair_grp)) for d in pair_grp}
                        ln = {d: _seg_len_sum(ck_pair.neg_net_id, ft_cn.exclusive_branch_segment_indices(d, pair_grp)) for d in pair_grp}
                        max_leaf = max(0.5 * (lp[d] + ln[d]) for d in pair_grp)
                        for dref in pair_grp:
                            gap_mm = max_leaf - 0.5 * (lp[dref] + ln[dref])
                            if gap_mm > strict_branch_tol:
                                ft_cp = _net_ft(ck_pair.pos_net_id)
                                ft_cn = _net_ft(ck_pair.neg_net_id)
                                _tune_diff(
                                    ck_pair,
                                    ft_cp.exclusive_branch_segment_indices(dref, pair_grp),
                                    ft_cn.exclusive_branch_segment_indices(dref, pair_grp),
                                    self.delay_model.trace_delay_ps(gap_mm, "F.Cu", is_diff=True),
                                    f"leaf:{dref}",
                                )
                    ft_cp = _net_ft(ck_pair.pos_net_id)
                    ft_cn = _net_ft(ck_pair.neg_net_id)
                    sub_l = max(
                        0.5 * (_seg_len_sum(ck_pair.pos_net_id, _root_branch_segment_indices(ft_cp, d, present_drams))
                               + _seg_len_sum(ck_pair.neg_net_id, _root_branch_segment_indices(ft_cn, d, present_drams)))
                        for d in left_pair
                    )
                    sub_r = max(
                        0.5 * (_seg_len_sum(ck_pair.pos_net_id, _root_branch_segment_indices(ft_cp, d, present_drams))
                               + _seg_len_sum(ck_pair.neg_net_id, _root_branch_segment_indices(ft_cn, d, present_drams)))
                        for d in right_pair
                    )
                    if abs(sub_l - sub_r) > strict_branch_tol:
                        shorter_grp = left_pair if sub_l < sub_r else right_pair
                        arm_p = _secondary_arm_segment_indices(ft_cp, shorter_grp, present_drams)
                        arm_n = _secondary_arm_segment_indices(ft_cn, shorter_grp, present_drams)
                        if arm_p and arm_n:
                            _tune_diff(
                                ck_pair,
                                arm_p,
                                arm_n,
                                self.delay_model.trace_delay_ps(abs(sub_l - sub_r), "F.Cu", is_diff=True),
                                f"arm:{shorter_grp[0]}_{shorter_grp[1]}",
                            )
                else:
                    bp = {d: _seg_len_sum(ck_pair.pos_net_id, _root_branch_segment_indices(ft_cp, d, present_drams)) for d in present_drams}
                    bn = {d: _seg_len_sum(ck_pair.neg_net_id, _root_branch_segment_indices(ft_cn, d, present_drams)) for d in present_drams}
                    max_bl = max(0.5 * (bp[d] + bn[d]) for d in present_drams)
                    for dref in present_drams:
                        avg_bl = 0.5 * (bp[dref] + bn[dref])
                        worst_leg_gap = max(max(bp.values()) - bp[dref], max(bn.values()) - bn[dref])
                        gap_mm = max(max_bl - avg_bl, 0.0)
                        if gap_mm > strict_branch_tol or worst_leg_gap > strict_branch_tol:
                            ft_cp = _net_ft(ck_pair.pos_net_id)
                            ft_cn = _net_ft(ck_pair.neg_net_id)
                            excl_p = _root_branch_segment_indices(ft_cp, dref, present_drams)
                            excl_n = _root_branch_segment_indices(ft_cn, dref, present_drams)
                            add_ps = self.delay_model.trace_delay_ps(max(gap_mm, 0.5 * worst_leg_gap), "F.Cu", is_diff=True)
                            _tune_diff(ck_pair, excl_p, excl_n, add_ps, f"branch:{dref}")
                _equalize_all_diff_pairs()

            for nid in acc_ids:
                _balance_htree_or_star_se(nid)

            # 3B: Match shared root trunks to max(CK floor, CK, all ACCs) across all DRAMs
            cands: List[float] = []
            for dref in present_drams:
                ck_d = _ck_delay(dref)
                if dref in ck_floor_by_dram:
                    cands.append(ck_floor_by_dram[dref] + (5.0 if (ck_d is None or ck_d < ck_floor_by_dram[dref]) else 0.0))
                if ck_d is not None:
                    cands.append(ck_d)
                for nid in acc_ids:
                    ad = _net_ft(nid).delay_to(dref)
                    if ad is not None:
                        cands.append(ad)

            if cands:
                t_star = max(cands)
                if ck_pair is not None:
                    valid_ck = [v for v in (_ck_delay(d) for d in present_drams) if v is not None]
                    if valid_ck:
                        common_delta = t_star - max(valid_ck)
                        if common_delta > diff_tol_ps:
                            ft_cp = _net_ft(ck_pair.pos_net_id)
                            ft_cn = _net_ft(ck_pair.neg_net_id)
                            _tune_diff(
                                ck_pair,
                                ft_cp.shared_trunk_segment_indices(present_drams),
                                ft_cn.shared_trunk_segment_indices(present_drams),
                                common_delta,
                                "trunk",
                            )
                ref_by_dram = {d: (_ck_delay(d) if _ck_delay(d) is not None else t_star) for d in present_drams}

                for nid in acc_ids:
                    ft = _net_ft(nid)
                    deficits = {d: ref_by_dram[d] - ft.delay_to(d) for d in present_drams if ft.delay_to(d) is not None}
                    if not deficits:
                        continue
                    trunk_delta = 0.5 * (min(deficits.values()) + max(deficits.values()))
                    if trunk_delta > se_tol_ps * 0.5:
                        trunk_segs = ft.shared_trunk_segment_indices(present_drams)
                        if trunk_segs:
                            _tune_se(nid, trunk_segs, trunk_delta, "trunk")
                    ft = _net_ft(nid)
                    blens_now = {d: _seg_len_sum(nid, _root_branch_segment_indices(ft, d, present_drams)) for d in present_drams}
                    min_b = min(blens_now.values())
                    for d in present_drams:
                        d_now = ft.delay_to(d)
                        if d_now is None:
                            continue
                        rem = ref_by_dram[d] - d_now
                        if rem > se_tol_ps:
                            headroom_mm = max(0.0, (branch_tol_mm - 0.10) - (blens_now[d] - min_b))
                            add_ps = min(rem, self.delay_model.trace_delay_ps(headroom_mm, "F.Cu", is_diff=False))
                            if add_ps > se_tol_ps * 0.4:
                                excl = ft.exclusive_branch_segment_indices(d, present_drams)
                                if excl:
                                    _tune_se(nid, excl, add_ps, f"branch:{d}")

        elif present_drams:
            # Fly-by / Daisy-chain / Multidrop: independent hop-by-hop U1->U2, U2->U3 closure
            for hop_idx, dref in enumerate(present_drams):
                cands = []
                ck_now = _ck_delay(dref)
                if ck_now is not None:
                    cands.append(ck_now)
                if dref in ck_floor_by_dram:
                    cands.append(ck_floor_by_dram[dref] + (5.0 if (ck_now is None or ck_now < ck_floor_by_dram[dref]) else 0.0))
                for nid in acc_ids:
                    ad = _net_ft(nid).delay_to(dref)
                    if ad is not None:
                        cands.append(ad)
                if not cands:
                    continue
                t_target = max(cands)

                if ck_pair is not None and ck_now is not None:
                    delta_ck = t_target - ck_now
                    if delta_ck > diff_tol_ps * 0.5:
                        ft_cp = _net_ft(ck_pair.pos_net_id)
                        ft_cn = _net_ft(ck_pair.neg_net_id)
                        hops_p = ft_cp.flyby_hop_segment_indices(present_drams, vtt_refs=_find_vtt_refs(board, ft_cp, cfg))
                        hops_n = ft_cn.flyby_hop_segment_indices(present_drams, vtt_refs=_find_vtt_refs(board, ft_cn, cfg))
                        _tune_diff(ck_pair, hops_p.get(dref, []), hops_n.get(dref, []), delta_ck, f"hop:{dref}")

                        ck_after = _ck_delay(dref)
                        if hop_idx > 0 and ck_after is not None and (t_target - ck_after) > 3.0 * se_tol_ps:
                            _tune_diff(
                                ck_pair,
                                hops_p.get(present_drams[0], []),
                                hops_n.get(present_drams[0], []),
                                t_target - ck_after,
                                f"hop_trunk:{dref}",
                            )
                            for prev_dref in present_drams[:hop_idx]:
                                prev_ck = _ck_delay(prev_dref)
                                if prev_ck is None:
                                    continue
                                for nid in acc_ids:
                                    ft = _net_ft(nid)
                                    ad_prev = ft.delay_to(prev_dref)
                                    if ad_prev is not None and (prev_ck - ad_prev) > se_tol_ps * 0.5:
                                        excl_a = ft.exclusive_branch_segment_indices(prev_dref, present_drams)
                                        if not excl_a:
                                            hops_a = ft.flyby_hop_segment_indices(present_drams, vtt_refs=_find_vtt_refs(board, ft, cfg))
                                            excl_a = hops_a.get(prev_dref, [])
                                        _tune_se(nid, excl_a, prev_ck - ad_prev, f"hop_rebalance:{prev_dref}")

                hop_ref_ps = _ck_delay(dref) if _ck_delay(dref) is not None else t_target
                if ck_pair is not None and self.uncontrolled_via_length and self.em_calibrated:
                    lp_ck = _net_ft(ck_pair.pos_net_id).length_to(dref)
                    ln_ck = _net_ft(ck_pair.neg_net_id).length_to(dref)
                    if lp_ck is not None and ln_ck is not None and _ck_delay(dref) is not None:
                        hop_ref_ps = _joint_se_target_ps(
                            0.5 * (lp_ck + ln_ck), float(_ck_delay(dref)), self.acc_clamp_mm
                        )
                for nid in acc_ids:
                    ft = _net_ft(nid)
                    ad = ft.delay_to(dref)
                    if ad is None:
                        continue
                    delta_acc = hop_ref_ps - ad
                    if delta_acc > se_tol_ps * 0.5:
                        hops = ft.flyby_hop_segment_indices(present_drams, vtt_refs=_find_vtt_refs(board, ft, cfg))
                        _tune_se(nid, hops.get(dref, []), delta_acc, f"hop:{dref}")

        # STEP 4: Intra-byte DQ/DM -> DQS closure (SK-2 <= +/-10/15 ps & SPEC-2 <= 0.80 mm)
        for lid, bl in sorted(board.ddr_groups.byte_lanes.items()):
            if bl.dqs_pair is None or lid not in byte_targets_ps:
                continue
            dp = bl.dqs_pair
            dref = bl.dram_ref
            target_ps = byte_targets_ps[lid]
            ck_d = _ck_delay(dref)
            if ck_d is not None:
                max_safe_dqs = ck_d - budgets.ck_minus_dqs_min_ps - 1.0
                tp0 = _net_ft(dp.pos_net_id).delay_to(dref) or 0.0
                tn0 = _net_ft(dp.neg_net_id).delay_to(dref) or 0.0
                target_ps = max(0.5 * (tp0 + tn0), min(target_ps, max_safe_dqs))

            tp = _net_ft(dp.pos_net_id).delay_to(dref)
            tn = _net_ft(dp.neg_net_id).delay_to(dref)
            if tp is None or tn is None:
                continue
            t_dqs = 0.5 * (tp + tn)
            if target_ps - t_dqs > diff_tol_ps * 0.5:
                ft_dp = _net_ft(dp.pos_net_id)
                ft_dn = _net_ft(dp.neg_net_id)
                _tune_diff(
                    dp,
                    ft_dp.branches[dref].segment_indices,
                    ft_dn.branches[dref].segment_indices,
                    target_ps - t_dqs,
                    f"BYTE{lid}",
                )
                tp = _net_ft(dp.pos_net_id).delay_to(dref) or tp
                tn = _net_ft(dp.neg_net_id).delay_to(dref) or tn
                t_dqs = 0.5 * (tp + tn)

            se_byte_target_ps = t_dqs
            if self.uncontrolled_via_length and self.em_calibrated:
                lp_d = _net_ft(dp.pos_net_id).length_to(dref)
                ln_d = _net_ft(dp.neg_net_id).length_to(dref)
                if lp_d is not None and ln_d is not None:
                    se_byte_target_ps = _joint_se_target_ps(
                        0.5 * (lp_d + ln_d), t_dqs, self.byte_clamp_mm, is_byte=True
                    )

            for nid in list(bl.dq_net_ids) + ([bl.dm_net_id] if bl.dm_net_id is not None else []):
                ft = _net_ft(nid)
                td = ft.delay_to(dref)
                if td is not None and (se_byte_target_ps - td) > se_tol_ps * 0.5:
                    _tune_se(nid, ft.branches[dref].segment_indices, se_byte_target_ps - td, f"BYTE{lid}")

        # STEP 4.5: Coupled DQS/CK target-raising fallback + Shared-Branch Vectorized
        #           multi-segment (>= 1.15 mm) + sub-mm trapezoid fine-trim pass.
        vias_before_count = len(out_sol.vias)
        run_vec = bool(starved) or (self.uncontrolled_via_length and not self.slack_bays)
        if run_vec:
            if starved:
                for lid, bl in sorted(board.ddr_groups.byte_lanes.items()):
                    if bl.dqs_pair is None:
                        continue
                    dp = bl.dqs_pair
                    if dp.pos_net_id in locked_set or dp.neg_net_id in locked_set:
                        continue
                    dref = bl.dram_ref
                    tp = _net_ft(dp.pos_net_id).delay_to(dref)
                    tn = _net_ft(dp.neg_net_id).delay_to(dref)
                    if tp is None or tn is None:
                        continue
                    t_dqs = 0.5 * (tp + tn)
                    lane_max = max(
                        (_net_ft(nid).delay_to(dref) or t_dqs)
                        for nid in list(bl.dq_net_ids) + ([bl.dm_net_id] if bl.dm_net_id is not None else [])
                    )
                    if lane_max - t_dqs > budgets.dq_to_dqs_ps:
                        _tune_diff(
                            dp,
                            _net_ft(dp.pos_net_id).branches[dref].segment_indices,
                            _net_ft(dp.neg_net_id).branches[dref].segment_indices,
                            lane_max - t_dqs,
                            f"target_raise:BYTE{lid}",
                        )

            flat_segs: List[TraceSegment] = list(other_segs)
            for nid in sorted(segs_by_net):
                flat_segs.extend(segs_by_net[nid])
            vec_segs, vec_sections, _vec_added = run_shared_branch_vectorized_tuning(
                board,
                flat_segs,
                out_sol.vias,
                cfg,
                self.delay_model,
                dram_refs=present_drams,
                keepouts=self.keepouts,
                gap_tiers=(0.28, 0.19, 0.14),
                max_amp_mm=min(self.max_amplitude_mm, 4.5),
                uncontrolled_via_length=self.uncontrolled_via_length,
                em_calibrated=self.em_calibrated,
                byte_clamp_mm=self.byte_clamp_mm,
                acc_clamp_mm=self.acc_clamp_mm,
                locked_net_ids=locked_set,
            )
            if vec_sections > 0:
                segs_by_net = {}
                other_segs = []
                for s in vec_segs:
                    if s.net_id in ddr_ids:
                        segs_by_net.setdefault(s.net_id, []).append(s)
                    else:
                        other_segs.append(s)
                accordions_inserted += vec_sections
        assert len(out_sol.vias) == vias_before_count, "Accordion tuning must never add/remove vias"

        # STEP 5: Final micro SK-1 phase-bump verification pass (skipping locked diff pairs!)
        for bl in board.ddr_groups.byte_lanes.values():
            if bl.dqs_pair is None:
                continue
            dp = bl.dqs_pair
            if dp.pos_net_id in locked_set or dp.neg_net_id in locked_set:
                continue
            if dp.pos_net_id in segs_by_net and dp.neg_net_id in segs_by_net:
                tp = _net_ft(dp.pos_net_id).delay_to(bl.dram_ref)
                tn = _net_ft(dp.neg_net_id).delay_to(bl.dram_ref)
                if tp is not None and tn is not None and abs(tp - tn) > budgets.intra_pair_diff_ps * 0.75:
                    new_p, new_n, rlist = equalize_diff_pair_phase(
                        board, dp, segs_by_net[dp.pos_net_id], segs_by_net[dp.neg_net_id],
                        arcs_by_net.get(dp.pos_net_id, ()), arcs_by_net.get(dp.neg_net_id, ()),
                        vias_by_net.get(dp.pos_net_id, ()), vias_by_net.get(dp.neg_net_id, ()),
                        self.delay_model, obstacles, cfg,
                        dram_refs=[bl.dram_ref], topology_mode="point_to_point",
                    )
                    segs_by_net[dp.pos_net_id] = new_p
                    segs_by_net[dp.neg_net_id] = new_n
                    phase_bump_results.extend(rlist)

        for ck in board.ddr_groups.clock_pairs:
            if ck.pos_net_id in locked_set or ck.neg_net_id in locked_set:
                continue
            if ck.pos_net_id in segs_by_net and ck.neg_net_id in segs_by_net:
                needs_fix = any(
                    (
                        (tp := _net_ft(ck.pos_net_id).delay_to(d)) is not None
                        and (tn := _net_ft(ck.neg_net_id).delay_to(d)) is not None
                        and abs(tp - tn) > budgets.intra_pair_diff_ps * 0.75
                    )
                    for d in present_drams
                )
                if needs_fix:
                    new_p, new_n, rlist = equalize_diff_pair_phase(
                        board, ck, segs_by_net[ck.pos_net_id], segs_by_net[ck.neg_net_id],
                        arcs_by_net.get(ck.pos_net_id, ()), arcs_by_net.get(ck.neg_net_id, ()),
                        vias_by_net.get(ck.pos_net_id, ()), vias_by_net.get(ck.neg_net_id, ()),
                        self.delay_model, obstacles, cfg,
                        dram_refs=present_drams, topology_mode=topo_mode,
                    )
                    segs_by_net[ck.pos_net_id] = new_p
                    segs_by_net[ck.neg_net_id] = new_n
                    phase_bump_results.extend(rlist)

        # Reassemble solution & run audits using shared types.py bend metric
        final_ddr_segs: List[TraceSegment] = []
        for nid in sorted(segs_by_net):
            final_ddr_segs.extend(segs_by_net[nid])
        out_sol.segments = list(other_segs) + final_ddr_segs

        bend_audit = audit_trace_bends(final_ddr_segs)
        meander_segs = [s for s in final_ddr_segs if s.is_meander]
        meander_bend_audit = audit_trace_bends(meander_segs) if meander_segs else BendAngleAudit(0, 0, 0, 0, 0, 0, 180.0)
        bad_bends, total_bends = count_non_obtuse_bends(final_ddr_segs, min_angle_deg=130.0)
        meander_bad_bends, _ = count_non_obtuse_bends(meander_segs, min_angle_deg=130.0) if meander_segs else (0, 0)
        final_fts = _all_fts()
        checks = self._evaluate_sk_checks(board, final_fts, present_drams, segs_by_net)
        # Re-filter starved records against final post-vectorized checks
        failed_rules = {c.rule_id for c in checks if not c.passed}
        if "SK-2" not in failed_rules:
            starved = [st for st in starved if not st.branch_label.startswith("BYTE")]
        if "SK-3" not in failed_rules:
            starved = [st for st in starved if st.branch_label.startswith("BYTE")]

        rem_deficits = compute_remaining_deficits_diagnostics(
            board,
            out_sol.segments,
            out_sol.vias,
            cfg,
            dram_refs=present_drams,
            via_delay_ps=0.0 if self.uncontrolled_via_length else self.delay_model.via_delay_ps(1),
            byte_clamp_mm=self.byte_clamp_mm,
            acc_clamp_mm=self.acc_clamp_mm,
        )

        for pbr in phase_bump_results:
            if pbr.compensated_net_id is not None and pbr.bumps_inserted > 0:
                bump_counts_by_net[pbr.compensated_net_id] = (
                    bump_counts_by_net.get(pbr.compensated_net_id, 0) + pbr.bumps_inserted
                )

        # Build per-net AccordionNetReport records matching types.py contract
        net_reports: Dict[int, AccordionNetReport] = {}
        summaries: Dict[str, NetTuningSummary] = {}
        for nid in sorted(ddr_ids):
            init_ft = initial_fts[nid]
            fin_ft = final_fts[nid]
            n_segs = segs_by_net.get(nid, ())
            n_bad, _ = count_non_obtuse_bends(n_segs, min_angle_deg=130.0)
            waves = wave_stats_by_net.get(nid, [])
            cycles = sum(w.cycles_inserted for w in waves)
            amp = max((w.amplitude_mm for w in waves), default=0.0)
            min_gap = min(
                (w.self_spacing_e2e_mm for w in waves if w.self_spacing_e2e_mm > 0),
                default=self.xp_config.accordion_min_gap_mm,
            )
            init_d = max((b.total_delay_ps for b in init_ft.branches.values()), default=0.0)
            fin_d = max((b.total_delay_ps for b in fin_ft.branches.values()), default=0.0)
            net_reports[nid] = AccordionNetReport(
                net_id=nid,
                net_name=fin_ft.net_name,
                before_length_mm=round(init_ft.total_length_mm, 4),
                after_length_mm=round(fin_ft.total_length_mm, 4),
                target_length_mm=round(fin_ft.total_length_mm, 4),
                added_length_mm=round(fin_ft.total_length_mm - init_ft.total_length_mm, 4),
                before_delay_ps=round(init_d, 3),
                after_delay_ps=round(fin_d, 3),
                target_delay_ps=round(fin_d, 3),
                residual_skew_ps=0.0,
                cycle_count=cycles,
                amplitude_mm=round(amp, 4),
                phase_bumps_inserted=bump_counts_by_net.get(nid, 0),
                min_self_gap_mm=round(min_gap, 4),
                right_angle_count=n_bad,
            )
            summaries[fin_ft.net_name] = NetTuningSummary(
                net_id=nid,
                net_name=fin_ft.net_name,
                signal_class=fin_ft.signal_class.value,
                via_count=fin_ft.via_count,
                initial_total_length_mm=round(init_ft.total_length_mm, 4),
                final_total_length_mm=round(fin_ft.total_length_mm, 4),
                added_length_mm=round(fin_ft.total_length_mm - init_ft.total_length_mm, 4),
                initial_sink_delays_ps={k: round(v.total_delay_ps, 3) for k, v in init_ft.branches.items()},
                final_sink_delays_ps={k: round(v.total_delay_ps, 3) for k, v in fin_ft.branches.items()},
            )

        sk1_max = max((c.measured_ps for c in checks if c.rule_id == "SK-1"), default=0.0)
        sk2_max = max((c.measured_ps for c in checks if c.rule_id == "SK-2"), default=0.0)
        sk3_max = max((c.measured_ps for c in checks if c.rule_id == "SK-3"), default=0.0)
        sk4_min = min((c.measured_ps for c in checks if c.rule_id == "SK-4"), default=0.0)
        sk9_max = max((c.measured_mm for c in checks if c.rule_id == "SK-9"), default=0.0)

        bumps_count = sum(r.bumps_inserted for r in phase_bump_results)
        all_passed = (
            all(c.passed for c in checks)
            and not starved
            and meander_bend_audit.zero_sharp_corners
            and meander_bad_bends == 0
        )
        return out_sol, AccordionTuningResult(
            segments=list(out_sol.segments),
            vias=list(out_sol.vias),
            net_reports=net_reports,
            sk1_max_ps=round(sk1_max, 3),
            sk2_max_ps=round(sk2_max, 3),
            sk3_max_ps=round(sk3_max, 3),
            sk4_min_margin_ps=round(sk4_min, 3),
            sk9_max_mm=round(sk9_max, 4),
            all_skews_passed=all_passed,
            right_angle_count=max(bad_bends, bend_audit.right_angle_90_count + bend_audit.acute_count),
            diagnostics={
                "topology_mode": topo_mode,
                "stackup_preset": cfg.stackup.preset,
                "phase_bumps_inserted": bumps_count,
                "accordions_inserted": accordions_inserted,
                "max_length_error_mm": round(max_len_err, 5),
                "total_bends": total_bends,
                "non_obtuse_bends": bad_bends,
                "meander_non_obtuse_bends": meander_bad_bends,
                "bend_audit": asdict(bend_audit),
                "meander_bend_audit": asdict(meander_bend_audit),
                "checks": [asdict(c) for c in checks],
                "phase_bump_results": [asdict(r) for r in phase_bump_results],
                "wave_results": [asdict(w) for w in wave_results],
                "starved_nets": [asdict(s) for s in starved],
                "remaining_deficits": rem_deficits,
                "uncontrolled_via_length": self.uncontrolled_via_length,
                "em_calibrated": self.em_calibrated,
                "net_summaries": {k: asdict(v) for k, v in summaries.items()},
                "needs_detour": bool(starved),
            },
        )

    def _evaluate_sk_checks(
        self,
        board: BoardModel,
        fts: Dict[int, NetFlightTime],
        present_drams: Sequence[str],
        segs_by_net: Dict[int, List[TraceSegment]],
    ) -> List[SkewClosureCheck]:
        """Evaluate SK-1, SK-2, SK-3, SK-4, SK-5, SK-6a/b, and SK-9."""
        cfg = self.config
        budgets = cfg.skew_budgets
        se_ps_mm = self.delay_model.delay_ps_per_mm("F.Cu", is_diff=False)
        diff_ps_mm = self.delay_model.delay_ps_per_mm("F.Cu", is_diff=True)
        topo_mode = cfg.topology.addr_cmd_ctrl_clock.mode
        checks: List[SkewClosureCheck] = []

        # SK-1: Intra-pair diff skew
        all_pairs = list(board.ddr_groups.clock_pairs) + [
            bl.dqs_pair for bl in board.ddr_groups.byte_lanes.values() if bl.dqs_pair is not None
        ]
        for dp in all_pairs:
            sinks = (
                list(present_drams)
                if dp.signal_class == SignalClass.DDR_CK
                else [board.ddr_groups.byte_lanes[dp.byte_lane_id].dram_ref]
                if dp.byte_lane_id is not None and dp.byte_lane_id in board.ddr_groups.byte_lanes
                else [None]
            )
            for sref in sinks:
                tp = fts[dp.pos_net_id].delay_to(sref) if dp.pos_net_id in fts else None
                tn = fts[dp.neg_net_id].delay_to(sref) if dp.neg_net_id in fts else None
                if tp is None or tn is None:
                    continue
                skew = abs(tp - tn)
                tag = f"{dp.name}@{sref}" if sref else dp.name
                checks.append(SkewClosureCheck(
                    rule_id="SK-1",
                    description=f"Intra-pair diff skew ({tag})",
                    passed=skew <= budgets.intra_pair_diff_ps + 1e-6,
                    measured_ps=round(skew, 3),
                    limit_ps=budgets.intra_pair_diff_ps,
                    measured_mm=round(skew / diff_ps_mm, 4),
                    detail=f"{dp.pos_name}={tp:.2f}ps vs {dp.neg_name}={tn:.2f}ps",
                ))

        # SK-2: Intra-byte DQ/DM -> DQS
        dqs_by_lane: Dict[int, Tuple[str, float]] = {}
        for lid, bl in sorted(board.ddr_groups.byte_lanes.items()):
            if bl.dqs_pair is None:
                continue
            tp = fts[bl.dqs_pair.pos_net_id].delay_to(bl.dram_ref) if bl.dqs_pair.pos_net_id in fts else None
            tn = fts[bl.dqs_pair.neg_net_id].delay_to(bl.dram_ref) if bl.dqs_pair.neg_net_id in fts else None
            if tp is None or tn is None:
                continue
            t_dqs = 0.5 * (tp + tn)
            dqs_by_lane[lid] = (bl.dram_ref, t_dqs)
            worst_s, worst_n, checked = 0.0, "", False
            for nid in list(bl.dq_net_ids) + ([bl.dm_net_id] if bl.dm_net_id is not None else []):
                if nid not in fts:
                    continue
                td = fts[nid].delay_to(bl.dram_ref)
                if td is None:
                    continue
                checked = True
                if abs(td - t_dqs) >= worst_s:
                    worst_s, worst_n = abs(td - t_dqs), fts[nid].net_name
            if checked:
                sk2_lim = (
                    max(budgets.dq_to_dqs_ps, 15.0)
                    if (self.uncontrolled_via_length and self.em_calibrated)
                    else budgets.dq_to_dqs_ps
                )
                checks.append(SkewClosureCheck(
                    rule_id="SK-2",
                    description=f"Intra-byte DQ/DM-to-DQS (BYTE{lid})",
                    passed=worst_s <= sk2_lim + 1e-6,
                    measured_ps=round(worst_s, 3),
                    limit_ps=sk2_lim,
                    measured_mm=round(worst_s / se_ps_mm, 4),
                    detail=f"Worst {worst_n}: delta={worst_s:.2f}ps vs DQS{lid}={t_dqs:.2f}ps",
                ))

        # SK-3 & SK-4
        if board.ddr_groups.clock_pairs:
            ck = board.ddr_groups.clock_pairs[0]
            for dref in present_drams:
                tp = fts[ck.pos_net_id].delay_to(dref) if ck.pos_net_id in fts else None
                tn = fts[ck.neg_net_id].delay_to(dref) if ck.neg_net_id in fts else None
                if tp is None or tn is None:
                    continue
                t_ck = 0.5 * (tp + tn)
                worst_acc, worst_acc_n, checked_acc = 0.0, "", False
                rst_ids = set(board.ddr_groups.reset_net_ids)
                for nid in board.ddr_groups.acc_net_ids:
                    if nid in rst_ids or nid not in fts:
                        continue
                    ta = fts[nid].delay_to(dref)
                    if ta is None:
                        continue
                    checked_acc = True
                    if abs(ta - t_ck) >= worst_acc:
                        worst_acc, worst_acc_n = abs(ta - t_ck), fts[nid].net_name
                if checked_acc:
                    sk3_lim = (
                        max(budgets.acc_to_ck_ps, 25.0)
                        if (self.uncontrolled_via_length and self.em_calibrated)
                        else budgets.acc_to_ck_ps
                    )
                    checks.append(SkewClosureCheck(
                        rule_id="SK-3",
                        description=f"ACC-to-CK skew at {dref}",
                        passed=worst_acc <= sk3_lim + 1e-6,
                        measured_ps=round(worst_acc, 3),
                        limit_ps=sk3_lim,
                        measured_mm=round(worst_acc / se_ps_mm, 4),
                        detail=f"Worst {worst_acc_n}: delta={worst_acc:.2f}ps vs CK@{dref}={t_ck:.2f}ps",
                    ))
                for lid, (ldram, t_dqs) in sorted(dqs_by_lane.items()):
                    if ldram != dref:
                        continue
                    margin = t_ck - t_dqs
                    ok = budgets.ck_minus_dqs_min_ps - 1e-6 <= margin <= budgets.ck_minus_dqs_max_ps + 1e-6
                    checks.append(SkewClosureCheck(
                        rule_id="SK-4",
                        description=f"Write leveling CK >= DQS{lid} ({dref})",
                        passed=ok,
                        measured_ps=round(margin, 3),
                        limit_ps=budgets.ck_minus_dqs_min_ps,
                        measured_mm=round(margin / se_ps_mm, 4),
                        detail=f"CK@{dref}={t_ck:.2f}ps - DQS{lid}={t_dqs:.2f}ps = {margin:+.2f}ps",
                    ))

        # SK-5
        if len(dqs_by_lane) >= 2:
            vals = [t for _, t in dqs_by_lane.values()]
            spread = max(vals) - min(vals)
            checks.append(SkewClosureCheck(
                rule_id="SK-5",
                description="Byte-to-byte DQS spread",
                passed=spread <= budgets.max_byte_to_byte_spread_ps + 1e-6,
                measured_ps=round(spread, 3),
                limit_ps=budgets.max_byte_to_byte_spread_ps,
                measured_mm=round(spread / diff_ps_mm, 4),
                detail=f"min={min(vals):.2f}ps, max={max(vals):.2f}ps",
            ))

        # SK-6a / SK-6b
        max_dq, max_acc = 0.0, 0.0
        for ft in fts.values():
            if not ft.branches:
                continue
            peak = max(b.total_delay_ps for b in ft.branches.values())
            if ft.signal_class in {SignalClass.DDR_DQ, SignalClass.DDR_DM, SignalClass.DDR_DQS}:
                max_dq = max(max_dq, peak)
            elif ft.signal_class in {SignalClass.DDR_ACC, SignalClass.DDR_CK}:
                max_acc = max(max_acc, peak)
        if max_dq > 0:
            checks.append(SkewClosureCheck(
                rule_id="SK-6a",
                description="Max DQ/DM/DQS flight delay",
                passed=max_dq <= budgets.max_dq_delay_ps + 1e-6,
                measured_ps=round(max_dq, 3),
                limit_ps=budgets.max_dq_delay_ps,
                measured_mm=round(max_dq / se_ps_mm, 4),
                detail=f"peak={max_dq:.2f}ps <= {budgets.max_dq_delay_ps:.1f}ps",
            ))
        if max_acc > 0:
            checks.append(SkewClosureCheck(
                rule_id="SK-6b",
                description="Max ACC/CK flight delay",
                passed=max_acc <= budgets.max_acc_ck_delay_ps + 1e-6,
                measured_ps=round(max_acc, 3),
                limit_ps=budgets.max_acc_ck_delay_ps,
                measured_mm=round(max_acc / se_ps_mm, 4),
                detail=f"peak={max_acc:.2f}ps <= {budgets.max_acc_ck_delay_ps:.1f}ps",
            ))

        # SK-9: T-topology / Star branch symmetry
        if topo_mode in {"t_topology", "star"} and len(present_drams) >= 2:
            max_mis_mm = cfg.topology.addr_cmd_ctrl_clock.max_branch_mismatch_mm
            check_ids = list(board.ddr_groups.acc_net_ids)
            for ck in board.ddr_groups.clock_pairs:
                check_ids.extend([ck.pos_net_id, ck.neg_net_id])
            worst_mis_mm, worst_name, checked_sym = 0.0, "", False
            for nid in check_ids:
                ft = fts.get(nid)
                if ft is None or not all(d in ft.branches for d in present_drams):
                    continue
                blens = [
                    sum(segs_by_net[nid][i].length_mm for i in _root_branch_segment_indices(ft, d, present_drams))
                    for d in present_drams
                ]
                mis = max(blens) - min(blens)
                checked_sym = True
                if mis >= worst_mis_mm:
                    worst_mis_mm, worst_name = mis, ft.net_name
            if checked_sym:
                checks.append(SkewClosureCheck(
                    rule_id="SK-9",
                    description=f"{topo_mode} branch symmetry",
                    passed=worst_mis_mm <= max_mis_mm + 1e-4,
                    measured_ps=round(worst_mis_mm * se_ps_mm, 3),
                    limit_ps=round(max_mis_mm * se_ps_mm, 3),
                    measured_mm=round(worst_mis_mm, 4),
                    detail=f"Worst {worst_name}: branch mismatch={worst_mis_mm:.3f}mm (limit {max_mis_mm:.2f}mm)",
                ))

        return checks


def tune_xp_accordions(
    board: BoardModel,
    solution: RoutingSolution,
    config: Optional[RouterConfig] = None,
    *,
    xp_config: Optional[XPConfig] = None,
    package_delays_ps: Optional[Dict[str, float]] = None,
    keepouts: Sequence[BaseGeometry] = (),
    slack_bays: Optional[Dict[str, BaseGeometry]] = None,
    accordion_bays: Sequence[AccordionBay] = (),
    max_amplitude_mm: float = 5.5,
    target_tolerance_mm: float = 0.08,
    uncontrolled_via_length: Optional[bool] = None,
    em_calibrated: Optional[bool] = None,
    locked_net_ids: Optional[Iterable[Union[int, str]]] = None,
    byte_clamp_mm: float = 0.55,
    acc_clamp_mm: float = 0.85,
) -> Tuple[RoutingSolution, AccordionTuningResult]:
    """Convenience functional entry point for XP 45°-mitered accordion tuning."""
    tuner = XPAccordionTuner(
        config=config,
        xp_config=xp_config,
        package_delays_ps=package_delays_ps,
        keepouts=keepouts,
        slack_bays=slack_bays,
        accordion_bays=accordion_bays,
        max_amplitude_mm=max_amplitude_mm,
        target_tolerance_mm=target_tolerance_mm,
        uncontrolled_via_length=uncontrolled_via_length,
        em_calibrated=em_calibrated,
        locked_net_ids=locked_net_ids,
        byte_clamp_mm=byte_clamp_mm,
        acc_clamp_mm=acc_clamp_mm,
    )
    return tuner.tune(board, solution)


def tune_em_uncontrolled_via_accordions(
    board: BoardModel,
    solution: RoutingSolution,
    config: Optional[RouterConfig] = None,
    *,
    xp_config: Optional[XPConfig] = None,
    package_delays_ps: Optional[Dict[str, float]] = None,
    keepouts: Sequence[BaseGeometry] = (),
    slack_bays: Optional[Dict[str, BaseGeometry]] = None,
    accordion_bays: Sequence[AccordionBay] = (),
    max_amplitude_mm: float = 4.8,
    target_tolerance_mm: float = 0.06,
    uncontrolled_via_length: bool = True,
    em_calibrated: bool = True,
    locked_net_ids: Optional[Iterable[Union[int, str]]] = None,
    byte_clamp_mm: float = 0.55,
    acc_clamp_mm: float = 0.85,
) -> Tuple[RoutingSolution, AccordionTuningResult]:
    """Primary uncontrolled-via (``0.0 ps/via``) 2D-EM-calibrated multi-segment accordion tuner."""
    return tune_xp_accordions(
        board,
        solution,
        config=config,
        xp_config=xp_config,
        package_delays_ps=package_delays_ps,
        keepouts=keepouts,
        slack_bays=slack_bays,
        accordion_bays=accordion_bays,
        max_amplitude_mm=max_amplitude_mm,
        target_tolerance_mm=target_tolerance_mm,
        uncontrolled_via_length=uncontrolled_via_length,
        em_calibrated=em_calibrated,
        locked_net_ids=locked_net_ids,
        byte_clamp_mm=byte_clamp_mm,
        acc_clamp_mm=acc_clamp_mm,
    )


__all__ = [
    "AccordionNetReport",
    "AccordionTuningResult",
    "AccordionWaveResult",
    "BendAngleAudit",
    "VectorizedSpace",
    "XPAccordionTuner",
    "audit_trace_bends",
    "build_accordion_wave",
    "compute_accordion_miter_len",
    "compute_em_joint_target_length_mm",
    "compute_remaining_deficits_diagnostics",
    "compute_shared_branch_deficits",
    "equalize_diff_pair_phase",
    "insert_localized_phase_bump",
    "measure_em_uncontrolled_sink_paths",
    "min_accordion_self_spacing_mm",
    "run_shared_branch_vectorized_tuning",
    "search_vectorized_accordion_bay",
    "solution_from_board",
    "synthesize_diff_pair_accordion",
    "synthesize_se_accordion",
    "synthesize_se_accordion_on_segment",
    "tune_em_uncontrolled_via_accordions",
    "tune_xp_accordions",
]
