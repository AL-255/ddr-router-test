"""Coupled centerline-first differential-pair router for CK and DQS[3:0] pairs."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from shapely.geometry import Polygon

from ..config.schema import RouterConfig
from ..model.geometry import Point2D, TraceSegment, Via
from ..model.netlist import DiffPairSpec
from ..model.solution import TopologyEdge, TopologyTree
from .clearance_kernel import ClearanceKernel
from .octilinear_astar import OCTILINEAR_DIRS, _ANY_DIR, route_octilinear


@dataclass
class DiffPairRouteResult:
    """Output copper for a coupled differential pair (P and N legs + symmetric vias)."""

    pair_name: str
    pos_net_id: int
    neg_net_id: int
    success: bool
    pos_segments: List[TraceSegment] = field(default_factory=list)
    neg_segments: List[TraceSegment] = field(default_factory=list)
    pos_vias: List[Via] = field(default_factory=list)
    neg_vias: List[Via] = field(default_factory=list)
    centerline: List[Tuple[Point2D, str]] = field(default_factory=list)
    pos_length_mm: float = 0.0
    neg_length_mm: float = 0.0
    skew_mm: float = 0.0
    vias_per_leg: int = 0


def _unit_vec(dx: float, dy: float) -> Tuple[float, float]:
    n = math.hypot(dx, dy)
    if n < 1e-12:
        return (1.0, 0.0)
    return (dx / n, dy / n)


def _octilinear_unit(dir_idx: int) -> Tuple[float, float]:
    dx, dy = OCTILINEAR_DIRS[dir_idx]
    return _unit_vec(float(dx), float(dy))


def _polyline_to_segments(
    pts: Sequence[Point2D],
    net_id: int,
    layer: str,
    width_mm: float,
) -> List[TraceSegment]:
    segs: List[TraceSegment] = []
    for a, b in zip(pts[:-1], pts[1:]):
        if a.distance_to(b) > 1e-4:
            segs.append(
                TraceSegment(
                    net_id=net_id,
                    layer=layer,
                    start=Point2D(round(a.x, 5), round(a.y, 5)),
                    end=Point2D(round(b.x, 5), round(b.y, 5)),
                    width_mm=width_mm,
                )
            )
    return segs


def _build_pad_breakout(
    pos_pt: Point2D,
    neg_pt: Point2D,
    fwd_dir: int,
    pos_side: int,
    half_c2c: float,
    *,
    is_landing: bool = False,
) -> Tuple[Point2D, List[Point2D], List[Point2D]]:
    """Build 45-degree-chamfered uncoupled launch/landing breakouts from pads to coupled pair.

    Returns ``(coupled_mid_pt, pos_polyline_from_pad_to_entry, neg_polyline_from_pad_to_entry)``.
    For landing, callers pass the outward direction from the landing pads back toward the
    centerline; ``pos_side`` is flipped accordingly when connecting to the incoming trunk.
    """
    mid = Point2D(0.5 * (pos_pt.x + neg_pt.x), 0.5 * (pos_pt.y + neg_pt.y))
    fx, fy = _octilinear_unit(fwd_dir)
    nlx, nly = -fy, fx  # left normal

    def _to_local(p: Point2D) -> Tuple[float, float]:
        dx, dy = p.x - mid.x, p.y - mid.y
        return (dx * fx + dy * fy, dx * nlx + dy * nly)

    def _to_world(u: float, v: float) -> Point2D:
        return Point2D(round(mid.x + u * fx + v * nlx, 5), round(mid.y + u * fy + v * nly, 5))

    up, vp = _to_local(pos_pt)
    un, vn = _to_local(neg_pt)

    tgt_vp = pos_side * half_c2c
    tgt_vn = -pos_side * half_c2c

    dvp = abs(vp - tgt_vp)
    dvn = abs(vn - tgt_vn)

    # Check if already at coupled pitch and aligned
    if dvp < 1e-3 and dvn < 1e-3 and abs(up - un) < 1e-3:
        return (
            _to_world(max(up, un), 0.0),
            [pos_pt],
            [neg_pt],
        )

    # 45-degree convergence requires advancing by |dv| along fwd_dir while moving |dv| laterally
    u_entry = max(up + dvp, un + dvn) + 0.10
    coupled_mid = _to_world(u_entry, 0.0)

    def _leg_pts(p_pad: Point2D, u0: float, v0: float, vt: float) -> List[Point2D]:
        dv = abs(v0 - vt)
        pts = [p_pad]
        u_bend = u_entry - dv
        if u_bend - u0 > 1e-4:
            pts.append(_to_world(u_bend, v0))
        pts.append(_to_world(u_entry, vt))
        return pts

    p_pts = _leg_pts(pos_pt, up, vp, tgt_vp)
    n_pts = _leg_pts(neg_pt, un, vn, tgt_vn)

    if is_landing:
        p_pts.reverse()
        n_pts.reverse()
    return (coupled_mid, p_pts, n_pts)


def _rank_breakout_directions(
    pos_pt: Point2D,
    neg_pt: Point2D,
    toward_pt: Point2D,
    *,
    kernel: ClearanceKernel,
    layer: str,
    pos_net_id: int,
    neg_net_id: int,
    half_c2c: float,
    width_mm: float,
    w_super: float,
) -> List[Tuple[float, int, int]]:
    """Rank all 8 octilinear breakout directions ``(score, dir_idx, pos_side)`` best-first.

    Probes both the immediate pad breakout segments and a forward super-trace clearance
    segment so pairs on a BGA perimeter strongly prefer exiting outward away from BGA balls.
    """
    mid = Point2D(0.5 * (pos_pt.x + neg_pt.x), 0.5 * (pos_pt.y + neg_pt.y))
    gx, gy = _unit_vec(toward_pt.x - mid.x, toward_pt.y - mid.y)
    px, py = _unit_vec(pos_pt.x - neg_pt.x, pos_pt.y - neg_pt.y)
    ignored = {pos_net_id, neg_net_id}

    ranked: List[Tuple[float, int, int]] = []
    for d_idx in range(8):
        fx, fy = _octilinear_unit(d_idx)
        nlx, nly = -fy, fx
        lat_p = (pos_pt.x - mid.x) * nlx + (pos_pt.y - mid.y) * nly
        side = 1 if lat_p >= 0.0 else -1

        perp = abs(fx * py - fy * px)
        align = fx * gx + fy * gy
        if perp < 0.35:
            score = -15.0 + align + perp
        else:
            score = align + 0.65 * perp

        launch_mid, p_pts, n_pts = _build_pad_breakout(pos_pt, neg_pt, d_idx, side, half_c2c)
        p_segs = _polyline_to_segments(p_pts, pos_net_id, layer, width_mm)
        n_segs = _polyline_to_segments(n_pts, neg_net_id, layer, width_mm)

        # Penalize any breakout collision with static pads or existing copper
        for s in p_segs + n_segs:
            chk = kernel.check_segment(s, ignore_net_ids=ignored)
            if not chk.ok:
                score -= 30.0 * len(chk.violations)

        # Probe 0.85 mm forward from launch_mid with super-trace width to avoid diving into BGA interior
        probe_end = Point2D(launch_mid.x + 0.85 * fx, launch_mid.y + 0.85 * fy)
        probe_seg = TraceSegment(pos_net_id, layer, launch_mid, probe_end, w_super)
        pchk = kernel.check_segment(probe_seg, ignore_net_ids=ignored)
        if not pchk.ok:
            score -= 25.0 * len(pchk.violations)

        # Also check that P and N breakout polylines don't violate intra-pair gap
        for ps in p_segs:
            ps_poly = ps.to_copper_polygon()
            for ns in n_segs:
                if ps_poly.distance(ns.to_copper_polygon()) < kernel.config.diff_gap(layer) - 0.025:
                    score -= 40.0

        ranked.append((score, d_idx, side))

    ranked.sort(key=lambda item: item[0], reverse=True)
    return ranked


def _pair_has_self_violation(
    pos_segs: Sequence[TraceSegment],
    neg_segs: Sequence[TraceSegment],
    config: RouterConfig,
) -> bool:
    """Return True if P and N legs short or pinch closer than Gap_diff - tolerance."""
    for ps in pos_segs:
        gap_min = config.diff_gap(ps.layer) - 0.020
        p_poly = ps.to_copper_polygon()
        for ns in neg_segs:
            if ns.layer != ps.layer:
                continue
            if p_poly.distance(ns.to_copper_polygon()) < gap_min:
                return True
    return False


def _remove_endpoint_reversals(
    segments: Sequence[TraceSegment],
    max_snap_mm: float = 0.50,
) -> List[TraceSegment]:
    """Eliminate tiny 180-deg grid-snap overshoots at start/end of a centerline route.

    When an A* goal coordinate sits slightly before its nearest grid vertex along the
    final approach direction, the grid-to-exact snap appends a short backward segment
    (180-deg reversal) that would cause ``expand_centerline_to_pair`` to swap P/N sides.
    Trimming the overshoot preserves exact endpoints while keeping the centerline monotonic.
    """
    segs = list(segments)
    # Trim backward overshoot at the end
    while len(segs) >= 2:
        prev, last = segs[-2], segs[-1]
        if prev.layer != last.layer or last.length_mm > max_snap_mm:
            break
        v1x, v1y = prev.end.x - prev.start.x, prev.end.y - prev.start.y
        v2x, v2y = last.end.x - last.start.x, last.end.y - last.start.y
        l1, l2 = math.hypot(v1x, v1y), math.hypot(v2x, v2y)
        if l1 < 1e-6 or l2 < 1e-6:
            break
        dot = (v1x * v2x + v1y * v2y) / (l1 * l2)
        if dot < -0.5:
            # Replace prev+last with a single segment from prev.start -> last.end
            segs = segs[:-2] + [
                TraceSegment(
                    net_id=prev.net_id,
                    layer=prev.layer,
                    start=prev.start,
                    end=last.end,
                    width_mm=prev.width_mm,
                )
            ]
        else:
            break

    # Trim backward overshoot at the start
    while len(segs) >= 2:
        first, nxt = segs[0], segs[1]
        if first.layer != nxt.layer or first.length_mm > max_snap_mm:
            break
        v1x, v1y = first.end.x - first.start.x, first.end.y - first.start.y
        v2x, v2y = nxt.end.x - nxt.start.x, nxt.end.y - nxt.start.y
        l1, l2 = math.hypot(v1x, v1y), math.hypot(v2x, v2y)
        if l1 < 1e-6 or l2 < 1e-6:
            break
        dot = (v1x * v2x + v1y * v2y) / (l1 * l2)
        if dot < -0.5:
            segs = [
                TraceSegment(
                    net_id=nxt.net_id,
                    layer=nxt.layer,
                    start=first.start,
                    end=nxt.end,
                    width_mm=nxt.width_mm,
                )
            ] + segs[2:]
        else:
            break

    return [s for s in segs if s.length_mm > 1e-5]


def expand_centerline_to_pair(
    centerline_segments: Sequence[TraceSegment],
    centerline_vias: Sequence[Via],
    *,
    pos_net_id: int,
    neg_net_id: int,
    pos_side: int,
    config: RouterConfig,
    layer_widths: Optional[Dict[str, Tuple[float, float]]] = None,
) -> Tuple[List[TraceSegment], List[TraceSegment], List[Via], List[Via]]:
    """Expand an octilinear centerline into coupled mitered P and N traces + symmetric vias.

    Every 45-degree centerline corner is mitered geometrically so the edge-to-edge gap
    between P and N remains identically ``Gap_diff`` (0.180 mm) through straight runs and
    135-degree bends. Any centerline via is symmetrically flared to paired P/N vias spaced
    by ``via_c2c >= via_pad + min_clearance`` (0.60 mm <= 0.80 mm spec).
    """
    if not centerline_segments:
        return ([], [], [], [])

    via_cfg = config.via_rules.signal_via
    # Group contiguous segments by layer run (separated by vias)
    runs: List[Tuple[str, List[Point2D]]] = []
    cur_layer = centerline_segments[0].layer
    cur_pts: List[Point2D] = [centerline_segments[0].start, centerline_segments[0].end]
    for seg in centerline_segments[1:]:
        if seg.layer == cur_layer and seg.start.distance_to(cur_pts[-1]) <= 1e-3:
            cur_pts.append(seg.end)
        else:
            runs.append((cur_layer, cur_pts))
            cur_layer = seg.layer
            cur_pts = [seg.start, seg.end]
    runs.append((cur_layer, cur_pts))

    pos_segs: List[TraceSegment] = []
    neg_segs: List[TraceSegment] = []
    pos_vias: List[Via] = []
    neg_vias: List[Via] = []

    via_half_pitch = max(
        0.5 * (config.diff_width() + config.diff_gap()),
        0.5 * (via_cfg.pad_mm + max(config.manufacturing.min_clearance_mm, 0.20)),
    )

    prev_via_pair: Optional[Tuple[Point2D, Point2D]] = None

    for run_idx, (lyr, pts) in enumerate(runs):
        if layer_widths and lyr in layer_widths:
            w_diff, g_diff = layer_widths[lyr]
        else:
            w_diff = config.diff_width(lyr)
            g_diff = config.diff_gap(lyr)
        half_c2c = 0.5 * (w_diff + g_diff)

        tangents: List[Tuple[float, float]] = []
        normals: List[Tuple[float, float]] = []
        clean_pts: List[Point2D] = [pts[0]]
        for p in pts[1:]:
            if p.distance_to(clean_pts[-1]) > 1e-5:
                clean_pts.append(p)
        if len(clean_pts) < 2:
            continue

        for a, b in zip(clean_pts[:-1], clean_pts[1:]):
            tx, ty = _unit_vec(b.x - a.x, b.y - a.y)
            tangents.append((tx, ty))
            normals.append((-ty, tx))

        p_run: List[Point2D] = []
        n_run: List[Point2D] = []
        m = len(clean_pts)
        for i in range(m):
            c = clean_pts[i]
            if i == 0:
                nx_, ny_ = normals[0]
            elif i == m - 1:
                nx_, ny_ = normals[-1]
            else:
                n0x, n0y = normals[i - 1]
                n1x, n1y = normals[i]
                denom = 1.0 + n0x * n1x + n0y * n1y
                if denom < 0.2:
                    nx_, ny_ = n1x, n1y
                else:
                    nx_ = (n0x + n1x) / denom
                    ny_ = (n0y + n1y) / denom
            p_run.append(
                Point2D(
                    round(c.x + pos_side * half_c2c * nx_, 5),
                    round(c.y + pos_side * half_c2c * ny_, 5),
                )
            )
            n_run.append(
                Point2D(
                    round(c.x - pos_side * half_c2c * nx_, 5),
                    round(c.y - pos_side * half_c2c * ny_, 5),
                )
            )

        if prev_via_pair is not None:
            vp_start, vn_start = prev_via_pair
            flare = max(0.0, via_half_pitch - half_c2c)
            if clean_pts[0].distance_to(clean_pts[1]) > flare + 0.05 and flare > 1e-4:
                tx, ty = tangents[0]
                nx_, ny_ = normals[0]
                mid_after = Point2D(clean_pts[0].x + flare * tx, clean_pts[0].y + flare * ty)
                p_after = Point2D(
                    round(mid_after.x + pos_side * half_c2c * nx_, 5),
                    round(mid_after.y + pos_side * half_c2c * ny_, 5),
                )
                n_after = Point2D(
                    round(mid_after.x - pos_side * half_c2c * nx_, 5),
                    round(mid_after.y - pos_side * half_c2c * ny_, 5),
                )
                p_run = [vp_start, p_after] + p_run[1:]
                n_run = [vn_start, n_after] + n_run[1:]
            else:
                p_run = [vp_start] + p_run
                n_run = [vn_start] + n_run
            prev_via_pair = None

        has_next_via = run_idx < len(runs) - 1 and run_idx < len(centerline_vias)
        if has_next_via:
            c_end = clean_pts[-1]
            tx, ty = tangents[-1]
            nx_, ny_ = normals[-1]
            vp_end = Point2D(
                round(c_end.x + pos_side * via_half_pitch * nx_, 5),
                round(c_end.y + pos_side * via_half_pitch * ny_, 5),
            )
            vn_end = Point2D(
                round(c_end.x - pos_side * via_half_pitch * nx_, 5),
                round(c_end.y - pos_side * via_half_pitch * ny_, 5),
            )
            flare = max(0.0, via_half_pitch - half_c2c)
            if clean_pts[-2].distance_to(clean_pts[-1]) > flare + 0.05 and flare > 1e-4:
                mid_before = Point2D(c_end.x - flare * tx, c_end.y - flare * ty)
                p_before = Point2D(
                    round(mid_before.x + pos_side * half_c2c * nx_, 5),
                    round(mid_before.y + pos_side * half_c2c * ny_, 5),
                )
                n_before = Point2D(
                    round(mid_before.x - pos_side * half_c2c * nx_, 5),
                    round(mid_before.y - pos_side * half_c2c * ny_, 5),
                )
                p_run = p_run[:-1] + [p_before, vp_end]
                n_run = n_run[:-1] + [n_before, vn_end]
            else:
                p_run.append(vp_end)
                n_run.append(vn_end)

            cv = centerline_vias[run_idx]
            pos_vias.append(
                Via(
                    net_id=pos_net_id,
                    pos=vp_end,
                    pad_mm=cv.pad_mm,
                    drill_mm=cv.drill_mm,
                    layers=cv.layers,
                    role="signal",
                )
            )
            neg_vias.append(
                Via(
                    net_id=neg_net_id,
                    pos=vn_end,
                    pad_mm=cv.pad_mm,
                    drill_mm=cv.drill_mm,
                    layers=cv.layers,
                    role="signal",
                )
            )
            prev_via_pair = (vp_end, vn_end)

        pos_segs.extend(_polyline_to_segments(p_run, pos_net_id, lyr, w_diff))
        neg_segs.extend(_polyline_to_segments(n_run, neg_net_id, lyr, w_diff))

    return (pos_segs, neg_segs, pos_vias, neg_vias)


def _route_fallback_paired_legs(
    kernel: ClearanceKernel,
    pair: DiffPairSpec,
    pos_start: Point2D,
    neg_start: Point2D,
    pos_end: Point2D,
    neg_end: Point2D,
    *,
    start_layer: str,
    end_layer: str,
    max_vias: int,
    initial_vias: int,
    grid_step_mm: float,
    corridor_polygon: Optional[Polygon],
    corridor_margin_mm: float,
    allow_sharing: bool,
    present_factor: float,
    history_grid: Optional[Dict[str, Tuple[float, float, float, object]]],
) -> DiffPairRouteResult:
    """Fallback when pad polarity is inverted across rotated BGAs on the same layer.

    Routes P first, temporarily adds it to the kernel so N tracks beside it at exact
    ``Gap_diff = 0.180 mm`` without crossing or shorting, and enforces equal via counts.
    """
    config = kernel.config
    w_diff = config.diff_width(start_layer)

    # First try 0-via planar routing for both legs so diff via count stays identical (0 == 0)
    for via_budget in (0, max_vias):
        if via_budget < initial_vias:
            continue
        p_res = route_octilinear(
            kernel,
            pair.pos_net_id,
            pos_start,
            start_layer,
            pos_end,
            end_layer,
            copper_width_mm=w_diff,
            clearance_ref_width_mm=w_diff,
            max_vias=via_budget,
            initial_vias=initial_vias,
            grid_step_mm=grid_step_mm,
            corridor_polygon=corridor_polygon,
            corridor_margin_mm=corridor_margin_mm + 2.0,
            allow_sharing=allow_sharing,
            present_factor=present_factor,
            history_grid=history_grid,
            allow_neckdown=False,
        )
        if not p_res.success:
            continue

        # Temporarily place P so N maintains exact intra-pair Gap_diff clearance
        prev_p_segs = kernel.get_net_segments(pair.pos_net_id)
        prev_p_vias = kernel.get_net_vias(pair.pos_net_id)
        kernel.set_net_route(pair.pos_net_id, p_res.segments, p_res.vias)
        try:
            n_res = route_octilinear(
                kernel,
                pair.neg_net_id,
                neg_start,
                start_layer,
                neg_end,
                end_layer,
                copper_width_mm=w_diff,
                clearance_ref_width_mm=w_diff,
                max_vias=len(p_res.vias) + initial_vias,
                initial_vias=initial_vias,
                grid_step_mm=grid_step_mm,
                corridor_polygon=corridor_polygon,
                corridor_margin_mm=corridor_margin_mm + 2.0,
                allow_sharing=allow_sharing,
                present_factor=present_factor,
                history_grid=history_grid,
                allow_neckdown=False,
            )
        finally:
            if prev_p_segs or prev_p_vias:
                kernel.set_net_route(pair.pos_net_id, prev_p_segs, prev_p_vias)
            else:
                kernel.remove_net_route(pair.pos_net_id)

        if n_res.success and len(n_res.vias) == len(p_res.vias):
            if not _pair_has_self_violation(p_res.segments, n_res.segments, config):
                p_len = sum(s.length_mm for s in p_res.segments)
                n_len = sum(s.length_mm for s in n_res.segments)
                return DiffPairRouteResult(
                    pair_name=pair.name,
                    pos_net_id=pair.pos_net_id,
                    neg_net_id=pair.neg_net_id,
                    success=True,
                    pos_segments=p_res.segments,
                    neg_segments=n_res.segments,
                    pos_vias=p_res.vias,
                    neg_vias=n_res.vias,
                    centerline=p_res.waypoints,
                    pos_length_mm=round(p_len, 4),
                    neg_length_mm=round(n_len, 4),
                    skew_mm=round(abs(p_len - n_len), 4),
                    vias_per_leg=len(p_res.vias),
                )

    return DiffPairRouteResult(
        pair_name=pair.name,
        pos_net_id=pair.pos_net_id,
        neg_net_id=pair.neg_net_id,
        success=False,
    )


def route_diff_pair(
    kernel: ClearanceKernel,
    pair: DiffPairSpec,
    pos_start: Point2D,
    neg_start: Point2D,
    pos_end: Point2D,
    neg_end: Point2D,
    *,
    start_layer: str = "F.Cu",
    end_layer: str = "F.Cu",
    max_vias: Optional[int] = None,
    initial_vias: int = 0,
    grid_step_mm: float = 0.10,
    corridor_polygon: Optional[Polygon] = None,
    corridor_margin_mm: float = 3.5,
    allow_sharing: bool = False,
    present_factor: float = 1.0,
    history_grid: Optional[Dict[str, Tuple[float, float, float, object]]] = None,
    existing_pos_segs: Sequence[TraceSegment] = (),
    existing_neg_segs: Sequence[TraceSegment] = (),
) -> DiffPairRouteResult:
    """Route a 2-terminal coupled differential pair using centerline-first super-trace A*."""
    config = kernel.config
    w_diff = config.diff_width(start_layer)
    g_diff = config.diff_gap(start_layer)
    half_c2c = 0.5 * (w_diff + g_diff)
    w_super = 2.0 * w_diff + g_diff

    if max_vias is None:
        max_vias = config.max_vias_for_class(pair.signal_class.value)

    mid_start = Point2D(0.5 * (pos_start.x + neg_start.x), 0.5 * (pos_start.y + neg_start.y))
    mid_end = Point2D(0.5 * (pos_end.x + neg_end.x), 0.5 * (pos_end.y + neg_end.y))

    # Rank candidate breakout directions at launch & landing using forward obstacle probes
    launch_cands = _rank_breakout_directions(
        pos_start,
        neg_start,
        mid_end,
        kernel=kernel,
        layer=start_layer,
        pos_net_id=pair.pos_net_id,
        neg_net_id=pair.neg_net_id,
        half_c2c=half_c2c,
        width_mm=w_diff,
        w_super=w_super,
    )
    land_cands = _rank_breakout_directions(
        pos_end,
        neg_end,
        mid_start,
        kernel=kernel,
        layer=end_layer,
        pos_net_id=pair.pos_net_id,
        neg_net_id=pair.neg_net_id,
        half_c2c=half_c2c,
        width_mm=w_diff,
        w_super=w_super,
    )

    # Build polarity-compatible (launch_dir, land_out_dir) pairs (pos_side_launch == -pos_side_land)
    compat_pairs: List[Tuple[float, int, int, int]] = []
    for sc_s, d_s, side_s in launch_cands[:6]:
        for sc_e, d_e, side_e in land_cands[:6]:
            if side_s == -side_e and sc_s > -20.0 and sc_e > -20.0:
                compat_pairs.append((sc_s + sc_e, d_s, d_e, side_s))
    compat_pairs.sort(key=lambda item: item[0], reverse=True)

    lead_mm = max(0.25, 2.0 * half_c2c)
    for _, launch_dir, land_out_dir, pos_side in compat_pairs[:8]:
        launch_mid, p_launch_pts, n_launch_pts = _build_pad_breakout(
            pos_start, neg_start, launch_dir, pos_side, half_c2c, is_landing=False
        )
        land_mid, p_land_pts, n_land_pts = _build_pad_breakout(
            pos_end, neg_end, land_out_dir, -pos_side, half_c2c, is_landing=True
        )
        # Reject breakout immediately if launch/landing stubs cross already-routed tree legs
        if existing_pos_segs or existing_neg_segs:
            cand_p_ends = _polyline_to_segments(p_launch_pts, pair.pos_net_id, start_layer, w_diff) + _polyline_to_segments(p_land_pts, pair.pos_net_id, end_layer, w_diff)
            cand_n_ends = _polyline_to_segments(n_launch_pts, pair.neg_net_id, start_layer, w_diff) + _polyline_to_segments(n_land_pts, pair.neg_net_id, end_layer, w_diff)
            if _pair_has_self_violation(
                list(existing_pos_segs) + cand_p_ends,
                list(existing_neg_segs) + cand_n_ends,
                config,
            ):
                continue
        land_approach_dir = (land_out_dir + 4) & 7

        # Advance launch/landing by a short straight lead-in along launch_dir / land_out_dir
        # so the first and last centerline segments match the breakout orientation exactly
        # and expand_centerline_to_pair miters any initial/final 45-deg turn with zero pinch.
        l_ux, l_uy = _octilinear_unit(launch_dir)
        e_ux, e_uy = _octilinear_unit(land_out_dir)
        if launch_mid.distance_to(land_mid) > 3.0 * lead_mm:
            start_lead = Point2D(
                round(launch_mid.x + l_ux * lead_mm, 6),
                round(launch_mid.y + l_uy * lead_mm, 6),
            )
            end_lead = Point2D(
                round(land_mid.x + e_ux * lead_mm, 6),
                round(land_mid.y + e_uy * lead_mm, 6),
            )
            used_leads = True
        else:
            start_lead = launch_mid
            end_lead = land_mid
            used_leads = False

        res = route_octilinear(
            kernel,
            pair.pos_net_id,
            start_lead,
            start_layer,
            end_lead,
            end_layer,
            copper_width_mm=w_super,
            clearance_ref_width_mm=w_diff,
            max_vias=max_vias,
            initial_vias=initial_vias,
            grid_step_mm=grid_step_mm,
            corridor_polygon=corridor_polygon,
            corridor_margin_mm=corridor_margin_mm,
            start_dir=launch_dir,
            goal_dir=land_approach_dir,
            ignore_net_ids={pair.pos_net_id, pair.neg_net_id},
            allow_sharing=allow_sharing,
            present_factor=present_factor,
            history_grid=history_grid,
            allow_neckdown=False,
        )
        if not res.success or not res.segments:
            continue

        raw_center = list(res.segments)
        if used_leads:
            raw_center = (
                [TraceSegment(pair.pos_net_id, start_layer, launch_mid, start_lead, w_super)]
                + raw_center
                + [TraceSegment(pair.pos_net_id, end_layer, end_lead, land_mid, w_super)]
            )
        clean_center_segs = _remove_endpoint_reversals(
            raw_center, max_snap_mm=max(0.50, 2.0 * grid_step_mm)
        )
        if not clean_center_segs:
            continue

        p_trunk, n_trunk, p_vias, n_vias = expand_centerline_to_pair(
            clean_center_segs,
            res.vias,
            pos_net_id=pair.pos_net_id,
            neg_net_id=pair.neg_net_id,
            pos_side=pos_side,
            config=config,
        )

        p_segs = _polyline_to_segments(p_launch_pts, pair.pos_net_id, start_layer, w_diff)
        n_segs = _polyline_to_segments(n_launch_pts, pair.neg_net_id, start_layer, w_diff)

        if p_trunk:
            if p_launch_pts[-1].distance_to(p_trunk[0].start) > 1e-4:
                p_segs.append(
                    TraceSegment(
                        pair.pos_net_id, start_layer, p_launch_pts[-1], p_trunk[0].start, w_diff
                    )
                )
            p_segs.extend(p_trunk)
            if p_trunk[-1].end.distance_to(p_land_pts[0]) > 1e-4:
                p_segs.append(
                    TraceSegment(
                        pair.pos_net_id, end_layer, p_trunk[-1].end, p_land_pts[0], w_diff
                    )
                )
        if n_trunk:
            if n_launch_pts[-1].distance_to(n_trunk[0].start) > 1e-4:
                n_segs.append(
                    TraceSegment(
                        pair.neg_net_id, start_layer, n_launch_pts[-1], n_trunk[0].start, w_diff
                    )
                )
            n_segs.extend(n_trunk)
            if n_trunk[-1].end.distance_to(n_land_pts[0]) > 1e-4:
                n_segs.append(
                    TraceSegment(
                        pair.neg_net_id, end_layer, n_trunk[-1].end, n_land_pts[0], w_diff
                    )
                )

        p_segs.extend(_polyline_to_segments(p_land_pts, pair.pos_net_id, end_layer, w_diff))
        n_segs.extend(_polyline_to_segments(n_land_pts, pair.neg_net_id, end_layer, w_diff))

        if _pair_has_self_violation(
            list(existing_pos_segs) + p_segs,
            list(existing_neg_segs) + n_segs,
            config,
        ):
            continue

        p_len = sum(s.length_mm for s in p_segs)
        n_len = sum(s.length_mm for s in n_segs)
        return DiffPairRouteResult(
            pair_name=pair.name,
            pos_net_id=pair.pos_net_id,
            neg_net_id=pair.neg_net_id,
            success=True,
            pos_segments=p_segs,
            neg_segments=n_segs,
            pos_vias=p_vias,
            neg_vias=n_vias,
            centerline=res.waypoints,
            pos_length_mm=round(p_len, 4),
            neg_length_mm=round(n_len, 4),
            skew_mm=round(abs(p_len - n_len), 4),
            vias_per_leg=len(p_vias),
        )

    # Polarity-inverted BGA fallback: route paired legs cleanly with matched via count & Gap_diff
    return _route_fallback_paired_legs(
        kernel,
        pair,
        pos_start,
        neg_start,
        pos_end,
        neg_end,
        start_layer=start_layer,
        end_layer=end_layer,
        max_vias=max_vias,
        initial_vias=initial_vias,
        grid_step_mm=grid_step_mm,
        corridor_polygon=corridor_polygon,
        corridor_margin_mm=corridor_margin_mm,
        allow_sharing=allow_sharing,
        present_factor=present_factor,
        history_grid=history_grid,
    )


def route_diff_pair_tree(
    kernel: ClearanceKernel,
    pair: DiffPairSpec,
    pos_tree: TopologyTree,
    *,
    grid_step_mm: float = 0.10,
    corridor_polygon: Optional[Polygon] = None,
    allow_sharing: bool = False,
    present_factor: float = 1.0,
    history_grid: Optional[Dict[str, Tuple[float, float, float, object]]] = None,
) -> DiffPairRouteResult:
    """Route a multi-terminal differential pair (e.g. Fly-by or T-topology CK_P/N).

    Matches each footprint pad of ``pos_net_id`` to the paired ``neg_net_id`` pad on
    the same footprint and routes every tree edge sequentially while enforcing the
    shared ``<= max_vias`` budget symmetrically across both P and N legs.
    """
    board = kernel.board
    config = kernel.config
    max_vias = config.max_vias_for_class(pair.signal_class.value)

    neg_by_ref = {p.footprint_ref: p for p in board.get_pads_by_net(pair.neg_net_id)}
    pos_by_ref = {p.footprint_ref: p for p in board.get_pads_by_net(pair.pos_net_id)}

    children: Dict[str, List[TopologyEdge]] = {}
    for e in pos_tree.edges:
        children.setdefault(e.parent_id, []).append(e)

    # Infer canonical P->N unit orientation vector and pad spacing from footprint pad pairs
    orient_x, orient_y = 1.0, 0.0
    ref_pair_sep = config.diff_width() + config.diff_gap()
    for ref, ppad in pos_by_ref.items():
        npad = neg_by_ref.get(ref)
        if npad is not None:
            dx = npad.pos.x - ppad.pos.x
            dy = npad.pos.y - ppad.pos.y
            dlen = math.hypot(dx, dy)
            if dlen > 1e-6:
                orient_x, orient_y = dx / dlen, dy / dlen
                ref_pair_sep = max(ref_pair_sep, min(dlen, 1.0))
                break

    # Collapse short Fly-by / Multidrop tap nodes on differential pairs directly to their
    # DRAM pad pair (zero-stub coupled fly-by is physically superior for CK_P/N and avoids
    # unroutable sub-millimeter differential tee stubs next to pads).
    tap_collapse: Dict[str, str] = {}
    for nid, nd in pos_tree.nodes.items():
        if nd.kind != "steiner_branch":
            continue
        for e in children.get(nid, []):
            cnd = pos_tree.nodes[e.child_id]
            if (
                cnd.kind == "dram_pin"
                and cnd.footprint_ref in pos_by_ref
                and cnd.footprint_ref in neg_by_ref
                and nd.pos.distance_to(cnd.pos) <= 2.5
            ):
                tap_collapse[nid] = cnd.node_id
                break

    eff_children: Dict[str, List[TopologyEdge]] = {}
    for e in pos_tree.edges:
        p_id = tap_collapse.get(e.parent_id, e.parent_id)
        c_id = tap_collapse.get(e.child_id, e.child_id)
        if p_id == c_id:
            continue
        eff_children.setdefault(p_id, []).append(
            TopologyEdge(
                parent_id=p_id,
                child_id=c_id,
                max_stub_mm=e.max_stub_mm,
                balance_group_id=e.balance_group_id,
                layer_hint=e.layer_hint,
            )
        )
    eff_root = tap_collapse.get(pos_tree.root_id, pos_tree.root_id)

    node_pair_pts: Dict[str, Tuple[Point2D, Optional[Point2D]]] = {}
    for nid, nd in pos_tree.nodes.items():
        if nid in tap_collapse:
            continue
        if nd.footprint_ref and nd.footprint_ref in pos_by_ref:
            pp = pos_by_ref[nd.footprint_ref].pos
            np_pad = neg_by_ref.get(nd.footprint_ref)
            node_pair_pts[nid] = (pp, np_pad.pos if np_pad is not None else None)
        else:
            # Space virtual T-split / Star-hub P & N using the pad-pair separation
            # so coupled breakouts and fallback routing never self-collide on coarse grids
            h = 0.5 * ref_pair_sep
            node_pair_pts[nid] = (
                Point2D(round(nd.pos.x - h * orient_x, 4), round(nd.pos.y - h * orient_y, 4)),
                Point2D(round(nd.pos.x + h * orient_x, 4), round(nd.pos.y + h * orient_y, 4)),
            )

    all_pos_segs: List[TraceSegment] = []
    all_neg_segs: List[TraceSegment] = []
    all_pos_vias: List[Via] = []
    all_neg_vias: List[Via] = []
    all_centerline: List[Tuple[Point2D, str]] = []
    vias_used = 0

    queue = deque([eff_root])
    while queue:
        u_id = queue.popleft()
        u_node = pos_tree.nodes[u_id]
        u_pos, u_neg = node_pair_pts[u_id]
        out_edges = eff_children.get(u_id, [])
        is_branch_split = u_node.kind == "steiner_branch" and len(out_edges) >= 2
        alt_layer = (
            kernel.signal_layers[1]
            if len(kernel.signal_layers) >= 2
            else kernel.signal_layers[0]
        )

        for e_idx, edge in enumerate(out_edges):
            v_id = edge.child_id
            v_pos, v_neg = node_pair_pts[v_id]

            if u_neg is not None and v_neg is not None:
                # For a 3-way differential branch (T-topology / Star), two 2-wire pairs
                # cannot split planarly on one layer without crossing (Jordan curve theorem).
                # Route branch 0 on F.Cu and drop branch >=1 via a symmetric via pair at the
                # split node to B.Cu (returning to F.Cu at the DRAM pad => exactly 2 vias/leg).
                use_split_via = (
                    is_branch_split
                    and e_idx >= 1
                    and alt_layer != "F.Cu"
                    and vias_used + 2 <= max_vias
                )
                branch_start_lyr = alt_layer if use_split_via else "F.Cu"
                branch_init_vias = vias_used + (1 if use_split_via else 0)

                leg = route_diff_pair(
                    kernel,
                    pair,
                    u_pos,
                    u_neg,
                    v_pos,
                    v_neg,
                    start_layer=branch_start_lyr,
                    end_layer="F.Cu",
                    max_vias=max_vias,
                    initial_vias=branch_init_vias,
                    grid_step_mm=grid_step_mm,
                    corridor_polygon=corridor_polygon,
                    allow_sharing=allow_sharing,
                    present_factor=present_factor,
                    history_grid=history_grid,
                    existing_pos_segs=all_pos_segs,
                    existing_neg_segs=all_neg_segs,
                )
                if not leg.success and use_split_via:
                    # Retry without split via if planar routing happens to succeed
                    use_split_via = False
                    leg = route_diff_pair(
                        kernel,
                        pair,
                        u_pos,
                        u_neg,
                        v_pos,
                        v_neg,
                        start_layer="F.Cu",
                        end_layer="F.Cu",
                        max_vias=max_vias,
                        initial_vias=vias_used,
                        grid_step_mm=grid_step_mm,
                        corridor_polygon=corridor_polygon,
                        allow_sharing=allow_sharing,
                        present_factor=present_factor,
                        history_grid=history_grid,
                        existing_pos_segs=all_pos_segs,
                        existing_neg_segs=all_neg_segs,
                    )
                if not leg.success:
                    return DiffPairRouteResult(
                        pair_name=pair.name,
                        pos_net_id=pair.pos_net_id,
                        neg_net_id=pair.neg_net_id,
                        success=False,
                    )
                if use_split_via:
                    vp = config.via_rules.signal_via.pad_mm
                    vd = config.via_rules.signal_via.drill_mm
                    all_pos_vias.append(
                        Via(pair.pos_net_id, u_pos, vp, vd, ("F.Cu", alt_layer), role="signal")
                    )
                    all_neg_vias.append(
                        Via(pair.neg_net_id, u_neg, vp, vd, ("F.Cu", alt_layer), role="signal")
                    )
                    vias_used += 1
                all_pos_segs.extend(leg.pos_segments)
                all_neg_segs.extend(leg.neg_segments)
                all_pos_vias.extend(leg.pos_vias)
                all_neg_vias.extend(leg.neg_vias)
                all_centerline.extend(leg.centerline)
                vias_used += leg.vias_per_leg
            else:
                leg_se = route_octilinear(
                    kernel,
                    pair.pos_net_id,
                    u_pos,
                    "F.Cu",
                    v_pos,
                    "F.Cu",
                    copper_width_mm=config.diff_width(),
                    clearance_ref_width_mm=config.diff_width(),
                    max_vias=max_vias,
                    initial_vias=vias_used,
                    grid_step_mm=grid_step_mm,
                    corridor_polygon=corridor_polygon,
                    ignore_net_ids={pair.pos_net_id, pair.neg_net_id},
                    allow_sharing=allow_sharing,
                    present_factor=present_factor,
                    history_grid=history_grid,
                    allow_neckdown=False,
                )
                if not leg_se.success:
                    return DiffPairRouteResult(
                        pair_name=pair.name,
                        pos_net_id=pair.pos_net_id,
                        neg_net_id=pair.neg_net_id,
                        success=False,
                    )
                all_pos_segs.extend(leg_se.segments)
                all_pos_vias.extend(leg_se.vias)
                vias_used += len(leg_se.vias)

            queue.append(v_id)

    p_len = sum(s.length_mm for s in all_pos_segs)
    n_len = sum(s.length_mm for s in all_neg_segs)
    return DiffPairRouteResult(
        pair_name=pair.name,
        pos_net_id=pair.pos_net_id,
        neg_net_id=pair.neg_net_id,
        success=True,
        pos_segments=all_pos_segs,
        neg_segments=all_neg_segs,
        pos_vias=all_pos_vias,
        neg_vias=all_neg_vias,
        centerline=all_centerline,
        pos_length_mm=round(p_len, 4),
        neg_length_mm=round(n_len, 4),
        skew_mm=round(abs(p_len - n_len), 4),
        vias_per_leg=len(all_pos_vias),
    )
