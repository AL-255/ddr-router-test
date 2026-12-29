"""8-direction 45-degree octilinear A* detailed router with >= 135-deg bend enforcement."""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
from shapely.geometry import Polygon

from ..config.schema import RouterConfig
from ..model.geometry import Point2D, TraceSegment, Via
from .clearance_kernel import ClearanceKernel

# 8 octilinear directions in counter-clockwise screen order (+X right, +Y down)
OCTILINEAR_DIRS: Tuple[Tuple[int, int], ...] = (
    (1, 0),    # 0: E
    (1, 1),    # 1: SE
    (0, 1),    # 2: S
    (-1, 1),   # 3: SW
    (-1, 0),   # 4: W
    (-1, -1),  # 5: NW
    (0, -1),   # 6: N
    (1, -1),   # 7: NE
)
_SQRT2 = math.sqrt(2.0)
_STEP_LEN = tuple(_SQRT2 if (dx != 0 and dy != 0) else 1.0 for dx, dy in OCTILINEAR_DIRS)
_ANY_DIR = 8  # Unconstrained starting / post-via direction sentinel


@dataclass
class OctilinearRouteResult:
    """Result of a single 2-point octilinear A* routing call."""

    success: bool
    segments: List[TraceSegment] = field(default_factory=list)
    vias: List[Via] = field(default_factory=list)
    waypoints: List[Tuple[Point2D, str]] = field(default_factory=list)
    vias_used: int = 0
    length_mm: float = 0.0
    used_negotiated_sharing: bool = False


def check_octilinear_bends(
    segments: Sequence[TraceSegment],
    min_interior_deg: float = 134.5,
) -> List[Tuple[Point2D, float]]:
    """Verify every consecutive same-layer vertex has interior angle >= 135 deg.

    Returns a list of ``(vertex, interior_angle_deg)`` violations (empty if all pass).
    """
    violations: List[Tuple[Point2D, float]] = []
    for s0, s1 in zip(segments[:-1], segments[1:]):
        if s0.layer != s1.layer:
            continue
        if s0.end.distance_to(s1.start) > 1e-3:
            continue
        v0x = s0.start.x - s0.end.x
        v0y = s0.start.y - s0.end.y
        v1x = s1.end.x - s1.start.x
        v1y = s1.end.y - s1.start.y
        l0 = math.hypot(v0x, v0y)
        l1 = math.hypot(v1x, v1y)
        if l0 < 1e-6 or l1 < 1e-6:
            continue
        cos_ang = max(-1.0, min(1.0, (v0x * v1x + v0y * v1y) / (l0 * l1)))
        ang = math.degrees(math.acos(cos_ang))
        if ang < min_interior_deg:
            violations.append((s0.end, round(ang, 3)))
    return violations


def _rasterize_circle(
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    cx: float,
    cy: float,
    radius: float,
    x0: float,
    y0: float,
    step: float,
    nx: int,
    ny: int,
) -> Optional[Tuple[slice, slice, np.ndarray]]:
    ix0 = max(0, int(math.floor((cx - radius - x0) / step)))
    ix1 = min(nx - 1, int(math.ceil((cx + radius - x0) / step)))
    iy0 = max(0, int(math.floor((cy - radius - y0) / step)))
    iy1 = min(ny - 1, int(math.ceil((cy + radius - y0) / step)))
    if ix0 > ix1 or iy0 > iy1:
        return None
    xs = grid_x[ix0 : ix1 + 1][None, :]
    ys = grid_y[iy0 : iy1 + 1][:, None]
    mask = ((xs - cx) ** 2 + (ys - cy) ** 2) < (radius * radius)
    return (slice(iy0, iy1 + 1), slice(ix0, ix1 + 1), mask)


def _rasterize_segment(
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    p0: Point2D,
    p1: Point2D,
    radius: float,
    x0: float,
    y0: float,
    step: float,
    nx: int,
    ny: int,
) -> Optional[Tuple[slice, slice, np.ndarray]]:
    min_x = min(p0.x, p1.x) - radius
    max_x = max(p0.x, p1.x) + radius
    min_y = min(p0.y, p1.y) - radius
    max_y = max(p0.y, p1.y) + radius
    ix0 = max(0, int(math.floor((min_x - x0) / step)))
    ix1 = min(nx - 1, int(math.ceil((max_x - x0) / step)))
    iy0 = max(0, int(math.floor((min_y - y0) / step)))
    iy1 = min(ny - 1, int(math.ceil((max_y - y0) / step)))
    if ix0 > ix1 or iy0 > iy1:
        return None

    xs = grid_x[ix0 : ix1 + 1][None, :]
    ys = grid_y[iy0 : iy1 + 1][:, None]
    dx = p1.x - p0.x
    dy = p1.y - p0.y
    len2 = dx * dx + dy * dy
    if len2 < 1e-12:
        d2 = (xs - p0.x) ** 2 + (ys - p0.y) ** 2
    else:
        t = np.clip(((xs - p0.x) * dx + (ys - p0.y) * dy) / len2, 0.0, 1.0)
        px = p0.x + t * dx
        py = p0.y + t * dy
        d2 = (xs - px) ** 2 + (ys - py) ** 2
    return (slice(iy0, iy1 + 1), slice(ix0, ix1 + 1), d2 < (radius * radius))


def _octilinear_snap_segments(
    p_from: Point2D,
    p_to: Point2D,
    prev_dir: int,
) -> List[Point2D]:
    """Connect ``p_from`` to nearby ``p_to`` using at most two octilinear segments (>=135 deg)."""
    dx = p_to.x - p_from.x
    dy = p_to.y - p_from.y
    if math.hypot(dx, dy) < 1e-5:
        return []
    adx = abs(dx)
    ady = abs(dy)
    if adx < 1e-5 or ady < 1e-5 or abs(adx - ady) < 1e-5:
        return [p_to]

    m = min(adx, ady)
    sx = 1.0 if dx > 0 else -1.0
    sy = 1.0 if dy > 0 else -1.0

    # Option A: diagonal first, then axial
    mid_diag_first = Point2D(p_from.x + sx * m, p_from.y + sy * m)
    # Option B: axial first, then diagonal
    if adx > ady:
        mid_ax_first = Point2D(p_from.x + sx * (adx - m), p_from.y)
    else:
        mid_ax_first = Point2D(p_from.x, p_from.y + sy * (ady - m))

    if prev_dir == _ANY_DIR:
        return [mid_diag_first, p_to]

    pdx, pdy = OCTILINEAR_DIRS[prev_dir]
    plen = math.hypot(pdx, pdy)

    def _first_cos(mid: Point2D) -> float:
        vx, vy = mid.x - p_from.x, mid.y - p_from.y
        vlen = math.hypot(vx, vy)
        if vlen < 1e-9:
            return 1.0
        return (pdx * vx + pdy * vy) / (plen * vlen)

    if _first_cos(mid_ax_first) >= _first_cos(mid_diag_first):
        return [mid_ax_first, p_to]
    return [mid_diag_first, p_to]


def _simplify_layer_points(
    points: Sequence[Point2D],
    net_id: int,
    layer: str,
    width_mm: float,
    kernel: ClearanceKernel,
    *,
    allow_neckdown: bool = True,
    ignore_net_ids: Iterable[int] = (),
) -> List[TraceSegment]:
    """Merge collinear consecutive points and emit clean TraceSegments."""
    if len(points) < 2:
        return []
    merged: List[Point2D] = [points[0]]
    for pt in points[1:]:
        if pt.distance_to(merged[-1]) < 1e-5:
            continue
        if len(merged) >= 2:
            a, b, c = merged[-2], merged[-1], pt
            v0x, v0y = b.x - a.x, b.y - a.y
            v1x, v1y = c.x - b.x, c.y - b.y
            l0 = math.hypot(v0x, v0y)
            l1 = math.hypot(v1x, v1y)
            if l0 > 1e-9 and l1 > 1e-9:
                cross = abs(v0x * v1y - v0y * v1x) / (l0 * l1)
                dot = (v0x * v1x + v0y * v1y) / (l0 * l1)
                if cross < 1e-4 and dot > 0.999:
                    merged[-1] = pt
                    continue
        merged.append(pt)

    segments: List[TraceSegment] = []
    neck_w = kernel.config.impedance.neckdown.width_mm
    neck_enabled = allow_neckdown and kernel.config.impedance.neckdown.enabled
    for a, b in zip(merged[:-1], merged[1:]):
        if a.distance_to(b) < 1e-5:
            continue
        seg_w = width_mm
        is_neck = False
        # Only neck down inside a BGA collar when nominal impedance width actually
        # fails clearance (preserves 50-ohm impedance and stays within neckdown length budget)
        p_start = Point2D(round(a.x, 5), round(a.y, 5))
        p_end = Point2D(round(b.x, 5), round(b.y, 5))
        if (
            neck_enabled
            and width_mm > neck_w + 1e-6
            and kernel.segment_in_neckdown_collar(a, b)
        ):
            nom_seg = TraceSegment(
                net_id=net_id,
                layer=layer,
                start=p_start,
                end=p_end,
                width_mm=width_mm,
            )
            if not kernel.check_segment(nom_seg, ignore_net_ids=ignore_net_ids).ok:
                seg_w = neck_w
                is_neck = True
        segments.append(
            TraceSegment(
                net_id=net_id,
                layer=layer,
                start=p_start,
                end=p_end,
                width_mm=seg_w,
                is_neckdown=is_neck,
            )
        )
    return segments


def route_octilinear(
    kernel: ClearanceKernel,
    net_id: int,
    start_pt: Point2D,
    start_layer: str,
    goal_pt: Point2D,
    goal_layer: str,
    *,
    copper_width_mm: Optional[float] = None,
    clearance_ref_width_mm: Optional[float] = None,
    max_vias: Optional[int] = None,
    initial_vias: int = 0,
    grid_step_mm: float = 0.10,
    corridor_polygon: Optional[Polygon] = None,
    corridor_margin_mm: float = 3.0,
    corridor_guide_penalty: float = 0.35,
    bend_penalty_mm: float = 0.12,
    via_penalty_mm: float = 4.5,
    start_dir: int = _ANY_DIR,
    goal_dir: int = _ANY_DIR,
    ignore_net_ids: Iterable[int] = (),
    allow_sharing: bool = False,
    present_factor: float = 1.0,
    history_grid: Optional[Dict[str, Tuple[float, float, float, np.ndarray]]] = None,
    heuristic_weight: float = 1.05,
    max_expansions: int = 160000,
    allow_neckdown: bool = True,
) -> OctilinearRouteResult:
    """Route a 45-deg octilinear path between two points with >= 135 deg bends and <= max_vias.

    Supports both strict collision-free routing (``allow_sharing=False``) and PathFinder
    negotiated-congestion routing (``allow_sharing=True``) with historical & present penalties.
    """
    config: RouterConfig = kernel.config
    layers = kernel.signal_layers
    if start_layer not in layers or goal_layer not in layers:
        return OctilinearRouteResult(success=False)

    spec = kernel.board.ddr_groups.get(net_id)
    if max_vias is None:
        max_vias = config.max_vias_for_class(spec.signal_class.value)
    if initial_vias > max_vias:
        return OctilinearRouteResult(success=False)

    trace_w = (
        float(copper_width_mm)
        if copper_width_mm is not None
        else kernel.nominal_width_mm(net_id, start_layer)
    )
    clr_ref_w = (
        float(clearance_ref_width_mm)
        if clearance_ref_width_mm is not None
        else kernel.nominal_width_mm(net_id, start_layer)
    )
    via_cfg = config.via_rules.signal_via
    ignored = set(ignore_net_ids)
    ignored.add(net_id)

    # Determine search bounding box
    if corridor_polygon is not None and not corridor_polygon.is_empty:
        cmin_x, cmin_y, cmax_x, cmax_y = corridor_polygon.bounds
        min_x = min(cmin_x, start_pt.x, goal_pt.x) - corridor_margin_mm
        min_y = min(cmin_y, start_pt.y, goal_pt.y) - corridor_margin_mm
        max_x = max(cmax_x, start_pt.x, goal_pt.x) + corridor_margin_mm
        max_y = max(cmax_y, start_pt.y, goal_pt.y) + corridor_margin_mm
    else:
        min_x = min(start_pt.x, goal_pt.x) - max(corridor_margin_mm, 5.0)
        min_y = min(start_pt.y, goal_pt.y) - max(corridor_margin_mm, 5.0)
        max_x = max(start_pt.x, goal_pt.x) + max(corridor_margin_mm, 5.0)
        max_y = max(start_pt.y, goal_pt.y) + max(corridor_margin_mm, 5.0)

    if kernel.board.outline is not None:
        bmin_x, bmin_y, bmax_x, bmax_y = kernel.board.outline.bounds
        margin = config.manufacturing.board_edge_clearance_mm
        min_x = max(min_x, bmin_x + margin)
        min_y = max(min_y, bmin_y + margin)
        max_x = min(max_x, bmax_x - margin)
        max_y = min(max_y, bmax_y - margin)

    # Anchor grid origin so start_pt lands on an exact integer grid vertex
    step = float(grid_step_mm)
    kx = int(math.ceil((start_pt.x - min_x) / step))
    ky = int(math.ceil((start_pt.y - min_y) / step))
    x0 = start_pt.x - kx * step
    y0 = start_pt.y - ky * step
    nx = max(3, int(math.ceil((max_x - x0) / step)) + 1)
    ny = max(3, int(math.ceil((max_y - y0) / step)) + 1)

    sx, sy = kx, ky
    gx_t = int(round((goal_pt.x - x0) / step))
    gy_t = int(round((goal_pt.y - y0) / step))
    if not (0 <= sx < nx and 0 <= sy < ny and 0 <= gx_t < nx and 0 <= gy_t < ny):
        return OctilinearRouteResult(success=False)

    grid_x = x0 + np.arange(nx, dtype=float) * step
    grid_y = y0 + np.arange(ny, dtype=float) * step
    num_layers = len(layers)

    hard_blocked = np.zeros((num_layers, ny, nx), dtype=bool)
    soft_cost = np.zeros((num_layers, ny, nx), dtype=float)
    via_blocked = np.zeros((ny, nx), dtype=bool)
    plane_domain = np.zeros((num_layers, ny, nx), dtype=np.int16)

    # Precompute BGA neckdown collar mask on the local grid
    in_collar = np.zeros((ny, nx), dtype=bool)
    if kernel.board.bgas:
        for bga in kernel.board.bgas.values():
            cmin_x, cmin_y, cmax_x, cmax_y = bga.neckdown_collar.bounds
            ix0 = max(0, int(math.floor((cmin_x - x0) / step)))
            ix1 = min(nx - 1, int(math.ceil((cmax_x - x0) / step)))
            iy0 = max(0, int(math.floor((cmin_y - y0) / step)))
            iy1 = min(ny - 1, int(math.ceil((cmax_y - y0) / step)))
            if ix0 <= ix1 and iy0 <= iy1:
                in_collar[iy0 : iy1 + 1, ix0 : ix1 + 1] = True

    # 1. Board outline & L2/L3 reference plane domains
    if kernel._safe_outline is not None:
        omin_x, omin_y, omax_x, omax_y = kernel._safe_outline.bounds
        edge_pad = trace_w * 0.5
        out_x = (grid_x < omin_x + edge_pad) | (grid_x > omax_x - edge_pad)
        out_y = (grid_y < omin_y + edge_pad) | (grid_y > omax_y - edge_pad)
        out_mask = out_y[:, None] | out_x[None, :]
        hard_blocked[:, out_mask] = True
        via_blocked[out_mask] = True

    forbid_splits = config.via_rules.return_path.forbid_plane_split_crossing
    for lyr_idx, lyr_name in enumerate(layers):
        domains = kernel._plane_domains.get(lyr_name, [])
        if not domains or not forbid_splits:
            continue
        plane_domain[lyr_idx, :, :] = -1
        for dom_idx, (_, dom) in enumerate(domains):
            # Fast rectangular check when zone is a rectangle; fallback to bbox + covers
            dmin_x, dmin_y, dmax_x, dmax_y = dom.bounds
            erode = 0.04
            x_ok = (grid_x >= dmin_x + erode) & (grid_x <= dmax_x - erode)
            y_ok = (grid_y >= dmin_y + erode) & (grid_y <= dmax_y - erode)
            rect_mask = y_ok[:, None] & x_ok[None, :]
            if abs(dom.area - (dmax_x - dmin_x) * (dmax_y - dmin_y)) < 1.0:
                plane_domain[lyr_idx, rect_mask] = dom_idx
            else:
                from shapely import contains_xy

                ys_idx, xs_idx = np.where(rect_mask)
                if len(xs_idx) > 0:
                    inside = contains_xy(dom.buffer(-erode), grid_x[xs_idx], grid_y[ys_idx])
                    plane_domain[lyr_idx, ys_idx[inside], xs_idx[inside]] = dom_idx

        void_mask = (plane_domain[lyr_idx] < 0) & (~in_collar)
        hard_blocked[lyr_idx, void_mask] = True
        if lyr_name == "B.Cu":
            via_blocked[plane_domain[lyr_idx] < 0] = True

    # 2. Rasterize static pads (hard obstacles on their copper layers + via blocks)
    pad_clr_outer = kernel.drc_pad_via_clearance_mm + 0.015
    pad_clr_neck = config.impedance.neckdown.clearance_mm + 0.015
    via_r = via_cfg.pad_mm * 0.5

    own_pads = kernel.board.get_pads_by_net(net_id)
    neck_w_eff = (
        min(trace_w, config.impedance.neckdown.width_mm)
        if (allow_neckdown and config.impedance.neckdown.enabled)
        else trace_w
    )
    for lyr_idx, lyr_name in enumerate(layers):
        for pad in kernel.static_pads_by_layer.get(lyr_name, ()):
            if pad.net_id in ignored:
                continue
            pr = max(pad.size_mm) * 0.5
            pad_in_neck = kernel.is_in_neckdown_collar(pad.pos)
            clr = pad_clr_neck if pad_in_neck else pad_clr_outer
            if (
                not pad_in_neck
                and spec.signal_class.is_ddr_high_speed
                and spec.diff_partner_net_id != pad.net_id
            ):
                spec_b = kernel.board.ddr_groups.get(pad.net_id)
                if spec_b.signal_class.is_ddr_high_speed:
                    near_own = any(
                        p.footprint_ref == pad.footprint_ref
                        and p.pos.distance_to(pad.pos) < 2.5
                        for p in own_pads
                    )
                    if not near_own:
                        kw_req = config.required_e2e_clearance_mm(
                            spec.signal_class.value,
                            spec.group_id,
                            clr_ref_w,
                            spec_b.signal_class.value,
                            spec_b.group_id,
                            kernel.nominal_width_mm(pad.net_id, lyr_name),
                            is_diff_partner=False,
                            in_neckdown=False,
                            layer=lyr_name,
                        )
                        clr = max(clr, kw_req + 0.015)
            pad_trace_w = neck_w_eff if pad_in_neck else trace_w
            r_trace = pr + pad_trace_w * 0.5 + clr
            res = _rasterize_circle(grid_x, grid_y, pad.pos.x, pad.pos.y, r_trace, x0, y0, step, nx, ny)
            if res is not None:
                sy_sl, sx_sl, mask = res
                hard_blocked[lyr_idx, sy_sl, sx_sl] |= mask
            r_via = pr + via_r + clr
            vres = _rasterize_circle(grid_x, grid_y, pad.pos.x, pad.pos.y, r_via, x0, y0, step, nx, ny)
            if vres is not None:
                sy_sl, sx_sl, mask = vres
                via_blocked[sy_sl, sx_sl] |= mask

        # Static non-routed copper segments (including BGA escape copper; collar-aware)
        for seg in kernel.static_segments_by_layer.get(lyr_name, ()):
            if seg.net_id in ignored:
                continue
            req_outer = kernel.required_clearance_mm(
                net_id, clr_ref_w, seg.net_id, seg.width_mm, in_neckdown=False, layer=lyr_name
            )
            req_neck = kernel.required_clearance_mm(
                net_id, clr_ref_w, seg.net_id, seg.width_mm, in_neckdown=True, layer=lyr_name
            )
            r_outer = trace_w * 0.5 + seg.width_mm * 0.5 + req_outer + 0.015
            r_neck = neck_w_eff * 0.5 + seg.width_mm * 0.5 + req_neck + 0.015
            res_outer = _rasterize_segment(
                grid_x, grid_y, seg.start, seg.end, r_outer, x0, y0, step, nx, ny
            )
            if res_outer is not None:
                sy_sl, sx_sl, mask_outer = res_outer
                local_collar = in_collar[sy_sl, sx_sl]
                if np.any(local_collar):
                    eff_mask = mask_outer & (~local_collar)
                    res_neck = _rasterize_segment(
                        grid_x, grid_y, seg.start, seg.end, r_neck, x0, y0, step, nx, ny
                    )
                    if res_neck is not None:
                        ny_sl, nx_sl, mask_neck = res_neck
                        hard_blocked[lyr_idx, ny_sl, nx_sl] |= mask_neck & in_collar[ny_sl, nx_sl]
                    hard_blocked[lyr_idx, sy_sl, sx_sl] |= eff_mask
                else:
                    hard_blocked[lyr_idx, sy_sl, sx_sl] |= mask_outer
            r_vseg = via_r + seg.width_mm * 0.5 + pad_clr_outer
            vres = _rasterize_segment(grid_x, grid_y, seg.start, seg.end, r_vseg, x0, y0, step, nx, ny)
            if vres is not None:
                sy_sl, sx_sl, mask = vres
                via_blocked[sy_sl, sx_sl] |= mask

    # Static non-routed vias
    for v in kernel.static_vias:
        if v.net_id in ignored:
            continue
        clr = pad_clr_neck if kernel.is_in_neckdown_collar(v.pos) else pad_clr_outer
        r_tv = v.pad_mm * 0.5 + trace_w * 0.5 + clr
        r_vv = v.pad_mm * 0.5 + via_r + clr
        res = _rasterize_circle(grid_x, grid_y, v.pos.x, v.pos.y, r_tv, x0, y0, step, nx, ny)
        if res is not None:
            sy_sl, sx_sl, mask = res
            hard_blocked[:, sy_sl, sx_sl] |= mask
        vres = _rasterize_circle(grid_x, grid_y, v.pos.x, v.pos.y, r_vv, x0, y0, step, nx, ny)
        if vres is not None:
            sy_sl, sx_sl, mask = vres
            via_blocked[sy_sl, sx_sl] |= mask

    # 3. Rasterize dynamic routed DDR segments and vias (strict or negotiated sharing)
    short_pen = 35.0 * present_factor
    spacing_pen = 8.0 * present_factor
    min_drc = config.manufacturing.min_clearance_mm

    for other_nid, segs in kernel._net_segments.items():
        if other_nid in ignored or not segs:
            continue
        for seg in segs:
            if seg.layer not in layers:
                continue
            lyr_idx = layers.index(seg.layer)
            req_outer = kernel.required_clearance_mm(
                net_id, clr_ref_w, other_nid, seg.width_mm, in_neckdown=False, layer=seg.layer
            )
            req_neck = kernel.required_clearance_mm(
                net_id, clr_ref_w, other_nid, seg.width_mm, in_neckdown=True, layer=seg.layer
            )
            r_outer = trace_w * 0.5 + seg.width_mm * 0.5 + req_outer + 0.015
            r_neck = neck_w_eff * 0.5 + seg.width_mm * 0.5 + req_neck + 0.015
            r_short = neck_w_eff * 0.5 + seg.width_mm * 0.5 + min_drc + 0.01

            res_outer = _rasterize_segment(
                grid_x, grid_y, seg.start, seg.end, r_outer, x0, y0, step, nx, ny
            )
            if res_outer is not None:
                sy_sl, sx_sl, mask_outer = res_outer
                local_collar = in_collar[sy_sl, sx_sl]
                if not allow_sharing:
                    if np.any(local_collar):
                        # Use tighter neckdown clearance inside BGA collars
                        res_neck = _rasterize_segment(
                            grid_x, grid_y, seg.start, seg.end, r_neck, x0, y0, step, nx, ny
                        )
                        eff_mask = mask_outer & (~local_collar)
                        if res_neck is not None:
                            # Align slices carefully
                            ny_sl, nx_sl, mask_neck = res_neck
                            hard_blocked[lyr_idx, ny_sl, nx_sl] |= mask_neck & in_collar[ny_sl, nx_sl]
                        hard_blocked[lyr_idx, sy_sl, sx_sl] |= eff_mask
                    else:
                        hard_blocked[lyr_idx, sy_sl, sx_sl] |= mask_outer
                else:
                    soft_cost[lyr_idx, sy_sl, sx_sl] += np.where(
                        mask_outer & (~local_collar), spacing_pen, 0.0
                    )
                    res_short = _rasterize_segment(
                        grid_x, grid_y, seg.start, seg.end, r_short, x0, y0, step, nx, ny
                    )
                    if res_short is not None:
                        ssy, ssx, mshort = res_short
                        soft_cost[lyr_idx, ssy, ssx] += np.where(mshort, short_pen, 0.0)

            # Dynamic segment also blocks via placement on that layer
            r_vseg = via_r + seg.width_mm * 0.5 + pad_clr_outer
            vres = _rasterize_segment(
                grid_x, grid_y, seg.start, seg.end, r_vseg, x0, y0, step, nx, ny
            )
            if vres is not None:
                sy_sl, sx_sl, mask = vres
                if not allow_sharing:
                    via_blocked[sy_sl, sx_sl] |= mask

    for other_nid, vias in kernel._net_vias.items():
        if other_nid in ignored or not vias:
            continue
        for v in vias:
            clr = pad_clr_neck if kernel.is_in_neckdown_collar(v.pos) else pad_clr_outer
            r_tv = v.pad_mm * 0.5 + trace_w * 0.5 + clr
            r_vv = v.pad_mm * 0.5 + via_r + clr
            res = _rasterize_circle(grid_x, grid_y, v.pos.x, v.pos.y, r_tv, x0, y0, step, nx, ny)
            if res is not None:
                sy_sl, sx_sl, mask = res
                if not allow_sharing:
                    hard_blocked[:, sy_sl, sx_sl] |= mask
                else:
                    soft_cost[:, sy_sl, sx_sl] += np.where(mask, short_pen, 0.0)
            vres = _rasterize_circle(grid_x, grid_y, v.pos.x, v.pos.y, r_vv, x0, y0, step, nx, ny)
            if vres is not None:
                sy_sl, sx_sl, mask = vres
                via_blocked[sy_sl, sx_sl] |= mask

    # 4. Add PathFinder historical congestion penalties if provided
    if history_grid:
        for lyr_idx, lyr_name in enumerate(layers):
            h_entry = history_grid.get(lyr_name)
            if h_entry is None:
                continue
            hx0, hy0, hstep, harr = h_entry
            hny, hnx = harr.shape
            hix = np.clip(np.floor((grid_x - hx0) / hstep).astype(int), 0, hnx - 1)
            hiy = np.clip(np.floor((grid_y - hy0) / hstep).astype(int), 0, hny - 1)
            soft_cost[lyr_idx] += harr[np.ix_(hiy, hix)]

    # 5. Soft corridor guidance penalty outside global corridor polygon
    if corridor_polygon is not None and not corridor_polygon.is_empty and corridor_guide_penalty > 0:
        cmin_x, cmin_y, cmax_x, cmax_y = corridor_polygon.bounds
        out_corr = (
            (grid_x[None, :] < cmin_x)
            | (grid_x[None, :] > cmax_x)
            | (grid_y[:, None] < cmin_y)
            | (grid_y[:, None] > cmax_y)
        )
        soft_cost[:, out_corr] += corridor_guide_penalty * step

    # Ensure start & goal vertices themselves are unblocked (so trace can touch its own pad)
    s_lyr = layers.index(start_layer)
    t_lyr = layers.index(goal_layer)
    hard_blocked[s_lyr, sy, sx] = False
    hard_blocked[t_lyr, gy_t, gx_t] = False

    # 6. Augmented state-space octilinear A*: state = (gx, gy, lyr, dir_idx, vias_used)
    def _octilinear_h(gx: int, gy: int, lyr: int) -> float:
        dx = abs(gx - gx_t)
        dy = abs(gy - gy_t)
        d = (min(dx, dy) * _SQRT2 + abs(dx - dy)) * step
        if lyr != t_lyr:
            d += via_penalty_mm
        return d * heuristic_weight

    State = Tuple[int, int, int, int, int]
    start_state: State = (sx, sy, s_lyr, start_dir, initial_vias)
    g_score: Dict[State, float] = {start_state: 0.0}
    parent: Dict[State, Optional[State]] = {start_state: None}
    pq: List[Tuple[float, float, State]] = [(_octilinear_h(sx, sy, s_lyr), 0.0, start_state)]

    goal_state: Optional[State] = None
    expansions = 0

    while pq and expansions < max_expansions:
        _, cur_g, state = heapq.heappop(pq)
        if cur_g > g_score.get(state, math.inf) + 1e-9:
            continue
        expansions += 1

        gx, gy, lyr, prev_dir, k_vias = state
        if gx == gx_t and gy == gy_t and lyr == t_lyr:
            if goal_dir == _ANY_DIR or prev_dir == _ANY_DIR or prev_dir == goal_dir:
                goal_state = state
                break

        if lyr != t_lyr and k_vias >= max_vias:
            continue

        # Allowed next octilinear directions: strictly |delta_dir| <= 1 (>= 135 deg interior angle)
        if prev_dir == _ANY_DIR:
            next_dirs: Sequence[int] = (0, 1, 2, 3, 4, 5, 6, 7)
        else:
            next_dirs = ((prev_dir - 1) & 7, prev_dir, (prev_dir + 1) & 7)

        cur_dom = int(plane_domain[lyr, gy, gx])
        cur_in_collar = bool(in_collar[gy, gx])

        for ndir in next_dirs:
            dx, dy = OCTILINEAR_DIRS[ndir]
            nx_ = gx + dx
            ny_ = gy + dy
            if not (0 <= nx_ < nx and 0 <= ny_ < ny):
                continue
            if hard_blocked[lyr, ny_, nx_]:
                continue
            # Prevent diagonal squeeze between two orthogonally hard-blocked cells
            if dx != 0 and dy != 0:
                if hard_blocked[lyr, gy, nx_] and hard_blocked[lyr, ny_, gx]:
                    continue
            # Hard L3/L2 reference plane-split barrier on same-layer transitions
            if forbid_splits and not (cur_in_collar and in_collar[ny_, nx_]):
                nxt_dom = int(plane_domain[lyr, ny_, nx_])
                if nxt_dom < 0 or (cur_dom >= 0 and nxt_dom != cur_dom):
                    continue

            step_dist = _STEP_LEN[ndir] * step
            turn_pen = bend_penalty_mm if (prev_dir != _ANY_DIR and ndir != prev_dir) else 0.0
            cell_pen = float(soft_cost[lyr, ny_, nx_]) * step_dist
            ng = cur_g + step_dist + turn_pen + cell_pen
            nxt: State = (nx_, ny_, lyr, ndir, k_vias)
            if ng + 1e-9 < g_score.get(nxt, math.inf):
                g_score[nxt] = ng
                parent[nxt] = state
                heapq.heappush(pq, (ng + _octilinear_h(nx_, ny_, lyr), ng, nxt))

        # Layer transition via (strictly bounded by k_vias + 1 <= max_vias)
        if k_vias + 1 <= max_vias and num_layers > 1 and not via_blocked[gy, gx]:
            for nxt_lyr in range(num_layers):
                if nxt_lyr == lyr:
                    continue
                if nxt_lyr != t_lyr and (k_vias + 1) >= max_vias:
                    continue
                if hard_blocked[nxt_lyr, gy, gx]:
                    continue
                ng = cur_g + via_penalty_mm + float(soft_cost[nxt_lyr, gy, gx]) * 0.5
                nxt = (gx, gy, nxt_lyr, _ANY_DIR, k_vias + 1)
                if ng + 1e-9 < g_score.get(nxt, math.inf):
                    g_score[nxt] = ng
                    parent[nxt] = state
                    heapq.heappush(pq, (ng + _octilinear_h(gx, gy, nxt_lyr), ng, nxt))

    if goal_state is None:
        return OctilinearRouteResult(success=False)

    # Reconstruct state sequence
    rev: List[State] = []
    cur: Optional[State] = goal_state
    while cur is not None:
        rev.append(cur)
        cur = parent[cur]
    rev.reverse()

    # Group into per-layer polylines and extract vias
    waypoints: List[Tuple[Point2D, str]] = []
    segments: List[TraceSegment] = []
    vias: List[Via] = []
    used_sharing = False

    cur_lyr_idx = rev[0][2]
    cur_pts: List[Point2D] = [start_pt]

    for idx in range(1, len(rev)):
        gx, gy, lyr, _, _ = rev[idx]
        pt = Point2D(float(grid_x[gx]), float(grid_y[gy]))
        if soft_cost[lyr, gy, gx] >= spacing_pen * 0.5 and allow_sharing:
            used_sharing = True

        if lyr != cur_lyr_idx:
            # Emit current layer segments up to via position
            via_pt = cur_pts[-1]
            segments.extend(
                _simplify_layer_points(
                    cur_pts,
                    net_id,
                    layers[cur_lyr_idx],
                    trace_w,
                    kernel,
                    allow_neckdown=allow_neckdown,
                    ignore_net_ids=ignored,
                )
            )
            vias.append(
                Via(
                    net_id=net_id,
                    pos=Point2D(round(via_pt.x, 5), round(via_pt.y, 5)),
                    pad_mm=via_cfg.pad_mm,
                    drill_mm=via_cfg.drill_mm,
                    layers=(layers[0], layers[1]) if num_layers >= 2 else (layers[0], layers[0]),
                    role="signal",
                )
            )
            cur_lyr_idx = lyr
            cur_pts = [via_pt]
        else:
            cur_pts.append(pt)
        waypoints.append((pt, layers[lyr]))

    # Snap cleanly from final grid vertex to exact goal_pt preserving >= 135 deg bends
    last_dir = rev[-1][3]
    if cur_pts[-1].distance_to(goal_pt) > 1e-5:
        cur_pts.extend(_octilinear_snap_segments(cur_pts[-1], goal_pt, last_dir))
    segments.extend(
        _simplify_layer_points(
            cur_pts,
            net_id,
            layers[cur_lyr_idx],
            trace_w,
            kernel,
            allow_neckdown=allow_neckdown,
            ignore_net_ids=ignored,
        )
    )

    total_len = sum(s.length_mm for s in segments)
    return OctilinearRouteResult(
        success=True,
        segments=segments,
        vias=vias,
        waypoints=[(start_pt, start_layer)] + waypoints,
        vias_used=goal_state[4],
        length_mm=total_len,
        used_negotiated_sharing=used_sharing,
    )
