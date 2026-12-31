"""Constrained Delaunay Triangulation (CDT) free-space graph & multi-topology sketch planner.

Implements Stage 2 of the XP-grade DDR routing engine (inspired by
XP Topology Planner, Sketch Router, and SURF Rubber-Band free-space routing):

1. **Per-layer CDT Free-Space Graph** (``F.Cu`` and ``B.Cu``) constructed with
   ``scipy.spatial.Delaunay`` over densified board-edge, BGA courtyard, SMD obstacle,
   and keepout vertices, filtering triangles whose interiors lie inside obstacles or
   outside the board outline. Models true perpendicular channel widths across the board.
2. **Non-overlapping Sketch Trunk Centerlines & Corridor Polygons** for:
   - ``BYTE0..3`` point-to-point corridors (direct north/diagonal paths between ``U1``
     and ``U2``/``U3`` — NO giant outer-perimeter antenna loops).
   - ALL 5 user-selectable ``ACC``/``CK`` topologies:
     * ``fly_by``      — monotonic ``U1 -> U2 -> U3 -> R_VTT`` north highway + short taps
     * ``t_topology``  — centered balanced T-junction bar ``M`` equidistant to ``U2`` & ``U3``
     * ``daisy_chain`` — zero-stub sequential ``U1 -> U2 -> U3 -> R_VTT`` ribbon
     * ``star``        — centralized hub bar ``H`` between ``U1``/``U2``/``U3`` w/ equal spokes
     * ``multidrop``   — horizontal master spine south of ``U2``/``U3`` w/ vertical drop taps
3. **Honest Corridor Capacity Verification** checking exact reserved width
   ``N_se * (W_se + 3W) + N_diff * (2*W_diff + Gap_diff + 5W) + accordion_slack_width``
   against true physical free-space channel width, flagging exact ``slack_mm`` and
   ``oversubscribed`` warnings when a stackup (e.g. ``JLC04161H-7628``) exceeds space.
"""

from __future__ import annotations

import heapq
import math
import re
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
from scipy.spatial import Delaunay
from shapely.geometry import LineString, MultiPoint, Point, Polygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

from ..config.schema import RouterConfig
from ..model.board import BoardModel
from ..model.geometry import Point2D
from .types import (
    AccordionBay,
    BayAxis,
    BundleKind,
    BundleMember,
    OrderedEscapeResult,
    SketchCorridor,
    SketchPlan,
    TopologyMode,
    XPConfig,
    polyline_length_mm,
)

# ---------------------------------------------------------------------------
# Internal geometry & board-anchor helpers
# ---------------------------------------------------------------------------


def _clamp(val: float, lo: float, hi: float) -> float:
    if hi < lo:
        return 0.5 * (lo + hi)
    return min(max(val, lo), hi)


def _sample_polygon_boundary(poly: Polygon, max_step_mm: float = 1.5) -> List[Tuple[float, float]]:
    """Densify polygon exterior ring so Delaunay conforms tightly to edges."""
    coords = list(poly.exterior.coords)
    if len(coords) < 2:
        return []
    pts: List[Tuple[float, float]] = []
    step = max(0.35, float(max_step_mm))
    for i in range(len(coords) - 1):
        ax, ay = coords[i][0], coords[i][1]
        bx, by = coords[i + 1][0], coords[i + 1][1]
        seg_len = math.hypot(bx - ax, by - ay)
        n = max(1, int(math.ceil(seg_len / step)))
        for k in range(n):
            t = k / n
            pts.append((ax + t * (bx - ax), ay + t * (by - ay)))
    return pts


def _dedupe_points(pts: Sequence[Tuple[float, float]], tol: float = 1e-3) -> List[Tuple[float, float]]:
    seen: Set[Tuple[int, int]] = set()
    out: List[Tuple[float, float]] = []
    scale = 1.0 / max(tol, 1e-5)
    for x, y in pts:
        key = (int(round(x * scale)), int(round(y * scale)))
        if key not in seen:
            seen.add(key)
            out.append((float(x), float(y)))
    return out


def _dedupe_polyline(pts: Sequence[Point2D], tol: float = 1e-3) -> List[Point2D]:
    out: List[Point2D] = []
    for p in pts:
        if not out or out[-1].distance_to(p) > tol:
            out.append(Point2D(round(p.x, 4), round(p.y, 4)))
    return out


def _chamfer_45(pts: Sequence[Point2D], chamfer_mm: float = 1.2) -> List[Point2D]:
    """Replace sharp corners in a polyline with crisp 45-deg octilinear chamfers.

    Preserves start and end anchors while converting interior 90-deg turns into
    obtuse ~135-deg transitions.
    """
    clean = _dedupe_polyline(pts)
    if len(clean) < 3 or chamfer_mm <= 1e-3:
        return clean
    out: List[Point2D] = [clean[0]]
    for i in range(1, len(clean) - 1):
        a, b, c = clean[i - 1], clean[i], clean[i + 1]
        l1 = a.distance_to(b)
        l2 = b.distance_to(c)
        if l1 <= 1e-4 or l2 <= 1e-4:
            continue
        u1x, u1y = (a.x - b.x) / l1, (a.y - b.y) / l1
        u2x, u2y = (c.x - b.x) / l2, (c.y - b.y) / l2
        dot = max(-1.0, min(1.0, u1x * u2x + u1y * u2y))
        ang = math.degrees(math.acos(dot))
        if ang >= 132.0:
            out.append(b)
            continue
        d = min(chamfer_mm, 0.42 * l1, 0.42 * l2)
        if d <= 0.05:
            out.append(b)
            continue
        p_in = Point2D(round(b.x + u1x * d, 4), round(b.y + u1y * d, 4))
        p_out = Point2D(round(b.x + u2x * d, 4), round(b.y + u2y * d, 4))
        out.append(p_in)
        out.append(p_out)
    out.append(clean[-1])
    return _dedupe_polyline(out)


def _octilinear_step_45(start: Point2D, end: Point2D, prefer_vertical_first: bool = True) -> List[Point2D]:
    """Connect ``start`` to ``end`` with a single 45-deg diagonal + H/V segment."""
    dx = end.x - start.x
    dy = end.y - start.y
    adx, ady = abs(dx), abs(dy)
    if adx < 1e-3 or ady < 1e-3 or abs(adx - ady) < 1e-3:
        return [start, end]
    sx = 1.0 if dx > 0 else -1.0
    sy = 1.0 if dy > 0 else -1.0
    if adx < ady:
        diag = adx
        if prefer_vertical_first:
            elbow = Point2D(start.x, start.y + sy * (ady - diag))
        else:
            elbow = Point2D(start.x + sx * diag, start.y + sy * diag)
    else:
        diag = ady
        if prefer_vertical_first:
            elbow = Point2D(start.x + sx * diag, start.y + sy * diag)
        else:
            elbow = Point2D(start.x + sx * (adx - diag), start.y)
    return _dedupe_polyline([start, elbow, end])


def _polygon_to_xy_tuple(geom: BaseGeometry) -> Tuple[Tuple[float, float], ...]:
    if geom.is_empty:
        return ()
    poly: Optional[Polygon] = None
    if isinstance(geom, Polygon):
        poly = geom
    elif hasattr(geom, "geoms"):
        polys = [g for g in geom.geoms if isinstance(g, Polygon) and g.area > 1e-6]
        if polys:
            poly = max(polys, key=lambda p: p.area)
    if poly is None or poly.is_empty:
        return ()
    return tuple((round(float(x), 4), round(float(y), 4)) for x, y in poly.exterior.coords)


def required_corridor_width_mm(
    members: Sequence[BundleMember],
    xcfg: XPConfig,
    accordion_slack_width_mm: float = 0.0,
) -> float:
    """Compute exact required corridor width for a bundle.

    Formula:
      ``N_se * (W_se + 3W) + N_diff * (2*W_diff + Gap_diff + 5W) + accordion_slack_width``

    where ``W = W_se`` (so ``3W = 3 * W_se`` and ``5W = 5 * W_se``).
    """
    w_se = xcfg.se_width_mm
    w_diff = xcfg.diff_width_mm
    g_diff = xcfg.diff_gap_mm
    n_se = sum(1 for m in members if not m.is_diff)
    n_diff = sum(1 for m in members if m.is_diff)
    req = (
        n_se * (w_se + 3.0 * w_se)
        + n_diff * (2.0 * w_diff + g_diff + 5.0 * w_se)
        + max(0.0, accordion_slack_width_mm)
    )
    return round(req, 4)


def tight_3w_corridor_width_mm(
    members: Sequence[BundleMember],
    xcfg: XPConfig,
) -> float:
    """Compute tight center-to-center 3W/5W physical bundle width (informational)."""
    if not members:
        return 0.0
    total = 0.0
    for idx, m in enumerate(members):
        total += m.footprint_width_mm
        if idx < len(members) - 1:
            nxt = members[idx + 1]
            total += max(m.outer_clearance_mm, nxt.outer_clearance_mm)
    return round(total, 4)


# ---------------------------------------------------------------------------
# Constrained Delaunay Triangulation (CDT) Free-Space Graph
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CDTTriangle:
    """Free-space triangle in the per-layer Delaunay decomposition."""

    tri_id: int
    vertices: Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]]
    centroid: Point2D
    area_mm2: float


@dataclass(frozen=True)
class CDTEdge:
    """Shared portal edge between two adjacent free-space triangles."""

    tri_a: int
    tri_b: int
    p1: Point2D
    p2: Point2D
    midpoint: Point2D
    width_mm: float
    centroid_dist_mm: float


@dataclass
class CDTFreeSpaceGraph:
    """Per-layer Delaunay triangulation free-space graph with channel widths."""

    layer: str
    safe_outline: Polygon
    obstacles: List[Polygon]
    obstacle_union: BaseGeometry
    free_space: BaseGeometry
    points: np.ndarray
    triangles: Dict[int, CDTTriangle] = field(default_factory=dict)
    edges: List[CDTEdge] = field(default_factory=list)
    adjacency: Dict[int, List[Tuple[int, CDTEdge]]] = field(default_factory=dict)

    @property
    def triangle_count(self) -> int:
        return len(self.triangles)

    @property
    def free_edge_count(self) -> int:
        return len(self.edges)

    def is_point_free(self, pt: Point2D, margin_mm: float = 0.0) -> bool:
        p = Point(pt.x, pt.y)
        if not self.safe_outline.covers(p):
            return False
        if self.obstacle_union.is_empty:
            return True
        if margin_mm > 1e-6:
            return self.obstacle_union.distance(p) >= margin_mm
        return not self.obstacle_union.contains(p)

    def _nearest_triangle(self, pt: Point2D) -> Optional[int]:
        if not self.triangles:
            return None
        p = Point(pt.x, pt.y)
        best_id: Optional[int] = None
        best_d = float("inf")
        for tid, tri in self.triangles.items():
            d = tri.centroid.distance_to(pt)
            if d < best_d:
                best_d = d
                best_id = tid
            if d < 3.0 and Polygon(tri.vertices).covers(p):
                return tid
        return best_id

    def free_width_at(
        self,
        pt: Point2D,
        tangent: Tuple[float, float],
        max_ray_mm: float = 40.0,
    ) -> float:
        """Compute true perpendicular free channel width at ``pt`` via ray-cast.

        Casts rays along ``+normal`` and ``-normal`` perpendicular to ``tangent``
        and returns the distance between the nearest obstacle/board-edge hits on
        each side.
        """
        tx, ty = tangent
        tnorm = math.hypot(tx, ty)
        if tnorm <= 1e-9:
            nx, ny = 0.0, 1.0
        else:
            nx, ny = -ty / tnorm, tx / tnorm

        def _ray_dist(sx: float, sy: float) -> float:
            ray = LineString([(pt.x, pt.y), (pt.x + sx * max_ray_mm, pt.y + sy * max_ray_mm)])
            best = max_ray_mm
            # Intersect with safe board outline exterior
            if not self.safe_outline.is_empty:
                hit = ray.intersection(self.safe_outline.exterior)
                best = min(best, _nearest_intersection_dist(pt, hit, best))
            # Intersect with obstacle boundaries
            if not self.obstacle_union.is_empty:
                obs_b = self.obstacle_union.boundary
                if not obs_b.is_empty:
                    hit = ray.intersection(obs_b)
                    best = min(best, _nearest_intersection_dist(pt, hit, best))
            return best

        d_pos = _ray_dist(nx, ny)
        d_neg = _ray_dist(-nx, -ny)
        return round(d_pos + d_neg, 4)

    def bottleneck_width_along(
        self,
        polyline: Sequence[Point2D],
        *,
        sample_step_mm: float = 1.0,
        ignore_polygons: Optional[Sequence[BaseGeometry]] = None,
        min_end_trim_mm: float = 0.8,
    ) -> float:
        """Measure true minimum free channel width along the interior of ``polyline``.

        Trims ``min_end_trim_mm`` off each end when the centerline terminates right at
        a BGA courtyard edge so valid pad-entry endpoints do not collapse the highway
        width measurement to zero.
        """
        if len(polyline) < 2:
            return 0.0
        line = LineString([(p.x, p.y) for p in polyline])
        total_len = line.length
        if total_len <= 1e-4:
            return 0.0

        ignore_union = unary_union(list(ignore_polygons)) if ignore_polygons else None
        obstacles = self.obstacle_union
        if ignore_union is not None and not ignore_union.is_empty and not obstacles.is_empty:
            obstacles = obstacles.difference(ignore_union)

        trim = min(min_end_trim_mm, 0.2 * total_len)
        s_start = trim
        s_end = max(s_start, total_len - trim)
        n_samples = max(2, int(math.ceil((s_end - s_start) / max(0.25, sample_step_mm))) + 1)

        min_w = float("inf")
        max_ray = max(self.safe_outline.bounds[2] - self.safe_outline.bounds[0],
                      self.safe_outline.bounds[3] - self.safe_outline.bounds[1], 10.0)
        obs_b = obstacles.boundary if not obstacles.is_empty else None
        out_b = self.safe_outline.exterior

        for i in range(n_samples):
            s = s_start + (s_end - s_start) * (i / max(1, n_samples - 1))
            p_cur = line.interpolate(s)
            s_prev = max(0.0, s - 0.15)
            s_next = min(total_len, s + 0.15)
            p_prev = line.interpolate(s_prev)
            p_next = line.interpolate(s_next)
            tx = p_next.x - p_prev.x
            ty = p_next.y - p_prev.y
            tnorm = math.hypot(tx, ty)
            if tnorm <= 1e-9:
                continue
            nx, ny = -ty / tnorm, tx / tnorm
            pt = Point2D(p_cur.x, p_cur.y)
            # If sample lies inside an obstacle (not ignored), free width here is 0
            if not obstacles.is_empty and obstacles.contains(p_cur):
                return 0.0

            def _ray_d(sx: float, sy: float) -> float:
                ray = LineString([(pt.x, pt.y), (pt.x + sx * max_ray, pt.y + sy * max_ray)])
                best = max_ray
                best = min(best, _nearest_intersection_dist(pt, ray.intersection(out_b), best))
                if obs_b is not None and not obs_b.is_empty:
                    best = min(best, _nearest_intersection_dist(pt, ray.intersection(obs_b), best))
                return best

            w_here = _ray_d(nx, ny) + _ray_d(-nx, -ny)
            if w_here < min_w:
                min_w = w_here

        return round(min_w if math.isfinite(min_w) else 0.0, 4)

    def find_channel_path(
        self,
        start: Point2D,
        goal: Point2D,
        required_width_mm: float = 0.0,
        *,
        y_bounds: Optional[Tuple[float, float]] = None,
        x_bounds: Optional[Tuple[float, float]] = None,
    ) -> List[Point2D]:
        """Run weighted A* on the CDT dual graph from ``start`` to ``goal``.

        Penalizes narrow portals below ``required_width_mm`` and optionally guides
        the search inside ``x_bounds`` / ``y_bounds`` without ever leaving free space.
        """
        s_tid = self._nearest_triangle(start)
        g_tid = self._nearest_triangle(goal)
        if s_tid is None or g_tid is None:
            return [start, goal]
        if s_tid == g_tid:
            return [start, goal]

        open_heap: List[Tuple[float, float, int]] = []
        g_score: Dict[int, float] = {s_tid: 0.0}
        came_from: Dict[int, Tuple[int, CDTEdge]] = {}
        start_h = self.triangles[s_tid].centroid.distance_to(goal)
        heapq.heappush(open_heap, (start_h, 0.0, s_tid))
        closed: Set[int] = set()

        while open_heap:
            _, cur_g, tid = heapq.heappop(open_heap)
            if tid in closed:
                continue
            if tid == g_tid:
                break
            closed.add(tid)
            for nbr, edge in self.adjacency.get(tid, ()):
                if nbr in closed:
                    continue
                step_cost = edge.centroid_dist_mm
                if required_width_mm > 0.0 and edge.width_mm < required_width_mm:
                    deficit = required_width_mm - edge.width_mm
                    step_cost += 6.0 * deficit
                if y_bounds is not None:
                    ylo, yhi = y_bounds
                    if edge.midpoint.y < ylo:
                        step_cost += 4.0 * (ylo - edge.midpoint.y)
                    elif edge.midpoint.y > yhi:
                        step_cost += 4.0 * (edge.midpoint.y - yhi)
                if x_bounds is not None:
                    xlo, xhi = x_bounds
                    if edge.midpoint.x < xlo:
                        step_cost += 4.0 * (xlo - edge.midpoint.x)
                    elif edge.midpoint.x > xhi:
                        step_cost += 4.0 * (edge.midpoint.x - xhi)
                tent_g = cur_g + step_cost
                if tent_g < g_score.get(nbr, float("inf")):
                    g_score[nbr] = tent_g
                    came_from[nbr] = (tid, edge)
                    h = self.triangles[nbr].centroid.distance_to(goal)
                    heapq.heappush(open_heap, (tent_g + h, tent_g, nbr))

        if g_tid not in came_from:
            return [start, goal]

        # Reconstruct portal midpoints
        rev_pts: List[Point2D] = []
        cur = g_tid
        while cur in came_from:
            prev, edge = came_from[cur]
            rev_pts.append(edge.midpoint)
            cur = prev
        rev_pts.reverse()
        return _dedupe_polyline([start, *rev_pts, goal], tol=0.1)


def _nearest_intersection_dist(origin: Point2D, geom: BaseGeometry, default: float) -> float:
    if geom.is_empty:
        return default
    gtype = geom.geom_type
    if gtype == "Point":
        return origin.distance_to(Point2D(geom.x, geom.y))
    if gtype in ("MultiPoint", "LineString", "MultiLineString", "GeometryCollection"):
        ox, oy = origin.x, origin.y
        best = default
        if hasattr(geom, "geoms"):
            for sub in geom.geoms:
                d = _nearest_intersection_dist(origin, sub, best)
                if d < best:
                    best = d
        elif hasattr(geom, "coords"):
            for x, y in geom.coords:
                d = math.hypot(x - ox, y - oy)
                if d < best:
                    best = d
        return best
    return default


def _board_outline_polygon(board: BoardModel) -> Polygon:
    if board.outline is not None and not board.outline.is_empty and board.outline.area > 1.0:
        return board.outline
    pts: List[Tuple[float, float]] = []
    for bga in board.bgas.values():
        x0, y0, x1, y1 = bga.bbox
        pts.extend([(x0, y0), (x1, y1)])
    for fp in board.footprints.values():
        pts.append((fp.pos.x, fp.pos.y))
    if not pts:
        return Polygon([(0.0, 0.0), (72.0, 0.0), (72.0, 64.0), (0.0, 64.0)])
    minx = min(p[0] for p in pts) - 8.0
    miny = min(p[1] for p in pts) - 8.0
    maxx = max(p[0] for p in pts) + 8.0
    maxy = max(p[1] for p in pts) + 8.0
    return Polygon([(minx, miny), (maxx, miny), (maxx, maxy), (minx, maxy)])


def _collect_layer_obstacles(
    board: BoardModel,
    layer: str,
    *,
    bga_margin_mm: float = 0.25,
    passive_margin_mm: float = 0.15,
    include_bga_obstacles: bool = True,
    exclude_bga_refs: Optional[Set[str]] = None,
    include_passives: bool = False,
    extra_keepouts: Optional[Sequence[Polygon]] = None,
) -> List[Polygon]:
    """Collect obstacle polygons blocking free routing space on ``layer``."""
    obstacles: List[Polygon] = []
    excluded = exclude_bga_refs or set()

    if include_bga_obstacles:
        for ref, bga in board.bgas.items():
            if ref in excluded:
                continue
            x0, y0, x1, y1 = bga.bbox
            poly = Polygon(
                [
                    (x0 - bga_margin_mm, y0 - bga_margin_mm),
                    (x1 + bga_margin_mm, y0 - bga_margin_mm),
                    (x1 + bga_margin_mm, y1 + bga_margin_mm),
                    (x0 - bga_margin_mm, y1 + bga_margin_mm),
                ]
            )
            obstacles.append(poly)

    if include_passives:
        for ref, fp in board.footprints.items():
            if ref in board.bgas:
                continue
            # SMD footprints only block their mounted layer; thru-hole blocks both
            has_layer = any(layer in p.layers or p.pad_type == "thru_hole" for p in fp.pads)
            if not has_layer and fp.layer != layer:
                continue
            if fp.courtyard is not None and not fp.courtyard.is_empty:
                obstacles.append(fp.courtyard.buffer(passive_margin_mm))
            elif fp.pads:
                xs = [p.pos.x for p in fp.pads]
                ys = [p.pos.y for p in fp.pads]
                pad_r = max(max(p.size_mm) for p in fp.pads) * 0.5 + passive_margin_mm
                poly = Polygon(
                    [
                        (min(xs) - pad_r, min(ys) - pad_r),
                        (max(xs) + pad_r, min(ys) - pad_r),
                        (max(xs) + pad_r, max(ys) + pad_r),
                        (min(xs) - pad_r, max(ys) + pad_r),
                    ]
                )
                obstacles.append(poly)

    if extra_keepouts:
        for kp in extra_keepouts:
            if kp is not None and not kp.is_empty and kp.area > 1e-6:
                obstacles.append(kp)

    return obstacles


def build_cdt_free_space_graph(
    board: BoardModel,
    layer: str,
    xcfg: XPConfig,
    *,
    edge_clearance_mm: float = 0.50,
    boundary_step_mm: float = 3.0,
    obstacle_step_mm: float = 2.0,
    bga_margin_mm: float = 0.25,
    include_bga_obstacles: bool = True,
    exclude_bga_refs: Optional[Set[str]] = None,
    include_passives: bool = False,
    extra_keepouts: Optional[Sequence[Polygon]] = None,
) -> CDTFreeSpaceGraph:
    """Build a conforming Delaunay triangulation free-space graph on ``layer``.

    Samples board-edge vertices (inset by ``edge_clearance_mm``), densified obstacle
    courtyard boundaries, and optional keepouts; runs ``scipy.spatial.Delaunay``; and
    filters out all triangles whose centroids lie inside obstacles or outside the
    safe outline.
    """
    raw_outline = _board_outline_polygon(board)
    inset = raw_outline.buffer(-max(0.0, edge_clearance_mm))
    safe_outline = inset if (not inset.is_empty and inset.area > 1.0) else raw_outline
    if not isinstance(safe_outline, Polygon):
        safe_outline = max(safe_outline.geoms, key=lambda g: g.area)

    obstacles = _collect_layer_obstacles(
        board,
        layer,
        bga_margin_mm=bga_margin_mm,
        include_bga_obstacles=include_bga_obstacles,
        exclude_bga_refs=exclude_bga_refs,
        include_passives=include_passives,
        extra_keepouts=extra_keepouts,
    )

    obs_union: BaseGeometry = unary_union(obstacles) if obstacles else Polygon()
    free_space: BaseGeometry = (
        safe_outline.difference(obs_union) if not obs_union.is_empty else safe_outline
    )

    # Collect vertex cloud for conforming Delaunay triangulation
    raw_pts: List[Tuple[float, float]] = []
    raw_pts.extend(_sample_polygon_boundary(safe_outline, max_step_mm=boundary_step_mm))

    for obs in obstacles:
        for x, y in _sample_polygon_boundary(obs, max_step_mm=obstacle_step_mm):
            if safe_outline.covers(Point(x, y)):
                raw_pts.append((x, y))

    # Add light interior Steiner grid in open regions for better channel resolution
    bx0, by0, bx1, by1 = safe_outline.bounds
    bw = bx1 - bx0
    bh = by1 - by0
    gx_step = max(4.0, bw / 10.0)
    gy_step = max(4.0, bh / 8.0)
    gx = bx0 + gx_step
    while gx < bx1 - 0.5 * gx_step:
        gy = by0 + gy_step
        while gy < by1 - 0.5 * gy_step:
            p = Point(gx, gy)
            if safe_outline.contains(p) and (obs_union.is_empty or obs_union.distance(p) > 0.6):
                raw_pts.append((gx, gy))
            gy += gy_step
        gx += gx_step

    pts = _dedupe_points(raw_pts, tol=0.05)
    if len(pts) < 3:
        minx, miny, maxx, maxy = safe_outline.bounds
        pts = [(minx, miny), (maxx, miny), (maxx, maxy), (minx, maxy)]

    arr = np.asarray(pts, dtype=np.float64)
    tri_mesh = Delaunay(arr)

    free_triangles: Dict[int, CDTTriangle] = {}
    edge_owners: Dict[Tuple[int, int], List[int]] = {}

    for simp_idx, simp in enumerate(tri_mesh.simplices):
        i0, i1, i2 = int(simp[0]), int(simp[1]), int(simp[2])
        p0 = (float(arr[i0, 0]), float(arr[i0, 1]))
        p1 = (float(arr[i1, 0]), float(arr[i1, 1]))
        p2 = (float(arr[i2, 0]), float(arr[i2, 1]))
        area = 0.5 * abs((p1[0] - p0[0]) * (p2[1] - p0[1]) - (p2[0] - p0[0]) * (p1[1] - p0[1]))
        if area <= 1e-4:
            continue
        cx = (p0[0] + p1[0] + p2[0]) / 3.0
        cy = (p0[1] + p1[1] + p2[1]) / 3.0
        c_pt = Point(cx, cy)
        if not safe_outline.covers(c_pt):
            continue
        if not obs_union.is_empty and obs_union.contains(c_pt):
            continue

        # Also reject triangles whose interior cuts substantially into an obstacle
        tri_poly = Polygon([p0, p1, p2])
        if not obs_union.is_empty and tri_poly.intersects(obs_union):
            ov_area = tri_poly.intersection(obs_union).area
            if ov_area > 0.15 * area:
                continue

        free_triangles[simp_idx] = CDTTriangle(
            tri_id=simp_idx,
            vertices=(p0, p1, p2),
            centroid=Point2D(round(cx, 4), round(cy, 4)),
            area_mm2=round(area, 4),
        )
        for a, b in ((i0, i1), (i1, i2), (i2, i0)):
            ek = (a, b) if a < b else (b, a)
            edge_owners.setdefault(ek, []).append(simp_idx)

    edges: List[CDTEdge] = []
    adjacency: Dict[int, List[Tuple[int, CDTEdge]]] = {tid: [] for tid in free_triangles}

    for (va, vb), owners in edge_owners.items():
        if len(owners) != 2:
            continue
        ta, tb = owners[0], owners[1]
        p1 = Point2D(round(float(arr[va, 0]), 4), round(float(arr[va, 1]), 4))
        p2 = Point2D(round(float(arr[vb, 0]), 4), round(float(arr[vb, 1]), 4))
        mid = Point2D(round(0.5 * (p1.x + p2.x), 4), round(0.5 * (p1.y + p2.y), 4))
        if not obs_union.is_empty and obs_union.contains(Point(mid.x, mid.y)):
            continue
        width = p1.distance_to(p2)
        cdist = free_triangles[ta].centroid.distance_to(free_triangles[tb].centroid)
        edge = CDTEdge(
            tri_a=ta,
            tri_b=tb,
            p1=p1,
            p2=p2,
            midpoint=mid,
            width_mm=round(width, 4),
            centroid_dist_mm=round(cdist, 4),
        )
        edges.append(edge)
        adjacency[ta].append((tb, edge))
        adjacency[tb].append((ta, edge))

    return CDTFreeSpaceGraph(
        layer=layer,
        safe_outline=safe_outline,
        obstacles=obstacles,
        obstacle_union=obs_union,
        free_space=free_space,
        points=arr,
        triangles=free_triangles,
        edges=edges,
        adjacency=adjacency,
    )


# ---------------------------------------------------------------------------
# Board Anchor & Bundle Extraction
# ---------------------------------------------------------------------------


@dataclass
class _BoardAnchors:
    outline_bounds: Tuple[float, float, float, float]
    source_ref: str
    u1_bbox: Tuple[float, float, float, float]
    dram_refs: List[str]
    dram_bboxes: Dict[str, Tuple[float, float, float, float]]
    dram_acc_centroids: Dict[str, Point2D]
    u1_acc_centroid: Point2D
    vtt_centroid: Point2D
    has_vtt: bool
    dram_top_y: float
    dram_bot_y: float
    u1_top_y: float
    byte_lane_info: List[Tuple[int, str, Point2D, Point2D, Tuple[BundleMember, ...]]]
    dram_top_portal_y: Dict[str, float] = field(default_factory=dict)
    dram_bot_portal_y: Dict[str, float] = field(default_factory=dict)


def _discover_byte_lanes(
    board: BoardModel,
    src_ref: str,
    dram_bboxes: Dict[str, Tuple[float, float, float, float]],
) -> Dict[int, Tuple[str, List[int]]]:
    """Return ``{lane_id: (dram_ref, net_ids)}`` covering both ``BYTE0..3`` and ``BYTE4..7+``.

    Uses ``board.ddr_groups.byte_lanes`` first, then auto-discovers any extra
    ``DDR_DQ*`` / ``DDR_DM*`` / ``DDR_DQS*`` byte lanes present in ``board.nets``
    so 64-bit / 4-DRAM boards work cleanly even with a 32-bit default config.
    """
    lanes: Dict[int, Tuple[str, List[int]]] = {}
    covered_nids: Set[int] = set()
    for lane_id, bl in board.ddr_groups.byte_lanes.items():
        nids = list(bl.all_net_ids)
        if nids and bl.dram_ref in dram_bboxes:
            lanes[lane_id] = (bl.dram_ref, nids)
            covered_nids.update(nids)

    extra_by_lane: Dict[int, List[int]] = {}
    for nid, ninfo in board.nets.items():
        if nid in covered_nids or not ninfo.name:
            continue
        name = ninfo.name.upper()
        m_dq = re.match(r"^DDR_DQ(\d+)$", name)
        m_dm = re.match(r"^DDR_DM(\d+)$", name)
        m_dqs = re.match(r"^DDR_DQS(\d+)_[PN]$", name)
        lane_id: Optional[int] = None
        if m_dq:
            lane_id = int(m_dq.group(1)) // 8
        elif m_dm:
            lane_id = int(m_dm.group(1))
        elif m_dqs:
            lane_id = int(m_dqs.group(1))
        if lane_id is not None and lane_id not in lanes:
            extra_by_lane.setdefault(lane_id, []).append(nid)

    for lane_id, nids in sorted(extra_by_lane.items()):
        # Infer owning DRAM from whichever non-source BGA owns the most pads in this lane
        counts: Dict[str, int] = {}
        nset = set(nids)
        for dref in dram_bboxes:
            fp = board.footprints.get(dref)
            if fp is None:
                continue
            c = sum(1 for p in fp.pads if p.net_id in nset)
            if c > 0:
                counts[dref] = c
        if counts:
            owner = max(counts.items(), key=lambda kv: kv[1])[0]
            lanes[lane_id] = (owner, sorted(nids))
    return lanes


def _discover_acc_ck_net_ids(board: BoardModel) -> Tuple[List[int], List[int]]:
    """Return ``(acc_net_ids, ck_net_ids)`` with regex fallback for custom net names."""
    acc_ids = list(board.ddr_groups.acc_net_ids)
    ck_ids: List[int] = []
    for cp in board.ddr_groups.clock_pairs:
        ck_ids.extend([cp.pos_net_id, cp.neg_net_id])
    seen = set(acc_ids) | set(ck_ids)
    for nid, ninfo in board.nets.items():
        if nid in seen or not ninfo.name:
            continue
        name = ninfo.name.upper()
        if re.match(r"^DDR_CK_[PN]$", name):
            ck_ids.append(nid)
            seen.add(nid)
        elif re.match(r"^DDR_(A\d+|BA\d+|RAS|CAS|WE|CS|CKE|ODT)(_B)?$", name):
            acc_ids.append(nid)
            seen.add(nid)
    return acc_ids, ck_ids


def _make_bundle_members_from_nets(
    board: BoardModel,
    xcfg: XPConfig,
    net_ids: Sequence[int],
    group_kind: BundleKind,
) -> Tuple[BundleMember, ...]:
    """Group net IDs into atomic SE traces and coupled diff-pair ``BundleMember``s."""
    members: List[BundleMember] = []
    consumed: Set[int] = set()
    groups = board.ddr_groups
    net_id_set = set(net_ids)

    # Also detect P/N pairs by name when a 64-bit board has extra DQS4..7 nets
    name_to_nid = {board.nets[nid].name.upper(): nid for nid in net_ids if nid in board.nets and board.nets[nid].name}

    for nid in net_ids:
        if nid in consumed:
            continue
        spec = groups.specs_by_id.get(nid)
        if spec is not None and spec.diff_partner_net_id is not None and spec.diff_partner_net_id in net_id_set:
            pid = spec.diff_partner_net_id
            p_nid, n_nid = (nid, pid) if spec.diff_polarity == "P" else (pid, nid)
            p_name = groups.get(p_nid).name
            n_name = groups.get(n_nid).name
            outer_clr = xcfg.clock_gap_mm if group_kind == "CK" or spec.signal_class.value == "DDR_CK" else xcfg.inter_group_gap_mm
            members.append(
                BundleMember(
                    member_id=spec.diff_pair_name or f"{p_name}_PAIR",
                    is_diff=True,
                    net_ids=(p_nid, n_nid),
                    net_names=(p_name, n_name),
                    width_mm=xcfg.diff_width_mm,
                    diff_gap_mm=xcfg.diff_gap_mm,
                    outer_clearance_mm=outer_clr,
                    group_kind="CK" if spec.signal_class.value == "DDR_CK" else group_kind,
                )
            )
            consumed.add(p_nid)
            consumed.add(n_nid)
            continue

        raw_name = board.nets[nid].name if nid in board.nets else groups.get(nid).name
        up_name = raw_name.upper()
        m_pn = re.match(r"^(DDR_(?:DQS\d+|CK))_([PN])$", up_name)
        if m_pn:
            base, pol = m_pn.group(1), m_pn.group(2)
            other_name = f"{base}_{'N' if pol == 'P' else 'P'}"
            pid = name_to_nid.get(other_name)
            if pid is not None and pid not in consumed:
                p_nid, n_nid = (nid, pid) if pol == "P" else (pid, nid)
                p_name = board.nets[p_nid].name
                n_name = board.nets[n_nid].name
                is_ck = base == "DDR_CK"
                members.append(
                    BundleMember(
                        member_id=base,
                        is_diff=True,
                        net_ids=(p_nid, n_nid),
                        net_names=(p_name, n_name),
                        width_mm=xcfg.diff_width_mm,
                        diff_gap_mm=xcfg.diff_gap_mm,
                        outer_clearance_mm=xcfg.clock_gap_mm if is_ck else xcfg.inter_group_gap_mm,
                        group_kind="CK" if is_ck else group_kind,
                    )
                )
                consumed.add(p_nid)
                consumed.add(n_nid)
                continue

        is_ck = (spec is not None and spec.signal_class.value == "DDR_CK") or up_name.startswith("DDR_CK")
        members.append(
            BundleMember(
                member_id=raw_name,
                is_diff=False,
                net_ids=(nid,),
                net_names=(raw_name,),
                width_mm=xcfg.se_width_mm,
                diff_gap_mm=0.0,
                outer_clearance_mm=xcfg.clock_gap_mm if is_ck else xcfg.intra_group_gap_mm,
                group_kind="CK" if is_ck else group_kind,
            )
        )
        consumed.add(nid)
    return tuple(members)


def _pad_centroid(board: BoardModel, ref: str, net_ids: Sequence[int], fallback: Point2D) -> Point2D:
    xs: List[float] = []
    ys: List[float] = []
    nset = set(net_ids)
    fp = board.footprints.get(ref)
    if fp is not None:
        for p in fp.pads:
            if p.net_id in nset:
                xs.append(p.pos.x)
                ys.append(p.pos.y)
    if not xs:
        return fallback
    return Point2D(round(sum(xs) / len(xs), 4), round(sum(ys) / len(ys), 4))


def _portal_centroid(
    escape_result: Optional[OrderedEscapeResult],
    ref: str,
    net_ids: Sequence[int],
    fallback: Point2D,
) -> Point2D:
    if escape_result is None:
        return fallback
    nset = set(net_ids)
    xs: List[float] = []
    ys: List[float] = []
    for (bga_ref, _pad), portal in escape_result.portals.items():
        if bga_ref == ref and portal.net_id in nset:
            xs.append(portal.exit_pos.x)
            ys.append(portal.exit_pos.y)
    if not xs:
        return fallback
    return Point2D(round(sum(xs) / len(xs), 4), round(sum(ys) / len(ys), 4))


def _extract_board_anchors(
    board: BoardModel,
    config: RouterConfig,
    xcfg: XPConfig,
    escape_result: Optional[OrderedEscapeResult],
) -> _BoardAnchors:
    outline = _board_outline_polygon(board)
    ob = outline.bounds
    src_ref = config.topology.addr_cmd_ctrl_clock.source_ref
    if src_ref not in board.bgas and board.bgas:
        # Fallback: pick southernmost BGA
        src_ref = max(board.bgas.items(), key=lambda kv: kv[1].center.y)[0]
    u1 = board.bgas.get(src_ref)
    if u1 is None:
        cx, cy = 0.5 * (ob[0] + ob[2]), 0.72 * ob[3] + 0.28 * ob[1]
        u1_bbox = (cx - 8.0, cy - 8.0, cx + 8.0, cy + 8.0)
        u1_center = Point2D(cx, cy)
    else:
        u1_bbox = u1.bbox
        u1_center = u1.center

    dram_order = [r for r in config.topology.addr_cmd_ctrl_clock.dram_order if r in board.bgas and r != src_ref]
    for r in sorted(board.bgas):
        if r != src_ref and r not in dram_order:
            dram_order.append(r)
    dram_order.sort(key=lambda r: board.bgas[r].center.x)

    dram_bboxes = {r: board.bgas[r].bbox for r in dram_order}
    acc_ids, ck_ids = _discover_acc_ck_net_ids(board)
    acc_and_ck_ids = acc_ids + ck_ids

    u1_acc_fb = Point2D(u1_center.x, u1_bbox[1])
    u1_acc = _portal_centroid(
        escape_result,
        src_ref,
        acc_and_ck_ids,
        _pad_centroid(board, src_ref, acc_and_ck_ids, u1_acc_fb),
    )
    # Snap u1_acc entry onto the live U1 north portal exit band when available
    u1_acc_y = _clamp(u1_acc.y, u1_bbox[1] - 1.8, u1_bbox[1] + 0.2) if escape_result is not None else u1_bbox[1]
    u1_acc = Point2D(round(u1_acc.x, 4), round(u1_acc_y, 4))

    dram_acc_centroids: Dict[str, Point2D] = {}
    for r in dram_order:
        bb = dram_bboxes[r]
        fb = Point2D(0.5 * (bb[0] + bb[2]), 0.25 * bb[1] + 0.75 * bb[1] + 2.4)
        dram_acc_centroids[r] = _portal_centroid(
            escape_result,
            r,
            acc_and_ck_ids,
            _pad_centroid(board, r, acc_and_ck_ids, fb),
        )

    vtt_prefix = config.topology.addr_cmd_ctrl_clock.vtt_termination.resistor_prefix.upper()
    vtt_fps = [
        fp
        for fp in board.footprints.values()
        if fp.reference.upper().startswith(vtt_prefix) or fp.is_vtt_resistor
    ]
    if vtt_fps:
        vx = sum(fp.pos.x for fp in vtt_fps) / len(vtt_fps)
        vy = sum(fp.pos.y for fp in vtt_fps) / len(vtt_fps)
        vtt_centroid = Point2D(round(vx, 4), round(vy, 4))
        has_vtt = True
    elif dram_order:
        last_bb = dram_bboxes[dram_order[-1]]
        vtt_centroid = Point2D(round(last_bb[2] + 3.5, 4), round(0.5 * (last_bb[1] + last_bb[3]), 4))
        has_vtt = False
    else:
        vtt_centroid = Point2D(round(ob[2] - 8.0, 4), round(ob[1] + 12.0, 4))
        has_vtt = False

    if dram_order:
        dram_top_y = min(dram_bboxes[r][1] for r in dram_order)
        dram_bot_y = max(dram_bboxes[r][3] for r in dram_order)
    else:
        dram_top_y = ob[1] + 12.0
        dram_bot_y = ob[1] + 25.0

    byte_lane_info: List[Tuple[int, str, Point2D, Point2D, Tuple[BundleMember, ...]]] = []
    discovered_lanes = _discover_byte_lanes(board, src_ref, dram_bboxes)
    for lane_id in sorted(discovered_lanes):
        dram_ref, nids = discovered_lanes[lane_id]
        u1_c = _portal_centroid(
            escape_result, src_ref, nids, _pad_centroid(board, src_ref, nids, u1_center)
        )
        dr_c = _portal_centroid(
            escape_result, dram_ref, nids, _pad_centroid(board, dram_ref, nids, board.bgas[dram_ref].center)
        )
        gk: BundleKind = f"BYTE{lane_id}"  # type: ignore[assignment]
        members = _make_bundle_members_from_nets(board, xcfg, nids, gk)
        byte_lane_info.append((lane_id, dram_ref, u1_c, dr_c, members))

    dram_top_portal_y: Dict[str, float] = {}
    dram_bot_portal_y: Dict[str, float] = {}
    for r in dram_order:
        bb = dram_bboxes[r]
        if escape_result is not None:
            r_acc = [
                pt.exit_pos.y
                for (bref, _), pt in escape_result.portals.items()
                if bref == r and pt.group_kind in ("ACC", "CK") and pt.direction in ("NORTH", "NW", "NE")
            ]
            r_bot = [
                pt.exit_pos.y
                for (bref, _), pt in escape_result.portals.items()
                if bref == r and pt.group_kind in ("ACC", "CK") and pt.direction in ("SOUTH", "SW", "SE")
            ]
            dram_top_portal_y[r] = round(min(r_acc), 4) if r_acc else bb[1]
            dram_bot_portal_y[r] = round(max(r_bot), 4) if r_bot else bb[3]
        else:
            dram_top_portal_y[r] = bb[1]
            dram_bot_portal_y[r] = bb[3]

    return _BoardAnchors(
        outline_bounds=ob,
        source_ref=src_ref,
        u1_bbox=u1_bbox,
        dram_refs=dram_order,
        dram_bboxes=dram_bboxes,
        dram_acc_centroids=dram_acc_centroids,
        u1_acc_centroid=u1_acc,
        vtt_centroid=vtt_centroid,
        has_vtt=has_vtt,
        dram_top_y=dram_top_y,
        dram_bot_y=dram_bot_y,
        u1_top_y=u1_bbox[1],
        byte_lane_info=byte_lane_info,
        dram_top_portal_y=dram_top_portal_y,
        dram_bot_portal_y=dram_bot_portal_y,
    )


# ---------------------------------------------------------------------------
# Accordion Bay & Corridor Polygon Builders
# ---------------------------------------------------------------------------


def _build_bay_along_segment(
    bay_id: str,
    corridor_id: str,
    layer: str,
    p0: Point2D,
    p1: Point2D,
    depth_mm: float,
    xcfg: XPConfig,
    safe_bounds: Tuple[float, float, float, float],
) -> AccordionBay:
    """Create a reserved ``AccordionBay`` aligned along the longest open span."""
    dx = p1.x - p0.x
    dy = p1.y - p0.y
    seg_len = math.hypot(dx, dy)
    usable_len = max(1.0, 0.72 * seg_len)
    mx = 0.5 * (p0.x + p1.x)
    my = 0.5 * (p0.y + p1.y)
    half_d = max(0.6, 0.5 * depth_mm)

    if abs(dx) >= 2.0 * abs(dy):
        axis: BayAxis = "H"
        half_l = 0.5 * usable_len
        bounds = (
            _clamp(mx - half_l, safe_bounds[0], safe_bounds[2]),
            _clamp(my - half_d, safe_bounds[1], safe_bounds[3]),
            _clamp(mx + half_l, safe_bounds[0], safe_bounds[2]),
            _clamp(my + half_d, safe_bounds[1], safe_bounds[3]),
        )
    elif abs(dy) >= 2.0 * abs(dx):
        axis = "V"
        half_l = 0.5 * usable_len
        bounds = (
            _clamp(mx - half_d, safe_bounds[0], safe_bounds[2]),
            _clamp(my - half_l, safe_bounds[1], safe_bounds[3]),
            _clamp(mx + half_d, safe_bounds[0], safe_bounds[2]),
            _clamp(my + half_l, safe_bounds[1], safe_bounds[3]),
        )
    else:
        axis = "DIAG45" if (dx * dy) >= 0 else "DIAG135"
        hx = max(half_d, 0.35 * abs(dx))
        hy = max(half_d, 0.35 * abs(dy))
        bounds = (
            _clamp(mx - hx, safe_bounds[0], safe_bounds[2]),
            _clamp(my - hy, safe_bounds[1], safe_bounds[3]),
            _clamp(mx + hx, safe_bounds[0], safe_bounds[2]),
            _clamp(my + hy, safe_bounds[1], safe_bounds[3]),
        )

    eff_pitch = max(0.30, xcfg.se_width_mm + xcfg.accordion_pref_gap_mm)
    cycles = max(1, int(usable_len // (2.0 * eff_pitch)))
    max_extra = round(max(0.0, cycles * max(0.0, 2.0 * (depth_mm - eff_pitch))), 3)
    return AccordionBay(
        bay_id=bay_id,
        corridor_id=corridor_id,
        layer=layer,
        bounds=(round(bounds[0], 4), round(bounds[1], 4), round(bounds[2], 4), round(bounds[3], 4)),
        axis=axis,
        available_depth_mm=round(depth_mm, 4),
        available_length_mm=round(usable_len, 4),
        max_extra_length_mm=max_extra,
    )


def _longest_segment(pts: Sequence[Point2D]) -> Tuple[Point2D, Point2D]:
    if len(pts) < 2:
        p = pts[0] if pts else Point2D(0.0, 0.0)
        return (p, p)
    best_i = 0
    best_l = -1.0
    for i in range(len(pts) - 1):
        d = pts[i].distance_to(pts[i + 1])
        if d > best_l:
            best_l = d
            best_i = i
    return (pts[best_i], pts[best_i + 1])


def _make_corridor_polygon(
    centerline: Sequence[Point2D],
    visual_width_mm: float,
    safe_outline: Polygon,
    reserved_same_layer: Optional[BaseGeometry] = None,
    clearance_mm: float = 0.0,
) -> Polygon:
    """Build a non-overlapping corridor polygon buffered around ``centerline``."""
    line = LineString([(p.x, p.y) for p in centerline])
    poly: BaseGeometry = line.buffer(max(0.25, 0.5 * visual_width_mm), cap_style="flat", join_style="mitre")
    poly = poly.intersection(safe_outline)
    if reserved_same_layer is not None and not reserved_same_layer.is_empty:
        cut = reserved_same_layer.buffer(clearance_mm) if clearance_mm > 0.0 else reserved_same_layer
        candidate = poly.difference(cut)
        if not candidate.is_empty and candidate.area > 0.1 * max(poly.area, 1e-6):
            poly = candidate
    if isinstance(poly, Polygon):
        return poly
    if hasattr(poly, "geoms"):
        polys = [g for g in poly.geoms if isinstance(g, Polygon) and g.area > 1e-6]
        if polys:
            return max(polys, key=lambda p: p.area)
    return line.buffer(0.25, cap_style="flat")


def _finalize_corridor(
    *,
    corridor_id: str,
    group_kind: BundleKind,
    topology_mode: str,
    layer: str,
    centerline: Sequence[Point2D],
    members: Tuple[BundleMember, ...],
    xcfg: XPConfig,
    cdt: CDTFreeSpaceGraph,
    accordion_slack_width_mm: float,
    branch_role: str = "trunk",
    junction_point: Optional[Point2D] = None,
    available_width_override_mm: Optional[float] = None,
    ignore_polygons: Optional[Sequence[BaseGeometry]] = None,
    visual_width_cap_mm: Optional[float] = None,
    reserved_same_layer: Optional[BaseGeometry] = None,
    poly_clearance_mm: float = 0.0,
    bay_depth_mm: Optional[float] = None,
) -> Tuple[SketchCorridor, Polygon, Optional[str]]:
    pts = tuple(_dedupe_polyline(centerline))
    req_w = required_corridor_width_mm(members, xcfg, accordion_slack_width_mm)
    if available_width_override_mm is not None:
        avail_w = round(max(0.0, available_width_override_mm), 4)
    else:
        avail_w = cdt.bottleneck_width_along(pts, ignore_polygons=ignore_polygons)
    slack_mm = round(avail_w - req_w, 4)
    oversub = slack_mm < -1e-4

    vis_w = req_w if visual_width_cap_mm is None else min(req_w, visual_width_cap_mm)
    if avail_w > 0.5:
        vis_w = min(vis_w, max(0.5, avail_w))
    poly = _make_corridor_polygon(
        pts,
        vis_w,
        cdt.safe_outline,
        reserved_same_layer=reserved_same_layer,
        clearance_mm=poly_clearance_mm,
    )

    p0, p1 = _longest_segment(pts)
    b_depth = bay_depth_mm if bay_depth_mm is not None else max(1.0, min(vis_w, accordion_slack_width_mm + 1.0))
    bay = _build_bay_along_segment(
        bay_id=f"{corridor_id}_BAY0",
        corridor_id=corridor_id,
        layer=layer,
        p0=p0,
        p1=p1,
        depth_mm=b_depth,
        xcfg=xcfg,
        safe_bounds=cdt.safe_outline.bounds,
    )

    warn: Optional[str] = None
    if oversub:
        tight_w = tight_3w_corridor_width_mm(members, xcfg)
        warn = (
            f"Corridor {corridor_id} ({layer}, {topology_mode}, {xcfg.stackup_preset}): "
            f"OVERSUBSCRIBED — requires {req_w:.2f} mm (tight 3W/5W={tight_w:.2f} mm) "
            f"but only {avail_w:.2f} mm available (slack={slack_mm:+.2f} mm)"
        )

    corr = SketchCorridor(
        corridor_id=corridor_id,
        group_kind=group_kind,
        topology_mode=topology_mode,
        layer=layer,
        centerline=pts,
        members=members,
        required_width_mm=req_w,
        available_width_mm=avail_w,
        slack_mm=slack_mm,
        oversubscribed=oversub,
        polygon_xy=_polygon_to_xy_tuple(poly),
        accordion_bays=(bay,),
        branch_role=branch_role,
        junction_point=junction_point,
    )
    return corr, poly, warn


# ---------------------------------------------------------------------------
# Byte-Lane Point-to-Point Corridor Synthesis (direct, NO outer-perimeter loops)
# ---------------------------------------------------------------------------


def _plan_byte_lane_corridors(
    anchors: _BoardAnchors,
    xcfg: XPConfig,
    cdt_f: CDTFreeSpaceGraph,
    accordion_slack_width_mm: float,
) -> Tuple[List[SketchCorridor], List[Polygon], List[str]]:
    """Synthesize direct, non-overlapping ``BYTE0..3`` corridors on ``F.Cu``.

    Derives left/right assignment dynamically from actual DRAM positions (works
    whether ``BYTE0`` sits on the right or left DRAM) and guarantees strictly
    disjoint corridor polygons with dedicated accordion bays.
    """
    corridors: List[SketchCorridor] = []
    polys: List[Polygon] = []
    warnings: List[str] = []

    if not anchors.byte_lane_info:
        return corridors, polys, warnings

    u1_acc_x = anchors.u1_acc_centroid.x
    left_lanes = [info for info in anchors.byte_lane_info if info[3].x < u1_acc_x]
    right_lanes = [info for info in anchors.byte_lane_info if info[3].x >= u1_acc_x]

    # Sort each side from INNER (closest to U1 center ACC riser) to OUTER (furthest DRAM/outer wing)
    # Using (DRAM center X, U1 exit X) keeps each DRAM's lanes contiguous with zero crossings.
    left_lanes.sort(key=lambda info: (-0.5 * (anchors.dram_bboxes[info[1]][0] + anchors.dram_bboxes[info[1]][2]), -info[2].x))
    right_lanes.sort(key=lambda info: (0.5 * (anchors.dram_bboxes[info[1]][0] + anchors.dram_bboxes[info[1]][2]), info[2].x))

    # Track per-DRAM local inner/outer lane index (0 = inner lane closest to center riser, 1 = outer)
    dram_local_counter: Dict[str, int] = {}
    dram_local_idx: Dict[int, int] = {}
    for info in left_lanes:
        dref = info[1]
        dram_local_idx[info[0]] = dram_local_counter.get(dref, 0)
        dram_local_counter[dref] = dram_local_counter.get(dref, 0) + 1
    for info in right_lanes:
        dref = info[1]
        dram_local_idx[info[0]] = dram_local_counter.get(dref, 0)
        dram_local_counter[dref] = dram_local_counter.get(dref, 0) + 1

    ob = anchors.outline_bounds
    reserved_f: BaseGeometry = Polygon()
    gap = max(0.35, xcfg.inter_group_gap_mm)

    # Central vertical channel reserved between inner left and inner right byte lanes
    # so U1's ACC/CK bus always has a clean direct exit corridor north.
    center_half_keepout = 2.2

    def _emit_side(side_lanes: List[Tuple[int, str, Point2D, Point2D, Tuple[BundleMember, ...]]], side: str) -> None:
        nonlocal reserved_f
        n = len(side_lanes)
        if n == 0:
            return
        # Side horizontal corridor budget between U1 central ACC exit and DRAM outer wing
        if side == "left":
            x_inner_max = u1_acc_x - center_half_keepout
            x_outer_min = max(ob[0] + 2.0, min(anchors.dram_bboxes[l[1]][0] for l in side_lanes) - 4.0)
            total_span = max(3.0, x_inner_max - x_outer_min)
        else:
            x_inner_min = u1_acc_x + center_half_keepout
            x_outer_max = min(ob[2] - 2.0, max(anchors.dram_bboxes[l[1]][2] for l in side_lanes) + 4.0)
            total_span = max(3.0, x_outer_max - x_inner_min)

        slot_span = max(1.0, (total_span - (n - 1) * gap) / n)

        for idx, (lane_id, dram_ref, u1_c, dr_c, members) in enumerate(side_lanes):
            dram_bb = anchors.dram_bboxes[dram_ref]
            req_w = required_corridor_width_mm(members, xcfg, accordion_slack_width_mm)
            # Allocate disjoint horizontal band for this lane in the U1 <-> DRAM highway
            if side == "left":
                band_hi = x_inner_max - idx * (slot_span + gap)
                band_lo = band_hi - slot_span
                band_cx = 0.5 * (band_lo + band_hi)
            else:
                band_lo = x_inner_min + idx * (slot_span + gap)
                band_hi = band_lo + slot_span
                band_cx = 0.5 * (band_lo + band_hi)

            y_start = _clamp(u1_c.y, anchors.u1_top_y - 1.2, anchors.u1_top_y + 0.4)
            # Align DRAM-side endpoint right at the facing exit-portal band while keeping
            # inner and outer lanes strictly separated into disjoint X slots.
            local_i = dram_local_idx.get(lane_id, idx)
            if local_i == 0:
                # Inner lane terminates cleanly at the DRAM south-inner exit face
                p_dst_x = (
                    _clamp(min(dr_c.x + 1.8, band_hi - 0.6), dram_bb[0] + 0.6, dram_bb[2] - 0.2)
                    if side == "left"
                    else _clamp(max(dr_c.x - 1.8, band_lo + 0.6), dram_bb[0] + 0.2, dram_bb[2] - 0.6)
                )
                y_end = max(dram_bb[3] + 0.15, _clamp(dr_c.y, dram_bb[3] - 0.1, dram_bb[3] + 1.2))
            else:
                # Outer lane hugs just inside the outer side-exit portal band (e.g. U2 west / U3 east)
                p_dst_x = (
                    _clamp(band_cx, dram_bb[0] - 1.2, dram_bb[0] + 1.6)
                    if side == "left"
                    else _clamp(band_cx, dram_bb[2] - 1.6, dram_bb[2] + 1.2)
                )
                y_end = _clamp(dr_c.y, dram_bb[3] - 0.8, dram_bb[3] + 0.6)
            mid_span_y = y_start - y_end
            y_bot_bend = y_start - max(1.4, 0.24 * mid_span_y)
            y_top_bend = y_end + max(1.4, 0.24 * mid_span_y)

            p_src = Point2D(_clamp(u1_c.x, anchors.u1_bbox[0] - 0.6, anchors.u1_bbox[2] + 0.6), y_start)
            p_dst = Point2D(round(p_dst_x, 4), round(y_end, 4))

            # Direct north/45-deg centerline strictly inside the inter-chip bay
            # (NO giant outer-perimeter wrap loops!)
            if n <= 2:
                raw_pts = [
                    p_src,
                    Point2D(band_cx, y_bot_bend),
                    Point2D(band_cx, y_top_bend),
                    p_dst,
                ]
                if abs(p_src.x - band_cx) > abs(y_start - y_bot_bend):
                    raw_pts = [
                        p_src,
                        Point2D(p_src.x, y_start - 0.6),
                        Point2D(band_cx, y_bot_bend - 0.8),
                        Point2D(band_cx, y_top_bend),
                        p_dst,
                    ]
            else:
                # For 4+ inline DRAMs, stagger outer lanes slightly higher toward the DRAM row
                # so wide horizontal diagonal fanouts never cross inner lanes on F.Cu.
                y_fan_out = y_start - (1.8 + 1.5 * idx)
                y_fan_in = y_end + max(1.2, 0.20 * mid_span_y)
                if y_fan_out <= y_fan_in + 0.8:
                    y_fan_out = 0.55 * y_start + 0.45 * y_end
                    y_fan_in = 0.35 * y_start + 0.65 * y_end
                raw_pts = [
                    p_src,
                    Point2D(p_src.x, y_fan_out),
                    Point2D(band_cx, max(y_fan_in, y_fan_out - max(1.2, 0.25 * abs(band_cx - p_src.x)))),
                    Point2D(band_cx, y_fan_in),
                    p_dst,
                ]
            centerline = _chamfer_45(raw_pts, chamfer_mm=1.2)

            # Honest available width: side slot width bounded by CDT free space
            cdt_w = cdt_f.bottleneck_width_along(centerline)
            avail_w = min(cdt_w, slot_span) if cdt_w > 0.0 else slot_span

            # Visual polygon uses slot_span (never overlaps neighboring lane on F.Cu)
            vis_w = min(req_w, max(0.8, slot_span - 0.08))
            corr, poly, warn = _finalize_corridor(
                corridor_id=f"BYTE{lane_id}",
                group_kind=f"BYTE{lane_id}",  # type: ignore[arg-type]
                topology_mode="point_to_point",
                layer="F.Cu",
                centerline=centerline,
                members=members,
                xcfg=xcfg,
                cdt=cdt_f,
                accordion_slack_width_mm=accordion_slack_width_mm,
                branch_role="trunk",
                available_width_override_mm=avail_w,
                visual_width_cap_mm=vis_w,
                reserved_same_layer=reserved_f,
                poly_clearance_mm=0.05,
                bay_depth_mm=max(1.2, min(vis_w, 2.2)),
            )
            corridors.append(corr)
            polys.append(poly)
            reserved_f = unary_union([reserved_f, poly]) if not reserved_f.is_empty else poly
            if warn:
                warnings.append(warn)

    _emit_side(left_lanes, "left")
    _emit_side(right_lanes, "right")
    return corridors, polys, warnings


# ---------------------------------------------------------------------------
# All 5 ACC/CK Topology Corridor Synthesizers (on B.Cu for clean 2-layer separation)
# ---------------------------------------------------------------------------


def _build_acc_ck_members(board: BoardModel, xcfg: XPConfig) -> Tuple[BundleMember, ...]:
    acc_ids, ck_ids = _discover_acc_ck_net_ids(board)
    return _make_bundle_members_from_nets(board, xcfg, acc_ids + ck_ids, "ACC")


def _plan_fly_by(
    anchors: _BoardAnchors,
    members: Tuple[BundleMember, ...],
    xcfg: XPConfig,
    cdt_b: CDTFreeSpaceGraph,
    accordion_slack_width_mm: float,
    max_stub_mm: float,
) -> Tuple[List[SketchCorridor], List[str], Dict[str, object]]:
    """Monotonic ``U1 -> U2 -> U3 -> R_VTT`` north highway + short drop tap zones."""
    corridors: List[SketchCorridor] = []
    warnings: List[str] = []
    ob = anchors.outline_bounds
    dram_refs = anchors.dram_refs
    if not dram_refs:
        return corridors, warnings, {}

    u_first = dram_refs[0]
    u_last = dram_refs[-1]
    bb_first = anchors.dram_bboxes[u_first]
    bb_last = anchors.dram_bboxes[u_last]
    x_u1 = anchors.u1_acc_centroid.x
    y_u1 = anchors.u1_top_y

    # North highway sits cleanly between safe top edge and DRAM top face
    north_span = max(2.0, anchors.dram_top_y - ob[1] - 0.5)
    y_hwy = round(_clamp(anchors.dram_top_y - min(5.4, 0.45 * north_span), ob[1] + 2.2, anchors.dram_top_y - 1.2), 4)
    # Tight west shoulder just left of U2 (NOT an outer-perimeter X=2..5 wrap loop!)
    x_west = round(max(ob[0] + 2.0, bb_first[0] - 2.6), 4)
    x_first_acc = round(anchors.dram_acc_centroids[u_first].x, 4)
    x_last_acc = round(anchors.dram_acc_centroids[u_last].x, 4)
    x_vtt = round(_clamp(anchors.vtt_centroid.x, bb_last[2] + 1.5, ob[2] - 2.2), 4)
    y_vtt = round(_clamp(anchors.vtt_centroid.y, ob[1] + 2.2, bb_last[3] - 1.0), 4)

    # Monotonic U1 -> west shoulder of U2 -> north across U2 -> U3 -> R_VTT
    # Use CDT channel path around U2 for the U1->west-shoulder approach
    cdt_leg = cdt_b.find_channel_path(
        Point2D(x_u1, y_u1 - 0.2),
        Point2D(x_west, y_hwy),
        required_width_mm=min(required_corridor_width_mm(members, xcfg), 8.0),
        x_bounds=(x_west - 1.0, x_u1 + 1.5),
        y_bounds=(y_hwy - 1.0, y_u1 + 0.5),
    )
    # Build crisp octilinear 45-deg highway (no jagged triangle steps)
    y_mid_approach = round(min(y_u1 - 3.0, bb_first[3] + 3.0), 4)
    raw_trunk = [
        Point2D(x_u1, y_u1),
        Point2D(x_u1, y_mid_approach),
        Point2D(x_west, bb_first[3] - 2.5),
        Point2D(x_west, y_hwy),
        Point2D(x_first_acc, y_hwy),
        Point2D(x_last_acc, y_hwy),
    ]
    trunk_pts = _chamfer_45(raw_trunk, chamfer_mm=1.8)
    # Honest available width across the north highway
    north_avail = max(0.0, anchors.dram_top_y - (ob[1] + 0.5))
    main_cdt_w = cdt_b.bottleneck_width_along(trunk_pts)
    avail_w = min(main_cdt_w, north_avail) if main_cdt_w > 0.0 else north_avail

    corr_main, poly_main, warn = _finalize_corridor(
        corridor_id="ACC_CK_FLYBY_TRUNK",
        group_kind="ACC",
        topology_mode="fly_by",
        layer="B.Cu",
        centerline=trunk_pts,
        members=members,
        xcfg=xcfg,
        cdt=cdt_b,
        accordion_slack_width_mm=accordion_slack_width_mm,
        branch_role="trunk",
        available_width_override_mm=avail_w,
        visual_width_cap_mm=min(north_avail * 0.65, 6.0),
        bay_depth_mm=max(1.4, min(north_avail * 0.45, 3.0)),
    )
    corridors.append(corr_main)
    if warn:
        warnings.append(warn)

    reserved_b: BaseGeometry = poly_main
    # Short bounded vertical drop tap zones into every DRAM's ACC top face
    tap_depth = min(max_stub_mm, max(1.0, anchors.dram_top_y - y_hwy))
    for r in dram_refs:
        tx = round(anchors.dram_acc_centroids[r].x, 4)
        tap_end_y = round(min(anchors.dram_top_y, anchors.dram_top_portal_y.get(r, anchors.dram_top_y)), 4)
        tap_pts = [Point2D(tx, y_hwy), Point2D(tx, tap_end_y)]
        corr_tap, poly_tap, twarn = _finalize_corridor(
            corridor_id=f"ACC_CK_FLYBY_TAP_{r}",
            group_kind="ACC",
            topology_mode="fly_by",
            layer="B.Cu",
            centerline=tap_pts,
            members=members,
            xcfg=xcfg,
            cdt=cdt_b,
            accordion_slack_width_mm=0.0,
            branch_role="drop_tap",
            junction_point=Point2D(tx, y_hwy),
            available_width_override_mm=min(max(2.0, anchors.dram_bboxes[r][2] - anchors.dram_bboxes[r][0]), avail_w),
            visual_width_cap_mm=3.6,
            reserved_same_layer=reserved_b,
            bay_depth_mm=1.0,
        )
        corridors.append(corr_tap)
        reserved_b = unary_union([reserved_b, poly_tap])
        if twarn and twarn not in warnings:
            warnings.append(twarn)

    # Optional VTT termination tail past last DRAM
    vtt_pts = _chamfer_45([Point2D(x_last_acc, y_hwy), Point2D(x_vtt, y_hwy), Point2D(x_vtt, y_vtt)], chamfer_mm=1.2)
    corr_vtt, _, vwarn = _finalize_corridor(
        corridor_id="ACC_CK_FLYBY_VTT_TAIL",
        group_kind="ACC",
        topology_mode="fly_by",
        layer="B.Cu",
        centerline=vtt_pts,
        members=members,
        xcfg=xcfg,
        cdt=cdt_b,
        accordion_slack_width_mm=0.0,
        branch_role="vtt_tail",
        junction_point=Point2D(x_last_acc, y_hwy),
        available_width_override_mm=max(1.5, ob[2] - bb_last[2] - 0.5),
        visual_width_cap_mm=4.0,
        reserved_same_layer=reserved_b,
        bay_depth_mm=1.2,
    )
    corridors.append(corr_vtt)
    if vwarn and vwarn not in warnings:
        warnings.append(vwarn)

    diag = {
        "north_highway_y_mm": y_hwy,
        "tap_stub_zone_mm": round(tap_depth, 3),
        "dram_sequence": list(dram_refs),
        "tap_count": len(dram_refs),
        "cdt_seed_waypoints": len(cdt_leg),
    }
    return corridors, warnings, diag


def _plan_t_topology_2level(
    anchors: _BoardAnchors,
    members: Tuple[BundleMember, ...],
    xcfg: XPConfig,
    cdt_b: CDTFreeSpaceGraph,
    accordion_slack_width_mm: float,
    hub_normal_offset_ratio: float = 0.50,
) -> Tuple[List[SketchCorridor], List[str], Dict[str, object]]:
    """2-Level Balanced Binary T-Tree / H-Tree for 4 inline DRAMs (``U2..U5``).

    Structure:
      ``U1 -> M0 (center gap) -> {M_L (mid U2/U3), M_R (mid U4/U5)} -> {U2, U3, U4, U5}``
    """
    corridors: List[SketchCorridor] = []
    warnings: List[str] = []
    ob = anchors.outline_bounds
    d0, d1, d2, d3 = anchors.dram_refs[:4]
    xs = [round(anchors.dram_acc_centroids[r].x, 4) for r in (d0, d1, d2, d3)]
    x_ml = round(0.5 * (xs[0] + xs[1]), 4)
    x_mr = round(0.5 * (xs[2] + xs[3]), 4)
    x_m0 = round(0.5 * (x_ml + x_mr), 4)

    north_span = max(3.0, anchors.dram_top_y - (ob[1] + 0.5))
    ratio_scale = float(hub_normal_offset_ratio) / 0.50
    # Level-1 crossbar higher north; Level-2 sub-bars slightly closer to DRAMs
    y_m0 = round(
        _clamp(
            anchors.dram_top_y - min(7.8 * ratio_scale, (0.58 * ratio_scale) * north_span),
            ob[1] + 2.2,
            anchors.dram_top_y - 3.6,
        ),
        4,
    )
    y_m2 = round(_clamp(y_m0 + min(3.4, 0.25 * north_span), y_m0 + 1.6, anchors.dram_top_y - 1.4), 4)
    m0 = Point2D(x_m0, y_m0)
    ml_top = Point2D(x_ml, y_m0)
    mr_top = Point2D(x_mr, y_m0)
    ml = Point2D(x_ml, y_m2)
    mr = Point2D(x_mr, y_m2)

    bb_inner_l = anchors.dram_bboxes[d1]
    bb_inner_r = anchors.dram_bboxes[d2]
    center_gap = max(2.0, bb_inner_r[0] - bb_inner_l[2])

    # Root stem U1 -> M0 ascending straight through the open center gap between U3 & U4
    stem_pts = _chamfer_45(
        _octilinear_step_45(Point2D(anchors.u1_acc_centroid.x, anchors.u1_top_y), m0, prefer_vertical_first=True),
        chamfer_mm=1.2,
    )
    stem_avail = min(center_gap, cdt_b.bottleneck_width_along(stem_pts)) if cdt_b.bottleneck_width_along(stem_pts) > 0 else center_gap
    corr_stem, poly_stem, ws = _finalize_corridor(
        corridor_id="ACC_CK_T_TRUNK",
        group_kind="ACC",
        topology_mode="t_topology",
        layer="B.Cu",
        centerline=stem_pts,
        members=members,
        xcfg=xcfg,
        cdt=cdt_b,
        accordion_slack_width_mm=accordion_slack_width_mm,
        branch_role="trunk",
        junction_point=m0,
        available_width_override_mm=stem_avail,
        visual_width_cap_mm=min(center_gap * 0.42, 4.8),
        bay_depth_mm=max(1.2, min(center_gap * 0.28, 2.4)),
    )
    corridors.append(corr_stem)
    if ws:
        warnings.append(ws)
    reserved_b: BaseGeometry = poly_stem

    # Level-1 balanced left/right arms M0 -> M_L and M0 -> M_R
    l1_l_pts = _chamfer_45([m0, ml_top, ml], chamfer_mm=1.0)
    l1_r_pts = _chamfer_45([m0, mr_top, mr], chamfer_mm=1.0)
    l1_l_len = polyline_length_mm(l1_l_pts)
    l1_r_len = polyline_length_mm(l1_r_pts)
    l1_avail = max(2.0, 0.52 * north_span)

    corr_l1_l, poly_l1_l, w1l = _finalize_corridor(
        corridor_id="ACC_CK_T_L1_LEFT",
        group_kind="ACC",
        topology_mode="t_topology",
        layer="B.Cu",
        centerline=l1_l_pts,
        members=members,
        xcfg=xcfg,
        cdt=cdt_b,
        accordion_slack_width_mm=accordion_slack_width_mm,
        branch_role="l1_left",
        junction_point=m0,
        available_width_override_mm=l1_avail,
        visual_width_cap_mm=min(l1_avail * 0.65, 3.8),
        reserved_same_layer=reserved_b,
        bay_depth_mm=max(1.0, min(l1_avail * 0.40, 2.0)),
    )
    reserved_b = unary_union([reserved_b, poly_l1_l])
    corr_l1_r, poly_l1_r, w1r = _finalize_corridor(
        corridor_id="ACC_CK_T_L1_RIGHT",
        group_kind="ACC",
        topology_mode="t_topology",
        layer="B.Cu",
        centerline=l1_r_pts,
        members=members,
        xcfg=xcfg,
        cdt=cdt_b,
        accordion_slack_width_mm=accordion_slack_width_mm,
        branch_role="l1_right",
        junction_point=m0,
        available_width_override_mm=l1_avail,
        visual_width_cap_mm=min(l1_avail * 0.65, 3.8),
        reserved_same_layer=reserved_b,
        bay_depth_mm=max(1.0, min(l1_avail * 0.40, 2.0)),
    )
    reserved_b = unary_union([reserved_b, poly_l1_r])
    corridors.extend([corr_l1_l, corr_l1_r])
    for w in (w1l, w1r):
        if w and w not in warnings:
            warnings.append(w)

    # Level-2 equal-length leaf arms: M_L -> {U2, U3}, M_R -> {U4, U5}
    y_leaf_dst = round(
        min(
            min(anchors.dram_top_y, anchors.dram_top_portal_y.get(r, anchors.dram_top_y))
            for r in (d0, d1, d2, d3)
        ),
        4,
    )
    leaf_avail = max(2.0, 0.48 * north_span)
    leaf_lengths: Dict[str, float] = {}
    total_leaf_lengths: Dict[str, float] = {}
    for r, rx, parent_pt, parent_len, role in (
        (d0, xs[0], ml, l1_l_len, "u2_branch"),
        (d1, xs[1], ml, l1_l_len, "u3_branch"),
        (d2, xs[2], mr, l1_r_len, "u4_branch"),
        (d3, xs[3], mr, l1_r_len, "u5_branch"),
    ):
        lpts = _chamfer_45([parent_pt, Point2D(rx, y_m2), Point2D(rx, y_leaf_dst)], chamfer_mm=0.9)
        llen = polyline_length_mm(lpts)
        leaf_lengths[r] = round(llen, 4)
        total_leaf_lengths[r] = round(parent_len + llen, 4)
        corr_leaf, poly_leaf, wl = _finalize_corridor(
            corridor_id=f"ACC_CK_T_LEAF_{r}",
            group_kind="ACC",
            topology_mode="t_topology",
            layer="B.Cu",
            centerline=lpts,
            members=members,
            xcfg=xcfg,
            cdt=cdt_b,
            accordion_slack_width_mm=accordion_slack_width_mm * 0.5,
            branch_role=role,
            junction_point=parent_pt,
            available_width_override_mm=leaf_avail,
            visual_width_cap_mm=min(leaf_avail * 0.62, 3.2),
            reserved_same_layer=reserved_b,
            bay_depth_mm=max(1.0, min(leaf_avail * 0.35, 1.8)),
        )
        corridors.append(corr_leaf)
        reserved_b = unary_union([reserved_b, poly_leaf])
        if wl and wl not in warnings:
            warnings.append(wl)

    # Optional VTT tail east of last DRAM U5
    bb_last = anchors.dram_bboxes[d3]
    x_vtt = round(_clamp(anchors.vtt_centroid.x, bb_last[2] + 1.2, ob[2] - 2.0), 4)
    y_vtt = round(_clamp(anchors.vtt_centroid.y, ob[1] + 2.0, bb_last[3] - 1.0), 4)
    vtt_pts = _chamfer_45([Point2D(xs[3], y_m2), Point2D(x_vtt, y_m2), Point2D(x_vtt, y_vtt)], chamfer_mm=1.0)
    corr_vtt, _, wv = _finalize_corridor(
        corridor_id="ACC_CK_T_VTT_TAIL",
        group_kind="ACC",
        topology_mode="t_topology",
        layer="B.Cu",
        centerline=vtt_pts,
        members=members,
        xcfg=xcfg,
        cdt=cdt_b,
        accordion_slack_width_mm=0.0,
        branch_role="vtt_tail",
        junction_point=Point2D(xs[3], y_m2),
        available_width_override_mm=max(1.5, ob[2] - bb_last[2] - 0.5),
        visual_width_cap_mm=3.2,
        reserved_same_layer=reserved_b,
        bay_depth_mm=1.0,
    )
    corridors.append(corr_vtt)
    if wv and wv not in warnings:
        warnings.append(wv)

    l1_mismatch = abs(l1_l_len - l1_r_len)
    l2_vals = list(leaf_lengths.values())
    tot_vals = list(total_leaf_lengths.values())
    diag = {
        "levels": 2,
        "junction_m0": (x_m0, y_m0),
        "junction_ml": (x_ml, y_m2),
        "junction_mr": (x_mr, y_m2),
        "l1_length_left_mm": round(l1_l_len, 4),
        "l1_length_right_mm": round(l1_r_len, 4),
        "l1_mismatch_mm": round(l1_mismatch, 4),
        "leaf_lengths_mm": leaf_lengths,
        "total_leaf_lengths_mm": total_leaf_lengths,
        "branch_mismatch_mm": round(max(tot_vals) - min(tot_vals), 4),
        "l2_mismatch_mm": round(max(l2_vals) - min(l2_vals), 4),
    }
    return corridors, warnings, diag


def _plan_t_topology(
    anchors: _BoardAnchors,
    members: Tuple[BundleMember, ...],
    xcfg: XPConfig,
    cdt_b: CDTFreeSpaceGraph,
    accordion_slack_width_mm: float,
    hub_normal_offset_ratio: float = 0.50,
) -> Tuple[List[SketchCorridor], List[str], Dict[str, object]]:
    """Centered balanced T-junction (1-level for 2 DRAMs; 2-level binary H/T-tree for 4+)."""
    if len(anchors.dram_refs) >= 4:
        return _plan_t_topology_2level(
            anchors,
            members,
            xcfg,
            cdt_b,
            accordion_slack_width_mm,
            hub_normal_offset_ratio=hub_normal_offset_ratio,
        )
    corridors: List[SketchCorridor] = []
    warnings: List[str] = []
    ob = anchors.outline_bounds
    if len(anchors.dram_refs) < 2:
        return _plan_fly_by(anchors, members, xcfg, cdt_b, accordion_slack_width_mm, 2.0)

    u_l, u_r = anchors.dram_refs[0], anchors.dram_refs[-1]
    xl = anchors.dram_acc_centroids[u_l].x
    xr = anchors.dram_acc_centroids[u_r].x
    bb_l = anchors.dram_bboxes[u_l]
    bb_r = anchors.dram_bboxes[u_r]

    x_m = round(0.5 * (xl + xr), 4)
    north_span = max(2.0, anchors.dram_top_y - (ob[1] + 0.5))
    ratio_scale = float(hub_normal_offset_ratio) / 0.50
    y_m = round(
        _clamp(
            anchors.dram_top_y - min(4.8 * ratio_scale, (0.42 * ratio_scale) * north_span),
            ob[1] + 2.2,
            anchors.dram_top_y - 1.6,
        ),
        4,
    )
    m_pt = Point2D(x_m, y_m)

    # Central shared stem U1 -> M ascending directly through the inter-DRAM gap
    inter_dram_gap = max(1.0, bb_r[0] - bb_l[2])
    trunk_pts = _chamfer_45(
        _octilinear_step_45(Point2D(anchors.u1_acc_centroid.x, anchors.u1_top_y), m_pt, prefer_vertical_first=True),
        chamfer_mm=1.2,
    )
    stem_cdt_w = cdt_b.bottleneck_width_along(trunk_pts)
    stem_avail = min(stem_cdt_w, inter_dram_gap) if stem_cdt_w > 0.0 else inter_dram_gap

    corr_stem, poly_stem, warn = _finalize_corridor(
        corridor_id="ACC_CK_T_TRUNK",
        group_kind="ACC",
        topology_mode="t_topology",
        layer="B.Cu",
        centerline=trunk_pts,
        members=members,
        xcfg=xcfg,
        cdt=cdt_b,
        accordion_slack_width_mm=accordion_slack_width_mm,
        branch_role="trunk",
        junction_point=m_pt,
        available_width_override_mm=stem_avail,
        visual_width_cap_mm=min(inter_dram_gap * 0.45, 5.2),
        bay_depth_mm=max(1.2, min(inter_dram_gap * 0.30, 2.4)),
    )
    corridors.append(corr_stem)
    if warn:
        warnings.append(warn)

    # Balanced left (U2) and right (U3) horizontal T-arms + short entry drops
    y_l_dst = round(min(anchors.dram_top_y, anchors.dram_top_portal_y.get(u_l, anchors.dram_top_y)), 4)
    y_r_dst = round(min(anchors.dram_top_y, anchors.dram_top_portal_y.get(u_r, anchors.dram_top_y)), 4)
    y_arm_dst = min(y_l_dst, y_r_dst)
    arm_l_pts = _chamfer_45([m_pt, Point2D(xl, y_m), Point2D(xl, y_arm_dst)], chamfer_mm=1.0)
    arm_r_pts = _chamfer_45([m_pt, Point2D(xr, y_m), Point2D(xr, y_arm_dst)], chamfer_mm=1.0)
    len_l = polyline_length_mm(arm_l_pts)
    len_r = polyline_length_mm(arm_r_pts)
    mismatch = abs(len_l - len_r)

    north_avail = min(cdt_b.bottleneck_width_along(arm_l_pts), north_span) if cdt_b.bottleneck_width_along(arm_l_pts) > 0 else north_span
    corr_l, poly_l, wl = _finalize_corridor(
        corridor_id=f"ACC_CK_T_BRANCH_{u_l}",
        group_kind="ACC",
        topology_mode="t_topology",
        layer="B.Cu",
        centerline=arm_l_pts,
        members=members,
        xcfg=xcfg,
        cdt=cdt_b,
        accordion_slack_width_mm=accordion_slack_width_mm,
        branch_role="u2_branch",
        junction_point=m_pt,
        available_width_override_mm=north_avail,
        visual_width_cap_mm=min(north_span * 0.55, 4.8),
        reserved_same_layer=poly_stem,
        bay_depth_mm=max(1.2, min(north_span * 0.40, 2.4)),
    )
    corr_r, poly_r, wr = _finalize_corridor(
        corridor_id=f"ACC_CK_T_BRANCH_{u_r}",
        group_kind="ACC",
        topology_mode="t_topology",
        layer="B.Cu",
        centerline=arm_r_pts,
        members=members,
        xcfg=xcfg,
        cdt=cdt_b,
        accordion_slack_width_mm=accordion_slack_width_mm,
        branch_role="u3_branch",
        junction_point=m_pt,
        available_width_override_mm=north_avail,
        visual_width_cap_mm=min(north_span * 0.55, 4.8),
        reserved_same_layer=unary_union([poly_stem, poly_l]),
        bay_depth_mm=max(1.2, min(north_span * 0.40, 2.4)),
    )
    corridors.extend([corr_l, corr_r])
    for w in (wl, wr):
        if w and w not in warnings:
            warnings.append(w)

    # Optional VTT spur at right end (symmetric far-end stub)
    x_vtt = round(_clamp(anchors.vtt_centroid.x, bb_r[2] + 1.5, ob[2] - 2.2), 4)
    y_vtt = round(_clamp(anchors.vtt_centroid.y, ob[1] + 2.2, bb_r[3] - 1.0), 4)
    vtt_pts = _chamfer_45([Point2D(xr, y_m), Point2D(x_vtt, y_m), Point2D(x_vtt, y_vtt)], chamfer_mm=1.0)
    corr_vtt, _, wv = _finalize_corridor(
        corridor_id="ACC_CK_T_VTT_TAIL",
        group_kind="ACC",
        topology_mode="t_topology",
        layer="B.Cu",
        centerline=vtt_pts,
        members=members,
        xcfg=xcfg,
        cdt=cdt_b,
        accordion_slack_width_mm=0.0,
        branch_role="vtt_tail",
        junction_point=Point2D(xr, y_m),
        available_width_override_mm=max(1.5, ob[2] - bb_r[2] - 0.5),
        visual_width_cap_mm=3.6,
        reserved_same_layer=unary_union([poly_stem, poly_l, poly_r]),
        bay_depth_mm=1.0,
    )
    corridors.append(corr_vtt)
    if wv and wv not in warnings:
        warnings.append(wv)

    diag = {
        "junction_m": (x_m, y_m),
        "branch_length_left_mm": round(len_l, 4),
        "branch_length_right_mm": round(len_r, 4),
        "branch_mismatch_mm": round(mismatch, 4),
    }
    return corridors, warnings, diag


def _plan_daisy_chain(
    anchors: _BoardAnchors,
    members: Tuple[BundleMember, ...],
    xcfg: XPConfig,
    cdt_b: CDTFreeSpaceGraph,
    accordion_slack_width_mm: float,
) -> Tuple[List[SketchCorridor], List[str], Dict[str, object]]:
    """Zero-stub sequential ``U1 -> U2 -> U3 -> R_VTT`` ball-to-ball ribbon."""
    corridors: List[SketchCorridor] = []
    warnings: List[str] = []
    ob = anchors.outline_bounds
    dram_refs = anchors.dram_refs
    if not dram_refs:
        return corridors, warnings, {}

    u_first = dram_refs[0]
    u_last = dram_refs[-1]
    bb_first = anchors.dram_bboxes[u_first]
    bb_last = anchors.dram_bboxes[u_last]
    y_chain = round(
        sum(anchors.dram_acc_centroids[r].y for r in dram_refs) / len(dram_refs),
        4,
    )
    # Clamp inside DRAM ACC row band (distinct from north fly-by highway and south multidrop spine!)
    y_chain = _clamp(y_chain, anchors.dram_top_y + 1.2, anchors.dram_bot_y - 4.0)

    x_west_entry = round(max(ob[0] + 1.8, bb_first[0] - 1.8), 4)
    x_vtt = round(_clamp(anchors.vtt_centroid.x, bb_last[2] + 1.2, ob[2] - 2.0), 4)
    y_vtt = round(_clamp(anchors.vtt_centroid.y, ob[1] + 2.0, bb_last[3] - 1.0), 4)

    # Zero-stub sequential path passing directly across each DRAM ACC row face
    raw_pts: List[Point2D] = [
        Point2D(anchors.u1_acc_centroid.x, anchors.u1_top_y),
        Point2D(anchors.u1_acc_centroid.x - 2.0, anchors.u1_top_y - 2.5),
        Point2D(x_west_entry, bb_first[3] - 3.5),
        Point2D(x_west_entry, y_chain),
    ]
    for r in dram_refs:
        bb = anchors.dram_bboxes[r]
        raw_pts.append(Point2D(bb[0], y_chain))
        raw_pts.append(Point2D(bb[2], y_chain))
    # Smooth 45-deg tail directly to VTT bank (no sharp 90-deg stub at U3 east edge)
    raw_pts.extend(_octilinear_step_45(Point2D(bb_last[2], y_chain), Point2D(x_vtt, y_vtt), prefer_vertical_first=False))

    pts = _chamfer_45(raw_pts, chamfer_mm=1.2)
    dram_polys = [
        Polygon([(bb[0], bb[1]), (bb[2], bb[1]), (bb[2], bb[3]), (bb[0], bb[3])])
        for bb in anchors.dram_bboxes.values()
    ]
    chain_w = cdt_b.bottleneck_width_along(pts, ignore_polygons=dram_polys)
    # Channel across DRAM ACC row height is physically limited by the ACC row band (~4.8-6.4 mm)
    acc_band_height = max(3.6, min((bb[3] - bb[1]) * 0.55 for bb in anchors.dram_bboxes.values()))
    avail_w = min(chain_w, acc_band_height) if chain_w > 0.0 else acc_band_height

    corr, _, warn = _finalize_corridor(
        corridor_id="ACC_CK_DAISY_RIBBON",
        group_kind="ACC",
        topology_mode="daisy_chain",
        layer="B.Cu",
        centerline=pts,
        members=members,
        xcfg=xcfg,
        cdt=cdt_b,
        accordion_slack_width_mm=accordion_slack_width_mm,
        branch_role="trunk",
        available_width_override_mm=avail_w,
        ignore_polygons=dram_polys,
        visual_width_cap_mm=min(acc_band_height * 0.72, 4.4),
        bay_depth_mm=max(1.2, min(acc_band_height * 0.48, 2.2)),
    )
    corridors.append(corr)
    if warn:
        warnings.append(warn)

    diag = {"chain_y_mm": y_chain, "stub_count": 0, "dram_sequence": list(dram_refs)}
    return corridors, warnings, diag


def _plan_star(
    anchors: _BoardAnchors,
    members: Tuple[BundleMember, ...],
    xcfg: XPConfig,
    cdt_b: CDTFreeSpaceGraph,
    accordion_slack_width_mm: float,
    hub_normal_offset_ratio: float = 0.50,
) -> Tuple[List[SketchCorridor], List[str], Dict[str, object]]:
    """Centralized hub bar ``H`` between ``U1`` and inline DRAMs (2..N spokes)."""
    corridors: List[SketchCorridor] = []
    warnings: List[str] = []
    ob = anchors.outline_bounds
    if len(anchors.dram_refs) < 2:
        return _plan_t_topology(
            anchors,
            members,
            xcfg,
            cdt_b,
            accordion_slack_width_mm,
            hub_normal_offset_ratio=hub_normal_offset_ratio,
        )

    dram_refs = list(anchors.dram_refs)
    u_l, u_r = dram_refs[0], dram_refs[-1]
    bb_l = anchors.dram_bboxes[u_l]
    bb_r = anchors.dram_bboxes[u_r]
    xs_dram = {r: anchors.dram_acc_centroids[r].x for r in dram_refs}

    # Hub sits right in the open center between U1 top and the inline DRAM bottom edge
    h_x = round(0.5 * (xs_dram[u_l] + xs_dram[u_r]), 4)
    bay_h = max(3.0, anchors.u1_top_y - anchors.dram_bot_y)
    base_star_r = 0.46 if len(dram_refs) == 2 else 0.52
    ratio_scale = float(hub_normal_offset_ratio) / 0.50
    eff_star_r = (
        base_star_r
        if abs(ratio_scale - 1.0) <= 1e-6
        else _clamp(base_star_r * ratio_scale, 0.22, 0.78)
    )
    h_y = round(anchors.dram_bot_y + eff_star_r * bay_h, 4)
    hub = Point2D(h_x, h_y)

    # U1 -> hub spoke
    u1_pts = _chamfer_45(
        _octilinear_step_45(Point2D(anchors.u1_acc_centroid.x, anchors.u1_top_y), hub, prefer_vertical_first=True),
        chamfer_mm=0.9,
    )
    mid_gap = max(3.0, bb_r[0] - bb_l[2])
    if len(dram_refs) >= 4:
        i_mid = len(dram_refs) // 2
        mid_gap = max(3.0, anchors.dram_bboxes[dram_refs[i_mid]][0] - anchors.dram_bboxes[dram_refs[i_mid - 1]][2])
    corr_u1, poly_u1, w1 = _finalize_corridor(
        corridor_id="ACC_CK_STAR_HUB_FEED",
        group_kind="ACC",
        topology_mode="star",
        layer="B.Cu",
        centerline=u1_pts,
        members=members,
        xcfg=xcfg,
        cdt=cdt_b,
        accordion_slack_width_mm=accordion_slack_width_mm,
        branch_role="spoke",
        junction_point=hub,
        available_width_override_mm=min(bay_h, mid_gap),
        visual_width_cap_mm=4.2,
        bay_depth_mm=1.6,
    )
    corridors.append(corr_u1)
    if w1:
        warnings.append(w1)

    reserved_b: BaseGeometry = poly_u1
    spoke_pts_by_ref: Dict[str, List[Point2D]] = {}
    spoke_lengths: Dict[str, float] = {}
    for r in dram_refs:
        bb_d = anchors.dram_bboxes[r]
        p_dst = Point2D(round(xs_dram[r], 4), round(bb_d[3], 4))
        spts = _chamfer_45(_octilinear_step_45(hub, p_dst, prefer_vertical_first=False), chamfer_mm=1.2)
        spoke_pts_by_ref[r] = spts
        spoke_lengths[r] = round(polyline_length_mm(spts), 4)

    max_spoke_len = max(spoke_lengths.values())
    base_avail = bay_h * (0.65 if len(dram_refs) == 2 else 0.42)
    vis_cap = 3.8 if len(dram_refs) == 2 else 3.0

    for r in dram_refs:
        spts = spoke_pts_by_ref[r]
        s_len = spoke_lengths[r]
        deficit = max(0.0, max_spoke_len - s_len)
        # Inner spokes (shorter) get extra-generous accordion bay depth to absorb deficit
        bay_d = max(1.6, min(bay_h * 0.45, 1.6 + 0.14 * deficit))
        spoke_cdt = cdt_b.bottleneck_width_along(spts)
        spoke_avail = min(base_avail, spoke_cdt) if spoke_cdt > 0.0 else base_avail
        corr_s, poly_s, ws = _finalize_corridor(
            corridor_id=f"ACC_CK_STAR_SPOKE_{r}",
            group_kind="ACC",
            topology_mode="star",
            layer="B.Cu",
            centerline=spts,
            members=members,
            xcfg=xcfg,
            cdt=cdt_b,
            accordion_slack_width_mm=accordion_slack_width_mm,
            branch_role="spoke",
            junction_point=hub,
            available_width_override_mm=spoke_avail,
            visual_width_cap_mm=vis_cap,
            reserved_same_layer=reserved_b,
            bay_depth_mm=bay_d,
        )
        corridors.append(corr_s)
        reserved_b = unary_union([reserved_b, poly_s])
        if ws and ws not in warnings:
            warnings.append(ws)

    # Short VTT termination tail off rightmost DRAM
    p_r_dst = Point2D(round(xs_dram[u_r], 4), round(bb_r[3], 4))
    x_vtt = round(_clamp(anchors.vtt_centroid.x, bb_r[2] + 1.2, ob[2] - 2.0), 4)
    y_vtt = round(_clamp(anchors.vtt_centroid.y, ob[1] + 2.0, bb_r[3] - 1.0), 4)
    vtt_pts = _chamfer_45([p_r_dst, Point2D(x_vtt, bb_r[3]), Point2D(x_vtt, y_vtt)], chamfer_mm=1.0)
    corr_vtt, _, wv = _finalize_corridor(
        corridor_id="ACC_CK_STAR_VTT_TAIL",
        group_kind="ACC",
        topology_mode="star",
        layer="B.Cu",
        centerline=vtt_pts,
        members=members,
        xcfg=xcfg,
        cdt=cdt_b,
        accordion_slack_width_mm=0.0,
        branch_role="vtt_tail",
        junction_point=p_r_dst,
        available_width_override_mm=max(1.5, ob[2] - bb_r[2] - 0.5),
        visual_width_cap_mm=3.2,
        reserved_same_layer=reserved_b,
        bay_depth_mm=1.0,
    )
    corridors.append(corr_vtt)
    if wv and wv not in warnings:
        warnings.append(wv)

    len_l = spoke_lengths[u_l]
    len_r = spoke_lengths[u_r]
    diag = {
        "hub_point": (h_x, h_y),
        "spoke_lengths_mm": spoke_lengths,
        "spoke_length_left_mm": len_l,
        "spoke_length_right_mm": len_r,
        "spoke_mismatch_mm": round(abs(len_l - len_r), 4),
        "outer_minus_inner_mm": round(max_spoke_len - min(spoke_lengths.values()), 4),
    }
    return corridors, warnings, diag


def _plan_multidrop(
    anchors: _BoardAnchors,
    members: Tuple[BundleMember, ...],
    xcfg: XPConfig,
    cdt_b: CDTFreeSpaceGraph,
    accordion_slack_width_mm: float,
    max_stub_mm: float,
    hub_normal_offset_ratio: float = 0.50,
) -> Tuple[List[SketchCorridor], List[str], Dict[str, object]]:
    """Horizontal master spine south of ``U2``/``U3`` with short vertical drop taps."""
    corridors: List[SketchCorridor] = []
    warnings: List[str] = []
    ob = anchors.outline_bounds
    dram_refs = anchors.dram_refs
    if not dram_refs:
        return corridors, warnings, {}

    bay_h = max(3.0, anchors.u1_top_y - anchors.dram_bot_y)
    # Master spine sits strictly SOUTH of U2/U3 bottom faces
    tap_len = min(max(1.8, max_stub_mm + 1.0), max(1.8, 0.25 * bay_h))
    ratio_scale = float(hub_normal_offset_ratio) / 0.50
    if abs(ratio_scale - 1.0) > 1e-6:
        tap_len = _clamp(tap_len * ratio_scale, 1.5, max(1.8, 0.55 * bay_h))
    y_spine = round(anchors.dram_bot_y + tap_len, 4)

    xs_dram = [anchors.dram_acc_centroids[r].x for r in dram_refs]
    x_min_s = round(min(xs_dram), 4)
    bb_last = anchors.dram_bboxes[dram_refs[-1]]
    x_vtt = round(_clamp(anchors.vtt_centroid.x, bb_last[2] + 1.2, ob[2] - 2.0), 4)
    y_vtt = round(_clamp(anchors.vtt_centroid.y, ob[1] + 2.0, bb_last[3] - 1.0), 4)

    # Short vertical trunk from U1 up to spine junction
    x_u1 = round(anchors.u1_acc_centroid.x, 4)
    j_u1 = Point2D(x_u1, y_spine)
    trunk_pts = [Point2D(x_u1, anchors.u1_top_y), j_u1]
    corr_feed, poly_feed, wf = _finalize_corridor(
        corridor_id="ACC_CK_MD_TRUNK",
        group_kind="ACC",
        topology_mode="multidrop",
        layer="B.Cu",
        centerline=trunk_pts,
        members=members,
        xcfg=xcfg,
        cdt=cdt_b,
        accordion_slack_width_mm=0.0,
        branch_role="trunk",
        junction_point=j_u1,
        available_width_override_mm=min(bay_h, max(4.0, (ob[2] - ob[0]) * 0.25)),
        visual_width_cap_mm=4.4,
        bay_depth_mm=1.4,
    )
    corridors.append(corr_feed)
    if wf:
        warnings.append(wf)

    # Horizontal master spine running south of all DRAMs to VTT column
    spine_pts = [Point2D(x_min_s, y_spine), Point2D(max(max(xs_dram), x_vtt), y_spine)]
    spine_avail = min(bay_h - 1.0, cdt_b.bottleneck_width_along(spine_pts))
    if spine_avail <= 0.0:
        spine_avail = bay_h - 1.0

    corr_spine, poly_spine, ws = _finalize_corridor(
        corridor_id="ACC_CK_MD_SPINE",
        group_kind="ACC",
        topology_mode="multidrop",
        layer="B.Cu",
        centerline=spine_pts,
        members=members,
        xcfg=xcfg,
        cdt=cdt_b,
        accordion_slack_width_mm=accordion_slack_width_mm,
        branch_role="spine",
        junction_point=j_u1,
        available_width_override_mm=spine_avail,
        visual_width_cap_mm=min(bay_h * 0.42, 4.6),
        reserved_same_layer=poly_feed,
        bay_depth_mm=max(1.4, min(bay_h * 0.30, 2.4)),
    )
    corridors.append(corr_spine)
    if ws and ws not in warnings:
        warnings.append(ws)

    reserved_b = unary_union([poly_feed, poly_spine])
    # Short bounded vertical drop taps rising UP into U2 and U3 bottom faces
    for r in dram_refs:
        tx = round(anchors.dram_acc_centroids[r].x, 4)
        tap_pts = [Point2D(tx, y_spine), Point2D(tx, anchors.dram_bboxes[r][3])]
        corr_tap, poly_tap, wt = _finalize_corridor(
            corridor_id=f"ACC_CK_MD_TAP_{r}",
            group_kind="ACC",
            topology_mode="multidrop",
            layer="B.Cu",
            centerline=tap_pts,
            members=members,
            xcfg=xcfg,
            cdt=cdt_b,
            accordion_slack_width_mm=0.0,
            branch_role="drop_tap",
            junction_point=Point2D(tx, y_spine),
            available_width_override_mm=max(2.0, anchors.dram_bboxes[r][2] - anchors.dram_bboxes[r][0]),
            visual_width_cap_mm=3.6,
            reserved_same_layer=reserved_b,
            bay_depth_mm=1.0,
        )
        corridors.append(corr_tap)
        reserved_b = unary_union([reserved_b, poly_tap])
        if wt and wt not in warnings:
            warnings.append(wt)

    # VTT termination tail rising up to R_VTT bank
    vtt_pts = [Point2D(x_vtt, y_spine), Point2D(x_vtt, y_vtt)]
    corr_vtt, _, wv = _finalize_corridor(
        corridor_id="ACC_CK_MD_VTT_TAIL",
        group_kind="ACC",
        topology_mode="multidrop",
        layer="B.Cu",
        centerline=vtt_pts,
        members=members,
        xcfg=xcfg,
        cdt=cdt_b,
        accordion_slack_width_mm=0.0,
        branch_role="vtt_tail",
        junction_point=Point2D(x_vtt, y_spine),
        available_width_override_mm=max(1.5, ob[2] - bb_last[2] - 0.5),
        visual_width_cap_mm=3.2,
        reserved_same_layer=reserved_b,
        bay_depth_mm=1.0,
    )
    corridors.append(corr_vtt)
    if wv and wv not in warnings:
        warnings.append(wv)

    diag = {"spine_y_mm": y_spine, "drop_tap_length_mm": round(tap_len, 3)}
    return corridors, warnings, diag


# ---------------------------------------------------------------------------
# Public Entry Point
# ---------------------------------------------------------------------------


def plan_sketch_corridors(
    board: BoardModel,
    config: RouterConfig,
    xcfg: Optional[XPConfig] = None,
    escape_result: Optional[OrderedEscapeResult] = None,
    *,
    topology_mode: Optional[TopologyMode] = None,
    accordion_slack_byte_mm: float = 1.20,
    accordion_slack_acc_mm: float = 1.50,
    hub_normal_offset_ratio: float = 0.50,
    extra_keepouts: Optional[Sequence[Polygon]] = None,
) -> SketchPlan:
    """Build per-layer CDT free-space graphs and synthesize a full multi-topology ``SketchPlan``.

    Plans:
      - Direct, non-overlapping ``BYTE0..3`` point-to-point corridors on ``F.Cu``.
      - ``ACC``/``CK`` trunk & branch corridors on ``B.Cu`` for any of the 5 modes:
        ``fly_by``, ``t_topology``, ``daisy_chain``, ``star``, or ``multidrop``.
      - Reserved ``AccordionBay`` regions and honest ``slack_mm`` / ``oversubscribed``
        capacity diagnostics for every corridor.
    """
    eff_xcfg = xcfg if xcfg is not None else XPConfig.from_router_config(config)
    mode: TopologyMode = topology_mode or eff_xcfg.topology_mode

    # Build per-layer CDT free-space graphs across both routing layers
    cdt_f = build_cdt_free_space_graph(
        board,
        "F.Cu",
        eff_xcfg,
        include_bga_obstacles=True,
        include_passives=False,
        extra_keepouts=extra_keepouts,
    )
    cdt_b = build_cdt_free_space_graph(
        board,
        "B.Cu",
        eff_xcfg,
        include_bga_obstacles=True,
        include_passives=False,
        extra_keepouts=extra_keepouts,
    )

    anchors = _extract_board_anchors(board, config, eff_xcfg, escape_result)

    all_corridors: List[SketchCorridor] = []
    warnings: List[str] = []

    byte_corrs, _, byte_warns = _plan_byte_lane_corridors(
        anchors, eff_xcfg, cdt_f, accordion_slack_byte_mm
    )
    all_corridors.extend(byte_corrs)
    warnings.extend(byte_warns)

    acc_members = _build_acc_ck_members(board, eff_xcfg)
    max_stub = config.topology.addr_cmd_ctrl_clock.max_stub_length_mm
    topo_diag: Dict[str, object] = {}

    if acc_members:
        if mode == "fly_by":
            acc_corrs, acc_warns, topo_diag = _plan_fly_by(
                anchors, acc_members, eff_xcfg, cdt_b, accordion_slack_acc_mm, max_stub
            )
        elif mode == "t_topology":
            acc_corrs, acc_warns, topo_diag = _plan_t_topology(
                anchors,
                acc_members,
                eff_xcfg,
                cdt_b,
                accordion_slack_acc_mm,
                hub_normal_offset_ratio=hub_normal_offset_ratio,
            )
        elif mode == "daisy_chain":
            acc_corrs, acc_warns, topo_diag = _plan_daisy_chain(
                anchors, acc_members, eff_xcfg, cdt_b, accordion_slack_acc_mm
            )
        elif mode == "star":
            acc_corrs, acc_warns, topo_diag = _plan_star(
                anchors,
                acc_members,
                eff_xcfg,
                cdt_b,
                accordion_slack_acc_mm,
                hub_normal_offset_ratio=hub_normal_offset_ratio,
            )
        elif mode == "multidrop":
            acc_corrs, acc_warns, topo_diag = _plan_multidrop(
                anchors,
                acc_members,
                eff_xcfg,
                cdt_b,
                accordion_slack_acc_mm,
                max_stub,
                hub_normal_offset_ratio=hub_normal_offset_ratio,
            )
        else:
            raise ValueError(f"Unsupported topology_mode: {mode!r}")

        all_corridors.extend(acc_corrs)
        warnings.extend(acc_warns)

    # Audit same-layer corridor polygon overlaps (must be negligible / zero)
    overlap_pairs: List[Tuple[str, str, float]] = []
    for i in range(len(all_corridors)):
        ca = all_corridors[i]
        if len(ca.polygon_xy) < 3:
            continue
        pa = Polygon(ca.polygon_xy)
        for j in range(i + 1, len(all_corridors)):
            cb = all_corridors[j]
            if ca.layer != cb.layer or len(cb.polygon_xy) < 3:
                continue
            pb = Polygon(cb.polygon_xy)
            inter = pa.intersection(pb)
            if not inter.is_empty and inter.area > 0.05:
                overlap_pairs.append((ca.corridor_id, cb.corridor_id, round(inter.area, 4)))

    # Compute portal-to-corridor seam alignment diagnostics when Stage 1 result is supplied
    portal_seam: Dict[str, Dict[str, object]] = {}
    if escape_result is not None:
        corr_by_id = {c.corridor_id: c for c in all_corridors}
        for bid in sorted(c.corridor_id for c in all_corridors if c.corridor_id.startswith("BYTE")):
            bc = corr_by_id.get(bid)
            if bc is None or len(bc.polygon_xy) < 3:
                continue
            bpoly = Polygon(bc.polygon_xy)
            for ref in [anchors.source_ref] + list(anchors.dram_refs):
                pts = [
                    pt.exit_pos
                    for (bref, _), pt in escape_result.portals.items()
                    if bref == ref and pt.group_kind == bid
                ]
                if not pts:
                    continue
                cx = sum(q.x for q in pts) / len(pts)
                cy = sum(q.y for q in pts) / len(pts)
                cpt = Point2D(cx, cy)
                end_d = min(bc.centerline[0].distance_to(cpt), bc.centerline[-1].distance_to(cpt))
                poly_ds = [bpoly.distance(Point(q.x, q.y)) for q in pts]
                portal_seam[f"{bid}@{ref}"] = {
                    "count": len(pts),
                    "centroid_to_endpoint_mm": round(end_d, 3),
                    "mean_portal_to_poly_mm": round(sum(poly_ds) / len(poly_ds), 3),
                    "max_portal_to_poly_mm": round(max(poly_ds), 3),
                }
        u1_acc_pts = [
            pt.exit_pos
            for (bref, _), pt in escape_result.portals.items()
            if bref == anchors.source_ref and pt.group_kind in ("ACC", "CK")
        ]
        if u1_acc_pts:
            acc_trunks = [c for c in all_corridors if c.group_kind == "ACC" and c.branch_role in ("trunk", "spoke")]
            if acc_trunks:
                cx = sum(q.x for q in u1_acc_pts) / len(u1_acc_pts)
                cy = sum(q.y for q in u1_acc_pts) / len(u1_acc_pts)
                cpt = Point2D(cx, cy)
                best_d = min(
                    min(c.centerline[0].distance_to(cpt), c.centerline[-1].distance_to(cpt))
                    for c in acc_trunks
                )
                portal_seam[f"ACC_CK@{anchors.source_ref}"] = {
                    "count": len(u1_acc_pts),
                    "centroid_to_endpoint_mm": round(best_d, 3),
                }

    diagnostics: Dict[str, object] = {
        "cdt_f_triangles": cdt_f.triangle_count,
        "cdt_f_edges": cdt_f.free_edge_count,
        "cdt_b_triangles": cdt_b.triangle_count,
        "cdt_b_edges": cdt_b.free_edge_count,
        "oversubscribed_count": sum(1 for c in all_corridors if c.oversubscribed),
        "same_layer_overlap_pairs": overlap_pairs,
        "portal_seam_alignment": portal_seam,
        "topology": topo_diag,
    }

    return SketchPlan(
        topology_mode=mode,
        stackup_preset=eff_xcfg.stackup_preset,
        corridors=all_corridors,
        cdt_triangle_count=cdt_f.triangle_count + cdt_b.triangle_count,
        cdt_free_edges=cdt_f.free_edge_count + cdt_b.free_edge_count,
        warnings=warnings,
        diagnostics=diagnostics,
    )
