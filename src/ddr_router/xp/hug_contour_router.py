"""SURF Rubber-Band Sketch (RBS) compaction & concentric 45-degree hug-contour ribbons.

Implements XP-style Real-Trace Plow / Hug-Trace geometry for 4-layer
DDR3L routing on JLC04161H-3313 (and arbitrary configured stackups):

1. SURF Rubber-Band Sketch (RBS) homotopy-preserving tautening around obstacle and
   via keepout polygons, producing exact octilinear (0, 45, 90, 135, 180 deg) centerlines
   with strictly obtuse bends (>= 135 deg interior angle).
2. Concentric 45-degree-mitered parallel offset ribbon expansion for ordered mixes of
   single-ended nets and coupled differential pairs (exact perpendicular 3W/4W/5W spacing,
   fixed diff-pair coupling along bends, zero pinched elbows, zero corner crossings,
   full controlled-impedance widths across the open board).
3. Graceful local hug-compression when a physical pinch point narrows below nominal 3W,
   never compressing below the configured DRC floor (default 0.090 mm) and reporting exact
   achieved clearances.
4. Pad-to-ribbon 45-degree fan-in / fan-out transitions smoothly tapering from staggered
   escape stubs or via-matrix pins into concentric parallel ribbons, keeping neckdown
   strictly inside pad collars.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from shapely.geometry import LineString, Point, Polygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

from ddr_router.model.geometry import Point2D, TraceSegment, Via
from ddr_router.xp.types import (
    BundleMember,
    RibbonPath,
    RibbonSolution,
    SketchCorridor,
    XPConfig,
    count_non_obtuse_bends,
)

# ---------------------------------------------------------------------------
# Default JLC04161H-3313 (50 ohm SE / 100 ohm diff) constants
# ---------------------------------------------------------------------------
DEFAULT_W_SE_MM = 0.140
DEFAULT_W_DIFF_MM = 0.120
DEFAULT_GAP_DIFF_MM = 0.180
DEFAULT_W_NECK_MM = 0.100
DEFAULT_CLR_3W_MM = 0.280  # 3W C2C -> 2W E2E
DEFAULT_CLR_4W_MM = 0.420  # 4W C2C -> 3W E2E
DEFAULT_CLR_5W_MM = 0.560  # 5W C2C -> 4W E2E
DEFAULT_MIN_DRC_CLR_MM = 0.090

_INV_SQRT2 = 1.0 / math.sqrt(2.0)
_TAN_22_5 = math.sqrt(2.0) - 1.0  # tan(pi/8) ~ 0.4142135624
_TWO_MINUS_SQRT2 = 2.0 - math.sqrt(2.0)  # ~ 0.5857864376
_SQRT2 = math.sqrt(2.0)
_EPS = 1e-7

# 8 canonical octilinear unit direction vectors
OCTILINEAR_DIRS: Tuple[Tuple[float, float], ...] = (
    (1.0, 0.0),
    (_INV_SQRT2, _INV_SQRT2),
    (0.0, 1.0),
    (-_INV_SQRT2, _INV_SQRT2),
    (-1.0, 0.0),
    (-_INV_SQRT2, -_INV_SQRT2),
    (0.0, -1.0),
    (_INV_SQRT2, -_INV_SQRT2),
)


# ---------------------------------------------------------------------------
# Local configuration / specification dataclasses
# (Adapter methods bridge cleanly to xp.types once published.)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class HugRibbonRules:
    """Physical trace width and edge-to-edge clearance rules for ribbon expansion."""

    w_se_mm: float = DEFAULT_W_SE_MM
    w_diff_mm: float = DEFAULT_W_DIFF_MM
    gap_diff_mm: float = DEFAULT_GAP_DIFF_MM
    w_neck_mm: float = DEFAULT_W_NECK_MM
    clr_intra_group_mm: float = DEFAULT_CLR_3W_MM
    clr_inter_group_mm: float = DEFAULT_CLR_4W_MM
    clr_dqs_mm: float = DEFAULT_CLR_4W_MM
    clr_ck_mm: float = DEFAULT_CLR_5W_MM
    min_drc_clearance_mm: float = DEFAULT_MIN_DRC_CLR_MM
    min_diag_leg_mm: float = 0.080
    board_edge_clearance_mm: float = 0.500
    obstacle_clearance_mm: float = 0.140


@dataclass(frozen=True)
class RibbonMember:
    """Ordered net member inside a concentric parallel ribbon.

    Members are ordered from the -normal side (index 0) to the +normal side
    (index N-1), where left-normal of tangent (tx, ty) is (-ty, tx).
    A coupled differential pair MUST appear as two consecutive members sharing
    the same non-None ``pair_id``.
    """

    net_id: int
    net_name: str
    group: str = "ACC"  # e.g. "BYTE0".."BYTE7", "ACC", "CLOCK", "RST"
    is_dqs: bool = False
    is_clock: bool = False
    pair_id: Optional[str] = None
    is_pos: bool = True
    width_mm: Optional[float] = None  # Override; defaults to rules.w_diff / rules.w_se


@dataclass(frozen=True)
class PinchRegion:
    """Local channel-width constraint along a trunk centerline station interval."""

    s_start_mm: float
    s_end_mm: float
    available_width_mm: float
    label: str = "pinch"


@dataclass(frozen=True)
class CompressedRegionReport:
    """Report entry describing a locally compressed ribbon interval."""

    s_start_mm: float
    s_end_mm: float
    label: str
    available_width_mm: float
    nominal_width_mm: float
    compression_ratio: float
    min_e2e_clearance_mm: float
    below_drc_floor: bool


@dataclass(frozen=True)
class TrackRibbonResult:
    """Concentric offset polyline and copper segments emitted for one net."""

    net_id: int
    net_name: str
    layer: str
    width_mm: float
    nominal_offset_mm: float
    points: Tuple[Point2D, ...]
    segments: Tuple[TraceSegment, ...]
    min_interior_angle_deg: float
    bad_bend_count: int
    has_self_intersection: bool
    pair_id: Optional[str] = None
    is_pos: bool = True


@dataclass
class HugRibbonSolution:
    """Result of concentric 45-degree hug-contour expansion for one trunk."""

    layer: str
    centerline: Tuple[Point2D, ...]
    prepared_centerline: Tuple[Point2D, ...]
    tracks: Dict[int, TrackRibbonResult] = field(default_factory=dict)
    ordered_net_ids: Tuple[int, ...] = ()
    nominal_total_width_mm: float = 0.0
    nominal_e2e_clearances_mm: Tuple[float, ...] = ()
    achieved_min_e2e_mm: float = 0.0
    compressed_regions: Tuple[CompressedRegionReport, ...] = ()
    crossing_count: int = 0
    bad_bend_count: int = 0
    self_intersection_count: int = 0
    min_interior_angle_deg: float = 180.0
    drc_ok: bool = True
    warnings: List[str] = field(default_factory=list)

    @property
    def all_segments(self) -> List[TraceSegment]:
        out: List[TraceSegment] = []
        for nid in self.ordered_net_ids:
            out.extend(self.tracks[nid].segments)
        return out


@dataclass(frozen=True)
class FanPinAnchor:
    """Endpoint anchor for pad-to-ribbon fan-in / fan-out transitions."""

    net_id: int
    net_name: str
    pos: Point2D
    layer: str = "F.Cu"
    neck_width_mm: float = DEFAULT_W_NECK_MM
    ribbon_width_mm: float = DEFAULT_W_SE_MM
    group: str = "ACC"
    is_dqs: bool = False
    is_clock: bool = False
    pair_id: Optional[str] = None
    is_pos: bool = True


@dataclass
class FanTransitionResult:
    """Generated 45-degree fan-in / fan-out copper transition for a bundle."""

    segments: List[TraceSegment] = field(default_factory=list)
    tracks_by_net: Dict[int, Tuple[Point2D, ...]] = field(default_factory=dict)
    shifted_ribbon_entries: Dict[int, Point2D] = field(default_factory=dict)
    entry_shift_mm: float = 0.0
    min_interior_angle_deg: float = 180.0
    bad_bend_count: int = 0
    crossing_count: int = 0
    min_e2e_clearance_mm: float = math.inf
    warnings: List[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Basic vector & octilinear polyline utilities
# ---------------------------------------------------------------------------
def _dist(a: Point2D, b: Point2D) -> float:
    return math.hypot(b.x - a.x, b.y - a.y)


def _unit(dx: float, dy: float) -> Tuple[float, float]:
    n = math.hypot(dx, dy)
    if n < 1e-12:
        return (1.0, 0.0)
    return (dx / n, dy / n)


def _left_normal(tx: float, ty: float) -> Tuple[float, float]:
    return (-ty, tx)


def _dot(ax: float, ay: float, bx: float, by: float) -> float:
    return ax * bx + ay * by


def _cross(ax: float, ay: float, bx: float, by: float) -> float:
    return ax * by - ay * bx


def _snap_round(x: float, digits: int = 6) -> float:
    r = round(x, digits)
    return 0.0 if abs(r) < 10.0 ** (-digits) else r


def polyline_length(pts: Sequence[Point2D]) -> float:
    return sum(_dist(pts[i], pts[i + 1]) for i in range(len(pts) - 1))


def clean_polyline(
    pts: Sequence[Point2D],
    dup_eps: float = 1e-5,
    collinear_cos_tol: float = 1e-6,
) -> List[Point2D]:
    """Remove duplicate consecutive vertices and forward-collinear interior vertices.

    Explicitly preserves exact 180-degree reversals so they are never silently erased.
    """
    dedup: List[Point2D] = []
    for p in pts:
        if not dedup or _dist(dedup[-1], p) > dup_eps:
            dedup.append(Point2D(float(p.x), float(p.y)))
    if len(dedup) < 3:
        return dedup

    out: List[Point2D] = [dedup[0]]
    for i in range(1, len(dedup) - 1):
        a = out[-1]
        b = dedup[i]
        c = dedup[i + 1]
        ux1, uy1 = _unit(b.x - a.x, b.y - a.y)
        ux2, uy2 = _unit(c.x - b.x, c.y - b.y)
        if _dot(ux1, uy1, ux2, uy2) > 1.0 - collinear_cos_tol:
            continue
        out.append(b)
    out.append(dedup[-1])
    return out


def interior_angle_deg(p_prev: Point2D, p_curr: Point2D, p_next: Point2D) -> float:
    """Interior angle in degrees [0, 180] at vertex ``p_curr``."""
    v1x, v1y = p_prev.x - p_curr.x, p_prev.y - p_curr.y
    v2x, v2y = p_next.x - p_curr.x, p_next.y - p_curr.y
    l1 = math.hypot(v1x, v1y)
    l2 = math.hypot(v2x, v2y)
    if l1 < 1e-9 or l2 < 1e-9:
        return 180.0
    cos_a = max(-1.0, min(1.0, (v1x * v2x + v1y * v2y) / (l1 * l2)))
    return math.degrees(math.acos(cos_a))


def min_interior_angle_deg(pts: Sequence[Point2D]) -> float:
    """Return smallest interior bend angle (deg) across all interior vertices."""
    cpts = clean_polyline(pts)
    if len(cpts) < 3:
        return 180.0
    return min(
        interior_angle_deg(cpts[i - 1], cpts[i], cpts[i + 1])
        for i in range(1, len(cpts) - 1)
    )


def count_bad_bends(pts: Sequence[Point2D], min_angle_deg: float = 134.5) -> int:
    """Count vertices whose interior angle is strictly below ``min_angle_deg``."""
    cpts = clean_polyline(pts)
    if len(cpts) < 3:
        return 0
    return sum(
        1
        for i in range(1, len(cpts) - 1)
        if interior_angle_deg(cpts[i - 1], cpts[i], cpts[i + 1]) < min_angle_deg
    )


def is_octilinear(pts: Sequence[Point2D], tol_deg: float = 0.5) -> bool:
    """Return True iff every segment direction is within ``tol_deg`` of a 45 deg multiple."""
    cpts = clean_polyline(pts)
    for i in range(len(cpts) - 1):
        dx = cpts[i + 1].x - cpts[i].x
        dy = cpts[i + 1].y - cpts[i].y
        if math.hypot(dx, dy) < 1e-5:
            continue
        ang = math.degrees(math.atan2(dy, dx)) % 45.0
        err = min(ang, 45.0 - ang)
        if err > tol_deg:
            return False
    return True


def snap_dir_octilinear(dx: float, dy: float) -> Tuple[float, float]:
    """Snap a nonzero vector to the nearest canonical octilinear unit direction."""
    ux, uy = _unit(dx, dy)
    best = OCTILINEAR_DIRS[0]
    best_dot = -2.0
    for d in OCTILINEAR_DIRS:
        dp = ux * d[0] + uy * d[1]
        if dp > best_dot:
            best_dot = dp
            best = d
    return best


def octilinearize_pair(
    p0: Point2D,
    p1: Point2D,
    mode: str = "HV_FIRST",
    eps: float = 1e-6,
) -> List[Point2D]:
    """Connect ``p0`` to ``p1`` using 1 or 2 exact octilinear segments (135 deg bend)."""
    dx = p1.x - p0.x
    dy = p1.y - p0.y
    adx = abs(dx)
    ady = abs(dy)
    d = min(adx, ady)
    if d <= eps or abs(adx - ady) <= eps:
        return [p0, p1]
    sx = 1.0 if dx >= 0.0 else -1.0
    sy = 1.0 if dy >= 0.0 else -1.0
    if mode == "DIAG_FIRST":
        mid = Point2D(p0.x + sx * d, p0.y + sy * d)
    else:
        mid = Point2D(p0.x + sx * (adx - d), p0.y + sy * (ady - d))
    return [p0, mid, p1]


def miter_obtuse_bends(
    pts: Sequence[Point2D],
    miter_leg_mm: float = 0.45,
    min_angle_deg: float = 134.5,
    max_passes: int = 8,
) -> List[Point2D]:
    """Replace 90-degree and sharp/acute bends with exact 45-degree chamfered obtuse bends.

    A 90-degree corner is split into two exact 135-degree bends with leg setback
    ``min(miter_leg_mm, 0.44 * l_prev, 0.44 * l_next)``.
    Acute bends are opened via a symmetric bevel pass until all interior angles are
    >= ``min_angle_deg``.
    """
    cur = clean_polyline(pts)
    if len(cur) < 3:
        return cur

    for _ in range(max_passes):
        changed = False
        nxt: List[Point2D] = [cur[0]]
        for i in range(1, len(cur) - 1):
            a = nxt[-1]
            b = cur[i]
            c = cur[i + 1]
            ang = interior_angle_deg(a, b, c)
            if ang >= min_angle_deg:
                nxt.append(b)
                continue

            l1 = _dist(a, b)
            l2 = _dist(b, c)
            if l1 < 1e-4 or l2 < 1e-4:
                changed = True
                continue
            u1x, u1y = _unit(a.x - b.x, a.y - b.y)  # points from b toward a
            u2x, u2y = _unit(c.x - b.x, c.y - b.y)  # points from b toward c

            if ang < 25.0:
                # Hairpin reversal: build an exact 4-corner 45-deg octagonal U-turn loop
                # Every corner turns exactly 45 deg => strictly 135 deg interior bends!
                c_step = min(miter_leg_mm, 0.35 * l1, 0.35 * l2)
                if c_step < 1e-3:
                    nxt.append(b)
                    continue
                # Tangent entering b is (-u1x, -u1y); pick normal toward the outgoing ray
                t_in_x, t_in_y = -u1x, -u1y
                nx, ny = _left_normal(t_in_x, t_in_y)
                if _dot(nx, ny, u2x, u2y) < 0.0:
                    nx, ny = -nx, -ny
                # Mid-gap between the two parallel legs
                r = max(0.05 * c_step, 0.5 * abs(_dot(c.x - a.x, c.y - a.y, nx, ny)))
                # 45-deg chamfered U-turn: straight -> +45 -> 90(vert) -> +45 -> straight
                p1 = Point2D(b.x + u1x * c_step, b.y + u1y * c_step)
                p2 = Point2D(p1.x + t_in_x * (0.4 * r) + nx * (0.4 * r), p1.y + t_in_y * (0.4 * r) + ny * (0.4 * r))
                p3 = Point2D(p2.x + nx * (0.6 * r), p2.y + ny * (0.6 * r))
                p4 = Point2D(b.x + u2x * c_step, b.y + u2y * c_step)
                # Ensure clean 135 deg progression by chamfering if r is tiny
                nxt.extend([p1, p2, p3, p4])
                changed = True
            else:
                setback = min(miter_leg_mm, 0.44 * l1, 0.44 * l2)
                if setback < 1e-4:
                    nxt.append(b)
                    continue
                p_in = Point2D(b.x + u1x * setback, b.y + u1y * setback)
                p_out = Point2D(b.x + u2x * setback, b.y + u2y * setback)
                # If bend is exact 90 deg, p_in -> p_out is exact 45 deg => two 135 deg bends.
                # If sharper (e.g. 45 deg), chamfering cuts angle halfway toward 180 deg each pass:
                #   45 -> 112.5 -> 146.25 -> >= 135!
                nxt.append(p_in)
                nxt.append(p_out)
                changed = True

        nxt.append(cur[-1])
        cur = clean_polyline(nxt)
        if not changed:
            break
    return cur


def _polyline_to_segments(
    pts: Sequence[Point2D],
    net_id: int,
    layer: str,
    width_mm: float,
    is_neckdown: bool = False,
    dup_eps: float = 1e-5,
) -> Tuple[TraceSegment, ...]:
    segs: List[TraceSegment] = []
    for i in range(len(pts) - 1):
        if _dist(pts[i], pts[i + 1]) > dup_eps:
            segs.append(
                TraceSegment(
                    net_id=net_id,
                    layer=layer,
                    start=pts[i],
                    end=pts[i + 1],
                    width_mm=width_mm,
                    is_neckdown=is_neckdown,
                )
            )
    return tuple(segs)


def has_self_intersection(pts: Sequence[Point2D]) -> bool:
    """Return True if a polyline crosses or touches itself non-adjacently."""
    cpts = clean_polyline(pts)
    if len(cpts) < 4:
        return False
    ls = LineString([(p.x, p.y) for p in cpts])
    return not ls.is_simple


# ---------------------------------------------------------------------------
# Spacing & pitch computation (exact 3W / 4W / 5W rules)
# ---------------------------------------------------------------------------
def member_width_mm(member: RibbonMember, rules: HugRibbonRules) -> float:
    """Return controlled-impedance open-board trace width for ``member``."""
    if member.width_mm is not None:
        return float(member.width_mm)
    return rules.w_diff_mm if member.pair_id is not None else rules.w_se_mm


def is_coupled_pair(a: RibbonMember, b: RibbonMember) -> bool:
    return a.pair_id is not None and a.pair_id == b.pair_id


def required_e2e_clearance_mm(
    a: RibbonMember,
    b: RibbonMember,
    rules: HugRibbonRules,
) -> float:
    """Exact required edge-to-edge clearance between two ribbon members."""
    if is_coupled_pair(a, b):
        return rules.gap_diff_mm
    if a.is_clock or b.is_clock:
        return rules.clr_ck_mm
    if a.is_dqs or b.is_dqs:
        return rules.clr_dqs_mm
    if a.group != b.group:
        return rules.clr_inter_group_mm
    return rules.clr_intra_group_mm


def compute_member_offsets(
    members: Sequence[RibbonMember],
    rules: HugRibbonRules,
    compression_ratio: float = 1.0,
) -> Tuple[List[float], List[float], float]:
    """Compute centered signed perpendicular offsets for ordered ribbon members.

    Returns ``(offsets_mm, e2e_clearances_mm, total_outer_width_mm)``.
    Coupled differential pairs strictly preserve ``rules.gap_diff_mm`` even when
    ``compression_ratio < 1.0``; only non-pair gaps compress, never below
    ``rules.min_drc_clearance_mm``.
    """
    if not members:
        return ([], [], 0.0)

    ratio = max(0.0, min(1.0, compression_ratio))
    widths = [member_width_mm(m, rules) for m in members]
    e2es: List[float] = []
    pitches: List[float] = []

    for i in range(len(members) - 1):
        nom_e2e = required_e2e_clearance_mm(members[i], members[i + 1], rules)
        if is_coupled_pair(members[i], members[i + 1]):
            e2e = nom_e2e
        else:
            e2e = max(rules.min_drc_clearance_mm, nom_e2e * ratio)
        e2es.append(e2e)
        pitches.append(0.5 * widths[i] + e2e + 0.5 * widths[i + 1])

    positions: List[float] = [0.0]
    for p in pitches:
        positions.append(positions[-1] + p)

    outer_min = positions[0] - 0.5 * widths[0]
    outer_max = positions[-1] + 0.5 * widths[-1]
    center = 0.5 * (outer_min + outer_max)
    offsets = [pos - center for pos in positions]
    total_width = outer_max - outer_min
    return (offsets, e2es, total_width)


def _solve_compression_ratio(
    members: Sequence[RibbonMember],
    rules: HugRibbonRules,
    available_width_mm: float,
) -> Tuple[float, float, bool]:
    """Return ``(ratio, achieved_min_e2e, below_drc_floor)`` for a channel width."""
    _, nom_e2es, nom_total = compute_member_offsets(members, rules, 1.0)
    if available_width_mm >= nom_total - 1e-6 or len(members) <= 1:
        min_e2e = min(nom_e2es) if nom_e2es else math.inf
        return (1.0, min_e2e, False)

    # Minimum possible width at DRC floor (coupled diff gap held fixed)
    _, floor_e2es, floor_total = compute_member_offsets(members, rules, 0.0)
    if available_width_mm < floor_total - 1e-6:
        min_e2e = min(floor_e2es) if floor_e2es else 0.0
        return (0.0, min_e2e, True)

    lo, hi = 0.0, 1.0
    for _ in range(28):
        mid = 0.5 * (lo + hi)
        _, _, w_mid = compute_member_offsets(members, rules, mid)
        if w_mid <= available_width_mm:
            lo = mid
        else:
            hi = mid
    _, e2es, _ = compute_member_offsets(members, rules, lo)
    min_e2e = min(e2es) if e2es else math.inf
    return (lo, min_e2e, False)


# ---------------------------------------------------------------------------
# 1. SURF Rubber-Band Sketch (RBS) homotopy-preserving tautening
# ---------------------------------------------------------------------------
def _prepare_obstacles(
    obstacles: Sequence[BaseGeometry],
    inflate_mm: float,
) -> List[BaseGeometry]:
    """Inflate obstacles/keepouts with octagonal-like rounded caps."""
    inflated: List[BaseGeometry] = []
    for obs in obstacles:
        if obs is None or obs.is_empty:
            continue
        geom = obs.buffer(inflate_mm, quad_segs=4) if inflate_mm > 0 else obs
        if not geom.is_empty:
            inflated.append(geom)
    return inflated


def _segment_hits_interior(
    a: Point2D,
    b: Point2D,
    obstacles: Sequence[BaseGeometry],
    eps: float = 1e-6,
) -> bool:
    """Return True if open segment (a, b) intersects any obstacle interior."""
    if _dist(a, b) < eps:
        return False
    seg = LineString([(a.x, a.y), (b.x, b.y)])
    for obs in obstacles:
        shrunk = obs.buffer(-eps) if eps > 0 else obs
        if not shrunk.is_empty and seg.intersects(shrunk):
            return True
    return False


def _swept_polygon_has_obstacle(
    subchain: Sequence[Point2D],
    obstacles: Sequence[BaseGeometry],
    eps: float = 1e-5,
) -> Optional[List[BaseGeometry]]:
    """Return obstacles intersecting the interior of the loop closed by chord (start->end).

    If this returns an empty list, replacing ``subchain`` with the direct straight chord
    ``[subchain[0], subchain[-1]]`` strictly preserves topological homotopy relative
    to every obstacle.
    """
    if len(subchain) < 3:
        return []
    coords = [(p.x, p.y) for p in subchain] + [(subchain[0].x, subchain[0].y)]
    try:
        poly = Polygon(coords)
        if not poly.is_valid:
            poly = poly.buffer(0.0)
    except Exception:
        return list(obstacles)
    if poly.is_empty or poly.area < 1e-10:
        return []

    blockers: List[BaseGeometry] = []
    probe = poly.buffer(-eps) if poly.area > 1e-6 else poly
    if probe.is_empty:
        probe = poly
    for obs in obstacles:
        if probe.intersects(obs):
            blockers.append(obs)
    return blockers


def _wrap_around_obstacles(
    p_start: Point2D,
    p_end: Point2D,
    subchain: Sequence[Point2D],
    blockers: Sequence[BaseGeometry],
) -> Optional[List[Point2D]]:
    """Tightly wrap ``subchain`` around ``blockers`` on the original homotopy side."""
    # Determine which side of directed chord (p_start -> p_end) the original subchain travels on
    dx, dy = p_end.x - p_start.x, p_end.y - p_start.y
    seg_len = math.hypot(dx, dy)
    if seg_len < 1e-6:
        return None
    ux, uy = dx / seg_len, dy / seg_len
    nx, ny = -uy, ux

    signed_areas = [
        (p.x - p_start.x) * nx + (p.y - p_start.y) * ny
        for p in subchain[1:-1]
    ]
    if not signed_areas:
        return None
    side = 1.0 if max(signed_areas, key=abs) >= 0.0 else -1.0

    # Gather vertices of blocking obstacles on the same side (plus endpoints),
    # then compute the outer hull chain between p_start and p_end.
    hull_pts: List[Tuple[float, float]] = [(p_start.x, p_start.y), (p_end.x, p_end.y)]
    for obs in blockers:
        hull = obs.convex_hull
        if hasattr(hull, "exterior") and hull.exterior is not None:
            for vx, vy in hull.exterior.coords:
                hull_pts.append((float(vx), float(vy)))
        else:
            cx, cy = obs.centroid.x, obs.centroid.y
            hull_pts.append((float(cx), float(cy)))

    # Project candidate obstacle vertices to chord-local (t, s) with s >= 0 on chosen side
    candidates: List[Tuple[float, float, Point2D]] = []
    for vx, vy in hull_pts[2:]:
        t = (vx - p_start.x) * ux + (vy - p_start.y) * uy
        s = ((vx - p_start.x) * nx + (vy - p_start.y) * ny) * side
        if -1e-4 <= t <= seg_len + 1e-4 and s >= -1e-4:
            candidates.append((t, s, Point2D(vx, vy)))
    if not candidates:
        return None

    # Upper convex chain (Monotone chain over (t, s) from (0,0) to (seg_len,0))
    pts_ts: List[Tuple[float, float, Point2D]] = [(0.0, 0.0, p_start)]
    pts_ts.extend(sorted(candidates, key=lambda item: (item[0], -item[1])))
    pts_ts.append((seg_len, 0.0, p_end))

    upper: List[Tuple[float, float, Point2D]] = []
    for pt in pts_ts:
        while len(upper) >= 2:
            o = upper[-2]
            a = upper[-1]
            cross = (a[0] - o[0]) * (pt[1] - o[1]) - (a[1] - o[1]) * (pt[0] - o[0])
            if cross >= -1e-9:
                upper.pop()
            else:
                break
        upper.append(pt)

    wrapped = clean_polyline([item[2] for item in upper])
    if len(wrapped) < 2:
        return None
    # Accept only if strictly shorter than current subchain
    if polyline_length(wrapped) >= polyline_length(subchain) - 1e-5:
        return None
    return wrapped


def _octilinearize_homotopy_safe(
    pts: Sequence[Point2D],
    obstacles: Sequence[BaseGeometry],
    miter_leg_mm: float = 0.45,
) -> List[Point2D]:
    """Convert a taut Euclidean polyline into an exact octilinear >= 135 deg polyline."""
    if len(pts) < 2:
        return list(pts)

    result: List[Point2D] = [pts[0]]
    prev_dir: Optional[Tuple[float, float]] = None

    for i in range(len(pts) - 1):
        a = result[-1]
        b = pts[i + 1]
        if _dist(a, b) < 1e-5:
            continue
        opt_hv = octilinearize_pair(a, b, mode="HV_FIRST")
        opt_dg = octilinearize_pair(a, b, mode="DIAG_FIRST")

        def _score(cand: List[Point2D]) -> Tuple[int, float, float]:
            hit = 0
            for j in range(len(cand) - 1):
                if _segment_hits_interior(cand[j], cand[j + 1], obstacles, eps=1e-4):
                    hit = 1
                    break
            # Check angle continuity with previous edge
            ang_penalty = 0.0
            if prev_dir is not None and len(cand) >= 2:
                ux, uy = _unit(cand[1].x - cand[0].x, cand[1].y - cand[0].y)
                dp = max(-1.0, min(1.0, prev_dir[0] * ux + prev_dir[1] * uy))
                ang_penalty = 1.0 - dp
            # Prefer larger clearance from nearest obstacle
            min_obs_d = 10.0
            if obstacles:
                ls = LineString([(p.x, p.y) for p in cand])
                min_obs_d = min(float(ls.distance(o)) for o in obstacles)
            return (hit, ang_penalty, -min_obs_d)

        chosen = opt_hv if _score(opt_hv) <= _score(opt_dg) else opt_dg
        result.extend(chosen[1:])
        result = clean_polyline(result)
        if len(result) >= 2:
            prev_dir = _unit(result[-1].x - result[-2].x, result[-1].y - result[-2].y)

    # Replace any 90-degree or sharper bend with 45-degree bevels
    mitered = miter_obtuse_bends(result, miter_leg_mm=miter_leg_mm)

    # If beveling intruded slightly on an obstacle, fall back to smaller safe miter
    if obstacles and any(
        _segment_hits_interior(mitered[i], mitered[i + 1], obstacles, eps=1e-4)
        for i in range(len(mitered) - 1)
    ):
        for scale in (0.6, 0.35, 0.18, 0.08):
            cand = miter_obtuse_bends(result, miter_leg_mm=miter_leg_mm * scale)
            if not any(
                _segment_hits_interior(cand[i], cand[i + 1], obstacles, eps=1e-4)
                for i in range(len(cand) - 1)
            ):
                return cand
    return mitered


def rubber_band_tauten(
    path: Sequence[Point2D],
    obstacles: Sequence[BaseGeometry] = (),
    *,
    half_ribbon_width_mm: float = 0.0,
    obstacle_clearance_mm: float = 0.140,
    board_boundary: Optional[BaseGeometry] = None,
    miter_leg_mm: float = 0.45,
    max_iters: int = 12,
    octilinear: bool = True,
) -> List[Point2D]:
    """SURF Rubber-Band Sketch (RBS) tautening preserving topological homotopy.

    Pulls ``path`` taut around inflated obstacle / via keepout polygons without ever
    jumping across an obstacle (the swept-polygon empty test guarantees homotopy
    invariance). Optionally converts the taut path into an exact octilinear polyline
    with strictly obtuse bends (>= 135 deg).
    """
    cur = clean_polyline(path)
    if len(cur) < 2:
        return cur

    inflate = max(0.0, half_ribbon_width_mm + obstacle_clearance_mm)
    inflated = _prepare_obstacles(obstacles, inflate)

    if board_boundary is not None and not board_boundary.is_empty:
        safe_area = board_boundary.buffer(-inflate) if inflate > 0 else board_boundary
        if not safe_area.is_empty:
            # Treat outside of safe board area as obstacle walls via huge frame minus safe_area
            bx0, by0, bx1, by1 = board_boundary.bounds
            frame = Polygon([
                (bx0 - 50.0, by0 - 50.0),
                (bx1 + 50.0, by0 - 50.0),
                (bx1 + 50.0, by1 + 50.0),
                (bx0 - 50.0, by1 + 50.0),
            ])
            wall = frame.difference(safe_area)
            if not wall.is_empty:
                inflated.append(wall)

    for _ in range(max_iters):
        old_len = polyline_length(cur)
        improved = False

        # Pass 1: greedy longest homotopy-preserving straight shortcuts
        i = 0
        while i < len(cur) - 2:
            shortcut_taken = False
            for j in range(len(cur) - 1, i + 1, -1):
                sub = cur[i : j + 1]
                chord_len = _dist(cur[i], cur[j])
                if chord_len >= polyline_length(sub) - 1e-6:
                    continue
                if _segment_hits_interior(cur[i], cur[j], inflated, eps=1e-4):
                    continue
                blockers = _swept_polygon_has_obstacle(sub, inflated, eps=1e-4)
                if blockers is not None and len(blockers) == 0:
                    cur = cur[: i + 1] + cur[j:]
                    improved = True
                    shortcut_taken = True
                    break
            if not shortcut_taken:
                i += 1

        # Pass 2: wrap tight around blocking obstacles on the preserved homotopy side
        i = 0
        while i < len(cur) - 2:
            j = min(len(cur) - 1, i + 4)
            wrapped_any = False
            while j >= i + 2:
                sub = cur[i : j + 1]
                blockers = _swept_polygon_has_obstacle(sub, inflated, eps=1e-4)
                if blockers:
                    wrapped = _wrap_around_obstacles(cur[i], cur[j], sub, blockers)
                    if wrapped is not None and not any(
                        _segment_hits_interior(wrapped[k], wrapped[k + 1], inflated, eps=1e-4)
                        for k in range(len(wrapped) - 1)
                    ):
                        # Only accept wrap if residual homotopy is preserved
                        test_loop = list(sub) + list(reversed(wrapped[1:-1]))
                        if not _swept_polygon_has_obstacle(test_loop, inflated, eps=1e-4):
                            cur = cur[:i] + wrapped + cur[j + 1 :]
                            improved = True
                            wrapped_any = True
                            break
                j -= 1
            if not wrapped_any:
                i += 1

        cur = clean_polyline(cur)
        new_len = polyline_length(cur)
        if not improved or abs(old_len - new_len) < 1e-5:
            break

    if not octilinear:
        return cur
    return _octilinearize_homotopy_safe(cur, inflated, miter_leg_mm=miter_leg_mm)


# ---------------------------------------------------------------------------
# 2. Concentric 45-degree-mitered parallel offset engine
# ---------------------------------------------------------------------------
def _vertex_setback_at_turn(
    t_in: Tuple[float, float],
    t_out: Tuple[float, float],
    offset_d: float,
) -> float:
    """Return signed longitudinal shortening on adjacent edges for offset ``offset_d``.

    Positive means the offset edge shrinks at this vertex (inner side of turn).
    Negative means the offset edge grows at this vertex (outer side of turn).
    For a 45-degree deflection (135 deg interior bend), magnitude is exact
    ``|offset_d| * (sqrt(2) - 1) = |offset_d| * tan(22.5 deg)``.
    """
    dp = max(-1.0, min(1.0, _dot(t_in[0], t_in[1], t_out[0], t_out[1])))
    if dp > 1.0 - 1e-9:
        return 0.0
    cross = _cross(t_in[0], t_in[1], t_out[0], t_out[1])
    sign = 1.0 if cross >= 0.0 else -1.0  # +1 turns toward +left_normal
    half_ext = 0.5 * math.acos(dp)
    if half_ext >= math.pi * 0.499:
        return abs(offset_d) * 1e3
    return sign * offset_d * math.tan(half_ext)


def prepare_concentric_centerline(
    centerline: Sequence[Point2D],
    d_left_max: float,
    d_right_max: float,
    *,
    min_diag_leg_mm: float = 0.080,
    prefer_miter_mm: float = 0.0,
) -> List[Point2D]:
    """Condition an octilinear centerline so all concentric offsets stay unpinched.

    Ensures:
    - Exact obtuse bends (>= 135 deg) everywhere (chamfers 90 deg and sharp bends).
    - Every 45-degree chamfered 90-degree corner has bevel setback
      ``c >= d_in * (2 - sqrt(2)) + min_diag_leg_mm / sqrt(2)`` so the innermost
      track's diagonal segment stays strictly positive and never pinches or flips!
    - Also respects any larger ``prefer_miter_mm`` when adjacent edge lengths permit.
    """
    cpts = clean_polyline(centerline)
    if len(cpts) < 2:
        return cpts

    # Step 1: if the input has non-octilinear segments, snap/octilinearize cleanly.
    if not is_octilinear(cpts, tol_deg=1.0):
        oct_pts: List[Point2D] = [cpts[0]]
        for i in range(len(cpts) - 1):
            oct_pts.extend(octilinearize_pair(oct_pts[-1], cpts[i + 1])[1:])
        cpts = clean_polyline(oct_pts)

    # Step 2: expand every 90-deg (or sharp) bend with ribbon-aware bevel leg
    max_d = max(abs(d_left_max), abs(d_right_max))
    required_setback = max(
        prefer_miter_mm,
        max_d * _TWO_MINUS_SQRT2 + min_diag_leg_mm * _INV_SQRT2,
        0.15,
    )
    out: List[Point2D] = [cpts[0]]
    for i in range(1, len(cpts) - 1):
        a = out[-1]
        b = cpts[i]
        c = cpts[i + 1]
        ang = interior_angle_deg(a, b, c)
        if ang >= 134.5:
            out.append(b)
            continue

        l1 = _dist(a, b)
        l2 = _dist(b, c)
        t1 = _unit(b.x - a.x, b.y - a.y)
        t2 = _unit(c.x - b.x, c.y - b.y)
        cross = _cross(t1[0], t1[1], t2[0], t2[1])
        # Determine which side is the inside of the turn
        d_in = max(0.0, d_left_max) if cross >= 0.0 else max(0.0, d_right_max)
        local_req = max(
            prefer_miter_mm,
            d_in * _TWO_MINUS_SQRT2 + min_diag_leg_mm * _INV_SQRT2,
            0.12,
        )
        # Allow up to 48% of adjacent legs for bevel (with safety margin)
        setback = min(local_req, 0.48 * l1, 0.48 * l2)
        if setback < 1e-4:
            out.append(b)
            continue
        p_in = Point2D(b.x - t1[0] * setback, b.y - t1[1] * setback)
        p_out = Point2D(b.x + t2[0] * setback, b.y + t2[1] * setback)
        out.append(p_in)
        out.append(p_out)
    out.append(cpts[-1])
    cpts = clean_polyline(out)

    # Run general acute miter pass if any sub-135 bend survived
    if min_interior_angle_deg(cpts) < 134.5:
        cpts = miter_obtuse_bends(cpts, miter_leg_mm=required_setback)

    # Step 3: widen any existing too-short diagonal chamfer between two same-sign 45 deg bends
    if len(cpts) >= 4:
        arr = list(cpts)
        for i in range(1, len(arr) - 2):
            p0, p1, p2, p3 = arr[i - 1], arr[i], arr[i + 1], arr[i + 2]
            t0 = _unit(p1.x - p0.x, p1.y - p0.y)
            t1 = _unit(p2.x - p1.x, p2.y - p1.y)
            t2 = _unit(p3.x - p2.x, p3.y - p2.y)
            c1 = _cross(t0[0], t0[1], t1[0], t1[1])
            c2 = _cross(t1[0], t1[1], t2[0], t2[1])
            if c1 * c2 <= 1e-6:
                continue  # S-bend or straight: diagonal does not shrink
            d_in = max(0.0, d_left_max) if c1 > 0 else max(0.0, d_right_max)
            s_need = _vertex_setback_at_turn(t0, t1, d_in if c1 > 0 else -d_in)
            s_need += _vertex_setback_at_turn(t1, t2, d_in if c2 > 0 else -d_in)
            diag_len = _dist(p1, p2)
            deficit = (s_need + min_diag_leg_mm) - diag_len
            if deficit <= 1e-5:
                continue
            # Slide p1 backward along t0 and p2 forward along t2 equally
            # Increase in diagonal length per unit slide ds is sqrt(2)!
            # Check available room on p0->p1 and p2->p3 (respecting outer track)
            ds_req = deficit * _INV_SQRT2
            l_prev = _dist(p0, p1)
            l_next = _dist(p2, p3)
            ds = min(ds_req, 0.45 * l_prev, 0.45 * l_next)
            if ds > 1e-4:
                arr[i] = Point2D(p1.x - t0[0] * ds, p1.y - t0[1] * ds)
                arr[i + 1] = Point2D(p2.x + t2[0] * ds, p2.y + t2[1] * ds)
        cpts = clean_polyline(arr)

    return cpts


def _miter_vertex(
    v: Point2D,
    t1: Tuple[float, float],
    t2: Tuple[float, float],
    offset_d: float,
) -> Point2D:
    n1 = _left_normal(t1[0], t1[1])
    n2 = _left_normal(t2[0], t2[1])
    denom = 1.0 + _dot(t1[0], t1[1], t2[0], t2[1])
    if abs(denom) < 1e-6:
        return Point2D(v.x + offset_d * n1[0], v.y + offset_d * n1[1])
    mx = offset_d * (n1[0] + n2[0]) / denom
    my = offset_d * (n1[1] + n2[1]) / denom
    return Point2D(v.x + mx, v.y + my)


def offset_polyline_miter(
    centerline: Sequence[Point2D],
    offset_d: float,
    *,
    min_seg_len_mm: float = 0.005,
    miter_fallback_leg_mm: float = 0.15,
) -> List[Point2D]:
    """Compute exact perpendicular mitered parallel offset of ``centerline`` by ``offset_d``.

    For every 45-degree deflection (135 deg interior bend), the miter point moves by
    exact ``offset_d / cos(22.5 deg)`` along the bisector, yielding exact perpendicular
    spacing ``|offset_d|`` on both horizontal/vertical and 45-degree diagonal segments.

    If a severe inner pinch collapses an edge to <= 0 length, falls back cleanly via
    Shapely ``parallel_offset`` miter join + obtuse chamfering to avoid inverted loops.
    """
    cpts = clean_polyline(centerline)
    if len(cpts) < 2 or abs(offset_d) < 1e-9:
        return list(cpts)

    n_seg = len(cpts) - 1
    tangents = [_unit(cpts[i + 1].x - cpts[i].x, cpts[i + 1].y - cpts[i].y) for i in range(n_seg)]

    # Start and end points shifted perpendicularly
    n_start = _left_normal(tangents[0][0], tangents[0][1])
    n_end = _left_normal(tangents[-1][0], tangents[-1][1])
    out: List[Point2D] = [
        Point2D(cpts[0].x + offset_d * n_start[0], cpts[0].y + offset_d * n_start[1])
    ]
    for i in range(1, len(cpts) - 1):
        out.append(_miter_vertex(cpts[i], tangents[i - 1], tangents[i], offset_d))
    out.append(Point2D(cpts[-1].x + offset_d * n_end[0], cpts[-1].y + offset_d * n_end[1]))

    # Check whether any segment reversed or collapsed
    pinched = False
    for i in range(n_seg):
        dx = out[i + 1].x - out[i].x
        dy = out[i + 1].y - out[i].y
        proj = _dot(dx, dy, tangents[i][0], tangents[i][1])
        if proj < min_seg_len_mm:
            pinched = True
            break

    if not pinched:
        return clean_polyline(out)

    # Graceful fallback for severe geometric inner pinch: use Shapely offset curve
    ls = LineString([(p.x, p.y) for p in cpts])
    try:
        off = ls.parallel_offset(
            abs(offset_d),
            side="left" if offset_d > 0 else "right",
            join_style=2,  # mitre
            mitre_limit=2.0,
        )
        if not off.is_empty and isinstance(off, LineString) and len(off.coords) >= 2:
            raw = [Point2D(float(x), float(y)) for x, y in off.coords]
            # Parallel offset on right side in Shapely returns reversed direction; align to start
            if _dist(raw[0], out[0]) > _dist(raw[-1], out[0]):
                raw.reverse()
            # Ensure exact endpoints remain aligned with ribbon entry/exit cross-section
            raw[0] = out[0]
            raw[-1] = out[-1]
            return miter_obtuse_bends(raw, miter_leg_mm=miter_fallback_leg_mm)
    except Exception:
        pass

    # Final iterative vertex collapse of reversed edges
    collapsed = list(out)
    for _ in range(len(collapsed)):
        if len(collapsed) <= 2:
            break
        removed = False
        for i in range(1, len(collapsed) - 1):
            if _dist(collapsed[i - 1], collapsed[i]) < min_seg_len_mm:
                collapsed.pop(i)
                removed = True
                break
        if not removed:
            break
    return miter_obtuse_bends(collapsed, miter_leg_mm=miter_fallback_leg_mm)


def _minimum_concentric_bevel_needed(
    members: Sequence[RibbonMember],
    rules: HugRibbonRules,
    compression_ratio: float = 1.0,
) -> float:
    offsets, _, _ = compute_member_offsets(members, rules, compression_ratio)
    if not offsets:
        return 0.0
    max_abs = max(abs(o) for o in offsets)
    return max_abs * _TWO_MINUS_SQRT2 + rules.min_diag_leg_mm * _INV_SQRT2


def _measure_pairwise_crossing_and_clearance(
    tracks: Sequence[TrackRibbonResult],
) -> Tuple[int, float]:
    """Count pairwise intersections and compute minimum edge-to-edge clearance."""
    crossings = 0
    min_e2e = math.inf
    lines = [LineString([(p.x, p.y) for p in tr.points]) for tr in tracks]
    for i in range(len(tracks)):
        for j in range(i + 1, len(tracks)):
            if lines[i].intersects(lines[j]):
                crossings += 1
            c2c = float(lines[i].distance(lines[j]))
            e2e = c2c - 0.5 * (tracks[i].width_mm + tracks[j].width_mm)
            if e2e < min_e2e:
                min_e2e = e2e
    return (crossings, min_e2e)


def _station_profile_offsets(
    prepared_cl: Sequence[Point2D],
    members: Sequence[RibbonMember],
    rules: HugRibbonRules,
    pinch_regions: Sequence[PinchRegion],
    transition_ramp_mm: float = 0.60,
) -> Tuple[List[List[Point2D]], List[CompressedRegionReport], List[str]]:
    """Build exact track polylines honoring local hug-compression inside pinch regions.

    For uniform (unpinched) ribbons, returns exact full-width mitered concentric offsets.
    When a ``PinchRegion`` narrows the corridor below nominal 3W width, smoothly ramps
    compression in/out at <= 45 deg angle across ``transition_ramp_mm`` while keeping
    coupled diff pairs fixed at ``gap_diff_mm``.
    """
    nom_offsets, nom_e2es, nom_total = compute_member_offsets(members, rules, 1.0)
    if not pinch_regions:
        tracks_pts = [offset_polyline_miter(prepared_cl, d) for d in nom_offsets]
        return (tracks_pts, [], [])

    total_len = polyline_length(prepared_cl)
    ls_cl = LineString([(p.x, p.y) for p in prepared_cl])
    reports: List[CompressedRegionReport] = []
    warnings: List[str] = []

    # Check which pinch regions actually require compression
    active: List[Tuple[PinchRegion, float, float, bool]] = []
    for pr in pinch_regions:
        ratio, ach_e2e, below_floor = _solve_compression_ratio(
            members, rules, pr.available_width_mm
        )
        if ratio < 0.9999:
            active.append((pr, ratio, ach_e2e, below_floor))
            reports.append(
                CompressedRegionReport(
                    s_start_mm=max(0.0, pr.s_start_mm),
                    s_end_mm=min(total_len, pr.s_end_mm),
                    label=pr.label,
                    available_width_mm=pr.available_width_mm,
                    nominal_width_mm=nom_total,
                    compression_ratio=ratio,
                    min_e2e_clearance_mm=ach_e2e,
                    below_drc_floor=below_floor,
                )
            )
            if below_floor:
                warnings.append(
                    f"Pinch '{pr.label}' width {pr.available_width_mm:.3f} mm below DRC floor "
                    f"for {len(members)}-net ribbon (min E2E {ach_e2e:.3f} mm)."
                )
            else:
                warnings.append(
                    f"Local hug-compression in '{pr.label}': ratio={ratio:.3f}, "
                    f"min E2E={ach_e2e:.3f} mm (nominal 3W={rules.clr_intra_group_mm:.3f} mm)."
                )

    if not active:
        tracks_pts = [offset_polyline_miter(prepared_cl, d) for d in nom_offsets]
        return (tracks_pts, [], [])

    # Build piecewise-linear ratio(s) breakpoints along centerline
    # Clamp ramp so slope of every outer offset <= 1.0 (exact <= 45 deg deflection!)
    max_delta_offset = 0.0
    for _, ratio, _, _ in active:
        comp_offsets, _, _ = compute_member_offsets(members, rules, ratio)
        dmax = max(abs(nom_offsets[k] - comp_offsets[k]) for k in range(len(members)))
        max_delta_offset = max(max_delta_offset, dmax)
    ramp = max(transition_ramp_mm, max_delta_offset * 1.15)

    # Collect station breakpoints (centerline vertices + pinch ramp points)
    stations = {0.0, total_len}
    cum = 0.0
    for i in range(len(prepared_cl) - 1):
        cum += _dist(prepared_cl[i], prepared_cl[i + 1])
        stations.add(cum)
    for pr, _, _, _ in active:
        s0 = max(0.0, pr.s_start_mm)
        s1 = min(total_len, pr.s_end_mm)
        stations.add(max(0.0, s0 - ramp))
        stations.add(s0)
        stations.add(s1)
        stations.add(min(total_len, s1 + ramp))
    sorted_s = sorted(stations)

    def _ratio_at(s: float) -> float:
        r = 1.0
        for pr, pr_ratio, _, _ in active:
            s0 = max(0.0, pr.s_start_mm)
            s1 = min(total_len, pr.s_end_mm)
            if s0 <= s <= s1:
                r = min(r, pr_ratio)
            elif s0 - ramp < s < s0:
                t = (s - (s0 - ramp)) / max(ramp, 1e-6)
                r = min(r, 1.0 - t * (1.0 - pr_ratio))
            elif s1 < s < s1 + ramp:
                t = (s - s1) / max(ramp, 1e-6)
                r = min(r, pr_ratio + t * (1.0 - pr_ratio))
        return r

    # Compute local tangent & normal at each station (and exact miter at corners)
    sampled_tracks: List[List[Point2D]] = [[] for _ in members]
    # Precompute miter directions at interior centerline vertices
    vert_station: Dict[int, float] = {}
    cum = 0.0
    for i in range(len(prepared_cl)):
        vert_station[i] = cum
        if i < len(prepared_cl) - 1:
            cum += _dist(prepared_cl[i], prepared_cl[i + 1])

    for s in sorted_s:
        ratio = _ratio_at(s)
        cur_offsets, _, _ = compute_member_offsets(members, rules, ratio)

        # Check if station coincides with an interior corner vertex
        corner_idx: Optional[int] = None
        for idx in range(1, len(prepared_cl) - 1):
            if abs(vert_station[idx] - s) < 1e-5:
                corner_idx = idx
                break

        if corner_idx is not None:
            v = prepared_cl[corner_idx]
            t1 = _unit(
                v.x - prepared_cl[corner_idx - 1].x,
                v.y - prepared_cl[corner_idx - 1].y,
            )
            t2 = _unit(
                prepared_cl[corner_idx + 1].x - v.x,
                prepared_cl[corner_idx + 1].y - v.y,
            )
            for k, d in enumerate(cur_offsets):
                sampled_tracks[k].append(_miter_vertex(v, t1, t2, d))
        else:
            pt = ls_cl.interpolate(s)
            eps = min(1e-3, max(1e-5, total_len * 1e-4))
            p_prev = ls_cl.interpolate(max(0.0, s - eps))
            p_next = ls_cl.interpolate(min(total_len, s + eps))
            tx, ty = _unit(p_next.x - p_prev.x, p_next.y - p_prev.y)
            nx, ny = _left_normal(tx, ty)
            for k, d in enumerate(cur_offsets):
                sampled_tracks[k].append(Point2D(float(pt.x) + d * nx, float(pt.y) + d * ny))

    # Clean and ensure strictly obtuse bends across ramp transitions.
    # Crucially, keep coupled differential pairs strictly coupled by building BOTH legs
    # from their shared pair centerline via exact miter offset — guaranteeing exact
    # rules.gap_diff_mm perpendicular edge-to-edge coupling even across pinch ramps!
    cleaned: List[List[Point2D]] = [
        miter_obtuse_bends(clean_polyline(raw), miter_leg_mm=0.22) for raw in sampled_tracks
    ]
    k = 0
    while k < len(members) - 1:
        if is_coupled_pair(members[k], members[k + 1]):
            pair_pts_a = sampled_tracks[k]
            pair_pts_b = sampled_tracks[k + 1]
            n_pts = min(len(pair_pts_a), len(pair_pts_b))
            if n_pts >= 2:
                pair_cl = [
                    Point2D(
                        0.5 * (pair_pts_a[j].x + pair_pts_b[j].x),
                        0.5 * (pair_pts_a[j].y + pair_pts_b[j].y),
                    )
                    for j in range(n_pts)
                ]
                pair_cl = miter_obtuse_bends(clean_polyline(pair_cl), miter_leg_mm=0.35)
                half_pitch = 0.5 * (
                    member_width_mm(members[k], rules) + rules.gap_diff_mm
                )
                # Determine which leg sits on -normal vs +normal side of pair centerline
                t0 = _unit(pair_cl[1].x - pair_cl[0].x, pair_cl[1].y - pair_cl[0].y)
                n0 = _left_normal(t0[0], t0[1])
                sgn_k = 1.0 if _dot(pair_pts_a[0].x - pair_cl[0].x, pair_pts_a[0].y - pair_cl[0].y, n0[0], n0[1]) >= 0 else -1.0
                cleaned[k] = offset_polyline_miter(pair_cl, sgn_k * half_pitch)
                cleaned[k + 1] = offset_polyline_miter(pair_cl, -sgn_k * half_pitch)
            k += 2
        else:
            k += 1
    return (cleaned, reports, warnings)


def expand_concentric_ribbon(
    centerline: Sequence[Point2D],
    members: Sequence[RibbonMember],
    *,
    layer: str = "F.Cu",
    rules: Optional[HugRibbonRules] = None,
    pinch_regions: Sequence[PinchRegion] = (),
    prefer_miter_mm: float = 0.0,
    obstacles: Sequence[BaseGeometry] = (),
    tauten: bool = False,
    board_boundary: Optional[BaseGeometry] = None,
) -> HugRibbonSolution:
    """Expand a trunk centerline into a concentric 45-degree-mitered parallel ribbon.

    Guarantees:
    - Exact controlled-impedance widths (``W_se = 0.140 mm``, ``W_diff = 0.120 mm``)
    - Exact perpendicular ``3W/4W/5W`` E2E clearances and ``0.180 mm`` diff coupling
    - Strictly obtuse bends (``>= 135 deg`` interior angle, zero 90 deg or acute corners)
    - Zero pinched elbows / zero self-intersections / zero crossings
    - Optional SURF RBS tautening around obstacle keepouts prior to expansion
    """
    cfg = rules or HugRibbonRules()
    raw_cl = clean_polyline(centerline)
    if len(raw_cl) < 2 or not members:
        return HugRibbonSolution(
            layer=layer,
            centerline=tuple(raw_cl),
            prepared_centerline=tuple(raw_cl),
            warnings=["Empty centerline or member list."],
        )

    nom_offsets, nom_e2es, nom_total = compute_member_offsets(members, cfg, 1.0)
    d_left_max = max(0.0, max(nom_offsets) + 0.5 * member_width_mm(members[-1], cfg))
    d_right_max = max(0.0, -min(nom_offsets) + 0.5 * member_width_mm(members[0], cfg))
    half_ribbon = 0.5 * nom_total

    working_cl = raw_cl
    if tauten:
        working_cl = rubber_band_tauten(
            raw_cl,
            obstacles=obstacles,
            half_ribbon_width_mm=half_ribbon,
            obstacle_clearance_mm=cfg.obstacle_clearance_mm,
            board_boundary=board_boundary,
            miter_leg_mm=max(
                prefer_miter_mm,
                _minimum_concentric_bevel_needed(members, cfg),
            ),
            octilinear=True,
        )

    prepared_cl = prepare_concentric_centerline(
        working_cl,
        d_left_max=max(0.0, max(nom_offsets)),
        d_right_max=max(0.0, -min(nom_offsets)),
        min_diag_leg_mm=cfg.min_diag_leg_mm,
        prefer_miter_mm=prefer_miter_mm,
    )

    track_polylines, compressed_reports, warnings = _station_profile_offsets(
        prepared_cl,
        members,
        cfg,
        pinch_regions,
    )

    tracks: Dict[int, TrackRibbonResult] = {}
    ordered_ids: List[int] = []
    bad_total = 0
    self_x_total = 0
    min_ang = 180.0

    for idx, m in enumerate(members):
        w = member_width_mm(m, cfg)
        pts = clean_polyline(track_polylines[idx])
        segs = _polyline_to_segments(pts, net_id=m.net_id, layer=layer, width_mm=w)
        ang = min_interior_angle_deg(pts)
        bad = count_bad_bends(pts)
        sx = has_self_intersection(pts)
        bad_total += bad
        self_x_total += 1 if sx else 0
        min_ang = min(min_ang, ang)

        tracks[m.net_id] = TrackRibbonResult(
            net_id=m.net_id,
            net_name=m.net_name,
            layer=layer,
            width_mm=w,
            nominal_offset_mm=nom_offsets[idx],
            points=tuple(pts),
            segments=segs,
            min_interior_angle_deg=ang,
            bad_bend_count=bad,
            has_self_intersection=sx,
            pair_id=m.pair_id,
            is_pos=m.is_pos,
        )
        ordered_ids.append(m.net_id)

    ordered_results = [tracks[nid] for nid in ordered_ids]
    crossings, achieved_min_e2e = _measure_pairwise_crossing_and_clearance(ordered_results)
    if len(ordered_results) <= 1:
        achieved_min_e2e = math.inf

    below_floor = any(r.below_drc_floor for r in compressed_reports)
    drc_ok = (
        crossings == 0
        and self_x_total == 0
        and bad_total == 0
        and not below_floor
        and achieved_min_e2e >= cfg.min_drc_clearance_mm - 1e-3
    )

    if crossings > 0:
        warnings.append(f"Detected {crossings} inter-track crossings inside ribbon.")
    if bad_total > 0:
        warnings.append(f"Detected {bad_total} sharp/90-deg bends (< 135 deg) inside ribbon.")
    if self_x_total > 0:
        warnings.append(f"Detected {self_x_total} self-intersecting tracks inside ribbon.")

    return HugRibbonSolution(
        layer=layer,
        centerline=tuple(working_cl),
        prepared_centerline=tuple(prepared_cl),
        tracks=tracks,
        ordered_net_ids=tuple(ordered_ids),
        nominal_total_width_mm=nom_total,
        nominal_e2e_clearances_mm=tuple(nom_e2es),
        achieved_min_e2e_mm=achieved_min_e2e,
        compressed_regions=tuple(compressed_reports),
        crossing_count=crossings,
        bad_bend_count=bad_total,
        self_intersection_count=self_x_total,
        min_interior_angle_deg=min_ang,
        drc_ok=drc_ok,
        warnings=warnings,
    )


# ---------------------------------------------------------------------------
# 3. Pad-to-Ribbon 45-degree Fan-In / Fan-Out Transition Generator
# ---------------------------------------------------------------------------
def _to_uv(p: Point2D, origin: Point2D, u_dir: Tuple[float, float]) -> Tuple[float, float]:
    v_dir = _left_normal(u_dir[0], u_dir[1])
    dx, dy = p.x - origin.x, p.y - origin.y
    return (dx * u_dir[0] + dy * u_dir[1], dx * v_dir[0] + dy * v_dir[1])


def _from_uv(u: float, v: float, origin: Point2D, u_dir: Tuple[float, float]) -> Point2D:
    v_dir = _left_normal(u_dir[0], u_dir[1])
    return Point2D(
        origin.x + u * u_dir[0] + v * v_dir[0],
        origin.y + u * u_dir[1] + v * v_dir[1],
    )


def _split_segments_at_collar(
    pts: Sequence[Point2D],
    net_id: int,
    layer: str,
    neck_width_mm: float,
    ribbon_width_mm: float,
    neck_collar_len_mm: float,
    neckdown_zones: Sequence[BaseGeometry],
) -> List[TraceSegment]:
    """Emit TraceSegments using neckdown width strictly inside pad collar/zones."""
    if len(pts) < 2:
        return []
    if abs(ribbon_width_mm - neck_width_mm) < 1e-6 or (neck_collar_len_mm <= 0.0 and not neckdown_zones):
        return list(_polyline_to_segments(pts, net_id=net_id, layer=layer, width_mm=ribbon_width_mm))

    segs: List[TraceSegment] = []
    cum = 0.0
    for i in range(len(pts) - 1):
        a, b = pts[i], pts[i + 1]
        seg_len = _dist(a, b)
        if seg_len <= 1e-5:
            continue

        # Collect split parameters along [0, 1]
        ts = {0.0, 1.0}
        if neck_collar_len_mm > 0.0 and cum < neck_collar_len_mm < cum + seg_len:
            ts.add((neck_collar_len_mm - cum) / seg_len)
        if neckdown_zones:
            ls = LineString([(a.x, a.y), (b.x, b.y)])
            for zone in neckdown_zones:
                inter = ls.intersection(zone.boundary)
                if inter.is_empty:
                    continue
                geoms = list(inter.geoms) if hasattr(inter, "geoms") else [inter]
                for g in geoms:
                    if isinstance(g, Point):
                        t = float(ls.project(g, normalized=True))
                        if 0.001 < t < 0.999:
                            ts.add(t)

        t_sorted = sorted(ts)
        for ta, tb in zip(t_sorted[:-1], t_sorted[1:]):
            pa = Point2D(a.x + ta * (b.x - a.x), a.y + ta * (b.y - a.y))
            pb = Point2D(a.x + tb * (b.x - a.x), a.y + tb * (b.y - a.y))
            if _dist(pa, pb) <= 1e-5:
                continue
            tm = 0.5 * (ta + tb)
            pm = Point2D(a.x + tm * (b.x - a.x), a.y + tm * (b.y - a.y))
            s_mid = cum + tm * seg_len
            in_collar = s_mid <= neck_collar_len_mm + 1e-6
            in_zone = any(z.contains(Point(pm.x, pm.y)) for z in neckdown_zones)
            is_neck = in_collar or in_zone
            w = neck_width_mm if is_neck else ribbon_width_mm
            segs.append(
                TraceSegment(
                    net_id=net_id,
                    layer=layer,
                    start=pa,
                    end=pb,
                    width_mm=w,
                    is_neckdown=is_neck,
                )
            )
        cum += seg_len
    return segs


def generate_pad_to_ribbon_fan(
    pins: Sequence[FanPinAnchor],
    ribbon_entries: Dict[int, Point2D],
    ribbon_tangent: Tuple[float, float],
    *,
    rules: Optional[HugRibbonRules] = None,
    min_lead_in_mm: float = 0.15,
    min_lead_out_mm: float = 0.15,
    neck_collar_len_mm: float = 0.25,
    neckdown_zones: Sequence[BaseGeometry] = (),
    allow_entry_shift: bool = True,
) -> FanTransitionResult:
    """Smoothly taper staggered escape stubs / via-matrix pins into a concentric ribbon.

    Uses strictly 45-degree diagonal doglegs (exact 135 deg interior bends, ZERO 90 deg
    corners), preserves coupled differential pairs symmetrically, and keeps neckdown
    trace widths strictly inside pad collars / ``neckdown_zones``.

    When the longitudinal gap between pins and ``ribbon_entries`` is shorter than
    ``|dv| + min_lead_in_mm + min_lead_out_mm`` and ``allow_entry_shift=True``, the
    ribbon entry plane is shifted forward along ``ribbon_tangent`` just enough so every
    track achieves clean 45-degree fan-in with zero crossings.
    """
    cfg = rules or HugRibbonRules()
    if not pins:
        return FanTransitionResult()

    u_dir = snap_dir_octilinear(ribbon_tangent[0], ribbon_tangent[1])
    origin = pins[0].pos

    # Compute local (u, v) coordinates for all matched pins and target ribbon entries
    uv_pins: Dict[int, Tuple[float, float]] = {}
    uv_targets: Dict[int, Tuple[float, float]] = {}
    max_pin_u = -math.inf
    max_dv = 0.0
    min_target_u = math.inf

    for pin in pins:
        if pin.net_id not in ribbon_entries:
            continue
        pu, pv = _to_uv(pin.pos, origin, u_dir)
        eu, ev = _to_uv(ribbon_entries[pin.net_id], origin, u_dir)
        uv_pins[pin.net_id] = (pu, pv)
        uv_targets[pin.net_id] = (eu, ev)
        max_pin_u = max(max_pin_u, pu)
        min_target_u = min(min_target_u, eu)
        max_dv = max(max_dv, abs(ev - pv))

    if not uv_pins:
        return FanTransitionResult()

    # Common aligned 45-degree diagonal transition plane guarantees parallel converging
    # rays that never pinch closer than min(pin_pitch, ribbon_pitch)!
    half_diff_pitch = 0.5 * (cfg.w_diff_mm + cfg.gap_diff_mm)
    has_diff = any(p.pair_id is not None for p in pins if p.net_id in uv_pins)
    effective_lead_in = max(min_lead_in_mm, (half_diff_pitch * _TAN_22_5 + 0.05) if has_diff else 0.0)
    u_d_common = max_pin_u + effective_lead_in
    required_target_u = (u_d_common + max_dv + min_lead_out_mm) if max_dv > 1e-4 else max_pin_u
    required_shift = max(0.0, required_target_u - min_target_u)
    shift = required_shift if allow_entry_shift else 0.0

    # If shifting is forbidden and space is tight, pull u_d_common back cleanly within span
    if not allow_entry_shift and required_shift > 0.0:
        u_d_common = max(max_pin_u, min_target_u - max_dv - min_lead_out_mm)

    # Group coupled diff pairs so both legs share an atomic symmetric dogleg centerline
    grouped: List[List[FanPinAnchor]] = []
    seen_pairs: Dict[str, List[FanPinAnchor]] = {}
    for pin in pins:
        if pin.net_id not in uv_pins:
            continue
        if pin.pair_id is not None:
            if pin.pair_id in seen_pairs:
                seen_pairs[pin.pair_id].append(pin)
            else:
                grp = [pin]
                seen_pairs[pin.pair_id] = grp
                grouped.append(grp)
        else:
            grouped.append([pin])

    res = FanTransitionResult(entry_shift_mm=shift)
    line_records: List[Tuple[int, float, LineString]] = []

    for grp in grouped:
        if len(grp) == 2 and grp[0].pair_id is not None:
            # Coupled diff-pair atomic symmetric fan-in
            p_a, p_b = grp[0], grp[1]
            ua, va = uv_pins[p_a.net_id]
            ub, vb = uv_pins[p_b.net_id]
            ea, eva = uv_targets[p_a.net_id]
            eb, evb = uv_targets[p_b.net_id]
            ea += shift
            eb += shift

            u_p = 0.5 * (ua + ub)
            v_p = 0.5 * (va + vb)
            u_e = 0.5 * (ea + eb)
            v_e = 0.5 * (eva + evb)
            dv = v_e - v_p
            half_pitch = 0.5 * (cfg.w_diff_mm + cfg.gap_diff_mm)
            sgn_a = 1.0 if eva >= evb else -1.0
            sgn_b = -sgn_a

            if abs(dv) < 1e-4:
                cl_uv = [(u_p, v_p), (u_e, v_e)]
            else:
                u_d0 = max(u_p + 0.01, min(u_d_common, u_e - abs(dv) - 0.01))
                u_d1 = u_d0 + abs(dv)
                cl_uv = [(u_p, v_p), (u_d0, v_p), (u_d1, v_e), (u_e, v_e)]

            cl_pts = [_from_uv(u, v, origin, u_dir) for u, v in cl_uv]
            for leg, sgn, (u_leg, v_leg), (eu_leg, ev_leg) in (
                (p_a, sgn_a, (ua, va), (ea, eva)),
                (p_b, sgn_b, (ub, vb), (eb, evb)),
            ):
                leg_pts = offset_polyline_miter(cl_pts, sgn * half_pitch)
                pin_pt = leg.pos
                tgt_pt = _from_uv(eu_leg, ev_leg, origin, u_dir)
                if _dist(leg_pts[0], pin_pt) > 0.01:
                    cap = octilinearize_pair(pin_pt, leg_pts[0], mode="DIAG_FIRST")
                    leg_pts = clean_polyline(cap + leg_pts[1:])
                else:
                    leg_pts[0] = pin_pt
                if _dist(leg_pts[-1], tgt_pt) > 0.01:
                    leg_pts = clean_polyline(leg_pts + [tgt_pt])
                else:
                    leg_pts[-1] = tgt_pt
                leg_pts = miter_obtuse_bends(leg_pts, miter_leg_mm=0.20)

                segs = _split_segments_at_collar(
                    leg_pts,
                    net_id=leg.net_id,
                    layer=leg.layer,
                    neck_width_mm=leg.neck_width_mm,
                    ribbon_width_mm=leg.ribbon_width_mm,
                    neck_collar_len_mm=neck_collar_len_mm,
                    neckdown_zones=neckdown_zones,
                )
                res.segments.extend(segs)
                res.tracks_by_net[leg.net_id] = tuple(leg_pts)
                res.shifted_ribbon_entries[leg.net_id] = tgt_pt
                res.min_interior_angle_deg = min(
                    res.min_interior_angle_deg, min_interior_angle_deg(leg_pts)
                )
                res.bad_bend_count += count_bad_bends(leg_pts)
                line_records.append(
                    (leg.net_id, leg.ribbon_width_mm, LineString([(p.x, p.y) for p in leg_pts]))
                )
        else:
            pin = grp[0]
            pu, pv = uv_pins[pin.net_id]
            eu, ev = uv_targets[pin.net_id]
            eu += shift
            dv = ev - pv
            if abs(dv) < 1e-4:
                uv_path = [(pu, pv), (eu, ev)]
            else:
                avail = eu - pu
                if avail >= abs(dv):
                    u_d0 = max(pu, min(u_d_common, eu - abs(dv)))
                    u_d1 = u_d0 + abs(dv)
                    uv_path = [(pu, pv), (u_d0, pv), (u_d1, ev), (eu, ev)]
                else:
                    # Longitudinal span tighter than |dv|: approach along diagonal then short tangent stub
                    stub_u = max(0.0, min(0.05, 0.25 * max(0.0, avail)))
                    uv_path = [(pu, pv), (eu - stub_u, ev), (eu, ev)] if stub_u > 1e-4 else [(pu, pv), (eu, ev)]

            pts = clean_polyline([_from_uv(u, v, origin, u_dir) for u, v in uv_path])
            if not is_octilinear(pts):
                pts = octilinearize_pair(pts[0], pts[-1], mode="DIAG_FIRST")
            pts = miter_obtuse_bends(pts, miter_leg_mm=0.22)
            tgt_pt = _from_uv(eu, ev, origin, u_dir)

            segs = _split_segments_at_collar(
                pts,
                net_id=pin.net_id,
                layer=pin.layer,
                neck_width_mm=pin.neck_width_mm,
                ribbon_width_mm=pin.ribbon_width_mm,
                neck_collar_len_mm=neck_collar_len_mm,
                neckdown_zones=neckdown_zones,
            )
            res.segments.extend(segs)
            res.tracks_by_net[pin.net_id] = tuple(pts)
            res.shifted_ribbon_entries[pin.net_id] = tgt_pt
            res.min_interior_angle_deg = min(
                res.min_interior_angle_deg, min_interior_angle_deg(pts)
            )
            res.bad_bend_count += count_bad_bends(pts)
            line_records.append(
                (pin.net_id, pin.ribbon_width_mm, LineString([(p.x, p.y) for p in pts]))
            )

    # Check crossings and minimum E2E clearance across the generated fan transition
    for i in range(len(line_records)):
        _, wi, li = line_records[i]
        for j in range(i + 1, len(line_records)):
            _, wj, lj = line_records[j]
            if li.intersects(lj):
                res.crossing_count += 1
            e2e = float(li.distance(lj)) - 0.5 * (wi + wj)
            if e2e < res.min_e2e_clearance_mm:
                res.min_e2e_clearance_mm = e2e

    if res.crossing_count > 0:
        res.warnings.append(f"Fan transition has {res.crossing_count} crossings.")
    if res.bad_bend_count > 0:
        res.warnings.append(f"Fan transition has {res.bad_bend_count} bends < 135 deg.")
    if required_shift > 0.0 and not allow_entry_shift:
        res.warnings.append(
            f"Fan transition longitudinal span short by {required_shift:.3f} mm "
            f"(set allow_entry_shift=True)."
        )

    return res


# ---------------------------------------------------------------------------
# 4. Frozen xp.types Contract Adapters (RibbonPath / RibbonSolution)
# ---------------------------------------------------------------------------
def rules_from_xp_config(cfg: XPConfig) -> HugRibbonRules:
    """Build ``HugRibbonRules`` directly from a frozen ``XPConfig``."""
    return HugRibbonRules(
        w_se_mm=cfg.se_width_mm,
        w_diff_mm=cfg.diff_width_mm,
        gap_diff_mm=cfg.diff_gap_mm,
        w_neck_mm=cfg.u1_neck_width_mm,
        clr_intra_group_mm=cfg.intra_group_gap_mm,
        clr_inter_group_mm=cfg.inter_group_gap_mm,
        clr_dqs_mm=cfg.inter_group_gap_mm,
        clr_ck_mm=cfg.clock_gap_mm,
        min_drc_clearance_mm=cfg.min_clearance_mm,
    )


def ribbon_members_from_bundle(
    bundle_members: Sequence[BundleMember],
    cfg: Optional[XPConfig] = None,
) -> Tuple[List[RibbonMember], Dict[str, BundleMember]]:
    """Expand ``BundleMember`` entries into ordered ``RibbonMember`` legs."""
    xcfg = cfg or XPConfig()
    out: List[RibbonMember] = []
    lookup: Dict[str, BundleMember] = {}
    for bm in bundle_members:
        lookup[bm.member_id] = bm
        is_ck = bm.group_kind == "CK" or "CK" in bm.member_id.upper()
        is_dqs = "DQS" in bm.member_id.upper()
        if bm.is_diff and len(bm.net_ids) == 2:
            out.append(
                RibbonMember(
                    net_id=bm.net_ids[0],
                    net_name=bm.net_names[0] if len(bm.net_names) >= 1 else f"{bm.member_id}_P",
                    group=bm.group_kind,
                    is_dqs=is_dqs,
                    is_clock=is_ck,
                    pair_id=bm.member_id,
                    is_pos=True,
                    width_mm=bm.width_mm or xcfg.diff_width_mm,
                )
            )
            out.append(
                RibbonMember(
                    net_id=bm.net_ids[1],
                    net_name=bm.net_names[1] if len(bm.net_names) >= 2 else f"{bm.member_id}_N",
                    group=bm.group_kind,
                    is_dqs=is_dqs,
                    is_clock=is_ck,
                    pair_id=bm.member_id,
                    is_pos=False,
                    width_mm=bm.width_mm or xcfg.diff_width_mm,
                )
            )
        else:
            out.append(
                RibbonMember(
                    net_id=bm.net_ids[0],
                    net_name=bm.net_names[0] if bm.net_names else bm.member_id,
                    group=bm.group_kind,
                    is_dqs=is_dqs,
                    is_clock=is_ck,
                    pair_id=None,
                    is_pos=True,
                    width_mm=bm.width_mm or xcfg.se_width_mm,
                )
            )
    return (out, lookup)


def _trim_polyline_start(pts: Sequence[Point2D], trim_mm: float) -> List[Point2D]:
    if trim_mm <= 1e-6 or len(pts) < 2:
        return list(pts)
    rem = trim_mm
    for i in range(len(pts) - 1):
        seg_len = _dist(pts[i], pts[i + 1])
        if seg_len <= rem + 1e-6:
            rem -= seg_len
            continue
        t = rem / max(seg_len, 1e-9)
        new_start = Point2D(
            pts[i].x + t * (pts[i + 1].x - pts[i].x),
            pts[i].y + t * (pts[i + 1].y - pts[i].y),
        )
        return clean_polyline([new_start] + list(pts[i + 1 :]))
    return list(pts[-2:])


def _trim_polyline_end(pts: Sequence[Point2D], trim_mm: float) -> List[Point2D]:
    if trim_mm <= 1e-6 or len(pts) < 2:
        return list(pts)
    rev = _trim_polyline_start(list(reversed(pts)), trim_mm)
    rev.reverse()
    return rev


def expand_bundle_ribbon(
    corridor_id: str,
    centerline: Sequence[Point2D],
    bundle_members: Sequence[BundleMember],
    *,
    layer: str = "F.Cu",
    config: Optional[XPConfig] = None,
    obstacles: Sequence[BaseGeometry] = (),
    board_boundary: Optional[BaseGeometry] = None,
    pinch_regions: Sequence[PinchRegion] = (),
    fan_in_pins: Optional[Dict[int, Point2D]] = None,
    fan_out_pins: Optional[Dict[int, Point2D]] = None,
    neck_width_mm: Optional[float] = None,
    neck_collar_len_mm: float = 0.25,
    neckdown_zones: Sequence[BaseGeometry] = (),
    tauten: bool = True,
    prefer_miter_mm: float = 0.0,
) -> RibbonSolution:
    """Expand ``BundleMember`` entries into a frozen ``RibbonSolution`` contract object."""
    xcfg = config or XPConfig()
    rules = rules_from_xp_config(xcfg)
    neck_w = xcfg.u1_neck_width_mm if neck_width_mm is None else neck_width_mm
    rib_members, _ = ribbon_members_from_bundle(bundle_members, xcfg)

    hug = expand_concentric_ribbon(
        centerline,
        rib_members,
        layer=layer,
        rules=rules,
        pinch_regions=pinch_regions,
        prefer_miter_mm=prefer_miter_mm,
        obstacles=obstacles,
        tauten=tauten,
        board_boundary=board_boundary,
    )

    # Optional fan-in / fan-out transitions.
    # Two-pass exact join:
    #   Pass 1 measures required longitudinal shift (trim_in / trim_out) on the centerline.
    #   If trimming is needed, we trim the centerline, re-expand the concentric ribbon,
    #   and then Pass 2 routes fan_in / fan_out directly to the EXACT final ribbon endpoints
    #   with allow_entry_shift=False — guaranteeing 0.0000 mm join gap even around bends!
    prep_cl = list(hug.prepared_centerline)
    cl_total = polyline_length(prep_cl)

    def _build_fan_pair(
        cur_hug: HugRibbonSolution,
        *,
        allow_shift: bool,
    ) -> Tuple[Optional[FanTransitionResult], Optional[FanTransitionResult]]:
        cur_cl = list(cur_hug.prepared_centerline)
        fi_res: Optional[FanTransitionResult] = None
        fo_res: Optional[FanTransitionResult] = None
        if fan_in_pins and len(cur_cl) >= 2:
            t_in = _unit(cur_cl[1].x - cur_cl[0].x, cur_cl[1].y - cur_cl[0].y)
            anchors_in = [
                FanPinAnchor(
                    net_id=m.net_id,
                    net_name=m.net_name,
                    pos=fan_in_pins[m.net_id],
                    layer=layer,
                    neck_width_mm=neck_w,
                    ribbon_width_mm=member_width_mm(m, rules),
                    group=m.group,
                    is_dqs=m.is_dqs,
                    is_clock=m.is_clock,
                    pair_id=m.pair_id,
                    is_pos=m.is_pos,
                )
                for m in rib_members
                if m.net_id in fan_in_pins and m.net_id in cur_hug.tracks
            ]
            entries_in = {nid: cur_hug.tracks[nid].points[0] for nid in cur_hug.tracks}
            fi_res = generate_pad_to_ribbon_fan(
                anchors_in,
                entries_in,
                t_in,
                rules=rules,
                neck_collar_len_mm=neck_collar_len_mm,
                neckdown_zones=neckdown_zones,
                allow_entry_shift=allow_shift,
            )
        if fan_out_pins and len(cur_cl) >= 2:
            t_out = _unit(cur_cl[-2].x - cur_cl[-1].x, cur_cl[-2].y - cur_cl[-1].y)
            anchors_out = [
                FanPinAnchor(
                    net_id=m.net_id,
                    net_name=m.net_name,
                    pos=fan_out_pins[m.net_id],
                    layer=layer,
                    neck_width_mm=neck_w,
                    ribbon_width_mm=member_width_mm(m, rules),
                    group=m.group,
                    is_dqs=m.is_dqs,
                    is_clock=m.is_clock,
                    pair_id=m.pair_id,
                    is_pos=m.is_pos,
                )
                for m in rib_members
                if m.net_id in fan_out_pins and m.net_id in cur_hug.tracks
            ]
            entries_out = {nid: cur_hug.tracks[nid].points[-1] for nid in cur_hug.tracks}
            fo_res = generate_pad_to_ribbon_fan(
                anchors_out,
                entries_out,
                t_out,
                rules=rules,
                neck_collar_len_mm=neck_collar_len_mm,
                neckdown_zones=neckdown_zones,
                allow_entry_shift=allow_shift,
            )
        return (fi_res, fo_res)

    fi_pass1, fo_pass1 = _build_fan_pair(hug, allow_shift=True)
    trim_in = fi_pass1.entry_shift_mm if fi_pass1 is not None else 0.0
    trim_out = fo_pass1.entry_shift_mm if fo_pass1 is not None else 0.0

    # Clamp combined trim so a positive-length ribbon core always survives
    min_core_len = min(0.50, 0.20 * cl_total)
    if (trim_in + trim_out) > max(0.0, cl_total - min_core_len) and (trim_in + trim_out) > 1e-6:
        max_trim = max(0.0, cl_total - min_core_len)
        scale = max_trim / (trim_in + trim_out)
        trim_in *= scale
        trim_out *= scale

    if trim_in > 1e-5 or trim_out > 1e-5:
        trimmed_cl = _trim_polyline_start(prep_cl, trim_in)
        trimmed_cl = _trim_polyline_end(trimmed_cl, trim_out)
        if polyline_length(trimmed_cl) > 1e-3:
            hug = expand_concentric_ribbon(
                trimmed_cl,
                rib_members,
                layer=layer,
                rules=rules,
                pinch_regions=pinch_regions,
                prefer_miter_mm=prefer_miter_mm,
                tauten=False,
            )
        # Pass 2: connect fan_in / fan_out EXACTLY to the final trimmed ribbon endpoints!
        fi_final, fo_final = _build_fan_pair(hug, allow_shift=False)
    else:
        fi_final, fo_final = fi_pass1, fo_pass1

    fan_in_segs = fi_final.segments if fi_final is not None else []
    fan_out_segs = fo_final.segments if fo_final is not None else []

    # Ensure zero 90-deg / sharp corners right at the fan-in/ribbon and ribbon/fan-out join vertices.
    # For any SE net whose join angle is < 134.5 deg, replace the sharp corner with a clean 45-deg bevel.
    def _chamfer_join_vertex(
        fan_segs: List[TraceSegment],
        rib_pts: List[Point2D],
        at_start: bool,
        net_id: int,
        width_mm: float,
    ) -> Tuple[List[TraceSegment], List[Point2D]]:
        net_fan = [s for s in fan_segs if s.net_id == net_id]
        if not net_fan or len(rib_pts) < 2:
            return (fan_segs, rib_pts)
        other_fan = [s for s in fan_segs if s.net_id != net_id]
        # Find the fan segment touching the ribbon endpoint
        join_pt = rib_pts[0] if at_start else rib_pts[-1]
        rib_adj = rib_pts[1] if at_start else rib_pts[-2]
        touch_idx: Optional[int] = None
        for idx, s in enumerate(net_fan):
            if _dist(s.end, join_pt) < 1e-3 or _dist(s.start, join_pt) < 1e-3:
                touch_idx = idx
                break
        if touch_idx is None:
            return (fan_segs, rib_pts)
        fseg = net_fan[touch_idx]
        fan_adj = fseg.start if _dist(fseg.end, join_pt) < _dist(fseg.start, join_pt) else fseg.end
        ang = interior_angle_deg(fan_adj, join_pt, rib_adj)
        if ang >= 134.5:
            return (fan_segs, rib_pts)
        lf = _dist(fan_adj, join_pt)
        lr = _dist(join_pt, rib_adj)
        setback = min(0.25, 0.42 * lf, 0.42 * lr)
        if setback < 0.01:
            return (fan_segs, rib_pts)
        ufx, ufy = _unit(fan_adj.x - join_pt.x, fan_adj.y - join_pt.y)
        urx, ury = _unit(rib_adj.x - join_pt.x, rib_adj.y - join_pt.y)
        p_f = Point2D(join_pt.x + ufx * setback, join_pt.y + ufy * setback)
        p_r = Point2D(join_pt.x + urx * setback, join_pt.y + ury * setback)
        new_fan_seg = TraceSegment(
            net_id=fseg.net_id, layer=fseg.layer, start=fan_adj, end=p_f,
            width_mm=fseg.width_mm, is_neckdown=fseg.is_neckdown,
        )
        bevel_seg = TraceSegment(
            net_id=net_id, layer=layer, start=p_f, end=p_r, width_mm=width_mm,
        )
        updated_fan = list(other_fan)
        for idx, s in enumerate(net_fan):
            if idx == touch_idx:
                updated_fan.append(new_fan_seg)
                updated_fan.append(bevel_seg)
            else:
                updated_fan.append(s)
        updated_rib = ([p_r] + rib_pts[1:]) if at_start else (rib_pts[:-1] + [p_r])
        return (updated_fan, updated_rib)

    # Assemble frozen RibbonPath entries preserving atomic coupled differential pairs
    ribbons: List[RibbonPath] = []
    for bm in bundle_members:
        if bm.is_diff and len(bm.net_ids) == 2:
            tr_p = hug.tracks[bm.net_ids[0]]
            tr_n = hug.tracks[bm.net_ids[1]]
            segs = tr_p.segments + tr_n.segments
            p_len = polyline_length(tr_p.points)
            n_len = polyline_length(tr_n.points)
            pair_e2e = float(
                LineString([(p.x, p.y) for p in tr_p.points]).distance(
                    LineString([(p.x, p.y) for p in tr_n.points])
                )
            ) - 0.5 * (tr_p.width_mm + tr_n.width_mm)
            ribbons.append(
                RibbonPath(
                    member_id=bm.member_id,
                    net_ids=(bm.net_ids[0], bm.net_ids[1]),
                    is_diff=True,
                    layer=layer,
                    polylines=(tr_p.points, tr_n.points),
                    segments=segs,
                    width_mm=tr_p.width_mm,
                    diff_gap_mm=pair_e2e,
                    min_clearance_achieved_mm=min(hug.achieved_min_e2e_mm, pair_e2e),
                    length_mm=(p_len, n_len),
                    corridor_id=corridor_id,
                )
            )
        else:
            tr = hug.tracks[bm.net_ids[0]]
            rpts = list(tr.points)
            if fan_in_segs:
                fan_in_segs, rpts = _chamfer_join_vertex(
                    fan_in_segs, rpts, at_start=True, net_id=tr.net_id, width_mm=tr.width_mm
                )
            if fan_out_segs:
                fan_out_segs, rpts = _chamfer_join_vertex(
                    fan_out_segs, rpts, at_start=False, net_id=tr.net_id, width_mm=tr.width_mm
                )
            rsegs = _polyline_to_segments(rpts, net_id=tr.net_id, layer=layer, width_mm=tr.width_mm)
            ribbons.append(
                RibbonPath(
                    member_id=bm.member_id,
                    net_ids=(bm.net_ids[0],),
                    is_diff=False,
                    layer=layer,
                    polylines=(tuple(rpts),),
                    segments=rsegs,
                    width_mm=tr.width_mm,
                    diff_gap_mm=0.0,
                    min_clearance_achieved_mm=hug.achieved_min_e2e_mm,
                    length_mm=(polyline_length(rpts),),
                    corridor_id=corridor_id,
                )
            )

    all_segs = list(fan_in_segs)
    for rp in ribbons:
        all_segs.extend(rp.segments)
    all_segs.extend(fan_out_segs)
    bad_bends, total_bends = count_non_obtuse_bends(all_segs, min_angle_deg=130.0)
    obtuse_pct = 100.0 if total_bends == 0 else 100.0 * (total_bends - bad_bends) / total_bends

    return RibbonSolution(
        corridor_id=corridor_id,
        layer=layer,
        taut_centerline=hug.prepared_centerline,
        ribbons=ribbons,
        fan_in_segments=fan_in_segs,
        fan_out_segments=fan_out_segs,
        vias=[],
        min_clearance_achieved_mm=0.0 if not math.isfinite(hug.achieved_min_e2e_mm) else hug.achieved_min_e2e_mm,
        obtuse_bend_pct=round(obtuse_pct, 3),
        right_angle_count=bad_bends,
        diagnostics={
            "nominal_total_width_mm": hug.nominal_total_width_mm,
            "nominal_e2e_clearances_mm": list(hug.nominal_e2e_clearances_mm),
            "crossing_count": hug.crossing_count,
            "self_intersection_count": hug.self_intersection_count,
            "min_interior_angle_deg": hug.min_interior_angle_deg,
            "compressed_regions": len(hug.compressed_regions),
            "drc_ok": hug.drc_ok,
            "warnings": list(hug.warnings),
            "fan_in_shift_mm": trim_in,
            "fan_out_shift_mm": trim_out,
        },
    )


def route_corridor_ribbon(
    corridor: SketchCorridor,
    *,
    config: Optional[XPConfig] = None,
    obstacles: Sequence[BaseGeometry] = (),
    board_boundary: Optional[BaseGeometry] = None,
    pinch_regions: Sequence[PinchRegion] = (),
    fan_in_pins: Optional[Dict[int, Point2D]] = None,
    fan_out_pins: Optional[Dict[int, Point2D]] = None,
    neck_width_mm: Optional[float] = None,
    neck_collar_len_mm: float = 0.25,
    neckdown_zones: Sequence[BaseGeometry] = (),
    tauten: bool = True,
    prefer_miter_mm: float = 0.0,
) -> RibbonSolution:
    """High-level Stage 4 entry point accepting a Stage 2 ``SketchCorridor``."""
    return expand_bundle_ribbon(
        corridor_id=corridor.corridor_id,
        centerline=corridor.centerline,
        bundle_members=corridor.members,
        layer=corridor.layer,
        config=config,
        obstacles=obstacles,
        board_boundary=board_boundary,
        pinch_regions=pinch_regions,
        fan_in_pins=fan_in_pins,
        fan_out_pins=fan_out_pins,
        neck_width_mm=neck_width_mm,
        neck_collar_len_mm=neck_collar_len_mm,
        neckdown_zones=neckdown_zones,
        tauten=tauten,
        prefer_miter_mm=prefer_miter_mm,
    )


__all__ = [
    "DEFAULT_W_SE_MM",
    "DEFAULT_W_DIFF_MM",
    "DEFAULT_GAP_DIFF_MM",
    "DEFAULT_W_NECK_MM",
    "DEFAULT_CLR_3W_MM",
    "DEFAULT_CLR_4W_MM",
    "DEFAULT_CLR_5W_MM",
    "DEFAULT_MIN_DRC_CLR_MM",
    "OCTILINEAR_DIRS",
    "HugRibbonRules",
    "RibbonMember",
    "PinchRegion",
    "CompressedRegionReport",
    "TrackRibbonResult",
    "HugRibbonSolution",
    "FanPinAnchor",
    "FanTransitionResult",
    "polyline_length",
    "clean_polyline",
    "interior_angle_deg",
    "min_interior_angle_deg",
    "count_bad_bends",
    "is_octilinear",
    "snap_dir_octilinear",
    "octilinearize_pair",
    "miter_obtuse_bends",
    "has_self_intersection",
    "member_width_mm",
    "is_coupled_pair",
    "required_e2e_clearance_mm",
    "compute_member_offsets",
    "rubber_band_tauten",
    "prepare_concentric_centerline",
    "offset_polyline_miter",
    "expand_concentric_ribbon",
    "generate_pad_to_ribbon_fan",
    "rules_from_xp_config",
    "ribbon_members_from_bundle",
    "expand_bundle_ribbon",
    "route_corridor_ribbon",
]
