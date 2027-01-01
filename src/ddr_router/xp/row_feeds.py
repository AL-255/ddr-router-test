"""Controller-side clock and ordered command exits for a regular SDRAM row."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import maximum_filter1d

from ..model.board import BoardModel
from ..model.geometry import Point2D, TraceSegment, Via
from ..model.solution import RoutingSolution
from .row_bus import RowPlan
from .row_spacing import spaced_row


@dataclass
class RowFeeds:
    """Copper fixed by the row planner and destinations for the controller router."""

    solution: RoutingSolution
    exits: dict[int, Point2D]


def _point(x: float, y: float) -> Point2D:
    return Point2D(round(float(x), 6), round(float(y), 6))


def _trace(sol: RoutingSolution, net: int, layer: str, points: list[Point2D]) -> None:
    sol.segments.extend(TraceSegment(net, layer, a, b, .09)
                        for a, b in zip(points, points[1:]) if a != b)


def _straight(sol: RoutingSolution, net: int, x: float) -> TraceSegment | None:
    return next((s for s in sol.segments if s.net_id == net and s.layer == "B.Cu"
                 and s.start.y == s.end.y and s.start.x < x < s.end.x), None)


def _clock_stem(
    sol: RoutingSolution, pair: tuple[int, int], source: dict[int, Point2D],
    x: float, exit_y: float, jog: float,
) -> bool:
    """Connect an aligned 1 mm controller pair to a 0.3 mm pitch backside clock.

    Approach the controller through two adjacent dogbones. Move both rails to
    the front before tapping the row. A small phase trim on the inside rail
    offsets the outside rail's extra travel during the transition.
    """
    cy = source[pair[1]].y
    if (abs(source[pair[0]].x - source[pair[1]].x) > 1e-6 or
            abs(source[pair[0]].y - cy - 1) > 1e-6 or cy-exit_y < 7 or
            (jog != 0 and jog < 1)):
        return False
    row_y = []
    for i, net in enumerate(pair):
        line = _straight(sol, net, x)
        if line is None or min(x-line.start.x, line.end.x-x) < .45:
            return False
        y = line.start.y
        row_y.append(y)
        if exit_y-y < 3 or (i and abs(row_y[0]-y-.30) > 1e-5):
            return False
        sol.segments.remove(line)
        sign = -1 if i else 1
        fy = y + (-.05 if i else .15)
        tap = _point(x, fy)
        width = .25 + abs(y-fy)
        _trace(sol, net, "B.Cu", [line.start, _point(x-width, y), _point(x-.25, fy),
                                   tap, _point(x+.25, fy), _point(x+width, y), line.end])
        outer = _point(x+.3*sign, exit_y)
        src = source[net]
        barrel = _point(src.x+.5, src.y-.5)
        sol.vias.extend(Via(net, p, .4, .2) for p in (tap, outer, barrel))
        _trace(sol, net, "F.Cu", [src, barrel])
        h = .15*sign
        if i:
            front = [_point(x-.5, fy+.5), _point(x-.5, fy+.95), _point(x+h, fy+1.30)]
        else:
            front = [_point(x, fy+.15), _point(x+h, fy+.3)]
            mid = (fy+.3+exit_y-.6)/2
            trim = [(0, -.425), (.1, -.325), (.164, -.325), (.264, -.225),
                    (.264, .225), (.164, .325), (.1, .325), (0, .425)]
            front.extend(_point(x+h+u, mid+v) for u, v in trim)
        _trace(sol, net, "F.Cu", [tap, *front, _point(x+h, exit_y-.6),
                                   _point(x+.3*sign, exit_y-.45), outer])

        # Offset both edges of the common 45 degree bends by the same normal.
        a = .45 + (2-math.sqrt(2))*h
        b = .45 - (2-math.sqrt(2))*h
        low = (cy+exit_y)/2 + 1.5 + h
        high = (cy+exit_y)/2 - 1.5 - h
        lead = [barrel, _point(barrel.x+.2, barrel.y), _point(barrel.x+.55, cy+h),
                _point(x+h-a, cy+h), _point(x+h, cy+h-a)]
        if jog:
            lead.extend([_point(x+h, low+b), _point(x+h+b, low), _point(x+h+jog-a, low),
                         _point(x+h+jog, low-a), _point(x+h+jog, high+a),
                         _point(x+h+jog-a, high), _point(x+h+b, high), _point(x+h, high-b)])
        _trace(sol, net, "B.Cu", [*lead, _point(x+h, exit_y+.6),
                                   _point(x+.3*sign, exit_y+.45), outer])
    return True


def _slope_limit(bound: np.ndarray, axis: np.ndarray) -> np.ndarray:
    """Largest lower envelope of 45 degree cones below a lateral bound."""
    return np.minimum(np.minimum.accumulate(bound-axis)+axis,
                      np.minimum.accumulate((bound+axis)[::-1])[::-1]-axis)


def _ordered_leads(
    spans: list[tuple[int, int, int]], x0: int, x1: int, row_y: int, end: int,
    *, pitch: int = 30, gap: int = 24, preferred: int = 28,
) -> list[list[Point2D]] | None:
    """Fan a set of movable through-hole taps out to ordered 0.1 mm exits.

    Use 0.01 mm samples locally. First propagate upper bounds toward the
    left. Then lay traces from left to right within the feasible envelope.
    """
    if not spans or x1 <= x0 or max(y for _, _, y in spans)+16 >= end:
        return None
    y0 = min(y for _, _, y in spans)
    axis = np.arange(y0, end+1)
    starts = [y-y0 for _, _, y in spans]
    count = len(spans)
    left = np.full((count, len(axis)), x0, dtype=int)
    # Taper around the breakouts on the left package facing the center.
    left[:, axis < row_y-315] = x0+100
    left[:, (axis >= row_y-315) & (axis <= row_y-240)] = x0+50
    right = np.full_like(left, x1)

    def cone(k: int) -> np.ndarray:
        return np.minimum(38, math.ceil(math.sqrt(2)*38)-np.abs(axis-axis[k]))

    def dilate(line: np.ndarray, width: int) -> np.ndarray:
        half = math.ceil((math.sqrt(2)-1)*width)
        return maximum_filter1d(line, 2*half+1, mode="constant", cval=-99999) + width

    def upper(bound: np.ndarray, idx: int, prev: np.ndarray, k: int) -> np.ndarray:
        cap = -dilate(-prev, gap)
        limit = np.minimum(bound, np.minimum(cap, prev[k]-cone(k)))
        limit[idx] = min(limit[idx], int(np.min(prev-cone(idx))))
        if abs(k-idx) < 50:
            radius = math.ceil(math.sqrt(50**2-(k-idx)**2))
            limit[idx] = min(limit[idx], prev[k]-radius)
        return limit

    for i, (a, b, _) in enumerate(spans):
        k = starts[i]
        left[i, k] = max(a, x0+12)
        right[i, k] = min(b, x1-12)
        left[i, :k], right[i, :k] = -99999, 99999
        tip = round(((x0+x1)/2 + (i-(count-1)/2)*pitch)/10)*10
        if not x0-5 <= tip <= x1+5:
            return None
        left[i, -16:] = right[i, -16:] = tip

    for i in reversed(range(count)):
        k = starts[i]
        if i+1 < count:
            right[i] = upper(right[i], k, right[i+1], starts[i+1])
        right[i, :k] = 99999
        right[i, k:] = _slope_limit(right[i, k:], axis[k:])
        if np.any(left[i, k:] > right[i, k:]):
            return None

    new = left.copy()
    leads = []
    for i, k in enumerate(starts):
        target = np.full_like(axis, left[i, -1])
        for j in range(i):
            left[i] = -upper(-left[i], k, -new[j], starts[j])
        if i:
            target = np.maximum(target, dilate(new[i-1], preferred))
        left[i, :k] = -99999
        left[i, k:] = -_slope_limit(-left[i, k:], axis[k:])
        if np.any(left[i, k:] > right[i, k:]):
            return None
        line = new[i]
        line[k:] = np.clip(target[k:], left[i, k:], right[i, k:])
        if np.max(np.abs(np.diff(line[k:]))) > 1:
            return None
        turns = np.flatnonzero(np.diff(line[k:], n=2)) + k+1
        leads.append([_point(line[j]/100, axis[j]/100) for j in (k, *turns, len(axis)-1)])
    return leads


def plan_row_feeds(
    board: BoardModel, plan: RowPlan, controller: str, *, jog_mm: float = 3.0,
) -> RowFeeds | None:
    """Try a central T feed. Unsupported geometry falls back to general routing."""
    if len(plan.refs) < 4 or len(plan.refs) % 2 or controller not in board.footprints:
        return None
    source = {p.net_id: p.pos for p in board.footprints[controller].pads}
    if not set(plan.taps) <= source.keys():
        return None
    clock = board.ddr_groups.clock_pairs[0]
    pair = (clock.pos_net_id, clock.neg_net_id)
    middle = len(plan.refs)//2
    center = (plan.centers[middle-1]+plan.centers[middle])/20
    x = round(source[pair[1]].x+1.6, 1)
    if not center < x < plan.centers[middle]/10:
        return None
    sol = spaced_row(board, plan)
    if sol is None or not _clock_stem(sol, pair, source, x, plan.y/10+4.4, jog_mm):
        return None
    taps = []
    for net in plan.taps:
        if net in pair:
            continue
        line = _straight(sol, net, center)
        if line is None:
            return None
        span = (round(line.start.x*100)+38, round(line.end.x*100)-38, round(line.start.y*100))
        score = source[net].x - .12*source[net].y + .002*span[2]
        taps.append((score, net, line, span))
    taps.sort(key=lambda item: (item[0], source[item[1]].x - .12*source[item[1]].y))
    left = plan.centers[middle-1]*10 + 440
    right = round(x*100)-79
    leads = _ordered_leads([item[-1] for item in taps], left, right, plan.y*10, plan.y*10+360)
    if leads is None:
        return None
    exits = {}
    for (_, net, line, _), points in zip(taps, leads):
        sol.segments.remove(line)
        _trace(sol, net, "B.Cu", [line.start, points[0], line.end])
        sol.vias.append(Via(net, points[0], .4, .2))
        _trace(sol, net, "F.Cu", points)
        exits[net] = points[-1]
    sol.routed_net_ids = set(pair)
    return RowFeeds(sol, exits)
