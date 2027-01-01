"""Adjust the width available to each parallel bus track between fixed taps."""

from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import maximum_filter1d

from ..model.board import BoardModel
from ..model.geometry import Point2D, TraceSegment
from ..model.solution import RoutingSolution
from .row_bus import RowPlan


# The native solver uses 0.1 mm cells. Repack just one interval in 0.01 mm
# increments so width recovery is independent of board size and device count.
def _dilate(line: np.ndarray, radius: int) -> np.ndarray:
    half = math.ceil(radius * (math.sqrt(2) - 1))
    return maximum_filter1d(line, 2*half+1, mode="wrap") + radius


def _limits(
    plan: RowPlan, old: np.ndarray, clock: int, obstacles: list[tuple[int, int, int, int]],
    radius: int, pitch: int,
) -> tuple[np.ndarray, np.ndarray]:
    low = np.full_like(old, -100_000)
    high = -low
    axis = np.arange(old.shape[1])
    for x, y, above, below in obstacles:
        center = (x + plan.centers[0] - plan.phase) % plan.pitch * 10
        distance = np.abs(axis-center)
        distance = np.minimum(distance, old.shape[1]-distance)
        if above != below:
            # The track must pass exactly through its own through hole.
            low[above] = np.maximum(low[above], 10*y-distance)
            high[above] = np.minimum(high[above], 10*y+distance)
        envelope = np.minimum(radius, math.ceil(math.sqrt(2)*radius)-distance)
        if above:
            high[above-1] = np.minimum(high[above-1], 10*y-envelope)
        if below < len(old):
            low[below] = np.maximum(low[below], 10*y+envelope)

    # Keep the phase-matched rails in place and propagate the room needed
    # for the other tracks in both directions, including across the wrap.
    pair = slice(clock, clock+2)
    low[pair] = high[pair] = old[pair]
    for i in range(1, len(old)):
        low[i] = np.maximum(low[i], _dilate(low[i-1], pitch))
    for i in range(len(old)-2, -1, -1):
        high[i] = np.minimum(high[i], -_dilate(-high[i+1], pitch))
    return low, high


def _spacing(
    plan: RowPlan, clock: int, *, minimum: int, preferred: int, lane_pitch: int,
) -> np.ndarray | None:
    tracks = np.array(list(plan.samples.values()), dtype=int)
    coarse = np.arange(plan.pitch+1)*10
    old = np.rint([np.interp(np.arange(plan.pitch*10), coarse, line)*10
                   for line in tracks]).astype(int)
    obstacles = [(x, y, i, i+1) for i, (x, y) in enumerate(plan.taps.values())]
    for x, y in plan.obstacles:
        column = (x + plan.centers[0] - plan.phase) % plan.pitch
        q = int(np.searchsorted(tracks[:, column], y))
        obstacles.append((x, y, q, q))
    low, high = _limits(plan, old, clock, obstacles, 35, minimum)
    if np.any(low > high):
        return None
    wide_low, wide_high = _limits(plan, old, clock, obstacles, 38, preferred)
    new = old.copy()
    baseline = int(np.median(old[clock]))
    for direction in (-1, 1):
        indices = range(clock-1, -1, -1) if direction < 0 else range(clock+2, len(new))
        for i in indices:
            target = lane_pitch*(i-clock) + baseline
            if direction < 0:
                goal = np.maximum(wide_low[i], np.minimum(target, wide_high[i]))
                high[i] = np.minimum(high[i], -_dilate(-new[i+1], minimum))
                goal = np.minimum(goal, -_dilate(-new[i+1], preferred))
            else:
                goal = np.minimum(wide_high[i], np.maximum(target, wide_low[i]))
                low[i] = np.maximum(low[i], _dilate(new[i-1], minimum))
                goal = np.maximum(goal, _dilate(new[i-1], preferred))
            new[i] = np.clip(goal, low[i], high[i])
    if np.any(low > high) or np.abs(new - np.roll(new, 1, axis=1)).max() > 1:
        return None
    return new


def _leadout(
    line: np.ndarray, plan: RowPlan, start: int, target: Point2D,
) -> tuple[int, list[Point2D]] | None:
    # All pads must have a horizontal final approach. Spread from the outside
    # in so a rail never crosses a neighbor on the way to a wider bank.
    last = plan.centers[-1]*10
    end = last + max(0, *(x*10 for x, _ in plan.obstacles),
                     *(x*10 for x, _ in plan.taps.values())) + 43
    if end <= start or end > start + len(line):
        return None
    y = int(plan.y*10 + line[(end-plan.phase*10) % len(line)])
    tx, ty = (round(v*100) for v in target.as_tuple())
    if abs(tx-target.x*100)+abs(ty-target.y*100) > 1e-5:
        return None
    turn = tx-48-abs(ty-y)
    if turn < end:
        return None
    lead = [Point2D(end/100, y/100)]
    if y != ty:
        if turn > end:
            lead.append(Point2D(turn/100, y/100))
        lead.append(Point2D((tx-48)/100, ty/100))
    return end, [*lead, target]


def spaced_row(
    board: BoardModel, plan: RowPlan, *, minimum: int = 21, preferred: int = 26,
    lane_pitch: int = 40, terminate: bool = True,
) -> RoutingSolution | None:
    """Propose a clearance-aware row on the outer layers of a 3313 stackup.

    Spacings use 0.01 mm units. The result still needs a clearance check,
    controller feeds, widening and length tuning. A mismatched termination
    layout is left to the general router.
    """
    if not 18 <= minimum <= preferred <= lane_pitch:
        raise ValueError("Expected minimum <= preferred <= lane pitch and minimum >= 0.18 mm")
    ids = list(plan.taps)
    pair = board.ddr_groups.clock_pairs[0]
    a, b = sorted((ids.index(pair.neg_net_id), ids.index(pair.pos_net_id)))
    if b != a+1:
        return None
    adjusted = _spacing(plan, a, minimum=minimum, preferred=preferred, lane_pitch=lane_pitch)
    if adjusted is None:
        return None
    solution = plan.copper()
    solution.segments = [s for s in solution.segments if s.layer == "F.Cu"]
    terminal_y = -math.inf
    for net, line in zip(ids, adjusted):
        dx, dy = plan.taps[net]
        if line[((plan.centers[0]+dx-plan.phase)*10) % len(line)] != dy*10:
            return None
        turns = np.where(2*line != np.roll(line, 1) + np.roll(line, -1))[0]
        points = []
        for j, cx in enumerate(plan.centers):
            start = (cx+dx)*10
            points.append(Point2D(start/100, (plan.y+dy)/10))
            if j+1 == len(plan.centers):
                break
            offsets = sorted((turns + plan.phase*10 - start) % len(line))
            for t in offsets:
                if t:
                    x = start + int(t)
                    y = plan.y*10 + int(line[(x-plan.phase*10) % len(line)])
                    points.append(Point2D(x/100, y/100))
        if terminate:
            pads = [p for p in board.get_pads_by_net(net) if p.footprint_ref not in plan.refs
                    and len(board.footprints[p.footprint_ref].pads) == 2]
            if len(pads) != 1 or "B.Cu" not in pads[0].layers or pads[0].pos.y <= terminal_y:
                return None
            terminal_y = pads[0].pos.y
            tail = _leadout(line, plan, start, pads[0].pos)
            if tail is None:
                return None
            end, lead = tail
            for t in sorted((turns + plan.phase*10 - start) % len(line)):
                if t and start+t < end:
                    x = start + int(t)
                    y = plan.y*10 + int(line[(x-plan.phase*10) % len(line)])
                    points.append(Point2D(x/100, y/100))
            points.extend(lead)
        solution.segments.extend(TraceSegment(net, "B.Cu", u, v, .09)
                                 for u, v in zip(points, points[1:]))
    return solution
