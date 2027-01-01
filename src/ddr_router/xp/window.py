"""Local grid limits for a DDR interface in a much larger physical board."""
from __future__ import annotations

from dataclasses import replace
import math

from shapely.geometry import box

from ..model.board import BoardModel


def routing_window(board: BoardModel, nets, sketch, corridors, *, halo_mm=16.0) -> BoardModel:
    """Return a shallow view with the grid origin on the original 0.1 mm lattice.

    Include whole packages, all receivers and termination footprints. Fixed
    copper is filtered separately so traces crossing the window stay obstacles.
    """
    left, top, right, bottom = board.outline.bounds
    active = set(nets)
    xs, ys = [], []
    for fp in board.footprints.values():
        if any(p.net_id in active for p in fp.pads):
            xs.extend(p.pos.x for p in fp.pads)
            ys.extend(p.pos.y for p in fp.pads)
    if not xs:
        return board
    for nid, guides in (corridors or {}).items():
        if nid in active:
            for x0, y0, x1, y1, *_ in guides:
                xs.extend((x0, x1))
                ys.extend((y0, y1))
    for g in sketch.corridors if sketch else ():
        points = getattr(g, "centerline", None) or getattr(g, "spine", None) or ()
        extra = .5 * g.required_width_mm
        for point in points:
            xs.extend((point.x - extra, point.x + extra))
            ys.extend((point.y - extra, point.y + extra))
        junction = getattr(g, "junction_point", None)
        if junction:
            xs.append(junction.x)
            ys.append(junction.y)

    def interval(lo, hi, coords):
        phase = round(lo*10 - round(lo*10), 9)
        start = max(lo, (phase + math.floor((min(coords)-halo_mm)*10 - phase)) / 10)
        end = min(hi, (phase + math.ceil((max(coords)+halo_mm)*10 - phase)) / 10)
        return start, end

    x0, x1 = interval(left, right, xs)
    y0, y1 = interval(top, bottom, ys)
    if (x0, y0, x1, y1) == (left, top, right, bottom):
        return board
    if x0 >= x1 or y0 >= y1:
        raise ValueError("DDR interface lies outside the PCB outline")
    return replace(board, outline=box(x0, y0, x1, y1))


def clip_line(ax, ay, bx, by, width, height, margin):
    """Clip a fixed trace centerline outside its clearance reach."""
    dx, dy = bx-ax, by-ay
    lo, hi = 0., 1.
    for a, d, extent in ((ax, dx, width), (ay, dy, height)):
        if not d:
            if not -margin <= a <= extent+margin:
                return None
            continue
        p, q = (-margin-a)/d, (extent+margin-a)/d
        lo = max(lo, min(p, q))
        hi = min(hi, max(p, q))
        if lo > hi:
            return None
    return (ax+lo*dx if lo else ax, ay+lo*dy if lo else ay,
            ax+hi*dx if hi<1 else bx, ay+hi*dy if hi<1 else by)
