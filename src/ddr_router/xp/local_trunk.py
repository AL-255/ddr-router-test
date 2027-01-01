"""Local trunk replacement for overlong traces between fixed through vias."""

from __future__ import annotations

import itertools
from collections.abc import Iterator, Sequence

import numpy as np
import shapely as shp

from ..config.schema import RouterConfig
from ..model.geometry import Point2D, TraceSegment, Via
from .accordion_tuner import VectorizedSpace
from .native_clearance import tree_branch
from .types import XPConfig


def _connect(cost, cells, order, origin, pitch, anchors):
    """Grow a tree and explicitly split edges at all new junctions."""
    w = cost.shape[1]
    roots = [cells[order[0]]]
    branches = []
    junctions = set()
    for node in order[1:]:
        branch = tree_branch(cost, cells[node], roots)
        if not len(branch):
            return []
        junctions.add(branch[0])
        roots.extend(branch[1:])
        branches.append(branch)

    def point(i):
        if i in anchors:
            return anchors[i]
        return Point2D(round(origin[0] + int(i % w) * pitch, 6),
                       round(origin[1] + int(i // w) * pitch, 6))

    edges = []
    for branch in branches:
        if len(branch) <= 1:
            continue
        pivots = set(np.flatnonzero(np.diff(branch, n=2)) + 1)
        pivots.update(i for i, pos in enumerate(branch) if pos in junctions or pos in anchors)
        pivots.update((0, len(branch) - 1))
        pts = [point(branch[i]) for i in sorted(pivots)]
        edges.extend(zip(pts, pts[1:]))
    return edges


def trunk_candidates(
    space: VectorizedSpace, segments: Sequence[TraceSegment], vias: Sequence[Via],
    cfg: RouterConfig, nid: int, *, pitch: float = 0.05, margin: float = 3.2,
) -> Iterator[tuple[set[int], list[TraceSegment]]]:
    """Try each signal layer, retaining component-side traces and every via.

    A single branch has two via anchors. A three-terminal T can also be
    rebuilt when the board uses a branched topology. Skip ambiguous cases
    with pads or intermediate layer transitions on the trunk.
    """
    if space.native is None or space.board_safe_area is None:
        return
    points = [v.pos for v in vias if v.net_id == nid and set(v.layers) == {"F.Cu", "B.Cu"}]
    topo = cfg.topology.addr_cmd_ctrl_clock.mode
    if len(points) != 2 and not (len(points) == 3 and topo in ("t_topology", "star", "multidrop")):
        return
    ids = {i for i, s in enumerate(segments) if s.net_id == nid and s.layer != "F.Cu"}
    if not ids or len({segments[i].layer for i in ids}) != 1:
        return
    ends = {p for i in ids for p in (segments[i].start, segments[i].end)}
    if not set(points).issubset(ends):
        return
    # Do not omit a dangling endpoint when dropping the old trunk.
    degree = dict.fromkeys(ends, 0)
    for i in ids:
        degree[segments[i].start] += 1
        degree[segments[i].end] += 1
    if any(d == 1 and p not in points for p, d in degree.items()):
        return
    xcfg = XPConfig.from_router_config(cfg)
    xy = np.array([p.as_tuple() for p in points])
    origin = np.floor((xy.min(axis=0) - margin) / pitch) * pitch
    w, h = (np.ceil((xy.max(axis=0) + margin - origin) / pitch) + 1).astype(int)
    if w * h > 2_000_000:
        return
    cells = [round((p.y - origin[1]) / pitch) * int(w) + round((p.x - origin[0]) / pitch)
             for p in points]
    anchors = dict(zip(cells, points))
    if len(anchors) != len(points):
        return
    # Three orders cover all possible choices of the first two terminals.
    orders = [tuple([i, j] + [k for k in range(len(points)) if k not in (i, j)])
              for i, j in itertools.combinations(range(len(points)), 2)]
    x0, y0 = origin
    window = shp.box(x0 - 1, y0 - 1, x0 + w * pitch + 1, y0 + h * pitch + 1)
    nearby = space.tree.query(window)
    bbox = space.board_safe_area.bounds
    links = {}
    for layer in cfg.stackup.signal_layers[1:]:
        width = cfg.se_width(layer)
        obstacles = nearby[((space.layers[nearby] == layer) | (space.layers[nearby] == "ALL"))
                           & (space.net_ids[nearby] != nid)]
        clearance = space.radii[obstacles] + xcfg.min_clearance_mm
        clearance = np.maximum(clearance, np.where(space.is_via[obstacles],
                               space.drill_radii[obstacles] + xcfg.min_via_hole_clearance_mm, 0))
        clearance += width / 2 + 0.003
        cost = space.native.grid(origin, (h, w), pitch, obstacles, clearance)
        xs, ys = x0 + np.arange(w) * pitch, y0 + np.arange(h) * pitch
        cost[:, (xs < bbox[0]) | (xs > bbox[2])] = 255
        cost[(ys < bbox[1]) | (ys > bbox[3]), :] = 255
        if len(cells) == 3:
            for i, j in itertools.combinations(range(3), 2):
                if cost.flat[cells[i]] == 255 or cost.flat[cells[j]] == 255:
                    continue
                link = _connect(cost, cells, (i, j), origin, pitch, anchors)
                if not link:
                    continue
                lines = np.array([[a.as_tuple(), b.as_tuple()] for a, b in link])
                if (space.native.test(lines, obstacles, clearance).all()
                        and shp.covers(space.board_safe_area, shp.linestrings(lines)).all()):
                    links.setdefault((i, j), []).append([
                        TraceSegment(nid, layer, a, b, width) for a, b in link])
        if np.any(cost.flat[cells] == 255):
            continue
        for order in orders:
            edges = _connect(cost, cells, order, origin, pitch, anchors)
            if not edges:
                continue
            lines = np.array([[a.as_tuple(), b.as_tuple()] for a, b in edges])
            if not space.native.test(lines, obstacles, clearance).all():
                continue
            if not shp.covers(space.board_safe_area, shp.linestrings(lines)).all():
                continue
            yield ids, [TraceSegment(nid, layer, a, b, width) for a, b in edges]

    for a, b in itertools.combinations(links.values(), 2):
        for left, right in itertools.product(a, b):
            if left[0].layer != right[0].layer:
                yield ids, left + right
