"""Local repair of sub-grid clearance violations at dense BGA escapes."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from typing import Sequence

import numpy as np
import shapely as shp

from ..model.board import BoardModel
from ..model.geometry import Point2D, TraceSegment, Via
from .accordion_tuner import VectorizedSpace
from .types import XPConfig


def _near_pairs(space: VectorizedSpace, cfg: XPConfig, margin: float):
    """Enumerate nearby foreign copper, with separate pad and drill radii."""
    geos = space.geos
    n = len(geos)
    if not n:
        return np.empty((2, 0), int), np.empty(0)
    radii = space.radii
    drill = np.where(space.is_via, space.drill_radii + cfg.min_via_hole_clearance_mm, 0)
    reach = np.maximum(radii + cfg.min_clearance_mm, drill)
    bounds = shp.bounds(geos)
    pad = (reach + radii.max() + margin)[:, None]
    bounds[:, :2] -= pad
    bounds[:, 2:] += pad
    a, b = space.tree.query(shp.box(*bounds.T))
    mask = ((a < b) & (space.net_ids[a] != space.net_ids[b]) &
            ((space.layers[a] == space.layers[b]) | (space.layers[a] == "ALL") |
             (space.layers[b] == "ALL")))
    a, b = a[mask], b[mask]
    req = np.maximum(reach[a] + radii[b], reach[b] + radii[a])
    keep = shp.distance(geos[a], geos[b]) < req + margin
    return np.stack([a[keep], b[keep]]), req[keep]


def repair_clearance(
    board: BoardModel, segments: Sequence[TraceSegment], vias: Sequence[Via], cfg: XPConfig,
    *, locked: set[int] | None = None,
) -> tuple[list[TraceSegment], list[Via]]:
    """Project nearby copper onto local clearance constraints until stable.

    Only the vicinity of an existing violation can move. Nearest-point
    gradients are recomputed after each step. Shared endpoints always share
    one translation, including through vias on every signal layer.
    """
    segs, barrels = list(segments), list(vias)
    if not segs:
        return segs, barrels
    space = VectorizedSpace(board, segs, barrels)
    (a, b), req = _near_pairs(space, cfg, 0.28)
    geom = space.geos.copy()
    dist = shp.distance(geom[a], geom[b])
    bad = (dist < req - 1e-5) & (dist > 1e-7)
    if not bad.any():
        return segs, barrels
    affected = set(a[bad]) | set(b[bad])
    locked = set(locked or ())
    nodes = {}
    points = []
    ends = {}
    pad_anchors = defaultdict(list)
    for fp in board.footprints.values():
        for p in fp.pads:
            pad_anchors[p.net_id].append(p.pos)

    def node(nid, pt):
        if nid in locked or any(pt.distance_to(q) < 0.02 for q in pad_anchors[nid]):
            return -1
        k = (nid, pt)
        if k not in nodes:
            nodes[k] = len(points)
            points.append(pt.as_tuple())
        return nodes[k]

    for i, oid in space.seg_idx_to_obs.items():
        s = segs[i]
        ends[oid] = (node(s.net_id, s.start), node(s.net_id, s.end))
    via_map = {(v.net_id, v.pos.as_tuple()): i for i, v in enumerate(barrels)}
    for oid in np.flatnonzero(space.is_via):
        if geom[oid].geom_type != "Point":
            continue
        idx = via_map.get((space.net_ids[oid], geom[oid].coords[0]))
        if idx is not None:
            v = barrels[idx]
            vi = node(v.net_id, v.pos)
            ends[oid] = (vi, vi)
    movable = {v for oid in affected for v in ends.get(oid, ()) if v >= 0}
    if not movable:
        return segs, barrels
    for _ in range(3):
        incident = {i for i, pair in ends.items() if movable.intersection(pair)}
        joint = incident.union(a[np.isin(b, list(incident))], b[np.isin(a, list(incident))])
        movable.update(v for i in joint for v in ends.get(i, ()) if v >= 0)
    active = sorted(i for i, pair in ends.items() if movable.intersection(pair))
    mask = np.isin(a, active) | np.isin(b, active)
    a, b, req, dist = a[mask], b[mask], req[mask], dist[mask]
    origin = np.array(points)
    offsets = np.zeros_like(origin)
    best = offsets.copy()
    score = np.maximum(req - dist, 0.0).sum()
    fixed_cross = dist < 1e-7
    for _ in range(30):
        bad = np.flatnonzero((dist < req + 0.0004) & ~fixed_cross)
        if not len(bad):
            break
        connectors = shp.shortest_line(geom[a[bad]], geom[b[bad]])
        xy = shp.get_coordinates(connectors).reshape(-1, 2, 2)
        dx = np.zeros_like(offsets)
        for k, (p, q) in zip(bad, xy):
            if dist[k] < 1e-9:
                continue
            grad = defaultdict(float)
            for oid, sign, pt in ((a[k], 1.0, p), (b[k], -1.0, q)):
                if oid not in ends:
                    continue
                x, y = ends[oid]
                t = 0.0
                if x != y:
                    g = geom[oid]
                    t = g.project(shp.Point(pt), normalized=True)
                if x in movable:
                    grad[x] += sign * (1 - t)
                if y in movable:
                    grad[y] += sign * t
            norm = sum(c * c for c in grad.values())
            if norm <= 1e-4:
                continue
            normal = (p - q) / dist[k]
            moved = sum(c * np.dot(dx[v], normal) for v, c in grad.items())
            step = max(0.0, req[k] + 0.0012 - dist[k] - moved) / norm
            for v, c in grad.items():
                dx[v] += normal * (c * step)
        offsets = np.clip(offsets + dx, -0.11, 0.11)
        for oid in active:
            g = space.geos[oid]
            x, y = ends[oid]
            start = origin[x] + offsets[x] if x >= 0 else g.coords[0]
            end = origin[y] + offsets[y] if y >= 0 else g.coords[-1]
            geom[oid] = shp.Point(start) if g.geom_type == "Point" else shp.LineString([start, end])
        dist = shp.distance(geom[a], geom[b])
        updated = np.maximum(req - dist, 0.0).sum()
        if updated < score:
            score = updated
            best = offsets.copy()
            if score < 1e-7:
                break

    def shift(nid, pt):
        idx = nodes.get((nid, pt))
        if idx is None or not np.any(best[idx]):
            return pt
        return Point2D(*map(float, np.round(origin[idx] + best[idx], 6)))

    for i, s in enumerate(segs):
        p, q = shift(s.net_id, s.start), shift(s.net_id, s.end)
        if p != s.start or q != s.end:
            segs[i] = replace(s, start=p, end=q)
    for i, v in enumerate(barrels):
        p = shift(v.net_id, v.pos)
        if p != v.pos:
            barrels[i] = replace(v, pos=p)
    return segs, barrels
