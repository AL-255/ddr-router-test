"""Short same-layer detours for two crossing, single-ended routes."""

from __future__ import annotations

import heapq
import math
from itertools import permutations

import numpy as np
import shapely as shp

from ..model.geometry import Point2D, TraceSegment
from .accordion_tuner import VectorizedSpace
from .clearance_repair import _near_pairs
from .sink_trim import _chains


def _grid_path(mask, nx, start, goal):
    """Octilinear A* on a flat grid. Penalize turns sharper than 45 degrees."""
    directions = (1, 1 + nx, nx, nx - 1, -1, -1 - nx, -nx, 1 - nx)
    queue = [(0.0, 0.0, start, -1)]
    parent = {}
    best = {start: 0.0}
    diagonal = math.sqrt(2)
    while queue:
        _, cost, index, direction = heapq.heappop(queue)
        if cost > best[index]:
            continue
        if index == goal:
            indices = [goal]
            while indices[-1] != start:
                indices.append(parent[indices[-1]])
            indices.reverse()
            steps = np.diff(indices)
            turns = np.flatnonzero(steps[1:] != steps[:-1])
            return [start, *(indices[i+1] for i in turns), goal]
        if index % nx in (0, nx - 1) or index < nx or index >= len(mask) - nx:
            continue
        for i, offset in enumerate(directions):
            target = index + offset
            if not mask[target]:
                continue
            new_cost = cost + (diagonal if i % 2 else 1.0)
            if i != direction and direction != -1:
                turn = min(abs(i - direction), 8 - abs(i - direction))
                new_cost += 1.3 + (turn - 1) * 10
            if new_cost >= best.get(target, math.inf):
                continue
            best[target] = new_cost
            parent[target] = index
            ax, ay = abs(target % nx - goal % nx), abs(target // nx - goal // nx)
            distance = max(ax, ay) + (diagonal - 1) * min(ax, ay)
            heapq.heappush(queue, (distance + new_cost, new_cost, target, i))
    return None


def _detour(space, chain, cfg, step):
    first, last = chain[0][1], chain[-1][1]
    start, end = first.start, last.end
    width = cfg.dram_neck_width_mm
    sx, sy = start.as_tuple()
    dx, dy = end.x - sx, end.y - sy
    gx, gy = round(dx / step), round(dy / step)
    pad = math.ceil(2.0 / step)
    ox, oy = min(0, gx) - pad, min(0, gy) - pad
    nx, ny = abs(gx) + 2*pad + 1, abs(gy) + 2*pad + 1
    if nx * ny > 125000 or (gx == gy == 0) or space.native is None:
        return None
    x, y = np.meshgrid(sx + step*(np.arange(nx)+ox), sy + step*(np.arange(ny)+oy))
    points = np.stack((x.ravel(), y.ravel()), axis=1)
    source, goal = -oy*nx-ox, (gy-oy)*nx+gx-ox
    points[goal] = end.as_tuple()
    bbox = shp.box(x.min()-1, y.min()-1, x.max()+1, y.max()+1)
    near = space.tree.query(bbox)
    near = near[(space.net_ids[near] != first.net_id) &
                ((space.layers[near] == first.layer) | (space.layers[near] == "ALL"))]
    reach = np.maximum(
        space.radii[near] + cfg.min_clearance_mm,
        np.where(space.is_via[near], space.drill_radii[near] + cfg.min_via_hole_clearance_mm, 0),
    ) + width / 2 + 0.001
    mask = space.native.test(np.stack([points, points], axis=1), near, reach)
    safe = space.board_safe_area
    if safe is not None:
        mask &= shp.contains_xy(safe, points[:, 0], points[:, 1])
    if not mask[source] or not mask[goal]:
        return None
    corners = _grid_path(mask, nx, source, goal)
    if not corners:
        return None
    path = [Point2D(*map(float, p)) for p in points[corners].round(6)]
    path[0], path[-1] = start, end
    # Validate complete edges after snapping both endpoints. The grid alone
    # cannot establish clearance at corners or between adjacent samples.
    lines = np.array([[p.as_tuple(), q.as_tuple()] for p, q in zip(path, path[1:])])
    if not space.native.test(lines, near, reach - 0.0009).all():
        return None
    poly = shp.LineString([p.as_tuple() for p in path])
    if not poly.is_simple or (safe is not None and not safe.covers(poly)):
        return None
    return [TraceSegment(first.net_id, first.layer, p, q, width, is_neckdown=True)
            for p, q in zip(path, path[1:])]


def reroute_pair(board, segments, vias, cfg, chains):
    """Try both construction orders, preserving every supplied anchor and via."""
    removed = {i for chain in chains for i, _ in chain}
    base = [s for i, s in enumerate(segments) if i not in removed]
    for order in permutations(chains):
        candidate = list(base)
        for chain in order:
            space = VectorizedSpace(board, candidate, vias)
            for step in (0.05, 0.025):
                replacement = _detour(space, chain, cfg, step)
                if replacement:
                    candidate.extend(replacement)
                    break
            else:
                break
        else:
            return candidate
    return None


def repair_crossings(board, segments, vias, cfg, *, locked=(), max_pairs=4):
    """Repair close pairs with anchored runs on a common copper layer."""
    work = list(segments)
    groups = board.ddr_groups
    eligible = {n for n in groups.all_ddr_net_ids
                if n not in locked and not groups.get(n).signal_class.is_differential}
    failed = set()
    for _ in range(max_pairs):
        space = VectorizedSpace(board, work, vias)
        if space.native is None or not space.seg_idx_to_obs:
            break
        (left, right), limits = _near_pairs(space, cfg, 0.0)
        bad = shp.distance(space.geos[left], space.geos[right]) < limits - 1e-5
        mapping = {oid: i for i, oid in space.seg_idx_to_obs.items()}
        for a, b in zip(left[bad], right[bad]):
            if a not in mapping or b not in mapping:
                continue
            indices = mapping[a], mapping[b]
            nets = tuple(work[i].net_id for i in indices)
            if not set(nets) <= eligible or tuple(sorted(nets)) in failed:
                continue
            break
        else:
            break
        chains = []
        for i, nid in zip(indices, nets):
            chain = next((run for run in _chains(board, work, vias, nid)
                          if any(idx == i for idx, _ in run)), None)
            if chain:
                chains.append(chain)
        if len(chains) == 2:
            candidate = reroute_pair(board, work, vias, cfg, chains)
            if candidate is not None:
                work = candidate
                continue
        failed.add(tuple(sorted(nets)))
    return work
