"""Fit a beveled fold in a short, irregular space alongside a straight trace."""

from __future__ import annotations

import math

import numpy as np
import shapely as shp

from ..model.geometry import Point2D, TraceSegment
from .accordion_tuner import VectorizedSpace
from .types import XPConfig


def _folds(space: VectorizedSpace, index: int, segment: TraceSegment, delta: float, cfg: XPConfig):
    """Batch both sides and all offsets of a single straight run."""
    length, width = segment.length_mm, segment.width_mm
    if space.native is None or length < 0.52 or delta < 0.08:
        return
    start = np.array(segment.start.as_tuple())
    axis = (np.array(segment.end.as_tuple()) - start) / length
    ux, uy = axis
    if abs(ux * uy) > 1e-5 and abs(abs(ux) - abs(uy)) > 0.001:
        return
    normal = np.array([-uy, ux])
    bevel = max(0.068, width * 0.51)
    gap = max(0.144, cfg.min_clearance_mm)
    pitch = max(width + gap, 0.28)
    span = pitch + 2 * bevel
    slots = min(400, int((length - 0.09 - span) / 0.025) + 1)
    if slots <= 0 or length < span + 0.09:
        return
    # Each beveled corner replaces two short legs with a diagonal.
    loss = 4 * (2 - math.sqrt(2)) * bevel
    low = 2 * bevel + 0.06
    high = min(2.1, max(low, 0.5 * (delta + loss + 0.07)))
    amplitudes = np.linspace(low, high, max(2, round((high - low) / 0.025)))
    offsets = np.linspace(0.045, length - 0.045 - span, slots)
    along = np.array([0, bevel, bevel, 2 * bevel, pitch, pitch + bevel, pitch + bevel, span])
    across = np.column_stack([
        np.zeros_like(amplitudes), np.full_like(amplitudes, bevel), amplitudes - bevel,
        amplitudes, amplitudes, amplitudes - bevel, np.full_like(amplitudes, bevel),
        np.zeros_like(amplitudes),
    ])
    across = np.concatenate([across, -across], axis=0)
    xy = (start + (offsets[:, None] + along)[:, None, :, None] * axis
          + across[None, :, :, None] * normal).round(6)

    reach = high + float(np.max(space.radii)) + width / 2 + max(gap, cfg.min_via_hole_clearance_mm)
    nearby = space.tree.query(segment.to_centerline(), predicate="dwithin", distance=reach)
    ids = nearby[(nearby != space.seg_idx_to_obs[index])
                 & ((space.layers[nearby] == segment.layer) | (space.layers[nearby] == "ALL"))]
    radii = space.radii[ids]
    required = np.maximum(
        radii + cfg.min_clearance_mm + 0.001,
        np.where(space.is_via[ids], space.drill_radii[ids] + cfg.min_via_hole_clearance_mm + 0.002, 0),
    )
    same = space.net_ids[ids] == segment.net_id
    incident = same & ((shp.distance(space.geos[ids], shp.Point(start)) < 1e-6)
                       | (shp.distance(space.geos[ids], shp.Point(segment.end.as_tuple())) < 1e-6))
    required[same] = np.maximum(required[same], radii[same] + gap)
    # The unmodified approach remains joined to its incident copper. The
    # new bend itself must clear the ends of the adjoining trace or pad.
    required[incident] = radii[incident] + np.where(
        ids[incident] < len(space.seg_idx_to_obs), 0, 0.01)
    valid = space.native.test(xy.reshape(-1, 8, 2), ids, required + width / 2).reshape(xy.shape[:2])
    gains = 2 * np.abs(across[:, 3]) - loss
    best = np.where(valid, gains, -1.0).argmax(axis=1)
    for slot in sorted(range(slots), key=lambda j: -gains[best[j]]):
        choice = best[slot]
        if not valid[slot, choice]:
            continue
        points = xy[slot, choice]
        if space.board_safe_area is not None and not space.board_safe_area.covers(shp.LineString(points)):
            continue
        coords = [segment.start, *(Point2D(float(x), float(y)) for x, y in points), segment.end]
        yield float(gains[choice]), [
            TraceSegment(segment.net_id, segment.layer, a, b, width, is_meander=True)
            for a, b in zip(coords, coords[1:])
        ]


def pocket_edits(space, edges, delta, margin, cfg, clearance_check):
    """Return the best safe addition on each edge, ordered by recovered length."""
    candidates = []
    for index, seg in edges:
        if seg.length_mm < 0.52:
            break
        for gain, replacement in _folds(space, index, seg, delta, cfg):
            if gain > delta + min(margin, 0.20):
                continue
            # The batch check covered all seven edges of the fold. Enforce
            # the full gap to this net's incident edges on the interior too.
            if clearance_check(space, {index}, replacement[2:-2], cfg):
                candidates.append((gain, index, replacement))
                break
    for _, index, replacement in sorted(candidates, key=lambda c: -c[0]):
        yield {index}, replacement
