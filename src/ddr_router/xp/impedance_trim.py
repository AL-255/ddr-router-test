"""Adjust high-impedance differential breakouts without changing centerlines."""

from __future__ import annotations

from dataclasses import replace
from typing import Sequence

import numpy as np
import shapely as shp

from ..config.schema import RouterConfig
from ..eval.em_solver import _extract_parallel_overlaps, get_em_lut
from ..model.board import BoardModel
from ..model.geometry import TraceSegment, Via
from .accordion_tuner import VectorizedSpace
from .types import XPConfig


def adjust_diff_widths(
    board: BoardModel, segments: Sequence[TraceSegment], vias: Sequence[Via], cfg: RouterConfig,
    *, preserve_gap: bool = False,
) -> list[TraceSegment]:
    """Widen high-Z overlaps, optionally preserving the coupling check's minimum gap."""
    out = list(segments)
    diff = [i for i, s in enumerate(out)
            if board.ddr_groups.get(s.net_id).signal_class.is_differential and s.length_mm > 1e-5]
    if not diff:
        return out
    relations = []
    for ov in _extract_parallel_overlaps([out[i] for i in diff], same_net_only=False, diff_net_only=True):
        i, j = diff[ov.idx_a], diff[ov.idx_b]
        if board.ddr_groups.get(out[i].net_id).diff_partner_net_id != out[j].net_id:
            continue
        lut = get_em_lut(cfg.stackup.preset, ov.layer)
        radius = (out[i].width_mm + out[j].width_mm) / 2
        target = lut.xsec.target_diff_ohm
        relations.append((i, j, lut, target, ov.gap_mm + radius, ov.overlap_mm))

    def error(i, j, lut, target, pitch, length):
        w = (out[i].width_mm + out[j].width_mm) / 2
        z = lut.diff_query(w, pitch - w)[0]
        return (z - target) / target

    high = [e for e in relations if error(*e) > 0.10]
    if not high:
        return out
    xcfg = XPConfig.from_router_config(cfg)
    space = VectorizedSpace(board, out, vias)
    search_radius = 1 + float(np.max(space.radii))
    for i, j, lut, target, pitch, length in sorted(high, key=lambda e: -e[-1]):
        if error(i, j, lut, target, pitch, length) <= 0.10:
            continue
        adjacent = [e for e in relations if i in e[:2] or j in e[:2]]
        original = out[i], out[j]
        old = [abs(error(*e)) for e in adjacent]
        for step in range(1, 17):
            wi, wj = (round(s.width_mm + step * 0.005, 4) for s in original)
            if max(wi, wj) > cfg.se_width(out[i].layer) + 0.0001:
                break
            mean = (wi + wj) / 2
            if lut.diff_query(mean, pitch - mean)[0] > 1.098 * target:
                continue
            out[i], out[j] = replace(original[0], width_mm=wi), replace(original[1], width_mm=wj)
            if any(abs(error(*e)) > max(0.10, err) for e, err in zip(adjacent, old)):
                out[i], out[j] = original
                break
            changed = [space.seg_idx_to_obs[k] for k in (i, j)]
            space.radii[changed] = [wi / 2, wj / 2]
            safe = True
            for idx, seg in zip(changed, original):
                line = space.geos[idx]
                near = space.tree.query(line, predicate="dwithin", distance=search_radius)
                near = near[(space.net_ids[near] != space.net_ids[idx])
                            & ((space.layers[near] == space.layers[idx]) | (space.layers[near] == "ALL"))]
                gap = np.maximum(space.radii[near] + xcfg.min_clearance_mm,
                                 np.where(space.is_via[near], space.drill_radii[near]
                                          + xcfg.min_via_hole_clearance_mm, 0))
                if preserve_gap:
                    partner = board.ddr_groups.get(seg.net_id).diff_partner_net_id
                    coupled = (space.net_ids[near] == partner) & (space.layers[near] == seg.layer)
                    gap[coupled] = np.maximum(gap[coupled], space.radii[near[coupled]]
                                              + cfg.diff_gap(seg.layer) - 0.05)
                if np.any(shp.distance(line, space.geos[near]) < gap + space.radii[idx] + 0.001):
                    safe = False
                    break
            if not safe:
                out[i], out[j] = original
                space.radii[changed] = [s.width_mm / 2 for s in original]
            break
    return out


def adjust_se_widths(
    board: BoardModel, segments: Sequence[TraceSegment], vias: Sequence[Via], cfg: RouterConfig,
    *, target_pct: float = 90.0, fine: bool = False,
) -> list[TraceSegment]:
    """Recover controlled width on clear portions of long neckdowns.

    Pinches at a via or pad should not limit the impedance of an entire
    multi-millimetre run. Leave already conforming routes unchanged.
    """
    from ..model.geometry import Point2D

    work = list(segments)
    ids = board.ddr_groups.all_ddr_net_ids
    singles = [i for i, seg in enumerate(work)
               if seg.net_id in ids and not board.ddr_groups.get(seg.net_id).signal_class.is_differential
               and seg.length_mm > 1e-5]
    if not singles:
        return work
    # During final cleanup search widths in 1 um steps and localize pinch
    # points in 20 um steps. Keep the earlier, faster coarse pass stable.
    resolution = 1000 if fine else 200
    step = 0.02 if fine else 0.10
    min_run = 0.11 if fine else 0.195
    limits = {}
    for layer in {work[i].layer for i in singles}:
        lut = get_em_lut(cfg.stackup.preset, layer)
        widths = np.arange(round(cfg.manufacturing.min_trace_width_mm * resolution),
                           round(cfg.se_width(layer) * resolution) + 1) / resolution
        limits[layer] = next((float(w) for w in widths if
                              lut.se_query(w)[0] <= 1.10 * lut.xsec.target_se_ohm), cfg.se_width(layer))
    total = sum(work[i].length_mm for i in singles)
    narrow = [i for i in singles if work[i].width_mm < limits[work[i].layer] - 1e-6]
    missing = sum(work[i].length_mm for i in narrow) - total * (1.0 - target_pct / 100)
    if missing <= 0:
        return work
    xcfg = XPConfig.from_router_config(cfg)
    space = VectorizedSpace(board, work, vias)
    # A clearance test for a split line uses the maximum updated radius for
    # the entire original segment. This is conservative for later proposals.
    replacements = {}
    radius = float(np.max(space.radii)) + 1.0
    for i in sorted(narrow, key=lambda j: -work[j].length_mm):
        seg = work[i]
        if seg.length_mm < (0.025 if fine else 0.10):
            continue
        idx = space.seg_idx_to_obs[i]
        geo = space.geos[idx]
        near = space.tree.query(geo, predicate="dwithin", distance=radius)
        near = near[(space.net_ids[near] != seg.net_id)
                    & ((space.layers[near] == seg.layer) | (space.layers[near] == "ALL"))]
        gaps = np.maximum(space.radii[near] + xcfg.min_clearance_mm,
                          np.where(space.is_via[near], space.drill_radii[near]
                                   + xcfg.min_via_hole_clearance_mm, 0))
        min_width = limits[seg.layer]
        edge_gap = cfg.manufacturing.board_edge_clearance_mm
        if board.outline is not None:
            if board.outline.boundary.distance(geo) < edge_gap + min_width / 2:
                continue
        clearance = gaps + min_width / 2 + 0.0006
        if np.all(shp.distance(geo, space.geos[near]) >= clearance):
            replacements[i] = [replace(seg, width_mm=min_width)]
            missing -= seg.length_mm
        else:
            if seg.length_mm < (0.235 if fine else 0.35):
                continue
            count = max(2, min(512, int(np.ceil(seg.length_mm / step))))
            points = np.linspace(seg.start.as_tuple(), seg.end.as_tuple(), count + 1).round(6)
            lines = np.stack((points[:-1], points[1:]), axis=1)
            if space.native is not None:
                mask = space.native.test(lines, near, clearance)
            else:
                dist = shp.distance(shp.linestrings(lines)[:, None], space.geos[near])
                mask = (dist >= clearance).all(axis=1)
            if not mask.any():
                continue
            # Keep the transitions away from very short runs.
            stops = [0, *(np.flatnonzero(mask[1:] != mask[:-1]) + 1), count]
            for u, v in zip(stops, stops[1:]):
                if (v-u)*seg.length_mm/count < min_run:
                    if mask[u]:
                        mask[u:v] = False
                    else:
                        mask[max(0, u-1):v+1] = False
            if not mask.any():
                continue
            stops = [0, *(np.flatnonzero(mask[1:] != mask[:-1]) + 1), count]
            pieces = []
            for u, v in zip(stops, stops[1:]):
                a = seg.start if u == 0 else Point2D(*map(float, points[u]))
                b = seg.end if v == count else Point2D(*map(float, points[v]))
                part = replace(seg, start=a, end=b, width_mm=min_width if mask[u] else seg.width_mm,
                               uuid=None)
                if mask[u]:
                    missing -= part.length_mm
                pieces.append(part)
            replacements[i] = pieces
        space.radii[idx] = min_width / 2
        if missing < -0.01:
            break
    return [s for i, seg in enumerate(work) for s in replacements.get(i, (seg,))]
