"""Bounded two-via rip-up of overlong, point-to-point data paths."""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence

import numpy as np
import shapely as shp

from ..config.schema import RouterConfig
from ..model.board import BoardModel
from ..model.geometry import Point2D, TraceSegment, Via
from .accordion_tuner import VectorizedSpace, measure_em_uncontrolled_sink_paths
from .native_clearance import bridge_path
from .types import XPConfig


def _simple(segs: list[TraceSegment], holes: list[Via], gap: float) -> bool:
    """Reject self-crossings, bypasses near the drills and folded-back copper."""
    lines = [s.to_centerline() for s in segs]
    for i, s in enumerate(segs):
        for via in holes:
            if via.pos in (s.start, s.end):
                continue
            if lines[i].distance(shp.Point(via.pos.as_tuple())) < (via.pad_mm + s.width_mm) / 2:
                return False
        for j in range(i + 1, len(segs)):
            other = segs[j]
            if other.layer != s.layer:
                continue
            if s.end == other.start and j == i + 1:
                dot = ((s.end.x - s.start.x) * (other.end.x - other.start.x)
                       + (s.end.y - s.start.y) * (other.end.y - other.start.y))
                if dot < 0.69 * s.length_mm * other.length_mm:
                    return False
                continue
            distance = lines[i].distance(lines[j])
            if distance < 1e-6:
                return False
            if distance < (s.width_mm + other.width_mm) / 2 + gap:
                middle = segs[i + 1:j]
                if any(t.layer != s.layer for t in middle):
                    return False
                if distance < 0.70 * sum(t.length_mm for t in middle):
                    return False
    return True


def _unpack(path, shape, xy, origin, pitch, nid, layer, width, xcfg):
    z, y, x = np.unravel_index(path, shape)
    turns = np.flatnonzero(np.diff(path, n=2)) + 1
    ix = np.r_[0, turns, len(path) - 1]
    pts = (np.column_stack((x[ix], y[ix])) * pitch + origin).round(6)
    pts[0], pts[-1] = xy
    points = [Point2D(float(u), float(v)) for u, v in pts]
    segs, vias = [], []
    for j, (a, b) in enumerate(zip(points, points[1:])):
        if z[ix[j]] != z[ix[j + 1]]:
            if a != b:
                return [], []
            vias.append(Via(nid, a, xcfg.via_pad_mm, xcfg.via_drill_mm))
        elif a.distance_to(b) > 1e-5:
            segs.append(TraceSegment(nid, layer if z[ix[j]] else "F.Cu", a, b, width))
    return segs, vias


def bridge_candidates(
    board: BoardModel, space: VectorizedSpace, cfg: RouterConfig, nid: int,
    *, pitch: float = 0.05, margin: float = 3.0,
) -> Iterator[tuple[list[TraceSegment], list[Via]]]:
    """Replace the whole path including escape vias, retaining the pad centers."""
    pads = board.get_pads_by_net(nid)
    if (len(pads) != 2 or any("F.Cu" not in p.layers for p in pads)
            or space.native is None or board.outline is None or space.tree is None):
        return
    xcfg = XPConfig.from_router_config(cfg)
    xy = np.array([p.pos.as_tuple() for p in pads])
    origin = np.floor((xy.min(axis=0) - margin) / pitch) * pitch
    w, h = map(int, np.ceil((xy.max(axis=0) + margin - origin) / pitch) + 1)
    if w * h > 1_000_000:
        return
    x0, y0 = origin
    x1, y1 = x0 + w * pitch, y0 + h * pitch
    pad = float(np.max(space.radii)) + 1.0
    nearby = space.tree.query(shp.box(x0 - pad, y0 - pad, x1 + pad, y1 + pad))
    xs, ys = x0 + np.arange(w) * pitch, y0 + np.arange(h) * pitch
    start, end = (int(y) * w + int(x) for x, y in np.rint((xy - origin) / pitch))
    if start == end:
        return
    bbox = board.outline.bounds
    edge = cfg.manufacturing.board_edge_clearance_mm

    def raster(layer, radius):
        if layer is None:
            # Drills cannot land in either of the component's own pads.
            ids = nearby[(space.net_ids[nearby] != nid) | (nearby >= space.pad_start)]
        else:
            ids = nearby[((space.layers[nearby] == layer) | (space.layers[nearby] == "ALL"))
                         & (space.net_ids[nearby] != nid)]
        min_gap = xcfg.min_clearance_mm
        if layer is None:
            min_gap = max(min_gap, xcfg.min_via_hole_clearance_mm + xcfg.via_drill_mm / 2 - radius)
        clearance = np.maximum(space.radii[ids] + min_gap,
                               np.where(space.is_via[ids], space.drill_radii[ids]
                                        + xcfg.min_via_hole_clearance_mm, 0)) + radius + 0.001
        grid = space.native.grid(origin, (h, w), pitch, ids, clearance)
        r = edge + radius
        grid[:, (xs < bbox[0] + r) | (xs > bbox[2] - r)] = 255
        grid[(ys < bbox[1] + r) | (ys > bbox[3] - r), :] = 255
        return grid, ids, clearance

    drill, _, _ = raster(None, xcfg.via_pad_mm / 2)
    hole_area = board.outline.buffer(-edge - xcfg.via_pad_mm / 2)
    pitch_cells = math.ceil(xcfg.min_via_pitch_mm / pitch)
    minimum = cfg.manufacturing.min_trace_width_mm
    for layer in cfg.stackup.signal_layers[1:]:
        preferred = min(cfg.se_width("F.Cu"), cfg.se_width(layer))
        for width in dict.fromkeys((preferred, max(minimum, preferred - 0.02), minimum)):
            front = raster("F.Cu", width / 2)
            back = raster(layer, width / 2)
            grid = np.stack((front[0], back[0], drill))
            safe = board.outline.buffer(-edge - width / 2)
            for src, dst in ((start, end), (end, start)):
                path = bridge_path(grid, src, dst, 2, pitch_cells, 1000, exact=True)
                if len(path) < 5:
                    continue
                segs, holes = _unpack(path if src == start else path[::-1], grid.shape,
                                      xy, origin, pitch, nid, layer, width, xcfg)
                if len(holes) != 2 or not _simple(segs, holes, xcfg.min_clearance_mm):
                    continue
                if any(not hole_area.covers(shp.Point(v.pos.as_tuple())) for v in holes):
                    continue
                # Recheck continuous segments after snapping the endpoints.
                for metal, (_, ids, clearance) in (("F.Cu", front), (layer, back)):
                    lines = np.array([[s.start.as_tuple(), s.end.as_tuple()]
                                      for s in segs if s.layer == metal])
                    if (not len(lines) or not space.native.test(lines, ids, clearance).all()
                            or not shp.covers(safe, shp.linestrings(lines)).all()):
                        break
                else:
                    yield segs, holes


def repair_bridges(
    board: BoardModel, segments: Sequence[TraceSegment], vias: Sequence[Via],
    cfg: RouterConfig, *, byte_limit_mm: float, byte_limit_ps: float | None,
    max_candidates: int = 8,
) -> tuple[list[TraceSegment], list[Via]]:
    """Accept improvements only after remeasuring both physical length and delay."""
    work, drills = list(segments), list(vias)
    paths = measure_em_uncontrolled_sink_paths(board, work, drills, cfg)
    space = None
    changed = set()
    for lane in board.ddr_groups.byte_lanes.values():
        pair, sink = lane.dqs_pair, lane.dram_ref
        if pair is None:
            continue
        rails = [paths[k].get(sink) for k in (pair.pos_net_id, pair.neg_net_id)]
        if any(r is None or r[2] != 2 for r in rails):
            continue
        delay, length, _ = np.mean(rails, axis=0)

        def error(path):
            return (abs(path[1] - length) / byte_limit_mm,
                    abs(path[0] - delay) / byte_limit_ps if byte_limit_ps else 0.0)

        for nid in [*lane.dq_net_ids, lane.dm_net_id]:
            old = paths.get(nid, {}).get(sink)
            if (old is None or old[2] != 2 or old[1] < length or max(error(old)) <= 1
                    or sum(v.net_id == nid for v in drills) != 2):
                continue
            if max_candidates <= 0:
                break
            max_candidates -= 1
            if space is None:
                space = VectorizedSpace(board, work, drills)
            best = max(error(old))
            winner = None
            for segs, holes in bridge_candidates(board, space, cfg, nid):
                result = measure_em_uncontrolled_sink_paths(board, segs, holes, cfg, net_ids={nid})[nid]
                check = result.get(sink)
                if check is None or check[2] != 2:
                    continue
                if abs(sum(s.length_mm for s in segs) - check[1]) > 0.001:
                    continue
                if any(a > max(b, 1.0) + 1e-6 for a, b in zip(error(check), error(old))):
                    continue
                score = max(error(check))
                if score < best - 0.005:
                    best, winner = score, (segs, holes)
                    if best < 0.97:
                        break
            if winner is not None:
                work = [s for s in work if s.net_id != nid] + winner[0]
                drills = [v for v in drills if v.net_id != nid] + winner[1]
                space = None
                changed.add(nid)
    if changed:
        from .impedance_trim import adjust_se_widths

        restored = adjust_se_widths(board, work, drills, cfg, target_pct=92.0)
        edited = {a.net_id for a in restored if a.net_id in changed}
        # Keep the previous widths of every net outside the repair.
        trial = [s for s in work if s.net_id not in edited] + [s for s in restored if s.net_id in edited]
        updated = measure_em_uncontrolled_sink_paths(board, trial, drills, cfg, net_ids=edited)
        accepted = set()
        for lane in board.ddr_groups.byte_lanes.values():
            pair, sink = lane.dqs_pair, lane.dram_ref
            if not pair:
                continue
            for nid in [*lane.dq_net_ids, lane.dm_net_id]:
                if nid not in updated or sink not in updated[nid]:
                    continue
                delay, length, _ = np.mean(
                    [paths[k][sink] for k in (pair.pos_net_id, pair.neg_net_id)], axis=0)
                t, mm, count = updated[nid][sink]
                old_t, old_mm, _ = paths[nid][sink]
                if (count == 2 and abs(mm - length) <= max(byte_limit_mm, abs(old_mm - length))
                        and (byte_limit_ps is None or abs(t - delay) <= max(byte_limit_ps, abs(old_t - delay)))):
                    accepted.add(nid)
        work = [s for s in work if s.net_id not in accepted] + [s for s in restored if s.net_id in accepted]
    return work, drills
