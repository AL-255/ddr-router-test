"""Joint, receiver-aware length correction on a shared clock stem."""

from __future__ import annotations

import copy
import math
from dataclasses import replace

import numpy as np
import shapely as shp

from ..eval.quality_metrics import pair_coupling_pct
from ..length_tune.meander_synth import offset_polyline_mitered
from ..model.geometry import Point2D
from .accordion_tuner import VectorizedSpace, measure_em_uncontrolled_sink_paths
from .impedance_trim import adjust_se_widths
from .sink_trim import _chains, _clear, _unit, trim_sink_lengths
from .types import XPConfig


def _parallel_fold(positive, negative, target, space, removed, cfg, clearance):
    """Search one paired run in local coordinates, retaining both rail endpoints."""
    if positive.layer != negative.layer:
        return None
    axis = np.array(_unit(positive.start, positive.end))
    other = np.array(_unit(negative.start, negative.end))
    dot = axis @ other
    if abs(dot) < 0.999999:
        return None
    if abs(axis[0] * axis[1]) > 1e-6 and abs(abs(axis[0]) - abs(axis[1])) > 1e-5:
        return None
    normal = np.array([-axis[1], axis[0]])
    start = np.array(positive.start.as_tuple())
    relative = np.array(negative.start.as_tuple()) - start
    sep = relative @ normal
    half_width = (positive.width_mm + negative.width_mm) / 2
    if abs(abs(sep) - half_width - cfg.diff_gap(positive.layer)) > 0.006:
        return None
    left, right = sorted([relative @ axis, relative @ axis + negative.length_mm * dot])
    low, high = max(left, 0.0), min(right, positive.length_mm)
    bevel = max(0.195, abs(sep) * 0.6)
    pitch = max(0.75, abs(sep) + half_width + clearance.min_clearance_mm + 0.1)
    span = pitch + 2 * bevel
    loss = 4 * bevel * (2 - math.sqrt(2))
    base = start + normal * sep / 2
    minimum = 2 * bevel + 0.25
    maximum = (target + loss) / 2
    if maximum < minimum:
        return None
    best, replacement = 0.0, None
    for pos in np.arange(low + 0.125, high - 0.125 - span, 0.045):
        for side in (-1, 1):
            lo, hi = minimum, maximum
            for step in range(10):
                amp = hi if not step else (lo + hi) / 2
                gain = 2 * amp - loss
                if gain <= best:
                    lo = amp
                    continue
                end = pos + span
                local = [(low, 0), (pos, 0), (pos + bevel, bevel), (pos + bevel, amp - bevel),
                         (pos + 2 * bevel, amp), (end - 2 * bevel, amp),
                         (end - bevel, amp - bevel), (end - bevel, bevel), (end, 0), (high, 0)]
                center = [Point2D(*(base + axis * x + normal * y * side)) for x, y in local]
                rails = []
                for seg, distance, reverse in ((positive, -sep/2, False), (negative, sep/2, dot < 0)):
                    rail = offset_polyline_mitered(center, distance)
                    if reverse:
                        rail.reverse()
                    rail[0], rail[-1] = seg.start, seg.end
                    edges = [replace(seg, start=a, end=b, uuid=None, is_meander=True)
                             for a, b in zip(rail, rail[1:])]
                    if not _clear(space, removed, edges, clearance):
                        break
                    rails.append(edges)
                if len(rails) == 2:
                    lines = [shp.LineString([r[0].start.as_tuple(), *(e.end.as_tuple() for e in r)])
                             for r in rails]
                    if lines[0].distance(lines[1]) >= half_width + clearance.min_clearance_mm + 0.002:
                        best, replacement = gain, rails[0] + rails[1]
                        lo = amp
                        continue
                hi = amp
        if best >= target - 0.001:
            break
    return (best, replacement) if replacement else None


def extend_pair(board, segments, vias, config, pair, delta, *, layers=None):
    """A coupled U fold adds equal length to the two offset curves."""
    work = list(segments)
    clearance = XPConfig.from_router_config(config)
    layers = layers or config.stackup.signal_layers
    for _ in range(4):
        if delta < 0.15:
            break
        space = VectorizedSpace(board, work, vias)
        if space.tree is None:
            break
        rails = [[(i, s) for i, s in enumerate(work)
                  if s.net_id == nid and s.layer in layers and s.length_mm >= 1.4]
                 for nid in (pair.pos_net_id, pair.neg_net_id)]
        best = 0.0
        for i, pos in rails[0]:
            for j, neg in rails[1]:
                result = _parallel_fold(pos, neg, delta, space, {i, j}, config, clearance)
                if result and result[0] > best:
                    best, replacement = result
                    removed = {i, j}
        if best == 0:
            break
        work = [s for i, s in enumerate(work) if i not in removed] + replacement
        delta -= best
    return work


def _coalesce(board, segments, vias, nid):
    """Restore straight sections split into short pieces during width recovery."""
    dropped, merged = set(), []
    for chain in _chains(board, segments, vias, nid):
        i = 0
        while i < len(chain):
            first = chain[i][1]
            ux, uy = _unit(first.start, first.end)
            j = i + 1
            while j < len(chain):
                edge = chain[j][1]
                tx, ty = _unit(edge.start, edge.end)
                if ux * tx + uy * ty < 0.9999999 or edge.width_mm != first.width_mm:
                    break
                j += 1
            if j > i + 1:
                dropped.update(k for k, _ in chain[i:j])
                merged.append(replace(first, end=chain[j-1][1].end, uuid=None))
            i = j
    return [s for i, s in enumerate(segments) if i not in dropped] + merged


def recenter_clock(board, segments, vias, config, *, command_limit_mm, command_limit_ps,
                   pair_limit_mm, pair_limit_ps, min_coupled_pct):
    """Lengthen a shared reference only if the final measured command window improves."""
    groups = board.ddr_groups
    memories = config.topology.addr_cmd_ctrl_clock.dram_order
    if not groups.clock_pairs or len(memories) < 2:
        return segments
    clock = groups.clock_pairs[0]
    rails = {clock.pos_net_id, clock.neg_net_id}
    ids = rails | set(groups.acc_net_ids)

    def measure(work):
        return measure_em_uncontrolled_sink_paths(board, work, vias, config, net_ids=ids)

    def offsets(paths):
        result = {}
        for ref in memories:
            a, b = (paths[n].get(ref) for n in rails)
            if a is None or b is None:
                return {}
            if (abs(a[1] - b[1]) > pair_limit_mm or
                    (pair_limit_ps is not None and abs(a[0] - b[0]) > pair_limit_ps)):
                return {}
            for n in groups.acc_net_ids:
                if ref in paths[n]:
                    dt, dl, _ = paths[n][ref]
                    result[n, ref] = dl - (a[1] + b[1])/2, dt - (a[0] + b[0])/2
        return result

    def excess(dl, dt):
        error = abs(dl) - command_limit_mm
        if command_limit_ps is not None:
            error = max(error, (abs(dt) - command_limit_ps) / speed)
        return max(0.0, error)

    original = measure(segments)
    before = offsets(original)
    if not before:
        return segments
    lengths = [original[n][d] for d in memories for n in rails]
    speed = sum(v[0] for v in lengths) / max(1e-6, sum(v[1] for v in lengths))
    if speed <= 0:
        return segments
    deficit = max(dl - command_limit_mm for dl, _ in before.values())
    if command_limit_ps is not None:
        deficit = max(deficit, max((dt - command_limit_ps) / speed for _, dt in before.values()))
    if not 0.8 <= deficit <= min(12, 0.6 * command_limit_mm):
        return segments
    delta = round((deficit + 0.1) * 20) / 20
    work = extend_pair(board, segments, vias, config, clock, delta, layers=("F.Cu",))
    if work == segments:
        return segments
    limits = dict(command_limit_mm=command_limit_mm, command_limit_ps=command_limit_ps,
                  pair_limit_mm=pair_limit_mm, pair_limit_ps=pair_limit_ps,
                  min_coupled_pct=min_coupled_pct, commands_only=True, rounds=16)
    work = trim_sink_lengths(board, work, vias, config, **limits)
    adjusted = offsets(measure(work))
    short = {nid for (nid, _), (dl, dt) in adjusted.items()
             if dl < 0 and excess(dl, dt) > 0}
    if short:
        narrow = max(config.manufacturing.min_trace_width_mm, 0.115)
        candidate = [replace(s, width_mm=min(s.width_mm, narrow)) if s.net_id in short else s
                     for s in work]
        for nid in sorted(short):
            candidate = _coalesce(board, candidate, vias, nid)
        candidate = trim_sink_lengths(board, candidate, vias, config, **limits, restore_widths=False)
        candidate = adjust_se_widths(board, candidate, vias, config, target_pct=92)
        trial = offsets(measure(candidate))
        if trial.keys() == adjusted.keys() and sum(excess(*e) for e in trial.values()) < sum(
                excess(*e) for e in adjusted.values()):
            work = candidate
    final = measure(work)
    after = offsets(final)
    if after.keys() != before.keys() or any(
        original[n].keys() != final[n].keys() or any(
            final[n][d][2] != original[n][d][2] for d in original[n]) for n in ids
    ):
        return segments
    improvements = [excess(*before[key]) - excess(*after[key]) for key in before]
    if min(improvements) < -1e-5 or max(improvements) < 0.01:
        return segments
    view = copy.copy(board)
    view.segments = work
    if pair_coupling_pct(view, config, clock) < min_coupled_pct:
        return segments
    return work
