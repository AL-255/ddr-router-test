"""Final per-sink length correction using small, topology-preserving changes."""

from __future__ import annotations

import copy
import math
from collections import defaultdict
from dataclasses import replace
from typing import Iterable, Sequence

import shapely as shp

from ..config.schema import RouterConfig
from ..eval.quality_metrics import _compute_sk9_diff_coupling, pair_coupling_pct
from ..model.board import BoardModel
from ..model.netlist import SignalClass
from ..model.geometry import Point2D, TraceSegment, Via
from .accordion_tuner import VectorizedSpace, measure_em_uncontrolled_sink_paths
from .impedance_trim import adjust_diff_widths, adjust_se_widths
from .local_trunk import trunk_candidates
from .pocket_tuning import pocket_edits
from .types import XPConfig


def _unit(a: Point2D, b: Point2D) -> tuple[float, float]:
    d = max(1e-10, a.distance_to(b))
    return (b.x - a.x) / d, (b.y - a.y) / d


def _translate(p: Point2D, ux: float, uy: float, distance: float) -> Point2D:
    return Point2D(round(p.x + ux * distance, 6), round(p.y + uy * distance, 6))


def _slide_moves(
    chain: list[tuple[int, TraceSegment]], delta: float,
) -> Iterable[tuple[float, dict[int, TraceSegment]]]:
    """Translate an edge parallel to itself by extending its incident rays."""
    for j in range(1, len(chain) - 1):
        (i0, a), (i1, b), (i2, c) = chain[j - 1:j + 2]
        ux, uy = _unit(a.start, a.end)
        vx, vy = _unit(b.start, b.end)
        wx, wy = _unit(c.end, c.start)
        # The endpoints travel along the incident rays in a fixed ratio,
        # preserving all three directions. Length is affine in displacement.
        den = vx * wy - vy * wx
        if abs(den) < 0.2:
            continue
        ratio = (vx * uy - vy * ux) / den
        stretch = vx * (ratio * wx - ux) + vy * (ratio * wy - uy)
        gain = 1.0 + ratio + stretch
        if abs(gain) < 0.1 or ratio < 0.1:
            continue
        step = delta / gain
        bound = min(0.85, 0.85 / ratio)
        for seg, rate in ((a, 1), (b, stretch), (c, ratio)):
            if step * rate < 0:
                bound = min(bound, (seg.length_mm - 0.08) / abs(rate))
        if bound <= 0.005:
            continue
        for scale in (1.0, 0.75, 0.5, 0.25, 0.12):
            shift = math.copysign(min(bound, abs(step)) * scale, step)
            p = _translate(a.end, ux, uy, shift)
            q = _translate(c.start, wx, wy, shift * ratio)
            yield shift * gain, {
                i0: replace(a, end=p), i1: replace(b, start=p, end=q), i2: replace(c, start=q),
            }


def _fold_moves(chain, delta):
    """Move a whole fold along its opposing parallel legs."""
    for i, (_, a) in enumerate(chain):
        ux, uy = _unit(a.start, a.end)
        for j in range(i + 3, min(i + 16, len(chain))):
            b = chain[j][1]
            vx, vy = _unit(b.start, b.end)
            if ux * vx + uy * vy > -0.99999:
                continue
            step = max(-min(a.length_mm, b.length_mm) + 0.05, min(delta * 0.5, 1.5))
            if delta * step <= 0:
                continue
            for scale in (1.0, 0.66, 0.33):
                shift = step * scale
                indices = set()
                moved = []
                for k in range(i, j + 1):
                    idx, s = chain[k]
                    indices.add(idx)
                    moved.append(replace(
                        s,
                        start=s.start if k == i else _translate(s.start, ux, uy, shift),
                        end=s.end if k == j else _translate(s.end, ux, uy, shift),
                    ))
                yield 2 * shift, indices, moved


def _chains(
    board: BoardModel, segments: Sequence[TraceSegment], vias: Sequence[Via], nid: int,
) -> Iterable[list[tuple[int, TraceSegment]]]:
    """Separate runs at layer changes, pads, vias, and all junctions."""
    by_layer = defaultdict(dict)
    for i, s in enumerate(segments):
        if s.net_id == nid:
            by_layer[s.layer][i] = s
    anchors = [(v.pos, v.pad_mm / 2 + 0.05) for v in vias if v.net_id == nid]
    anchors += [(p.pos, max(p.size_mm) / 2 + 0.06) for p in board.get_pads_by_net(nid)]
    for edges in by_layer.values():
        incident = defaultdict(list)
        for i, s in edges.items():
            incident[s.start].append(i)
            incident[s.end].append(i)
        stops = {p for p, idxs in incident.items() if len(idxs) != 2 or
                 any(p.distance_to(q) <= r for q, r in anchors)}
        todo = set(edges)
        for start in sorted(stops, key=lambda p: (p.x, p.y)):
            for first in incident[start]:
                index, p = first, start
                chain = []
                while index in todo:
                    todo.remove(index)
                    s = edges[index]
                    if s.start != p:
                        s = replace(s, start=s.end, end=s.start)
                    chain.append((index, s))
                    p = s.end
                    if p in stops:
                        break
                    left, right = incident[p]
                    index = left if right == index else right
                if chain:
                    yield chain


def _clear(
    space: VectorizedSpace, indices: set[int], changes: list[TraceSegment], xcfg: XPConfig,
) -> bool:
    if space.tree is None:
        return False
    skipped = {space.seg_idx_to_obs.get(i) for i in indices}
    reach = max(space.max_radius + max(xcfg.min_clearance_mm + 0.002, 0.14),
                space.max_drill_radius + xcfg.min_via_hole_clearance_mm + 0.003)
    if len(changes) > 3:
        lines = [s.to_centerline() for s in changes]
        for i, s in enumerate(changes):
            for j in range(i + 3, len(changes)):
                gap = 0.5 * (s.width_mm + changes[j].width_mm) + 0.14
                # A short miter is part of the same corner. Only distinct
                # fold legs need a full copper gap at the nearest points.
                separation = lines[i].distance(lines[j])
                if separation >= gap:
                    continue
                between = sum(t.length_mm for t in changes[i + 1:j])
                if separation < 1e-6 or between >= gap or separation < 0.70 * between:
                    return False
    for i, s in enumerate(changes):
        line = lines[i] if len(changes) > 3 else s.to_centerline()
        if space.board_safe_area is not None and not space.board_safe_area.covers(line):
            return False
        for oid in space.tree.query(line, predicate="dwithin", distance=reach + s.width_mm * 0.5):
            if oid in skipped or space.layers[oid] not in (s.layer, "ALL"):
                continue
            geom = space.geos[oid]
            same = space.net_ids[oid] == s.net_id
            if same and oid < len(space.seg_idx_to_obs):
                if s.start.as_tuple() in geom.coords or s.end.as_tuple() in geom.coords:
                    continue
            elif same and any(geom.distance(shp.Point(p.as_tuple())) <= space.radii[oid] + 0.06
                              for p in (s.start, s.end)):
                continue
            clearance = max(xcfg.min_clearance_mm + 0.002, 0.14 if same else 0.0)
            radius = space.radii[oid] + clearance
            if space.is_via[oid]:
                radius = max(radius, space.drill_radii[oid] + xcfg.min_via_hole_clearance_mm + 0.003)
            if line.distance(geom) < 0.5 * s.width_mm + radius - 1e-7:
                return False
    return True


def _shortcuts(runs, amount):
    """Replace a contiguous run by one of the two shortest octilinear elbows."""
    for run in runs:
        for i in range(len(run) - 1):
            a = run[i][1].start
            length = run[i][1].length_mm
            for j in range(i + 1, min(i + 15, len(run))):
                b = run[j][1].end
                length += run[j][1].length_mm
                dx, dy = b.x - a.x, b.y - a.y
                diag = min(abs(dx), abs(dy))
                direct = max(abs(dx), abs(dy)) + (math.sqrt(2) - 1) * diag
                gain = length - direct
                if gain < 0.02 or gain > amount + 0.025 or direct < 0.10:
                    continue
                sx, sy = math.copysign(diag, dx), math.copysign(diag, dy)
                first = Point2D(round(a.x + sx, 6), round(a.y + sy, 6))
                last = Point2D(round(b.x - sx, 6), round(b.y - sy, 6))
                for elbow in (first, last):
                    points = [a, b] if min(a.distance_to(elbow), b.distance_to(elbow)) < 0.01 else [a, elbow, b]
                    ext = ([run[i - 1][1].start] if i else []) + points
                    if j < len(run) - 1:
                        ext.append(run[j + 1][1].end)
                    turns = [_unit(p, q) for p, q in zip(ext, ext[1:])]
                    if any(u * w + v * z < 0.70 for (u, v), (w, z) in zip(turns, turns[1:])):
                        continue
                    base = run[i][1]
                    width = min(s.width_mm for _, s in run[i:j + 1])
                    new = [TraceSegment(base.net_id, base.layer, p, q, width)
                           for p, q in zip(points, points[1:])]
                    yield -gain, {k for k, _ in run[i:j + 1]}, new


def _edits(board, work, vias, nid, required, margin, space, xcfg):
    from .accordion_tuner import search_vectorized_accordion_bay

    runs = list(_chains(board, work, vias, nid))
    moves = [(g, set(m), list(m.values())) for run in runs for g, m in _slide_moves(run, required)]
    moves.extend(m for run in runs for m in _fold_moves(run, required))
    if required < -0.015:
        moves.extend(_shortcuts(runs, -required + margin))
    strobe = board.ddr_groups.get(nid).signal_class == SignalClass.DDR_DQS

    def rank(move):
        gain, indices, repl = move
        # Preserve the controlled trunk. Prefer phase corrections confined to
        # the package breakout, including several small bends if necessary.
        exposed = strobe and any(not board.segment_in_bga_neckdown_collar(work[i])
                                       for i in indices)
        return exposed, abs(gain - required)

    for gain, indices, repl in sorted(moves, key=rank):
        if abs(gain) > 0.002 and _clear(space, indices, repl, xcfg):
            yield indices, repl
    if required < 0.025:
        return
    edges = sorted((e for run in runs for e in run), key=lambda e: -e[1].length_mm)
    for i, seg in edges:
        if seg.length_mm < 0.88:
            break
        amt, poly = search_vectorized_accordion_bay(
            space, i, seg, required, xcfg.min_clearance_mm + 0.007,
            max_folds=4, max_amp_mm=min(3.6, required + 0.5),
            min_seg_len_mm=0.88, self_gap_mm=max(0.22, 1.6 * seg.width_mm),
            max_overshoot_mm=min(0.05, margin),
        )
        if poly is None or amt <= 0.005:
            continue
        points = [seg.start] + [Point2D(round(float(x), 6), round(float(y), 6)) for x, y in poly] + [seg.end]
        repl = [TraceSegment(nid, seg.layer, a, b, seg.width_mm, is_meander=True)
                for a, b in zip(points, points[1:])]
        yield {i}, repl
    if not board.ddr_groups.get(nid).signal_class.is_differential and required >= 0.10:
        yield from pocket_edits(space, edges, required, margin, xcfg, _clear)


def _required_change(path, target, mm_limit, ps_limit):
    """Find the feasible incremental length window at the current mean velocity."""
    ps, length, _ = path
    delta_ps, delta_mm = target[0] - ps, target[1] - length
    lo, hi = delta_mm - mm_limit, delta_mm + mm_limit
    if ps_limit is not None:
        speed = length / max(ps, 1e-6)
        lo = max(lo, (delta_ps - ps_limit) * speed)
        hi = min(hi, (delta_ps + ps_limit) * speed)
    # Never sacrifice a length pass to force a physically incompatible delay.
    if lo > hi:
        lo = hi = max(delta_mm - mm_limit + 0.005, min(delta_mm + mm_limit - 0.005,
                                                        delta_ps * length / max(ps, 1e-6)))
    if lo <= 0 <= hi:
        return 0.0
    slack = min(0.10, 0.35 * (hi - lo))
    return lo + slack if lo > 0 else hi - slack


def trim_sink_lengths(
    board: BoardModel,
    segments: Sequence[TraceSegment],
    vias: Sequence[Via],
    config: RouterConfig,
    *,
    byte_limit_mm: float = 1.65,
    command_limit_mm: float = 20.0,
    pair_limit_mm: float = 0.25,
    byte_limit_ps: float | None = None,
    command_limit_ps: float | None = None,
    pair_limit_ps: float | None = None,
    min_coupled_pct: float = 80.0,
    rounds: int = 6,
    commands_only: bool = False,
    restore_widths: bool = True,
) -> list[TraceSegment]:
    """Reduce skew within both physical length and optional electrical delay windows."""
    work = list(segments)
    if restore_widths:
        work = adjust_diff_widths(board, work, vias, config)
        # Leave impedance margin before lengthening neckdowns.
        work = adjust_se_widths(board, work, vias, config, target_pct=92.0)
    xcfg = XPConfig.from_router_config(config)
    groups = board.ddr_groups
    paths = measure_em_uncontrolled_sink_paths(board, work, vias, config)
    space = None

    def tune(nid, refs, mm, ps):
        nonlocal space, work
        for _ in range(rounds):
            need = {d: _required_change(paths[nid][d], ref, mm, ps) for d, ref in refs.items()}
            if not need:
                break
            worst = max(need, key=lambda d: abs(need[d]))
            if abs(need[worst]) < 0.002:
                break
            if space is None:
                space = VectorizedSpace(board, work, vias)
            # Only the edited net enters the trial delay graph. Materialize
            # the full board once, after the new geometry is accepted.
            active = [(i, s) for i, s in enumerate(work) if s.net_id == nid]
            for removed, repl in _edits(board, work, vias, nid, need[worst], mm * 0.6, space, xcfg):
                trial = [s for i, s in active if i not in removed] + repl
                updated = measure_em_uncontrolled_sink_paths(board, trial, vias, config, net_ids={nid})[nid]
                if updated.keys() != paths[nid].keys():
                    continue
                if any(updated[d][2] != paths[nid][d][2] for d in updated):
                    continue
                after = {d: _required_change(updated[d], ref, mm, ps) for d, ref in refs.items()}
                if abs(after[worst]) >= abs(need[worst]) - 0.001:
                    continue
                if any(abs(after[d]) > abs(need[d]) + 1e-5 or
                       abs(updated[d][1] - ref[1]) > max(mm, abs(paths[nid][d][1] - ref[1])) + 1e-6
                       for d, ref in refs.items()):
                    continue
                work = [s for i, s in enumerate(work) if i not in removed] + repl
                paths[nid], space = updated, None
                break
            else:
                break

    def reroute(nid, refs, mm, ps):
        nonlocal work, space
        def skew(path):
            score = 0.0
            for d, ref in refs.items():
                score = max(score, abs(path[d][1] - ref[1]) / mm)
                if ps is not None:
                    score = max(score, abs(path[d][0] - ref[0]) / ps)
            return score

        before = paths[nid]
        best = skew(before)
        if best <= 1 or not any(before[d][1] > ref[1] for d, ref in refs.items()):
            return False
        if space is None:
            space = VectorizedSpace(board, work, vias)
        winner = None
        active = [(i, s) for i, s in enumerate(work) if s.net_id == nid]
        for dropped, repl in trunk_candidates(space, work, vias, config, nid):
            trial = [s for i, s in active if i not in dropped] + repl
            update = measure_em_uncontrolled_sink_paths(board, trial, vias, config, net_ids={nid})[nid]
            if update.keys() != before.keys() or any(update[d][2] > before[d][2] for d in update):
                continue
            if any(abs(update[d][1] - ref[1]) > max(mm, abs(before[d][1] - ref[1])) + 1e-6
                   or (ps is not None and abs(update[d][0] - ref[0])
                       > max(ps, abs(before[d][0] - ref[0])) + 1e-6)
                   for d, ref in refs.items()):
                continue
            score = skew(update)
            if score < best - 0.005:
                winner = dropped, repl, update
                best = score
        if winner is None:
            return False
        dropped, repl, paths[nid] = winner
        work = [s for i, s in enumerate(work) if i not in dropped] + repl
        space = None
        return True

    def change_trunk_layer(nid, refs, mm, ps):
        """Retune a replacement trunk before deciding whether to keep it.

        A shorter inner-layer path can arrive late, and moving to an outer
        layer can make it too short. Keep every via and all package escapes.
        """
        nonlocal work, space
        if ps is None or len(refs) != 1 or len(config.stackup.signal_layers) < 3:
            return
        sink, ref = next(iter(refs.items()))

        def cost(path):
            delay, length, _ = path[sink]
            return max(abs(length-ref[1])/mm, abs(delay-ref[0])/ps)

        before = paths[nid]
        best = cost(before)
        if best <= 1:
            return
        if space is None:
            space = VectorizedSpace(board, work, vias)
        old, original_space = work, space
        active = [(i, s) for i, s in enumerate(work) if s.net_id == nid]
        winner = None
        for dropped, repl in trunk_candidates(original_space, old, vias, config, nid):
            trial = [s for i, s in active if i not in dropped] + repl
            update = measure_em_uncontrolled_sink_paths(board, trial, vias, config, net_ids={nid})[nid]
            if update.keys() != before.keys() or any(update[d][2] != before[d][2] for d in update):
                continue
            correction = _required_change(update[sink], ref, mm, ps)
            if abs(correction) > 9 or (correction < -1 and cost(update) > best):
                continue
            work = [s for i, s in enumerate(old) if i not in dropped] + repl
            paths[nid], space = update, None
            tune(nid, refs, mm, ps)
            current = paths[nid]
            score = cost(current)
            if (score < best-.001 and
                    abs(current[sink][1]-ref[1]) <= max(mm, abs(before[sink][1]-ref[1]))+1e-6 and
                    abs(current[sink][0]-ref[0]) <= max(ps, abs(before[sink][0]-ref[0]))+1e-6):
                best, winner = score, (work, current)
                if best <= 1:
                    break
        if winner is not None:
            work, paths[nid] = winner
            space = None
        else:
            work, paths[nid], space = old, before, original_space

    def pair_means(pair, sinks):
        if not pair:
            return {}
        p, n = pair.pos_net_id, pair.neg_net_id
        refs = [d for d in sinks if d in paths[p] and d in paths[n]]
        # Start with the shorter rail and use the opposite rail as its reference.
        for a, b in sorted(((p, n), (n, p)), key=lambda t: sum(paths[t[0]][d][1] for d in refs)):
            tune(a, {d: paths[b][d] for d in refs}, pair_limit_mm, pair_limit_ps)
        return {d: tuple(0.5 * (x + y) for x, y in zip(paths[p][d], paths[n][d])) for d in refs}

    def center_pair(pair, refs, members, mm, ps):
        nonlocal work, space
        if not pair or not refs:
            return
        p, n = pair.pos_net_id, pair.neg_net_id
        original = work, paths[p], paths[n]

        def coupling(segs):
            view = copy.copy(board)
            view.segments = segs
            return _compute_sk9_diff_coupling(view, config, {})[:2]

        shift_pair(pair, refs, members, mm, ps, 0.12)
        if work is original[0]:
            return
        score = coupling(work)
        if score[0] >= min_coupled_pct or score >= coupling(original[0]):
            return
        best = work, paths[p], paths[n]
        # An overlong slide may uncouple an exposed bend. Retry closer to
        # the feasible window's boundary while preserving both constraints.
        for extra in (0.025, 0.05, 0.2):
            work, paths[p], paths[n] = original
            space = None
            shift_pair(pair, refs, members, mm, ps, extra)
            if work is not original[0]:
                updated = coupling(work)
                if updated > score:
                    best, score = (work, paths[p], paths[n]), updated
                    if score[0] >= min_coupled_pct:
                        break
        work, paths[p], paths[n] = best
        space = None

    def shift_pair(pair, refs, members, mm, ps, extra):
        """Shift both rails if every associated path permits the same correction."""
        nonlocal work, space
        if not refs:
            return
        p, n = pair.pos_net_id, pair.neg_net_id

        def deviations(measured):
            return [(paths[nid][d][1] - ref[1], paths[nid][d][0] - ref[0])
                    for d, ref in measured.items() for nid in members if d in paths.get(nid, {})]

        before = deviations(refs)
        if not before:
            return
        # Each bound is expressed as the permitted signed length adjustment
        # to the reference. Preserve all sinks that currently meet the budget.
        delay = sum(r[0] for r in refs.values()) / max(1e-6, sum(r[1] for r in refs.values()))
        low = max(dl - mm for dl, dt in before)
        high = min(dl + mm for dl, dt in before)
        if ps is not None:
            low = max(low, max((dt - ps) / delay for dl, dt in before))
            high = min(high, min((dt + ps) / delay for dl, dt in before))
        if low > high or low <= 0 <= high:
            return
        diff = low + min(extra, (high - low) / 2) if low > 0 else high - min(extra, (high - low) / 2)
        if abs(diff) > max(0.90, 0.60 * mm):
            return

        # A matched slide moves both nested corners by the same vector.
        # The pair pitch and both incident directions remain unchanged.
        if len(refs) == 1:
            if space is None:
                space = VectorizedSpace(board, work, vias)
            slides = []
            for rail in (p, n):
                slides.append([move for run in _chains(board, work, vias, rail)
                               for move in _slide_moves(run, diff)])
            sink = next(iter(refs))
            for gain, left in sorted(slides[0], key=lambda move: abs(move[0] - diff)):
                if abs(gain - diff) > 0.12:
                    continue
                a = list(left.values())[1]
                for other, right in slides[1]:
                    if abs(gain - other) > 1e-5:
                        continue
                    b = list(right.values())[1]
                    if a.layer != b.layer:
                        continue
                    nominal = config.diff_gap(a.layer) + 0.5 * (a.width_mm + b.width_mm)
                    if abs(a.to_centerline().distance(b.to_centerline()) - nominal) > 0.002:
                        continue
                    ids = set(left) | set(right)
                    if not all(_clear(space, ids, list(m.values()), xcfg) for m in (left, right)):
                        continue
                    if any(u.to_centerline().distance(v.to_centerline()) <
                           0.5 * (u.width_mm + v.width_mm) + xcfg.min_clearance_mm + 0.002
                           for u in left.values() for v in right.values()):
                        continue
                    trial = list(work)
                    for i, edge in (left | right).items():
                        trial[i] = edge
                    measured = measure_em_uncontrolled_sink_paths(
                        board, trial, vias, config, net_ids={p, n})
                    if any(measured[r].keys() != paths[r].keys()
                           or measured[r][sink][2] != paths[r][sink][2] for r in (p, n)):
                        continue
                    lp, ln = measured[p][sink], measured[n][sink]
                    if abs(lp[1] - ln[1]) > pair_limit_mm or (
                        pair_limit_ps is not None and abs(lp[0] - ln[0]) > pair_limit_ps
                    ):
                        continue
                    mean = {sink: tuple(0.5 * (x + y) for x, y in zip(lp, ln))}
                    if all(abs(dl) <= mm and (ps is None or abs(dt) <= ps)
                           for dl, dt in deviations(mean)):
                        work, paths[p], paths[n], space = trial, measured[p], measured[n], None
                        return

        old = work, paths[p], paths[n]
        for rail in (p, n):
            shifted = {d: (paths[rail][d][0] + diff * delay, paths[rail][d][1] + diff)
                       for d in refs}
            tune(rail, shifted, min(0.06, pair_limit_mm / 3), None)
        moved = {d: tuple(0.5 * (x + y) for x, y in zip(paths[p][d], paths[n][d])) for d in refs}
        aligned = all(abs(paths[p][d][1] - paths[n][d][1]) <= pair_limit_mm and
                      (pair_limit_ps is None or abs(paths[p][d][0] - paths[n][d][0]) <= pair_limit_ps)
                      for d in refs)
        if aligned and all(abs(dl) <= mm and (ps is None or abs(dt) <= ps)
                           for dl, dt in deviations(moved)):
            return
        work, paths[p], paths[n] = old
        space = None

    def repair_coupling(pair, sinks, members, mm, ps):
        """Slide one edge between two 45-degree bends without changing the via map."""
        nonlocal work, space
        if pair is None or not min_coupled_pct:
            return
        p, n = pair.pos_net_id, pair.neg_net_id
        refs = [d for d in sinks if d in paths[p] and d in paths[n]]
        if not refs:
            return
        view = copy.copy(board)
        view.segments = work
        score = pair_coupling_pct(view, config, pair)
        if score >= min_coupled_pct:
            return

        def acceptable(updated):
            for rail in (p, n):
                if updated[rail].keys() != paths[rail].keys() or any(
                    entry[2] != paths[rail][d][2] for d, entry in updated[rail].items()
                ):
                    return False
            for d in refs:
                a, b = updated[p][d], updated[n][d]
                if abs(a[1] - b[1]) > pair_limit_mm or (
                        pair_limit_ps is not None and abs(a[0] - b[0]) > pair_limit_ps):
                    return False
                for nid in members:
                    if d not in paths.get(nid, {}):
                        continue
                    dt, dl, _ = paths[nid][d]
                    if abs(dl - (a[1] + b[1]) / 2) > mm or (
                            ps is not None and abs(dt - (a[0] + b[0]) / 2) > ps):
                        return False
            return True

        for _ in range(3):
            if space is None:
                space = VectorizedSpace(board, work, vias)
            winner = None
            best = score
            for rail in (p, n):
                for run in _chains(board, work, vias, rail):
                    for j in range(len(run) - 2):
                        bend = run[j:j + 3]
                        if all(board.segment_in_bga_neckdown_collar(s) for _, s in bend):
                            continue
                        for delta in (-0.018, 0.018, -0.032, 0.032, -0.05, 0.05):
                            move = next(iter(_slide_moves(bend, delta)), None)
                            if move is None:
                                break
                            _, changes = move
                            if not _clear(space, set(changes), list(changes.values()), xcfg):
                                continue
                            trial = list(work)
                            for idx, edge in changes.items():
                                trial[idx] = edge
                            view.segments = trial
                            pct = pair_coupling_pct(view, config, pair)
                            if pct <= best or pct < score + 0.25:
                                continue
                            updated = measure_em_uncontrolled_sink_paths(
                                board, trial, vias, config, net_ids={p, n})
                            if acceptable(updated):
                                winner, best = (trial, updated), pct
            if winner is None:
                break
            work, updated = winner
            paths[p], paths[n], space = updated[p], updated[n], None
            score = best
            if score >= min(100.0, min_coupled_pct + 5):
                break

    for lane in (() if commands_only else groups.byte_lanes.values()):
        sink = lane.dram_ref
        refs = pair_means(lane.dqs_pair, [sink])
        for nid in [*lane.dq_net_ids, lane.dm_net_id]:
            if sink in paths.get(nid, {}):
                tune(nid, refs, byte_limit_mm, byte_limit_ps)
                if reroute(nid, refs, byte_limit_mm, byte_limit_ps):
                    tune(nid, refs, byte_limit_mm, byte_limit_ps)
                change_trunk_layer(nid, refs, byte_limit_mm, byte_limit_ps)
        center_pair(lane.dqs_pair, refs, [*lane.dq_net_ids, lane.dm_net_id], byte_limit_mm, byte_limit_ps)
        repair_coupling(lane.dqs_pair, [sink], [*lane.dq_net_ids, lane.dm_net_id],
                        byte_limit_mm, byte_limit_ps)
    if groups.clock_pairs:
        refs = pair_means(groups.clock_pairs[0], config.topology.addr_cmd_ctrl_clock.dram_order)
        for nid in groups.acc_net_ids:
            targets = {d: r for d, r in refs.items() if d in paths[nid]}
            tune(nid, targets, command_limit_mm, command_limit_ps)
            if reroute(nid, targets, command_limit_mm, command_limit_ps):
                tune(nid, targets, command_limit_mm, command_limit_ps)
        center_pair(groups.clock_pairs[0], refs, groups.acc_net_ids, command_limit_mm, command_limit_ps)
        pair_means(groups.clock_pairs[0], config.topology.addr_cmd_ctrl_clock.dram_order)
        repair_coupling(groups.clock_pairs[0], refs, groups.acc_net_ids,
                        command_limit_mm, command_limit_ps)
    return work
