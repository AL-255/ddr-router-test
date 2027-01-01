"""Construct a parallel channel between facing, aligned package rows."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from ..config.schema import RouterConfig
from ..model.board import BoardModel
from ..model.geometry import Point2D, TraceSegment, Via
from ..model.solution import RoutingSolution


@dataclass(frozen=True)
class _Track:
    x: float
    start: float
    end: float
    depth: int


def aligned_channel(
    board: BoardModel, cfg: RouterConfig, *, max_byte_vias: int, max_acc_vias: int,
    reverse_offsets: bool = False,
) -> RoutingSolution | None:
    """Build straight bundles and mirrored differential breakouts.

    Project along the package separation axis. The exposed row stays on
    the component side, while one deeper row uses dogbones and the back
    signal layer. Multi-drop nets and nonparallel rows use general search.
    All geometry still requires independent DRC and electrical screening.
    """
    topo = cfg.topology.addr_cmd_ctrl_clock
    if len(topo.dram_order) != 1:
        return None
    source, sink = topo.source_ref, topo.dram_order[0]
    a, b = (board.footprints[ref].pos for ref in (source, sink))
    vertical = abs(a.y - b.y) >= abs(a.x - b.x)
    sign = 1 if (a.y < b.y if vertical else a.x < b.x) else -1

    def project(pt):
        return (pt.x, pt.y * sign) if vertical else (pt.y, pt.x * sign)

    def point(x, y):
        x, y = round(x, 6), round(y * sign, 6)
        return Point2D(x, y) if vertical else Point2D(y, x)

    groups = board.ddr_groups
    endpoints = {}
    for nid in sorted(groups.all_ddr_net_ids):
        pads = board.get_pads_by_net(nid)
        by_ref = {pad.footprint_ref: pad for pad in pads}
        if len(pads) != 2 or set(by_ref) != {source, sink} or any("F.Cu" not in p.layers for p in pads):
            return None
        x0, y0 = project(by_ref[source].pos)
        x1, y1 = project(by_ref[sink].pos)
        if abs(x0 - x1) > 1e-6 or y1 - y0 < 2.0:
            return None
        endpoints[nid] = (x0, round(y0, 6), round(y1, 6))
    if not endpoints:
        return None
    front = max(y for _, y, _ in endpoints.values())
    back = min(y for _, _, y in endpoints.values())
    if back - front < 2.0:
        return None
    depth_rows = sorted({front - y for _, y, _ in endpoints.values()})
    if len(depth_rows) > 2:
        return None
    rows = defaultdict(list)
    tracks = {}
    for nid, (x, y0, y1) in endpoints.items():
        if abs((front - y0) - (y1 - back)) > 1e-5:
            return None
        depth = int(y0 < front - 1e-5)
        rows[depth].append(x)
        tracks[nid] = _Track(x, y0, y1, depth)
    for lane in groups.byte_lanes.values():
        row = {tracks[nid].depth for nid in lane.all_net_ids}
        if len(row) != 1 or (1 in row and max_byte_vias < 2):
            return None
    if max_acc_vias < 2 and any(tracks[n].depth for n in set(groups.acc_net_ids) | {
        net for pair in groups.clock_pairs for net in (pair.pos_net_id, pair.neg_net_id)
    }):
        return None
    pitch = {}
    for row, xs in rows.items():
        order = sorted(xs)
        pitch[row] = min((x2-x1 for x1, x2 in zip(order, order[1:])), default=0.8)
        if pitch[row] < 0.50:
            return None
    solution = RoutingSolution(routed_net_ids=set(tracks))
    mf = cfg.manufacturing

    def connect(nid, layer, pts, width):
        for p, q in zip(pts, pts[1:]):
            if p.distance_to(q) > 1e-6:
                solution.segments.append(TraceSegment(nid, layer, p, q, width))

    for nid, track in tracks.items():
        partner = groups.get(nid).diff_partner_net_id
        x, y0, y1 = track.x, track.start, track.end
        layer = "B.Cu" if track.depth else "F.Cu"
        width = cfg.diff_width(layer) if partner else cfg.se_width(layer)
        if track.depth:
            # Use the same diagonal in both packages. Every via remains on
            # its own track centre, including the clock pair.
            delta = min(0.60, pitch[track.depth] / 2.0)
            dx = (-1.0 if reverse_offsets else 1.0) * delta
            for y, dy in ((y0, -delta), (y1, delta)):
                position = point(x + dx, y + dy)
                solution.vias.append(Via(nid, position, mf.min_via_pad_mm, mf.min_via_drill_mm))
                connect(nid, "F.Cu", [point(x, y), position], width)
            x += dx
            y0 -= delta
            y1 += delta
        pts = [point(x, y0)]
        if partner:
            other = tracks.get(partner)
            if other is None or other.depth != track.depth:
                return None
            delta_x = other.x - track.x
            if abs(delta_x) > 1.6 * pitch[track.depth]:
                return None
            inward = (abs(delta_x) - cfg.diff_gap(layer) - width) / 2.0
            if inward < 0:
                return None
            cx = x + (inward if delta_x > 0 else -inward)
            lead = max(0.28, mf.min_via_pad_mm * 0.75)
            if 2 * (lead + inward) + 0.5 >= y1 - y0:
                return None
            pts.extend([point(x, y0 + lead), point(cx, y0 + lead + inward),
                        point(cx, y1 - lead - inward), point(x, y1 - lead)])
        pts.append(point(x, y1))
        connect(nid, layer, pts, width)
    return solution
