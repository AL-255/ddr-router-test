"""Periodic backside tracks for rows of identical SDRAM packages."""

from __future__ import annotations

import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

from ..model.board import BoardModel
from ..model.geometry import Point2D, TraceSegment, Via
from ..model.solution import RoutingSolution
from .native_router import ensure_native_octilinear_binary


@dataclass
class RowPlan:
    """Grid samples and ordered breakouts in package coordinates, in 0.1 mm units."""

    refs: tuple[str, ...]
    centers: tuple[int, ...]
    y: int
    pitch: int
    phase: int
    taps: dict[int, tuple[int, int]]
    pads: dict[int, tuple[int, int]]
    samples: dict[int, tuple[int, ...]]
    obstacles: list[tuple[int, int]]

    def height(self, net_id: int, x: int) -> int:
        return self.y + self.samples[net_id][(x - self.phase) % self.pitch]

    def copper(self, *, width_mm: float = .09) -> RoutingSolution:
        """Expand tracks, keeping electrical junctions explicit at every receiver."""
        segments = []
        vias = []
        for net_id, (dx, dy) in self.taps.items():
            px, py = self.pads[net_id]
            for cx in self.centers:
                pad = Point2D((cx+px)/10, (self.y+py)/10)
                tap = Point2D((cx+dx)/10, (self.y+dy)/10)
                segments.append(TraceSegment(net_id, "F.Cu", pad, tap, width_mm))
                vias.append(Via(net_id, tap, .4, .2))
            last = None
            for x in range(self.centers[0]+dx, self.centers[-1]+dx+1):
                y = self.height(net_id, x)
                if (x-dx not in self.centers and
                        self.height(net_id, x-1) + self.height(net_id, x+1) == 2*y):
                    continue
                point = Point2D(x/10, y/10)
                if last is not None:
                    segments.append(TraceSegment(net_id, "B.Cu", last, point, width_mm))
                last = point
        return RoutingSolution(segments=segments, vias=vias, routed_net_ids=set(self.taps))


def plan_memory_row(
    board: BoardModel, refs: list[str], *, pitch: int = 4, beam: int = 60,
    window: int = 18, timeout: float = 4.0,
) -> RowPlan | None:
    """Return a proposal for subsequent full-board clearance and timing checks."""
    if len(refs) < 2 or len(board.ddr_groups.clock_pairs) != 1:
        return None
    grid = lambda mm: round(mm*10)
    row = tuple(sorted(refs, key=lambda ref: board.footprints[ref].pos.x))
    centers = tuple(grid(board.footprints[ref].pos.x) for ref in row)
    y = grid(board.footprints[row[0]].pos.y)
    period = centers[1] - centers[0]
    if (not 20 <= period <= 512 or 2*window >= period or
            any(centers[i] != centers[0]+i*period or grid(board.footprints[ref].pos.y) != y
                for i, ref in enumerate(row))):
        return None
    ck = board.ddr_groups.clock_pairs[0]
    clock = [ck.neg_net_id, ck.pos_net_id]
    shared = set.intersection(*(
        {p.net_id for p in board.footprints[ref].pads} for ref in row
    )) & set(board.ddr_groups.all_ddr_net_ids)
    if not set(clock) <= shared or not 3 <= len(shared) <= 64:
        return None
    pads = {}
    for ref, x in zip(row, centers):
        offsets = {}
        for pad in board.footprints[ref].pads:
            if pad.net_id not in shared:
                continue
            u, v = grid(pad.pos.x)-x, grid(pad.pos.y)-y
            if pad.net_id in offsets or abs(pad.pos.x*10-x-u) + abs(pad.pos.y*10-y-v) > 1e-5:
                return None
            offsets[pad.net_id] = (u, v)
        if pads and pads != offsets:
            return None
        pads = offsets
    clock.sort(key=lambda net: pads[net][1])
    a, b = (pads[i] for i in clock)
    half = (b[1] - a[1]) // 2
    if (a[0] != b[0] or not 4 <= half <= 8 or 2*half != b[1]-a[1] or
            any(abs(u)+half > period//2 or abs(v)>512 for u, v in pads.values())):
        return None
    nets = sorted(shared-set(clock)) + clock
    obstacles = []
    via_points = {(grid(v.pos.x), grid(v.pos.y)-y) for v in board.vias
                  if v.net_id not in board.ddr_groups.all_ddr_net_ids}
    for vx, vy in sorted(via_points):
        dx = vx - centers[0]
        if abs(dx) > period//2 or abs(vy) > 512:
            continue
        if all((cx+dx, vy) in via_points for cx in centers):
            obstacles.append((dx, vy))
    if len(obstacles) > 256:
        return None
    header = (len(nets), period, half, pitch, -half, window, beam)
    lines = [header, *(pads[n] for n in nets), (len(obstacles),), *obstacles]
    with tempfile.TemporaryDirectory(prefix="ddr_row_") as name:
        source = Path(name) / "row.txt"
        dest = Path(name) / "tracks.txt"
        source.write_text("".join(" ".join(map(str, row))+"\n" for row in lines), encoding="ascii")
        cmd = [ensure_native_octilinear_binary(), "--row", source, "--out", dest]
        run = subprocess.run(cmd, capture_output=True, timeout=timeout)
        if run.returncode == 1:
            return None
        run.check_returncode()
        taps, samples = {}, {}
        for line in dest.read_text(encoding="ascii").splitlines():
            i, u, v, *track = map(int, line.split())
            taps[nets[i]] = (u, v)
            samples[nets[i]] = tuple(track)
    return RowPlan(row, centers, y, period, centers[0]+taps[clock[0]][0], taps, pads, samples, obstacles)
