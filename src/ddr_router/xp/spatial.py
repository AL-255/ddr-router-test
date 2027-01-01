"""Conservative broad phase for repeated local clearance queries in board mm."""

from __future__ import annotations

from collections import defaultdict
from math import floor

from ..model.geometry import TraceSegment, Via


class BoundsIndex:
    """Bin copper by its inclusive bounding box on a 1 mm lattice.

    Queries may yield false positives. Always recheck against the current
    geometry. Re-inserting an index after a move is sufficient, since stale
    bins can only add candidates. Rebuild at the start of each repair pass.
    """

    def __init__(self) -> None:
        self.bins: dict[tuple[int, int], list[int]] = defaultdict(list)
        self.large: list[tuple[int, int, int, int, int]] = []

    def copy(self) -> BoundsIndex:
        """Isolate incremental additions made during a tentative reroute."""
        result = BoundsIndex()
        result.bins.update((cell, list(items)) for cell, items in self.bins.items())
        result.large = self.large.copy()
        return result

    def add(self, idx: int, x0: float, y0: float, x1: float, y1: float) -> None:
        l, t, r, b = floor(x0), floor(y0), floor(x1), floor(y1)
        if (r-l+1) * (b-t+1) > 4096:
            self.large.append((l, t, r, b, idx))
            return
        for x in range(l, r + 1):
            for y in range(t, b + 1):
                self.bins[x, y].append(idx)

    def add_via(self, idx: int, via: Via) -> None:
        x, y = via.pos.x, via.pos.y
        r = 0.5 * max(via.pad_mm, via.drill_mm)
        self.add(idx, x - r, y - r, x + r, y + r)

    def add_segment(self, idx: int, seg: TraceSegment, min_width: float = 0.0) -> None:
        a, b = seg.start, seg.end
        h = 0.5 * max(min_width, seg.width_mm)
        self.add(idx, min(a.x, b.x) - h, min(a.y, b.y) - h,
                 max(a.x, b.x) + h, max(a.y, b.y) + h)

    def near_segment(self, seg: TraceSegment, gap: float) -> list[int]:
        a, b = seg.start, seg.end
        return self.query(min(a.x, b.x), min(a.y, b.y), max(a.x, b.x), max(a.y, b.y),
                          gap + seg.width_mm / 2)

    def query(self, x0: float, y0: float, x1: float, y1: float, margin: float) -> list[int]:
        l, t, r, b = floor(x0-margin), floor(y0-margin), floor(x1+margin), floor(y1+margin)
        found = {idx for a, c, u, v, idx in self.large if a <= r and c <= b and u >= l and v >= t}
        if (r-l+1) * (b-t+1) > len(self.bins):
            for (x, y), items in self.bins.items():
                if l <= x <= r and t <= y <= b:
                    found.update(items)
        else:
            for x in range(l, r + 1):
                for y in range(t, b + 1):
                    found.update(self.bins.get((x, y), ()))
        return sorted(found)
