"""0.80mm BGA grid analyzer, ring depth classifier, and dogbone via candidate generator."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

from shapely.geometry import LineString, Point

from ..config.schema import RouterConfig
from ..model.board import BGAInfo, Pad
from ..model.geometry import Point2D, TraceSegment, Via


@dataclass(frozen=True)
class DogboneCandidate:
    """Candidate diagonal dogbone via position for a single BGA ball."""

    pad: Pad
    row: int
    col: int
    quadrant: Tuple[int, int]  # (dr, dc) in {-1, +1} x {-1, +1}
    grid_via_rc: Tuple[int, int]  # Odd half-pitch coordinates (2*r + dr, 2*c + dc)
    via_pos: Point2D
    min_pad_clearance_mm: float
    valid: bool


@dataclass
class BGAGridAnalysis:
    """Enriched structural analysis of a 0.80mm pitch BGA footprint."""

    bga: BGAInfo
    ring_depth: Dict[Tuple[int, int], int] = field(default_factory=dict)
    empty_interior_slots: Set[Tuple[int, int]] = field(default_factory=set)
    center_alley_adjacent: Set[Tuple[int, int]] = field(default_factory=set)
    dogbone_candidates: Dict[Tuple[int, int], List[DogboneCandidate]] = field(
        default_factory=dict
    )

    def max_ring(self) -> int:
        return max(self.ring_depth.values(), default=0)


def analyze_bga_grid(
    bga: BGAInfo,
    config: Optional[RouterConfig] = None,
    *,
    existing_vias: Sequence[Via] = (),
    existing_fcu_segments: Sequence[TraceSegment] = (),
) -> BGAGridAnalysis:
    """Compute ring depth, empty center-alley slots, and valid dogbone via candidates.

    Explicitly recognizes interior open corridors such as columns 4–6 of the
    96-ball Micron DDR3L FBGA (where adjacent balls can escape directly into the
    2.40 mm center alley on L1 without consuming a via) and excludes dogbone
    positions colliding with pre-existing power/GND/calibration vias or F.Cu stubs.
    """
    cfg = config if config is not None else RouterConfig()
    rows, cols = bga.num_rows, bga.num_cols
    occupied = set(bga.ball_grid.keys())

    # 1. Identify empty interior slots (e.g. cols 4-6 on 96-ball DDR3L FBGA)
    empty_interior: Set[Tuple[int, int]] = set()
    for r in range(rows):
        for c in range(cols):
            if (r, c) in occupied:
                continue
            # Interior if flanked on opposite sides by occupied balls in row or col
            has_left = any((r, cc) in occupied for cc in range(0, c))
            has_right = any((r, cc) in occupied for cc in range(c + 1, cols))
            has_up = any((rr, c) in occupied for rr in range(0, r))
            has_down = any((rr, c) in occupied for rr in range(r + 1, rows))
            if (has_left and has_right) or (has_up and has_down):
                empty_interior.add((r, c))

    # Detect wide interior alleys (>= 2 empty columns/rows wide) usable for L1 escape
    alley_adjacent: Set[Tuple[int, int]] = set()
    if empty_interior:
        # Mark empty slots that have at least one empty neighbor (wide alley >= 2 cells)
        wide_alley = {
            (r, c)
            for (r, c) in empty_interior
            if any(
                (r + dr, c + dc) in empty_interior
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
            )
        }
        for r, c in occupied:
            if any(
                (r + dr, c + dc) in wide_alley
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
            ):
                alley_adjacent.add((r, c))

    # 2. Multi-source BFS from exterior perimeter to compute exact ring depth
    ring_depth: Dict[Tuple[int, int], int] = {}
    q: deque[Tuple[int, int]] = deque()
    for r, c in occupied:
        on_outer_edge = (
            r == 0
            or r == rows - 1
            or c == 0
            or c == cols - 1
            or any(
                not (0 <= r + dr < rows and 0 <= c + dc < cols)
                or ((r + dr, c + dc) not in occupied and (r + dr, c + dc) not in empty_interior)
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
            )
        )
        if on_outer_edge:
            ring_depth[(r, c)] = 0
            q.append((r, c))

    while q:
        r, c = q.popleft()
        d = ring_depth[(r, c)]
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nb = (r + dr, c + dc)
            if nb in occupied and nb not in ring_depth:
                ring_depth[nb] = d + 1
                q.append(nb)

    # 3. Generate and validate diagonal dogbone via candidates at (±P/2, ±P/2)
    pitch = bga.pitch_mm
    half_p = 0.5 * pitch
    via_r = cfg.via_rules.signal_via.pad_mm / 2.0
    via_drill_r = cfg.via_rules.signal_via.drill_mm / 2.0
    min_clr = bga.effective_neckdown_clearance(cfg)
    neck_w = bga.effective_neckdown_width(cfg)
    min_x, min_y, max_x, max_y = bga.bbox

    # Pre-filter pre-existing non-DDR vias and F.Cu segments near this BGA
    pad_box = pitch * 1.5
    local_vias = [
        ev
        for ev in existing_vias
        if (min_x - pad_box <= ev.pos.x <= max_x + pad_box)
        and (min_y - pad_box <= ev.pos.y <= max_y + pad_box)
    ]
    local_fcu_segs: List[Tuple[TraceSegment, LineString]] = [
        (es, LineString([es.start.as_tuple(), es.end.as_tuple()]))
        for es in existing_fcu_segments
        if (
            max(es.start.x, es.end.x) >= min_x - pad_box
            and min(es.start.x, es.end.x) <= max_x + pad_box
            and max(es.start.y, es.end.y) >= min_y - pad_box
            and min(es.start.y, es.end.y) <= max_y + pad_box
        )
    ]

    candidates: Dict[Tuple[int, int], List[DogboneCandidate]] = {}
    for (r, c), pad in bga.ball_grid.items():
        pad_cands: List[DogboneCandidate] = []
        # Nearby pads within 1 grid cell for fast exact clearance verification
        nearby_pads = [
            bga.ball_grid[(r + nr, c + nc)]
            for nr in (-1, 0, 1)
            for nc in (-1, 0, 1)
            if (r + nr, c + nc) in bga.ball_grid
        ]
        for dr, dc in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
            gvr = 2 * r + dr
            gvc = 2 * c + dc
            vx = round(min_x + gvc * half_p, 6)
            vy = round(min_y + gvr * half_p, 6)
            vpos = Point2D(vx, vy)
            worst_clr = math.inf
            for npad in nearby_pads:
                pr = max(npad.size_mm) / 2.0
                clr = vpos.distance_to(npad.pos) - (pr + via_r)
                if clr < worst_clr:
                    worst_clr = clr
            valid = worst_clr >= min_clr - 1e-4

            if valid and local_vias:
                for ev in local_vias:
                    if ev.net_id == pad.net_id:
                        continue
                    dist = vpos.distance_to(ev.pos)
                    cu_clr = dist - (via_r + ev.pad_mm / 2.0)
                    hole_clr = dist - (via_drill_r + ev.drill_mm / 2.0)
                    if cu_clr < min_clr - 1e-4 or hole_clr < 0.25 - 1e-4:
                        valid = False
                        break

            if valid and local_fcu_segs:
                vpt = Point(vpos.x, vpos.y)
                stub_line = LineString([pad.pos.as_tuple(), vpos.as_tuple()])
                for es, es_line in local_fcu_segs:
                    if es.net_id == pad.net_id:
                        continue
                    if vpt.distance(es_line) < (via_r + es.width_mm / 2.0 + min_clr - 1e-4):
                        valid = False
                        break
                    if stub_line.distance(es_line) < (neck_w / 2.0 + es.width_mm / 2.0 + min_clr - 1e-4):
                        valid = False
                        break

            pad_cands.append(
                DogboneCandidate(
                    pad=pad,
                    row=r,
                    col=c,
                    quadrant=(dr, dc),
                    grid_via_rc=(gvr, gvc),
                    via_pos=vpos,
                    min_pad_clearance_mm=round(worst_clr, 4),
                    valid=valid,
                )
            )
        candidates[(r, c)] = pad_cands

    return BGAGridAnalysis(
        bga=bga,
        ring_depth=ring_depth,
        empty_interior_slots=empty_interior,
        center_alley_adjacent=alley_adjacent,
        dogbone_candidates=candidates,
    )
