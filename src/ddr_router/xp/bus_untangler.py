"""Planar 2-layer via-matrix permutation & Yan-Wong single-detour river untangling.

Stage 3 of the XP-grade DDR3/DDR3L routing engine:
  1. **Structured 45°-staggered Planar 2-Layer Via Permutation Matrix**
     - *L-turn mode* (`L_a -> L_b`, strictly ``1`` via/net): places vias at exact
       structured matrix coordinates ``(x_out[dst], y_in[src])`` with zero crossings,
       zero bends, and automatic ``0.000 mm`` skew symmetric paired diff-pair vias.
     - *In-line Nested-U mode* (`L_a -> L_b -> L_a`, strictly ``2`` vias/net for ANY
       permutation in ``S_K``, including full reversals!): 45°-staggered descending
       entry chevron + ascending exit chevron, connected on ``L_b`` by strictly nested
       ``45°``-chamfered (``135°`` obtuse ONLY) U-channels with exact matched via parity
       and automatic ``0.000 mm`` skew symmetric paired diff-pair vias.
  2. **Yan & Wong (ICCAD 2007) Single-Detour River Untangling**
     - Partitions a permutation into a direct planar river-routing backbone (weighted
       longest increasing subsequence, keeping diff pairs atomic) plus non-crossing
       nested ``detour_left`` and ``detour_right`` outer arcs (decreasing subsequences),
       achieving ``0`` vias and ``0`` crossings for all single-detour-solvable twists
       with ``45°``-chamfered obtuse bends only.
  3. **Minimal Set-Cover GND Return-Path Stitching Vias**
     - Ensures every ``L_a <-> L_b`` signal via transition has a ``GND`` stitching via
       within ``<= stitching_max_dist_mm`` (``1.50 mm``) without spamming measles vias,
       strictly enforcing copper and hole-to-hole clearances.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Sequence, Set, Tuple

import numpy as np
from shapely import STRtree as _ShpSTRtree
from shapely import affinity as _shp_affinity
from shapely import distance as _shp_distance
from shapely import points as _shp_points
from shapely.geometry import LineString, Point, box
from shapely.geometry.base import BaseGeometry

from ..model.geometry import Point2D, TraceSegment, Via
from .types import (
    BundleKind,
    BundleMember,
    UntangledBundle,
    UntangleStrategy,
    ViaMatrixEntry,
    ViaMatrixPlan,
    XPConfig,
    count_non_obtuse_bends,
    polyline_to_segments,
)

TurnDirection = Literal["E_TO_N", "E_TO_S", "W_TO_N", "W_TO_S"]

_SQRT2 = math.sqrt(2.0)


# ---------------------------------------------------------------------------
# Public Analysis & Geometry Helpers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class YanWongPartition:
    """Result of Yan & Wong (ICCAD 2007) single-detour river-untangling partition."""

    direct: Tuple[int, ...]
    detour_left: Tuple[int, ...]
    detour_right: Tuple[int, ...]
    residual: Tuple[int, ...]

    @property
    def fully_untangled_1layer(self) -> bool:
        return len(self.residual) == 0


def count_inversions(src_order: Sequence[str], dst_order: Sequence[str]) -> int:
    """Return the exact Kendall-tau crossing count between ``src_order`` and ``dst_order``."""
    if len(src_order) != len(dst_order):
        raise ValueError("src_order and dst_order must have identical length")
    dst_pos = {m: i for i, m in enumerate(dst_order)}
    if set(src_order) != set(dst_pos):
        raise ValueError("src_order and dst_order must contain the exact same member IDs")
    seq = [dst_pos[m] for m in src_order]
    inv = 0
    for i in range(len(seq)):
        si = seq[i]
        for j in range(i + 1, len(seq)):
            if si > seq[j]:
                inv += 1
    return inv


def is_bipartite_permutation(
    src_order: Sequence[str],
    dst_order: Sequence[str],
) -> Tuple[bool, Dict[str, int]]:
    """Test whether the permutation crossing graph is 2-colorable (2 monotonic layers)."""
    if len(src_order) != len(dst_order):
        raise ValueError("src_order and dst_order must have identical length")
    dst_pos = {m: i for i, m in enumerate(dst_order)}
    n = len(src_order)
    seq = [dst_pos[m] for m in src_order]
    adj: List[List[int]] = [[] for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            if seq[i] > seq[j]:
                adj[i].append(j)
                adj[j].append(i)
    color: Dict[int, int] = {}
    for start in range(n):
        if start in color:
            continue
        color[start] = 0
        q: deque[int] = deque([start])
        while q:
            u = q.popleft()
            for v in adj[u]:
                if v not in color:
                    color[v] = 1 - color[u]
                    q.append(v)
                elif color[v] == color[u]:
                    return False, {}
    return True, {src_order[i]: color[i] for i in range(n)}


def chamfer_polyline_45(
    pts: Sequence[Point2D],
    *,
    chamfer_mm: float = 0.20,
    max_ratio: float = 0.45,
) -> List[Point2D]:
    """Replace every non-obtuse (``< 130°``) interior corner with a ``45°`` chamfer.

    Produces strictly obtuse (``>= 135°``) octilinear bends when given orthogonal corners.
    """
    if len(pts) < 3:
        return list(pts)
    clean: List[Point2D] = [pts[0]]
    for p in pts[1:]:
        if clean[-1].distance_to(p) > 1e-6:
            clean.append(p)
    if len(clean) < 3:
        return clean

    out: List[Point2D] = [clean[0]]
    for i in range(1, len(clean) - 1):
        a, b, c = clean[i - 1], clean[i], clean[i + 1]
        v1x, v1y = a.x - b.x, a.y - b.y
        v2x, v2y = c.x - b.x, c.y - b.y
        l1 = math.hypot(v1x, v1y)
        l2 = math.hypot(v2x, v2y)
        if l1 < 1e-6 or l2 < 1e-6:
            continue
        cos_ang = max(-1.0, min(1.0, (v1x * v2x + v1y * v2y) / (l1 * l2)))
        ang = math.degrees(math.acos(cos_ang))
        if ang >= 134.5:
            out.append(b)
            continue
        cut = min(chamfer_mm, max_ratio * l1, max_ratio * l2)
        if cut < 1e-5:
            out.append(b)
            continue
        p1 = Point2D(b.x + (v1x / l1) * cut, b.y + (v1y / l1) * cut)
        p2 = Point2D(b.x + (v2x / l2) * cut, b.y + (v2y / l2) * cut)
        if out[-1].distance_to(p1) > 1e-6:
            out.append(p1)
        if out[-1].distance_to(p2) > 1e-6:
            out.append(p2)
    if out[-1].distance_to(clean[-1]) > 1e-6:
        out.append(clean[-1])
    return out


def compute_crossing_segments(
    segments: Sequence[TraceSegment],
    *,
    tol_mm: float = 1e-5,
) -> List[Tuple[TraceSegment, TraceSegment, Point2D]]:
    """Detect all same-layer, different-net geometric segment intersections/overlaps."""
    by_layer: Dict[str, List[Tuple[TraceSegment, LineString]]] = {}
    for seg in segments:
        if seg.length_mm <= tol_mm:
            continue
        by_layer.setdefault(seg.layer, []).append(
            (seg, LineString([seg.start.as_tuple(), seg.end.as_tuple()]))
        )

    crossings: List[Tuple[TraceSegment, TraceSegment, Point2D]] = []
    for layer_items in by_layer.values():
        n = len(layer_items)
        for i in range(n):
            s1, l1 = layer_items[i]
            b1 = l1.bounds
            for j in range(i + 1, n):
                s2, l2 = layer_items[j]
                if s1.net_id == s2.net_id:
                    continue
                b2 = l2.bounds
                if (
                    b1[2] + tol_mm < b2[0]
                    or b2[2] + tol_mm < b1[0]
                    or b1[3] + tol_mm < b2[1]
                    or b2[3] + tol_mm < b1[1]
                ):
                    continue
                if l1.intersects(l2):
                    inter = l1.intersection(l2)
                    c = inter.centroid
                    crossings.append((s1, s2, Point2D(float(c.x), float(c.y))))
    return crossings


def compute_min_copper_clearance(
    segments: Sequence[TraceSegment],
    vias: Sequence[Via],
) -> Tuple[float, Optional[str]]:
    """Return ``(min_edge_to_edge_mm, description)`` across different-net copper items."""
    items_by_layer: Dict[str, List[Tuple[int, str, BaseGeometry]]] = {}
    for idx, seg in enumerate(segments):
        if seg.length_mm <= 1e-6:
            continue
        items_by_layer.setdefault(seg.layer, []).append(
            (seg.net_id, f"seg#{idx}:net{seg.net_id}:{seg.layer}", seg.to_copper_polygon())
        )
    for idx, v in enumerate(vias):
        poly = v.to_copper_polygon()
        for lyr in v.layers:
            items_by_layer.setdefault(lyr, []).append(
                (v.net_id, f"via#{idx}:net{v.net_id}:{v.role}:{lyr}", poly)
            )

    min_d = float("inf")
    desc: Optional[str] = None
    for layer_items in items_by_layer.values():
        n = len(layer_items)
        bounds = [g.bounds for _, _, g in layer_items]
        for i in range(n):
            nid1, lbl1, g1 = layer_items[i]
            b1 = bounds[i]
            for j in range(i + 1, n):
                nid2, lbl2, g2 = layer_items[j]
                if nid1 == nid2:
                    continue
                b2 = bounds[j]
                dx = max(0.0, b1[0] - b2[2], b2[0] - b1[2])
                dy = max(0.0, b1[1] - b2[3], b2[1] - b1[3])
                if math.hypot(dx, dy) >= min_d:
                    continue
                d = float(g1.distance(g2))
                if d < min_d:
                    min_d = d
                    desc = f"{lbl1} <-> {lbl2}"
    return (min_d if math.isfinite(min_d) else float("inf")), desc


def compute_min_hole_clearance(vias: Sequence[Via]) -> float:
    """Return minimum edge-to-edge drill hole clearance across all pairs of vias."""
    if len(vias) < 2:
        return float("inf")
    min_d = float("inf")
    for i in range(len(vias)):
        vi = vias[i]
        for j in range(i + 1, len(vias)):
            vj = vias[j]
            d = vi.pos.distance_to(vj.pos) - 0.5 * (vi.drill_mm + vj.drill_mm)
            if d < min_d:
                min_d = d
    return min_d


# ---------------------------------------------------------------------------
# Internal Spacing & Diff-Pair Geometry Calculations
# ---------------------------------------------------------------------------


def _pair_via_half_offset(cfg: XPConfig) -> float:
    """Return half-offset ``h`` so diagonal paired vias ``(±h, ∓h)`` clear pad & hole rules.

    With ``via_pad=0.40``, ``via_drill=0.20``, ``diff_width=0.12``, ``diff_gap=0.18``:
      - ``h = 0.210 mm`` => ``2h = 0.420 mm`` axis pitch, ``0.594 mm`` diagonal C2C
      - Pad-to-pad clearance = ``0.194 mm`` (``>= 0.090 mm``)
      - Hole-to-hole clearance = ``0.394 mm`` (``>= 0.200 mm``)
      - Trace-to-other-leg-via E2E = ``0.160 mm`` (``>= 0.090 mm``)
    """
    diff_c2c = cfg.diff_width_mm + cfg.diff_gap_mm
    min_diag_pad = cfg.via_pad_mm + max(cfg.min_clearance_mm, 0.160)
    min_diag_hole = cfg.via_drill_mm + cfg.min_via_hole_clearance_mm + 0.050
    min_axis_tr_via = 0.5 * cfg.via_pad_mm + 0.5 * cfg.diff_width_mm + max(cfg.min_clearance_mm, 0.120)
    min_axis = max(
        diff_c2c,
        min_diag_pad / _SQRT2,
        min_diag_hole / _SQRT2,
        min_axis_tr_via,
    )
    return 0.5 * round(min_axis, 4)


def _member_pair_separation(
    a: BundleMember,
    b: BundleMember,
    cfg: XPConfig,
    *,
    pair_h: float,
    enforce_3w: bool = True,
) -> float:
    """Minimum center-to-center pitch between neighboring members in a via matrix."""
    half_via_a = (pair_h + 0.5 * cfg.via_pad_mm) if a.is_diff else (0.5 * cfg.via_pad_mm)
    half_via_b = (pair_h + 0.5 * cfg.via_pad_mm) if b.is_diff else (0.5 * cfg.via_pad_mm)
    half_tr_a = (pair_h + 0.5 * a.width_mm) if a.is_diff else (0.5 * a.width_mm)
    half_tr_b = (pair_h + 0.5 * b.width_mm) if b.is_diff else (0.5 * b.width_mm)

    req_e2e = max(a.outer_clearance_mm, b.outer_clearance_mm) if enforce_3w else cfg.min_clearance_mm
    # Keep via-to-via pad clearance comfortable (>= 0.200 mm for standard 3313 0.40mm pads)
    via_pad_gap = max(cfg.min_clearance_mm, 0.200) if enforce_3w else cfg.min_clearance_mm
    offset_sum = (pair_h if a.is_diff else 0.0) + (pair_h if b.is_diff else 0.0)

    sep_via_pad = half_via_a + half_via_b + via_pad_gap
    sep_via_hole = offset_sum + cfg.via_drill_mm + cfg.min_via_hole_clearance_mm
    sep_tr_via_ab = half_tr_a + half_via_b + req_e2e
    sep_tr_via_ba = half_via_a + half_tr_b + req_e2e
    sep_tr_tr = half_tr_a + half_tr_b + req_e2e
    sep_cfg = offset_sum + cfg.min_via_pitch_mm

    return round(max(sep_via_pad, sep_via_hole, sep_tr_via_ab, sep_tr_via_ba, sep_tr_tr, sep_cfg), 4)


def _member_track_separation(
    a: BundleMember,
    b: BundleMember,
    cfg: XPConfig,
    *,
    pair_h: float = 0.0,
    enforce_3w: bool = True,
) -> float:
    """Minimum center-to-center pitch between neighboring members in a trace-only channel."""
    half_a = (pair_h + 0.5 * a.width_mm) if (a.is_diff and pair_h > 0.0) else (0.5 * a.footprint_width_mm)
    half_b = (pair_h + 0.5 * b.width_mm) if (b.is_diff and pair_h > 0.0) else (0.5 * b.footprint_width_mm)
    req_e2e = max(a.outer_clearance_mm, b.outer_clearance_mm) if enforce_3w else cfg.min_clearance_mm
    return round(half_a + half_b + req_e2e, 4)


def _cumulative_positions(
    members: Sequence[BundleMember],
    start: float,
    cfg: XPConfig,
    *,
    pair_h: float,
    enforce_3w: bool,
    matrix_mode: bool = True,
    gnd_aisles_out: Optional[List[float]] = None,
) -> List[float]:
    """Compute strictly increasing track center coordinates for ``members``.

    When ``gnd_aisles_out`` is provided (in ``matrix_mode``), periodically inserts
    compact DRC-safe GND return-path stitching aisles so every signal via in any
    size matrix (even 26×26) stays within ``<= cfg.stitching_max_dist_mm``.
    """
    if not members:
        return []
    pos = [start]
    if gnd_aisles_out is None or not matrix_mode:
        for i in range(1, len(members)):
            if matrix_mode:
                step = _member_pair_separation(
                    members[i - 1], members[i], cfg, pair_h=pair_h, enforce_3w=enforce_3w
                )
            else:
                step = _member_track_separation(
                    members[i - 1], members[i], cfg, pair_h=pair_h, enforce_3w=enforce_3w
                )
            pos.append(round(pos[-1] + step, 4))
        return pos

    min_clr = max(cfg.min_clearance_mm, 0.120)
    # Keep every signal via within ~0.95 mm in axis distance of an aisle so
    # hypot(dx, dy) <= 1.35 mm < 1.50 mm across the entire matrix!
    max_axis_to_aisle = min(0.95, 0.65 * cfg.stitching_max_dist_mm)

    def _aisle_width(a: BundleMember, b: BundleMember) -> Tuple[float, float]:
        ext_a = (pair_h + 0.5 * a.width_mm) if a.is_diff else (0.5 * a.width_mm)
        ext_b = (pair_h + 0.5 * b.width_mm) if b.is_diff else (0.5 * b.width_mm)
        off_a = ext_a + min_clr + 0.5 * cfg.via_pad_mm
        off_b = ext_b + min_clr + 0.5 * cfg.via_pad_mm
        return off_a, off_b

    # Start with a leading aisle just before index 0 so edge vias are covered cleanly
    lead_a, _ = _aisle_width(members[0], members[0])
    last_aisle = round(start - lead_a, 4)
    gnd_aisles_out.append(last_aisle)

    for i in range(1, len(members)):
        base_step = _member_pair_separation(
            members[i - 1], members[i], cfg, pair_h=pair_h, enforce_3w=enforce_3w
        )
        next_y = pos[-1] + base_step
        if (next_y - last_aisle) > max_axis_to_aisle:
            off_a, off_b = _aisle_width(members[i - 1], members[i])
            aisle_step = max(base_step, off_a + off_b)
            aisle_coord = round(pos[-1] + off_a, 4)
            gnd_aisles_out.append(aisle_coord)
            last_aisle = aisle_coord
            pos.append(round(pos[-1] + aisle_step, 4))
        else:
            pos.append(round(next_y, 4))

    # Add trailing aisle just after the last member if needed
    if (pos[-1] - last_aisle) > 0.45 * max_axis_to_aisle:
        trail_a, _ = _aisle_width(members[-1], members[-1])
        gnd_aisles_out.append(round(pos[-1] + trail_a, 4))
    return pos


def _make_flare_segments_h(
    net_id: int,
    layer: str,
    y_from: float,
    y_to: float,
    x_outer: float,
    x_inner: float,
    width_mm: float,
) -> List[TraceSegment]:
    """Emit horizontal + 45°-diagonal transition between ``y_from`` and ``y_to``."""
    dy = y_to - y_from
    if abs(dy) <= 1e-6:
        return polyline_to_segments(
            net_id, layer, [Point2D(x_outer, y_from), Point2D(x_inner, y_to)], width_mm
        )
    sign_x = 1.0 if x_inner >= x_outer else -1.0
    dx = abs(x_inner - x_outer)
    diag = min(abs(dy), dx)
    x_mid = x_inner - sign_x * diag
    pts = [
        Point2D(x_outer, y_from),
        Point2D(x_mid, y_from),
        Point2D(x_inner, y_to),
    ]
    return polyline_to_segments(net_id, layer, pts, width_mm)


def _make_flare_segments_v(
    net_id: int,
    layer: str,
    x_from: float,
    x_to: float,
    y_inner: float,
    y_outer: float,
    width_mm: float,
) -> List[TraceSegment]:
    """Emit 45°-diagonal + vertical transition between ``x_from`` and ``x_to``."""
    dx = x_to - x_from
    if abs(dx) <= 1e-6:
        return polyline_to_segments(
            net_id, layer, [Point2D(x_from, y_inner), Point2D(x_to, y_outer)], width_mm
        )
    sign_y = 1.0 if y_outer >= y_inner else -1.0
    dy = abs(y_outer - y_inner)
    diag = min(abs(dx), dy)
    y_mid = y_inner + sign_y * diag
    pts = [
        Point2D(x_from, y_inner),
        Point2D(x_to, y_mid),
        Point2D(x_to, y_outer),
    ]
    return polyline_to_segments(net_id, layer, pts, width_mm)


# ---------------------------------------------------------------------------
# Minimal Set-Cover GND Return-Path Stitching Via Placement
# ---------------------------------------------------------------------------


def place_gnd_stitching_vias(
    signal_vias: Sequence[Via],
    existing_segments: Sequence[TraceSegment],
    cfg: XPConfig,
    *,
    gnd_net_id: int = 0,
    max_dist_mm: Optional[float] = None,
    bounds_hint: Optional[Tuple[float, float, float, float]] = None,
    extra_candidates: Optional[Sequence[Point2D]] = None,
    board: Optional[Any] = None,
    existing_vias: Optional[Sequence[Via]] = None,
    inner_segments: Optional[Sequence[TraceSegment]] = None,
    inner_cutouts: Optional[Sequence[BaseGeometry]] = None,
    lattice_step_mm: float = 0.15,
) -> List[Via]:
    """Place minimal inner-plane-safe GND stitching vias within ``<= max_dist_mm`` (``<= 1.48 mm``).

    Searches structured ``extra_candidates`` plus a dense ``0.15 mm`` candidate lattice
    around every uncovered signal via using vectorized Shapely ``STRtree`` clearance
    queries against outer copper, pads, drills, AND inner-plane tracks/cutouts.
    """
    if not signal_vias:
        return []
    raw_limit = float(cfg.stitching_max_dist_mm if max_dist_mm is None else max_dist_mm)
    eff_limit = min(raw_limit, 1.48) if raw_limit >= 1.48 else max(0.20, raw_limit - 0.002)

    gnd_ids: Set[int] = set()
    if board is not None and hasattr(board, "ddr_groups"):
        gnd_ids.update(getattr(board.ddr_groups, "gnd_net_ids", ()))
    if gnd_net_id > 0 or board is None:
        gnd_ids.add(gnd_net_id)

    via_pad_r = 0.5 * cfg.via_pad_mm
    via_drill_r = 0.5 * cfg.via_drill_mm
    min_clr = max(cfg.min_clearance_mm + 0.008, 0.098)
    min_hole_clr = cfg.min_via_hole_clearance_mm + 0.008
    inner_hole_clr = 0.268
    min_same_gnd_c2c = max(
        cfg.via_drill_mm + min_hole_clr,
        cfg.via_pad_mm + 0.060,
    )

    # 1. Identify signal vias already covered by existing board GND vias / GND PTH pads
    pre_gnd_anchors: List[Point2D] = []
    if board is not None:
        for bv in getattr(board, "vias", ()):
            if bv.net_id in gnd_ids and bv.net_id > 0:
                pre_gnd_anchors.append(bv.pos)
        for fp in getattr(board, "footprints", {}).values():
            for pad in fp.pads:
                if pad.net_id in gnd_ids and pad.net_id > 0 and getattr(pad, "pad_type", "") == "thru_hole":
                    pre_gnd_anchors.append(pad.pos)
    if existing_vias:
        for ev in existing_vias:
            if ev.net_id in gnd_ids and (ev.net_id > 0 or board is None):
                pre_gnd_anchors.append(ev.pos)

    uncovered: Set[int] = set()
    for idx, sv in enumerate(signal_vias):
        if sv.net_id > 0 and sv.net_id in gnd_ids:
            continue
        if pre_gnd_anchors and any(sv.pos.distance_to(gp) <= eff_limit + 1e-6 for gp in pre_gnd_anchors):
            continue
        uncovered.add(idx)
    if not uncovered:
        return []

    # 2. Build unified obstacle table (outer tracks, inner tracks, vias, pads, cutouts)
    obs_geos: List[BaseGeometry] = []
    obs_reqs: List[float] = []

    all_segs: List[TraceSegment] = list(existing_segments)
    if inner_segments:
        all_segs.extend(inner_segments)
    if board is not None:
        all_segs.extend(getattr(board, "segments", ()))

    seen_seg_keys: Set[Tuple[int, str, int, int, int, int]] = set()
    for s in all_segs:
        if s.length_mm <= 1e-6:
            continue
        if s.net_id > 0 and s.net_id in gnd_ids:
            continue
        skey = (
            s.net_id,
            s.layer,
            int(round(s.start.x * 1000)),
            int(round(s.start.y * 1000)),
            int(round(s.end.x * 1000)),
            int(round(s.end.y * 1000)),
        )
        if skey in seen_seg_keys:
            continue
        seen_seg_keys.add(skey)
        obs_geos.append(LineString([(s.start.x, s.start.y), (s.end.x, s.end.y)]))
        if s.layer in ("In1.Cu", "In2.Cu"):
            obs_reqs.append(via_drill_r + 0.5 * s.width_mm + inner_hole_clr)
        else:
            obs_reqs.append(
                max(
                    via_pad_r + 0.5 * s.width_mm + min_clr,
                    via_drill_r + 0.5 * s.width_mm + min_hole_clr,
                )
            )

    all_vias: List[Via] = list(signal_vias)
    if existing_vias:
        all_vias.extend(existing_vias)
    if board is not None:
        all_vias.extend(getattr(board, "vias", ()))

    seen_via_keys: Set[Tuple[int, int, int]] = set()
    for ov in all_vias:
        vkey = (ov.net_id, int(round(ov.pos.x * 1000)), int(round(ov.pos.y * 1000)))
        if vkey in seen_via_keys:
            continue
        seen_via_keys.add(vkey)
        req_hole = via_drill_r + 0.5 * ov.drill_mm + min_hole_clr
        is_same_gnd = (ov.net_id in gnd_ids) and (ov.net_id > 0 or board is None)
        req_pad = 0.0 if is_same_gnd else (via_pad_r + 0.5 * ov.pad_mm + min_clr)
        obs_geos.append(Point(ov.pos.x, ov.pos.y))
        obs_reqs.append(max(req_hole, req_pad))

    bga_interstitial_cands: List[Point2D] = []
    if board is not None:
        bga_refs = set(getattr(board, "bgas", {}).keys())
        for fp_ref, fp in getattr(board, "footprints", {}).items():
            is_bga_fp = fp_ref in bga_refs
            for pad in fp.pads:
                is_gnd_pad = pad.net_id > 0 and pad.net_id in gnd_ids
                if is_gnd_pad:
                    if getattr(pad, "pad_type", "") == "thru_hole":
                        p_drill = float(getattr(pad, "drill_mm", 0.20) or 0.20)
                        obs_geos.append(Point(pad.pos.x, pad.pos.y))
                        obs_reqs.append(via_drill_r + 0.5 * p_drill + min_hole_clr)
                    if is_bga_fp:
                        for dx_i in (-0.40, 0.40):
                            for dy_i in (-0.40, 0.40):
                                bga_interstitial_cands.append(
                                    Point2D(round(pad.pos.x + dx_i, 4), round(pad.pos.y + dy_i, 4))
                                )
                    continue

                w_p, h_p = float(pad.size_mm[0]), float(pad.size_mm[1])
                is_circle = (
                    getattr(pad, "shape", "") == "circle"
                    or (is_bga_fp and abs(w_p - h_p) < 1e-4)
                )
                req_cu = max(via_pad_r + min_clr, via_drill_r + min_hole_clr)
                if is_circle:
                    pr = 0.5 * min(w_p, h_p)
                    req_p = pr + req_cu
                    if getattr(pad, "pad_type", "") in ("thru_hole", "np_thru_hole"):
                        p_drill = float(getattr(pad, "drill_mm", 0.25) or 0.25)
                        req_p = max(req_p, via_drill_r + 0.5 * p_drill + min_hole_clr)
                    obs_geos.append(Point(pad.pos.x, pad.pos.y))
                    obs_reqs.append(req_p)
                    if is_bga_fp:
                        for dx_i in (-0.40, 0.40):
                            for dy_i in (-0.40, 0.40):
                                bga_interstitial_cands.append(
                                    Point2D(round(pad.pos.x + dx_i, 4), round(pad.pos.y + dy_i, 4))
                                )
                else:
                    rect = box(-0.5 * w_p, -0.5 * h_p, 0.5 * w_p, 0.5 * h_p)
                    rot = float(getattr(pad, "rotation_deg", 0.0) or 0.0)
                    if abs(rot) > 1e-4:
                        rect = _shp_affinity.rotate(rect, -rot, origin=(0.0, 0.0))
                    pgeom = _shp_affinity.translate(rect, xoff=pad.pos.x, yoff=pad.pos.y)
                    obs_geos.append(pgeom)
                    obs_reqs.append(req_cu)
                    if getattr(pad, "pad_type", "") in ("thru_hole", "np_thru_hole"):
                        p_drill = float(getattr(pad, "drill_mm", 0.25) or 0.25)
                        obs_geos.append(Point(pad.pos.x, pad.pos.y))
                        obs_reqs.append(via_drill_r + 0.5 * p_drill + min_hole_clr)

    if inner_cutouts:
        for cut_poly in inner_cutouts:
            if cut_poly is not None and not cut_poly.is_empty:
                obs_geos.append(cut_poly)
                obs_reqs.append(via_drill_r + inner_hole_clr)

    board_inset_bounds: Optional[Tuple[float, float, float, float]] = None
    gnd_zone_poly: Optional[BaseGeometry] = None
    if board is not None and getattr(board, "outline", None) is not None:
        ox0, oy0, ox1, oy1 = board.outline.bounds
        board_inset_bounds = (ox0 + 0.62, oy0 + 0.62, ox1 - 0.62, oy1 - 0.62)
        if hasattr(board, "get_zones_on_layer"):
            in1_zones = [
                z for z in board.get_zones_on_layer("In1.Cu")
                if z.net_id in gnd_ids and getattr(z, "outline", None) is not None
            ]
            if in1_zones:
                gnd_zone_poly = in1_zones[0].outline.buffer(-0.22)
            # Keep clear of secondary split-plane island boundaries on In1.Cu / In2.Cu
            for p_lyr in ("In1.Cu", "In2.Cu"):
                p_zones = list(board.get_zones_on_layer(p_lyr))
                if len(p_zones) > 1:
                    p_zones.sort(key=lambda z: z.outline.area, reverse=True)
                    for sec_z in p_zones[1:]:
                        if sec_z.net_id not in gnd_ids and sec_z.outline is not None:
                            obs_geos.append(sec_z.outline.boundary)
                            obs_reqs.append(via_drill_r + inner_hole_clr)

    # 3. Generate candidate pool: structured extra_candidates + 0.15 mm lattice + polar rings
    candidates: List[Point2D] = []
    cand_is_priority: List[bool] = []
    seen_grid: Set[Tuple[int, int]] = set()
    dedup_scale = 200.0  # 0.005 mm dedup resolution

    def _add_cand(p: Point2D, priority: bool = False) -> None:
        if board_inset_bounds is not None:
            if (
                p.x < board_inset_bounds[0]
                or p.x > board_inset_bounds[2]
                or p.y < board_inset_bounds[1]
                or p.y > board_inset_bounds[3]
            ):
                return
        key = (int(round(p.x * dedup_scale)), int(round(p.y * dedup_scale)))
        if key not in seen_grid:
            seen_grid.add(key)
            candidates.append(p)
            cand_is_priority.append(priority)

    if extra_candidates:
        for p in extra_candidates:
            _add_cand(p, priority=True)

    for p in bga_interstitial_cands:
        _add_cand(p, priority=False)

    radii = (
        round(min(0.62, 0.44 * eff_limit), 3),
        round(min(0.92, 0.64 * eff_limit), 3),
        round(min(1.22, 0.84 * eff_limit), 3),
        round(min(1.42, 0.96 * eff_limit), 3),
    )
    angles_16 = [k * (math.pi / 8.0) for k in range(16)]
    for idx in sorted(uncovered):
        sv = signal_vias[idx]
        for r in radii:
            for ang in angles_16:
                _add_cand(
                    Point2D(round(sv.pos.x + r * math.cos(ang), 4), round(sv.pos.y + r * math.sin(ang), 4)),
                    priority=False,
                )

    step = max(0.10, float(lattice_step_mm)) if lattice_step_mm > 0 else 0.15
    r2_lim = eff_limit * eff_limit + 1e-9
    visited_lattice: Set[Tuple[int, int]] = set()
    for idx in sorted(uncovered):
        sv = signal_vias[idx]
        gx0 = int(math.ceil((sv.pos.x - eff_limit) / step))
        gx1 = int(math.floor((sv.pos.x + eff_limit) / step))
        gy0 = int(math.ceil((sv.pos.y - eff_limit) / step))
        gy1 = int(math.floor((sv.pos.y + eff_limit) / step))
        for gx in range(gx0, gx1 + 1):
            px = round(gx * step, 4)
            dx2 = (px - sv.pos.x) ** 2
            for gy in range(gy0, gy1 + 1):
                if (gx, gy) in visited_lattice:
                    continue
                py = round(gy * step, 4)
                if dx2 + (py - sv.pos.y) ** 2 <= r2_lim:
                    visited_lattice.add((gx, gy))
                    _add_cand(Point2D(px, py), priority=False)

    if bounds_hint is not None and board is None:
        bx0, by0, bx1, by1 = bounds_hint
        p_step = max(0.60, min(1.10, 0.75 * eff_limit))
        off = round(via_pad_r * 2.0 + min_clr + 0.15, 3)
        x = bx0
        while x <= bx1 + 1e-6:
            _add_cand(Point2D(round(x, 4), round(by0 - off, 4)), priority=True)
            _add_cand(Point2D(round(x, 4), round(by1 + off, 4)), priority=True)
            x += p_step
        y = by0
        while y <= by1 + 1e-6:
            _add_cand(Point2D(round(bx0 - off, 4), round(y, 4)), priority=True)
            _add_cand(Point2D(round(bx1 + off, 4), round(y, 4)), priority=True)
            y += p_step

    if not candidates:
        return []

    # 4. Vectorized STRtree obstacle clearance filtering
    cand_xy = np.array([(p.x, p.y) for p in candidates], dtype=float)
    cand_geoms = _shp_points(cand_xy)
    valid_mask = np.ones(len(candidates), dtype=bool)

    if gnd_zone_poly is not None and not gnd_zone_poly.is_empty:
        for i in range(len(candidates)):
            if not gnd_zone_poly.covers(cand_geoms[i]):
                valid_mask[i] = False

    if obs_geos and valid_mask.any():
        obs_arr = np.asarray(obs_geos, dtype=object)
        req_arr = np.asarray(obs_reqs, dtype=float)
        max_req = float(np.max(req_arr)) + 0.01
        tree = _ShpSTRtree(obs_arr)
        q_c, q_o = tree.query(cand_geoms, predicate="dwithin", distance=max_req)
        if len(q_c) > 0:
            active = valid_mask[q_c]
            q_c, q_o = q_c[active], q_o[active]
        if len(q_c) > 0:
            dists = _shp_distance(cand_geoms[q_c], obs_arr[q_o])
            bad = q_c[dists < req_arr[q_o] - 1e-6]
            if len(bad) > 0:
                valid_mask[bad] = False

    valid_indices = np.flatnonzero(valid_mask)
    if len(valid_indices) == 0:
        return []

    # 5. Vectorized signal-via coverage sets + greedy set-cover
    uncov_list = sorted(uncovered)
    sv_xy = np.array([(signal_vias[i].pos.x, signal_vias[i].pos.y) for i in uncov_list], dtype=float)
    sv_tree = _ShpSTRtree(_shp_points(sv_xy))
    v_geoms = cand_geoms[valid_indices]
    qc, qsv = sv_tree.query(v_geoms, predicate="dwithin", distance=eff_limit + 1e-6)
    if len(qc) == 0:
        return []

    cov_by_local: Dict[int, List[int]] = {}
    for loc_c, loc_sv in zip(qc.tolist(), qsv.tolist()):
        sv_orig = uncov_list[loc_sv]
        p_cand = candidates[int(valid_indices[loc_c])]
        if p_cand.distance_to(signal_vias[sv_orig].pos) <= eff_limit + 1e-6:
            cov_by_local.setdefault(loc_c, []).append(sv_orig)

    cover_entries: List[Tuple[Point2D, bool, Set[int]]] = [
        (
            candidates[int(valid_indices[loc_c])],
            cand_is_priority[int(valid_indices[loc_c])],
            set(sv_ids),
        )
        for loc_c, sv_ids in cov_by_local.items()
    ]

    stitch_vias: List[Via] = []
    remaining = set(uncovered)

    while remaining and cover_entries:
        best_idx = -1
        best_pt: Optional[Point2D] = None
        best_cov: Set[int] = set()
        best_score = (-1, -1, -float("inf"))

        next_entries: List[Tuple[Point2D, bool, Set[int]]] = []
        for p, is_prio, cov in cover_entries:
            rem = cov & remaining
            if not rem:
                continue
            if stitch_vias and any(p.distance_to(pv.pos) < min_same_gnd_c2c - 1e-6 for pv in stitch_vias):
                continue
            next_entries.append((p, is_prio, rem))
            avg_d = sum(p.distance_to(signal_vias[i].pos) for i in rem) / len(rem)
            score = (len(rem), 1 if is_prio else 0, -avg_d)
            if score > best_score:
                best_score = score
                best_pt = p
                best_cov = rem
                best_idx = len(next_entries) - 1

        if best_pt is None or best_idx < 0:
            break

        stitch_vias.append(
            Via(
                net_id=gnd_net_id,
                pos=best_pt,
                pad_mm=cfg.via_pad_mm,
                drill_mm=cfg.via_drill_mm,
                layers=("F.Cu", "B.Cu"),
                role="stitching",
            )
        )
        remaining -= best_cov
        cover_entries = next_entries

    # 6. Fine 0.04 mm local micro-lattice fallback up to <= 1.495 mm for tightly pinched signal vias
    if remaining:
        fine_step = 0.04
        fine_limit = min(raw_limit - 0.004, 1.495) if raw_limit >= 1.48 else eff_limit
        fine_r2_lim = fine_limit * fine_limit + 1e-9
        fine_cands: List[Point2D] = []
        fine_seen: Set[Tuple[int, int]] = set()
        for idx in sorted(remaining):
            sv = signal_vias[idx]
            gx0 = int(math.ceil((sv.pos.x - fine_limit) / fine_step))
            gx1 = int(math.floor((sv.pos.x + fine_limit) / fine_step))
            gy0 = int(math.ceil((sv.pos.y - fine_limit) / fine_step))
            gy1 = int(math.floor((sv.pos.y + fine_limit) / fine_step))
            for gx in range(gx0, gx1 + 1):
                px = round(gx * fine_step, 4)
                dx2 = (px - sv.pos.x) ** 2
                for gy in range(gy0, gy1 + 1):
                    py = round(gy * fine_step, 4)
                    if dx2 + (py - sv.pos.y) ** 2 > fine_r2_lim:
                        continue
                    if board_inset_bounds is not None and (
                        px < board_inset_bounds[0]
                        or px > board_inset_bounds[2]
                        or py < board_inset_bounds[1]
                        or py > board_inset_bounds[3]
                    ):
                        continue
                    fkey = (int(round(px * 200.0)), int(round(py * 200.0)))
                    if fkey not in seen_grid and fkey not in fine_seen:
                        fine_seen.add(fkey)
                        fine_cands.append(Point2D(px, py))

        if fine_cands:
            f_xy = np.array([(p.x, p.y) for p in fine_cands], dtype=float)
            f_geoms = _shp_points(f_xy)
            f_valid = np.ones(len(fine_cands), dtype=bool)
            if gnd_zone_poly is not None and not gnd_zone_poly.is_empty:
                for i in range(len(fine_cands)):
                    if not gnd_zone_poly.covers(f_geoms[i]):
                        f_valid[i] = False
            if obs_geos and f_valid.any():
                qf_c, qf_o = tree.query(f_geoms, predicate="dwithin", distance=max_req)
                if len(qf_c) > 0:
                    act = f_valid[qf_c]
                    qf_c, qf_o = qf_c[act], qf_o[act]
                if len(qf_c) > 0:
                    f_dists = _shp_distance(f_geoms[qf_c], obs_arr[qf_o])
                    f_bad = qf_c[f_dists < req_arr[qf_o] - 1e-6]
                    if len(f_bad) > 0:
                        f_valid[f_bad] = False

            f_vidx = np.flatnonzero(f_valid)
            if len(f_vidx) > 0:
                rem_list = sorted(remaining)
                r_xy = np.array([(signal_vias[i].pos.x, signal_vias[i].pos.y) for i in rem_list], dtype=float)
                r_tree = _ShpSTRtree(_shp_points(r_xy))
                qfc, qfr = r_tree.query(f_geoms[f_vidx], predicate="dwithin", distance=fine_limit + 1e-6)
                fcov_map: Dict[int, Set[int]] = {}
                for lc, lr in zip(qfc.tolist(), qfr.tolist()):
                    sv_i = rem_list[lr]
                    pc = fine_cands[int(f_vidx[lc])]
                    if pc.distance_to(signal_vias[sv_i].pos) <= fine_limit + 1e-6:
                        fcov_map.setdefault(lc, set()).add(sv_i)
                f_entries = [(fine_cands[int(f_vidx[lc])], cov) for lc, cov in fcov_map.items()]
                while remaining and f_entries:
                    b_pt: Optional[Point2D] = None
                    b_cov: Set[int] = set()
                    b_sc = (-1, -float("inf"))
                    nf_entries: List[Tuple[Point2D, Set[int]]] = []
                    for p, cov in f_entries:
                        rem = cov & remaining
                        if not rem:
                            continue
                        if stitch_vias and any(p.distance_to(pv.pos) < min_same_gnd_c2c - 1e-6 for pv in stitch_vias):
                            continue
                        nf_entries.append((p, rem))
                        sc = (len(rem), -sum(p.distance_to(signal_vias[i].pos) for i in rem) / len(rem))
                        if sc > b_sc:
                            b_sc = sc
                            b_pt = p
                            b_cov = rem
                    if b_pt is None:
                        break
                    stitch_vias.append(
                        Via(
                            net_id=gnd_net_id,
                            pos=b_pt,
                            pad_mm=cfg.via_pad_mm,
                            drill_mm=cfg.via_drill_mm,
                            layers=("F.Cu", "B.Cu"),
                            role="stitching",
                        )
                    )
                    remaining -= b_cov
                    f_entries = nf_entries

    return stitch_vias


# ---------------------------------------------------------------------------
# Engine 1: L-Turn Planar 2-Layer Via Permutation Matrix (1 via/net!)
# ---------------------------------------------------------------------------


def plan_via_matrix_l_turn(
    bundle_id: str,
    members: Sequence[BundleMember],
    src_order: Sequence[str],
    dst_order: Sequence[str],
    cfg: XPConfig,
    *,
    origin: Point2D = Point2D(0.0, 0.0),
    src_layer: str = "F.Cu",
    dst_layer: str = "B.Cu",
    turn: TurnDirection = "E_TO_N",
    entry_lead_mm: float = 1.0,
    exit_lead_mm: float = 1.0,
    enforce_3w: bool = True,
    add_stitching_vias: bool = True,
    gnd_net_id: int = 0,
) -> ViaMatrixPlan:
    """Synthesize a zero-crossing L-turn 2-layer via permutation matrix (``1`` via/net).

    Vias sit cleanly at ``(x_out[dst_idx], y_in[src_idx])``. Differential pairs use
    exact ``0.000 mm``-skew symmetric diagonal paired vias with ``45°`` flares.
    """
    member_map = {m.member_id: m for m in members}
    if set(src_order) != set(member_map) or set(dst_order) != set(member_map):
        raise ValueError("src_order, dst_order, and members must describe the exact same set")

    crossings_before = count_inversions(src_order, dst_order)
    src_members = [member_map[mid] for mid in src_order]
    dst_members = [member_map[mid] for mid in dst_order]
    dst_idx_of = {mid: j for j, mid in enumerate(dst_order)}

    pair_h = _pair_via_half_offset(cfg)
    has_diff = any(m.is_diff for m in members)
    flare_len = 0.0 if not has_diff else round(max(0.15, pair_h - 0.5 * (cfg.diff_width_mm + cfg.diff_gap_mm) + 0.12), 4)

    y_aisles: List[float] = []
    x_aisles: List[float] = []
    ys = _cumulative_positions(
        src_members, origin.y, cfg, pair_h=pair_h, enforce_3w=enforce_3w,
        matrix_mode=True, gnd_aisles_out=y_aisles if add_stitching_vias else None,
    )
    xs = _cumulative_positions(
        dst_members, origin.x, cfg, pair_h=pair_h, enforce_3w=enforce_3w,
        matrix_mode=True, gnd_aisles_out=x_aisles if add_stitching_vias else None,
    )

    enter_from_west = turn.startswith("E_")
    exit_north = turn.endswith("_N")

    x_mat_min = xs[0] - (pair_h + 0.5 * cfg.via_pad_mm)
    x_mat_max = xs[-1] + (pair_h + 0.5 * cfg.via_pad_mm)
    y_mat_min = ys[0] - (pair_h + 0.5 * cfg.via_pad_mm)
    y_mat_max = ys[-1] + (pair_h + 0.5 * cfg.via_pad_mm)

    x_entry_inner = x_mat_min - 0.50 if enter_from_west else x_mat_max + 0.50
    x_entry_outer = x_entry_inner - (entry_lead_mm + flare_len) if enter_from_west else x_entry_inner + (entry_lead_mm + flare_len)
    y_exit_inner = y_mat_min - 0.50 if exit_north else y_mat_max + 0.50
    y_exit_outer = y_exit_inner - (exit_lead_mm + flare_len) if exit_north else y_exit_inner + (exit_lead_mm + flare_len)

    segments: List[TraceSegment] = []
    vias: List[Via] = []
    entries: List[ViaMatrixEntry] = []

    for i, mid in enumerate(src_order):
        m = member_map[mid]
        j = dst_idx_of[mid]
        xc, yc = xs[j], ys[i]

        if not m.is_diff:
            vp = Point2D(xc, yc)
            src_pt = Point2D(x_entry_outer, yc)
            dst_pt = Point2D(xc, y_exit_outer)
            v = Via(
                net_id=m.net_ids[0],
                pos=vp,
                pad_mm=cfg.via_pad_mm,
                drill_mm=cfg.via_drill_mm,
                layers=(src_layer, dst_layer),
                role="signal",
            )
            segs_in = polyline_to_segments(m.net_ids[0], src_layer, [src_pt, vp], m.width_mm)
            segs_out = polyline_to_segments(m.net_ids[0], dst_layer, [vp, dst_pt], m.width_mm)
            segments.extend(segs_in)
            segments.extend(segs_out)
            vias.append(v)
            entries.append(
                ViaMatrixEntry(
                    member_id=mid,
                    net_ids=m.net_ids,
                    src_pos=src_pt,
                    dst_pos=dst_pt,
                    via_positions=(vp,),
                    src_layer=src_layer,
                    dst_layer=dst_layer,
                    is_diff=False,
                    vias=(v,),
                )
            )
        else:
            # Exact 0.000 mm-skew diagonal paired via placement:
            # Entering from west (+x) & exiting north (-y) => anti-diagonal:
            #   P at (xc + h, yc - h), N at (xc - h, yc + h)
            #   sum_P = (xc+h - x_en) + (yc-h - y_ex) == sum_N = (xc-h - x_en) + (yc+h - y_ex)
            half_tight = 0.5 * (m.width_mm + m.diff_gap_mm)
            p_dx = pair_h if (enter_from_west == exit_north) else -pair_h
            p_dy = -pair_h
            n_dx = -p_dx
            n_dy = -p_dy

            vp_p = Point2D(round(xc + p_dx, 4), round(yc + p_dy, 4))
            vp_n = Point2D(round(xc + n_dx, 4), round(yc + n_dy, 4))

            # Entry tight coupled coordinates (P above N)
            y_en_p = round(yc - half_tight, 4)
            y_en_n = round(yc + half_tight, 4)
            # Exit tight coupled coordinates preserving exact P/N side from diagonal
            x_ex_p = round(xc + (half_tight if p_dx > 0 else -half_tight), 4)
            x_ex_n = round(xc + (half_tight if n_dx > 0 else -half_tight), 4)

            p_nid, n_nid = m.net_ids
            # Src flare (tight -> 2h) on src_layer
            segments.extend(_make_flare_segments_h(p_nid, src_layer, y_en_p, vp_p.y, x_entry_outer, x_entry_inner, m.width_mm))
            segments.extend(_make_flare_segments_h(n_nid, src_layer, y_en_n, vp_n.y, x_entry_outer, x_entry_inner, m.width_mm))
            # Straight entry into vias on src_layer
            segments.extend(polyline_to_segments(p_nid, src_layer, [Point2D(x_entry_inner, vp_p.y), vp_p], m.width_mm))
            segments.extend(polyline_to_segments(n_nid, src_layer, [Point2D(x_entry_inner, vp_n.y), vp_n], m.width_mm))
            # Straight exit from vias on dst_layer
            segments.extend(polyline_to_segments(p_nid, dst_layer, [vp_p, Point2D(vp_p.x, y_exit_inner)], m.width_mm))
            segments.extend(polyline_to_segments(n_nid, dst_layer, [vp_n, Point2D(vp_n.x, y_exit_inner)], m.width_mm))
            # Dst flare (2h -> tight) on dst_layer
            segments.extend(_make_flare_segments_v(p_nid, dst_layer, vp_p.x, x_ex_p, y_exit_inner, y_exit_outer, m.width_mm))
            segments.extend(_make_flare_segments_v(n_nid, dst_layer, vp_n.x, x_ex_n, y_exit_inner, y_exit_outer, m.width_mm))

            v_p = Via(net_id=p_nid, pos=vp_p, pad_mm=cfg.via_pad_mm, drill_mm=cfg.via_drill_mm, layers=(src_layer, dst_layer), role="signal")
            v_n = Via(net_id=n_nid, pos=vp_n, pad_mm=cfg.via_pad_mm, drill_mm=cfg.via_drill_mm, layers=(src_layer, dst_layer), role="signal")
            vias.extend([v_p, v_n])
            entries.append(
                ViaMatrixEntry(
                    member_id=mid,
                    net_ids=m.net_ids,
                    src_pos=Point2D(x_entry_outer, yc),
                    dst_pos=Point2D(xc, y_exit_outer),
                    via_positions=(vp_p, vp_n),
                    src_layer=src_layer,
                    dst_layer=dst_layer,
                    is_diff=True,
                    vias=(v_p, v_n),
                )
            )

    bounds = (
        round(min(x_mat_min, x_entry_outer), 4),
        round(min(y_mat_min, y_exit_outer), 4),
        round(max(x_mat_max, x_entry_outer), 4),
        round(max(y_mat_max, y_exit_outer), 4),
    )

    stitching_vias: List[Via] = []
    if add_stitching_vias:
        aisle_pts = [Point2D(ax, ay) for ax in x_aisles for ay in y_aisles]
        stitching_vias = place_gnd_stitching_vias(
            vias,
            segments,
            cfg,
            gnd_net_id=gnd_net_id,
            bounds_hint=(x_mat_min, y_mat_min, x_mat_max, y_mat_max),
            extra_candidates=aisle_pts,
        )

    crossings_after = len(compute_crossing_segments(segments))
    return ViaMatrixPlan(
        bundle_id=bundle_id,
        origin=origin,
        bounds=bounds,
        entries=entries,
        segments=segments,
        vias=vias,
        stitching_vias=stitching_vias,
        crossings_before=crossings_before,
        crossings_after=crossings_after,
        max_vias_per_net=1,
    )


# ---------------------------------------------------------------------------
# Engine 2: In-Line Nested-U Planar 2-Layer Via Matrix (exact 2 vias/net!)
# ---------------------------------------------------------------------------


def plan_via_matrix_inline(
    bundle_id: str,
    members: Sequence[BundleMember],
    src_order: Sequence[str],
    dst_order: Sequence[str],
    cfg: XPConfig,
    *,
    origin: Point2D = Point2D(0.0, 0.0),
    src_layer: str = "F.Cu",
    underpass_layer: str = "B.Cu",
    entry_lead_mm: float = 1.0,
    exit_lead_mm: float = 1.0,
    enforce_3w: bool = True,
    add_stitching_vias: bool = True,
    gnd_net_id: int = 0,
    channel_side: Literal["bottom", "top"] = "bottom",
) -> ViaMatrixPlan:
    """Synthesize an in-line ``L_a -> L_b -> L_a`` Nested-U via permutation matrix.

    Works for **ANY** permutation in ``S_K`` (including full reversals ``[25..0]``):
      - Left vias form a 45°-staggered descending chevron ``(x_v1[i], y_in[i])``.
      - Right vias form a 45°-staggered ascending chevron ``(x_v2[dst_i], y_out[dst_i])``.
      - ``L_b`` routes strictly nested ``45°``-chamfered U-channels (``135°`` bends ONLY,
        zero ``90°`` corners, zero crossings!).
      - Every net uses **exact ``2`` vias/net** (100% matched via parity!).
      - Differential pairs move as atomic coupled super-traces with **100% symmetric
        paired vias** and **exact ``0.000 mm`` intra-pair skew**!
    """
    member_map = {m.member_id: m for m in members}
    if set(src_order) != set(member_map) or set(dst_order) != set(member_map):
        raise ValueError("src_order, dst_order, and members must describe the exact same set")

    k = len(src_order)
    crossings_before = count_inversions(src_order, dst_order)
    src_members = [member_map[mid] for mid in src_order]
    dst_members = [member_map[mid] for mid in dst_order]
    dst_idx_of = {mid: j for j, mid in enumerate(dst_order)}

    pair_h = _pair_via_half_offset(cfg)
    has_diff = any(m.is_diff for m in members)
    flare_len = 0.0 if not has_diff else round(max(0.15, pair_h - 0.5 * (cfg.diff_width_mm + cfg.diff_gap_mm) + 0.12), 4)

    # Row coordinates for entry (left) and exit (right)
    y_in_aisles: List[float] = []
    y_out_aisles: List[float] = []
    y_in = _cumulative_positions(
        src_members, origin.y, cfg, pair_h=pair_h, enforce_3w=enforce_3w,
        matrix_mode=True, gnd_aisles_out=y_in_aisles if add_stitching_vias else None,
    )
    y_out = _cumulative_positions(
        dst_members, origin.y, cfg, pair_h=pair_h, enforce_3w=enforce_3w,
        matrix_mode=True, gnd_aisles_out=y_out_aisles if add_stitching_vias else None,
    )

    # Column ordering follows src_order[0..K-1]:
    #   i = 0 is INNERMOST (rightmost left-via, leftmost right-via, shallowest U-channel)
    #   i = K-1 is OUTERMOST (leftmost left-via, rightmost right-via, deepest U-channel)
    col_aisles_rel: List[float] = []
    left_rel = _cumulative_positions(
        src_members, 0.0, cfg, pair_h=pair_h, enforce_3w=enforce_3w,
        matrix_mode=True, gnd_aisles_out=col_aisles_rel if add_stitching_vias else None,
    )
    ch_rel = _cumulative_positions(src_members, 0.0, cfg, pair_h=pair_h, enforce_3w=enforce_3w, matrix_mode=False)

    # Compute horizontal anchor so all left vias < all right vias with full clearance
    inner_m = src_members[0]
    inner_sep = _member_pair_separation(inner_m, inner_m, cfg, pair_h=pair_h, enforce_3w=enforce_3w)
    span_left = left_rel[-1] if left_rel else 0.0
    m0_ext = (pair_h + 0.5 * cfg.via_pad_mm) if inner_m.is_diff else (0.5 * cfg.via_pad_mm)
    m_last_ext = (pair_h + 0.5 * cfg.via_pad_mm) if src_members[-1].is_diff else (0.5 * cfg.via_pad_mm)

    x_v1_outer = origin.x + entry_lead_mm + flare_len + 0.45 + m_last_ext
    x_v1_inner = x_v1_outer + span_left
    x_v2_inner = x_v1_inner + max(inner_sep, 0.85)
    x_v2_outer = x_v2_inner + span_left

    x_entry_inner = x_v1_outer - m_last_ext - 0.35
    x_entry_outer = x_entry_inner - (entry_lead_mm + flare_len)
    x_exit_inner = x_v2_outer + m_last_ext + 0.35
    x_exit_outer = x_exit_inner + (exit_lead_mm + flare_len)

    # Channel bottom (or top) anchor — well clear of bottommost/topmost row via pads!
    y_rows_min = min(y_in[0], y_out[0]) - max(
        (pair_h + 0.5 * cfg.via_pad_mm) if src_members[0].is_diff else (0.5 * cfg.via_pad_mm),
        (pair_h + 0.5 * cfg.via_pad_mm) if dst_members[0].is_diff else (0.5 * cfg.via_pad_mm),
    )
    y_rows_max = max(y_in[-1], y_out[-1]) + max(
        (pair_h + 0.5 * cfg.via_pad_mm) if src_members[-1].is_diff else (0.5 * cfg.via_pad_mm),
        (pair_h + 0.5 * cfg.via_pad_mm) if dst_members[-1].is_diff else (0.5 * cfg.via_pad_mm),
    )
    ch_clear = max(
        0.55,
        (pair_h if inner_m.is_diff else 0.0) + 0.5 * inner_m.width_mm + (inner_m.outer_clearance_mm if enforce_3w else cfg.min_clearance_mm) + 0.25,
    )

    sign_ch = 1.0 if channel_side == "bottom" else -1.0
    if sign_ch > 0:
        y_ch = [round(y_rows_max + ch_clear + ch_rel[i], 4) for i in range(k)]
    else:
        y_ch = [round(y_rows_min - ch_clear - ch_rel[i], 4) for i in range(k)]

    x_v1 = [round(x_v1_inner - left_rel[i], 4) for i in range(k)]
    x_v2 = [round(x_v2_inner + left_rel[i], 4) for i in range(k)]

    # Use a uniform chamfer for each member (exact same c for P and N => 0.000 mm skew!)
    chamfer_base = min(0.24, 0.42 * min(ch_clear, inner_sep))

    segments: List[TraceSegment] = []
    vias: List[Via] = []
    entries: List[ViaMatrixEntry] = []

    for i, mid in enumerate(src_order):
        m = member_map[mid]
        j = dst_idx_of[mid]
        xv1, xv2 = x_v1[i], x_v2[i]
        yi, yo = y_in[i], y_out[j]
        yc = y_ch[i]

        if not m.is_diff:
            vp1 = Point2D(xv1, yi)
            vp2 = Point2D(xv2, yo)
            src_pt = Point2D(x_entry_outer, yi)
            dst_pt = Point2D(x_exit_outer, yo)
            nid = m.net_ids[0]

            segments.extend(polyline_to_segments(nid, src_layer, [src_pt, vp1], m.width_mm))
            u_raw = [vp1, Point2D(xv1, yc), Point2D(xv2, yc), vp2]
            u_pts = chamfer_polyline_45(u_raw, chamfer_mm=chamfer_base, max_ratio=0.45)
            segments.extend(polyline_to_segments(nid, underpass_layer, u_pts, m.width_mm))
            segments.extend(polyline_to_segments(nid, src_layer, [vp2, dst_pt], m.width_mm))

            v1 = Via(net_id=nid, pos=vp1, pad_mm=cfg.via_pad_mm, drill_mm=cfg.via_drill_mm, layers=(src_layer, underpass_layer), role="signal")
            v2 = Via(net_id=nid, pos=vp2, pad_mm=cfg.via_pad_mm, drill_mm=cfg.via_drill_mm, layers=(src_layer, underpass_layer), role="signal")
            vias.extend([v1, v2])
            entries.append(
                ViaMatrixEntry(
                    member_id=mid,
                    net_ids=m.net_ids,
                    src_pos=src_pt,
                    dst_pos=dst_pt,
                    via_positions=(vp1, vp2),
                    src_layer=src_layer,
                    dst_layer=src_layer,
                    is_diff=False,
                    vias=(v1, v2),
                )
            )
        else:
            # Exact 0.000 mm-skew coupled super-trace Nested-U!
            # Bottom channel: P is INNER (closer to rows), N is OUTER (further away).
            # Left vias:  P at (xv1 + h, yi - h), N at (xv1 - h, yi + h)
            # Right vias: P at (xv2 - h, yo - h), N at (xv2 + h, yo + h)
            # Check (for channel_side="bottom"):
            #   L_P = (en + h) + (yc - h - (yi - h)) + (xv2 - xv1 - 2h) + (yc - h - (yo - h)) + (ex + h)
            #       = en + ex + (xv2 - xv1) + 2*yc - yi - yo
            #   L_N = (en - h) + (yc + h - (yi + h)) + (xv2 - xv1 + 2h) + (yc + h - (yo + h)) + (ex - h)
            #       = en + ex + (xv2 - xv1) + 2*yc - yi - yo
            #   EXACT 0.000 mm skew! And P stays UPPER on BOTH entry and exit!
            p_nid, n_nid = m.net_ids
            half_tight = 0.5 * (m.width_mm + m.diff_gap_mm)
            s_y = sign_ch  # +1 for bottom channel, -1 for top channel

            vp1_p = Point2D(round(xv1 + pair_h, 4), round(yi - s_y * pair_h, 4))
            vp1_n = Point2D(round(xv1 - pair_h, 4), round(yi + s_y * pair_h, 4))
            vp2_p = Point2D(round(xv2 - pair_h, 4), round(yo - s_y * pair_h, 4))
            vp2_n = Point2D(round(xv2 + pair_h, 4), round(yo + s_y * pair_h, 4))

            yc_p = round(yc - s_y * pair_h, 4)
            yc_n = round(yc + s_y * pair_h, 4)

            y_en_p = round(yi - s_y * half_tight, 4)
            y_en_n = round(yi + s_y * half_tight, 4)
            y_ex_p = round(yo - s_y * half_tight, 4)
            y_ex_n = round(yo + s_y * half_tight, 4)

            # Same chamfer cut for P and N => preserves exact 0.000 mm skew!
            min_leg = min(
                abs(yc_p - vp1_p.y),
                abs(yc_p - vp2_p.y),
                abs(vp2_p.x - vp1_p.x),
            )
            c_pair = min(chamfer_base, 0.42 * min_leg)

            u_p = chamfer_polyline_45([vp1_p, Point2D(vp1_p.x, yc_p), Point2D(vp2_p.x, yc_p), vp2_p], chamfer_mm=c_pair, max_ratio=0.45)
            u_n = chamfer_polyline_45([vp1_n, Point2D(vp1_n.x, yc_n), Point2D(vp2_n.x, yc_n), vp2_n], chamfer_mm=c_pair, max_ratio=0.45)

            # Entry flares + horizontal entry on src_layer
            segments.extend(_make_flare_segments_h(p_nid, src_layer, y_en_p, vp1_p.y, x_entry_outer, x_entry_inner, m.width_mm))
            segments.extend(_make_flare_segments_h(n_nid, src_layer, y_en_n, vp1_n.y, x_entry_outer, x_entry_inner, m.width_mm))
            segments.extend(polyline_to_segments(p_nid, src_layer, [Point2D(x_entry_inner, vp1_p.y), vp1_p], m.width_mm))
            segments.extend(polyline_to_segments(n_nid, src_layer, [Point2D(x_entry_inner, vp1_n.y), vp1_n], m.width_mm))
            # Underpass U-channels on underpass_layer
            segments.extend(polyline_to_segments(p_nid, underpass_layer, u_p, m.width_mm))
            segments.extend(polyline_to_segments(n_nid, underpass_layer, u_n, m.width_mm))
            # Exit horizontal + flares on src_layer
            segments.extend(polyline_to_segments(p_nid, src_layer, [vp2_p, Point2D(x_exit_inner, vp2_p.y)], m.width_mm))
            segments.extend(polyline_to_segments(n_nid, src_layer, [vp2_n, Point2D(x_exit_inner, vp2_n.y)], m.width_mm))
            segments.extend(_make_flare_segments_h(p_nid, src_layer, vp2_p.y, y_ex_p, x_exit_inner, x_exit_outer, m.width_mm))
            segments.extend(_make_flare_segments_h(n_nid, src_layer, vp2_n.y, y_ex_n, x_exit_inner, x_exit_outer, m.width_mm))

            v1_p = Via(net_id=p_nid, pos=vp1_p, pad_mm=cfg.via_pad_mm, drill_mm=cfg.via_drill_mm, layers=(src_layer, underpass_layer), role="signal")
            v1_n = Via(net_id=n_nid, pos=vp1_n, pad_mm=cfg.via_pad_mm, drill_mm=cfg.via_drill_mm, layers=(src_layer, underpass_layer), role="signal")
            v2_p = Via(net_id=p_nid, pos=vp2_p, pad_mm=cfg.via_pad_mm, drill_mm=cfg.via_drill_mm, layers=(src_layer, underpass_layer), role="signal")
            v2_n = Via(net_id=n_nid, pos=vp2_n, pad_mm=cfg.via_pad_mm, drill_mm=cfg.via_drill_mm, layers=(src_layer, underpass_layer), role="signal")
            vias.extend([v1_p, v1_n, v2_p, v2_n])
            entries.append(
                ViaMatrixEntry(
                    member_id=mid,
                    net_ids=m.net_ids,
                    src_pos=Point2D(x_entry_outer, yi),
                    dst_pos=Point2D(x_exit_outer, yo),
                    via_positions=(vp1_p, vp1_n, vp2_p, vp2_n),
                    src_layer=src_layer,
                    dst_layer=src_layer,
                    is_diff=True,
                    vias=(v1_p, v1_n, v2_p, v2_n),
                )
            )

    y_all_min = min(y_rows_min, min(y_ch) - pair_h - 0.20)
    y_all_max = max(y_rows_max, max(y_ch) + pair_h + 0.20)
    bounds = (
        round(x_entry_outer, 4),
        round(y_all_min, 4),
        round(x_exit_outer, 4),
        round(y_all_max, 4),
    )

    stitching_vias: List[Via] = []
    if add_stitching_vias:
        via_box = (
            min(v.pos.x for v in vias),
            min(v.pos.y for v in vias),
            max(v.pos.x for v in vias),
            max(v.pos.y for v in vias),
        ) if vias else bounds
        x_l_aisles = [round(x_v1_inner - r, 4) for r in col_aisles_rel]
        x_r_aisles = [round(x_v2_inner + r, 4) for r in col_aisles_rel]
        aisle_pts = (
            [Point2D(ax, ay) for ax in x_l_aisles for ay in y_in_aisles]
            + [Point2D(ax, ay) for ax in x_r_aisles for ay in y_out_aisles]
        )
        stitching_vias = place_gnd_stitching_vias(
            vias,
            segments,
            cfg,
            gnd_net_id=gnd_net_id,
            bounds_hint=via_box,
            extra_candidates=aisle_pts,
        )

    crossings_after = len(compute_crossing_segments(segments))
    return ViaMatrixPlan(
        bundle_id=bundle_id,
        origin=origin,
        bounds=bounds,
        entries=entries,
        segments=segments,
        vias=vias,
        stitching_vias=stitching_vias,
        crossings_before=crossings_before,
        crossings_after=crossings_after,
        max_vias_per_net=2 if k > 0 else 0,
    )


# ---------------------------------------------------------------------------
# Yan & Wong (ICCAD 2007) Single-Detour River Untangling
# ---------------------------------------------------------------------------


def _weighted_lis(seq: Sequence[int], weights: Sequence[int]) -> List[int]:
    """Return indices of the maximum-weight strictly increasing subsequence."""
    n = len(seq)
    if n == 0:
        return []
    dp = [w for w in weights]
    prev = [-1] * n
    for i in range(n):
        for j in range(i):
            if seq[j] < seq[i] and dp[j] + weights[i] > dp[i]:
                dp[i] = dp[j] + weights[i]
                prev[i] = j
    best = max(range(n), key=lambda idx: dp[idx])
    out: List[int] = []
    cur = best
    while cur != -1:
        out.append(cur)
        cur = prev[cur]
    out.reverse()
    return out


def _weighted_lds(seq: Sequence[int], weights: Sequence[int]) -> List[int]:
    """Return indices of the maximum-weight strictly decreasing subsequence."""
    return _weighted_lis([-v for v in seq], weights)


def yan_wong_partition(
    src_order: Sequence[str],
    dst_order: Sequence[str],
    *,
    member_weights: Optional[Dict[str, int]] = None,
    allow_left_detour: bool = True,
    allow_right_detour: bool = True,
) -> YanWongPartition:
    """Compute a Yan & Wong (ICCAD 2007) 1-layer single-detour river-untangling partition.

    Partitions ``src_order`` indices into:
      - ``direct``: strictly increasing subsequence (planar river route inside channel)
      - ``detour_left``: strictly increasing subsequence routed around the left flank
        (up -> left -> down -> right -> up), staying strictly outside the channel
      - ``detour_right``: strictly increasing subsequence routed around the right flank
        (up -> right -> down -> left -> up), staying strictly outside the channel
      - ``residual``: remaining indices requiring a 2nd layer (if any)

    Guarantees that ``detour_left`` and ``detour_right`` never interleave in either
    source or target index, so all three non-residual groups are mutually crossing-free
    on a **single copper layer** with **0 vias**!
    """
    if len(src_order) != len(dst_order):
        raise ValueError("src_order and dst_order must have identical length")
    dst_pos = {m: i for i, m in enumerate(dst_order)}
    n = len(src_order)
    if n == 0:
        return YanWongPartition((), (), (), ())
    pi = [dst_pos[m] for m in src_order]
    wts = [member_weights.get(m, 1) if member_weights else 1 for m in src_order]

    # Candidate A: direct (LIS) + best single detour (left or right) or disjoint L+R detours
    direct_idx = _weighted_lis(pi, wts)
    direct_set = set(direct_idx)
    rem_idx = [i for i in range(n) if i not in direct_set]

    best_part = YanWongPartition(
        direct=tuple(direct_idx),
        detour_left=(),
        detour_right=(),
        residual=tuple(rem_idx),
    )

    def _score(part: YanWongPartition) -> Tuple[int, int, int]:
        # Maximize total 1-layer weight, then prefer direct (shorter!) wires, then fewer residual
        w_direct = sum(wts[i] for i in part.direct)
        w_total = w_direct + sum(wts[i] for i in part.detour_left) + sum(wts[i] for i in part.detour_right)
        return (w_total, w_direct, -len(part.residual))

    def _try_split_detours(rem: List[int], d_set: set[int]) -> None:
        nonlocal best_part
        if not rem:
            cand = YanWongPartition(tuple(sorted(d_set)), (), (), ())
            if _score(cand) > _score(best_part):
                best_part = cand
            return
        rem_vals = [pi[i] for i in rem]
        rem_wts = [wts[i] for i in rem]
        if allow_left_detour:
            lis_pos = _weighted_lis(rem_vals, rem_wts)
            left_idx = [rem[p] for p in lis_pos]
            left_set = set(left_idx)
            res = [i for i in rem if i not in left_set]
            cand = YanWongPartition(tuple(sorted(d_set)), tuple(left_idx), (), tuple(res))
            if _score(cand) > _score(best_part):
                best_part = cand
        if allow_right_detour:
            lis_pos = _weighted_lis(rem_vals, rem_wts)
            right_idx = [rem[p] for p in lis_pos]
            right_set = set(right_idx)
            res = [i for i in rem if i not in right_set]
            cand = YanWongPartition(tuple(sorted(d_set)), (), tuple(right_idx), tuple(res))
            if _score(cand) > _score(best_part):
                best_part = cand
        if allow_left_detour and allow_right_detour:
            # Split rem at every boundary s: left takes rem[:s], right takes rem[s:]
            # Keep max(pi[left]) < min(pi[right]) to avoid crossings below y_dst.
            for s in range(1, len(rem)):
                l_pool = rem[:s]
                r_pool = rem[s:]
                for t in range(1, n):
                    l_filt = [i for i in l_pool if pi[i] < t]
                    r_filt = [i for i in r_pool if pi[i] >= t]
                    if not l_filt or not r_filt:
                        continue
                    l_sel = [l_filt[p] for p in _weighted_lis([pi[i] for i in l_filt], [wts[i] for i in l_filt])]
                    r_sel = [r_filt[p] for p in _weighted_lis([pi[i] for i in r_filt], [wts[i] for i in r_filt])]
                    used = set(l_sel) | set(r_sel)
                    res = [i for i in rem if i not in used]
                    cand = YanWongPartition(tuple(sorted(d_set)), tuple(l_sel), tuple(r_sel), tuple(res))
                    if _score(cand) > _score(best_part):
                        best_part = cand

    _try_split_detours(rem_idx, direct_set)

    # Candidate B: test every cyclic shift split (left block wraps around, solves all cyclic shifts & block twists!)
    if allow_left_detour:
        for s in range(1, n):
            l_pool = list(range(0, s))
            r_pool = list(range(s, n))
            l_lis = [l_pool[p] for p in _weighted_lis([pi[i] for i in l_pool], [wts[i] for i in l_pool])]
            r_lis = [r_pool[p] for p in _weighted_lis([pi[i] for i in r_pool], [wts[i] for i in r_pool])]
            if len(l_lis) + len(r_lis) > 0:
                used = set(l_lis) | set(r_lis)
                res = [i for i in range(n) if i not in used]
                cand = YanWongPartition(tuple(r_lis), tuple(l_lis), (), tuple(res))
                if _score(cand) > _score(best_part):
                    best_part = cand

    return best_part


def _route_direct_river_45(
    members_by_id: Dict[str, BundleMember],
    src_order: Sequence[str],
    dst_pos_of: Dict[str, int],
    direct_indices: Sequence[int],
    x_src: Sequence[float],
    x_dst: Sequence[float],
    y_src: float,
    y_dst: float,
    layer: str,
    cfg: XPConfig,
    *,
    enforce_3w: bool = True,
) -> Tuple[List[TraceSegment], float]:
    """Route a strictly increasing subset of nets inside ``[y_src, y_dst]`` with 45° bends."""
    if not direct_indices:
        return [], y_dst
    ordered = sorted(direct_indices)
    m_list = [members_by_id[src_order[i]] for i in ordered]
    # Compute minimum vertical spacing between staggered bends
    max_step = 0.0
    for idx in range(1, len(m_list)):
        max_step = max(max_step, _member_track_separation(m_list[idx - 1], m_list[idx], cfg, enforce_3w=enforce_3w))
    pitch_v = max(max_step, cfg.se_width_mm + (cfg.intra_group_gap_mm if enforce_3w else cfg.min_clearance_mm))

    shifts = [x_dst[dst_pos_of[src_order[i]]] - x_src[i] for i in ordered]
    n_d = len(ordered)

    # Stagger bends so parallel 45° diagonals stay strictly separated:
    #   right-moving runs bend from right to left (higher y for smaller index)
    #   left-moving runs bend from left to right (higher y for larger index)
    y_bends = [0.0] * n_d
    stub = 0.35
    k = 0
    while k < n_d:
        if shifts[k] > 1e-6:
            end = k
            while end + 1 < n_d and shifts[end + 1] > 1e-6:
                end += 1
            for r in range(end, k - 1, -1):
                y_bends[r] = y_src + stub + (end - r) * pitch_v
            k = end + 1
        elif shifts[k] < -1e-6:
            end = k
            while end + 1 < n_d and shifts[end + 1] < -1e-6:
                end += 1
            for r in range(k, end + 1):
                y_bends[r] = y_src + stub + (r - k) * pitch_v
            k = end + 1
        else:
            y_bends[k] = y_src + stub
            k += 1

    max_needed_y = max(y_bends[r] + abs(shifts[r]) + stub for r in range(n_d))
    actual_y_dst = max(y_dst, round(max_needed_y, 4))

    segs: List[TraceSegment] = []
    for r, idx in enumerate(ordered):
        m = m_list[r]
        xs = x_src[idx]
        xt = x_dst[dst_pos_of[src_order[idx]]]
        yb = y_bends[r]
        dx = xt - xs
        yd = yb + abs(dx)

        if not m.is_diff:
            pts = [Point2D(xs, y_src), Point2D(xs, yb), Point2D(xt, yd), Point2D(xt, actual_y_dst)]
            segs.extend(polyline_to_segments(m.net_ids[0], layer, pts, m.width_mm))
        else:
            half = 0.5 * (m.width_mm + m.diff_gap_mm)
            p_nid, n_nid = m.net_ids
            # Concentric 45° river dogleg keeping exact coupled diff_gap_mm!
            if dx > 1e-6:
                # Moving right-down: P (left) is OUTER (later bend), N (right) is INNER (earlier bend)
                yb_p = yb + half * (_SQRT2 - 1.0)
                yb_n = yb - half * (_SQRT2 - 1.0)
                pts_p = [Point2D(xs - half, y_src), Point2D(xs - half, yb_p), Point2D(xt - half, yb_p + dx), Point2D(xt - half, actual_y_dst)]
                pts_n = [Point2D(xs + half, y_src), Point2D(xs + half, yb_n), Point2D(xt + half, yb_n + dx), Point2D(xt + half, actual_y_dst)]
            elif dx < -1e-6:
                # Moving left-down: P (left) is INNER (earlier bend), N (right) is OUTER (later bend)
                adx = abs(dx)
                yb_p = yb - half * (_SQRT2 - 1.0)
                yb_n = yb + half * (_SQRT2 - 1.0)
                pts_p = [Point2D(xs - half, y_src), Point2D(xs - half, yb_p), Point2D(xt - half, yb_p + adx), Point2D(xt - half, actual_y_dst)]
                pts_n = [Point2D(xs + half, y_src), Point2D(xs + half, yb_n), Point2D(xt + half, yb_n + adx), Point2D(xt + half, actual_y_dst)]
            else:
                pts_p = [Point2D(xs - half, y_src), Point2D(xs - half, actual_y_dst)]
                pts_n = [Point2D(xs + half, y_src), Point2D(xs + half, actual_y_dst)]
            segs.extend(polyline_to_segments(p_nid, layer, pts_p, m.width_mm))
            segs.extend(polyline_to_segments(n_nid, layer, pts_n, m.width_mm))

    return segs, actual_y_dst


def route_yan_wong_single_layer(
    bundle_id: str,
    members: Sequence[BundleMember],
    src_order: Sequence[str],
    dst_order: Sequence[str],
    cfg: XPConfig,
    *,
    origin: Point2D = Point2D(0.0, 0.0),
    layer: str = "F.Cu",
    channel_height_mm: float = 2.5,
    enforce_3w: bool = True,
    allow_left_detour: bool = True,
    allow_right_detour: bool = True,
) -> Tuple[YanWongPartition, List[TraceSegment], Dict[str, Tuple[Point2D, ...]]]:
    """Route the maximum crossing-free single-layer Yan-Wong single-detour subset (``0`` vias).

    Returns ``(partition, segments, exit_portals)`` where all bends are strictly ``>= 135°``
    and differential pairs stay coupled as atomic super-traces.
    """
    member_map = {m.member_id: m for m in members}
    weights = {m.member_id: (2 if m.is_diff else 1) for m in members}
    part = yan_wong_partition(
        src_order,
        dst_order,
        member_weights=weights,
        allow_left_detour=allow_left_detour,
        allow_right_detour=allow_right_detour,
    )

    src_members = [member_map[mid] for mid in src_order]
    dst_members = [member_map[mid] for mid in dst_order]
    dst_pos_of = {mid: j for j, mid in enumerate(dst_order)}

    x_src = _cumulative_positions(src_members, origin.x, cfg, pair_h=0.0, enforce_3w=enforce_3w, matrix_mode=False)
    x_dst = _cumulative_positions(dst_members, origin.x, cfg, pair_h=0.0, enforce_3w=enforce_3w, matrix_mode=False)

    y_src = origin.y
    y_dst_init = origin.y + max(channel_height_mm, 1.5)

    segs, y_dst = _route_direct_river_45(
        member_map,
        src_order,
        dst_pos_of,
        part.direct,
        x_src,
        x_dst,
        y_src,
        y_dst_init,
        layer,
        cfg,
        enforce_3w=enforce_3w,
    )

    # Outer bounds for nested left/right detours
    x_all_min = min(x_src[0] - 0.5 * src_members[0].footprint_width_mm, x_dst[0] - 0.5 * dst_members[0].footprint_width_mm)
    x_all_max = max(x_src[-1] + 0.5 * src_members[-1].footprint_width_mm, x_dst[-1] + 0.5 * dst_members[-1].footprint_width_mm)

    gap_base = cfg.intra_group_gap_mm if enforce_3w else cfg.min_clearance_mm
    chamfer_mm = 0.22

    def _emit_detour_side(indices: Sequence[int], is_left: bool) -> None:
        if not indices:
            return
        # Left detours nest ascending in source index (innermost = smallest index);
        # Right detours nest descending in source index (innermost = largest index).
        ordered = sorted(indices) if is_left else sorted(indices, reverse=True)
        prev_off = 0.0
        for r, idx in enumerate(ordered):
            m = member_map[src_order[idx]]
            j = dst_pos_of[src_order[idx]]
            xs = x_src[idx]
            xt = x_dst[j]
            m_half = 0.5 * m.footprint_width_mm
            req_gap = max(gap_base, m.outer_clearance_mm if enforce_3w else cfg.min_clearance_mm)
            off = prev_off + req_gap + m_half
            prev_off = off + m_half

            y_top = round(y_src - off - 0.30, 4)
            y_bot = round(y_dst + off + 0.30, 4)
            x_flank = round((x_all_min - off - 0.30) if is_left else (x_all_max + off + 0.30), 4)

            if not m.is_diff:
                raw = [
                    Point2D(xs, y_src),
                    Point2D(xs, y_top),
                    Point2D(x_flank, y_top),
                    Point2D(x_flank, y_bot),
                    Point2D(xt, y_bot),
                    Point2D(xt, y_dst),
                ]
                pts = chamfer_polyline_45(raw, chamfer_mm=chamfer_mm, max_ratio=0.45)
                segs.extend(polyline_to_segments(m.net_ids[0], layer, pts, m.width_mm))
            else:
                half = 0.5 * (m.width_mm + m.diff_gap_mm)
                p_nid, n_nid = m.net_ids
                # Concentric parallel U-detour keeping P left and N right at both portals!
                s_side = -1.0 if is_left else 1.0
                # Inner leg closer to bus box; outer leg further away
                in_p = is_left
                off_p = -half if in_p else half
                off_n = half if in_p else -half

                y_top_p = round(y_top - off_p, 4)
                y_top_n = round(y_top - off_n, 4)
                y_bot_p = round(y_bot + off_p, 4)
                y_bot_n = round(y_bot + off_n, 4)
                x_fl_p = round(x_flank + s_side * off_p, 4)
                x_fl_n = round(x_flank + s_side * off_n, 4)

                raw_p = [
                    Point2D(xs - half, y_src),
                    Point2D(xs - half, y_top_p),
                    Point2D(x_fl_p, y_top_p),
                    Point2D(x_fl_p, y_bot_p),
                    Point2D(xt - half, y_bot_p),
                    Point2D(xt - half, y_dst),
                ]
                raw_n = [
                    Point2D(xs + half, y_src),
                    Point2D(xs + half, y_top_n),
                    Point2D(x_fl_n, y_top_n),
                    Point2D(x_fl_n, y_bot_n),
                    Point2D(xt + half, y_bot_n),
                    Point2D(xt + half, y_dst),
                ]
                c_p = chamfer_mm
                c_n = chamfer_mm
                pts_p = chamfer_polyline_45(raw_p, chamfer_mm=c_p, max_ratio=0.45)
                pts_n = chamfer_polyline_45(raw_n, chamfer_mm=c_n, max_ratio=0.45)
                segs.extend(polyline_to_segments(p_nid, layer, pts_p, m.width_mm))
                segs.extend(polyline_to_segments(n_nid, layer, pts_n, m.width_mm))

    _emit_detour_side(part.detour_left, is_left=True)
    _emit_detour_side(part.detour_right, is_left=False)

    exit_portals: Dict[str, Tuple[Point2D, ...]] = {}
    for idx in tuple(part.direct) + tuple(part.detour_left) + tuple(part.detour_right):
        mid = src_order[idx]
        m = member_map[mid]
        xt = x_dst[dst_pos_of[mid]]
        if not m.is_diff:
            exit_portals[mid] = (Point2D(xt, y_dst),)
        else:
            half = 0.5 * (m.width_mm + m.diff_gap_mm)
            exit_portals[mid] = (Point2D(xt - half, y_dst), Point2D(xt + half, y_dst))

    return part, segs, exit_portals


# ---------------------------------------------------------------------------
# Top-Level Bundle Untangler Orchestrator
# ---------------------------------------------------------------------------


def untangle_bus(
    bundle_id: str,
    group_kind: BundleKind,
    members: Sequence[BundleMember],
    src_order: Sequence[str],
    dst_order: Sequence[str],
    cfg: XPConfig,
    *,
    origin: Point2D = Point2D(0.0, 0.0),
    src_layer: str = "F.Cu",
    dst_layer: str = "B.Cu",
    mode: Literal["inline", "l_turn"] = "inline",
    turn: TurnDirection = "E_TO_N",
    strategy: Literal["auto", "planar_direct", "yan_wong_detour", "via_matrix_2layer", "hybrid"] = "auto",
    enforce_3w: bool = True,
    match_via_parity: bool = True,
    add_stitching_vias: bool = True,
    gnd_net_id: int = 0,
) -> UntangledBundle:
    """Untangle ``src_order`` -> ``dst_order`` with zero crossings, ``<= 2`` vias/net, and ``>= 135°`` bends."""
    inv = count_inversions(src_order, dst_order)
    member_map = {m.member_id: m for m in members}
    max_vias_allowed = cfg.max_vias_byte_lane if group_kind.startswith("BYTE") else (
        cfg.max_vias_ck if group_kind == "CK" else cfg.max_vias_acc
    )

    # 1. Zero crossings -> direct 1-layer planar route (0 vias!)
    if inv == 0 and (strategy in ("auto", "planar_direct") or mode == "inline") and strategy != "via_matrix_2layer":
        _, segs, portals = route_yan_wong_single_layer(
            bundle_id, members, src_order, dst_order, cfg, origin=origin, layer=src_layer, enforce_3w=enforce_3w
        )
        cross = len(compute_crossing_segments(segs))
        bad_b, tot_b = count_non_obtuse_bends(segs)
        return UntangledBundle(
            bundle_id=bundle_id,
            group_kind=group_kind,
            src_order=tuple(src_order),
            dst_order=tuple(dst_order),
            strategy="planar_direct",
            detour_segments=segs,
            exit_portals=portals,
            exit_layer=src_layer,
            crossings_remaining=cross,
            diagnostics={
                "inversions_before": 0,
                "max_vias_per_net": 0,
                "right_angle_bends": bad_b,
                "total_bends": tot_b,
            },
        )

    # 2. Explicit Yan-Wong single-detour 1-layer untangling (0 vias!)
    if strategy == "yan_wong_detour" or (
        strategy == "auto" and mode == "inline" and not match_via_parity
    ):
        part, segs, portals = route_yan_wong_single_layer(
            bundle_id, members, src_order, dst_order, cfg, origin=origin, layer=src_layer, enforce_3w=enforce_3w
        )
        if part.fully_untangled_1layer or strategy == "yan_wong_detour":
            cross = len(compute_crossing_segments(segs))
            bad_b, tot_b = count_non_obtuse_bends(segs)
            return UntangledBundle(
                bundle_id=bundle_id,
                group_kind=group_kind,
                src_order=tuple(src_order),
                dst_order=tuple(dst_order),
                strategy="yan_wong_detour",
                detour_segments=segs,
                exit_portals=portals,
                exit_layer=src_layer,
                crossings_remaining=cross + len(part.residual),
                diagnostics={
                    "inversions_before": inv,
                    "direct_count": len(part.direct),
                    "detour_left_count": len(part.detour_left),
                    "detour_right_count": len(part.detour_right),
                    "residual_count": len(part.residual),
                    "max_vias_per_net": 0,
                    "right_angle_bends": bad_b,
                    "total_bends": tot_b,
                },
            )

    # 3. Hybrid: peel off Yan-Wong single-detour subset, matrix-untangle residual
    if strategy == "hybrid":
        part = yan_wong_partition(
            src_order,
            dst_order,
            member_weights={m.member_id: (2 if m.is_diff else 1) for m in members},
        )
        if part.fully_untangled_1layer:
            _, segs, portals = route_yan_wong_single_layer(
                bundle_id, members, src_order, dst_order, cfg, origin=origin, layer=src_layer, enforce_3w=enforce_3w
            )
            bad_b, tot_b = count_non_obtuse_bends(segs)
            return UntangledBundle(
                bundle_id=bundle_id,
                group_kind=group_kind,
                src_order=tuple(src_order),
                dst_order=tuple(dst_order),
                strategy="hybrid",
                detour_segments=segs,
                exit_portals=portals,
                exit_layer=src_layer,
                crossings_remaining=len(compute_crossing_segments(segs)),
                diagnostics={
                    "inversions_before": inv,
                    "direct_count": len(part.direct),
                    "detour_left_count": len(part.detour_left),
                    "detour_right_count": len(part.detour_right),
                    "residual_count": 0,
                    "max_vias_per_net": 0,
                    "right_angle_bends": bad_b,
                    "total_bends": tot_b,
                },
            )

    # 4. Structured Planar 2-Layer Via Permutation Matrix (guaranteed 0 crossings for ALL S_K!)
    if mode == "l_turn":
        plan = plan_via_matrix_l_turn(
            bundle_id,
            members,
            src_order,
            dst_order,
            cfg,
            origin=origin,
            src_layer=src_layer,
            dst_layer=dst_layer,
            turn=turn,
            enforce_3w=enforce_3w,
            add_stitching_vias=add_stitching_vias,
            gnd_net_id=gnd_net_id,
        )
        out_layer = dst_layer
    else:
        plan = plan_via_matrix_inline(
            bundle_id,
            members,
            src_order,
            dst_order,
            cfg,
            origin=origin,
            src_layer=src_layer,
            underpass_layer=dst_layer,
            enforce_3w=enforce_3w,
            add_stitching_vias=add_stitching_vias,
            gnd_net_id=gnd_net_id,
        )
        out_layer = src_layer

    if plan.max_vias_per_net > max_vias_allowed:
        raise ValueError(
            f"Bundle {bundle_id} requires {plan.max_vias_per_net} vias/net, "
            f"exceeding cap {max_vias_allowed} for {group_kind}"
        )

    exit_portals: Dict[str, Tuple[Point2D, ...]] = {}
    for entry in plan.entries:
        m = member_map[entry.member_id]
        if not m.is_diff:
            exit_portals[entry.member_id] = (entry.dst_pos,)
        else:
            half = 0.5 * (m.width_mm + m.diff_gap_mm)
            if mode == "l_turn":
                exit_portals[entry.member_id] = (
                    Point2D(entry.dst_pos.x - half, entry.dst_pos.y),
                    Point2D(entry.dst_pos.x + half, entry.dst_pos.y),
                )
            else:
                exit_portals[entry.member_id] = (
                    Point2D(entry.dst_pos.x, entry.dst_pos.y - half),
                    Point2D(entry.dst_pos.x, entry.dst_pos.y + half),
                )

    bad_b, tot_b = count_non_obtuse_bends(plan.segments)
    return UntangledBundle(
        bundle_id=bundle_id,
        group_kind=group_kind,
        src_order=tuple(src_order),
        dst_order=tuple(dst_order),
        strategy="via_matrix_2layer",
        via_matrix=plan,
        vias=list(plan.vias),
        stitching_vias=list(plan.stitching_vias),
        exit_portals=exit_portals,
        exit_layer=out_layer,
        crossings_remaining=plan.crossings_after,
        diagnostics={
            "inversions_before": inv,
            "mode": mode,
            "max_vias_per_net": plan.max_vias_per_net,
            "signal_via_count": len(plan.vias),
            "stitching_via_count": len(plan.stitching_vias),
            "right_angle_bends": bad_b,
            "total_bends": tot_b,
        },
    )


# ---------------------------------------------------------------------------
# Multi-DRAM Orthogonal-Layer Comb Taps, VTT Taps & Binary T-Split Junctions
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CombTapEntry:
    """One SE lane or coupled diff-pair tap inside an orthogonal-layer comb tap array."""

    member_id: str
    net_ids: Tuple[int, ...]
    lane_y: float
    tap_x: float
    via_positions: Tuple[Point2D, ...]
    trunk_layer: str
    tap_layer: str
    is_diff: bool = False
    vias: Tuple[Via, ...] = ()


@dataclass
class CombTapPlan:
    """Planar orthogonal-layer comb tap array connecting a horizontal trunk to DRAM / VTT portals.

    For every member ``m``:
      - ``trunk_layer`` (default ``B.Cu``) carries strictly horizontal lanes (pass-through
        for DRAM taps, terminated cleanly at the via for ``R_VTT`` taps).
      - ``tap_layer`` (default ``F.Cu``) carries strictly vertical tap fingers meeting
        the trunk at ``1`` tap via per net (``0`` crossings on both layers, ``0`` ``90°``
        corners, exact ``0.000 mm`` skew on symmetric diagonal paired ``CK_P/N`` vias).
    """

    plan_id: str
    kind: Literal["dram_comb", "vtt_comb"]
    bounds: Tuple[float, float, float, float]
    lane_ys: Dict[str, float]
    tap_xs: Dict[str, float]
    entries: List[CombTapEntry]
    segments: List[TraceSegment]
    vias: List[Via]
    stitching_vias: List[Via] = field(default_factory=list)
    crossings: int = 0
    max_diff_skew_mm: float = 0.0
    max_vias_per_net: int = 1


@dataclass(frozen=True)
class TSplitEntry:
    """One SE signal or coupled diff-pair inside a balanced T-split junction."""

    member_id: str
    net_ids: Tuple[int, ...]
    stem_x: float
    lane_y: float
    via_positions: Tuple[Point2D, ...]
    is_diff: bool = False
    left_arm_mm: float = 0.0
    right_arm_mm: float = 0.0
    vias: Tuple[Via, ...] = ()


@dataclass
class TSplitJunctionPlan:
    """Balanced orthogonal-layer T-split junction (``M0``, ``M_L``, ``M_R``) for T-topology.

    All junction vias align on the exact symmetry axis ``x = x_mid`` so every single net
    has **exact ``0.0000 mm``** left-vs-right branch mismatch (``SK-9 = 0.000 mm``).
    Incoming vertical stem feeds fan cleanly into ``x_mid`` on ``stem_layer`` (``F.Cu``)
    with ``45°``-chamfered bends and zero crossings; outgoing horizontal branches split
    left and right on ``branch_layer`` (``B.Cu``).
    """

    junction_id: str
    x_mid: float
    x_left: float
    x_right: float
    bounds: Tuple[float, float, float, float]
    lane_ys: Dict[str, float]
    entries: List[TSplitEntry]
    segments: List[TraceSegment]
    vias: List[Via]
    stitching_vias: List[Via] = field(default_factory=list)
    crossings: int = 0
    max_branch_mismatch_mm: float = 0.0
    max_diff_skew_mm: float = 0.0


def _build_local_diff_flare_h(
    net_id: int,
    layer: str,
    x_start: float,
    x_end: float,
    x_via: float,
    y_tight: float,
    y_flared: float,
    width_mm: float,
    *,
    terminate_at_via: bool = False,
    x_pair_center: Optional[float] = None,
    pair_half: float = 0.0,
) -> List[TraceSegment]:
    """Emit horizontal diff leg with symmetric 45° local flare clear of the partner via."""
    dy = abs(y_flared - y_tight)
    flat_half = 0.25
    cx = x_via if x_pair_center is None else x_pair_center
    # Keep both legs strictly flat at full flared spacing across the ENTIRE partner via box!
    xl_flat = min(x_via, cx - pair_half) - flat_half
    xl_diag = xl_flat - dy
    xr_flat = max(x_via, cx + pair_half) + flat_half
    xr_diag = xr_flat + dy

    pts: List[Point2D] = []
    # Left lead (tight -> flared)
    if xl_diag > x_start + 1e-4:
        pts.extend([
            Point2D(x_start, y_tight),
            Point2D(xl_diag, y_tight),
            Point2D(xl_flat, y_flared),
        ])
    else:
        pts.append(Point2D(x_start, y_flared))
    pts.append(Point2D(x_via, y_flared))

    if not terminate_at_via:
        # Right lead (flared -> tight)
        if xr_diag < x_end - 1e-4:
            pts.extend([
                Point2D(xr_flat, y_flared),
                Point2D(xr_diag, y_tight),
                Point2D(x_end, y_tight),
            ])
        else:
            pts.append(Point2D(x_end, y_flared))

    return polyline_to_segments(net_id, layer, pts, width_mm)


def _plan_comb_taps_impl(
    plan_id: str,
    kind: Literal["dram_comb", "vtt_comb"],
    members: Sequence[BundleMember],
    lane_order: Sequence[str],
    portal_order: Sequence[str],
    cfg: XPConfig,
    *,
    origin: Point2D = Point2D(0.0, 0.0),
    lane_ys_map: Optional[Dict[str, float]] = None,
    tap_xs_map: Optional[Dict[str, float]] = None,
    dram_y: Optional[float] = None,
    dram_side: Literal["north", "south"] = "north",
    x_trunk_left: Optional[float] = None,
    x_trunk_right: Optional[float] = None,
    trunk_layer: str = "B.Cu",
    tap_layer: str = "F.Cu",
    enforce_3w: bool = True,
    add_stitching_vias: bool = True,
    gnd_net_id: int = 0,
    terminate_at_via: bool = False,
) -> CombTapPlan:
    """Shared implementation for DRAM pass-through and R_VTT terminating comb taps."""
    member_map = {m.member_id: m for m in members}
    if set(lane_order) != set(member_map) or set(portal_order) != set(member_map):
        raise ValueError("lane_order, portal_order, and members must describe the exact same set")

    pair_h = _pair_via_half_offset(cfg)
    y_aisles: List[float] = []
    x_aisles: List[float] = []

    if lane_ys_map is not None:
        lane_ys = {mid: float(lane_ys_map[mid]) for mid in lane_order}
    else:
        ordered_lm = [member_map[mid] for mid in lane_order]
        ys = _cumulative_positions(
            ordered_lm,
            origin.y,
            cfg,
            pair_h=pair_h,
            enforce_3w=enforce_3w,
            matrix_mode=True,
            gnd_aisles_out=y_aisles if add_stitching_vias else None,
        )
        lane_ys = {mid: ys[i] for i, mid in enumerate(lane_order)}

    if tap_xs_map is not None:
        tap_xs = {mid: float(tap_xs_map[mid]) for mid in portal_order}
    else:
        ordered_pm = [member_map[mid] for mid in portal_order]
        xs = _cumulative_positions(
            ordered_pm,
            origin.x,
            cfg,
            pair_h=pair_h,
            enforce_3w=enforce_3w,
            matrix_mode=True,
            gnd_aisles_out=x_aisles if add_stitching_vias else None,
        )
        tap_xs = {mid: xs[i] for i, mid in enumerate(portal_order)}

    y_min = min(lane_ys.values()) - (pair_h + 0.5 * cfg.via_pad_mm)
    y_max = max(lane_ys.values()) + (pair_h + 0.5 * cfg.via_pad_mm)
    x_min = min(tap_xs.values()) - (pair_h + 0.5 * cfg.via_pad_mm)
    x_max = max(tap_xs.values()) + (pair_h + 0.5 * cfg.via_pad_mm)

    has_diff = any(m.is_diff for m in members)
    flare_v_len = 0.0 if not has_diff else round(max(0.18, pair_h - 0.5 * (cfg.diff_width_mm + cfg.diff_gap_mm) + 0.14), 4)

    tx_l = round(x_min - 1.0, 4) if x_trunk_left is None else float(x_trunk_left)
    tx_r = round(x_max + 1.0, 4) if x_trunk_right is None else float(x_trunk_right)

    exit_north = dram_side == "north"
    if dram_y is None:
        dy_tap_inner = round(y_min - 0.50, 4) if exit_north else round(y_max + 0.50, 4)
        dy_tap_outer = round(dy_tap_inner - (0.90 + flare_v_len), 4) if exit_north else round(dy_tap_inner + (0.90 + flare_v_len), 4)
    else:
        dy_tap_outer = float(dram_y)
        if exit_north:
            dy_tap_inner = round(max(y_min - 0.35, dy_tap_outer + flare_v_len + 0.15), 4)
            if dy_tap_outer >= dy_tap_inner:
                dy_tap_inner = dy_tap_outer
        else:
            dy_tap_inner = round(min(y_max + 0.35, dy_tap_outer - flare_v_len - 0.15), 4)
            if dy_tap_outer <= dy_tap_inner:
                dy_tap_inner = dy_tap_outer

    segments: List[TraceSegment] = []
    vias: List[Via] = []
    entries: List[CombTapEntry] = []
    max_diff_skew = 0.0

    for mid in lane_order:
        m = member_map[mid]
        yc = lane_ys[mid]
        xc = tap_xs[mid]

        if not m.is_diff:
            nid = m.net_ids[0]
            vp = Point2D(xc, yc)
            # Horizontal trunk on trunk_layer (pass-through or terminate at via)
            if terminate_at_via:
                segments.extend(polyline_to_segments(nid, trunk_layer, [Point2D(tx_l, yc), vp], m.width_mm))
            else:
                segments.extend(polyline_to_segments(nid, trunk_layer, [Point2D(tx_l, yc), Point2D(tx_r, yc)], m.width_mm))
            # Vertical tap finger on tap_layer
            segments.extend(polyline_to_segments(nid, tap_layer, [vp, Point2D(xc, dy_tap_outer)], m.width_mm))
            v = Via(net_id=nid, pos=vp, pad_mm=cfg.via_pad_mm, drill_mm=cfg.via_drill_mm, layers=(tap_layer, trunk_layer), role="signal")
            vias.append(v)
            entries.append(
                CombTapEntry(
                    member_id=mid,
                    net_ids=m.net_ids,
                    lane_y=yc,
                    tap_x=xc,
                    via_positions=(vp,),
                    trunk_layer=trunk_layer,
                    tap_layer=tap_layer,
                    is_diff=False,
                    vias=(v,),
                )
            )
        else:
            # Exact 0.000 mm-skew diagonal paired tap vias for coupled diff pair (e.g. CK_P/N):
            # Entering from left (+x) & tapping north (-y):
            #   P at (xc + h, yc - h), N at (xc - h, yc + h)
            #   U1 -> Ui: sum_P = (xc+h - tx_l) + (yc-h - dy_tap_outer) == sum_N = (xc-h - tx_l) + (yc+h - dy_tap_outer)
            p_nid, n_nid = m.net_ids
            half_tight = 0.5 * (m.width_mm + m.diff_gap_mm)
            p_dx = pair_h if exit_north else -pair_h
            p_dy = -pair_h
            n_dx = -p_dx
            n_dy = -p_dy

            vp_p = Point2D(round(xc + p_dx, 4), round(yc + p_dy, 4))
            vp_n = Point2D(round(xc + n_dx, 4), round(yc + n_dy, 4))

            y_tight_p = round(yc - half_tight, 4)
            y_tight_n = round(yc + half_tight, 4)
            x_tight_p = round(xc + (half_tight if p_dx > 0 else -half_tight), 4)
            x_tight_n = round(xc + (half_tight if n_dx > 0 else -half_tight), 4)

            segs_p_tr = _build_local_diff_flare_h(
                p_nid, trunk_layer, tx_l, tx_r, vp_p.x, y_tight_p, vp_p.y, m.width_mm,
                terminate_at_via=terminate_at_via, x_pair_center=xc, pair_half=pair_h,
            )
            segs_n_tr = _build_local_diff_flare_h(
                n_nid, trunk_layer, tx_l, tx_r, vp_n.x, y_tight_n, vp_n.y, m.width_mm,
                terminate_at_via=terminate_at_via, x_pair_center=xc, pair_half=pair_h,
            )
            segs_p_tap = (
                polyline_to_segments(p_nid, tap_layer, [vp_p, Point2D(vp_p.x, dy_tap_inner)], m.width_mm)
                + _make_flare_segments_v(p_nid, tap_layer, vp_p.x, x_tight_p, dy_tap_inner, dy_tap_outer, m.width_mm)
            )
            segs_n_tap = (
                polyline_to_segments(n_nid, tap_layer, [vp_n, Point2D(vp_n.x, dy_tap_inner)], m.width_mm)
                + _make_flare_segments_v(n_nid, tap_layer, vp_n.x, x_tight_n, dy_tap_inner, dy_tap_outer, m.width_mm)
            )
            segments.extend(segs_p_tr)
            segments.extend(segs_n_tr)
            segments.extend(segs_p_tap)
            segments.extend(segs_n_tap)

            # Measure exact U1-entry -> DRAM-tap skew (left trunk side + vertical tap)
            len_p_tap = sum(s.length_mm for s in segs_p_tap) + sum(
                s.length_mm for s in segs_p_tr if s.midpoint.x <= vp_p.x + 1e-6
            )
            len_n_tap = sum(s.length_mm for s in segs_n_tap) + sum(
                s.length_mm for s in segs_n_tr if s.midpoint.x <= vp_n.x + 1e-6
            )
            max_diff_skew = max(max_diff_skew, abs(len_p_tap - len_n_tap))

            v_p = Via(net_id=p_nid, pos=vp_p, pad_mm=cfg.via_pad_mm, drill_mm=cfg.via_drill_mm, layers=(tap_layer, trunk_layer), role="signal")
            v_n = Via(net_id=n_nid, pos=vp_n, pad_mm=cfg.via_pad_mm, drill_mm=cfg.via_drill_mm, layers=(tap_layer, trunk_layer), role="signal")
            vias.extend([v_p, v_n])
            entries.append(
                CombTapEntry(
                    member_id=mid,
                    net_ids=m.net_ids,
                    lane_y=yc,
                    tap_x=xc,
                    via_positions=(vp_p, vp_n),
                    trunk_layer=trunk_layer,
                    tap_layer=tap_layer,
                    is_diff=True,
                    vias=(v_p, v_n),
                )
            )

    bounds = (
        round(min(tx_l, x_min), 4),
        round(min(y_min, dy_tap_outer), 4),
        round(max(tx_r, x_max), 4),
        round(max(y_max, dy_tap_outer), 4),
    )

    stitching_vias: List[Via] = []
    if add_stitching_vias:
        # Derive aisles from either auto-computed coordinates or explicit coordinates
        if not y_aisles:
            sy = sorted(lane_ys.values())
            y_aisles = [round(sy[0] - 0.55, 4)] + [round(0.5 * (sy[i] + sy[i + 1]), 4) for i in range(len(sy) - 1)] + [round(sy[-1] + 0.55, 4)]
        if not x_aisles:
            sx = sorted(tap_xs.values())
            x_aisles = [round(sx[0] - 0.55, 4)] + [round(0.5 * (sx[i] + sx[i + 1]), 4) for i in range(len(sx) - 1)] + [round(sx[-1] + 0.55, 4)]
        aisle_pts = [Point2D(ax, ay) for ax in x_aisles for ay in y_aisles]
        stitching_vias = place_gnd_stitching_vias(
            vias,
            segments,
            cfg,
            gnd_net_id=gnd_net_id,
            bounds_hint=(x_min, y_min, x_max, y_max),
            extra_candidates=aisle_pts,
        )

    crossings = len(compute_crossing_segments(segments))
    return CombTapPlan(
        plan_id=plan_id,
        kind=kind,
        bounds=bounds,
        lane_ys=lane_ys,
        tap_xs=tap_xs,
        entries=entries,
        segments=segments,
        vias=vias,
        stitching_vias=stitching_vias,
        crossings=crossings,
        max_diff_skew_mm=round(max_diff_skew, 6),
        max_vias_per_net=1,
    )


def plan_trunk_to_dram_comb_taps(
    plan_id: str,
    members: Sequence[BundleMember],
    lane_order: Sequence[str],
    portal_order: Sequence[str],
    cfg: XPConfig,
    *,
    origin: Point2D = Point2D(0.0, 0.0),
    lane_ys_map: Optional[Dict[str, float]] = None,
    tap_xs_map: Optional[Dict[str, float]] = None,
    dram_y: Optional[float] = None,
    dram_side: Literal["north", "south"] = "north",
    x_trunk_left: Optional[float] = None,
    x_trunk_right: Optional[float] = None,
    trunk_layer: str = "B.Cu",
    tap_layer: str = "F.Cu",
    enforce_3w: bool = True,
    add_stitching_vias: bool = True,
    gnd_net_id: int = 0,
) -> CombTapPlan:
    """Plan orthogonal-layer pass-through comb taps from a horizontal trunk to a DRAM's portals."""
    return _plan_comb_taps_impl(
        plan_id=plan_id,
        kind="dram_comb",
        members=members,
        lane_order=lane_order,
        portal_order=portal_order,
        cfg=cfg,
        origin=origin,
        lane_ys_map=lane_ys_map,
        tap_xs_map=tap_xs_map,
        dram_y=dram_y,
        dram_side=dram_side,
        x_trunk_left=x_trunk_left,
        x_trunk_right=x_trunk_right,
        trunk_layer=trunk_layer,
        tap_layer=tap_layer,
        enforce_3w=enforce_3w,
        add_stitching_vias=add_stitching_vias,
        gnd_net_id=gnd_net_id,
        terminate_at_via=False,
    )


def plan_trunk_to_vtt_taps(
    plan_id: str,
    members: Sequence[BundleMember],
    lane_order: Sequence[str],
    portal_order: Sequence[str],
    cfg: XPConfig,
    *,
    origin: Point2D = Point2D(0.0, 0.0),
    lane_ys_map: Optional[Dict[str, float]] = None,
    tap_xs_map: Optional[Dict[str, float]] = None,
    vtt_y: Optional[float] = None,
    vtt_side: Literal["north", "south"] = "south",
    x_trunk_left: Optional[float] = None,
    trunk_layer: str = "B.Cu",
    tap_layer: str = "F.Cu",
    enforce_3w: bool = True,
    add_stitching_vias: bool = True,
    gnd_net_id: int = 0,
) -> CombTapPlan:
    """Plan stub-free terminating comb taps from the end of a horizontal trunk to ``R_VTT`` pads."""
    return _plan_comb_taps_impl(
        plan_id=plan_id,
        kind="vtt_comb",
        members=members,
        lane_order=lane_order,
        portal_order=portal_order,
        cfg=cfg,
        origin=origin,
        lane_ys_map=lane_ys_map,
        tap_xs_map=tap_xs_map,
        dram_y=vtt_y,
        dram_side=vtt_side,
        x_trunk_left=x_trunk_left,
        x_trunk_right=None,
        trunk_layer=trunk_layer,
        tap_layer=tap_layer,
        enforce_3w=enforce_3w,
        add_stitching_vias=add_stitching_vias,
        gnd_net_id=gnd_net_id,
        terminate_at_via=True,
    )


def plan_binary_t_split_junction(
    junction_id: str,
    members: Sequence[BundleMember],
    stem_order: Sequence[str],
    cfg: XPConfig,
    *,
    x_mid: float = 0.0,
    y_top: float = 0.0,
    arm_length_mm: float = 10.0,
    stem_drop_mm: float = 2.0,
    stem_from: Literal["south", "north"] = "south",
    stem_layer: str = "F.Cu",
    branch_layer: str = "B.Cu",
    enforce_3w: bool = True,
    add_stitching_vias: bool = True,
    gnd_net_id: int = 0,
    lane_order: Optional[Sequence[str]] = None,
) -> TSplitJunctionPlan:
    """Plan a balanced orthogonal-layer T-split junction with ``SK-9 = 0.0000 mm``.

    All junction vias sit strictly on the symmetry axis ``x = x_mid`` (with ``CK_P/N``
    vertically paired symmetrically on ``x = x_mid``), guaranteeing identical left and
    right branch lengths for every single net. Incoming stem traces on ``stem_layer``
    (``F.Cu``) split into left-half and right-half nested L-fans with ``45°`` chamfers
    and zero crossings.
    """
    member_map = {m.member_id: m for m in members}
    if set(stem_order) != set(member_map):
        raise ValueError("stem_order and members must describe the exact same set")

    k = len(stem_order)
    x_left = round(x_mid - arm_length_mm, 4)
    x_right = round(x_mid + arm_length_mm, 4)

    # Split stem_order into left half (outermost -> innermost) and right half (innermost -> outermost)
    # Assign outer members to the FARTHEST rows from the incoming stem so L-fans NEVER cross!
    half_idx = k // 2
    left_members = list(stem_order[:half_idx])          # left -> center
    right_members = list(stem_order[half_idx:])         # center -> right
    right_rev = list(reversed(right_members))           # right -> center

    # Build lane order (top -> bottom when stem arrives from south; bottom -> top if north)
    if lane_order is not None:
        if set(lane_order) != set(member_map):
            raise ValueError("lane_order and members must describe the exact same set")
        ordered_lanes = list(lane_order)
    else:
        ordered_lanes = []
        max_len = max(len(left_members), len(right_rev))
        for r in range(max_len):
            if r < len(left_members):
                ordered_lanes.append(left_members[r])
            if r < len(right_rev):
                ordered_lanes.append(right_rev[r])
        if stem_from == "north":
            ordered_lanes.reverse()

    pair_h_v = max(0.5 * (cfg.via_pad_mm + max(cfg.min_clearance_mm, 0.160)), 0.5 * (cfg.via_drill_mm + cfg.min_via_hole_clearance_mm + 0.080))
    # Ensure coupled diff pair on vertical x_mid has comfortable pad & hole clearance
    ordered_lm = [member_map[mid] for mid in ordered_lanes]
    y_aisles: List[float] = []
    ys = _cumulative_positions(
        ordered_lm,
        y_top,
        cfg,
        pair_h=pair_h_v,
        enforce_3w=enforce_3w,
        matrix_mode=True,
        gnd_aisles_out=y_aisles if add_stitching_vias else None,
    )
    lane_ys = {mid: ys[i] for i, mid in enumerate(ordered_lanes)}

    # Place incoming vertical stem columns cleanly LEFT and RIGHT of x_mid (well clear of junction vias!)
    via_r = 0.5 * cfg.via_pad_mm
    stem_clear_x = via_r + (pair_h_v if any(m.is_diff for m in members) else 0.0) + max(cfg.intra_group_gap_mm if enforce_3w else cfg.min_clearance_mm, 0.35) + 0.30
    stem_xs: Dict[str, float] = {}

    if left_members:
        l_rel = _cumulative_positions([member_map[mid] for mid in reversed(left_members)], 0.0, cfg, pair_h=0.0, enforce_3w=enforce_3w, matrix_mode=False)
        for idx, mid in enumerate(reversed(left_members)):
            stem_xs[mid] = round(x_mid - stem_clear_x - l_rel[idx], 4)

    if right_members:
        r_rel = _cumulative_positions([member_map[mid] for mid in right_members], 0.0, cfg, pair_h=0.0, enforce_3w=enforce_3w, matrix_mode=False)
        for idx, mid in enumerate(right_members):
            stem_xs[mid] = round(x_mid + stem_clear_x + r_rel[idx], 4)

    y_lanes_min = min(ys) - (pair_h_v + via_r)
    y_lanes_max = max(ys) + (pair_h_v + via_r)
    y_stem_start = round(y_lanes_max + stem_drop_mm, 4) if stem_from == "south" else round(y_lanes_min - stem_drop_mm, 4)

    segments: List[TraceSegment] = []
    vias: List[Via] = []
    entries: List[TSplitEntry] = []
    max_mismatch = 0.0
    max_diff_skew = 0.0
    chamfer_mm = 0.22

    for mid in ordered_lanes:
        m = member_map[mid]
        yc = lane_ys[mid]
        xs = stem_xs[mid]
        if not m.is_diff:
            nid = m.net_ids[0]
            vp = Point2D(x_mid, yc)
            # Outgoing symmetric horizontal T-branches on branch_layer
            segments.extend(polyline_to_segments(nid, branch_layer, [Point2D(x_left, yc), vp], m.width_mm))
            segments.extend(polyline_to_segments(nid, branch_layer, [vp, Point2D(x_right, yc)], m.width_mm))
            # Incoming 45°-chamfered L-feed on stem_layer
            raw = [Point2D(xs, y_stem_start), Point2D(xs, yc), vp]
            pts = chamfer_polyline_45(raw, chamfer_mm=chamfer_mm, max_ratio=0.45)
            segments.extend(polyline_to_segments(nid, stem_layer, pts, m.width_mm))
            v = Via(net_id=nid, pos=vp, pad_mm=cfg.via_pad_mm, drill_mm=cfg.via_drill_mm, layers=(stem_layer, branch_layer), role="signal")
            vias.append(v)
            l_arm = abs(x_mid - x_left)
            r_arm = abs(x_right - x_mid)
            max_mismatch = max(max_mismatch, abs(l_arm - r_arm))
            entries.append(
                TSplitEntry(
                    member_id=mid,
                    net_ids=m.net_ids,
                    stem_x=xs,
                    lane_y=yc,
                    via_positions=(vp,),
                    is_diff=False,
                    left_arm_mm=round(l_arm, 4),
                    right_arm_mm=round(r_arm, 4),
                    vias=(v,),
                )
            )
        else:
            # Coupled diff pair (CK_P/N): vertically stacked on x = x_mid so BOTH left and
            # right arms are exact 0.0000 mm balanced AND 0.0000 mm intra-pair skewed!
            p_nid, n_nid = m.net_ids
            half_tight = 0.5 * (m.width_mm + m.diff_gap_mm)
            vp_p = Point2D(x_mid, round(yc - pair_h_v, 4))
            vp_n = Point2D(x_mid, round(yc + pair_h_v, 4))
            y_tight_p = round(yc - half_tight, 4)
            y_tight_n = round(yc + half_tight, 4)

            # Symmetric left & right flares on branch_layer keeping P upper, N lower
            dy_f = abs(vp_p.y - y_tight_p)
            flat_f = 0.25
            # Left arm: x_left (tight) -> x_mid (flared), strictly clearing both vias
            segments.extend(_build_local_diff_flare_h(p_nid, branch_layer, x_left, vp_p.x, vp_p.x, y_tight_p, vp_p.y, m.width_mm, terminate_at_via=True, x_pair_center=x_mid, pair_half=0.25))
            segments.extend(_build_local_diff_flare_h(n_nid, branch_layer, x_left, vp_n.x, vp_n.x, y_tight_n, vp_n.y, m.width_mm, terminate_at_via=True, x_pair_center=x_mid, pair_half=0.25))
            # Right arm: x_mid (flared) -> x_right (tight) (exact mirror of left arm!)
            if vp_p.x + flat_f + dy_f < x_right - 1e-4:
                r_pts_p = [
                    vp_p,
                    Point2D(vp_p.x + flat_f, vp_p.y),
                    Point2D(vp_p.x + flat_f + dy_f, y_tight_p),
                    Point2D(x_right, y_tight_p),
                ]
                r_pts_n = [
                    vp_n,
                    Point2D(vp_n.x + flat_f, vp_n.y),
                    Point2D(vp_n.x + flat_f + dy_f, y_tight_n),
                    Point2D(x_right, y_tight_n),
                ]
            else:
                r_pts_p = [vp_p, Point2D(x_right, vp_p.y)]
                r_pts_n = [vp_n, Point2D(x_right, vp_n.y)]
            segments.extend(polyline_to_segments(p_nid, branch_layer, r_pts_p, m.width_mm))
            segments.extend(polyline_to_segments(n_nid, branch_layer, r_pts_n, m.width_mm))

            # Stem L-feeds on stem_layer with symmetric P/N order
            is_left_side = xs < x_mid
            if (is_left_side and stem_from == "south") or (not is_left_side and stem_from == "north"):
                # P is outer-left, N is inner-right on vertical feed
                xs_p = round(xs - half_tight, 4)
                xs_n = round(xs + half_tight, 4)
            else:
                xs_p = round(xs + half_tight, 4)
                xs_n = round(xs - half_tight, 4)

            raw_p = [Point2D(xs_p, y_stem_start), Point2D(xs_p, vp_p.y), vp_p]
            raw_n = [Point2D(xs_n, y_stem_start), Point2D(xs_n, vp_n.y), vp_n]
            pts_p = chamfer_polyline_45(raw_p, chamfer_mm=chamfer_mm, max_ratio=0.45)
            pts_n = chamfer_polyline_45(raw_n, chamfer_mm=chamfer_mm, max_ratio=0.45)
            segs_p_stem = polyline_to_segments(p_nid, stem_layer, pts_p, m.width_mm)
            segs_n_stem = polyline_to_segments(n_nid, stem_layer, pts_n, m.width_mm)
            segments.extend(segs_p_stem)
            segments.extend(segs_n_stem)

            lp_s = sum(s.length_mm for s in segs_p_stem)
            ln_s = sum(s.length_mm for s in segs_n_stem)
            max_diff_skew = max(max_diff_skew, abs(lp_s - ln_s))

            v_p = Via(net_id=p_nid, pos=vp_p, pad_mm=cfg.via_pad_mm, drill_mm=cfg.via_drill_mm, layers=(stem_layer, branch_layer), role="signal")
            v_n = Via(net_id=n_nid, pos=vp_n, pad_mm=cfg.via_pad_mm, drill_mm=cfg.via_drill_mm, layers=(stem_layer, branch_layer), role="signal")
            vias.extend([v_p, v_n])
            l_arm = abs(x_mid - x_left)
            r_arm = abs(x_right - x_mid)
            max_mismatch = max(max_mismatch, abs(l_arm - r_arm))
            entries.append(
                TSplitEntry(
                    member_id=mid,
                    net_ids=m.net_ids,
                    stem_x=xs,
                    lane_y=yc,
                    via_positions=(vp_p, vp_n),
                    is_diff=True,
                    left_arm_mm=round(l_arm, 4),
                    right_arm_mm=round(r_arm, 4),
                    vias=(v_p, v_n),
                )
            )

    x_all_min = min(x_left, min(stem_xs.values()) - 0.5)
    x_all_max = max(x_right, max(stem_xs.values()) + 0.5)
    bounds = (
        round(x_all_min, 4),
        round(min(y_lanes_min, y_stem_start), 4),
        round(x_all_max, 4),
        round(max(y_lanes_max, y_stem_start), 4),
    )

    stitching_vias: List[Via] = []
    if add_stitching_vias:
        gx_off = via_r + max(cfg.min_clearance_mm, 0.140) + 0.5 * cfg.via_pad_mm + 0.18
        aisle_pts = [Point2D(round(x_mid - gx_off, 4), ay) for ay in y_aisles] + [
            Point2D(round(x_mid + gx_off, 4), ay) for ay in y_aisles
        ]
        stitching_vias = place_gnd_stitching_vias(
            vias,
            segments,
            cfg,
            gnd_net_id=gnd_net_id,
            bounds_hint=(x_mid - gx_off, y_lanes_min, x_mid + gx_off, y_lanes_max),
            extra_candidates=aisle_pts,
        )

    crossings = len(compute_crossing_segments(segments))
    return TSplitJunctionPlan(
        junction_id=junction_id,
        x_mid=x_mid,
        x_left=x_left,
        x_right=x_right,
        bounds=bounds,
        lane_ys=lane_ys,
        entries=entries,
        segments=segments,
        vias=vias,
        stitching_vias=stitching_vias,
        crossings=crossings,
        max_branch_mismatch_mm=round(max_mismatch, 6),
        max_diff_skew_mm=round(max_diff_skew, 6),
    )


def plan_2level_binary_t_tree_junctions(
    members: Sequence[BundleMember],
    stem_order: Sequence[str],
    cfg: XPConfig,
    *,
    x_m0: float,
    x_ml: float,
    x_mr: float,
    y_m0: float,
    y_leaf: float,
    leaf_arm_length_mm: float = 11.2,
    stem_layer: str = "F.Cu",
    branch_layer: str = "B.Cu",
    enforce_3w: bool = True,
    add_stitching_vias: bool = True,
    gnd_net_id: int = 0,
) -> Dict[str, TSplitJunctionPlan]:
    """Build balanced ``M0``, ``M_L``, ``M_R`` T-split junctions for 4-DRAM binary T-topology."""
    half_m0 = round(0.5 * abs(x_mr - x_ml), 4)
    m0 = plan_binary_t_split_junction(
        "M0", members, stem_order, cfg,
        x_mid=x_m0, y_top=y_m0, arm_length_mm=half_m0,
        stem_from="south", stem_layer=stem_layer, branch_layer=branch_layer,
        enforce_3w=enforce_3w, add_stitching_vias=add_stitching_vias, gnd_net_id=gnd_net_id,
    )
    ml = plan_binary_t_split_junction(
        "M_L", members, stem_order, cfg,
        x_mid=x_ml, y_top=y_leaf, arm_length_mm=leaf_arm_length_mm,
        stem_from="south", stem_layer=stem_layer, branch_layer=branch_layer,
        enforce_3w=enforce_3w, add_stitching_vias=add_stitching_vias, gnd_net_id=gnd_net_id,
    )
    mr = plan_binary_t_split_junction(
        "M_R", members, stem_order, cfg,
        x_mid=x_mr, y_top=y_leaf, arm_length_mm=leaf_arm_length_mm,
        stem_from="south", stem_layer=stem_layer, branch_layer=branch_layer,
        enforce_3w=enforce_3w, add_stitching_vias=add_stitching_vias, gnd_net_id=gnd_net_id,
    )
    return {"M0": m0, "M_L": ml, "M_R": mr}


__all__ = [
    "CombTapEntry",
    "CombTapPlan",
    "TSplitEntry",
    "TSplitJunctionPlan",
    "TurnDirection",
    "YanWongPartition",
    "chamfer_polyline_45",
    "compute_crossing_segments",
    "compute_min_copper_clearance",
    "compute_min_hole_clearance",
    "count_inversions",
    "is_bipartite_permutation",
    "place_gnd_stitching_vias",
    "plan_2level_binary_t_tree_junctions",
    "plan_binary_t_split_junction",
    "plan_trunk_to_dram_comb_taps",
    "plan_trunk_to_vtt_taps",
    "plan_via_matrix_inline",
    "plan_via_matrix_l_turn",
    "route_yan_wong_single_layer",
    "untangle_bus",
    "yan_wong_partition",
]
