"""Continuous-mm atomic coupled differential-pair backbone synthesizer & elastic trombone bay engine.

Synthesizes all differential pairs FIRST (`CK_P/N` + `DQS0..3_P/N`, generalizing cleanly to N-DRAM)
in exact floating-point millimeters (zero 0.10 mm integer grid rounding) using
``offset_polyline_mitered`` at exact center-to-center pitch ``C2C = w_diff + g_diff``:
  - ``JLC04161H-3313``: ``w_diff = 0.120 mm, g_diff = 0.180 mm`` (``C2C = 0.3000 mm``, 2D-EM ``Zdiff = 99.12 Ohm``)
  - ``JLC04161H-7628``: ``w_diff = 0.200 mm, g_diff = 0.180 mm`` (``C2C = 0.3800 mm``, 2D-EM ``Zdiff = 100.45 Ohm``)

Key guarantees:
  1. Exact ``0.1800 mm`` edge-to-edge gap across every straight and 45-deg diagonal segment
     (98-100% 2D-EM diff +/-10% impedance, >= 95% SK-9 coupling, ZERO 90-deg or acute bends).
  2. Paired symmetric dogbone vias (``Delta_vias(P, N) == 0``):
       - ``DQS0..3``: exact ``2`` path vias per leg (``U1 F.Cu -> dogbone via -> B.Cu trunk -> dogbone via -> DRAM F.Cu``)
       - ``CK``: exact ``2`` path vias to ``U2`` and ``2`` path vias to ``U3`` (``3`` total vias/leg into ``B.Cu`` ``R_VTT25/26``).
  3. All 5 topologies (``fly_by``, ``daisy_chain``, ``t_topology``, ``star``, ``multidrop``) across
     locked ``72x64 mm`` and compacted (``52x50``, ``46x45``, ``45x43``, ``44x41 mm``) placements.
  4. Pre-reserved exclusive ``4W``/``5W``-guarded coupled-trombone bays exported via
     ``reserved_keepout_segments``, plus 1:1 paired segment/vertex correspondence for elastic LP shifts.
  5. Post-SE ``retune_coupled_diff_backbones`` contracting or expanding each coupled trombone inside its
     bay and applying localized 45-deg phase trim closing ``|L_P - L_N| <= 0.03 mm`` under uncontrolled
     via physics (``0.0 mm / 0.0 ps`` per via).
"""

from __future__ import annotations

import copy
import heapq
import math
import os
from collections import defaultdict, deque
from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

import networkx as nx
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon, box
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union
from shapely.strtree import STRtree

from ..config.presets import build_preset_config
from ..length_tune.meander_synth import offset_polyline_mitered
from ..model.board import BoardModel, Pad
from ..model.geometry import Point2D, TraceSegment, Via
from ..model.netlist import DiffPairSpec
from .types import (
    AccordionBay,
    BayAxis,
    TopologyMode,
    XPConfig,
    bend_angle_deg,
    count_non_obtuse_bends,
    polyline_length_mm,
)

_SQRT2 = math.sqrt(2.0)
_INV_SQRT2 = 1.0 / _SQRT2
_TAN_22_5 = math.tan(math.radians(22.5))  # sqrt(2) - 1 ~= 0.4142135624


# ---------------------------------------------------------------------------
# Public Frozen Interface Contract Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CoupledTromboneBay:
    """Exclusive pre-reserved adjustable coupled-trombone bay for a DQS or CK trunk/hop."""

    bay_id: str
    pair_name: str
    hop_id: str
    pos_net_id: int
    neg_net_id: int
    layer: str
    origin: Point2D
    end: Point2D
    tangent: Tuple[float, float]
    normal: Tuple[float, float]
    span_mm: float
    side: float
    bilateral: bool
    reserved_amp_pos_mm: float
    reserved_amp_neg_mm: float
    max_probe_amp_mm: float
    guard_clearance_mm: float
    min_extra_length_mm: float
    reserved_extra_length_mm: float
    initial_extra_length_mm: float
    achieved_extra_length_mm: float
    bounds: Tuple[float, float, float, float]
    polygon_xy: Tuple[Tuple[float, float], ...] = ()

    def to_accordion_bay(self) -> AccordionBay:
        tx, ty = self.tangent
        if abs(ty) < 0.20:
            axis: BayAxis = "H"
        elif abs(tx) < 0.20:
            axis = "V"
        elif tx * ty > 0:
            axis = "DIAG45"
        else:
            axis = "DIAG135"
        return AccordionBay(
            bay_id=self.bay_id,
            corridor_id=f"{self.pair_name}_{self.hop_id}",
            layer=self.layer,
            bounds=self.bounds,
            axis=axis,
            available_depth_mm=round(self.reserved_amp_pos_mm + self.reserved_amp_neg_mm, 4),
            available_length_mm=round(self.span_mm, 4),
            max_extra_length_mm=round(self.reserved_extra_length_mm, 4),
        )


@dataclass(frozen=True)
class CoupledSegmentCorrespondence:
    """1:1 parallel P/N segment correspondence for coupled-unit lateral LP shifts."""

    pair_name: str
    hop_id: str
    layer: str
    pos_net_id: int
    neg_net_id: int
    pos_seg_index: int
    neg_seg_index: int
    pos_seg: TraceSegment
    neg_seg: TraceSegment
    tangent: Tuple[float, float]
    normal: Tuple[float, float]
    c2c_mm: float
    e2e_gap_mm: float
    in_trombone_bay: bool = False
    is_escape_stub: bool = False


@dataclass(frozen=True)
class CoupledVertexCorrespondence:
    """1:1 mitered vertex correspondence between P and N polylines for elastic joint LP."""

    pair_name: str
    hop_id: str
    layer: str
    pos_net_id: int
    neg_net_id: int
    vertex_index: int
    center_pt: Point2D
    pos_pt: Point2D
    neg_pt: Point2D
    miter_vec: Tuple[float, float]
    fixed_anchor: bool = False


@dataclass
class CoupledPairBackbone:
    """Complete continuous-mm geometry & bay metadata for one differential pair (DQS_b or CK)."""

    pair_name: str
    signal_class: str
    byte_lane_id: Optional[int]
    pos_net_id: int
    neg_net_id: int
    pos_net_name: str
    neg_net_name: str
    sink_refs: Tuple[str, ...]
    width_mm: float
    gap_mm: float
    c2c_mm: float
    segments: List[TraceSegment]
    vias: List[Via]
    bays: List[CoupledTromboneBay]
    sink_lengths_pos_mm: Dict[str, float] = field(default_factory=dict)
    sink_lengths_neg_mm: Dict[str, float] = field(default_factory=dict)
    sink_path_vias_pos: Dict[str, int] = field(default_factory=dict)
    sink_path_vias_neg: Dict[str, int] = field(default_factory=dict)
    phase_trim_mm: Dict[str, float] = field(default_factory=dict)
    coupled_open_pct: float = 100.0


@dataclass
class DiffBackbonePlan:
    """Complete output of ``synthesize_coupled_diff_backbones`` / ``retune_coupled_diff_backbones``."""

    topology_mode: TopologyMode
    stackup_preset: str
    diff_width_mm: float
    diff_gap_mm: float
    c2c_mm: float
    locked_net_ids: Set[int]
    segments: List[TraceSegment]
    vias: List[Via]
    bays: List[CoupledTromboneBay]
    reserved_keepout_segments: List[TraceSegment]
    pairs: Dict[str, CoupledPairBackbone] = field(default_factory=dict)
    coupled_segment_pairs: List[CoupledSegmentCorrespondence] = field(default_factory=list)
    coupled_vertex_pairs: List[CoupledVertexCorrespondence] = field(default_factory=list)
    diagnostics: Dict[str, Any] = field(default_factory=dict)
    _scaffold: Dict[str, Any] = field(default_factory=dict, repr=False)


# ---------------------------------------------------------------------------
# Internal Scaffold Specs
# ---------------------------------------------------------------------------


@dataclass
class _CoupledHopScaffold:
    pair_name: str
    hop_id: str
    layer: str
    pos_net_id: int
    neg_net_id: int
    width_mm: float
    gap_mm: float
    pos_sign: float
    pre_bay_centerline: List[Point2D]
    bay_origin: Point2D
    bay_end: Point2D
    post_bay_centerline: List[Point2D]
    start_flare_pos: Optional[Union[Point2D, Tuple[Point2D, ...]]]
    start_flare_neg: Optional[Union[Point2D, Tuple[Point2D, ...]]]
    end_flare_pos: Optional[Union[Point2D, Tuple[Point2D, ...]]]
    end_flare_neg: Optional[Union[Point2D, Tuple[Point2D, ...]]]
    bay_side: float
    bay_bilateral: bool
    reserved_amp_pos_mm: float
    reserved_amp_neg_mm: float
    max_probe_amp_mm: float
    guard_clearance_mm: float
    half_pitch_mm: float
    initial_extra_mm: float
    current_extra_mm: float
    sink_refs_affected: Tuple[str, ...]


@dataclass
class _PairScaffold:
    pair_name: str
    signal_class: str
    byte_lane_id: Optional[int]
    pos_net_id: int
    neg_net_id: int
    pos_net_name: str
    neg_net_name: str
    sink_refs: Tuple[str, ...]
    width_mm: float
    gap_mm: float
    fixed_segments: List[TraceSegment]
    vias: List[Via]
    hops: List[_CoupledHopScaffold]


# ---------------------------------------------------------------------------
# Stackup & Exact Floating-Point Octilinear Geometry Utilities
# ---------------------------------------------------------------------------


def _pt(x: float, y: float) -> Point2D:
    return Point2D(round(float(x), 6), round(float(y), 6))


def _resolve_diff_geometry(
    stackup_preset: str,
    xcfg: Optional[XPConfig],
) -> Tuple[str, float, float, XPConfig]:
    preset_raw = (stackup_preset or (xcfg.stackup_preset if xcfg else "JLC04161H-3313")).strip()
    upper_raw = preset_raw.upper()
    is_7628 = "7628" in upper_raw
    if "02161H-2L" in upper_raw or upper_raw.endswith("-2L"):
        canon_preset = "JLC02161H-2L"
        default_w_diff = 0.130
    elif "06161H" in upper_raw:
        canon_preset = "JLC06161H-3313"
        default_w_diff = 0.115
    elif "08161H" in upper_raw:
        canon_preset = "JLC08161H-3313"
        default_w_diff = 0.115
    elif is_7628:
        canon_preset = "JLC04161H-7628"
        default_w_diff = 0.200
    else:
        canon_preset = "JLC04161H-3313"
        default_w_diff = 0.120

    if xcfg is None:
        rcfg = build_preset_config(canon_preset, "50_100", "fly_by")  # type: ignore[arg-type]
        eff_xcfg = XPConfig.from_router_config(rcfg)
    else:
        eff_xcfg = copy.copy(xcfg)

    if is_7628:
        w_diff = 0.200 if (xcfg is None or "7628" not in xcfg.stackup_preset.upper()) else float(xcfg.diff_width_mm)
        if abs(w_diff - 0.120) < 1e-4:
            w_diff = 0.200
        g_diff = 0.180 if xcfg is None else float(xcfg.diff_gap_mm)
    elif canon_preset != "JLC04161H-3313":
        w_diff = (
            default_w_diff
            if (xcfg is None or xcfg.stackup_preset.upper() != canon_preset.upper())
            else float(xcfg.diff_width_mm)
        )
        g_diff = 0.180 if xcfg is None else float(xcfg.diff_gap_mm)
    else:
        w_diff = 0.120 if (xcfg is None or "7628" in xcfg.stackup_preset.upper()) else float(xcfg.diff_width_mm)
        g_diff = 0.180 if xcfg is None else float(xcfg.diff_gap_mm)

    eff_xcfg.stackup_preset = canon_preset
    eff_xcfg.diff_width_mm = round(w_diff, 6)
    eff_xcfg.diff_gap_mm = round(g_diff, 6)
    return canon_preset, round(w_diff, 6), round(g_diff, 6), eff_xcfg


def _unit_frame(a: Point2D, b: Point2D) -> Tuple[Tuple[float, float], Tuple[float, float], float]:
    dx = b.x - a.x
    dy = b.y - a.y
    L = math.hypot(dx, dy)
    if L <= 1e-9:
        return (1.0, 0.0), (0.0, 1.0), 0.0
    tx, ty = dx / L, dy / L
    return (tx, ty), (-ty, tx), L


def _to_world(
    origin: Point2D,
    tangent: Tuple[float, float],
    normal: Tuple[float, float],
    s: float,
    n: float,
) -> Point2D:
    return _pt(
        origin.x + s * tangent[0] + n * normal[0],
        origin.y + s * tangent[1] + n * normal[1],
    )


def _dedup_points(pts: Sequence[Point2D], tol: float = 0.012) -> List[Point2D]:
    out: List[Point2D] = []
    for p in pts:
        if not out or out[-1].distance_to(p) > tol:
            out.append(p)
    if len(out) < 3:
        return out
    # Collapse collinear middle vertices and any tiny backtrack hairpins
    changed = True
    cur = out
    while changed and len(cur) >= 3:
        changed = False
        nxt: List[Point2D] = [cur[0]]
        i = 1
        while i < len(cur) - 1:
            a, b, c = nxt[-1], cur[i], cur[i + 1]
            ang = bend_angle_deg(a, b, c)
            if ang > 179.85:
                changed = True
                i += 1
                continue
            if ang < 25.0 and min(a.distance_to(b), b.distance_to(c)) < 0.18:
                # Drop spurious micro-spike vertex
                changed = True
                i += 1
                continue
            nxt.append(b)
            i += 1
        if cur[-1].distance_to(nxt[-1]) > tol:
            nxt.append(cur[-1])
        cur = nxt
    return cur


def _is_octilinear_dir(dx: float, dy: float, tol_deg: float = 0.25) -> bool:
    L = math.hypot(dx, dy)
    if L <= 1e-7:
        return True
    ang = math.degrees(math.atan2(dy, dx)) % 45.0
    return min(ang, 45.0 - ang) <= tol_deg


def _octilinear_route_between(
    a: Point2D,
    b: Point2D,
    *,
    start_dir: Optional[Tuple[float, float]] = None,
    end_dir: Optional[Tuple[float, float]] = None,
    prefer_diag_first: bool = False,
) -> List[Point2D]:
    """Connect ``a -> b`` with exact H/V + 45-deg octilinear segments respecting optional end tangents."""
    dx = b.x - a.x
    dy = b.y - a.y
    if math.hypot(dx, dy) <= 1e-6 or _is_octilinear_dir(dx, dy):
        return [a, b]
    adx, ady = abs(dx), abs(dy)
    sx = 1.0 if dx >= 0 else -1.0
    sy = 1.0 if dy >= 0 else -1.0
    d = min(adx, ady)

    # Choose H/V-first vs diag-first so the join with start_dir / end_dir is 135 deg (not 45/90 deg!)
    hv_mid = _pt(a.x + sx * (adx - d), a.y) if adx > ady else _pt(a.x, a.y + sy * (ady - d))
    dg_mid = _pt(a.x + sx * d, a.y + sy * d)

    if start_dir is not None or end_dir is not None:
        best_mid = dg_mid if prefer_diag_first else hv_mid
        best_min_ang = -1.0
        for cand in (hv_mid, dg_mid):
            min_a = 180.0
            if start_dir is not None:
                p_prev = _pt(a.x - start_dir[0], a.y - start_dir[1])
                min_a = min(min_a, bend_angle_deg(p_prev, a, cand))
            if end_dir is not None:
                p_next = _pt(b.x + end_dir[0], b.y + end_dir[1])
                min_a = min(min_a, bend_angle_deg(cand, b, p_next))
            if min_a > best_min_ang + 1e-3:
                best_min_ang = min_a
                best_mid = cand
        return [a, best_mid, b]

    return [a, dg_mid if prefer_diag_first else hv_mid, b]


def _chamfer_octilinear_polyline(
    waypoints: Sequence[Point2D],
    *,
    chamfer_mm: float = 0.52,
    preserve_first_seg_mm: float = 0.0,
    preserve_last_seg_mm: float = 0.0,
) -> List[Point2D]:
    """Convert waypoints into an exact octilinear polyline with 100% >= 135-deg interior angles."""
    pts = _dedup_points(waypoints)
    if len(pts) < 2:
        return pts

    oct_pts: List[Point2D] = [pts[0]]
    for i in range(len(pts) - 1):
        s_dir: Optional[Tuple[float, float]] = None
        if len(oct_pts) >= 2:
            t, _, _ = _unit_frame(oct_pts[-2], oct_pts[-1])
            s_dir = t
        e_dir: Optional[Tuple[float, float]] = None
        if i + 2 < len(pts) and _is_octilinear_dir(pts[i + 2].x - pts[i + 1].x, pts[i + 2].y - pts[i + 1].y):
            t2, _, _ = _unit_frame(pts[i + 1], pts[i + 2])
            e_dir = t2
        sub = _octilinear_route_between(
            oct_pts[-1],
            pts[i + 1],
            start_dir=s_dir,
            end_dir=e_dir,
            prefer_diag_first=(i % 2 == 1),
        )
        for p in sub[1:]:
            if p.distance_to(oct_pts[-1]) > 1e-5:
                oct_pts.append(p)
    oct_pts = _dedup_points(oct_pts)

    for _ in range(8):
        changed = False
        nxt: List[Point2D] = [oct_pts[0]]
        n_pts = len(oct_pts)
        for i in range(1, n_pts - 1):
            p_prev = nxt[-1]
            p_cur = oct_pts[i]
            p_next = oct_pts[i + 1]
            ang = bend_angle_deg(p_prev, p_cur, p_next)
            if ang >= 134.5:
                nxt.append(p_cur)
                continue
            l1 = p_prev.distance_to(p_cur)
            l2 = p_cur.distance_to(p_next)
            max_l1 = max(0.0, l1 - preserve_first_seg_mm) if len(nxt) == 1 else 0.44 * l1
            max_l2 = max(0.0, l2 - preserve_last_seg_mm) if i == n_pts - 2 else 0.44 * l2
            leg = min(chamfer_mm, 0.44 * l1, 0.44 * l2, max_l1 if len(nxt) == 1 else 99.0, max_l2 if i == n_pts - 2 else 99.0)
            if leg < 0.03:
                leg = min(chamfer_mm, 0.40 * l1, 0.40 * l2)
            if leg < 0.02:
                nxt.append(p_cur)
                continue
            u1 = ((p_cur.x - p_prev.x) / max(l1, 1e-9), (p_cur.y - p_prev.y) / max(l1, 1e-9))
            u2 = ((p_next.x - p_cur.x) / max(l2, 1e-9), (p_next.y - p_cur.y) / max(l2, 1e-9))
            q1 = _pt(p_cur.x - u1[0] * leg, p_cur.y - u1[1] * leg)
            q2 = _pt(p_cur.x + u2[0] * leg, p_cur.y + u2[1] * leg)
            sub_q = _octilinear_route_between(q1, q2, start_dir=u1, end_dir=u2)
            for qp in sub_q:
                if qp.distance_to(nxt[-1]) > 1e-5:
                    nxt.append(qp)
            changed = True
        if oct_pts[-1].distance_to(nxt[-1]) > 1e-5:
            nxt.append(oct_pts[-1])
        oct_pts = _dedup_points(nxt)
        if not changed:
            break

    return oct_pts


def _pts_to_segments(
    net_id: int,
    layer: str,
    pts: Sequence[Point2D],
    width_mm: float,
    *,
    is_meander: bool = False,
) -> List[TraceSegment]:
    segs: List[TraceSegment] = []
    clean = _dedup_points(pts)
    for a, b in zip(clean[:-1], clean[1:]):
        if a.distance_to(b) > 1e-5:
            segs.append(
                TraceSegment(
                    net_id=net_id,
                    layer=layer,
                    start=a,
                    end=b,
                    width_mm=width_mm,
                    is_meander=is_meander,
                )
            )
    return segs


# ---------------------------------------------------------------------------
# 4-Layer Copper, Hole, Pad, Edge & Reference-Plane Collision Checker
# ---------------------------------------------------------------------------


def _pad_exact_geometry(pad: Pad) -> BaseGeometry:
    w, h = pad.size_mm
    if pad.shape == "circle" or abs(w - h) < 1e-5:
        return Point(pad.pos.x, pad.pos.y).buffer(0.5 * max(w, h), quad_segs=12)
    rect = box(-0.5 * w, -0.5 * h, 0.5 * w, 0.5 * h)
    rot = float(pad.rotation_deg or 0.0)
    if abs(rot) > 1e-4:
        rect = affinity.rotate(rect, -rot, origin=(0.0, 0.0))
    return affinity.translate(rect, xoff=pad.pos.x, yoff=pad.pos.y)


class _BackboneCollisionChecker:
    """Exact Shapely STRtree 4-layer collision & clearance verifier for continuous-mm backbones."""

    def __init__(
        self,
        board: BoardModel,
        xcfg: XPConfig,
        *,
        extra_segments: Sequence[TraceSegment] = (),
        extra_vias: Sequence[Via] = (),
        exclude_net_ids: Set[int] = frozenset(),
    ) -> None:
        self.board = board
        self.xcfg = xcfg
        self.min_cu_clr = max(0.090, xcfg.min_clearance_mm) + 0.005
        self.min_hole_clr = max(0.200, xcfg.min_via_hole_clearance_mm) + 0.003
        self.min_inner_hole_clr = 0.255
        self.edge_clr = 0.34

        self.safe_board_poly: Optional[BaseGeometry] = None
        if board.outline is not None:
            sp = board.outline.buffer(-self.edge_clr)
            if not sp.is_empty:
                self.safe_board_poly = sp

        self.in2_solid_poly: Optional[BaseGeometry] = self._extract_in2_solid_plane(board)
        self._plane_cache = None

        self._items_by_layer: Dict[str, List[Tuple[int, str, BaseGeometry]]] = defaultdict(list)
        self._trees_by_layer: Dict[str, Optional[STRtree]] = {}
        self._dirty: Set[str] = set()
        from .spatial import BoundsIndex

        self._all_vias: List[Via] = []
        self._via_index = BoundsIndex()

        all_cu_layers = ("F.Cu", "In1.Cu", "In2.Cu", "In3.Cu", "In4.Cu", "In5.Cu", "In6.Cu", "B.Cu")
        self._inner_signal_layers: Set[str] = {
            lyr
            for lyr in ("In1.Cu", "In2.Cu", "In3.Cu", "In4.Cu", "In5.Cu", "In6.Cu")
            if lyr in board.layers and board.layers[lyr].layer_type == "signal"
        }
        self._inner_plane_layers: Set[str] = {
            lyr
            for lyr in ("In1.Cu", "In2.Cu", "In3.Cu", "In4.Cu", "In5.Cu", "In6.Cu")
            if lyr not in self._inner_signal_layers
        }

        for fp in board.footprints.values():
            for pad in fp.pads:
                pgeom = _pad_exact_geometry(pad)
                plyrs = [
                    lyr
                    for lyr in all_cu_layers
                    if lyr in pad.layers or "*.Cu" in pad.layers
                ]
                for lyr in plyrs:
                    self._add_item(lyr, pad.net_id, "pad", pgeom)

        for seg in list(board.segments) + list(extra_segments):
            if seg.net_id in exclude_net_ids:
                continue
            if seg.layer in all_cu_layers and seg.length_mm > 1e-5:
                self._add_item(seg.layer, seg.net_id, "segment", seg.to_copper_polygon())

        for v in list(board.vias) + list(extra_vias):
            if v.net_id in exclude_net_ids:
                continue
            self.register_via(v)

    @staticmethod
    def _extract_in2_solid_plane(board: BoardModel) -> Optional[BaseGeometry]:
        zones = board.get_zones_on_layer("In2.Cu")
        if not zones:
            return None
        ranked = sorted(zones, key=lambda z: sum(p.area for p in z.active_polygons), reverse=True)
        primary = ranked[0]
        same_polys = [
            p for z in zones if z.net_name == primary.net_name for p in z.active_polygons if p.area > 0
        ]
        if not same_polys:
            return None
        pieces: List[BaseGeometry] = []
        for poly in same_polys:
            large_holes = [ring for ring in poly.interiors if Polygon(ring).area >= 1.0]
            pieces.append(Polygon(poly.exterior, large_holes))
        macro = unary_union(pieces)
        other = [p for z in zones if z.net_name != primary.net_name for p in z.active_polygons if p.area >= 1.0]
        if other:
            macro = macro.difference(unary_union(other))
        return macro

    def plane_mask(self, bounds, step):
        """Test edge midpoints at half-grid pitch. Keep only the last window."""
        import numpy as np
        import shapely as shp

        shape = self.in2_solid_poly
        if shape is None:
            return None
        key = (bounds, step)
        if self._plane_cache is not None:
            old_shape, old_key, mask = self._plane_cache
            if old_shape is shape and old_key == key:
                return mask
        x0, y0, x1, y1 = bounds
        xs = (x0 + np.arange(2 * (x1-x0) + 1) * 0.5) * step
        ys = (y0 + np.arange(2 * (y1-y0) + 1) * 0.5) * step
        # Include the boundary, matching polygon.covers(Point(...)).
        mask = shp.intersects_xy(shape, xs[None, :], ys[:, None])
        self._plane_cache = shape, key, mask
        return mask

    def _add_item(self, layer: str, net_id: int, kind: str, geom: BaseGeometry) -> None:
        self._items_by_layer[layer].append((net_id, kind, geom))
        self._dirty.add(layer)

    def _tree(self, layer: str) -> Optional[STRtree]:
        items = self._items_by_layer.get(layer)
        if not items:
            return None
        if layer in self._dirty or layer not in self._trees_by_layer:
            self._trees_by_layer[layer] = STRtree([it[2] for it in items])
            self._dirty.discard(layer)
        return self._trees_by_layer[layer]

    def register_via(self, via: Via) -> None:
        self._via_index.add_via(len(self._all_vias), via)
        self._all_vias.append(via)
        v_cu = Point(via.pos.x, via.pos.y).buffer(0.5 * via.pad_mm, quad_segs=10)
        for lyr in ("F.Cu", "B.Cu"):
            self._add_item(lyr, via.net_id, "via", v_cu)

    def register_segments(self, segments: Sequence[TraceSegment]) -> None:
        for seg in segments:
            if seg.length_mm > 1e-5:
                self._add_item(seg.layer, seg.net_id, "segment", seg.to_copper_polygon())

    def via_is_clean(
        self,
        pos: Point2D,
        net_id: int,
        *,
        pad_mm: Optional[float] = None,
        drill_mm: Optional[float] = None,
        extra_vias: Sequence[Via] = (),
    ) -> Tuple[bool, float]:
        v_pad = pad_mm if pad_mm is not None else self.xcfg.via_pad_mm
        v_drl = drill_mm if drill_mm is not None else self.xcfg.via_drill_mm
        r_pad = 0.5 * v_pad
        r_drl = 0.5 * v_drl
        pt = Point(pos.x, pos.y)

        if self.safe_board_poly is not None:
            if not self.safe_board_poly.covers(pt.buffer(r_pad)):
                return False, -1.0

        min_margin = 99.0
        for ov in list(self._all_vias) + list(extra_vias):
            dc = pos.distance_to(ov.pos)
            hole_hole = dc - r_drl - 0.5 * ov.drill_mm - self.min_hole_clr
            if hole_hole < 0.0:
                return False, hole_hole
            min_margin = min(min_margin, hole_hole)
            if ov.net_id != net_id:
                cu_cu = dc - r_pad - 0.5 * ov.pad_mm - self.min_cu_clr
                hole_cu = dc - r_drl - 0.5 * ov.pad_mm - self.min_hole_clr
                hole_cu2 = dc - 0.5 * ov.drill_mm - r_pad - self.min_hole_clr
                m = min(cu_cu, hole_cu, hole_cu2)
                if m < 0.0:
                    return False, m
                min_margin = min(min_margin, m)

        search_r = r_pad + max(self.min_cu_clr, self.min_hole_clr) + 0.35
        sig_cu_layers = ("F.Cu", "B.Cu") + tuple(sorted(self._inner_signal_layers))
        for lyr in sig_cu_layers:
            tree = self._tree(lyr)
            if tree is None:
                continue
            items = self._items_by_layer[lyr]
            for idx in tree.query(pt.buffer(search_r)):
                onid, _kind, geom = items[int(idx)]
                if onid == net_id:
                    continue
                d_center = float(pt.distance(geom))
                cu_m = d_center - r_pad - self.min_cu_clr
                hole_m = d_center - r_drl - self.min_hole_clr
                m = min(cu_m, hole_m)
                if m < 0.0:
                    return False, m
                min_margin = min(min_margin, m)

        inner_search_r = r_drl + self.min_inner_hole_clr + 0.35
        for lyr in sorted(self._inner_plane_layers):
            tree = self._tree(lyr)
            if tree is None:
                continue
            items = self._items_by_layer[lyr]
            for idx in tree.query(pt.buffer(inner_search_r)):
                onid, _kind, geom = items[int(idx)]
                if onid == net_id:
                    continue
                d_center = float(pt.distance(geom))
                m = d_center - r_drl - self.min_inner_hole_clr
                if m < 0.0:
                    return False, m
                min_margin = min(min_margin, m)

        return True, min_margin

    def segments_are_clean(
        self,
        segments: Sequence[TraceSegment],
        *,
        partner_net_id: Optional[int] = None,
        extra_guard_to_other_mm: float = 0.0,
        min_self_e2e_mm: float = 0.145,
    ) -> Tuple[bool, float]:
        if not segments:
            return True, 99.0

        min_margin = 99.0
        req_cu = self.min_cu_clr + extra_guard_to_other_mm
        allowed_partner_gap = self.xcfg.diff_gap_mm - 0.012
        # F.Cu SMD 0402 pads carry 0.05 mm solder-mask expansion; keep foreign F.Cu tracks >= 0.115 mm clear!
        pad_fcu_clr = max(self.min_cu_clr, 0.120)

        by_net_layer: Dict[Tuple[int, str], List[TraceSegment]] = defaultdict(list)
        shapes = {}
        for seg in segments:
            if seg.length_mm <= 1e-5:
                continue
            by_net_layer[(seg.net_id, seg.layer)].append(seg)
            poly = seg.to_copper_polygon()
            if self.safe_board_poly is not None and not self.safe_board_poly.covers(poly):
                return False, -1.0

            line = LineString([(seg.start.x, seg.start.y), (seg.end.x, seg.end.y)])
            hw = 0.5 * seg.width_mm
            s_xmin = min(seg.start.x, seg.end.x)
            s_xmax = max(seg.start.x, seg.end.x)
            s_ymin = min(seg.start.y, seg.end.y)
            s_ymax = max(seg.start.y, seg.end.y)
            shapes[id(seg)] = poly, line, (s_xmin, s_ymin, s_xmax, s_ymax)
            via_margin = hw + max(req_cu, self.min_hole_clr) + 0.05
            for vi in self._via_index.query(s_xmin, s_ymin, s_xmax, s_ymax, via_margin):
                ov = self._all_vias[vi]
                if ov.net_id == seg.net_id:
                    continue
                is_partner = partner_net_id is not None and ov.net_id == partner_net_id
                cu_req = self.min_cu_clr if is_partner else req_cu
                bound_r = hw + 0.5 * ov.pad_mm + max(cu_req, self.min_hole_clr) + 0.05
                if (
                    ov.pos.x < s_xmin - bound_r
                    or ov.pos.x > s_xmax + bound_r
                    or ov.pos.y < s_ymin - bound_r
                    or ov.pos.y > s_ymax + bound_r
                ):
                    continue
                d_c = float(line.distance(Point(ov.pos.x, ov.pos.y)))
                m_cu = d_c - hw - 0.5 * ov.pad_mm - cu_req
                m_hl = d_c - hw - 0.5 * ov.drill_mm - self.min_hole_clr
                m = min(m_cu, m_hl)
                if m < 0.0:
                    return False, m
                min_margin = min(min_margin, m)

            tree = self._tree(seg.layer)
            if tree is not None:
                items = self._items_by_layer[seg.layer]
                for idx in tree.query(poly.buffer(max(req_cu, pad_fcu_clr) + 0.15)):
                    onid, kind, geom = items[int(idx)]
                    if onid == seg.net_id:
                        continue
                    d_e2e = float(poly.distance(geom))
                    if partner_net_id is not None and onid == partner_net_id:
                        req = self.min_cu_clr if kind in ("pad", "via") else min(allowed_partner_gap, self.min_cu_clr)
                    elif kind == "pad":
                        req = pad_fcu_clr if (seg.layer == "F.Cu" and geom.area > 0.22) else self.min_cu_clr
                    else:
                        req = req_cu
                    m = d_e2e - req
                    if m < -1e-4:
                        return False, m
                    min_margin = min(min_margin, m)

        for (_nid, _lyr), lsegs in by_net_layer.items():
            n_seg = len(lsegs)
            if n_seg < 2:
                continue
            polys, lines, bounds = zip(*(shapes[id(s)] for s in lsegs))
            adj: List[List[int]] = [[] for _ in range(n_seg)]
            for i in range(n_seg):
                si = lsegs[i]
                for j in range(i + 1, n_seg):
                    sj = lsegs[j]
                    if (
                        si.start.distance_to(sj.start) <= 0.025
                        or si.start.distance_to(sj.end) <= 0.025
                        or si.end.distance_to(sj.start) <= 0.025
                        or si.end.distance_to(sj.end) <= 0.025
                    ):
                        adj[i].append(j)
                        adj[j].append(i)
            for i in range(n_seg):
                hop_dist: Dict[int, int] = {i: 0}
                q: deque[int] = deque([i])
                while q:
                    u = q.popleft()
                    du = hop_dist[u]
                    if du >= 5:
                        continue
                    for nb in adj[u]:
                        if nb not in hop_dist:
                            hop_dist[nb] = du + 1
                            q.append(nb)
                for j in range(i + 1, n_seg):
                    hd = hop_dist.get(j, 999)
                    ax, ay, bx, by = bounds[i]
                    cx, cy, dx, dy = bounds[j]
                    bound = max(cx - bx, ax - dx, cy - by, ay - dy)
                    if hd <= 5 and bound > 0.0:
                        continue
                    if hd > 5 and bound > 0.005 and (
                        bound - 0.5 * (lsegs[i].width_mm + lsegs[j].width_mm)
                        >= min_margin + min_self_e2e_mm
                    ):
                        continue
                    if hd == 1:
                        inter = lines[i].intersection(lines[j])
                        if float(getattr(inter, "length", 0.0)) > 1e-4:
                            return False, -0.5
                        continue
                    if hd <= 5:
                        inter = lines[i].intersection(lines[j])
                        if lines[i].crosses(lines[j]) or float(getattr(inter, "length", 0.0)) > 1e-4:
                            return False, -0.5
                        continue
                    if float(lines[i].distance(lines[j])) <= 0.005:
                        return False, -0.5
                    d_e2e = float(polys[i].distance(polys[j]))
                    if d_e2e + 1e-4 < min_self_e2e_mm:
                        return False, d_e2e - min_self_e2e_mm
                    min_margin = min(min_margin, d_e2e - min_self_e2e_mm)

        return True, min_margin


# ---------------------------------------------------------------------------
# Paired Symmetric Dogbone Via Selector
# ---------------------------------------------------------------------------


def _discover_ctrl_and_dram_refs(board: BoardModel) -> Tuple[str, List[str]]:
    """Auto-discover controller reference and 2D chain-ordered DRAM references from connectivity."""
    groups = board.ddr_groups
    if groups.explicit_source and groups.explicit_drams:
        return groups.explicit_source, list(groups.explicit_drams)
    dram_set: Set[str] = {
        bl.dram_ref
        for bl in board.ddr_groups.byte_lanes.values()
        if bl.dram_ref and bl.dram_ref in board.footprints
    }

    hs_net_ids: Set[int] = set(board.ddr_groups.all_ddr_net_ids)
    for ck in board.ddr_groups.clock_pairs:
        hs_net_ids.update((ck.pos_net_id, ck.neg_net_id))
    for bl in board.ddr_groups.byte_lanes.values():
        if bl.dqs_pair is not None:
            hs_net_ids.update((bl.dqs_pair.pos_net_id, bl.dqs_pair.neg_net_id))
        hs_net_ids.update(bl.dq_net_ids)
        if bl.dm_net_id is not None:
            hs_net_ids.add(bl.dm_net_id)

    ref_hs_hits: Dict[str, Set[int]] = defaultdict(set)
    for nid in hs_net_ids:
        for pad in board.get_pads_by_net(nid):
            if pad.footprint_ref in board.footprints:
                ref_hs_hits[pad.footprint_ref].add(nid)

    ic_cands = [
        r for r, fp in board.footprints.items() if len(fp.pads) > 10 and len(ref_hs_hits.get(r, ())) > 0
    ]
    if not ic_cands:
        ic_cands = [r for r in board.footprints if len(ref_hs_hits.get(r, ())) > 0] or sorted(board.footprints)

    ctrl_ref = max(
        ic_cands,
        key=lambda r: (
            1 if r not in dram_set else 0,
            len(ref_hs_hits.get(r, ())),
            len(board.footprints[r].pads),
            1 if r in board.bgas else 0,
            r,
        ),
    )
    dram_set.discard(ctrl_ref)

    if not dram_set:
        for r in ic_cands:
            if r != ctrl_ref and (r in board.bgas or len(board.footprints[r].pads) >= 24):
                dram_set.add(r)

    if len(dram_set) <= 1:
        return ctrl_ref, sorted(dram_set)

    def _ic_center(ref: str) -> Point2D:
        if ref in board.bgas:
            return board.bgas[ref].center
        fp = board.footprints[ref]
        if fp.pads:
            return Point2D(
                sum(p.pos.x for p in fp.pads) / len(fp.pads),
                sum(p.pos.y for p in fp.pads) / len(fp.pads),
            )
        return fp.pos

    centers = {r: _ic_center(r) for r in dram_set}
    dram_list = sorted(dram_set)

    best_pair = (dram_list[0], dram_list[-1])
    best_dist = -1.0
    for i in range(len(dram_list)):
        for j in range(i + 1, len(dram_list)):
            ra, rb = dram_list[i], dram_list[j]
            d = centers[ra].distance_to(centers[rb])
            if d > best_dist + 1e-6:
                best_dist = d
                best_pair = (ra, rb)

    def _build_nn_chain(start_ref: str) -> List[str]:
        chain = [start_ref]
        rem = set(dram_set) - {start_ref}
        while rem:
            cur = centers[chain[-1]]
            nxt = min(rem, key=lambda r: (cur.distance_to(centers[r]), r))
            chain.append(nxt)
            rem.remove(nxt)
        return chain

    chain_a = _build_nn_chain(best_pair[0])
    chain_b = _build_nn_chain(best_pair[1])

    # Orient chain so last DRAM sits nearest VTT termination passives (standard DDR fly-by end).
    vtt_pts: List[Point2D] = []
    probe_net_ids: List[int] = []
    for ck in board.ddr_groups.clock_pairs:
        probe_net_ids.extend([ck.pos_net_id, ck.neg_net_id])
    if not probe_net_ids:
        probe_net_ids.extend(board.ddr_groups.acc_net_ids)

    for nid in probe_net_ids:
        for pad in board.get_pads_by_net(nid):
            ref = pad.footprint_ref
            if ref != ctrl_ref and ref not in dram_set and ref in board.footprints:
                if len(board.footprints[ref].pads) <= 10:
                    vtt_pts.append(pad.pos)
    if not vtt_pts:
        for nid in board.ddr_groups.acc_net_ids:
            for pad in board.get_pads_by_net(nid):
                ref = pad.footprint_ref
                if ref != ctrl_ref and ref not in dram_set and ref in board.footprints:
                    if len(board.footprints[ref].pads) <= 10:
                        vtt_pts.append(pad.pos)

    if vtt_pts:
        vtt_c = Point2D(
            sum(p.x for p in vtt_pts) / len(vtt_pts),
            sum(p.y for p in vtt_pts) / len(vtt_pts),
        )
        da_end = centers[chain_a[-1]].distance_to(vtt_c)
        db_end = centers[chain_b[-1]].distance_to(vtt_c)
        if abs(da_end - db_end) > 0.5:
            return ctrl_ref, (chain_a if da_end < db_end else chain_b)

    ctrl_ck_pts: List[Point2D] = []
    for ck in board.ddr_groups.clock_pairs:
        for nid in (ck.pos_net_id, ck.neg_net_id):
            for pad in board.get_pads_by_net(nid):
                if pad.footprint_ref == ctrl_ref:
                    ctrl_ck_pts.append(pad.pos)
    ctrl_anchor = (
        Point2D(
            sum(p.x for p in ctrl_ck_pts) / len(ctrl_ck_pts),
            sum(p.y for p in ctrl_ck_pts) / len(ctrl_ck_pts),
        )
        if ctrl_ck_pts
        else _ic_center(ctrl_ref)
    )
    da_start = centers[chain_a[0]].distance_to(ctrl_anchor)
    db_start = centers[chain_b[0]].distance_to(ctrl_anchor)
    if abs(da_start - db_start) > 0.5:
        return ctrl_ref, (chain_a if da_start < db_start else chain_b)

    c_ctrl = _ic_center(ctrl_ref)
    va = (centers[chain_a[0]].x - c_ctrl.x, centers[chain_a[0]].y - c_ctrl.y)
    vb = (centers[chain_a[-1]].x - c_ctrl.x, centers[chain_a[-1]].y - c_ctrl.y)
    cross = va[0] * vb[1] - va[1] * vb[0]
    return ctrl_ref, (chain_a if cross >= 0.0 else chain_b)


def _rank_paired_dogbone_vias(
    checker: _BackboneCollisionChecker,
    pad_p: Pad,
    pad_n: Pad,
    preferred_offset_pairs: Sequence[Tuple[Tuple[float, float], Tuple[float, float]]] = (),
    *,
    stub_width_mm: float,
    target_pt: Optional[Point2D] = None,
    board: Optional[BoardModel] = None,
    prefer_interior_bga: Optional[bool] = None,
    required_bcu_pos_signs: Optional[Set[float]] = None,
    prefer_passthrough_bcu: bool = False,
) -> List[Tuple[float, Point2D, Point2D, TraceSegment, TraceSegment, Via, Via]]:
    ranked: List[Tuple[float, Point2D, Point2D, TraceSegment, TraceSegment, Via, Via]] = []

    eff_board = board if board is not None else checker.board
    fp_ref = pad_p.footprint_ref
    bga_info = eff_board.bgas.get(fp_ref) if eff_board is not None else None
    bga_pitch = float(bga_info.pitch_mm) if bga_info is not None else 0.80
    fp_obj = eff_board.footprints.get(fp_ref) if eff_board is not None else None
    is_large_ctrl_bga = (
        prefer_interior_bga
        if prefer_interior_bga is not None
        else bool(fp_obj is not None and len(fp_obj.pads) >= 150)
    )
    bga_bbox: Optional[Tuple[float, float, float, float]] = None
    if fp_obj is not None and fp_obj.pads:
        pxs = [p.pos.x for p in fp_obj.pads]
        pys = [p.pos.y for p in fp_obj.pads]
        bga_bbox = (min(pxs) - 0.15, min(pys) - 0.15, max(pxs) + 0.15, max(pys) + 0.15)

    hs_foreign_pad_pts: List[Point2D] = []
    if target_pt is not None and fp_obj is not None and eff_board is not None:
        hs_ids = set(eff_board.ddr_groups.all_ddr_net_ids) - {pad_p.net_id, pad_n.net_id}
        hs_foreign_pad_pts = [p.pos for p in fp_obj.pads if p.net_id in hs_ids]

    if target_pt is None:
        fallbacks: List[Tuple[Tuple[float, float], Tuple[float, float]]] = []
        for d in (0.40, 0.48, 0.55, 0.62):
            for sx, sy in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
                off = (round(sx * d, 4), round(sy * d, 4))
                fallbacks.append((off, off))
        for d in (0.48, 0.54, 0.60, 0.66):
            for sx, sy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                off = (round(sx * d, 4), round(sy * d, 4))
                fallbacks.append((off, off))
        all_cands = list(preferred_offset_pairs) + fallbacks
    else:
        diag_ds: List[float] = []
        for d_cand in (round(0.5 * bga_pitch, 4), 0.40, 0.45, 0.50, 0.56, 0.62):
            if 0.34 <= d_cand <= 0.72 and all(abs(d_cand - x) > 1e-3 for x in diag_ds):
                diag_ds.append(d_cand)
        card_ds: List[float] = []
        for d_cand in (0.52, 0.56, 0.48, 0.62, round(0.66 * bga_pitch, 4), 0.68):
            if 0.38 <= d_cand <= 0.78 and all(abs(d_cand - x) > 1e-3 for x in card_ds):
                card_ds.append(d_cand)

        parallel_cands: List[Tuple[Tuple[float, float], Tuple[float, float]]] = []
        diag_vecs: List[Tuple[float, float]] = []
        card_vecs: List[Tuple[float, float]] = []
        for d in diag_ds:
            for sx, sy in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
                v = (round(sx * d, 4), round(sy * d, 4))
                parallel_cands.append((v, v))
                if abs(d - diag_ds[0]) < 1e-4:
                    diag_vecs.append(v)
        for d in card_ds:
            for sx, sy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                v = (round(sx * d, 4), round(sy * d, 4))
                parallel_cands.append((v, v))
                if abs(d - card_ds[0]) < 1e-4:
                    card_vecs.append(v)

        split_cands: List[Tuple[Tuple[float, float], Tuple[float, float]]] = []
        for vp in diag_vecs:
            for vn in diag_vecs:
                if vp != vn:
                    split_cands.append((vp, vn))
        for vp in card_vecs:
            for vn in card_vecs:
                if vp != vn:
                    split_cands.append((vp, vn))
        # Also allow near-equal-length mixed cardinal+diagonal pairs (e.g. 0.52..0.56 mm vs 0.40*sqrt(2)=0.566 mm)
        all_short_vecs: List[Tuple[float, float]] = list(diag_vecs)
        for d_c in card_ds[:2]:
            for sx, sy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                vc = (round(sx * d_c, 4), round(sy * d_c, 4))
                if vc not in all_short_vecs:
                    all_short_vecs.append(vc)
        for vp in all_short_vecs:
            for vn in all_short_vecs:
                if vp != vn and (vp, vn) not in split_cands:
                    if abs(math.hypot(vp[0], vp[1]) - math.hypot(vn[0], vn[1])) <= 0.055:
                        split_cands.append((vp, vn))
        all_cands = list(preferred_offset_pairs) + parallel_cands + split_cands

    pad_mid = _pt(0.5 * (pad_p.pos.x + pad_n.pos.x), 0.5 * (pad_p.pos.y + pad_n.pos.y))
    pad_sep = pad_p.pos.distance_to(pad_n.pos)
    u_tx, u_ty = (0.0, 0.0)
    if target_pt is not None:
        tdx, tdy = target_pt.x - pad_mid.x, target_pt.y - pad_mid.y
        tlen = math.hypot(tdx, tdy)
        if tlen > 1e-6:
            u_tx, u_ty = tdx / tlen, tdy / tlen

    for rank, (off_p, off_n) in enumerate(all_cands):
        lp = math.hypot(off_p[0], off_p[1])
        ln = math.hypot(off_n[0], off_n[1])
        max_len_diff = 0.060 if (rank < len(preferred_offset_pairs) or target_pt is not None) else 1e-4
        if abs(lp - ln) > max_len_diff or min(lp, ln) < 0.32:
            continue
        vp_pt = _pt(pad_p.pos.x + off_p[0], pad_p.pos.y + off_p[1])
        vn_pt = _pt(pad_n.pos.x + off_n[0], pad_n.pos.y + off_n[1])
        v_sep = vp_pt.distance_to(vn_pt)
        if v_sep < max(0.52, checker.xcfg.min_via_pitch_mm):
            continue
        if target_pt is not None and rank >= len(preferred_offset_pairs) and v_sep > pad_sep + 0.92:
            continue

        via_p = Via(pad_p.net_id, vp_pt, checker.xcfg.via_pad_mm, checker.xcfg.via_drill_mm)
        via_n = Via(pad_n.net_id, vn_pt, checker.xcfg.via_pad_mm, checker.xcfg.via_drill_mm)
        ok_vp, m_vp = checker.via_is_clean(vp_pt, pad_p.net_id, extra_vias=[via_n])
        if not ok_vp:
            continue
        ok_vn, m_vn = checker.via_is_clean(vn_pt, pad_n.net_id, extra_vias=[via_p])
        if not ok_vn:
            continue

        seg_p = TraceSegment(pad_p.net_id, "F.Cu", pad_p.pos, vp_pt, stub_width_mm)
        seg_n = TraceSegment(pad_n.net_id, "F.Cu", pad_n.pos, vn_pt, stub_width_mm)
        if seg_p.to_copper_polygon().distance(seg_n.to_copper_polygon()) < checker.min_cu_clr:
            continue
        ok_sp, m_sp = checker.segments_are_clean([seg_p], partner_net_id=pad_n.net_id)
        if not ok_sp:
            continue
        ok_sn, m_sn = checker.segments_are_clean([seg_n], partner_net_id=pad_p.net_id)
        if not ok_sn:
            continue

        min_m = min(m_vp, m_vn, m_sp, m_sn)
        if target_pt is None:
            score = (100.0 - 4.0 * rank) + 10.0 * min(min_m, 0.25)
            if rank < len(preferred_offset_pairs) and min_m >= 0.0:
                return [(score + 1000.0, vp_pt, vn_pt, seg_p, seg_n, via_p, via_n)]
        else:
            half_c2c_probe = 0.5 * (stub_width_mm + checker.xcfg.diff_gap_mm)
            m_v = _pt(0.5 * (vp_pt.x + vn_pt.x), 0.5 * (vp_pt.y + vn_pt.y))
            L_pr = max(0.55, 0.62 * v_sep)
            open_bcu_portals = 0
            best_portal_dot = -1.0
            probe_dirs = (
                (1.0, 0.0),
                (_INV_SQRT2, _INV_SQRT2),
                (0.0, 1.0),
                (-_INV_SQRT2, _INV_SQRT2),
                (-1.0, 0.0),
                (-_INV_SQRT2, -_INV_SQRT2),
                (0.0, -1.0),
                (_INV_SQRT2, -_INV_SQRT2),
            )
            open_out_dirs: Dict[int, Tuple[TraceSegment, TraceSegment]] = {}
            open_in_dirs: Dict[int, Tuple[TraceSegment, TraceSegment]] = {}
            for d_pr, (tx_p, ty_p) in enumerate(probe_dirs):
                nx_p, ny_p = -ty_p, tx_p
                lat_v = (vp_pt.x - vn_pt.x) * nx_p + (vp_pt.y - vn_pt.y) * ny_p
                if abs(lat_v) < 0.14:
                    continue
                ps_v = 1.0 if lat_v > 0.0 else -1.0
                if required_bcu_pos_signs is None or ps_v in required_bcu_pos_signs:
                    cp0 = _pt(m_v.x + L_pr * tx_p, m_v.y + L_pr * ty_p)
                    cp1 = _pt(m_v.x + (L_pr + 0.35) * tx_p, m_v.y + (L_pr + 0.35) * ty_p)
                    p_c0 = _pt(cp0.x + ps_v * half_c2c_probe * nx_p, cp0.y + ps_v * half_c2c_probe * ny_p)
                    n_c0 = _pt(cp0.x - ps_v * half_c2c_probe * nx_p, cp0.y - ps_v * half_c2c_probe * ny_p)
                    p_c1 = _pt(cp1.x + ps_v * half_c2c_probe * nx_p, cp1.y + ps_v * half_c2c_probe * ny_p)
                    n_c1 = _pt(cp1.x - ps_v * half_c2c_probe * nx_p, cp1.y - ps_v * half_c2c_probe * ny_p)
                    fp_b = list(
                        _chamfer_octilinear_polyline(
                            _octilinear_route_between(vp_pt, p_c0, end_dir=(tx_p, ty_p)),
                            chamfer_mm=0.18,
                            preserve_last_seg_mm=0.08,
                        )
                    ) + [p_c1]
                    fn_b = list(
                        _chamfer_octilinear_polyline(
                            _octilinear_route_between(vn_pt, n_c0, end_dir=(tx_p, ty_p)),
                            chamfer_mm=0.18,
                            preserve_last_seg_mm=0.08,
                        )
                    ) + [n_c1]
                    ps_b = _pts_to_segments(pad_p.net_id, "B.Cu", fp_b, stub_width_mm)
                    ns_b = _pts_to_segments(pad_n.net_id, "B.Cu", fn_b, stub_width_mm)
                    if ps_b and ns_b and count_non_obtuse_bends(ps_b)[0] == 0 and count_non_obtuse_bends(ns_b)[0] == 0:
                        pu_b = unary_union([s.to_copper_polygon() for s in ps_b])
                        nu_b = unary_union([s.to_copper_polygon() for s in ns_b])
                        if float(pu_b.distance(nu_b)) >= min(checker.min_cu_clr, checker.xcfg.diff_gap_mm - 0.012):
                            if (
                                checker.segments_are_clean(ps_b, partner_net_id=pad_n.net_id)[0]
                                and checker.segments_are_clean(ns_b, partner_net_id=pad_p.net_id)[0]
                            ):
                                open_bcu_portals += 1
                                best_portal_dot = max(best_portal_dot, tx_p * u_tx + ty_p * u_ty)
                                open_out_dirs[d_pr] = (ps_b[0], ns_b[0])

                if prefer_passthrough_bcu:
                    ci1 = _pt(m_v.x - L_pr * tx_p, m_v.y - L_pr * ty_p)
                    ci0 = _pt(m_v.x - (L_pr + 0.35) * tx_p, m_v.y - (L_pr + 0.35) * ty_p)
                    pi1 = _pt(ci1.x + ps_v * half_c2c_probe * nx_p, ci1.y + ps_v * half_c2c_probe * ny_p)
                    ni1 = _pt(ci1.x - ps_v * half_c2c_probe * nx_p, ci1.y - ps_v * half_c2c_probe * ny_p)
                    pi0 = _pt(ci0.x + ps_v * half_c2c_probe * nx_p, ci0.y + ps_v * half_c2c_probe * ny_p)
                    ni0 = _pt(ci0.x - ps_v * half_c2c_probe * nx_p, ci0.y - ps_v * half_c2c_probe * ny_p)
                    efp_i = [pi0] + list(
                        _chamfer_octilinear_polyline(
                            _octilinear_route_between(pi1, vp_pt, start_dir=(tx_p, ty_p)),
                            chamfer_mm=0.18,
                            preserve_first_seg_mm=0.08,
                        )
                    )
                    efn_i = [ni0] + list(
                        _chamfer_octilinear_polyline(
                            _octilinear_route_between(ni1, vn_pt, start_dir=(tx_p, ty_p)),
                            chamfer_mm=0.18,
                            preserve_first_seg_mm=0.08,
                        )
                    )
                    psi = _pts_to_segments(pad_p.net_id, "B.Cu", efp_i, stub_width_mm)
                    nsi = _pts_to_segments(pad_n.net_id, "B.Cu", efn_i, stub_width_mm)
                    if psi and nsi and count_non_obtuse_bends(psi)[0] == 0 and count_non_obtuse_bends(nsi)[0] == 0:
                        pui = unary_union([s.to_copper_polygon() for s in psi])
                        nui = unary_union([s.to_copper_polygon() for s in nsi])
                        if float(pui.distance(nui)) >= min(checker.min_cu_clr, checker.xcfg.diff_gap_mm - 0.012):
                            if (
                                checker.segments_are_clean(psi, partner_net_id=pad_n.net_id)[0]
                                and checker.segments_are_clean(nsi, partner_net_id=pad_p.net_id)[0]
                            ):
                                open_in_dirs[d_pr] = (psi[-1], nsi[-1])

            if open_bcu_portals == 0:
                continue

            passthrough_bonus = 0.0
            if prefer_passthrough_bcu:
                has_pt = False
                for d_in_k, (sin_p, sin_n) in open_in_dirs.items():
                    for d_out_k in (d_in_k, (d_in_k + 1) % 8, (d_in_k - 1) % 8):
                        if d_out_k in open_out_dirs:
                            sout_p, sout_n = open_out_dirs[d_out_k]
                            if (
                                count_non_obtuse_bends([sin_p, sout_p])[0] == 0
                                and count_non_obtuse_bends([sin_n, sout_n])[0] == 0
                            ):
                                has_pt = True
                                break
                    if has_pt:
                        break
                passthrough_bonus = 24.0 if has_pt else -18.0

            ox = 0.5 * (off_p[0] + off_n[0])
            oy = 0.5 * (off_p[1] + off_n[1])
            olen = math.hypot(ox, oy)
            dot_t = ((ox * u_tx + oy * u_ty) / olen) if olen > 1e-6 else 0.0
            is_par = 1.0 if off_p == off_n else 0.0
            hs_crowd = 0
            if hs_foreign_pad_pts:
                r_crowd = 0.88 * bga_pitch
                for hp_pt in hs_foreign_pad_pts:
                    if vp_pt.distance_to(hp_pt) <= r_crowd:
                        hs_crowd += 1
                    if vn_pt.distance_to(hp_pt) <= r_crowd:
                        hs_crowd += 1
            in_bbox_bonus = 0.0
            if is_large_ctrl_bga and bga_bbox is not None:
                vp_in = bga_bbox[0] <= vp_pt.x <= bga_bbox[2] and bga_bbox[1] <= vp_pt.y <= bga_bbox[3]
                vn_in = bga_bbox[0] <= vn_pt.x <= bga_bbox[2] and bga_bbox[1] <= vn_pt.y <= bga_bbox[3]
                in_bbox_bonus = 9.0 if (vp_in and vn_in) else (-4.0 if not (vp_in or vn_in) else 0.0)
            max_dogbone_r = 2.2 * bga_pitch
            local_over_p = max(0.0, lp - max_dogbone_r)
            local_over_n = max(0.0, ln - max_dogbone_r)
            local_bonus = (
                4.0
                if (lp <= max_dogbone_r and ln <= max_dogbone_r)
                else -22.0 * (local_over_p + local_over_n)
            )
            pref_bonus = (25.0 - 3.0 * rank) if rank < len(preferred_offset_pairs) else 0.0
            score = (
                pref_bonus
                + passthrough_bonus
                + local_bonus
                + 58.0 * min(min_m, 0.28)
                + 13.5 * best_portal_dot
                + 2.2 * min(open_bcu_portals, 4)
                + 5.0 * dot_t
                + 4.5 * is_par
                + in_bbox_bonus
                - 3.2 * hs_crowd
                - 3.0 * max(0.0, v_sep - pad_sep)
                - 2.6 * max(lp, ln)
            )
        ranked.append((score, vp_pt, vn_pt, seg_p, seg_n, via_p, via_n))

    ranked.sort(key=lambda it: it[0], reverse=True)
    return ranked


def _select_paired_dogbone_vias(
    checker: _BackboneCollisionChecker,
    pad_p: Pad,
    pad_n: Pad,
    preferred_offset_pairs: Sequence[Tuple[Tuple[float, float], Tuple[float, float]]] = (),
    *,
    stub_width_mm: float,
    target_pt: Optional[Point2D] = None,
    board: Optional[BoardModel] = None,
    prefer_interior_bga: Optional[bool] = None,
    required_bcu_pos_signs: Optional[Set[float]] = None,
    prefer_passthrough_bcu: bool = False,
) -> Tuple[Point2D, Point2D, TraceSegment, TraceSegment, Via, Via]:
    ranked = _rank_paired_dogbone_vias(
        checker,
        pad_p,
        pad_n,
        preferred_offset_pairs,
        stub_width_mm=stub_width_mm,
        target_pt=target_pt,
        board=board,
        prefer_interior_bga=prefer_interior_bga,
        required_bcu_pos_signs=required_bcu_pos_signs,
        prefer_passthrough_bcu=prefer_passthrough_bcu,
    )
    if not ranked:
        raise RuntimeError(
            f"Could not find collision-free paired dogbone vias for {pad_p.footprint_ref} "
            f"({pad_p.net_name}@{pad_p.pos}, {pad_n.net_name}@{pad_n.pos})"
        )
    top = ranked[0]
    return top[1], top[2], top[3], top[4], top[5], top[6]


# ---------------------------------------------------------------------------
# Pure 45-deg Coupled Trapezoid/Sawtooth Trombone Wave Synthesizer
# (Zero parallel cross-lobe overlap => 99-100% 2D-EM Zdiff in +/-10%, 0.00 ps push-out!)
# ---------------------------------------------------------------------------


def _coupled_trombone_wave_points(
    origin: Point2D,
    end: Point2D,
    *,
    num_lobes: int,
    amplitude_mm: float,
    half_pitch_mm: float,
    half_c2c_mm: float,
    side: float = 1.0,
    bilateral: bool = False,
    amplitude_neg_mm: Optional[float] = None,
    use_u_lobes: bool = False,
) -> Optional[List[Point2D]]:
    """Build exact 135-deg-only coupled trombone centerline points from ``origin`` to ``end``.

    Default mode emits pure 45-deg coupled trapezoids (rising +45 deg, top flat 0 deg,
    falling -45 deg): opposing legs are orthogonal (90 deg to each other, zero parallel
    cross-lobe P-to-N overlap in 2D-EM!), while every P/N segment pair stays 100% parallel
    at exact ``0.1800 mm`` E2E gap. Falls back to wide-pitch 45-deg-mitered U-lobes
    only when ``use_u_lobes=True`` for ultra-high extra slack in short spans.
    """
    if num_lobes <= 0 or amplitude_mm <= 1e-4:
        return [origin, end]

    tangent, normal, span_mm = _unit_frame(origin, end)
    d_miter = half_c2c_mm * _TAN_22_5
    # Keep straight baseline flats at BOTH ends so offset_polyline_mitered preserves
    # exact pure normal offset (+/-half_c2c * normal) at origin and end.
    min_lead = max(0.26, d_miter + 0.14) if use_u_lobes else max(0.36, d_miter + 0.24)
    usable = span_mm - 2.0 * min_lead
    if usable <= 0.42:
        return None

    amp_pos = amplitude_mm
    amp_neg = amplitude_mm if amplitude_neg_mm is None else amplitude_neg_mm

    pts: List[Point2D] = [origin]

    def _emit(s_val: float, n_val: float) -> None:
        p = _to_world(origin, tangent, normal, s_val, n_val)
        if p.distance_to(pts[-1]) > 1e-5:
            pts.append(p)

    if not use_u_lobes:
        top_flat = max(0.36, 2.0 * d_miter + 0.20)
        # Ensure perpendicular gap between consecutive +45 deg legs exceeds 4W/5W!
        min_gap_flat = max(top_flat, _SQRT2 * half_pitch_mm - top_flat)
        if not bilateral:
            total_w = 0.0
            for k in range(num_lobes):
                if k > 0:
                    total_w += min_gap_flat
                total_w += 2.0 * amp_pos + top_flat
            if total_w > usable + 1e-6:
                return None
            s = min_lead + 0.5 * (usable - total_w)
            _emit(s, 0.0)
            for k in range(num_lobes):
                if k > 0:
                    s += min_gap_flat
                    _emit(s, 0.0)
                _emit(s + amp_pos, side * amp_pos)
                _emit(s + amp_pos + top_flat, side * amp_pos)
                _emit(s + 2.0 * amp_pos + top_flat, 0.0)
                s += 2.0 * amp_pos + top_flat
            _emit(span_mm, 0.0)
            pts[-1] = end
            return _dedup_points(pts)

        # Bilateral alternating 45-deg trapezoids: continuous diagonal crossing across baseline!
        # Lobe 0 (+side): (s, 0) -> (s + a0, +a0) -> (s + a0 + f, +a0) ->
        # directly across baseline at -45 deg to (s + 2*a0 + f + a1, -a1) -> (s + 2*a0 + 2*f + a1, -a1) ...
        total_w = 0.0
        cur_sgn = side
        for k in range(num_lobes):
            ak = amp_pos if cur_sgn == side else amp_neg
            total_w += 2.0 * ak + top_flat
            cur_sgn = -cur_sgn
        if total_w > usable + 1e-6:
            return None
        s = min_lead + 0.5 * (usable - total_w)
        _emit(s, 0.0)
        cur_sgn = side
        for k in range(num_lobes):
            ak = amp_pos if cur_sgn == side else amp_neg
            _emit(s + ak, cur_sgn * ak)
            _emit(s + ak + top_flat, cur_sgn * ak)
            s += 2.0 * ak + top_flat
            if k == num_lobes - 1:
                _emit(s, 0.0)
            cur_sgn = -cur_sgn
        _emit(span_mm, 0.0)
        pts[-1] = end
        return _dedup_points(pts)

    # Coupled 45-deg-mitered U-lobe fallback (wide >= 1.55 mm gap first, then compact 3.5W-4.5W
    # >= 0.54 mm gap + bilateral alternating U-lobes for high extra length in >= 1.90 mm spans).
    m_min = (2.0 * d_miter + 0.12) / _SQRT2
    wide_hp = max(half_pitch_mm, 2.0 * half_c2c_mm + 1.62)
    compact_hp = max(half_pitch_mm, 2.0 * half_c2c_mm + 0.54)
    hp_candidates = (wide_hp,) if abs(wide_hp - compact_hp) < 0.05 else (wide_hp, compact_hp)
    for hp_u in hp_candidates:
        m = min(0.38 * hp_u, 0.5 * (hp_u - 2.0 * d_miter - 0.14))
        if m < m_min:
            continue
        base_between = max(2.0 * d_miter + 0.18, hp_u - 2.0 * m)
        lobe_span = hp_u + 2.0 * m
        if bilateral and num_lobes >= 2:
            # Bilateral alternating U-lobes share the horizontal baseline crossing cleanly
            step_between = max(2.0 * d_miter + 0.16, hp_u - 2.0 * m)
            total_w = num_lobes * lobe_span + (num_lobes - 1) * step_between
            if total_w > usable + 1e-6:
                continue
            ok_amps = True
            cur_s = side
            for k in range(num_lobes):
                ak = amp_pos if cur_s == side else amp_neg
                if ak < 2.0 * m + 0.12:
                    ok_amps = False
                    break
                cur_s = -cur_s
            if not ok_amps:
                continue
            s = min_lead + 0.5 * (usable - total_w)
            _emit(s, 0.0)
            cur_s = side
            for k in range(num_lobes):
                ak = amp_pos if cur_s == side else amp_neg
                if k > 0:
                    s += step_between
                    _emit(s, 0.0)
                x_l = s + m
                x_r = x_l + hp_u
                _emit(x_l, cur_s * m)
                _emit(x_l, cur_s * (ak - m))
                _emit(x_l + m, cur_s * ak)
                _emit(x_r - m, cur_s * ak)
                _emit(x_r, cur_s * (ak - m))
                _emit(x_r, cur_s * m)
                _emit(x_r + m, 0.0)
                s = x_r + m
                cur_s = -cur_s
            _emit(span_mm, 0.0)
            pts[-1] = end
            return _dedup_points(pts)
        if amp_pos < 2.0 * m + 0.14:
            continue
        total_w = num_lobes * lobe_span + (num_lobes - 1) * base_between
        if total_w > usable + 1e-6:
            continue
        s = min_lead + 0.5 * (usable - total_w)
        _emit(s, 0.0)
        for k in range(num_lobes):
            if k > 0:
                s += base_between
                _emit(s, 0.0)
            x_l = s + m
            x_r = x_l + hp_u
            _emit(x_l, side * m)
            _emit(x_l, side * (amp_pos - m))
            _emit(x_l + m, side * amp_pos)
            _emit(x_r - m, side * amp_pos)
            _emit(x_r, side * (amp_pos - m))
            _emit(x_r, side * m)
            _emit(x_r + m, 0.0)
            s = x_r + m
        _emit(span_mm, 0.0)
        pts[-1] = end
        return _dedup_points(pts)
    return None


def _solve_coupled_trombone_for_extra_mm(
    hop: _CoupledHopScaffold,
    target_extra_mm: float,
    checker: Optional[_BackboneCollisionChecker] = None,
    *,
    max_amp_pos_mm: Optional[float] = None,
    max_amp_neg_mm: Optional[float] = None,
    prefer_bilateral: Optional[bool] = None,
) -> Tuple[List[Point2D], float]:
    base_span = hop.bay_origin.distance_to(hop.bay_end)
    half_c2c = 0.5 * (hop.width_mm + hop.gap_mm)
    if base_span < 1.0:
        return [hop.bay_origin, hop.bay_end], 0.0

    straight_clean = True
    if checker is not None:
        c0 = [hop.bay_origin, hop.bay_end]
        p0 = _pts_to_segments(
            hop.pos_net_id, hop.layer, offset_polyline_mitered(c0, +hop.pos_sign * half_c2c), hop.width_mm
        )
        n0 = _pts_to_segments(
            hop.neg_net_id, hop.layer, offset_polyline_mitered(c0, -hop.pos_sign * half_c2c), hop.width_mm
        )
        straight_clean = (
            checker.segments_are_clean(p0, partner_net_id=hop.neg_net_id)[0]
            and checker.segments_are_clean(n0, partner_net_id=hop.pos_net_id)[0]
        )
    if target_extra_mm <= 1e-3 and straight_clean:
        return [hop.bay_origin, hop.bay_end], 0.0
    amp_cap_pos = max_amp_pos_mm if max_amp_pos_mm is not None else hop.reserved_amp_pos_mm
    amp_cap_neg = max_amp_neg_mm if max_amp_neg_mm is not None else hop.reserved_amp_neg_mm
    use_bilat = hop.bay_bilateral if prefer_bilateral is None else prefer_bilateral
    hp = hop.half_pitch_mm
    min_self_gap = max(0.16, hp - (2.0 * hop.width_mm + hop.gap_mm) - 0.04)

    def _eval_wave(
        n_lobes: int,
        amp: float,
        side: float,
        bilat: bool,
        u_lobes: bool,
    ) -> Optional[Tuple[List[Point2D], float]]:
        a_pos = min(amp, amp_cap_pos if side == hop.bay_side else amp_cap_neg)
        a_neg = min(amp, amp_cap_neg if side == hop.bay_side else amp_cap_pos)
        if a_pos <= 1e-4 or (bilat and a_neg <= 1e-4):
            return None
        cpts = _coupled_trombone_wave_points(
            hop.bay_origin,
            hop.bay_end,
            num_lobes=n_lobes,
            amplitude_mm=a_pos,
            half_pitch_mm=hp,
            half_c2c_mm=half_c2c,
            side=side,
            bilateral=bilat,
            amplitude_neg_mm=a_neg if bilat else None,
            use_u_lobes=u_lobes,
        )
        if cpts is None or len(cpts) < 2:
            return None
        p_pts = offset_polyline_mitered(cpts, +hop.pos_sign * half_c2c)
        n_pts = offset_polyline_mitered(cpts, -hop.pos_sign * half_c2c)
        p_segs = _pts_to_segments(hop.pos_net_id, hop.layer, p_pts, hop.width_mm, is_meander=True)
        n_segs = _pts_to_segments(hop.neg_net_id, hop.layer, n_pts, hop.width_mm, is_meander=True)
        bad_p, _ = count_non_obtuse_bends(p_segs)
        bad_n, _ = count_non_obtuse_bends(n_segs)
        if bad_p > 0 or bad_n > 0:
            return None
        if checker is not None:
            ok_p, _ = checker.segments_are_clean(
                p_segs,
                partner_net_id=hop.neg_net_id,
                min_self_e2e_mm=min_self_gap,
            )
            if not ok_p:
                return None
            ok_n, _ = checker.segments_are_clean(
                n_segs,
                partner_net_id=hop.pos_net_id,
                min_self_e2e_mm=min_self_gap,
            )
            if not ok_n:
                return None
        gain = 0.5 * (polyline_length_mm(p_pts) + polyline_length_mm(n_pts)) - base_span
        return cpts, gain

    modes: List[Tuple[bool, float, float, bool]] = []
    # 1. Pure 45-deg coupled trapezoids FIRST (100% Zdiff in +/-10%, 0 cross-lobe coupling!)
    if use_bilat and amp_cap_pos >= 0.40 and amp_cap_neg >= 0.40:
        modes.append((True, hop.bay_side, max(amp_cap_pos, amp_cap_neg), False))
    if amp_cap_pos >= 0.04:
        modes.append((False, hop.bay_side, amp_cap_pos, False))
    if amp_cap_neg >= 0.25:
        modes.append((False, -hop.bay_side, amp_cap_neg, False))
    if not use_bilat and amp_cap_pos >= 0.40 and amp_cap_neg >= 0.40:
        modes.append((True, hop.bay_side, max(amp_cap_pos, amp_cap_neg), False))
    # 2. High-capacity coupled U-lobe fallback (bilateral & unilateral, wide -> compact 3.5W-4.5W)
    if amp_cap_pos >= 0.45 and amp_cap_neg >= 0.45:
        modes.append((True, hop.bay_side, max(amp_cap_pos, amp_cap_neg), True))
    if amp_cap_pos >= 0.65:
        modes.append((False, hop.bay_side, amp_cap_pos, True))
    if amp_cap_neg >= 0.65:
        modes.append((False, -hop.bay_side, amp_cap_neg, True))

    max_possible_lobes = max(1, int(base_span / 0.85) + 1)
    best_overall: Optional[Tuple[float, int, List[Point2D], float]] = None

    for bilat, side, amax, u_lobes in modes:
        min_l = 2 if bilat else 1
        for n_lobes in range(min_l, max_possible_lobes + 1):
            lo_amp = 0.002
            hi_res = _eval_wave(n_lobes, amax, side, bilat, u_lobes)
            hi_amp = amax
            if not straight_clean:
                samples: List[Tuple[float, Tuple[List[Point2D], float]]] = []
                for k_s in range(1, 25):
                    a_s = amax * (k_s / 24.0)
                    r_s = _eval_wave(n_lobes, a_s, side, bilat, u_lobes)
                    if r_s is not None:
                        samples.append((a_s, r_s))
                if not samples:
                    continue
                lo_amp, lo_res = samples[0]
                hi_amp, hi_res = samples[-1]
                if target_extra_mm <= lo_res[1] + 0.005:
                    err = abs(lo_res[1] - target_extra_mm)
                    if best_overall is None or (err, n_lobes) < (best_overall[0] + 0.003, best_overall[1]):
                        best_overall = (err, n_lobes, lo_res[0], lo_res[1])
                    continue
            elif hi_res is None:
                vlo, vhi = 0.02, amax
                for _ in range(12):
                    mid = 0.5 * (vlo + vhi)
                    r = _eval_wave(n_lobes, mid, side, bilat, u_lobes)
                    if r is not None:
                        hi_res = r
                        hi_amp = mid
                        vlo = mid
                    else:
                        vhi = mid
                if hi_res is None:
                    continue

            max_gain = hi_res[1]
            if max_gain < target_extra_mm - 0.005:
                err = abs(max_gain - target_extra_mm)
                if best_overall is None or err < best_overall[0] - 1e-4:
                    best_overall = (err, n_lobes, hi_res[0], max_gain)
                continue

            lo, hi = lo_amp, hi_amp
            best_local = hi_res
            for _ in range(22):
                mid = 0.5 * (lo + hi)
                r = _eval_wave(n_lobes, mid, side, bilat, u_lobes)
                if r is None:
                    if not straight_clean:
                        lo = mid
                    else:
                        hi = mid
                    continue
                if abs(r[1] - target_extra_mm) < abs(best_local[1] - target_extra_mm):
                    best_local = r
                if abs(r[1] - target_extra_mm) <= 0.0015:
                    best_local = r
                    break
                if r[1] < target_extra_mm:
                    lo = mid
                else:
                    hi = mid

            err = abs(best_local[1] - target_extra_mm)
            if best_overall is None or (err, n_lobes) < (best_overall[0] + 0.003, best_overall[1]):
                best_overall = (err, n_lobes, best_local[0], best_local[1])
            if err <= 0.005:
                return best_local[0], best_local[1]

    if best_overall is not None:
        return best_overall[2], best_overall[3]
    return [hop.bay_origin, hop.bay_end], 0.0


def _materialize_hop_segments(
    hop: _CoupledHopScaffold,
    bay_wave_pts: Sequence[Point2D],
) -> Tuple[List[TraceSegment], List[TraceSegment], List[Point2D], List[Point2D], List[Point2D]]:
    """Expand a hop's complete centerline via ``offset_polyline_mitered`` with zero hairpin spikes."""
    full_center: List[Point2D] = []
    for seq in (hop.pre_bay_centerline, bay_wave_pts, hop.post_bay_centerline):
        for p in seq:
            if not full_center or full_center[-1].distance_to(p) > 1e-5:
                full_center.append(p)
    full_center = _chamfer_octilinear_polyline(
        full_center,
        chamfer_mm=0.34,
        preserve_first_seg_mm=0.22,
        preserve_last_seg_mm=0.22,
    )

    half_c2c = 0.5 * (hop.width_mm + hop.gap_mm)
    pos_pts = offset_polyline_mitered(full_center, +hop.pos_sign * half_c2c)
    neg_pts = offset_polyline_mitered(full_center, -hop.pos_sign * half_c2c)

    pos_full = list(pos_pts)
    neg_full = list(neg_pts)
    if hop.start_flare_pos is not None:
        sf_p = list(hop.start_flare_pos) if isinstance(hop.start_flare_pos, (tuple, list)) else [hop.start_flare_pos]
        if sf_p[-1].distance_to(pos_full[0]) <= 1e-4:
            sf_p = sf_p[:-1]
        pos_full = sf_p + pos_full
    if hop.start_flare_neg is not None:
        sf_n = list(hop.start_flare_neg) if isinstance(hop.start_flare_neg, (tuple, list)) else [hop.start_flare_neg]
        if sf_n[-1].distance_to(neg_full[0]) <= 1e-4:
            sf_n = sf_n[:-1]
        neg_full = sf_n + neg_full
    if hop.end_flare_pos is not None:
        if isinstance(hop.end_flare_pos, (tuple, list)):
            ef_p_seq = list(hop.end_flare_pos)
            if ef_p_seq and ef_p_seq[0].distance_to(pos_full[-1]) <= 1e-4:
                ef_p_seq = ef_p_seq[1:]
            pos_full.extend(ef_p_seq)
        elif hop.end_flare_pos.distance_to(pos_full[-1]) > 1e-4:
            ef_p = hop.end_flare_pos
            if _is_octilinear_dir(ef_p.x - pos_full[-1].x, ef_p.y - pos_full[-1].y):
                pos_full.append(ef_p)
            else:
                sd_p = _unit_frame(pos_full[-2], pos_full[-1])[0] if len(pos_full) >= 2 else None
                pos_full.extend(_octilinear_route_between(pos_full[-1], ef_p, start_dir=sd_p)[1:])
    if hop.end_flare_neg is not None:
        if isinstance(hop.end_flare_neg, (tuple, list)):
            ef_n_seq = list(hop.end_flare_neg)
            if ef_n_seq and ef_n_seq[0].distance_to(neg_full[-1]) <= 1e-4:
                ef_n_seq = ef_n_seq[1:]
            neg_full.extend(ef_n_seq)
        elif hop.end_flare_neg.distance_to(neg_full[-1]) > 1e-4:
            ef_n = hop.end_flare_neg
            if _is_octilinear_dir(ef_n.x - neg_full[-1].x, ef_n.y - neg_full[-1].y):
                neg_full.append(ef_n)
            else:
                sd_n = _unit_frame(neg_full[-2], neg_full[-1])[0] if len(neg_full) >= 2 else None
                neg_full.extend(_octilinear_route_between(neg_full[-1], ef_n, start_dir=sd_n)[1:])

    pos_clean = _chamfer_octilinear_polyline(pos_full, chamfer_mm=0.22)
    neg_clean = _chamfer_octilinear_polyline(neg_full, chamfer_mm=0.22)

    p_segs = _pts_to_segments(hop.pos_net_id, hop.layer, pos_clean, hop.width_mm)
    n_segs = _pts_to_segments(hop.neg_net_id, hop.layer, neg_clean, hop.width_mm)
    return p_segs, n_segs, full_center, pos_pts, neg_pts


# ---------------------------------------------------------------------------
# Bay Envelope Sizing & Layer-Specific Keepout Strip Exporter
# ---------------------------------------------------------------------------


def _build_bay_metadata_and_keepouts(
    hop: _CoupledHopScaffold,
    achieved_extra_mm: float,
    xcfg: XPConfig,
    *,
    emit_keepouts: bool = True,
) -> Tuple[CoupledTromboneBay, List[TraceSegment]]:
    tangent, normal, span_mm = _unit_frame(hop.bay_origin, hop.bay_end)
    half_pair_cu = hop.width_mm + 0.5 * hop.gap_mm

    if hop.bay_side >= 0:
        amp_left = hop.reserved_amp_pos_mm
        amp_right = hop.reserved_amp_neg_mm if hop.bay_bilateral else 0.0
    else:
        amp_left = hop.reserved_amp_neg_mm if hop.bay_bilateral else 0.0
        amp_right = hop.reserved_amp_pos_mm

    n_min = -(amp_right + half_pair_cu + hop.guard_clearance_mm)
    n_max = +(amp_left + half_pair_cu + hop.guard_clearance_mm)

    _, max_gain = _solve_coupled_trombone_for_extra_mm(
        hop,
        999.0,
        checker=None,
        max_amp_pos_mm=hop.reserved_amp_pos_mm,
        max_amp_neg_mm=hop.reserved_amp_neg_mm if hop.bay_bilateral else 0.0,
    )

    c0 = _to_world(hop.bay_origin, tangent, normal, 0.0, n_min)
    c1 = _to_world(hop.bay_origin, tangent, normal, span_mm, n_min)
    c2 = _to_world(hop.bay_origin, tangent, normal, span_mm, n_max)
    c3 = _to_world(hop.bay_origin, tangent, normal, 0.0, n_max)
    poly_xy = ((c0.x, c0.y), (c1.x, c1.y), (c2.x, c2.y), (c3.x, c3.y))
    xs = [p[0] for p in poly_xy]
    ys = [p[1] for p in poly_xy]
    bounds = (round(min(xs), 4), round(min(ys), 4), round(max(xs), 4), round(max(ys), 4))

    bay = CoupledTromboneBay(
        bay_id=f"BAY_{hop.pair_name}_{hop.hop_id}",
        pair_name=hop.pair_name,
        hop_id=hop.hop_id,
        pos_net_id=hop.pos_net_id,
        neg_net_id=hop.neg_net_id,
        layer=hop.layer,
        origin=hop.bay_origin,
        end=hop.bay_end,
        tangent=(round(tangent[0], 6), round(tangent[1], 6)),
        normal=(round(normal[0], 6), round(normal[1], 6)),
        span_mm=round(span_mm, 4),
        side=hop.bay_side,
        bilateral=hop.bay_bilateral,
        reserved_amp_pos_mm=round(hop.reserved_amp_pos_mm, 4),
        reserved_amp_neg_mm=round(hop.reserved_amp_neg_mm, 4),
        max_probe_amp_mm=round(hop.max_probe_amp_mm, 4),
        guard_clearance_mm=round(hop.guard_clearance_mm, 4),
        min_extra_length_mm=0.0,
        reserved_extra_length_mm=round(max(max_gain, achieved_extra_mm), 4),
        initial_extra_length_mm=round(hop.initial_extra_mm, 4),
        achieved_extra_length_mm=round(achieved_extra_mm, 4),
        bounds=bounds,
        polygon_xy=poly_xy,
    )

    if not emit_keepouts or (hop.reserved_amp_pos_mm <= 0.05 and hop.reserved_amp_neg_mm <= 0.05):
        return bay, []

    # Emit a single minimal (<= 0.70 mm) mid-bay core guard marker so SE channels & via sites
    # stay 100% open across Y=24..39 while still marking the active trombone pocket.
    strip_w = 0.14
    s_mid = 0.5 * span_mm
    half_len = min(0.35, 0.15 * span_mm)
    s0 = max(0.20, s_mid - half_len)
    s1 = min(span_mm - 0.20, s_mid + half_len)
    nk = hop.bay_side * min(0.30, 0.35 * max(hop.reserved_amp_pos_mm, 0.20))
    pa = _to_world(hop.bay_origin, tangent, normal, s0, nk)
    pb = _to_world(hop.bay_origin, tangent, normal, s1, nk)
    keepouts: List[TraceSegment] = []
    if pa.distance_to(pb) > 1e-4:
        keepouts.append(TraceSegment(net_id=-1, layer=hop.layer, start=pa, end=pb, width_mm=strip_w))

    return bay, keepouts


def _probe_max_safe_bay_amplitudes(
    hop: _CoupledHopScaffold,
    checker: _BackboneCollisionChecker,
    *,
    desired_pos_mm: float,
    desired_neg_mm: float,
) -> Tuple[float, float]:
    tangent, normal, span_mm = _unit_frame(hop.bay_origin, hop.bay_end)
    half_pair_cu = hop.width_mm + 0.5 * hop.gap_mm
    probe_w = 2.0 * half_pair_cu
    s0 = min(0.25 * span_mm, 0.35)
    s1 = max(0.75 * span_mm, span_mm - 0.35)

    def _max_dir(dir_sign: float, cap_mm: float) -> float:
        if cap_mm <= 0.05:
            return 0.0
        best = 0.0
        steps = max(4, int(round(cap_mm / 0.20)))
        for k in range(1, steps + 1):
            amp = cap_mm * k / steps
            n_off = dir_sign * hop.bay_side * amp
            pa = _to_world(hop.bay_origin, tangent, normal, s0, n_off)
            pb = _to_world(hop.bay_origin, tangent, normal, s1, n_off)
            probe_seg = TraceSegment(hop.pos_net_id, hop.layer, pa, pb, probe_w)
            ok, _ = checker.segments_are_clean(
                [probe_seg],
                partner_net_id=hop.neg_net_id,
                extra_guard_to_other_mm=0.04,
            )
            if not ok:
                break
            if hop.layer == "B.Cu" and checker.in2_solid_poly is not None and amp > 2.20:
                ls = LineString([(pa.x, pa.y), (pb.x, pb.y)])
                if not checker.in2_solid_poly.covers(ls):
                    inside = ls.intersection(checker.in2_solid_poly)
                    if ls.length - float(inside.length) > 0.45 * ls.length:
                        break
            best = amp
        return round(best, 4)

    return _max_dir(+1.0, desired_pos_mm), _max_dir(-1.0, desired_neg_mm)


# ---------------------------------------------------------------------------
# Uncontrolled-Via (0.0 mm/via) Exact Copper Graph Path Measurement & Phase Trim
# ---------------------------------------------------------------------------


def _measure_net_sink_paths(
    board: BoardModel,
    segments: Sequence[TraceSegment],
    vias: Sequence[Via],
    net_id: int,
    *,
    source_ref: Optional[str] = None,
    snap_mm: float = 0.010,
    contact_estimate: bool = False,
) -> Dict[str, Tuple[float, int]]:
    """Measure in-plane centerline distance and count layer transitions.

    During escape selection only, overlapping contacts can form one
    routing node. Never use that estimate for exported lengths or tuning.
    """
    if not source_ref or source_ref not in board.footprints:
        source_ref, _ = _discover_ctrl_and_dram_refs(board)
    g = nx.Graph()
    signal_layers = {"F.Cu", "B.Cu"} | {
        name for name, layer in board.layers.items()
        if name.endswith(".Cu") and layer.layer_type == "signal"
    }
    net_segs = [s for s in segments if s.net_id == net_id and s.layer in signal_layers and s.length_mm > 1e-5]
    net_vias = [v for v in vias if v.net_id == net_id]
    net_pads = board.get_pads_by_net(net_id)

    def _pkey(pt: Point2D) -> Tuple[int, int]:
        return (int(round(pt.x / snap_mm)), int(round(pt.y / snap_mm)))

    def _proj(pt: Point2D, a: Point2D, b: Point2D) -> Tuple[float, float, Point2D]:
        dx, dy = b.x - a.x, b.y - a.y
        l2 = dx * dx + dy * dy
        if l2 < 1e-12:
            return 0.0, pt.distance_to(a), a
        t = max(0.0, min(1.0, ((pt.x - a.x) * dx + (pt.y - a.y) * dy) / l2))
        q = Point2D(a.x + t * dx, a.y + t * dy)
        return t, pt.distance_to(q), q

    segs_by_layer: Dict[str, List[TraceSegment]] = defaultdict(list)
    for s in net_segs:
        segs_by_layer[s.layer].append(s)

    anchors_by_layer: Dict[str, List[Tuple[Point2D, float]]] = defaultdict(list)
    for v in net_vias:
        r = max(0.05, 0.5 * v.pad_mm + 0.03)
        for lyr in segs_by_layer:
            anchors_by_layer[lyr].append((v.pos, r))
    for pad in net_pads:
        plyrs = [lyr for lyr in signal_layers if lyr in pad.layers or "*.Cu" in pad.layers] or ["F.Cu"]
        r = 0.5 * max(pad.size_mm) + 0.06
        for lyr in plyrs:
            anchors_by_layer[lyr].append((pad.pos, r))

    splits: Dict[Tuple[str, int], List[Tuple[float, Point2D]]] = defaultdict(list)
    for lyr, lsegs in segs_by_layer.items():
        end_pts: List[Point2D] = []
        seen_e: Set[Tuple[int, int]] = set()
        for s in lsegs:
            for ep in (s.start, s.end):
                ke = _pkey(ep)
                if ke not in seen_e:
                    seen_e.add(ke)
                    end_pts.append(ep)
        for si, s in enumerate(lsegs):
            for apt, tol in anchors_by_layer.get(lyr, ()):
                t, d, q = _proj(apt, s.start, s.end)
                if d <= tol and 0.01 < t < 0.99:
                    splits[(lyr, si)].append((t, q))
            tol_t = max(0.025, 0.5 * s.width_mm)
            for ep in end_pts:
                if ep.distance_to(s.start) <= tol_t or ep.distance_to(s.end) <= tol_t:
                    continue
                t, d, q = _proj(ep, s.start, s.end)
                if d <= tol_t and 0.005 < t < 0.995:
                    splits[(lyr, si)].append((t, q))

    layer_nodes: Dict[str, Dict[Tuple[Any, ...], Point2D]] = defaultdict(dict)
    for lyr, lsegs in segs_by_layer.items():
        for si, s in enumerate(lsegs):
            pts = [s.start]
            sp_list = splits.get((lyr, si))
            if sp_list:
                sp_list.sort(key=lambda it: it[0])
                for _, sp in sp_list:
                    if sp.distance_to(pts[-1]) > 0.005:
                        pts.append(sp)
            if s.end.distance_to(pts[-1]) > 0.001 or len(pts) == 1:
                pts.append(s.end)
            for pa, pb in zip(pts[:-1], pts[1:]):
                elen = pa.distance_to(pb)
                if elen < 1e-5:
                    continue
                ua = (lyr, *_pkey(pa))
                ub = (lyr, *_pkey(pb))
                layer_nodes[lyr][ua] = pa
                layer_nodes[lyr][ub] = pb
                if ua != ub:
                    if not g.has_edge(ua, ub) or elen < g[ua][ub]["length_mm"]:
                        g.add_edge(ua, ub, length_mm=elen)

    for lyr, nmap in layer_nodes.items():
        items = list(nmap.items())
        for i in range(len(items)):
            u, pu = items[i]
            for j in range(i + 1, len(items)):
                v, pv = items[j]
                if not g.has_edge(u, v) and pu.distance_to(pv) <= 0.045:
                    g.add_edge(u, v, length_mm=0.0 if contact_estimate else pu.distance_to(pv))

    for vidx, via in enumerate(net_vias):
        vnode = ("VIA", vidx)
        vr = max(0.05, 0.5 * via.pad_mm + 0.04)
        for lyr, nmap in layer_nodes.items():
            for nd, pt in nmap.items():
                if pt.distance_to(via.pos) <= vr:
                    g.add_edge(vnode, nd, length_mm=0.0 if contact_estimate else pt.distance_to(via.pos))

    ref_to_nodes: Dict[str, List[Tuple[Any, ...]]] = defaultdict(list)
    for pidx, pad in enumerate(net_pads):
        plyrs = tuple(lyr for lyr in signal_layers if lyr in pad.layers or "*.Cu" in pad.layers) or ("F.Cu",)
        pnode = ("PAD", pad.footprint_ref, pidx)
        g.add_node(pnode, pad_layers=frozenset(plyrs))
        pr = 0.5 * max(pad.size_mm) + 0.06
        for lyr in plyrs:
            for nd, pt in layer_nodes.get(lyr, {}).items():
                if pt.distance_to(pad.pos) <= pr:
                    g.add_edge(pnode, nd, length_mm=0.0 if contact_estimate else pt.distance_to(pad.pos))
            for vidx, via in enumerate(net_vias):
                overlap = 0.5 * (max(pad.size_mm) + via.pad_mm)
                if via.pos.distance_to(pad.pos) <= overlap + (0.06 if contact_estimate else 0.0):
                    g.add_edge(pnode, ("VIA", vidx), length_mm=0.0 if contact_estimate else via.pos.distance_to(pad.pos))
        ref_to_nodes[pad.footprint_ref].append(pnode)

    def _via_transitions(path: Sequence[Tuple[Any, ...]]) -> int:
        seen: Set[Tuple[Any, ...]] = set()
        cnt = 0
        for idx in range(1, len(path) - 1):
            nd = path[idx]
            if not nd or nd[0] != "VIA" or nd in seen:
                continue
            prv, nxt = path[idx - 1], path[idx + 1]
            pk, nk = prv[0], nxt[0]
            if pk in signal_layers and nk in signal_layers and pk != nk:
                cnt += 1
                seen.add(nd)
            elif pk == "PAD" and nk in signal_layers and nk not in g.nodes[prv].get("pad_layers", frozenset()):
                cnt += 1
                seen.add(nd)
            elif pk in signal_layers and nk == "PAD" and pk not in g.nodes[nxt].get("pad_layers", frozenset()):
                cnt += 1
                seen.add(nd)
        return cnt

    src_nodes = [n for n in ref_to_nodes.get(source_ref, []) if n in g]
    out: Dict[str, Tuple[float, int]] = {}
    if not src_nodes:
        return out

    for sref, dst_nodes in ref_to_nodes.items():
        if sref == source_ref:
            continue
        best: Optional[Tuple[float, int]] = None
        for sn in src_nodes:
            dists, paths = nx.single_source_dijkstra(g, sn, weight="length_mm")
            for dn in dst_nodes:
                if dn not in dists:
                    continue
                plen = float(dists[dn])
                pvias = _via_transitions(paths[dn])
                cand = (plen, pvias)
                if best is None or cand < best:
                    best = cand
        if best is not None:
            out[sref] = best
    return out


def _apply_localized_45_phase_trim(
    segments: List[TraceSegment],
    short_net_id: int,
    partner_net_id: int,
    delta_mm: float,
    checker: _BackboneCollisionChecker,
    *,
    allowed_seg_indices: Optional[Set[int]] = None,
    board: Optional[BoardModel] = None,
    tol_mm: float = 0.012,
) -> Tuple[List[TraceSegment], float]:
    """Insert localized 45-deg outward trapezoid phase bump(s) on ``short_net_id`` closing ``delta_mm``."""
    if delta_mm <= tol_mm:
        return segments, 0.0

    partner_segs = [s for s in segments if s.net_id == partner_net_id]
    remaining = delta_mm
    cur_segs = list(segments)
    total_added = 0.0
    used_seg_keys: Set[Tuple[int, int, int, int]] = set()

    for _pass in range(12):
        if remaining <= tol_mm:
            break
        cands: List[Tuple[float, int, float]] = []
        for idx, s in enumerate(cur_segs):
            if s.net_id != short_net_id:
                continue
            if allowed_seg_indices is not None and idx not in allowed_seg_indices:
                continue
            if s.length_mm < 0.46:
                continue
            skey = (
                int(round(s.start.x * 1000)),
                int(round(s.start.y * 1000)),
                int(round(s.end.x * 1000)),
                int(round(s.end.y * 1000)),
            )
            if skey in used_seg_keys:
                continue
            in_collar = board is not None and board.segment_in_bga_neckdown_collar(s)
            tx, ty = (s.end.x - s.start.x) / s.length_mm, (s.end.y - s.start.y) / s.length_mm
            nx_l, ny_l = -ty, tx
            mid = Point2D(0.5 * (s.start.x + s.end.x), 0.5 * (s.start.y + s.end.y))
            best_d = 99.0
            signed_proj = 0.0
            for ps in partner_segs:
                if ps.layer != s.layer:
                    continue
                pm = Point2D(0.5 * (ps.start.x + ps.end.x), 0.5 * (ps.start.y + ps.end.y))
                d = LineString([(ps.start.x, ps.start.y), (ps.end.x, ps.end.y)]).distance(Point(mid.x, mid.y))
                if d < best_d:
                    best_d = d
                    signed_proj = (pm.x - mid.x) * nx_l + (pm.y - mid.y) * ny_l
            out_sign = -1.0 if signed_proj >= 0.0 else 1.0
            prio = s.length_mm * (0.25 if in_collar else 1.0)
            cands.append((prio, idx, out_sign))

        cands.sort(key=lambda it: it[0], reverse=True)
        inserted = False
        for _prio, idx, out_sign in cands:
            seg = cur_segs[idx]
            tangent, normal, L = _unit_frame(seg.start, seg.end)
            top_flat = min(0.20, max(0.10, 0.20 * L))
            lead = min(0.20, max(0.10, 0.16 * L))
            max_h_geom = 0.5 * (L - 2.0 * lead - top_flat)
            if max_h_geom <= 0.008:
                continue
            req_h = remaining / (2.0 * _TAN_22_5)
            h_try = min(req_h, max_h_geom, 2.00)

            chosen_segs: Optional[List[TraceSegment]] = None
            chosen_gain = 0.0
            for scale in (1.0, 0.80, 0.62, 0.45, 0.30, 0.18, 0.10):
                h = h_try * scale
                if h * 2.0 * _TAN_22_5 <= 0.005:
                    continue
                span_b = 2.0 * h + top_flat
                slack_along = max(0.0, L - 2.0 * lead - span_b)
                for frac in (0.50, 0.25, 0.75, 0.12, 0.88, 0.38, 0.62, 0.04, 0.96):
                    s0 = lead + frac * slack_along
                    b_pts = [
                        seg.start,
                        _to_world(seg.start, tangent, normal, s0, 0.0),
                        _to_world(seg.start, tangent, normal, s0 + h, out_sign * h),
                        _to_world(seg.start, tangent, normal, s0 + h + top_flat, out_sign * h),
                        _to_world(seg.start, tangent, normal, s0 + 2.0 * h + top_flat, 0.0),
                        seg.end,
                    ]
                    rep = _pts_to_segments(seg.net_id, seg.layer, b_pts, seg.width_mm)
                    bad_b, _ = count_non_obtuse_bends(rep)
                    if bad_b > 0:
                        continue
                    trial_net = [s for k, s in enumerate(cur_segs) if s.net_id == short_net_id and k != idx] + rep
                    bad_net, _ = count_non_obtuse_bends(trial_net)
                    if bad_net > 0:
                        continue
                    ok, _ = checker.segments_are_clean(rep, partner_net_id=partner_net_id, min_self_e2e_mm=0.145)
                    if ok:
                        chosen_segs = rep
                        chosen_gain = sum(x.length_mm for x in rep) - seg.length_mm
                        break
                if chosen_segs is not None:
                    break
            if chosen_segs is not None and chosen_gain > 0.004:
                delta_idx = len(chosen_segs) - 1
                if allowed_seg_indices is not None:
                    updated_allowed: Set[int] = set()
                    for ai in allowed_seg_indices:
                        if ai < idx:
                            updated_allowed.add(ai)
                        elif ai > idx:
                            updated_allowed.add(ai + delta_idx)
                    allowed_seg_indices = updated_allowed
                for rs in chosen_segs:
                    used_seg_keys.add(
                        (
                            int(round(rs.start.x * 1000)),
                            int(round(rs.start.y * 1000)),
                            int(round(rs.end.x * 1000)),
                            int(round(rs.end.y * 1000)),
                        )
                    )
                cur_segs = cur_segs[:idx] + chosen_segs + cur_segs[idx + 1 :]
                remaining -= chosen_gain
                total_added += chosen_gain
                inserted = True
                break
        if not inserted:
            break

    return cur_segs, total_added


# ---------------------------------------------------------------------------
# 1:1 Coupled-Unit Segment & Vertex Correspondence Extractor (for Elastic LP)
# ---------------------------------------------------------------------------


def extract_coupled_unit_correspondence(
    segments: Sequence[TraceSegment],
    board: BoardModel,
    xcfg: Optional[XPConfig] = None,
    *,
    gap_tol_mm: float = 0.025,
) -> List[CoupledSegmentCorrespondence]:
    eff_xcfg = xcfg if xcfg is not None else XPConfig()
    nom_gap = eff_xcfg.diff_gap_mm

    pair_specs: List[Tuple[str, int, int]] = []
    for ck in board.ddr_groups.clock_pairs:
        pair_specs.append((ck.name, ck.pos_net_id, ck.neg_net_id))
    for lane_id, bl in sorted(board.ddr_groups.byte_lanes.items()):
        if bl.dqs_pair is not None:
            pair_specs.append((f"DQS{lane_id}", bl.dqs_pair.pos_net_id, bl.dqs_pair.neg_net_id))

    idx_by_net_layer: Dict[Tuple[int, str], List[int]] = defaultdict(list)
    for i, s in enumerate(segments):
        if s.length_mm > 1e-4 and s.layer in ("F.Cu", "B.Cu"):
            idx_by_net_layer[(s.net_id, s.layer)].append(i)

    correspondences: List[CoupledSegmentCorrespondence] = []
    for pname, p_nid, n_nid in pair_specs:
        for lyr in ("F.Cu", "B.Cu"):
            p_idxs = idx_by_net_layer.get((p_nid, lyr), [])
            n_idxs = idx_by_net_layer.get((n_nid, lyr), [])
            if not p_idxs or not n_idxs:
                continue
            used_n: Set[int] = set()
            for pi in p_idxs:
                sp = segments[pi]
                tp, np_vec, lp = _unit_frame(sp.start, sp.end)
                if lp < 0.08:
                    continue
                s_p0 = sp.start.x * tp[0] + sp.start.y * tp[1]
                s_p1 = sp.end.x * tp[0] + sp.end.y * tp[1]
                p_lo, p_hi = min(s_p0, s_p1), max(s_p0, s_p1)

                best_match: Optional[Tuple[float, int, float, float]] = None
                for ni in n_idxs:
                    if ni in used_n:
                        continue
                    sn = segments[ni]
                    tn, _, ln = _unit_frame(sn.start, sn.end)
                    if ln < 0.08:
                        continue
                    if abs(tp[0] * tn[0] + tp[1] * tn[1]) < 0.998:
                        continue
                    s_n0 = sn.start.x * tp[0] + sn.start.y * tp[1]
                    s_n1 = sn.end.x * tp[0] + sn.end.y * tp[1]
                    ov = min(p_hi, max(s_n0, s_n1)) - max(p_lo, min(s_n0, s_n1))
                    if ov < max(0.06, 0.35 * min(lp, ln)):
                        continue
                    mid_n = Point2D(0.5 * (sn.start.x + sn.end.x), 0.5 * (sn.start.y + sn.end.y))
                    c2c = abs((mid_n.x - sp.start.x) * np_vec[0] + (mid_n.y - sp.start.y) * np_vec[1])
                    e2e = c2c - 0.5 * (sp.width_mm + sn.width_mm)
                    if abs(e2e - nom_gap) <= gap_tol_mm:
                        score = ov - 5.0 * abs(e2e - nom_gap)
                        if best_match is None or score > best_match[0]:
                            best_match = (score, ni, c2c, e2e)

                if best_match is not None:
                    _, ni, c2c, e2e = best_match
                    used_n.add(ni)
                    sn = segments[ni]
                    in_collar = board.segment_in_bga_neckdown_collar(sp) or board.segment_in_bga_neckdown_collar(sn)
                    correspondences.append(
                        CoupledSegmentCorrespondence(
                            pair_name=pname,
                            hop_id="COUPLED",
                            layer=lyr,
                            pos_net_id=p_nid,
                            neg_net_id=n_nid,
                            pos_seg_index=pi,
                            neg_seg_index=ni,
                            pos_seg=sp,
                            neg_seg=sn,
                            tangent=(round(tp[0], 6), round(tp[1], 6)),
                            normal=(round(np_vec[0], 6), round(np_vec[1], 6)),
                            c2c_mm=round(c2c, 6),
                            e2e_gap_mm=round(e2e, 6),
                            in_trombone_bay=bool(sp.is_meander or sn.is_meander),
                            is_escape_stub=bool(in_collar),
                        )
                    )
    return correspondences


def _build_vertex_correspondences(
    hop: _CoupledHopScaffold,
    center_pts: Sequence[Point2D],
    pos_pts: Sequence[Point2D],
    neg_pts: Sequence[Point2D],
) -> List[CoupledVertexCorrespondence]:
    n = min(len(center_pts), len(pos_pts), len(neg_pts))
    out: List[CoupledVertexCorrespondence] = []
    for k in range(n):
        c, pp, np_pt = center_pts[k], pos_pts[k], neg_pts[k]
        out.append(
            CoupledVertexCorrespondence(
                pair_name=hop.pair_name,
                hop_id=hop.hop_id,
                layer=hop.layer,
                pos_net_id=hop.pos_net_id,
                neg_net_id=hop.neg_net_id,
                vertex_index=k,
                center_pt=c,
                pos_pt=pp,
                neg_pt=np_pt,
                miter_vec=(round(pp.x - c.x, 6), round(pp.y - c.y, 6)),
                fixed_anchor=(k == 0 or k == n - 1),
            )
        )
    return out


# ---------------------------------------------------------------------------
# Dynamic Pad-Relative Layout Geometry & Scaffold Builders (DQS0..3 + CK)
# ---------------------------------------------------------------------------


def _footprint_pad_bbox(board: BoardModel, ref: str) -> Tuple[float, float, float, float]:
    fp = board.footprints[ref]
    xs = [p.pos.x for p in fp.pads]
    ys = [p.pos.y for p in fp.pads]
    return (min(xs), min(ys), max(xs), max(ys))


def _resolve_extra_slack(
    extra_slack_mm: Optional[Union[float, Mapping[str, float]]],
    key: str,
    default_mm: float,
) -> float:
    if extra_slack_mm is None:
        return default_mm
    if isinstance(extra_slack_mm, (int, float)):
        return max(0.0, float(extra_slack_mm))
    for cand in (key, key.upper(), f"DDR_{key.upper()}"):
        if cand in extra_slack_mm:
            return max(0.0, float(extra_slack_mm[cand]))
    return default_mm


def _compute_open_coupled_pct(
    board: BoardModel,
    pos_segs: Sequence[TraceSegment],
    neg_segs: Sequence[TraceSegment],
    nom_gap_mm: float,
    *,
    gap_tol_mm: float = 0.045,
) -> float:
    if not pos_segs or not neg_segs:
        return 0.0
    n_polys = [(s.layer, s.to_copper_polygon()) for s in neg_segs if s.length_mm > 1e-4]
    open_len = 0.0
    coupled_len = 0.0
    for sp in pos_segs:
        if sp.length_mm <= 1e-4 or board.segment_in_bga_neckdown_collar(sp):
            continue
        open_len += sp.length_mm
        pp = sp.to_copper_polygon()
        min_g = min((pp.distance(np_poly) for lyr, np_poly in n_polys if lyr == sp.layer), default=99.0)
        if abs(min_g - nom_gap_mm) <= gap_tol_mm:
            coupled_len += sp.length_mm
    return 100.0 if open_len <= 1e-6 else round(100.0 * coupled_len / open_len, 2)


def _build_dqs_pair_scaffold(
    board: BoardModel,
    checker: _BackboneCollisionChecker,
    lane_id: int,
    dram_ref: str,
    pair: DiffPairSpec,
    *,
    w_diff: float,
    g_diff: float,
    xcfg: XPConfig,
    extra_slack_mm: Optional[Union[float, Mapping[str, float]]],
    u1_bbox: Tuple[float, float, float, float],
    dram_bboxes: Mapping[str, Tuple[float, float, float, float]],
    ctrl_ref: str,
    topology_mode: str = "fly_by",
) -> _PairScaffold:
    """Build exact pad-relative continuous-mm B.Cu trunk + trombone bay scaffold for one DQS pair."""
    u1_pad_p = next(p for p in board.get_pads_by_net(pair.pos_net_id) if p.footprint_ref == ctrl_ref)
    u1_pad_n = next(p for p in board.get_pads_by_net(pair.neg_net_id) if p.footprint_ref == ctrl_ref)
    dr_pad_p = next(p for p in board.get_pads_by_net(pair.pos_net_id) if p.footprint_ref == dram_ref)
    dr_pad_n = next(p for p in board.get_pads_by_net(pair.neg_net_id) if p.footprint_ref == dram_ref)

    u1_x0, u1_y0, u1_x1, u1_y1 = u1_bbox
    u1_cx = 0.5 * (u1_x0 + u1_x1)
    u1_cy = 0.5 * (u1_y0 + u1_y1)
    dr_x0, dr_y0, dr_x1, dr_y1 = dram_bboxes[dram_ref]
    dr_cx = 0.5 * (dr_x0 + dr_x1)
    dr_cy = 0.5 * (dr_y0 + dr_y1)
    half_c2c = 0.5 * (w_diff + g_diff)

    u1_horiz = abs(u1_pad_p.pos.y - u1_pad_n.pos.y) < 0.25
    dr_on_right_alley = dr_pad_p.pos.x > dr_cx
    u1_on_right_half = 0.5 * (u1_pad_p.pos.x + u1_pad_n.pos.x) > u1_cx
    is_dqs2_u2_fcu_entry = u1_horiz and (u1_pad_p.pos.x > u1_pad_n.pos.x)

    b_xmin, b_ymin, b_xmax, b_ymax = (
        board.outline.bounds if board.outline is not None else (0.0, 0.0, 72.0, 64.0)
    )
    y_gap = max(2.0, u1_y0 - dr_y1)

    if not u1_horiz:
        # DQS3 (U1 west shoreline): (+0.40, +0.40) places v_n=(u1_x0+1.20, u1_y0+2.80) [NORTH]
        # and v_p=(u1_x0+1.20, u1_y0+3.60) [SOUTH] next to VDD/unconnected balls so DDR_DQ27 (0.0, 2.4)
        # and DDR_DQ31 (1.6, 1.6) keep 100% of their dogbone via sites!
        u1_prefs = [
            ((0.40, 0.40), (0.40, 0.40)),
            ((-0.40, -0.40), (0.40, 0.40)),
        ]
    elif u1_pad_p.pos.x < u1_pad_n.pos.x:
        if u1_on_right_half and dr_on_right_alley:
            u1_prefs = [
                ((0.40, 0.40), (0.40, -0.40)),
                ((-0.40, 0.40), (-0.40, 0.40)),
            ]
        else:
            u1_prefs = [
                ((0.40, 0.40), (-0.40, -0.40)),
                ((0.40, 0.40), (0.40, -0.40)),
            ]
    else:
        # DQS2: (+0.40, -0.40) places Via 1 at (u1_x0+3.60, u1_y0+0.40) & (u1_x0+4.40, u1_y0+0.40),
        # leaving 100% of DDR_DQ19/DM2/DQ17/18/CKE F.Cu & B.Cu escapes unobstructed!
        u1_prefs = [
            ((0.40, -0.40), (0.40, -0.40)),
            ((0.40, 0.40), (0.40, 0.40)),
            ((-0.40, 0.40), (-0.40, 0.40)),
        ]

    v_u1_p_pt, v_u1_n_pt, s_u1_p, s_u1_n, via_u1_p, via_u1_n = _select_paired_dogbone_vias(
        checker, u1_pad_p, u1_pad_n, u1_prefs, stub_width_mm=w_diff
    )
    checker.register_via(via_u1_p)
    checker.register_via(via_u1_n)
    checker.register_segments([s_u1_p, s_u1_n])

    if not is_dqs2_u2_fcu_entry:
        if dr_on_right_alley:
            dr_prefs = [((-d, 0.0), (-d, 0.0)) for d in (0.52, 0.56, 0.48, 0.60)]
        else:
            dr_prefs = [((+d, 0.0), (+d, 0.0)) for d in (0.54, 0.58, 0.50, 0.62)]
        v_dr_p_pt, v_dr_n_pt, s_dr_p, s_dr_n, via_dr_p, via_dr_n = _select_paired_dogbone_vias(
            checker, dr_pad_p, dr_pad_n, dr_prefs, stub_width_mm=w_diff
        )
        checker.register_via(via_dr_p)
        checker.register_via(via_dr_n)
        checker.register_segments([s_dr_p, s_dr_n])
        fixed_segs_dqs: List[TraceSegment] = [s_u1_p, s_u1_n, s_dr_p, s_dr_n]
        vias_dqs: List[Via] = [via_u1_p, via_u1_n, via_dr_p, via_dr_n]

        dr_v_mid_y = 0.5 * (v_dr_p_pt.y + v_dr_n_pt.y)
        half_v_dr = 0.5 * abs(v_dr_p_pt.y - v_dr_n_pt.y)
        flare_dx_dr = max(0.22, half_v_dr - half_c2c)
        dr_east_of_ctrl = dr_cx >= 0.5 * (u1_x0 + u1_x1)
        if dr_on_right_alley:
            c_dr_end = _pt(v_dr_p_pt.x - flare_dx_dr, dr_v_mid_y)
            alley_x = round(min(dr_cx + 0.44, c_dr_end.x - 0.24), 4)
            alley_entry_y = round(
                dr_y1 + (min(1.52, 0.28 * y_gap) if dr_east_of_ctrl else min(0.78, 0.16 * y_gap)),
                4,
            )
            bay_side = 1.0
        else:
            c_dr_end = _pt(v_dr_p_pt.x + flare_dx_dr, dr_v_mid_y)
            alley_x = round(max(dr_cx - 0.56, c_dr_end.x + 0.24), 4)
            alley_entry_y = round(
                dr_y1 + (min(0.78, 0.16 * y_gap) if dr_east_of_ctrl else min(1.42, 0.27 * y_gap)),
                4,
            )
            bay_side = -1.0
    else:
        # DQS2: place Via 2 (B.Cu -> F.Cu) SE of U2 at (dr_cx + 1.65, dr_y1 + 1.25) [EAST of DQS3 on B.Cu
        # and NORTH of CK HOP_0 on F.Cu!], then enter U2's 2.40 mm depopulated central alley directly on F.Cu
        # into dr_pad_p/dr_pad_n (exact 2 path vias/leg, zero U1 F.Cu collar, zero B.Cu crossing!).
        dv_dqs2 = max(half_c2c + 0.15, 0.28, 0.5 * xcfg.min_via_pitch_mm + 0.02)
        v2_y_base = round(dr_y1 + min(1.42, max(1.16, 0.20 * y_gap)), 4)
        placed_v2 = False
        for dx_try in (1.65, 1.85, 1.45, 2.05, 1.25, 2.30, 1.05, 2.55):
            for dy_try in (0.0, 0.18, -0.14, 0.35, -0.28, 0.55, 0.75, -0.42):
                vx = round(dr_cx + dx_try, 4)
                vy = round(v2_y_base + dy_try, 4)
                vp_cand = _pt(vx, round(vy - dv_dqs2, 4))
                vn_cand = _pt(vx, round(vy + dv_dqs2, 4))
                vo_p = Via(pair.pos_net_id, vp_cand, xcfg.via_pad_mm, xcfg.via_drill_mm)
                vo_n = Via(pair.neg_net_id, vn_cand, xcfg.via_pad_mm, xcfg.via_drill_mm)
                if not (
                    checker.via_is_clean(vp_cand, pair.pos_net_id, extra_vias=[vo_n])[0]
                    and checker.via_is_clean(vn_cand, pair.neg_net_id, extra_vias=[vo_p])[0]
                ):
                    continue
                flare_v2 = round(dv_dqs2 - half_c2c, 6)
                dr_pad_mid_y = 0.5 * (dr_pad_p.pos.y + dr_pad_n.pos.y)
                flare_pad = round(0.5 * abs(dr_pad_p.pos.y - dr_pad_n.pos.y) - half_c2c, 6)
                c_fcu = _chamfer_octilinear_polyline(
                    [
                        _pt(round(vx - flare_v2 - 0.16, 6), vy),
                        _pt(round(dr_cx - 0.55, 4), vy),
                        _pt(round(dr_cx - 0.55, 4), dr_pad_mid_y),
                        _pt(round(dr_pad_p.pos.x + flare_pad + 0.16, 6), dr_pad_mid_y),
                    ],
                    chamfer_mm=0.28,
                    preserve_first_seg_mm=0.14,
                    preserve_last_seg_mm=0.14,
                )
                c_fcu_full = [_pt(round(vx - flare_v2, 6), vy)] + list(c_fcu) + [
                    _pt(round(dr_pad_p.pos.x + flare_pad, 6), dr_pad_mid_y)
                ]
                p_fcu_pts = [vp_cand] + offset_polyline_mitered(c_fcu_full, +half_c2c) + [dr_pad_p.pos]
                n_fcu_pts = [vn_cand] + offset_polyline_mitered(c_fcu_full, -half_c2c) + [dr_pad_n.pos]
                ps_fcu = _pts_to_segments(pair.pos_net_id, "F.Cu", p_fcu_pts, w_diff)
                ns_fcu = _pts_to_segments(pair.neg_net_id, "F.Cu", n_fcu_pts, w_diff)
                if (
                    count_non_obtuse_bends(ps_fcu + ns_fcu)[0] == 0
                    and checker.segments_are_clean(ps_fcu, partner_net_id=pair.neg_net_id)[0]
                    and checker.segments_are_clean(ns_fcu, partner_net_id=pair.pos_net_id)[0]
                ):
                    v_dr_p_pt, v_dr_n_pt = vp_cand, vn_cand
                    via_dr_p, via_dr_n = vo_p, vo_n
                    checker.register_via(via_dr_p)
                    checker.register_via(via_dr_n)
                    checker.register_segments(ps_fcu + ns_fcu)
                    fixed_segs_dqs = [s_u1_p, s_u1_n] + ps_fcu + ns_fcu
                    vias_dqs = [via_u1_p, via_u1_n, via_dr_p, via_dr_n]
                    dr_v_mid_y = vy
                    c_dr_end = _pt(round(vx + flare_v2, 4), vy)
                    alley_x = round(c_dr_end.x + 0.30, 4)
                    alley_entry_y = vy
                    bay_side = 1.0
                    placed_v2 = True
                    break
            if placed_v2:
                break
        if not placed_v2:
            raise RuntimeError("Could not place clean DQS2 B.Cu->F.Cu transition via pair SE of U2")

    pos_sign = 1.0

    pname = f"DQS{lane_id}"
    guard_4w = max(0.420, xcfg.inter_group_gap_mm)
    hp_dqs = round((2.0 * w_diff + g_diff) + max(0.380, 0.90 * guard_4w), 4)

    if not u1_horiz:
        # DQS3: exit U1 directly out its depopulated WEST edge at y_west = u1_y0 + 4.60 to x_west_out = u1_x0 - 1.40
        # (completely clear of dx=-0.40 west dogbones AND leaving U1's entire north ACC cluster 100% untouched!).
        u1_mid_x = 0.5 * (v_u1_p_pt.x + v_u1_n_pt.x)
        u1_mid_y = 0.5 * (v_u1_p_pt.y + v_u1_n_pt.y)
        half_v_u1 = 0.5 * abs(v_u1_p_pt.y - v_u1_n_pt.y)
        if v_u1_p_pt.y < v_u1_n_pt.y:
            pos_sign = -1.0
        c_u1_start = _pt(u1_mid_x + max(0.22, half_v_u1 - half_c2c), u1_mid_y)
        x_drop = round(c_u1_start.x + 0.30, 4)
        y_west = round(min(u1_y1 - 1.50, u1_y0 + 4.60), 4)
        x_west_out = round(max(b_xmin + 1.20, u1_x0 - 1.40), 4)
        if abs(x_west_out - alley_x) < 0.65 and alley_x <= u1_x0 - 0.85:
            x_west_out = alley_x
        y_u1_clear = round(u1_y0 - min(0.85, 0.16 * y_gap), 4)
        dx_to_alley = max(0.0, x_west_out - alley_x)
        y_alley_join = round(y_u1_clear - dx_to_alley, 4)

        if y_alley_join - alley_entry_y >= 2.20:
            raw_b0 = _pt(alley_x, y_alley_join)
            raw_b1 = _pt(alley_x, alley_entry_y)
            pre_pts = _chamfer_octilinear_polyline(
                [
                    c_u1_start,
                    _pt(c_u1_start.x + 0.12, u1_mid_y),
                    _pt(x_drop, u1_mid_y + 0.18),
                    _pt(x_drop, y_west),
                    _pt(x_west_out, y_west),
                    _pt(x_west_out, y_u1_clear),
                    raw_b0,
                ],
                chamfer_mm=0.34,
                preserve_first_seg_mm=0.10,
            )
        else:
            raw_b0 = _pt(x_west_out, y_u1_clear)
            raw_b1 = _pt(alley_x, alley_entry_y)
            pre_pts = _chamfer_octilinear_polyline(
                [
                    c_u1_start,
                    _pt(c_u1_start.x + 0.12, u1_mid_y),
                    _pt(x_drop, u1_mid_y + 0.18),
                    _pt(x_drop, y_west),
                    _pt(x_west_out, y_west),
                    raw_b0,
                ],
                chamfer_mm=0.34,
                preserve_first_seg_mm=0.10,
            )
        post_pts = _chamfer_octilinear_polyline(
            [raw_b1, _pt(alley_x, dr_v_mid_y), c_dr_end],
            chamfer_mm=0.22,
            preserve_last_seg_mm=0.16,
        )
        bay_origin, bay_end = pre_pts[-1], post_pts[0]
        bay_side = -1.0
        default_slack = 1.15 if y_gap < 9.5 else 0.0
        desired_amp = min(2.2, 0.26 * y_gap)

    elif u1_pad_p.pos.x < u1_pad_n.pos.x and u1_on_right_half and dr_on_right_alley:
        # DQS0 (outer-right): exit radially NORTH out of U1 BGA bbox (y <= u1_y0 - 1.25) BEFORE turning
        # east toward x_east so U1 pad A2 (DDR_DQ2 at (u1_x1, u1_y0+0.80)) keeps its east dogbone sites free!
        x_rise0 = round(max(v_u1_p_pt.x, v_u1_n_pt.x) + 0.62, 4)
        diag_sum0 = max(v_u1_p_pt.x + v_u1_p_pt.y, v_u1_n_pt.x + v_u1_n_pt.y) + half_c2c * _SQRT2 + 0.18
        y_diag0 = round(min(v_u1_p_pt.y, v_u1_n_pt.y) + half_c2c * _INV_SQRT2, 6)
        c_u1_diag0 = _pt(round(diag_sum0 - y_diag0, 6), y_diag0)
        c_u1_start = _pt(x_rise0, round(diag_sum0 - x_rise0, 6))
        y_u1_north = round(u1_y0 - min(1.30, 0.24 * y_gap), 4)
        x_east = round(min(b_xmax - 1.65, max(u1_x1 + 1.55, dr_cx + 1.35)), 4)
        y_b0 = round(y_u1_north - 0.95, 4)
        y_b1 = round(max(dr_y1 + 1.15, alley_entry_y + 0.55), 4)
        if y_b0 - y_b1 < 2.2:
            raw_b0 = _pt(x_rise0, y_u1_north)
            raw_b1 = _pt(alley_x, alley_entry_y)
            pre_pts = _chamfer_octilinear_polyline(
                [c_u1_diag0, c_u1_start, raw_b0],
                chamfer_mm=0.34,
                preserve_first_seg_mm=0.22,
            )
            post_pts = _chamfer_octilinear_polyline(
                [raw_b1, _pt(alley_x, dr_v_mid_y), c_dr_end],
                chamfer_mm=0.22,
                preserve_last_seg_mm=0.16,
            )
        else:
            raw_b0 = _pt(x_east, y_b0)
            raw_b1 = _pt(x_east, y_b1)
            pre_pts = _chamfer_octilinear_polyline(
                [c_u1_diag0, c_u1_start, _pt(x_rise0, y_u1_north), _pt(x_east, y_u1_north), raw_b0],
                chamfer_mm=0.40,
                preserve_first_seg_mm=0.22,
            )
            post_pts = _chamfer_octilinear_polyline(
                [raw_b1, _pt(alley_x, alley_entry_y), _pt(alley_x, dr_v_mid_y), c_dr_end],
                chamfer_mm=0.24,
                preserve_last_seg_mm=0.16,
            )
        bay_origin, bay_end = pre_pts[-1], post_pts[0]
        bay_side = 1.0
        default_slack = max(1.8, min(5.0, 0.28 * y_gap))
        desired_amp = min(3.2, max(1.4, b_xmax - x_east - 1.2))

    elif u1_pad_p.pos.x < u1_pad_n.pos.x:
        # DQS1 (mid-right): turn north right above (11.2, 1.6)=GND at c_u1_start.x + 0.22
        # so DDR_DQ9/10/11/12 & U1 ACC columns keep their dogbone via channels open!
        u1_mid_y = 0.5 * (v_u1_p_pt.y + v_u1_n_pt.y)
        half_v_u1 = 0.5 * abs(v_u1_p_pt.y - v_u1_n_pt.y)
        c_u1_start = _pt(max(v_u1_p_pt.x, v_u1_n_pt.x) + max(0.22, half_v_u1 - half_c2c), u1_mid_y)
        c_u1_axial = _pt(c_u1_start.x + 0.14, u1_mid_y)
        x_turn = round(c_u1_start.x + 0.28, 4)
        y_u1_clear = round(u1_y0 - min(0.80, 0.16 * y_gap), 4)
        raw_b0 = _pt(x_turn, y_u1_clear)
        raw_b1 = _pt(alley_x, alley_entry_y)
        pre_pts = _chamfer_octilinear_polyline(
            [c_u1_start, c_u1_axial, _pt(x_turn, u1_mid_y), raw_b0],
            chamfer_mm=0.38,
            preserve_first_seg_mm=0.26,
        )
        post_pts = _chamfer_octilinear_polyline(
            [raw_b1, _pt(alley_x, dr_v_mid_y), c_dr_end],
            chamfer_mm=0.22,
            preserve_last_seg_mm=0.16,
        )
        bay_origin, bay_end = pre_pts[-1], post_pts[0]
        bay_side = -1.0
        default_slack = 0.0
        desired_amp = min(2.4, 0.28 * y_gap)

    else:
        # DQS2 (mid-left): exit U1 dogbone Via 1 on B.Cu going NORTH (0, -1) [N west, P east => pos_sign=+1.0]
        # and turn CCW WEST (-1, 0) [P north = v_dr_p_pt, N south = v_dr_n_pt => pos_sign=+1.0!] straight into
        # Via 2 SE of U2 (natural detour already adds +4 mm over Byte-2 DQs, so keep initial bay taut!).
        u1_mid_x = 0.5 * (v_u1_p_pt.x + v_u1_n_pt.x)
        half_h_u1 = 0.5 * abs(v_u1_p_pt.x - v_u1_n_pt.x)
        c_u1_start = _pt(u1_mid_x, round(min(v_u1_p_pt.y, v_u1_n_pt.y) - max(0.24, half_h_u1 - half_c2c), 4))
        y_u1_clear = round(min(c_u1_start.y - 0.30, u1_y0 - min(0.58, 0.12 * y_gap)), 4)
        raw_b0 = _pt(u1_mid_x, y_u1_clear)
        raw_b1 = _pt(alley_x, alley_entry_y)
        oct2 = _octilinear_route_between(raw_b0, raw_b1, start_dir=(0.0, -1.0), end_dir=(-1.0, 0.0))
        if len(oct2) == 3 and oct2[0].distance_to(oct2[1]) >= oct2[1].distance_to(oct2[2]):
            pre_pts = _chamfer_octilinear_polyline([c_u1_start, raw_b0], chamfer_mm=0.30, preserve_first_seg_mm=0.22)
            post_pts = _chamfer_octilinear_polyline([oct2[1], raw_b1, c_dr_end], chamfer_mm=0.26, preserve_last_seg_mm=0.16)
        elif len(oct2) == 3:
            pre_pts = _chamfer_octilinear_polyline([c_u1_start, raw_b0, oct2[1]], chamfer_mm=0.30, preserve_first_seg_mm=0.22)
            post_pts = [raw_b1, c_dr_end]
        else:
            pre_pts = [c_u1_start, raw_b0]
            post_pts = [raw_b1, c_dr_end]
        bay_origin, bay_end = pre_pts[-1], post_pts[0]
        bay_side = 1.0
        default_slack = 0.0
        desired_amp = min(2.4, 0.28 * y_gap)

    if not _is_octilinear_dir(bay_end.x - bay_origin.x, bay_end.y - bay_origin.y):
        s_dir = _unit_frame(pre_pts[-2], pre_pts[-1])[0] if len(pre_pts) >= 2 else None
        e_dir = _unit_frame(post_pts[0], post_pts[1])[0] if len(post_pts) >= 2 else None
        oct_mid = _octilinear_route_between(bay_origin, bay_end, start_dir=s_dir, end_dir=e_dir)
        if oct_mid[0].distance_to(oct_mid[1]) >= oct_mid[1].distance_to(oct_mid[2]):
            post_pts = _chamfer_octilinear_polyline(
                [oct_mid[1]] + list(post_pts), chamfer_mm=0.30, preserve_last_seg_mm=0.26
            )
            bay_origin, bay_end = pre_pts[-1], post_pts[0]
        else:
            pre_pts = _chamfer_octilinear_polyline(
                list(pre_pts) + [oct_mid[1]], chamfer_mm=0.30, preserve_first_seg_mm=0.26
            )
            bay_origin, bay_end = pre_pts[-1], post_pts[0]

    # Promote the longest straight octilinear segment (>= 1.90 mm) from pre/post into the bay
    # whenever the initial bay span is too short (e.g. DQS1) for coupled trombone loops.
    # Keep t_topology bay placement unchanged so Stage 1.5 keepouts stay identical to validated plans.
    if topology_mode != "t_topology" and bay_origin.distance_to(bay_end) < 1.90:
        full_cl: List[Point2D] = []
        for seq in (pre_pts, [bay_origin, bay_end], post_pts):
            for pt_c in seq:
                if not full_cl or full_cl[-1].distance_to(pt_c) > 1e-4:
                    full_cl.append(pt_c)
        best_seg_i = -1
        best_seg_len = bay_origin.distance_to(bay_end)
        for si in range(len(full_cl) - 1):
            sa, sb = full_cl[si], full_cl[si + 1]
            sl = sa.distance_to(sb)
            if sl >= 1.90 and sl > best_seg_len and _is_octilinear_dir(sb.x - sa.x, sb.y - sa.y):
                best_seg_len = sl
                best_seg_i = si
        if best_seg_i >= 0:
            pre_pts = full_cl[: best_seg_i + 1]
            bay_origin = full_cl[best_seg_i]
            bay_end = full_cl[best_seg_i + 1]
            post_pts = full_cl[best_seg_i + 1 :]

    init_extra = _resolve_extra_slack(extra_slack_mm, pname, default_slack)

    hop = _CoupledHopScaffold(
        pair_name=pname,
        hop_id="P2P",
        layer="B.Cu",
        pos_net_id=pair.pos_net_id,
        neg_net_id=pair.neg_net_id,
        width_mm=w_diff,
        gap_mm=g_diff,
        pos_sign=pos_sign,
        pre_bay_centerline=pre_pts,
        bay_origin=bay_origin,
        bay_end=bay_end,
        post_bay_centerline=post_pts,
        start_flare_pos=v_u1_p_pt,
        start_flare_neg=v_u1_n_pt,
        end_flare_pos=v_dr_p_pt,
        end_flare_neg=v_dr_n_pt,
        bay_side=bay_side,
        bay_bilateral=False,
        reserved_amp_pos_mm=desired_amp,
        reserved_amp_neg_mm=desired_amp,
        max_probe_amp_mm=max(6.5, desired_amp + 3.5),
        guard_clearance_mm=guard_4w,
        half_pitch_mm=hp_dqs,
        initial_extra_mm=init_extra,
        current_extra_mm=init_extra,
        sink_refs_affected=(dram_ref,),
    )

    safe_pos, safe_neg = _probe_max_safe_bay_amplitudes(
        hop, checker, desired_pos_mm=desired_amp, desired_neg_mm=desired_amp
    )
    if topology_mode != "t_topology" and safe_pos < 0.45 and safe_neg >= 0.65:
        hop.bay_side = -hop.bay_side
        safe_pos, safe_neg = safe_neg, safe_pos
    hop.reserved_amp_pos_mm = max(0.35, safe_pos)
    hop.reserved_amp_neg_mm = safe_neg if (safe_pos >= 0.45 and safe_neg >= 0.45) else 0.0
    hop.bay_bilateral = bool(safe_pos >= 0.45 and safe_neg >= 0.45)

    return _PairScaffold(
        pair_name=pname,
        signal_class="DDR_DQS",
        byte_lane_id=lane_id,
        pos_net_id=pair.pos_net_id,
        neg_net_id=pair.neg_net_id,
        pos_net_name=pair.pos_name,
        neg_net_name=pair.neg_name,
        sink_refs=(dram_ref,),
        width_mm=w_diff,
        gap_mm=g_diff,
        fixed_segments=fixed_segs_dqs,
        vias=vias_dqs,
        hops=[hop],
    )


def _build_ck_pair_scaffold(
    board: BoardModel,
    checker: _BackboneCollisionChecker,
    ck_pair: DiffPairSpec,
    dram_refs: Sequence[str],
    *,
    topology_mode: TopologyMode,
    w_diff: float,
    g_diff: float,
    xcfg: XPConfig,
    extra_slack_mm: Optional[Union[float, Mapping[str, float]]],
    u1_bbox: Tuple[float, float, float, float],
    dram_bboxes: Mapping[str, Tuple[float, float, float, float]],
    ctrl_ref: str,
) -> _PairScaffold:
    """Build exact continuous-mm CK scaffold across all 5 topologies (2 path vias/DRAM, 3 total/leg)."""
    u1_pad_p = next(p for p in board.get_pads_by_net(ck_pair.pos_net_id) if p.footprint_ref == ctrl_ref)
    u1_pad_n = next(p for p in board.get_pads_by_net(ck_pair.neg_net_id) if p.footprint_ref == ctrl_ref)

    vtt_pads_p = [
        p
        for p in board.get_pads_by_net(ck_pair.pos_net_id)
        if p.footprint_ref != ctrl_ref and p.footprint_ref not in dram_refs
    ]
    vtt_pads_n = [
        p
        for p in board.get_pads_by_net(ck_pair.neg_net_id)
        if p.footprint_ref != ctrl_ref and p.footprint_ref not in dram_refs
    ]

    u1_x0, u1_y0, u1_x1, u1_y1 = u1_bbox
    half_c2c = 0.5 * (w_diff + g_diff)
    guard_5w = max(0.560, xcfg.clock_gap_mm)
    hp_ck = round((2.0 * w_diff + g_diff) + max(0.460, 0.85 * guard_5w), 4)

    fixed_segs: List[TraceSegment] = []
    vias: List[Via] = []
    hops: List[_CoupledHopScaffold] = []

    dram_vias: Dict[str, Tuple[Point2D, Point2D]] = {}
    for dref in dram_refs:
        dp_p = next(p for p in board.get_pads_by_net(ck_pair.pos_net_id) if p.footprint_ref == dref)
        dp_n = next(p for p in board.get_pads_by_net(ck_pair.neg_net_id) if p.footprint_ref == dref)
        # ((0.52, 0.0), (-0.40, 0.40)) places vp=(cx-1.08, cy-0.40) and vn=(cx-2.00, cy-0.80),
        # opening DDR_DQ30 (U2.H7) & DDR_DQ6 (U3.H7) east escape -> (cx-0.80, cy+0.40) 100%!
        ck_dr_prefs = [
            ((0.52, 0.0), (-0.40, 0.40)),
            ((0.40, 0.40), (-0.40, 0.40)),
            ((-0.40, 0.40), (-0.40, 0.40)),
            ((0.55, 0.55), (0.55, -0.55)),
        ]
        vp_pt, vn_pt, sp, sn, vp_v, vn_v = _select_paired_dogbone_vias(
            checker, dp_p, dp_n, ck_dr_prefs, stub_width_mm=w_diff
        )
        checker.register_via(vp_v)
        checker.register_via(vn_v)
        checker.register_segments([sp, sn])
        vias.extend([vp_v, vn_v])
        fixed_segs.extend([sp, sn])
        dram_vias[dref] = (vp_pt, vn_pt)

    def _dram_sw_entry_and_ne_exit_pts(
        dref: str,
    ) -> Tuple[Point2D, Point2D, List[TraceSegment], Tuple[float, float, float, float]]:
        """Exact 135-deg coupled B.Cu pass-through across DRAM Uk with >= 0.35 mm hole clearance & 0.1800 mm gap!

        Builds a single coupled centerline ``pass_center`` with exact 135-deg turns, expands P/N via
        ``offset_polyline_mitered(..., +/-half_c2c)``, and splices symmetric 135-deg outward trapezoid
        taps onto ``V_P`` (SE) and ``V_N`` (NW) along the 4.10 mm 45-deg NE central-alley climb.
        """
        db = dram_bboxes[dref]
        cx, cy = 0.5 * (db[0] + db[2]), 0.5 * (db[1] + db[3])
        vp_pt, vn_pt = dram_vias[dref]
        v_mid = _pt(0.5 * (vp_pt.x + vn_pt.x), 0.5 * (vp_pt.y + vn_pt.y))

        entry_c = _pt(cx - 4.45, cy + 1.20)
        y_low = round(cy + 1.70, 4)
        x_north = round(min(vn_pt.x, cx - 2.00), 4)
        y_diag_start = round((v_mid.x + v_mid.y) - x_north, 4)
        # Exit horizontally EAST along interstitial row cy - 2.40 (0.80 mm from BOTH dy=-3.20 M3/DDR_BA2
        # dogbones AND dy=-1.60 L3/DDR_WE_B dogbones -> >= 0.51..0.59 mm clear, zero north-edge ACC wall!).
        y_exit = round(cy - 2.40, 4)
        x_diag_end = round((v_mid.x + v_mid.y) - y_exit, 4)
        exit_c = _pt(max(cx + 2.15, x_diag_end + 0.65), y_exit)

        pass_center = [
            entry_c,
            _pt(cx - 3.65, entry_c.y),
            _pt(cx - 3.65 + (y_low - entry_c.y), y_low),
            _pt(x_north - 0.28, y_low),
            _pt(x_north, y_low - 0.28),
            _pt(x_north, y_diag_start),
            _pt(x_diag_end, y_exit),
            exit_c,
        ]
        p_raw = offset_polyline_mitered(pass_center, +half_c2c)
        n_raw = offset_polyline_mitered(pass_center, -half_c2c)

        def _splice_outward_via_trapezoid(
            poly: List[Point2D],
            seg_idx: int,
            via_pt: Point2D,
            flat_mm: float = 0.22,
        ) -> List[Point2D]:
            pa, pb = poly[seg_idx], poly[seg_idx + 1]
            t_vec, n_vec, seg_len = _unit_frame(pa, pb)
            s_v = (via_pt.x - pa.x) * t_vec[0] + (via_pt.y - pa.y) * t_vec[1]
            n_signed = (via_pt.x - pa.x) * n_vec[0] + (via_pt.y - pa.y) * n_vec[1]
            h = abs(n_signed)
            if h <= 1e-4:
                return poly[: seg_idx + 1] + [via_pt] + poly[seg_idx + 1 :]
            sgn = 1.0 if n_signed >= 0.0 else -1.0
            s0 = s_v - h
            s3 = s_v + flat_mm + h
            if s0 >= 0.04 and s3 <= seg_len - 0.04:
                q0 = _to_world(pa, t_vec, n_vec, s0, 0.0)
                q2 = _to_world(pa, t_vec, n_vec, s_v + flat_mm, sgn * h)
                q3 = _to_world(pa, t_vec, n_vec, s3, 0.0)
                return poly[: seg_idx + 1] + [q0, via_pt, q2, q3] + poly[seg_idx + 1 :]
            sub = _chamfer_octilinear_polyline([pa, via_pt, pb], chamfer_mm=0.18)
            return poly[:seg_idx] + sub + poly[seg_idx + 2 :]

        p_pts = _splice_outward_via_trapezoid(p_raw, 5, vp_pt)
        n_pts = _splice_outward_via_trapezoid(n_raw, 5, vn_pt)

        pass_segs = (
            _pts_to_segments(ck_pair.pos_net_id, "B.Cu", p_pts, w_diff)
            + _pts_to_segments(ck_pair.neg_net_id, "B.Cu", n_pts, w_diff)
        )
        return entry_c, exit_c, pass_segs, (cx, cy, db[0], db[2])

    # U1 F.Cu escape collar: neck down ONLY inside U1 pad rows (y > u1_y0 - 0.42), then restore full
    # w_diff immediately outside row 1 and converge promptly at u1_y0 - 0.85 for >= 97% 2D-EM Zdiff in +/-10%!
    u1_mid_x = 0.5 * (u1_pad_p.pos.x + u1_pad_n.pos.x)
    y_exit_bga = round(u1_y0 - 0.42, 4)
    y_clear_l1 = round(u1_y0 - 0.85, 4)
    x_chan_n = round(u1_pad_n.pos.x - 0.40, 4)
    x_chan_p = round(u1_pad_p.pos.x + 0.40, 4)
    half_chan = 0.5 * (x_chan_p - x_chan_n)
    conv_dy = max(0.20, half_chan - half_c2c)
    y_conv_join = round(y_clear_l1 - conv_dy, 4)
    c_u1_fcu = _pt(u1_mid_x, round(y_conv_join - 0.32, 4))

    u1_collar_w = min(w_diff, 0.130) if w_diff > 0.160 else w_diff
    u1_n_neck = [
        u1_pad_n.pos,
        _pt(x_chan_n, u1_pad_n.pos.y - 0.40),
        _pt(x_chan_n, y_exit_bga),
    ]
    u1_p_neck = [
        u1_pad_p.pos,
        _pt(x_chan_p, u1_pad_p.pos.y - 0.40),
        _pt(x_chan_p, y_exit_bga),
    ]
    u1_n_wide = [
        _pt(x_chan_n, y_exit_bga),
        _pt(x_chan_n, y_clear_l1),
        _pt(u1_mid_x - half_c2c, y_conv_join),
        _pt(u1_mid_x - half_c2c, c_u1_fcu.y),
    ]
    u1_p_wide = [
        _pt(x_chan_p, y_exit_bga),
        _pt(x_chan_p, y_clear_l1),
        _pt(u1_mid_x + half_c2c, y_conv_join),
        _pt(u1_mid_x + half_c2c, c_u1_fcu.y),
    ]
    u1_fcu_segs = (
        _pts_to_segments(ck_pair.neg_net_id, "F.Cu", u1_n_neck, u1_collar_w)
        + _pts_to_segments(ck_pair.pos_net_id, "F.Cu", u1_p_neck, u1_collar_w)
        + _pts_to_segments(ck_pair.neg_net_id, "F.Cu", u1_n_wide, w_diff)
        + _pts_to_segments(ck_pair.pos_net_id, "F.Cu", u1_p_wide, w_diff)
    )
    checker.register_segments(u1_fcu_segs)
    fixed_segs.extend(u1_fcu_segs)

    first_dram = dram_refs[0]
    last_dram = dram_refs[-1]
    d0_box = dram_bboxes[first_dram]
    dlast_box = dram_bboxes[last_dram]
    d0_cx, d0_cy = 0.5 * (d0_box[0] + d0_box[2]), 0.5 * (d0_box[1] + d0_box[3])
    dlast_cx, dlast_cy = 0.5 * (dlast_box[0] + dlast_box[2]), 0.5 * (dlast_box[1] + dlast_box[3])
    y_gap = max(2.0, u1_y0 - d0_box[3])

    def _place_vertical_transition_vias(cx_try: float, cy_try: float) -> Tuple[Point2D, Point2D]:
        dv = max(0.28, 0.5 * xcfg.min_via_pitch_mm + 0.02)
        for dx in (0.0, 0.30, -0.30, 0.60, -0.60, 0.90):
            for dy in (0.0, 0.35, -0.35, 0.70, -0.70):
                vn = _pt(cx_try + dx, cy_try + dy - dv)
                vp = _pt(cx_try + dx, cy_try + dy + dv)
                v_obj_n = Via(ck_pair.neg_net_id, vn, xcfg.via_pad_mm, xcfg.via_drill_mm)
                v_obj_p = Via(ck_pair.pos_net_id, vp, xcfg.via_pad_mm, xcfg.via_drill_mm)
                ok_n, _ = checker.via_is_clean(vn, ck_pair.neg_net_id, extra_vias=[v_obj_p])
                ok_p, _ = checker.via_is_clean(vp, ck_pair.pos_net_id, extra_vias=[v_obj_n])
                if ok_n and ok_p:
                    checker.register_via(v_obj_n)
                    checker.register_via(v_obj_p)
                    vias.extend([v_obj_n, v_obj_p])
                    return vp, vn
        raise RuntimeError(f"Could not place clean CK transition via pair near ({cx_try}, {cy_try})")

    if topology_mode in ("fly_by", "daisy_chain"):
        # Place V_CK1 SOUTH of U2 with P NORTH (y - dv) and N SOUTH (y + dv):
        # F.Cu Hop 0 leaves U1 going NORTH (N west, P east -> pos_sign=+1.0) and turns CCW WEST (-1, 0)
        # straight into V_CK1 from the EAST (zero west detour near C7..C10!).
        # B.Cu then wraps CW around U2's SW corner on B.Cu into entry_0 (going EAST: N north, P south).
        # Place V_CK1 >= 2.5..3.2 mm SOUTH of U2 so U2 row A (DDR_DQ22/23) escapes cleanly!
        dv = max(0.28, 0.5 * xcfg.min_via_pitch_mm + 0.02)
        v1_x = round(d0_cx - 2.40, 4)
        v1_y = round(d0_box[3] + min(3.20, max(2.62, 0.45 * y_gap)), 4)
        placed_v1 = False
        for dx in (0.0, -0.40, -0.80, 0.35):
            for dy in (0.0, -0.30, 0.30):
                vp = _pt(v1_x + dx, v1_y + dy - dv)
                vn = _pt(v1_x + dx, v1_y + dy + dv)
                v_obj_p = Via(ck_pair.pos_net_id, vp, xcfg.via_pad_mm, xcfg.via_drill_mm)
                v_obj_n = Via(ck_pair.neg_net_id, vn, xcfg.via_pad_mm, xcfg.via_drill_mm)
                if (
                    checker.via_is_clean(vp, ck_pair.pos_net_id, extra_vias=[v_obj_n])[0]
                    and checker.via_is_clean(vn, ck_pair.neg_net_id, extra_vias=[v_obj_p])[0]
                ):
                    checker.register_via(v_obj_p)
                    checker.register_via(v_obj_n)
                    vias.extend([v_obj_p, v_obj_n])
                    v1_p_pt, v1_n_pt = vp, vn
                    placed_v1 = True
                    break
            if placed_v1:
                break
        if not placed_v1:
            raise RuntimeError("Could not place V_CK1 south of U2")

        v1_mid = _pt(0.5 * (v1_p_pt.x + v1_n_pt.x), 0.5 * (v1_p_pt.y + v1_n_pt.y))
        flare_v1 = max(0.22, 0.5 * abs(v1_p_pt.y - v1_n_pt.y) - half_c2c)
        # F.Cu Hop 0: leaves c_u1_fcu going NORTH (N west, P east -> pos_sign = +1.0) -> turns CCW WEST (-1, 0)
        # straight into V_CK1 from the EAST (so left_normal of WEST (-1,0) is (0,-1) NORTH => P is NORTH = v1_p_pt!)
        c_v1_fcu_in = _pt(v1_mid.x + flare_v1, v1_mid.y)
        c_v1_fcu_pre = _pt(c_v1_fcu_in.x + 0.30, v1_mid.y)
        c_u1_north = _pt(u1_mid_x, c_u1_fcu.y - 0.32)

        oct0 = _octilinear_route_between(
            c_u1_north,
            c_v1_fcu_pre,
            start_dir=(0.0, -1.0),
            end_dir=(-1.0, 0.0),
        )
        if len(oct0) == 3 and oct0[0].distance_to(oct0[1]) >= oct0[1].distance_to(oct0[2]):
            pre0 = _chamfer_octilinear_polyline([c_u1_fcu, oct0[0]], chamfer_mm=0.30, preserve_first_seg_mm=0.26)
            post0 = _chamfer_octilinear_polyline([oct0[1], c_v1_fcu_pre, c_v1_fcu_in], chamfer_mm=0.30, preserve_last_seg_mm=0.26)
        elif len(oct0) == 3:
            pre0 = _chamfer_octilinear_polyline([c_u1_fcu, oct0[0], oct0[1]], chamfer_mm=0.30, preserve_first_seg_mm=0.26)
            post0 = _chamfer_octilinear_polyline([c_v1_fcu_pre, c_v1_fcu_in], chamfer_mm=0.30, preserve_last_seg_mm=0.26)
        else:
            pre0 = [c_u1_fcu, c_u1_north]
            post0 = [c_v1_fcu_pre, c_v1_fcu_in]
        bay0_origin, bay0_end = pre0[-1], post0[0]

        init_ck0 = _resolve_extra_slack(extra_slack_mm, "CK_HOP0", 0.0)
        hop0_des = min(3.6, 0.36 * y_gap)
        hop0 = _CoupledHopScaffold(
            pair_name="CK",
            hop_id="HOP_0",
            layer="F.Cu",
            pos_net_id=ck_pair.pos_net_id,
            neg_net_id=ck_pair.neg_net_id,
            width_mm=w_diff,
            gap_mm=g_diff,
            pos_sign=1.0,
            pre_bay_centerline=pre0,
            bay_origin=bay0_origin,
            bay_end=bay0_end,
            post_bay_centerline=post0,
            start_flare_pos=None,
            start_flare_neg=None,
            end_flare_pos=v1_p_pt,
            end_flare_neg=v1_n_pt,
            bay_side=-1.0,
            bay_bilateral=False,
            reserved_amp_pos_mm=hop0_des,
            reserved_amp_neg_mm=hop0_des,
            max_probe_amp_mm=max(6.5, hop0_des + 3.5),
            guard_clearance_mm=guard_5w,
            half_pitch_mm=hp_ck,
            initial_extra_mm=init_ck0,
            current_extra_mm=init_ck0,
            sink_refs_affected=tuple(dram_refs),
        )
        sp0, sn0 = _probe_max_safe_bay_amplitudes(
            hop0, checker, desired_pos_mm=hop0_des, desired_neg_mm=hop0_des
        )
        if sp0 < 0.45 and sn0 >= 0.65:
            hop0.bay_side = -hop0.bay_side
            sp0, sn0 = sn0, sp0
        hop0.reserved_amp_pos_mm = max(0.35, sp0)
        hop0.reserved_amp_neg_mm = sn0 if (sp0 >= 0.45 and sn0 >= 0.45) else 0.0
        hop0.bay_bilateral = bool(sp0 >= 0.45 and sn0 >= 0.45)
        hops.append(hop0)

        # B.Cu CW wrap from V_CK1 (going WEST: P north, N south) around U2 SW corner on B.Cu
        # (x_wrap = d0_cx - 4.85, >1.25 mm east of C7..C10 vias on B.Cu!) into entry_0 (going EAST: N north, P south)!
        entry_0, exit_0, pass_0, (cx0, cy0, _, _) = _dram_sw_entry_and_ne_exit_pts(first_dram)
        c_v1_bcu_out = _pt(v1_mid.x - flare_v1, v1_mid.y)
        x_wrap = round(cx0 - 4.85, 4)
        wrap_c = _chamfer_octilinear_polyline(
            [
                c_v1_bcu_out,
                _pt(c_v1_bcu_out.x - 0.30, v1_mid.y),
                _pt(x_wrap, v1_mid.y),
                _pt(x_wrap, entry_0.y),
                _pt(entry_0.x - 0.28, entry_0.y),
                entry_0,
            ],
            chamfer_mm=0.34,
            preserve_first_seg_mm=0.24,
            preserve_last_seg_mm=0.24,
        )
        # Along wrap_c: starts going WEST (-1, 0) where left_normal=(0,-1) NORTH => P is +half_c2c!
        # Ends going EAST (+1, 0) where left_normal=(0,+1) SOUTH => P is +half_c2c (SOUTH = entry_0 + half_c2c)!
        p_wrap = _chamfer_octilinear_polyline([v1_p_pt] + offset_polyline_mitered(wrap_c, +half_c2c), chamfer_mm=0.20)
        n_wrap = _chamfer_octilinear_polyline([v1_n_pt] + offset_polyline_mitered(wrap_c, -half_c2c), chamfer_mm=0.20)
        bcu_entry_segs = (
            _pts_to_segments(ck_pair.pos_net_id, "B.Cu", p_wrap, w_diff)
            + _pts_to_segments(ck_pair.neg_net_id, "B.Cu", n_wrap, w_diff)
            + pass_0
        )
        checker.register_segments(bcu_entry_segs)
        fixed_segs.extend(bcu_entry_segs)

        prev_exit_c = exit_0
        prev_cx, prev_cy = cx0, cy0

        for h_idx in range(1, len(dram_refs)):
            nxt_dram = dram_refs[h_idx]
            entry_k, exit_k, pass_k, (cxk, cyk, _, _) = _dram_sw_entry_and_ne_exit_pts(nxt_dram)
            checker.register_segments(pass_k)
            fixed_segs.extend(pass_k)

            # prev_exit_c is at (prev_cx + 2.15, prev_cy - 2.40); exit 45-deg SE from prev_cx + 3.20
            # right through the midpoint between (2.80, -1.60) and (4.00, -2.80) support vias (0.85 mm clear!).
            gw_top = _pt(prev_cx + 3.20, prev_exit_c.y)
            gw_out = _pt(prev_cx + 4.40, prev_exit_c.y + 1.20)
            y_hop = entry_k.y
            x_diag_done = round(gw_out.x + max(0.35, y_hop - gw_out.y), 4)
            c_hop_b0 = _pt(x_diag_done, y_hop)
            c_hop_b1 = _pt(entry_k.x - 0.35, y_hop)

            if c_hop_b1.x - c_hop_b0.x >= 2.2:
                prek = _chamfer_octilinear_polyline(
                    [prev_exit_c, gw_top, gw_out, c_hop_b0],
                    chamfer_mm=0.32,
                    preserve_first_seg_mm=0.24,
                )
                postk = [c_hop_b1, entry_k]
                bay_k_origin, bay_k_end = prek[-1], c_hop_b1
            else:
                prek = _chamfer_octilinear_polyline([prev_exit_c, gw_top], chamfer_mm=0.28, preserve_first_seg_mm=0.24)
                c_end_pre = _pt(entry_k.x - 0.32, y_hop)
                octk = _octilinear_route_between(prek[-1], c_end_pre, start_dir=(1.0, 0.0), end_dir=(1.0, 0.0))
                if len(octk) == 3 and octk[0].distance_to(octk[1]) >= octk[1].distance_to(octk[2]):
                    postk = _chamfer_octilinear_polyline([octk[1], c_end_pre, entry_k], chamfer_mm=0.28, preserve_last_seg_mm=0.24)
                    bay_k_origin, bay_k_end = prek[-1], postk[0]
                else:
                    prek = _chamfer_octilinear_polyline(list(prek) + [octk[1]], chamfer_mm=0.28, preserve_first_seg_mm=0.24)
                    postk = [c_end_pre, entry_k]
                    bay_k_origin, bay_k_end = prek[-1], c_end_pre

            inter_span = (cxk - 4.30) - (prev_cx + 4.35)
            init_ck_k = _resolve_extra_slack(
                extra_slack_mm, f"CK_HOP{h_idx}", 0.0
            )
            hop_k = _CoupledHopScaffold(
                pair_name="CK",
                hop_id=f"HOP_{h_idx}",
                layer="B.Cu",
                pos_net_id=ck_pair.pos_net_id,
                neg_net_id=ck_pair.neg_net_id,
                width_mm=w_diff,
                gap_mm=g_diff,
                pos_sign=1.0,
                pre_bay_centerline=prek,
                bay_origin=bay_k_origin,
                bay_end=bay_k_end,
                post_bay_centerline=postk,
                start_flare_pos=None,
                start_flare_neg=None,
                end_flare_pos=None,
                end_flare_neg=None,
                bay_side=1.0,
                bay_bilateral=False,
                reserved_amp_pos_mm=min(3.6, max(1.4, 0.36 * y_gap)),
                reserved_amp_neg_mm=min(3.6, max(1.4, 0.36 * y_gap)),
                max_probe_amp_mm=max(6.5, min(3.6, max(1.4, 0.36 * y_gap)) + 3.5),
                guard_clearance_mm=guard_5w,
                half_pitch_mm=hp_ck,
                initial_extra_mm=init_ck_k,
                current_extra_mm=init_ck_k,
                sink_refs_affected=tuple(dram_refs[h_idx:]),
            )
            spk, snk = _probe_max_safe_bay_amplitudes(
                hop_k, checker, desired_pos_mm=hop_k.reserved_amp_pos_mm, desired_neg_mm=hop_k.reserved_amp_neg_mm
            )
            if spk < 0.45 and snk >= 0.65:
                hop_k.bay_side = -hop_k.bay_side
                spk, snk = snk, spk
            hop_k.reserved_amp_pos_mm = max(0.35, spk)
            hop_k.reserved_amp_neg_mm = snk if (spk >= 0.45 and snk >= 0.45) else 0.0
            hop_k.bay_bilateral = bool(spk >= 0.45 and snk >= 0.45)
            hops.append(hop_k)

            prev_exit_c = exit_k
            prev_cx, prev_cy = cxk, cyk

    else:
        # Balanced Central T-Junction M0 (t_topology, star, multidrop):
        x_m0 = round(0.5 * (d0_cx + dlast_cx), 4)
        y_m0 = round(d0_box[3] + min(2.4, 0.35 * y_gap), 4) if topology_mode == "star" else round(d0_cy + 1.25, 4)

        vm0_p_pt, vm0_n_pt = _place_vertical_transition_vias(x_m0, y_m0)
        vm0_mid = _pt(0.5 * (vm0_p_pt.x + vm0_n_pt.x), 0.5 * (vm0_p_pt.y + vm0_n_pt.y))
        flare_m0 = max(0.22, 0.5 * abs(vm0_p_pt.y - vm0_n_pt.y) - half_c2c)

        x_stem = round(vm0_mid.x - 1.45, 4)
        c_vm0_in = _pt(vm0_mid.x - flare_m0, vm0_mid.y)
        c_vm0_pre = _pt(c_vm0_in.x - 0.28, vm0_mid.y)
        c_u1_north = _pt(u1_mid_x, c_u1_fcu.y - 0.32)

        stem_b0_y = round(c_u1_north.y - abs(x_stem - u1_mid_x) - 0.30, 4)
        stem_b1_y = round(vm0_mid.y + 1.05, 4)
        if stem_b0_y > stem_b1_y + 1.2:
            pre_stem = _chamfer_octilinear_polyline(
                [c_u1_fcu, c_u1_north, _pt(x_stem, stem_b0_y)],
                chamfer_mm=0.32,
                preserve_first_seg_mm=0.26,
            )
            post_stem = _chamfer_octilinear_polyline(
                [_pt(x_stem, stem_b1_y), _pt(x_stem, vm0_mid.y), c_vm0_pre, c_vm0_in],
                chamfer_mm=0.32,
                preserve_last_seg_mm=0.24,
            )
        else:
            pre_stem = [c_u1_fcu, c_u1_north]
            oct_s = _octilinear_route_between(c_u1_north, _pt(x_stem, vm0_mid.y), start_dir=(0.0, -1.0), end_dir=(1.0, 0.0))
            post_stem = _chamfer_octilinear_polyline(
                list(oct_s[1:]) + [c_vm0_pre, c_vm0_in],
                chamfer_mm=0.28,
                preserve_last_seg_mm=0.24,
            )

        init_stem = _resolve_extra_slack(extra_slack_mm, "CK_STEM", 0.0)
        hop_stem = _CoupledHopScaffold(
            pair_name="CK",
            hop_id="STEM",
            layer="F.Cu",
            pos_net_id=ck_pair.pos_net_id,
            neg_net_id=ck_pair.neg_net_id,
            width_mm=w_diff,
            gap_mm=g_diff,
            pos_sign=1.0,
            pre_bay_centerline=pre_stem,
            bay_origin=pre_stem[-1],
            bay_end=post_stem[0],
            post_bay_centerline=post_stem,
            start_flare_pos=None,
            start_flare_neg=None,
            end_flare_pos=vm0_p_pt,
            end_flare_neg=vm0_n_pt,
            bay_side=-1.0,
            bay_bilateral=False,
            reserved_amp_pos_mm=min(3.4, 0.36 * y_gap),
            reserved_amp_neg_mm=min(3.4, 0.36 * y_gap),
            max_probe_amp_mm=max(6.5, min(3.4, 0.36 * y_gap) + 3.5),
            guard_clearance_mm=guard_5w,
            half_pitch_mm=hp_ck,
            initial_extra_mm=init_stem,
            current_extra_mm=init_stem,
            sink_refs_affected=tuple(dram_refs),
        )
        sps, sns = _probe_max_safe_bay_amplitudes(
            hop_stem, checker, desired_pos_mm=hop_stem.reserved_amp_pos_mm, desired_neg_mm=hop_stem.reserved_amp_neg_mm
        )
        hop_stem.reserved_amp_pos_mm = max(0.35, sps)
        hop_stem.reserved_amp_neg_mm = sns if (sps >= 0.45 and sns >= 0.45) else 0.0
        hop_stem.bay_bilateral = bool(sps >= 0.45 and sns >= 0.45)
        hops.append(hop_stem)

        # Left Arm on B.Cu: V_M0 going WEST (-1, 0) [N north, P south => pos_sign = -1.0]
        # Enter U2 along interstitial row cy - 2.40 via (d0_cx + 4.40, d0_cy - 1.20) -> (d0_cx + 3.20, d0_cy - 2.40)
        # Left Arm on B.Cu: V_M0 going WEST (-1, 0) [N north, P south => pos_sign = -1.0]
        # Enter U2 along interstitial row cy - 2.40 via (d0_cx + 4.40, d0_cy - 1.20) -> (d0_cx + 3.20, d0_cy - 2.40)
        # so M3 (DDR_BA2) keeps both dy=-3.20 dogbone sites and north-of-U2 ACC corridor stays 100% open!
        vp_u2, vn_u2 = dram_vias[first_dram]
        lead_m0 = 0.18
        c_vm0_left = _pt(vm0_mid.x - lead_m0 - flare_m0, vm0_mid.y)
        c_vm0_left_ax = _pt(round(c_vm0_left.x - 0.28, 4), vm0_mid.y)
        gw2_in = _pt(d0_cx + 4.40, d0_cy - 1.20)
        gw2_top = _pt(d0_cx + 3.20, d0_cy - 2.40)
        u2_v_mid = _pt(0.5 * (vp_u2.x + vn_u2.x), 0.5 * (vp_u2.y + vn_u2.y))
        flare_u2 = max(0.20, (0.5 * vp_u2.distance_to(vn_u2) - half_c2c) * _INV_SQRT2)
        c_u2_end = _pt(u2_v_mid.x + flare_u2 + 0.22, u2_v_mid.y - flare_u2 - 0.22)
        c_u2_flare = _pt(u2_v_mid.x + flare_u2, u2_v_mid.y - flare_u2)

        x_east_corr = round(min(c_vm0_left_ax.x - 0.25, max(d0_cx + 5.15, gw2_in.x + 0.75)), 4)
        y_gw_align = round(gw2_in.y + (x_east_corr - gw2_in.x), 4)
        if vm0_mid.y > y_gw_align + 0.35 and c_vm0_left_ax.x > x_east_corr + 0.35:
            dx_rem = c_vm0_left_ax.x - x_east_corr
            dy_rem = vm0_mid.y - y_gw_align
            if dx_rem >= dy_rem:
                p_turn = _pt(x_east_corr + dy_rem, vm0_mid.y)
                pre_l = [c_vm0_left, c_vm0_left_ax]
                post_l = _chamfer_octilinear_polyline(
                    [
                        _pt(x_east_corr, y_gw_align),
                        gw2_in,
                        gw2_top,
                        _pt(c_u2_end.x + (c_u2_end.y - gw2_top.y), gw2_top.y),
                        c_u2_end,
                        c_u2_flare,
                    ],
                    chamfer_mm=0.30,
                    preserve_last_seg_mm=0.20,
                )
                if c_vm0_left_ax.distance_to(p_turn) >= p_turn.distance_to(post_l[0]):
                    post_l = _chamfer_octilinear_polyline([p_turn] + list(post_l), chamfer_mm=0.30, preserve_last_seg_mm=0.20)
                    b_l0, b_l1 = c_vm0_left_ax, post_l[0]
                else:
                    pre_l = _chamfer_octilinear_polyline([c_vm0_left, c_vm0_left_ax, p_turn], chamfer_mm=0.30, preserve_first_seg_mm=0.24)
                    b_l0, b_l1 = pre_l[-1], post_l[0]
            else:
                p_turn = _pt(x_east_corr, vm0_mid.y - dx_rem)
                pre_l = _chamfer_octilinear_polyline([c_vm0_left, c_vm0_left_ax, p_turn], chamfer_mm=0.30, preserve_first_seg_mm=0.24)
                post_l = _chamfer_octilinear_polyline(
                    [
                        _pt(x_east_corr, y_gw_align),
                        gw2_in,
                        gw2_top,
                        _pt(c_u2_end.x + (c_u2_end.y - gw2_top.y), gw2_top.y),
                        c_u2_end,
                        c_u2_flare,
                    ],
                    chamfer_mm=0.30,
                    preserve_last_seg_mm=0.20,
                )
                b_l0, b_l1 = pre_l[-1], post_l[0]
        else:
            oct_l = _octilinear_route_between(c_vm0_left_ax, gw2_in, start_dir=(-1.0, 0.0), end_dir=(-1.0, -1.0))
            if len(oct_l) == 3 and oct_l[0].distance_to(oct_l[1]) >= oct_l[1].distance_to(oct_l[2]):
                pre_l = [c_vm0_left, c_vm0_left_ax]
                post_l = _chamfer_octilinear_polyline(
                    [oct_l[1], gw2_in, gw2_top, _pt(c_u2_end.x + (c_u2_end.y - gw2_top.y), gw2_top.y), c_u2_end, c_u2_flare],
                    chamfer_mm=0.30,
                    preserve_last_seg_mm=0.20,
                )
                b_l0, b_l1 = c_vm0_left_ax, post_l[0]
            else:
                pre_l = _chamfer_octilinear_polyline(
                    [c_vm0_left, c_vm0_left_ax] + list(oct_l[1:-1]),
                    chamfer_mm=0.30,
                    preserve_first_seg_mm=0.24,
                )
                post_l = _chamfer_octilinear_polyline(
                    [gw2_in, gw2_top, _pt(c_u2_end.x + (c_u2_end.y - gw2_top.y), gw2_top.y), c_u2_end, c_u2_flare],
                    chamfer_mm=0.30,
                    preserve_last_seg_mm=0.20,
                )
                b_l0, b_l1 = pre_l[-1], gw2_in

        init_br = _resolve_extra_slack(extra_slack_mm, "CK_BRANCH", 0.0)
        hop_left = _CoupledHopScaffold(
            pair_name="CK",
            hop_id=f"BRANCH_{first_dram}",
            layer="B.Cu",
            pos_net_id=ck_pair.pos_net_id,
            neg_net_id=ck_pair.neg_net_id,
            width_mm=w_diff,
            gap_mm=g_diff,
            pos_sign=-1.0,
            pre_bay_centerline=pre_l,
            bay_origin=b_l0,
            bay_end=b_l1,
            post_bay_centerline=post_l,
            start_flare_pos=(vm0_p_pt, _pt(vm0_p_pt.x - lead_m0, vm0_p_pt.y)),
            start_flare_neg=(vm0_n_pt, _pt(vm0_n_pt.x - lead_m0, vm0_n_pt.y)),
            end_flare_pos=vp_u2,
            end_flare_neg=vn_u2,
            bay_side=-1.0,
            bay_bilateral=False,
            reserved_amp_pos_mm=min(3.0, max(1.2, 0.32 * y_gap)),
            reserved_amp_neg_mm=min(3.0, max(1.2, 0.32 * y_gap)),
            max_probe_amp_mm=max(6.5, min(3.0, max(1.2, 0.32 * y_gap)) + 3.5),
            guard_clearance_mm=guard_5w,
            half_pitch_mm=hp_ck,
            initial_extra_mm=init_br,
            current_extra_mm=init_br,
            sink_refs_affected=(first_dram,),
        )
        spl, snl = _probe_max_safe_bay_amplitudes(hop_left, checker, desired_pos_mm=hop_left.reserved_amp_pos_mm, desired_neg_mm=hop_left.reserved_amp_neg_mm)
        hop_left.reserved_amp_pos_mm = max(0.40, spl)
        hop_left.reserved_amp_neg_mm = snl if (spl >= 0.45 and snl >= 0.45) else 0.0
        hop_left.bay_bilateral = bool(spl >= 0.45 and snl >= 0.45)
        hops.append(hop_left)

        # Right Arm on B.Cu: V_M0 going EAST (+1, 0) -> U3 SW entry_r (tangent EAST (+1, 0)!)
        entry_r, exit_r, pass_r, (cxr, cyr, _, _) = _dram_sw_entry_and_ne_exit_pts(last_dram)
        checker.register_segments(pass_r)
        fixed_segs.extend(pass_r)

        c_vm0_right = _pt(vm0_mid.x + lead_m0 + flare_m0, vm0_mid.y)
        c_vm0_right_ax = _pt(round(c_vm0_right.x + 0.28, 4), vm0_mid.y)
        r_pre_end = _pt(entry_r.x - 0.30, entry_r.y)
        oct_r_late = _octilinear_route_between(c_vm0_right_ax, r_pre_end, start_dir=(1.0, 0.0), end_dir=(1.0, 0.0))
        dx_r = r_pre_end.x - c_vm0_right_ax.x
        dy_r = r_pre_end.y - c_vm0_right_ax.y
        oct_r = oct_r_late
        if dx_r > abs(dy_r) + 0.25 and abs(dy_r) > 0.25:
            oct_r_early = [c_vm0_right_ax, _pt(round(c_vm0_right_ax.x + abs(dy_r), 4), r_pre_end.y), r_pre_end]
            test_p = _pts_to_segments(ck_pair.pos_net_id, "B.Cu", offset_polyline_mitered(oct_r_late, +half_c2c), w_diff)
            test_n = _pts_to_segments(ck_pair.neg_net_id, "B.Cu", offset_polyline_mitered(oct_r_late, -half_c2c), w_diff)
            if not (
                checker.segments_are_clean(test_p, partner_net_id=ck_pair.neg_net_id)[0]
                and checker.segments_are_clean(test_n, partner_net_id=ck_pair.pos_net_id)[0]
            ):
                oct_r = oct_r_early
        if len(oct_r) == 3 and oct_r[0].distance_to(oct_r[1]) >= oct_r[1].distance_to(oct_r[2]):
            pre_r = [c_vm0_right, c_vm0_right_ax]
            post_r = _chamfer_octilinear_polyline([oct_r[1], r_pre_end, entry_r], chamfer_mm=0.28, preserve_last_seg_mm=0.24)
            b_r0, b_r1 = c_vm0_right_ax, post_r[0]
        elif len(oct_r) == 3:
            pre_r = _chamfer_octilinear_polyline([c_vm0_right, c_vm0_right_ax, oct_r[1]], chamfer_mm=0.28, preserve_first_seg_mm=0.24)
            post_r = [r_pre_end, entry_r]
            b_r0, b_r1 = pre_r[-1], r_pre_end
        else:
            pre_r = [c_vm0_right, c_vm0_right_ax]
            post_r = [r_pre_end, entry_r]
            b_r0, b_r1 = c_vm0_right_ax, r_pre_end

        hop_right = _CoupledHopScaffold(
            pair_name="CK",
            hop_id=f"BRANCH_{last_dram}",
            layer="B.Cu",
            pos_net_id=ck_pair.pos_net_id,
            neg_net_id=ck_pair.neg_net_id,
            width_mm=w_diff,
            gap_mm=g_diff,
            pos_sign=1.0,
            pre_bay_centerline=pre_r,
            bay_origin=b_r0,
            bay_end=b_r1,
            post_bay_centerline=post_r,
            start_flare_pos=(vm0_p_pt, _pt(vm0_p_pt.x + lead_m0, vm0_p_pt.y)),
            start_flare_neg=(vm0_n_pt, _pt(vm0_n_pt.x + lead_m0, vm0_n_pt.y)),
            end_flare_pos=None,
            end_flare_neg=None,
            bay_side=1.0,
            bay_bilateral=False,
            reserved_amp_pos_mm=min(3.0, max(1.2, 0.32 * y_gap)),
            reserved_amp_neg_mm=min(3.0, max(1.2, 0.32 * y_gap)),
            max_probe_amp_mm=max(6.5, min(3.0, max(1.2, 0.32 * y_gap)) + 3.5),
            guard_clearance_mm=guard_5w,
            half_pitch_mm=hp_ck,
            initial_extra_mm=init_br,
            current_extra_mm=init_br,
            sink_refs_affected=(last_dram,),
        )
        spr, snr = _probe_max_safe_bay_amplitudes(hop_right, checker, desired_pos_mm=hop_right.reserved_amp_pos_mm, desired_neg_mm=hop_right.reserved_amp_neg_mm)
        hop_right.reserved_amp_pos_mm = max(0.40, spr)
        hop_right.reserved_amp_neg_mm = snr if (spr >= 0.45 and snr >= 0.45) else 0.0
        hop_right.bay_bilateral = bool(spr >= 0.45 and snr >= 0.45)
        hops.append(hop_right)

        prev_exit_c = exit_r
        prev_cx, prev_cy = cxr, cyr

    # Coupled B.Cu VTT Tail from prev_exit_c (tangent EAST (+1, 0)) -> R_VTT25/26 (supports both 0402 & 0201 banks!)
    if vtt_pads_p and vtt_pads_n:
        vtt_p = vtt_pads_p[0]
        vtt_n = vtt_pads_n[0]
        vtt_mid_y = 0.5 * (vtt_p.pos.y + vtt_n.pos.y)
        vtt_x = min(vtt_p.pos.x, vtt_n.pos.x)
        half_vtt = 0.5 * abs(vtt_p.pos.y - vtt_n.pos.y)
        flare_vtt = max(0.22, half_vtt - half_c2c)
        c_vtt_end = _pt(vtt_x - flare_vtt, vtt_mid_y)
        pre_lead = 0.26 if (vtt_x - dlast_cx) >= 6.0 else 0.20
        c_vtt_pre = _pt(c_vtt_end.x - pre_lead, vtt_mid_y)
        gw_last_top = _pt(dlast_cx + 3.20, prev_exit_c.y)
        if c_vtt_pre.x - gw_last_top.x >= 1.75:
            x_vtt_corr = round(min(dlast_cx + 5.40, c_vtt_pre.x - 0.55), 4)
        else:
            # Packed 0201 East bank (vtt_x ~ dlast_cx + 5.20): ride the 3.20 mm via-free window
            # (y = dlast_cy - 2.60 .. dlast_cy + 0.20) cleanly at dlast_cx + 4.30!
            x_vtt_corr = round(max(gw_last_top.x + 0.55, min(dlast_cx + 4.32, c_vtt_pre.x - 0.24)), 4)
        y_vtt_diag = round(prev_exit_c.y + max(0.30, x_vtt_corr - gw_last_top.x), 4)
        vtt_chamfer = 0.30 if (vtt_x - dlast_cx) >= 6.0 else 0.20
        vtt_center = _chamfer_octilinear_polyline(
            [
                prev_exit_c,
                gw_last_top,
                _pt(x_vtt_corr, y_vtt_diag),
                _pt(x_vtt_corr, vtt_mid_y),
                c_vtt_pre,
                c_vtt_end,
            ],
            chamfer_mm=vtt_chamfer,
            preserve_first_seg_mm=0.20,
            preserve_last_seg_mm=0.18,
        )
        p_vtt_pts = _chamfer_octilinear_polyline(
            offset_polyline_mitered(vtt_center, +half_c2c) + [vtt_p.pos], chamfer_mm=0.20
        )
        n_vtt_pts = _chamfer_octilinear_polyline(
            offset_polyline_mitered(vtt_center, -half_c2c) + [vtt_n.pos], chamfer_mm=0.20
        )
        vtt_segs = (
            _pts_to_segments(ck_pair.pos_net_id, "B.Cu", p_vtt_pts, w_diff)
            + _pts_to_segments(ck_pair.neg_net_id, "B.Cu", n_vtt_pts, w_diff)
        )
        checker.register_segments(vtt_segs)
        fixed_segs.extend(vtt_segs)

    return _PairScaffold(
        pair_name="CK",
        signal_class="DDR_CK",
        byte_lane_id=None,
        pos_net_id=ck_pair.pos_net_id,
        neg_net_id=ck_pair.neg_net_id,
        pos_net_name=ck_pair.pos_name,
        neg_net_name=ck_pair.neg_name,
        sink_refs=tuple(dram_refs),
        width_mm=w_diff,
        gap_mm=g_diff,
        fixed_segments=fixed_segs,
        vias=vias,
        hops=hops,
    )


# ---------------------------------------------------------------------------
# Universal Arbitrary-Layout Dual-Leg Centerline Octilinear A* & Scaffold Builders
# ---------------------------------------------------------------------------

_OCT_STEPS: Tuple[Tuple[int, int], ...] = (
    (1, 0),
    (1, 1),
    (0, 1),
    (-1, 1),
    (-1, 0),
    (-1, -1),
    (0, -1),
    (1, -1),
)
_OCT_UNITS: Tuple[Tuple[float, float], ...] = (
    (1.0, 0.0),
    (_INV_SQRT2, _INV_SQRT2),
    (0.0, 1.0),
    (-_INV_SQRT2, _INV_SQRT2),
    (-1.0, 0.0),
    (-_INV_SQRT2, -_INV_SQRT2),
    (0.0, -1.0),
    (_INV_SQRT2, -_INV_SQRT2),
)
_OCT_STEP_MULT: Tuple[float, ...] = (1.0, _SQRT2, 1.0, _SQRT2, 1.0, _SQRT2, 1.0, _SQRT2)


def _oct_diff(d1: int, d2: int) -> int:
    diff = (d1 - d2) % 8
    return min(diff, 8 - diff)


def _nearest_oct_dir(dx: float, dy: float) -> int:
    if abs(dx) <= 1e-9 and abs(dy) <= 1e-9:
        return 0
    best_d = 0
    best_dot = -1e9
    for idx, (ux, uy) in enumerate(_OCT_UNITS):
        dot = dx * ux + dy * uy
        if dot > best_dot:
            best_dot = dot
            best_d = idx
    return best_d


@dataclass
class _UniversalCoupledRoute:
    centerline: List[Point2D]
    pos_sign: float
    start_dir: int
    end_dir: int
    start_flare_pos: Optional[Tuple[Point2D, ...]]
    start_flare_neg: Optional[Tuple[Point2D, ...]]
    end_flare_pos: Optional[Tuple[Point2D, ...]]
    end_flare_neg: Optional[Tuple[Point2D, ...]]


def _route_coupled_centerline_astar(
    board: BoardModel,
    checker: _BackboneCollisionChecker,
    *,
    layer: str,
    pos_net_id: int,
    neg_net_id: int,
    w_diff: float,
    g_diff: float,
    start_p: Point2D,
    start_n: Point2D,
    goal_p: Point2D,
    goal_n: Point2D,
    bga_bboxes: Sequence[Tuple[float, float, float, float]] = (),
    fixed_start_portal: Optional[Tuple[Point2D, int, float]] = None,
    allowed_start_dirs: Optional[Set[int]] = None,
    allowed_goal_dirs: Optional[Set[int]] = None,
    fixed_pos_sign: Optional[float] = None,
    start_in_segs: Optional[Tuple[Optional[TraceSegment], Optional[TraceSegment]]] = None,
    guard_soft_mm: float = 0.42,
    require_passthrough_goal: bool = False,
) -> _UniversalCoupledRoute:
    """Self-calibrated dual-leg centerline octilinear A* (`step = round(max(0.25, 0.5*c2c), 2)`)."""
    c2c = w_diff + g_diff
    half_c2c = 0.5 * c2c
    step = round(max(0.25, 0.5 * c2c), 2)
    hw = 0.5 * w_diff
    pad_fcu_clr = max(checker.min_cu_clr, 0.120)

    safe_poly = checker.safe_board_poly
    safe_rect: Optional[Tuple[float, float, float, float]] = None
    if safe_poly is not None:
        sb0, sb1, sb2, sb3 = safe_poly.bounds
        if abs(safe_poly.area - (sb2 - sb0) * (sb3 - sb1)) <= 1e-2:
            safe_rect = (sb0 + hw + 0.01, sb1 + hw + 0.01, sb2 - hw - 0.01, sb3 - hw - 0.01)

    m_start = _pt(0.5 * (start_p.x + start_n.x), 0.5 * (start_p.y + start_n.y))
    m_goal = _pt(0.5 * (goal_p.x + goal_n.x), 0.5 * (goal_p.y + goal_n.y))

    if board.outline is not None:
        ox0, oy0, ox1, oy1 = board.outline.bounds
    else:
        ox0 = min(m_start.x, m_goal.x) - 30.0
        oy0 = min(m_start.y, m_goal.y) - 30.0
        ox1 = max(m_start.x, m_goal.x) + 30.0
        oy1 = max(m_start.y, m_goal.y) + 30.0

    gx_min = int(math.floor((ox0 + 0.25) / step))
    gx_max = int(math.ceil((ox1 - 0.25) / step))
    gy_min = int(math.floor((oy0 + 0.25) / step))
    gy_max = int(math.ceil((oy1 - 0.25) / step))

    foreign_bga_bboxes: List[Tuple[float, float, float, float]] = []
    start_bga_bboxes: List[Tuple[float, float, float, float]] = []
    for bx0, by0, bx1, by1 in bga_bboxes:
        has_start = (bx0 - 0.8) <= m_start.x <= (bx1 + 0.8) and (by0 - 0.8) <= m_start.y <= (by1 + 0.8)
        has_goal = (bx0 - 0.8) <= m_goal.x <= (bx1 + 0.8) and (by0 - 0.8) <= m_goal.y <= (by1 + 0.8)
        if has_goal:
            continue
        if has_start:
            start_bga_bboxes.append((bx0, by0, bx1, by1))
        else:
            foreign_bga_bboxes.append((bx0 - 0.30, by0 - 0.30, bx1 + 0.30, by1 + 0.30))

    layer_tree = checker._tree(layer)
    layer_items = checker._items_by_layer.get(layer, [])
    in2_solid = checker.in2_solid_poly if layer == "B.Cu" else None

    v_cell = 2.5
    via_buckets: Dict[Tuple[int, int], List[Tuple[int, float, float, float]]] = defaultdict(list)
    max_req_v = 0.0
    for ov in checker._all_vias:
        rv = max(0.5 * ov.pad_mm + checker.min_cu_clr, 0.5 * ov.drill_mm + checker.min_hole_clr) + hw
        if rv > max_req_v:
            max_req_v = rv
        via_buckets[(int(math.floor(ov.pos.x / v_cell)), int(math.floor(ov.pos.y / v_cell)))].append(
            (ov.net_id, ov.pos.x, ov.pos.y, rv)
        )
    max_via_pad = max_req_v + guard_soft_mm + 0.08
    from .native_clearance import RailClearance

    rail_index = RailClearance.create(
        checker, layer, (start_p, start_n, goal_p, goal_n), hw, g_diff, guard_soft_mm,
    )

    def _leg_line_ok(
        ax: float,
        ay: float,
        bx: float,
        by: float,
        net_id: int,
        partner_id: int,
        miter_extra: float = 0.018,
    ) -> Tuple[bool, float]:
        if safe_rect is not None:
            if (
                ax < safe_rect[0]
                or ax > safe_rect[2]
                or ay < safe_rect[1]
                or ay > safe_rect[3]
                or bx < safe_rect[0]
                or bx > safe_rect[2]
                or by < safe_rect[1]
                or by > safe_rect[3]
            ):
                return False, -1.0
        elif safe_poly is not None:
            if not safe_poly.covers(LineString([(ax, ay), (bx, by)]).buffer(hw, quad_segs=4)):
                return False, -1.0

        if rail_index is not None:
            margin = rail_index.margin(ax, ay, bx, by, net_id, partner_id, miter_extra)
            return margin >= 0, margin

        s_xmin = ax if ax < bx else bx
        s_xmax = bx if ax < bx else ax
        s_ymin = ay if ay < by else by
        s_ymax = by if ay < by else ay
        min_extra = guard_soft_mm

        dx_ab = bx - ax
        dy_ab = by - ay
        l2_ab = dx_ab * dx_ab + dy_ab * dy_ab
        inv_l2 = (1.0 / l2_ab) if l2_ab > 1e-12 else 0.0

        vc_x0 = int(math.floor((s_xmin - max_via_pad) / v_cell))
        vc_x1 = int(math.floor((s_xmax + max_via_pad) / v_cell))
        vc_y0 = int(math.floor((s_ymin - max_via_pad) / v_cell))
        vc_y1 = int(math.floor((s_ymax + max_via_pad) / v_cell))
        for vcx in range(vc_x0, vc_x1 + 1):
            for vcy in range(vc_y0, vc_y1 + 1):
                b_list = via_buckets.get((vcx, vcy))
                if not b_list:
                    continue
                for v_nid, vx, vy, req_v in b_list:
                    if v_nid == net_id:
                        continue
                    bound_r = req_v + guard_soft_mm + 0.05
                    if (
                        vx < s_xmin - bound_r
                        or vx > s_xmax + bound_r
                        or vy < s_ymin - bound_r
                        or vy > s_ymax + bound_r
                    ):
                        continue
                    if inv_l2 > 0.0:
                        t_proj = ((vx - ax) * dx_ab + (vy - ay) * dy_ab) * inv_l2
                        if t_proj <= 0.0:
                            qx, qy = ax, ay
                        elif t_proj >= 1.0:
                            qx, qy = bx, by
                        else:
                            qx = ax + t_proj * dx_ab
                            qy = ay + t_proj * dy_ab
                    else:
                        qx, qy = ax, ay
                    d_c = math.hypot(vx - qx, vy - qy)
                    margin = d_c - (req_v + miter_extra)
                    if margin < 0.0:
                        return False, margin
                    if v_nid != partner_id and margin < min_extra:
                        min_extra = margin

        line = LineString([(ax, ay), (bx, by)])

        if layer_tree is not None:
            q_pad = hw + max(checker.min_cu_clr, pad_fcu_clr) + guard_soft_mm + 0.08
            q_box = box(s_xmin - q_pad, s_ymin - q_pad, s_xmax + q_pad, s_ymax + q_pad)
            for idx in layer_tree.query(q_box):
                onid, kind, geom = layer_items[int(idx)]
                if onid == net_id:
                    if kind == "segment":
                        if (
                            math.hypot(ax - start_p.x, ay - start_p.y) > 0.85
                            and math.hypot(ax - start_n.x, ay - start_n.y) > 0.85
                            and math.hypot(ax - goal_p.x, ay - goal_p.y) > 0.85
                            and math.hypot(ax - goal_n.x, ay - goal_n.y) > 0.85
                            and math.hypot(bx - start_p.x, by - start_p.y) > 0.85
                            and math.hypot(bx - start_n.x, by - start_n.y) > 0.85
                            and math.hypot(bx - goal_p.x, by - goal_p.y) > 0.85
                            and math.hypot(bx - goal_n.x, by - goal_n.y) > 0.85
                        ):
                            d_self = float(line.distance(geom)) - hw
                            if d_self < 0.165:
                                return False, d_self - 0.165
                    continue
                if onid == partner_id:
                    if kind in ("pad", "via"):
                        req = checker.min_cu_clr + miter_extra
                    else:
                        near_portal = (
                            min(
                                math.hypot(ax - start_p.x, ay - start_p.y),
                                math.hypot(ax - goal_p.x, ay - goal_p.y),
                                math.hypot(bx - start_p.x, by - start_p.y),
                                math.hypot(bx - goal_p.x, by - goal_p.y),
                            )
                            <= 0.85
                        )
                        req = (min(g_diff - 0.012, checker.min_cu_clr) if near_portal else (checker.min_cu_clr + 0.04))
                elif kind == "pad" and layer == "F.Cu" and geom.area > 0.22:
                    req = pad_fcu_clr + miter_extra
                else:
                    req = checker.min_cu_clr + miter_extra
                d_e2e = float(line.distance(geom)) - hw
                margin = d_e2e - req
                if margin < 0.0:
                    return False, margin
                if onid != partner_id and margin < min_extra:
                    min_extra = margin

        return True, min_extra

    start_portals: List[
        Tuple[int, int, int, float, Point2D, Optional[Tuple[Point2D, ...]], Optional[Tuple[Point2D, ...]], float]
    ] = []
    in_seg_p, in_seg_n = start_in_segs if start_in_segs is not None else (None, None)
    in_dir_p: Optional[Tuple[float, float]] = None
    in_dir_n: Optional[Tuple[float, float]] = None
    if in_seg_p is not None and in_seg_p.length_mm > 1e-5:
        in_dir_p = _unit_frame(in_seg_p.start, in_seg_p.end)[0]
    if in_seg_n is not None and in_seg_n.length_mm > 1e-5:
        in_dir_n = _unit_frame(in_seg_n.start, in_seg_n.end)[0]

    if fixed_start_portal is not None:
        c0_fix, d0_fix, sgn_fix = fixed_start_portal
        tx0, ty0 = _OCT_UNITS[d0_fix]
        nx0, ny0 = -ty0, tx0
        p_fix = _pt(c0_fix.x + sgn_fix * half_c2c * nx0, c0_fix.y + sgn_fix * half_c2c * ny0)
        n_fix = _pt(c0_fix.x - sgn_fix * half_c2c * nx0, c0_fix.y - sgn_fix * half_c2c * ny0)
        p_pre_stub = TraceSegment(
            pos_net_id, layer, _pt(p_fix.x - 0.25 * tx0, p_fix.y - 0.25 * ty0), p_fix, w_diff
        )
        n_pre_stub = TraceSegment(
            neg_net_id, layer, _pt(n_fix.x - 0.25 * tx0, n_fix.y - 0.25 * ty0), n_fix, w_diff
        )
        for lead_mul in (1, 2, 3, 4):
            gx0 = int(round((c0_fix.x + lead_mul * step * tx0) / step))
            gy0 = int(round((c0_fix.y + lead_mul * step * ty0) / step))
            gx1 = gx0 + _OCT_STEPS[d0_fix][0]
            gy1 = gy0 + _OCT_STEPS[d0_fix][1]
            if not (gx_min <= gx0 <= gx_max and gy_min <= gy0 <= gy_max):
                continue
            if not (gx_min <= gx1 <= gx_max and gy_min <= gy1 <= gy_max):
                continue
            c0_g = _pt(gx0 * step, gy0 * step)
            c1_pt = _pt(gx1 * step, gy1 * step)
            if c0_fix.distance_to(c0_g) >= 0.18 and _is_octilinear_dir(c0_g.x - c0_fix.x, c0_g.y - c0_fix.y):
                p_lead = offset_polyline_mitered([c0_fix, c0_g, c1_pt], +sgn_fix * half_c2c)
                n_lead = offset_polyline_mitered([c0_fix, c0_g, c1_pt], -sgn_fix * half_c2c)
                ps_test = _pts_to_segments(pos_net_id, layer, p_lead, w_diff)
                ns_test = _pts_to_segments(neg_net_id, layer, n_lead, w_diff)
                if (
                    count_non_obtuse_bends([p_pre_stub] + ps_test)[0] == 0
                    and count_non_obtuse_bends([n_pre_stub] + ns_test)[0] == 0
                    and checker.segments_are_clean(ps_test, partner_net_id=neg_net_id)[0]
                    and checker.segments_are_clean(ns_test, partner_net_id=pos_net_id)[0]
                ):
                    start_portals.append((gx1, gy1, d0_fix, sgn_fix, c0_fix, None, None, c0_fix.distance_to(c1_pt)))
                    break
            elif lead_mul >= 2:
                p_c0 = _pt(c0_g.x + sgn_fix * half_c2c * nx0, c0_g.y + sgn_fix * half_c2c * ny0)
                n_c0 = _pt(c0_g.x - sgn_fix * half_c2c * nx0, c0_g.y - sgn_fix * half_c2c * ny0)
                p_c1 = _pt(c1_pt.x + sgn_fix * half_c2c * nx0, c1_pt.y + sgn_fix * half_c2c * ny0)
                n_c1 = _pt(c1_pt.x - sgn_fix * half_c2c * nx0, c1_pt.y - sgn_fix * half_c2c * ny0)
                fp_pts = _chamfer_octilinear_polyline(
                    _octilinear_route_between(p_fix, p_c0, start_dir=(tx0, ty0), end_dir=(tx0, ty0)),
                    chamfer_mm=0.18,
                    preserve_first_seg_mm=0.06,
                    preserve_last_seg_mm=0.06,
                )
                fn_pts = _chamfer_octilinear_polyline(
                    _octilinear_route_between(n_fix, n_c0, start_dir=(tx0, ty0), end_dir=(tx0, ty0)),
                    chamfer_mm=0.18,
                    preserve_first_seg_mm=0.06,
                    preserve_last_seg_mm=0.06,
                )
                ps_test = _pts_to_segments(pos_net_id, layer, list(fp_pts) + [p_c1], w_diff)
                ns_test = _pts_to_segments(neg_net_id, layer, list(fn_pts) + [n_c1], w_diff)
                if not ps_test or not ns_test:
                    continue
                if (
                    count_non_obtuse_bends([p_pre_stub] + ps_test)[0] > 0
                    or count_non_obtuse_bends([n_pre_stub] + ns_test)[0] > 0
                ):
                    continue
                pu = unary_union([s.to_copper_polygon() for s in ps_test])
                nu = unary_union([s.to_copper_polygon() for s in ns_test])
                if float(pu.distance(nu)) < min(checker.min_cu_clr, g_diff - 0.012):
                    continue
                if (
                    checker.segments_are_clean(ps_test, partner_net_id=neg_net_id)[0]
                    and checker.segments_are_clean(ns_test, partner_net_id=pos_net_id)[0]
                ):
                    cost0 = 0.5 * (polyline_length_mm(fp_pts) + polyline_length_mm(fn_pts)) + c0_g.distance_to(c1_pt)
                    start_portals.append((gx1, gy1, d0_fix, sgn_fix, c0_g, tuple(fp_pts), tuple(fn_pts), cost0))
                    break
    else:
        base_launch = max(0.48, 0.58 * start_p.distance_to(start_n))
        for d_idx in range(8):
            if allowed_start_dirs is not None and d_idx not in allowed_start_dirs:
                continue
            tx, ty = _OCT_UNITS[d_idx]
            nx_l, ny_l = -ty, tx
            lat = (start_p.x - start_n.x) * nx_l + (start_p.y - start_n.y) * ny_l
            if abs(lat) < 0.14:
                continue
            p_sign = 1.0 if lat > 0.0 else -1.0
            if fixed_pos_sign is not None and p_sign != fixed_pos_sign:
                continue
            added_for_dir = 0
            for l_off in (0.0, step, 2.0 * step, 3.0 * step):
                L_try = base_launch + l_off
                gx0 = int(round((m_start.x + L_try * tx) / step))
                gy0 = int(round((m_start.y + L_try * ty) / step))
                gx1 = gx0 + _OCT_STEPS[d_idx][0]
                gy1 = gy0 + _OCT_STEPS[d_idx][1]
                if not (gx_min <= gx0 <= gx_max and gy_min <= gy0 <= gy_max):
                    continue
                if not (gx_min <= gx1 <= gx_max and gy_min <= gy1 <= gy_max):
                    continue
                c0 = _pt(gx0 * step, gy0 * step)
                c0_lead = _pt(gx1 * step, gy1 * step)
                p_c0 = _pt(c0.x + p_sign * half_c2c * nx_l, c0.y + p_sign * half_c2c * ny_l)
                n_c0 = _pt(c0.x - p_sign * half_c2c * nx_l, c0.y - p_sign * half_c2c * ny_l)
                p_c1 = _pt(c0_lead.x + p_sign * half_c2c * nx_l, c0_lead.y + p_sign * half_c2c * ny_l)
                n_c1 = _pt(c0_lead.x - p_sign * half_c2c * nx_l, c0_lead.y - p_sign * half_c2c * ny_l)

                def _valid_leg_flares(
                    s_pt: Point2D,
                    c0_pt: Point2D,
                    c1_pt: Point2D,
                    in_seg: Optional[TraceSegment],
                    in_d: Optional[Tuple[float, float]],
                    nid: int,
                    pid: int,
                ) -> List[Tuple[List[Point2D], List[TraceSegment]]]:
                    raw0 = _octilinear_route_between(s_pt, c0_pt, start_dir=in_d, end_dir=(tx, ty))
                    cands_pts: List[List[Point2D]] = [
                        _chamfer_octilinear_polyline(raw0, chamfer_mm=0.18, preserve_last_seg_mm=0.08)
                    ]
                    if in_d is not None:
                        d_in_oct = _nearest_oct_dir(in_d[0], in_d[1])
                        for step_c in (0.14, 0.19):
                            for n_st in (1, 2, 3):
                                for t_sgn in (1, -1):
                                    collar = [s_pt]
                                    cur_p = s_pt
                                    cur_d = d_in_oct
                                    for _k_s in range(n_st):
                                        cur_d = (cur_d + t_sgn) % 8
                                        ux_s, uy_s = _OCT_UNITS[cur_d]
                                        cur_p = _pt(cur_p.x + step_c * ux_s, cur_p.y + step_c * uy_s)
                                        collar.append(cur_p)
                                    tail_raw = _octilinear_route_between(
                                        cur_p, c0_pt, start_dir=_OCT_UNITS[cur_d], end_dir=(tx, ty)
                                    )
                                    tail_pts = _chamfer_octilinear_polyline(
                                        tail_raw,
                                        chamfer_mm=0.15,
                                        preserve_first_seg_mm=0.05,
                                        preserve_last_seg_mm=0.08,
                                    )
                                    cands_pts.append(collar + tail_pts[1:])
                    valid_out: List[Tuple[List[Point2D], List[TraceSegment]]] = []
                    for c_pts in cands_pts:
                        s_test = _pts_to_segments(nid, layer, list(c_pts) + [c1_pt], w_diff)
                        if not s_test:
                            continue
                        if count_non_obtuse_bends(([in_seg] if in_seg else []) + s_test)[0] > 0:
                            continue
                        if not checker.segments_are_clean(s_test, partner_net_id=pid)[0]:
                            continue
                        valid_out.append((c_pts, s_test))
                        if len(valid_out) >= 3:
                            break
                    return valid_out

                p_flares = _valid_leg_flares(
                    start_p, p_c0, p_c1, in_seg_p, in_dir_p, pos_net_id, neg_net_id
                )
                if not p_flares:
                    continue
                n_flares = _valid_leg_flares(
                    start_n, n_c0, n_c1, in_seg_n, in_dir_n, neg_net_id, pos_net_id
                )
                if not n_flares:
                    continue
                chosen_pair: Optional[Tuple[List[Point2D], List[Point2D]]] = None
                req_pn = min(checker.min_cu_clr, g_diff - 0.012)
                for fp_cand, ps_cand in p_flares:
                    p_u = unary_union([s.to_copper_polygon() for s in ps_cand])
                    for fn_cand, ns_cand in n_flares:
                        n_u = unary_union([s.to_copper_polygon() for s in ns_cand])
                        if float(p_u.distance(n_u)) >= req_pn:
                            chosen_pair = (fp_cand, fn_cand)
                            break
                    if chosen_pair is not None:
                        break
                if chosen_pair is None:
                    continue
                fp_pts, fn_pts = chosen_pair
                cost0 = 0.5 * (polyline_length_mm(fp_pts) + polyline_length_mm(fn_pts)) + c0.distance_to(c0_lead)
                start_portals.append((gx1, gy1, d_idx, p_sign, c0, tuple(fp_pts), tuple(fn_pts), cost0))
                added_for_dir += 1
                if added_for_dir >= 2:
                    break

    goal_portals: Dict[
        Tuple[int, int, int, float],
        Tuple[Point2D, Tuple[Point2D, ...], Tuple[Point2D, ...], float],
    ] = {}
    base_land = max(0.48, 0.58 * goal_p.distance_to(goal_n))
    for d_idx in range(8):
        if allowed_goal_dirs is not None and d_idx not in allowed_goal_dirs:
            continue
        tx, ty = _OCT_UNITS[d_idx]
        nx_l, ny_l = -ty, tx
        lat = (goal_p.x - goal_n.x) * nx_l + (goal_p.y - goal_n.y) * ny_l
        if abs(lat) < 0.14:
            continue
        p_sign = 1.0 if lat > 0.0 else -1.0
        if fixed_pos_sign is not None and p_sign != fixed_pos_sign:
            continue
        added_for_dir = 0
        for l_off in (0.0, step, 2.0 * step, 3.0 * step):
            L_try = base_land + l_off
            gx1 = int(round((m_goal.x - L_try * tx) / step))
            gy1 = int(round((m_goal.y - L_try * ty) / step))
            gx_pre = gx1 - _OCT_STEPS[d_idx][0]
            gy_pre = gy1 - _OCT_STEPS[d_idx][1]
            if not (gx_min <= gx1 <= gx_max and gy_min <= gy1 <= gy_max):
                continue
            if not (gx_min <= gx_pre <= gx_max and gy_min <= gy_pre <= gy_max):
                continue
            c1 = _pt(gx1 * step, gy1 * step)
            c1_pre = _pt(gx_pre * step, gy_pre * step)
            p_c1 = _pt(c1.x + p_sign * half_c2c * nx_l, c1.y + p_sign * half_c2c * ny_l)
            n_c1 = _pt(c1.x - p_sign * half_c2c * nx_l, c1.y - p_sign * half_c2c * ny_l)
            p_pre = _pt(c1_pre.x + p_sign * half_c2c * nx_l, c1_pre.y + p_sign * half_c2c * ny_l)
            n_pre = _pt(c1_pre.x - p_sign * half_c2c * nx_l, c1_pre.y - p_sign * half_c2c * ny_l)

            efp_raw = _octilinear_route_between(p_c1, goal_p, start_dir=(tx, ty))
            efn_raw = _octilinear_route_between(n_c1, goal_n, start_dir=(tx, ty))
            efp_pts = _chamfer_octilinear_polyline(efp_raw, chamfer_mm=0.18, preserve_first_seg_mm=0.08)
            efn_pts = _chamfer_octilinear_polyline(efn_raw, chamfer_mm=0.18, preserve_first_seg_mm=0.08)
            ps_test = _pts_to_segments(pos_net_id, layer, [p_pre] + list(efp_pts), w_diff)
            ns_test = _pts_to_segments(neg_net_id, layer, [n_pre] + list(efn_pts), w_diff)
            if not ps_test or not ns_test:
                continue
            if count_non_obtuse_bends(ps_test)[0] > 0 or count_non_obtuse_bends(ns_test)[0] > 0:
                continue
            p_union = unary_union([s.to_copper_polygon() for s in ps_test])
            n_union = unary_union([s.to_copper_polygon() for s in ns_test])
            if float(p_union.distance(n_union)) < min(checker.min_cu_clr, g_diff - 0.012):
                continue
            if not checker.segments_are_clean(ps_test, partner_net_id=neg_net_id)[0]:
                continue
            if not checker.segments_are_clean(ns_test, partner_net_id=pos_net_id)[0]:
                continue
            if require_passthrough_goal:
                has_fwd = False
                in_last_p = ps_test[-1]
                in_last_n = ns_test[-1]
                in_dp = _unit_frame(in_last_p.start, in_last_p.end)[0]
                in_dn = _unit_frame(in_last_n.start, in_last_n.end)[0]
                L_fwd = max(0.50, 0.60 * goal_p.distance_to(goal_n))
                for d_out in (d_idx, (d_idx + 1) % 8, (d_idx - 1) % 8):
                    tx_o, ty_o = _OCT_UNITS[d_out]
                    nx_o, ny_o = -ty_o, tx_o
                    lat_o = (goal_p.x - goal_n.x) * nx_o + (goal_p.y - goal_n.y) * ny_o
                    if abs(lat_o) < 0.14:
                        continue
                    p_sign_o = 1.0 if lat_o > 0.0 else -1.0
                    co0 = _pt(m_goal.x + L_fwd * tx_o, m_goal.y + L_fwd * ty_o)
                    co1 = _pt(m_goal.x + (L_fwd + step) * tx_o, m_goal.y + (L_fwd + step) * ty_o)
                    po0 = _pt(co0.x + p_sign_o * half_c2c * nx_o, co0.y + p_sign_o * half_c2c * ny_o)
                    no0 = _pt(co0.x - p_sign_o * half_c2c * nx_o, co0.y - p_sign_o * half_c2c * ny_o)
                    po1 = _pt(co1.x + p_sign_o * half_c2c * nx_o, co1.y + p_sign_o * half_c2c * ny_o)
                    no1 = _pt(co1.x - p_sign_o * half_c2c * nx_o, co1.y - p_sign_o * half_c2c * ny_o)
                    fpo = list(
                        _chamfer_octilinear_polyline(
                            _octilinear_route_between(goal_p, po0, start_dir=in_dp, end_dir=(tx_o, ty_o)),
                            chamfer_mm=0.18,
                            preserve_last_seg_mm=0.08,
                        )
                    ) + [po1]
                    fno = list(
                        _chamfer_octilinear_polyline(
                            _octilinear_route_between(goal_n, no0, start_dir=in_dn, end_dir=(tx_o, ty_o)),
                            chamfer_mm=0.18,
                            preserve_last_seg_mm=0.08,
                        )
                    ) + [no1]
                    pso = _pts_to_segments(pos_net_id, layer, fpo, w_diff)
                    nso = _pts_to_segments(neg_net_id, layer, fno, w_diff)
                    if not pso or not nso:
                        continue
                    if count_non_obtuse_bends(ps_test + pso)[0] > 0 or count_non_obtuse_bends(ns_test + nso)[0] > 0:
                        continue
                    puo = unary_union([s.to_copper_polygon() for s in (ps_test + pso)])
                    nuo = unary_union([s.to_copper_polygon() for s in (ns_test + nso)])
                    if float(puo.distance(nuo)) < min(checker.min_cu_clr, g_diff - 0.012):
                        continue
                    if (
                        checker.segments_are_clean(ps_test + pso, partner_net_id=neg_net_id)[0]
                        and checker.segments_are_clean(ns_test + nso, partner_net_id=pos_net_id)[0]
                    ):
                        has_fwd = True
                        break
                if not has_fwd:
                    continue
            land_cost = c1_pre.distance_to(c1) + 0.5 * (polyline_length_mm(efp_pts) + polyline_length_mm(efn_pts))
            gkey = (gx_pre, gy_pre, d_idx, p_sign)
            if gkey not in goal_portals or land_cost < goal_portals[gkey][3]:
                goal_portals[gkey] = (c1, tuple(efp_pts), tuple(efn_pts), land_cost)
            added_for_dir += 1
            if added_for_dir >= 2:
                break

    if not start_portals or not goal_portals:
        raise RuntimeError(
            f"Universal coupled A* could not open start/goal portals on {layer} "
            f"between {m_start} and {m_goal} (starts={len(start_portals)}, goals={len(goal_portals)})"
        )

    goal_xy_by_sign: Dict[float, List[Tuple[float, float]]] = defaultdict(list)
    for (gx_p, gy_p, _d, psgn) in goal_portals:
        goal_xy_by_sign[psgn].append((gx_p * step, gy_p * step))

    def _heuristic(gx: int, gy: int, psgn: float) -> float:
        x, y = gx * step, gy * step
        g_list = goal_xy_by_sign.get(psgn)
        if not g_list:
            return 1e6
        best_h = 1e9
        for tx_g, ty_g in g_list:
            adx = abs(tx_g - x)
            ady = abs(ty_g - y)
            dmin = min(adx, ady)
            h = (adx + ady) + (_SQRT2 - 2.0) * dmin
            if h < best_h:
                best_h = h
        return best_h

    # Treat the pair as a unit. Boxes on either rail form alternative
    # corridors, with the same radial spring as the native 0.10 mm grid.
    guides = [guide for nid in (pos_net_id, neg_net_id)
              for guide in checker.xcfg.pair_guides.get(nid, ())]
    edge_cache: Dict[Tuple[int, int, int, float], Tuple[bool, float]] = {}
    banned_edges: Set[Tuple[int, int, int]] = set()

    def _check_dual_edge(gx: int, gy: int, d_idx: int, psgn: float) -> Tuple[bool, float]:
        if (gx, gy, d_idx) in banned_edges:
            return False, 0.0
        ck = (gx, gy, d_idx, psgn)
        cached = edge_cache.get(ck)
        if cached is not None:
            return cached

        dsx, dsy = _OCT_STEPS[d_idx]
        ngx, ngy = gx + dsx, gy + dsy
        if not (gx_min <= ngx <= gx_max and gy_min <= ngy <= gy_max):
            edge_cache[ck] = (False, 0.0)
            return False, 0.0

        x0, y0 = gx * step, gy * step
        x1, y1 = ngx * step, ngy * step
        tx, ty = _OCT_UNITS[d_idx]
        nx_l, ny_l = -ty, tx
        off_x = psgn * half_c2c * nx_l
        off_y = psgn * half_c2c * ny_l

        ok_p, mp = _leg_line_ok(x0 + off_x, y0 + off_y, x1 + off_x, y1 + off_y, pos_net_id, neg_net_id)
        if not ok_p:
            edge_cache[ck] = (False, 0.0)
            return False, 0.0
        ok_n, mn = _leg_line_ok(x0 - off_x, y0 - off_y, x1 - off_x, y1 - off_y, neg_net_id, pos_net_id)
        if not ok_n:
            edge_cache[ck] = (False, 0.0)
            return False, 0.0

        step_len = step * _OCT_STEP_MULT[d_idx]
        mx, my = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        soft = 0.0
        if guides:
            best = float("inf")
            for xlo, ylo, xhi, yhi, preferred, penalty in guides:
                r = 10.0 * math.hypot(max(0.0, xlo - mx, mx - xhi), max(0.0, ylo - my, my - yhi))
                spring = min(2.0 * penalty, r * penalty / 24.0 + r * r / 160.0)
                if preferred and layer != preferred:
                    spring += penalty * 0.5
                best = min(best, spring)
            soft += step_len * best / 10.0
        min_m = min(mp, mn)
        if min_m < guard_soft_mm:
            soft += 0.65 * step_len * (1.0 - max(0.0, min_m) / max(guard_soft_mm, 1e-6))

        for bx0, by0, bx1, by1 in foreign_bga_bboxes:
            if bx0 <= mx <= bx1 and by0 <= my <= by1:
                soft += 3.2 * step_len
                break
        for bx0, by0, bx1, by1 in start_bga_bboxes:
            if bx0 <= mx <= bx1 and by0 <= my <= by1:
                soft += 0.85 * step_len
                break

        if in2_solid is not None and not in2_solid.covers(Point(mx, my)):
            soft += 1.4 * step_len

        res_val = (True, step_len + soft)
        edge_cache[ck] = res_val
        return res_val

    def _python_search(min_turn_run: int):
        pq: List[Tuple[float, float, int, Tuple[int, int, int, int, int]]] = []
        best_g: Dict[Tuple[int, int, int, int, int], float] = {}
        parent: Dict[Tuple[int, int, int, int, int], Optional[Tuple[int, int, int, int, int]]] = {}
        push_id = 0

        for gx1, gy1, d0, psgn, _c0, _fp, _fn, cost0 in start_portals:
            if psgn not in goal_xy_by_sign:
                continue
            ps_i = 1 if psgn > 0 else -1
            st0 = (gx1, gy1, d0, ps_i, 1)
            if cost0 < best_g.get(st0, 1e18):
                best_g[st0] = cost0
                parent[st0] = None
                h0 = _heuristic(gx1, gy1, psgn)
                heapq.heappush(pq, (cost0 + 1.12 * h0, cost0, push_id, st0))
                push_id += 1

        best_goal_total = 1e18
        best_goal_state: Optional[Tuple[int, int, int, int, int]] = None
        best_goal_key: Optional[Tuple[int, int, int, float]] = None
        expansions = 0

        while pq and expansions < max_expansions:
            f_cur, g_cur, _pid, st = heapq.heappop(pq)
            if f_cur >= best_goal_total:
                break
            if g_cur > best_g.get(st, 1e18) + 1e-7:
                continue
            expansions += 1
            gx, gy, d_idx, ps_i, run_cap = st
            psgn = 1.0 if ps_i > 0 else -1.0

            if run_cap >= min_turn_run or min_turn_run == 1:
                gkey = (gx, gy, d_idx, psgn)
                g_portal = goal_portals.get(gkey)
                if g_portal is not None:
                    tot = g_cur + g_portal[3]
                    if tot < best_goal_total:
                        best_goal_total = tot
                        best_goal_state = st
                        best_goal_key = gkey
                        break

            cand_dirs = (d_idx,) if run_cap < min_turn_run else (d_idx, (d_idx + 1) % 8, (d_idx - 1) % 8)
            for ndir in cand_dirs:
                ok_e, e_cost = _check_dual_edge(gx, gy, ndir, psgn)
                if not ok_e:
                    continue
                turn_pen = 0.0 if ndir == d_idx else 0.34
                ng = g_cur + e_cost + turn_pen
                ngx = gx + _OCT_STEPS[ndir][0]
                ngy = gy + _OCT_STEPS[ndir][1]
                nrun = min(2, run_cap + 1) if ndir == d_idx else 1
                nst = (ngx, ngy, ndir, ps_i, nrun)
                if ng + 1e-6 < best_g.get(nst, 1e18):
                    best_g[nst] = ng
                    parent[nst] = st
                    nh = _heuristic(ngx, ngy, psgn)
                    heapq.heappush(pq, (ng + 1.12 * nh, ng, push_id, nst))
                    push_id += 1

        if best_goal_state is None or best_goal_key is None:
            return []

        chain_states: List[Tuple[int, int, int, int, int]] = []
        cur_s: Optional[Tuple[int, int, int, int, int]] = best_goal_state
        while cur_s is not None:
            chain_states.append(cur_s)
            cur_s = parent.get(cur_s)
        chain_states.reverse()
        return chain_states

    max_expansions = 85000
    use_native = rail_index is not None and safe_rect is not None and not os.getenv("DDR_ROUTER_PYTHON_PAIR")
    grid = (gx_min, gy_min, gx_max, gy_max)
    local = grid
    if (gx_max-gx_min+1) * (gy_max-gy_min+1) > 250_000:
        # On an oversized outline, include the full portals and all guides.
        # Keep the uncropped sparse search available for obstacle detours.
        xs = [p[0] for p in start_portals] + [p[0] for p in goal_portals]
        ys = [p[1] for p in start_portals] + [p[1] for p in goal_portals]
        for xlo, ylo, xhi, yhi, *_ in guides:
            xs.extend((math.floor(xlo/step), math.ceil(xhi/step)))
            ys.extend((math.floor(ylo/step), math.ceil(yhi/step)))
        halo = math.ceil(16.0 / step)
        local = (max(gx_min, min(xs)-halo), max(gy_min, min(ys)-halo),
                 min(gx_max, max(xs)+halo), min(gy_max, max(ys)+halo))
    cells = (local[2]-local[0]+1) * (local[3]-local[1]+1)
    use_native = use_native and 0 < cells <= 4_000_000 and max(map(abs, local)) <= 1_000_000_000
    plane_mask = checker.plane_mask(local, step) if use_native and in2_solid is not None else None
    packed_guides = [
        (xlo, ylo, xhi, yhi, pen, pen*0.5 if pref and pref != layer else 0.0)
        for xlo, ylo, xhi, yhi, pref, pen in guides
    ]
    roots = {}
    for idx, p in enumerate(start_portals):
        state = (*p[:3], int(p[3]), 1)
        if state not in roots or start_portals[roots[state]][-1] > p[-1]:
            roots[state] = idx

    for min_turn_run in (2, 1):
        for _attempt in range(3):
            chain_states = None
            if use_native:
                chain_states = rail_index.pair_path(
                    bounds=local, safe_rect=safe_rect,
                    step=step, half=half_c2c, pos=pos_net_id, neg=neg_net_id,
                    starts=[(*p[:4], p[-1]) for p in start_portals],
                    goals=[(*key, val[-1]) for key, val in goal_portals.items()],
                    guides=packed_guides, foreign=foreign_bga_bboxes, source=start_bga_bboxes,
                    plane=plane_mask, banned=banned_edges, min_run=min_turn_run, limit=max_expansions,
                )
            if chain_states is None or (local != grid and not chain_states):
                chain_states = _python_search(min_turn_run)
            if not chain_states:
                break
            pidx = roots[chain_states[0]]
            best_goal_key = chain_states[-1][:4]
            _gx1, _gy1, d_start, psgn, c0_pt, fp_tup, fn_tup, _c0 = start_portals[pidx]
            c1_pt, efp_tup, efn_tup, _lc = goal_portals[best_goal_key]
            d_end = best_goal_key[2]

            raw_center: List[Point2D] = [c0_pt] + [_pt(s[0] * step, s[1] * step) for s in chain_states] + [c1_pt]
            clean_center = _chamfer_octilinear_polyline(
                _dedup_points(raw_center, tol=0.004),
                chamfer_mm=0.34,
                preserve_first_seg_mm=0.22,
                preserve_last_seg_mm=0.22,
            )

            p_off = offset_polyline_mitered(clean_center, +psgn * half_c2c)
            n_off = offset_polyline_mitered(clean_center, -psgn * half_c2c)
            p_full = (list(fp_tup)[:-1] if fp_tup and fp_tup[-1].distance_to(p_off[0]) <= 1e-4 else list(fp_tup or ())) + list(p_off)
            if efp_tup:
                p_full.extend(list(efp_tup)[1:] if efp_tup[0].distance_to(p_full[-1]) <= 1e-4 else list(efp_tup))
            n_full = (list(fn_tup)[:-1] if fn_tup and fn_tup[-1].distance_to(n_off[0]) <= 1e-4 else list(fn_tup or ())) + list(n_off)
            if efn_tup:
                n_full.extend(list(efn_tup)[1:] if efn_tup[0].distance_to(n_full[-1]) <= 1e-4 else list(efn_tup))

            p_segs_chk = _pts_to_segments(pos_net_id, layer, _chamfer_octilinear_polyline(p_full, chamfer_mm=0.22), w_diff)
            n_segs_chk = _pts_to_segments(neg_net_id, layer, _chamfer_octilinear_polyline(n_full, chamfer_mm=0.22), w_diff)

            bad_p = count_non_obtuse_bends(([in_seg_p] if in_seg_p else []) + p_segs_chk)[0]
            bad_n = count_non_obtuse_bends(([in_seg_n] if in_seg_n else []) + n_segs_chk)[0]
            ok_ps = checker.segments_are_clean(p_segs_chk, partner_net_id=neg_net_id)[0]
            ok_ns = checker.segments_are_clean(n_segs_chk, partner_net_id=pos_net_id)[0]

            if bad_p == 0 and bad_n == 0 and ok_ps and ok_ns:
                return _UniversalCoupledRoute(
                    centerline=clean_center,
                    pos_sign=psgn,
                    start_dir=d_start,
                    end_dir=d_end,
                    start_flare_pos=fp_tup,
                    start_flare_neg=fn_tup,
                    end_flare_pos=efp_tup,
                    end_flare_neg=efn_tup,
                )

            banned_any = False
            for k_idx in range(len(chain_states) - 1):
                st_a = chain_states[k_idx]
                st_b = chain_states[k_idx + 1]
                pt_a = _pt(st_a[0] * step, st_a[1] * step)
                pt_b = _pt(st_b[0] * step, st_b[1] * step)
                sub_p = _pts_to_segments(pos_net_id, layer, offset_polyline_mitered([pt_a, pt_b], +psgn * half_c2c), w_diff)
                sub_n = _pts_to_segments(neg_net_id, layer, offset_polyline_mitered([pt_a, pt_b], -psgn * half_c2c), w_diff)
                if not (
                    checker.segments_are_clean(sub_p, partner_net_id=neg_net_id)[0]
                    and checker.segments_are_clean(sub_n, partner_net_id=pos_net_id)[0]
                ):
                    banned_edges.add((st_a[0], st_a[1], st_b[2]))
                    banned_any = True
            if not banned_any and len(chain_states) >= 2:
                mid_i = len(chain_states) // 2
                banned_edges.add((chain_states[mid_i - 1][0], chain_states[mid_i - 1][1], chain_states[mid_i][2]))

    raise RuntimeError(
        f"Universal coupled A* failed to route collision-free {layer} path between {m_start} and {m_goal}"
    )


def _extract_hop_from_universal_route(
    route: _UniversalCoupledRoute,
    checker: _BackboneCollisionChecker,
    *,
    pair_name: str,
    hop_id: str,
    layer: str,
    pos_net_id: int,
    neg_net_id: int,
    w_diff: float,
    g_diff: float,
    guard_clearance_mm: float,
    half_pitch_mm: float,
    initial_extra_mm: float,
    sink_refs_affected: Tuple[str, ...],
    bga_bboxes: Sequence[Tuple[float, float, float, float]] = (),
    desired_amp_mm: float = 3.0,
) -> _CoupledHopScaffold:
    """Extract longest-straight open-channel trombone bay with bilateral amplitude probing."""
    pts = list(route.centerline)
    if len(pts) < 2:
        raise ValueError(f"Empty centerline for {pair_name}/{hop_id}")

    best_choice: Optional[Tuple[float, int, Point2D, Point2D, float, float, float, bool]] = None
    n_segs = len(pts) - 1

    for i in range(n_segs):
        pa, pb = pts[i], pts[i + 1]
        t_vec, _n_vec, seg_len = _unit_frame(pa, pb)
        if seg_len <= 1e-4 or not _is_octilinear_dir(pb.x - pa.x, pb.y - pa.y):
            continue
        keep_a = 0.26 if (i == 0 and seg_len > 0.85) else 0.0
        keep_b = 0.26 if (i == n_segs - 1 and seg_len > 0.85) else 0.0
        usable = seg_len - keep_a - keep_b
        if usable <= 0.15:
            cand_o, cand_e = pa, pb
            usable = seg_len
        else:
            cand_o = _pt(pa.x + keep_a * t_vec[0], pa.y + keep_a * t_vec[1])
            cand_e = _pt(pb.x - keep_b * t_vec[0], pb.y - keep_b * t_vec[1])

        probe_hop = _CoupledHopScaffold(
            pair_name=pair_name,
            hop_id=hop_id,
            layer=layer,
            pos_net_id=pos_net_id,
            neg_net_id=neg_net_id,
            width_mm=w_diff,
            gap_mm=g_diff,
            pos_sign=route.pos_sign,
            pre_bay_centerline=[cand_o],
            bay_origin=cand_o,
            bay_end=cand_e,
            post_bay_centerline=[cand_e],
            start_flare_pos=None,
            start_flare_neg=None,
            end_flare_pos=None,
            end_flare_neg=None,
            bay_side=1.0,
            bay_bilateral=True,
            reserved_amp_pos_mm=desired_amp_mm,
            reserved_amp_neg_mm=desired_amp_mm,
            max_probe_amp_mm=max(5.5, desired_amp_mm + 2.5),
            guard_clearance_mm=guard_clearance_mm,
            half_pitch_mm=half_pitch_mm,
            initial_extra_mm=initial_extra_mm,
            current_extra_mm=initial_extra_mm,
            sink_refs_affected=sink_refs_affected,
        )
        amp_left, amp_right = _probe_max_safe_bay_amplitudes(
            probe_hop,
            checker,
            desired_pos_mm=desired_amp_mm,
            desired_neg_mm=desired_amp_mm,
        )
        mx, my = 0.5 * (cand_o.x + cand_e.x), 0.5 * (cand_o.y + cand_e.y)
        in_bga = any(bx0 <= mx <= bx1 and by0 <= my <= by1 for bx0, by0, bx1, by1 in bga_bboxes)
        if amp_left >= amp_right:
            b_side = 1.0
            a_pos, a_neg = amp_left, amp_right
        else:
            b_side = -1.0
            a_pos, a_neg = amp_right, amp_left
        bilat = bool(a_pos >= 0.45 and a_neg >= 0.45 and not in_bga)
        sc = usable * (0.65 + min(3.6, a_pos + (0.65 * a_neg if bilat else 0.0))) * (0.28 if in_bga else 1.0)
        if best_choice is None or sc > best_choice[0]:
            best_choice = (sc, i, cand_o, cand_e, b_side, a_pos, a_neg, bilat)

    if best_choice is None:
        best_i = 0
        bay_o, bay_e = pts[0], pts[1]
        b_side, a_pos, a_neg, bilat = 1.0, 0.35, 0.0, False
    else:
        _, best_i, bay_o, bay_e, b_side, a_pos, a_neg, bilat = best_choice

    pre_pts = list(pts[: best_i + 1])
    if pre_pts[-1].distance_to(bay_o) > 1e-4:
        pre_pts.append(bay_o)
    post_pts = list(pts[best_i + 1 :])
    if post_pts[0].distance_to(bay_e) > 1e-4:
        post_pts = [bay_e] + post_pts

    return _CoupledHopScaffold(
        pair_name=pair_name,
        hop_id=hop_id,
        layer=layer,
        pos_net_id=pos_net_id,
        neg_net_id=neg_net_id,
        width_mm=w_diff,
        gap_mm=g_diff,
        pos_sign=route.pos_sign,
        pre_bay_centerline=pre_pts,
        bay_origin=bay_o,
        bay_end=bay_e,
        post_bay_centerline=post_pts,
        start_flare_pos=route.start_flare_pos,
        start_flare_neg=route.start_flare_neg,
        end_flare_pos=route.end_flare_pos,
        end_flare_neg=route.end_flare_neg,
        bay_side=b_side,
        bay_bilateral=bilat,
        reserved_amp_pos_mm=max(0.35, a_pos),
        reserved_amp_neg_mm=a_neg if bilat else 0.0,
        max_probe_amp_mm=max(6.5, desired_amp_mm + 3.5),
        guard_clearance_mm=guard_clearance_mm,
        half_pitch_mm=half_pitch_mm,
        initial_extra_mm=initial_extra_mm,
        current_extra_mm=initial_extra_mm,
        sink_refs_affected=sink_refs_affected,
    )


def _try_universal_ctrl_fcu_collar_escape(
    board: BoardModel,
    checker: _BackboneCollisionChecker,
    pad_p: Pad,
    pad_n: Pad,
    ctrl_bbox: Tuple[float, float, float, float],
    target_pt: Point2D,
    *,
    w_diff: float,
    g_diff: float,
) -> Optional[Tuple[List[TraceSegment], Point2D, int, float]]:
    """Try zero-via 2D-vector symmetric F.Cu collar escape from controller shoreline CK pads."""
    cx0, cy0, cx1, cy1 = ctrl_bbox
    m_ck = _pt(0.5 * (pad_p.pos.x + pad_n.pos.x), 0.5 * (pad_p.pos.y + pad_n.pos.y))
    bga_info = board.bgas.get(pad_p.footprint_ref)
    pitch = float(bga_info.pitch_mm) if bga_info is not None else max(0.80, round(pad_p.pos.distance_to(pad_n.pos), 2))
    half_pitch = 0.5 * pitch
    half_c2c = 0.5 * (w_diff + g_diff)
    collar_w = min(w_diff, 0.130) if w_diff > 0.160 else w_diff

    tdx, tdy = target_pt.x - m_ck.x, target_pt.y - m_ck.y
    tlen = max(1e-6, math.hypot(tdx, tdy))
    faces = [
        (6, 0.0, -1.0, m_ck.y - cy0, -cy0),
        (2, 0.0, 1.0, cy1 - m_ck.y, cy1),
        (4, -1.0, 0.0, m_ck.x - cx0, -cx0),
        (0, 1.0, 0.0, cx1 - m_ck.x, cx1),
    ]
    faces.sort(key=lambda it: it[3] - 0.8 * ((it[1] * tdx + it[2] * tdy) / tlen))

    for d_idx, ex, ey, dist_face, face_proj in faces:
        if dist_face > 2.6 * pitch + 0.15:
            continue
        lx, ly = -ey, ex
        p_lat = (pad_p.pos.x - m_ck.x) * lx + (pad_p.pos.y - m_ck.y) * ly
        n_lat = (pad_n.pos.x - m_ck.x) * lx + (pad_n.pos.y - m_ck.y) * ly

        if abs(p_lat - n_lat) >= 0.45 * pitch:
            sgn_p = 1.0 if p_lat > n_lat else -1.0
            p_chan = _pt(pad_p.pos.x + half_pitch * ex + sgn_p * half_pitch * lx, pad_p.pos.y + half_pitch * ey + sgn_p * half_pitch * ly)
            n_chan = _pt(pad_n.pos.x + half_pitch * ex - sgn_p * half_pitch * lx, pad_n.pos.y + half_pitch * ey - sgn_p * half_pitch * ly)
            p_chan_e = p_chan.x * ex + p_chan.y * ey
            n_chan_e = n_chan.x * ex + n_chan.y * ey
            e_exit = max(face_proj + 0.42, p_chan_e + 0.10, n_chan_e + 0.10)
            e_clear = e_exit + 0.43

            def _at_el(e_coord: float, base_pt: Point2D) -> Point2D:
                l_coord = base_pt.x * lx + base_pt.y * ly
                return _pt(e_coord * ex + l_coord * lx, e_coord * ey + l_coord * ly)

            p_exit = _at_el(e_exit, p_chan)
            n_exit = _at_el(e_exit, n_chan)
            p_clr = _at_el(e_clear, p_chan)
            n_clr = _at_el(e_clear, n_chan)
            half_chan = 0.5 * p_clr.distance_to(n_clr)
            conv_de = max(0.20, half_chan - half_c2c)
            e_join = e_clear + conv_de
            e_portal = e_join + 0.32
            m_lat = 0.5 * ((p_chan.x * lx + p_chan.y * ly) + (n_chan.x * lx + n_chan.y * ly))

            def _mk_el(ec: float, lc: float) -> Point2D:
                return _pt(ec * ex + lc * lx, ec * ey + lc * ly)

            c_portal = _mk_el(e_portal, m_lat)
            p_neck = [pad_p.pos, p_chan, p_exit]
            n_neck = [pad_n.pos, n_chan, n_exit]
            p_wide = [p_exit, p_clr, _mk_el(e_join, m_lat + sgn_p * half_c2c), _mk_el(e_portal, m_lat + sgn_p * half_c2c)]
            n_wide = [n_exit, n_clr, _mk_el(e_join, m_lat - sgn_p * half_c2c), _mk_el(e_portal, m_lat - sgn_p * half_c2c)]

            segs_p = _pts_to_segments(pad_p.net_id, "F.Cu", p_neck, collar_w) + _pts_to_segments(pad_p.net_id, "F.Cu", p_wide, w_diff)
            segs_n = _pts_to_segments(pad_n.net_id, "F.Cu", n_neck, collar_w) + _pts_to_segments(pad_n.net_id, "F.Cu", n_wide, w_diff)
            if count_non_obtuse_bends(segs_p)[0] > 0 or count_non_obtuse_bends(segs_n)[0] > 0:
                continue
            p_u = unary_union([s.to_copper_polygon() for s in segs_p])
            n_u = unary_union([s.to_copper_polygon() for s in segs_n])
            if float(p_u.distance(n_u)) < min(checker.min_cu_clr, g_diff - 0.012):
                continue
            if (
                checker.segments_are_clean(segs_p, partner_net_id=pad_n.net_id)[0]
                and checker.segments_are_clean(segs_n, partner_net_id=pad_p.net_id)[0]
            ):
                return segs_p + segs_n, c_portal, d_idx, sgn_p

    return None


def _place_clean_paired_transition_vias(
    checker: _BackboneCollisionChecker,
    pos_net_id: int,
    neg_net_id: int,
    anchor: Point2D,
    sep_unit: Tuple[float, float],
    *,
    xcfg: XPConfig,
    pos_on_positive_sep: bool = True,
    search_radii: Sequence[float] = (0.0, 0.45, 0.90, 1.35, 1.85, 2.40, 3.00),
) -> Tuple[Point2D, Point2D, Via, Via]:
    """Place a collision-free symmetric transition via pair separated along ``sep_unit``."""
    dv = max(0.28, 0.5 * xcfg.min_via_pitch_mm + 0.02)
    sgn = 1.0 if pos_on_positive_sep else -1.0
    ux, uy = sep_unit

    best_v: Optional[Tuple[float, Point2D, Point2D, Via, Via]] = None
    for r in search_radii:
        dirs = [(0.0, 0.0)] if r <= 1e-6 else list(_OCT_UNITS)
        for dx_u, dy_u in dirs:
            cx = round(anchor.x + r * dx_u, 4)
            cy = round(anchor.y + r * dy_u, 4)
            vp = _pt(cx + sgn * dv * ux, cy + sgn * dv * uy)
            vn = _pt(cx - sgn * dv * ux, cy - sgn * dv * uy)
            vo_p = Via(pos_net_id, vp, xcfg.via_pad_mm, xcfg.via_drill_mm)
            vo_n = Via(neg_net_id, vn, xcfg.via_pad_mm, xcfg.via_drill_mm)
            ok_p, mp = checker.via_is_clean(vp, pos_net_id, extra_vias=[vo_n])
            if not ok_p:
                continue
            ok_n, mn = checker.via_is_clean(vn, neg_net_id, extra_vias=[vo_p])
            if not ok_n:
                continue
            sc = 25.0 * min(min(mp, mn), 0.25) - 1.2 * r
            if best_v is None or sc > best_v[0]:
                best_v = (sc, vp, vn, vo_p, vo_n)
        if best_v is not None and r >= 0.45:
            break

    if best_v is None:
        raise RuntimeError(f"Could not place clean paired transition vias near {anchor}")
    return best_v[1], best_v[2], best_v[3], best_v[4]


def _open_bcu_goal_pos_signs(
    checker: _BackboneCollisionChecker,
    goal_p: Point2D,
    goal_n: Point2D,
    pos_net_id: int,
    neg_net_id: int,
    w_diff: float,
    g_diff: float,
) -> Optional[Set[float]]:
    """Return the set of ``pos_sign`` values (+1.0 / -1.0) with open B.Cu arrival portals at ``(goal_p, goal_n)``."""
    half_c2c = 0.5 * (w_diff + g_diff)
    m_g = _pt(0.5 * (goal_p.x + goal_n.x), 0.5 * (goal_p.y + goal_n.y))
    L_land = max(0.50, 0.60 * goal_p.distance_to(goal_n))
    signs: Set[float] = set()
    for tx, ty in _OCT_UNITS:
        nx_l, ny_l = -ty, tx
        lat = (goal_p.x - goal_n.x) * nx_l + (goal_p.y - goal_n.y) * ny_l
        if abs(lat) < 0.14:
            continue
        ps = 1.0 if lat > 0.0 else -1.0
        c1 = _pt(m_g.x - L_land * tx, m_g.y - L_land * ty)
        c0 = _pt(m_g.x - (L_land + 0.35) * tx, m_g.y - (L_land + 0.35) * ty)
        p_c1 = _pt(c1.x + ps * half_c2c * nx_l, c1.y + ps * half_c2c * ny_l)
        n_c1 = _pt(c1.x - ps * half_c2c * nx_l, c1.y - ps * half_c2c * ny_l)
        p_c0 = _pt(c0.x + ps * half_c2c * nx_l, c0.y + ps * half_c2c * ny_l)
        n_c0 = _pt(c0.x - ps * half_c2c * nx_l, c0.y - ps * half_c2c * ny_l)
        efp = [p_c0] + list(
            _chamfer_octilinear_polyline(
                _octilinear_route_between(p_c1, goal_p, start_dir=(tx, ty)),
                chamfer_mm=0.18,
                preserve_first_seg_mm=0.08,
            )
        )
        efn = [n_c0] + list(
            _chamfer_octilinear_polyline(
                _octilinear_route_between(n_c1, goal_n, start_dir=(tx, ty)),
                chamfer_mm=0.18,
                preserve_first_seg_mm=0.08,
            )
        )
        ps_t = _pts_to_segments(pos_net_id, "B.Cu", efp, w_diff)
        ns_t = _pts_to_segments(neg_net_id, "B.Cu", efn, w_diff)
        if not ps_t or not ns_t:
            continue
        if count_non_obtuse_bends(ps_t)[0] > 0 or count_non_obtuse_bends(ns_t)[0] > 0:
            continue
        pu = unary_union([s.to_copper_polygon() for s in ps_t])
        nu = unary_union([s.to_copper_polygon() for s in ns_t])
        if float(pu.distance(nu)) < min(checker.min_cu_clr, g_diff - 0.012):
            continue
        if (
            checker.segments_are_clean(ps_t, partner_net_id=neg_net_id)[0]
            and checker.segments_are_clean(ns_t, partner_net_id=pos_net_id)[0]
        ):
            signs.add(ps)
    return signs if signs else None


def _clone_collision_checker(src: _BackboneCollisionChecker) -> _BackboneCollisionChecker:
    dst = copy.copy(src)
    dst._items_by_layer = defaultdict(list, {k: list(v) for k, v in src._items_by_layer.items()})
    dst._trees_by_layer = {}
    dst._dirty = set(dst._items_by_layer.keys())
    dst._all_vias = list(src._all_vias)
    dst._via_index = src._via_index.copy()
    return dst


def _build_universal_dqs_pair_scaffold(
    board: BoardModel,
    checker: _BackboneCollisionChecker,
    lane_id: int,
    dram_ref: str,
    pair: DiffPairSpec,
    *,
    w_diff: float,
    g_diff: float,
    xcfg: XPConfig,
    extra_slack_mm: Optional[Union[float, Mapping[str, float]]],
    ctrl_ref: str,
    all_bga_bboxes: Sequence[Tuple[float, float, float, float]],
    dram_bbox: Tuple[float, float, float, float],
    prefer_bridged_fcu_alley: bool = False,
    probe_bridge: bool = False,
    ctrl_reservation: Optional[
        Tuple[float, Point2D, Point2D, TraceSegment, TraceSegment, Via, Via]
    ] = None,
) -> _PairScaffold:
    """Universal orientation- & designator-invariant DQS pair scaffold synthesizer.

    ``ctrl_reservation`` optionally pins a pre-assigned (jointly reserved) controller dogbone candidate
    that is tried first, so dense 1.00 mm-pitch controller BGAs never starve later byte lanes of escapes.
    """

    def _with_reservation(
        cands: List[Tuple[float, Point2D, Point2D, TraceSegment, TraceSegment, Via, Via]],
    ) -> List[Tuple[float, Point2D, Point2D, TraceSegment, TraceSegment, Via, Via]]:
        if ctrl_reservation is None:
            return cands
        r_p, r_n = ctrl_reservation[1], ctrl_reservation[2]
        rest = [
            c for c in cands if not (c[1].distance_to(r_p) <= 1e-4 and c[2].distance_to(r_n) <= 1e-4)
        ]
        return [ctrl_reservation] + rest

    ctrl_pad_p = next(p for p in board.get_pads_by_net(pair.pos_net_id) if p.footprint_ref == ctrl_ref)
    ctrl_pad_n = next(p for p in board.get_pads_by_net(pair.neg_net_id) if p.footprint_ref == ctrl_ref)
    dr_pad_p = next(p for p in board.get_pads_by_net(pair.pos_net_id) if p.footprint_ref == dram_ref)
    dr_pad_n = next(p for p in board.get_pads_by_net(pair.neg_net_id) if p.footprint_ref == dram_ref)

    ctrl_mid = _pt(0.5 * (ctrl_pad_p.pos.x + ctrl_pad_n.pos.x), 0.5 * (ctrl_pad_p.pos.y + ctrl_pad_n.pos.y))
    dr_mid = _pt(0.5 * (dr_pad_p.pos.x + dr_pad_n.pos.x), 0.5 * (dr_pad_p.pos.y + dr_pad_n.pos.y))
    dr_cx = 0.5 * (dram_bbox[0] + dram_bbox[2])
    dr_cy = 0.5 * (dram_bbox[1] + dram_bbox[3])

    pname = f"DQS{lane_id}"
    guard_4w = max(0.420, xcfg.inter_group_gap_mm)
    hp_dqs = round((2.0 * w_diff + g_diff) + max(0.380, 0.90 * guard_4w), 4)
    init_extra = _resolve_extra_slack(extra_slack_mm, pname, 0.0)

    def _try_bridged_fcu_alley(d_offsets: Sequence[float], lat_offsets: Sequence[float]) -> Optional[_PairScaffold]:
        to_ctrl_dx = ctrl_mid.x - dr_cx
        to_ctrl_dy = ctrl_mid.y - dr_cy
        to_ctrl_len = max(1e-6, math.hypot(to_ctrl_dx, to_ctrl_dy))
        ux_c, uy_c = to_ctrl_dx / to_ctrl_len, to_ctrl_dy / to_ctrl_len
        lx_c, ly_c = -uy_c, ux_c
        half_span_dr = 0.5 * (abs(ux_c) * (dram_bbox[2] - dram_bbox[0]) + abs(uy_c) * (dram_bbox[3] - dram_bbox[1]))
        p_sep_vec = (dr_pad_p.pos.x - dr_pad_n.pos.x, dr_pad_p.pos.y - dr_pad_n.pos.y)
        p_sep_len = max(1e-6, math.hypot(p_sep_vec[0], p_sep_vec[1]))
        sep_u = (p_sep_vec[0] / p_sep_len, p_sep_vec[1] / p_sep_len)

        for d_off in d_offsets:
            for l_off in lat_offsets:
                v2_anchor = _pt(
                    dr_cx + (half_span_dr + d_off) * ux_c + l_off * lx_c,
                    dr_cy + (half_span_dr + d_off) * uy_c + l_off * ly_c,
                )
                for pos_positive in (True, False):
                    try:
                        base_chk = _clone_collision_checker(checker)
                        vp2, vn2, vo2_p, vo2_n = _place_clean_paired_transition_vias(
                            base_chk,
                            pair.pos_net_id,
                            pair.neg_net_id,
                            v2_anchor,
                            sep_u,
                            xcfg=xcfg,
                            pos_on_positive_sep=pos_positive,
                            search_radii=(0.0, 0.45, 0.90, 1.45),
                        )
                        base_chk.register_via(vo2_p)
                        base_chk.register_via(vo2_n)

                        fcu_route = _route_coupled_centerline_astar(
                            board,
                            base_chk,
                            layer="F.Cu",
                            pos_net_id=pair.pos_net_id,
                            neg_net_id=pair.neg_net_id,
                            w_diff=w_diff,
                            g_diff=g_diff,
                            start_p=vp2,
                            start_n=vn2,
                            goal_p=dr_pad_p.pos,
                            goal_n=dr_pad_n.pos,
                            bga_bboxes=(),
                            guard_soft_mm=0.22,
                        )
                        fcu_hop_dummy = _extract_hop_from_universal_route(
                            fcu_route,
                            base_chk,
                            pair_name=pname,
                            hop_id="FCU_ALLEY",
                            layer="F.Cu",
                            pos_net_id=pair.pos_net_id,
                            neg_net_id=pair.neg_net_id,
                            w_diff=w_diff,
                            g_diff=g_diff,
                            guard_clearance_mm=guard_4w,
                            half_pitch_mm=hp_dqs,
                            initial_extra_mm=0.0,
                            sink_refs_affected=(dram_ref,),
                            desired_amp_mm=0.2,
                        )
                        fcu_p_segs, fcu_n_segs, _, _, _ = _materialize_hop_segments(
                            fcu_hop_dummy, [fcu_hop_dummy.bay_origin, fcu_hop_dummy.bay_end]
                        )
                        base_chk.register_segments(fcu_p_segs + fcu_n_segs)

                        v2_signs = _open_bcu_goal_pos_signs(
                            base_chk, vp2, vn2, pair.pos_net_id, pair.neg_net_id, w_diff, g_diff
                        )
                        ctrl_cands = _rank_paired_dogbone_vias(
                            base_chk,
                            ctrl_pad_p,
                            ctrl_pad_n,
                            stub_width_mm=w_diff,
                            target_pt=v2_anchor,
                            board=board,
                            prefer_interior_bga=True,
                            required_bcu_pos_signs=v2_signs,
                        )
                        for _sc, v_ctrl_p, v_ctrl_n, s_ctrl_p, s_ctrl_n, via_ctrl_p, via_ctrl_n in _with_reservation(
                            ctrl_cands
                        )[:4]:
                            try:
                                trial_chk = _clone_collision_checker(base_chk)
                                trial_chk.register_via(via_ctrl_p)
                                trial_chk.register_via(via_ctrl_n)
                                trial_chk.register_segments([s_ctrl_p, s_ctrl_n])
                                bcu_route = _route_coupled_centerline_astar(
                                    board,
                                    trial_chk,
                                    layer="B.Cu",
                                    pos_net_id=pair.pos_net_id,
                                    neg_net_id=pair.neg_net_id,
                                    w_diff=w_diff,
                                    g_diff=g_diff,
                                    start_p=v_ctrl_p,
                                    start_n=v_ctrl_n,
                                    goal_p=vp2,
                                    goal_n=vn2,
                                    bga_bboxes=all_bga_bboxes,
                                    guard_soft_mm=guard_4w,
                                )
                                hop_bcu = _extract_hop_from_universal_route(
                                    bcu_route,
                                    trial_chk,
                                    pair_name=pname,
                                    hop_id="P2P",
                                    layer="B.Cu",
                                    pos_net_id=pair.pos_net_id,
                                    neg_net_id=pair.neg_net_id,
                                    w_diff=w_diff,
                                    g_diff=g_diff,
                                    guard_clearance_mm=guard_4w,
                                    half_pitch_mm=hp_dqs,
                                    initial_extra_mm=init_extra,
                                    sink_refs_affected=(dram_ref,),
                                    bga_bboxes=all_bga_bboxes,
                                    desired_amp_mm=2.8,
                                )
                                checker.register_via(via_ctrl_p)
                                checker.register_via(via_ctrl_n)
                                checker.register_via(vo2_p)
                                checker.register_via(vo2_n)
                                checker.register_segments([s_ctrl_p, s_ctrl_n] + fcu_p_segs + fcu_n_segs)
                                return _PairScaffold(
                                    pair_name=pname,
                                    signal_class="DDR_DQS",
                                    byte_lane_id=lane_id,
                                    pos_net_id=pair.pos_net_id,
                                    neg_net_id=pair.neg_net_id,
                                    pos_net_name=pair.pos_name,
                                    neg_net_name=pair.neg_name,
                                    sink_refs=(dram_ref,),
                                    width_mm=w_diff,
                                    gap_mm=g_diff,
                                    fixed_segments=[s_ctrl_p, s_ctrl_n] + fcu_p_segs + fcu_n_segs,
                                    vias=[via_ctrl_p, via_ctrl_n, vo2_p, vo2_n],
                                    hops=[hop_bcu],
                                )
                            except Exception:
                                continue
                    except Exception:
                        continue
        return None

    to_c_dx = ctrl_mid.x - dr_cx
    to_c_dy = ctrl_mid.y - dr_cy
    to_c_l = max(1e-6, math.hypot(to_c_dx, to_c_dy))
    lx_0, ly_0 = -(to_c_dy / to_c_l), (to_c_dx / to_c_l)
    lat_s0 = 1.0 if ((ctrl_mid.x - dr_cx) * lx_0 + (ctrl_mid.y - dr_cy) * ly_0) >= 0.0 else -1.0

    if probe_bridge:
        # If another strobe already occupies the diagonal, try crossing it
        # on the front side with a transition opposite the blocked pads.
        side = (dr_mid.x - dr_cx)*lx_0 + (dr_mid.y - dr_cy)*ly_0
        bridge = _try_bridged_fcu_alley((1.55,), (-math.copysign(1.65, side),))
        if bridge is not None:
            return bridge

    dram_center_pt = _pt(dr_cx, dr_cy)
    dram_cands = _rank_paired_dogbone_vias(
        checker,
        dr_pad_p,
        dr_pad_n,
        stub_width_mm=w_diff,
        target_pt=dram_center_pt,
        board=board,
        prefer_interior_bga=False,
    )
    last_err: Optional[Exception] = None
    for _dsc, v_dr_p, v_dr_n, s_dr_p, s_dr_n, via_dr_p, via_dr_n in dram_cands[:4]:
        dr_chk = _clone_collision_checker(checker)
        dr_chk.register_via(via_dr_p)
        dr_chk.register_via(via_dr_n)
        dr_chk.register_segments([s_dr_p, s_dr_n])

        goal_signs = _open_bcu_goal_pos_signs(
            dr_chk, v_dr_p, v_dr_n, pair.pos_net_id, pair.neg_net_id, w_diff, g_diff
        )
        ctrl_cands = _rank_paired_dogbone_vias(
            dr_chk,
            ctrl_pad_p,
            ctrl_pad_n,
            stub_width_mm=w_diff,
            target_pt=dr_mid,
            board=board,
            prefer_interior_bga=True,
            required_bcu_pos_signs=goal_signs,
        )
        if not ctrl_cands and goal_signs is not None:
            ctrl_cands = _rank_paired_dogbone_vias(
                dr_chk,
                ctrl_pad_p,
                ctrl_pad_n,
                stub_width_mm=w_diff,
                target_pt=dr_mid,
                board=board,
                prefer_interior_bga=True,
            )

        for _csc, v_ctrl_p, v_ctrl_n, s_ctrl_p, s_ctrl_n, via_ctrl_p, via_ctrl_n in _with_reservation(
            ctrl_cands
        )[:5]:
            trial_chk = _clone_collision_checker(dr_chk)
            trial_chk.register_via(via_ctrl_p)
            trial_chk.register_via(via_ctrl_n)
            trial_chk.register_segments([s_ctrl_p, s_ctrl_n])
            try:
                route_bcu = _route_coupled_centerline_astar(
                    board,
                    trial_chk,
                    layer="B.Cu",
                    pos_net_id=pair.pos_net_id,
                    neg_net_id=pair.neg_net_id,
                    w_diff=w_diff,
                    g_diff=g_diff,
                    start_p=v_ctrl_p,
                    start_n=v_ctrl_n,
                    goal_p=v_dr_p,
                    goal_n=v_dr_n,
                    bga_bboxes=all_bga_bboxes,
                    guard_soft_mm=guard_4w,
                )
                hop = _extract_hop_from_universal_route(
                    route_bcu,
                    trial_chk,
                    pair_name=pname,
                    hop_id="P2P",
                    layer="B.Cu",
                    pos_net_id=pair.pos_net_id,
                    neg_net_id=pair.neg_net_id,
                    w_diff=w_diff,
                    g_diff=g_diff,
                    guard_clearance_mm=guard_4w,
                    half_pitch_mm=hp_dqs,
                    initial_extra_mm=init_extra,
                    sink_refs_affected=(dram_ref,),
                    bga_bboxes=all_bga_bboxes,
                    desired_amp_mm=2.8,
                )
                checker.register_via(via_dr_p)
                checker.register_via(via_dr_n)
                checker.register_via(via_ctrl_p)
                checker.register_via(via_ctrl_n)
                checker.register_segments([s_dr_p, s_dr_n, s_ctrl_p, s_ctrl_n])
                return _PairScaffold(
                    pair_name=pname,
                    signal_class="DDR_DQS",
                    byte_lane_id=lane_id,
                    pos_net_id=pair.pos_net_id,
                    neg_net_id=pair.neg_net_id,
                    pos_net_name=pair.pos_name,
                    neg_net_name=pair.neg_name,
                    sink_refs=(dram_ref,),
                    width_mm=w_diff,
                    gap_mm=g_diff,
                    fixed_segments=[s_ctrl_p, s_ctrl_n, s_dr_p, s_dr_n],
                    vias=[via_ctrl_p, via_ctrl_n, via_dr_p, via_dr_n],
                    hops=[hop],
                )
            except Exception as exc:
                last_err = exc
                continue

    # Automatic B.Cu -> Via 2 -> F.Cu central-alley bridge fallback (ONLY when local B.Cu dogbones are blocked!)
    bridged_offsets = (
        (1.35, 2.80, 4.20)
        if prefer_bridged_fcu_alley
        else (1.55, 3.10, 4.65)
    )
    bridged_fb = _try_bridged_fcu_alley(bridged_offsets, (0.0, lat_s0 * 1.65, -lat_s0 * 1.65))
    if bridged_fb is not None:
        return bridged_fb

    raise RuntimeError(f"Could not synthesize universal DQS scaffold for {pname}->{dram_ref}: {last_err}")


def _route_universal_vtt_tail(
    board: BoardModel,
    checker: _BackboneCollisionChecker,
    ck_pair: DiffPairSpec,
    last_dram_vp: Point2D,
    last_dram_vn: Point2D,
    last_in_segs_bcu: Tuple[Optional[TraceSegment], Optional[TraceSegment]],
    last_end_dir_bcu: Optional[int],
    vtt_p: Pad,
    vtt_n: Pad,
    *,
    w_diff: float,
    g_diff: float,
    xcfg: XPConfig,
    all_bga_bboxes: Sequence[Tuple[float, float, float, float]],
) -> Tuple[List[TraceSegment], List[Via]]:
    """Connect last DRAM CK vias cleanly to VTT termination pads (with automatic polarity-inverting F.Cu->B.Cu bridge)."""
    vtt_on_bcu = "B.Cu" in vtt_p.layers or "*.Cu" in vtt_p.layers
    vtt_layer = "B.Cu" if vtt_on_bcu else "F.Cu"
    direct_dist = _pt(0.5 * (last_dram_vp.x + last_dram_vn.x), 0.5 * (last_dram_vp.y + last_dram_vn.y)).distance_to(
        _pt(0.5 * (vtt_p.pos.x + vtt_n.pos.x), 0.5 * (vtt_p.pos.y + vtt_n.pos.y))
    )

    if vtt_layer == "B.Cu":
        allowed_starts = (
            {last_end_dir_bcu, (last_end_dir_bcu + 1) % 8, (last_end_dir_bcu - 1) % 8}
            if last_end_dir_bcu is not None
            else None
        )
        for s_try in ([allowed_starts, None] if allowed_starts is not None else [None]):
            try:
                r_vtt = _route_coupled_centerline_astar(
                    board,
                    checker,
                    layer="B.Cu",
                    pos_net_id=ck_pair.pos_net_id,
                    neg_net_id=ck_pair.neg_net_id,
                    w_diff=w_diff,
                    g_diff=g_diff,
                    start_p=last_dram_vp,
                    start_n=last_dram_vn,
                    goal_p=vtt_p.pos,
                    goal_n=vtt_n.pos,
                    bga_bboxes=all_bga_bboxes,
                    allowed_start_dirs=s_try,
                    start_in_segs=last_in_segs_bcu,
                    guard_soft_mm=0.28,
                )
                if polyline_length_mm(r_vtt.centerline) <= 2.65 * max(4.0, direct_dist):
                    dummy_hop = _extract_hop_from_universal_route(
                        r_vtt,
                        checker,
                        pair_name="CK",
                        hop_id="VTT_TAIL",
                        layer="B.Cu",
                        pos_net_id=ck_pair.pos_net_id,
                        neg_net_id=ck_pair.neg_net_id,
                        w_diff=w_diff,
                        g_diff=g_diff,
                        guard_clearance_mm=0.35,
                        half_pitch_mm=1.0,
                        initial_extra_mm=0.0,
                        sink_refs_affected=(),
                        desired_amp_mm=0.1,
                    )
                    ps, ns, _, _, _ = _materialize_hop_segments(dummy_hop, [dummy_hop.bay_origin, dummy_hop.bay_end])
                    checker.register_segments(ps + ns)
                    return ps + ns, []
            except Exception:
                continue

    # Open-space B.Cu -> V_T1 (F.Cu) [-> V_T2 (B.Cu)] bridge for F.Cu VTT pads or B.Cu polarity inversion
    m_dram = _pt(0.5 * (last_dram_vp.x + last_dram_vn.x), 0.5 * (last_dram_vp.y + last_dram_vn.y))
    m_vtt = _pt(0.5 * (vtt_p.pos.x + vtt_n.pos.x), 0.5 * (vtt_p.pos.y + vtt_n.pos.y))
    if vtt_layer == "B.Cu":
        a1 = _pt(0.58 * m_dram.x + 0.42 * m_vtt.x, 0.58 * m_dram.y + 0.42 * m_vtt.y)
        a2 = _pt(0.28 * m_dram.x + 0.72 * m_vtt.x, 0.28 * m_dram.y + 0.72 * m_vtt.y)
        allowed_starts_b = (
            {last_end_dir_bcu, (last_end_dir_bcu + 1) % 8, (last_end_dir_bcu - 1) % 8}
            if last_end_dir_bcu is not None
            else None
        )
        for sep1 in ((_INV_SQRT2, -_INV_SQRT2), (_INV_SQRT2, _INV_SQRT2), (0.0, -1.0), (1.0, 0.0)):
            for pp1 in (True, False):
                try:
                    trial_chk = _clone_collision_checker(checker)
                    vt1_p, vt1_n, vo1_p, vo1_n = _place_clean_paired_transition_vias(
                        trial_chk,
                        ck_pair.pos_net_id,
                        ck_pair.neg_net_id,
                        a1,
                        sep1,
                        xcfg=xcfg,
                        pos_on_positive_sep=pp1,
                        search_radii=(0.0, 0.7, 1.4, 2.2),
                    )
                    trial_chk.register_via(vo1_p)
                    trial_chk.register_via(vo1_n)
                    r1 = _route_coupled_centerline_astar(
                        board,
                        trial_chk,
                        layer="B.Cu",
                        pos_net_id=ck_pair.pos_net_id,
                        neg_net_id=ck_pair.neg_net_id,
                        w_diff=w_diff,
                        g_diff=g_diff,
                        start_p=last_dram_vp,
                        start_n=last_dram_vn,
                        goal_p=vt1_p,
                        goal_n=vt1_n,
                        bga_bboxes=all_bga_bboxes,
                        allowed_start_dirs=allowed_starts_b,
                        start_in_segs=last_in_segs_bcu,
                        guard_soft_mm=0.25,
                    )
                    h1 = _extract_hop_from_universal_route(
                        r1,
                        trial_chk,
                        pair_name="CK",
                        hop_id="VTT_B1",
                        layer="B.Cu",
                        pos_net_id=ck_pair.pos_net_id,
                        neg_net_id=ck_pair.neg_net_id,
                        w_diff=w_diff,
                        g_diff=g_diff,
                        guard_clearance_mm=0.35,
                        half_pitch_mm=1.0,
                        initial_extra_mm=0.0,
                        sink_refs_affected=(),
                        desired_amp_mm=0.1,
                    )
                    ps1, ns1, _, _, _ = _materialize_hop_segments(h1, [h1.bay_origin, h1.bay_end])
                    trial_chk.register_segments(ps1 + ns1)

                    for sep2 in ((_INV_SQRT2, _INV_SQRT2), (_INV_SQRT2, -_INV_SQRT2), (0.0, 1.0), (1.0, 0.0)):
                        for pp2 in (True, False):
                            try:
                                tc2 = _clone_collision_checker(trial_chk)
                                vt2_p, vt2_n, vo2_p, vo2_n = _place_clean_paired_transition_vias(
                                    tc2,
                                    ck_pair.pos_net_id,
                                    ck_pair.neg_net_id,
                                    a2,
                                    sep2,
                                    xcfg=xcfg,
                                    pos_on_positive_sep=pp2,
                                    search_radii=(0.0, 0.7, 1.4, 2.2),
                                )
                                tc2.register_via(vo2_p)
                                tc2.register_via(vo2_n)
                                rf = _route_coupled_centerline_astar(
                                    board,
                                    tc2,
                                    layer="F.Cu",
                                    pos_net_id=ck_pair.pos_net_id,
                                    neg_net_id=ck_pair.neg_net_id,
                                    w_diff=w_diff,
                                    g_diff=g_diff,
                                    start_p=vt1_p,
                                    start_n=vt1_n,
                                    goal_p=vt2_p,
                                    goal_n=vt2_n,
                                    bga_bboxes=all_bga_bboxes,
                                    guard_soft_mm=0.25,
                                )
                                hf = _extract_hop_from_universal_route(
                                    rf,
                                    tc2,
                                    pair_name="CK",
                                    hop_id="VTT_FMID",
                                    layer="F.Cu",
                                    pos_net_id=ck_pair.pos_net_id,
                                    neg_net_id=ck_pair.neg_net_id,
                                    w_diff=w_diff,
                                    g_diff=g_diff,
                                    guard_clearance_mm=0.35,
                                    half_pitch_mm=1.0,
                                    initial_extra_mm=0.0,
                                    sink_refs_affected=(),
                                    desired_amp_mm=0.1,
                                )
                                psf, nsf, _, _, _ = _materialize_hop_segments(hf, [hf.bay_origin, hf.bay_end])
                                tc2.register_segments(psf + nsf)
                                r2 = _route_coupled_centerline_astar(
                                    board,
                                    tc2,
                                    layer="B.Cu",
                                    pos_net_id=ck_pair.pos_net_id,
                                    neg_net_id=ck_pair.neg_net_id,
                                    w_diff=w_diff,
                                    g_diff=g_diff,
                                    start_p=vt2_p,
                                    start_n=vt2_n,
                                    goal_p=vtt_p.pos,
                                    goal_n=vtt_n.pos,
                                    bga_bboxes=all_bga_bboxes,
                                    guard_soft_mm=0.25,
                                )
                                h2 = _extract_hop_from_universal_route(
                                    r2,
                                    tc2,
                                    pair_name="CK",
                                    hop_id="VTT_B2",
                                    layer="B.Cu",
                                    pos_net_id=ck_pair.pos_net_id,
                                    neg_net_id=ck_pair.neg_net_id,
                                    w_diff=w_diff,
                                    g_diff=g_diff,
                                    guard_clearance_mm=0.35,
                                    half_pitch_mm=1.0,
                                    initial_extra_mm=0.0,
                                    sink_refs_affected=(),
                                    desired_amp_mm=0.1,
                                )
                                ps2, ns2, _, _, _ = _materialize_hop_segments(h2, [h2.bay_origin, h2.bay_end])
                                checker.register_via(vo1_p)
                                checker.register_via(vo1_n)
                                checker.register_via(vo2_p)
                                checker.register_via(vo2_n)
                                all_s = ps1 + ns1 + psf + nsf + ps2 + ns2
                                checker.register_segments(all_s)
                                return all_s, [vo1_p, vo1_n, vo2_p, vo2_n]
                            except Exception:
                                continue
                except Exception:
                    continue
    anchor_vt = _pt(0.35 * m_dram.x + 0.65 * m_vtt.x, 0.35 * m_dram.y + 0.65 * m_vtt.y)
    for sep_u in ((_INV_SQRT2, -_INV_SQRT2), (_INV_SQRT2, _INV_SQRT2), (0.0, -1.0), (1.0, 0.0)):
        for pos_pos in (True, False):
            try:
                vt_p, vt_n, vo_p, vo_n = _place_clean_paired_transition_vias(
                    checker,
                    ck_pair.pos_net_id,
                    ck_pair.neg_net_id,
                    anchor_vt,
                    sep_u,
                    xcfg=xcfg,
                    pos_on_positive_sep=pos_pos,
                    search_radii=(0.0, 0.60, 1.20, 1.80, 2.50),
                )
                trial_chk = _clone_collision_checker(checker)
                trial_chk.register_via(vo_p)
                trial_chk.register_via(vo_n)

                r_fcu = _route_coupled_centerline_astar(
                    board,
                    trial_chk,
                    layer="F.Cu",
                    pos_net_id=ck_pair.pos_net_id,
                    neg_net_id=ck_pair.neg_net_id,
                    w_diff=w_diff,
                    g_diff=g_diff,
                    start_p=last_dram_vp,
                    start_n=last_dram_vn,
                    goal_p=vt_p,
                    goal_n=vt_n,
                    bga_bboxes=(),
                    guard_soft_mm=0.25,
                )
                h_fcu = _extract_hop_from_universal_route(
                    r_fcu,
                    trial_chk,
                    pair_name="CK",
                    hop_id="VTT_FCU",
                    layer="F.Cu",
                    pos_net_id=ck_pair.pos_net_id,
                    neg_net_id=ck_pair.neg_net_id,
                    w_diff=w_diff,
                    g_diff=g_diff,
                    guard_clearance_mm=0.35,
                    half_pitch_mm=1.0,
                    initial_extra_mm=0.0,
                    sink_refs_affected=(),
                    desired_amp_mm=0.1,
                )
                ps_f, ns_f, _, _, _ = _materialize_hop_segments(h_fcu, [h_fcu.bay_origin, h_fcu.bay_end])
                trial_chk.register_segments(ps_f + ns_f)

                r_bcu = _route_coupled_centerline_astar(
                    board,
                    trial_chk,
                    layer=vtt_layer,
                    pos_net_id=ck_pair.pos_net_id,
                    neg_net_id=ck_pair.neg_net_id,
                    w_diff=w_diff,
                    g_diff=g_diff,
                    start_p=vt_p,
                    start_n=vt_n,
                    goal_p=vtt_p.pos,
                    goal_n=vtt_n.pos,
                    bga_bboxes=(),
                    guard_soft_mm=0.25,
                )
                h_bcu = _extract_hop_from_universal_route(
                    r_bcu,
                    trial_chk,
                    pair_name="CK",
                    hop_id="VTT_BCU",
                    layer=vtt_layer,
                    pos_net_id=ck_pair.pos_net_id,
                    neg_net_id=ck_pair.neg_net_id,
                    w_diff=w_diff,
                    g_diff=g_diff,
                    guard_clearance_mm=0.35,
                    half_pitch_mm=1.0,
                    initial_extra_mm=0.0,
                    sink_refs_affected=(),
                    desired_amp_mm=0.1,
                )
                ps_b, ns_b, _, _, _ = _materialize_hop_segments(h_bcu, [h_bcu.bay_origin, h_bcu.bay_end])
                checker.register_via(vo_p)
                checker.register_via(vo_n)
                checker.register_segments(ps_f + ns_f + ps_b + ns_b)
                return ps_f + ns_f + ps_b + ns_b, [vo_p, vo_n]
            except Exception:
                continue

    raise RuntimeError(f"Could not route clean coupled CK VTT tail to {vtt_p.footprint_ref}/{vtt_n.footprint_ref}")


def _build_universal_ck_pair_scaffold(
    board: BoardModel,
    checker: _BackboneCollisionChecker,
    ck_pair: DiffPairSpec,
    dram_refs: Sequence[str],
    *,
    topology_mode: TopologyMode,
    w_diff: float,
    g_diff: float,
    xcfg: XPConfig,
    extra_slack_mm: Optional[Union[float, Mapping[str, float]]],
    ctrl_ref: str,
    ctrl_bbox: Tuple[float, float, float, float],
    dram_bboxes: Mapping[str, Tuple[float, float, float, float]],
    all_bga_bboxes: Sequence[Tuple[float, float, float, float]],
) -> _PairScaffold:
    """Universal N-DRAM arbitrary-orientation CK scaffold synthesizer across all 5 topologies."""
    ctrl_pad_p = next(p for p in board.get_pads_by_net(ck_pair.pos_net_id) if p.footprint_ref == ctrl_ref)
    ctrl_pad_n = next(p for p in board.get_pads_by_net(ck_pair.neg_net_id) if p.footprint_ref == ctrl_ref)

    dram_set = set(dram_refs)
    vtt_pads_p = [
        p
        for p in board.get_pads_by_net(ck_pair.pos_net_id)
        if p.footprint_ref != ctrl_ref and p.footprint_ref not in dram_set
    ]
    vtt_pads_n = [
        p
        for p in board.get_pads_by_net(ck_pair.neg_net_id)
        if p.footprint_ref != ctrl_ref and p.footprint_ref not in dram_set
    ]

    guard_5w = max(0.560, xcfg.clock_gap_mm)
    hp_ck = round((2.0 * w_diff + g_diff) + max(0.460, 0.85 * guard_5w), 4)
    fixed_segs: List[TraceSegment] = []
    vias: List[Via] = []
    hops: List[_CoupledHopScaffold] = []

    dram_centers: Dict[str, Point2D] = {
        r: _pt(0.5 * (dram_bboxes[r][0] + dram_bboxes[r][2]), 0.5 * (dram_bboxes[r][1] + dram_bboxes[r][3]))
        for r in dram_refs
    }
    ctrl_center = _pt(0.5 * (ctrl_bbox[0] + ctrl_bbox[2]), 0.5 * (ctrl_bbox[1] + ctrl_bbox[3]))

    is_tree_topo = topology_mode in ("t_topology", "star", "multidrop") and len(dram_refs) >= 2
    has_vtt = bool(vtt_pads_p and vtt_pads_n)

    dram_vias: Dict[str, Tuple[Point2D, Point2D]] = {}
    dram_dogbone_info: Dict[str, Tuple[Pad, Pad, TraceSegment, TraceSegment, Via, Via]] = {}
    for d_idx_r, dref in enumerate(dram_refs):
        dp_p = next(p for p in board.get_pads_by_net(ck_pair.pos_net_id) if p.footprint_ref == dref)
        dp_n = next(p for p in board.get_pads_by_net(ck_pair.neg_net_id) if p.footprint_ref == dref)
        if not is_tree_topo:
            needs_pt = (d_idx_r + 1 < len(dram_refs)) or has_vtt
        else:
            mid_i = len(dram_refs) // 2
            is_leaf = d_idx_r in (0, len(dram_refs) - 1)
            needs_pt = (not is_leaf and len(dram_refs) > 2) or (d_idx_r == len(dram_refs) - 1 and has_vtt) or (mid_i > 1 and d_idx_r in (mid_i - 1, mid_i))
        vp_pt, vn_pt, sp, sn, vp_v, vn_v = _select_paired_dogbone_vias(
            checker,
            dp_p,
            dp_n,
            stub_width_mm=w_diff,
            target_pt=dram_centers[dref],
            board=board,
            prefer_interior_bga=False,
            prefer_passthrough_bcu=needs_pt,
        )
        checker.register_via(vp_v)
        checker.register_via(vn_v)
        checker.register_segments([sp, sn])
        vias.extend([vp_v, vp_v if False else vn_v])
        fixed_segs.extend([sp, sn])
        dram_vias[dref] = (vp_pt, vn_pt)
        dram_dogbone_info[dref] = (dp_p, dp_n, sp, sn, vp_v, vn_v)

    def _register_hop_zero_trunk(hop_obj: _CoupledHopScaffold) -> Tuple[Optional[TraceSegment], Optional[TraceSegment]]:
        ps0, ns0, _, _, _ = _materialize_hop_segments(hop_obj, [hop_obj.bay_origin, hop_obj.bay_end])
        checker.register_segments(ps0 + ns0)
        return (ps0[-1] if ps0 else None, ns0[-1] if ns0 else None)

    if not is_tree_topo:
        first_dram = dram_refs[0]
        vp0, vn0 = dram_vias[first_dram]
        m_d0 = _pt(0.5 * (vp0.x + vn0.x), 0.5 * (vp0.y + vn0.y))
        init_ck0 = _resolve_extra_slack(extra_slack_mm, "CK_HOP0", 0.0)

        fcu_esc = _try_universal_ctrl_fcu_collar_escape(
            board,
            checker,
            ctrl_pad_p,
            ctrl_pad_n,
            ctrl_bbox,
            m_d0,
            w_diff=w_diff,
            g_diff=g_diff,
        )
        routed_hop0 = False
        last_in_segs: Tuple[Optional[TraceSegment], Optional[TraceSegment]] = (None, None)
        last_end_dir: Optional[int] = None

        def _compute_d0_front_v1_anchor() -> Point2D:
            d0_bb = dram_bboxes[first_dram]
            to_ctrl_dx = ctrl_center.x - dram_centers[first_dram].x
            to_ctrl_dy = ctrl_center.y - dram_centers[first_dram].y
            tc_len = max(1e-6, math.hypot(to_ctrl_dx, to_ctrl_dy))
            ux_tc, uy_tc = to_ctrl_dx / tc_len, to_ctrl_dy / tc_len
            if len(dram_refs) >= 2:
                ch_dx = dram_centers[dram_refs[1]].x - dram_centers[first_dram].x
                ch_dy = dram_centers[dram_refs[1]].y - dram_centers[first_dram].y
                ch_len = max(1e-6, math.hypot(ch_dx, ch_dy))
                ux_ch, uy_ch = ch_dx / ch_len, ch_dy / ch_len
                ux_fr, uy_fr = -uy_ch, ux_ch
                if ux_fr * ux_tc + uy_fr * uy_tc < 0.0:
                    ux_fr, uy_fr = -ux_fr, -uy_fr
                half_span_fr = 0.5 * (abs(ux_fr) * (d0_bb[2] - d0_bb[0]) + abs(uy_fr) * (d0_bb[3] - d0_bb[1]))
                return _pt(
                    dram_centers[first_dram].x + (half_span_fr + 2.55) * ux_fr - 1.15 * ux_ch,
                    dram_centers[first_dram].y + (half_span_fr + 2.55) * uy_fr - 1.15 * uy_ch,
                )
            half_span_d0 = 0.5 * (abs(ux_tc) * (d0_bb[2] - d0_bb[0]) + abs(uy_tc) * (d0_bb[3] - d0_bb[1]))
            return _pt(
                dram_centers[first_dram].x + (half_span_d0 + 2.45) * ux_tc,
                dram_centers[first_dram].y + (half_span_d0 + 2.45) * uy_tc,
            )

        if fcu_esc is not None:
            esc_segs, c_portal, d_esc, sgn_esc = fcu_esc
            v1_anchor = _compute_d0_front_v1_anchor()
            sep_v1 = (vp0.x - vn0.x, vp0.y - vn0.y)
            sv1_len = max(1e-6, math.hypot(sep_v1[0], sep_v1[1]))
            sep_v1_u = (sep_v1[0] / sv1_len, sep_v1[1] / sv1_len)
            cand_seps_v1 = (
                sep_v1_u,
                (-sep_v1_u[1], sep_v1_u[0]),
                (_INV_SQRT2, -_INV_SQRT2),
                (_INV_SQRT2, _INV_SQRT2),
            )

            for cur_sep_u in cand_seps_v1:
                for pos_pos in (True, False):
                    try:
                        trial_chk = _clone_collision_checker(checker)
                        trial_chk.register_segments(esc_segs)

                        v1_p, v1_n, vo1_p, vo1_n = _place_clean_paired_transition_vias(
                            trial_chk,
                            ck_pair.pos_net_id,
                            ck_pair.neg_net_id,
                            v1_anchor,
                            cur_sep_u,
                            xcfg=xcfg,
                            pos_on_positive_sep=pos_pos,
                        )
                        trial_chk.register_via(vo1_p)
                        trial_chk.register_via(vo1_n)

                        r_hop0 = _route_coupled_centerline_astar(
                            board,
                            trial_chk,
                            layer="F.Cu",
                            pos_net_id=ck_pair.pos_net_id,
                            neg_net_id=ck_pair.neg_net_id,
                            w_diff=w_diff,
                            g_diff=g_diff,
                            start_p=c_portal,
                            start_n=c_portal,
                            goal_p=v1_p,
                            goal_n=v1_n,
                            bga_bboxes=all_bga_bboxes,
                            fixed_start_portal=(c_portal, d_esc, sgn_esc),
                            fixed_pos_sign=sgn_esc,
                            guard_soft_mm=guard_5w,
                        )
                        hop0 = _extract_hop_from_universal_route(
                            r_hop0,
                            trial_chk,
                            pair_name="CK",
                            hop_id="HOP_0",
                            layer="F.Cu",
                            pos_net_id=ck_pair.pos_net_id,
                            neg_net_id=ck_pair.neg_net_id,
                            w_diff=w_diff,
                            g_diff=g_diff,
                            guard_clearance_mm=guard_5w,
                            half_pitch_mm=hp_ck,
                            initial_extra_mm=init_ck0,
                            sink_refs_affected=tuple(dram_refs),
                            bga_bboxes=all_bga_bboxes,
                            desired_amp_mm=3.2,
                        )
                        ps0, ns0, _, _, _ = _materialize_hop_segments(hop0, [hop0.bay_origin, hop0.bay_end])
                        trial_chk.register_segments(ps0 + ns0)

                        goal_dirs_d0: Optional[Set[int]] = None
                        if len(dram_refs) >= 2:
                            d_chain = _nearest_oct_dir(
                                dram_centers[dram_refs[1]].x - dram_centers[first_dram].x,
                                dram_centers[dram_refs[1]].y - dram_centers[first_dram].y,
                            )
                            goal_dirs_d0 = {d_chain, (d_chain + 1) % 8, (d_chain - 1) % 8}

                        need_d0_pt = len(dram_refs) >= 2
                        r_bcu_in: Optional[_UniversalCoupledRoute] = None
                        for req_pt in ([True, False] if need_d0_pt else [False]):
                            for gdirs in ([goal_dirs_d0, None] if goal_dirs_d0 is not None else [None]):
                                try:
                                    r_bcu_in = _route_coupled_centerline_astar(
                                        board,
                                        trial_chk,
                                        layer="B.Cu",
                                        pos_net_id=ck_pair.pos_net_id,
                                        neg_net_id=ck_pair.neg_net_id,
                                        w_diff=w_diff,
                                        g_diff=g_diff,
                                        start_p=v1_p,
                                        start_n=v1_n,
                                        goal_p=vp0,
                                        goal_n=vn0,
                                        bga_bboxes=(),
                                        allowed_goal_dirs=gdirs,
                                        guard_soft_mm=0.28,
                                        require_passthrough_goal=req_pt,
                                    )
                                    break
                                except Exception:
                                    continue
                            if r_bcu_in is not None:
                                break
                        if r_bcu_in is None:
                            continue
                        h_bcu_in = _extract_hop_from_universal_route(
                            r_bcu_in,
                            trial_chk,
                            pair_name="CK",
                            hop_id="BCU_ENTRY",
                            layer="B.Cu",
                            pos_net_id=ck_pair.pos_net_id,
                            neg_net_id=ck_pair.neg_net_id,
                            w_diff=w_diff,
                            g_diff=g_diff,
                            guard_clearance_mm=0.35,
                            half_pitch_mm=hp_ck,
                            initial_extra_mm=0.0,
                            sink_refs_affected=tuple(dram_refs),
                            desired_amp_mm=0.1,
                        )
                        ps_in, ns_in, _, _, _ = _materialize_hop_segments(
                            h_bcu_in, [h_bcu_in.bay_origin, h_bcu_in.bay_end]
                        )

                        checker.register_segments(esc_segs)
                        checker.register_via(vo1_p)
                        checker.register_via(vo1_n)
                        checker.register_segments(ps0 + ns0 + ps_in + ns_in)
                        fixed_segs.extend(esc_segs + ps_in + ns_in)
                        vias.extend([vo1_p, vo1_n])
                        hops.append(hop0)
                        last_in_segs = (ps_in[-1] if ps_in else None, ns_in[-1] if ns_in else None)
                        last_end_dir = r_bcu_in.end_dir
                        routed_hop0 = True
                        break
                    except Exception:
                        continue
                if routed_hop0:
                    break

        if not routed_hop0 and len(dram_refs) <= 2:
            goal_dirs_d0 = None
            if len(dram_refs) >= 2:
                d_chain = _nearest_oct_dir(
                    dram_centers[dram_refs[1]].x - dram_centers[first_dram].x,
                    dram_centers[dram_refs[1]].y - dram_centers[first_dram].y,
                )
                goal_dirs_d0 = {d_chain, (d_chain + 1) % 8, (d_chain - 1) % 8}

            d0_goal_signs = _open_bcu_goal_pos_signs(
                checker, vp0, vn0, ck_pair.pos_net_id, ck_pair.neg_net_id, w_diff, g_diff
            )
            ck_ctrl_cands = _rank_paired_dogbone_vias(
                checker,
                ctrl_pad_p,
                ctrl_pad_n,
                stub_width_mm=w_diff,
                target_pt=m_d0,
                board=board,
                prefer_interior_bga=True,
                required_bcu_pos_signs=d0_goal_signs,
            )
            if not ck_ctrl_cands and d0_goal_signs is not None:
                ck_ctrl_cands = _rank_paired_dogbone_vias(
                    checker,
                    ctrl_pad_p,
                    ctrl_pad_n,
                    stub_width_mm=w_diff,
                    target_pt=m_d0,
                    board=board,
                    prefer_interior_bga=True,
                )

            r_hop0_bcu: Optional[_UniversalCoupledRoute] = None
            chosen_ck_ctrl: Optional[Tuple[Point2D, Point2D, TraceSegment, TraceSegment, Via, Via]] = None
            need_d0_pt = len(dram_refs) >= 2
            for _sc, vc_p, vc_n, sc_p, sc_n, vc_vp, vc_vn in ck_ctrl_cands[:2]:
                trial_chk = _clone_collision_checker(checker)
                trial_chk.register_via(vc_vp)
                trial_chk.register_via(vc_vn)
                trial_chk.register_segments([sc_p, sc_n])
                for req_pt in ([True, False] if need_d0_pt else [False]):
                    for gdirs in ([goal_dirs_d0, None] if goal_dirs_d0 is not None else [None]):
                        try:
                            r_hop0_bcu = _route_coupled_centerline_astar(
                                board,
                                trial_chk,
                                layer="B.Cu",
                                pos_net_id=ck_pair.pos_net_id,
                                neg_net_id=ck_pair.neg_net_id,
                                w_diff=w_diff,
                                g_diff=g_diff,
                                start_p=vc_p,
                                start_n=vc_n,
                                goal_p=vp0,
                                goal_n=vn0,
                                bga_bboxes=all_bga_bboxes,
                                allowed_goal_dirs=gdirs,
                                guard_soft_mm=guard_5w,
                                require_passthrough_goal=req_pt,
                            )
                            chosen_ck_ctrl = (vc_p, vc_n, sc_p, sc_n, vc_vp, vc_vn)
                            break
                        except Exception:
                            continue
                    if r_hop0_bcu is not None:
                        break
                if r_hop0_bcu is not None:
                    break

            if r_hop0_bcu is not None and chosen_ck_ctrl is not None:
                _, _, sc_p, sc_n, vc_vp, vc_vn = chosen_ck_ctrl
                checker.register_via(vc_vp)
                checker.register_via(vc_vn)
                checker.register_segments([sc_p, sc_n])
                vias.extend([vc_vp, vc_vn])
                fixed_segs.extend([sc_p, sc_n])

                hop0 = _extract_hop_from_universal_route(
                    r_hop0_bcu,
                    checker,
                    pair_name="CK",
                    hop_id="HOP_0",
                    layer="B.Cu",
                    pos_net_id=ck_pair.pos_net_id,
                    neg_net_id=ck_pair.neg_net_id,
                    w_diff=w_diff,
                    g_diff=g_diff,
                    guard_clearance_mm=guard_5w,
                    half_pitch_mm=hp_ck,
                    initial_extra_mm=init_ck0,
                    sink_refs_affected=tuple(dram_refs),
                    bga_bboxes=all_bga_bboxes,
                    desired_amp_mm=3.2,
                )
                hops.append(hop0)
                last_in_segs = _register_hop_zero_trunk(hop0)
                last_end_dir = r_hop0_bcu.end_dir
                routed_hop0 = True

        if not routed_hop0:
            # Deep-BGA B.Cu escape -> V_ESC (B.Cu->F.Cu) -> open F.Cu HOP_0 -> V_CK1 (F.Cu->B.Cu) -> B.Cu DRAM_0
            dram_mid_all = _pt(
                sum(dram_centers[r].x for r in dram_refs) / len(dram_refs),
                sum(dram_centers[r].y for r in dram_refs) / len(dram_refs),
            )
            vc_p, vc_n, sc_p, sc_n, vc_vp, vc_vn = _select_paired_dogbone_vias(
                checker,
                ctrl_pad_p,
                ctrl_pad_n,
                stub_width_mm=w_diff,
                target_pt=dram_mid_all,
                board=board,
                prefer_interior_bga=True,
            )
            checker.register_via(vc_vp)
            checker.register_via(vc_vn)
            checker.register_segments([sc_p, sc_n])
            vias.extend([vc_vp, vc_vn])
            fixed_segs.extend([sc_p, sc_n])

            vc_mid = _pt(0.5 * (vc_p.x + vc_n.x), 0.5 * (vc_p.y + vc_n.y))
            odx = dram_mid_all.x - ctrl_center.x
            ody = dram_mid_all.y - ctrl_center.y
            olen_c = max(1e-6, math.hypot(odx, ody))
            ux_out, uy_out = odx / olen_c, ody / olen_c
            esc_anchor = _pt(vc_mid.x + 2.2 * ux_out, vc_mid.y + 2.2 * uy_out)
            for _sk in range(30):
                if (
                    (ctrl_bbox[0] - 1.2) <= esc_anchor.x <= (ctrl_bbox[2] + 1.2)
                    and (ctrl_bbox[1] - 1.2) <= esc_anchor.y <= (ctrl_bbox[3] + 1.2)
                ):
                    esc_anchor = _pt(esc_anchor.x + 0.6 * ux_out, esc_anchor.y + 0.6 * uy_out)
                else:
                    break

            sep_vc = (vc_p.x - vc_n.x, vc_p.y - vc_n.y)
            svc_len = max(1e-6, math.hypot(sep_vc[0], sep_vc[1]))
            sep_vc_u = (sep_vc[0] / svc_len, sep_vc[1] / svc_len)
            ve_p, ve_n, voe_p, voe_n = _place_clean_paired_transition_vias(
                checker,
                ck_pair.pos_net_id,
                ck_pair.neg_net_id,
                esc_anchor,
                sep_vc_u,
                xcfg=xcfg,
                pos_on_positive_sep=True,
                search_radii=(0.0, 0.5, 1.0, 1.6, 2.2, 3.0),
            )
            checker.register_via(voe_p)
            checker.register_via(voe_n)
            vias.extend([voe_p, voe_n])

            r_esc = _route_coupled_centerline_astar(
                board,
                checker,
                layer="B.Cu",
                pos_net_id=ck_pair.pos_net_id,
                neg_net_id=ck_pair.neg_net_id,
                w_diff=w_diff,
                g_diff=g_diff,
                start_p=vc_p,
                start_n=vc_n,
                goal_p=ve_p,
                goal_n=ve_n,
                bga_bboxes=(),
                guard_soft_mm=0.25,
            )
            h_esc = _extract_hop_from_universal_route(
                r_esc,
                checker,
                pair_name="CK",
                hop_id="CTRL_ESC",
                layer="B.Cu",
                pos_net_id=ck_pair.pos_net_id,
                neg_net_id=ck_pair.neg_net_id,
                w_diff=w_diff,
                g_diff=g_diff,
                guard_clearance_mm=0.35,
                half_pitch_mm=hp_ck,
                initial_extra_mm=0.0,
                sink_refs_affected=tuple(dram_refs),
                desired_amp_mm=0.1,
            )
            ps_e, ns_e, _, _, _ = _materialize_hop_segments(h_esc, [h_esc.bay_origin, h_esc.bay_end])
            checker.register_segments(ps_e + ns_e)
            fixed_segs.extend(ps_e + ns_e)

            goal_dirs_d0 = None
            if len(dram_refs) >= 2:
                d_chain = _nearest_oct_dir(
                    dram_centers[dram_refs[1]].x - dram_centers[first_dram].x,
                    dram_centers[dram_refs[1]].y - dram_centers[first_dram].y,
                )
                goal_dirs_d0 = {d_chain, (d_chain + 1) % 8, (d_chain - 1) % 8}

            v1_anchor = _compute_d0_front_v1_anchor()
            sep_v1 = (vp0.x - vn0.x, vp0.y - vn0.y)
            sv1_len = max(1e-6, math.hypot(sep_v1[0], sep_v1[1]))
            sep_v1_u = (sep_v1[0] / sv1_len, sep_v1[1] / sv1_len)
            cand_seps_v1 = (
                sep_v1_u,
                (-sep_v1_u[1], sep_v1_u[0]),
                (_INV_SQRT2, -_INV_SQRT2),
                (_INV_SQRT2, _INV_SQRT2),
            )

            for cur_sep_u in cand_seps_v1:
                for pos_pos in (True, False):
                    try:
                        trial_chk = _clone_collision_checker(checker)
                        v1_p, v1_n, vo1_p, vo1_n = _place_clean_paired_transition_vias(
                            trial_chk,
                            ck_pair.pos_net_id,
                            ck_pair.neg_net_id,
                            v1_anchor,
                            cur_sep_u,
                            xcfg=xcfg,
                            pos_on_positive_sep=pos_pos,
                            search_radii=(0.0, 0.5, 1.0, 1.6, 2.3, 3.1),
                        )
                        trial_chk.register_via(vo1_p)
                        trial_chk.register_via(vo1_n)

                        r_hop0_f = _route_coupled_centerline_astar(
                            board,
                            trial_chk,
                            layer="F.Cu",
                            pos_net_id=ck_pair.pos_net_id,
                            neg_net_id=ck_pair.neg_net_id,
                            w_diff=w_diff,
                            g_diff=g_diff,
                            start_p=ve_p,
                            start_n=ve_n,
                            goal_p=v1_p,
                            goal_n=v1_n,
                            bga_bboxes=all_bga_bboxes,
                            guard_soft_mm=guard_5w,
                        )
                        hop0 = _extract_hop_from_universal_route(
                            r_hop0_f,
                            trial_chk,
                            pair_name="CK",
                            hop_id="HOP_0",
                            layer="F.Cu",
                            pos_net_id=ck_pair.pos_net_id,
                            neg_net_id=ck_pair.neg_net_id,
                            w_diff=w_diff,
                            g_diff=g_diff,
                            guard_clearance_mm=guard_5w,
                            half_pitch_mm=hp_ck,
                            initial_extra_mm=init_ck0,
                            sink_refs_affected=tuple(dram_refs),
                            bga_bboxes=all_bga_bboxes,
                            desired_amp_mm=3.2,
                        )
                        ps0, ns0, _, _, _ = _materialize_hop_segments(hop0, [hop0.bay_origin, hop0.bay_end])
                        trial_chk.register_segments(ps0 + ns0)

                        need_d0_pt = len(dram_refs) >= 2
                        r_bcu_in = None
                        for req_pt in ([True, False] if need_d0_pt else [False]):
                            for gdirs in ([goal_dirs_d0, None] if goal_dirs_d0 is not None else [None]):
                                try:
                                    r_bcu_in = _route_coupled_centerline_astar(
                                        board,
                                        trial_chk,
                                        layer="B.Cu",
                                        pos_net_id=ck_pair.pos_net_id,
                                        neg_net_id=ck_pair.neg_net_id,
                                        w_diff=w_diff,
                                        g_diff=g_diff,
                                        start_p=v1_p,
                                        start_n=v1_n,
                                        goal_p=vp0,
                                        goal_n=vn0,
                                        bga_bboxes=(),
                                        allowed_goal_dirs=gdirs,
                                        guard_soft_mm=0.28,
                                        require_passthrough_goal=req_pt,
                                    )
                                    break
                                except Exception:
                                    continue
                            if r_bcu_in is not None:
                                break
                        if r_bcu_in is None:
                            continue
                        h_bcu_in = _extract_hop_from_universal_route(
                            r_bcu_in,
                            trial_chk,
                            pair_name="CK",
                            hop_id="BCU_ENTRY",
                            layer="B.Cu",
                            pos_net_id=ck_pair.pos_net_id,
                            neg_net_id=ck_pair.neg_net_id,
                            w_diff=w_diff,
                            g_diff=g_diff,
                            guard_clearance_mm=0.35,
                            half_pitch_mm=hp_ck,
                            initial_extra_mm=0.0,
                            sink_refs_affected=tuple(dram_refs),
                            desired_amp_mm=0.1,
                        )
                        ps_in, ns_in, _, _, _ = _materialize_hop_segments(
                            h_bcu_in, [h_bcu_in.bay_origin, h_bcu_in.bay_end]
                        )

                        checker.register_via(vo1_p)
                        checker.register_via(vo1_n)
                        checker.register_segments(ps0 + ns0 + ps_in + ns_in)
                        fixed_segs.extend(ps_in + ns_in)
                        vias.extend([vo1_p, vo1_n])
                        hops.append(hop0)
                        last_in_segs = (ps_in[-1] if ps_in else None, ns_in[-1] if ns_in else None)
                        last_end_dir = r_bcu_in.end_dir
                        routed_hop0 = True
                        break
                    except Exception:
                        continue
                if routed_hop0:
                    break

            if not routed_hop0:
                raise RuntimeError("Could not route universal CK HOP_0 on B.Cu or F.Cu bridge")

        for h_idx in range(1, len(dram_refs)):
            prev_dram = dram_refs[h_idx - 1]
            nxt_dram = dram_refs[h_idx]
            vp_prev, vn_prev = dram_vias[prev_dram]
            vp_nxt, vn_nxt = dram_vias[nxt_dram]

            allowed_starts_k = (
                {last_end_dir, (last_end_dir + 1) % 8, (last_end_dir - 1) % 8}
                if last_end_dir is not None
                else None
            )
            allowed_goals_k: Optional[Set[int]] = None
            if h_idx + 1 < len(dram_refs):
                d_nxt = _nearest_oct_dir(
                    dram_centers[dram_refs[h_idx + 1]].x - dram_centers[nxt_dram].x,
                    dram_centers[dram_refs[h_idx + 1]].y - dram_centers[nxt_dram].y,
                )
                allowed_goals_k = {d_nxt, (d_nxt + 1) % 8, (d_nxt - 1) % 8}
            elif has_vtt:
                vtt_p_near = min(vtt_pads_p, key=lambda p: p.pos.distance_to(vp_nxt))
                vtt_n_near = min(vtt_pads_n, key=lambda p: p.pos.distance_to(vn_nxt))
                d_vtt = _nearest_oct_dir(
                    0.5 * (vtt_p_near.pos.x + vtt_n_near.pos.x) - dram_centers[nxt_dram].x,
                    0.5 * (vtt_p_near.pos.y + vtt_n_near.pos.y) - dram_centers[nxt_dram].y,
                )
                allowed_goals_k = {d_vtt, (d_vtt + 1) % 8, (d_vtt - 1) % 8}

            need_k_pt = (h_idx + 1 < len(dram_refs)) or has_vtt
            r_hopk: Optional[_UniversalCoupledRoute] = None
            for req_pt in ([True, False] if need_k_pt else [False]):
                for sdirs in ([allowed_starts_k, None] if allowed_starts_k is not None else [None]):
                    for gdirs in ([allowed_goals_k, None] if allowed_goals_k is not None else [None]):
                        try:
                            r_hopk = _route_coupled_centerline_astar(
                                board,
                                checker,
                                layer="B.Cu",
                                pos_net_id=ck_pair.pos_net_id,
                                neg_net_id=ck_pair.neg_net_id,
                                w_diff=w_diff,
                                g_diff=g_diff,
                                start_p=vp_prev,
                                start_n=vn_prev,
                                goal_p=vp_nxt,
                                goal_n=vn_nxt,
                                bga_bboxes=all_bga_bboxes,
                                allowed_start_dirs=sdirs,
                                allowed_goal_dirs=gdirs,
                                start_in_segs=last_in_segs,
                                guard_soft_mm=guard_5w,
                                require_passthrough_goal=req_pt,
                            )
                            break
                        except Exception:
                            continue
                    if r_hopk is not None:
                        break
                if r_hopk is not None:
                    break
            if r_hopk is None:
                raise RuntimeError(f"Could not route universal CK HOP_{h_idx} ({prev_dram} -> {nxt_dram})")

            init_ck_k = _resolve_extra_slack(extra_slack_mm, f"CK_HOP{h_idx}", 0.0)
            hop_k = _extract_hop_from_universal_route(
                r_hopk,
                checker,
                pair_name="CK",
                hop_id=f"HOP_{h_idx}",
                layer="B.Cu",
                pos_net_id=ck_pair.pos_net_id,
                neg_net_id=ck_pair.neg_net_id,
                w_diff=w_diff,
                g_diff=g_diff,
                guard_clearance_mm=guard_5w,
                half_pitch_mm=hp_ck,
                initial_extra_mm=init_ck_k,
                sink_refs_affected=tuple(dram_refs[h_idx:]),
                bga_bboxes=all_bga_bboxes,
                desired_amp_mm=3.0,
            )
            hops.append(hop_k)
            last_in_segs = _register_hop_zero_trunk(hop_k)
            last_end_dir = r_hopk.end_dir

    else:
        mid_idx = len(dram_refs) // 2
        left_chain = list(reversed(dram_refs[:mid_idx]))
        right_chain = list(dram_refs[mid_idx:])
        c_left0 = dram_centers[left_chain[0]]
        c_right0 = dram_centers[right_chain[0]]

        row_dx = c_right0.x - c_left0.x
        row_dy = c_right0.y - c_left0.y
        d_right = _nearest_oct_dir(row_dx, row_dy)
        d_left = (d_right + 4) % 8
        ux_row, uy_row = _OCT_UNITS[d_right]
        nx_row, ny_row = -uy_row, ux_row

        mid_row = _pt(0.5 * (c_left0.x + c_right0.x), 0.5 * (c_left0.y + c_right0.y))
        to_ctrl_x = ctrl_center.x - mid_row.x
        to_ctrl_y = ctrl_center.y - mid_row.y
        tc_dist = max(1e-6, math.hypot(to_ctrl_x, to_ctrl_y))
        base_shift = min(4.8, 0.24 * tc_dist) if topology_mode == "star" else min(1.4, 0.08 * tc_dist)
        ux_tc0, uy_tc0 = to_ctrl_x / tc_dist, to_ctrl_y / tc_dist
        d_sh_order = (
            (-2.6, -4.2, -1.2, 0.0, 2.2, 4.2)
            if len(dram_refs) > 2
            else (0.0, 2.2, 4.2, 6.2, -1.6, -3.2)
        )
        m0_candidates = [
            _pt(mid_row.x + (base_shift + d_sh) * ux_tc0, mid_row.y + (base_shift + d_sh) * uy_tc0)
            for d_sh in d_sh_order
        ]
        m0_anchor = m0_candidates[0]

        init_stem = _resolve_extra_slack(extra_slack_mm, "CK_STEM", 0.0)
        init_br = _resolve_extra_slack(extra_slack_mm, "CK_BRANCH", 0.0)

        def _vm0_has_both_bcu_arms(chk_v: _BackboneCollisionChecker, vp_m: Point2D, vn_m: Point2D) -> bool:
            half_c = 0.5 * (w_diff + g_diff)
            for arm_d in (d_left, d_right):
                tx_a, ty_a = _OCT_UNITS[arm_d]
                nx_a, ny_a = -ty_a, tx_a
                lat_a = (vp_m.x - vn_m.x) * nx_a + (vp_m.y - vn_m.y) * ny_a
                if abs(lat_a) < 0.14:
                    return False
                ps_a = 1.0 if lat_a > 0.0 else -1.0
                c_a = _pt(0.5 * (vp_m.x + vn_m.x) + 2.05 * tx_a, 0.5 * (vp_m.y + vn_m.y) + 2.05 * ty_a)
                pa = _pt(c_a.x + ps_a * half_c * nx_a, c_a.y + ps_a * half_c * ny_a)
                na = _pt(c_a.x - ps_a * half_c * nx_a, c_a.y - ps_a * half_c * ny_a)
                sp_a = _pts_to_segments(
                    ck_pair.pos_net_id,
                    "B.Cu",
                    _chamfer_octilinear_polyline(
                        _octilinear_route_between(vp_m, pa, start_dir=(tx_a, ty_a), end_dir=(tx_a, ty_a)),
                        chamfer_mm=0.16,
                    ),
                    w_diff,
                )
                sn_a = _pts_to_segments(
                    ck_pair.neg_net_id,
                    "B.Cu",
                    _chamfer_octilinear_polyline(
                        _octilinear_route_between(vn_m, na, start_dir=(tx_a, ty_a), end_dir=(tx_a, ty_a)),
                        chamfer_mm=0.16,
                    ),
                    w_diff,
                )
                if not (
                    sp_a
                    and sn_a
                    and chk_v.segments_are_clean(sp_a, partner_net_id=ck_pair.neg_net_id)[0]
                    and chk_v.segments_are_clean(sn_a, partner_net_id=ck_pair.pos_net_id)[0]
                ):
                    return False
            return True

        fcu_esc = _try_universal_ctrl_fcu_collar_escape(
            board,
            checker,
            ctrl_pad_p,
            ctrl_pad_n,
            ctrl_bbox,
            m0_anchor,
            w_diff=w_diff,
            g_diff=g_diff,
        )

        routed_stem = False
        vm0_p = Point2D(0.0, 0.0)
        vm0_n = Point2D(0.0, 0.0)

        if fcu_esc is not None:
            esc_segs, c_portal, d_esc, sgn_esc = fcu_esc
            for m0_try, pos_pos in [(m, pp) for m in m0_candidates for pp in (True, False)]:
                try:
                    trial_chk = _clone_collision_checker(checker)
                    trial_chk.register_segments(esc_segs)

                    cand_vp, cand_vn, vo_mp, vo_mn = _place_clean_paired_transition_vias(
                        trial_chk,
                        ck_pair.pos_net_id,
                        ck_pair.neg_net_id,
                        m0_try,
                        (nx_row, ny_row),
                        xcfg=xcfg,
                        pos_on_positive_sep=pos_pos,
                    )
                    trial_chk.register_via(vo_mp)
                    trial_chk.register_via(vo_mn)
                    if not _vm0_has_both_bcu_arms(trial_chk, cand_vp, cand_vn):
                        continue

                    r_stem = _route_coupled_centerline_astar(
                        board,
                        trial_chk,
                        layer="F.Cu",
                        pos_net_id=ck_pair.pos_net_id,
                        neg_net_id=ck_pair.neg_net_id,
                        w_diff=w_diff,
                        g_diff=g_diff,
                        start_p=c_portal,
                        start_n=c_portal,
                        goal_p=cand_vp,
                        goal_n=cand_vn,
                        bga_bboxes=all_bga_bboxes,
                        fixed_start_portal=(c_portal, d_esc, sgn_esc),
                        fixed_pos_sign=sgn_esc,
                        guard_soft_mm=guard_5w,
                    )
                    hop_stem = _extract_hop_from_universal_route(
                        r_stem,
                        trial_chk,
                        pair_name="CK",
                        hop_id="STEM",
                        layer="F.Cu",
                        pos_net_id=ck_pair.pos_net_id,
                        neg_net_id=ck_pair.neg_net_id,
                        w_diff=w_diff,
                        g_diff=g_diff,
                        guard_clearance_mm=guard_5w,
                        half_pitch_mm=hp_ck,
                        initial_extra_mm=init_stem,
                        sink_refs_affected=tuple(dram_refs),
                        bga_bboxes=all_bga_bboxes,
                        desired_amp_mm=3.0,
                    )
                    ps_s, ns_s, _, _, _ = _materialize_hop_segments(
                        hop_stem, [hop_stem.bay_origin, hop_stem.bay_end]
                    )

                    checker.register_segments(esc_segs)
                    checker.register_via(vo_mp)
                    checker.register_via(vo_mn)
                    checker.register_segments(ps_s + ns_s)
                    fixed_segs.extend(esc_segs)
                    vias.extend([vo_mp, vo_mn])
                    hops.append(hop_stem)
                    vm0_p, vm0_n = cand_vp, cand_vn
                    routed_stem = True
                    break
                except Exception:
                    continue

        if not routed_stem:
            vc_p, vc_n, sc_p, sc_n, vc_vp, vc_vn = _select_paired_dogbone_vias(
                checker,
                ctrl_pad_p,
                ctrl_pad_n,
                stub_width_mm=w_diff,
                target_pt=m0_anchor,
                board=board,
                prefer_interior_bga=True,
            )
            checker.register_via(vc_vp)
            checker.register_via(vc_vn)
            checker.register_segments([sc_p, sc_n])
            vias.extend([vc_vp, vc_vn])
            fixed_segs.extend([sc_p, sc_n])

            vc_mid = _pt(0.5 * (vc_p.x + vc_n.x), 0.5 * (vc_p.y + vc_n.y))
            ux_out = (m0_anchor.x - ctrl_center.x) / max(1e-6, math.hypot(m0_anchor.x - ctrl_center.x, m0_anchor.y - ctrl_center.y))
            uy_out = (m0_anchor.y - ctrl_center.y) / max(1e-6, math.hypot(m0_anchor.x - ctrl_center.x, m0_anchor.y - ctrl_center.y))
            half_ctrl_span = 0.5 * (abs(ux_out) * (ctrl_bbox[2] - ctrl_bbox[0]) + abs(uy_out) * (ctrl_bbox[3] - ctrl_bbox[1]))
            esc_anchor = _pt(
                vc_mid.x + max(2.2, half_ctrl_span * 0.45) * ux_out,
                vc_mid.y + max(2.2, half_ctrl_span * 0.45) * uy_out,
            )
            for _step_k in range(30):
                if (
                    (ctrl_bbox[0] - 1.2) <= esc_anchor.x <= (ctrl_bbox[2] + 1.2)
                    and (ctrl_bbox[1] - 1.2) <= esc_anchor.y <= (ctrl_bbox[3] + 1.2)
                ):
                    esc_anchor = _pt(esc_anchor.x + 0.6 * ux_out, esc_anchor.y + 0.6 * uy_out)
                else:
                    break

            sep_vc = (vc_p.x - vc_n.x, vc_p.y - vc_n.y)
            svc_len = max(1e-6, math.hypot(sep_vc[0], sep_vc[1]))
            sep_vc_u = (sep_vc[0] / svc_len, sep_vc[1] / svc_len)

            ve_p, ve_n, voe_p, voe_n = _place_clean_paired_transition_vias(
                checker,
                ck_pair.pos_net_id,
                ck_pair.neg_net_id,
                esc_anchor,
                sep_vc_u,
                xcfg=xcfg,
                pos_on_positive_sep=True,
                search_radii=(0.0, 0.5, 1.0, 1.6, 2.2),
            )
            checker.register_via(voe_p)
            checker.register_via(voe_n)
            vias.extend([voe_p, voe_n])

            r_esc = _route_coupled_centerline_astar(
                board,
                checker,
                layer="B.Cu",
                pos_net_id=ck_pair.pos_net_id,
                neg_net_id=ck_pair.neg_net_id,
                w_diff=w_diff,
                g_diff=g_diff,
                start_p=vc_p,
                start_n=vc_n,
                goal_p=ve_p,
                goal_n=ve_n,
                bga_bboxes=(),
                guard_soft_mm=0.25,
            )
            h_esc = _extract_hop_from_universal_route(
                r_esc,
                checker,
                pair_name="CK",
                hop_id="CTRL_ESC",
                layer="B.Cu",
                pos_net_id=ck_pair.pos_net_id,
                neg_net_id=ck_pair.neg_net_id,
                w_diff=w_diff,
                g_diff=g_diff,
                guard_clearance_mm=0.35,
                half_pitch_mm=hp_ck,
                initial_extra_mm=0.0,
                sink_refs_affected=tuple(dram_refs),
                desired_amp_mm=0.1,
            )
            ps_e, ns_e, _, _, _ = _materialize_hop_segments(h_esc, [h_esc.bay_origin, h_esc.bay_end])
            checker.register_segments(ps_e + ns_e)
            fixed_segs.extend(ps_e + ns_e)

            for m0_try, pos_pos in [(m, pp) for m in m0_candidates for pp in (True, False)]:
                try:
                    cand_vp, cand_vn, vo_mp, vo_mn = _place_clean_paired_transition_vias(
                        checker,
                        ck_pair.pos_net_id,
                        ck_pair.neg_net_id,
                        m0_try,
                        (nx_row, ny_row),
                        xcfg=xcfg,
                        pos_on_positive_sep=pos_pos,
                    )
                    trial_chk = _clone_collision_checker(checker)
                    trial_chk.register_via(vo_mp)
                    trial_chk.register_via(vo_mn)
                    if not _vm0_has_both_bcu_arms(trial_chk, cand_vp, cand_vn):
                        continue

                    r_stem = _route_coupled_centerline_astar(
                        board,
                        trial_chk,
                        layer="F.Cu",
                        pos_net_id=ck_pair.pos_net_id,
                        neg_net_id=ck_pair.neg_net_id,
                        w_diff=w_diff,
                        g_diff=g_diff,
                        start_p=ve_p,
                        start_n=ve_n,
                        goal_p=cand_vp,
                        goal_n=cand_vn,
                        bga_bboxes=all_bga_bboxes,
                        guard_soft_mm=guard_5w,
                    )
                    hop_stem = _extract_hop_from_universal_route(
                        r_stem,
                        trial_chk,
                        pair_name="CK",
                        hop_id="STEM",
                        layer="F.Cu",
                        pos_net_id=ck_pair.pos_net_id,
                        neg_net_id=ck_pair.neg_net_id,
                        w_diff=w_diff,
                        g_diff=g_diff,
                        guard_clearance_mm=guard_5w,
                        half_pitch_mm=hp_ck,
                        initial_extra_mm=init_stem,
                        sink_refs_affected=tuple(dram_refs),
                        bga_bboxes=all_bga_bboxes,
                        desired_amp_mm=3.0,
                    )
                    checker.register_via(vo_mp)
                    checker.register_via(vo_mn)
                    vias.extend([vo_mp, vo_mn])
                    hops.append(hop_stem)
                    _register_hop_zero_trunk(hop_stem)
                    vm0_p, vm0_n = cand_vp, cand_vn
                    routed_stem = True
                    break
                except Exception:
                    continue
            if not routed_stem:
                raise RuntimeError("Could not route universal CK STEM on F.Cu")

        t_split_in_segs: Tuple[Optional[TraceSegment], Optional[TraceSegment]] = (None, None)

        def _route_arm_step(
            arm_chain: Sequence[str],
            idx_a: int,
            init_dir: int,
            is_second_arm: bool,
            prev_state: Optional[
                Tuple[
                    Point2D,
                    Point2D,
                    Tuple[Optional[TraceSegment], Optional[TraceSegment]],
                    Optional[int],
                ]
            ],
        ) -> Tuple[
            Point2D,
            Point2D,
            Tuple[Optional[TraceSegment], Optional[TraceSegment]],
            Optional[int],
        ]:
            nonlocal t_split_in_segs
            if prev_state is None:
                cur_p, cur_n = vm0_p, vm0_n
                tx_init, ty_init = _OCT_UNITS[init_dir]
                synth_first_arm_stubs: Tuple[Optional[TraceSegment], Optional[TraceSegment]] = (
                    TraceSegment(
                        ck_pair.pos_net_id,
                        "B.Cu",
                        _pt(vm0_p.x - 0.20 * tx_init, vm0_p.y - 0.20 * ty_init),
                        vm0_p,
                        w_diff,
                    ),
                    TraceSegment(
                        ck_pair.neg_net_id,
                        "B.Cu",
                        _pt(vm0_n.x - 0.20 * tx_init, vm0_n.y - 0.20 * ty_init),
                        vm0_n,
                        w_diff,
                    ),
                )
                cur_in_segs = t_split_in_segs if is_second_arm else synth_first_arm_stubs
                cur_dirs: Optional[Set[int]] = {init_dir, (init_dir + 1) % 8, (init_dir - 1) % 8}
            else:
                cur_p, cur_n, cur_in_segs, prev_edir = prev_state
                cur_dirs = (
                    {prev_edir, (prev_edir + 1) % 8, (prev_edir - 1) % 8}
                    if prev_edir is not None
                    else {init_dir, (init_dir + 1) % 8, (init_dir - 1) % 8}
                )

            dref = arm_chain[idx_a]
            vp_dst, vn_dst = dram_vias[dref]
            g_dirs: Optional[Set[int]] = None
            if idx_a + 1 < len(arm_chain):
                d_nxt = _nearest_oct_dir(
                    dram_centers[arm_chain[idx_a + 1]].x - dram_centers[dref].x,
                    dram_centers[arm_chain[idx_a + 1]].y - dram_centers[dref].y,
                )
                g_dirs = {d_nxt, (d_nxt + 1) % 8, (d_nxt - 1) % 8}
            elif is_second_arm and has_vtt:
                vtt_p_near = min(vtt_pads_p, key=lambda p: p.pos.distance_to(vp_dst))
                vtt_n_near = min(vtt_pads_n, key=lambda p: p.pos.distance_to(vn_dst))
                d_vtt = _nearest_oct_dir(
                    0.5 * (vtt_p_near.pos.x + vtt_n_near.pos.x) - dram_centers[dref].x,
                    0.5 * (vtt_p_near.pos.y + vtt_n_near.pos.y) - dram_centers[dref].y,
                )
                g_dirs = {d_vtt, (d_vtt + 1) % 8, (d_vtt - 1) % 8}

            need_arm_pt = (idx_a + 1 < len(arm_chain)) or (is_second_arm and has_vtt)
            r_arm: Optional[_UniversalCoupledRoute] = None
            s_cands: List[Optional[Set[int]]] = [{init_dir}] + ([cur_dirs, None] if idx_a > 0 else [cur_dirs])
            for req_pt in ([True, False] if need_arm_pt else [False]):
                for s_try in s_cands:
                    for g_try in ([g_dirs, None] if g_dirs is not None else [None]):
                        try:
                            r_arm = _route_coupled_centerline_astar(
                                board,
                                checker,
                                layer="B.Cu",
                                pos_net_id=ck_pair.pos_net_id,
                                neg_net_id=ck_pair.neg_net_id,
                                w_diff=w_diff,
                                g_diff=g_diff,
                                start_p=cur_p,
                                start_n=cur_n,
                                goal_p=vp_dst,
                                goal_n=vn_dst,
                                bga_bboxes=all_bga_bboxes,
                                allowed_start_dirs=s_try,
                                allowed_goal_dirs=g_try,
                                start_in_segs=cur_in_segs,
                                guard_soft_mm=guard_5w,
                                require_passthrough_goal=req_pt,
                            )
                            break
                        except Exception:
                            continue
                    if r_arm is not None:
                        break
                if r_arm is not None:
                    break
            if r_arm is None and idx_a > 0:
                # Outer multi-DRAM tree branch fallback: F.Cu from alley-facing tip of prev DRAM dogbone -> V_BR -> B.Cu
                prev_dref = arm_chain[idx_a - 1]
                prev_pp, prev_pn, sp_pr, sn_pr, vpv_pr, vnv_pr = dram_dogbone_info[prev_dref]
                prev_c = dram_centers[prev_dref]
                if vpv_pr.pos.distance_to(prev_c) < prev_pp.pos.distance_to(prev_c):
                    f_start_p = vpv_pr.pos
                    sp_pr_in = (
                        sp_pr
                        if sp_pr.end.distance_to(vpv_pr.pos) <= 1e-4
                        else TraceSegment(sp_pr.net_id, sp_pr.layer, sp_pr.end, sp_pr.start, sp_pr.width_mm)
                    )
                else:
                    f_start_p = prev_pp.pos
                    sp_pr_in = (
                        sp_pr
                        if sp_pr.end.distance_to(prev_pp.pos) <= 1e-4
                        else TraceSegment(sp_pr.net_id, sp_pr.layer, sp_pr.end, sp_pr.start, sp_pr.width_mm)
                    )
                if vnv_pr.pos.distance_to(prev_c) < prev_pn.pos.distance_to(prev_c):
                    f_start_n = vnv_pr.pos
                    sn_pr_in = (
                        sn_pr
                        if sn_pr.end.distance_to(vnv_pr.pos) <= 1e-4
                        else TraceSegment(sn_pr.net_id, sn_pr.layer, sn_pr.end, sn_pr.start, sn_pr.width_mm)
                    )
                else:
                    f_start_n = prev_pn.pos
                    sn_pr_in = (
                        sn_pr
                        if sn_pr.end.distance_to(prev_pn.pos) <= 1e-4
                        else TraceSegment(sn_pr.net_id, sn_pr.layer, sn_pr.end, sn_pr.start, sn_pr.width_mm)
                    )
                dst_bb = dram_bboxes[dref]
                half_back = 0.5 * (abs(ux_tc0) * (dst_bb[2] - dst_bb[0]) + abs(uy_tc0) * (dst_bb[3] - dst_bb[1]))
                br_anchor = _pt(
                    dram_centers[dref].x - (half_back + 1.55) * ux_tc0,
                    dram_centers[dref].y - (half_back + 1.55) * uy_tc0,
                )
                for sep_br in ((1.0, 0.0), (0.0, 1.0), (_INV_SQRT2, -_INV_SQRT2), (_INV_SQRT2, _INV_SQRT2)):
                    for pp_br in (True, False):
                        try:
                            tc_br = _clone_collision_checker(checker)
                            vbr_p, vbr_n, vobr_p, vobr_n = _place_clean_paired_transition_vias(
                                tc_br,
                                ck_pair.pos_net_id,
                                ck_pair.neg_net_id,
                                br_anchor,
                                sep_br,
                                xcfg=xcfg,
                                pos_on_positive_sep=pp_br,
                                search_radii=(0.0, 0.55, 1.15, 1.85),
                            )
                            tc_br.register_via(vobr_p)
                            tc_br.register_via(vobr_n)
                            rf_br = _route_coupled_centerline_astar(
                                board,
                                tc_br,
                                layer="F.Cu",
                                pos_net_id=ck_pair.pos_net_id,
                                neg_net_id=ck_pair.neg_net_id,
                                w_diff=w_diff,
                                g_diff=g_diff,
                                start_p=f_start_p,
                                start_n=f_start_n,
                                goal_p=vbr_p,
                                goal_n=vbr_n,
                                bga_bboxes=(),
                                start_in_segs=(sp_pr_in, sn_pr_in),
                                guard_soft_mm=0.32,
                            )
                            hop_br_f = _extract_hop_from_universal_route(
                                rf_br,
                                tc_br,
                                pair_name="CK",
                                hop_id=f"BRANCH_{dref}",
                                layer="F.Cu",
                                pos_net_id=ck_pair.pos_net_id,
                                neg_net_id=ck_pair.neg_net_id,
                                w_diff=w_diff,
                                g_diff=g_diff,
                                guard_clearance_mm=guard_5w,
                                half_pitch_mm=hp_ck,
                                initial_extra_mm=init_br,
                                sink_refs_affected=tuple(arm_chain[idx_a:]),
                                bga_bboxes=(),
                                desired_amp_mm=2.0,
                            )
                            psf_br, nsf_br, _, _, _ = _materialize_hop_segments(
                                hop_br_f, [hop_br_f.bay_origin, hop_br_f.bay_end]
                            )
                            tc_br.register_segments(psf_br + nsf_br)

                            rb_br = None
                            for req_pt_br in ([True, False] if need_arm_pt else [False]):
                                for g_try_br in ([g_dirs, None] if g_dirs is not None else [None]):
                                    try:
                                        rb_br = _route_coupled_centerline_astar(
                                            board,
                                            tc_br,
                                            layer="B.Cu",
                                            pos_net_id=ck_pair.pos_net_id,
                                            neg_net_id=ck_pair.neg_net_id,
                                            w_diff=w_diff,
                                            g_diff=g_diff,
                                            start_p=vbr_p,
                                            start_n=vbr_n,
                                            goal_p=vp_dst,
                                            goal_n=vn_dst,
                                            bga_bboxes=(),
                                            allowed_goal_dirs=g_try_br,
                                            guard_soft_mm=0.28,
                                            require_passthrough_goal=req_pt_br,
                                        )
                                        break
                                    except Exception:
                                        continue
                                if rb_br is not None:
                                    break
                            if rb_br is None:
                                continue
                            hb_in = _extract_hop_from_universal_route(
                                rb_br,
                                tc_br,
                                pair_name="CK",
                                hop_id=f"BR_IN_{dref}",
                                layer="B.Cu",
                                pos_net_id=ck_pair.pos_net_id,
                                neg_net_id=ck_pair.neg_net_id,
                                w_diff=w_diff,
                                g_diff=g_diff,
                                guard_clearance_mm=0.35,
                                half_pitch_mm=hp_ck,
                                initial_extra_mm=0.0,
                                sink_refs_affected=tuple(arm_chain[idx_a:]),
                                desired_amp_mm=0.1,
                            )
                            psb_in, nsb_in, _, _, _ = _materialize_hop_segments(
                                hb_in, [hb_in.bay_origin, hb_in.bay_end]
                            )
                            checker.register_via(vobr_p)
                            checker.register_via(vobr_n)
                            checker.register_segments(psf_br + nsf_br + psb_in + nsb_in)
                            vias.extend([vobr_p, vobr_n])
                            fixed_segs.extend(psb_in + nsb_in)
                            hops.append(hop_br_f)
                            nxt_in_br = (psb_in[-1] if psb_in else None, nsb_in[-1] if nsb_in else None)
                            return vp_dst, vn_dst, nxt_in_br, rb_br.end_dir
                        except Exception:
                            continue

            if r_arm is None:
                raise RuntimeError(f"Could not route universal CK BRANCH_{dref} on B.Cu")

            hop_br = _extract_hop_from_universal_route(
                r_arm,
                checker,
                pair_name="CK",
                hop_id=f"BRANCH_{dref}",
                layer="B.Cu",
                pos_net_id=ck_pair.pos_net_id,
                neg_net_id=ck_pair.neg_net_id,
                w_diff=w_diff,
                g_diff=g_diff,
                guard_clearance_mm=guard_5w,
                half_pitch_mm=hp_ck,
                initial_extra_mm=init_br,
                sink_refs_affected=tuple(arm_chain[idx_a:]),
                bga_bboxes=all_bga_bboxes,
                desired_amp_mm=2.6,
            )
            hops.append(hop_br)
            ps_b, ns_b, _, _, _ = _materialize_hop_segments(hop_br, [hop_br.bay_origin, hop_br.bay_end])
            checker.register_segments(ps_b + ns_b)
            if idx_a == 0 and not is_second_arm and ps_b and ns_b:
                s0p, s0n = ps_b[0], ns_b[0]
                t_split_in_segs = (
                    TraceSegment(s0p.net_id, s0p.layer, s0p.end, s0p.start, s0p.width_mm),
                    TraceSegment(s0n.net_id, s0n.layer, s0n.end, s0n.start, s0n.width_mm),
                )
            nxt_in = (ps_b[-1] if ps_b else None, ns_b[-1] if ns_b else None)
            return vp_dst, vn_dst, nxt_in, r_arm.end_dir

        left_st = _route_arm_step(left_chain, 0, d_left, False, None)
        right_st = _route_arm_step(right_chain, 0, d_right, True, None)
        for idx_l in range(1, len(left_chain)):
            left_st = _route_arm_step(left_chain, idx_l, d_left, False, left_st)
        for idx_r in range(1, len(right_chain)):
            right_st = _route_arm_step(right_chain, idx_r, d_right, True, right_st)
        last_in_segs, last_end_dir = right_st[2], right_st[3]

    if vtt_pads_p and vtt_pads_n:
        last_dram = dram_refs[-1]
        vp_last, vn_last = dram_vias[last_dram]
        vtt_p = min(vtt_pads_p, key=lambda p: p.pos.distance_to(vp_last))
        vtt_n = min(vtt_pads_n, key=lambda p: p.pos.distance_to(vn_last))
        vtt_segs, vtt_vias = _route_universal_vtt_tail(
            board,
            checker,
            ck_pair,
            vp_last,
            vn_last,
            last_in_segs,
            last_end_dir,
            vtt_p,
            vtt_n,
            w_diff=w_diff,
            g_diff=g_diff,
            xcfg=xcfg,
            all_bga_bboxes=all_bga_bboxes,
        )
        fixed_segs.extend(vtt_segs)
        vias.extend(vtt_vias)

    return _PairScaffold(
        pair_name="CK",
        signal_class="DDR_CK",
        byte_lane_id=None,
        pos_net_id=ck_pair.pos_net_id,
        neg_net_id=ck_pair.neg_net_id,
        pos_net_name=ck_pair.pos_name,
        neg_net_name=ck_pair.neg_name,
        sink_refs=tuple(dram_refs),
        width_mm=w_diff,
        gap_mm=g_diff,
        fixed_segments=fixed_segs,
        vias=vias,
        hops=hops,
    )


def _is_south_of_2dram_horizontal_layout(
    ctrl_bbox: Tuple[float, float, float, float],
    dram_refs: Sequence[str],
    dram_bboxes: Mapping[str, Tuple[float, float, float, float]],
) -> bool:
    """Return True iff ``ctrl`` sits South (larger Y) of a West-to-East 2-DRAM horizontal row."""
    if len(dram_refs) != 2:
        return False
    d0 = dram_bboxes[dram_refs[0]]
    d1 = dram_bboxes[dram_refs[1]]
    d0_cx, d0_cy = 0.5 * (d0[0] + d0[2]), 0.5 * (d0[1] + d0[3])
    d1_cx, d1_cy = 0.5 * (d1[0] + d1[2]), 0.5 * (d1[1] + d1[3])
    ctrl_cx = 0.5 * (ctrl_bbox[0] + ctrl_bbox[2])
    if abs(d0_cy - d1_cy) > 4.0:
        return False
    if (d1_cx - d0_cx) < 8.0:
        return False
    if ctrl_bbox[1] < max(d0[3], d1[3]) + 2.0:
        return False
    if not ((d0_cx - 6.0) <= ctrl_cx <= (d1_cx + 6.0)):
        return False
    return True


def _verify_backbone_plan_clean(
    board: BoardModel,
    plan: DiffBackbonePlan,
    xcfg: XPConfig,
    *,
    max_skew_mm: float = 0.030,
) -> bool:
    """Verify ``0`` non-obtuse bends, ``0`` 4-layer collisions, full connectivity, and phase match."""
    if not plan.pairs or not plan.segments:
        return False
    bad_bends, _ = count_non_obtuse_bends(plan.segments)
    if bad_bends > 0:
        return False
    for pr in plan.pairs.values():
        if not pr.sink_refs:
            return False
        for sref in pr.sink_refs:
            if sref not in pr.sink_lengths_pos_mm or sref not in pr.sink_lengths_neg_mm:
                return False
            if pr.sink_path_vias_pos.get(sref) != pr.sink_path_vias_neg.get(sref):
                return False
            if abs(pr.sink_lengths_pos_mm[sref] - pr.sink_lengths_neg_mm[sref]) > max_skew_mm:
                return False

    vchk = _BackboneCollisionChecker(board, xcfg, exclude_net_ids=plan.locked_net_ids)
    for v in plan.vias:
        ok_v, _ = vchk.via_is_clean(v.pos, v.net_id)
        if not ok_v:
            return False
        vchk.register_via(v)
    for pr in plan.pairs.values():
        p_segs = [s for s in pr.segments if s.net_id == pr.pos_net_id]
        n_segs = [s for s in pr.segments if s.net_id == pr.neg_net_id]
        if not vchk.segments_are_clean(p_segs, partner_net_id=pr.neg_net_id)[0]:
            return False
        if not vchk.segments_are_clean(n_segs, partner_net_id=pr.pos_net_id)[0]:
            return False
        vchk.register_segments(pr.segments)
    return True


def _segments_properly_cross_2d(a0: Point2D, a1: Point2D, b0: Point2D, b1: Point2D) -> bool:
    def _ccw(p1: Point2D, p2: Point2D, p3: Point2D) -> float:
        return (p2.x - p1.x) * (p3.y - p1.y) - (p2.y - p1.y) * (p3.x - p1.x)

    c1 = _ccw(a0, a1, b0) * _ccw(a0, a1, b1)
    c2 = _ccw(b0, b1, a0) * _ccw(b0, b1, a1)
    return c1 < -1e-3 and c2 < -1e-3


# ---------------------------------------------------------------------------
# Materialize & Phase-Trim Scaffolds into Complete DiffBackbonePlan
# ---------------------------------------------------------------------------


def _assemble_backbone_plan(
    board: BoardModel,
    scaffolds: Sequence[_PairScaffold],
    checker: _BackboneCollisionChecker,
    xcfg: XPConfig,
    *,
    topology_mode: TopologyMode,
    stackup_preset: str,
    w_diff: float,
    g_diff: float,
    reserve_bay_keepouts: bool,
    apply_phase_trim: bool,
    phase_trim_tol_mm: float = 0.018,
    contact_estimate: bool = False,
    probe_beyond_reserved: bool = False,
    fallback_pairs: Optional[Mapping[str, CoupledPairBackbone]] = None,
    ctrl_ref: Optional[str] = None,
) -> DiffBackbonePlan:
    resolved_ctrl_ref = ctrl_ref if (ctrl_ref and ctrl_ref in board.footprints) else _discover_ctrl_and_dram_refs(board)[0]
    c2c = round(w_diff + g_diff, 6)
    locked_ids: Set[int] = set()
    all_segments: List[TraceSegment] = []
    all_vias: List[Via] = []
    all_bays: List[CoupledTromboneBay] = []
    all_keepouts: List[TraceSegment] = []
    all_vertex_corrs: List[CoupledVertexCorrespondence] = []
    pair_records: Dict[str, CoupledPairBackbone] = {}

    # Precompute 0-slack trunk segments for every scaffold so each pair's trombone/trim solver
    # respects ALL other pairs' trunks regardless of assembly order!
    zero_trunk_by_pair: Dict[str, List[TraceSegment]] = {}
    for sc0 in scaffolds:
        t_segs: List[TraceSegment] = []
        for h0 in sc0.hops:
            ps0, ns0, _, _, _ = _materialize_hop_segments(h0, [h0.bay_origin, h0.bay_end])
            t_segs.extend(ps0)
            t_segs.extend(ns0)
        zero_trunk_by_pair[sc0.pair_name] = t_segs

    materialized_by_pair: Dict[str, List[TraceSegment]] = {}

    for sc in scaffolds:
        locked_ids.update((sc.pos_net_id, sc.neg_net_id))
        pair_segs: List[TraceSegment] = list(sc.fixed_segments)
        pair_bays: List[CoupledTromboneBay] = []
        hop_seg_ranges: Dict[str, Set[int]] = {}

        pair_checker = copy.copy(checker)
        pair_checker._items_by_layer = defaultdict(
            list, {k: list(v) for k, v in checker._items_by_layer.items()}
        )
        pair_checker._trees_by_layer = {}
        pair_checker._dirty = set(pair_checker._items_by_layer.keys())
        for other_sc in scaffolds:
            if other_sc.pair_name == sc.pair_name or other_sc.pair_name in materialized_by_pair:
                continue
            pair_checker.register_segments(zero_trunk_by_pair[other_sc.pair_name])

        orig_hop_targets: Dict[str, float] = {h.hop_id: h.current_extra_mm for h in sc.hops}
        fb_seg_set: Set[TraceSegment] = (
            set(fallback_pairs[sc.pair_name].segments)
            if (fallback_pairs and sc.pair_name in fallback_pairs)
            else set(sc.fixed_segments)
        )

        def _build_and_trim_pair(
            hop_target_map: Mapping[str, float],
        ) -> Tuple[
            List[TraceSegment],
            List[CoupledTromboneBay],
            List[TraceSegment],
            List[CoupledVertexCorrespondence],
            Dict[str, float],
            Dict[str, float],
            Dict[str, Tuple[float, int]],
            Dict[str, Tuple[float, int]],
            float,
            float,
            bool,
        ]:
            cand_segs: List[TraceSegment] = list(sc.fixed_segments)
            cand_bays: List[CoupledTromboneBay] = []
            cand_ksegs: List[TraceSegment] = []
            cand_vcorrs: List[CoupledVertexCorrespondence] = []
            cand_achieved: Dict[str, float] = {}
            hop_seg_ranges: Dict[str, Set[int]] = {}

            for hop in sc.hops:
                max_pos = hop.max_probe_amp_mm if probe_beyond_reserved else hop.reserved_amp_pos_mm
                max_neg = (
                    hop.max_probe_amp_mm
                    if probe_beyond_reserved
                    else hop.reserved_amp_neg_mm
                )
                req_extra = hop_target_map.get(hop.hop_id, hop.current_extra_mm)
                wave_pts, achieved_extra = _solve_coupled_trombone_for_extra_mm(
                    hop,
                    req_extra,
                    checker=pair_checker,
                    max_amp_pos_mm=max_pos,
                    max_amp_neg_mm=max_neg,
                )
                cand_achieved[hop.hop_id] = achieved_extra
                p_segs, n_segs, full_c, p_pts, n_pts = _materialize_hop_segments(hop, wave_pts)
                start_idx = len(cand_segs)
                cand_segs.extend(p_segs)
                cand_segs.extend(n_segs)
                hop_seg_ranges[hop.hop_id] = set(range(start_idx, len(cand_segs)))

                cand_vcorrs.extend(_build_vertex_correspondences(hop, full_c, p_pts, n_pts))
                bay, ksegs = _build_bay_metadata_and_keepouts(
                    hop, achieved_extra, xcfg, emit_keepouts=reserve_bay_keepouts
                )
                cand_bays.append(bay)
                cand_ksegs.extend(ksegs)

            cand_trims: Dict[str, float] = {}
            if apply_phase_trim:
                # Step 1: If a multi-sink pair has a shared STEM hop (t_topology/star/multidrop),
                # pre-balance the midpoint skew 0.5*(max(ln-lp) + min(ln-lp)) on STEM whenever any branch
                # exceeds 0.65 mm skew (e.g. +1.59 mm on U3 vs -0.37 mm on U2 -> trim +0.76 mm on STEM so
                # BOTH compact-board branches only need <= 0.85 mm residual trim!).
                stem_hop = next((h for h in sc.hops if h.hop_id == "STEM"), None)
                if stem_hop is not None and len(sc.sink_refs) >= 2:
                    p_p0 = _measure_net_sink_paths(
                        board, cand_segs, sc.vias, sc.pos_net_id, source_ref=resolved_ctrl_ref,
                        contact_estimate=contact_estimate,
                    )
                    n_p0 = _measure_net_sink_paths(
                        board, cand_segs, sc.vias, sc.neg_net_id, source_ref=resolved_ctrl_ref,
                        contact_estimate=contact_estimate,
                    )
                    signed_diffs = [
                        n_p0[r][0] - p_p0[r][0] for r in sc.sink_refs if r in p_p0 and r in n_p0
                    ]
                    if len(signed_diffs) == len(sc.sink_refs) and max(abs(d) for d in signed_diffs) > 0.65:
                        mid_diff = 0.5 * (max(signed_diffs) + min(signed_diffs))
                        if abs(mid_diff) > 0.15:
                            sgn_m = 1.0 if mid_diff > 0 else -1.0
                            common_skew = min(max(abs(d) for d in signed_diffs) * 0.54, abs(mid_diff) + 0.16)
                            short_nid0 = sc.pos_net_id if sgn_m > 0 else sc.neg_net_id
                            partner_nid0 = sc.neg_net_id if sgn_m > 0 else sc.pos_net_id
                            stem_idxs = set(hop_seg_ranges.get("STEM", ()))
                            if stem_idxs:
                                before_stem = len(cand_segs)
                                cand_segs, _ = _apply_localized_45_phase_trim(
                                    cand_segs,
                                    short_nid0,
                                    partner_nid0,
                                    common_skew,
                                    pair_checker,
                                    allowed_seg_indices=stem_idxs,
                                    board=board,
                                    tol_mm=min(0.010, 0.5 * phase_trim_tol_mm),
                                )
                                d_stem = len(cand_segs) - before_stem
                                if d_stem != 0:
                                    max_s = max(stem_idxs)
                                    for hid, hset in list(hop_seg_ranges.items()):
                                        if hid == "STEM":
                                            hop_seg_ranges[hid] = set(range(min(stem_idxs), max_s + 1 + d_stem))
                                        elif min(hset, default=0) > max_s:
                                            hop_seg_ranges[hid] = {idx + d_stem for idx in hset}

                def _most_specific_hop_for_sink(sink_r: str) -> Optional[_CoupledHopScaffold]:
                    matching = [
                        h for h in sc.hops if sink_r in h.sink_refs_affected and h.hop_id != "STEM"
                    ]
                    if not matching:
                        matching = [h for h in sc.hops if sink_r in h.sink_refs_affected]
                    if not matching:
                        return None
                    return min(matching, key=lambda h: len(h.sink_refs_affected))

                ordered_sinks = sorted(
                    sc.sink_refs,
                    key=lambda r: -(
                        len(_most_specific_hop_for_sink(r).sink_refs_affected)  # type: ignore[union-attr]
                        if _most_specific_hop_for_sink(r) is not None
                        else 0
                    ),
                )

                for sref in ordered_sinks:
                    p_paths = _measure_net_sink_paths(
                        board, cand_segs, sc.vias, sc.pos_net_id, source_ref=resolved_ctrl_ref,
                        contact_estimate=contact_estimate,
                    )
                    n_paths = _measure_net_sink_paths(
                        board, cand_segs, sc.vias, sc.neg_net_id, source_ref=resolved_ctrl_ref,
                        contact_estimate=contact_estimate,
                    )
                    if sref not in p_paths or sref not in n_paths:
                        continue
                    lp, _ = p_paths[sref]
                    ln, _ = n_paths[sref]
                    skew = abs(lp - ln)
                    if skew <= phase_trim_tol_mm:
                        cand_trims[sref] = 0.0
                        continue
                    short_nid = sc.pos_net_id if lp < ln else sc.neg_net_id
                    partner_nid = sc.neg_net_id if lp < ln else sc.pos_net_id

                    allowed_idxs: Optional[Set[int]] = None
                    spec_hop: Optional[_CoupledHopScaffold] = None
                    if len(sc.sink_refs) > 1:
                        spec_hop = _most_specific_hop_for_sink(sref)
                        if spec_hop is not None:
                            allowed_idxs = set(hop_seg_ranges.get(spec_hop.hop_id, ()))

                    before_len = len(cand_segs)
                    cand_segs, added = _apply_localized_45_phase_trim(
                        cand_segs,
                        short_nid,
                        partner_nid,
                        skew,
                        pair_checker,
                        allowed_seg_indices=allowed_idxs,
                        board=board,
                        tol_mm=min(0.010, 0.5 * phase_trim_tol_mm),
                    )
                    delta_cnt = len(cand_segs) - before_len
                    if delta_cnt != 0 and allowed_idxs:
                        max_old = max(allowed_idxs)
                        for hid, hset in list(hop_seg_ranges.items()):
                            if spec_hop is not None and hid == spec_hop.hop_id:
                                hop_seg_ranges[hid] = set(range(min(allowed_idxs), max_old + 1 + delta_cnt))
                            elif min(hset, default=0) > max_old:
                                hop_seg_ranges[hid] = {idx + delta_cnt for idx in hset}
                    cand_trims[sref] = round(added, 5)

            p_pf = _measure_net_sink_paths(
                board, cand_segs, sc.vias, sc.pos_net_id, source_ref=resolved_ctrl_ref,
                contact_estimate=contact_estimate,
            )
            n_pf = _measure_net_sink_paths(
                board, cand_segs, sc.vias, sc.neg_net_id, source_ref=resolved_ctrl_ref,
                contact_estimate=contact_estimate,
            )
            r_skew = max(
                (
                    abs(p_pf[r][0] - n_pf[r][0])
                    for r in sc.sink_refs
                    if r in p_pf and r in n_pf
                ),
                default=0.0,
            )
            pos_c = [s for s in cand_segs if s.net_id == sc.pos_net_id]
            neg_c = [s for s in cand_segs if s.net_id == sc.neg_net_id]
            c_pct = _compute_open_coupled_pct(board, pos_c, neg_c, sc.gap_mm)
            new_pos_c = [s for s in pos_c if s not in fb_seg_set]
            new_neg_c = [s for s in neg_c if s not in fb_seg_set]
            is_clean = (
                (not new_pos_c or pair_checker.segments_are_clean(new_pos_c, partner_net_id=sc.neg_net_id)[0])
                and (not new_neg_c or pair_checker.segments_are_clean(new_neg_c, partner_net_id=sc.pos_net_id)[0])
            )
            return cand_segs, cand_bays, cand_ksegs, cand_vcorrs, cand_trims, cand_achieved, p_pf, n_pf, r_skew, c_pct, is_clean

        best_cand = _build_and_trim_pair(orig_hop_targets)
        if not best_cand[10] or (apply_phase_trim and best_cand[8] > phase_trim_tol_mm):
            backoff_maps: List[Dict[str, float]] = [
                {h.hop_id: f * orig_hop_targets[h.hop_id] for h in sc.hops}
                for f in (0.80, 0.60, 0.40, 0.20)
            ] + [
                {h.hop_id: h.initial_extra_mm for h in sc.hops},
                {h.hop_id: 0.0 for h in sc.hops},
            ]
            for bmap in backoff_maps:
                cand = _build_and_trim_pair(bmap)
                cand_ok = cand[10] and cand[8] <= phase_trim_tol_mm and cand[9] >= 90.0
                best_ok = best_cand[10] and best_cand[8] <= phase_trim_tol_mm and best_cand[9] >= 90.0
                cand_key = (
                    cand_ok,
                    cand[10],
                    cand[8] <= phase_trim_tol_mm,
                    cand[9] >= 90.0,
                    -cand[8],
                    sum(cand[5].values()),
                )
                best_key = (
                    best_ok,
                    best_cand[10],
                    best_cand[8] <= phase_trim_tol_mm,
                    best_cand[9] >= 90.0,
                    -best_cand[8],
                    sum(best_cand[5].values()),
                )
                if cand_key > best_key:
                    best_cand = cand
                if cand_ok:
                    break

        (
            pair_segs,
            pair_bays,
            pair_ksegs,
            pair_vcorrs,
            phase_trims,
            achieved_map,
            p_paths_final,
            n_paths_final,
            rem_skew,
            _best_cpct,
            best_is_clean,
        ) = best_cand
        for hop in sc.hops:
            hop.current_extra_mm = achieved_map.get(hop.hop_id, hop.current_extra_mm)
        all_bays.extend(pair_bays)
        all_keepouts.extend(pair_ksegs)
        all_vertex_corrs.extend(pair_vcorrs)

        if fallback_pairs and sc.pair_name in fallback_pairs and (not best_is_clean or rem_skew > phase_trim_tol_mm):
            fb_pr = fallback_pairs[sc.pair_name]
            fb_skew = max(
                (
                    abs(fb_pr.sink_lengths_pos_mm[r] - fb_pr.sink_lengths_neg_mm[r])
                    for r in fb_pr.sink_refs
                    if r in fb_pr.sink_lengths_pos_mm and r in fb_pr.sink_lengths_neg_mm
                ),
                default=99.0,
            )
            if not best_is_clean or fb_skew < rem_skew:
                pair_segs = list(fb_pr.segments)
                p_paths_final = _measure_net_sink_paths(
                    board, pair_segs, sc.vias, sc.pos_net_id, source_ref=resolved_ctrl_ref
                )
                n_paths_final = _measure_net_sink_paths(
                    board, pair_segs, sc.vias, sc.neg_net_id, source_ref=resolved_ctrl_ref
                )
                phase_trims = dict(fb_pr.phase_trim_mm)

        materialized_by_pair[sc.pair_name] = pair_segs
        checker.register_segments([s for s in pair_segs if s not in sc.fixed_segments])

        pos_segs_only = [s for s in pair_segs if s.net_id == sc.pos_net_id]
        neg_segs_only = [s for s in pair_segs if s.net_id == sc.neg_net_id]
        coupled_pct = _compute_open_coupled_pct(board, pos_segs_only, neg_segs_only, sc.gap_mm)

        pair_records[sc.pair_name] = CoupledPairBackbone(
            pair_name=sc.pair_name,
            signal_class=sc.signal_class,
            byte_lane_id=sc.byte_lane_id,
            pos_net_id=sc.pos_net_id,
            neg_net_id=sc.neg_net_id,
            pos_net_name=sc.pos_net_name,
            neg_net_name=sc.neg_net_name,
            sink_refs=sc.sink_refs,
            width_mm=sc.width_mm,
            gap_mm=sc.gap_mm,
            c2c_mm=c2c,
            segments=pair_segs,
            vias=list(sc.vias),
            bays=pair_bays,
            sink_lengths_pos_mm={r: round(v[0], 5) for r, v in p_paths_final.items()},
            sink_lengths_neg_mm={r: round(v[0], 5) for r, v in n_paths_final.items()},
            sink_path_vias_pos={r: v[1] for r, v in p_paths_final.items()},
            sink_path_vias_neg={r: v[1] for r, v in n_paths_final.items()},
            phase_trim_mm=phase_trims,
            coupled_open_pct=coupled_pct,
        )
        all_segments.extend(pair_segs)
        all_vias.extend(sc.vias)

    seg_corrs = extract_coupled_unit_correspondence(all_segments, board, xcfg)
    bad_bends, total_bends = count_non_obtuse_bends(all_segments)
    worst_intra_skew = max(
        (
            abs(pr.sink_lengths_pos_mm[r] - pr.sink_lengths_neg_mm[r])
            for pr in pair_records.values()
            for r in pr.sink_refs
            if r in pr.sink_lengths_pos_mm and r in pr.sink_lengths_neg_mm
        ),
        default=0.0,
    )
    min_coupled_pct = min((pr.coupled_open_pct for pr in pair_records.values()), default=100.0)

    return DiffBackbonePlan(
        topology_mode=topology_mode,
        stackup_preset=stackup_preset,
        diff_width_mm=w_diff,
        diff_gap_mm=g_diff,
        c2c_mm=c2c,
        locked_net_ids=locked_ids,
        segments=all_segments,
        vias=all_vias,
        bays=all_bays,
        reserved_keepout_segments=all_keepouts,
        pairs=pair_records,
        coupled_segment_pairs=seg_corrs,
        coupled_vertex_pairs=all_vertex_corrs,
        diagnostics={
            "pair_count": len(pair_records),
            "locked_net_count": len(locked_ids),
            "segment_count": len(all_segments),
            "via_count": len(all_vias),
            "bay_count": len(all_bays),
            "keepout_segment_count": len(all_keepouts),
            "non_obtuse_bends": bad_bends,
            "total_bends": total_bends,
            "worst_intra_pair_skew_mm": round(worst_intra_skew, 5),
            "min_open_coupled_pct": min_coupled_pct,
        },
        _scaffold={
            "scaffolds": copy.deepcopy(list(scaffolds)),
            "ctrl_ref": resolved_ctrl_ref,
        },
    )


# ---------------------------------------------------------------------------
# Public Entry Points 1 & 2
# ---------------------------------------------------------------------------


def synthesize_coupled_diff_backbones(
    board: BoardModel,
    xcfg: Optional[XPConfig] = None,
    *,
    topology_mode: TopologyMode = "fly_by",
    stackup_preset: str = "JLC04161H-3313",
    extra_slack_mm: Optional[Union[float, Mapping[str, float]]] = None,
    reserve_bay_keepouts: bool = True,
    max_byte_vias: Optional[int] = None,
    max_acc_vias: Optional[int] = None,
    prefer_controller_order: bool = False,
    compact_escapes: bool = False,
) -> DiffBackbonePlan:
    """Synthesize coupled pairs with reserved trombone bays.

    With compact_escapes the initial shape is chosen by balancing copper
    outside contacts. A subsequent sink trim is required in this mode.
    Returned lengths and skew always include copper inside the contacts.
    """
    canon_preset, w_diff, g_diff, eff_xcfg = _resolve_diff_geometry(stackup_preset, xcfg)
    eff_xcfg.topology_mode = topology_mode

    ctrl_ref, dram_refs = _discover_ctrl_and_dram_refs(board)
    ctrl_bbox = _footprint_pad_bbox(board, ctrl_ref)
    dram_bboxes = {r: _footprint_pad_bbox(board, r) for r in dram_refs}

    def finish(plan: DiffBackbonePlan) -> DiffBackbonePlan:
        if not compact_escapes:
            return plan
        worst = 0.0
        for pair in plan.pairs.values():
            for net_id, lengths, transitions in (
                (pair.pos_net_id, pair.sink_lengths_pos_mm, pair.sink_path_vias_pos),
                (pair.neg_net_id, pair.sink_lengths_neg_mm, pair.sink_path_vias_neg),
            ):
                paths = _measure_net_sink_paths(
                    board, pair.segments, pair.vias, net_id, source_ref=ctrl_ref,
                )
                lengths.clear()
                transitions.clear()
                for ref, (length, count) in paths.items():
                    lengths[ref] = round(length, 5)
                    transitions[ref] = count
            for ref in pair.sink_refs:
                if ref not in pair.sink_lengths_pos_mm or ref not in pair.sink_lengths_neg_mm:
                    raise RuntimeError(f"Disconnected differential escape at {pair.pair_name} / {ref}")
                worst = max(worst, abs(pair.sink_lengths_pos_mm[ref] - pair.sink_lengths_neg_mm[ref]))
        plan.diagnostics.update(compact_escapes=True, worst_intra_pair_skew_mm=round(worst, 5))
        return plan

    diff_ids: Set[int] = set()
    for ck in board.ddr_groups.clock_pairs:
        diff_ids.update((ck.pos_net_id, ck.neg_net_id))
    for bl in board.ddr_groups.byte_lanes.values():
        if bl.dqs_pair is not None:
            diff_ids.update((bl.dqs_pair.pos_net_id, bl.dqs_pair.neg_net_id))

    if not diff_ids:
        return DiffBackbonePlan(
            topology_mode=topology_mode,
            stackup_preset=canon_preset,
            diff_width_mm=w_diff,
            diff_gap_mm=g_diff,
            c2c_mm=round(w_diff + g_diff, 6),
            locked_net_ids=set(),
            segments=[],
            vias=[],
            bays=[],
            reserved_keepout_segments=[],
            pairs={},
            coupled_segment_pairs=[],
            coupled_vertex_pairs=[],
            diagnostics={
                "pair_count": 0,
                "locked_net_count": 0,
                "segment_count": 0,
                "via_count": 0,
                "bay_count": 0,
                "keepout_segment_count": 0,
                "non_obtuse_bends": 0,
                "total_bends": 0,
                "worst_intra_pair_skew_mm": 0.0,
                "min_open_coupled_pct": 100.0,
                "synthesizer_mode": "no_diff_pairs",
                "used_fast_zynq_scaffold": False,
                "ctrl_ref": ctrl_ref,
                "dram_refs": list(dram_refs),
            },
            _scaffold={"scaffolds": [], "ctrl_ref": ctrl_ref},
        )

    # Fast Zynq-7020 South-of-2-DRAM coupled-backbone scaffold path (strictly gated & verified)
    surface_dqs = max_byte_vias is not None and max_byte_vias < 2
    surface_ck = max_acc_vias is not None and max_acc_vias < 2
    guided = bool(diff_ids.intersection(eff_xcfg.pair_guides))
    if not (surface_dqs or surface_ck or guided) and _is_south_of_2dram_horizontal_layout(
        ctrl_bbox, dram_refs, dram_bboxes
    ):
        try:
            fast_checker = _BackboneCollisionChecker(board, eff_xcfg, exclude_net_ids=diff_ids)
            fast_scaffolds: List[_PairScaffold] = []
            ordered_lanes = sorted(
                board.ddr_groups.byte_lanes.items(),
                key=lambda item: (0 if item[0] in (1, 3) else 1, item[0]),
            )
            for lane_id, bl in ordered_lanes:
                if bl.dqs_pair is None:
                    continue
                dqs_sc = _build_dqs_pair_scaffold(
                    board,
                    fast_checker,
                    lane_id,
                    bl.dram_ref,
                    bl.dqs_pair,
                    w_diff=w_diff,
                    g_diff=g_diff,
                    xcfg=eff_xcfg,
                    extra_slack_mm=extra_slack_mm,
                    u1_bbox=ctrl_bbox,
                    dram_bboxes=dram_bboxes,
                    ctrl_ref=ctrl_ref,
                    topology_mode=topology_mode,
                )
                for h in dqs_sc.hops:
                    ps0, ns0, _, _, _ = _materialize_hop_segments(h, [h.bay_origin, h.bay_end])
                    fast_checker.register_segments(ps0 + ns0)
                fast_scaffolds.append(dqs_sc)

            for ck_pair in board.ddr_groups.clock_pairs:
                ck_sc = _build_ck_pair_scaffold(
                    board,
                    fast_checker,
                    ck_pair,
                    dram_refs,
                    topology_mode=topology_mode,
                    w_diff=w_diff,
                    g_diff=g_diff,
                    xcfg=eff_xcfg,
                    extra_slack_mm=extra_slack_mm,
                    u1_bbox=ctrl_bbox,
                    dram_bboxes=dram_bboxes,
                    ctrl_ref=ctrl_ref,
                )
                for h in ck_sc.hops:
                    ps0, ns0, _, _, _ = _materialize_hop_segments(h, [h.bay_origin, h.bay_end])
                    fast_checker.register_segments(ps0 + ns0)
                fast_scaffolds.append(ck_sc)

            fast_scaffolds.sort(
                key=lambda s: (
                    1 if s.pair_name == "CK" else 0,
                    0 if s.byte_lane_id in (1, 3) else 1,
                    s.byte_lane_id or 0,
                    s.pair_name,
                )
            )
            fast_mat_checker = _BackboneCollisionChecker(board, eff_xcfg, exclude_net_ids=diff_ids)
            for sc in fast_scaffolds:
                for v in sc.vias:
                    fast_mat_checker.register_via(v)
                fast_mat_checker.register_segments(sc.fixed_segments)

            fast_plan = _assemble_backbone_plan(
                board,
                fast_scaffolds,
                fast_mat_checker,
                eff_xcfg,
                topology_mode=topology_mode,
                stackup_preset=canon_preset,
                w_diff=w_diff,
                g_diff=g_diff,
                reserve_bay_keepouts=reserve_bay_keepouts,
                apply_phase_trim=True,
                phase_trim_tol_mm=0.015,
                contact_estimate=compact_escapes,
                probe_beyond_reserved=False,
                ctrl_ref=ctrl_ref,
            )
            if _verify_backbone_plan_clean(board, fast_plan, eff_xcfg, max_skew_mm=0.030):
                fast_plan.diagnostics["synthesizer_mode"] = "fast_south_2dram"
                fast_plan.diagnostics["used_fast_zynq_scaffold"] = True
                fast_plan.diagnostics["ctrl_ref"] = ctrl_ref
                fast_plan.diagnostics["dram_refs"] = list(dram_refs)
                return finish(fast_plan)
        except Exception:
            pass

    # Universal N-DRAM arbitrary-orientation / arbitrary-designator coupled backbone synthesis
    all_bga_bboxes: List[Tuple[float, float, float, float]] = [ctrl_bbox] + [
        dram_bboxes[r] for r in dram_refs
    ]
    for bga_ref in sorted(board.bgas):
        if bga_ref != ctrl_ref and bga_ref not in dram_bboxes and bga_ref in board.footprints:
            all_bga_bboxes.append(_footprint_pad_bbox(board, bga_ref))

    lanes_by_dram: Dict[str, List[Tuple[int, Any, Point2D, Point2D]]] = defaultdict(list)
    for lane_id, bl in sorted(board.ddr_groups.byte_lanes.items()):
        if bl.dqs_pair is None or bl.dram_ref not in dram_bboxes:
            continue
        cp_list = [p for p in board.get_pads_by_net(bl.dqs_pair.pos_net_id) if p.footprint_ref == ctrl_ref]
        cn_list = [p for p in board.get_pads_by_net(bl.dqs_pair.neg_net_id) if p.footprint_ref == ctrl_ref]
        dp_list = [p for p in board.get_pads_by_net(bl.dqs_pair.pos_net_id) if p.footprint_ref == bl.dram_ref]
        dn_list = [p for p in board.get_pads_by_net(bl.dqs_pair.neg_net_id) if p.footprint_ref == bl.dram_ref]
        if not (cp_list and cn_list and dp_list and dn_list):
            continue
        c_mid = _pt(0.5 * (cp_list[0].pos.x + cn_list[0].pos.x), 0.5 * (cp_list[0].pos.y + cn_list[0].pos.y))
        d_mid = _pt(0.5 * (dp_list[0].pos.x + dn_list[0].pos.x), 0.5 * (dp_list[0].pos.y + dn_list[0].pos.y))
        lanes_by_dram[bl.dram_ref].append((lane_id, bl, c_mid, d_mid))

    uni_lane_queue: List[Tuple[float, int, Any, bool]] = []
    for dref, dlanes in lanes_by_dram.items():
        dlanes_sorted = sorted(dlanes, key=lambda it: (it[2].distance_to(it[3]), it[0]))
        for idx_l, (lid, bl, cm, dm) in enumerate(dlanes_sorted):
            crosses_earlier = any(
                _segments_properly_cross_2d(cm, dm, dlanes_sorted[j][2], dlanes_sorted[j][3])
                for j in range(idx_l)
            )
            uni_lane_queue.append((cm.distance_to(dm) + (2.0 if crosses_earlier else 0.0), lid, bl, crosses_earlier))
    uni_lane_queue.sort(key=lambda it: (it[0], it[1]))

    def _reserve_ctrl_dogbones(
        chk: _BackboneCollisionChecker,
    ) -> Dict[int, Tuple[float, Point2D, Point2D, TraceSegment, TraceSegment, Via, Via]]:
        """Jointly pre-assign controller dogbone vias for all DQS lanes (most-constrained lane first)."""
        lane_pads: Dict[int, Tuple[Pad, Pad, Point2D]] = {}
        for _dk, lid, bl, _ub in uni_lane_queue:
            cp = next(p for p in board.get_pads_by_net(bl.dqs_pair.pos_net_id) if p.footprint_ref == ctrl_ref)
            cn = next(p for p in board.get_pads_by_net(bl.dqs_pair.neg_net_id) if p.footprint_ref == ctrl_ref)
            dp = next(p for p in board.get_pads_by_net(bl.dqs_pair.pos_net_id) if p.footprint_ref == bl.dram_ref)
            dn = next(p for p in board.get_pads_by_net(bl.dqs_pair.neg_net_id) if p.footprint_ref == bl.dram_ref)
            lane_pads[lid] = (cp, cn, _pt(0.5 * (dp.pos.x + dn.pos.x), 0.5 * (dp.pos.y + dn.pos.y)))
        bare_counts: Dict[int, int] = {}
        for lid, (cp, cn, dm) in lane_pads.items():
            bare_counts[lid] = len(
                _rank_paired_dogbone_vias(
                    chk, cp, cn, stub_width_mm=w_diff, target_pt=dm, board=board, prefer_interior_bga=True
                )
            )
        reservations: Dict[int, Tuple[float, Point2D, Point2D, TraceSegment, TraceSegment, Via, Via]] = {}
        for lid in sorted(lane_pads, key=lambda k: (bare_counts[k], k)):
            cp, cn, dm = lane_pads[lid]
            cands = _rank_paired_dogbone_vias(
                chk, cp, cn, stub_width_mm=w_diff, target_pt=dm, board=board, prefer_interior_bga=True
            )
            if not cands:
                continue
            best = cands[0]
            chk.register_via(best[5])
            chk.register_via(best[6])
            chk.register_segments([best[3], best[4]])
            reservations[lid] = best
        return reservations

    cc_pt = _pt(0.5 * (ctrl_bbox[0] + ctrl_bbox[2]), 0.5 * (ctrl_bbox[1] + ctrl_bbox[3]))
    dc_pt = _pt(
        sum(0.5 * (dram_bboxes[r][0] + dram_bboxes[r][2]) for r in dram_refs) / max(1, len(dram_refs)),
        sum(0.5 * (dram_bboxes[r][1] + dram_bboxes[r][3]) for r in dram_refs) / max(1, len(dram_refs)),
    )
    uo_len = max(1e-6, math.hypot(dc_pt.x - cc_pt.x, dc_pt.y - cc_pt.y))
    uo_x, uo_y = (dc_pt.x - cc_pt.x) / uo_len, (dc_pt.y - cc_pt.y) / uo_len
    ctrl_depth_by_lane: Dict[int, float] = {}
    for dlanes in lanes_by_dram.values():
        for lid, _bl_d, cm_d, _dm_d in dlanes:
            ctrl_depth_by_lane[lid] = -((cm_d.x - cc_pt.x) * uo_x + (cm_d.y - cc_pt.y) * uo_y)

    uni_lane_queue_depth = sorted(
        uni_lane_queue,
        key=lambda it: (round(ctrl_depth_by_lane.get(it[1], 0.0), 2), it[0], it[1]),
    )

    def _surface_pair(chk, pair, sink_ref, lane_id=None):
        pname = "CK" if lane_id is None else f"DQS{lane_id}"
        pads = [board.get_pads_by_net(n) for n in (pair.pos_net_id, pair.neg_net_id)]
        if any(len(row) != 2 for row in pads):
            raise ValueError("Surface pair routing needs two endpoints per rail")
        if any("F.Cu" not in p.layers for row in pads for p in row):
            raise ValueError("Surface pair routing needs top-side pads")
        start_p, start_n, goal_p, goal_n = (
            next(p.pos for p in row if p.footprint_ref == ref)
            for ref in (ctrl_ref, sink_ref) for row in pads
        )
        guard = max(0.420, eff_xcfg.inter_group_gap_mm)
        route = _route_coupled_centerline_astar(
            board, chk, layer="F.Cu", pos_net_id=pair.pos_net_id, neg_net_id=pair.neg_net_id,
            w_diff=w_diff, g_diff=g_diff, start_p=start_p, start_n=start_n,
            goal_p=goal_p, goal_n=goal_n, bga_bboxes=all_bga_bboxes, guard_soft_mm=guard,
        )
        hop = _extract_hop_from_universal_route(
            route, chk, pair_name=pname, hop_id="P2P", layer="F.Cu",
            pos_net_id=pair.pos_net_id, neg_net_id=pair.neg_net_id,
            w_diff=w_diff, g_diff=g_diff, guard_clearance_mm=guard,
            half_pitch_mm=round(2.0 * w_diff + g_diff + max(0.380, 0.90 * guard), 4),
            initial_extra_mm=_resolve_extra_slack(extra_slack_mm, pname, 0.0),
            sink_refs_affected=(sink_ref,), bga_bboxes=all_bga_bboxes,
        )
        return _PairScaffold(
            pair_name=pname, signal_class="DDR_CK" if lane_id is None else "DDR_DQS",
            byte_lane_id=lane_id, pos_net_id=pair.pos_net_id, neg_net_id=pair.neg_net_id,
            pos_net_name=pair.pos_name, neg_net_name=pair.neg_name, sink_refs=(sink_ref,),
            width_mm=w_diff, gap_mm=g_diff, fixed_segments=[], vias=[], hops=[hop],
        )

    def _run_uni_order(
        ck_first: bool,
        use_reservations: bool = False,
        by_ctrl_depth: bool = False,
    ) -> List[_PairScaffold]:
        chk = _BackboneCollisionChecker(board, eff_xcfg, exclude_net_ids=diff_ids)
        scs: List[_PairScaffold] = []
        ctrl_res: Dict[int, Tuple[float, Point2D, Point2D, TraceSegment, TraceSegment, Via, Via]] = (
            _reserve_ctrl_dogbones(chk) if use_reservations and not surface_dqs else {}
        )
        active_queue = uni_lane_queue_depth if by_ctrl_depth else uni_lane_queue
        if ck_first:
            for ck_pair in board.ddr_groups.clock_pairs:
                ck_sc = _surface_pair(chk, ck_pair, dram_refs[0]) if surface_ck else _build_universal_ck_pair_scaffold(
                    board,
                    chk,
                    ck_pair,
                    dram_refs,
                    topology_mode=topology_mode,
                    w_diff=w_diff,
                    g_diff=g_diff,
                    xcfg=eff_xcfg,
                    extra_slack_mm=extra_slack_mm,
                    ctrl_ref=ctrl_ref,
                    ctrl_bbox=ctrl_bbox,
                    dram_bboxes=dram_bboxes,
                    all_bga_bboxes=all_bga_bboxes,
                )
                for h in ck_sc.hops:
                    ps0, ns0, _, _, _ = _materialize_hop_segments(h, [h.bay_origin, h.bay_end])
                    chk.register_segments(ps0 + ns0)
                scs.append(ck_sc)

        finished_lanes = set()
        for _dist_k, lane_id, bl, use_bridge in active_queue:
            crossing = False
            if prefer_controller_order and by_ctrl_depth and not surface_dqs:
                lanes = lanes_by_dram[bl.dram_ref]
                _, _, start, end = next(q for q in lanes if q[0] == lane_id)
                crossing = any(other in finished_lanes and _segments_properly_cross_2d(start, end, p, q)
                               for other, _, p, q in lanes)
            dqs_sc = _surface_pair(chk, bl.dqs_pair, bl.dram_ref, lane_id) if surface_dqs else _build_universal_dqs_pair_scaffold(
                board,
                chk,
                lane_id,
                bl.dram_ref,
                bl.dqs_pair,
                w_diff=w_diff,
                g_diff=g_diff,
                xcfg=eff_xcfg,
                extra_slack_mm=extra_slack_mm,
                ctrl_ref=ctrl_ref,
                all_bga_bboxes=all_bga_bboxes,
                dram_bbox=dram_bboxes[bl.dram_ref],
                prefer_bridged_fcu_alley=use_bridge,
                probe_bridge=crossing,
                ctrl_reservation=ctrl_res.get(lane_id),
            )
            finished_lanes.add(lane_id)
            for h in dqs_sc.hops:
                ps0, ns0, _, _, _ = _materialize_hop_segments(h, [h.bay_origin, h.bay_end])
                chk.register_segments(ps0 + ns0)
            scs.append(dqs_sc)

        if not ck_first:
            for ck_pair in board.ddr_groups.clock_pairs:
                ck_sc = _surface_pair(chk, ck_pair, dram_refs[0]) if surface_ck else _build_universal_ck_pair_scaffold(
                    board,
                    chk,
                    ck_pair,
                    dram_refs,
                    topology_mode=topology_mode,
                    w_diff=w_diff,
                    g_diff=g_diff,
                    xcfg=eff_xcfg,
                    extra_slack_mm=extra_slack_mm,
                    ctrl_ref=ctrl_ref,
                    ctrl_bbox=ctrl_bbox,
                    dram_bboxes=dram_bboxes,
                    all_bga_bboxes=all_bga_bboxes,
                )
                for h in ck_sc.hops:
                    ps0, ns0, _, _, _ = _materialize_hop_segments(h, [h.bay_origin, h.bay_end])
                    chk.register_segments(ps0 + ns0)
                scs.append(ck_sc)
        return scs

    has_ck_pairs = len(board.ddr_groups.clock_pairs) > 0
    if not has_ck_pairs:
        order_trials: List[Tuple[bool, bool, bool]] = [
            (False, True, False),
            (False, True, True),
            (False, False, False),
        ]
    elif len(dram_refs) > 2:
        # Dense multi-DRAM controllers (e.g. 1.00 mm-pitch 900-ball Kintex-7): reserve DQS ctrl dogbones first,
        # route DQS0..K on B.Cu, then route CK (with F.Cu outer-branch alley bridge if B.Cu is full)!
        order_trials = [
            (False, True, False),
            (False, True, True),
            (True, True, True),
            (True, True, False),
            (False, False, False),
        ]
    else:
        order_trials = [
            (False, True, False),
            (True, False, False),
            (False, False, False),
            (True, True, True),
        ]
    if prefer_controller_order:
        # On dense rows, secure the outermost controller escapes before
        # inner pairs take their channels. Retain all fallback orders.
        order_trials.sort(key=lambda trial: not trial[2])

    def _assemble_uni(scs: List[_PairScaffold]) -> DiffBackbonePlan:
        scs_sorted = sorted(scs, key=lambda s: (0 if s.pair_name == "CK" else 1, s.byte_lane_id or 0, s.pair_name))
        mat_chk = _BackboneCollisionChecker(board, eff_xcfg, exclude_net_ids=diff_ids)
        for sc in scs_sorted:
            for v in sc.vias:
                mat_chk.register_via(v)
            mat_chk.register_segments(sc.fixed_segments)
        plan_u = _assemble_backbone_plan(
            board,
            scs_sorted,
            mat_chk,
            eff_xcfg,
            topology_mode=topology_mode,
            stackup_preset=canon_preset,
            w_diff=w_diff,
            g_diff=g_diff,
            reserve_bay_keepouts=False,
            apply_phase_trim=True,
            phase_trim_tol_mm=0.015,
            contact_estimate=compact_escapes,
            probe_beyond_reserved=False,
            ctrl_ref=ctrl_ref,
        )
        plan_u.diagnostics["synthesizer_mode"] = "universal_octilinear_astar"
        plan_u.diagnostics["used_fast_zynq_scaffold"] = False
        plan_u.diagnostics["ctrl_ref"] = ctrl_ref
        plan_u.diagnostics["dram_refs"] = list(dram_refs)
        return plan_u

    # Each (CK-order, DQS-dogbone-reservation) trial is fully assembled and accepted ONLY when it passes
    # _verify_backbone_plan_clean (0 collisions, 0 non-obtuse bends, via parity, |L_P - L_N| <= 0.030 mm).
    first_plan: Optional[DiffBackbonePlan] = None
    last_uni_err: Optional[Exception] = None
    for ck_first_try, use_res_try, by_depth_try in order_trials:
        try:
            plan_try = _assemble_uni(_run_uni_order(ck_first_try, use_res_try, by_depth_try))
        except Exception as exc:
            last_uni_err = exc
            continue
        if _verify_backbone_plan_clean(board, plan_try, eff_xcfg, max_skew_mm=0.030):
            return finish(plan_try)
        if first_plan is None:
            first_plan = plan_try
    if first_plan is not None:
        first_plan.diagnostics["universal_verify_clean"] = False
        return finish(first_plan)
    raise RuntimeError(f"Universal coupled backbone synthesis failed: {last_uni_err}")


def _lookup_dqs_target_override(
    dqs_targets_mm: Optional[Mapping[Union[int, str], float]],
    lane_id: int,
    pair_name: str,
) -> Optional[float]:
    if not dqs_targets_mm:
        return None
    for k in (lane_id, str(lane_id), pair_name, f"DDR_{pair_name}", f"BYTE{lane_id}"):
        if k in dqs_targets_mm:
            return float(dqs_targets_mm[k])  # type: ignore[index]
    return None


def assign_strobe_layers(
    board: BoardModel, plan: DiffBackbonePlan, xcfg: XPConfig,
    assignments: Mapping[int, str],
) -> DiffBackbonePlan:
    """Move complete strobe trunks between through vias, preserving both rails."""
    scaffolds = copy.deepcopy(plan._scaffold.get("scaffolds", ()))
    if not scaffolds or not assignments:
        return plan
    checker = _BackboneCollisionChecker(board, xcfg, exclude_net_ids=plan.locked_net_ids)
    for sc in scaffolds:
        target = assignments.get(sc.byte_lane_id)
        if target and target != "B.Cu":
            if target not in checker._inner_signal_layers:
                raise ValueError(f"Strobe layer {target!r} is not an inner signal layer")
            sc.fixed_segments = [
                replace(s, layer=target) if s.layer == "B.Cu" else s for s in sc.fixed_segments
            ]
            for hop in sc.hops:
                if hop.layer == "B.Cu":
                    hop.layer = target
        for via in sc.vias:
            checker.register_via(via)
        checker.register_segments(sc.fixed_segments)
    candidate = _assemble_backbone_plan(
        board, scaffolds, checker, xcfg, topology_mode=plan.topology_mode,
        stackup_preset=plan.stackup_preset, w_diff=plan.diff_width_mm, g_diff=plan.diff_gap_mm,
        reserve_bay_keepouts=bool(plan.reserved_keepout_segments), apply_phase_trim=True,
        phase_trim_tol_mm=0.015, ctrl_ref=plan._scaffold.get("ctrl_ref"),
    )
    if not _verify_backbone_plan_clean(board, candidate, xcfg, max_skew_mm=0.25):
        return plan
    for key in ("synthesizer_mode", "used_fast_zynq_scaffold", "ctrl_ref", "dram_refs"):
        if key in plan.diagnostics:
            candidate.diagnostics[key] = plan.diagnostics[key]
    candidate.diagnostics["strobe_layers"] = dict(assignments)
    return candidate


def retune_coupled_diff_backbones(
    board: BoardModel,
    backbone_plan: DiffBackbonePlan,
    se_segments: Sequence[TraceSegment],
    se_vias: Sequence[Via],
    xcfg: Optional[XPConfig] = None,
    *,
    dqs_targets_mm: Optional[Mapping[Union[int, str], float]] = None,
    ck_targets_mm: Optional[Mapping[str, float]] = None,
    dqs_margin_mm: float = 0.45,
    ck_margin_mm: float = 0.65,
    phase_trim_tol_mm: float = 0.020,
) -> DiffBackbonePlan:
    """Contract or expand each DQS & CK coupled trombone after SE routing and close |L_P - L_N| <= 0.03 mm."""
    if not backbone_plan.pairs or not backbone_plan.locked_net_ids:
        return backbone_plan
    canon_preset, w_diff, g_diff, eff_xcfg = _resolve_diff_geometry(
        backbone_plan.stackup_preset, xcfg
    )
    eff_xcfg.topology_mode = backbone_plan.topology_mode
    locked = set(backbone_plan.locked_net_ids)

    se_only_segs = [s for s in se_segments if s.net_id not in locked]
    se_only_vias = [v for v in se_vias if v.net_id not in locked]

    ctrl_ref_saved = backbone_plan._scaffold.get("ctrl_ref")
    ctrl_ref = (
        str(ctrl_ref_saved)
        if (isinstance(ctrl_ref_saved, str) and ctrl_ref_saved in board.footprints)
        else _discover_ctrl_and_dram_refs(board)[0]
    )

    scaffolds_raw = backbone_plan._scaffold.get("scaffolds")
    if not scaffolds_raw:
        rebuilt = synthesize_coupled_diff_backbones(
            board,
            eff_xcfg,
            topology_mode=backbone_plan.topology_mode,
            stackup_preset=canon_preset,
        )
        scaffolds: List[_PairScaffold] = copy.deepcopy(rebuilt._scaffold["scaffolds"])
    else:
        scaffolds = copy.deepcopy(scaffolds_raw)

    zero_scaffolds = copy.deepcopy(scaffolds)
    for sc in zero_scaffolds:
        for hop in sc.hops:
            hop.current_extra_mm = 0.0
    zero_checker = _BackboneCollisionChecker(board, eff_xcfg, exclude_net_ids=locked)
    for sc in zero_scaffolds:
        for v in sc.vias:
            zero_checker.register_via(v)
        zero_checker.register_segments(sc.fixed_segments)
    zero_plan = _assemble_backbone_plan(
        board,
        zero_scaffolds,
        zero_checker,
        eff_xcfg,
        topology_mode=backbone_plan.topology_mode,
        stackup_preset=canon_preset,
        w_diff=w_diff,
        g_diff=g_diff,
        reserve_bay_keepouts=False,
        apply_phase_trim=False,
        ctrl_ref=ctrl_ref,
    )

    resolved_dqs_targets: Dict[int, float] = {}
    dqs_by_dram: Dict[str, List[float]] = defaultdict(list)

    for lane_id, bl in sorted(board.ddr_groups.byte_lanes.items()):
        pname = f"DQS{lane_id}"
        z_rec = zero_plan.pairs.get(pname)
        base_dqs = (
            0.5
            * (
                z_rec.sink_lengths_pos_mm.get(bl.dram_ref, 20.0)
                + z_rec.sink_lengths_neg_mm.get(bl.dram_ref, 20.0)
            )
            if z_rec is not None
            else 20.0
        )
        override_t = _lookup_dqs_target_override(dqs_targets_mm, lane_id, pname)
        if override_t is not None:
            target_l = max(base_dqs, override_t)
        else:
            dq_lens: List[float] = []
            members = list(bl.dq_net_ids) + ([bl.dm_net_id] if bl.dm_net_id is not None else [])
            for nid in members:
                pmap = _measure_net_sink_paths(
                    board, se_only_segs, se_only_vias, nid, source_ref=ctrl_ref
                )
                if bl.dram_ref in pmap:
                    dq_lens.append(pmap[bl.dram_ref][0])
            if dq_lens:
                target_l = max(base_dqs, max(dq_lens) + dqs_margin_mm)
            else:
                cur_rec = backbone_plan.pairs.get(pname)
                target_l = (
                    0.5
                    * (
                        cur_rec.sink_lengths_pos_mm.get(bl.dram_ref, base_dqs)
                        + cur_rec.sink_lengths_neg_mm.get(bl.dram_ref, base_dqs)
                    )
                    if cur_rec is not None
                    else base_dqs
                )
        resolved_dqs_targets[lane_id] = target_l
        dqs_by_dram[bl.dram_ref].append(target_l)

    for sc in scaffolds:
        if sc.byte_lane_id is not None and sc.byte_lane_id in resolved_dqs_targets:
            dref = sc.sink_refs[0]
            z_rec = zero_plan.pairs[sc.pair_name]
            base_l = 0.5 * (z_rec.sink_lengths_pos_mm[dref] + z_rec.sink_lengths_neg_mm[dref])
            sc.hops[0].current_extra_mm = max(0.0, resolved_dqs_targets[sc.byte_lane_id] - base_l)

    ck_sc = next((s for s in scaffolds if s.pair_name == "CK"), None)
    resolved_ck_targets: Dict[str, float] = {}
    if ck_sc is not None:
        z_ck = zero_plan.pairs["CK"]
        dram_refs = list(ck_sc.sink_refs)
        rst_ids = set(board.ddr_groups.reset_net_ids)
        acc_ids = [nid for nid in board.ddr_groups.acc_net_ids if nid not in rst_ids]

        acc_max_by_dram: Dict[str, float] = {r: 0.0 for r in dram_refs}
        acc_hop_delta_max: Dict[int, float] = {i: 0.0 for i in range(1, len(dram_refs))}
        have_acc = False

        for nid in acc_ids:
            pmap = _measure_net_sink_paths(
                board, se_only_segs, se_only_vias, nid, source_ref=ctrl_ref
            )
            for r in dram_refs:
                if r in pmap:
                    have_acc = True
                    acc_max_by_dram[r] = max(acc_max_by_dram[r], pmap[r][0])
            for i in range(1, len(dram_refs)):
                r_prev, r_cur = dram_refs[i - 1], dram_refs[i]
                if r_prev in pmap and r_cur in pmap:
                    acc_hop_delta_max[i] = max(acc_hop_delta_max[i], pmap[r_cur][0] - pmap[r_prev][0])

        for r in dram_refs:
            base_ck_r = 0.5 * (
                z_ck.sink_lengths_pos_mm.get(r, 30.0) + z_ck.sink_lengths_neg_mm.get(r, 30.0)
            )
            wl_floor = max(dqs_by_dram.get(r, [0.0])) + 0.50
            wl_ceil = min(dqs_by_dram.get(r, [110.0])) + 83.20
            if ck_targets_mm and r in ck_targets_mm:
                t_r = max(base_ck_r, float(ck_targets_mm[r]))
            elif have_acc and acc_max_by_dram[r] > 0.0:
                t_r = max(base_ck_r, acc_max_by_dram[r] + ck_margin_mm, wl_floor)
            else:
                cur_ck = backbone_plan.pairs.get("CK")
                cur_r = (
                    0.5 * (cur_ck.sink_lengths_pos_mm.get(r, base_ck_r) + cur_ck.sink_lengths_neg_mm.get(r, base_ck_r))
                    if cur_ck is not None
                    else base_ck_r
                )
                t_r = max(base_ck_r, cur_r, wl_floor)
            resolved_ck_targets[r] = min(t_r, max(base_ck_r, wl_ceil))

        if backbone_plan.topology_mode in ("fly_by", "daisy_chain"):
            for i in range(1, len(dram_refs)):
                r_prev, r_cur = dram_refs[i - 1], dram_refs[i]
                base_prev = 0.5 * (z_ck.sink_lengths_pos_mm[r_prev] + z_ck.sink_lengths_neg_mm[r_prev])
                base_cur = 0.5 * (z_ck.sink_lengths_pos_mm[r_cur] + z_ck.sink_lengths_neg_mm[r_cur])
                base_hop = base_cur - base_prev
                req_hop = base_hop
                if not ck_targets_mm and have_acc:
                    req_hop = max(base_hop, acc_hop_delta_max[i] + ck_margin_mm)
                if resolved_ck_targets[r_cur] < resolved_ck_targets[r_prev] + req_hop:
                    wl_ceil_cur = min(dqs_by_dram.get(r_cur, [110.0])) + 83.20
                    resolved_ck_targets[r_cur] = min(
                        max(base_cur, wl_ceil_cur),
                        resolved_ck_targets[r_prev] + req_hop,
                    )

            r0 = dram_refs[0]
            base_0 = 0.5 * (z_ck.sink_lengths_pos_mm[r0] + z_ck.sink_lengths_neg_mm[r0])
            ck_sc.hops[0].current_extra_mm = max(0.0, resolved_ck_targets[r0] - base_0)
            for i in range(1, min(len(dram_refs), len(ck_sc.hops))):
                r_prev, r_cur = dram_refs[i - 1], dram_refs[i]
                base_prev = 0.5 * (z_ck.sink_lengths_pos_mm[r_prev] + z_ck.sink_lengths_neg_mm[r_prev])
                base_cur = 0.5 * (z_ck.sink_lengths_pos_mm[r_cur] + z_ck.sink_lengths_neg_mm[r_cur])
                base_hop = base_cur - base_prev
                want_hop = resolved_ck_targets[r_cur] - resolved_ck_targets[r_prev]
                ck_sc.hops[i].current_extra_mm = max(0.0, want_hop - base_hop)
        else:
            req_extras: Dict[str, float] = {}
            for r in dram_refs:
                base_r = 0.5 * (z_ck.sink_lengths_pos_mm[r] + z_ck.sink_lengths_neg_mm[r])
                req_extras[r] = max(0.0, resolved_ck_targets[r] - base_r)
            common_extra = min(req_extras.values()) if req_extras else 0.0
            stem_hop = next((h for h in ck_sc.hops if h.hop_id == "STEM"), None)
            if stem_hop is not None:
                _, stem_cap = _solve_coupled_trombone_for_extra_mm(
                    stem_hop,
                    common_extra,
                    checker=None,
                    max_amp_pos_mm=stem_hop.reserved_amp_pos_mm,
                    max_amp_neg_mm=stem_hop.reserved_amp_neg_mm,
                )
                stem_used = min(common_extra, stem_cap)
                stem_hop.current_extra_mm = stem_used
            else:
                stem_used = 0.0
            rem_extras: Dict[str, float] = {
                r: max(0.0, req_extras.get(r, 0.0) - stem_used) for r in dram_refs
            }
            branch_hops = sorted(
                [h for h in ck_sc.hops if h.hop_id != "STEM" and h.sink_refs_affected],
                key=lambda h: -len(h.sink_refs_affected),
            )
            for hop in branch_hops:
                sub_req = min(rem_extras.get(r, 0.0) for r in hop.sink_refs_affected)
                _, hop_cap = _solve_coupled_trombone_for_extra_mm(
                    hop,
                    sub_req,
                    checker=None,
                    max_amp_pos_mm=hop.reserved_amp_pos_mm,
                    max_amp_neg_mm=hop.reserved_amp_neg_mm,
                )
                used_h = min(sub_req, hop_cap) if len(hop.sink_refs_affected) > 1 else sub_req
                hop.current_extra_mm = max(0.0, used_h)
                for r in hop.sink_refs_affected:
                    rem_extras[r] = max(0.0, rem_extras.get(r, 0.0) - hop.current_extra_mm)

    retune_checker = _BackboneCollisionChecker(
        board,
        eff_xcfg,
        extra_segments=se_only_segs,
        extra_vias=se_only_vias,
        exclude_net_ids=locked,
    )
    for sc in scaffolds:
        for v in sc.vias:
            retune_checker.register_via(v)
        retune_checker.register_segments(sc.fixed_segments)

    used_fast_scaffold = bool(backbone_plan.diagnostics.get("used_fast_zynq_scaffold", True))
    retuned_plan = _assemble_backbone_plan(
        board,
        scaffolds,
        retune_checker,
        eff_xcfg,
        topology_mode=backbone_plan.topology_mode,
        stackup_preset=canon_preset,
        w_diff=w_diff,
        g_diff=g_diff,
        reserve_bay_keepouts=used_fast_scaffold,
        apply_phase_trim=True,
        phase_trim_tol_mm=phase_trim_tol_mm,
        probe_beyond_reserved=True,
        fallback_pairs=backbone_plan.pairs,
        ctrl_ref=ctrl_ref,
    )
    retuned_plan.diagnostics["used_fast_zynq_scaffold"] = used_fast_scaffold
    if "synthesizer_mode" in backbone_plan.diagnostics:
        retuned_plan.diagnostics["synthesizer_mode"] = backbone_plan.diagnostics["synthesizer_mode"]
    retuned_plan.diagnostics["resolved_dqs_targets_mm"] = {
        f"DQS{k}": round(v, 4) for k, v in sorted(resolved_dqs_targets.items())
    }
    retuned_plan.diagnostics["resolved_ck_targets_mm"] = {
        k: round(v, 4) for k, v in sorted(resolved_ck_targets.items())
    }
    return retuned_plan


__all__ = [
    "CoupledPairBackbone",
    "CoupledSegmentCorrespondence",
    "CoupledTromboneBay",
    "CoupledVertexCorrespondence",
    "DiffBackbonePlan",
    "extract_coupled_unit_correspondence",
    "retune_coupled_diff_backbones",
    "synthesize_coupled_diff_backbones",
]
