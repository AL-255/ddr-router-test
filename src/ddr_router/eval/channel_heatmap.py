"""Routing Channel Heat Map & Directional Inter-IC Vacancy Compaction Analyzer.

Quantifies true 3W/5W high-speed DDR routing channel utilization and vacancy across
``F.Cu`` and ``B.Cu`` without falling into the naive 33% raw copper-fill trap, and
computes exact directional cutline slack for pushing horizontally adjacent DRAMs
(``U2 <-> U3`` on Zynq-7020; ``U2 <-> U3 <-> U4 <-> U5`` on Kintex-7) and the
controller-to-DRAM corridor (``U1 <-> DRAM_ROW``) closer together.

Core Physics & Algorithm:
  1. **3W / 5W Claim Rasterization (grid = 0.20 mm)**:
     - Single-ended HS traces claim half-pitch radius ``r_3w = 1.5 * max(seg.width_mm, w_se)``
       (total diameter ``3W`` -> 100% coverage on a ``3W``-spaced bus).
     - Differential-pair legs (``CK``, ``DQS``) claim ``r_3w = 0.5 * seg.width_mm + 2.0 * w_se``.
     - Tight ``1.5W`` core mask (``r_tight = 0.75 * max(seg.width_mm, w_se)`` for SE,
       ``0.5 * seg.width_mm + 0.5 * w_se`` for diff) blends as
       ``demand_L = clip(0.80 * C_3w,L + 0.40 * C_tight,L, 0.0, 1.25)`` so a ``3W``-spaced
       bus averages ``0.80 * 1.0 + 0.40 * 0.50 = 1.00`` (100% utilization, 0% vacancy)
       while ``< 3W`` pinches register ``> 100%`` hot congestion (up to ``1.25``).
  2. **Obstacle-Normalized Gaussian Smoothing (sigma = 0.90 mm)**:
     - ``M_routable,L`` excludes regions outside ``board.outline`` eroded by ``0.50 mm``,
       same-layer pads buffered by ``min_clr + 0.5 * w_se``, same-layer passive courtyards,
       BGA pad-array/dogbone interiors, and fixed power/support copper & vias.
     - ``U_L = clip(G * (demand_L * M_routable,L) / max(G * M_routable,L, 1e-3), 0.0, 1.25)``
       on ``M_routable,L`` (``NaN`` on obstacles), eliminating artificial cool halos next
       to BGA edges and board borders.
  3. **2D Euclidean Distance Transform (EDT) Free-Track Field & Vacant Pocket Segmentation**:
     - ``edt_mm_L = distance_transform_edt(~((~M_routable,L) | C_3w,L | M_hs_vias)) * grid_mm``
     - ``free_tracks_L = (2.0 * edt_mm_L) / pitch_3w``; ``free_tracks_combined = F + B``.
     - Connected pockets where ``V_combined >= 0.55`` and ``max(edt_F, edt_B) >= pitch_3w``
       with area ``>= 10.0 mm^2`` are extracted as frozen :class:`VacantRegion` records.
  4. **Directional Cutline Compaction Slack**:
     - Along horizontal cutlines ``y_k`` in each inter-DRAM corridor (``squeeze_axis="X"``):
       straight horizontal runs (``|ty| < 0.25``, non-meander) telescope cleanly as ICs
       move closer and consume ``0.0 mm`` of ``X``-slack; vertical/diagonal crossings
       (``|ty| >= 0.25``) consume ``pitch_3w / max(|ty|, 0.55)`` (``5W``-aware for diff legs);
       meander/accordion boxes contribute their ``X``-span; non-cluster HS vias contribute
       via keepout width. Symmetric ``90 deg``-rotated rule applies to ``Y``-squeeze.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt, gaussian_filter, label as nd_label
from scipy.spatial import Delaunay
from shapely import affinity, contains_xy, intersects as shp_intersects
from shapely.geometry import LineString, MultiPoint, MultiPolygon, Point, Polygon, box
from shapely.geometry.base import BaseGeometry
from shapely.geometry.polygon import orient as orient_polygon
from shapely.ops import unary_union
from shapely.prepared import prep as shp_prep

from ..config.presets import build_preset_config
from ..io.kicad_reader import read_kicad_pcb
from ..model.board import BoardModel, Footprint, Pad
from ..model.geometry import TraceSegment
from ..model.netlist import SignalClass
from .routing_density import extract_hs_net_ids

_RE_SUPPORT_NET = re.compile(
    r"(?:^|_|/)(?:GND|VSS|VSSQ|VDD|VDDQ|VCC|VTT|VREF|VRN|VRP|ZQ|PWR|DGND|AGND|1V35|1V5|3V3)(?:$|_|\d)",
    re.IGNORECASE,
)
_RE_DIFF_NET = re.compile(
    r"^(?:DDR3?_?|M_)?(?:CK|CLK|DQS)\d*(?:_[PNTC]|[PNTC])$",
    re.IGNORECASE,
)

VERDICT_HIGH_VACANCY = "HIGH_VACANCY_COMPRESSIBLE"
VERDICT_MODERATE_SLACK = "MODERATE_SLACK"
VERDICT_BALANCED = "BALANCED"
VERDICT_CONGESTED = "CONGESTED_BOTTLENECK"


@dataclass(frozen=True)
class GapRung:
    """Discrete CAD-crisp perpendicular (⊥) 3W wire-capacity caliper across a local PCB gap."""

    layer: str
    p0_mm: Tuple[float, float]
    p1_mm: Tuple[float, float]
    midpoint_mm: Tuple[float, float]
    gap_mm: float
    fit_3w_wires: int
    angle_deg: float
    align_score: float
    wall_kinds: Tuple[str, str]
    in_middle_corridor: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CorridorGaugeRung:
    """Macro inter-IC perpendicular obstacle-to-obstacle corridor capacity gauge station."""

    corridor_id: str
    orientation: str  # "H" (0 deg across X-squeeze DRAMs) | "V" (90 deg across Y-squeeze U1<->DRAM_ROW)
    station_mm: float
    fcu_span_start_mm: float
    fcu_span_end_mm: float
    bcu_span_start_mm: float
    bcu_span_end_mm: float
    span_start_mm: float
    span_end_mm: float
    span_fcu_mm: float
    span_bcu_mm: float
    cap_fcu_3w: int
    used_fcu_3w: int
    free_fcu_3w: int
    cap_bcu_3w: int
    used_bcu_3w: int
    free_bcu_3w: int

    @property
    def cap_total_3w(self) -> int:
        return self.cap_fcu_3w + self.cap_bcu_3w

    @property
    def used_total_3w(self) -> int:
        return self.used_fcu_3w + self.used_bcu_3w

    @property
    def free_total_3w(self) -> int:
        return self.free_fcu_3w + self.free_bcu_3w

    @property
    def free_per_layer_avg_3w(self) -> float:
        return 0.5 * (self.free_fcu_3w + self.free_bcu_3w)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["cap_total_3w"] = self.cap_total_3w
        d["used_total_3w"] = self.used_total_3w
        d["free_total_3w"] = self.free_total_3w
        return d


@dataclass(frozen=True)
class VacantRegion:
    """Segmented contiguous dual-layer vacant routing pocket."""

    region_id: str
    location_tag: str
    area_mm2: float
    centroid_mm: Tuple[float, float]
    bbox_mm: Tuple[float, float, float, float]
    mean_vacancy_pct: float
    max_inscribed_width_mm: float
    max_free_3w_tracks: int

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CorridorVacancyAnalysis:
    """Directional cutline & vacancy analysis for an inter-IC squeeze corridor."""

    corridor_id: str
    left_or_top_ref: str
    right_or_bottom_ref: str
    squeeze_axis: str
    bbox_mm: Tuple[float, float, float, float]
    c2c_pitch_mm: float
    ic_only_gap_mm: float
    courtyard_gap_mm: float
    cluster_gap_mm: float
    max_physical_squeeze_mm: float
    fcu_vacancy_pct: float
    bcu_vacancy_pct: float
    mean_vacancy_pct: float
    fcu_cutline_slack_p15_mm: float
    fcu_cutline_slack_median_mm: float
    bcu_cutline_slack_p15_mm: float
    bcu_cutline_slack_median_mm: float
    p15_dual_cutline_slack_mm: float
    median_dual_cutline_slack_mm: float
    max_free_3w_tracks: int
    elastic_buffer_mm: float
    recommended_push_closer_mm: float
    verdict: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ChannelHeatmapResult:
    """Complete 2D channel utilization/vacancy heat map and compaction analysis."""

    board_width_mm: float
    board_height_mm: float
    bounds_mm: Tuple[float, float, float, float]
    stackup: str
    grid_mm: float
    w_se_mm: float
    pitch_3w_mm: float
    min_clearance_mm: float
    elastic_buffer_mm: float
    mean_routable_vacancy_pct: float
    fcu_routable_vacancy_pct: float
    bcu_routable_vacancy_pct: float
    mean_routable_utilization_pct: float
    middle_channel_vacancy_pct: float
    middle_channel_fcu_vacancy_pct: float
    middle_channel_bcu_vacancy_pct: float
    inter_dram_corridors: Tuple[CorridorVacancyAnalysis, ...]
    ctrl_to_dram_corridor: Optional[CorridorVacancyAnalysis]
    vacant_regions: Tuple[VacantRegion, ...]
    recommended_dram_push_closer_mm: float
    recommended_ctrl_push_closer_mm: float
    verdict: str

    # 2D spatial arrays (shape = (ny, nx), row = y, col = x)
    xs_mm: np.ndarray
    ys_mm: np.ndarray
    routable_fcu: np.ndarray
    routable_bcu: np.ndarray
    demand_fcu: np.ndarray
    demand_bcu: np.ndarray
    util_fcu: np.ndarray
    util_bcu: np.ndarray
    util_combined: np.ndarray
    vacancy_fcu: np.ndarray
    vacancy_bcu: np.ndarray
    vacancy_combined: np.ndarray
    edt_fcu_mm: np.ndarray
    edt_bcu_mm: np.ndarray
    free_tracks_fcu: np.ndarray
    free_tracks_bcu: np.ndarray
    free_tracks_combined: np.ndarray
    pocket_labels: np.ndarray

    # Perpendicular 3W Gap-Caliper Rungs & Macro Inter-IC Corridor Capacity Ladders
    active_hull_bounds_mm: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    active_hull_xy: Tuple[Tuple[float, float], ...] = ()
    rungs_fcu: Tuple[GapRung, ...] = ()
    rungs_bcu: Tuple[GapRung, ...] = ()
    display_rungs_fcu: Tuple[GapRung, ...] = ()
    display_rungs_bcu: Tuple[GapRung, ...] = ()
    channel_spines_fcu: Tuple[Tuple[Tuple[float, float], Tuple[float, float]], ...] = ()
    channel_spines_bcu: Tuple[Tuple[Tuple[float, float], Tuple[float, float]], ...] = ()
    corridor_gauge_rungs: Tuple[CorridorGaugeRung, ...] = ()
    max_middle_gap_3w_fcu: int = 0
    max_middle_gap_3w_bcu: int = 0
    p15_corridor_free_3w_wires: int = 0

    @property
    def inter_dram_compressible_mm(self) -> float:
        return self.recommended_dram_push_closer_mm

    @property
    def ctrl_dram_compressible_mm(self) -> float:
        return self.recommended_ctrl_push_closer_mm

    @property
    def channel_vacancy_verdict(self) -> str:
        return self.verdict

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "board_width_mm": self.board_width_mm,
            "board_height_mm": self.board_height_mm,
            "bounds_mm": self.bounds_mm,
            "active_hull_bounds_mm": self.active_hull_bounds_mm,
            "stackup": self.stackup,
            "grid_mm": self.grid_mm,
            "w_se_mm": self.w_se_mm,
            "pitch_3w_mm": self.pitch_3w_mm,
            "min_clearance_mm": self.min_clearance_mm,
            "elastic_buffer_mm": self.elastic_buffer_mm,
            "mean_routable_vacancy_pct": self.mean_routable_vacancy_pct,
            "fcu_routable_vacancy_pct": self.fcu_routable_vacancy_pct,
            "bcu_routable_vacancy_pct": self.bcu_routable_vacancy_pct,
            "mean_routable_utilization_pct": self.mean_routable_utilization_pct,
            "middle_channel_vacancy_pct": self.middle_channel_vacancy_pct,
            "middle_channel_fcu_vacancy_pct": self.middle_channel_fcu_vacancy_pct,
            "middle_channel_bcu_vacancy_pct": self.middle_channel_bcu_vacancy_pct,
            "recommended_dram_push_closer_mm": self.recommended_dram_push_closer_mm,
            "recommended_ctrl_push_closer_mm": self.recommended_ctrl_push_closer_mm,
            "max_middle_gap_3w_fcu": self.max_middle_gap_3w_fcu,
            "max_middle_gap_3w_bcu": self.max_middle_gap_3w_bcu,
            "p15_corridor_free_3w_wires": self.p15_corridor_free_3w_wires,
            "num_display_rungs_fcu": len(self.display_rungs_fcu),
            "num_display_rungs_bcu": len(self.display_rungs_bcu),
            "verdict": self.verdict,
            "inter_dram_corridors": [c.to_dict() for c in self.inter_dram_corridors],
            "ctrl_to_dram_corridor": (
                self.ctrl_to_dram_corridor.to_dict() if self.ctrl_to_dram_corridor is not None else None
            ),
            "corridor_gauge_rungs": [g.to_dict() for g in self.corridor_gauge_rungs],
            "vacant_regions": [r.to_dict() for r in self.vacant_regions],
        }


# ---------------------------------------------------------------------------
# Geometry, Stackup & Fast Vector/Raster Helpers
# ---------------------------------------------------------------------------


def _resolve_stackup_params(stackup: str) -> Tuple[str, float, float, float]:
    """Return ``(canonical_stackup, w_se_mm, pitch_3w_mm, min_clearance_mm)``."""
    s = str(stackup or "JLC04161H-3313").strip()
    if "7628" in s:
        w_se = 0.340
        canon = "JLC04161H-7628"
    else:
        w_se = 0.140
        canon = "JLC04161H-3313"
    min_clr = 0.090
    return canon, w_se, round(3.0 * w_se, 6), min_clr


def _board_outline_polygon(board: BoardModel) -> Polygon:
    if board.outline is not None and not board.outline.is_empty:
        geom = board.outline
        if isinstance(geom, Polygon):
            return geom
        polys = [g for g in getattr(geom, "geoms", ()) if isinstance(g, Polygon) and g.area > 0]
        if polys:
            return max(polys, key=lambda p: p.area)

    xs: List[float] = []
    ys: List[float] = []
    for s in board.segments:
        xs.extend((s.start.x, s.end.x))
        ys.extend((s.start.y, s.end.y))
    for fp in board.footprints.values():
        for p in fp.pads:
            xs.append(p.pos.x)
            ys.append(p.pos.y)
    for v in board.vias:
        xs.append(v.pos.x)
        ys.append(v.pos.y)
    if not xs or not ys:
        return box(0.0, 0.0, 72.0, 64.0)
    return box(min(xs) - 2.0, min(ys) - 2.0, max(xs) + 2.0, max(ys) + 2.0)


def _pad_polygon(pad: Pad, quad_segs: int = 6) -> BaseGeometry:
    rx = max(0.02, 0.5 * pad.size_mm[0])
    ry = max(0.02, 0.5 * pad.size_mm[1])
    if pad.shape == "circle" or abs(rx - ry) < 1e-5:
        return Point(pad.pos.x, pad.pos.y).buffer(max(rx, ry), quad_segs=quad_segs)
    rect = box(-rx, -ry, rx, ry)
    rot = float(pad.rotation_deg or 0.0)
    if abs(rot) > 1e-4:
        rect = affinity.rotate(rect, -rot, origin=(0.0, 0.0))
    return affinity.translate(rect, xoff=pad.pos.x, yoff=pad.pos.y)


def _footprint_courtyard_polygon(fp: Footprint, margin_mm: float = 0.25) -> Optional[Polygon]:
    if fp.courtyard is not None and not fp.courtyard.is_empty:
        geom = fp.courtyard
        if isinstance(geom, Polygon) and geom.area > 0:
            return geom
        polys = [g for g in getattr(geom, "geoms", ()) if isinstance(g, Polygon) and g.area > 0]
        if polys:
            return max(polys, key=lambda p: p.area)
    if not fp.pads:
        return None
    u = unary_union([_pad_polygon(p, quad_segs=4) for p in fp.pads])
    env = u.envelope.buffer(margin_mm, join_style=2)
    return env if isinstance(env, Polygon) and env.area > 0 else None


def _rasterize_geometries(
    geoms: Sequence[BaseGeometry],
    *,
    min_x: float,
    min_y: float,
    grid_mm: float,
    nx: int,
    ny: int,
) -> np.ndarray:
    """Exact cell-center rasterization of Shapely polygons onto ``bool (ny, nx)`` with zero boundary bloat."""
    valid = [g for g in geoms if g is not None and not g.is_empty]
    if not valid:
        return np.zeros((ny, nx), dtype=bool)
    merged = unary_union(valid)
    if merged.is_empty:
        return np.zeros((ny, nx), dtype=bool)
    xs = min_x + (np.arange(nx, dtype=np.float64) + 0.5) * grid_mm
    ys = min_y + (np.arange(ny, dtype=np.float64) + 0.5) * grid_mm
    xx, yy = np.meshgrid(xs, ys)
    return np.asarray(contains_xy(merged, xx, yy), dtype=bool)


def _classify_signal_and_diff_nets(board: BoardModel) -> Tuple[Set[int], Set[int]]:
    """Return ``(signal_net_ids, diff_net_ids)`` handling DDR, legacy, and synthetic boards."""
    hs_ids = set(extract_hs_net_ids(board))
    diff_ids: Set[int] = set()

    for ck in board.ddr_groups.clock_pairs:
        diff_ids.update((ck.pos_net_id, ck.neg_net_id))
        hs_ids.update((ck.pos_net_id, ck.neg_net_id))
    for bl in board.ddr_groups.byte_lanes.values():
        if bl.dqs_pair is not None:
            diff_ids.update((bl.dqs_pair.pos_net_id, bl.dqs_pair.neg_net_id))
            hs_ids.update((bl.dqs_pair.pos_net_id, bl.dqs_pair.neg_net_id))

    for nid, info in board.nets.items():
        if nid <= 0:
            continue
        spec = board.ddr_groups.specs_by_id.get(nid)
        if spec is not None and spec.signal_class in (SignalClass.DDR_CK, SignalClass.DDR_DQS):
            diff_ids.add(nid)
            hs_ids.add(nid)
            continue
        leaf = (info.name or "").split("/")[-1].strip()
        if leaf and _RE_DIFF_NET.match(leaf):
            diff_ids.add(nid)
            hs_ids.add(nid)

    # Support synthetic unit-test boards whose signal nets use generic names (e.g. NET_1, SIG_0)
    if not hs_ids:
        for s in board.segments:
            if s.net_id <= 0:
                continue
            nname = board.nets[s.net_id].name if s.net_id in board.nets else f"NET_{s.net_id}"
            if not _RE_SUPPORT_NET.search(nname):
                hs_ids.add(s.net_id)

    return hs_ids, diff_ids


def _all_outer_segments(board: BoardModel, layer: str) -> List[TraceSegment]:
    segs: List[TraceSegment] = [
        s for s in board.segments if s.layer == layer and s.length_mm > 1e-5
    ]
    for arc in board.arcs:
        if arc.layer != layer:
            continue
        pts = list(arc.to_centerline(num_steps=10).coords)
        for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
            if math.hypot(x1 - x0, y1 - y0) > 1e-5:
                from ..model.geometry import Point2D

                segs.append(
                    TraceSegment(
                        net_id=arc.net_id,
                        layer=layer,
                        start=Point2D(float(x0), float(y0)),
                        end=Point2D(float(x1), float(y1)),
                        width_mm=arc.width_mm,
                    )
                )
    return segs


# ---------------------------------------------------------------------------
# Meander / Accordion Box Detector (works on disk-loaded .kicad_pcb files)
# ---------------------------------------------------------------------------


def _detect_meander_boxes(
    segments: Sequence[TraceSegment],
) -> Dict[Tuple[int, str], List[Tuple[float, float, float, float, float, float, Set[int]]]]:
    """Detect accordion/trombone boxes ``(x0, y0, x1, y1, chord_dx, chord_dy, seg_ids)`` per ``(net_id, layer)``."""
    by_nl: Dict[Tuple[int, str], List[TraceSegment]] = defaultdict(list)
    for s in segments:
        if s.length_mm > 1e-4:
            by_nl[(s.net_id, s.layer)].append(s)

    boxes: Dict[
        Tuple[int, str], List[Tuple[float, float, float, float, float, float, Set[int]]]
    ] = defaultdict(list)
    for key, segs in by_nl.items():
        explicit = [s for s in segs if s.is_meander]
        if explicit:
            xs = [x for s in explicit for x in (s.start.x, s.end.x)]
            ys = [y for s in explicit for y in (s.start.y, s.end.y)]
            cdx = abs(explicit[-1].end.x - explicit[0].start.x)
            cdy = abs(explicit[-1].end.y - explicit[0].start.y)
            boxes[key].append((min(xs), min(ys), max(xs), max(ys), cdx, cdy, {id(s) for s in explicit}))

        if len(segs) < 5:
            continue

        # Build vertex adjacency on 0.01 mm rounded keys to extract degree-2 chains
        pt_to_segs: Dict[Tuple[int, int], List[int]] = defaultdict(list)
        for i, s in enumerate(segs):
            k0 = (int(round(s.start.x * 100)), int(round(s.start.y * 100)))
            k1 = (int(round(s.end.x * 100)), int(round(s.end.y * 100)))
            pt_to_segs[k0].append(i)
            pt_to_segs[k1].append(i)

        visited: Set[int] = set()
        for start_i in range(len(segs)):
            if start_i in visited:
                continue
            chain_pts: List[Tuple[float, float]] = [
                (segs[start_i].start.x, segs[start_i].start.y),
                (segs[start_i].end.x, segs[start_i].end.y),
            ]
            chain_seg_idxs: List[int] = [start_i]
            visited.add(start_i)
            for at_end in (True, False):
                while True:
                    tip = chain_pts[-1] if at_end else chain_pts[0]
                    kt = (int(round(tip[0] * 100)), int(round(tip[1] * 100)))
                    nbrs = [idx for idx in pt_to_segs[kt] if idx not in visited]
                    if len(pt_to_segs[kt]) != 2 or len(nbrs) != 1:
                        break
                    ni = nbrs[0]
                    visited.add(ni)
                    ns = segs[ni]
                    k0 = (int(round(ns.start.x * 100)), int(round(ns.start.y * 100)))
                    other = (ns.end.x, ns.end.y) if k0 == kt else (ns.start.x, ns.start.y)
                    if at_end:
                        chain_pts.append(other)
                        chain_seg_idxs.append(ni)
                    else:
                        chain_pts.insert(0, other)
                        chain_seg_idxs.insert(0, ni)

            if len(chain_pts) < 6:
                continue

            n_pts = len(chain_pts)
            seg_lens = [
                math.hypot(chain_pts[i + 1][0] - chain_pts[i][0], chain_pts[i + 1][1] - chain_pts[i][1])
                for i in range(n_pts - 1)
            ]
            turn_signs: List[int] = []
            for i in range(1, n_pts - 1):
                dx0 = chain_pts[i][0] - chain_pts[i - 1][0]
                dy0 = chain_pts[i][1] - chain_pts[i - 1][1]
                dx1 = chain_pts[i + 1][0] - chain_pts[i][0]
                dy1 = chain_pts[i + 1][1] - chain_pts[i][1]
                cross = dx0 * dy1 - dy0 * dx1
                turn_signs.append(1 if cross > 1e-4 else (-1 if cross < -1e-4 else 0))

            i0 = 0
            while i0 < n_pts - 5:
                best_j = -1
                for j in range(min(n_pts - 1, i0 + 28), i0 + 4, -1):
                    sub_len = sum(seg_lens[i0:j])
                    cdx = abs(chain_pts[j][0] - chain_pts[i0][0])
                    cdy = abs(chain_pts[j][1] - chain_pts[i0][1])
                    chord = math.hypot(cdx, cdy)
                    if max(seg_lens[i0:j]) > 5.5:
                        continue
                    ts = [t for t in turn_signs[i0 : j - 1] if t != 0]
                    reversals = sum(1 for a, b in zip(ts[:-1], ts[1:]) if a != b)
                    if reversals >= 3 and sub_len >= max(chord * 1.38, chord + 1.20):
                        best_j = j
                        break
                if best_j > i0:
                    sub_pts = chain_pts[i0 : best_j + 1]
                    xs = [p[0] for p in sub_pts]
                    ys = [p[1] for p in sub_pts]
                    cdx = abs(chain_pts[best_j][0] - chain_pts[i0][0])
                    cdy = abs(chain_pts[best_j][1] - chain_pts[i0][1])
                    sids = {id(segs[k]) for k in chain_seg_idxs[i0:best_j]}
                    boxes[key].append((min(xs), min(ys), max(xs), max(ys), cdx, cdy, sids))
                    i0 = best_j
                else:
                    i0 += 1

    return boxes


# ---------------------------------------------------------------------------
# IC Cluster Identification & Directional Cutline Corridor Analysis
# ---------------------------------------------------------------------------


def _point_to_bbox_dist(x: float, y: float, bbox: Tuple[float, float, float, float]) -> float:
    x0, y0, x1, y1 = bbox
    return math.hypot(max(x0 - x, 0.0, x - x1), max(y0 - y, 0.0, y - y1))


def _identify_ic_clusters(
    board: BoardModel,
    hs_net_ids: Set[int],
) -> Tuple[
    Optional[str],
    List[str],
    Dict[str, Tuple[float, float, float, float]],
    Dict[str, Set[str]],
    Dict[str, List[Tuple[float, float, float]]],
]:
    """Identify ``(ctrl_ref, dram_refs_sorted_x, ic_crt_bboxes, cluster_fp_refs, cluster_sup_vias)``."""
    ic_refs: Set[str] = set(board.bgas.keys())
    for ref, fp in board.footprints.items():
        if ref.upper().startswith("U") and len(fp.pads) >= 24:
            ic_refs.add(ref)
    if len(ic_refs) < 2:
        for ref, fp in board.footprints.items():
            if ref.upper().startswith("U") and len(fp.pads) >= 4:
                ic_refs.add(ref)

    ic_crt_bboxes: Dict[str, Tuple[float, float, float, float]] = {}
    for ref in sorted(ic_refs):
        fp = board.footprints[ref]
        poly = _footprint_courtyard_polygon(fp)
        if poly is not None:
            ic_crt_bboxes[ref] = poly.bounds
        elif ref in board.bgas:
            ic_crt_bboxes[ref] = board.bgas[ref].bbox
        else:
            ic_crt_bboxes[ref] = (fp.pos.x - 2.0, fp.pos.y - 2.0, fp.pos.x + 2.0, fp.pos.y + 2.0)

    if len(ic_crt_bboxes) < 2:
        return None, list(ic_crt_bboxes.keys()), ic_crt_bboxes, {}, {}

    if len(ic_crt_bboxes) == 2:
        r0, r1 = sorted(ic_crt_bboxes.keys(), key=lambda r: board.footprints[r].pos.x)
        p0, p1 = board.footprints[r0].pos, board.footprints[r1].pos
        if abs(p1.x - p0.x) >= abs(p1.y - p0.y):
            ctrl_ref = None
            dram_refs = [r0, r1]
        else:
            # Vertically stacked controller + single DRAM
            top_r, bot_r = (r0, r1) if p0.y <= p1.y else (r1, r0)
            if len(board.footprints[bot_r].pads) >= len(board.footprints[top_r].pads):
                ctrl_ref, dram_refs = bot_r, [top_r]
            else:
                ctrl_ref, dram_refs = top_r, [bot_r]
    else:
        # >= 3 ICs: controller is U1 if it has the largest pad count or sits off the DRAM Y-row
        by_pads = sorted(
            ic_crt_bboxes.keys(),
            key=lambda r: (len(board.footprints[r].pads), r == "U1"),
            reverse=True,
        )
        ctrl_ref = "U1" if "U1" in ic_crt_bboxes and len(board.footprints["U1"].pads) >= len(board.footprints[by_pads[1]].pads) else by_pads[0]
        dram_refs = sorted(
            [r for r in ic_crt_bboxes if r != ctrl_ref],
            key=lambda r: board.footprints[r].pos.x,
        )

    cluster_fp_refs: Dict[str, Set[str]] = {r: {r} for r in ic_crt_bboxes}
    fp_to_cluster: Dict[str, str] = {r: r for r in ic_crt_bboxes}
    for ref, fp in board.footprints.items():
        if ref in ic_crt_bboxes:
            continue
        best_ic = min(
            ic_crt_bboxes.keys(),
            key=lambda ur: _point_to_bbox_dist(fp.pos.x, fp.pos.y, ic_crt_bboxes[ur]),
        )
        cluster_fp_refs[best_ic].add(ref)
        fp_to_cluster[ref] = best_ic

    # Associate only component-tied fixed support/power vias (<= 1.05 mm from a same-net pad,
    # excluding post-route open-channel GND stitching vias) with their parent IC cluster
    sup_pads_by_net: Dict[int, List[Tuple[float, float, str]]] = defaultdict(list)
    for ref, fp in board.footprints.items():
        for pad in fp.pads:
            if pad.net_id not in hs_net_ids and pad.net_id > 0:
                sup_pads_by_net[pad.net_id].append((pad.pos.x, pad.pos.y, ref))

    cluster_sup_vias: Dict[str, List[Tuple[float, float, float]]] = defaultdict(list)
    for v in board.vias:
        if v.net_id in hs_net_ids:
            continue
        same_net_pads = sup_pads_by_net.get(v.net_id, [])
        if not same_net_pads:
            continue
        px, py, best_fp = min(
            same_net_pads,
            key=lambda it: math.hypot(v.pos.x - it[0], v.pos.y - it[1]),
        )
        if math.hypot(v.pos.x - px, v.pos.y - py) <= 1.05:
            cluster_sup_vias[fp_to_cluster[best_fp]].append((v.pos.x, v.pos.y, 0.5 * v.pad_mm))

    return ctrl_ref, dram_refs, ic_crt_bboxes, cluster_fp_refs, cluster_sup_vias


def _classify_verdict(
    *,
    recommended_push_mm: float,
    mean_vacancy_pct: float,
    p15_dual_slack_mm: float,
) -> str:
    if recommended_push_mm >= 3.50 or (recommended_push_mm >= 2.00 and mean_vacancy_pct >= 35.0):
        return VERDICT_HIGH_VACANCY
    if recommended_push_mm >= 1.15 or (recommended_push_mm >= 0.50 and mean_vacancy_pct >= 32.0):
        return VERDICT_MODERATE_SLACK
    if mean_vacancy_pct >= 16.0 and p15_dual_slack_mm >= 0.75:
        return VERDICT_BALANCED
    return VERDICT_CONGESTED


def _window_mean_vacancy_pct(
    vac_field: np.ndarray,
    xs_mm: np.ndarray,
    ys_mm: np.ndarray,
    bbox: Tuple[float, float, float, float],
) -> float:
    x0, y0, x1, y1 = bbox
    if x1 <= x0 + 1e-4 or y1 <= y0 + 1e-4:
        return 0.0
    col_mask = (xs_mm >= x0) & (xs_mm <= x1)
    row_mask = (ys_mm >= y0) & (ys_mm <= y1)
    if not np.any(col_mask) or not np.any(row_mask):
        return 0.0
    sub = vac_field[np.ix_(row_mask, col_mask)]
    valid = sub[~np.isnan(sub)]
    if valid.size == 0:
        return 0.0
    return round(float(np.mean(valid) * 100.0), 2)


def _window_max_free_tracks(
    free_tracks_combined: np.ndarray,
    routable_any: np.ndarray,
    xs_mm: np.ndarray,
    ys_mm: np.ndarray,
    bbox: Tuple[float, float, float, float],
) -> int:
    x0, y0, x1, y1 = bbox
    col_mask = (xs_mm >= x0) & (xs_mm <= x1)
    row_mask = (ys_mm >= y0) & (ys_mm <= y1)
    if not np.any(col_mask) or not np.any(row_mask):
        return 0
    sub = free_tracks_combined[np.ix_(row_mask, col_mask)]
    rmask = routable_any[np.ix_(row_mask, col_mask)]
    if not np.any(rmask):
        return 0
    return int(round(float(np.max(sub[rmask]))))


def _analyze_x_corridor(
    board: BoardModel,
    left_ref: str,
    right_ref: str,
    *,
    ic_crt_bboxes: Dict[str, Tuple[float, float, float, float]],
    cluster_fp_refs: Dict[str, Set[str]],
    cluster_sup_vias: Dict[str, List[Tuple[float, float, float]]],
    segs_by_layer: Dict[str, List[TraceSegment]],
    meander_boxes: Dict[Tuple[int, str], List[Tuple[float, float, float, float]]],
    hs_net_ids: Set[int],
    diff_net_ids: Set[int],
    w_se: float,
    pitch_3w: float,
    min_clr: float,
    elastic_buffer_mm: float,
    xs_mm: np.ndarray,
    ys_mm: np.ndarray,
    vac_fcu: np.ndarray,
    vac_bcu: np.ndarray,
    vac_comb: np.ndarray,
    free_tracks_comb: np.ndarray,
    routable_any: np.ndarray,
) -> CorridorVacancyAnalysis:
    l_fp = board.footprints[left_ref]
    r_fp = board.footprints[right_ref]
    lx0, ly0, lx1, ly1 = ic_crt_bboxes[left_ref]
    rx0, ry0, rx1, ry1 = ic_crt_bboxes[right_ref]

    c2c_mm = round(float(r_fp.pos.x - l_fp.pos.x), 4)
    ic_only_gap = round(max(0.0, float(rx0 - lx1)), 4)
    y_band_lo = min(ly0, ry0)
    y_band_hi = max(ly1, ry1)

    # Exact pairwise Y-overlapping cluster bounds between left_fp.pos.x and right_fp.pos.x
    l_items: List[Tuple[float, float, float, float]] = [(lx0, ly0, lx1, ly1)]
    r_items: List[Tuple[float, float, float, float]] = [(rx0, ry0, rx1, ry1)]
    l_crt_items: List[Tuple[float, float, float, float]] = [(lx0, ly0, lx1, ly1)]
    r_crt_items: List[Tuple[float, float, float, float]] = [(rx0, ry0, rx1, ry1)]

    for ref in cluster_fp_refs.get(left_ref, set()):
        cpoly = _footprint_courtyard_polygon(board.footprints[ref])
        if cpoly is not None:
            bx0, by0, bx1, by1 = cpoly.bounds
            if bx1 >= l_fp.pos.x - 0.5 and by1 >= y_band_lo - 0.5 and by0 <= y_band_hi + 0.5:
                l_items.append((bx0, by0, bx1, by1))
                l_crt_items.append((bx0, by0, bx1, by1))
    for vx, vy, vr in cluster_sup_vias.get(left_ref, ()):
        if vx + vr >= l_fp.pos.x - 0.5 and vy + vr >= y_band_lo - 0.5 and vy - vr <= y_band_hi + 0.5:
            l_items.append((vx - vr, vy - vr, vx + vr, vy + vr))

    for ref in cluster_fp_refs.get(right_ref, set()):
        cpoly = _footprint_courtyard_polygon(board.footprints[ref])
        if cpoly is not None:
            bx0, by0, bx1, by1 = cpoly.bounds
            if bx0 <= r_fp.pos.x + 0.5 and by1 >= y_band_lo - 0.5 and by0 <= y_band_hi + 0.5:
                r_items.append((bx0, by0, bx1, by1))
                r_crt_items.append((bx0, by0, bx1, by1))
    for vx, vy, vr in cluster_sup_vias.get(right_ref, ()):
        if vx - vr <= r_fp.pos.x + 0.5 and vy + vr >= y_band_lo - 0.5 and vy - vr <= y_band_hi + 0.5:
            r_items.append((vx - vr, vy - vr, vx + vr, vy + vr))

    # Minimum horizontal distance across all Y-overlapping (left_item, right_item) pairs
    cluster_gap = ic_only_gap
    for ax0, ay0, ax1, ay1 in l_items:
        for bx0, by0, bx1, by1 in r_items:
            if ay1 >= by0 - 0.25 and by1 >= ay0 - 0.25:
                cluster_gap = min(cluster_gap, max(0.0, bx0 - ax1))
    cluster_gap = round(float(cluster_gap), 4)

    crt_gap = ic_only_gap
    for ax0, ay0, ax1, ay1 in l_crt_items:
        for bx0, by0, bx1, by1 in r_crt_items:
            if ay1 >= by0 - 0.25 and by1 >= ay0 - 0.25:
                crt_gap = min(crt_gap, max(0.0, bx0 - ax1))
    crt_gap = round(float(crt_gap), 4)

    max_phys_squeeze = round(max(0.0, cluster_gap - 0.50), 4)

    l_east = min(rx0 - 0.40, max(it[2] for it in l_items if it[2] <= r_fp.pos.x))
    r_west = max(l_east + 0.40, min(it[0] for it in r_items if it[0] >= l_fp.pos.x))
    corr_bbox = (round(l_east, 4), round(y_band_lo, 4), round(r_west, 4), round(y_band_hi, 4))
    ic_window_bbox = (round(lx1, 4), round(y_band_lo, 4), round(rx0, 4), round(y_band_hi, 4))
    vac_bbox = ic_window_bbox if ic_only_gap > cluster_gap else corr_bbox

    f_vac = _window_mean_vacancy_pct(vac_fcu, xs_mm, ys_mm, vac_bbox)
    b_vac = _window_mean_vacancy_pct(vac_bcu, xs_mm, ys_mm, vac_bbox)
    m_vac = _window_mean_vacancy_pct(vac_comb, xs_mm, ys_mm, vac_bbox)
    max_ft = _window_max_free_tracks(free_tracks_comb, routable_any, xs_mm, ys_mm, vac_bbox)

    # Sample horizontal cutlines y_k across [y_band_lo + 0.40, y_band_hi - 0.40]
    y_lo_cut = y_band_lo + 0.40
    y_hi_cut = y_band_hi - 0.40
    if y_hi_cut <= y_lo_cut + 0.20:
        cut_ys = np.array([0.5 * (y_band_lo + y_band_hi)], dtype=np.float64)
    else:
        n_cuts = max(9, int(round((y_hi_cut - y_lo_cut) / 0.25)) + 1)
        cut_ys = np.linspace(y_lo_cut, y_hi_cut, n_cuts)

    # Build layer-aware obstacle boxes for exact per-cutline available width avail_w(lyr, yk)
    l_obs_by_lyr: Dict[str, List[Tuple[float, float, float, float]]] = {
        "F.Cu": [(lx0, ly0, lx1, ly1)],
        "B.Cu": [(lx0, ly0, lx1, ly1)],
    }
    r_obs_by_lyr: Dict[str, List[Tuple[float, float, float, float]]] = {
        "F.Cu": [(rx0, ry0, rx1, ry1)],
        "B.Cu": [(rx0, ry0, rx1, ry1)],
    }
    for ref in cluster_fp_refs.get(left_ref, set()):
        fp_c = board.footprints[ref]
        cpoly = _footprint_courtyard_polygon(fp_c)
        if cpoly is not None:
            bx0, by0, bx1, by1 = cpoly.bounds
            if bx1 >= l_fp.pos.x - 0.5 and by1 >= y_band_lo - 0.5 and by0 <= y_band_hi + 0.5:
                if fp_c.layer in ("F.Cu", "B.Cu"):
                    l_obs_by_lyr[fp_c.layer].append((bx0, by0, bx1, by1))
    for vx, vy, vr in cluster_sup_vias.get(left_ref, ()):
        if vx + vr >= l_fp.pos.x - 0.5 and vy + vr >= y_band_lo - 0.5 and vy - vr <= y_band_hi + 0.5:
            vbox = (vx - vr, vy - vr, vx + vr, vy + vr)
            l_obs_by_lyr["F.Cu"].append(vbox)
            l_obs_by_lyr["B.Cu"].append(vbox)

    for ref in cluster_fp_refs.get(right_ref, set()):
        fp_c = board.footprints[ref]
        cpoly = _footprint_courtyard_polygon(fp_c)
        if cpoly is not None:
            bx0, by0, bx1, by1 = cpoly.bounds
            if bx0 <= r_fp.pos.x + 0.5 and by1 >= y_band_lo - 0.5 and by0 <= y_band_hi + 0.5:
                if fp_c.layer in ("F.Cu", "B.Cu"):
                    r_obs_by_lyr[fp_c.layer].append((bx0, by0, bx1, by1))
    for vx, vy, vr in cluster_sup_vias.get(right_ref, ()):
        if vx - vr <= r_fp.pos.x + 0.5 and vy + vr >= y_band_lo - 0.5 and vy - vr <= y_band_hi + 0.5:
            vbox = (vx - vr, vy - vr, vx + vr, vy + vr)
            r_obs_by_lyr["F.Cu"].append(vbox)
            r_obs_by_lyr["B.Cu"].append(vbox)

    hs_vias_in_corr = [
        v
        for v in board.vias
        if v.net_id in hs_net_ids
        and lx1 < v.pos.x < rx0
        and y_band_lo <= v.pos.y <= y_band_hi
    ]

    slacks_f: List[float] = []
    slacks_b: List[float] = []
    slacks_dual: List[float] = []

    # Separate compressible horizontal-chord accordions (chord_dx >= chord_dy, which unwind as
    # DRAMs push closer along X) from lateral X-meanders on vertical trunks (chord_dy > chord_dx).
    horiz_meander_sids: Dict[str, Set[int]] = {"F.Cu": set(), "B.Cu": set()}
    vert_meander_boxes: Dict[str, List[Tuple[int, float, float, float, float]]] = {"F.Cu": [], "B.Cu": []}
    for (nid, m_lyr), mlist in meander_boxes.items():
        if m_lyr not in ("F.Cu", "B.Cu") or nid not in hs_net_ids:
            continue
        for mx0, my0, mx1, my1, cdx, cdy, sids in mlist:
            if cdx >= 0.85 * cdy:
                horiz_meander_sids[m_lyr].update(sids)
            else:
                vert_meander_boxes[m_lyr].append((nid, mx0, my0, mx1, my1))
                horiz_meander_sids[m_lyr].update(sids)

    for yk in cut_ys:
        lyr_slack: Dict[str, float] = {"F.Cu": 0.0, "B.Cu": 0.0}
        for lyr in ("F.Cu", "B.Cu"):
            x_left_yk = max(
                (bx1 for (bx0, by0, bx1, by1) in l_obs_by_lyr[lyr] if by0 - 0.20 <= yk <= by1 + 0.20 and bx1 <= r_fp.pos.x),
                default=lx1,
            )
            x_right_yk = min(
                (bx0 for (bx0, by0, bx1, by1) in r_obs_by_lyr[lyr] if by0 - 0.20 <= yk <= by1 + 0.20 and bx0 >= l_fp.pos.x),
                default=rx0,
            )
            avail_yk = max(0.0, x_right_yk - x_left_yk)
            if avail_yk <= 1e-4:
                lyr_slack[lyr] = 0.0
                continue

            used_mm = 0.0
            seen_nets: Set[int] = set()

            for nid, mx0, my0, mx1, my1 in vert_meander_boxes[lyr]:
                if my0 - 0.15 <= yk <= my1 + 0.15 and mx1 > x_left_yk and mx0 < x_right_yk:
                    x_span = min(mx1, x_right_yk) - max(mx0, x_left_yk)
                    if x_span > 0.25 and nid not in seen_nets:
                        used_mm += min(avail_yk, x_span + pitch_3w)
                        seen_nets.add(nid)

            for s in segs_by_layer[lyr]:
                if s.net_id not in hs_net_ids or s.net_id in seen_nets or id(s) in horiz_meander_sids[lyr]:
                    continue
                sy0 = min(s.start.y, s.end.y)
                sy1 = max(s.start.y, s.end.y)
                if yk < sy0 - 1e-6 or yk > sy1 + 1e-6:
                    continue
                L_s = s.length_mm
                if L_s <= 1e-5:
                    continue
                ty = abs(s.end.y - s.start.y) / L_s
                if ty < 0.25:
                    continue
                dy_signed = s.end.y - s.start.y
                t_param = 0.5 if abs(dy_signed) <= 1e-6 else (yk - s.start.y) / dy_signed
                t_param = max(0.0, min(1.0, t_param))
                x_cross = s.start.x + t_param * (s.end.x - s.start.x)
                if x_cross < x_left_yk or x_cross > x_right_yk:
                    continue
                seen_nets.add(s.net_id)
                base_claim = (2.5 * w_se) if s.net_id in diff_net_ids else pitch_3w
                used_mm += base_claim / max(ty, 0.65)

            for v in hs_vias_in_corr:
                if x_left_yk < v.pos.x < x_right_yk and abs(v.pos.y - yk) <= 0.5 * v.pad_mm + min_clr and v.net_id not in seen_nets:
                    seen_nets.add(v.net_id)
                    used_mm += v.pad_mm + 2.0 * min_clr + 0.5 * w_se

            lyr_slack[lyr] = min(cluster_gap, max(0.0, avail_yk - used_mm))

        sf = lyr_slack["F.Cu"]
        sb = lyr_slack["B.Cu"]
        sd = 0.5 * (sf + sb)
        slacks_f.append(sf)
        slacks_b.append(sb)
        slacks_dual.append(sd)

    f_p15 = round(float(np.percentile(slacks_f, 15)), 4)
    f_med = round(float(np.percentile(slacks_f, 50)), 4)
    b_p15 = round(float(np.percentile(slacks_b, 15)), 4)
    b_med = round(float(np.percentile(slacks_b, 50)), 4)
    d_p15 = round(float(np.percentile(slacks_dual, 15)), 4)
    d_med = round(float(np.percentile(slacks_dual, 50)), 4)

    rec_push = round(
        max(0.0, min(max_phys_squeeze, d_p15 - elastic_buffer_mm)),
        2,
    )
    verdict = _classify_verdict(
        recommended_push_mm=rec_push,
        mean_vacancy_pct=m_vac,
        p15_dual_slack_mm=d_p15,
    )

    return CorridorVacancyAnalysis(
        corridor_id=f"{left_ref}<->{right_ref}",
        left_or_top_ref=left_ref,
        right_or_bottom_ref=right_ref,
        squeeze_axis="X",
        bbox_mm=corr_bbox,
        c2c_pitch_mm=c2c_mm,
        ic_only_gap_mm=ic_only_gap,
        courtyard_gap_mm=crt_gap,
        cluster_gap_mm=cluster_gap,
        max_physical_squeeze_mm=max_phys_squeeze,
        fcu_vacancy_pct=f_vac,
        bcu_vacancy_pct=b_vac,
        mean_vacancy_pct=m_vac,
        fcu_cutline_slack_p15_mm=f_p15,
        fcu_cutline_slack_median_mm=f_med,
        bcu_cutline_slack_p15_mm=b_p15,
        bcu_cutline_slack_median_mm=b_med,
        p15_dual_cutline_slack_mm=d_p15,
        median_dual_cutline_slack_mm=d_med,
        max_free_3w_tracks=max_ft,
        elastic_buffer_mm=round(float(elastic_buffer_mm), 4),
        recommended_push_closer_mm=rec_push,
        verdict=verdict,
    )


def _analyze_y_corridor(
    board: BoardModel,
    ctrl_ref: str,
    dram_refs: Sequence[str],
    *,
    ic_crt_bboxes: Dict[str, Tuple[float, float, float, float]],
    cluster_fp_refs: Dict[str, Set[str]],
    cluster_sup_vias: Dict[str, List[Tuple[float, float, float]]],
    segs_by_layer: Dict[str, List[TraceSegment]],
    meander_boxes: Dict[Tuple[int, str], List[Tuple[float, float, float, float]]],
    hs_net_ids: Set[int],
    diff_net_ids: Set[int],
    w_se: float,
    pitch_3w: float,
    min_clr: float,
    elastic_buffer_mm: float,
    xs_mm: np.ndarray,
    ys_mm: np.ndarray,
    vac_fcu: np.ndarray,
    vac_bcu: np.ndarray,
    vac_comb: np.ndarray,
    free_tracks_comb: np.ndarray,
    routable_any: np.ndarray,
) -> Optional[CorridorVacancyAnalysis]:
    if not dram_refs:
        return None
    ctrl_fp = board.footprints[ctrl_ref]
    cx0, cy0, cx1, cy1 = ic_crt_bboxes[ctrl_ref]
    dram_boxes = [ic_crt_bboxes[r] for r in dram_refs]
    mean_dram_y = float(np.mean([board.footprints[r].pos.y for r in dram_refs]))
    ctrl_is_south = ctrl_fp.pos.y >= mean_dram_y

    if ctrl_is_south:
        top_ic_y1 = max(b[3] for b in dram_boxes)
        bot_ic_y0 = cy0
        top_label, bot_label = "DRAM_ROW", ctrl_ref
    else:
        top_ic_y1 = cy1
        bot_ic_y0 = min(b[1] for b in dram_boxes)
        top_label, bot_label = ctrl_ref, "DRAM_ROW"

    c2c_mm = round(abs(float(ctrl_fp.pos.y - mean_dram_y)), 4)
    ic_only_gap = round(max(0.0, float(bot_ic_y0 - top_ic_y1)), 4)
    x_band_lo = min(min(b[0] for b in dram_boxes), cx0)
    x_band_hi = max(max(b[2] for b in dram_boxes), cx1)

    top_refs = dram_refs if ctrl_is_south else [ctrl_ref]
    bot_refs = [ctrl_ref] if ctrl_is_south else dram_refs

    top_items: List[Tuple[float, float, float, float]] = [ic_crt_bboxes[r] for r in top_refs]
    bot_items: List[Tuple[float, float, float, float]] = [ic_crt_bboxes[r] for r in bot_refs]
    top_crt_items = list(top_items)
    bot_crt_items = list(bot_items)

    top_center_y = float(np.mean([board.footprints[r].pos.y for r in top_refs]))
    bot_center_y = float(np.mean([board.footprints[r].pos.y for r in bot_refs]))

    for r_parent in top_refs:
        for ref in cluster_fp_refs.get(r_parent, set()):
            cpoly = _footprint_courtyard_polygon(board.footprints[ref])
            if cpoly is not None:
                bx0, by0, bx1, by1 = cpoly.bounds
                if by1 >= top_center_y - 0.5:
                    top_items.append((bx0, by0, bx1, by1))
                    top_crt_items.append((bx0, by0, bx1, by1))
        for vx, vy, vr in cluster_sup_vias.get(r_parent, ()):
            if vy + vr >= top_center_y - 0.5:
                top_items.append((vx - vr, vy - vr, vx + vr, vy + vr))

    for r_parent in bot_refs:
        for ref in cluster_fp_refs.get(r_parent, set()):
            cpoly = _footprint_courtyard_polygon(board.footprints[ref])
            if cpoly is not None:
                bx0, by0, bx1, by1 = cpoly.bounds
                if by0 <= bot_center_y + 0.5:
                    bot_items.append((bx0, by0, bx1, by1))
                    bot_crt_items.append((bx0, by0, bx1, by1))
        for vx, vy, vr in cluster_sup_vias.get(r_parent, ()):
            if vy - vr <= bot_center_y + 0.5:
                bot_items.append((vx - vr, vy - vr, vx + vr, vy + vr))

    # Pairwise X-overlapping vertical distance (exact rigid-body Y-translation collision distance!)
    cluster_gap = ic_only_gap
    for ax0, ay0, ax1, ay1 in top_items:
        for bx0, by0, bx1, by1 in bot_items:
            if ax1 >= bx0 - 0.25 and bx1 >= ax0 - 0.25:
                cluster_gap = min(cluster_gap, max(0.0, by0 - ay1))
    cluster_gap = round(float(cluster_gap), 4)

    crt_gap = ic_only_gap
    for ax0, ay0, ax1, ay1 in top_crt_items:
        for bx0, by0, bx1, by1 in bot_crt_items:
            if ax1 >= bx0 - 0.25 and bx1 >= ax0 - 0.25:
                crt_gap = min(crt_gap, max(0.0, by0 - ay1))
    crt_gap = round(float(crt_gap), 4)

    max_phys_squeeze = round(max(0.0, cluster_gap - 0.50), 4)

    corr_y0 = top_ic_y1
    corr_y1 = max(corr_y0 + 0.40, bot_ic_y0)
    corr_bbox = (round(x_band_lo, 4), round(corr_y0, 4), round(x_band_hi, 4), round(corr_y1, 4))

    f_vac = _window_mean_vacancy_pct(vac_fcu, xs_mm, ys_mm, corr_bbox)
    b_vac = _window_mean_vacancy_pct(vac_bcu, xs_mm, ys_mm, corr_bbox)
    m_vac = _window_mean_vacancy_pct(vac_comb, xs_mm, ys_mm, corr_bbox)
    max_ft = _window_max_free_tracks(free_tracks_comb, routable_any, xs_mm, ys_mm, corr_bbox)

    # Sample vertical cutlines x_k across [cx0 + 0.40, cx1 - 0.40] (active controller BGA span)
    x_lo_cut = cx0 + 0.40
    x_hi_cut = cx1 - 0.40
    if x_hi_cut <= x_lo_cut + 0.20:
        cut_xs = np.array([0.5 * (x_band_lo + x_band_hi)], dtype=np.float64)
    else:
        n_cuts = max(9, int(round((x_hi_cut - x_lo_cut) / 0.35)) + 1)
        cut_xs = np.linspace(x_lo_cut, x_hi_cut, n_cuts)

    hs_vias_in_corr = [
        v
        for v in board.vias
        if v.net_id in hs_net_ids
        and x_band_lo <= v.pos.x <= x_band_hi
        and corr_y0 < v.pos.y < corr_y1
    ]

    slacks_f: List[float] = []
    slacks_b: List[float] = []
    slacks_dual: List[float] = []

    vert_meander_sids_y: Dict[str, Set[int]] = {"F.Cu": set(), "B.Cu": set()}
    horiz_meander_boxes_y: Dict[str, List[Tuple[int, float, float, float, float]]] = {"F.Cu": [], "B.Cu": []}
    for (nid, m_lyr), mlist in meander_boxes.items():
        if m_lyr not in ("F.Cu", "B.Cu") or nid not in hs_net_ids:
            continue
        for mx0, my0, mx1, my1, cdx, cdy, sids in mlist:
            if cdy >= 0.85 * cdx:
                vert_meander_sids_y[m_lyr].update(sids)
            else:
                horiz_meander_boxes_y[m_lyr].append((nid, mx0, my0, mx1, my1))
                vert_meander_sids_y[m_lyr].update(sids)

    for xk in cut_xs:
        consumed: Dict[str, float] = {"F.Cu": 0.0, "B.Cu": 0.0}
        for lyr in ("F.Cu", "B.Cu"):
            used_mm = 0.0
            seen_nets_y: Set[int] = set()

            for nid, mx0, my0, mx1, my1 in horiz_meander_boxes_y[lyr]:
                if mx0 - 0.15 <= xk <= mx1 + 0.15 and my1 > corr_y0 and my0 < corr_y1:
                    y_span = min(my1, corr_y1) - max(my0, corr_y0)
                    if y_span > 0.25 and nid not in seen_nets_y:
                        used_mm += min(cluster_gap, y_span + pitch_3w)
                        seen_nets_y.add(nid)

            for s in segs_by_layer[lyr]:
                if s.net_id not in hs_net_ids or s.net_id in seen_nets_y or id(s) in vert_meander_sids_y[lyr]:
                    continue
                sx0 = min(s.start.x, s.end.x)
                sx1 = max(s.start.x, s.end.x)
                if xk < sx0 - 1e-6 or xk > sx1 + 1e-6:
                    continue
                L_s = s.length_mm
                if L_s <= 1e-5:
                    continue
                tx = abs(s.end.x - s.start.x) / L_s
                if tx < 0.25:
                    continue
                dx_signed = s.end.x - s.start.x
                t_param = 0.5 if abs(dx_signed) <= 1e-6 else (xk - s.start.x) / dx_signed
                t_param = max(0.0, min(1.0, t_param))
                y_cross = s.start.y + t_param * (s.end.y - s.start.y)
                if y_cross < corr_y0 or y_cross > corr_y1:
                    continue
                seen_nets_y.add(s.net_id)
                base_claim = (2.5 * w_se) if s.net_id in diff_net_ids else pitch_3w
                used_mm += base_claim / max(tx, 0.65)

            for v in hs_vias_in_corr:
                if abs(v.pos.x - xk) <= 0.5 * v.pad_mm + min_clr and v.net_id not in seen_nets_y:
                    seen_nets_y.add(v.net_id)
                    used_mm += v.pad_mm + 2.0 * min_clr + 0.5 * w_se

            consumed[lyr] = used_mm

        sf = max(0.0, cluster_gap - consumed["F.Cu"])
        sb = max(0.0, cluster_gap - consumed["B.Cu"])
        sd = max(0.0, cluster_gap - 0.5 * (consumed["F.Cu"] + consumed["B.Cu"]))
        slacks_f.append(sf)
        slacks_b.append(sb)
        slacks_dual.append(sd)

    f_p15 = round(float(np.percentile(slacks_f, 15)), 4)
    f_med = round(float(np.percentile(slacks_f, 50)), 4)
    b_p15 = round(float(np.percentile(slacks_b, 15)), 4)
    b_med = round(float(np.percentile(slacks_b, 50)), 4)
    d_p15 = round(float(np.percentile(slacks_dual, 15)), 4)
    d_med = round(float(np.percentile(slacks_dual, 50)), 4)

    rec_push = round(
        max(0.0, min(max_phys_squeeze, d_p15 - elastic_buffer_mm)),
        2,
    )
    verdict = _classify_verdict(
        recommended_push_mm=rec_push,
        mean_vacancy_pct=m_vac,
        p15_dual_slack_mm=d_p15,
    )

    return CorridorVacancyAnalysis(
        corridor_id=f"{ctrl_ref}<->DRAM_ROW",
        left_or_top_ref=top_label,
        right_or_bottom_ref=bot_label,
        squeeze_axis="Y",
        bbox_mm=corr_bbox,
        c2c_pitch_mm=c2c_mm,
        ic_only_gap_mm=ic_only_gap,
        courtyard_gap_mm=crt_gap,
        cluster_gap_mm=cluster_gap,
        max_physical_squeeze_mm=max_phys_squeeze,
        fcu_vacancy_pct=f_vac,
        bcu_vacancy_pct=b_vac,
        mean_vacancy_pct=m_vac,
        fcu_cutline_slack_p15_mm=f_p15,
        fcu_cutline_slack_median_mm=f_med,
        bcu_cutline_slack_p15_mm=b_p15,
        bcu_cutline_slack_median_mm=b_med,
        p15_dual_cutline_slack_mm=d_p15,
        median_dual_cutline_slack_mm=d_med,
        max_free_3w_tracks=max_ft,
        elastic_buffer_mm=round(float(elastic_buffer_mm), 4),
        recommended_push_closer_mm=rec_push,
        verdict=verdict,
    )


# ---------------------------------------------------------------------------
# Main Public Analyzer Entry Point
# ---------------------------------------------------------------------------


def analyze_board_channel_heatmap(
    pcb_or_board: Union[str, Path, BoardModel],
    *,
    stackup: str = "JLC04161H-3313",
    grid_mm: float = 0.20,
    elastic_buffer_mm: float = 1.60,
    sigma_mm: float = 0.90,
    min_pocket_area_mm2: float = 10.0,
) -> ChannelHeatmapResult:
    """Analyze 3W/5W outer-layer routing channel utilization, vacancy, EDT free tracks, and compaction slack."""
    canon_stackup, w_se, pitch_3w, min_clr = _resolve_stackup_params(stackup)
    grid_mm = max(0.05, float(grid_mm))

    if isinstance(pcb_or_board, BoardModel):
        board = pcb_or_board
    else:
        cfg = build_preset_config(canon_stackup, "50_100", "fly_by")  # type: ignore[arg-type]
        board = read_kicad_pcb(Path(pcb_or_board), cfg)

    outline_poly = _board_outline_polygon(board)
    min_x, min_y, max_x, max_y = outline_poly.bounds
    bw = round(float(max_x - min_x), 4)
    bh = round(float(max_y - min_y), 4)
    nx = max(4, int(math.ceil((max_x - min_x) / grid_mm)))
    ny = max(4, int(math.ceil((max_y - min_y) / grid_mm)))
    xs_mm = min_x + (np.arange(nx, dtype=np.float64) + 0.5) * grid_mm
    ys_mm = min_y + (np.arange(ny, dtype=np.float64) + 0.5) * grid_mm

    eroded_outline = outline_poly.buffer(-0.50)
    if eroded_outline.is_empty or eroded_outline.area <= 1.0:
        eroded_outline = outline_poly
    m_inside = _rasterize_geometries(
        [eroded_outline], min_x=min_x, min_y=min_y, grid_mm=grid_mm, nx=nx, ny=ny
    )

    hs_net_ids, diff_net_ids = _classify_signal_and_diff_nets(board)
    ctrl_ref, dram_refs, ic_crt_bboxes, cluster_fp_refs, cluster_sup_vias = _identify_ic_clusters(
        board, hs_net_ids
    )
    bga_or_ic_refs = set(ic_crt_bboxes.keys())

    # Build per-layer obstacle masks (~M_routable,L)
    pad_buf = min_clr + 0.5 * w_se
    obs_geoms: Dict[str, List[BaseGeometry]] = {"F.Cu": [], "B.Cu": []}

    for ref, fp in board.footprints.items():
        if ref in bga_or_ic_refs:
            # Exclude BGA pad-array / dogbone interior on both outer layers
            if ref in board.bgas:
                bx0, by0, bx1, by1 = board.bgas[ref].bbox
                bga_box = box(bx0 - 0.35, by0 - 0.35, bx1 + 0.35, by1 + 0.35)
                obs_geoms["F.Cu"].append(bga_box)
                obs_geoms["B.Cu"].append(bga_box)
            elif fp.pads:
                pxs = [p.pos.x for p in fp.pads]
                pys = [p.pos.y for p in fp.pads]
                bga_box = box(min(pxs) - 0.35, min(pys) - 0.35, max(pxs) + 0.35, max(pys) + 0.35)
                obs_geoms["F.Cu"].append(bga_box)
                obs_geoms["B.Cu"].append(bga_box)
        else:
            # Exclude same-layer passive courtyards
            cpoly = _footprint_courtyard_polygon(fp, margin_mm=0.18)
            if cpoly is not None and fp.layer in ("F.Cu", "B.Cu"):
                obs_geoms[fp.layer].append(cpoly)

        for pad in fp.pads:
            p_buffered = _pad_polygon(pad, quad_segs=5).buffer(pad_buf, quad_segs=4)
            for lyr in ("F.Cu", "B.Cu"):
                if lyr in pad.layers or "*.Cu" in pad.layers:
                    obs_geoms[lyr].append(p_buffered)

    # Exclude component-tied fixed power/support vias (<= 1.05 mm from a same-net pad) and fixed support traces;
    # open-channel post-route GND stitching vias do not block unrouted channel capacity.
    fixed_sup_via_pts = {
        (round(vx, 3), round(vy, 3))
        for vlist in cluster_sup_vias.values()
        for (vx, vy, _vr) in vlist
    }
    hs_via_3w_geoms: List[BaseGeometry] = []
    hs_via_tight_geoms: List[BaseGeometry] = []
    hs_via_core_geoms: List[BaseGeometry] = []

    for v in board.vias:
        if v.net_id in hs_net_ids:
            pt = Point(v.pos.x, v.pos.y)
            hs_via_core_geoms.append(pt.buffer(0.5 * v.pad_mm + min_clr, quad_segs=6))
            hs_via_3w_geoms.append(pt.buffer(0.5 * v.pad_mm + w_se, quad_segs=6))
            hs_via_tight_geoms.append(pt.buffer(0.5 * v.pad_mm + 0.35 * w_se, quad_segs=6))
        elif (round(v.pos.x, 3), round(v.pos.y, 3)) in fixed_sup_via_pts or not board.footprints:
            sup_v = Point(v.pos.x, v.pos.y).buffer(0.5 * v.pad_mm + pad_buf, quad_segs=6)
            obs_geoms["F.Cu"].append(sup_v)
            obs_geoms["B.Cu"].append(sup_v)

    segs_by_layer: Dict[str, List[TraceSegment]] = {
        "F.Cu": _all_outer_segments(board, "F.Cu"),
        "B.Cu": _all_outer_segments(board, "B.Cu"),
    }
    for lyr in ("F.Cu", "B.Cu"):
        for s in segs_by_layer[lyr]:
            if s.net_id not in hs_net_ids:
                obs_geoms[lyr].append(
                    LineString([(s.start.x, s.start.y), (s.end.x, s.end.y)]).buffer(
                        0.5 * s.width_mm + pad_buf, cap_style=1, join_style=1, quad_segs=4
                    )
                )

    routable: Dict[str, np.ndarray] = {}
    c_3w: Dict[str, np.ndarray] = {}
    c_tight: Dict[str, np.ndarray] = {}
    demand: Dict[str, np.ndarray] = {}
    util: Dict[str, np.ndarray] = {}
    vacancy: Dict[str, np.ndarray] = {}
    edt_mm: Dict[str, np.ndarray] = {}
    free_tracks: Dict[str, np.ndarray] = {}

    m_hs_vias = _rasterize_geometries(
        hs_via_core_geoms, min_x=min_x, min_y=min_y, grid_mm=grid_mm, nx=nx, ny=ny
    )
    m_hs_vias_3w = _rasterize_geometries(
        hs_via_3w_geoms, min_x=min_x, min_y=min_y, grid_mm=grid_mm, nx=nx, ny=ny
    )
    m_hs_vias_tight = _rasterize_geometries(
        hs_via_tight_geoms, min_x=min_x, min_y=min_y, grid_mm=grid_mm, nx=nx, ny=ny
    )

    sigma_px = max(0.5, float(sigma_mm) / grid_mm)

    for lyr in ("F.Cu", "B.Cu"):
        m_obs = _rasterize_geometries(
            obs_geoms[lyr], min_x=min_x, min_y=min_y, grid_mm=grid_mm, nx=nx, ny=ny
        )
        m_rout = m_inside & (~m_obs)
        routable[lyr] = m_rout

        geoms_3w: List[BaseGeometry] = []
        geoms_tight: List[BaseGeometry] = []
        for s in segs_by_layer[lyr]:
            if s.net_id not in hs_net_ids:
                continue
            line = LineString([(s.start.x, s.start.y), (s.end.x, s.end.y)])
            if s.net_id in diff_net_ids:
                r3 = 0.5 * s.width_mm + 2.0 * w_se
                rt = 0.5 * s.width_mm + 0.55 * w_se
            else:
                # True 3W claim: actual copper half-width + 1.0*w_se guard per side (= 1.5*w_se at nominal w_se,
                # avoiding 3x over-inflation when post-route width maximization widens traces in open space)
                r3 = 0.5 * max(s.width_mm, w_se) + 1.0 * w_se
                rt = 0.5 * max(s.width_mm, w_se) + 0.25 * w_se
            geoms_3w.append(line.buffer(r3, cap_style=1, join_style=1, quad_segs=5))
            geoms_tight.append(line.buffer(rt, cap_style=1, join_style=1, quad_segs=4))

        mask_3w = _rasterize_geometries(
            geoms_3w, min_x=min_x, min_y=min_y, grid_mm=grid_mm, nx=nx, ny=ny
        ) | (m_hs_vias_3w if segs_by_layer[lyr] else np.zeros((ny, nx), dtype=bool))
        mask_tight = _rasterize_geometries(
            geoms_tight, min_x=min_x, min_y=min_y, grid_mm=grid_mm, nx=nx, ny=ny
        ) | (m_hs_vias_tight if segs_by_layer[lyr] else np.zeros((ny, nx), dtype=bool))
        c_3w[lyr] = mask_3w
        c_tight[lyr] = mask_tight

        dem = np.clip(0.80 * mask_3w.astype(np.float64) + 0.40 * mask_tight.astype(np.float64), 0.0, 1.25)
        demand[lyr] = dem

        m_f = m_rout.astype(np.float64)
        num = gaussian_filter(dem * m_f, sigma=sigma_px, mode="constant", cval=0.0)
        den = gaussian_filter(m_f, sigma=sigma_px, mode="constant", cval=0.0)
        u_raw = np.clip(num / np.maximum(den, 1e-3), 0.0, 1.25)
        v_raw = np.clip(1.0 - u_raw, 0.0, 1.0)

        util[lyr] = np.where(m_rout, u_raw, np.nan)
        vacancy[lyr] = np.where(m_rout, v_raw, np.nan)

        free_mask = ~((~m_rout) | mask_3w | m_hs_vias)
        edt_l = distance_transform_edt(free_mask) * grid_mm
        edt_mm[lyr] = edt_l
        free_tracks[lyr] = (2.0 * edt_l) / pitch_3w

    # Combined dual-layer fields weighted by routable-layer availability at each (y, x)
    m_f_num = routable["F.Cu"].astype(np.float64)
    m_b_num = routable["B.Cu"].astype(np.float64)
    m_sum = m_f_num + m_b_num
    m_any = (routable["F.Cu"] | routable["B.Cu"])

    uf0 = np.nan_to_num(util["F.Cu"], nan=0.0)
    ub0 = np.nan_to_num(util["B.Cu"], nan=0.0)
    vf0 = np.nan_to_num(vacancy["F.Cu"], nan=0.0)
    vb0 = np.nan_to_num(vacancy["B.Cu"], nan=0.0)

    u_comb_raw = np.clip((m_f_num * uf0 + m_b_num * ub0) / np.maximum(m_sum, 1.0), 0.0, 1.25)
    v_comb_raw = np.clip((m_f_num * vf0 + m_b_num * vb0) / np.maximum(m_sum, 1.0), 0.0, 1.0)
    util_combined = np.where(m_any, u_comb_raw, np.nan)
    vacancy_combined = np.where(m_any, v_comb_raw, np.nan)
    free_tracks_combined = free_tracks["F.Cu"] + free_tracks["B.Cu"]

    # Board-wide routable vacancy & utilization averages
    fcu_vac_pct = (
        round(float(np.nanmean(vacancy["F.Cu"]) * 100.0), 2) if np.any(routable["F.Cu"]) else 0.0
    )
    bcu_vac_pct = (
        round(float(np.nanmean(vacancy["B.Cu"]) * 100.0), 2) if np.any(routable["B.Cu"]) else 0.0
    )
    mean_vac_pct = (
        round(float(np.nanmean(vacancy_combined) * 100.0), 2) if np.any(m_any) else 0.0
    )
    mean_util_pct = (
        round(float(np.nanmean(util_combined) * 100.0), 2) if np.any(m_any) else 0.0
    )

    # Segment vacant pockets: partition interior component-envelope channel pockets from outer board moat
    # so inter-DRAM / ctrl-to-DRAM pockets never merge into the outer perimeter border ring!
    pocket_cand = (
        m_any
        & (v_comb_raw >= 0.55)
        & ((edt_mm["F.Cu"] >= pitch_3w) | (edt_mm["B.Cu"] >= pitch_3w))
    )
    comp_polys: List[BaseGeometry] = []
    for fp in board.footprints.values():
        cp = _footprint_courtyard_polygon(fp)
        if cp is not None:
            comp_polys.append(cp)
    if len(comp_polys) >= 2:
        comp_hull = unary_union(comp_polys).convex_hull.buffer(0.40)
        m_interior_hull = _rasterize_geometries(
            [comp_hull], min_x=min_x, min_y=min_y, grid_mm=grid_mm, nx=nx, ny=ny
        )
        lbl_in, n_in = nd_label(pocket_cand & m_interior_hull, structure=np.ones((3, 3), dtype=int))
        lbl_out, n_out = nd_label(pocket_cand & (~m_interior_hull), structure=np.ones((3, 3), dtype=int))
        raw_labels = np.where(lbl_out > 0, lbl_out + n_in, lbl_in)
        n_comp = n_in + n_out
    else:
        raw_labels, n_comp = nd_label(pocket_cand, structure=np.ones((3, 3), dtype=int))
    cell_area = grid_mm * grid_mm

    dram_x_lo = min((ic_crt_bboxes[r][0] for r in dram_refs), default=min_x + 0.25 * bw)
    dram_x_hi = max((ic_crt_bboxes[r][2] for r in dram_refs), default=min_x + 0.75 * bw)
    dram_y_lo = min((ic_crt_bboxes[r][1] for r in dram_refs), default=min_y + 0.15 * bh)
    dram_y_hi = max((ic_crt_bboxes[r][3] for r in dram_refs), default=min_y + 0.45 * bh)
    ctrl_y_lo = ic_crt_bboxes[ctrl_ref][1] if ctrl_ref and ctrl_ref in ic_crt_bboxes else min_y + 0.65 * bh

    def _tag_pocket_location(cx_p: float, cy_p: float) -> str:
        for d_l, d_r in zip(dram_refs[:-1], dram_refs[1:]):
            if ic_crt_bboxes[d_l][2] - 1.0 <= cx_p <= ic_crt_bboxes[d_r][0] + 1.0 and dram_y_lo - 2.0 <= cy_p <= dram_y_hi + 3.0:
                return f"INTER_DRAM_{d_l}_{d_r}"
        if dram_y_hi <= cy_p <= ctrl_y_lo and dram_x_lo - 2.0 <= cx_p <= dram_x_hi + 2.0:
            return "CTRL_TO_DRAM_CHANNEL"
        if cx_p < dram_x_lo:
            return "WEST_PERIMETER"
        if cx_p > dram_x_hi:
            return "EAST_PERIMETER"
        if cy_p < dram_y_lo:
            return "NORTH_MARGIN"
        return "SOUTH_MARGIN"

    raw_regions: List[Tuple[int, VacantRegion]] = []
    for cid in range(1, n_comp + 1):
        cmask = raw_labels == cid
        area = float(np.sum(cmask)) * cell_area
        if area < min_pocket_area_mm2:
            continue
        r_idxs, c_idxs = np.nonzero(cmask)
        cx_p = round(float(np.mean(xs_mm[c_idxs])), 3)
        cy_p = round(float(np.mean(ys_mm[r_idxs])), 3)
        bx0 = round(float(xs_mm[np.min(c_idxs)] - 0.5 * grid_mm), 3)
        by0 = round(float(ys_mm[np.min(r_idxs)] - 0.5 * grid_mm), 3)
        bx1 = round(float(xs_mm[np.max(c_idxs)] + 0.5 * grid_mm), 3)
        by1 = round(float(ys_mm[np.max(r_idxs)] + 0.5 * grid_mm), 3)
        mv_pct = round(float(np.mean(v_comb_raw[cmask]) * 100.0), 2)
        max_insc = round(
            float(2.0 * np.max(np.maximum(edt_mm["F.Cu"][cmask], edt_mm["B.Cu"][cmask]))),
            3,
        )
        max_ft_reg = int(round(float(np.max(free_tracks_combined[cmask]))))
        raw_regions.append(
            (
                cid,
                VacantRegion(
                    region_id="",
                    location_tag=_tag_pocket_location(cx_p, cy_p),
                    area_mm2=round(area, 3),
                    centroid_mm=(cx_p, cy_p),
                    bbox_mm=(bx0, by0, bx1, by1),
                    mean_vacancy_pct=mv_pct,
                    max_inscribed_width_mm=max_insc,
                    max_free_3w_tracks=max_ft_reg,
                ),
            )
        )

    raw_regions.sort(key=lambda item: item[1].area_mm2, reverse=True)
    pocket_labels = np.zeros((ny, nx), dtype=np.int32)
    vacant_regions: List[VacantRegion] = []
    for new_idx, (old_cid, reg) in enumerate(raw_regions, start=1):
        pocket_labels[raw_labels == old_cid] = new_idx
        vacant_regions.append(
            VacantRegion(
                region_id=f"VAC_{new_idx}",
                location_tag=reg.location_tag,
                area_mm2=reg.area_mm2,
                centroid_mm=reg.centroid_mm,
                bbox_mm=reg.bbox_mm,
                mean_vacancy_pct=reg.mean_vacancy_pct,
                max_inscribed_width_mm=reg.max_inscribed_width_mm,
                max_free_3w_tracks=reg.max_free_3w_tracks,
            )
        )

    # Directional Cutline Corridor Analyses
    all_sig_segs = [
        s for lyr in ("F.Cu", "B.Cu") for s in segs_by_layer[lyr] if s.net_id in hs_net_ids
    ]
    meander_boxes = _detect_meander_boxes(all_sig_segs)

    inter_dram_list: List[CorridorVacancyAnalysis] = []
    for d_left, d_right in zip(dram_refs[:-1], dram_refs[1:]):
        inter_dram_list.append(
            _analyze_x_corridor(
                board,
                d_left,
                d_right,
                ic_crt_bboxes=ic_crt_bboxes,
                cluster_fp_refs=cluster_fp_refs,
                cluster_sup_vias=cluster_sup_vias,
                segs_by_layer=segs_by_layer,
                meander_boxes=meander_boxes,
                hs_net_ids=hs_net_ids,
                diff_net_ids=diff_net_ids,
                w_se=w_se,
                pitch_3w=pitch_3w,
                min_clr=min_clr,
                elastic_buffer_mm=elastic_buffer_mm,
                xs_mm=xs_mm,
                ys_mm=ys_mm,
                vac_fcu=vacancy["F.Cu"],
                vac_bcu=vacancy["B.Cu"],
                vac_comb=vacancy_combined,
                free_tracks_comb=free_tracks_combined,
                routable_any=m_any,
            )
        )

    ctrl_corridor: Optional[CorridorVacancyAnalysis] = None
    if ctrl_ref is not None and dram_refs:
        ctrl_corridor = _analyze_y_corridor(
            board,
            ctrl_ref,
            dram_refs,
            ic_crt_bboxes=ic_crt_bboxes,
            cluster_fp_refs=cluster_fp_refs,
            cluster_sup_vias=cluster_sup_vias,
            segs_by_layer=segs_by_layer,
            meander_boxes=meander_boxes,
            hs_net_ids=hs_net_ids,
            diff_net_ids=diff_net_ids,
            w_se=w_se,
            pitch_3w=pitch_3w,
            min_clr=min_clr,
            elastic_buffer_mm=elastic_buffer_mm,
            xs_mm=xs_mm,
            ys_mm=ys_mm,
            vac_fcu=vacancy["F.Cu"],
            vac_bcu=vacancy["B.Cu"],
            vac_comb=vacancy_combined,
            free_tracks_comb=free_tracks_combined,
            routable_any=m_any,
        )

    # Middle-channel vacancy: union of inter-DRAM corridors when present, else ctrl corridor, else core window
    if inter_dram_list:
        mid_f = round(float(np.mean([c.fcu_vacancy_pct for c in inter_dram_list])), 2)
        mid_b = round(float(np.mean([c.bcu_vacancy_pct for c in inter_dram_list])), 2)
        mid_m = round(float(np.mean([c.mean_vacancy_pct for c in inter_dram_list])), 2)
    elif ctrl_corridor is not None:
        mid_f = ctrl_corridor.fcu_vacancy_pct
        mid_b = ctrl_corridor.bcu_vacancy_pct
        mid_m = ctrl_corridor.mean_vacancy_pct
    else:
        core_box = (
            min_x + 0.18 * bw,
            min_y + 0.18 * bh,
            max_x - 0.18 * bw,
            max_y - 0.18 * bh,
        )
        mid_f = _window_mean_vacancy_pct(vacancy["F.Cu"], xs_mm, ys_mm, core_box)
        mid_b = _window_mean_vacancy_pct(vacancy["B.Cu"], xs_mm, ys_mm, core_box)
        mid_m = _window_mean_vacancy_pct(vacancy_combined, xs_mm, ys_mm, core_box)

    rec_dram_push = round(sum(c.recommended_push_closer_mm for c in inter_dram_list), 2)
    rec_ctrl_push = ctrl_corridor.recommended_push_closer_mm if ctrl_corridor is not None else 0.0

    if inter_dram_list:
        # Rank board verdict by its most compressible inter-DRAM corridor
        best_c = max(inter_dram_list, key=lambda c: c.recommended_push_closer_mm)
        verdict = best_c.verdict
    elif ctrl_corridor is not None:
        verdict = ctrl_corridor.verdict
    else:
        if mid_m >= 50.0:
            verdict = VERDICT_HIGH_VACANCY
        elif mid_m >= 32.0:
            verdict = VERDICT_MODERATE_SLACK
        elif mid_m >= 16.0:
            verdict = VERDICT_BALANCED
        else:
            verdict = VERDICT_CONGESTED

    # -----------------------------------------------------------------------
    # Discrete Perpendicular (⊥) 3W Gap-Caliper Rungs & Macro Corridor Ladders
    # -----------------------------------------------------------------------
    active_hull = _build_active_routing_hull(
        board,
        segs_by_layer=segs_by_layer,
        hs_net_ids=hs_net_ids,
        eroded_outline=eroded_outline,
    )
    ah_bounds = tuple(round(float(v), 4) for v in active_hull.bounds)
    ah_xy = tuple((round(float(x), 4), round(float(y), 4)) for x, y in active_hull.exterior.coords)

    middle_windows: List[Tuple[float, float, float, float]] = []
    for d_left, d_right in zip(dram_refs[:-1], dram_refs[1:]):
        lx1 = ic_crt_bboxes[d_left][2]
        rx0 = ic_crt_bboxes[d_right][0]
        ylo = min(ic_crt_bboxes[d_left][1], ic_crt_bboxes[d_right][1]) - 1.0
        yhi = max(ic_crt_bboxes[d_left][3], ic_crt_bboxes[d_right][3]) + 1.5
        if rx0 > lx1:
            middle_windows.append((lx1 - 0.5, ylo, rx0 + 0.5, yhi))
    if not middle_windows and ctrl_corridor is not None:
        middle_windows.append(ctrl_corridor.bbox_mm)
    if not middle_windows:
        middle_windows.append(
            (min_x + 0.12 * bw, min_y + 0.12 * bh, max_x - 0.12 * bw, max_y - 0.12 * bh)
        )

    rungs_fcu, disp_fcu, spines_fcu = _compute_layer_gap_rungs_and_spines(
        board,
        layer="F.Cu",
        segs_layer=segs_by_layer["F.Cu"],
        hs_net_ids=hs_net_ids,
        diff_net_ids=diff_net_ids,
        bga_or_ic_refs=bga_or_ic_refs,
        fixed_sup_via_pts=fixed_sup_via_pts,
        active_hull=active_hull,
        middle_windows=middle_windows,
        w_se=w_se,
        pitch_3w=pitch_3w,
    )
    rungs_bcu, disp_bcu, spines_bcu = _compute_layer_gap_rungs_and_spines(
        board,
        layer="B.Cu",
        segs_layer=segs_by_layer["B.Cu"],
        hs_net_ids=hs_net_ids,
        diff_net_ids=diff_net_ids,
        bga_or_ic_refs=bga_or_ic_refs,
        fixed_sup_via_pts=fixed_sup_via_pts,
        active_hull=active_hull,
        middle_windows=middle_windows,
        w_se=w_se,
        pitch_3w=pitch_3w,
    )

    max_mid_fcu = max((r.fit_3w_wires for r in rungs_fcu if r.in_middle_corridor), default=0)
    max_mid_bcu = max((r.fit_3w_wires for r in rungs_bcu if r.in_middle_corridor), default=0)

    corridor_gauges, p15_spare_3w = _compute_corridor_gauge_rungs(
        board,
        ctrl_ref=ctrl_ref,
        dram_refs=dram_refs,
        ic_crt_bboxes=ic_crt_bboxes,
        cluster_fp_refs=cluster_fp_refs,
        cluster_sup_vias=cluster_sup_vias,
        segs_by_layer=segs_by_layer,
        meander_boxes=meander_boxes,
        hs_net_ids=hs_net_ids,
        diff_net_ids=diff_net_ids,
        w_se=w_se,
        pitch_3w=pitch_3w,
        min_clr=min_clr,
    )

    return ChannelHeatmapResult(
        board_width_mm=bw,
        board_height_mm=bh,
        bounds_mm=(round(min_x, 4), round(min_y, 4), round(max_x, 4), round(max_y, 4)),
        stackup=canon_stackup,
        grid_mm=grid_mm,
        w_se_mm=w_se,
        pitch_3w_mm=pitch_3w,
        min_clearance_mm=min_clr,
        elastic_buffer_mm=round(float(elastic_buffer_mm), 4),
        mean_routable_vacancy_pct=mean_vac_pct,
        fcu_routable_vacancy_pct=fcu_vac_pct,
        bcu_routable_vacancy_pct=bcu_vac_pct,
        mean_routable_utilization_pct=mean_util_pct,
        middle_channel_vacancy_pct=mid_m,
        middle_channel_fcu_vacancy_pct=mid_f,
        middle_channel_bcu_vacancy_pct=mid_b,
        inter_dram_corridors=tuple(inter_dram_list),
        ctrl_to_dram_corridor=ctrl_corridor,
        vacant_regions=tuple(vacant_regions),
        recommended_dram_push_closer_mm=rec_dram_push,
        recommended_ctrl_push_closer_mm=rec_ctrl_push,
        verdict=verdict,
        xs_mm=xs_mm,
        ys_mm=ys_mm,
        routable_fcu=routable["F.Cu"],
        routable_bcu=routable["B.Cu"],
        demand_fcu=demand["F.Cu"],
        demand_bcu=demand["B.Cu"],
        util_fcu=util["F.Cu"],
        util_bcu=util["B.Cu"],
        util_combined=util_combined,
        vacancy_fcu=vacancy["F.Cu"],
        vacancy_bcu=vacancy["B.Cu"],
        vacancy_combined=vacancy_combined,
        edt_fcu_mm=edt_mm["F.Cu"],
        edt_bcu_mm=edt_mm["B.Cu"],
        free_tracks_fcu=free_tracks["F.Cu"],
        free_tracks_bcu=free_tracks["B.Cu"],
        free_tracks_combined=free_tracks_combined,
        pocket_labels=pocket_labels,
        active_hull_bounds_mm=ah_bounds,  # type: ignore[arg-type]
        active_hull_xy=ah_xy,
        rungs_fcu=rungs_fcu,
        rungs_bcu=rungs_bcu,
        display_rungs_fcu=disp_fcu,
        display_rungs_bcu=disp_bcu,
        channel_spines_fcu=spines_fcu,
        channel_spines_bcu=spines_bcu,
        corridor_gauge_rungs=corridor_gauges,
        max_middle_gap_3w_fcu=max_mid_fcu,
        max_middle_gap_3w_bcu=max_mid_bcu,
        p15_corridor_free_3w_wires=p15_spare_3w,
    )


# ---------------------------------------------------------------------------
# Discrete Perpendicular (⊥) 3W Gap-Caliper Rung & Corridor Gauge Engine
# ---------------------------------------------------------------------------


def _largest_polygon(geom: BaseGeometry, fallback: Polygon) -> Polygon:
    if geom is None or geom.is_empty:
        return fallback
    if isinstance(geom, Polygon) and geom.area > 0.0:
        return geom
    polys = [g for g in getattr(geom, "geoms", ()) if isinstance(g, Polygon) and g.area > 0.0]
    return max(polys, key=lambda p: p.area) if polys else fallback


def _build_active_routing_hull(
    board: BoardModel,
    *,
    segs_by_layer: Dict[str, List[TraceSegment]],
    hs_net_ids: Set[int],
    eroded_outline: BaseGeometry,
) -> Polygon:
    """Tight convex active routing envelope excluding the empty outer PCB margin."""
    fallback = _largest_polygon(eroded_outline, _board_outline_polygon(board))
    pts: List[Tuple[float, float]] = []
    for fp in board.footprints.values():
        for pad in fp.pads:
            pts.append((pad.pos.x, pad.pos.y))
    for lyr in ("F.Cu", "B.Cu"):
        for s in segs_by_layer.get(lyr, ()):
            if not hs_net_ids or s.net_id in hs_net_ids:
                pts.append((s.start.x, s.start.y))
                pts.append((s.end.x, s.end.y))
    if not pts:
        return fallback
    hull = MultiPoint(pts).convex_hull.buffer(0.30, join_style=1, quad_segs=8)
    clipped = hull.intersection(eroded_outline)
    return _largest_polygon(clipped, fallback)


def _sample_ring_arc_length(
    coords: Sequence[Tuple[float, float]],
    step_mm: float = 0.34,
) -> List[Tuple[float, float, float, float]]:
    """Sample ``(x, y, nx, ny)`` at uniform arc-length along an oriented ring."""
    if len(coords) < 3:
        return []
    samples: List[Tuple[float, float, float, float]] = []
    acc = 0.0
    next_s = 0.5 * step_mm
    for (x0, y0), (x1, y1) in zip(coords[:-1], coords[1:]):
        dx = x1 - x0
        dy = y1 - y0
        seg_len = math.hypot(dx, dy)
        if seg_len < 1e-5:
            continue
        tx = dx / seg_len
        ty = dy / seg_len
        # Right-hand outward normal for CCW exterior / CW hole
        nx = ty
        ny = -tx
        while next_s <= acc + seg_len:
            t = (next_s - acc) / seg_len
            if seg_len >= 0.08:
                t = max(0.06, min(0.94, t))
            samples.append((x0 + t * dx, y0 + t * dy, nx, ny))
            next_s += step_mm
        acc += seg_len
    return samples


def _compute_layer_gap_rungs_and_spines(
    board: BoardModel,
    *,
    layer: str,
    segs_layer: Sequence[TraceSegment],
    hs_net_ids: Set[int],
    diff_net_ids: Set[int],
    bga_or_ic_refs: Set[str],
    fixed_sup_via_pts: Set[Tuple[float, float]],
    active_hull: Polygon,
    middle_windows: Sequence[Tuple[float, float, float, float]],
    w_se: float,
    pitch_3w: float,
    sample_step_mm: float = 0.34,
    nms_radius_mm: float = 1.35,
) -> Tuple[
    Tuple[GapRung, ...],
    Tuple[GapRung, ...],
    Tuple[Tuple[Tuple[float, float], Tuple[float, float]], ...],
]:
    """Extract Delaunay antiparallel-normal perpendicular 3W gap rungs and medial-axis spines."""
    comp_geoms: List[BaseGeometry] = []
    se_geoms: List[BaseGeometry] = []
    diff_geoms: List[BaseGeometry] = []

    for ref, fp in board.footprints.items():
        if ref in bga_or_ic_refs:
            cpoly_ic = _footprint_courtyard_polygon(fp, margin_mm=0.20)
            if cpoly_ic is not None:
                comp_geoms.append(cpoly_ic)
            if ref in board.bgas:
                bx0, by0, bx1, by1 = board.bgas[ref].bbox
                comp_geoms.append(box(bx0 - 0.25, by0 - 0.25, bx1 + 0.25, by1 + 0.25))
            elif fp.pads:
                pxs = [p.pos.x for p in fp.pads]
                pys = [p.pos.y for p in fp.pads]
                comp_geoms.append(box(min(pxs) - 0.25, min(pys) - 0.25, max(pxs) + 0.25, max(pys) + 0.25))
        else:
            if fp.layer == layer:
                cpoly = _footprint_courtyard_polygon(fp, margin_mm=0.15)
                if cpoly is not None:
                    comp_geoms.append(cpoly)

        for pad in fp.pads:
            if layer in pad.layers or "*.Cu" in pad.layers:
                comp_geoms.append(_pad_polygon(pad, quad_segs=5))

    has_layer_hs = any(s.net_id in hs_net_ids for s in segs_layer)
    for v in board.vias:
        if v.net_id in hs_net_ids:
            if has_layer_hs or board.footprints:
                v_poly = Point(v.pos.x, v.pos.y).buffer(0.5 * v.pad_mm, quad_segs=6)
                if v.net_id in diff_net_ids:
                    diff_geoms.append(v_poly)
                else:
                    se_geoms.append(v_poly)
        elif (round(v.pos.x, 3), round(v.pos.y, 3)) in fixed_sup_via_pts or not board.footprints:
            # Component-tied fixed power/support vias ONLY (excludes open-channel post-route GND stitching vias!)
            comp_geoms.append(Point(v.pos.x, v.pos.y).buffer(0.5 * v.pad_mm, quad_segs=6))

    for s in segs_layer:
        line = LineString([(s.start.x, s.start.y), (s.end.x, s.end.y)])
        half_w = max(0.02, 0.5 * s.width_mm)
        poly = line.buffer(half_w, cap_style=1, join_style=1, quad_segs=4)
        if s.net_id in hs_net_ids:
            if s.net_id in diff_net_ids:
                diff_geoms.append(poly)
            else:
                se_geoms.append(poly)
        else:
            comp_geoms.append(poly)

    comp_u = unary_union(comp_geoms) if comp_geoms else Polygon()
    se_u = unary_union(se_geoms) if se_geoms else Polygon()
    diff_u = unary_union(diff_geoms) if diff_geoms else Polygon()
    non_empty = [g for g in (comp_u, se_u, diff_u) if not g.is_empty]
    if not non_empty:
        return (), (), ()

    merged = unary_union(non_empty)
    if merged.is_empty:
        return (), (), ()

    polys: List[Polygon] = (
        [merged]
        if isinstance(merged, Polygon)
        else [g for g in getattr(merged, "geoms", ()) if isinstance(g, Polygon) and g.area > 0.0]
    )

    raw_samples: List[Tuple[float, float, float, float]] = []
    for p in polys:
        op = orient_polygon(p, sign=1.0)
        if op.exterior.length >= 0.60:
            raw_samples.extend(_sample_ring_arc_length(list(op.exterior.coords), step_mm=sample_step_mm))
        for hole in op.interiors:
            if Polygon(hole).area >= 1.50:
                raw_samples.extend(_sample_ring_arc_length(list(hole.coords), step_mm=sample_step_mm))

    if len(raw_samples) < 4:
        return (), (), ()

    arr = np.asarray(raw_samples, dtype=np.float64)
    in_hull = np.asarray(contains_xy(active_hull, arr[:, 0], arr[:, 1]), dtype=bool)
    arr = arr[in_hull]
    if len(arr) < 4:
        return (), (), ()

    # Guarantee every outward unit normal points strictly into FREE SPACE outside merged
    eps_n = 0.025
    fwd_inside = np.asarray(
        contains_xy(merged, arr[:, 0] + eps_n * arr[:, 2], arr[:, 1] + eps_n * arr[:, 3]),
        dtype=bool,
    )
    bwd_inside = np.asarray(
        contains_xy(merged, arr[:, 0] - eps_n * arr[:, 2], arr[:, 1] - eps_n * arr[:, 3]),
        dtype=bool,
    )
    flip_mask = fwd_inside & (~bwd_inside)
    arr[flip_mask, 2] *= -1.0
    arr[flip_mask, 3] *= -1.0
    valid_n = ~(fwd_inside & bwd_inside)
    arr = arr[valid_n]
    if len(arr) < 4:
        return (), (), ()

    px = arr[:, 0]
    py = arr[:, 1]
    nx = arr[:, 2]
    ny = arr[:, 3]

    n_pts = len(arr)
    wall_kinds = np.full(n_pts, "COMPONENT", dtype=object)
    m_wall = np.full(n_pts, 1.0 * w_se, dtype=np.float64)
    if not se_u.is_empty:
        in_se = np.asarray(contains_xy(se_u.buffer(0.015, quad_segs=3), px, py), dtype=bool)
        wall_kinds[in_se] = "TRACE"
        m_wall[in_se] = 2.0 * w_se
    if not diff_u.is_empty:
        in_diff = np.asarray(contains_xy(diff_u.buffer(0.015, quad_segs=3), px, py), dtype=bool)
        wall_kinds[in_diff] = "DIFF_TRACE"
        m_wall[in_diff] = 2.5 * w_se

    try:
        tri = Delaunay(np.column_stack((px, py)))
    except Exception:
        return (), (), ()

    simplices = tri.simplices
    e01 = np.sort(simplices[:, [0, 1]], axis=1)
    e12 = np.sort(simplices[:, [1, 2]], axis=1)
    e02 = np.sort(simplices[:, [0, 2]], axis=1)
    all_edges = np.vstack((e01, e12, e02))
    uniq_edges = np.unique(all_edges, axis=0)

    i_idx = uniq_edges[:, 0]
    j_idx = uniq_edges[:, 1]
    dx = px[j_idx] - px[i_idx]
    dy = py[j_idx] - py[i_idx]
    chord = np.hypot(dx, dy)

    len_ok = (chord >= 2.0 * w_se - 1e-4) & (chord <= 22.0)
    if not np.any(len_ok):
        return (), (), ()

    cand_i = i_idx[len_ok]
    cand_j = j_idx[len_ok]
    dx = dx[len_ok]
    dy = dy[len_ok]
    chord = chord[len_ok]
    ux = dx / chord
    uy = dy / chord

    dot_i = nx[cand_i] * ux + ny[cand_i] * uy
    dot_j = -(nx[cand_j] * ux + ny[cand_j] * uy)
    anti_dot = -(nx[cand_i] * nx[cand_j] + ny[cand_i] * ny[cand_j])

    perp_ok = (dot_i >= 0.76) & (dot_j >= 0.76) & (anti_dot >= 0.45)
    if not np.any(perp_ok):
        return (), (), ()

    cand_i = cand_i[perp_ok]
    cand_j = cand_j[perp_ok]
    ux = ux[perp_ok]
    uy = uy[perp_ok]
    chord = chord[perp_ok]
    dot_i = dot_i[perp_ok]
    dot_j = dot_j[perp_ok]

    align_score = 0.5 * (dot_i + dot_j)
    # Normal-projected perpendicular gap eliminates slant chord inflation across parallel channels
    eff_gap = chord * align_score
    fit_arr = np.floor(
        (eff_gap - m_wall[cand_i] - m_wall[cand_j] + 2.0 * w_se + 1e-6) / pitch_3w
    ).astype(np.int32)

    fit_ok = fit_arr >= 1
    if not np.any(fit_ok):
        return (), (), ()

    cand_i = cand_i[fit_ok]
    cand_j = cand_j[fit_ok]
    ux = ux[fit_ok]
    uy = uy[fit_ok]
    chord = chord[fit_ok]
    eff_gap = eff_gap[fit_ok]
    align_score = align_score[fit_ok]
    fit_arr = fit_arr[fit_ok]

    mid_x = 0.5 * (px[cand_i] + px[cand_j])
    mid_y = 0.5 * (py[cand_i] + py[cand_j])
    mid_in_hull = np.asarray(contains_xy(active_hull, mid_x, mid_y), dtype=bool)
    if not np.any(mid_in_hull):
        return (), (), ()

    cand_i = cand_i[mid_in_hull]
    cand_j = cand_j[mid_in_hull]
    ux = ux[mid_in_hull]
    uy = uy[mid_in_hull]
    chord = chord[mid_in_hull]
    eff_gap = eff_gap[mid_in_hull]
    align_score = align_score[mid_in_hull]
    fit_arr = fit_arr[mid_in_hull]
    mid_x = mid_x[mid_in_hull]
    mid_y = mid_y[mid_in_hull]

    # Shrunk interior segment obstacle intersection check against prepared merged wall union
    prep_merged = shp_prep(merged)
    prep_wall_touch = shp_prep(merged.buffer(0.035, quad_segs=3))
    shrink = np.minimum(0.04, 0.15 * chord)
    valid_edge_to_rung: Dict[Tuple[int, int], GapRung] = {}
    rungs_all: List[GapRung] = []

    for k in range(len(cand_i)):
        ii = int(cand_i[k])
        jj = int(cand_j[k])
        sh = float(shrink[k])
        mx_raw = float(mid_x[k])
        my_raw = float(mid_y[k])
        eg = float(eff_gap[k])

        p0x, p0y = float(px[ii]), float(py[ii])
        p1x, p1y = float(px[jj]), float(py[jj])
        ux_k, uy_k = float(ux[k]), float(uy[k])
        al_k = float(align_score[k])

        # Snap nearly-parallel facing walls (0°, 45°, 90° traces/courtyards) to exact shared normal
        # so caliper rungs are razor-straight 90.00° perpendicular with zero sampling stagger
        anti_k = -(float(nx[ii]) * float(nx[jj]) + float(ny[ii]) * float(ny[jj]))
        if anti_k >= 0.94:
            avx = float(nx[ii]) - float(nx[jj])
            avy = float(ny[ii]) - float(ny[jj])
            avn = math.hypot(avx, avy)
            if avn > 1e-6:
                avx /= avn
                avy /= avn
                q0x = mx_raw - 0.5 * eg * avx
                q0y = my_raw - 0.5 * eg * avy
                q1x = mx_raw + 0.5 * eg * avx
                q1y = my_raw + 0.5 * eg * avy
                if prep_wall_touch.contains(Point(q0x, q0y)) and prep_wall_touch.contains(Point(q1x, q1y)):
                    p0x, p0y = q0x, q0y
                    p1x, p1y = q1x, q1y
                    ux_k, uy_k = avx, avy
                    al_k = 1.0

        seg_chk = LineString(
            [
                (p0x + sh * ux_k, p0y + sh * uy_k),
                (p1x - sh * ux_k, p1y - sh * uy_k),
            ]
        )
        if prep_merged.intersects(seg_chk):
            continue
        mx_f = round(0.5 * (p0x + p1x), 4)
        my_f = round(0.5 * (p0y + p1y), 4)
        in_mid = any(wx0 <= mx_f <= wx1 and wy0 <= my_f <= wy1 for wx0, wy0, wx1, wy1 in middle_windows)
        # Filter long exterior concave-bay chords near the convex hull boundary (while keeping all
        # genuine middle-corridor gaps up to 22 mm and all inter-trace/component channels <= 4.6 mm)
        if not in_mid and eg > 4.60 and active_hull.exterior.distance(Point(mx_f, my_f)) < 3.20:
            continue
        ang = math.degrees(math.atan2(uy_k, ux_k))
        if ang > 90.0:
            ang -= 180.0
        elif ang <= -90.0:
            ang += 180.0
        rung = GapRung(
            layer=layer,
            p0_mm=(round(p0x, 4), round(p0y, 4)),
            p1_mm=(round(p1x, 4), round(p1y, 4)),
            midpoint_mm=(mx_f, my_f),
            gap_mm=round(eg, 4),
            fit_3w_wires=int(fit_arr[k]),
            angle_deg=round(ang, 2),
            align_score=round(al_k, 4),
            wall_kinds=(str(wall_kinds[ii]), str(wall_kinds[jj])),
            in_middle_corridor=in_mid,
        )
        rungs_all.append(rung)
        valid_edge_to_rung[(ii, jj)] = rung

    if not rungs_all:
        return (), (), ()

    # Medial-axis channel spines: connect midpoints of top-2 co-triangle valid fit>=1 rungs
    spines: List[Tuple[Tuple[float, float], Tuple[float, float]]] = []
    seen_spines: Set[Tuple[Tuple[float, float], Tuple[float, float]]] = set()
    for s_tri in simplices:
        v0, v1, v2 = sorted((int(s_tri[0]), int(s_tri[1]), int(s_tri[2])))
        tri_rungs = [
            valid_edge_to_rung[ek]
            for ek in ((v0, v1), (v1, v2), (v0, v2))
            if ek in valid_edge_to_rung
        ]
        if len(tri_rungs) >= 2:
            if len(tri_rungs) == 3:
                tri_rungs.sort(key=lambda r: (r.align_score, -r.gap_mm), reverse=True)
                tri_rungs = tri_rungs[:2]
            m0 = tri_rungs[0].midpoint_mm
            m1 = tri_rungs[1].midpoint_mm
            d_m = math.hypot(m1[0] - m0[0], m1[1] - m0[1])
            if 0.08 <= d_m <= 3.20:
                key_sp = (m0, m1) if m0 <= m1 else (m1, m0)
                if key_sp not in seen_spines and not prep_merged.intersects(LineString([m0, m1])):
                    seen_spines.add(key_sp)
                    spines.append(key_sp)

    # Spatial Non-Maximum Suppression (NMS): prefer largest wire-fit, then dead-on perpendicularity
    sorted_rungs = sorted(
        rungs_all,
        key=lambda r: (r.fit_3w_wires, round(r.align_score, 2), r.gap_mm),
        reverse=True,
    )
    display_rungs: List[GapRung] = []
    nms_r2 = nms_radius_mm * nms_radius_mm
    for r in sorted_rungs:
        mx_r, my_r = r.midpoint_mm
        if any((mx_r - kr.midpoint_mm[0]) ** 2 + (my_r - kr.midpoint_mm[1]) ** 2 < nms_r2 for kr in display_rungs):
            continue
        display_rungs.append(r)

    return tuple(sorted_rungs), tuple(display_rungs), tuple(spines)


def _compute_corridor_gauge_rungs(
    board: BoardModel,
    *,
    ctrl_ref: Optional[str],
    dram_refs: Sequence[str],
    ic_crt_bboxes: Dict[str, Tuple[float, float, float, float]],
    cluster_fp_refs: Dict[str, Set[str]],
    cluster_sup_vias: Dict[str, List[Tuple[float, float, float]]],
    segs_by_layer: Dict[str, List[TraceSegment]],
    meander_boxes: Dict[Tuple[int, str], List[Tuple[float, float, float, float, float, float, Set[int]]]],
    hs_net_ids: Set[int],
    diff_net_ids: Set[int],
    w_se: float,
    pitch_3w: float,
    min_clr: float,
) -> Tuple[Tuple[CorridorGaugeRung, ...], int]:
    """Build 0-deg horizontal inter-DRAM and 90-deg vertical ctrl-to-DRAM capacity ladders."""
    gauges: List[CorridorGaugeRung] = []
    dram_station_spares: List[int] = []

    horiz_meander_sids: Dict[str, Set[int]] = {"F.Cu": set(), "B.Cu": set()}
    vert_meander_boxes: Dict[str, List[Tuple[int, float, float, float, float]]] = {"F.Cu": [], "B.Cu": []}
    vert_meander_sids_y: Dict[str, Set[int]] = {"F.Cu": set(), "B.Cu": set()}
    horiz_meander_boxes_y: Dict[str, List[Tuple[int, float, float, float, float]]] = {"F.Cu": [], "B.Cu": []}

    for (nid, m_lyr), mlist in meander_boxes.items():
        if m_lyr not in ("F.Cu", "B.Cu") or nid not in hs_net_ids:
            continue
        for mx0, my0, mx1, my1, cdx, cdy, sids in mlist:
            if cdx >= 0.85 * cdy:
                horiz_meander_sids[m_lyr].update(sids)
            else:
                vert_meander_boxes[m_lyr].append((nid, mx0, my0, mx1, my1))
                horiz_meander_sids[m_lyr].update(sids)
            if cdy >= 0.85 * cdx:
                vert_meander_sids_y[m_lyr].update(sids)
            else:
                horiz_meander_boxes_y[m_lyr].append((nid, mx0, my0, mx1, my1))
                vert_meander_sids_y[m_lyr].update(sids)

    # 1. Horizontal 0-deg gauges across each inter-DRAM corridor (6 evenly spaced y_k stations)
    for left_ref, right_ref in zip(dram_refs[:-1], dram_refs[1:]):
        l_fp = board.footprints[left_ref]
        r_fp = board.footprints[right_ref]
        lx0, ly0, lx1, ly1 = ic_crt_bboxes[left_ref]
        rx0, ry0, rx1, ry1 = ic_crt_bboxes[right_ref]
        if rx0 <= lx1 + 0.30:
            continue

        y_top = min(ly0, ry0)
        y_bot = max(ly1, ry1)
        if y_bot - y_top > 2.40:
            stations_y = np.linspace(y_top + 1.0, y_bot - 1.0, 6)
        else:
            stations_y = np.linspace(y_top + 0.25, y_bot - 0.25, 6)

        l_obs: Dict[str, List[Tuple[float, float, float, float]]] = {
            "F.Cu": [(lx0, ly0, lx1, ly1)],
            "B.Cu": [(lx0, ly0, lx1, ly1)],
        }
        r_obs: Dict[str, List[Tuple[float, float, float, float]]] = {
            "F.Cu": [(rx0, ry0, rx1, ry1)],
            "B.Cu": [(rx0, ry0, rx1, ry1)],
        }
        for ref in cluster_fp_refs.get(left_ref, set()):
            fp_c = board.footprints[ref]
            cpoly = _footprint_courtyard_polygon(fp_c)
            if cpoly is not None:
                bx0, by0, bx1, by1 = cpoly.bounds
                if bx1 >= l_fp.pos.x - 0.5 and by1 >= y_top - 0.5 and by0 <= y_bot + 0.5:
                    if fp_c.layer in ("F.Cu", "B.Cu"):
                        l_obs[fp_c.layer].append((bx0, by0, bx1, by1))
        for vx, vy, vr in cluster_sup_vias.get(left_ref, ()):
            if vx + vr >= l_fp.pos.x - 0.5 and vy + vr >= y_top - 0.5 and vy - vr <= y_bot + 0.5:
                vbox = (vx - vr, vy - vr, vx + vr, vy + vr)
                l_obs["F.Cu"].append(vbox)
                l_obs["B.Cu"].append(vbox)

        for ref in cluster_fp_refs.get(right_ref, set()):
            fp_c = board.footprints[ref]
            cpoly = _footprint_courtyard_polygon(fp_c)
            if cpoly is not None:
                bx0, by0, bx1, by1 = cpoly.bounds
                if bx0 <= r_fp.pos.x + 0.5 and by1 >= y_top - 0.5 and by0 <= y_bot + 0.5:
                    if fp_c.layer in ("F.Cu", "B.Cu"):
                        r_obs[fp_c.layer].append((bx0, by0, bx1, by1))
        for vx, vy, vr in cluster_sup_vias.get(right_ref, ()):
            if vx - vr <= r_fp.pos.x + 0.5 and vy + vr >= y_top - 0.5 and vy - vr <= y_bot + 0.5:
                vbox = (vx - vr, vy - vr, vx + vr, vy + vr)
                r_obs["F.Cu"].append(vbox)
                r_obs["B.Cu"].append(vbox)

        hs_vias_corr = [
            v
            for v in board.vias
            if v.net_id in hs_net_ids and lx1 < v.pos.x < rx0 and y_top <= v.pos.y <= y_bot
        ]

        for yk in stations_y:
            yk_f = float(yk)
            xl: Dict[str, float] = {}
            xr: Dict[str, float] = {}
            sp: Dict[str, float] = {}
            cap_d: Dict[str, int] = {}
            used_d: Dict[str, int] = {}
            free_d: Dict[str, int] = {}

            for lyr in ("F.Cu", "B.Cu"):
                x_left_yk = max(
                    (
                        bx1
                        for (_bx0, by0, bx1, by1) in l_obs[lyr]
                        if by0 - 0.20 <= yk_f <= by1 + 0.20 and bx1 <= r_fp.pos.x
                    ),
                    default=lx1,
                )
                x_right_yk = min(
                    (
                        bx0
                        for (bx0, by0, _bx1, by1) in r_obs[lyr]
                        if by0 - 0.20 <= yk_f <= by1 + 0.20 and bx0 >= l_fp.pos.x
                    ),
                    default=rx0,
                )
                avail = max(0.0, x_right_yk - x_left_yk)
                cap_w = int(math.floor((avail + 1e-6) / pitch_3w))
                used_mm = 0.0
                seen_nets: Set[int] = set()

                for nid, mx0, my0, mx1, my1 in vert_meander_boxes[lyr]:
                    if my0 - 0.15 <= yk_f <= my1 + 0.15 and mx1 > x_left_yk and mx0 < x_right_yk:
                        x_span = min(mx1, x_right_yk) - max(mx0, x_left_yk)
                        if x_span > 0.25 and nid not in seen_nets:
                            used_mm += min(avail, x_span + pitch_3w)
                            seen_nets.add(nid)

                for s in segs_by_layer[lyr]:
                    if s.net_id not in hs_net_ids or s.net_id in seen_nets or id(s) in horiz_meander_sids[lyr]:
                        continue
                    sy0, sy1 = min(s.start.y, s.end.y), max(s.start.y, s.end.y)
                    if yk_f < sy0 - 1e-6 or yk_f > sy1 + 1e-6 or s.length_mm <= 1e-5:
                        continue
                    ty = abs(s.end.y - s.start.y) / s.length_mm
                    if ty < 0.25:
                        continue
                    dy_s = s.end.y - s.start.y
                    t_p = 0.5 if abs(dy_s) <= 1e-6 else max(0.0, min(1.0, (yk_f - s.start.y) / dy_s))
                    x_cr = s.start.x + t_p * (s.end.x - s.start.x)
                    if x_left_yk <= x_cr <= x_right_yk:
                        seen_nets.add(s.net_id)
                        base_c = (2.5 * w_se) if s.net_id in diff_net_ids else pitch_3w
                        used_mm += base_c / max(ty, 0.65)

                for v in hs_vias_corr:
                    if (
                        x_left_yk < v.pos.x < x_right_yk
                        and abs(v.pos.y - yk_f) <= 0.5 * v.pad_mm + min_clr
                        and v.net_id not in seen_nets
                    ):
                        seen_nets.add(v.net_id)
                        used_mm += v.pad_mm + 2.0 * min_clr + 0.5 * w_se

                used_w = min(cap_w, max(0, int(math.ceil(used_mm / pitch_3w - 1e-6))))
                free_w = max(0, cap_w - used_w)
                xl[lyr] = round(x_left_yk, 4)
                xr[lyr] = round(x_right_yk, 4)
                sp[lyr] = round(avail, 4)
                cap_d[lyr] = cap_w
                used_d[lyr] = used_w
                free_d[lyr] = free_w

            s_start = min(xr["F.Cu"], max(xl["F.Cu"], xl["B.Cu"]))
            s_end = max(s_start, min(xr["F.Cu"], xr["B.Cu"]))
            g_rung = CorridorGaugeRung(
                corridor_id=f"{left_ref}<->{right_ref}",
                orientation="H",
                station_mm=round(yk_f, 4),
                fcu_span_start_mm=xl["F.Cu"],
                fcu_span_end_mm=xr["F.Cu"],
                bcu_span_start_mm=xl["B.Cu"],
                bcu_span_end_mm=xr["B.Cu"],
                span_start_mm=round(s_start, 4),
                span_end_mm=round(s_end, 4),
                span_fcu_mm=sp["F.Cu"],
                span_bcu_mm=sp["B.Cu"],
                cap_fcu_3w=cap_d["F.Cu"],
                used_fcu_3w=used_d["F.Cu"],
                free_fcu_3w=free_d["F.Cu"],
                cap_bcu_3w=cap_d["B.Cu"],
                used_bcu_3w=used_d["B.Cu"],
                free_bcu_3w=free_d["B.Cu"],
            )
            gauges.append(g_rung)
            dram_station_spares.append(g_rung.free_total_3w)

    # 2. Vertical 90-deg gauges across U1<->DRAM_ROW (7 evenly spaced x_k stations across U1 X-span)
    ctrl_station_spares: List[int] = []
    if ctrl_ref is not None and dram_refs:
        ctrl_fp = board.footprints[ctrl_ref]
        cx0, cy0, cx1, cy1 = ic_crt_bboxes[ctrl_ref]
        dram_boxes = [ic_crt_bboxes[r] for r in dram_refs]
        mean_dram_y = float(np.mean([board.footprints[r].pos.y for r in dram_refs]))
        ctrl_is_south = ctrl_fp.pos.y >= mean_dram_y
        top_ic_y1 = max(b[3] for b in dram_boxes) if ctrl_is_south else cy1
        bot_ic_y0 = cy0 if ctrl_is_south else min(b[1] for b in dram_boxes)

        if bot_ic_y0 > top_ic_y1 + 0.40:
            if cx1 - cx0 > 2.40:
                stations_x = np.linspace(cx0 + 1.0, cx1 - 1.0, 7)
            else:
                stations_x = np.linspace(cx0 + 0.30, cx1 - 0.30, 7)

            top_refs = dram_refs if ctrl_is_south else [ctrl_ref]
            bot_refs = [ctrl_ref] if ctrl_is_south else dram_refs
            top_cy = float(np.mean([board.footprints[r].pos.y for r in top_refs]))
            bot_cy = float(np.mean([board.footprints[r].pos.y for r in bot_refs]))

            t_obs: Dict[str, List[Tuple[float, float, float, float]]] = {
                "F.Cu": [ic_crt_bboxes[r] for r in top_refs],
                "B.Cu": [ic_crt_bboxes[r] for r in top_refs],
            }
            b_obs: Dict[str, List[Tuple[float, float, float, float]]] = {
                "F.Cu": [ic_crt_bboxes[r] for r in bot_refs],
                "B.Cu": [ic_crt_bboxes[r] for r in bot_refs],
            }
            for r_p in top_refs:
                for ref in cluster_fp_refs.get(r_p, set()):
                    fp_c = board.footprints[ref]
                    cpoly = _footprint_courtyard_polygon(fp_c)
                    if cpoly is not None and cpoly.bounds[3] >= top_cy - 0.5 and fp_c.layer in ("F.Cu", "B.Cu"):
                        t_obs[fp_c.layer].append(cpoly.bounds)
                for vx, vy, vr in cluster_sup_vias.get(r_p, ()):
                    if vy + vr >= top_cy - 0.5:
                        vbox = (vx - vr, vy - vr, vx + vr, vy + vr)
                        t_obs["F.Cu"].append(vbox)
                        t_obs["B.Cu"].append(vbox)

            for r_p in bot_refs:
                for ref in cluster_fp_refs.get(r_p, set()):
                    fp_c = board.footprints[ref]
                    cpoly = _footprint_courtyard_polygon(fp_c)
                    if cpoly is not None and cpoly.bounds[1] <= bot_cy + 0.5 and fp_c.layer in ("F.Cu", "B.Cu"):
                        b_obs[fp_c.layer].append(cpoly.bounds)
                for vx, vy, vr in cluster_sup_vias.get(r_p, ()):
                    if vy - vr <= bot_cy + 0.5:
                        vbox = (vx - vr, vy - vr, vx + vr, vy + vr)
                        b_obs["F.Cu"].append(vbox)
                        b_obs["B.Cu"].append(vbox)

            hs_vias_y = [
                v
                for v in board.vias
                if v.net_id in hs_net_ids and cx0 - 1.0 <= v.pos.x <= cx1 + 1.0 and top_ic_y1 < v.pos.y < bot_ic_y0
            ]

            for xk in stations_x:
                xk_f = float(xk)
                yt: Dict[str, float] = {}
                yb: Dict[str, float] = {}
                sp_y: Dict[str, float] = {}
                cap_y: Dict[str, int] = {}
                used_y: Dict[str, int] = {}
                free_y: Dict[str, int] = {}

                for lyr in ("F.Cu", "B.Cu"):
                    y_top_xk = max(
                        (
                            by1
                            for (bx0, _by0, bx1, by1) in t_obs[lyr]
                            if bx0 - 0.20 <= xk_f <= bx1 + 0.20 and by1 <= bot_cy
                        ),
                        default=top_ic_y1,
                    )
                    y_top_xk = max(y_top_xk, top_ic_y1)
                    y_bot_xk = min(
                        (
                            by0
                            for (bx0, by0, bx1, _by1) in b_obs[lyr]
                            if bx0 - 0.20 <= xk_f <= bx1 + 0.20 and by0 >= top_cy
                        ),
                        default=bot_ic_y0,
                    )
                    y_bot_xk = min(y_bot_xk, bot_ic_y0)
                    avail = max(0.0, y_bot_xk - y_top_xk)
                    cap_w = int(math.floor((avail + 1e-6) / pitch_3w))
                    used_mm = 0.0
                    seen_nets_y: Set[int] = set()

                    for nid, mx0, my0, mx1, my1 in horiz_meander_boxes_y[lyr]:
                        if mx0 - 0.15 <= xk_f <= mx1 + 0.15 and my1 > y_top_xk and my0 < y_bot_xk:
                            y_span = min(my1, y_bot_xk) - max(my0, y_top_xk)
                            if y_span > 0.25 and nid not in seen_nets_y:
                                used_mm += min(avail, y_span + pitch_3w)
                                seen_nets_y.add(nid)

                    for s in segs_by_layer[lyr]:
                        if s.net_id not in hs_net_ids or s.net_id in seen_nets_y or id(s) in vert_meander_sids_y[lyr]:
                            continue
                        sx0, sx1 = min(s.start.x, s.end.x), max(s.start.x, s.end.x)
                        if xk_f < sx0 - 1e-6 or xk_f > sx1 + 1e-6 or s.length_mm <= 1e-5:
                            continue
                        tx = abs(s.end.x - s.start.x) / s.length_mm
                        if tx < 0.25:
                            continue
                        dx_s = s.end.x - s.start.x
                        t_p = 0.5 if abs(dx_s) <= 1e-6 else max(0.0, min(1.0, (xk_f - s.start.x) / dx_s))
                        y_cr = s.start.y + t_p * (s.end.y - s.start.y)
                        if y_top_xk <= y_cr <= y_bot_xk:
                            seen_nets_y.add(s.net_id)
                            base_c = (2.5 * w_se) if s.net_id in diff_net_ids else pitch_3w
                            used_mm += base_c / max(tx, 0.65)

                    for v in hs_vias_y:
                        if (
                            y_top_xk < v.pos.y < y_bot_xk
                            and abs(v.pos.x - xk_f) <= 0.5 * v.pad_mm + min_clr
                            and v.net_id not in seen_nets_y
                        ):
                            seen_nets_y.add(v.net_id)
                            used_mm += v.pad_mm + 2.0 * min_clr + 0.5 * w_se

                    used_w = min(cap_w, max(0, int(math.ceil(used_mm / pitch_3w - 1e-6))))
                    free_w = max(0, cap_w - used_w)
                    yt[lyr] = round(y_top_xk, 4)
                    yb[lyr] = round(y_bot_xk, 4)
                    sp_y[lyr] = round(avail, 4)
                    cap_y[lyr] = cap_w
                    used_y[lyr] = used_w
                    free_y[lyr] = free_w

                s_start = min(yb["F.Cu"], max(yt["F.Cu"], yt["B.Cu"]))
                s_end = max(s_start, min(yb["F.Cu"], yb["B.Cu"]))
                g_rung = CorridorGaugeRung(
                    corridor_id=f"{ctrl_ref}<->DRAM_ROW",
                    orientation="V",
                    station_mm=round(xk_f, 4),
                    fcu_span_start_mm=yt["F.Cu"],
                    fcu_span_end_mm=yb["F.Cu"],
                    bcu_span_start_mm=yt["B.Cu"],
                    bcu_span_end_mm=yb["B.Cu"],
                    span_start_mm=round(s_start, 4),
                    span_end_mm=round(s_end, 4),
                    span_fcu_mm=sp_y["F.Cu"],
                    span_bcu_mm=sp_y["B.Cu"],
                    cap_fcu_3w=cap_y["F.Cu"],
                    used_fcu_3w=used_y["F.Cu"],
                    free_fcu_3w=free_y["F.Cu"],
                    cap_bcu_3w=cap_y["B.Cu"],
                    used_bcu_3w=used_y["B.Cu"],
                    free_bcu_3w=free_y["B.Cu"],
                )
                gauges.append(g_rung)
                ctrl_station_spares.append(g_rung.free_total_3w)

    ref_spares = dram_station_spares if dram_station_spares else ctrl_station_spares
    p15_spare = int(math.floor(float(np.percentile(ref_spares, 15)))) if ref_spares else 0
    return tuple(gauges), p15_spare


__all__ = [
    "VERDICT_HIGH_VACANCY",
    "VERDICT_MODERATE_SLACK",
    "VERDICT_BALANCED",
    "VERDICT_CONGESTED",
    "GapRung",
    "CorridorGaugeRung",
    "VacantRegion",
    "CorridorVacancyAnalysis",
    "ChannelHeatmapResult",
    "analyze_board_channel_heatmap",
]
