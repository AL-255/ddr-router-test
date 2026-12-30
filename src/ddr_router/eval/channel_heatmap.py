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
    r"^(?:[A-Za-z0-9]+_)*(?:DDR3?_?|M_|MEM_)?(?:CK|CLK|DQS)\d*(?:_[PNTC]|[PNTC]|[+-])$",
    re.IGNORECASE,
)

VERDICT_HIGH_VACANCY = "HIGH_VACANCY_COMPRESSIBLE"
VERDICT_MODERATE_SLACK = "MODERATE_SLACK"
VERDICT_BALANCED = "BALANCED"
VERDICT_CONGESTED = "CONGESTED_BOTTLENECK"


@dataclass(frozen=True)
class ICClusterDiscovery:
    """Universal connectivity- and geometry-driven IC role and passive/via cluster partition."""

    ctrl_ref: Optional[str]
    dram_refs: Tuple[str, ...]
    ic_crt_bboxes: Dict[str, Tuple[float, float, float, float]]
    cluster_fp_refs: Dict[str, Set[str]]
    fp_to_cluster: Dict[str, str]
    cluster_sup_vias: Dict[str, Tuple[Tuple[float, float, float], ...]]
    hs_net_count_by_ic: Dict[str, int]
    dram_chain_axis: Tuple[float, float] = (1.0, 0.0)

    @property
    def controller_ref(self) -> Optional[str]:
        return self.ctrl_ref

    @property
    def dram_order(self) -> Tuple[str, ...]:
        return self.dram_refs

    @property
    def all_ic_refs(self) -> Tuple[str, ...]:
        if self.ctrl_ref is not None:
            return (self.ctrl_ref, *self.dram_refs)
        return self.dram_refs

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ctrl_ref": self.ctrl_ref,
            "dram_refs": list(self.dram_refs),
            "all_ic_refs": list(self.all_ic_refs),
            "ic_crt_bboxes": dict(self.ic_crt_bboxes),
            "cluster_fp_refs": {k: sorted(v) for k, v in self.cluster_fp_refs.items()},
            "fp_to_cluster": dict(self.fp_to_cluster),
            "cluster_sup_vias": {k: list(v) for k, v in self.cluster_sup_vias.items()},
            "hs_net_count_by_ic": dict(self.hs_net_count_by_ic),
            "dram_chain_axis": self.dram_chain_axis,
        }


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
    num_signal_layers: int = 2
    cap_inner_3w: int = 0
    used_inner_3w: int = 0
    free_inner_3w: int = 0

    @property
    def cap_total_3w(self) -> int:
        return self.cap_fcu_3w + self.cap_bcu_3w + self.cap_inner_3w

    @property
    def used_total_3w(self) -> int:
        return self.used_fcu_3w + self.used_bcu_3w + self.used_inner_3w

    @property
    def free_total_3w(self) -> int:
        return self.free_fcu_3w + self.free_bcu_3w + self.free_inner_3w

    @property
    def free_per_layer_avg_3w(self) -> float:
        return self.free_total_3w / float(max(1, self.num_signal_layers))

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
    signal_layers: Tuple[str, ...] = ("F.Cu", "B.Cu")

    @property
    def num_signal_layers(self) -> int:
        return len(self.signal_layers)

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
            "signal_layers": list(self.signal_layers),
            "num_signal_layers": self.num_signal_layers,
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


_COPPER_LAYER_ORDER: Tuple[str, ...] = (
    "F.Cu",
    "In1.Cu",
    "In2.Cu",
    "In3.Cu",
    "In4.Cu",
    "In5.Cu",
    "In6.Cu",
    "B.Cu",
)
_PRESET_SIGNAL_LAYERS: Dict[str, Tuple[str, ...]] = {
    "JLC02161H-2L": ("F.Cu", "B.Cu"),
    "JLC04161H-3313": ("F.Cu", "B.Cu"),
    "JLC04161H-7628": ("F.Cu", "B.Cu"),
    "JLC06161H-3313": ("F.Cu", "In2.Cu", "In3.Cu", "B.Cu"),
    "JLC08161H-3313": ("F.Cu", "In2.Cu", "In3.Cu", "In5.Cu", "B.Cu"),
}


def _resolve_stackup_params(
    stackup: str,
    w_se_override_mm: Optional[float] = None,
) -> Tuple[str, float, float, float]:
    """Return ``(canonical_stackup, w_se_mm, pitch_3w_mm, min_clearance_mm)``."""
    s = str(stackup or "JLC04161H-3313").strip()
    su = s.upper()
    is_40_80 = "40_80" in s
    if "02161" in su or su.endswith("-2L") or su == "2L":
        canon = "JLC02161H-2L"
        w_se = 0.225 if is_40_80 else 0.150
    elif "08161" in su or "8L" in su:
        canon = "JLC08161H-3313"
        w_se = 0.200 if is_40_80 else 0.135
    elif "06161" in su or "6L" in su:
        canon = "JLC06161H-3313"
        w_se = 0.200 if is_40_80 else 0.135
    elif "7628" in su:
        canon = "JLC04161H-7628"
        w_se = 0.470 if is_40_80 else 0.340
    elif "04161" in su or "3313" in su or not s:
        canon = "JLC04161H-3313"
        w_se = 0.215 if is_40_80 else 0.140
    else:
        canon = s or "CUSTOM"
        w_se = 0.215 if is_40_80 else 0.140

    if w_se_override_mm is not None and float(w_se_override_mm) > 0.0:
        w_se = float(w_se_override_mm)
        if canon not in _PRESET_SIGNAL_LAYERS:
            canon = s or "CUSTOM"
    min_clr = 0.090
    return canon, w_se, round(3.0 * w_se, 6), min_clr


def _detect_active_signal_layers(
    board: BoardModel,
    canon_stackup: str,
) -> Tuple[str, ...]:
    """Detect all active signal layers from ``board.layers`` or stackup preset (2/4/5 layers)."""
    preset_sigs = _PRESET_SIGNAL_LAYERS.get(canon_stackup, ("F.Cu", "B.Cu"))
    board_sigs = tuple(
        lyr
        for lyr in _COPPER_LAYER_ORDER
        if lyr in board.layers and board.layers[lyr].layer_type == "signal"
    )
    if len(preset_sigs) > len(board_sigs):
        return preset_sigs
    if len(board_sigs) >= 2:
        return board_sigs
    return preset_sigs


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

    # Unrouted synthetic/renamed fallback: multi-component non-power/non-support nets from pad connectivity
    if not hs_ids and board.footprints:
        net_fps: Dict[int, Set[str]] = defaultdict(set)
        net_names: Dict[int, str] = {}
        for ref, fp in board.footprints.items():
            for pad in fp.pads:
                if pad.net_id <= 0:
                    continue
                net_fps[pad.net_id].add(ref)
                if pad.net_id not in net_names:
                    net_names[pad.net_id] = (
                        board.nets[pad.net_id].name
                        if pad.net_id in board.nets
                        else (pad.net_name or f"NET_{pad.net_id}")
                    )
        for nid, fps_on_net in net_fps.items():
            if len(fps_on_net) >= 2 and not _RE_SUPPORT_NET.search(net_names.get(nid, "")):
                hs_ids.add(nid)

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


_CTRL_META_TOKENS = ("SOC", "CTRL", "FPGA", "ZYNQ", "KINTEX", "ARTIX", "VIRTEX", "CPU", "MPU", "MCU", "HOST")
_DRAM_META_TOKENS = ("DRAM", "DDR", "SDRAM", "FBGA-96", "FBGA-78", "MICRON", "HYNIX", "SAMSUNG", "MEM", "RAM")


def _point_to_bbox_dist(x: float, y: float, bbox: Tuple[float, float, float, float]) -> float:
    x0, y0, x1, y1 = bbox
    return math.hypot(max(x0 - x, 0.0, x - x1), max(y0 - y, 0.0, y - y1))


def _meta_role_hint(fp: Footprint) -> int:
    """Return +1 if metadata hints controller, -1 if DRAM, 0 if neutral/ambiguous."""
    blob = f"{fp.reference} {fp.value} {fp.library_id}".upper()
    has_ctrl = any(tok in blob for tok in _CTRL_META_TOKENS)
    has_dram = any(tok in blob for tok in _DRAM_META_TOKENS)
    if has_ctrl and not has_dram:
        return 1
    if has_dram and not has_ctrl:
        return -1
    return 0


def _order_dram_chain(
    dram_candidates: Sequence[str],
    *,
    ctrl_ref: Optional[str],
    ic_centers: Dict[str, Tuple[float, float]],
    term_passive_pts: Sequence[Tuple[float, float]],
) -> Tuple[Tuple[str, ...], Tuple[float, float]]:
    """Order DRAMs into a spatial chain via 2D PCA / nearest-neighbor traversal with VTT/controller awareness."""
    refs = list(dram_candidates)
    if not refs:
        return (), (1.0, 0.0)
    if len(refs) == 1:
        return (refs[0],), (1.0, 0.0)

    pts = np.asarray([ic_centers[r] for r in refs], dtype=np.float64)
    mean_pt = np.mean(pts, axis=0)
    centered = pts - mean_pt
    cov = centered.T @ centered
    eigvals, eigvecs = np.linalg.eigh(cov)
    # eigh returns ascending eigenvalues: eigvals[1] >= eigvals[0]
    lam_minor = max(0.0, float(eigvals[0]))
    lam_major = max(0.0, float(eigvals[1]))
    axis_vec = eigvecs[:, 1] if lam_major > 1e-9 else np.array([1.0, 0.0], dtype=np.float64)
    ux, uy = float(axis_vec[0]), float(axis_vec[1])
    norm_u = math.hypot(ux, uy)
    if norm_u > 1e-9:
        ux /= norm_u
        uy /= norm_u
    else:
        ux, uy = 1.0, 0.0

    # Canonicalize axis sign so (+X, then +Y) is positive
    if ux < -1e-6 or (abs(ux) <= 1e-6 and uy < 0.0):
        ux, uy = -ux, -uy

    def _min_term_dist(r: str) -> float:
        if not term_passive_pts:
            return float("inf")
        cx, cy = ic_centers[r]
        return min(math.hypot(cx - tx, cy - ty) for tx, ty in term_passive_pts)

    def _ctrl_dist(r: str) -> float:
        if ctrl_ref is None or ctrl_ref not in ic_centers:
            return float("inf")
        cx, cy = ic_centers[r]
        ccx, ccy = ic_centers[ctrl_ref]
        return math.hypot(cx - ccx, cy - ccy)

    def _prefer_start_endpoint(end_a: str, end_b: str) -> bool:
        """Return True if ``end_a`` should precede ``end_b`` as the chain start."""
        # 1. Fly-by VTT termination passives sit at the FAR END of the DRAM chain
        if term_passive_pts:
            ta = _min_term_dist(end_a)
            tb = _min_term_dist(end_b)
            if abs(ta - tb) > 3.0:
                return ta > tb
        # 2. Asymmetric controller proximity: start at the endpoint closer to controller
        if ctrl_ref is not None and ctrl_ref in ic_centers:
            da = _ctrl_dist(end_a)
            db = _ctrl_dist(end_b)
            if abs(da - db) > 1.0:
                return da < db
        # 3. Canonical spatial tie-break (West->East, then North->South)
        ca = (round(ic_centers[end_a][0], 3), round(ic_centers[end_a][1], 3), end_a)
        cb = (round(ic_centers[end_b][0], 3), round(ic_centers[end_b][1], 3), end_b)
        return ca <= cb

    # Quasi-1D row / column / diagonal chain (includes all 2-DRAM and colinear 4-DRAM layouts)
    if len(refs) == 2 or (lam_major > 1e-6 and (lam_minor / lam_major) <= 0.20):
        projs = {
            r: (ic_centers[r][0] - float(mean_pt[0])) * ux + (ic_centers[r][1] - float(mean_pt[1])) * uy
            for r in refs
        }
        ordered = sorted(refs, key=lambda r: (round(projs[r], 4), ic_centers[r][0], ic_centers[r][1], r))
        if not _prefer_start_endpoint(ordered[0], ordered[-1]):
            ordered.reverse()
            ux, uy = -ux, -uy
        return tuple(ordered), (round(ux, 6), round(uy, 6))

    # True 2D DRAM grid / L-bend: start from DRAM nearest to controller (tie-broken away from VTT
    # termination passives and by canonical coordinates), then greedy 2D nearest-neighbor traversal
    def _grid_start_key(r: str) -> Tuple[float, float, float, float, str]:
        cd = round(_ctrl_dist(r), 2) if (ctrl_ref is not None and ctrl_ref in ic_centers) else 0.0
        td = -round(_min_term_dist(r), 2) if term_passive_pts else 0.0
        return (cd, td, round(ic_centers[r][0], 3), round(ic_centers[r][1], 3), r)

    start_ref = min(refs, key=_grid_start_key)
    ordered = [start_ref]
    remaining: Set[str] = set(refs) - {start_ref}
    while remaining:
        cur = ordered[-1]
        cur_x, cur_y = ic_centers[cur]
        nxt = min(
            remaining,
            key=lambda r: (
                round(math.hypot(ic_centers[r][0] - cur_x, ic_centers[r][1] - cur_y), 4),
                round(_ctrl_dist(r), 3) if (ctrl_ref is not None and ctrl_ref in ic_centers) else 0.0,
                round(ic_centers[r][0], 3),
                round(ic_centers[r][1], 3),
                r,
            ),
        )
        ordered.append(nxt)
        remaining.remove(nxt)

    dx_c = ic_centers[ordered[-1]][0] - ic_centers[ordered[0]][0]
    dy_c = ic_centers[ordered[-1]][1] - ic_centers[ordered[0]][1]
    dn = math.hypot(dx_c, dy_c)
    if dn > 1e-6:
        ux, uy = dx_c / dn, dy_c / dn
    return tuple(ordered), (round(ux, 6), round(uy, 6))


def discover_ic_roles_and_clusters(
    board: BoardModel,
    hs_net_ids: Optional[Set[int]] = None,
    *,
    pitch_3w_mm: Optional[float] = None,
) -> ICClusterDiscovery:
    """Discover controller IC, chain-ordered DRAM ICs, passive clusters, and support vias.

    Uses zero hardcoded designators (no ``"U1"``, ``startswith("U")``, or ``pos.x`` assumptions):
      1. Discovers multi-pin IC packages from BGA lattice / pad count / courtyard & HS connectivity.
      2. Separates controller vs DRAMs from HS-net connectivity hub degree, pad count, courtyard area,
         and BGA ball count (preserving controller-less peer-DRAM synthetic test boards).
      3. Orders DRAMs via 2D PCA / nearest-neighbor traversal with VTT termination & controller awareness.
      4. Clusters passives via electrical-affinity-first binding with courtyard-proximity tie-breaking.
      5. Binds component-tied support/power vias within ``2.5 * pitch_3w``.
    """
    eff_hs_ids = set(hs_net_ids) if hs_net_ids is not None else _classify_signal_and_diff_nets(board)[0]
    eff_pitch_3w = float(pitch_3w_mm) if (pitch_3w_mm is not None and pitch_3w_mm > 0.0) else 0.420
    via_bind_radius_mm = 2.5 * eff_pitch_3w

    fp_courtyards: Dict[str, Optional[Polygon]] = {
        ref: _footprint_courtyard_polygon(fp) for ref, fp in board.footprints.items()
    }
    fp_hs_nets: Dict[str, Set[int]] = {}
    for ref, fp in board.footprints.items():
        fp_hs_nets[ref] = {p.net_id for p in fp.pads if p.net_id > 0 and p.net_id in eff_hs_ids}

    # 1. Discover IC footprints without any reference prefix assumptions
    ic_refs_set: Set[str] = set(board.bgas.keys())
    for ref, fp in board.footprints.items():
        n_pads = len(fp.pads)
        cpoly = fp_courtyards.get(ref)
        c_area = float(cpoly.area) if cpoly is not None else 0.0
        n_hs = len(fp_hs_nets.get(ref, ()))
        if n_pads >= 24 or (n_pads >= 16 and (n_hs >= 6 or c_area >= 20.0 or _meta_role_hint(fp) != 0)):
            ic_refs_set.add(ref)

    if len(ic_refs_set) < 2:
        for ref, fp in board.footprints.items():
            n_pads = len(fp.pads)
            cpoly = fp_courtyards.get(ref)
            c_area = float(cpoly.area) if cpoly is not None else 0.0
            n_hs = len(fp_hs_nets.get(ref, ()))
            if n_pads >= 12 or (n_pads >= 6 and n_hs >= 4 and c_area >= 12.0):
                ic_refs_set.add(ref)

    ic_crt_bboxes: Dict[str, Tuple[float, float, float, float]] = {}
    ic_centers: Dict[str, Tuple[float, float]] = {}
    ic_areas: Dict[str, float] = {}
    for ref in sorted(ic_refs_set):
        fp = board.footprints[ref]
        poly = fp_courtyards.get(ref)
        if poly is not None and not poly.is_empty:
            ic_crt_bboxes[ref] = poly.bounds
            ic_areas[ref] = float(poly.area)
        elif ref in board.bgas:
            bx0, by0, bx1, by1 = board.bgas[ref].bbox
            ic_crt_bboxes[ref] = (bx0, by0, bx1, by1)
            ic_areas[ref] = max(0.0, (bx1 - bx0) * (by1 - by0))
        else:
            ic_crt_bboxes[ref] = (fp.pos.x - 2.0, fp.pos.y - 2.0, fp.pos.x + 2.0, fp.pos.y + 2.0)
            ic_areas[ref] = 16.0
        bx0, by0, bx1, by1 = ic_crt_bboxes[ref]
        ic_centers[ref] = (0.5 * (bx0 + bx1), 0.5 * (by0 + by1))

    hs_net_count_by_ic: Dict[str, int] = {r: len(fp_hs_nets.get(r, ())) for r in ic_crt_bboxes}

    if len(ic_crt_bboxes) < 2:
        only_drams = tuple(sorted(ic_crt_bboxes.keys()))
        cluster_fp_refs_single: Dict[str, Set[str]] = (
            {only_drams[0]: set(board.footprints.keys())} if only_drams else {}
        )
        fp_to_cluster_single: Dict[str, str] = (
            {r: only_drams[0] for r in board.footprints} if only_drams else {}
        )
        return ICClusterDiscovery(
            ctrl_ref=None,
            dram_refs=only_drams,
            ic_crt_bboxes=ic_crt_bboxes,
            cluster_fp_refs=cluster_fp_refs_single,
            fp_to_cluster=fp_to_cluster_single,
            cluster_sup_vias={},
            hs_net_count_by_ic=hs_net_count_by_ic,
            dram_chain_axis=(1.0, 0.0),
        )

    # 2. Compute IC-to-IC HS net hub degree (number of (hs_net, peer_ic) incidences)
    hs_net_to_ics: Dict[int, Set[str]] = defaultdict(set)
    all_net_to_ics: Dict[int, Set[str]] = defaultdict(set)
    for ref in ic_crt_bboxes:
        for pad in board.footprints[ref].pads:
            if pad.net_id > 0:
                all_net_to_ics[pad.net_id].add(ref)
                if pad.net_id in eff_hs_ids:
                    hs_net_to_ics[pad.net_id].add(ref)

    ic_hub_links: Dict[str, int] = {r: 0 for r in ic_crt_bboxes}
    for _nid, touching_ics in hs_net_to_ics.items():
        if len(touching_ics) >= 2:
            for r in touching_ics:
                ic_hub_links[r] += len(touching_ics) - 1

    # Geometric mean distance to all other ICs (tie-breaker if synthetic ICs have identical counts)
    ic_mean_peer_dist: Dict[str, float] = {}
    for r in ic_crt_bboxes:
        cx, cy = ic_centers[r]
        ic_mean_peer_dist[r] = float(
            np.mean([math.hypot(cx - ic_centers[o][0], cy - ic_centers[o][1]) for o in ic_crt_bboxes if o != r])
        )

    def _ctrl_rank_key(r: str) -> Tuple[int, int, int, float, int, int, float]:
        fp = board.footprints[r]
        bga_balls = len(board.bgas[r].ball_grid) if r in board.bgas else 0
        return (
            hs_net_count_by_ic[r],
            ic_hub_links[r],
            len(fp.pads),
            round(ic_areas[r], 2),
            bga_balls,
            _meta_role_hint(fp),
            round(ic_mean_peer_dist[r], 3),
        )

    ctrl_ref: Optional[str]
    raw_drams: List[str]
    if len(ic_crt_bboxes) == 2:
        r0, r1 = sorted(ic_crt_bboxes.keys())
        fp0, fp1 = board.footprints[r0], board.footprints[r1]
        max_area = max(ic_areas[r0], ic_areas[r1], 1.0)
        asymmetric_hs = hs_net_count_by_ic[r0] != hs_net_count_by_ic[r1]
        asymmetric_pads = len(fp0.pads) != len(fp1.pads)
        asymmetric_area = abs(ic_areas[r0] - ic_areas[r1]) > 0.15 * max_area
        hint0, hint1 = _meta_role_hint(fp0), _meta_role_hint(fp1)
        asymmetric_meta = hint0 != hint1
        if asymmetric_hs or asymmetric_pads or asymmetric_area or asymmetric_meta:
            ranked = sorted((r0, r1), key=_ctrl_rank_key, reverse=True)
            ctrl_ref = ranked[0]
            raw_drams = [ranked[1]]
        else:
            # Two identical peer DRAMs with no controller present on the board
            ctrl_ref = None
            raw_drams = [r0, r1]
    else:
        ranked_all = sorted(ic_crt_bboxes.keys(), key=_ctrl_rank_key, reverse=True)
        ctrl_ref = ranked_all[0]
        raw_drams = [r for r in ic_crt_bboxes if r != ctrl_ref]

    # 3. Identify VTT/fly-by termination passives (non-IC footprints touching shared multi-DRAM HS nets)
    dram_set = set(raw_drams)
    shared_dram_hs_nets = {
        nid for nid, t_ics in hs_net_to_ics.items() if len(t_ics & dram_set) >= 2
    }
    term_passive_pts: List[Tuple[float, float]] = []
    if shared_dram_hs_nets:
        for ref, fp in board.footprints.items():
            if ref in ic_crt_bboxes or len(fp.pads) > 10:
                continue
            if any(p.net_id in shared_dram_hs_nets for p in fp.pads):
                term_passive_pts.append((fp.pos.x, fp.pos.y))

    dram_refs, dram_axis = _order_dram_chain(
        raw_drams,
        ctrl_ref=ctrl_ref,
        ic_centers=ic_centers,
        term_passive_pts=term_passive_pts,
    )

    # 4. Electrical-affinity-first passive clustering with courtyard-proximity tie-break
    all_ic_keys = list(ic_crt_bboxes.keys())
    cluster_fp_refs: Dict[str, Set[str]] = {r: {r} for r in all_ic_keys}
    fp_to_cluster: Dict[str, str] = {r: r for r in all_ic_keys}

    # Pre-index non-IC passive adjacency for 1-hop divider/filter networks
    net_to_non_ic_fps: Dict[int, Set[str]] = defaultdict(set)
    for ref, fp in board.footprints.items():
        if ref in ic_crt_bboxes:
            continue
        for pad in fp.pads:
            if pad.net_id > 0 and not _RE_SUPPORT_NET.search(pad.net_name or ""):
                net_to_non_ic_fps[pad.net_id].add(ref)

    def _ic_proximity(fp_obj: Footprint, ic_r: str) -> Tuple[float, float, str]:
        ic_poly = fp_courtyards.get(ic_r)
        fp_poly = fp_courtyards.get(fp_obj.reference)
        if ic_poly is not None and fp_poly is not None:
            d_crt = float(ic_poly.distance(fp_poly))
        elif ic_poly is not None:
            d_crt = float(ic_poly.distance(Point(fp_obj.pos.x, fp_obj.pos.y)))
        else:
            d_crt = _point_to_bbox_dist(fp_obj.pos.x, fp_obj.pos.y, ic_crt_bboxes[ic_r])
        cx, cy = ic_centers[ic_r]
        d_ctr = math.hypot(fp_obj.pos.x - cx, fp_obj.pos.y - cy)
        return (round(d_crt, 4), round(d_ctr, 4), ic_r)

    for ref, fp in board.footprints.items():
        if ref in ic_crt_bboxes:
            continue
        proper_subsets: List[Set[str]] = []
        for pad in fp.pads:
            if pad.net_id <= 0:
                continue
            ic_owners = all_net_to_ics.get(pad.net_id)
            if ic_owners and 0 < len(ic_owners) < len(all_ic_keys):
                proper_subsets.append(set(ic_owners))

        # 1-hop passive bridge check if no direct proper IC subset was found
        if not proper_subsets:
            for pad in fp.pads:
                if pad.net_id <= 0:
                    continue
                for nbr_ref in net_to_non_ic_fps.get(pad.net_id, ()):
                    if nbr_ref == ref:
                        continue
                    for npad in board.footprints[nbr_ref].pads:
                        ic_owners = all_net_to_ics.get(npad.net_id)
                        if ic_owners and 0 < len(ic_owners) < len(all_ic_keys):
                            proper_subsets.append(set(ic_owners))

        candidates = list(all_ic_keys)
        if proper_subsets:
            min_card = min(len(s) for s in proper_subsets)
            aff_ics = sorted({ic for s in proper_subsets if len(s) == min_card for ic in s})
            nearest_any_dist = min(_ic_proximity(fp, ic)[0] for ic in all_ic_keys)
            nearest_aff_dist = min(_ic_proximity(fp, ic)[0] for ic in aff_ics)
            # Respect electrical affinity unless the passive is physically parked far away (> 8 mm
            # further than a directly adjacent IC, e.g. a far-end fly-by termination resistor)
            if nearest_aff_dist <= nearest_any_dist + 8.0:
                candidates = aff_ics

        best_ic = min(candidates, key=lambda ic_r: _ic_proximity(fp, ic_r))
        cluster_fp_refs[best_ic].add(ref)
        fp_to_cluster[ref] = best_ic

    # 5. Bind component-tied fixed support/power vias within 2.5 * pitch_3w of a same-net pad
    sup_pads_by_net: Dict[int, List[Tuple[float, float, str]]] = defaultdict(list)
    for ref, fp in board.footprints.items():
        for pad in fp.pads:
            if pad.net_id not in eff_hs_ids and pad.net_id > 0:
                sup_pads_by_net[pad.net_id].append((pad.pos.x, pad.pos.y, ref))

    raw_sup_vias: Dict[str, List[Tuple[float, float, float]]] = {r: [] for r in all_ic_keys}
    for v in board.vias:
        if v.net_id in eff_hs_ids:
            continue
        same_net_pads = sup_pads_by_net.get(v.net_id, [])
        if not same_net_pads:
            continue
        px, py, best_fp = min(
            same_net_pads,
            key=lambda it: math.hypot(v.pos.x - it[0], v.pos.y - it[1]),
        )
        if math.hypot(v.pos.x - px, v.pos.y - py) <= via_bind_radius_mm:
            owner_ic = fp_to_cluster.get(best_fp)
            if owner_ic is not None:
                raw_sup_vias[owner_ic].append((v.pos.x, v.pos.y, 0.5 * v.pad_mm))

    return ICClusterDiscovery(
        ctrl_ref=ctrl_ref,
        dram_refs=dram_refs,
        ic_crt_bboxes=ic_crt_bboxes,
        cluster_fp_refs=cluster_fp_refs,
        fp_to_cluster=fp_to_cluster,
        cluster_sup_vias={k: tuple(v) for k, v in raw_sup_vias.items()},
        hs_net_count_by_ic=hs_net_count_by_ic,
        dram_chain_axis=dram_axis,
    )


def _identify_ic_clusters(
    board: BoardModel,
    hs_net_ids: Set[int],
    *,
    pitch_3w_mm: float = 0.420,
) -> Tuple[
    Optional[str],
    List[str],
    Dict[str, Tuple[float, float, float, float]],
    Dict[str, Set[str]],
    Dict[str, List[Tuple[float, float, float]]],
]:
    """Backward-compatible tuple unpack wrapper around :func:`discover_ic_roles_and_clusters`."""
    disc = discover_ic_roles_and_clusters(board, hs_net_ids, pitch_3w_mm=pitch_3w_mm)
    return (
        disc.ctrl_ref,
        list(disc.dram_refs),
        dict(disc.ic_crt_bboxes),
        {k: set(v) for k, v in disc.cluster_fp_refs.items()},
        {k: list(v) for k, v in disc.cluster_sup_vias.items()},
    )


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


def _select_corridor_squeeze_axis(
    board: BoardModel,
    group_a_refs: Sequence[str],
    group_b_refs: Sequence[str],
    ic_crt_bboxes: Dict[str, Tuple[float, float, float, float]],
) -> str:
    """Automatically select ``squeeze_axis`` (``"X"`` | ``"Y"``) from courtyard gap & centroid vector."""
    boxes_a = [ic_crt_bboxes[r] for r in group_a_refs]
    boxes_b = [ic_crt_bboxes[r] for r in group_b_refs]
    ax0 = min(b[0] for b in boxes_a)
    ay0 = min(b[1] for b in boxes_a)
    ax1 = max(b[2] for b in boxes_a)
    ay1 = max(b[3] for b in boxes_a)

    bx0 = min(b[0] for b in boxes_b)
    by0 = min(b[1] for b in boxes_b)
    bx1 = max(b[2] for b in boxes_b)
    by1 = max(b[3] for b in boxes_b)

    gap_x = max(bx0 - ax1, ax0 - bx1)
    gap_y = max(by0 - ay1, ay0 - by1)
    if gap_x > 0.0 and gap_y <= 0.0:
        return "X"
    if gap_y > 0.0 and gap_x <= 0.0:
        return "Y"
    if abs(gap_x - gap_y) > 1e-4:
        return "X" if gap_x > gap_y else "Y"

    acx = float(np.mean([board.footprints[r].pos.x for r in group_a_refs]))
    acy = float(np.mean([board.footprints[r].pos.y for r in group_a_refs]))
    bcx = float(np.mean([board.footprints[r].pos.x for r in group_b_refs]))
    bcy = float(np.mean([board.footprints[r].pos.y for r in group_b_refs]))
    return "X" if abs(bcx - acx) >= abs(bcy - acy) else "Y"


def _analyze_corridor_pair(
    board: BoardModel,
    *,
    corridor_id: str,
    group_a_refs: Sequence[str],
    group_a_label: str,
    group_b_refs: Sequence[str],
    group_b_label: str,
    is_ctrl_corridor: bool,
    ctrl_focus_ref: Optional[str] = None,
    ic_crt_bboxes: Dict[str, Tuple[float, float, float, float]],
    cluster_fp_refs: Dict[str, Set[str]],
    cluster_sup_vias: Dict[str, Sequence[Tuple[float, float, float]]],
    segs_by_layer: Dict[str, List[TraceSegment]],
    meander_boxes: Dict[Tuple[int, str], List[Tuple[float, float, float, float, float, float, Set[int]]]],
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
    signal_layers: Tuple[str, ...] = ("F.Cu", "B.Cu"),
) -> Optional[CorridorVacancyAnalysis]:
    """Unified axis-parameterized directional cutline & vacancy solver (``squeeze_axis = "X" | "Y"``)."""
    if not group_a_refs or not group_b_refs:
        return None
    eff_sig_layers = tuple(dict.fromkeys(("F.Cu", "B.Cu", *signal_layers))) if len(signal_layers) < 2 else signal_layers
    n_sig_layers = max(1, len(eff_sig_layers))

    squeeze_axis = _select_corridor_squeeze_axis(board, group_a_refs, group_b_refs, ic_crt_bboxes)
    is_x = squeeze_axis == "X"

    def _to_uv_box(b: Tuple[float, float, float, float]) -> Tuple[float, float, float, float]:
        return (b[0], b[1], b[2], b[3]) if is_x else (b[1], b[0], b[3], b[2])

    def _from_uv_box(u0: float, v0: float, u1: float, v1: float) -> Tuple[float, float, float, float]:
        return (u0, v0, u1, v1) if is_x else (v0, u0, v1, u1)

    def _pt_uv(x: float, y: float) -> Tuple[float, float]:
        return (x, y) if is_x else (y, x)

    mean_u_a = float(
        np.mean([board.footprints[r].pos.x if is_x else board.footprints[r].pos.y for r in group_a_refs])
    )
    mean_u_b = float(
        np.mean([board.footprints[r].pos.x if is_x else board.footprints[r].pos.y for r in group_b_refs])
    )
    if mean_u_a <= mean_u_b:
        lo_refs, hi_refs = list(group_a_refs), list(group_b_refs)
        lo_label, hi_label = group_a_label, group_b_label
        lo_center_u, hi_center_u = mean_u_a, mean_u_b
    else:
        lo_refs, hi_refs = list(group_b_refs), list(group_a_refs)
        lo_label, hi_label = group_b_label, group_a_label
        lo_center_u, hi_center_u = mean_u_b, mean_u_a

    lo_ic_uv = [_to_uv_box(ic_crt_bboxes[r]) for r in lo_refs]
    hi_ic_uv = [_to_uv_box(ic_crt_bboxes[r]) for r in hi_refs]

    lo_ic_u1 = max(b[2] for b in lo_ic_uv)
    hi_ic_u0 = min(b[0] for b in hi_ic_uv)
    v_band_lo = min(min(b[1] for b in lo_ic_uv), min(b[1] for b in hi_ic_uv))
    v_band_hi = max(max(b[3] for b in lo_ic_uv), max(b[3] for b in hi_ic_uv))

    c2c_mm = round(abs(float(hi_center_u - lo_center_u)), 4)
    ic_only_gap = round(max(0.0, float(hi_ic_u0 - lo_ic_u1)), 4)

    lo_items: List[Tuple[float, float, float, float]] = list(lo_ic_uv)
    hi_items: List[Tuple[float, float, float, float]] = list(hi_ic_uv)
    lo_crt_items: List[Tuple[float, float, float, float]] = list(lo_ic_uv)
    hi_crt_items: List[Tuple[float, float, float, float]] = list(hi_ic_uv)

    lo_obs_by_lyr: Dict[str, List[Tuple[float, float, float, float]]] = {
        lyr: list(lo_ic_uv) for lyr in eff_sig_layers
    }
    hi_obs_by_lyr: Dict[str, List[Tuple[float, float, float, float]]] = {
        lyr: list(hi_ic_uv) for lyr in eff_sig_layers
    }

    for r_parent in lo_refs:
        for ref in cluster_fp_refs.get(r_parent, set()):
            if ref in lo_refs:
                continue
            fp_c = board.footprints[ref]
            cpoly = _footprint_courtyard_polygon(fp_c)
            if cpoly is not None:
                bu0, bv0, bu1, bv1 = _to_uv_box(cpoly.bounds)
                in_band = True if is_ctrl_corridor else (bv1 >= v_band_lo - 0.5 and bv0 <= v_band_hi + 0.5)
                if bu1 >= lo_center_u - 0.5 and in_band:
                    uv_b = (bu0, bv0, bu1, bv1)
                    lo_items.append(uv_b)
                    lo_crt_items.append(uv_b)
                    if fp_c.layer in lo_obs_by_lyr:
                        lo_obs_by_lyr[fp_c.layer].append(uv_b)
        for vx, vy, vr in cluster_sup_vias.get(r_parent, ()):
            vu, vv = _pt_uv(vx, vy)
            in_band = True if is_ctrl_corridor else (vv + vr >= v_band_lo - 0.5 and vv - vr <= v_band_hi + 0.5)
            if vu + vr >= lo_center_u - 0.5 and in_band:
                vbox = (vu - vr, vv - vr, vu + vr, vv + vr)
                lo_items.append(vbox)
                for lyr in eff_sig_layers:
                    lo_obs_by_lyr[lyr].append(vbox)

    for r_parent in hi_refs:
        for ref in cluster_fp_refs.get(r_parent, set()):
            if ref in hi_refs:
                continue
            fp_c = board.footprints[ref]
            cpoly = _footprint_courtyard_polygon(fp_c)
            if cpoly is not None:
                bu0, bv0, bu1, bv1 = _to_uv_box(cpoly.bounds)
                in_band = True if is_ctrl_corridor else (bv1 >= v_band_lo - 0.5 and bv0 <= v_band_hi + 0.5)
                if bu0 <= hi_center_u + 0.5 and in_band:
                    uv_b = (bu0, bv0, bu1, bv1)
                    hi_items.append(uv_b)
                    hi_crt_items.append(uv_b)
                    if fp_c.layer in hi_obs_by_lyr:
                        hi_obs_by_lyr[fp_c.layer].append(uv_b)
        for vx, vy, vr in cluster_sup_vias.get(r_parent, ()):
            vu, vv = _pt_uv(vx, vy)
            in_band = True if is_ctrl_corridor else (vv + vr >= v_band_lo - 0.5 and vv - vr <= v_band_hi + 0.5)
            if vu - vr <= hi_center_u + 0.5 and in_band:
                vbox = (vu - vr, vv - vr, vu + vr, vv + vr)
                hi_items.append(vbox)
                for lyr in eff_sig_layers:
                    hi_obs_by_lyr[lyr].append(vbox)

    # Exact pairwise cross-axis overlapping squeeze-axis gap (rigid-body collision distance)
    cluster_gap = ic_only_gap
    for au0, av0, au1, av1 in lo_items:
        for bu0, bv0, bu1, bv1 in hi_items:
            if av1 >= bv0 - 0.25 and bv1 >= av0 - 0.25:
                cluster_gap = min(cluster_gap, max(0.0, bu0 - au1))
    cluster_gap = round(float(cluster_gap), 4)

    crt_gap = ic_only_gap
    for au0, av0, au1, av1 in lo_crt_items:
        for bu0, bv0, bu1, bv1 in hi_crt_items:
            if av1 >= bv0 - 0.25 and bv1 >= av0 - 0.25:
                crt_gap = min(crt_gap, max(0.0, bu0 - au1))
    crt_gap = round(float(crt_gap), 4)

    max_phys_squeeze = round(max(0.0, cluster_gap - 0.50), 4)

    if is_ctrl_corridor:
        corr_u0 = lo_ic_u1
        corr_u1 = max(corr_u0 + 0.40, hi_ic_u0)
        corr_bbox = _from_uv_box(round(corr_u0, 4), round(v_band_lo, 4), round(corr_u1, 4), round(v_band_hi, 4))
        vac_bbox = corr_bbox
    else:
        lo_inner_u = min(
            hi_ic_u0 - 0.40,
            max((it[2] for it in lo_items if it[2] <= hi_center_u), default=lo_ic_u1),
        )
        hi_inner_u = max(
            lo_inner_u + 0.40,
            min((it[0] for it in hi_items if it[0] >= lo_center_u), default=hi_ic_u0),
        )
        corr_u0, corr_u1 = lo_ic_u1, hi_ic_u0
        corr_bbox = _from_uv_box(
            round(lo_inner_u, 4), round(v_band_lo, 4), round(hi_inner_u, 4), round(v_band_hi, 4)
        )
        ic_window_bbox = _from_uv_box(
            round(lo_ic_u1, 4), round(v_band_lo, 4), round(hi_ic_u0, 4), round(v_band_hi, 4)
        )
        vac_bbox = ic_window_bbox if ic_only_gap > cluster_gap else corr_bbox

    f_vac = _window_mean_vacancy_pct(vac_fcu, xs_mm, ys_mm, vac_bbox)
    b_vac = _window_mean_vacancy_pct(vac_bcu, xs_mm, ys_mm, vac_bbox)
    m_vac = _window_mean_vacancy_pct(vac_comb, xs_mm, ys_mm, vac_bbox)
    max_ft = _window_max_free_tracks(free_tracks_comb, routable_any, xs_mm, ys_mm, vac_bbox)

    # Sample perpendicular cutlines v_k across active cross-axis span
    if is_ctrl_corridor and ctrl_focus_ref is not None and ctrl_focus_ref in ic_crt_bboxes:
        ctrl_uv = _to_uv_box(ic_crt_bboxes[ctrl_focus_ref])
        v_lo_cut = ctrl_uv[1] + 0.40
        v_hi_cut = ctrl_uv[3] - 0.40
        cut_step = 0.35
    else:
        v_lo_cut = v_band_lo + 0.40
        v_hi_cut = v_band_hi - 0.40
        cut_step = 0.25

    if v_hi_cut <= v_lo_cut + 0.20:
        cut_vs = np.array([0.5 * (v_band_lo + v_band_hi)], dtype=np.float64)
    else:
        n_cuts = max(9, int(round((v_hi_cut - v_lo_cut) / cut_step)) + 1)
        cut_vs = np.linspace(v_lo_cut, v_hi_cut, n_cuts)

    hs_vias_uv: List[Tuple[int, float, float, float]] = []
    u_via_hi = corr_u1 if is_ctrl_corridor else hi_ic_u0
    for v in board.vias:
        if v.net_id not in hs_net_ids:
            continue
        vu, vv = _pt_uv(v.pos.x, v.pos.y)
        if lo_ic_u1 < vu < u_via_hi and v_band_lo <= vv <= v_band_hi:
            hs_vias_uv.append((v.net_id, vu, vv, v.pad_mm))

    # Separate compressible parallel-chord accordions (chord along u >= 0.85 * chord along v)
    # from lateral perpendicular-trunk meanders (chord along v > chord along u)
    parallel_meander_sids: Dict[str, Set[int]] = {lyr: set() for lyr in eff_sig_layers}
    perp_meander_boxes: Dict[str, List[Tuple[int, float, float, float, float]]] = {
        lyr: [] for lyr in eff_sig_layers
    }
    for (nid, m_lyr), mlist in meander_boxes.items():
        if m_lyr not in parallel_meander_sids or nid not in hs_net_ids:
            continue
        for mx0, my0, mx1, my1, cdx, cdy, sids in mlist:
            mu0, mv0, mu1, mv1 = (mx0, my0, mx1, my1) if is_x else (my0, mx0, my1, mx1)
            cdu, cdv = (cdx, cdy) if is_x else (cdy, cdx)
            if cdu >= 0.85 * cdv:
                parallel_meander_sids[m_lyr].update(sids)
            else:
                perp_meander_boxes[m_lyr].append((nid, mu0, mv0, mu1, mv1))
                parallel_meander_sids[m_lyr].update(sids)

    slacks_f: List[float] = []
    slacks_b: List[float] = []
    slacks_dual: List[float] = []

    for vk in cut_vs:
        vk_f = float(vk)
        if is_ctrl_corridor:
            consumed: Dict[str, float] = {lyr: 0.0 for lyr in eff_sig_layers}
            for lyr in eff_sig_layers:
                used_mm = 0.0
                seen_nets_c: Set[int] = set()

                for nid, mu0, mv0, mu1, mv1 in perp_meander_boxes[lyr]:
                    if mv0 - 0.15 <= vk_f <= mv1 + 0.15 and mu1 > corr_u0 and mu0 < corr_u1:
                        u_span = min(mu1, corr_u1) - max(mu0, corr_u0)
                        if u_span > 0.25 and nid not in seen_nets_c:
                            used_mm += min(cluster_gap, u_span + pitch_3w)
                            seen_nets_c.add(nid)

                for s in segs_by_layer.get(lyr, ()):
                    if s.net_id not in hs_net_ids or s.net_id in seen_nets_c or id(s) in parallel_meander_sids[lyr]:
                        continue
                    su0, sv0 = _pt_uv(s.start.x, s.start.y)
                    su1, sv1 = _pt_uv(s.end.x, s.end.y)
                    if vk_f < min(sv0, sv1) - 1e-6 or vk_f > max(sv0, sv1) + 1e-6:
                        continue
                    L_s = s.length_mm
                    if L_s <= 1e-5:
                        continue
                    tv = abs(sv1 - sv0) / L_s
                    if tv < 0.25:
                        continue
                    dv_signed = sv1 - sv0
                    t_param = 0.5 if abs(dv_signed) <= 1e-6 else max(0.0, min(1.0, (vk_f - sv0) / dv_signed))
                    u_cross = su0 + t_param * (su1 - su0)
                    if u_cross < corr_u0 or u_cross > corr_u1:
                        continue
                    seen_nets_c.add(s.net_id)
                    base_claim = (2.5 * w_se) if s.net_id in diff_net_ids else pitch_3w
                    used_mm += base_claim / max(tv, 0.65)

                if segs_by_layer.get(lyr) or lyr in ("F.Cu", "B.Cu"):
                    for v_nid, _vu, vv, vpad in hs_vias_uv:
                        if abs(vv - vk_f) <= 0.5 * vpad + min_clr and v_nid not in seen_nets_c:
                            seen_nets_c.add(v_nid)
                            used_mm += vpad + 2.0 * min_clr + 0.5 * w_se

                consumed[lyr] = used_mm

            sf = max(0.0, cluster_gap - consumed.get("F.Cu", 0.0))
            sb = max(0.0, cluster_gap - consumed.get("B.Cu", 0.0))
            sd = max(0.0, cluster_gap - sum(consumed[lyr] for lyr in eff_sig_layers) / float(n_sig_layers))
        else:
            lyr_slack: Dict[str, float] = {lyr: 0.0 for lyr in eff_sig_layers}
            for lyr in eff_sig_layers:
                u_lo_vk = max(
                    (
                        bu1
                        for (_bu0, bv0, bu1, bv1) in lo_obs_by_lyr[lyr]
                        if bv0 - 0.20 <= vk_f <= bv1 + 0.20 and bu1 <= hi_center_u
                    ),
                    default=lo_ic_u1,
                )
                u_hi_vk = min(
                    (
                        bu0
                        for (bu0, bv0, _bu1, bv1) in hi_obs_by_lyr[lyr]
                        if bv0 - 0.20 <= vk_f <= bv1 + 0.20 and bu0 >= lo_center_u
                    ),
                    default=hi_ic_u0,
                )
                avail_vk = max(0.0, u_hi_vk - u_lo_vk)
                if avail_vk <= 1e-4:
                    lyr_slack[lyr] = 0.0
                    continue

                used_mm = 0.0
                seen_nets: Set[int] = set()

                for nid, mu0, mv0, mu1, mv1 in perp_meander_boxes[lyr]:
                    if mv0 - 0.15 <= vk_f <= mv1 + 0.15 and mu1 > u_lo_vk and mu0 < u_hi_vk:
                        u_span = min(mu1, u_hi_vk) - max(mu0, u_lo_vk)
                        if u_span > 0.25 and nid not in seen_nets:
                            used_mm += min(avail_vk, u_span + pitch_3w)
                            seen_nets.add(nid)

                for s in segs_by_layer.get(lyr, ()):
                    if s.net_id not in hs_net_ids or s.net_id in seen_nets or id(s) in parallel_meander_sids[lyr]:
                        continue
                    su0, sv0 = _pt_uv(s.start.x, s.start.y)
                    su1, sv1 = _pt_uv(s.end.x, s.end.y)
                    if vk_f < min(sv0, sv1) - 1e-6 or vk_f > max(sv0, sv1) + 1e-6:
                        continue
                    L_s = s.length_mm
                    if L_s <= 1e-5:
                        continue
                    tv = abs(sv1 - sv0) / L_s
                    if tv < 0.25:
                        continue
                    dv_signed = sv1 - sv0
                    t_param = 0.5 if abs(dv_signed) <= 1e-6 else max(0.0, min(1.0, (vk_f - sv0) / dv_signed))
                    u_cross = su0 + t_param * (su1 - su0)
                    if u_cross < u_lo_vk or u_cross > u_hi_vk:
                        continue
                    seen_nets.add(s.net_id)
                    base_claim = (2.5 * w_se) if s.net_id in diff_net_ids else pitch_3w
                    used_mm += base_claim / max(tv, 0.65)

                if segs_by_layer.get(lyr) or lyr in ("F.Cu", "B.Cu"):
                    for v_nid, vu, vv, vpad in hs_vias_uv:
                        if u_lo_vk < vu < u_hi_vk and abs(vv - vk_f) <= 0.5 * vpad + min_clr and v_nid not in seen_nets:
                            seen_nets.add(v_nid)
                            used_mm += vpad + 2.0 * min_clr + 0.5 * w_se

                lyr_slack[lyr] = min(cluster_gap, max(0.0, avail_vk - used_mm))

            sf = lyr_slack.get("F.Cu", 0.0)
            sb = lyr_slack.get("B.Cu", 0.0)
            sd = sum(lyr_slack[lyr] for lyr in eff_sig_layers) / float(n_sig_layers)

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
        corridor_id=corridor_id,
        left_or_top_ref=lo_label,
        right_or_bottom_ref=hi_label,
        squeeze_axis=squeeze_axis,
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
    grid_mm: Optional[float] = None,
    elastic_buffer_mm: Optional[float] = None,
    sigma_mm: Optional[float] = None,
    min_pocket_area_mm2: float = 10.0,
    w_se_mm: Optional[float] = None,
) -> ChannelHeatmapResult:
    """Analyze 3W/5W outer-layer routing channel utilization, vacancy, EDT free tracks, and compaction slack.

    When ``grid_mm``, ``elastic_buffer_mm``, or ``sigma_mm`` are ``None`` (default), they auto-scale
    from ``pitch_3w = 3 * w_se``:
      - ``grid_mm = clamp(0.476 * pitch_3w, 0.15, 0.35)``
      - ``elastic_buffer_mm = 3.81 * pitch_3w``
      - ``sigma_mm = 2.14 * pitch_3w``
      - Delaunay sample step ``= clamp(0.95 * pitch_3w, 0.35, 0.85)`` and NMS radius ``= 3.2 * pitch_3w``
    """
    canon_stackup, w_se, pitch_3w, min_clr = _resolve_stackup_params(stackup, w_se_override_mm=w_se_mm)

    if isinstance(pcb_or_board, BoardModel):
        board = pcb_or_board
    else:
        preset_key = canon_stackup if canon_stackup in _PRESET_SIGNAL_LAYERS else "JLC04161H-3313"
        cfg = build_preset_config(preset_key, "50_100", "fly_by")  # type: ignore[arg-type]
        board = read_kicad_pcb(Path(pcb_or_board), cfg)

    # Auto-detect 2L / 6L / 8L stackup from board.layers when caller left default 4L stackup
    if str(stackup or "JLC04161H-3313").strip() == "JLC04161H-3313" and board.layers:
        cu_cnt = sum(1 for lyr in _COPPER_LAYER_ORDER if lyr in board.layers)
        sig_cnt = sum(
            1
            for lyr in _COPPER_LAYER_ORDER
            if lyr in board.layers and board.layers[lyr].layer_type == "signal"
        )
        inferred_st: Optional[str] = None
        if cu_cnt == 2 and sig_cnt == 2:
            inferred_st = "JLC02161H-2L"
        elif sig_cnt == 4 or cu_cnt == 6:
            inferred_st = "JLC06161H-3313"
        elif sig_cnt >= 5 or cu_cnt >= 8:
            inferred_st = "JLC08161H-3313"
        if inferred_st is not None:
            canon_stackup, w_se, pitch_3w, min_clr = _resolve_stackup_params(
                inferred_st, w_se_override_mm=w_se_mm
            )

    signal_layers = _detect_active_signal_layers(board, canon_stackup)
    eval_layers = tuple(dict.fromkeys(("F.Cu", "B.Cu", *signal_layers)))

    eff_grid_mm = (
        round(min(0.35, max(0.15, 0.476 * pitch_3w)), 3)
        if grid_mm is None
        else max(0.05, float(grid_mm))
    )
    eff_elastic_buffer_mm = (
        round(3.81 * pitch_3w, 3)
        if elastic_buffer_mm is None
        else float(elastic_buffer_mm)
    )
    eff_sigma_mm = (
        round(2.14 * pitch_3w, 3)
        if sigma_mm is None
        else float(sigma_mm)
    )
    grid_mm = eff_grid_mm
    elastic_buffer_mm = eff_elastic_buffer_mm
    sigma_mm = eff_sigma_mm
    delaunay_step_mm = min(0.85, max(0.35, 0.95 * pitch_3w))
    nms_radius_mm = 3.2 * pitch_3w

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
    disc = discover_ic_roles_and_clusters(board, hs_net_ids, pitch_3w_mm=pitch_3w)
    ctrl_ref = disc.ctrl_ref
    dram_refs = list(disc.dram_refs)
    ic_crt_bboxes = disc.ic_crt_bboxes
    cluster_fp_refs = disc.cluster_fp_refs
    cluster_sup_vias = disc.cluster_sup_vias
    bga_or_ic_refs = set(ic_crt_bboxes.keys())

    # Build per-layer obstacle masks (~M_routable,L) across all active signal layers
    pad_buf = min_clr + 0.5 * w_se
    obs_geoms: Dict[str, List[BaseGeometry]] = {lyr: [] for lyr in eval_layers}

    for ref, fp in board.footprints.items():
        if ref in bga_or_ic_refs:
            # Exclude BGA pad-array / dogbone interior across all signal layers
            if ref in board.bgas:
                bx0, by0, bx1, by1 = board.bgas[ref].bbox
                bga_box = box(bx0 - 0.35, by0 - 0.35, bx1 + 0.35, by1 + 0.35)
                for lyr in eval_layers:
                    obs_geoms[lyr].append(bga_box)
            elif fp.pads:
                pxs = [p.pos.x for p in fp.pads]
                pys = [p.pos.y for p in fp.pads]
                bga_box = box(min(pxs) - 0.35, min(pys) - 0.35, max(pxs) + 0.35, max(pys) + 0.35)
                for lyr in eval_layers:
                    obs_geoms[lyr].append(bga_box)
        else:
            # Exclude same-layer SMD passive courtyards (outer layers only)
            cpoly = _footprint_courtyard_polygon(fp, margin_mm=0.18)
            if cpoly is not None and fp.layer in obs_geoms:
                obs_geoms[fp.layer].append(cpoly)

        for pad in fp.pads:
            p_buffered = _pad_polygon(pad, quad_segs=5).buffer(pad_buf, quad_segs=4)
            for lyr in eval_layers:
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
            for lyr in eval_layers:
                obs_geoms[lyr].append(sup_v)

    segs_by_layer: Dict[str, List[TraceSegment]] = {
        lyr: _all_outer_segments(board, lyr) for lyr in eval_layers
    }
    for lyr in eval_layers:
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

    for lyr in eval_layers:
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

        free_mask = ~((~m_rout) | mask_3w | (m_hs_vias if (segs_by_layer[lyr] or lyr in ("F.Cu", "B.Cu")) else np.zeros((ny, nx), dtype=bool)))
        edt_l = distance_transform_edt(free_mask) * grid_mm
        edt_mm[lyr] = edt_l
        free_tracks[lyr] = (2.0 * edt_l) / pitch_3w

    # Combined multi-signal-layer fields weighted across all active signal_layers
    m_sum = np.zeros((ny, nx), dtype=np.float64)
    m_any = np.zeros((ny, nx), dtype=bool)
    u_num_sum = np.zeros((ny, nx), dtype=np.float64)
    v_num_sum = np.zeros((ny, nx), dtype=np.float64)
    free_tracks_combined = np.zeros((ny, nx), dtype=np.float64)
    for lyr in signal_layers:
        m_l = routable[lyr].astype(np.float64)
        m_sum += m_l
        m_any |= routable[lyr]
        u_num_sum += m_l * np.nan_to_num(util[lyr], nan=0.0)
        v_num_sum += m_l * np.nan_to_num(vacancy[lyr], nan=0.0)
        free_tracks_combined += free_tracks[lyr]

    u_comb_raw = np.clip(u_num_sum / np.maximum(m_sum, 1.0), 0.0, 1.25)
    v_comb_raw = np.clip(v_num_sum / np.maximum(m_sum, 1.0), 0.0, 1.0)
    util_combined = np.where(m_any, u_comb_raw, np.nan)
    vacancy_combined = np.where(m_any, v_comb_raw, np.nan)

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
    any_edt_3w = np.logical_or.reduce([edt_mm[lyr] >= pitch_3w for lyr in signal_layers])
    pocket_cand = m_any & (v_comb_raw >= 0.55) & any_edt_3w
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

    # Directional Cutline Corridor Analyses (computed prior to pocket tagging so location tags
    # adapt automatically to arbitrary X/Y orientations, 90/180/270 rotations, and 2x2 grids)
    all_sig_segs = [
        s for lyr in signal_layers for s in segs_by_layer[lyr] if s.net_id in hs_net_ids
    ]
    meander_boxes = _detect_meander_boxes(all_sig_segs)

    inter_dram_list: List[CorridorVacancyAnalysis] = []
    for d_a, d_b in zip(dram_refs[:-1], dram_refs[1:]):
        corr_ab = _analyze_corridor_pair(
            board,
            corridor_id=f"{d_a}<->{d_b}",
            group_a_refs=(d_a,),
            group_a_label=d_a,
            group_b_refs=(d_b,),
            group_b_label=d_b,
            is_ctrl_corridor=False,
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
            signal_layers=signal_layers,
        )
        if corr_ab is not None:
            inter_dram_list.append(corr_ab)

    ctrl_corridor: Optional[CorridorVacancyAnalysis] = None
    if ctrl_ref is not None and dram_refs:
        ctrl_corridor = _analyze_corridor_pair(
            board,
            corridor_id=f"{ctrl_ref}<->DRAM_ROW",
            group_a_refs=(ctrl_ref,),
            group_a_label=ctrl_ref,
            group_b_refs=tuple(dram_refs),
            group_b_label="DRAM_ROW",
            is_ctrl_corridor=True,
            ctrl_focus_ref=ctrl_ref,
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
            signal_layers=signal_layers,
        )

    dram_x_lo = min((ic_crt_bboxes[r][0] for r in dram_refs), default=min_x + 0.25 * bw)
    dram_x_hi = max((ic_crt_bboxes[r][2] for r in dram_refs), default=min_x + 0.75 * bw)
    dram_y_lo = min((ic_crt_bboxes[r][1] for r in dram_refs), default=min_y + 0.15 * bh)
    dram_y_hi = max((ic_crt_bboxes[r][3] for r in dram_refs), default=min_y + 0.45 * bh)

    def _tag_pocket_location(cx_p: float, cy_p: float) -> str:
        for (d_a, d_b), corr in zip(zip(dram_refs[:-1], dram_refs[1:]), inter_dram_list):
            cb0, cb1, cb2, cb3 = corr.bbox_mm
            if corr.squeeze_axis == "X":
                if cb0 - 1.0 <= cx_p <= cb2 + 1.0 and cb1 - 2.0 <= cy_p <= cb3 + 3.0:
                    return f"INTER_DRAM_{d_a}_{d_b}"
            else:
                if cb0 - 2.5 <= cx_p <= cb2 + 2.5 and cb1 - 1.0 <= cy_p <= cb3 + 1.0:
                    return f"INTER_DRAM_{d_a}_{d_b}"
        if ctrl_corridor is not None:
            cb0, cb1, cb2, cb3 = ctrl_corridor.bbox_mm
            if cb0 - 2.0 <= cx_p <= cb2 + 2.0 and cb1 - 0.5 <= cy_p <= cb3 + 0.5:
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
            float(2.0 * np.max(np.maximum.reduce([edt_mm[lyr][cmask] for lyr in signal_layers]))),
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
    for (d_a, d_b), corr in zip(zip(dram_refs[:-1], dram_refs[1:]), inter_dram_list):
        ba = ic_crt_bboxes[d_a]
        bb = ic_crt_bboxes[d_b]
        if corr.squeeze_axis == "X":
            lo_x1 = min(ba[2], bb[2])
            hi_x0 = max(ba[0], bb[0])
            ylo = min(ba[1], bb[1]) - 1.25
            yhi = max(ba[3], bb[3]) + 1.25
            if hi_x0 > lo_x1:
                middle_windows.append((lo_x1 - 0.5, ylo, hi_x0 + 0.5, yhi))
        else:
            lo_y1 = min(ba[3], bb[3])
            hi_y0 = max(ba[1], bb[1])
            xlo = min(ba[0], bb[0]) - 1.25
            xhi = max(ba[2], bb[2]) + 1.25
            if hi_y0 > lo_y1:
                middle_windows.append((xlo, lo_y1 - 0.5, xhi, hi_y0 + 0.5))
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
        sample_step_mm=delaunay_step_mm,
        nms_radius_mm=nms_radius_mm,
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
        sample_step_mm=delaunay_step_mm,
        nms_radius_mm=nms_radius_mm,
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
        signal_layers=signal_layers,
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
        signal_layers=signal_layers,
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
    sample_step_mm: Optional[float] = None,
    nms_radius_mm: Optional[float] = None,
) -> Tuple[
    Tuple[GapRung, ...],
    Tuple[GapRung, ...],
    Tuple[Tuple[Tuple[float, float], Tuple[float, float]], ...],
]:
    """Extract Delaunay antiparallel-normal perpendicular 3W gap rungs and medial-axis spines."""
    eff_sample_step = (
        min(0.85, max(0.35, 0.95 * pitch_3w))
        if sample_step_mm is None
        else float(sample_step_mm)
    )
    eff_nms_radius = (
        3.2 * pitch_3w
        if nms_radius_mm is None
        else float(nms_radius_mm)
    )
    sample_step_mm = eff_sample_step
    nms_radius_mm = eff_nms_radius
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

    max_chord_mm = max(22.0, 25.0 * pitch_3w)
    len_ok = (chord >= 2.0 * w_se - 1e-4) & (chord <= max_chord_mm)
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


def _compute_single_corridor_gauges(
    board: BoardModel,
    *,
    corridor_id: str,
    group_a_refs: Sequence[str],
    group_b_refs: Sequence[str],
    is_ctrl_corridor: bool,
    ctrl_focus_ref: Optional[str],
    ic_crt_bboxes: Dict[str, Tuple[float, float, float, float]],
    cluster_fp_refs: Dict[str, Set[str]],
    cluster_sup_vias: Dict[str, Sequence[Tuple[float, float, float]]],
    segs_by_layer: Dict[str, List[TraceSegment]],
    meander_boxes: Dict[Tuple[int, str], List[Tuple[float, float, float, float, float, float, Set[int]]]],
    hs_net_ids: Set[int],
    diff_net_ids: Set[int],
    w_se: float,
    pitch_3w: float,
    min_clr: float,
    signal_layers: Tuple[str, ...] = ("F.Cu", "B.Cu"),
) -> Tuple[List[CorridorGaugeRung], List[int]]:
    """Unified axis-parameterized macro inter-IC perpendicular capacity gauge ladder solver."""
    if not group_a_refs or not group_b_refs:
        return [], []
    eff_sig_layers = tuple(dict.fromkeys(("F.Cu", "B.Cu", *signal_layers))) if len(signal_layers) < 2 else signal_layers
    inner_sig_layers = tuple(lyr for lyr in eff_sig_layers if lyr not in ("F.Cu", "B.Cu"))

    squeeze_axis = _select_corridor_squeeze_axis(board, group_a_refs, group_b_refs, ic_crt_bboxes)
    is_x = squeeze_axis == "X"
    orientation = "H" if is_x else "V"

    def _to_uv_box(b: Tuple[float, float, float, float]) -> Tuple[float, float, float, float]:
        return (b[0], b[1], b[2], b[3]) if is_x else (b[1], b[0], b[3], b[2])

    def _pt_uv(x: float, y: float) -> Tuple[float, float]:
        return (x, y) if is_x else (y, x)

    mean_u_a = float(
        np.mean([board.footprints[r].pos.x if is_x else board.footprints[r].pos.y for r in group_a_refs])
    )
    mean_u_b = float(
        np.mean([board.footprints[r].pos.x if is_x else board.footprints[r].pos.y for r in group_b_refs])
    )
    if mean_u_a <= mean_u_b:
        lo_refs, hi_refs = list(group_a_refs), list(group_b_refs)
        lo_center_u, hi_center_u = mean_u_a, mean_u_b
    else:
        lo_refs, hi_refs = list(group_b_refs), list(group_a_refs)
        lo_center_u, hi_center_u = mean_u_b, mean_u_a

    lo_ic_uv = [_to_uv_box(ic_crt_bboxes[r]) for r in lo_refs]
    hi_ic_uv = [_to_uv_box(ic_crt_bboxes[r]) for r in hi_refs]
    lo_ic_u1 = max(b[2] for b in lo_ic_uv)
    hi_ic_u0 = min(b[0] for b in hi_ic_uv)
    min_gap_req = 0.40 if is_ctrl_corridor else 0.30
    if hi_ic_u0 <= lo_ic_u1 + min_gap_req:
        return [], []

    v_band_lo = min(min(b[1] for b in lo_ic_uv), min(b[1] for b in hi_ic_uv))
    v_band_hi = max(max(b[3] for b in lo_ic_uv), max(b[3] for b in hi_ic_uv))

    if is_ctrl_corridor and ctrl_focus_ref is not None and ctrl_focus_ref in ic_crt_bboxes:
        ctrl_uv = _to_uv_box(ic_crt_bboxes[ctrl_focus_ref])
        st_lo, st_hi = ctrl_uv[1], ctrl_uv[3]
        n_stations = 7
        pad_narrow = 0.30
    else:
        st_lo, st_hi = v_band_lo, v_band_hi
        n_stations = 6
        pad_narrow = 0.25

    if st_hi - st_lo > 2.40:
        stations_v = np.linspace(st_lo + 1.0, st_hi - 1.0, n_stations)
    else:
        stations_v = np.linspace(st_lo + pad_narrow, st_hi - pad_narrow, n_stations)

    lo_obs: Dict[str, List[Tuple[float, float, float, float]]] = {
        lyr: list(lo_ic_uv) for lyr in eff_sig_layers
    }
    hi_obs: Dict[str, List[Tuple[float, float, float, float]]] = {
        lyr: list(hi_ic_uv) for lyr in eff_sig_layers
    }

    for r_p in lo_refs:
        for ref in cluster_fp_refs.get(r_p, set()):
            if ref in lo_refs:
                continue
            fp_c = board.footprints[ref]
            cpoly = _footprint_courtyard_polygon(fp_c)
            if cpoly is not None and fp_c.layer in lo_obs:
                bu0, bv0, bu1, bv1 = _to_uv_box(cpoly.bounds)
                in_band = True if is_ctrl_corridor else (bv1 >= v_band_lo - 0.5 and bv0 <= v_band_hi + 0.5)
                if bu1 >= lo_center_u - 0.5 and in_band:
                    lo_obs[fp_c.layer].append((bu0, bv0, bu1, bv1))
        for vx, vy, vr in cluster_sup_vias.get(r_p, ()):
            vu, vv = _pt_uv(vx, vy)
            in_band = True if is_ctrl_corridor else (vv + vr >= v_band_lo - 0.5 and vv - vr <= v_band_hi + 0.5)
            if vu + vr >= lo_center_u - 0.5 and in_band:
                vbox = (vu - vr, vv - vr, vu + vr, vv + vr)
                for lyr in eff_sig_layers:
                    lo_obs[lyr].append(vbox)

    for r_p in hi_refs:
        for ref in cluster_fp_refs.get(r_p, set()):
            if ref in hi_refs:
                continue
            fp_c = board.footprints[ref]
            cpoly = _footprint_courtyard_polygon(fp_c)
            if cpoly is not None and fp_c.layer in hi_obs:
                bu0, bv0, bu1, bv1 = _to_uv_box(cpoly.bounds)
                in_band = True if is_ctrl_corridor else (bv1 >= v_band_lo - 0.5 and bv0 <= v_band_hi + 0.5)
                if bu0 <= hi_center_u + 0.5 and in_band:
                    hi_obs[fp_c.layer].append((bu0, bv0, bu1, bv1))
        for vx, vy, vr in cluster_sup_vias.get(r_p, ()):
            vu, vv = _pt_uv(vx, vy)
            in_band = True if is_ctrl_corridor else (vv + vr >= v_band_lo - 0.5 and vv - vr <= v_band_hi + 0.5)
            if vu - vr <= hi_center_u + 0.5 and in_band:
                vbox = (vu - vr, vv - vr, vu + vr, vv + vr)
                for lyr in eff_sig_layers:
                    hi_obs[lyr].append(vbox)

    v_via_lo = (st_lo - 1.0) if is_ctrl_corridor else v_band_lo
    v_via_hi = (st_hi + 1.0) if is_ctrl_corridor else v_band_hi
    hs_vias_uv: List[Tuple[int, float, float, float]] = []
    for v in board.vias:
        if v.net_id not in hs_net_ids:
            continue
        vu, vv = _pt_uv(v.pos.x, v.pos.y)
        if lo_ic_u1 < vu < hi_ic_u0 and v_via_lo <= vv <= v_via_hi:
            hs_vias_uv.append((v.net_id, vu, vv, v.pad_mm))

    parallel_meander_sids: Dict[str, Set[int]] = {lyr: set() for lyr in eff_sig_layers}
    perp_meander_boxes: Dict[str, List[Tuple[int, float, float, float, float]]] = {
        lyr: [] for lyr in eff_sig_layers
    }
    for (nid, m_lyr), mlist in meander_boxes.items():
        if m_lyr not in parallel_meander_sids or nid not in hs_net_ids:
            continue
        for mx0, my0, mx1, my1, cdx, cdy, sids in mlist:
            mu0, mv0, mu1, mv1 = (mx0, my0, mx1, my1) if is_x else (my0, mx0, my1, mx1)
            cdu, cdv = (cdx, cdy) if is_x else (cdy, cdx)
            if cdu >= 0.85 * cdv:
                parallel_meander_sids[m_lyr].update(sids)
            else:
                perp_meander_boxes[m_lyr].append((nid, mu0, mv0, mu1, mv1))
                parallel_meander_sids[m_lyr].update(sids)

    corridor_gauges: List[CorridorGaugeRung] = []
    station_spares: List[int] = []

    for vk in stations_v:
        vk_f = float(vk)
        ul: Dict[str, float] = {}
        uh: Dict[str, float] = {}
        sp: Dict[str, float] = {}
        cap_d: Dict[str, int] = {}
        used_d: Dict[str, int] = {}
        free_d: Dict[str, int] = {}

        for lyr in eff_sig_layers:
            u_lo_vk = max(
                (
                    bu1
                    for (_bu0, bv0, bu1, bv1) in lo_obs[lyr]
                    if bv0 - 0.20 <= vk_f <= bv1 + 0.20 and bu1 <= hi_center_u
                ),
                default=lo_ic_u1,
            )
            u_hi_vk = min(
                (
                    bu0
                    for (bu0, bv0, _bu1, bv1) in hi_obs[lyr]
                    if bv0 - 0.20 <= vk_f <= bv1 + 0.20 and bu0 >= lo_center_u
                ),
                default=hi_ic_u0,
            )
            if is_ctrl_corridor:
                u_lo_vk = max(u_lo_vk, lo_ic_u1)
                u_hi_vk = min(u_hi_vk, hi_ic_u0)

            avail = max(0.0, u_hi_vk - u_lo_vk)
            cap_w = int(math.floor((avail + 1e-6) / pitch_3w))
            used_mm = 0.0
            seen_nets: Set[int] = set()

            for nid, mu0, mv0, mu1, mv1 in perp_meander_boxes[lyr]:
                if mv0 - 0.15 <= vk_f <= mv1 + 0.15 and mu1 > u_lo_vk and mu0 < u_hi_vk:
                    u_span = min(mu1, u_hi_vk) - max(mu0, u_lo_vk)
                    if u_span > 0.25 and nid not in seen_nets:
                        used_mm += min(avail, u_span + pitch_3w)
                        seen_nets.add(nid)

            for s in segs_by_layer.get(lyr, ()):
                if s.net_id not in hs_net_ids or s.net_id in seen_nets or id(s) in parallel_meander_sids[lyr]:
                    continue
                su0, sv0 = _pt_uv(s.start.x, s.start.y)
                su1, sv1 = _pt_uv(s.end.x, s.end.y)
                if vk_f < min(sv0, sv1) - 1e-6 or vk_f > max(sv0, sv1) + 1e-6 or s.length_mm <= 1e-5:
                    continue
                tv = abs(sv1 - sv0) / s.length_mm
                if tv < 0.25:
                    continue
                dv_s = sv1 - sv0
                t_p = 0.5 if abs(dv_s) <= 1e-6 else max(0.0, min(1.0, (vk_f - sv0) / dv_s))
                u_cr = su0 + t_p * (su1 - su0)
                if u_lo_vk <= u_cr <= u_hi_vk:
                    seen_nets.add(s.net_id)
                    base_c = (2.5 * w_se) if s.net_id in diff_net_ids else pitch_3w
                    used_mm += base_c / max(tv, 0.65)

            if segs_by_layer.get(lyr) or lyr in ("F.Cu", "B.Cu"):
                for v_nid, vu, vv, vpad in hs_vias_uv:
                    if u_lo_vk < vu < u_hi_vk and abs(vv - vk_f) <= 0.5 * vpad + min_clr and v_nid not in seen_nets:
                        seen_nets.add(v_nid)
                        used_mm += vpad + 2.0 * min_clr + 0.5 * w_se

            used_w = min(cap_w, max(0, int(math.ceil(used_mm / pitch_3w - 1e-6))))
            free_w = max(0, cap_w - used_w)
            ul[lyr] = round(u_lo_vk, 4)
            uh[lyr] = round(u_hi_vk, 4)
            sp[lyr] = round(avail, 4)
            cap_d[lyr] = cap_w
            used_d[lyr] = used_w
            free_d[lyr] = free_w

        s_start = min(uh["F.Cu"], max(ul["F.Cu"], ul["B.Cu"]))
        s_end = max(s_start, min(uh["F.Cu"], uh["B.Cu"]))
        cap_inner = sum(cap_d[ilyr] for ilyr in inner_sig_layers)
        used_inner = sum(used_d[ilyr] for ilyr in inner_sig_layers)
        free_inner = sum(free_d[ilyr] for ilyr in inner_sig_layers)
        g_rung = CorridorGaugeRung(
            corridor_id=corridor_id,
            orientation=orientation,
            station_mm=round(vk_f, 4),
            fcu_span_start_mm=ul["F.Cu"],
            fcu_span_end_mm=uh["F.Cu"],
            bcu_span_start_mm=ul["B.Cu"],
            bcu_span_end_mm=uh["B.Cu"],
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
            num_signal_layers=len(eff_sig_layers),
            cap_inner_3w=cap_inner,
            used_inner_3w=used_inner,
            free_inner_3w=free_inner,
        )
        corridor_gauges.append(g_rung)
        station_spares.append(g_rung.free_total_3w)

    return corridor_gauges, station_spares


def _compute_corridor_gauge_rungs(
    board: BoardModel,
    *,
    ctrl_ref: Optional[str],
    dram_refs: Sequence[str],
    ic_crt_bboxes: Dict[str, Tuple[float, float, float, float]],
    cluster_fp_refs: Dict[str, Set[str]],
    cluster_sup_vias: Dict[str, Sequence[Tuple[float, float, float]]],
    segs_by_layer: Dict[str, List[TraceSegment]],
    meander_boxes: Dict[Tuple[int, str], List[Tuple[float, float, float, float, float, float, Set[int]]]],
    hs_net_ids: Set[int],
    diff_net_ids: Set[int],
    w_se: float,
    pitch_3w: float,
    min_clr: float,
    signal_layers: Tuple[str, ...] = ("F.Cu", "B.Cu"),
) -> Tuple[Tuple[CorridorGaugeRung, ...], int]:
    """Build auto-oriented perpendicular (H/V) inter-DRAM and ctrl-to-DRAM capacity ladders."""
    gauges: List[CorridorGaugeRung] = []
    dram_station_spares: List[int] = []

    for d_a, d_b in zip(dram_refs[:-1], dram_refs[1:]):
        g_ab, sp_ab = _compute_single_corridor_gauges(
            board,
            corridor_id=f"{d_a}<->{d_b}",
            group_a_refs=(d_a,),
            group_b_refs=(d_b,),
            is_ctrl_corridor=False,
            ctrl_focus_ref=None,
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
            signal_layers=signal_layers,
        )
        gauges.extend(g_ab)
        dram_station_spares.extend(sp_ab)

    ctrl_station_spares: List[int] = []
    if ctrl_ref is not None and dram_refs:
        g_ctrl, sp_ctrl = _compute_single_corridor_gauges(
            board,
            corridor_id=f"{ctrl_ref}<->DRAM_ROW",
            group_a_refs=(ctrl_ref,),
            group_b_refs=tuple(dram_refs),
            is_ctrl_corridor=True,
            ctrl_focus_ref=ctrl_ref,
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
            signal_layers=signal_layers,
        )
        gauges.extend(g_ctrl)
        ctrl_station_spares.extend(sp_ctrl)

    ref_spares = dram_station_spares if dram_station_spares else ctrl_station_spares
    p15_spare = int(math.floor(float(np.percentile(ref_spares, 15)))) if ref_spares else 0
    return tuple(gauges), p15_spare


__all__ = [
    "VERDICT_HIGH_VACANCY",
    "VERDICT_MODERATE_SLACK",
    "VERDICT_BALANCED",
    "VERDICT_CONGESTED",
    "ICClusterDiscovery",
    "discover_ic_roles_and_clusters",
    "GapRung",
    "CorridorGaugeRung",
    "VacantRegion",
    "CorridorVacancyAnalysis",
    "ChannelHeatmapResult",
    "analyze_board_channel_heatmap",
]
