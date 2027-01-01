"""Whole-routing-area outlines (AABB, convex hull, concave alpha-shape) and copper density metrics.

Extracts exact routed high-speed DDR copper geometry (segments as buffered width capsules,
arcs, vias as circles, and active DDR pads across F.Cu/B.Cu/In1.Cu/In2.Cu) across Zynq-7020
(71 HS nets), Kintex-7 (115 HS nets), baseline_codex, and legacy_v1 naming conventions.

Metric direction conventions:
  - ``routing_board_utilization_pct``: 100 * alpha_area / board_area (higher = more of PCB used).
  - ``routing_compactness_vs_components_pct``: 100 * alpha_area / component_hull_area
    (**LOWER is tighter** — routing hugs components closely instead of sprawling outward).
  - ``wirelength_per_alpha_area_mm_per_mm2``: total_hs_wirelength / alpha_area (higher = denser packing).
  - ``octile_detour_ratio``: total_hs_wirelength / octile_MST_lower_bound (**LOWER is cleaner**, 1.0 = optimal).
  - ``routing_density_score_100``: 0..100 composite score (**HIGHER is better**), weighting:
      * 40% Tight routing hug vs component convex hull (lower ``alpha_area / comp_hull_area``)
      * 40% Low octile detour ratio (lower ``wirelength / octile_mst_lower_bound``)
      * 20% Wirelength packing density per alpha area (higher ``wirelength / alpha_area``)

Note on alpha-outline margin:
  Following the morphological closing ``union.buffer(+2.5, quad_segs=4).buffer(-2.0, quad_segs=4)``,
  the concave alpha-outline retains a +0.5 mm outward halo around routed HS copper so adjacent
  trace channels merge cleanly into a smooth, single-piece whole-routing-area envelope. As a
  result, on already very tight layouts ``routing_alpha_area_mm2`` can slightly exceed the bare
  ``routing_hull_area_mm2``.
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

from shapely import affinity
from shapely.geometry import LineString, MultiPolygon, Point, Polygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

from ..config.presets import build_preset_config
from ..io.kicad_reader import read_kicad_pcb
from ..model.board import BoardModel, Pad
from ..model.netlist import SignalClass
from .types import (
    BoardSpec,
    OutlinePolygon,
    PlacementDensityMetrics,
    RoutingDensityMetrics,
)

# Copper layers included in high-speed DDR routing geometry extraction (2L/4L/6L/8L).
HS_COPPER_LAYERS: Tuple[str, ...] = (
    "F.Cu",
    "In1.Cu",
    "In2.Cu",
    "In3.Cu",
    "In4.Cu",
    "In5.Cu",
    "In6.Cu",
    "B.Cu",
)
OUTER_LAYERS: Tuple[str, ...] = ("F.Cu", "B.Cu")
INNER_LAYERS: Tuple[str, ...] = (
    "In1.Cu",
    "In2.Cu",
    "In3.Cu",
    "In4.Cu",
    "In5.Cu",
    "In6.Cu",
)

# Morphological alpha-outline parameters (closing +2.5 mm, eroding -2.0 mm => +0.5 mm halo).
ALPHA_DILATE_MM: float = 2.5
ALPHA_ERODE_MM: float = 2.0
ALPHA_QUAD_SEGS: int = 4
SIMPLIFY_TOL_MM: float = 0.05

# Scoring anchors (documented explicitly for transparency and reproducibility).
_COMPACTNESS_BEST_RATIO: float = 0.55   # alpha_area / comp_hull_area -> 100 pts
_COMPACTNESS_WORST_RATIO: float = 1.60  # alpha_area / comp_hull_area -> 0 pts
_DETOUR_BEST_RATIO: float = 1.10        # wirelength / octile_mst_lb -> 100 pts
_DETOUR_WORST_RATIO: float = 2.20       # wirelength / octile_mst_lb -> 0 pts
_DENSITY_WORST_MM_PER_MM2: float = 1.00 # wirelength / alpha_area -> 0 pts
_DENSITY_BEST_MM_PER_MM2: float = 2.80  # wirelength / alpha_area -> 100 pts

# Fallback regex for HS DDR net names across Zynq-7020, Kintex-7, baseline_codex, and legacy_v1.
_RE_EXCLUDE_NON_HS = re.compile(
    r"(?:^|_)(?:GND|VSS|VSSQ|VDD|VDDQ|VCC|VTT|VREF|VRN|VRP|ZQ|PWR|DGND|AGND)(?:$|_|\d)",
    re.IGNORECASE,
)
_RE_HS_DDR_FALLBACK = re.compile(
    r"^(?:DDR3?_?|M_)?"
    r"(?:"
    r"DQ\d{1,2}|DM\d|DQS\d(?:_[PNTC]|[PNTC])?|"
    r"CK(?:0)?(?:_[PNTC]|[PNTC])?|CLK(?:0)?(?:_[PNTC]|[PNTC])?|"
    r"A\d{1,2}|ADDR\d{1,2}|BA\d|BG\d|"
    r"RAS(?:_?[BN]|#)?|CAS(?:_?[BN]|#)?|WE(?:_?[BN]|#)?|"
    r"CS\d*(?:_?[BN]|#)?|CKE\d*|ODT\d*|"
    r"RESET(?:_?[BN]|#)?|DRST(?:_?[BN]|#)?|RST(?:_?[BN]|#)?|"
    r"ACT(?:_?[BN]|#)?|PAR(?:ITY)?"
    r")$",
    re.IGNORECASE,
)


def _clamp(val: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return max(lo, min(hi, float(val)))


def _octile_distance(p0: Tuple[float, float], p1: Tuple[float, float]) -> float:
    """Exact 8-direction (0/45/90 deg) octile distance in mm."""
    dx = abs(p1[0] - p0[0])
    dy = abs(p1[1] - p0[1])
    hi = max(dx, dy)
    lo = min(dx, dy)
    return hi + (math.sqrt(2.0) - 1.0) * lo


def extract_hs_net_ids(board: BoardModel) -> Set[int]:
    """Return all high-speed DDR net IDs using classifier + naming-convention fallback.

    Accurately handles Zynq-7020 (71 HS nets), Kintex-7 (115 HS nets), baseline_codex,
    and legacy_v1 naming styles while excluding power, ground, VTT, VREF, VRN/VRP, and ZQ.
    """
    hs_ids: Set[int] = set(board.ddr_groups.all_ddr_net_ids)
    if board.ddr_groups.explicit_source:
        return hs_ids
    for nid, info in board.nets.items():
        if nid <= 0 or nid in hs_ids:
            continue
        spec = board.ddr_groups.specs_by_id.get(nid)
        if spec is not None and spec.signal_class != SignalClass.OTHER:
            continue
        leaf = info.name.split("/")[-1].strip()
        if not leaf or _RE_EXCLUDE_NON_HS.search(leaf):
            continue
        if _RE_HS_DDR_FALLBACK.match(leaf):
            hs_ids.add(nid)
    return hs_ids


def _pad_to_polygon(pad: Pad, fp_rot_deg: float = 0.0, quad_segs: int = 4) -> BaseGeometry:
    """Return a world-space Shapely polygon for ``pad``, preserving non-square rotation."""
    rx = pad.size_mm[0] / 2.0
    ry = pad.size_mm[1] / 2.0
    if rx <= 0.0 and ry <= 0.0:
        return Point(pad.pos.x, pad.pos.y)
    if pad.shape == "circle" or abs(rx - ry) < 1e-6:
        return Point(pad.pos.x, pad.pos.y).buffer(max(rx, ry), quad_segs=quad_segs)
    poly = Polygon(
        [
            (pad.pos.x - rx, pad.pos.y - ry),
            (pad.pos.x + rx, pad.pos.y - ry),
            (pad.pos.x + rx, pad.pos.y + ry),
            (pad.pos.x - rx, pad.pos.y + ry),
        ]
    )
    total_rot = (fp_rot_deg + pad.rotation_deg) % 360.0
    if abs(total_rot) > 1e-4:
        # KiCad Y-down frame: CCW-positive screen rotation corresponds to negative math angle.
        poly = affinity.rotate(poly, -total_rot, origin=(pad.pos.x, pad.pos.y))
    return poly


def _pad_copper_layers(pad: Pad) -> Set[str]:
    """Resolve effective copper layers touched by ``pad``."""
    raw = set(pad.layers)
    if "*.Cu" in raw:
        return set(HS_COPPER_LAYERS)
    return raw & set(HS_COPPER_LAYERS)


def _extract_polygons(geom: BaseGeometry) -> List[Polygon]:
    """Extract positive-area Polygon components sorted largest-first."""
    if geom.is_empty:
        return []
    if not geom.is_valid:
        geom = geom.buffer(0)
    polys: List[Polygon] = []
    if isinstance(geom, Polygon):
        if geom.area > 1e-9:
            polys.append(geom)
    elif isinstance(geom, MultiPolygon):
        for p in geom.geoms:
            if p.area > 1e-9:
                polys.append(p)
    elif hasattr(geom, "geoms"):
        for g in geom.geoms:
            polys.extend(_extract_polygons(g))
    polys.sort(key=lambda p: p.area, reverse=True)
    return polys


def compute_outline_polygon(
    geom: BaseGeometry,
    kind: str,
    *,
    simplify_tol_mm: float = SIMPLIFY_TOL_MM,
) -> OutlinePolygon:
    """Convert a Shapely Polygon/MultiPolygon into a frozen ``OutlinePolygon`` summary.

    Handles ``MultiPolygon`` gracefully by sorting components largest-first, summing area
    (net of any interior holes) and exterior perimeter, reporting overall bounding-box
    width/height, and storing simplified closed exterior rings for visualization.
    """
    polys = _extract_polygons(geom)
    if not polys:
        return OutlinePolygon(
            kind=kind,
            area_mm2=0.0,
            perimeter_mm=0.0,
            vertex_count=0,
            width_mm=0.0,
            height_mm=0.0,
            component_count=0,
            rings=(),
        )

    area_mm2 = sum(float(p.area) for p in polys)
    perimeter_mm = sum(float(p.exterior.length) for p in polys)
    min_x, min_y, max_x, max_y = geom.bounds
    width_mm = float(max_x - min_x)
    height_mm = float(max_y - min_y)

    rings: List[Tuple[Tuple[float, float], ...]] = []
    vertex_count = 0
    for poly in polys:
        target = poly
        if simplify_tol_mm > 0.0:
            simp = poly.simplify(simplify_tol_mm, preserve_topology=True)
            if isinstance(simp, Polygon) and simp.is_valid and len(simp.exterior.coords) >= 4:
                target = simp
        coords = tuple(
            (round(float(x), 3), round(float(y), 3))
            for x, y in target.exterior.coords
        )
        if coords and coords[0] != coords[-1]:
            coords = coords + (coords[0],)
        if len(coords) >= 4:
            rings.append(coords)
            vertex_count += len(coords) - 1

    return OutlinePolygon(
        kind=kind,
        area_mm2=round(area_mm2, 4),
        perimeter_mm=round(perimeter_mm, 4),
        vertex_count=vertex_count,
        width_mm=round(width_mm, 4),
        height_mm=round(height_mm, 4),
        component_count=len(polys),
        rings=tuple(rings),
    )


def _compute_component_hull_area(board: BoardModel, board_area_mm2: float) -> float:
    """Compute convex-hull area (mm^2) of all footprint courtyards on ``board``."""
    courtyards: List[BaseGeometry] = []
    for fp in board.footprints.values():
        if fp.courtyard is not None and not fp.courtyard.is_empty and fp.courtyard.area > 0.0:
            courtyards.append(fp.courtyard)
    if courtyards:
        hull = unary_union(courtyards).convex_hull
        if hull.area > 0.0:
            return float(hull.area)
    return board_area_mm2


def _cluster_octile_distance(
    cluster_a: Sequence[Tuple[float, float]],
    cluster_b: Sequence[Tuple[float, float]],
) -> float:
    """Minimum octile distance between two footprint pad clusters on the same net."""
    best = float("inf")
    for pa in cluster_a:
        for pb in cluster_b:
            d = _octile_distance(pa, pb)
            if d < best:
                best = d
    return best


def compute_octile_lower_bound_mm(board: BoardModel, hs_net_ids: Set[int]) -> float:
    """Compute sum of per-net octile MST lower bounds (mm) across all HS DDR nets.

    Groups pads by footprint reference on each net so multi-pin components (e.g. duplicated
    DQ/ACC balls or series pads) count as a single logical terminal. Uses Prim's MST with
    exact 8-direction octile edge weights; for 2-pin point-to-point nets (DQ/DM/DQS) this
    equals the exact point-to-point octile distance.
    """
    pads_by_net_ref: Dict[int, Dict[str, List[Tuple[float, float]]]] = {}
    for fp in board.footprints.values():
        for pad in fp.pads:
            if pad.net_id in hs_net_ids:
                pads_by_net_ref.setdefault(pad.net_id, {}).setdefault(fp.reference, []).append(
                    (pad.pos.x, pad.pos.y)
                )

    total_lb = 0.0
    for nid in hs_net_ids:
        ref_map = pads_by_net_ref.get(nid)
        if not ref_map or len(ref_map) < 2:
            continue
        clusters = list(ref_map.values())
        n = len(clusters)
        if n == 2:
            total_lb += _cluster_octile_distance(clusters[0], clusters[1])
            continue

        # Prim's MST over footprint clusters
        visited = [False] * n
        min_edge = [float("inf")] * n
        min_edge[0] = 0.0
        for _ in range(n):
            u = -1
            best = float("inf")
            for i in range(n):
                if not visited[i] and min_edge[i] < best:
                    best = min_edge[i]
                    u = i
            if u < 0:
                break
            visited[u] = True
            total_lb += best
            cu = clusters[u]
            for v in range(n):
                if not visited[v]:
                    d = _cluster_octile_distance(cu, clusters[v])
                    if d < min_edge[v]:
                        min_edge[v] = d
    return total_lb


def compute_routing_density_score_100(
    *,
    routing_compactness_vs_components_pct: float,
    wirelength_per_alpha_area_mm_per_mm2: float,
    octile_detour_ratio: float,
) -> float:
    """Compute transparent 0..100 routing-density score (higher is better).

    Formula:
      ``score = 0.40 * compactness_score + 0.40 * detour_score + 0.20 * packing_score``

    where each sub-score is linearly clamped to [0, 100]:
      - ``compactness_score``: 100 at ``alpha_area / comp_hull_area <= 0.55``,
        0 at ``>= 1.60`` (rewards tight routing hug around components, penalizes sprawl).
      - ``detour_score``: 100 at ``octile_detour_ratio <= 1.10``,
        0 at ``>= 2.20`` (rewards direct, low-overhead routes without excessive meanders).
      - ``packing_score``: 0 at ``wirelength / alpha_area <= 1.00 mm/mm^2``,
        100 at ``>= 2.80 mm/mm^2`` (rewards dense wirelength packing inside the envelope).
    """
    comp_ratio = routing_compactness_vs_components_pct / 100.0
    compactness_score = _clamp(
        100.0
        * (_COMPACTNESS_WORST_RATIO - comp_ratio)
        / (_COMPACTNESS_WORST_RATIO - _COMPACTNESS_BEST_RATIO)
    )
    detour_score = _clamp(
        100.0
        * (_DETOUR_WORST_RATIO - octile_detour_ratio)
        / (_DETOUR_WORST_RATIO - _DETOUR_BEST_RATIO)
    )
    packing_score = _clamp(
        100.0
        * (wirelength_per_alpha_area_mm_per_mm2 - _DENSITY_WORST_MM_PER_MM2)
        / (_DENSITY_BEST_MM_PER_MM2 - _DENSITY_WORST_MM_PER_MM2)
    )
    return round(_clamp(0.40 * compactness_score + 0.40 * detour_score + 0.20 * packing_score), 3)


def _board_area_from_model(board: BoardModel) -> float:
    """Return board Edge.Cuts area (mm^2), falling back to footprint envelope if absent."""
    if board.outline is not None and not board.outline.is_empty and board.outline.area > 0.0:
        return float(board.outline.area)
    cts = [fp.courtyard for fp in board.footprints.values() if fp.courtyard is not None]
    if cts:
        return float(unary_union(cts).envelope.area)
    return 0.0


def _collect_hs_copper(
    board: BoardModel,
    hs_net_ids: Set[int],
) -> Tuple[List[BaseGeometry], List[BaseGeometry], List[BaseGeometry], float, float, float]:
    """Collect Shapely copper primitives and trace lengths by layer for HS DDR nets."""
    all_geoms: List[BaseGeometry] = []
    fcu_geoms: List[BaseGeometry] = []
    bcu_geoms: List[BaseGeometry] = []
    fcu_len = 0.0
    bcu_len = 0.0
    inner_len = 0.0

    for seg in board.segments:
        if seg.net_id not in hs_net_ids or seg.layer not in HS_COPPER_LAYERS:
            continue
        length = seg.length_mm
        if length > 0.0:
            geom = LineString([seg.start.as_tuple(), seg.end.as_tuple()]).buffer(
                max(seg.width_mm, 1e-4) / 2.0, quad_segs=ALPHA_QUAD_SEGS
            )
        else:
            geom = Point(seg.start.x, seg.start.y).buffer(
                max(seg.width_mm, 1e-4) / 2.0, quad_segs=ALPHA_QUAD_SEGS
            )
        all_geoms.append(geom)
        if seg.layer == "F.Cu":
            fcu_geoms.append(geom)
            fcu_len += length
        elif seg.layer == "B.Cu":
            bcu_geoms.append(geom)
            bcu_len += length
        elif seg.layer in INNER_LAYERS:
            inner_len += length

    for arc in board.arcs:
        if arc.net_id not in hs_net_ids or arc.layer not in HS_COPPER_LAYERS:
            continue
        length = arc.length_mm
        geom = arc.to_centerline(num_steps=12).buffer(
            max(arc.width_mm, 1e-4) / 2.0, quad_segs=ALPHA_QUAD_SEGS
        )
        all_geoms.append(geom)
        if arc.layer == "F.Cu":
            fcu_geoms.append(geom)
            fcu_len += length
        elif arc.layer == "B.Cu":
            bcu_geoms.append(geom)
            bcu_len += length
        elif arc.layer in INNER_LAYERS:
            inner_len += length

    for via in board.vias:
        if via.net_id not in hs_net_ids:
            continue
        geom = Point(via.pos.x, via.pos.y).buffer(max(via.pad_mm, 1e-4) / 2.0, quad_segs=6)
        all_geoms.append(geom)
        layer_pair = set(via.layers)
        # Through-hole vias connect F.Cu..B.Cu; include on outer layers they touch.
        if "F.Cu" in layer_pair or not layer_pair:
            fcu_geoms.append(geom)
        if "B.Cu" in layer_pair or not layer_pair:
            bcu_geoms.append(geom)

    for fp in board.footprints.values():
        for pad in fp.pads:
            if pad.net_id not in hs_net_ids:
                continue
            touched = _pad_copper_layers(pad)
            if not touched:
                continue
            geom = _pad_to_polygon(pad, fp_rot_deg=fp.rotation_deg, quad_segs=ALPHA_QUAD_SEGS)
            all_geoms.append(geom)
            if "F.Cu" in touched:
                fcu_geoms.append(geom)
            if "B.Cu" in touched:
                bcu_geoms.append(geom)

    return all_geoms, fcu_geoms, bcu_geoms, fcu_len, bcu_len, inner_len


def _infer_stackup_for_board(
    pcb_path: Union[str, Path],
    board: Optional[BoardModel] = None,
) -> str:
    if board is not None and board.layers:
        cu_count = sum(1 for name in board.layers if name in HS_COPPER_LAYERS)
        if cu_count == 2:
            return "JLC02161H-2L"
        if cu_count == 6:
            return "JLC06161H-3313"
        if cu_count >= 8:
            return "JLC08161H-3313"
    p_low = str(pcb_path).lower()
    if "02161" in p_low or "bus2l" in p_low:
        return "JLC02161H-2L"
    if "08161" in p_low or "ddr8l" in p_low:
        return "JLC08161H-3313"
    if "06161" in p_low or "ddr6l" in p_low:
        return "JLC06161H-3313"
    if "7628" in p_low:
        return "JLC04161H-7628"
    return "JLC04161H-3313"


def _load_board(pcb_path: Union[str, Path], spec: Optional[BoardSpec]) -> BoardModel:
    dram_count = 4 if (spec is not None and spec.task == "kintex7") else 2
    raw_stackup = spec.stackup if spec is not None else _infer_stackup_for_board(pcb_path)
    stackup = (
        raw_stackup
        if raw_stackup
        in {
            "JLC02161H-2L",
            "JLC04161H-3313",
            "JLC04161H-7628",
            "JLC06161H-3313",
            "JLC08161H-3313",
        }
        else "JLC04161H-3313"
    )
    topology = spec.topology if spec is not None else "fly_by"
    cfg = build_preset_config(stackup, "50_100", topology, dram_count=dram_count)  # type: ignore[arg-type]
    return read_kicad_pcb(pcb_path, cfg)


def evaluate_routing_density(
    pcb_path: Union[str, Path],
    *,
    board: Optional[BoardModel] = None,
    spec: Optional[BoardSpec] = None,
    placement: Optional[PlacementDensityMetrics] = None,
) -> RoutingDensityMetrics:
    """Compute whole-routing-area outlines (AABB, hull, concave alpha) and copper density.

    Parameters
    ----------
    pcb_path:
        Path to the ``.kicad_pcb`` file (read only if ``board`` is ``None``).
    board:
        Optional pre-parsed ``BoardModel`` to avoid re-reading the file.
    spec:
        Optional ``BoardSpec`` supplying task/stackup/topology metadata.
    placement:
        Optional ``PlacementDensityMetrics``; when supplied, its ``placement_hull_area_mm2``
        is reused for ``routing_compactness_vs_components_pct`` so ratios stay consistent.
    """
    mdl = board if board is not None else _load_board(pcb_path, spec)
    hs_net_ids = extract_hs_net_ids(mdl)
    board_area_mm2 = _board_area_from_model(mdl)

    all_geoms, fcu_geoms, bcu_geoms, fcu_len, bcu_len, inner_len = _collect_hs_copper(
        mdl, hs_net_ids
    )
    total_hs_len = fcu_len + bcu_len + inner_len

    empty_aabb = OutlinePolygon("aabb", 0.0, 0.0, 0, 0.0, 0.0, 0, ())
    empty_hull = OutlinePolygon("convex_hull", 0.0, 0.0, 0, 0.0, 0.0, 0, ())
    empty_alpha = OutlinePolygon("alpha_concave", 0.0, 0.0, 0, 0.0, 0.0, 0, ())

    if not all_geoms:
        return RoutingDensityMetrics(
            hs_net_count=len(hs_net_ids),
            board_area_mm2=round(board_area_mm2, 4),
            routing_aabb_area_mm2=0.0,
            routing_aabb_width_mm=0.0,
            routing_aabb_height_mm=0.0,
            routing_aabb_perimeter_mm=0.0,
            routing_hull_area_mm2=0.0,
            routing_hull_perimeter_mm=0.0,
            routing_hull_vertices=0,
            routing_alpha_area_mm2=0.0,
            routing_alpha_perimeter_mm=0.0,
            routing_alpha_vertices=0,
            routing_alpha_components=0,
            routing_board_utilization_pct=0.0,
            routing_compactness_vs_components_pct=0.0,
            total_hs_wirelength_mm=0.0,
            wirelength_per_alpha_area_mm_per_mm2=0.0,
            wirelength_per_hull_area_mm_per_mm2=0.0,
            outer_copper_fill_pct=0.0,
            fcu_copper_fill_pct=0.0,
            bcu_copper_fill_pct=0.0,
            fcu_share_pct=0.0,
            bcu_share_pct=0.0,
            inner_layer_hs_length_mm=0.0,
            octile_lower_bound_mm=0.0,
            octile_detour_ratio=0.0,
            routing_density_score_100=0.0,
            aabb_outline=empty_aabb,
            hull_outline=empty_hull,
            alpha_outline=empty_alpha,
        )

    copper_union = unary_union(all_geoms)
    if not copper_union.is_valid:
        copper_union = copper_union.buffer(0)

    aabb_geom = copper_union.envelope
    hull_geom = copper_union.convex_hull
    alpha_geom = copper_union.buffer(ALPHA_DILATE_MM, quad_segs=ALPHA_QUAD_SEGS).buffer(
        -ALPHA_ERODE_MM, quad_segs=ALPHA_QUAD_SEGS
    )
    if not alpha_geom.is_valid:
        alpha_geom = alpha_geom.buffer(0)

    aabb_outline = compute_outline_polygon(aabb_geom, "aabb", simplify_tol_mm=0.0)
    hull_outline = compute_outline_polygon(hull_geom, "convex_hull", simplify_tol_mm=0.0)
    alpha_outline = compute_outline_polygon(
        alpha_geom, "alpha_concave", simplify_tol_mm=SIMPLIFY_TOL_MM
    )

    fcu_area = float(unary_union(fcu_geoms).area) if fcu_geoms else 0.0
    bcu_area = float(unary_union(bcu_geoms).area) if bcu_geoms else 0.0

    comp_hull_area = (
        float(placement.placement_hull_area_mm2)
        if placement is not None and placement.placement_hull_area_mm2 > 0.0
        else _compute_component_hull_area(mdl, board_area_mm2)
    )

    alpha_area = alpha_outline.area_mm2
    hull_area = hull_outline.area_mm2

    routing_board_util_pct = (
        100.0 * alpha_area / board_area_mm2 if board_area_mm2 > 0.0 else 0.0
    )
    compactness_vs_comp_pct = (
        100.0 * alpha_area / comp_hull_area if comp_hull_area > 0.0 else 0.0
    )
    wl_per_alpha = total_hs_len / alpha_area if alpha_area > 0.0 else 0.0
    wl_per_hull = total_hs_len / hull_area if hull_area > 0.0 else 0.0

    fcu_fill_pct = 100.0 * fcu_area / alpha_area if alpha_area > 0.0 else 0.0
    bcu_fill_pct = 100.0 * bcu_area / alpha_area if alpha_area > 0.0 else 0.0
    outer_fill_pct = 100.0 * (fcu_area + bcu_area) / (2.0 * alpha_area) if alpha_area > 0.0 else 0.0

    fcu_share_pct = 100.0 * fcu_len / total_hs_len if total_hs_len > 0.0 else 0.0
    bcu_share_pct = 100.0 * bcu_len / total_hs_len if total_hs_len > 0.0 else 0.0

    octile_lb = compute_octile_lower_bound_mm(mdl, hs_net_ids)
    octile_detour = total_hs_len / octile_lb if octile_lb > 0.0 else 0.0

    score_100 = compute_routing_density_score_100(
        routing_compactness_vs_components_pct=compactness_vs_comp_pct,
        wirelength_per_alpha_area_mm_per_mm2=wl_per_alpha,
        octile_detour_ratio=octile_detour,
    )

    mean_vac = 0.0
    mid_vac = 0.0
    inter_comp = 0.0
    ctrl_comp = 0.0
    vac_verdict = ""
    try:
        from .channel_heatmap import analyze_board_channel_heatmap

        if spec is not None:
            hm_stackup = spec.stackup
        else:
            hm_stackup = _infer_stackup_for_board(pcb_path, mdl)
        hm = analyze_board_channel_heatmap(mdl, stackup=hm_stackup)
        mean_vac = round(float(hm.mean_routable_vacancy_pct), 3)
        mid_vac = round(float(hm.middle_channel_vacancy_pct), 3)
        inter_comp = round(float(hm.inter_dram_compressible_mm), 3)
        ctrl_comp = round(float(hm.ctrl_dram_compressible_mm), 3)
        vac_verdict = str(hm.channel_vacancy_verdict)
    except Exception:
        pass

    return RoutingDensityMetrics(
        hs_net_count=len(hs_net_ids),
        board_area_mm2=round(board_area_mm2, 4),
        routing_aabb_area_mm2=aabb_outline.area_mm2,
        routing_aabb_width_mm=aabb_outline.width_mm,
        routing_aabb_height_mm=aabb_outline.height_mm,
        routing_aabb_perimeter_mm=aabb_outline.perimeter_mm,
        routing_hull_area_mm2=hull_outline.area_mm2,
        routing_hull_perimeter_mm=hull_outline.perimeter_mm,
        routing_hull_vertices=hull_outline.vertex_count,
        routing_alpha_area_mm2=alpha_outline.area_mm2,
        routing_alpha_perimeter_mm=alpha_outline.perimeter_mm,
        routing_alpha_vertices=alpha_outline.vertex_count,
        routing_alpha_components=alpha_outline.component_count,
        routing_board_utilization_pct=round(routing_board_util_pct, 3),
        routing_compactness_vs_components_pct=round(compactness_vs_comp_pct, 3),
        total_hs_wirelength_mm=round(total_hs_len, 4),
        wirelength_per_alpha_area_mm_per_mm2=round(wl_per_alpha, 4),
        wirelength_per_hull_area_mm_per_mm2=round(wl_per_hull, 4),
        outer_copper_fill_pct=round(outer_fill_pct, 3),
        fcu_copper_fill_pct=round(fcu_fill_pct, 3),
        bcu_copper_fill_pct=round(bcu_fill_pct, 3),
        fcu_share_pct=round(fcu_share_pct, 3),
        bcu_share_pct=round(bcu_share_pct, 3),
        inner_layer_hs_length_mm=round(inner_len, 4),
        octile_lower_bound_mm=round(octile_lb, 4),
        octile_detour_ratio=round(octile_detour, 4),
        routing_density_score_100=score_100,
        aabb_outline=aabb_outline,
        hull_outline=hull_outline,
        alpha_outline=alpha_outline,
        mean_routable_vacancy_pct=mean_vac,
        middle_channel_vacancy_pct=mid_vac,
        inter_dram_compressible_mm=inter_comp,
        ctrl_dram_compressible_mm=ctrl_comp,
        channel_vacancy_verdict=vac_verdict,
    )


__all__ = [
    "HS_COPPER_LAYERS",
    "ALPHA_DILATE_MM",
    "ALPHA_ERODE_MM",
    "extract_hs_net_ids",
    "compute_outline_polygon",
    "compute_octile_lower_bound_mm",
    "compute_routing_density_score_100",
    "evaluate_routing_density",
]
