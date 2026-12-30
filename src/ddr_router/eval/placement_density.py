"""Placement Density evaluation module for DDR3/DDR3L KiCad PCBs.

Extracts exact board outlines (``Edge.Cuts``: ``gr_rect``, ``gr_poly``, ``gr_line``
loops with snap recovery, and discretized ``gr_arc`` corners) and per-footprint
courtyards (``F.CrtYd``/``B.CrtYd`` -> ``Fab`` -> ``SilkS`` -> pad bounding box),
correctly accounting for rotation and board side (``F.Cu`` vs ``B.Cu``).

Opposite-side stacking (``F.Cu`` directly over ``B.Cu``) is valid and is NEVER
penalized as courtyard overlap; only same-side intersections above numerical
dust tolerance (``1e-4 mm^2``) count as illegal overlaps.

Composite Score (``placement_density_score_100``, 0..100, HIGHER = BETTER):
    Uses strictly increasing, non-saturating rational sub-scores so denser
    non-overlapping placements always rank strictly higher:
        base = 100 * (
            0.28 * board_dens / (board_dens + 45.0)
          + 0.17 * proj_dens  / (proj_dens  + 45.0)
          + 0.22 * hull_dens  / (hull_dens  + 35.0)
          + 0.15 * pin_cm2    / (pin_cm2    +  8.0)
          + 0.18 * (0.55 / (1 + gap_mm / 6.0) + 0.45 / (1 + c2c_mm / 16.0))
        )
    minus an overlap penalty when same-side ``courtyard_overlap_mm2 > 1e-4``:
        penalty = min(45.0, 10.0 + 4.0 * overlap_pairs + 2.5 * overlap_mm2)
    clamped to ``[0.0, 100.0]``.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from shapely.geometry import LineString, Point, Polygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import linemerge, polygonize, unary_union
from shapely.strtree import STRtree

from ..io.kicad_reader import (
    _as_float,
    _as_str,
    _parse_at,
    _parse_xy_pts,
    read_kicad_pcb,
    transform_local_to_world,
)
from ..io.sexp_codec import SexpList, find_all_children, find_child, loads_sexp
from ..model.board import BoardModel, Footprint, NetInfo, Pad
from ..model.geometry import Point2D
from ..model.netlist import SignalClass
from .channel_heatmap import discover_ic_roles_and_clusters
from .types import BoardSpec, PlacementDensityMetrics

_OVERLAP_AREA_EPS_MM2 = 1e-4
_PAD_FALLBACK_MARGIN_MM = 0.25
_ARC_SEGMENTS_PER_QUADRANT = 8
_ACTIVE_SIGNAL_CLASSES = frozenset(
    {
        SignalClass.DDR_DQ,
        SignalClass.DDR_DM,
        SignalClass.DDR_DQS,
        SignalClass.DDR_CK,
        SignalClass.DDR_ACC,
        SignalClass.DDR_RST,
    }
)
_POWER_GND_TOKENS = ("GND", "VSS", "VDD", "VCC", "1V35", "1V5", "3V3", "VTT", "VREF", "PWR")


def _sample_arc_points(
    start: Tuple[float, float],
    mid: Tuple[float, float],
    end: Tuple[float, float],
    n_segments: int = 12,
) -> List[Tuple[float, float]]:
    """Discretize a 3-point circular arc (KiCad ``gr_arc``/``fp_arc``) into polyline points."""
    x1, y1 = start
    x2, y2 = mid
    x3, y3 = end
    d = 2.0 * (x1 * (y2 - y3) + x2 * (y3 - y1) + x3 * (y1 - y2))
    if abs(d) < 1e-9:
        return [start, mid, end]

    s1 = x1 * x1 + y1 * y1
    s2 = x2 * x2 + y2 * y2
    s3 = x3 * x3 + y3 * y3
    cx = (s1 * (y2 - y3) + s2 * (y3 - y1) + s3 * (y1 - y2)) / d
    cy = (s1 * (x3 - x2) + s2 * (x1 - x3) + s3 * (x2 - x1)) / d
    r = math.hypot(x1 - cx, y1 - cy)
    if r <= 1e-9:
        return [start, end]

    a1 = math.atan2(y1 - cy, x1 - cx)
    a2 = math.atan2(y2 - cy, x2 - cx)
    a3 = math.atan2(y3 - cy, x3 - cx)

    def _ccw_delta(a: float, b: float) -> float:
        return (b - a) % (2.0 * math.pi)

    sweep_ccw = _ccw_delta(a1, a3)
    mid_ccw = _ccw_delta(a1, a2)
    if mid_ccw <= sweep_ccw:
        sweep = sweep_ccw
    else:
        sweep = sweep_ccw - 2.0 * math.pi

    steps = max(4, n_segments, int(math.ceil(abs(sweep) / (math.pi / (2 * _ARC_SEGMENTS_PER_QUADRANT)))))
    pts: List[Tuple[float, float]] = []
    for i in range(steps + 1):
        ang = a1 + sweep * (i / steps)
        pts.append((cx + r * math.cos(ang), cy + r * math.sin(ang)))
    pts[0] = start
    pts[-1] = end
    return pts


def _extract_circle_polygon(
    center: Tuple[float, float],
    end: Tuple[float, float],
    quad_segs: int = 16,
) -> Optional[Polygon]:
    r = math.hypot(end[0] - center[0], end[1] - center[1])
    if r <= 1e-9:
        return None
    return Point(center[0], center[1]).buffer(r, quad_segs=quad_segs)


def _snap_edge_lines(lines: List[LineString], tol_mm: float = 0.02) -> List[LineString]:
    """Snap near-coincident endpoints of Edge.Cuts segments to close minor gaps."""
    anchors: List[Tuple[float, float]] = []

    def _snap(pt: Tuple[float, float]) -> Tuple[float, float]:
        for ax, ay in anchors:
            if math.hypot(pt[0] - ax, pt[1] - ay) <= tol_mm:
                return (ax, ay)
        anchors.append(pt)
        return pt

    snapped: List[LineString] = []
    for ln in lines:
        coords = list(ln.coords)
        if len(coords) < 2:
            continue
        new_coords = [_snap((float(x), float(y))) for x, y in coords]
        snapped.append(LineString(new_coords))
    return snapped


def _largest_valid_polygon(geom: BaseGeometry) -> Optional[Polygon]:
    """Return the largest-area valid Polygon contained in ``geom``."""
    if geom.is_empty:
        return None
    if not geom.is_valid:
        geom = geom.buffer(0)
    if isinstance(geom, Polygon):
        return geom if geom.area > 0 else None
    polys = [g for g in getattr(geom, "geoms", ()) if isinstance(g, Polygon) and g.area > 0]
    return max(polys, key=lambda p: p.area) if polys else None


def extract_edge_cuts_polygon(ast: SexpList) -> Optional[Polygon]:
    """Extract the board ``Edge.Cuts`` polygon from a parsed KiCad PCB AST.

    Supports ``gr_rect``, ``gr_poly``, ``gr_circle``, and mixed ``gr_line`` +
    ``gr_arc`` closed loops (with endpoint snap fallback for minor gaps).
    """
    candidates: List[Polygon] = []

    for rect in find_all_children(ast, "gr_rect"):
        lyr = find_child(rect, "layer")
        if not lyr or _as_str(lyr[1]) != "Edge.Cuts":
            continue
        s = find_child(rect, "start")
        e = find_child(rect, "end")
        if s and e and len(s) >= 3 and len(e) >= 3:
            x0, y0 = _as_float(s[1]), _as_float(s[2])
            x1, y1 = _as_float(e[1]), _as_float(e[2])
            p = _largest_valid_polygon(Polygon([(x0, y0), (x1, y0), (x1, y1), (x0, y1)]))
            if p is not None:
                candidates.append(p)

    for poly_node in find_all_children(ast, "gr_poly"):
        lyr = find_child(poly_node, "layer")
        if not lyr or _as_str(lyr[1]) != "Edge.Cuts":
            continue
        pts = _parse_xy_pts(find_child(poly_node, "pts"))
        if len(pts) >= 3:
            p = _largest_valid_polygon(Polygon(pts))
            if p is not None:
                candidates.append(p)

    for circ_node in find_all_children(ast, "gr_circle"):
        lyr = find_child(circ_node, "layer")
        if not lyr or _as_str(lyr[1]) != "Edge.Cuts":
            continue
        c = find_child(circ_node, "center")
        e = find_child(circ_node, "end")
        if c and e and len(c) >= 3 and len(e) >= 3:
            p = _extract_circle_polygon(
                (_as_float(c[1]), _as_float(c[2])),
                (_as_float(e[1]), _as_float(e[2])),
            )
            if p is not None and p.area > 0:
                candidates.append(p)

    edge_lines: List[LineString] = []
    for gl in find_all_children(ast, "gr_line"):
        lyr = find_child(gl, "layer")
        if not lyr or _as_str(lyr[1]) != "Edge.Cuts":
            continue
        s = find_child(gl, "start")
        e = find_child(gl, "end")
        if s and e and len(s) >= 3 and len(e) >= 3:
            p0 = (_as_float(s[1]), _as_float(s[2]))
            p1 = (_as_float(e[1]), _as_float(e[2]))
            if p0 != p1:
                edge_lines.append(LineString([p0, p1]))

    for ga in find_all_children(ast, "gr_arc"):
        lyr = find_child(ga, "layer")
        if not lyr or _as_str(lyr[1]) != "Edge.Cuts":
            continue
        s = find_child(ga, "start")
        m = find_child(ga, "mid")
        e = find_child(ga, "end")
        if s and m and e and len(s) >= 3 and len(m) >= 3 and len(e) >= 3:
            pts = _sample_arc_points(
                (_as_float(s[1]), _as_float(s[2])),
                (_as_float(m[1]), _as_float(m[2])),
                (_as_float(e[1]), _as_float(e[2])),
            )
            edge_lines.append(LineString(pts))

    if edge_lines:
        polys = [p for p in polygonize(edge_lines) if p.area > 0]
        if not polys:
            polys = [p for p in polygonize(_snap_edge_lines(edge_lines)) if p.area > 0]
        if not polys:
            merged = linemerge(edge_lines)
            if hasattr(merged, "coords") and len(list(merged.coords)) >= 3:
                hull = _largest_valid_polygon(merged.convex_hull)
                if hull is not None:
                    polys = [hull]
        if polys:
            candidates.append(max(polys, key=lambda p: p.area))

    if not candidates:
        return None
    return max(candidates, key=lambda p: p.area)


def _extract_layer_geometry_polygon(
    fp_node: SexpList,
    fp_pos: Point2D,
    fp_rot: float,
    layer_token: str,
) -> Optional[Polygon]:
    """Build a world-coordinate footprint polygon from shapes on a matching layer token."""
    polys: List[Polygon] = []
    lines: List[LineString] = []

    def _to_world(lx: float, ly: float) -> Tuple[float, float]:
        return transform_local_to_world(fp_pos, fp_rot, Point2D(lx, ly)).as_tuple()

    for rect in find_all_children(fp_node, "fp_rect"):
        lyr = find_child(rect, "layer")
        if not lyr or layer_token not in _as_str(lyr[1]):
            continue
        s = find_child(rect, "start")
        e = find_child(rect, "end")
        if s and e and len(s) >= 3 and len(e) >= 3:
            x0, y0 = _as_float(s[1]), _as_float(s[2])
            x1, y1 = _as_float(e[1]), _as_float(e[2])
            p = _largest_valid_polygon(
                Polygon(
                    [
                        _to_world(x0, y0),
                        _to_world(x1, y0),
                        _to_world(x1, y1),
                        _to_world(x0, y1),
                    ]
                )
            )
            if p is not None:
                polys.append(p)

    for fp_poly in find_all_children(fp_node, "fp_poly"):
        lyr = find_child(fp_poly, "layer")
        if not lyr or layer_token not in _as_str(lyr[1]):
            continue
        pts = _parse_xy_pts(find_child(fp_poly, "pts"))
        if len(pts) >= 3:
            p = _largest_valid_polygon(Polygon([_to_world(x, y) for x, y in pts]))
            if p is not None:
                polys.append(p)

    for circ in find_all_children(fp_node, "fp_circle"):
        lyr = find_child(circ, "layer")
        if not lyr or layer_token not in _as_str(lyr[1]):
            continue
        c = find_child(circ, "center")
        e = find_child(circ, "end")
        if c and e and len(c) >= 3 and len(e) >= 3:
            p = _extract_circle_polygon(
                _to_world(_as_float(c[1]), _as_float(c[2])),
                _to_world(_as_float(e[1]), _as_float(e[2])),
            )
            if p is not None:
                polys.append(p)

    for fl in find_all_children(fp_node, "fp_line"):
        lyr = find_child(fl, "layer")
        if not lyr or layer_token not in _as_str(lyr[1]):
            continue
        s = find_child(fl, "start")
        e = find_child(fl, "end")
        if s and e and len(s) >= 3 and len(e) >= 3:
            p0 = _to_world(_as_float(s[1]), _as_float(s[2]))
            p1 = _to_world(_as_float(e[1]), _as_float(e[2]))
            if p0 != p1:
                lines.append(LineString([p0, p1]))

    for fa in find_all_children(fp_node, "fp_arc"):
        lyr = find_child(fa, "layer")
        if not lyr or layer_token not in _as_str(lyr[1]):
            continue
        s = find_child(fa, "start")
        m = find_child(fa, "mid")
        e = find_child(fa, "end")
        if s and m and e and len(s) >= 3 and len(m) >= 3 and len(e) >= 3:
            pts = _sample_arc_points(
                _to_world(_as_float(s[1]), _as_float(s[2])),
                _to_world(_as_float(m[1]), _as_float(m[2])),
                _to_world(_as_float(e[1]), _as_float(e[2])),
            )
            lines.append(LineString(pts))

    if lines:
        for p in polygonize(lines):
            if p.area > 0:
                polys.append(p)
        if not polys:
            for p in polygonize(_snap_edge_lines(lines)):
                if p.area > 0:
                    polys.append(p)
        if not polys:
            hull = _largest_valid_polygon(unary_union(lines).convex_hull)
            if hull is not None and hull.area > 0:
                polys.append(hull)

    if not polys:
        return None
    merged = unary_union(polys)
    if isinstance(merged, Polygon) and merged.area > 0:
        return merged
    return _largest_valid_polygon(merged.envelope)


def _pad_bbox_courtyard(
    pads: Sequence[Pad],
    margin_mm: float = _PAD_FALLBACK_MARGIN_MM,
) -> Optional[Polygon]:
    """Compute a fallback courtyard polygon from footprint pads with margin."""
    if not pads:
        return None
    pad_geoms: List[BaseGeometry] = []
    for pad in pads:
        rx = max(pad.size_mm[0] / 2.0, 0.05) + margin_mm
        ry = max(pad.size_mm[1] / 2.0, 0.05) + margin_mm
        if abs(pad.rotation_deg) % 180.0 > 1e-3:
            rad = math.radians(pad.rotation_deg)
            c, s = math.cos(rad), math.sin(rad)
            corners = [
                (pad.pos.x + dx * c + dy * s, pad.pos.y - dx * s + dy * c)
                for dx, dy in ((-rx, -ry), (rx, -ry), (rx, ry), (-rx, ry))
            ]
            pad_geoms.append(Polygon(corners))
        else:
            pad_geoms.append(
                Polygon(
                    [
                        (pad.pos.x - rx, pad.pos.y - ry),
                        (pad.pos.x + rx, pad.pos.y - ry),
                        (pad.pos.x + rx, pad.pos.y + ry),
                        (pad.pos.x - rx, pad.pos.y + ry),
                    ]
                )
            )
    merged = unary_union(pad_geoms)
    return _largest_valid_polygon(merged.envelope)


def extract_footprint_courtyard(
    fp_node: SexpList,
    fp_pos: Point2D,
    fp_rot: float,
    pads: Sequence[Pad],
) -> Tuple[Optional[Polygon], str]:
    """Extract footprint courtyard with strict fallback: CrtYd -> Fab -> SilkS -> Pads."""
    for token in ("CrtYd", "Fab", "SilkS"):
        poly = _extract_layer_geometry_polygon(fp_node, fp_pos, fp_rot, token)
        if poly is not None and poly.area > 0:
            if token != "CrtYd":
                # Slight inflation when falling back to silkscreen/fab bounds is skipped
                # so we report true mechanical footprint outline area without overcounting.
                pass
            return poly, token
    pad_poly = _pad_bbox_courtyard(pads)
    if pad_poly is not None:
        return pad_poly, "Pads"
    return None, "None"


def _normalize_side(layer: str) -> str:
    return "B.Cu" if layer.upper().startswith("B.") else "F.Cu"


def compute_same_side_courtyard_overlaps(
    courtyards_by_side: Dict[str, List[Tuple[str, Polygon]]],
    area_eps_mm2: float = _OVERLAP_AREA_EPS_MM2,
) -> Tuple[float, int, List[Tuple[str, str, str, float]]]:
    """Compute exact per-side courtyard overlaps (never penalizing F.Cu vs B.Cu stacking)."""
    total_overlap = 0.0
    pairs: List[Tuple[str, str, str, float]] = []

    for side in ("F.Cu", "B.Cu"):
        items = courtyards_by_side.get(side, [])
        if len(items) < 2:
            continue
        polys = [poly if poly.is_valid else poly.buffer(0) for _, poly in items]
        tree = STRtree(polys)
        for i, poly_i in enumerate(polys):
            ref_i = items[i][0]
            for j_raw in tree.query(poly_i):
                j = int(j_raw)
                if j <= i:
                    continue
                poly_j = polys[j]
                if not poly_i.intersects(poly_j):
                    continue
                inter = poly_i.intersection(poly_j)
                area = float(inter.area)
                if area > area_eps_mm2:
                    total_overlap += area
                    pairs.append((side, ref_i, items[j][0], area))

    return total_overlap, len(pairs), pairs


def classify_controller_and_drams(
    footprints: Dict[str, Footprint],
    *,
    board: Optional[BoardModel] = None,
) -> Tuple[Optional[Footprint], List[Footprint]]:
    """Identify the primary FPGA/SoC controller and DRAM IC footprints via connectivity & geometry."""
    if not footprints:
        return None, []

    if board is not None and board.footprints is footprints:
        probe_board = board
    elif board is not None and set(board.footprints.keys()) == set(footprints.keys()):
        probe_board = board
    else:
        synth_nets: Dict[int, NetInfo] = {}
        for fp in footprints.values():
            for pad in fp.pads:
                if pad.net_id > 0 and pad.net_id not in synth_nets:
                    synth_nets[pad.net_id] = NetInfo(
                        net_id=pad.net_id,
                        name=pad.net_name or f"NET_{pad.net_id}",
                    )
        probe_board = BoardModel(footprints=dict(footprints), nets=synth_nets)

    disc = discover_ic_roles_and_clusters(probe_board)
    controller = footprints.get(disc.ctrl_ref) if disc.ctrl_ref is not None else None
    dram_fps = [footprints[r] for r in disc.dram_refs if r in footprints]
    if controller is not None or dram_fps:
        return controller, dram_fps

    # Graceful geometry-only fallback for disconnected single-IC or bare footprint dicts
    ic_candidates: List[Footprint] = []
    for fp in footprints.values():
        smd_count = sum(1 for p in fp.pads if p.pad_type == "smd")
        lib_u = fp.library_id.upper()
        val_u = fp.value.upper()
        if (
            smd_count >= 32
            or len(fp.pads) >= 24
            or any(
                tok in lib_u or tok in val_u
                for tok in ("BGA", "FBGA", "FPGA", "ZYNQ", "KINTEX", "DRAM", "DDR", "SOC")
            )
        ):
            ic_candidates.append(fp)

    if not ic_candidates:
        return None, []

    controller = max(
        ic_candidates,
        key=lambda fp: (len(fp.pads), fp.courtyard.area if fp.courtyard else 0.0),
    )
    dram_fps = [
        fp
        for fp in sorted(ic_candidates, key=lambda f: f.reference)
        if fp.reference != controller.reference and len(fp.pads) >= 16
    ]
    return controller, dram_fps


def _compute_dram_c2c_pitch_mm(dram_fps: Sequence[Footprint]) -> float:
    """Compute median nearest-neighbor center-to-center pitch between DRAM chips."""
    if len(dram_fps) < 2:
        return 0.0
    pts = [(fp.pos.x, fp.pos.y) for fp in dram_fps]
    nn_dists: List[float] = []
    for i, (xi, yi) in enumerate(pts):
        d_min = min(
            math.hypot(xi - xj, yi - yj)
            for j, (xj, yj) in enumerate(pts)
            if j != i
        )
        nn_dists.append(d_min)
    return float(np.median(nn_dists))


def _count_active_ddr_pins(board: BoardModel) -> int:
    """Count active high-speed DDR signal pads across all footprints."""
    active_ids = {
        nid
        for nid, spec in board.ddr_groups.specs_by_id.items()
        if spec.signal_class in _ACTIVE_SIGNAL_CLASSES
    }
    if not active_ids:
        active_ids = set(board.ddr_groups.all_ddr_net_ids)

    if active_ids:
        return sum(
            1
            for fp in board.footprints.values()
            for pad in fp.pads
            if pad.net_id in active_ids
        )

    # Fallback for generic synthetic test boards without standard DDR_* net names.
    controller, drams = classify_controller_and_drams(board.footprints, board=board)
    target_fps = ([controller] if controller is not None else []) + drams
    if not target_fps:
        target_fps = list(board.footprints.values())
    count = 0
    for fp in target_fps:
        for pad in fp.pads:
            if pad.net_id <= 0 or not pad.net_name:
                continue
            upper = pad.net_name.upper()
            if any(tok in upper for tok in _POWER_GND_TOKENS):
                continue
            count += 1
    return count


def compute_placement_density_score(
    *,
    board_placement_density_pct: float,
    projected_placement_density_pct: float,
    placement_hull_density_pct: float,
    active_pin_density_per_cm2: float,
    ctrl_to_dram_min_gap_mm: float,
    dram_c2c_pitch_mm: float,
    courtyard_overlap_mm2: float,
    courtyard_overlap_pairs: int,
) -> float:
    """Compute a smooth, strictly monotonic 0..100 composite Placement Density score.

    Higher score = denser, tighter, non-overlapping placement.
    """
    b_dens = max(0.0, board_placement_density_pct)
    p_dens = max(0.0, projected_placement_density_pct)
    h_dens = max(0.0, placement_hull_density_pct)
    pin_cm2 = max(0.0, active_pin_density_per_cm2)

    board_term = b_dens / (b_dens + 45.0)
    proj_term = p_dens / (p_dens + 45.0)
    hull_term = h_dens / (h_dens + 35.0)
    pin_term = pin_cm2 / (pin_cm2 + 8.0)

    gap_term = (
        1.0 / (1.0 + max(0.0, ctrl_to_dram_min_gap_mm) / 6.0)
        if ctrl_to_dram_min_gap_mm >= 0.0
        else 0.0
    )
    pitch_term = (
        1.0 / (1.0 + max(0.0, dram_c2c_pitch_mm) / 16.0)
        if dram_c2c_pitch_mm > 0.0
        else 0.5
    )
    prox_term = 0.55 * gap_term + 0.45 * pitch_term

    base_score = 100.0 * (
        0.28 * board_term
        + 0.17 * proj_term
        + 0.22 * hull_term
        + 0.15 * pin_term
        + 0.18 * prox_term
    )

    overlap_penalty = 0.0
    if courtyard_overlap_mm2 > _OVERLAP_AREA_EPS_MM2 or courtyard_overlap_pairs > 0:
        overlap_penalty = min(
            45.0,
            10.0 + 4.0 * courtyard_overlap_pairs + 2.5 * courtyard_overlap_mm2,
        )

    return float(round(max(0.0, min(100.0, base_score - overlap_penalty)), 3))


def _load_enhanced_geometry(
    pcb_path: Path,
) -> Tuple[Optional[Polygon], Dict[str, Polygon], Dict[str, str]]:
    """Parse Edge.Cuts outline and per-footprint courtyards (with Fab/SilkS/Pads fallback)."""
    ast = loads_sexp(pcb_path.read_text(encoding="utf-8"))
    outline = extract_edge_cuts_polygon(ast)
    courtyards: Dict[str, Polygon] = {}
    sources: Dict[str, str] = {}

    for fp_node in find_all_children(ast, "footprint"):
        ref = ""
        for prop in find_all_children(fp_node, "property"):
            if len(prop) >= 3 and _as_str(prop[1]) == "Reference":
                ref = _as_str(prop[2])
                break
        if not ref:
            for ft in find_all_children(fp_node, "fp_text"):
                if len(ft) >= 3 and _as_str(ft[1]) == "reference":
                    ref = _as_str(ft[2])
                    break
        if not ref:
            continue

        fp_pos, fp_rot = _parse_at(find_child(fp_node, "at"))
        pads: List[Pad] = []
        for pnode in find_all_children(fp_node, "pad"):
            if len(pnode) < 4:
                continue
            local_pos, pad_rot = _parse_at(find_child(pnode, "at"))
            world_pos = transform_local_to_world(fp_pos, fp_rot, local_pos)
            size_node = find_child(pnode, "size")
            sx = _as_float(size_node[1]) if size_node and len(size_node) >= 3 else 0.0
            sy = _as_float(size_node[2]) if size_node and len(size_node) >= 3 else 0.0
            pads.append(
                Pad(
                    footprint_ref=ref,
                    number=_as_str(pnode[1]),
                    pad_type=_as_str(pnode[2]),
                    shape=_as_str(pnode[3]),
                    pos=world_pos,
                    local_pos=local_pos,
                    size_mm=(sx, sy),
                    rotation_deg=pad_rot,
                    layers=(),
                    net_id=0,
                    net_name="",
                )
            )
        poly, src = extract_footprint_courtyard(fp_node, fp_pos, fp_rot, pads)
        if poly is not None and poly.area > 0:
            courtyards[ref] = poly
            sources[ref] = src

    return outline, courtyards, sources


def evaluate_placement_density(
    pcb_path: Union[str, Path],
    *,
    board: Optional[BoardModel] = None,
    spec: Optional[BoardSpec] = None,
) -> PlacementDensityMetrics:
    """Evaluate exact component Placement Density metrics for a KiCad PCB.

    Parameters
    ----------
    pcb_path:
        Path to the ``.kicad_pcb`` file.
    board:
        Optional pre-parsed ``BoardModel`` (avoids re-parsing when called from
        ``evaluator.py``). When omitted, the file is read with full ``Edge.Cuts``
        (incl. ``gr_arc``) and ``CrtYd -> Fab -> SilkS -> Pads`` fallback extraction.
    spec:
        Optional ``BoardSpec`` catalog entry (accepted for frozen API compatibility).
    """
    del spec  # Metadata unused directly; board geometry determines every metric.
    path = Path(pcb_path)
    need_ast_extract = board is None
    model = board if board is not None else read_kicad_pcb(path)

    outline: Optional[Polygon] = model.outline
    courtyards: Dict[str, Polygon] = {}

    if not need_ast_extract:
        if outline is None or outline.area <= 0:
            need_ast_extract = True
        for ref, fp in model.footprints.items():
            if fp.courtyard is not None and fp.courtyard.area > 0:
                courtyards[ref] = fp.courtyard if fp.courtyard.is_valid else fp.courtyard.buffer(0)
            else:
                need_ast_extract = True

    if need_ast_extract and path.exists():
        ast_outline, ast_courtyards, _ = _load_enhanced_geometry(path)
        if ast_outline is not None and ast_outline.area > 0:
            outline = ast_outline
        for ref, poly in ast_courtyards.items():
            courtyards[ref] = poly

    # Final fallback for synthetic in-memory BoardModel without courtyards
    for ref, fp in model.footprints.items():
        if ref not in courtyards or courtyards[ref].area <= 0:
            pad_poly = _pad_bbox_courtyard(fp.pads)
            if pad_poly is not None:
                courtyards[ref] = pad_poly

    courtyards_by_side: Dict[str, List[Tuple[str, Polygon]]] = {"F.Cu": [], "B.Cu": []}
    fcu_count = 0
    bcu_count = 0
    fcu_area = 0.0
    bcu_area = 0.0
    all_polys: List[Polygon] = []

    for ref, fp in sorted(model.footprints.items()):
        side = _normalize_side(fp.layer)
        if side == "B.Cu":
            bcu_count += 1
        else:
            fcu_count += 1
        poly = courtyards.get(ref)
        if poly is None or poly.is_empty:
            continue
        valid_poly = _largest_valid_polygon(poly)
        if valid_poly is None or valid_poly.area <= 0:
            continue
        courtyards_by_side[side].append((ref, valid_poly))
        all_polys.append(valid_poly)
        if side == "B.Cu":
            bcu_area += float(valid_poly.area)
        else:
            fcu_area += float(valid_poly.area)

    total_area = fcu_area + bcu_area

    if all_polys:
        projected_union = unary_union(all_polys)
        projected_area = float(projected_union.area)
        hull_geom = projected_union.convex_hull
        hull_area = float(hull_geom.area)
        min_x, min_y, max_x, max_y = projected_union.bounds
        bbox_area = max(0.0, float((max_x - min_x) * (max_y - min_y)))
    else:
        projected_area = 0.0
        hull_area = 0.0
        bbox_area = 0.0

    if outline is not None and outline.area > 0:
        board_outline = _largest_valid_polygon(outline)
    else:
        board_outline = None

    if board_outline is not None:
        board_area = float(board_outline.area)
        bx0, by0, bx1, by1 = board_outline.bounds
        board_w = float(bx1 - bx0)
        board_h = float(by1 - by0)
    elif bbox_area > 0:
        board_area = bbox_area
        bx0, by0, bx1, by1 = projected_union.bounds  # type: ignore[possibly-undefined]
        board_w = float(bx1 - bx0)
        board_h = float(by1 - by0)
    else:
        board_area = 0.0
        board_w = 0.0
        board_h = 0.0

    overlap_mm2, overlap_pairs, _ = compute_same_side_courtyard_overlaps(courtyards_by_side)

    board_density_pct = (100.0 * total_area / board_area) if board_area > 0 else 0.0
    projected_density_pct = (100.0 * projected_area / board_area) if board_area > 0 else 0.0
    hull_density_pct = (100.0 * projected_area / hull_area) if hull_area > 0 else 0.0
    bbox_density_pct = (100.0 * projected_area / bbox_area) if bbox_area > 0 else 0.0

    active_pins = _count_active_ddr_pins(model)
    pin_density_cm2 = (active_pins / (board_area / 100.0)) if board_area > 0 else 0.0
    pin_hull_density_cm2 = (active_pins / (hull_area / 100.0)) if hull_area > 0 else 0.0

    controller, dram_fps = classify_controller_and_drams(model.footprints, board=model)
    ctrl_to_dram_gap_mm = 0.0
    if controller is not None and dram_fps:
        ctrl_poly = courtyards.get(controller.reference)
        if ctrl_poly is not None:
            dram_gaps = [
                float(ctrl_poly.distance(courtyards[d.reference]))
                for d in dram_fps
                if d.reference in courtyards
            ]
            if dram_gaps:
                ctrl_to_dram_gap_mm = min(dram_gaps)

    dram_c2c_pitch_mm = _compute_dram_c2c_pitch_mm(dram_fps)

    score = compute_placement_density_score(
        board_placement_density_pct=board_density_pct,
        projected_placement_density_pct=projected_density_pct,
        placement_hull_density_pct=hull_density_pct,
        active_pin_density_per_cm2=pin_density_cm2,
        ctrl_to_dram_min_gap_mm=ctrl_to_dram_gap_mm,
        dram_c2c_pitch_mm=dram_c2c_pitch_mm,
        courtyard_overlap_mm2=overlap_mm2,
        courtyard_overlap_pairs=overlap_pairs,
    )

    return PlacementDensityMetrics(
        board_area_mm2=round(board_area, 3),
        board_width_mm=round(board_w, 3),
        board_height_mm=round(board_h, 3),
        footprint_count=fcu_count + bcu_count,
        fcu_footprint_count=fcu_count,
        bcu_footprint_count=bcu_count,
        component_courtyard_area_fcu_mm2=round(fcu_area, 3),
        component_courtyard_area_bcu_mm2=round(bcu_area, 3),
        component_courtyard_area_total_mm2=round(total_area, 3),
        component_projected_footprint_area_mm2=round(projected_area, 3),
        board_placement_density_pct=round(board_density_pct, 3),
        projected_placement_density_pct=round(projected_density_pct, 3),
        placement_hull_area_mm2=round(hull_area, 3),
        placement_hull_density_pct=round(hull_density_pct, 3),
        placement_bbox_area_mm2=round(bbox_area, 3),
        placement_bbox_density_pct=round(bbox_density_pct, 3),
        active_pin_count=active_pins,
        active_pin_density_per_cm2=round(pin_density_cm2, 3),
        ctrl_to_dram_min_gap_mm=round(ctrl_to_dram_gap_mm, 3),
        dram_c2c_pitch_mm=round(dram_c2c_pitch_mm, 3),
        courtyard_overlap_mm2=round(overlap_mm2, 4),
        courtyard_overlap_pairs=overlap_pairs,
        placement_density_score_100=score,
        active_pin_hull_density_per_cm2=round(pin_hull_density_cm2, 3),
    )
