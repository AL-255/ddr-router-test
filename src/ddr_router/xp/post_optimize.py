"""Generalized N-DRAM post-routing optimizer, plane-fill persister, and dual-DRC gate.

Assimilates the proven geometric finishing stages from ``baseline_codex`` (read-only):
  - ``prune_and_merge_barrels``     (from ``finish.py``): collapse near-coincident breakout
    via barrels (< 0.5 mm) and extract exact ``U1 -> pad`` Dijkstra shortest-path trees.
  - ``maximize_safe_trace_widths``  (from ``finish.py``): 3-round vectorized ``STRtree``
    width restoration to full ``0.140 mm`` SE / ``0.120 mm`` diff outside BGA collars.
  - ``lp_channel_spread_and_pretune`` (from ``spread.py``): sparse HiGHS LP continuous
    parallel track spreading targeting ``3W/4W/5W`` + generalized ``U2..U5`` timing
    deficit pre-tuning (``perp == 0``, fixed pads & vias, locked coupled ``CK/DQS`` rails).
  - ``save_filled_planes``          (from ``board.py``): idempotently persist KiCad 10
    refilled ``(filled_polygon ...)`` + ``(filled_areas_thickness no)`` inner planes
    while preserving numeric net IDs.
  - ``require_connected_dual_drc``  (from ``measure.py``): strict dual-DRC gate verifying
    ``0`` errors and ``0`` opens BOTH ``as-saved`` and ``--refill-zones``, plus ``100%``
    reconstructible ``U1 -> sink`` paths (``125/125`` on Zynq-7020, ``223/223`` on ``7K325T``).
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from math import hypot
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

import networkx as nx
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from shapely import STRtree, distance, get_coordinates, shortest_line
from shapely.geometry import LineString, Point

from ..config.schema import RouterConfig
from ..io.kicad_reader import read_kicad_pcb
from ..io.sexp_codec import dumps_sexp, find_all_children, find_child, loads_sexp
from ..model.board import BoardModel
from ..model.geometry import Point2D, TraceSegment, Via
from ..verify.hs_auditor import audit_board
from ..verify.kicad_drc import find_kicad_cli
from .types import TopologyMode, XPConfig

_LAYERS: Tuple[str, str] = ("F.Cu", "B.Cu")
_LAYER_IDX: Dict[str, int] = {"F.Cu": 0, "B.Cu": 1}

GridCoord = Tuple[int, int, int]
MmLayerCoord = Tuple[Point2D, str]
PathMap = Mapping[Union[int, str], Sequence[Sequence[Any]]]


# ---------------------------------------------------------------------------
# Helpers: Net ID / Name Resolution & BGA / DRAM Discovery
# ---------------------------------------------------------------------------


def _resolve_net_id(board: BoardModel, key: Union[int, str]) -> int:
    if isinstance(key, int):
        return key
    if key in board.net_name_to_id:
        return board.net_name_to_id[key]
    prefixed = f"DDR_{key}"
    if prefixed in board.net_name_to_id:
        return board.net_name_to_id[prefixed]
    raise KeyError(f"Cannot resolve net key {key!r} on board")


def _net_name(board: BoardModel, net_id: int) -> str:
    if net_id in board.nets:
        return board.nets[net_id].name
    return board.ddr_groups.get(net_id).name


def _is_diff_net(board: BoardModel, net_id: int) -> bool:
    spec = board.ddr_groups.get(net_id)
    if spec.signal_class.is_differential:
        return True
    short = spec.name.removeprefix("DDR_")
    return short.startswith(("CK_", "DQS"))


def _is_data_net(board: BoardModel, net_id: int) -> bool:
    short = _net_name(board, net_id).removeprefix("DDR_")
    return short.startswith(("DQ", "DM")) and not short.startswith("DQS")


def _nominal_width_for_net(board: BoardModel, net_id: int, xcfg: XPConfig) -> float:
    return xcfg.diff_width_mm if _is_diff_net(board, net_id) else xcfg.se_width_mm


def _discover_controller_and_drams(board: BoardModel) -> Tuple[str, List[str]]:
    drams = sorted(
        {bl.dram_ref for bl in board.ddr_groups.byte_lanes.values()},
        key=lambda r: board.footprints[r].pos.x if r in board.footprints else 0.0,
    )
    if not drams:
        drams = sorted(
            [r for r in board.footprints if r.startswith("U") and r != "U1"],
            key=lambda r: board.footprints[r].pos.x,
        )
    ctrl = "U1" if "U1" in board.footprints else next(
        (r for r in sorted(board.footprints) if r not in drams), "U1"
    )
    return ctrl, drams


def _pad_radius_mm(board: BoardModel, fp_ref: str, pad_size_mm: Tuple[float, float]) -> float:
    if fp_ref in board.bgas:
        return 0.5 * float(pad_size_mm[0])
    # Conservative bounding radius for 0402 rounded-rect lands (matching baseline_codex)
    return 0.41


def _in_bga_collar(board: BoardModel, pt: Point2D, margin_mm: float = 0.5) -> bool:
    if hasattr(board, "in_bga_neckdown_collar"):
        try:
            return bool(board.in_bga_neckdown_collar(Point(pt.x, pt.y)))
        except Exception:
            pass
    for ref in board.bgas:
        fp = board.footprints.get(ref)
        if fp is None or not fp.pads:
            continue
        xs = [p.pos.x for p in fp.pads]
        ys = [p.pos.y for p in fp.pads]
        if (
            min(xs) - margin_mm <= pt.x <= max(xs) + margin_mm
            and min(ys) - margin_mm <= pt.y <= max(ys) + margin_mm
        ):
            return True
    return False


# ---------------------------------------------------------------------------
# 1. Breakout Barrel Merging & Shortest-Path Tree Pruning
# ---------------------------------------------------------------------------


def _to_grid_coord(pt: Any, grid_scale: float) -> GridCoord:
    if len(pt) == 3 and isinstance(pt[0], (int, np.integer)):
        return (int(pt[0]), int(pt[1]), int(pt[2]))
    if len(pt) == 2 and isinstance(pt[0], Point2D):
        z = _LAYER_IDX.get(str(pt[1]), 0)
        return (int(round(pt[0].x * grid_scale)), int(round(pt[0].y * grid_scale)), z)
    raise ValueError(f"Unsupported path coordinate format: {pt!r}")


def _merge_colinear_segments(
    segments: Sequence[TraceSegment],
    board: BoardModel,
    vias: Sequence[Via],
) -> List[TraceSegment]:
    """Merge consecutive colinear degree-2 same-layer, same-width segments."""
    if not segments:
        return []
    degree: Dict[Tuple[int, str, Tuple[float, float]], int] = defaultdict(int)
    for s in segments:
        pa = (round(s.start.x, 4), round(s.start.y, 4))
        pb = (round(s.end.x, 4), round(s.end.y, 4))
        degree[(s.net_id, s.layer, pa)] += 1
        degree[(s.net_id, s.layer, pb)] += 1
    for fp in board.footprints.values():
        for pad in fp.pads:
            p = (round(pad.pos.x, 4), round(pad.pos.y, 4))
            degree[(pad.net_id, fp.layer, p)] += 3
    for v in vias:
        vp = (round(v.pos.x, 4), round(v.pos.y, 4))
        for lyr in v.layers:
            degree[(v.net_id, lyr, vp)] += 1

    out: List[TraceSegment] = []
    for s in segments:
        pa = (round(s.start.x, 4), round(s.start.y, 4))
        if (
            out
            and degree[(s.net_id, s.layer, pa)] == 2
            and out[-1].net_id == s.net_id
            and out[-1].layer == s.layer
            and abs(out[-1].width_mm - s.width_mm) <= 1e-6
            and (round(out[-1].end.x, 4), round(out[-1].end.y, 4)) == pa
        ):
            p = out[-1].start
            a = s.start
            b = s.end
            cross = abs((b.x - a.x) * (a.y - p.y) - (b.y - a.y) * (a.x - p.x))
            if cross < 1e-6:
                out[-1] = TraceSegment(
                    net_id=s.net_id,
                    layer=s.layer,
                    start=p,
                    end=b,
                    width_mm=s.width_mm,
                )
                continue
        out.append(s)
    return out


def prune_and_merge_barrels_raw(
    paths: PathMap,
    board: BoardModel,
    *,
    merge_radius_mm: float = 0.50,
    via_cost: float = 18.0,
    grid_scale: float = 10.0,
) -> Dict[int, List[List[GridCoord]]]:
    """Collapse near-coincident breakout via barrels and prune to exact ``U1 -> pad`` trees."""
    ctrl_ref, _ = _discover_controller_and_drams(board)
    merge_grid = max(1.0, merge_radius_mm * grid_scale)
    result: Dict[int, List[List[GridCoord]]] = {}

    for key, legs in paths.items():
        net_id = _resolve_net_id(board, key)
        g = nx.Graph()
        for leg in legs:
            for raw_a, raw_b in zip(leg, leg[1:]):
                a = _to_grid_coord(raw_a, grid_scale)
                b = _to_grid_coord(raw_b, grid_scale)
                dx, dy, dz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
                m = max(abs(dx), abs(dy), abs(dz))
                if m == 0:
                    continue
                if dx and dy and abs(dx) != abs(dy):
                    # Non-octilinear raw leg: add direct edge preserving length
                    g.add_edge(a, b, cost=via_cost if dz else hypot(dx, dy))
                    continue
                p = a
                step_cost = via_cost if dz else hypot(dx, dy) / m
                for k in range(1, m + 1):
                    q = (a[0] + dx * k // m, a[1] + dy * k // m, a[2] + dz * k // m)
                    g.add_edge(p, q, cost=step_cost)
                    p = q

        # Collapse near-coincident via barrels (< merge_radius_mm) onto the first kept barrel
        barrels = [(a[0], a[1]) for a, b in g.edges if a[2] != b[2]]
        kept: List[Tuple[int, int]] = []
        for x, y in barrels:
            near = next(((u, v) for u, v in kept if hypot(u - x, v - y) < merge_grid), None)
            if near is None:
                kept.append((x, y))
                continue
            u, v = near
            if g.has_edge((x, y, 0), (x, y, 1)):
                g.remove_edge((x, y, 0), (x, y, 1))
            for z in (0, 1):
                a_pt = (x, y, z)
                while a_pt != (u, v, z):
                    step_x = (1 if u > a_pt[0] else -1 if u < a_pt[0] else 0)
                    step_y = (1 if v > a_pt[1] else -1 if v < a_pt[1] else 0)
                    b_pt = (a_pt[0] + step_x, a_pt[1] + step_y, z)
                    g.add_edge(a_pt, b_pt, cost=hypot(step_x, step_y))
                    a_pt = b_pt

        pads = board.get_pads_by_net(net_id)
        if not pads:
            result[net_id] = []
            continue

        terms: List[GridCoord] = []
        src_node: Optional[GridCoord] = None
        for p in pads:
            z = _LAYER_IDX.get(board.footprints[p.footprint_ref].layer, 0)
            tc = (int(round(p.pos.x * grid_scale)), int(round(p.pos.y * grid_scale)), z)
            terms.append(tc)
            if p.footprint_ref == ctrl_ref:
                src_node = tc
        if src_node is None:
            src_node = terms[0]
        if src_node not in g:
            result[net_id] = []
            continue

        routes = nx.single_source_dijkstra_path(g, src_node, weight="cost")
        tree = nx.Graph()
        for tc in terms:
            if tc in routes:
                nx.add_path(tree, routes[tc])

        nodes = set(terms) | {q for q in tree if tree.degree[q] != 2}
        clean: List[List[GridCoord]] = []
        for a in sorted(nodes):
            if a not in tree:
                continue
            for b in tree[a]:
                leg_pts = [a, b]
                while b not in nodes:
                    b = next(i for i in tree[b] if i != leg_pts[-2])
                    leg_pts.append(b)
                if a < b:
                    clean.append(leg_pts)
        result[net_id] = clean
    return result


def prune_and_merge_barrels(
    paths: PathMap,
    board: BoardModel,
    *,
    xcfg: Optional[XPConfig] = None,
    merge_radius_mm: float = 0.50,
    via_cost: float = 18.0,
    grid_scale: float = 10.0,
) -> Tuple[List[TraceSegment], List[Via]]:
    """Prune paths to exact shortest-path trees, merge breakout barrels, and unpack copper."""
    cfg = xcfg or XPConfig()
    clean_trees = prune_and_merge_barrels_raw(
        paths, board, merge_radius_mm=merge_radius_mm, via_cost=via_cost, grid_scale=grid_scale
    )
    segs: List[TraceSegment] = []
    vias: List[Via] = []
    seen_vias: Set[Tuple[int, float, float]] = set()
    inv_s = 1.0 / grid_scale

    for net_id, legs in clean_trees.items():
        w = _nominal_width_for_net(board, net_id, cfg)
        seen_edges: Set[Tuple[GridCoord, GridCoord]] = set()
        for leg in legs:
            for a, b in zip(leg, leg[1:]):
                if a[2] != b[2]:
                    vx, vy = round(a[0] * inv_s, 4), round(a[1] * inv_s, 4)
                    vkey = (net_id, vx, vy)
                    if vkey not in seen_vias:
                        seen_vias.add(vkey)
                        vias.append(
                            Via(
                                net_id=net_id,
                                pos=Point2D(vx, vy),
                                pad_mm=cfg.via_pad_mm,
                                drill_mm=cfg.via_drill_mm,
                                layers=_LAYERS,
                                role="signal",
                            )
                        )
                    continue
                ekey = (a, b) if a <= b else (b, a)
                if ekey in seen_edges:
                    continue
                seen_edges.add(ekey)
                segs.append(
                    TraceSegment(
                        net_id=net_id,
                        layer=_LAYERS[a[2]],
                        start=Point2D(round(a[0] * inv_s, 4), round(a[1] * inv_s, 4)),
                        end=Point2D(round(b[0] * inv_s, 4), round(b[1] * inv_s, 4)),
                        width_mm=w,
                    )
                )

    merged_segs = _merge_colinear_segments(segs, board, vias)
    return merged_segs, vias


# ---------------------------------------------------------------------------
# 2. 3-Round Vectorized STRtree Safe Trace Width Restoration
# ---------------------------------------------------------------------------


def maximize_safe_trace_widths(
    segs: Sequence[TraceSegment],
    vias: Sequence[Via],
    board: BoardModel,
    xcfg: XPConfig,
    *,
    rounds: int = 3,
    trace_clearance_mm: Optional[float] = None,
    via_clearance_mm: float = 0.10,
    merge_colinear: bool = True,
) -> List[TraceSegment]:
    """Restore trace widths up to full controlled-impedance width via vectorized ``STRtree``.

    Runs ``rounds`` relaxation passes because necking down one pinched segment can free
    clearance for its neighbor to return to full ``0.140 mm`` SE / ``0.120 mm`` diff.
    """
    if not segs:
        return []
    tr_clr = xcfg.min_clearance_mm if trace_clearance_mm is None else trace_clearance_mm
    ddr_net_ids = {s.net_id for s in segs} | {v.net_id for v in vias}

    # Build centerline object table: [pads, support segs, support vias, ddr vias, ddr segs]
    obj_nets: List[int] = []
    obj_layers: List[int] = []  # 0=F.Cu, 1=B.Cu, 2=via(both), 3=inner
    obj_geos: List[Any] = []
    obj_radii: List[float] = []

    for fp in board.footprints.values():
        lyr = _LAYER_IDX.get(fp.layer, 3)
        for p in fp.pads:
            obj_nets.append(p.net_id)
            obj_layers.append(lyr)
            obj_geos.append(Point(p.pos.x, p.pos.y))
            obj_radii.append(_pad_radius_mm(board, fp.reference, p.size_mm))

    for s in board.segments:
        if s.net_id in ddr_net_ids:
            continue
        obj_nets.append(-1)  # fixed support copper
        obj_layers.append(_LAYER_IDX.get(s.layer, 3))
        obj_geos.append(s.to_centerline())
        obj_radii.append(0.5 * s.width_mm)

    for v in board.vias:
        if v.net_id in ddr_net_ids:
            continue
        obj_nets.append(-1)
        obj_layers.append(2)
        obj_geos.append(Point(v.pos.x, v.pos.y))
        obj_radii.append(0.5 * v.pad_mm)

    start_ddr = len(obj_geos)
    for v in vias:
        obj_nets.append(v.net_id)
        obj_layers.append(2)
        obj_geos.append(Point(v.pos.x, v.pos.y))
        obj_radii.append(0.5 * v.pad_mm)

    cut = len(obj_geos)
    target_radii = np.array([0.5 * _nominal_width_for_net(board, s.net_id, xcfg) for s in segs], dtype=float)
    for s, tr in zip(segs, target_radii):
        obj_nets.append(s.net_id)
        obj_layers.append(_LAYER_IDX.get(s.layer, 3))
        obj_geos.append(s.to_centerline())
        obj_radii.append(float(tr))

    nets_arr = np.asarray(obj_nets, dtype=int)
    layers_arr = np.asarray(obj_layers, dtype=int)
    geos_arr = np.asarray(obj_geos, dtype=object)
    radii_arr = np.asarray(obj_radii, dtype=float)

    search_dist = max(0.80, 2.0 * xcfg.se_width_mm + xcfg.clock_gap_mm)
    tree = STRtree(geos_arr)
    q_i, q_j = tree.query(geos_arr[start_ddr:], predicate="dwithin", distance=search_dist)
    q_i = q_i + start_ddr

    layer_conflict = (layers_arr[q_i] == layers_arr[q_j]) | (layers_arr[q_i] == 2) | (layers_arr[q_j] == 2)
    diff_net_or_two_vias = (nets_arr[q_i] != nets_arr[q_j]) | (
        (layers_arr[q_i] == 2) & (layers_arr[q_j] == 2) & (q_i != q_j)
    )
    mask = layer_conflict & diff_net_or_two_vias
    q_i, q_j = q_i[mask], q_j[mask]

    if len(q_i) > 0:
        req_gap = np.where((layers_arr[q_i] == 2) | (layers_arr[q_j] == 2), via_clearance_mm, tr_clr)
        clr = distance(geos_arr[q_i], geos_arr[q_j]) - req_gap
        # Ladder of discrete manufacturing widths capped by each net's nominal width
        ladder_max = max(float(xcfg.se_width_mm), float(xcfg.diff_width_mm))
        r_floor = 0.5 * xcfg.dram_neck_width_mm
        for _ in range(max(1, rounds)):
            room = np.full(len(geos_arr), 10.0, dtype=float)
            np.minimum.at(room, q_i, clr - radii_arr[q_j])
            rc = room[cut:]
            # Support both 3313 (0.140/0.120) and wider 7628 (0.340/0.200) cleanly!
            new_r = np.where(
                rc >= target_radii - 1e-6,
                target_radii,
                np.where(
                    rc >= 0.069999,
                    np.minimum(target_radii, 0.070),
                    np.where(
                        rc >= 0.059999,
                        np.minimum(target_radii, 0.060),
                        np.where(
                            rc >= 0.049999,
                            np.minimum(target_radii, 0.050),
                            np.minimum(target_radii, r_floor),
                        ),
                    ),
                ),
            )
            # For wide stackups like 7628, allow continuous step-down when below nominal
            if ladder_max > 0.16:
                new_r = np.where(
                    rc >= target_radii - 1e-6,
                    target_radii,
                    np.clip(np.floor(rc * 200.0) / 200.0, r_floor, target_radii),
                )
            radii_arr[cut:] = new_r

    widened = [
        TraceSegment(
            net_id=s.net_id,
            layer=s.layer,
            start=s.start,
            end=s.end,
            width_mm=round(float(2.0 * radii_arr[cut + idx]), 4),
            is_neckdown=(2.0 * radii_arr[cut + idx] < 2.0 * target_radii[idx] - 1e-4),
            is_meander=s.is_meander,
        )
        for idx, s in enumerate(segs)
    ]
    if merge_colinear:
        return _merge_colinear_segments(widened, board, vias)
    return widened


# ---------------------------------------------------------------------------
# 3. Sparse HiGHS LP Continuous Channel Spreading & Pre-Tuning
# ---------------------------------------------------------------------------


class _SparseLP:
    """Compact HiGHS LP builder mirroring ``baseline_codex/spread.py``."""

    def __init__(self) -> None:
        self.cost: List[float] = []
        self.bounds: List[Tuple[Optional[float], Optional[float]]] = []
        self.rows: List[int] = []
        self.cols: List[int] = []
        self.vals: List[float] = []
        self.rhs: List[float] = []

    def var(self, weight: float = 0.0, low: Optional[float] = 0.0, high: Optional[float] = None) -> int:
        self.cost.append(weight)
        self.bounds.append((low, high))
        return len(self.cost) - 1

    def limit(self, expr: Sequence[Tuple[int, float]], bound: float, weight: float = 0.0) -> None:
        if not expr:
            return
        row_idx = len(self.rhs)
        items = list(expr)
        if weight > 0.0:
            items.append((self.var(weight), -1.0))
        for col, val in items:
            if val != 0.0:
                self.rows.append(row_idx)
                self.cols.append(col)
                self.vals.append(val)
        self.rhs.append(bound)

    def solve(self) -> Optional[np.ndarray]:
        if not self.cost or not self.rhs:
            return np.zeros(len(self.cost), dtype=float)
        mat = coo_matrix(
            (self.vals, (self.rows, self.cols)),
            shape=(len(self.rhs), len(self.cost)),
        ).tocsr()
        res = linprog(self.cost, A_ub=mat, b_ub=self.rhs, bounds=self.bounds, method="highs")
        if not res.success:
            return None
        return res.x


def _compute_ndram_deficits(
    board: BoardModel,
    segs: Sequence[TraceSegment],
    vias: Sequence[Via],
    xcfg: XPConfig,
) -> Tuple[Dict[Tuple[int, str], float], Dict[int, List[Tuple[int, str]]]]:
    """Compute generalized ``N``-DRAM (``U2..U5``, ``BYTE0..7``) length deficits (mm) and edge->sink map."""
    ctrl_ref, dram_refs = _discover_controller_and_drams(board)
    se_ps_mm = 6.20 if "7628" in xcfg.stackup_preset else 6.06
    via_ps = 10.5

    graphs: Dict[int, nx.Graph] = defaultdict(nx.Graph)
    for idx, s in enumerate(segs):
        pa = (s.layer, round(s.start.x, 4), round(s.start.y, 4))
        pb = (s.layer, round(s.end.x, 4), round(s.end.y, 4))
        graphs[s.net_id].add_edge(pa, pb, idx=idx, weight=s.length_mm * se_ps_mm)
    for v in vias:
        p0 = ("F.Cu", round(v.pos.x, 4), round(v.pos.y, 4))
        p1 = ("B.Cu", round(v.pos.x, 4), round(v.pos.y, 4))
        graphs[v.net_id].add_edge(p0, p1, idx=None, weight=via_ps)

    def _pad_node(net_id: int, ref: str) -> Optional[Tuple[str, float, float]]:
        for p in board.get_pads_by_net(net_id):
            if p.footprint_ref == ref:
                lyr = board.footprints[ref].layer
                return (lyr, round(p.pos.x, 4), round(p.pos.y, 4))
        return None

    def _nearest_node(g: nx.Graph, target: Tuple[str, float, float]) -> Optional[Tuple[str, float, float]]:
        if target in g:
            return target
        best: Optional[Tuple[str, float, float]] = None
        best_d = 0.08
        for node in g.nodes:
            if node[0] != target[0]:
                continue
            d = hypot(node[1] - target[1], node[2] - target[2])
            if d < best_d:
                best_d = d
                best = node
        return best

    def _delay_to_dram(net_id: int, ref: str) -> Optional[Tuple[float, List[Tuple[str, float, float]]]]:
        g = graphs.get(net_id)
        if not g:
            return None
        s_raw = _pad_node(net_id, ctrl_ref)
        t_raw = _pad_node(net_id, ref)
        if s_raw is None or t_raw is None:
            return None
        sn = _nearest_node(g, s_raw)
        tn = _nearest_node(g, t_raw)
        if sn is None or tn is None:
            return None
        try:
            path = nx.shortest_path(g, sn, tn, weight="weight")
        except nx.NetworkXNoPath:
            return None
        delay = sum(g[a][b]["weight"] for a, b in zip(path, path[1:]))
        return delay, path

    # Reference delays: DQS pair avg per byte lane, CK pair avg for ACC
    dqs_ref_ps: Dict[Tuple[int, str], float] = {}
    for lid, bl in board.ddr_groups.byte_lanes.items():
        if bl.dqs_pair is None:
            continue
        for ref in dram_refs:
            rp = _delay_to_dram(bl.dqs_pair.pos_net_id, ref)
            rn = _delay_to_dram(bl.dqs_pair.neg_net_id, ref)
            if rp is not None and rn is not None:
                dqs_ref_ps[(lid, ref)] = 0.5 * (rp[0] + rn[0])

    ck_ref_ps: Dict[str, float] = {}
    if board.ddr_groups.clock_pairs:
        ck = board.ddr_groups.clock_pairs[0]
        for ref in dram_refs:
            rp = _delay_to_dram(ck.pos_net_id, ref)
            rn = _delay_to_dram(ck.neg_net_id, ref)
            if rp is not None and rn is not None:
                ck_ref_ps[ref] = 0.5 * (rp[0] + rn[0])

    need: Dict[Tuple[int, str], float] = {}
    sinks: Dict[int, List[Tuple[int, str]]] = defaultdict(list)
    all_target_nets = sorted({s.net_id for s in segs})

    for nid in all_target_nets:
        spec = board.ddr_groups.get(nid)
        short = spec.name.removeprefix("DDR_")
        if _is_diff_net(board, nid) or short.startswith("DRST"):
            continue
        for ref in dram_refs:
            res = _delay_to_dram(nid, ref)
            if res is None:
                continue
            delay, path = res
            if spec.byte_lane_id is not None:
                target_ps = dqs_ref_ps.get((spec.byte_lane_id, ref))
            else:
                target_ps = ck_ref_ps.get(ref)
            if target_ps is None:
                continue
            need[(nid, ref)] = (target_ps - delay) / se_ps_mm
            g = graphs[nid]
            for a, b in zip(path, path[1:]):
                idx = g[a][b]["idx"]
                if idx is not None:
                    sinks[idx].append((nid, ref))

    return need, sinks


def _proj(pt_var: Optional[int], cx: float, cy: float) -> List[Tuple[int, float]]:
    if pt_var is None:
        return []
    return [(pt_var, cx), (pt_var + 1, cy)]


def lp_channel_spread_and_pretune(
    board: BoardModel,
    segs: Sequence[TraceSegment],
    vias: Sequence[Via],
    xcfg: XPConfig,
    *,
    reach_mm: float = 0.85,
    lock_diff_pairs: bool = True,
    pretune_timing: bool = True,
    widen_after: bool = True,
) -> List[TraceSegment]:
    """Spread parallel tracks toward ``3W/4W/5W`` & pre-tune deficits via sparse HiGHS LP.

    Preserves every track's octilinear direction (``perp == 0``), layer changes, pad/via
    positions, and coupled ``CK/DQS`` rails. Automatically finishes with
    ``maximize_safe_trace_widths`` so newly opened space upgrades tracks back to nominal width.
    """
    if not segs:
        return []

    need, sinks = _compute_ndram_deficits(board, segs, vias, xcfg) if pretune_timing else ({}, {})
    ddr_net_ids = {s.net_id for s in segs} | {v.net_id for v in vias}

    # Fixed pad & via vertex keys
    fixed: Set[Tuple[int, float, float]] = {
        (v.net_id, round(v.pos.x, 4), round(v.pos.y, 4)) for v in vias
    }
    for fp in board.footprints.values():
        for p in fp.pads:
            fixed.add((p.net_id, round(p.pos.x, 4), round(p.pos.y, 4)))

    # Build combined obstacle index: [ddr segs (0..m-1), ddr vias, fixed pads, support segs/vias]
    m = len(segs)
    obs_nets: List[int] = [s.net_id for s in segs]
    obs_layers: List[int] = [_LAYER_IDX.get(s.layer, 3) for s in segs]
    obs_geos: List[Any] = [s.to_centerline() for s in segs]
    obs_radii: List[float] = [0.5 * s.width_mm for s in segs]

    for v in vias:
        obs_nets.append(v.net_id)
        obs_layers.append(2)
        obs_geos.append(Point(v.pos.x, v.pos.y))
        obs_radii.append(0.5 * v.pad_mm)
    for fp in board.footprints.values():
        lyr = _LAYER_IDX.get(fp.layer, 3)
        for p in fp.pads:
            obs_nets.append(p.net_id)
            obs_layers.append(lyr)
            obs_geos.append(Point(p.pos.x, p.pos.y))
            obs_radii.append(_pad_radius_mm(board, fp.reference, p.size_mm))
    for s in board.segments:
        if s.net_id in ddr_net_ids:
            continue
        obs_nets.append(-1)
        obs_layers.append(_LAYER_IDX.get(s.layer, 3))
        obs_geos.append(s.to_centerline())
        obs_radii.append(0.5 * s.width_mm)
    for v in board.vias:
        if v.net_id in ddr_net_ids:
            continue
        obs_nets.append(-1)
        obs_layers.append(2)
        obs_geos.append(Point(v.pos.x, v.pos.y))
        obs_radii.append(0.5 * v.pad_mm)

    nets_arr = np.asarray(obs_nets, dtype=int)
    layers_arr = np.asarray(obs_layers, dtype=int)
    geos_arr = np.asarray(obs_geos, dtype=object)
    radii_arr = np.asarray(obs_radii, dtype=float)
    tree = STRtree(geos_arr)

    lp = _SparseLP()
    nodes: Dict[Tuple[int, str, float, float], int] = {}

    def _var(net_id: int, layer: str, pt: Point2D) -> Optional[int]:
        pk = (net_id, round(pt.x, 4), round(pt.y, 4))
        if pk in fixed:
            return None
        if lock_diff_pairs and _is_diff_net(board, net_id):
            return None
        k = (net_id, layer, pk[1], pk[2])
        if k in nodes:
            return nodes[k]
        i = lp.var(0.0, -reach_mm, reach_mm)
        lp.var(0.0, -reach_mm, reach_mm)
        for coord_var in (i, i + 1):
            lp.limit([(coord_var, 1.0)], 0.0, 0.07)
            lp.limit([(coord_var, -1.0)], 0.0, 0.07)
        nodes[k] = i
        return i

    travel: Dict[Tuple[int, str], List[Tuple[int, float]]] = defaultdict(list)
    ends: List[Tuple[Optional[int], Optional[int]]] = []
    sizes: List[float] = []

    for idx, s in enumerate(segs):
        u = _var(s.net_id, s.layer, s.start)
        v = _var(s.net_id, s.layer, s.end)
        ends.append((u, v))
        dx = s.end.x - s.start.x
        dy = s.end.y - s.start.y
        length = hypot(dx, dy)
        sizes.append(length)
        if length <= 1e-9:
            continue
        ux, uy = dx / length, dy / length
        # Preserve exact octilinear track direction (perp == 0)
        perp = _proj(v, -uy, ux) + _proj(u, uy, -ux)
        if perp:
            lp.limit(perp, 0.0)
            lp.limit([(c, -val) for c, val in perp], 0.0)
        change = _proj(v, ux, uy) + _proj(u, -ux, -uy)
        if change:
            lp.limit([(c, -val) for c, val in change], max(0.0, length - 0.22))
            for sink in sinks.get(idx, []):
                travel[sink].extend(change)

    # Pre-tune sink timing deficits softly
    for sink, delta in travel.items():
        mm = need[sink]
        wt = 14.0 if _is_data_net(board, sink[0]) else 3.0
        lp.limit(delta, mm + 0.55, wt)
        lp.limit([(c, -val) for c, val in delta], -mm + 0.55, wt)

    # Linearized closest-point normal clearance constraints
    query_d = 2.0 * reach_mm * (2.0 ** 0.5) + max(0.84, xcfg.se_width_mm + xcfg.clock_gap_mm)
    q_i, q_j = tree.query(geos_arr[:m], predicate="dwithin", distance=query_d)
    keep = (q_i < q_j) & ((layers_arr[q_i] == layers_arr[q_j]) | (layers_arr[q_j] == 2))
    q_i, q_j = q_i[keep], q_j[keep]

    if len(q_i) > 0:
        joins = shortest_line(geos_arr[q_i], geos_arr[q_j])
        axes = get_coordinates(joins).reshape((-1, 2, 2))
        inner = np.array([_in_bga_collar(board, s.midpoint) for s in segs], dtype=bool)
        se_nom = xcfg.se_width_mm
        c2c_3w = se_nom + xcfg.intra_group_gap_mm
        c2c_4w = se_nom + xcfg.inter_group_gap_mm
        c2c_5w = se_nom + xcfg.clock_gap_mm

        for a, b, axis in zip(q_i, q_j, axes):
            ua_va = ends[a]
            ub_vb = ends[b] if b < m else (None, None)
            if ua_va == (None, None) and ub_vb == (None, None):
                continue
            ax = float(axis[1][0] - axis[0][0])
            ay = float(axis[1][1] - axis[0][1])
            d = hypot(ax, ay)
            if d < 1e-6:
                continue
            fixed_obs = b >= m
            same_net = nets_arr[a] == nets_arr[b]
            edge = 0.10 if layers_arr[b] == 2 else xcfg.min_clearance_mm
            hard = min(d, float(radii_arr[a] + radii_arr[b] + edge + 0.002))
            target = hard
            if same_net:
                hard = target = min(d, 0.40)
            elif not fixed_obs:
                esc = bool(inner[a] or inner[b])
                if esc:
                    target = max(hard, 0.238)
                elif _is_diff_net(board, int(nets_arr[a])) or _is_diff_net(board, int(nets_arr[b])):
                    sn_a = _net_name(board, int(nets_arr[a])).removeprefix("DDR_")
                    sn_b = _net_name(board, int(nets_arr[b])).removeprefix("DDR_")
                    if sn_a.startswith("CK_") or sn_b.startswith("CK_"):
                        target = c2c_5w
                    else:
                        target = c2c_4w
                else:
                    target = c2c_3w
            if d - target > 2.0 * reach_mm * (2.0 ** 0.5):
                continue

            def _side(k: int, sign: float) -> List[Tuple[int, float]]:
                if k >= m:
                    return []
                p_pt, q_pt = segs[k].start, segs[k].end
                proj_s = (p_pt.x - q_pt.x) * ax + (p_pt.y - q_pt.y) * ay
                v_idx = ends[k][0 if proj_s * sign >= 0.0 else 1]
                return _proj(v_idx, ax * sign / d, ay * sign / d)

            sep = _side(int(a), 1.0) + _side(int(b), -1.0)
            lp.limit(sep, d - hard)
            if target > hard + 1e-5:
                wt_sp = 1.0 + min(4.0, min(sizes[int(a)], sizes[int(b)] if b < m else sizes[int(a)]))
                lp.limit(sep, d - target, wt_sp)

    sol = lp.solve()
    if sol is None:
        out = list(segs)
    else:
        def _shifted(pt: Point2D, v_idx: Optional[int]) -> Point2D:
            if v_idx is None:
                return pt
            return Point2D(
                round(float(pt.x + sol[v_idx]), 6),
                round(float(pt.y + sol[v_idx + 1]), 6),
            )

        out = [
            TraceSegment(
                net_id=s.net_id,
                layer=s.layer,
                start=_shifted(s.start, u),
                end=_shifted(s.end, v),
                width_mm=s.width_mm,
                is_neckdown=s.is_neckdown,
                is_meander=s.is_meander,
            )
            for s, (u, v) in zip(segs, ends)
        ]

    if widen_after:
        return maximize_safe_trace_widths(out, vias, board, xcfg)
    return out


# ---------------------------------------------------------------------------
# 4. Idempotent KiCad 10 Refilled Plane Persistence
# ---------------------------------------------------------------------------


def save_filled_planes(
    pcb_path: Union[str, Path],
    *,
    kicad_cli: Optional[Union[str, Path]] = None,
    temp_dir: Optional[Union[str, Path]] = None,
) -> Path:
    """Persist KiCad 10 refilled ``(filled_polygon ...)`` inner planes inside ``pcb_path``.

    Uses a temporary workspace with ``--refill-zones --save-board`` so numeric net IDs
    and board headers stay intact, and strips any stale ``(filled_polygon ...)`` entries
    so repeated calls are 100% idempotent.
    """
    dest = Path(pcb_path)
    exe = str(kicad_cli) if kicad_cli is not None else find_kicad_cli()
    if not exe:
        raise RuntimeError("kicad-cli not found; cannot persist filled planes")

    with tempfile.TemporaryDirectory(dir=str(temp_dir) if temp_dir is not None else None) as ws:
        ws_path = Path(ws)
        scratch_pcb = ws_path / dest.name
        shutil.copyfile(dest, scratch_pcb)
        pro_src = dest.with_suffix(".kicad_pro")
        if pro_src.exists():
            shutil.copyfile(pro_src, scratch_pcb.with_suffix(".kicad_pro"))
        subprocess.run(
            [
                exe, "pcb", "drc",
                "--refill-zones", "--save-board",
                "--format", "json",
                "--output", str(scratch_pcb.with_suffix(".json")),
                str(scratch_pcb),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        filled = loads_sexp(scratch_pcb.read_text(encoding="utf-8"))

    lookup: Dict[str, Any] = {}
    for z in find_all_children(filled, "zone"):
        uid_node = find_child(z, "uuid")
        if uid_node is not None and len(uid_node) >= 2:
            lookup[str(uid_node[1])] = z

    original = loads_sexp(dest.read_text(encoding="utf-8"))
    for zone in find_all_children(original, "zone"):
        uid_node = find_child(zone, "uuid")
        if uid_node is None or str(uid_node[1]) not in lookup:
            continue
        updated = lookup[str(uid_node[1])]
        polygons = find_all_children(updated, "filled_polygon")
        orig_layer = find_child(zone, "layer")
        upd_layer = find_child(updated, "layer")
        if not polygons or (orig_layer and upd_layer and orig_layer[1] != upd_layer[1]):
            raise ValueError(f"Missing or mismatched plane fill on zone uuid={uid_node[1]}")
        # Remove any existing filled_polygon / filled_areas_thickness for idempotency
        zone[:] = [
            child
            for child in zone
            if not (isinstance(child, list) and child and str(child[0]) in ("filled_polygon", "filled_areas_thickness"))
        ]
        fill_node = find_child(zone, "fill")
        if fill_node is not None:
            zone.insert(zone.index(fill_node), loads_sexp("(filled_areas_thickness no)"))
        zone.extend(polygons)

    dest.write_text(dumps_sexp(original) + "\n", encoding="utf-8")
    return dest


# ---------------------------------------------------------------------------
# 5. Dual-DRC + 100% Sink-Path Reachability Gate
# ---------------------------------------------------------------------------


@dataclass
class DualDrcReport:
    """Result of ``require_connected_dual_drc`` (as-saved + refilled + sink-path audit)."""

    pcb_path: str
    passed: bool
    as_saved: Dict[str, Any]
    refilled: Dict[str, Any]
    ddr_net_count: int
    measured_sink_paths: int
    expected_sink_paths: int
    missing_paths: List[Tuple[str, str]] = field(default_factory=list)
    audit_passed: bool = False
    diagnostics: Dict[str, Any] = field(default_factory=dict)


def _run_kicad_drc_once(
    pcb_path: Path,
    *,
    refill: bool,
    exe: str,
    out_dir: Path,
) -> Dict[str, Any]:
    out_json = out_dir / (pcb_path.stem + (".drc.json" if refill else ".saved.drc.json"))
    args = [exe, "pcb", "drc", "--format", "json"]
    if refill:
        args.append("--refill-zones")
    args.extend(["--severity-all", "--output", str(out_json), str(pcb_path)])
    subprocess.run(args, check=True, capture_output=True, text=True)
    data = json.loads(out_json.read_text(encoding="utf-8"))
    return {
        "errors": sum(1 for x in data.get("violations", []) if x.get("severity") == "error"),
        "opens": len(data.get("unconnected_items", [])),
        "warnings": dict(Counter(x.get("type", "unknown") for x in data.get("violations", []) if x.get("severity") == "warning")),
        "json_path": str(out_json),
    }


def _expected_sink_count(board: BoardModel) -> Tuple[int, List[Tuple[int, str]]]:
    """Count exact ``(net_id, sink_ref)`` pairs from ``U1`` across all high-speed DDR nets."""
    ctrl_ref, _ = _discover_controller_and_drams(board)
    pairs: List[Tuple[int, str]] = []
    for nid in sorted(board.ddr_groups.all_ddr_net_ids):
        refs = sorted({p.footprint_ref for p in board.get_pads_by_net(nid)} - {ctrl_ref})
        for r in refs:
            pairs.append((nid, r))
    return len(pairs), pairs


def _check_all_sink_paths(
    board: BoardModel,
    config: Optional[RouterConfig] = None,
) -> Tuple[int, List[Tuple[str, str]], bool]:
    """Reconstruct exact ``U1 -> sink`` copper paths for every DDR net & sink."""
    ctrl_ref, _ = _discover_controller_and_drams(board)
    ddr_ids = board.ddr_groups.all_ddr_net_ids
    graphs: Dict[int, nx.Graph] = defaultdict(nx.Graph)
    for s in board.segments:
        if s.net_id not in ddr_ids:
            continue
        pa = (s.layer, round(s.start.x, 3), round(s.start.y, 3))
        pb = (s.layer, round(s.end.x, 3), round(s.end.y, 3))
        graphs[s.net_id].add_edge(pa, pb, weight=s.length_mm)
    for v in board.vias:
        if v.net_id not in ddr_ids:
            continue
        vp = (round(v.pos.x, 3), round(v.pos.y, 3))
        for i in range(len(v.layers)):
            for j in range(i + 1, len(v.layers)):
                graphs[v.net_id].add_edge((v.layers[i], vp[0], vp[1]), (v.layers[j], vp[0], vp[1]), weight=0.1)

    def _nearest(g: nx.Graph, lyr: str, x: float, y: float) -> Optional[Tuple[str, float, float]]:
        best: Optional[Tuple[str, float, float]] = None
        best_d = 0.08
        for node in g.nodes:
            if node[0] != lyr:
                continue
            d = hypot(node[1] - x, node[2] - y)
            if d < best_d:
                best_d = d
                best = node
        return best

    reached = 0
    missing: List[Tuple[str, str]] = []
    for nid in sorted(ddr_ids):
        name = _net_name(board, nid)
        pads = board.get_pads_by_net(nid)
        src_pad = next((p for p in pads if p.footprint_ref == ctrl_ref), None)
        g = graphs.get(nid)
        if src_pad is None or g is None:
            for p in pads:
                if p.footprint_ref != ctrl_ref:
                    missing.append((name, p.footprint_ref))
            continue
        sn = _nearest(g, board.footprints[ctrl_ref].layer, src_pad.pos.x, src_pad.pos.y)
        for p in pads:
            if p.footprint_ref == ctrl_ref:
                continue
            tn = _nearest(g, board.footprints[p.footprint_ref].layer, p.pos.x, p.pos.y)
            if sn is not None and tn is not None and nx.has_path(g, sn, tn):
                reached += 1
            else:
                missing.append((name, p.footprint_ref))

    audit_ok = False
    if config is not None:
        try:
            audit_ok = bool(audit_board(board, config).passed)
        except Exception:
            audit_ok = False
    return reached, missing, audit_ok


def require_connected_dual_drc(
    pcb_path: Union[str, Path],
    *,
    expected_sink_paths: Optional[int] = None,
    kicad_cli: Optional[Union[str, Path]] = None,
    mode: Optional[TopologyMode] = None,
    config: Optional[RouterConfig] = None,
    output_dir: Optional[Union[str, Path]] = None,
) -> DualDrcReport:
    """Enforce ``0`` DRC errors & ``0`` opens BOTH ``as-saved`` AND ``--refill-zones``.

    Also verifies ``100%`` reconstructible ``U1 -> sink`` paths across every high-speed
    DDR net (automatically expecting ``125/125`` on Zynq-7020 and ``223/223`` on ``7K325T``).
    """
    path = Path(pcb_path)
    exe = str(kicad_cli) if kicad_cli is not None else find_kicad_cli()
    if not exe:
        raise RuntimeError("kicad-cli not found; cannot run dual-DRC verification")

    if output_dir is not None:
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        as_saved = _run_kicad_drc_once(path, refill=False, exe=exe, out_dir=out_dir)
        refilled = _run_kicad_drc_once(path, refill=True, exe=exe, out_dir=out_dir)
    else:
        with tempfile.TemporaryDirectory() as ws:
            ws_dir = Path(ws)
            as_saved = _run_kicad_drc_once(path, refill=False, exe=exe, out_dir=ws_dir)
            refilled = _run_kicad_drc_once(path, refill=True, exe=exe, out_dir=ws_dir)

    for label, res in (("refilled", refilled), ("as saved", as_saved)):
        if res["errors"] or res["opens"]:
            raise ValueError(
                f"{path.name} ({label}): {res['errors']} errors, {res['opens']} opens. "
                "Stopping before any further tuning."
            )

    board = read_kicad_pcb(path)
    if config is None and mode is not None:
        config = RouterConfig()
        config.topology.addr_cmd_ctrl_clock.mode = mode

    auto_expected, _ = _expected_sink_count(board)
    target_paths = auto_expected if expected_sink_paths is None else expected_sink_paths
    reached, missing, audit_ok = _check_all_sink_paths(board, config=config)

    if missing or reached < target_paths:
        raise ValueError(
            f"{path.name}: incomplete sink-path reconstruction ({reached}/{target_paths}); "
            f"missing={missing[:10]}"
        )

    return DualDrcReport(
        pcb_path=str(path),
        passed=True,
        as_saved=as_saved,
        refilled=refilled,
        ddr_net_count=len(board.ddr_groups.all_ddr_net_ids),
        measured_sink_paths=reached,
        expected_sink_paths=target_paths,
        missing_paths=missing,
        audit_passed=audit_ok,
    )


__all__ = [
    "DualDrcReport",
    "lp_channel_spread_and_pretune",
    "maximize_safe_trace_widths",
    "prune_and_merge_barrels",
    "prune_and_merge_barrels_raw",
    "require_connected_dual_drc",
    "save_filled_planes",
]
