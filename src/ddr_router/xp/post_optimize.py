"""Generalized N-DRAM post-routing optimizer, plane-fill persister, and dual-DRC gate.

Upgrades for uncontrolled-via (``0.0 mm / 0.0 ps`` per via) 2D-EM calibration & impedance:
  - ``prune_and_merge_barrels``     : preserves intentional ``2``-via ``data()`` stitches
    (``preserve_data_vias=True``) and leaves continuous-mm ``locked_net_ids`` untouched.
  - ``maximize_safe_trace_widths``  : fine ``0.005 mm`` width ladder (``0.0025 mm`` radius step:
    ``0.140, 0.135, 0.130, 0.125, ...`` on ``3313`` catching ``0.130-0.140 mm = 52.9-54.6 Ohm IN_10%``,
    and ``0.340, 0.335, 0.330, ..., 0.300`` on ``7628`` catching ``0.300-0.340 mm = 51.0-54.3 Ohm IN_10%``),
    keeping ``locked_net_ids`` untouched.
  - ``lp_channel_spread_and_pretune``: ``via_delay_ps = 0.0`` + 2D-EM ``em_delay_ps_per_mm``
    joint target clamping, plus ``lock_meanders=True`` + ``reach_mm=1.35`` post-accordion
    isometric crosstalk spreading conserving tuned lengths while keeping ``locked_net_ids`` fixed.
  - ``save_filled_planes``          : idempotently persist KiCad 10 refilled inner planes.
  - ``require_connected_dual_drc``  : strict dual-DRC gate (``0/0`` as-saved & refilled + ``100%`` paths).
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from math import hypot
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union

import networkx as nx
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from shapely import STRtree, affinity, distance, get_coordinates, shortest_line
from shapely.geometry import LineString, Point, box
from shapely.geometry.base import BaseGeometry

from ..config.presets import build_preset_config
from ..config.schema import RouterConfig
from ..eval.em_solver import em_delay_ps_per_mm
from ..io.kicad_reader import (
    _classify_jedec_stem,
    _strip_net_hierarchy_and_prefix,
    read_kicad_pcb,
)
from ..io.sexp_codec import dumps_sexp, find_all_children, find_child, loads_sexp
from ..model.board import BoardModel
from ..model.geometry import Point2D, TraceSegment, Via
from ..model.netlist import SignalClass
from ..topology.base import resolve_dram_order, resolve_source_ref
from ..verify.hs_auditor import audit_board
from ..verify.kicad_drc import DRCReport, copy_drc_bundle, find_kicad_cli, run_kicad_drc
from .types import TopologyMode, XPConfig

_LAYERS: Tuple[str, ...] = (
    "F.Cu",
    "In1.Cu",
    "In2.Cu",
    "In3.Cu",
    "In4.Cu",
    "In5.Cu",
    "In6.Cu",
    "B.Cu",
)
_LAYER_IDX: Dict[str, int] = {lyr: idx for idx, lyr in enumerate(_LAYERS)}
THROUGH_ALL_LAYERS: int = 99
NON_CU_LAYER: int = 98
_VIA_LAYERS: Tuple[str, str] = ("F.Cu", "B.Cu")
_PRESET_WIDTH_CACHE: Dict[Tuple[str, str], Tuple[Dict[str, float], Dict[str, float]]] = {}


def _board_signal_layers(board: BoardModel) -> Tuple[str, ...]:
    """Return ordered copper signal layers (`F.Cu`, `In*.Cu`, `B.Cu`) declared on ``board``."""
    sig = [
        lyr
        for lyr in _LAYERS
        if lyr in board.layers and board.layers[lyr].layer_type == "signal"
    ]
    if len(sig) >= 2:
        return tuple(sig)
    return ("F.Cu", "B.Cu")


def _board_plane_layers(board: BoardModel) -> Set[str]:
    """Return non-signal inner plane copper layers (`In*.Cu`) declared on ``board``."""
    sig_set = set(_board_signal_layers(board))
    if not board.layers:
        return {"In1.Cu", "In2.Cu"} - sig_set
    planes: Set[str] = set()
    for lyr, linfo in board.layers.items():
        if lyr.startswith("In") and lyr.endswith(".Cu") and lyr not in sig_set:
            if linfo.layer_type == "power" or board.get_zones_on_layer(lyr):
                planes.add(lyr)
    return planes


def _pad_layer_code(pad: Any, fp_layer_str: str) -> int:
    """Encode pad layer occupancy (`0..7` single Cu layer, `99` through-all/multi-Cu, `98` non-Cu)."""
    if "*.Cu" in pad.layers or getattr(pad, "pad_type", "") in ("thru_hole", "np_thru_hole"):
        return THROUGH_ALL_LAYERS
    p_lyrs = [_LAYER_IDX[lyr] for lyr in pad.layers if lyr in _LAYER_IDX]
    if len(p_lyrs) > 1:
        return THROUGH_ALL_LAYERS
    if len(p_lyrs) == 1:
        return p_lyrs[0]
    if not pad.layers:
        return _LAYER_IDX.get(fp_layer_str, NON_CU_LAYER)
    return NON_CU_LAYER


def _expand_vias_for_delay_model(
    board: BoardModel,
    segs: Sequence[TraceSegment],
    vias: Sequence[Via],
) -> List[Via]:
    """Build temporary DelayModel via descriptors bridging inner stripline layers (`In2/3/5.Cu`).

    KiCad through-hole vias always persist ``Via.layers == ("F.Cu", "B.Cu")``, whereas
    ``DelayModel.compute_net_flight_time`` connects only ``(via.layers[0], via.layers[1])``.
    When a net routes onto inner stripline layers, this helper emits 1:1 (or chained) layer-pair
    descriptors for DelayModel graph construction without ever altering persisted ``solution.vias``.
    """
    if not vias or not any(s.layer.startswith("In") for s in segs):
        return list(vias)

    segs_by_net: Dict[int, List[TraceSegment]] = defaultdict(list)
    for s in segs:
        if s.layer in _LAYER_IDX:
            segs_by_net[s.net_id].append(s)

    out: List[Via] = []
    for v in vias:
        nsegs = segs_by_net.get(v.net_id, ())
        if not any(s.layer.startswith("In") for s in nsegs):
            out.append(v)
            continue
        snap_r = max(0.06, 0.5 * v.pad_mm + 0.04)
        touched: List[str] = []
        for s in nsegs:
            dx, dy = s.end.x - s.start.x, s.end.y - s.start.y
            l2 = dx * dx + dy * dy
            if l2 <= 1e-12:
                d = hypot(v.pos.x - s.start.x, v.pos.y - s.start.y)
            else:
                t = max(0.0, min(1.0, ((v.pos.x - s.start.x) * dx + (v.pos.y - s.start.y) * dy) / l2))
                d = hypot(v.pos.x - (s.start.x + t * dx), v.pos.y - (s.start.y + t * dy))
            if d <= snap_r and s.layer not in touched:
                touched.append(s.layer)
        for p in board.get_pads_by_net(v.net_id):
            if v.pos.distance_to(p.pos) <= max(p.size_mm) * 0.5 + snap_r:
                fp_l = board.footprints[p.footprint_ref].layer if p.footprint_ref in board.footprints else "F.Cu"
                p_cu = [l for l in _LAYERS if l in p.layers or "*.Cu" in p.layers] or [fp_l]
                for pl in p_cu:
                    if pl not in touched:
                        touched.append(pl)
        touched.sort(key=lambda lyr: _LAYER_IDX.get(lyr, 0))
        if len(touched) == 2:
            out.append(
                Via(
                    net_id=v.net_id,
                    pos=v.pos,
                    pad_mm=v.pad_mm,
                    drill_mm=v.drill_mm,
                    layers=(touched[0], touched[1]),
                    role=v.role,
                )
            )
        elif len(touched) > 2:
            for la, lb in zip(touched[:-1], touched[1:]):
                out.append(
                    Via(
                        net_id=v.net_id,
                        pos=v.pos,
                        pad_mm=v.pad_mm,
                        drill_mm=v.drill_mm,
                        layers=(la, lb),
                        role=v.role,
                    )
                )
        else:
            out.append(v)
    return out

GridCoord = Tuple[int, int, int]
MmLayerCoord = Tuple[Point2D, str]
PathMap = Mapping[Union[int, str], Sequence[Sequence[Any]]]


# ---------------------------------------------------------------------------
# Helpers: Net ID / Name Resolution, Exact Pads, & EM Joint Target Clamping
# ---------------------------------------------------------------------------


def _resolve_net_id(board: BoardModel, key: Union[int, str]) -> int:
    if isinstance(key, int):
        return key
    if key in board.net_name_to_id:
        return board.net_name_to_id[key]
    prefixed = f"DDR_{key}"
    if prefixed in board.net_name_to_id:
        return board.net_name_to_id[prefixed]
    k_leaf, k_stem = _strip_net_hierarchy_and_prefix(str(key))
    for nname, nid in board.net_name_to_id.items():
        leaf, stem = _strip_net_hierarchy_and_prefix(nname)
        if leaf == k_leaf or (k_stem and stem == k_stem):
            return nid
    raise KeyError(f"Cannot resolve net key {key!r} on board")


def _resolve_locked_set(
    board: BoardModel,
    locked_net_ids: Optional[Iterable[Union[int, str]]],
) -> Set[int]:
    if not locked_net_ids:
        return set()
    out: Set[int] = set()
    for item in locked_net_ids:
        try:
            out.add(_resolve_net_id(board, item))
        except KeyError:
            if isinstance(item, int):
                out.add(item)
    return out


def _net_name(board: BoardModel, net_id: int) -> str:
    if net_id in board.nets:
        return board.nets[net_id].name
    return board.ddr_groups.get(net_id).name


def _is_diff_net(board: BoardModel, net_id: int) -> bool:
    spec = board.ddr_groups.get(net_id)
    if spec.signal_class != SignalClass.OTHER:
        return spec.signal_class.is_differential
    leaf, stem = _strip_net_hierarchy_and_prefix(spec.name)
    jedec = _classify_jedec_stem(leaf, stem)
    if jedec is not None:
        return jedec[0] in (SignalClass.DDR_CK, SignalClass.DDR_DQS)
    su = stem.upper()
    return su.startswith(("CK_", "CLK_", "CK+", "CK-", "CLK+", "CLK-", "DQS"))


def _is_data_net(board: BoardModel, net_id: int) -> bool:
    spec = board.ddr_groups.specs_by_id.get(net_id)
    if spec is not None and spec.signal_class != SignalClass.OTHER:
        return spec.signal_class in (SignalClass.DDR_DQ, SignalClass.DDR_DM)
    leaf, stem = _strip_net_hierarchy_and_prefix(_net_name(board, net_id))
    jedec = _classify_jedec_stem(leaf, stem)
    if jedec is not None:
        return jedec[0] in (SignalClass.DDR_DQ, SignalClass.DDR_DM)
    su = stem.upper()
    return su.startswith(("DQ", "DM", "UDM", "LDM")) and not su.startswith("DQS")


def _is_clock_net(board: BoardModel, net_id: int) -> bool:
    spec = board.ddr_groups.get(net_id)
    if spec.signal_class != SignalClass.OTHER:
        return spec.signal_class == SignalClass.DDR_CK
    leaf, stem = _strip_net_hierarchy_and_prefix(spec.name)
    jedec = _classify_jedec_stem(leaf, stem)
    if jedec is not None:
        return jedec[0] == SignalClass.DDR_CK
    return stem.upper().startswith(("CK_", "CLK_", "CK+", "CK-", "CLK+", "CLK-"))


def _is_reset_net(board: BoardModel, net_id: int) -> bool:
    spec = board.ddr_groups.get(net_id)
    if spec.signal_class == SignalClass.DDR_RST:
        return True
    leaf, stem = _strip_net_hierarchy_and_prefix(spec.name)
    jedec = _classify_jedec_stem(leaf, stem)
    if jedec is not None:
        return jedec[0] == SignalClass.DDR_RST
    return stem.upper().startswith(("DRST", "RESET", "RST"))


def _nominal_width_for_net(
    board: BoardModel,
    net_id: int,
    xcfg: XPConfig,
    layer: Optional[str] = None,
) -> float:
    is_d = _is_diff_net(board, net_id)
    if layer is not None and layer.startswith("In") and layer.endswith(".Cu"):
        preset = getattr(xcfg, "stackup_preset", "") or ""
        imp_prof = "40_80_ug933" if xcfg.se_width_mm >= 0.18 else "50_100"
        ckey = (preset, imp_prof)
        if ckey not in _PRESET_WIDTH_CACHE:
            try:
                rcfg_p = build_preset_config(preset, imp_prof)  # type: ignore[arg-type]
                _PRESET_WIDTH_CACHE[ckey] = (
                    dict(rcfg_p.impedance.single_ended.width_mm),
                    dict(rcfg_p.impedance.differential.width_mm),
                )
            except Exception:
                _PRESET_WIDTH_CACHE[ckey] = ({}, {})
        se_map, df_map = _PRESET_WIDTH_CACHE[ckey]
        w_map = df_map if is_d else se_map
        if layer in w_map:
            return float(w_map[layer])
    return xcfg.diff_width_mm if is_d else xcfg.se_width_mm


def _discover_controller_and_drams(
    board: BoardModel,
    config: Optional[RouterConfig] = None,
) -> Tuple[str, List[str]]:
    ctrl = resolve_source_ref(board, config)
    drams = [r for r in resolve_dram_order(board, config) if r in board.footprints]
    if not drams:
        drams = [
            bl.dram_ref
            for bl in sorted(board.ddr_groups.byte_lanes.values(), key=lambda b: b.lane_id)
            if bl.dram_ref in board.footprints and bl.dram_ref != ctrl
        ]
        drams = list(dict.fromkeys(drams))
    return ctrl, drams


def _pad_radius_mm(board: BoardModel, fp_ref: str, pad_size_mm: Tuple[float, float]) -> float:
    if fp_ref in board.bgas:
        return 0.5 * float(pad_size_mm[0])
    max_dim = max(float(pad_size_mm[0]), float(pad_size_mm[1]))
    return 0.41 if max_dim >= 0.58 else round(0.5 * max_dim + 0.035, 4)


def _pad_exact_geometry(pad: Any, fp_ref: str, board: BoardModel) -> Tuple[BaseGeometry, float]:
    """Return ``(geometry, extra_radius_mm)`` for exact rotated SMD/BGA pad clearance queries."""
    w, h = float(pad.size_mm[0]), float(pad.size_mm[1])
    if fp_ref in board.bgas or getattr(pad, "shape", "circle") == "circle" or (abs(w - h) < 1e-4 and w <= 0.46):
        return Point(pad.pos.x, pad.pos.y), 0.5 * min(w, h)
    rect = box(-0.5 * w, -0.5 * h, 0.5 * w, 0.5 * h)
    rot = float(getattr(pad, "rotation_deg", 0.0) or 0.0)
    if abs(rot) > 1e-4:
        rect = affinity.rotate(rect, -rot, origin=(0.0, 0.0))
    return affinity.translate(rect, xoff=pad.pos.x, yoff=pad.pos.y), 0.0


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


def compute_em_joint_target_length_mm(
    l_ref_mm: float,
    t_ref_ps: float,
    t_pd_se_em: float,
    *,
    max_delta_mm: float = 0.85,
) -> float:
    """Compute 2D-EM joint target SE trace length closing BOTH ``SPEC-* (mm)`` and ``SK-* (ps)``.

    Formula:
        ``L_target = clamp(T_ref / t_pd_se_em, L_ref - max_delta_mm, L_ref + max_delta_mm)``
    """
    l_delay = float(t_ref_ps) / max(float(t_pd_se_em), 1e-6)
    return max(float(l_ref_mm) - max_delta_mm, min(float(l_ref_mm) + max_delta_mm, l_delay))


# ---------------------------------------------------------------------------
# 1. Breakout Barrel Merging & Shortest-Path Tree Pruning
# ---------------------------------------------------------------------------


def _to_grid_coord(
    pt: Any,
    grid_scale: float,
    origin_xy: Tuple[float, float] = (0.0, 0.0),
) -> GridCoord:
    if len(pt) == 3 and isinstance(pt[0], (int, np.integer)):
        return (int(pt[0]), int(pt[1]), int(pt[2]))
    if len(pt) == 2 and isinstance(pt[0], Point2D):
        ox, oy = origin_xy
        z = _LAYER_IDX.get(str(pt[1]), 0)
        return (
            int(round((pt[0].x - ox) * grid_scale)),
            int(round((pt[0].y - oy) * grid_scale)),
            z,
        )
    raise ValueError(f"Unsupported path coordinate format: {pt!r}")


def _paths_use_mm_coords(paths: PathMap) -> bool:
    for legs in paths.values():
        for leg in legs:
            for pt in leg:
                return len(pt) == 2 and isinstance(pt[0], Point2D)
    return False


def _merge_colinear_segments(
    segments: Sequence[TraceSegment],
    board: BoardModel,
    vias: Sequence[Via],
    *,
    locked_net_ids: Optional[Set[int]] = None,
) -> List[TraceSegment]:
    """Merge consecutive colinear degree-2 same-layer, same-width segments (skipping locked nets)."""
    if not segments:
        return []
    locked = locked_net_ids or set()
    degree: Dict[Tuple[int, str, Tuple[float, float]], int] = defaultdict(int)
    for s in segments:
        if s.net_id in locked:
            continue
        pa = (round(s.start.x, 4), round(s.start.y, 4))
        pb = (round(s.end.x, 4), round(s.end.y, 4))
        degree[(s.net_id, s.layer, pa)] += 1
        degree[(s.net_id, s.layer, pb)] += 1
    for fp in board.footprints.values():
        for pad in fp.pads:
            if pad.net_id in locked:
                continue
            p = (round(pad.pos.x, 4), round(pad.pos.y, 4))
            degree[(pad.net_id, fp.layer, p)] += 3
    for v in vias:
        if v.net_id in locked:
            continue
        vp = (round(v.pos.x, 4), round(v.pos.y, 4))
        for lyr in _LAYERS:
            degree[(v.net_id, lyr, vp)] += 1

    out: List[TraceSegment] = []
    for s in segments:
        if s.net_id in locked:
            out.append(s)
            continue
        pa = (round(s.start.x, 4), round(s.start.y, 4))
        if (
            out
            and out[-1].net_id not in locked
            and degree[(s.net_id, s.layer, pa)] == 2
            and out[-1].net_id == s.net_id
            and out[-1].layer == s.layer
            and out[-1].is_meander == s.is_meander
            and abs(out[-1].width_mm - s.width_mm) <= 1e-6
            and (round(out[-1].end.x, 4), round(out[-1].end.y, 4)) == pa
        ):
            p = out[-1].start
            a = s.start
            b = s.end
            cross = abs((b.x - a.x) * (a.y - p.y) - (b.y - a.y) * (a.x - p.x))
            dot = (a.x - p.x) * (b.x - a.x) + (a.y - p.y) * (b.y - a.y)
            if cross < 1e-6 and dot >= 0.0:
                out[-1] = TraceSegment(
                    net_id=s.net_id,
                    layer=s.layer,
                    start=p,
                    end=b,
                    width_mm=s.width_mm,
                    is_neckdown=out[-1].is_neckdown or s.is_neckdown,
                    is_meander=s.is_meander,
                )
                continue
        out.append(s)
    return out


def _shortest_path_exact_jumps(
    g: nx.Graph,
    src_node: GridCoord,
    dst_node: GridCoord,
    *,
    required_jumps: int = 2,
) -> Optional[List[GridCoord]]:
    """Find minimum-cost ``src_node -> dst_node`` path using ``2`` distinct via barrels.

    Uses a 4-state layer automaton for ``required_jumps == 2``:
      - state ``0``: initial layer (0 vias used)
      - state ``1``: just arrived on opposite layer via barrel 1 (must take >=1 planar step!)
      - state ``2``: moved >=1 planar step on opposite layer (can now take via barrel 2)
      - state ``3``: back on destination layer after 2 distinct via barrels!
    """
    if required_jumps != 2:
        return None
    sg = nx.DiGraph()
    for u, v, ed in g.edges(data=True):
        c = float(ed.get("cost", 1.0))
        is_jump = u[2] != v[2]
        if is_jump:
            for a, b in ((u, v), (v, u)):
                sg.add_edge((a, 0), (b, 1), cost=c)
                sg.add_edge((a, 2), (b, 3), cost=c)
        else:
            for a, b in ((u, v), (v, u)):
                sg.add_edge((a, 0), (b, 0), cost=c)
                sg.add_edge((a, 1), (b, 2), cost=c)
                sg.add_edge((a, 2), (b, 2), cost=c)
                sg.add_edge((a, 3), (b, 3), cost=c)

    s_state = (src_node, 0)
    t_state = (dst_node, 3)
    if s_state not in sg or t_state not in sg:
        return None
    try:
        sp = nx.shortest_path(sg, s_state, t_state, weight="cost")
    except nx.NetworkXNoPath:
        return None
    return [state[0] for state in sp]


def prune_and_merge_barrels_raw(
    paths: PathMap,
    board: BoardModel,
    *,
    merge_radius_mm: float = 0.50,
    via_cost: float = 18.0,
    grid_scale: float = 10.0,
    preserve_data_vias: bool = True,
    locked_net_ids: Optional[Iterable[Union[int, str]]] = None,
) -> Dict[int, List[List[GridCoord]]]:
    """Collapse near-coincident breakout via barrels and prune to exact ``U1 -> pad`` trees.

    When ``preserve_data_vias=True``, prevents intentional ``2``-via ``data()`` (``DQ/DM``)
    stitches from collapsing to ``0`` vias via nearby barrel merging or single-layer shortcuts.
    Skips any net in ``locked_net_ids`` so continuous-mm diff backbones are never quantized.
    """
    ctrl_ref, _ = _discover_controller_and_drams(board)
    merge_grid = max(1.0, merge_radius_mm * grid_scale)
    locked_set = _resolve_locked_set(board, locked_net_ids)
    use_mm = _paths_use_mm_coords(paths)
    sig_layers = _LAYERS if use_mm else _board_signal_layers(board)
    sig_idx_map = _LAYER_IDX if use_mm else {lyr: idx for idx, lyr in enumerate(sig_layers)}
    origin_xy = (
        (float(board.outline.bounds[0]), float(board.outline.bounds[1]))
        if (use_mm and board.outline is not None)
        else (0.0, 0.0)
    )
    ox, oy = origin_xy
    result: Dict[int, List[List[GridCoord]]] = {}

    for key, legs in paths.items():
        net_id = _resolve_net_id(board, key)
        if net_id in locked_set:
            continue
        g = nx.Graph()
        for leg in legs:
            for raw_a, raw_b in zip(leg, leg[1:]):
                a = _to_grid_coord(raw_a, grid_scale, origin_xy=origin_xy)
                b = _to_grid_coord(raw_b, grid_scale, origin_xy=origin_xy)
                dx, dy, dz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
                if dx == 0 and dy == 0 and dz == 0:
                    continue
                if dz != 0:
                    g.add_edge(a, b, cost=via_cost)
                    continue
                m = max(abs(dx), abs(dy))
                if dx and dy and abs(dx) != abs(dy):
                    g.add_edge(a, b, cost=hypot(dx, dy))
                    continue
                p = a
                step_cost = hypot(dx, dy) / m
                for k in range(1, m + 1):
                    q = (a[0] + dx * k // m, a[1] + dy * k // m, a[2])
                    g.add_edge(p, q, cost=step_cost)
                    p = q

        is_data = _is_data_net(board, net_id)
        barrels = list(dict.fromkeys((a[0], a[1]) for a, b in g.edges if a[2] != b[2]))
        # Guard intentional 2-via data() stitches against collapsing 2 barrels into 1 -> 0 vias
        skip_barrel_merge = preserve_data_vias and is_data and len(barrels) == 2

        if not skip_barrel_merge:
            kept: List[Tuple[int, int]] = []
            for idx_b, (x, y) in enumerate(barrels):
                near = next(((u, v) for u, v in kept if hypot(u - x, v - y) < merge_grid), None)
                remaining_after = len(barrels) - idx_b - 1
                if near is None or (preserve_data_vias and is_data and len(kept) + remaining_after < 2):
                    kept.append((x, y))
                    continue
                u, v = near
                touched_zs = sorted({nd[2] for nd in list(g.nodes) if nd[0] == x and nd[1] == y})
                for i_z in range(len(touched_zs)):
                    for j_z in range(i_z + 1, len(touched_zs)):
                        za, zb = touched_zs[i_z], touched_zs[j_z]
                        if g.has_edge((x, y, za), (x, y, zb)):
                            g.remove_edge((x, y, za), (x, y, zb))
                        if not g.has_edge((u, v, za), (u, v, zb)):
                            g.add_edge((u, v, za), (u, v, zb), cost=via_cost)
                for z in touched_zs:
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
            fp_layer = board.footprints[p.footprint_ref].layer
            z = sig_idx_map.get(fp_layer, sig_idx_map.get("B.Cu", len(sig_layers) - 1) if "B.Cu" in p.layers and "F.Cu" not in p.layers else 0)
            tc = (int(round((p.pos.x - ox) * grid_scale)), int(round((p.pos.y - oy) * grid_scale)), z)
            terms.append(tc)
            if p.footprint_ref == ctrl_ref:
                src_node = tc
        if src_node is None:
            src_node = terms[0]
        if src_node not in g:
            result[net_id] = []
            continue

        active_barrels = [(a[0], a[1]) for a, b in g.edges if a[2] != b[2]]
        dst_terms = [tc for tc in terms if tc != src_node]

        tree = nx.Graph()
        used_exact_2via = False
        if preserve_data_vias and is_data and len(active_barrels) >= 2 and len(dst_terms) == 1:
            p2 = _shortest_path_exact_jumps(g, src_node, dst_terms[0], required_jumps=2)
            if p2 is not None:
                nx.add_path(tree, p2)
                used_exact_2via = True

        if not used_exact_2via:
            routes = nx.single_source_dijkstra_path(g, src_node, weight="cost")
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


def _unpack_locked_continuous_paths(
    paths: PathMap,
    board: BoardModel,
    locked_set: Set[int],
    cfg: XPConfig,
    inv_s: float,
) -> Tuple[List[TraceSegment], List[Via]]:
    """Preserve exact floating-point continuous-mm coordinates for locked diff nets in ``paths``."""
    segs: List[TraceSegment] = []
    vias: List[Via] = []
    seen_vias: Set[Tuple[int, int, int]] = set()
    seen_segs: Set[Tuple[int, str, Tuple[int, int], Tuple[int, int]]] = set()

    sig_layers = _board_signal_layers(board)

    def _to_mm_layer(pt: Any) -> Tuple[Point2D, str]:
        if len(pt) == 2 and isinstance(pt[0], Point2D):
            return pt[0], str(pt[1])
        if len(pt) == 3:
            zi = int(pt[2])
            lname = sig_layers[zi] if 0 <= zi < len(sig_layers) else _LAYERS[min(zi, len(_LAYERS) - 1)]
            return Point2D(float(pt[0]) * inv_s, float(pt[1]) * inv_s), lname
        raise ValueError(f"Unsupported locked path point: {pt!r}")

    for key, legs in paths.items():
        net_id = _resolve_net_id(board, key)
        if net_id not in locked_set:
            continue
        for leg in legs:
            for raw_a, raw_b in zip(leg, leg[1:]):
                pa, la = _to_mm_layer(raw_a)
                pb, lb = _to_mm_layer(raw_b)
                if la != lb:
                    vkey = (net_id, int(round(pa.x * 10000)), int(round(pa.y * 10000)))
                    if vkey not in seen_vias:
                        seen_vias.add(vkey)
                        vias.append(
                            Via(
                                net_id=net_id,
                                pos=pa,
                                pad_mm=cfg.via_pad_mm,
                                drill_mm=cfg.via_drill_mm,
                                layers=_VIA_LAYERS,
                                role="signal",
                            )
                        )
                    continue
                if pa.distance_to(pb) < 1e-6:
                    continue
                qa = (int(round(pa.x * 100000)), int(round(pa.y * 100000)))
                qb = (int(round(pb.x * 100000)), int(round(pb.y * 100000)))
                ekey = (net_id, la, min(qa, qb), max(qa, qb))
                if ekey in seen_segs:
                    continue
                seen_segs.add(ekey)
                w = _nominal_width_for_net(board, net_id, cfg, la)
                segs.append(TraceSegment(net_id=net_id, layer=la, start=pa, end=pb, width_mm=w))
    return segs, vias


def prune_and_merge_barrels(
    paths: PathMap,
    board: BoardModel,
    *,
    xcfg: Optional[XPConfig] = None,
    merge_radius_mm: float = 0.50,
    via_cost: float = 18.0,
    grid_scale: float = 10.0,
    preserve_data_vias: bool = True,
    locked_net_ids: Optional[Iterable[Union[int, str]]] = None,
    locked_segments: Optional[Sequence[TraceSegment]] = None,
    locked_vias: Optional[Sequence[Via]] = None,
) -> Tuple[List[TraceSegment], List[Via]]:
    """Prune paths to exact shortest-path trees, merge breakout barrels, and unpack copper.

    Preserves ``2``-via ``data()`` stitches when ``preserve_data_vias=True`` and NEVER alters,
    grid-quantizes, or colinear-merges nets in ``locked_net_ids``.
    """
    cfg = xcfg or XPConfig()
    locked_set = _resolve_locked_set(board, locked_net_ids)
    use_mm = _paths_use_mm_coords(paths)
    unpack_layers = _LAYERS if use_mm else _board_signal_layers(board)
    origin_xy = (
        (float(board.outline.bounds[0]), float(board.outline.bounds[1]))
        if (use_mm and board.outline is not None)
        else (0.0, 0.0)
    )
    ox, oy = origin_xy
    clean_trees = prune_and_merge_barrels_raw(
        paths,
        board,
        merge_radius_mm=merge_radius_mm,
        via_cost=via_cost,
        grid_scale=grid_scale,
        preserve_data_vias=preserve_data_vias,
        locked_net_ids=locked_set,
    )
    segs: List[TraceSegment] = []
    vias: List[Via] = []
    seen_vias: Set[Tuple[int, float, float]] = set()
    inv_s = 1.0 / grid_scale

    for net_id, legs in clean_trees.items():
        seen_edges: Set[Tuple[GridCoord, GridCoord]] = set()
        for leg in legs:
            for a, b in zip(leg, leg[1:]):
                if a[2] != b[2]:
                    vx, vy = round(ox + a[0] * inv_s, 4), round(oy + a[1] * inv_s, 4)
                    vkey = (net_id, vx, vy)
                    if vkey not in seen_vias:
                        seen_vias.add(vkey)
                        vias.append(
                            Via(
                                net_id=net_id,
                                pos=Point2D(vx, vy),
                                pad_mm=cfg.via_pad_mm,
                                drill_mm=cfg.via_drill_mm,
                                layers=_VIA_LAYERS,
                                role="signal",
                            )
                        )
                    continue
                ekey = (a, b) if a <= b else (b, a)
                if ekey in seen_edges:
                    continue
                seen_edges.add(ekey)
                lyr_name = unpack_layers[a[2]]
                w = _nominal_width_for_net(board, net_id, cfg, lyr_name)
                segs.append(
                    TraceSegment(
                        net_id=net_id,
                        layer=lyr_name,
                        start=Point2D(round(ox + a[0] * inv_s, 4), round(oy + a[1] * inv_s, 4)),
                        end=Point2D(round(ox + b[0] * inv_s, 4), round(oy + b[1] * inv_s, 4)),
                        width_mm=w,
                    )
                )

    merged_segs = _merge_colinear_segments(segs, board, vias, locked_net_ids=locked_set)

    if locked_segments is not None or locked_vias is not None:
        if locked_segments:
            merged_segs.extend(locked_segments)
        if locked_vias:
            vias.extend(locked_vias)
    elif locked_set:
        l_segs, l_vias = _unpack_locked_continuous_paths(paths, board, locked_set, cfg, inv_s)
        merged_segs.extend(l_segs)
        vias.extend(l_vias)

    return merged_segs, vias


# ---------------------------------------------------------------------------
# 2. Fine 0.005 mm Impedance-Ladder Vectorized STRtree Width Restoration
# ---------------------------------------------------------------------------


def maximize_safe_trace_widths(
    segs: Sequence[TraceSegment],
    vias: Sequence[Via],
    board: BoardModel,
    xcfg: XPConfig,
    *,
    rounds: int = 4,
    trace_clearance_mm: Optional[float] = None,
    via_clearance_mm: float = 0.10,
    merge_colinear: bool = True,
    locked_net_ids: Optional[Iterable[Union[int, str]]] = None,
    width_step_mm: float = 0.005,
) -> List[TraceSegment]:
    """Restore trace widths via fine ``0.005 mm`` impedance ladder & vectorized ``STRtree``.

    Catches ``0.130-0.140 mm`` (``52.9-54.6 Ohm IN_10%``) on ``JLC04161H-3313`` and
    ``0.300-0.340 mm`` (``51.0-54.3 Ohm IN_10%``) on ``JLC04161H-7628``, while keeping
    every segment in ``locked_net_ids`` 100% untouched.
    """
    if not segs:
        return []
    locked_set = _resolve_locked_set(board, locked_net_ids)
    tr_clr = xcfg.min_clearance_mm if trace_clearance_mm is None else trace_clearance_mm
    hole_clr = xcfg.min_via_hole_clearance_mm
    ddr_net_ids = {s.net_id for s in segs} | {v.net_id for v in vias}

    # Centerline/polygon object table: [pads, support segs, support vias, ddr vias, ddr segs]
    n_cu = len(_LAYERS)
    obj_nets: List[int] = []
    obj_layers: List[int] = []  # 0..7=Cu layer, 99=THROUGH_ALL_LAYERS, 98=NON_CU_LAYER
    obj_geos: List[Any] = []
    obj_radii: List[float] = []
    obj_is_via: List[bool] = []
    obj_drill_r: List[float] = []

    for fp in board.footprints.values():
        for p in fp.pads:
            pgeom, prad = _pad_exact_geometry(p, fp.reference, board)
            lyr_code = _pad_layer_code(p, fp.layer)
            is_pth = getattr(p, "pad_type", "") in ("thru_hole", "np_thru_hole")
            p_dr = 0.5 * float(getattr(p, "drill_mm", 0.0) or 0.0) if is_pth else 0.0
            obj_nets.append(p.net_id)
            obj_layers.append(lyr_code)
            obj_geos.append(pgeom)
            obj_radii.append(prad)
            obj_is_via.append(is_pth)
            obj_drill_r.append(p_dr)

    for s in board.segments:
        if s.net_id in ddr_net_ids:
            continue
        obj_nets.append(-1)
        obj_layers.append(_LAYER_IDX.get(s.layer, NON_CU_LAYER))
        obj_geos.append(s.to_centerline())
        obj_radii.append(0.5 * s.width_mm)
        obj_is_via.append(False)
        obj_drill_r.append(0.0)

    for v in board.vias:
        if v.net_id in ddr_net_ids:
            continue
        obj_nets.append(-1)
        obj_layers.append(THROUGH_ALL_LAYERS)
        obj_geos.append(Point(v.pos.x, v.pos.y))
        obj_radii.append(0.5 * v.pad_mm)
        obj_is_via.append(True)
        obj_drill_r.append(0.5 * v.drill_mm)

    start_ddr = len(obj_geos)
    for v in vias:
        obj_nets.append(v.net_id)
        obj_layers.append(THROUGH_ALL_LAYERS)
        obj_geos.append(Point(v.pos.x, v.pos.y))
        obj_radii.append(0.5 * v.pad_mm)
        obj_is_via.append(True)
        obj_drill_r.append(0.5 * v.drill_mm)

    cut = len(obj_geos)
    is_locked_seg = np.array([s.net_id in locked_set for s in segs], dtype=bool)
    locked_radii = np.array([0.5 * s.width_mm for s in segs], dtype=float)
    target_radii = np.where(
        is_locked_seg,
        locked_radii,
        np.array([0.5 * _nominal_width_for_net(board, s.net_id, xcfg, s.layer) for s in segs], dtype=float),
    )

    for s, tr in zip(segs, target_radii):
        obj_nets.append(s.net_id)
        obj_layers.append(_LAYER_IDX.get(s.layer, NON_CU_LAYER))
        obj_geos.append(s.to_centerline())
        obj_radii.append(float(tr))
        obj_is_via.append(False)
        obj_drill_r.append(0.0)

    nets_arr = np.asarray(obj_nets, dtype=int)
    layers_arr = np.asarray(obj_layers, dtype=int)
    geos_arr = np.asarray(obj_geos, dtype=object)
    radii_arr = np.asarray(obj_radii, dtype=float)
    via_arr = np.asarray(obj_is_via, dtype=bool)
    drill_r_arr = np.asarray(obj_drill_r, dtype=float)

    search_dist = max(0.95, 2.5 * xcfg.se_width_mm + xcfg.clock_gap_mm)
    tree = STRtree(geos_arr)
    q_i, q_j = tree.query(geos_arr[start_ddr:], predicate="dwithin", distance=search_dist)
    q_i = q_i + start_ddr

    layer_conflict = (
        ((layers_arr[q_i] == layers_arr[q_j]) & (layers_arr[q_i] < n_cu))
        | ((layers_arr[q_i] == THROUGH_ALL_LAYERS) & (layers_arr[q_j] < n_cu))
        | ((layers_arr[q_j] == THROUGH_ALL_LAYERS) & (layers_arr[q_i] < n_cu))
        | ((layers_arr[q_i] == THROUGH_ALL_LAYERS) & (layers_arr[q_j] == THROUGH_ALL_LAYERS))
    )
    diff_net_or_two_vias = (nets_arr[q_i] != nets_arr[q_j]) | (
        via_arr[q_i] & via_arr[q_j] & (q_i != q_j)
    )
    mask = layer_conflict & diff_net_or_two_vias
    q_i, q_j = q_i[mask], q_j[mask]

    if len(q_i) > 0:
        has_via = via_arr[q_i] | via_arr[q_j]
        req_pad_gap = np.where(has_via, max(via_clearance_mm, tr_clr + 0.008), tr_clr)
        raw_dist = distance(geos_arr[q_i], geos_arr[q_j])
        clr_pad = raw_dist - req_pad_gap
        # Enforce max(0.5*v.pad_mm + min_clr + 0.008, 0.5*v.drill_mm + min_hole_clr + 0.008) >= 0.308 mm around via centers!
        clr_hole = np.where(
            via_arr[q_j],
            raw_dist - np.maximum(
                radii_arr[q_j] + tr_clr + 0.008,
                drill_r_arr[q_j] + hole_clr + 0.008,
            ),
            10.0,
        )

        r_step = max(0.0005, 0.5 * float(width_step_mm))  # 0.0025 mm radius -> 0.005 mm width step!
        r_floor = 0.5 * min(xcfg.dram_neck_width_mm, xcfg.u1_neck_width_mm)

        for _ in range(max(1, rounds)):
            room = np.full(len(geos_arr), 10.0, dtype=float)
            pair_room = np.minimum(clr_pad - radii_arr[q_j], clr_hole)
            np.minimum.at(room, q_i, pair_room)
            rc = room[cut:]

            stepped_r = np.floor((rc + 1e-7) / r_step) * r_step
            cand_r = np.where(
                rc >= target_radii - 1e-6,
                target_radii,
                np.clip(stepped_r, r_floor, target_radii),
            )
            radii_arr[cut:] = np.where(is_locked_seg, locked_radii, cand_r)

    widened: List[TraceSegment] = []
    for idx, s in enumerate(segs):
        if is_locked_seg[idx]:
            widened.append(s)
            continue
        new_w = round(float(2.0 * radii_arr[cut + idx]), 4)
        widened.append(
            TraceSegment(
                net_id=s.net_id,
                layer=s.layer,
                start=s.start,
                end=s.end,
                width_mm=new_w,
                is_neckdown=(new_w < float(2.0 * target_radii[idx]) - 1e-4),
                is_meander=s.is_meander,
            )
        )

    if merge_colinear:
        return _merge_colinear_segments(widened, board, vias, locked_net_ids=locked_set)
    return widened


# ---------------------------------------------------------------------------
# 3. Sparse HiGHS LP Continuous Channel Spreading & EM-Calibrated Pre-Tuning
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
    *,
    uncontrolled_via_length: bool = True,
    via_delay_ps: Optional[float] = None,
    em_calibrated: bool = True,
    byte_clamp_mm: float = 0.55,
    acc_clamp_mm: float = 0.85,
) -> Tuple[Dict[Tuple[int, str], float], Dict[int, List[Tuple[int, str]]]]:
    """Compute generalized ``N``-DRAM (``U2..U5``, ``BYTE0..7``) length deficits (mm) and edge->sink map.

    Uses ``via_delay_ps = 0.0`` when ``uncontrolled_via_length=True`` (default) and 2D-EM
    ``em_delay_ps_per_mm`` joint target clamping so tuned boards close BOTH ``SPEC-1..3 (mm)``
    and ``SK-1..4 (ps)`` simultaneously.
    """
    ctrl_ref, dram_refs = _discover_controller_and_drams(board)
    stackup = xcfg.stackup_preset
    via_ps = (
        float(via_delay_ps)
        if via_delay_ps is not None
        else (0.0 if uncontrolled_via_length else 10.5)
    )

    if em_calibrated:
        t_pd_se_nom = float(em_delay_ps_per_mm(xcfg.se_width_mm, "F.Cu", stackup, is_diff=False))
        t_pd_diff_nom = float(
            em_delay_ps_per_mm(
                xcfg.diff_width_mm, "F.Cu", stackup, is_diff=True, gap_mm=xcfg.diff_gap_mm
            )
        )
    else:
        t_pd_se_nom = 6.20 if "7628" in stackup else 6.06
        t_pd_diff_nom = 6.04 if "7628" in stackup else 5.90

    tpd_cache: Dict[Tuple[float, str, bool], float] = {}

    def _seg_tpd(s: TraceSegment, is_diff: bool) -> float:
        if not em_calibrated:
            return t_pd_diff_nom if is_diff else t_pd_se_nom
        key = (round(max(0.05, s.width_mm), 3), s.layer, is_diff)
        val = tpd_cache.get(key)
        if val is None:
            val = float(
                em_delay_ps_per_mm(
                    key[0],
                    layer=s.layer,
                    stackup=stackup,
                    is_diff=is_diff,
                    gap_mm=xcfg.diff_gap_mm if is_diff else None,
                )
            )
            tpd_cache[key] = val
        return val

    graphs: Dict[int, nx.Graph] = defaultdict(nx.Graph)
    active_layers_by_net: Dict[int, Set[str]] = defaultdict(set)
    for idx, s in enumerate(segs):
        is_d = _is_diff_net(board, s.net_id)
        pa = (s.layer, round(s.start.x, 4), round(s.start.y, 4))
        pb = (s.layer, round(s.end.x, 4), round(s.end.y, 4))
        slen = s.length_mm
        active_layers_by_net[s.net_id].add(s.layer)
        graphs[s.net_id].add_edge(
            pa,
            pb,
            idx=idx,
            length_mm=slen,
            weight=slen * _seg_tpd(s, is_d),
        )
    for v in vias:
        vx, vy = round(v.pos.x, 4), round(v.pos.y, 4)
        v_lyrs = sorted(active_layers_by_net.get(v.net_id, set()) | set(v.layers))
        for i_l in range(len(v_lyrs)):
            for j_l in range(i_l + 1, len(v_lyrs)):
                graphs[v.net_id].add_edge(
                    (v_lyrs[i_l], vx, vy),
                    (v_lyrs[j_l], vx, vy),
                    idx=None,
                    length_mm=0.0,
                    weight=via_ps,
                )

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

    def _metrics_to_dram(
        net_id: int, ref: str
    ) -> Optional[Tuple[float, float, List[Tuple[str, float, float]]]]:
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
        delay_ps = sum(float(g[a][b]["weight"]) for a, b in zip(path, path[1:]))
        len_mm = sum(float(g[a][b]["length_mm"]) for a, b in zip(path, path[1:]))
        return delay_ps, len_mm, path

    # Reference (delay_ps, length_mm): DQS pair avg per byte lane, CK pair avg for ACC
    dqs_ref: Dict[Tuple[int, str], Tuple[float, float]] = {}
    for lid, bl in board.ddr_groups.byte_lanes.items():
        if bl.dqs_pair is None:
            continue
        for ref in dram_refs:
            rp = _metrics_to_dram(bl.dqs_pair.pos_net_id, ref)
            rn = _metrics_to_dram(bl.dqs_pair.neg_net_id, ref)
            if rp is not None and rn is not None:
                dqs_ref[(lid, ref)] = (0.5 * (rp[0] + rn[0]), 0.5 * (rp[1] + rn[1]))

    ck_ref: Dict[str, Tuple[float, float]] = {}
    if board.ddr_groups.clock_pairs:
        ck = board.ddr_groups.clock_pairs[0]
        for ref in dram_refs:
            rp = _metrics_to_dram(ck.pos_net_id, ref)
            rn = _metrics_to_dram(ck.neg_net_id, ref)
            if rp is not None and rn is not None:
                ck_ref[ref] = (0.5 * (rp[0] + rn[0]), 0.5 * (rp[1] + rn[1]))

    need: Dict[Tuple[int, str], float] = {}
    sinks: Dict[int, List[Tuple[int, str]]] = defaultdict(list)
    all_target_nets = sorted({s.net_id for s in segs})

    for nid in all_target_nets:
        spec = board.ddr_groups.get(nid)
        if _is_diff_net(board, nid) or _is_reset_net(board, nid):
            continue
        for ref in dram_refs:
            res = _metrics_to_dram(nid, ref)
            if res is None:
                continue
            delay_ps, len_mm, path = res
            is_byte = spec.byte_lane_id is not None
            ref_pair = dqs_ref.get((spec.byte_lane_id, ref)) if is_byte else ck_ref.get(ref)
            if ref_pair is None:
                continue
            t_ref_ps, l_ref_mm = ref_pair
            if em_calibrated and via_ps == 0.0:
                clamp_mm = min(acc_clamp_mm, byte_clamp_mm if is_byte else acc_clamp_mm)
                # Ensure high-length 7628 ACC/byte paths also stay strictly inside SK-2 (15ps) / SK-4 (25ps)
                max_sk_ps = 13.5 if is_byte else 23.5
                min_clamp_for_ps = max(0.0, abs(l_ref_mm - (t_ref_ps + max_sk_ps) / max(t_pd_se_nom, 1e-6)))
                max_spec_mm = 0.78 if is_byte else 1.40
                eff_clamp = min(max_spec_mm, max(clamp_mm, min_clamp_for_ps))
                l_target = compute_em_joint_target_length_mm(
                    l_ref_mm,
                    t_ref_ps,
                    t_pd_se_nom,
                    max_delta_mm=eff_clamp,
                )
                need[(nid, ref)] = l_target - len_mm
            else:
                need[(nid, ref)] = (t_ref_ps - delay_ps) / t_pd_se_nom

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
    locked_net_ids: Optional[Iterable[Union[int, str]]] = None,
    lock_meanders: bool = False,
    pretune_timing: bool = True,
    widen_after: bool = True,
    uncontrolled_via_length: bool = True,
    em_calibrated: bool = True,
    max_post_tune_drift_mm: float = 0.05,
) -> List[TraceSegment]:
    """Spread parallel tracks toward ``3W/4W/5W`` & pre-tune deficits via sparse HiGHS LP.

    When ``lock_meanders=True`` (e.g. post-accordion crosstalk spreading with ``reach_mm=1.35``),
    locks all accordion/meander vertices, skips timing pre-tune, and constrains per-net &
    per-sink length change within ``<= ±max_post_tune_drift_mm`` while pushing non-meander SE
    trunks apart toward ``3W/4W/5W`` and keeping ``locked_net_ids`` completely untouched.
    """
    if not segs:
        return []

    locked_set = _resolve_locked_set(board, locked_net_ids)
    eff_pretune = pretune_timing and (not lock_meanders)

    need, sinks = (
        _compute_ndram_deficits(
            board,
            segs,
            vias,
            xcfg,
            uncontrolled_via_length=uncontrolled_via_length,
            em_calibrated=em_calibrated,
        )
        if (eff_pretune or lock_meanders)
        else ({}, {})
    )
    ddr_net_ids = {s.net_id for s in segs} | {v.net_id for v in vias}

    # Fixed pad, via, and (when lock_meanders=True) meander vertex keys
    fixed: Set[Tuple[int, float, float]] = {
        (v.net_id, round(v.pos.x, 4), round(v.pos.y, 4)) for v in vias
    }
    for fp in board.footprints.values():
        for p in fp.pads:
            fixed.add((p.net_id, round(p.pos.x, 4), round(p.pos.y, 4)))
    if lock_meanders:
        for s in segs:
            if s.is_meander:
                fixed.add((s.net_id, round(s.start.x, 4), round(s.start.y, 4)))
                fixed.add((s.net_id, round(s.end.x, 4), round(s.end.y, 4)))

    # Combined obstacle index: [ddr segs (0..m-1), ddr vias, fixed pads, support segs/vias]
    n_cu = len(_LAYERS)
    m = len(segs)
    obs_nets: List[int] = [s.net_id for s in segs]
    obs_layers: List[int] = [_LAYER_IDX.get(s.layer, NON_CU_LAYER) for s in segs]
    obs_geos: List[Any] = [s.to_centerline() for s in segs]
    obs_radii: List[float] = [0.5 * s.width_mm for s in segs]
    obs_is_via: List[bool] = [False] * m
    obs_drill_r: List[float] = [0.0] * m

    for v in vias:
        obs_nets.append(v.net_id)
        obs_layers.append(THROUGH_ALL_LAYERS)
        obs_geos.append(Point(v.pos.x, v.pos.y))
        obs_radii.append(0.5 * v.pad_mm)
        obs_is_via.append(True)
        obs_drill_r.append(0.5 * v.drill_mm)
    for fp in board.footprints.values():
        for p in fp.pads:
            pgeom, prad = _pad_exact_geometry(p, fp.reference, board)
            lyr_code = _pad_layer_code(p, fp.layer)
            is_pth = getattr(p, "pad_type", "") in ("thru_hole", "np_thru_hole")
            obs_nets.append(p.net_id)
            obs_layers.append(lyr_code)
            obs_geos.append(pgeom)
            obs_radii.append(prad)
            obs_is_via.append(is_pth)
            obs_drill_r.append(0.5 * float(getattr(p, "drill_mm", 0.0) or 0.0) if is_pth else 0.0)
    for s in board.segments:
        if s.net_id in ddr_net_ids:
            continue
        obs_nets.append(-1)
        obs_layers.append(_LAYER_IDX.get(s.layer, NON_CU_LAYER))
        obs_geos.append(s.to_centerline())
        obs_radii.append(0.5 * s.width_mm)
        obs_is_via.append(False)
        obs_drill_r.append(0.0)
    for v in board.vias:
        if v.net_id in ddr_net_ids:
            continue
        obs_nets.append(-1)
        obs_layers.append(THROUGH_ALL_LAYERS)
        obs_geos.append(Point(v.pos.x, v.pos.y))
        obs_radii.append(0.5 * v.pad_mm)
        obs_is_via.append(True)
        obs_drill_r.append(0.5 * v.drill_mm)

    nets_arr = np.asarray(obs_nets, dtype=int)
    layers_arr = np.asarray(obs_layers, dtype=int)
    geos_arr = np.asarray(obs_geos, dtype=object)
    radii_arr = np.asarray(obs_radii, dtype=float)
    via_arr = np.asarray(obs_is_via, dtype=bool)
    drill_r_arr = np.asarray(obs_drill_r, dtype=float)
    tree = STRtree(geos_arr)

    outline_bounds: Optional[Tuple[float, float, float, float]] = None
    if board.outline is not None:
        bx0, by0, bx1, by1 = board.outline.bounds
        outline_bounds = (bx0 + 0.45, by0 + 0.45, bx1 - 0.45, by1 - 0.45)

    lp = _SparseLP()
    nodes: Dict[Tuple[int, str, float, float], int] = {}

    def _var(net_id: int, layer: str, pt: Point2D) -> Optional[int]:
        if net_id in locked_set:
            return None
        if lock_diff_pairs and _is_diff_net(board, net_id):
            return None
        pk = (net_id, round(pt.x, 4), round(pt.y, 4))
        if pk in fixed:
            return None
        k = (net_id, layer, pk[1], pk[2])
        if k in nodes:
            return nodes[k]
        if outline_bounds is not None:
            lx = max(-reach_mm, min(0.0, outline_bounds[0] - pt.x))
            hx = min(reach_mm, max(0.0, outline_bounds[2] - pt.x))
            ly = max(-reach_mm, min(0.0, outline_bounds[1] - pt.y))
            hy = min(reach_mm, max(0.0, outline_bounds[3] - pt.y))
        else:
            lx, hx, ly, hy = -reach_mm, reach_mm, -reach_mm, reach_mm
        i = lp.var(0.0, lx, hx)
        lp.var(0.0, ly, hy)
        reg_wt = 0.035 if lock_meanders else 0.07
        for coord_var in (i, i + 1):
            lp.limit([(coord_var, 1.0)], 0.0, reg_wt)
            lp.limit([(coord_var, -1.0)], 0.0, reg_wt)
        nodes[k] = i
        return i

    travel: Dict[Tuple[int, str], List[Tuple[int, float]]] = defaultdict(list)
    net_travel: Dict[int, List[Tuple[int, float]]] = defaultdict(list)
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
            min_seg_l = min(0.22, 0.5 * length)
            lp.limit([(c, -val) for c, val in change], max(0.0, length - min_seg_l))
            net_travel[s.net_id].extend(change)
            for sink in sinks.get(idx, []):
                travel[sink].extend(change)

    if eff_pretune:
        # Pre-tune sink timing deficits softly
        for sink, delta in travel.items():
            mm = need[sink]
            wt = 14.0 if _is_data_net(board, sink[0]) else 3.0
            lp.limit(delta, mm + 0.55, wt)
            lp.limit([(c, -val) for c, val in delta], -mm + 0.55, wt)
    elif lock_meanders:
        # Post-accordion crosstalk spread: strictly conserve tuned net & sink path lengths!
        drift = max(0.005, float(max_post_tune_drift_mm) - 1e-4)
        for _nid, delta in net_travel.items():
            lp.limit(delta, drift)
            lp.limit([(c, -val) for c, val in delta], drift)
        for _sink, delta in travel.items():
            lp.limit(delta, drift)
            lp.limit([(c, -val) for c, val in delta], drift)

    # Linearized closest-point normal clearance constraints
    se_nom = xcfg.se_width_mm
    c2c_3w = se_nom + xcfg.intra_group_gap_mm
    c2c_4w = se_nom + xcfg.inter_group_gap_mm
    c2c_5w = se_nom + xcfg.clock_gap_mm
    c2c_6w = se_nom + 5.0 * se_nom
    query_d = 2.0 * reach_mm * (2.0 ** 0.5) + max(0.95, c2c_6w if lock_meanders else c2c_5w)
    q_i, q_j = tree.query(geos_arr[:m], predicate="dwithin", distance=query_d)
    keep = (q_i < q_j) & (
        ((layers_arr[q_i] == layers_arr[q_j]) & (layers_arr[q_i] < n_cu))
        | (layers_arr[q_j] == THROUGH_ALL_LAYERS)
    )
    q_i, q_j = q_i[keep], q_j[keep]

    if len(q_i) > 0:
        joins = shortest_line(geos_arr[q_i], geos_arr[q_j])
        axes = get_coordinates(joins).reshape((-1, 2, 2))
        inner = np.array([_in_bga_collar(board, s.midpoint) for s in segs], dtype=bool)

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
            edge = max(0.10, xcfg.min_clearance_mm + 0.008) if via_arr[b] else (xcfg.min_clearance_mm + 0.004)
            req_pad = float(radii_arr[a] + radii_arr[b] + edge)
            req_hole = (
                float(radii_arr[a] + drill_r_arr[b] + xcfg.min_via_hole_clearance_mm + 0.008)
                if via_arr[b]
                else 0.0
            )
            req_drc = max(req_pad, req_hole)
            hard = min(d, req_drc)
            target = req_drc
            if same_net:
                hard = target = min(d, 0.40)
            elif not fixed_obs:
                esc = bool(inner[a] or inner[b])
                if esc:
                    target = max(req_drc, 0.245)
                elif _is_diff_net(board, int(nets_arr[a])) or _is_diff_net(board, int(nets_arr[b])):
                    if _is_clock_net(board, int(nets_arr[a])) or _is_clock_net(board, int(nets_arr[b])):
                        target = max(req_drc, c2c_5w)
                    else:
                        target = max(req_drc, c2c_4w)
                else:
                    target = max(req_drc, c2c_4w if lock_meanders else c2c_3w)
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
            # Active DRC-healing repulsion whenever any track sits inside req_drc (e.g. < 0.308 mm + half_w of via center!)
            if (not same_net) and d < req_drc - 1e-6:
                lp.limit(sep, d - (req_drc + 0.004), 2500.0)
            elif target > hard + 1e-5:
                esc_flag = bool(inner[a] or (inner[b] if b < m else False))
                wt_sp = 1.0 + min(5.0, min(sizes[int(a)], sizes[int(b)] if b < m else sizes[int(a)]))
                if lock_meanders:
                    # Stronger multi-tier repulsion for post-accordion crosstalk spreading
                    lp.limit(sep, d - min(target, c2c_3w), wt_sp * 2.5)
                    lp.limit(sep, d - target, wt_sp * 1.2)
                    if not esc_flag and target < c2c_5w:
                        lp.limit(sep, d - c2c_5w, wt_sp * 0.45)
                else:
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
            s if s.net_id in locked_set else TraceSegment(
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
        return maximize_safe_trace_widths(
            out, vias, board, xcfg, locked_net_ids=locked_set
        )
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
    so repeated calls are 100% idempotent. Cleanly no-ops on 2-layer boards with ``0`` zones.
    """
    dest = Path(pcb_path)
    original = loads_sexp(dest.read_text(encoding="utf-8"))
    orig_zones = find_all_children(original, "zone")
    if not orig_zones:
        return dest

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

    for zone in orig_zones:
        uid_node = find_child(zone, "uuid")
        if uid_node is None or str(uid_node[1]) not in lookup:
            continue
        updated = lookup[str(uid_node[1])]
        polygons = find_all_children(updated, "filled_polygon")
        orig_layer = find_child(zone, "layer")
        upd_layer = find_child(updated, "layer")
        if not polygons or (orig_layer and upd_layer and orig_layer[1] != upd_layer[1]):
            raise ValueError(f"Missing or mismatched plane fill on zone uuid={uid_node[1]}")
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


def _run_isolated_drc(
    path: Path,
    *,
    refill: bool,
    cli: Path,
    out_dir: Optional[Path],
) -> Tuple[DRCReport, Dict[str, Any]]:
    name = path.stem + (".drc.json" if refill else ".saved.drc.json")
    out_json = out_dir / name if out_dir is not None else None
    with tempfile.TemporaryDirectory(prefix="ddr_drc_") as work:
        pcb = copy_drc_bundle(path, Path(work))
        report = run_kicad_drc(pcb, output_json_path=out_json, refill_zones=refill, kicad_cli=cli)
    report.source = str(path)
    return report, {
        "errors": report.error_count,
        "opens": report.unconnected_count,
        "warnings": dict(Counter(v.violation_type for v in report.violations if v.severity == "warning")),
        "json_path": str(out_json) if out_json is not None else None,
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
    active_layers_by_net: Dict[int, Set[str]] = defaultdict(set)
    segs_by_net_lyr: Dict[Tuple[int, str], List[Tuple[Tuple[str, float, float], Tuple[str, float, float], TraceSegment]]] = defaultdict(list)
    for nid in ddr_ids:
        for p in board.get_pads_by_net(nid):
            if p.footprint_ref in board.footprints:
                active_layers_by_net[nid].add(board.footprints[p.footprint_ref].layer)
    for s in board.segments:
        if s.net_id not in ddr_ids:
            continue
        pa = (s.layer, round(s.start.x, 3), round(s.start.y, 3))
        pb = (s.layer, round(s.end.x, 3), round(s.end.y, 3))
        active_layers_by_net[s.net_id].add(s.layer)
        graphs[s.net_id].add_edge(pa, pb, weight=s.length_mm)
        segs_by_net_lyr[(s.net_id, s.layer)].append((pa, pb, s))
    for v in board.vias:
        if v.net_id not in ddr_ids:
            continue
        vp = (round(v.pos.x, 3), round(v.pos.y, 3))
        v_lyrs = sorted(active_layers_by_net.get(v.net_id, set()) | set(v.layers))
        for i in range(len(v_lyrs)):
            for j in range(i + 1, len(v_lyrs)):
                graphs[v.net_id].add_edge((v_lyrs[i], vp[0], vp[1]), (v_lyrs[j], vp[0], vp[1]), weight=0.1)

    def _pt_seg_d(px: float, py: float, s: TraceSegment) -> float:
        dx, dy = s.end.x - s.start.x, s.end.y - s.start.y
        l2 = dx * dx + dy * dy
        if l2 <= 1e-12:
            return hypot(px - s.start.x, py - s.start.y)
        t = max(0.0, min(1.0, ((px - s.start.x) * dx + (py - s.start.y) * dy) / l2))
        return hypot(px - (s.start.x + t * dx), py - (s.start.y + t * dy))

    # Stitch sub-0.025 mm continuous-mm float endpoint/via seams + interior T-junction touches on the same net & layer
    for nid, g in graphs.items():
        by_layer: Dict[str, List[Tuple[str, float, float]]] = defaultdict(list)
        for node in list(g.nodes):
            by_layer[node[0]].append(node)
        for lyr, nodes_l in by_layer.items():
            nodes_l.sort(key=lambda nd: (nd[1], nd[2]))
            n_len = len(nodes_l)
            for i in range(n_len):
                n1 = nodes_l[i]
                x1, y1 = n1[1], n1[2]
                for j in range(i + 1, n_len):
                    n2 = nodes_l[j]
                    if n2[1] - x1 > 0.025:
                        break
                    if abs(n2[2] - y1) <= 0.025:
                        d_seam = hypot(n2[1] - x1, n2[2] - y1)
                        if d_seam <= 0.025 and not g.has_edge(n1, n2):
                            g.add_edge(n1, n2, weight=d_seam)
            # Connect T-junction endpoints & pass-through vias touching interior of colinear segments
            l_segs = segs_by_net_lyr.get((nid, lyr), ())
            for nd in nodes_l:
                nx_p, ny_p = nd[1], nd[2]
                for pa, pb, sg in l_segs:
                    if nd == pa or nd == pb:
                        continue
                    if (
                        nx_p < min(sg.start.x, sg.end.x) - 0.04
                        or nx_p > max(sg.start.x, sg.end.x) + 0.04
                        or ny_p < min(sg.start.y, sg.end.y) - 0.04
                        or ny_p > max(sg.start.y, sg.end.y) + 0.04
                    ):
                        continue
                    if _pt_seg_d(nx_p, ny_p, sg) <= 0.035:
                        g.add_edge(nd, pa, weight=hypot(nx_p - pa[1], ny_p - pa[2]))
                        g.add_edge(nd, pb, weight=hypot(nx_p - pb[1], ny_p - pb[2]))

    def _nearest(nid: int, g: nx.Graph, lyr: str, pad: Pad) -> Optional[Tuple[str, float, float]]:
        x, y = pad.pos.x, pad.pos.y
        best: Optional[Tuple[str, float, float]] = None
        best_d = 0.08
        for node in g.nodes:
            if node[0] != lyr:
                continue
            d = hypot(node[1] - x, node[2] - y)
            if d < best_d:
                best_d = d
                best = node
        if best is not None:
            return best
        # Fallback: pad overlapped by interior of a same-net, same-layer pass-through segment
        pad_tol = max(0.08, 0.44 * min(pad.size_mm))
        for pa, _pb, sg in segs_by_net_lyr.get((nid, lyr), ()):
            if _pt_seg_d(x, y, sg) <= pad_tol:
                return pa
        return None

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
        sn = _nearest(nid, g, board.footprints[ctrl_ref].layer, src_pad)
        for p in pads:
            if p.footprint_ref == ctrl_ref:
                continue
            tn = _nearest(nid, g, board.footprints[p.footprint_ref].layer, p)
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


def verify_sink_paths(
    board: BoardModel,
    *,
    config: Optional[RouterConfig] = None,
    expected_sink_paths: Optional[int] = None,
) -> Tuple[int, int, bool]:
    """Check the copper graph independently of an already completed dual DRC."""
    expected, _ = _expected_sink_count(board)
    target = expected if expected_sink_paths is None else expected_sink_paths
    reached, missing, audit_ok = _check_all_sink_paths(board, config=config)
    if missing or reached < target:
        raise ValueError(f"Incomplete sink-path reconstruction ({reached}/{target}), missing={missing[:10]}")
    return reached, target, audit_ok


def check_connected_dual_drc(
    pcb_path: Union[str, Path],
    *,
    expected_sink_paths: Optional[int] = None,
    kicad_cli: Optional[Union[str, Path]] = None,
    mode: Optional[TopologyMode] = None,
    config: Optional[RouterConfig] = None,
    output_dir: Optional[Union[str, Path]] = None,
    strict: bool = True,
) -> Tuple[DRCReport, DualDrcReport]:
    """Run both checks once and keep the full refilled report for the pipeline."""
    path = Path(pcb_path)
    cli = find_kicad_cli(kicad_cli)
    if config is None and mode is not None:
        config = RouterConfig()
        config.topology.addr_cmd_ctrl_clock.mode = mode
    board = read_kicad_pcb(path, config)
    out_dir = Path(output_dir) if output_dir is not None else None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        saved = pool.submit(_run_isolated_drc, path, refill=False, cli=cli, out_dir=out_dir)
        if board.zones:
            report, refilled = _run_isolated_drc(path, refill=True, cli=cli, out_dir=out_dir)
            _, as_saved = saved.result()
        else:
            report, as_saved = saved.result()
            refilled = dict(as_saved)

    failures = [
        f"{label}: {res['errors']} errors, {res['opens']} opens"
        for label, res in (("refilled", refilled), ("as saved", as_saved))
        if res["errors"] or res["opens"]
    ]
    if strict and failures:
        raise ValueError(f"{path.name} ({', '.join(failures)})")

    expected, _ = _expected_sink_count(board)
    target = expected if expected_sink_paths is None else expected_sink_paths
    reached, missing, audit_ok = _check_all_sink_paths(board, config=config)
    if missing or reached < target:
        failures.append(f"incomplete sink-path reconstruction ({reached}/{target}), missing={missing[:10]}")
        if strict:
            raise ValueError(f"{path.name}: {failures[-1]}")
    return report, DualDrcReport(
        pcb_path=str(path),
        passed=not failures,
        as_saved=as_saved,
        refilled=refilled,
        ddr_net_count=len(board.ddr_groups.all_ddr_net_ids),
        measured_sink_paths=reached,
        expected_sink_paths=target,
        missing_paths=missing,
        audit_passed=audit_ok,
    )


def require_connected_dual_drc(
    pcb_path: Union[str, Path],
    *,
    expected_sink_paths: Optional[int] = None,
    kicad_cli: Optional[Union[str, Path]] = None,
    mode: Optional[TopologyMode] = None,
    config: Optional[RouterConfig] = None,
    output_dir: Optional[Union[str, Path]] = None,
) -> DualDrcReport:
    """Enforce zero errors and opens as saved and refilled, plus full path coverage."""
    return check_connected_dual_drc(
        pcb_path, expected_sink_paths=expected_sink_paths, kicad_cli=kicad_cli,
        mode=mode, config=config, output_dir=output_dir,
    )[1]


__all__ = [
    "DualDrcReport",
    "NON_CU_LAYER",
    "THROUGH_ALL_LAYERS",
    "compute_em_joint_target_length_mm",
    "lp_channel_spread_and_pretune",
    "maximize_safe_trace_widths",
    "prune_and_merge_barrels",
    "prune_and_merge_barrels_raw",
    "check_connected_dual_drc",
    "verify_sink_paths",
    "require_connected_dual_drc",
    "save_filled_planes",
]
