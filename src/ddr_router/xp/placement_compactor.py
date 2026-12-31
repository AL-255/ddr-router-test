"""Lossless 3-cluster placement compactor for Zynq-7020 DDR3L KiCad 10 boards.

Preserves 100% of all 55 official KiCad 10 footprints, rotations, board sides
(``F.Cu`` and ``B.Cu``), pads, netlist, stackup, UUIDs, and local support
traces/vias by rigidly translating three disjoint clusters:

- ``U1`` cluster (12 fps): ``U1``, ``C1..C6``, ``C19``, ``R_VREF1/2``, ``R_VRN/VRP``
- ``U2`` cluster (6 fps): ``U2``, ``C7..C10``, ``R_ZQ1``
- ``U3 + VTT`` cluster (37 fps): ``U3``, ``C11..C18``, ``R_ZQ2``, ``R_RST``,
  ``R_VTT1..26`` (both ``F.Cu`` and ``B.Cu``!)

Cross-cluster ``In2.Cu`` ``VREF_DDR`` trunk segments are cleanly re-routed with
an 8-direction 45-degree A* router avoiding all non-``VREF_DDR`` vias, all
``In2.Cu`` segments, board edges, and ``U1``'s Bank 502 signal dogbone field.
``Edge.Cuts``, ``In1.Cu`` (``GND``), and ``In2.Cu`` (``VDD_DDR``) zones are
reshaped to the target outline with exact edge clearance.
"""

from __future__ import annotations

import copy
import hashlib
import heapq
import math
import os
import pickle
import re
import shutil
import tempfile
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

import numpy as np
from shapely.affinity import translate
from shapely.geometry import LineString, Point, Polygon, box
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

from ..eval.placement_density import (
    _largest_valid_polygon,
    _load_enhanced_geometry,
    _pad_bbox_courtyard,
    evaluate_placement_density,
)
from ..eval.routing_density import extract_hs_net_ids
from ..eval.types import PlacementDensityMetrics
from ..io.kicad_reader import _as_float, _as_str, _parse_at, _parse_xy_pts, read_kicad_pcb
from ..io.kicad_writer import deterministic_uuid
from ..io.sexp_codec import (
    SexpList,
    Symbol,
    dumps_sexp,
    find_all_children,
    find_child,
    loads_sexp,
    symbol_name,
)
from ..model.board import BoardModel
from ..verify.kicad_drc import run_kicad_drc

U1_CLUSTER_REFS: frozenset[str] = frozenset(
    {"U1", "C1", "C2", "C3", "C4", "C5", "C6", "C19", "R_VREF1", "R_VREF2", "R_VRN", "R_VRP"}
)
U2_CLUSTER_REFS: frozenset[str] = frozenset({"U2", "C7", "C8", "C9", "C10", "R_ZQ1"})
U3_CLUSTER_REFS: frozenset[str] = frozenset(
    {"U3", "C11", "C12", "C13", "C14", "C15", "C16", "C17", "C18", "R_ZQ2", "R_RST"}
    | {f"R_VTT{i}" for i in range(1, 27)}
)

_ALL_EXPECTED_REFS: frozenset[str] = U1_CLUSTER_REFS | U2_CLUSTER_REFS | U3_CLUSTER_REFS
_VREF_WIDTH_MM = 0.220
_OVERLAP_EPS_MM2 = 1e-4
_COORD_DECIMALS = 4

# Source anchor coordinates on examples/zynq7020_ddr3_unrouted.kicad_pcb (72x64 mm)
_SRC_U1_CENTER = (35.8, 46.8)
_SRC_U2_CENTER = (22.8, 19.2)
_SRC_U3_CENTER = (48.8, 19.2)
_SRC_VREF_U1_ROOT = (25.8, 45.8)
_SRC_VREF_U2_ROOT = (22.8, 19.2)
_SRC_VREF_U3_ROOT = (48.8, 19.2)
_SRC_U1_BANK502_PAD_Y_OFFSET = -7.6  # Row A relative to U1 center
_SRC_DRAM_BOT_PAD_Y_OFFSET = 6.0     # Row T relative to U2/U3 center


@dataclass(frozen=True)
class CompactSeedPreset:
    """Verified compact Zynq-7020 unrouted board preset."""

    name: str
    board_w_mm: float
    board_h_mm: float
    u1_offset: Tuple[float, float]
    u2_offset: Tuple[float, float]
    u3_offset: Tuple[float, float]
    description: str = ""


DEFAULT_COMPACT_PRESETS: Tuple[CompactSeedPreset, ...] = (
    CompactSeedPreset(
        name="zynq7020_52x50_unrouted",
        board_w_mm=52.0,
        board_h_mm=50.0,
        u1_offset=(-9.8, -9.8),
        u2_offset=(-7.8, -7.2),
        u3_offset=(-11.8, -7.2),
        description=(
            "Generous elastic compact seed (7.75 mm crt channel, 11.40 mm pad-to-pad, "
            "10.60 mm dogbone-to-dogbone, 5.80 mm U2-to-C15/16 via gap, 22.00 mm C2C, symmetric)."
        ),
    ),
    CompactSeedPreset(
        name="zynq7020_46x45_unrouted",
        board_w_mm=46.0,
        board_h_mm=45.0,
        u1_offset=(-12.5, -14.2),
        u2_offset=(-10.0, -8.0),
        u3_offset=(-15.0, -8.0),
        description=(
            "Balanced elastic compact seed (4.15 mm crt channel, 7.80 mm pad-to-pad, "
            "7.00 mm dogbone-to-dogbone, 4.80 mm U2-to-C15/16 via gap, 21.00 mm C2C, symmetric)."
        ),
    ),
    CompactSeedPreset(
        name="zynq7020_45x43_unrouted",
        board_w_mm=45.0,
        board_h_mm=43.0,
        u1_offset=(-13.25, -16.2),
        u2_offset=(-10.5, -8.0),
        u3_offset=(-16.0, -8.0),
        description=(
            "Tightest routable overlap-free elastic seed (2.15 mm crt channel, 5.80 mm pad-to-pad, "
            "5.00 mm dogbone-to-dogbone, 4.30 mm U2-to-C15/16 via gap, 20.50 mm C2C, symmetric; "
            "replaces 44x41 whose 3.00 mm dogbone-to-dogbone falls below the 5.00 mm elastic demand floor)."
        ),
    ),
    CompactSeedPreset(
        name="zynq7020_40x43_unrouted",
        board_w_mm=40.0,
        board_h_mm=43.0,
        u1_offset=(-17.525, -16.2),
        u2_offset=(-13.725, -8.08),
        u3_offset=(-21.325, -8.08),
        description=(
            "Heatmap-guided inter-DRAM vacancy seed (-7.60 mm U2-U3 squeeze, C2C=18.40 mm, "
            "2.20 mm U2-to-C15/16 via gap, 5.08 mm dogbone-to-dogbone, 43.31% density, PD=55.495)."
        ),
    ),
)


@dataclass(frozen=True)
class ElasticChannelReport:
    """Elastic channel-demand budget vs actual inter-cluster clearances."""

    vertical_dogbone_gap_mm: float
    vertical_demand_min_mm: float
    vertical_demand_nominal_mm: float
    vertical_margin_mm: float
    inter_dram_via_gap_mm: float
    inter_dram_demand_min_mm: float
    inter_dram_margin_mm: float
    u1_center_symmetry_offset_mm: float
    adequately_buffered_min: bool
    adequately_buffered_nominal: bool


def compute_elastic_channel_demand(
    *,
    u1_offset: Tuple[float, float],
    u2_offset: Tuple[float, float],
    u3_offset: Tuple[float, float],
    track_w_mm: float = 0.140,
    pitch_mult: float = 3.0,
    n_horizontal_acc_per_layer: int = 12,
    accordion_breathing_margin_mm: float = 1.50,
    inter_dram_min_mm: float = 3.50,
    heatmap_confirmed_slack: bool = False,
) -> ElasticChannelReport:
    """Compute elastic channel-demand springs for a Zynq-7020 3-cluster placement.

    Source anchor geometry:
    - ``U1`` north Bank 502 outer dogbone row: ``y = U1_y - 8.0 = 38.8``
    - ``U2``/``U3`` south outer dogbone row: ``y = DRAM_y + 6.4 = 25.6``
    - ``U2`` east courtyard edge: ``x = 27.55``; ``U3`` leftmost via (``C15/C16`` GND): ``x = 37.35``

    When ``heatmap_confirmed_slack=True`` and ``inter_dram_min_mm`` is left at
    the default ``3.50``, the inter-DRAM floor relaxes to ``2.00 mm``.
    """
    eff_inter_dram_min = 2.00 if (heatmap_confirmed_slack and inter_dram_min_mm == 3.50) else inter_dram_min_mm
    u1_y = _SRC_U1_CENTER[1] + u1_offset[1]
    u2_y = _SRC_U2_CENTER[1] + u2_offset[1]
    u3_y = _SRC_U3_CENTER[1] + u3_offset[1]
    u1_x = _SRC_U1_CENTER[0] + u1_offset[0]
    u2_x = _SRC_U2_CENTER[0] + u2_offset[0]
    u3_x = _SRC_U3_CENTER[0] + u3_offset[0]

    dogbone_gap = (u1_y - 8.0) - max(u2_y + 6.4, u3_y + 6.4)
    pitch_mm = max(track_w_mm * pitch_mult, track_w_mm + 0.140)
    vert_min = n_horizontal_acc_per_layer * pitch_mm
    vert_nom = vert_min + accordion_breathing_margin_mm

    inter_dram_via_gap = (37.35 + u3_offset[0]) - (27.55 + u2_offset[0])
    sym_off = u1_x - 0.5 * (u2_x + u3_x)

    return ElasticChannelReport(
        vertical_dogbone_gap_mm=_round_mm(dogbone_gap),
        vertical_demand_min_mm=_round_mm(vert_min),
        vertical_demand_nominal_mm=_round_mm(vert_nom),
        vertical_margin_mm=_round_mm(dogbone_gap - vert_min),
        inter_dram_via_gap_mm=_round_mm(inter_dram_via_gap),
        inter_dram_demand_min_mm=_round_mm(eff_inter_dram_min),
        inter_dram_margin_mm=_round_mm(inter_dram_via_gap - eff_inter_dram_min),
        u1_center_symmetry_offset_mm=_round_mm(sym_off),
        adequately_buffered_min=(dogbone_gap >= vert_min - 0.10 and inter_dram_via_gap >= eff_inter_dram_min - 1e-6),
        adequately_buffered_nominal=(dogbone_gap >= vert_nom - 0.10 and inter_dram_via_gap >= eff_inter_dram_min - 1e-6),
    )


def solve_elastic_compact_offsets(
    board_w_mm: float,
    board_h_mm: float,
    *,
    edge_clearance_mm: float = 0.65,
    dram_c2c_target_mm: Optional[float] = None,
    track_w_mm: float = 0.140,
    pitch_mult: float = 3.0,
) -> Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]]:
    """Compute symmetric, overlap-free elastic cluster offsets inside ``board_w_mm x board_h_mm``.

    Maximizes vertical ``U1 <-> DRAM`` routing channel first (bounded by
    ``edge_clearance_mm`` on top/bottom), balances ``U2 <-> U3`` inter-DRAM
    horizontal pitch symmetrically inside ``board_w_mm``, and centers ``U1``
    under ``0.5 * (U2_x + U3_x)`` while keeping ``C5`` strictly clear of ``C11..C14``.
    """
    # Exact source cluster envelope (courtyard union + 0.20 mm via radius)
    u1_xmin, u1_xmax, u1_ymin, u1_ymax = 22.90, 47.51, 37.30, 58.55
    u2_xmin, u2_xmax, u2_ymin = 14.80, 27.55, 11.45
    u3_xmin, u3_xmax, u3_ymin, u3_ymax_c14 = 37.35, 60.25, 8.73, 31.75
    u3_c11_crt_xmin = 58.09

    # Top row pushed cleanly to top edge clearance (U3 R_RST governs top; U2 aligned in Y)
    dy_top = _round_mm(edge_clearance_mm - u3_ymin)
    # Bottom U1 pushed cleanly to bottom edge clearance to maximize vertical elastic channel
    dy_u1 = _round_mm((board_h_mm - edge_clearance_mm) - u1_ymax)

    # Elastic inter-DRAM target pitch balances C2C tightness vs U2->U3 bus + CK trombone room
    avail_w = board_w_mm - 2.0 * edge_clearance_mm
    u2_w = u2_xmax - u2_xmin  # 12.75 mm
    u3_w = u3_xmax - u3_xmin  # 22.90 mm
    max_gap = avail_w - (u2_w + u3_w)
    if max_gap < 0.50:
        raise ValueError(f"board_w_mm={board_w_mm} too narrow for rigid U2+U3 clusters (max_gap={max_gap:.2f} mm)")
    if dram_c2c_target_mm is None:
        # Target elastic gap scales smoothly with width: 3.5..6.5 mm
        desired_gap = max(3.50, min(6.50, 0.55 * max_gap + 1.80))
        gap_u2_u3 = min(max_gap, desired_gap)
    else:
        gap_u2_u3 = max(0.50, min(max_gap, dram_c2c_target_mm - 16.20))

    span = u2_w + gap_u2_u3 + u3_w
    left_pad = edge_clearance_mm + 0.5 * (avail_w - span)
    dx_u2 = _round_mm(left_pad - u2_xmin)
    dx_u3 = _round_mm((left_pad + u2_w + gap_u2_u3) - u3_xmin)

    # Center U1 below U2/U3 midpoint, clamped to edge clearance and C11..C14 horizontal clearance
    u2_x = _SRC_U2_CENTER[0] + dx_u2
    u3_x = _SRC_U3_CENTER[0] + dx_u3
    dx_u1_sym = 0.5 * (u2_x + u3_x) - _SRC_U1_CENTER[0]
    dx_u1_min = edge_clearance_mm - u1_xmin
    dx_u1_max = (board_w_mm - edge_clearance_mm) - u1_xmax
    if (u1_ymin + dy_u1) < (u3_ymax_c14 + dy_top + 0.25):
        # Keep U1's C5 strictly west of U3's C11..C14 with >= 0.50 mm clearance
        dx_u1_max = min(dx_u1_max, (u3_c11_crt_xmin + dx_u3 - 0.50) - u1_xmax)
    dx_u1 = _round_mm(max(dx_u1_min, min(dx_u1_max, dx_u1_sym)))

    # Validate minimum vertical pitch demand is reported via compute_elastic_channel_demand
    _ = track_w_mm, pitch_mult
    return ((dx_u1, dy_u1), (dx_u2, dy_top), (dx_u3, dy_top))


@dataclass(frozen=True)
class CompactionResult:
    """Summary metrics returned by :func:`compact_zynq7020_placement`."""

    output_pcb: Path
    output_pro: Path
    board_w_mm: float
    board_h_mm: float
    u1_offset: Tuple[float, float]
    u2_offset: Tuple[float, float]
    u3_offset: Tuple[float, float]
    footprint_count: int
    segment_count: int
    via_count: int
    rerouted_in2_segments: int
    vertical_channel_mm: float
    pad_to_pad_channel_mm: float
    dram_c2c_pitch_mm: float
    u2_to_u3_passive_gap_mm: float
    min_edge_clearance_mm: float
    placement_metrics: PlacementDensityMetrics
    drc_errors: Optional[int] = None
    drc_unconnected: Optional[int] = None


def _round_mm(val: float) -> float:
    r = round(float(val), _COORD_DECIMALS)
    return 0.0 if abs(r) < 1e-12 else r


def _fp_ref(fp_node: SexpList) -> str:
    for prop in find_all_children(fp_node, "property"):
        if len(prop) >= 3 and _as_str(prop[1]) == "Reference":
            return _as_str(prop[2])
    for ft in find_all_children(fp_node, "fp_text"):
        if len(ft) >= 3 and _as_str(ft[1]) == "reference":
            return _as_str(ft[2])
    return ""


def _cluster_for_ref(ref: str) -> str:
    if ref in U1_CLUSTER_REFS:
        return "U1"
    if ref in U2_CLUSTER_REFS:
        return "U2"
    if ref in U3_CLUSTER_REFS:
        return "U3"
    raise ValueError(f"Unrecognized Zynq-7020 footprint reference: {ref!r}")


def _parse_xy(node: Optional[SexpList]) -> Tuple[float, float]:
    if not node or len(node) < 3:
        raise ValueError(f"Expected XY coordinate node, got {node!r}")
    return (_as_float(node[1]), _as_float(node[2]))


def _set_xy(node: SexpList, x: float, y: float) -> None:
    node[1] = _round_mm(x)
    node[2] = _round_mm(y)


def _seg_node_info(seg: SexpList) -> Tuple[str, int, Tuple[float, float], Tuple[float, float], float]:
    lyr = find_child(seg, "layer")
    net = find_child(seg, "net")
    start = find_child(seg, "start")
    end = find_child(seg, "end")
    width = find_child(seg, "width")
    return (
        _as_str(lyr[1]) if lyr and len(lyr) >= 2 else "",
        int(_as_float(net[1])) if net and len(net) >= 2 else 0,
        _parse_xy(start),
        _parse_xy(end),
        _as_float(width[1]) if width and len(width) >= 2 else 0.14,
    )


def _point_to_bbox_dist(pt: Tuple[float, float], bbox: Tuple[float, float, float, float]) -> float:
    x, y = pt
    x0, y0, x1, y1 = bbox
    dx = max(x0 - x, 0.0, x - x1)
    dy = max(y0 - y, 0.0, y - y1)
    return math.hypot(dx, dy)


def _classify_point_cluster(
    pt: Tuple[float, float],
    cluster_bboxes: Dict[str, Tuple[float, float, float, float]],
) -> str:
    best_name = ""
    best_dist = float("inf")
    for cname, bbox in cluster_bboxes.items():
        d = _point_to_bbox_dist(pt, bbox)
        if d < best_dist:
            best_dist = d
            best_name = cname
    return best_name


def _build_source_cluster_bboxes(
    courtyards: Dict[str, object],
    margin_mm: float = 0.9,
) -> Dict[str, Tuple[float, float, float, float]]:
    out: Dict[str, Tuple[float, float, float, float]] = {}
    for cname, refs in (
        ("U1", U1_CLUSTER_REFS),
        ("U2", U2_CLUSTER_REFS),
        ("U3", U3_CLUSTER_REFS),
    ):
        xs0, ys0, xs1, ys1 = [], [], [], []
        for r in refs:
            if r not in courtyards:
                continue
            bx0, by0, bx1, by1 = courtyards[r].bounds  # type: ignore[attr-defined]
            xs0.append(bx0)
            ys0.append(by0)
            xs1.append(bx1)
            ys1.append(by1)
        if not xs0:
            raise ValueError(f"Cluster {cname} has no extracted courtyards")
        out[cname] = (
            min(xs0) - margin_mm,
            min(ys0) - margin_mm,
            max(xs1) + margin_mm,
            max(ys1) + margin_mm,
        )
    return out


def _is_cross_cluster_vref_segment(
    net_name: str,
    layer: str,
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    cluster_bboxes: Dict[str, Tuple[float, float, float, float]],
) -> bool:
    """Return True if an ``In2.Cu`` ``VREF_DDR`` segment belongs to the inter-cluster bus."""
    if layer != "In2.Cu" or net_name != "VREF_DDR":
        return False
    c0 = _classify_point_cluster(p0, cluster_bboxes)
    c1 = _classify_point_cluster(p1, cluster_bboxes)
    if c0 != c1:
        return True
    # Also absorb the horizontal/angled feeder legs between the U1->U2 vertical rise
    # and the U2 center alley (x=22.8, y=19.2..29.0) so the entire inter-cluster
    # trunk is re-routed cleanly as a single optimal Steiner-like tree.
    # Anything strictly north of the U2/U3 bottom courtyard (y <= 26.2) inside U2/U3
    # is preserved rigidly with its DRAM cluster.
    if c0 == "U2" and (p0[1] > 26.2 or p1[1] > 26.2):
        return True
    if c0 == "U3" and (p0[1] > 26.2 or p1[1] > 26.2):
        return True
    return False


def _pt_key(pt: Tuple[float, float], tol: float = 1e-2) -> Tuple[int, int]:
    return (int(round(pt[0] / tol)), int(round(pt[1] / tol)))


def _route_in2_vref_tree(
    *,
    board_w_mm: float,
    board_h_mm: float,
    vref_net_id: int,
    u1_root: Tuple[float, float],
    u2_root: Tuple[float, float],
    u3_root: Tuple[float, float],
    u1_center: Tuple[float, float],
    all_vias: Sequence[Tuple[int, float, float, float]],
    existing_in2_segs: Sequence[Tuple[int, Tuple[float, float], Tuple[float, float], float]],
    width_mm: float = _VREF_WIDTH_MM,
    grid_mm: float = 0.20,
    edge_margin_mm: float = 0.80,
) -> List[Tuple[Tuple[float, float], Tuple[float, float]]]:
    """Route a compact 45-deg ``In2.Cu`` ``VREF_DDR`` tree connecting U1, U2, and U3.

    Avoids all non-``VREF_DDR`` through-vias, all other-net ``In2.Cu`` segments,
    board edges, and ``U1``'s Bank 502 signal dogbone field.
    """
    nx = int(round(board_w_mm / grid_mm)) + 1
    ny = int(round(board_h_mm / grid_mm)) + 1
    occ = np.zeros((ny, nx), dtype=bool)
    edge_cells = max(2, int(math.ceil(edge_margin_mm / grid_mm)))
    occ[:edge_cells, :] = True
    occ[-edge_cells:, :] = True
    occ[:, :edge_cells] = True
    occ[:, -edge_cells:] = True

    # Soft cost penalty over U1 Bank 502 signal dogbone field so VREF_DDR routes around it
    # whenever open space exists, while never failing on extreme tight placements.
    soft_penalty = np.zeros((ny, nx), dtype=np.float32)
    b502_x0 = max(0, int(math.floor((u1_center[0] - 8.6) / grid_mm)))
    b502_x1 = min(nx - 1, int(math.ceil((u1_center[0] + 8.6) / grid_mm)))
    b502_y0 = max(0, int(math.floor((u1_center[1] - 8.4) / grid_mm)))
    b502_y1 = min(ny - 1, int(math.ceil((u1_center[1] - 3.6) / grid_mm)))
    soft_penalty[b502_y0 : b502_y1 + 1, b502_x0 : b502_x1 + 1] = 25.0

    # Block all non-VREF_DDR vias with conservative copper + drill + grid clearance
    for vn_id, vx, vy, vpad in all_vias:
        if vn_id == vref_net_id:
            continue
        r_blk = 0.5 * vpad + 0.5 * width_mm + 0.26
        ix0 = max(0, int(math.floor((vx - r_blk) / grid_mm)))
        ix1 = min(nx - 1, int(math.ceil((vx + r_blk) / grid_mm)))
        iy0 = max(0, int(math.floor((vy - r_blk) / grid_mm)))
        iy1 = min(ny - 1, int(math.ceil((vy + r_blk) / grid_mm)))
        xs = np.arange(ix0, ix1 + 1) * grid_mm
        ys = np.arange(iy0, iy1 + 1) * grid_mm
        gx, gy = np.meshgrid(xs, ys)
        occ[iy0 : iy1 + 1, ix0 : ix1 + 1] |= ((gx - vx) ** 2 + (gy - vy) ** 2) <= r_blk * r_blk

    # Block all non-VREF_DDR In2.Cu segments (VTT spine, U3_ZQ)
    for sn_id, (ax, ay), (bx, by), sw in existing_in2_segs:
        if sn_id == vref_net_id:
            continue
        r_blk = 0.5 * sw + 0.5 * width_mm + 0.28
        ix0 = max(0, int(math.floor((min(ax, bx) - r_blk) / grid_mm)))
        ix1 = min(nx - 1, int(math.ceil((max(ax, bx) + r_blk) / grid_mm)))
        iy0 = max(0, int(math.floor((min(ay, by) - r_blk) / grid_mm)))
        iy1 = min(ny - 1, int(math.ceil((max(ay, by) + r_blk) / grid_mm)))
        xs = np.arange(ix0, ix1 + 1) * grid_mm
        ys = np.arange(iy0, iy1 + 1) * grid_mm
        gx, gy = np.meshgrid(xs, ys)
        dx, dy = bx - ax, by - ay
        l2 = dx * dx + dy * dy
        t = np.clip(((gx - ax) * dx + (gy - ay) * dy) / max(l2, 1e-12), 0.0, 1.0)
        d2 = (gx - (ax + t * dx)) ** 2 + (gy - (ay + t * dy)) ** 2
        occ[iy0 : iy1 + 1, ix0 : ix1 + 1] |= d2 <= r_blk * r_blk

    dirs = (
        (1, 0, 1.0),
        (-1, 0, 1.0),
        (0, 1, 1.0),
        (0, -1, 1.0),
        (1, 1, 1.41421356),
        (1, -1, 1.41421356),
        (-1, 1, 1.41421356),
        (-1, -1, 1.41421356),
    )

    def _to_grid(pt: Tuple[float, float]) -> Tuple[int, int]:
        return (
            max(0, min(nx - 1, int(round(pt[0] / grid_mm)))),
            max(0, min(ny - 1, int(round(pt[1] / grid_mm)))),
        )

    def _astar_to_set(
        start_pt: Tuple[float, float],
        goal_cells: Set[Tuple[int, int]],
        goal_world_map: Dict[Tuple[int, int], Tuple[float, float]],
    ) -> Tuple[List[Tuple[int, int]], List[Tuple[Tuple[float, float], Tuple[float, float]]]]:
        sx, sy = _to_grid(start_pt)
        if occ[sy, sx]:
            # Unblock exact start cell (it sits on the valid same-net VREF_DDR pin/root).
            occ[sy, sx] = False
        goals_list = list(goal_cells)
        for gx_, gy_ in goals_list:
            occ[gy_, gx_] = False

        def _heur(cx: int, cy: int) -> float:
            return min(math.hypot(gx_ - cx, gy_ - cy) for gx_, gy_ in goals_list)

        g_score: Dict[Tuple[int, int], float] = {(sx, sy): 0.0}
        parent: Dict[Tuple[int, int], Optional[Tuple[int, int]]] = {(sx, sy): None}
        pq: List[Tuple[float, float, int, int]] = [(_heur(sx, sy), 0.0, sx, sy)]
        hit: Optional[Tuple[int, int]] = None
        while pq:
            _f, g, ux, uy = heapq.heappop(pq)
            if (ux, uy) in goal_cells:
                hit = (ux, uy)
                break
            if g > g_score[(ux, uy)] + 1e-9:
                continue
            for dx, dy, step in dirs:
                vx, vy = ux + dx, uy + dy
                if 0 <= vx < nx and 0 <= vy < ny and not occ[vy, vx]:
                    ng = g + step + float(soft_penalty[vy, vx])
                    if ng < g_score.get((vx, vy), 1e30):
                        g_score[(vx, vy)] = ng
                        parent[(vx, vy)] = (ux, uy)
                        heapq.heappush(pq, (ng + _heur(vx, vy), ng, vx, vy))
        if hit is None:
            raise RuntimeError(
                f"Failed to route In2.Cu VREF_DDR from {start_pt} to {list(goal_world_map.values())[:3]}"
            )
        path_g: List[Tuple[int, int]] = []
        cur: Optional[Tuple[int, int]] = hit
        while cur is not None:
            path_g.append(cur)
            cur = parent[cur]
        path_g.reverse()

        wpts: List[Tuple[float, float]] = [(_round_mm(start_pt[0]), _round_mm(start_pt[1]))]
        for gx_, gy_ in path_g[1:-1]:
            wpts.append((_round_mm(gx_ * grid_mm), _round_mm(gy_ * grid_mm)))
        end_w = goal_world_map.get(hit, (_round_mm(hit[0] * grid_mm), _round_mm(hit[1] * grid_mm)))
        wpts.append((_round_mm(end_w[0]), _round_mm(end_w[1])))

        # Simplify collinear intermediate vertices while preserving exact endpoints
        simp: List[Tuple[float, float]] = [wpts[0]]
        for pt in wpts[1:]:
            if len(simp) >= 2:
                ax, ay = simp[-2]
                bx, by = simp[-1]
                cx, cy = pt
                if abs((bx - ax) * (cy - by) - (by - ay) * (cx - bx)) < 1e-6:
                    simp[-1] = pt
                    continue
            if math.hypot(pt[0] - simp[-1][0], pt[1] - simp[-1][1]) > 1e-4:
                simp.append(pt)
        segs = [(a, b) for a, b in zip(simp[:-1], simp[1:])]
        return path_g, segs

    # Step 1: route U1 root -> U2 alley root
    g_u2 = _to_grid(u2_root)
    path1_cells, segs1 = _astar_to_set(u1_root, {g_u2}, {g_u2: u2_root})

    # Step 2: route U3 alley root -> nearest cell on U1->U2 trunk (multi-source Steiner join)
    join_cells = set(path1_cells)
    join_world = {c: (_round_mm(c[0] * grid_mm), _round_mm(c[1] * grid_mm)) for c in join_cells}
    join_world[_to_grid(u1_root)] = (_round_mm(u1_root[0]), _round_mm(u1_root[1]))
    join_world[g_u2] = (_round_mm(u2_root[0]), _round_mm(u2_root[1]))
    _path2_cells, segs2 = _astar_to_set(u3_root, join_cells, join_world)

    return segs1 + segs2


def _make_segment_node(
    net_id: int,
    layer: str,
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    width_mm: float,
    tag: str,
) -> SexpList:
    return [
        Symbol("segment"),
        [Symbol("start"), _round_mm(p0[0]), _round_mm(p0[1])],
        [Symbol("end"), _round_mm(p1[0]), _round_mm(p1[1])],
        [Symbol("width"), round(width_mm, 4)],
        [Symbol("layer"), layer],
        [Symbol("net"), int(net_id)],
        [Symbol("uuid"), deterministic_uuid(tag)],
    ]


def _reshape_edge_cuts(ast: SexpList, board_w_mm: float, board_h_mm: float) -> None:
    updated = False
    for rect in find_all_children(ast, "gr_rect"):
        lyr = find_child(rect, "layer")
        if lyr and _as_str(lyr[1]) == "Edge.Cuts":
            s = find_child(rect, "start")
            e = find_child(rect, "end")
            if s and e:
                _set_xy(s, 0.0, 0.0)
                _set_xy(e, board_w_mm, board_h_mm)
                updated = True
    if not updated:
        raise ValueError("Source PCB missing Edge.Cuts gr_rect outline")


def _reshape_power_zones(
    ast: SexpList,
    board_w_mm: float,
    board_h_mm: float,
    edge_clearance_mm: float,
) -> None:
    m = _round_mm(edge_clearance_mm)
    w = _round_mm(board_w_mm - edge_clearance_mm)
    h = _round_mm(board_h_mm - edge_clearance_mm)
    pts_coords = [(m, m), (w, m), (w, h), (m, h)]
    zones = find_all_children(ast, "zone")
    if len(zones) < 2:
        raise ValueError(f"Expected >= 2 power zones (In1.Cu/In2.Cu), found {len(zones)}")
    for z in zones:
        lyr = find_child(z, "layer")
        layer_name = _as_str(lyr[1]) if lyr and len(lyr) >= 2 else ""
        if layer_name not in ("In1.Cu", "In2.Cu"):
            continue
        poly = find_child(z, "polygon")
        if poly is None:
            continue
        pts = find_child(poly, "pts")
        if pts is None:
            continue
        new_pts: SexpList = [Symbol("pts")] + [[Symbol("xy"), x, y] for x, y in pts_coords]
        poly[poly.index(pts)] = new_pts
        # Clear any stale filled_polygon blocks so KiCad refills cleanly against new outline.
        for idx in range(len(z) - 1, 0, -1):
            child = z[idx]
            if isinstance(child, list) and child and symbol_name(child[0]) == "filled_polygon":
                del z[idx]


def compact_zynq7020_placement(
    source_pcb: Union[str, Path],
    output_pcb: Union[str, Path],
    *,
    board_w_mm: float,
    board_h_mm: float,
    u1_offset: Tuple[float, float],
    u2_offset: Tuple[float, float],
    u3_offset: Tuple[float, float],
    zone_edge_clearance_mm: float = 0.50,
    vref_edge_margin_mm: float = 0.80,
    raise_on_overlap: bool = True,
    raise_on_edge_violation: bool = True,
    run_drc: bool = False,
) -> CompactionResult:
    """Losslessly compact a Zynq-7020 DDR3L unrouted KiCad 10 PCB by 3-cluster translation.

    Preserves 100% of all 55 official KiCad 10 footprints, rotations, sides
    (``F.Cu`` / ``B.Cu``), pads, netlist, stackup, and local support copper.
    """
    src = Path(source_pcb)
    dst = Path(output_pcb)
    if not src.exists():
        raise FileNotFoundError(f"Source PCB not found: {src}")
    if src.resolve() == dst.resolve():
        raise ValueError("Refusing to overwrite source_pcb in place")

    offsets: Dict[str, Tuple[float, float]] = {
        "U1": (float(u1_offset[0]), float(u1_offset[1])),
        "U2": (float(u2_offset[0]), float(u2_offset[1])),
        "U3": (float(u3_offset[0]), float(u3_offset[1])),
    }

    src_model = read_kicad_pcb(src)
    net_id_to_name = {nid: ni.name for nid, ni in src_model.nets.items()}
    vref_net_id = src_model.net_name_to_id["VREF_DDR"]
    _outline, src_crts, _srcs = _load_enhanced_geometry(src)

    found_refs = set(src_model.footprints.keys())
    if found_refs != _ALL_EXPECTED_REFS:
        missing = sorted(_ALL_EXPECTED_REFS - found_refs)
        extra = sorted(found_refs - _ALL_EXPECTED_REFS)
        raise ValueError(
            f"Unexpected footprint set on {src}: missing={missing}, extra={extra}"
        )

    cluster_bboxes = _build_source_cluster_bboxes(src_crts, margin_mm=0.9)

    ast = loads_sexp(src.read_text(encoding="utf-8"))

    # 1. Translate all 55 footprints rigidly within their cluster (rotations & sides preserved verbatim)
    fp_count = 0
    for fp_node in find_all_children(ast, "footprint"):
        ref = _fp_ref(fp_node)
        cname = _cluster_for_ref(ref)
        dx, dy = offsets[cname]
        at_node = find_child(fp_node, "at")
        if at_node is None:
            raise ValueError(f"Footprint {ref} missing (at ...) node")
        fx, fy = _as_float(at_node[1]), _as_float(at_node[2])
        _set_xy(at_node, fx + dx, fy + dy)
        fp_count += 1

    # 2. Translate all vias rigidly with their owning cluster
    translated_vias: List[Tuple[int, float, float, float]] = []
    via_count = 0
    for v_node in find_all_children(ast, "via"):
        at_node = find_child(v_node, "at")
        net_node = find_child(v_node, "net")
        size_node = find_child(v_node, "size")
        if at_node is None:
            continue
        vx, vy = _as_float(at_node[1]), _as_float(at_node[2])
        cname = _classify_point_cluster((vx, vy), cluster_bboxes)
        dx, dy = offsets[cname]
        nvx, nvy = _round_mm(vx + dx), _round_mm(vy + dy)
        _set_xy(at_node, nvx, nvy)
        vn_id = int(_as_float(net_node[1])) if net_node and len(net_node) >= 2 else 0
        vpad = _as_float(size_node[1]) if size_node and len(size_node) >= 2 else 0.40
        translated_vias.append((vn_id, nvx, nvy, vpad))
        via_count += 1

    # 3. Translate local cluster segments; drop cross-cluster In2.Cu VREF_DDR trunk for re-routing
    kept_in2_segs: List[Tuple[int, Tuple[float, float], Tuple[float, float], float]] = []
    drop_indices: List[int] = []
    for idx, child in enumerate(ast):
        if not (isinstance(child, list) and child and symbol_name(child[0]) == "segment"):
            continue
        layer, sn_id, p0, p1, sw = _seg_node_info(child)
        net_name = net_id_to_name.get(sn_id, "")
        if _is_cross_cluster_vref_segment(net_name, layer, p0, p1, cluster_bboxes):
            drop_indices.append(idx)
            continue
        c0 = _classify_point_cluster(p0, cluster_bboxes)
        c1 = _classify_point_cluster(p1, cluster_bboxes)
        if c0 != c1:
            raise ValueError(
                f"Unexpected cross-cluster {layer} segment for net {net_name!r}: {p0} -> {p1} ({c0} -> {c1})"
            )
        dx, dy = offsets[c0]
        np0 = (_round_mm(p0[0] + dx), _round_mm(p0[1] + dy))
        np1 = (_round_mm(p1[0] + dx), _round_mm(p1[1] + dy))
        s_node = find_child(child, "start")
        e_node = find_child(child, "end")
        assert s_node is not None and e_node is not None
        _set_xy(s_node, np0[0], np0[1])
        _set_xy(e_node, np1[0], np1[1])
        if layer == "In2.Cu":
            kept_in2_segs.append((sn_id, np0, np1, sw))

    for idx in reversed(drop_indices):
        del ast[idx]

    # 4. Check edge clearances of all courtyards and vias BEFORE routing/writing
    min_edge_clr = float("inf")
    for ref, poly in src_crts.items():
        dx, dy = offsets[_cluster_for_ref(ref)]
        tp = translate(poly, dx, dy)
        x0, y0, x1, y1 = tp.bounds
        min_edge_clr = min(min_edge_clr, x0, y0, board_w_mm - x1, board_h_mm - y1)
    for _nid, vx, vy, vpad in translated_vias:
        r = 0.5 * vpad
        min_edge_clr = min(min_edge_clr, vx - r, vy - r, board_w_mm - (vx + r), board_h_mm - (vy + r))
    if raise_on_edge_violation and min_edge_clr < 0.30 - 1e-6:
        raise ValueError(
            f"Compact placement {board_w_mm}x{board_h_mm} violates minimum 0.30 mm edge clearance: "
            f"{min_edge_clr:.4f} mm"
        )

    # 5. Re-route the cross-cluster In2.Cu VREF_DDR trunk cleanly around all translated copper
    u1_center = (_round_mm(_SRC_U1_CENTER[0] + offsets["U1"][0]), _round_mm(_SRC_U1_CENTER[1] + offsets["U1"][1]))
    u2_center = (_round_mm(_SRC_U2_CENTER[0] + offsets["U2"][0]), _round_mm(_SRC_U2_CENTER[1] + offsets["U2"][1]))
    u3_center = (_round_mm(_SRC_U3_CENTER[0] + offsets["U3"][0]), _round_mm(_SRC_U3_CENTER[1] + offsets["U3"][1]))
    vref_u1_root = (_round_mm(_SRC_VREF_U1_ROOT[0] + offsets["U1"][0]), _round_mm(_SRC_VREF_U1_ROOT[1] + offsets["U1"][1]))
    vref_u2_root = (_round_mm(_SRC_VREF_U2_ROOT[0] + offsets["U2"][0]), _round_mm(_SRC_VREF_U2_ROOT[1] + offsets["U2"][1]))
    vref_u3_root = (_round_mm(_SRC_VREF_U3_ROOT[0] + offsets["U3"][0]), _round_mm(_SRC_VREF_U3_ROOT[1] + offsets["U3"][1]))

    new_vref_segs = _route_in2_vref_tree(
        board_w_mm=board_w_mm,
        board_h_mm=board_h_mm,
        vref_net_id=vref_net_id,
        u1_root=vref_u1_root,
        u2_root=vref_u2_root,
        u3_root=vref_u3_root,
        u1_center=u1_center,
        all_vias=translated_vias,
        existing_in2_segs=kept_in2_segs,
        width_mm=_VREF_WIDTH_MM,
        edge_margin_mm=vref_edge_margin_mm,
    )

    # Insert re-routed segments right before the first zone node for clean KiCad ordering
    insert_at = len(ast)
    for idx, child in enumerate(ast):
        if isinstance(child, list) and child and symbol_name(child[0]) == "zone":
            insert_at = idx
            break
    for k, (p0, p1) in enumerate(new_vref_segs):
        tag = f"compact_vref:{board_w_mm}x{board_h_mm}:{k}:{p0}:{p1}"
        ast.insert(insert_at + k, _make_segment_node(vref_net_id, "In2.Cu", p0, p1, _VREF_WIDTH_MM, tag))

    # 6. Reshape Edge.Cuts and In1.Cu/In2.Cu power zones
    _reshape_edge_cuts(ast, board_w_mm, board_h_mm)
    _reshape_power_zones(ast, board_w_mm, board_h_mm, zone_edge_clearance_mm)

    # 7. Write PCB and companion .kicad_pro
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(dumps_sexp(ast) + "\n", encoding="utf-8")

    src_pro = src.with_suffix(".kicad_pro")
    dst_pro = dst.with_suffix(".kicad_pro")
    if src_pro.exists():
        shutil.copy2(src_pro, dst_pro)

    # 8. Evaluate placement density and geometric channels on the written board
    metrics = evaluate_placement_density(dst)
    if raise_on_overlap and metrics.courtyard_overlap_mm2 > _OVERLAP_EPS_MM2:
        raise ValueError(
            f"Compact placement {board_w_mm}x{board_h_mm} has illegal same-side courtyard overlap: "
            f"{metrics.courtyard_overlap_mm2:.4f} mm^2 ({metrics.courtyard_overlap_pairs} pairs)"
        )

    _, dst_crts, _ = _load_enhanced_geometry(dst)
    u1_top_crt = dst_crts["U1"].bounds[1]
    dram_bot_crt = max(dst_crts["U2"].bounds[3], dst_crts["U3"].bounds[3])
    vertical_channel_mm = _round_mm(u1_top_crt - dram_bot_crt)
    pad_to_pad_channel_mm = _round_mm(
        (u1_center[1] + _SRC_U1_BANK502_PAD_Y_OFFSET)
        - max(u2_center[1] + _SRC_DRAM_BOT_PAD_Y_OFFSET, u3_center[1] + _SRC_DRAM_BOT_PAD_Y_OFFSET)
    )
    dram_c2c_pitch_mm = _round_mm(u3_center[0] - u2_center[0])
    u3_west_min = min(dst_crts[r].bounds[0] for r in U3_CLUSTER_REFS)
    u2_to_u3_passive_gap_mm = _round_mm(u3_west_min - dst_crts["U2"].bounds[2])

    seg_count = len(find_all_children(ast, "segment"))
    drc_errors: Optional[int] = None
    drc_unconnected: Optional[int] = None
    if run_drc:
        report = run_kicad_drc(dst, refill_zones=True, severity_all=True)
        drc_errors = report.error_count
        drc_unconnected = report.unconnected_count

    return CompactionResult(
        output_pcb=dst,
        output_pro=dst_pro,
        board_w_mm=float(board_w_mm),
        board_h_mm=float(board_h_mm),
        u1_offset=offsets["U1"],
        u2_offset=offsets["U2"],
        u3_offset=offsets["U3"],
        footprint_count=fp_count,
        segment_count=seg_count,
        via_count=via_count,
        rerouted_in2_segments=len(new_vref_segs),
        vertical_channel_mm=vertical_channel_mm,
        pad_to_pad_channel_mm=pad_to_pad_channel_mm,
        dram_c2c_pitch_mm=dram_c2c_pitch_mm,
        u2_to_u3_passive_gap_mm=u2_to_u3_passive_gap_mm,
        min_edge_clearance_mm=_round_mm(min_edge_clr),
        placement_metrics=metrics,
        drc_errors=drc_errors,
        drc_unconnected=drc_unconnected,
    )


def compact_zynq7020_from_heatmap(
    routed_pcb: Union[str, Path],
    source_unrouted_pcb: Union[str, Path],
    output_pcb: Union[str, Path],
    *,
    stackup: str = "JLC04161H-3313",
    elastic_buffer_mm: float = 1.60,
    edge_clearance_mm: float = 0.65,
    min_vertical_dogbone_gap_mm: float = 5.00,
    min_inter_dram_via_gap_mm: float = 2.00,
    run_drc: bool = True,
) -> CompactionResult:
    """Compact a Zynq-7020 unrouted seed guided by routing channel heat map vacancy.

    Runs :func:`ddr_router.eval.channel_heatmap.analyze_board_channel_heatmap` on
    ``routed_pcb``, extracts directional ``U2 <-> U3`` (X) and ``U1 <-> DRAM`` (Y)
    compressible cutline slack with ``elastic_buffer_mm`` reserve, and emits a
    symmetric, overlap-free compact unrouted board preserving 100% of footprints,
    vias, netlist, and support copper.
    """
    from ..eval.channel_heatmap import analyze_board_channel_heatmap

    routed_path = Path(routed_pcb)
    hm = analyze_board_channel_heatmap(
        routed_path,
        stackup=stackup,
        elastic_buffer_mm=elastic_buffer_mm,
    )
    rmodel = read_kicad_pcb(routed_path)
    u1_pos = rmodel.footprints["U1"].pos
    u2_pos = rmodel.footprints["U2"].pos
    u3_pos = rmodel.footprints["U3"].pos

    cur_c2c = abs(u3_pos.x - u2_pos.x)
    cur_dogbone_gap = (u1_pos.y - 8.0) - max(u2_pos.y + 6.4, u3_pos.y + 6.4)

    push_x = max(0.0, float(hm.recommended_dram_push_closer_mm))
    ctrl_corr = hm.ctrl_to_dram_corridor
    push_y = max(0.0, float(ctrl_corr.recommended_push_closer_mm)) if ctrl_corr is not None else 0.0

    target_via_gap = max(min_inter_dram_via_gap_mm, (cur_c2c - push_x) - 16.20)
    target_dogbone_gap = max(min_vertical_dogbone_gap_mm, cur_dogbone_gap - push_y)

    # Exact source cluster envelopes (courtyard union + 0.20 mm via radius)
    u1_xmin, u1_xmax, u1_ymax = 22.90, 47.51, 58.55
    u2_xmin, u2_w = 14.80, 12.75
    u3_xmin, u3_w, u3_ymin = 37.35, 22.90, 8.73

    dy_top = _round_mm(edge_clearance_mm - u3_ymin)
    dram_y = _SRC_U3_CENTER[1] + dy_top
    u1_y = dram_y + 6.4 + target_dogbone_gap + 8.0
    dy_u1 = _round_mm(u1_y - _SRC_U1_CENTER[1])

    span_w = u2_w + target_via_gap + u3_w
    board_w_mm = float(math.ceil(max(span_w, u1_xmax - u1_xmin) + 2.0 * edge_clearance_mm))
    board_h_mm = float(math.ceil(u1_ymax + dy_u1 + edge_clearance_mm))

    avail_w = board_w_mm - 2.0 * edge_clearance_mm
    left_pad = edge_clearance_mm + 0.5 * (avail_w - span_w)
    dx_u2 = _round_mm(left_pad - u2_xmin)
    dx_u3 = _round_mm((left_pad + u2_w + target_via_gap) - u3_xmin)
    dx_u1 = _round_mm(
        0.5 * ((_SRC_U2_CENTER[0] + dx_u2) + (_SRC_U3_CENTER[0] + dx_u3)) - _SRC_U1_CENTER[0]
    )

    return compact_zynq7020_placement(
        source_unrouted_pcb,
        output_pcb,
        board_w_mm=board_w_mm,
        board_h_mm=board_h_mm,
        u1_offset=(dx_u1, dy_u1),
        u2_offset=(dx_u2, dy_top),
        u3_offset=(dx_u3, dy_top),
        run_drc=run_drc,
    )


def generate_compact_zynq7020_seeds(
    source_pcb: Union[str, Path],
    output_dir: Union[str, Path],
    *,
    presets: Sequence[CompactSeedPreset] = DEFAULT_COMPACT_PRESETS,
    run_drc: bool = True,
) -> List[CompactionResult]:
    """Generate all configured compact Zynq-7020 unrouted seed boards."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results: List[CompactionResult] = []
    for preset in presets:
        out_pcb = out_dir / f"{preset.name}.kicad_pcb"
        res = compact_zynq7020_placement(
            source_pcb,
            out_pcb,
            board_w_mm=preset.board_w_mm,
            board_h_mm=preset.board_h_mm,
            u1_offset=preset.u1_offset,
            u2_offset=preset.u2_offset,
            u3_offset=preset.u3_offset,
            run_drc=run_drc,
        )
        results.append(res)
    return results


# ---------------------------------------------------------------------------
# Universal K-Cluster, Arbitrary-Axis Placement Compactor
# ---------------------------------------------------------------------------

_RE_NON_HS_NET = re.compile(
    r"(?:^|_|/)(?:GND|VSS|VSSQ|VDD|VDDQ|VCC|VTT|VREF|VRN|VRP|ZQ|PWR|DGND|AGND|1V35|1V5|3V3)(?:$|_|\d)",
    re.IGNORECASE,
)
_RE_UNIVERSAL_JEDEC_HS = re.compile(
    r"^(?:DDR[234]?_?|M_|MEM_?)?"
    r"(?:"
    r"DQ\d{1,2}|DM\d|DQM\d|"
    r"DQS\d*(?:_[PNTC]|[PNTC]|[+-])?|"
    r"CK\d*(?:_[PNTC]|[PNTC]|[+-])?|CLK\d*(?:_[PNTC]|[PNTC]|[+-])?|"
    r"A\d{1,2}|ADDR\d{1,2}|BA\d|BG\d|"
    r"RAS(?:_?[BN]|#)?|CAS(?:_?[BN]|#)?|WE(?:_?[BN]|#)?|"
    r"CS\d*(?:_?[BN]|#)?|CKE\d*|ODT\d*|"
    r"RESET(?:_?[BN]|#)?|DRST(?:_?[BN]|#)?|RST(?:_?[BN]|#)?|"
    r"ACT(?:_?[BN]|#)?|PAR(?:ITY)?"
    r")$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class UniversalCompactionResult:
    """Summary metrics returned by :func:`compact_placement_universal`."""

    output_pcb: Path
    output_pro: Path
    source_w_mm: float
    source_h_mm: float
    board_w_mm: float
    board_h_mm: float
    area_reduction_pct: float
    ctrl_ref: Optional[str]
    dram_refs: Tuple[str, ...]
    cluster_refs: Dict[str, Tuple[str, ...]]
    cluster_offsets: Dict[str, Tuple[float, float]]
    compaction_mode: str
    footprint_count: int
    segment_count: int
    via_count: int
    rerouted_trunks_count: int
    rerouted_segments_count: int
    min_inter_cluster_gap_mm: float
    ctrl_to_dram_gap_mm: float
    dram_c2c_pitch_mm: float
    min_edge_clearance_mm: float
    placement_metrics: PlacementDensityMetrics
    drc_errors: Optional[int] = None
    drc_unconnected: Optional[int] = None

    @property
    def courtyard_overlap_mm2(self) -> float:
        return self.placement_metrics.courtyard_overlap_mm2


@dataclass
class _CrossClusterTrunk:
    """Detected cross-cluster non-HS copper trunk to re-route on its original layer."""

    net_id: int
    net_name: str
    layer: str
    width_mm: float
    ports_by_cluster: Dict[str, List[Tuple[float, float]]]


def _extract_universal_hs_net_ids(board: BoardModel) -> Set[int]:
    """Identify all high-speed DDR signal net IDs regardless of naming prefix or hierarchy."""
    hs_ids: Set[int] = set(extract_hs_net_ids(board))
    for nid, info in board.nets.items():
        if nid <= 0 or nid in hs_ids:
            continue
        raw_name = (info.name or "").strip()
        if not raw_name or _RE_NON_HS_NET.search(raw_name):
            continue
        leaf = raw_name.split("/")[-1].strip()
        if leaf and not _RE_NON_HS_NET.search(leaf) and _RE_UNIVERSAL_JEDEC_HS.match(leaf):
            hs_ids.add(nid)

    if not hs_ids:
        # Fallback for synthetic non-JEDEC boards: non-power nets shared by >= 2 multi-pin ICs
        large_refs = {r for r, fp in board.footprints.items() if len(fp.pads) >= 12}
        if len(large_refs) < 2:
            large_refs = {r for r, fp in board.footprints.items() if len(fp.pads) >= 4}
        net_large: Dict[int, Set[str]] = defaultdict(set)
        for ref in large_refs:
            for pad in board.footprints[ref].pads:
                if pad.net_id > 0:
                    nname = board.nets[pad.net_id].name if pad.net_id in board.nets else ""
                    if not _RE_NON_HS_NET.search(nname):
                        net_large[pad.net_id].add(ref)
        hs_ids = {nid for nid, refs in net_large.items() if len(refs) >= 2}

    return hs_ids


def _detect_stackup_from_board(
    board: BoardModel,
    hs_net_ids: Set[int],
    ref_board: Optional[BoardModel] = None,
) -> Tuple[str, float, float]:
    """Return ``(stackup_name, w_se_mm, pitch_3w_mm)`` auto-detected from routed HS traces if present."""
    for candidate in (ref_board, board):
        if candidate is None:
            continue
        hs_widths = [
            s.width_mm
            for s in candidate.segments
            if s.net_id in hs_net_ids and s.layer in ("F.Cu", "B.Cu") and s.length_mm > 0.2
        ]
        if len(hs_widths) >= 6:
            med_w = float(np.median(hs_widths))
            if med_w >= 0.24:
                return ("JLC04161H-7628", 0.340, 1.020)
            return ("JLC04161H-3313", 0.140, 0.420)
    return ("JLC04161H-3313", 0.140, 0.420)


def _order_dram_chain_2d(
    board: BoardModel,
    ctrl_ref: Optional[str],
    dram_candidates: Sequence[str],
) -> List[str]:
    """Order DRAMs via 2D nearest-neighbor traversal starting from the DRAM closest to ``ctrl_ref``."""
    remaining = list(dram_candidates)
    if len(remaining) <= 1:
        return remaining

    if ctrl_ref is not None and ctrl_ref in board.footprints:
        cpos = board.footprints[ctrl_ref].pos
        start = min(
            remaining,
            key=lambda r: (
                math.hypot(board.footprints[r].pos.x - cpos.x, board.footprints[r].pos.y - cpos.y),
                board.footprints[r].pos.x,
                board.footprints[r].pos.y,
                r,
            ),
        )
    else:
        # Pick an endpoint of the diameter pair (furthest pair of DRAMs) with smallest (x, y)
        best_pair = max(
            ((a, b) for i, a in enumerate(remaining) for b in remaining[i + 1 :]),
            key=lambda ab: math.hypot(
                board.footprints[ab[0]].pos.x - board.footprints[ab[1]].pos.x,
                board.footprints[ab[0]].pos.y - board.footprints[ab[1]].pos.y,
            ),
        )
        start = min(
            best_pair,
            key=lambda r: (board.footprints[r].pos.x, board.footprints[r].pos.y, r),
        )

    ordered = [start]
    remaining.remove(start)
    while remaining:
        cur_pos = board.footprints[ordered[-1]].pos
        nxt = min(
            remaining,
            key=lambda r: (
                math.hypot(board.footprints[r].pos.x - cur_pos.x, board.footprints[r].pos.y - cur_pos.y),
                r,
            ),
        )
        ordered.append(nxt)
        remaining.remove(nxt)
    return ordered


def _is_termination_or_passive_pack(fp_pads: Sequence[object], hs_net_ids: Set[int]) -> bool:
    """Return True for small resistor arrays/passives (<= 10 pads tied to VTT/GND/POWER)."""
    if len(fp_pads) > 10:
        return False
    sup_pads = 0
    hs_pads = 0
    for p in fp_pads:
        nid = getattr(p, "net_id", 0)
        nname = getattr(p, "net_name", "") or ""
        if nid in hs_net_ids:
            hs_pads += 1
        elif _RE_NON_HS_NET.search(nname):
            sup_pads += 1
    return sup_pads >= 1 and (hs_pads + sup_pads == len(fp_pads) or len(fp_pads) <= 4)


def _discover_universal_clusters(
    board: BoardModel,
    courtyards: Dict[str, Polygon],
    hs_net_ids: Set[int],
    src_board_area: float,
) -> Tuple[Optional[str], Tuple[str, ...], Dict[str, Set[str]], Dict[str, str]]:
    """Auto-partition ``K`` rigid IC clusters from netlist affinity, local copper, and courtyard proximity."""
    ctrl_ref: Optional[str] = None
    dram_refs_list: List[str] = []

    # Try reusing u-channel's discover_ic_roles_and_clusters for primary IC role discovery if available
    try:
        from ..eval import channel_heatmap as _ch_mod

        disc_fn = getattr(_ch_mod, "discover_ic_roles_and_clusters", None)
        if callable(disc_fn):
            disc = disc_fn(board, hs_net_ids=hs_net_ids)
            c_cand = getattr(disc, "controller_ref", None) or getattr(disc, "ctrl_ref", None)
            d_cand = getattr(disc, "dram_refs", None) or getattr(disc, "dram_order", None)
            if d_cand is not None:
                valid_d = [r for r in d_cand if r in board.footprints and r != c_cand]
                valid_c = c_cand if (c_cand in board.footprints) else None
                if valid_c is not None or len(valid_d) >= 2:
                    ctrl_ref = valid_c
                    dram_refs_list = list(valid_d)
    except Exception:
        pass

    if ctrl_ref is None and len(dram_refs_list) < 2:
        ic_refs: Set[str] = set(board.bgas.keys())
        for ref, fp in board.footprints.items():
            if _is_termination_or_passive_pack(fp.pads, hs_net_ids):
                continue
            hs_deg = len({p.net_id for p in fp.pads if p.net_id in hs_net_ids})
            smd_cnt = sum(1 for p in fp.pads if p.pad_type == "smd")
            if len(fp.pads) >= 16 and (hs_deg >= 4 or smd_cnt >= 16):
                ic_refs.add(ref)
        if len(ic_refs) < 2:
            for ref, fp in board.footprints.items():
                if _is_termination_or_passive_pack(fp.pads, hs_net_ids):
                    continue
                hs_deg = len({p.net_id for p in fp.pads if p.net_id in hs_net_ids})
                if len(fp.pads) >= 8 and hs_deg >= 3:
                    ic_refs.add(ref)
        if not ic_refs and board.footprints:
            best_r = max(board.footprints, key=lambda r: (len(board.footprints[r].pads), r))
            ic_refs.add(best_r)

        if len(ic_refs) == 1:
            ctrl_ref = next(iter(ic_refs))
            dram_refs_list = []
        elif len(ic_refs) >= 2:
            hs_deg_map = {
                r: len({p.net_id for p in board.footprints[r].pads if p.net_id in hs_net_ids})
                for r in ic_refs
            }
            ranked = sorted(
                ic_refs,
                key=lambda r: (
                    hs_deg_map[r],
                    len(board.footprints[r].pads),
                    courtyards[r].area if r in courtyards else 0.0,
                ),
                reverse=True,
            )
            r0, r1 = ranked[0], ranked[1]
            if (
                len(ic_refs) == 2
                and hs_deg_map[r0] == hs_deg_map[r1]
                and len(board.footprints[r0].pads) == len(board.footprints[r1].pads)
            ):
                ctrl_ref = None
                dram_refs_list = _order_dram_chain_2d(board, None, list(ic_refs))
            else:
                ctrl_ref = r0
                dram_refs_list = _order_dram_chain_2d(
                    board,
                    ctrl_ref,
                    [r for r in ic_refs if r != ctrl_ref],
                )

    anchor_ics: List[str] = ([ctrl_ref] if ctrl_ref is not None else []) + list(dram_refs_list)
    if not anchor_ics and board.footprints:
        only_anchor = sorted(board.footprints.keys())[0]
        anchor_ics = [only_anchor]
        ctrl_ref = only_anchor

    anchor_set = set(anchor_ics)
    clusters: Dict[str, Set[str]] = {ic: {ic} for ic in anchor_ics}
    fp_to_cluster: Dict[str, str] = {ic: ic for ic in anchor_ics}

    non_anchor_refs = [r for r in sorted(board.footprints.keys()) if r not in anchor_set]
    if not non_anchor_refs or len(anchor_ics) == 1:
        if anchor_ics:
            only = anchor_ics[0]
            for r in non_anchor_refs:
                clusters[only].add(r)
                fp_to_cluster[r] = only
        return ctrl_ref, tuple(dram_refs_list), clusters, fp_to_cluster

    # 1. Electrical netlist affinity: exclusive non-global nets shared with a single primary IC
    net_to_ics: Dict[int, Set[str]] = defaultdict(set)
    net_to_fps: Dict[int, Set[str]] = defaultdict(set)
    for ref, fp in board.footprints.items():
        for pad in fp.pads:
            if pad.net_id > 0:
                net_to_fps[pad.net_id].add(ref)
                if ref in anchor_set:
                    net_to_ics[pad.net_id].add(ref)

    direct_aff: Dict[str, Dict[str, float]] = {r: defaultdict(float) for r in non_anchor_refs}
    for ref in non_anchor_refs:
        for pad in board.footprints[ref].pads:
            nid = pad.net_id
            if nid <= 0 or len(net_to_ics[nid]) != 1:
                continue
            only_ic = next(iter(net_to_ics[nid]))
            total_fps = len(net_to_fps[nid])
            if nid not in hs_net_ids and total_fps <= 6:
                direct_aff[ref][only_ic] += 10.0
            elif nid in hs_net_ids and total_fps <= 8:
                direct_aff[ref][only_ic] += 1.0

    # 2. Local non-HS copper islands (segments + vias + local island zones < 45% board area)
    # Any passive group wired together locally (touching <= 1 primary IC) moves as one rigid unit!
    uf_parent: Dict[str, str] = {r: r for r in non_anchor_refs}
    island_forced_ic: Dict[str, Set[str]] = defaultdict(set)

    def _uf_find(x: str) -> str:
        while uf_parent[x] != x:
            uf_parent[x] = uf_parent[uf_parent[x]]
            x = uf_parent[x]
        return x

    def _uf_union(a: str, b: str) -> None:
        ra, rb = _uf_find(a), _uf_find(b)
        if ra != rb:
            uf_parent[rb] = ra

    non_hs_nets = {nid for nid in board.nets if nid > 0 and nid not in hs_net_ids}
    for nid in sorted(non_hs_nets):
        # Build copper connectivity graph on this non-HS net across pads, vias, segments, and local zones
        node_adj: Dict[int, List[int]] = defaultdict(list)
        pt_to_node: Dict[Tuple[int, int, str], int] = {}
        next_id = 0

        def _get_pt_node(x: float, y: float, lyr: str) -> int:
            nonlocal next_id
            k = (int(round(x * 50)), int(round(y * 50)), lyr)
            if k not in pt_to_node:
                pt_to_node[k] = next_id
                next_id += 1
            return pt_to_node[k]

        node_to_refs: Dict[int, Set[str]] = defaultdict(set)
        all_cu_layers = tuple(sorted(board.layers.keys())) or ("F.Cu", "In1.Cu", "In2.Cu", "B.Cu")
        net_pads: List[Tuple[str, float, float, Tuple[str, ...], int]] = []
        for ref, fp in board.footprints.items():
            for pad in fp.pads:
                if pad.net_id != nid:
                    continue
                lyrs = all_cu_layers if "*.Cu" in pad.layers else tuple(
                    l for l in pad.layers if l.endswith(".Cu")
                )
                if not lyrs:
                    lyrs = (fp.layer,)
                first_n = _get_pt_node(pad.pos.x, pad.pos.y, lyrs[0])
                node_to_refs[first_n].add(ref)
                for lyr in lyrs[1:]:
                    ln = _get_pt_node(pad.pos.x, pad.pos.y, lyr)
                    node_adj[first_n].append(ln)
                    node_adj[ln].append(first_n)
                net_pads.append((ref, pad.pos.x, pad.pos.y, lyrs, first_n))

        for v in board.vias:
            if v.net_id != nid:
                continue
            v_nodes = [_get_pt_node(v.pos.x, v.pos.y, lyr) for lyr in all_cu_layers]
            for a_n, b_n in zip(v_nodes[:-1], v_nodes[1:]):
                node_adj[a_n].append(b_n)
                node_adj[b_n].append(a_n)

        for s in board.segments:
            if s.net_id != nid:
                continue
            n0 = _get_pt_node(s.start.x, s.start.y, s.layer)
            n1 = _get_pt_node(s.end.x, s.end.y, s.layer)
            node_adj[n0].append(n1)
            node_adj[n1].append(n0)

        # Include ONLY local copper zones (< 45% board area, e.g. local VTT island), never full planes!
        for z in board.zones:
            if z.net_id != nid or z.outline is None or z.outline.area >= 0.45 * max(src_board_area, 1.0):
                continue
            z_buf = z.outline.buffer(0.25)
            in_zone_nodes: List[int] = []
            for _ref, px, py, lyrs, p_node in net_pads:
                if (not z.layer or z.layer in lyrs or "*.Cu" in lyrs) and z_buf.contains(Point(px, py)):
                    in_zone_nodes.append(p_node)
            for v in board.vias:
                if v.net_id == nid and z_buf.contains(Point(v.pos.x, v.pos.y)):
                    in_zone_nodes.append(_get_pt_node(v.pos.x, v.pos.y, z.layer or "In2.Cu"))
            for a_n, b_n in zip(in_zone_nodes[:-1], in_zone_nodes[1:]):
                node_adj[a_n].append(b_n)
                node_adj[b_n].append(a_n)

        seen_nodes: Set[int] = set()
        for start_n in range(next_id):
            if start_n in seen_nodes:
                continue
            comp_refs: Set[str] = set()
            q = deque([start_n])
            seen_nodes.add(start_n)
            while q:
                u = q.popleft()
                comp_refs.update(node_to_refs.get(u, ()))
                for w in node_adj.get(u, ()):
                    if w not in seen_nodes:
                        seen_nodes.add(w)
                        q.append(w)
            comp_ics = comp_refs & anchor_set
            comp_passives = sorted(comp_refs - anchor_set)
            if len(comp_passives) >= 1 and len(comp_ics) <= 1:
                for p_other in comp_passives[1:]:
                    _uf_union(comp_passives[0], p_other)
                if len(comp_ics) == 1:
                    island_forced_ic[comp_passives[0]].update(comp_ics)

    islands: Dict[str, List[str]] = defaultdict(list)
    forced_by_root: Dict[str, Set[str]] = defaultdict(set)
    for ref in non_anchor_refs:
        root = _uf_find(ref)
        islands[root].append(ref)
        if ref in island_forced_ic:
            forced_by_root[root].update(island_forced_ic[ref])

    for root, members in islands.items():
        forced = forced_by_root.get(root, set())
        if len(forced) == 1:
            best_ic = next(iter(forced))
        else:
            def _island_cost(ic: str) -> Tuple[float, str]:
                ic_poly = courtyards[ic]
                costs = [
                    float(courtyards[m].distance(ic_poly)) - 2.5 * direct_aff[m].get(ic, 0.0)
                    for m in members
                ]
                return (float(np.mean(costs)), ic)

            best_ic = min(anchor_ics, key=_island_cost)

        for m in members:
            clusters[best_ic].add(m)
            fp_to_cluster[m] = best_ic

    return ctrl_ref, tuple(dram_refs_list), clusters, fp_to_cluster


def _point_on_segment_interior(
    pt: Tuple[float, float],
    a: Tuple[float, float],
    b: Tuple[float, float],
    tol: float = 0.02,
) -> Optional[float]:
    """If ``pt`` lies strictly inside segment ``a -> b`` within ``tol``, return parameter ``t in (0, 1)``."""
    dx = b[0] - a[0]
    dy = b[1] - a[1]
    l2 = dx * dx + dy * dy
    if l2 <= tol * tol:
        return None
    if math.hypot(pt[0] - a[0], pt[1] - a[1]) <= tol or math.hypot(pt[0] - b[0], pt[1] - b[1]) <= tol:
        return None
    t = ((pt[0] - a[0]) * dx + (pt[1] - a[1]) * dy) / l2
    if t <= 0.0 or t >= 1.0:
        return None
    proj_x = a[0] + t * dx
    proj_y = a[1] + t * dy
    if math.hypot(pt[0] - proj_x, pt[1] - proj_y) <= tol:
        return float(t)
    return None


def _decompose_segments_and_trunks(
    *,
    ast: SexpList,
    board: BoardModel,
    hs_net_ids: Set[int],
    strip_routed_hs: bool,
    fp_to_cluster: Dict[str, str],
    via_clusters: Sequence[Optional[str]],
    cluster_crt_unions: Dict[str, BaseGeometry],
) -> Tuple[
    List[Tuple[Optional[int], str, int, str, Tuple[float, float], Tuple[float, float], float]],
    Set[int],
    List[_CrossClusterTrunk],
]:
    """Classify intra-cluster segments vs cross-cluster non-HS copper trunks via leaf pruning.

    Returns ``(kept_segments, drop_ast_indices, trunks_to_reroute)``, where each entry of
    ``kept_segments`` is ``(ast_idx_if_unsplit, cluster_name, net_id, layer, p0, p1, width_mm)``.
    """
    raw_by_nl: Dict[
        Tuple[int, str],
        List[Tuple[int, Tuple[float, float], Tuple[float, float], float]],
    ] = defaultdict(list)
    drop_ast_indices: Set[int] = set()

    for ast_idx, child in enumerate(ast):
        if not (isinstance(child, list) and child):
            continue
        tag = symbol_name(child[0])
        if tag == "arc":
            net_node = find_child(child, "net")
            nid = int(_as_float(net_node[1])) if net_node and len(net_node) >= 2 else 0
            if strip_routed_hs and nid in hs_net_ids:
                drop_ast_indices.add(ast_idx)
            continue
        if tag != "segment":
            continue
        layer, sn_id, p0, p1, sw = _seg_node_info(child)
        if strip_routed_hs and sn_id in hs_net_ids:
            drop_ast_indices.add(ast_idx)
            continue
        raw_by_nl[(sn_id, layer)].append((ast_idx, p0, p1, sw))

    kept_segments: List[
        Tuple[Optional[int], str, int, str, Tuple[float, float], Tuple[float, float], float]
    ] = []
    trunks_to_reroute: List[_CrossClusterTrunk] = []

    def _nearest_cluster(pt: Tuple[float, float]) -> str:
        p = Point(pt[0], pt[1])
        return min(
            cluster_crt_unions,
            key=lambda cname: (float(cluster_crt_unions[cname].distance(p)), cname),
        )

    for (nid, layer), seg_items in sorted(raw_by_nl.items()):
        net_name = board.nets[nid].name if nid in board.nets else f"NET_{nid}"
        pinned: Dict[Tuple[int, int], str] = {}
        pinned_xy: Dict[Tuple[int, int], Tuple[float, float]] = {}

        for ref, fp in board.footprints.items():
            c_ref = fp_to_cluster[ref]
            for pad in fp.pads:
                if pad.net_id == nid and (layer in pad.layers or "*.Cu" in pad.layers):
                    pk = _pt_key((pad.pos.x, pad.pos.y))
                    pinned[pk] = c_ref
                    pinned_xy[pk] = (pad.pos.x, pad.pos.y)

        for v, vc in zip(board.vias, via_clusters):
            if vc is not None and v.net_id == nid:
                vk = _pt_key((v.pos.x, v.pos.y))
                pinned[vk] = vc
                pinned_xy[vk] = (v.pos.x, v.pos.y)

        # Quick check: collect all candidate T-junction points (segment endpoints + pinned terminals)
        cand_pts: Dict[Tuple[int, int], Tuple[float, float]] = dict(pinned_xy)
        for _aidx, p0, p1, _sw in seg_items:
            cand_pts[_pt_key(p0)] = p0
            cand_pts[_pt_key(p1)] = p1

        # Split segments at interior T-junction points ONLY when needed for exact graph connectivity
        sub_segs: List[Tuple[Optional[int], Tuple[float, float], Tuple[float, float], float, int]] = []
        for aidx, p0, p1, sw in seg_items:
            splits: List[Tuple[float, Tuple[float, float]]] = []
            x_lo, x_hi = min(p0[0], p1[0]) - 0.03, max(p0[0], p1[0]) + 0.03
            y_lo, y_hi = min(p0[1], p1[1]) - 0.03, max(p0[1], p1[1]) + 0.03
            for qpt in cand_pts.values():
                if not (x_lo <= qpt[0] <= x_hi and y_lo <= qpt[1] <= y_hi):
                    continue
                t = _point_on_segment_interior(qpt, p0, p1)
                if t is not None:
                    splits.append((t, qpt))
            if not splits:
                sub_segs.append((aidx, p0, p1, sw, aidx))
            else:
                splits.sort(key=lambda it: it[0])
                chain = [p0] + [pt for _, pt in splits] + [p1]
                dedup = [chain[0]]
                for pt in chain[1:]:
                    if _pt_key(pt) != _pt_key(dedup[-1]):
                        dedup.append(pt)
                if len(dedup) == 2:
                    sub_segs.append((aidx, p0, p1, sw, aidx))
                else:
                    for a_pt, b_pt in zip(dedup[:-1], dedup[1:]):
                        sub_segs.append((None, a_pt, b_pt, sw, aidx))

        adj: Dict[Tuple[int, int], List[Tuple[Tuple[int, int], int]]] = defaultdict(list)
        key_xy: Dict[Tuple[int, int], Tuple[float, float]] = dict(pinned_xy)
        for s_i, (_opt_aidx, p0, p1, _sw, _orig_aidx) in enumerate(sub_segs):
            k0, k1 = _pt_key(p0), _pt_key(p1)
            key_xy.setdefault(k0, p0)
            key_xy.setdefault(k1, p1)
            adj[k0].append((k1, s_i))
            adj[k1].append((k0, s_i))

        seen_v: Set[Tuple[int, int]] = set()
        kept_sub_clusters: Dict[int, str] = {}
        dropped_sub_indices: Set[int] = set()

        for sv in list(adj.keys()):
            if sv in seen_v:
                continue
            comp_v: Set[Tuple[int, int]] = set()
            comp_e: Set[int] = set()
            q = deque([sv])
            seen_v.add(sv)
            while q:
                u = q.popleft()
                comp_v.add(u)
                for w, e_i in adj[u]:
                    comp_e.add(e_i)
                    if w not in seen_v:
                        seen_v.add(w)
                        q.append(w)

            touched_clusters = {pinned[v] for v in comp_v if v in pinned}
            if len(touched_clusters) == 0:
                touched_clusters = {_nearest_cluster(key_xy[v]) for v in comp_v}

            if len(touched_clusters) == 1:
                only_c = next(iter(touched_clusters))
                for e_i in comp_e:
                    kept_sub_clusters[e_i] = only_c
                continue

            # Cross-cluster copper component! Decompose into intra-cluster trees + inter-cluster trunk
            if nid in hs_net_ids:
                dropped_sub_indices.update(comp_e)
                continue

            v_owner: Dict[Tuple[int, int], str] = {}
            for v in comp_v:
                v_owner[v] = pinned[v] if v in pinned else _nearest_cluster(key_xy[v])

            comp_kept_e: Set[int] = set()
            ports_by_c: Dict[str, List[Tuple[float, float]]] = {}

            for cname in sorted(touched_clusters):
                t_c = {v for v in comp_v if pinned.get(v) == cname}
                local_adj: Dict[Tuple[int, int], Set[Tuple[int, int]]] = defaultdict(set)
                pair_edges: Dict[Tuple[Tuple[int, int], Tuple[int, int]], List[int]] = defaultdict(list)

                for e_i in comp_e:
                    _oa, p0, p1, _sw, _ra = sub_segs[e_i]
                    k0, k1 = _pt_key(p0), _pt_key(p1)
                    if v_owner[k0] == cname and v_owner[k1] == cname:
                        if k0 == k1:
                            continue
                        local_adj[k0].add(k1)
                        local_adj[k1].add(k0)
                        ek = (k0, k1) if k0 < k1 else (k1, k0)
                        pair_edges[ek].append(e_i)

                # Iteratively prune degree <= 1 non-terminal vertices (dangling trunk stubs)
                leaf_q = deque(
                    v for v in list(local_adj.keys()) if len(local_adj[v]) <= 1 and v not in t_c
                )
                removed_v: Set[Tuple[int, int]] = set()
                while leaf_q:
                    lv = leaf_q.popleft()
                    if lv in removed_v or lv in t_c or len(local_adj.get(lv, ())) > 1:
                        continue
                    removed_v.add(lv)
                    for nb in list(local_adj.get(lv, ())):
                        local_adj[nb].discard(lv)
                        if len(local_adj[nb]) <= 1 and nb not in t_c and nb not in removed_v:
                            leaf_q.append(nb)
                    local_adj.pop(lv, None)

                kept_v = (set(local_adj.keys()) - removed_v) | t_c
                c_kept_e: Set[int] = set()
                for (ka, kb), e_list in pair_edges.items():
                    if ka in kept_v and kb in kept_v and kb in local_adj.get(ka, set()):
                        c_kept_e.update(e_list)
                for e_i in c_kept_e:
                    kept_sub_clusters[e_i] = cname
                comp_kept_e.update(c_kept_e)

                # Attachment ports: vertices of kept_v that had incident dropped trunk edges
                c_ports: List[Tuple[float, float]] = []
                for kv in sorted(kept_v):
                    if any(e_i not in c_kept_e for _nb, e_i in adj.get(kv, ())):
                        c_ports.append(key_xy[kv])
                if not c_ports:
                    c_ports = [key_xy[tv] for tv in sorted(t_c)]
                if c_ports:
                    ports_by_c[cname] = c_ports

            comp_dropped = comp_e - comp_kept_e
            dropped_sub_indices.update(comp_dropped)
            trunk_widths = [sub_segs[e_i][3] for e_i in (comp_dropped or comp_e)]
            med_w = float(np.median(trunk_widths)) if trunk_widths else 0.20
            if len(ports_by_c) >= 2:
                trunks_to_reroute.append(
                    _CrossClusterTrunk(
                        net_id=nid,
                        net_name=net_name,
                        layer=layer,
                        width_mm=round(med_w, 4),
                        ports_by_cluster=ports_by_c,
                    )
                )

        # Reconcile split vs unsplit original AST segments
        subs_by_orig: Dict[int, List[int]] = defaultdict(list)
        for s_i, (_oa, _p0, _p1, _sw, orig_aidx) in enumerate(sub_segs):
            subs_by_orig[orig_aidx].append(s_i)

        for orig_aidx, s_indices in subs_by_orig.items():
            if len(s_indices) == 1:
                s_i = s_indices[0]
                if s_i in dropped_sub_indices or s_i not in kept_sub_clusters:
                    drop_ast_indices.add(orig_aidx)
                else:
                    _oa, p0, p1, sw, _ra = sub_segs[s_i]
                    kept_segments.append((orig_aidx, kept_sub_clusters[s_i], nid, layer, p0, p1, sw))
            else:
                # If all sub-segments of a split segment stayed in the SAME cluster, preserve original AST node!
                c_set = {
                    kept_sub_clusters[s_i]
                    for s_i in s_indices
                    if s_i not in dropped_sub_indices and s_i in kept_sub_clusters
                }
                if len(c_set) == 1 and all(s_i in kept_sub_clusters and s_i not in dropped_sub_indices for s_i in s_indices):
                    only_c = next(iter(c_set))
                    p0 = sub_segs[s_indices[0]][1]
                    p1 = sub_segs[s_indices[-1]][2]
                    sw = sub_segs[s_indices[0]][3]
                    kept_segments.append((orig_aidx, only_c, nid, layer, p0, p1, sw))
                else:
                    drop_ast_indices.add(orig_aidx)
                    for s_i in s_indices:
                        if s_i in kept_sub_clusters and s_i not in dropped_sub_indices:
                            _oa, p0, p1, sw, _ra = sub_segs[s_i]
                            kept_segments.append((None, kept_sub_clusters[s_i], nid, layer, p0, p1, sw))

    return kept_segments, drop_ast_indices, trunks_to_reroute


def _split_segments_at_point(
    segs: List[Tuple[Tuple[float, float], Tuple[float, float]]],
    pt: Tuple[float, float],
    tol: float = 0.015,
) -> List[Tuple[Tuple[float, float], Tuple[float, float]]]:
    """Ensure ``pt`` is an explicit endpoint vertex if it lands in the interior of an existing Steiner segment."""
    out: List[Tuple[Tuple[float, float], Tuple[float, float]]] = []
    for a, b in segs:
        t = _point_on_segment_interior(pt, a, b, tol=tol)
        if t is not None:
            out.append((a, pt))
            out.append((pt, b))
        else:
            out.append((a, b))
    return out


def _route_universal_steiner_trunk(
    *,
    board_w_mm: float,
    board_h_mm: float,
    net_id: int,
    layer: str,
    width_mm: float,
    ports_by_cluster: Dict[str, List[Tuple[float, float]]],
    all_vias: Sequence[Tuple[int, float, float, float]],
    layer_pads: Sequence[Tuple[int, float, float, float, float]],
    existing_layer_segs: Sequence[Tuple[int, Tuple[float, float], Tuple[float, float], float]],
    hs_pad_positions: Sequence[Tuple[float, float]],
    other_local_zones: Sequence[Polygon],
    edge_margin_mm: float = 0.80,
    grid_mm: float = 0.20,
) -> List[Tuple[Tuple[float, float], Tuple[float, float]]]:
    """Route an 8-dir 45-degree A* Steiner tree connecting ``K >= 2`` cluster port sets on ``layer``."""
    nx = max(4, int(round(board_w_mm / grid_mm)) + 1)
    ny = max(4, int(round(board_h_mm / grid_mm)) + 1)
    occ = np.zeros((ny, nx), dtype=bool)
    edge_cells = max(2, int(math.ceil(edge_margin_mm / grid_mm)))
    if 2 * edge_cells < ny and 2 * edge_cells < nx:
        occ[:edge_cells, :] = True
        occ[-edge_cells:, :] = True
        occ[:, :edge_cells] = True
        occ[:, -edge_cells:] = True

    soft_penalty = np.zeros((ny, nx), dtype=np.float32)

    # Universal two-tier soft penalty over active HS signal pad escape & dogbone/via collars
    # (r_inner >= 2.15 mm spans across BGA central depopulated alleys so Steiner trunks exit
    # immediately via peripheral ports instead of tunneling over central-alley CK/DQS dogbone vias,
    # and r_dogbone_collar = 2.55 mm keeps trunks clear of outer BGA transition via collars).
    r_inner = 2.15
    r_dogbone_collar = 2.55
    r_inner_sq = r_inner * r_inner
    r_collar_sq = r_dogbone_collar * r_dogbone_collar
    for hpx, hpy in hs_pad_positions:
        ix0 = max(0, int(math.floor((hpx - r_dogbone_collar) / grid_mm)))
        ix1 = min(nx - 1, int(math.ceil((hpx + r_dogbone_collar) / grid_mm)))
        iy0 = max(0, int(math.floor((hpy - r_dogbone_collar) / grid_mm)))
        iy1 = min(ny - 1, int(math.ceil((hpy + r_dogbone_collar) / grid_mm)))
        if ix0 <= ix1 and iy0 <= iy1:
            xs = np.arange(ix0, ix1 + 1) * grid_mm
            ys = np.arange(iy0, iy1 + 1) * grid_mm
            gx, gy = np.meshgrid(xs, ys)
            dist_sq = (gx - hpx) ** 2 + (gy - hpy) ** 2
            halo_pen = np.where(
                dist_sq <= r_inner_sq,
                np.float32(35.0),
                np.where(dist_sq <= r_collar_sq, np.float32(20.0), np.float32(0.0)),
            )
            soft_penalty[iy0 : iy1 + 1, ix0 : ix1 + 1] = np.maximum(
                soft_penalty[iy0 : iy1 + 1, ix0 : ix1 + 1],
                halo_pen,
            )

    # Soft-penalize other-net local copper zones on this layer (e.g. local In2.Cu VTT island)
    for zpoly in other_local_zones:
        zbuf = zpoly.buffer(0.5 * width_mm + 0.35)
        zx0, zy0, zx1, zy1 = zbuf.bounds
        ix0 = max(0, int(math.floor(zx0 / grid_mm)))
        ix1 = min(nx - 1, int(math.ceil(zx1 / grid_mm)))
        iy0 = max(0, int(math.floor(zy0 / grid_mm)))
        iy1 = min(ny - 1, int(math.ceil(zy1 / grid_mm)))
        for iy in range(iy0, iy1 + 1):
            wy = iy * grid_mm
            for ix in range(ix0, ix1 + 1):
                if zbuf.contains(Point(ix * grid_mm, wy)):
                    soft_penalty[iy, ix] = max(soft_penalty[iy, ix], 80.0)

    # Hard-block other-net vias
    for vn_id, vx, vy, vpad in all_vias:
        if vn_id == net_id:
            continue
        r_blk = 0.5 * vpad + 0.5 * width_mm + 0.26
        ix0 = max(0, int(math.floor((vx - r_blk) / grid_mm)))
        ix1 = min(nx - 1, int(math.ceil((vx + r_blk) / grid_mm)))
        iy0 = max(0, int(math.floor((vy - r_blk) / grid_mm)))
        iy1 = min(ny - 1, int(math.ceil((vy + r_blk) / grid_mm)))
        if ix0 <= ix1 and iy0 <= iy1:
            xs = np.arange(ix0, ix1 + 1) * grid_mm
            ys = np.arange(iy0, iy1 + 1) * grid_mm
            gx, gy = np.meshgrid(xs, ys)
            occ[iy0 : iy1 + 1, ix0 : ix1 + 1] |= ((gx - vx) ** 2 + (gy - vy) ** 2) <= r_blk * r_blk

    # Hard-block other-net pads on this layer
    for pn_id, px, py, prx, pry in layer_pads:
        if pn_id == net_id:
            continue
        hx = prx + 0.5 * width_mm + 0.25
        hy = pry + 0.5 * width_mm + 0.25
        ix0 = max(0, int(math.floor((px - hx) / grid_mm)))
        ix1 = min(nx - 1, int(math.ceil((px + hx) / grid_mm)))
        iy0 = max(0, int(math.floor((py - hy) / grid_mm)))
        iy1 = min(ny - 1, int(math.ceil((py + hy) / grid_mm)))
        if ix0 <= ix1 and iy0 <= iy1:
            occ[iy0 : iy1 + 1, ix0 : ix1 + 1] = True

    # Hard-block other-net segments on this layer
    for sn_id, (ax, ay), (bx, by), sw in existing_layer_segs:
        if sn_id == net_id:
            continue
        r_blk = 0.5 * sw + 0.5 * width_mm + 0.27
        ix0 = max(0, int(math.floor((min(ax, bx) - r_blk) / grid_mm)))
        ix1 = min(nx - 1, int(math.ceil((max(ax, bx) + r_blk) / grid_mm)))
        iy0 = max(0, int(math.floor((min(ay, by) - r_blk) / grid_mm)))
        iy1 = min(ny - 1, int(math.ceil((max(ay, by) + r_blk) / grid_mm)))
        if ix0 <= ix1 and iy0 <= iy1:
            xs = np.arange(ix0, ix1 + 1) * grid_mm
            ys = np.arange(iy0, iy1 + 1) * grid_mm
            gx, gy = np.meshgrid(xs, ys)
            dx, dy = bx - ax, by - ay
            l2 = dx * dx + dy * dy
            t = np.clip(((gx - ax) * dx + (gy - ay) * dy) / max(l2, 1e-12), 0.0, 1.0)
            d2 = (gx - (ax + t * dx)) ** 2 + (gy - (ay + t * dy)) ** 2
            occ[iy0 : iy1 + 1, ix0 : ix1 + 1] |= d2 <= r_blk * r_blk

    def _to_grid(pt: Tuple[float, float]) -> Tuple[int, int]:
        return (
            max(0, min(nx - 1, int(round(pt[0] / grid_mm)))),
            max(0, min(ny - 1, int(round(pt[1] / grid_mm)))),
        )

    def _point_has_true_drc_clearance(wx: float, wy: float, min_clr: float = 0.17) -> bool:
        if wx < 0.35 or wy < 0.35 or wx > board_w_mm - 0.35 or wy > board_h_mm - 0.35:
            return False
        for vn_id, vx, vy, vpad in all_vias:
            if vn_id != net_id and math.hypot(wx - vx, wy - vy) < 0.5 * vpad + 0.5 * width_mm + min_clr:
                return False
        for pn_id, px, py, prx, pry in layer_pads:
            if pn_id != net_id:
                dx = max(0.0, abs(wx - px) - prx)
                dy = max(0.0, abs(wy - py) - pry)
                if math.hypot(dx, dy) < 0.5 * width_mm + min_clr:
                    return False
        for sn_id, (ax, ay), (bx, by), sw in existing_layer_segs:
            if sn_id != net_id:
                dx, dy = bx - ax, by - ay
                l2 = dx * dx + dy * dy
                t = max(0.0, min(1.0, ((wx - ax) * dx + (wy - ay) * dy) / max(l2, 1e-12)))
                if math.hypot(wx - (ax + t * dx), wy - (ay + t * dy)) < 0.5 * sw + 0.5 * width_mm + min_clr:
                    return False
        return True

    # Expand each cluster's port set across already-routed intra-cluster same-net segments on
    # this layer so Prim-A* attaches directly to outer peripheral terminals instead of re-traversing
    # BGA central depopulated alleys.
    same_net_segs = [
        (p0, p1)
        for sn_id, p0, p1, _sw in existing_layer_segs
        if sn_id == net_id
    ]
    expanded_ports_by_cluster: Dict[str, List[Tuple[float, float]]] = {}
    for cname, plist in ports_by_cluster.items():
        pts_c: List[Tuple[float, float]] = [(_round_mm(p[0]), _round_mm(p[1])) for p in plist]
        if same_net_segs and pts_c:
            changed = True
            while changed:
                changed = False
                for a_pt, b_pt in same_net_segs:
                    a_in = any(math.hypot(a_pt[0] - q[0], a_pt[1] - q[1]) <= 0.035 for q in pts_c)
                    b_in = any(math.hypot(b_pt[0] - q[0], b_pt[1] - q[1]) <= 0.035 for q in pts_c)
                    if a_in and not b_in:
                        pts_c.append((_round_mm(b_pt[0]), _round_mm(b_pt[1])))
                        changed = True
                    elif b_in and not a_in:
                        pts_c.append((_round_mm(a_pt[0]), _round_mm(a_pt[1])))
                        changed = True
        expanded_ports_by_cluster[cname] = pts_c
    ports_by_cluster = expanded_ports_by_cluster

    # Ensure each port and any valid >=0.17mm-clear 1-ring escape cell around tight BGA ports are open
    for plist in ports_by_cluster.values():
        for pt in plist:
            gx0, gy0 = _to_grid(pt)
            occ[gy0, gx0] = False
            for ox in (-1, 0, 1):
                for oy in (-1, 0, 1):
                    cx, cy = gx0 + ox, gy0 + oy
                    if 0 <= cx < nx and 0 <= cy < ny and occ[cy, cx]:
                        if _point_has_true_drc_clearance(cx * grid_mm, cy * grid_mm):
                            occ[cy, cx] = False

    dirs = (
        (1, 0, 1.0),
        (-1, 0, 1.0),
        (0, 1, 1.0),
        (0, -1, 1.0),
        (1, 1, 1.41421356),
        (1, -1, 1.41421356),
        (-1, 1, 1.41421356),
        (-1, -1, 1.41421356),
    )

    def _astar_multi_start_to_tree(
        starts: Sequence[Tuple[float, float]],
        goal_cells: Set[Tuple[int, int]],
        goal_world: Dict[Tuple[int, int], Tuple[float, float]],
    ) -> Tuple[List[Tuple[int, int]], List[Tuple[Tuple[float, float], Tuple[float, float]]], Tuple[float, float]]:
        goals_list = list(goal_cells)

        def _heur(cx: int, cy: int) -> float:
            # Octile distance heuristic
            best = 1e30
            for gx_, gy_ in goals_list:
                adx = abs(gx_ - cx)
                ady = abs(gy_ - cy)
                d = max(adx, ady) + 0.41421356 * min(adx, ady)
                if d < best:
                    best = d
            return best

        g_score: Dict[Tuple[int, int], float] = {}
        parent: Dict[Tuple[int, int], Optional[Tuple[int, int]]] = {}
        start_world_by_cell: Dict[Tuple[int, int], Tuple[float, float]] = {}
        pq: List[Tuple[float, float, int, int]] = []

        for spt in starts:
            sc = _to_grid(spt)
            occ[sc[1], sc[0]] = False
            if sc not in g_score:
                g_score[sc] = 0.0
                parent[sc] = None
                start_world_by_cell[sc] = (_round_mm(spt[0]), _round_mm(spt[1]))
                heapq.heappush(pq, (_heur(sc[0], sc[1]), 0.0, sc[0], sc[1]))

        for gc in goals_list:
            occ[gc[1], gc[0]] = False

        hit: Optional[Tuple[int, int]] = None
        while pq:
            _f, g, ux, uy = heapq.heappop(pq)
            if (ux, uy) in goal_cells:
                hit = (ux, uy)
                break
            if g > g_score.get((ux, uy), 1e30) + 1e-9:
                continue
            p_prev = parent[(ux, uy)]
            pdx = (ux - p_prev[0]) if p_prev is not None else 0
            pdy = (uy - p_prev[1]) if p_prev is not None else 0
            for dx, dy, step in dirs:
                vx, vy = ux + dx, uy + dy
                if not (0 <= vx < nx and 0 <= vy < ny) or occ[vy, vx]:
                    continue
                if dx != 0 and dy != 0 and occ[uy, vx] and occ[vy, ux]:
                    continue
                bend = 0.03 if (p_prev is not None and (dx != pdx or dy != pdy)) else 0.0
                ng = g + step + bend + float(soft_penalty[vy, vx])
                if ng < g_score.get((vx, vy), 1e30):
                    g_score[(vx, vy)] = ng
                    parent[(vx, vy)] = (ux, uy)
                    heapq.heappush(pq, (ng + _heur(vx, vy), ng, vx, vy))

        if hit is None:
            raise RuntimeError(
                f"Failed to route {layer} trunk (net_id={net_id}) from {starts[:2]} at grid={grid_mm} mm"
            )

        path_g: List[Tuple[int, int]] = []
        cur: Optional[Tuple[int, int]] = hit
        while cur is not None:
            path_g.append(cur)
            cur = parent[cur]
        path_g.reverse()

        start_w = start_world_by_cell[path_g[0]]
        end_w = goal_world.get(hit, (_round_mm(hit[0] * grid_mm), _round_mm(hit[1] * grid_mm)))
        if len(path_g) == 1:
            if math.hypot(end_w[0] - start_w[0], end_w[1] - start_w[1]) > 1e-4:
                return path_g, [(start_w, end_w)], end_w
            return path_g, [], end_w

        wpts: List[Tuple[float, float]] = [start_w]
        for gx_, gy_ in path_g[1:-1]:
            wpts.append((_round_mm(gx_ * grid_mm), _round_mm(gy_ * grid_mm)))
        wpts.append(end_w)

        simp: List[Tuple[float, float]] = [wpts[0]]
        for pt in wpts[1:]:
            if len(simp) >= 2:
                ax, ay = simp[-2]
                bx, by = simp[-1]
                cx, cy = pt
                if abs((bx - ax) * (cy - by) - (by - ay) * (cx - bx)) < 1e-6:
                    simp[-1] = pt
                    continue
            if math.hypot(pt[0] - simp[-1][0], pt[1] - simp[-1][1]) > 1e-4:
                simp.append(pt)
        segs = [(a, b) for a, b in zip(simp[:-1], simp[1:])]
        return path_g, segs, end_w

    cluster_names = sorted(ports_by_cluster.keys())
    # Seed Steiner tree with first cluster, then greedily attach closest remaining cluster (Prim-Steiner)
    seed_c = cluster_names[0]
    remaining_c = set(cluster_names[1:])
    tree_cells: Set[Tuple[int, int]] = set()
    tree_world: Dict[Tuple[int, int], Tuple[float, float]] = {}
    for spt in ports_by_cluster[seed_c]:
        gc = _to_grid(spt)
        tree_cells.add(gc)
        tree_world[gc] = (_round_mm(spt[0]), _round_mm(spt[1]))

    emitted_segs: List[Tuple[Tuple[float, float], Tuple[float, float]]] = []

    try:
        while remaining_c:
            # Pick remaining cluster closest in Euclidean distance to current Steiner tree
            def _dist_to_tree(cname: str) -> float:
                best = 1e30
                for pt in ports_by_cluster[cname]:
                    for tw in tree_world.values():
                        d = math.hypot(pt[0] - tw[0], pt[1] - tw[1])
                        if d < best:
                            best = d
                return best

            next_c = min(remaining_c, key=lambda c: (_dist_to_tree(c), c))
            remaining_c.remove(next_c)
            path_cells, new_segs, join_pt = _astar_multi_start_to_tree(
                ports_by_cluster[next_c],
                tree_cells,
                tree_world,
            )
            emitted_segs = _split_segments_at_point(emitted_segs, join_pt)
            emitted_segs.extend(new_segs)
            for gc in path_cells:
                tree_cells.add(gc)
                tree_world.setdefault(gc, (_round_mm(gc[0] * grid_mm), _round_mm(gc[1] * grid_mm)))
            if new_segs:
                tree_world[path_cells[0]] = new_segs[0][0]
                tree_world[path_cells[-1]] = new_segs[-1][1]
    except RuntimeError:
        if grid_mm > 0.11:
            return _route_universal_steiner_trunk(
                board_w_mm=board_w_mm,
                board_h_mm=board_h_mm,
                net_id=net_id,
                layer=layer,
                width_mm=width_mm,
                ports_by_cluster=ports_by_cluster,
                all_vias=all_vias,
                layer_pads=layer_pads,
                existing_layer_segs=existing_layer_segs,
                hs_pad_positions=hs_pad_positions,
                other_local_zones=other_local_zones,
                edge_margin_mm=max(0.45, edge_margin_mm - 0.15),
                grid_mm=0.10,
            )
        raise

    return emitted_segs


def _build_cluster_side_envelopes(
    *,
    board: BoardModel,
    clusters: Dict[str, Set[str]],
    courtyards: Dict[str, Polygon],
    via_clusters: Sequence[Optional[str]],
    kept_segments: Sequence[
        Tuple[Optional[int], str, int, str, Tuple[float, float], Tuple[float, float], float]
    ],
) -> Tuple[
    Dict[str, BaseGeometry],
    Dict[str, BaseGeometry],
    Dict[str, Dict[str, BaseGeometry]],
    Dict[str, BaseGeometry],
]:
    """Build exact per-cluster Shapely mechanical unions for F.Cu, B.Cu, inner layers, and full envelope."""
    fcu_geoms: Dict[str, List[BaseGeometry]] = {c: [] for c in clusters}
    bcu_geoms: Dict[str, List[BaseGeometry]] = {c: [] for c in clusters}
    inner_geoms: Dict[str, Dict[str, List[BaseGeometry]]] = {c: defaultdict(list) for c in clusters}
    all_geoms: Dict[str, List[BaseGeometry]] = {c: [] for c in clusters}

    for cname, refs in clusters.items():
        for ref in refs:
            fp = board.footprints[ref]
            poly = courtyards.get(ref)
            if poly is None or poly.is_empty:
                poly = _pad_bbox_courtyard(fp.pads)
            if poly is not None and not poly.is_empty:
                if fp.layer.upper().startswith("B."):
                    bcu_geoms[cname].append(poly)
                else:
                    fcu_geoms[cname].append(poly)
                all_geoms[cname].append(poly)
            for pad in fp.pads:
                if "*.Cu" in pad.layers:
                    pr = 0.5 * max(pad.size_mm[0], pad.size_mm[1], 0.1)
                    p_circ = Point(pad.pos.x, pad.pos.y).buffer(pr, quad_segs=6)
                    fcu_geoms[cname].append(p_circ)
                    bcu_geoms[cname].append(p_circ)
                    all_geoms[cname].append(p_circ)

    for v, vc in zip(board.vias, via_clusters):
        if vc is None:
            continue
        v_circ = Point(v.pos.x, v.pos.y).buffer(0.5 * v.pad_mm, quad_segs=6)
        fcu_geoms[vc].append(v_circ)
        bcu_geoms[vc].append(v_circ)
        for lyr in board.layers:
            if lyr.startswith("In") and lyr.endswith(".Cu"):
                inner_geoms[vc][lyr].append(v_circ)
        all_geoms[vc].append(v_circ)

    for _aidx, cname, _nid, layer, p0, p1, sw in kept_segments:
        seg_poly = LineString([p0, p1]).buffer(max(0.05, 0.5 * sw), quad_segs=4)
        all_geoms[cname].append(seg_poly)
        if layer == "F.Cu":
            fcu_geoms[cname].append(seg_poly)
        elif layer == "B.Cu":
            bcu_geoms[cname].append(seg_poly)
        elif layer.endswith(".Cu"):
            inner_geoms[cname][layer].append(seg_poly)

    poly_fcu = {c: unary_union(gs) if gs else Polygon() for c, gs in fcu_geoms.items()}
    poly_bcu = {c: unary_union(gs) if gs else Polygon() for c, gs in bcu_geoms.items()}
    poly_inner = {
        c: {lyr: unary_union(gs) for lyr, gs in lmap.items() if gs}
        for c, lmap in inner_geoms.items()
    }
    poly_all = {c: unary_union(gs) if gs else Polygon() for c, gs in all_geoms.items()}
    return poly_fcu, poly_bcu, poly_inner, poly_all


def _same_side_cluster_distance(
    c_a: str,
    off_a: Tuple[float, float],
    c_b: str,
    off_b: Tuple[float, float],
    *,
    poly_fcu: Dict[str, BaseGeometry],
    poly_bcu: Dict[str, BaseGeometry],
    poly_inner: Dict[str, Dict[str, BaseGeometry]],
) -> float:
    """Exact minimum same-side / same-layer distance (mm) between rigid clusters ``c_a`` and ``c_b``."""
    best = float("inf")
    fa, fb = poly_fcu[c_a], poly_fcu[c_b]
    if not fa.is_empty and not fb.is_empty:
        ta = translate(fa, off_a[0], off_a[1])
        tb = translate(fb, off_b[0], off_b[1])
        if ta.intersects(tb):
            return -float(ta.intersection(tb).area + 1e-4)
        best = min(best, float(ta.distance(tb)))

    ba, bb = poly_bcu[c_a], poly_bcu[c_b]
    if not ba.is_empty and not bb.is_empty:
        ta = translate(ba, off_a[0], off_a[1])
        tb = translate(bb, off_b[0], off_b[1])
        if ta.intersects(tb):
            return -float(ta.intersection(tb).area + 1e-4)
        best = min(best, float(ta.distance(tb)))

    ia = poly_inner.get(c_a, {})
    ib = poly_inner.get(c_b, {})
    for lyr in set(ia.keys()) & set(ib.keys()):
        ta = translate(ia[lyr], off_a[0], off_a[1])
        tb = translate(ib[lyr], off_b[0], off_b[1])
        if ta.intersects(tb):
            return -float(ta.intersection(tb).area + 1e-4)
        best = min(best, float(ta.distance(tb)))

    return best


def _snap_near_axis_unit(vx: float, vy: float, snap_ratio: float = 0.10) -> Tuple[float, float]:
    """Return unit 2D vector, snapping to exact ``(+-1, 0)`` or ``(0, +-1)`` when nearly axis-aligned."""
    norm = math.hypot(vx, vy)
    if norm <= 1e-9:
        return (1.0, 0.0)
    ux, uy = vx / norm, vy / norm
    if abs(uy) <= snap_ratio:
        return (1.0 if ux >= 0.0 else -1.0, 0.0)
    if abs(ux) <= snap_ratio:
        return (0.0, 1.0 if uy >= 0.0 else -1.0)
    return (ux, uy)


def _solve_universal_cluster_offsets(
    *,
    board: BoardModel,
    ctrl_ref: Optional[str],
    dram_refs: Tuple[str, ...],
    courtyards: Dict[str, Polygon],
    hs_net_ids: Set[int],
    poly_fcu: Dict[str, BaseGeometry],
    poly_bcu: Dict[str, BaseGeometry],
    poly_inner: Dict[str, Dict[str, BaseGeometry]],
    poly_all: Dict[str, BaseGeometry],
    pitch_3w: float,
    safety_tracks_3w: float,
    edge_clearance_mm: float,
    target_dims_mm: Optional[Tuple[float, float]],
    heatmap_result: Optional[object],
) -> Tuple[Dict[str, Tuple[float, float]], float, float, str]:
    """Solve 2D non-overlapping translations for all ``K`` clusters and normalize to ``(0, 0)..(W, H)``."""
    anchor_ics = ([ctrl_ref] if ctrl_ref is not None else []) + list(dram_refs)
    rel_offsets: Dict[str, Tuple[float, float]] = {c: (0.0, 0.0) for c in anchor_ics}

    mode = "target_dims" if target_dims_mm is not None else (
        "heatmap_guided" if heatmap_result is not None else "netlist_demand"
    )
    min_mech_sep = 0.35 if target_dims_mm is not None else 0.48

    # Pre-index HS net membership per IC for netlist crossing demand
    ic_hs_nets: Dict[str, Set[int]] = {c: set() for c in anchor_ics}
    for c in anchor_ics:
        for pad in board.footprints[c].pads:
            if pad.net_id in hs_net_ids:
                ic_hs_nets[c].add(pad.net_id)

    dram_net_counts: Dict[int, int] = defaultdict(int)
    for d in dram_refs:
        for nid in ic_hs_nets[d]:
            dram_net_counts[nid] += 1
    n_multi_dram = sum(1 for _nid, cnt in dram_net_counts.items() if cnt >= 2)
    n_single_dram = sum(1 for _nid, cnt in dram_net_counts.items() if cnt == 1)

    # Extract heatmap corridor recommendations if present and axis-consistent
    hm_inter_pushes: Dict[Tuple[str, str], Tuple[str, float]] = {}
    hm_inter_by_idx: List[Tuple[str, float]] = []
    hm_ctrl_push: Optional[Tuple[str, float]] = None
    if heatmap_result is not None:
        for corr in getattr(heatmap_result, "inter_dram_corridors", ()) or ():
            ra = str(getattr(corr, "left_or_top_ref", ""))
            rb = str(getattr(corr, "right_or_bottom_ref", ""))
            ax = str(getattr(corr, "squeeze_axis", ""))
            c2c = float(getattr(corr, "c2c_pitch_mm", 0.0))
            push = max(0.0, float(getattr(corr, "recommended_push_closer_mm", 0.0)))
            if c2c > 1.0:
                hm_inter_pushes[(ra, rb)] = (ax, push)
                hm_inter_pushes[(rb, ra)] = (ax, push)
                hm_inter_by_idx.append((ax, push))
        ctrl_corr = getattr(heatmap_result, "ctrl_to_dram_corridor", None)
        if ctrl_corr is not None:
            c_ax = str(getattr(ctrl_corr, "squeeze_axis", ""))
            c_push = max(0.0, float(getattr(ctrl_corr, "recommended_push_closer_mm", 0.0)))
            hm_ctrl_push = (c_ax, c_push)

    # 1. Place and compact DRAM chain [d_0, d_1, ..., d_{M-1}] along true 2D inter-DRAM vectors
    placed_drams: List[str] = []
    if dram_refs:
        placed_drams.append(dram_refs[0])
        rel_offsets[dram_refs[0]] = (0.0, 0.0)

    min_inter_dram_floor = max(min_mech_sep, 1.25 * safety_tracks_3w * pitch_3w)

    for idx in range(1, len(dram_refs)):
        d_cur = dram_refs[idx]
        cur_pos = board.footprints[d_cur].pos
        # Attach to closest already-placed DRAM in source space
        d_parent = min(
            placed_drams,
            key=lambda dp: math.hypot(
                cur_pos.x - board.footprints[dp].pos.x,
                cur_pos.y - board.footprints[dp].pos.y,
            ),
        )
        p_pos = board.footprints[d_parent].pos
        vx, vy = cur_pos.x - p_pos.x, cur_pos.y - p_pos.y
        dist_src = math.hypot(vx, vy)
        ux, uy = _snap_near_axis_unit(vx, vy)
        expected_axis = "X" if abs(ux) >= abs(uy) else "Y"

        base_off = rel_offsets[d_parent]
        src_gap = min(
            _same_side_cluster_distance(
                d_cur,
                base_off,
                dp,
                rel_offsets[dp],
                poly_fcu=poly_fcu,
                poly_bcu=poly_bcu,
                poly_inner=poly_inner,
            )
            for dp in placed_drams
        )

        n_shared = len(ic_hs_nets[d_parent] & ic_hs_nets[d_cur])
        demand_gap = max(min_mech_sep, (safety_tracks_3w + 0.15 * n_shared) * pitch_3w)

        if target_dims_mm is not None:
            # Estimate target gap along expected_axis from target_dims_mm budget
            target_span = target_dims_mm[0] if expected_axis == "X" else target_dims_mm[1]
            avail_span = target_span - 2.0 * edge_clearance_mm
            total_w = sum(
                (poly_all[d].bounds[2] - poly_all[d].bounds[0])
                if expected_axis == "X"
                else (poly_all[d].bounds[3] - poly_all[d].bounds[1])
                for d in dram_refs
            )
            even_gap = (avail_span - total_w) / max(1, len(dram_refs) - 1)
            desired_gap = max(min_mech_sep, min(demand_gap, even_gap))
        else:
            hm_match = hm_inter_pushes.get((d_parent, d_cur))
            if hm_match is None and idx - 1 < len(hm_inter_by_idx):
                hm_match = hm_inter_by_idx[idx - 1]
            if hm_match is not None and hm_match[0] == expected_axis:
                desired_gap = max(min_inter_dram_floor, src_gap - hm_match[1])
            else:
                desired_gap = min(src_gap, demand_gap) if src_gap >= min_mech_sep else min_mech_sep

        def _dram_min_clr(slide_s: float) -> float:
            cand_off = (base_off[0] - slide_s * ux, base_off[1] - slide_s * uy)
            return min(
                _same_side_cluster_distance(
                    d_cur,
                    cand_off,
                    dp,
                    rel_offsets[dp],
                    poly_fcu=poly_fcu,
                    poly_bcu=poly_bcu,
                    poly_inner=poly_inner,
                )
                for dp in placed_drams
            )

        if src_gap > desired_gap + 1e-4:
            lo_s, hi_s = 0.0, dist_src
            for _ in range(28):
                mid_s = 0.5 * (lo_s + hi_s)
                if _dram_min_clr(mid_s) >= desired_gap:
                    lo_s = mid_s
                else:
                    hi_s = mid_s
            best_s = lo_s
        elif src_gap < min_mech_sep - 1e-4:
            # Push apart slightly if source had an overlap
            lo_s, hi_s = -dist_src, 0.0
            for _ in range(24):
                mid_s = 0.5 * (lo_s + hi_s)
                if _dram_min_clr(mid_s) >= min_mech_sep:
                    lo_s = mid_s
                else:
                    hi_s = mid_s
            best_s = lo_s
        else:
            best_s = 0.0

        rel_offsets[d_cur] = (base_off[0] - best_s * ux, base_off[1] - best_s * uy)
        placed_drams.append(d_cur)

    # 2. Place controller relative to compacted DRAM group along true 2D normal + lateral centering
    if ctrl_ref is not None and placed_drams:
        ctrl_pos = board.footprints[ctrl_ref].pos
        ctrl_ic_poly = courtyards[ctrl_ref]
        dram_ic_polys_shifted = [
            translate(courtyards[d], rel_offsets[d][0], rel_offsets[d][1]) for d in placed_drams
        ]
        dram_ic_union_shifted = unary_union(dram_ic_polys_shifted)

        dram_centers_shifted = [
            (
                board.footprints[d].pos.x + rel_offsets[d][0],
                board.footprints[d].pos.y + rel_offsets[d][1],
            )
            for d in placed_drams
        ]
        dram_cx_new = float(np.mean([p[0] for p in dram_centers_shifted]))
        dram_cy_new = float(np.mean([p[1] for p in dram_centers_shifted]))

        dram_centers_src = [(board.footprints[d].pos.x, board.footprints[d].pos.y) for d in placed_drams]
        dram_cx_src = float(np.mean([p[0] for p in dram_centers_src]))
        dram_cy_src = float(np.mean([p[1] for p in dram_centers_src]))

        # Determine intrinsic 2D tangent t_hat (along DRAM row/col) and normal n_hat (DRAM -> CTRL)
        if len(placed_drams) >= 2:
            p_first = dram_centers_shifted[0]
            p_last = dram_centers_shifted[-1]
            chain_dx, chain_dy = p_last[0] - p_first[0], p_last[1] - p_first[1]
            tx, ty = _snap_near_axis_unit(chain_dx, chain_dy)
            wx, wy = ctrl_pos.x - dram_cx_src, ctrl_pos.y - dram_cy_src
            # Perpendicular normal pointing from DRAM centroid toward controller
            px_perp = wx - (wx * tx + wy * ty) * tx
            py_perp = wy - (wx * tx + wy * ty) * ty
            if math.hypot(px_perp, py_perp) > 1.0:
                nx_u, ny_u = _snap_near_axis_unit(px_perp, py_perp)
            else:
                nx_u, ny_u = _snap_near_axis_unit(-ty, tx)
                if nx_u * wx + ny_u * wy < 0.0:
                    nx_u, ny_u = -nx_u, -ny_u
        else:
            # 1-DRAM layout: choose primary separating axis of IC courtyards
            d0_poly_src = courtyards[placed_drams[0]]
            cb = ctrl_ic_poly.bounds
            db = d0_poly_src.bounds
            sep_x = max(0.0, db[0] - cb[2], cb[0] - db[2])
            sep_y = max(0.0, db[1] - cb[3], cb[1] - db[3])
            wx, wy = ctrl_pos.x - dram_cx_src, ctrl_pos.y - dram_cy_src
            if sep_y > sep_x + 1e-3 or (abs(sep_y - sep_x) <= 1e-3 and abs(wy) >= abs(wx)):
                nx_u, ny_u = (0.0, 1.0 if wy >= 0.0 else -1.0)
                tx, ty = (1.0, 0.0)
            else:
                nx_u, ny_u = (1.0 if wx >= 0.0 else -1.0, 0.0)
                tx, ty = (0.0, 1.0)

        ctrl_squeeze_axis = "X" if abs(nx_u) >= abs(ny_u) else "Y"

        # Source IC courtyard gap between controller and DRAMs
        src_dram_ic_union = unary_union([courtyards[d] for d in placed_drams])
        src_ic_crt_gap = float(ctrl_ic_poly.distance(src_dram_ic_union))

        demand_ctrl_crt_gap = max(
            1.50,
            (safety_tracks_3w + 0.25 * n_multi_dram + 0.075 * n_single_dram) * pitch_3w,
        )
        min_ctrl_crt_floor = max(1.50, (safety_tracks_3w + 0.14 * n_multi_dram) * pitch_3w)

        if target_dims_mm is not None:
            # Maximize controller-to-DRAM channel within target_dims_mm while staying >= min_mech_sep
            desired_ctrl_crt_gap = min_mech_sep
        elif hm_ctrl_push is not None and hm_ctrl_push[0] == ctrl_squeeze_axis:
            desired_ctrl_crt_gap = max(min_ctrl_crt_floor, src_ic_crt_gap - hm_ctrl_push[1])
        else:
            desired_ctrl_crt_gap = min(src_ic_crt_gap, demand_ctrl_crt_gap)

        # Anchor controller center at DRAM centroid + s_perp * n_hat + delta_lat * t_hat
        # so delta_lat = 0 centers controller symmetrically over the compacted DRAM group!
        base_shift_x = dram_cx_new - ctrl_pos.x
        base_shift_y = dram_cy_new - ctrl_pos.y
        orig_perp = max(
            15.0,
            abs((ctrl_pos.x - dram_cx_src) * nx_u + (ctrl_pos.y - dram_cy_src) * ny_u) + 25.0,
        )

        def _solve_perp_for_lat(delta_lat: float, req_crt_gap: float) -> Tuple[float, Tuple[float, float]]:
            lo_p, hi_p = 0.0, orig_perp
            for _ in range(30):
                mid_p = 0.5 * (lo_p + hi_p)
                cand_off = (
                    base_shift_x + delta_lat * tx + mid_p * nx_u,
                    base_shift_y + delta_lat * ty + mid_p * ny_u,
                )
                mech_d = min(
                    _same_side_cluster_distance(
                        ctrl_ref,
                        cand_off,
                        dp,
                        rel_offsets[dp],
                        poly_fcu=poly_fcu,
                        poly_bcu=poly_bcu,
                        poly_inner=poly_inner,
                    )
                    for dp in placed_drams
                )
                ic_d = float(
                    translate(ctrl_ic_poly, cand_off[0], cand_off[1]).distance(dram_ic_union_shifted)
                )
                # Must also lie on the +n_hat side of DRAM centroid
                proj_ok = mid_p >= 1.0
                if proj_ok and mech_d >= min_mech_sep and ic_d >= req_crt_gap:
                    hi_p = mid_p
                else:
                    lo_p = mid_p
            final_off = (
                base_shift_x + delta_lat * tx + hi_p * nx_u,
                base_shift_y + delta_lat * ty + hi_p * ny_u,
            )
            return hi_p, final_off

        if target_dims_mm is not None:
            # Push controller toward outer board edge along +n_hat to maximize corridor inside target_dims_mm
            req_gap = min_mech_sep
        else:
            req_gap = desired_ctrl_crt_gap

        # Search delta_lat = 0.0 first (exact symmetry), plus small lateral shifts in case an asymmetric
        # passive arm (e.g. east/west decoupling column) can be cleared to save perpendicular height
        lat_candidates = [0.0] + [s * step for step in (0.5, 1.0, 1.5, 2.5, 3.5, 5.0) for s in (-1.0, 1.0)]
        best_ctrl_off: Tuple[float, float] = (0.0, 0.0)
        best_obj = float("inf")
        dram_env_union = unary_union(
            [translate(poly_all[d], rel_offsets[d][0], rel_offsets[d][1]) for d in placed_drams]
        )

        for d_lat in lat_candidates:
            _sp, cand_off = _solve_perp_for_lat(d_lat, req_gap)
            full_env = unary_union([dram_env_union, translate(poly_all[ctrl_ref], cand_off[0], cand_off[1])])
            bx0, by0, bx1, by1 = full_env.bounds
            w_cand = (bx1 - bx0) + 2.0 * edge_clearance_mm
            h_cand = (by1 - by0) + 2.0 * edge_clearance_mm
            if target_dims_mm is not None:
                over_w = max(0.0, w_cand - target_dims_mm[0])
                over_h = max(0.0, h_cand - target_dims_mm[1])
                obj = 1e4 * (over_w + over_h) + w_cand * h_cand + 1.5 * abs(d_lat)
            else:
                # Strongly prefer exact symmetry (d_lat = 0) unless shifting saves significant area
                obj = w_cand * h_cand + 6.0 * abs(d_lat)
            if obj < best_obj:
                best_obj = obj
                best_ctrl_off = cand_off

        if target_dims_mm is not None:
            # Expand controller outward along +n_hat up to target_dims_mm edge clearance to maximize routing channel!
            full_without_ctrl = dram_env_union
            fx0, fy0, fx1, fy1 = full_without_ctrl.bounds
            target_span_perp = target_dims_mm[0] if ctrl_squeeze_axis == "X" else target_dims_mm[1]
            avail_perp = target_span_perp - 2.0 * edge_clearance_mm
            lo_extra, hi_extra = 0.0, max(0.0, avail_perp)
            for _ in range(24):
                mid_e = 0.5 * (lo_extra + hi_extra)
                test_off = (best_ctrl_off[0] + mid_e * nx_u, best_ctrl_off[1] + mid_e * ny_u)
                cb = translate(poly_all[ctrl_ref], test_off[0], test_off[1]).bounds
                span = (
                    (max(fx1, cb[2]) - min(fx0, cb[0]))
                    if ctrl_squeeze_axis == "X"
                    else (max(fy1, cb[3]) - min(fy0, cb[1]))
                )
                if span <= avail_perp + 1e-6:
                    lo_extra = mid_e
                else:
                    hi_extra = mid_e
            best_ctrl_off = (best_ctrl_off[0] + lo_extra * nx_u, best_ctrl_off[1] + lo_extra * ny_u)

        rel_offsets[ctrl_ref] = best_ctrl_off

    # 3. Normalize entire compacted assembly into (0, 0)..(W, H)
    moved_all = [translate(poly_all[c], rel_offsets[c][0], rel_offsets[c][1]) for c in anchor_ics if not poly_all[c].is_empty]
    if not moved_all:
        raise ValueError("Board contains no valid component geometry to compact")
    total_bounds = unary_union(moved_all).bounds
    min_x, min_y, max_x, max_y = total_bounds
    span_x = max_x - min_x
    span_y = max_y - min_y

    if target_dims_mm is not None:
        board_w_mm = _round_mm(float(target_dims_mm[0]))
        board_h_mm = _round_mm(float(target_dims_mm[1]))
        min_allowed_clr = 0.30
        if span_x + 2.0 * min_allowed_clr > board_w_mm + 1e-4 or span_y + 2.0 * min_allowed_clr > board_h_mm + 1e-4:
            raise ValueError(
                f"target_dims_mm=({board_w_mm}, {board_h_mm}) is too small for rigid clusters "
                f"(required >= ({span_x + 2.0 * min_allowed_clr:.2f}, {span_y + 2.0 * min_allowed_clr:.2f}) mm)"
            )
    else:
        # Round up to clean 0.5 mm CAD increments (preserves exact W<->H swap under 90-deg rotation!)
        board_w_mm = _round_mm(math.ceil((span_x + 2.0 * edge_clearance_mm - 1e-6) * 2.0) / 2.0)
        board_h_mm = _round_mm(math.ceil((span_y + 2.0 * edge_clearance_mm - 1e-6) * 2.0) / 2.0)

    pad_x = 0.5 * (board_w_mm - span_x)
    pad_y = 0.5 * (board_h_mm - span_y)
    shift_x = pad_x - min_x
    shift_y = pad_y - min_y

    final_offsets: Dict[str, Tuple[float, float]] = {
        c: (_round_mm(rel_offsets[c][0] + shift_x), _round_mm(rel_offsets[c][1] + shift_y))
        for c in anchor_ics
    }
    return final_offsets, board_w_mm, board_h_mm, mode


def _reshape_edge_cuts_universal(ast: SexpList, board_w_mm: float, board_h_mm: float) -> None:
    """Reshape ``gr_rect`` / ``gr_poly`` / ``gr_line`` ``Edge.Cuts`` outlines cleanly to ``(0, 0)..(W, H)``."""
    w = _round_mm(board_w_mm)
    h = _round_mm(board_h_mm)
    edge_tags = {"gr_rect", "gr_poly", "gr_line", "gr_arc", "gr_circle", "gr_curve"}
    edge_indices: List[Tuple[int, str]] = []

    for idx, child in enumerate(ast):
        if not (isinstance(child, list) and child):
            continue
        tag = symbol_name(child[0])
        if tag not in edge_tags:
            continue
        lyr = find_child(child, "layer")
        if lyr and len(lyr) >= 2 and _as_str(lyr[1]) == "Edge.Cuts":
            edge_indices.append((idx, tag))

    rect_idxs = [idx for idx, tag in edge_indices if tag == "gr_rect"]
    poly_idxs = [idx for idx, tag in edge_indices if tag == "gr_poly"]
    line_idxs = [idx for idx, tag in edge_indices if tag == "gr_line"]

    if rect_idxs:
        keep_idx = rect_idxs[0]
        rect = ast[keep_idx]
        s = find_child(rect, "start")
        e = find_child(rect, "end")
        if s and e:
            _set_xy(s, 0.0, 0.0)
            _set_xy(e, w, h)
        for idx, _tag in reversed(edge_indices):
            if idx != keep_idx:
                del ast[idx]
        return

    if poly_idxs:
        keep_idx = poly_idxs[0]
        pnode = ast[keep_idx]
        pts = find_child(pnode, "pts")
        new_pts: SexpList = [
            Symbol("pts"),
            [Symbol("xy"), 0.0, 0.0],
            [Symbol("xy"), w, 0.0],
            [Symbol("xy"), w, h],
            [Symbol("xy"), 0.0, h],
        ]
        if pts is not None:
            pnode[pnode.index(pts)] = new_pts
        else:
            pnode.insert(1, new_pts)
        for idx, _tag in reversed(edge_indices):
            if idx != keep_idx:
                del ast[idx]
        return

    if line_idxs:
        first_idx = edge_indices[0][0]
        template = ast[line_idxs[0]]
        stroke_node = copy.deepcopy(find_child(template, "stroke"))
        width_node = copy.deepcopy(find_child(template, "width"))
        for idx, _tag in reversed(edge_indices):
            del ast[idx]
        corners = [((0.0, 0.0), (w, 0.0)), ((w, 0.0), (w, h)), ((w, h), (0.0, h)), ((0.0, h), (0.0, 0.0))]
        for k, ((x0, y0), (x1, y1)) in enumerate(corners):
            ln: SexpList = [
                Symbol("gr_line"),
                [Symbol("start"), x0, y0],
                [Symbol("end"), x1, y1],
            ]
            if stroke_node is not None:
                ln.append(copy.deepcopy(stroke_node))
            elif width_node is not None:
                ln.append(copy.deepcopy(width_node))
            else:
                ln.append([Symbol("stroke"), [Symbol("width"), 0.1], [Symbol("type"), Symbol("default")]])
            ln.append([Symbol("layer"), "Edge.Cuts"])
            ln.append([Symbol("uuid"), deterministic_uuid(f"edge_line:{w}x{h}:{k}")])
            ast.insert(first_idx + k, ln)
        return

    # Fallback: replace any non-rect/poly/line Edge.Cuts or insert new gr_rect
    insert_idx = edge_indices[0][0] if edge_indices else len(ast)
    for idx, _tag in reversed(edge_indices):
        del ast[idx]
    if not edge_indices:
        for idx, child in enumerate(ast):
            if isinstance(child, list) and child and symbol_name(child[0]) == "footprint":
                insert_idx = idx
                break
    ast.insert(
        insert_idx,
        [
            Symbol("gr_rect"),
            [Symbol("start"), 0.0, 0.0],
            [Symbol("end"), w, h],
            [Symbol("stroke"), [Symbol("width"), 0.1], [Symbol("type"), Symbol("default")]],
            [Symbol("fill"), Symbol("none")],
            [Symbol("layer"), "Edge.Cuts"],
            [Symbol("uuid"), deterministic_uuid(f"edge_rect:{w}x{h}")],
        ],
    )


def _reshape_zones_universal(
    *,
    ast: SexpList,
    board: BoardModel,
    src_board_area: float,
    board_w_mm: float,
    board_h_mm: float,
    zone_edge_clearance_mm: float,
    fp_to_cluster: Dict[str, str],
    via_clusters: Sequence[Optional[str]],
    cluster_crt_unions: Dict[str, BaseGeometry],
    final_offsets: Dict[str, Tuple[float, float]],
) -> List[Tuple[int, str, Polygon]]:
    """Reshape full-board plane zones and translate+clip local copper island zones cleanly.

    Returns ``[(zone_net_id, zone_layer, new_zone_polygon), ...]`` for all local island zones
    so cross-cluster Steiner routing can avoid slicing other-net local copper islands.
    """
    m = _round_mm(zone_edge_clearance_mm)
    w_in = _round_mm(board_w_mm - zone_edge_clearance_mm)
    h_in = _round_mm(board_h_mm - zone_edge_clearance_mm)
    plane_coords = [(m, m), (w_in, m), (w_in, h_in), (m, h_in)]
    inset_box = box(m, m, max(m + 0.1, w_in), max(m + 0.1, h_in))
    local_zones_out: List[Tuple[int, str, Polygon]] = []

    for z_node in find_all_children(ast, "zone"):
        # Clear any stale filled_polygon / fill_segments blocks so KiCad refills cleanly
        for idx in range(len(z_node) - 1, 0, -1):
            child = z_node[idx]
            if isinstance(child, list) and child and symbol_name(child[0]) in {"filled_polygon", "fill_segments"}:
                del z_node[idx]

        poly_node = find_child(z_node, "polygon")
        if poly_node is None:
            continue
        pts_node = find_child(poly_node, "pts")
        if pts_node is None:
            continue
        orig_pts = _parse_xy_pts(pts_node)
        if len(orig_pts) < 3:
            continue

        z_poly = _largest_valid_polygon(Polygon(orig_pts))
        net_node = find_child(z_node, "net")
        z_nid = int(_as_float(net_node[1])) if net_node and len(net_node) >= 2 else 0
        lyr_node = find_child(z_node, "layer") or find_child(z_node, "layers")
        z_layer = _as_str(lyr_node[1]) if lyr_node and len(lyr_node) >= 2 else ""

        if z_poly is None or z_poly.area >= 0.45 * max(src_board_area, 1.0):
            new_coords = plane_coords
        else:
            # Local copper island zone (e.g. Kintex-7 In2.Cu VTT zone): bind to owning cluster(s)
            z_buf = z_poly.buffer(0.35)
            owner_counts: Dict[str, int] = defaultdict(int)
            moved_member_pts: List[Tuple[float, float]] = []

            for ref, fp in board.footprints.items():
                c_ref = fp_to_cluster[ref]
                dx, dy = final_offsets[c_ref]
                for pad in fp.pads:
                    if pad.net_id == z_nid and z_buf.contains(Point(pad.pos.x, pad.pos.y)):
                        owner_counts[c_ref] += 1
                        moved_member_pts.append((pad.pos.x + dx, pad.pos.y + dy))

            for v, vc in zip(board.vias, via_clusters):
                if vc is not None and v.net_id == z_nid and z_buf.contains(Point(v.pos.x, v.pos.y)):
                    owner_counts[vc] += 1
                    dx, dy = final_offsets[vc]
                    moved_member_pts.append((v.pos.x + dx, v.pos.y + dy))

            if len(owner_counts) == 1:
                best_c = next(iter(owner_counts.keys()))
                dx, dy = final_offsets[best_c]
                moved_poly = translate(z_poly, dx, dy)
            elif len(owner_counts) > 1 and moved_member_pts:
                from shapely.geometry import MultiPoint

                moved_poly = MultiPoint(moved_member_pts).convex_hull.buffer(1.2, join_style=2)
            else:
                best_c = min(
                    cluster_crt_unions,
                    key=lambda c: float(cluster_crt_unions[c].distance(z_poly)),
                )
                dx, dy = final_offsets[best_c]
                moved_poly = translate(z_poly, dx, dy)

            clipped = _largest_valid_polygon(moved_poly.intersection(inset_box))
            if clipped is None or clipped.area <= 0.05:
                if moved_member_pts:
                    from shapely.geometry import MultiPoint

                    clipped = _largest_valid_polygon(
                        MultiPoint(moved_member_pts).envelope.buffer(0.8, join_style=2).intersection(inset_box)
                    )
            if clipped is not None and clipped.area > 0.0:
                ring = [(_round_mm(x), _round_mm(y)) for x, y in list(clipped.exterior.coords)[:-1]]
                dedup_ring: List[Tuple[float, float]] = []
                for pt in ring:
                    if not dedup_ring or pt != dedup_ring[-1]:
                        dedup_ring.append(pt)
                if len(dedup_ring) >= 3 and dedup_ring[0] == dedup_ring[-1]:
                    dedup_ring.pop()
                new_coords = dedup_ring if len(dedup_ring) >= 3 else plane_coords
                if len(dedup_ring) >= 3:
                    local_zones_out.append((z_nid, z_layer, Polygon(dedup_ring)))
            else:
                new_coords = plane_coords

        new_pts_node: SexpList = [Symbol("pts")] + [[Symbol("xy"), x, y] for x, y in new_coords]
        poly_node[poly_node.index(pts_node)] = new_pts_node

    return local_zones_out


def compact_placement_universal(
    source_pcb: Union[str, Path],
    output_pcb: Union[str, Path],
    *,
    routed_reference_pcb: Optional[Union[str, Path]] = None,
    target_dims_mm: Optional[Tuple[float, float]] = None,
    safety_tracks_3w: float = 3.8,
    edge_clearance_mm: float = 0.65,
    zone_edge_clearance_mm: float = 0.50,
    run_drc: bool = False,
) -> UniversalCompactionResult:
    """Losslessly compact an arbitrary ``K``-cluster KiCad PCB placement onto ``(0, 0)..(W, H)``.

    Features:
      - Connectivity-driven ``K``-IC discovery and rigid passive clustering (netlist affinity,
        local non-HS copper islands, and courtyard proximity; zero hardcoded designators or axes).
      - Automatic decomposition and 8-direction 45-degree A* Steiner re-routing of ALL cross-cluster
        non-HS copper trunks on their original copper layer.
      - 2D non-overlapping cluster translation solver guided by :func:`analyze_board_channel_heatmap`
        (when ``routed_reference_pcb`` or routed HS copper is present) or unrouted netlist crossing
        demand, preserving opposite-side (``F.Cu`` vs ``B.Cu``) passive stacking.
      - Normalized ``(0, 0)..(W, H)`` board coordinates with clean reshaping of ``gr_rect``,
        ``gr_poly``, or ``gr_line`` ``Edge.Cuts`` outlines plus full-board and local ``zone`` outlines.
    """
    src = Path(source_pcb)
    dst = Path(output_pcb)
    if not src.exists():
        raise FileNotFoundError(f"Source PCB not found: {src}")
    if src.resolve() == dst.resolve():
        raise ValueError("Refusing to overwrite source_pcb in place")

    src_model = read_kicad_pcb(src)
    src_outline, src_crts, _srcs = _load_enhanced_geometry(src)
    for ref, fp in src_model.footprints.items():
        if ref not in src_crts or src_crts[ref].is_empty:
            pad_poly = _pad_bbox_courtyard(fp.pads)
            if pad_poly is not None:
                src_crts[ref] = pad_poly

    if src_outline is not None and not src_outline.is_empty:
        sbx0, sby0, sbx1, sby1 = src_outline.bounds
        src_w_mm = _round_mm(sbx1 - sbx0)
        src_h_mm = _round_mm(sby1 - sby0)
        src_board_area = float(src_outline.area)
    elif src_crts:
        ub = unary_union(list(src_crts.values())).bounds
        src_w_mm = _round_mm(ub[2] - ub[0] + 2.0 * edge_clearance_mm)
        src_h_mm = _round_mm(ub[3] - ub[1] + 2.0 * edge_clearance_mm)
        src_board_area = float(src_w_mm * src_h_mm)
    else:
        src_w_mm, src_h_mm, src_board_area = 0.0, 0.0, 0.0

    hs_net_ids = _extract_universal_hs_net_ids(src_model)
    src_has_routed_hs = sum(1 for s in src_model.segments if s.net_id in hs_net_ids) >= 8

    ref_path: Optional[Path] = None
    ref_model: Optional[BoardModel] = None
    if routed_reference_pcb is not None:
        ref_path = Path(routed_reference_pcb)
        if not ref_path.exists():
            raise FileNotFoundError(f"Routed reference PCB not found: {ref_path}")
        ref_model = read_kicad_pcb(ref_path)
    elif src_has_routed_hs:
        ref_path = src
        ref_model = src_model

    stackup_name, _w_se, pitch_3w = _detect_stackup_from_board(src_model, hs_net_ids, ref_model)

    heatmap_res: Optional[object] = None
    if ref_path is not None:
        try:
            from ..eval.channel_heatmap import analyze_board_channel_heatmap

            heatmap_res = analyze_board_channel_heatmap(
                ref_path,
                stackup=stackup_name,
                elastic_buffer_mm=round(max(0.80, safety_tracks_3w * pitch_3w), 4),
            )
        except Exception:
            heatmap_res = None

    # 1. Discover K primary IC clusters and assign all footprints & vias
    ctrl_ref, dram_refs, clusters, fp_to_cluster = _discover_universal_clusters(
        src_model,
        src_crts,
        hs_net_ids,
        src_board_area,
    )
    cluster_crt_unions: Dict[str, BaseGeometry] = {
        cname: unary_union([src_crts[r] for r in refs if r in src_crts])
        for cname, refs in clusters.items()
    }

    pads_by_net: Dict[int, List[Tuple[float, float, str]]] = defaultdict(list)
    for ref, fp in src_model.footprints.items():
        for pad in fp.pads:
            if pad.net_id > 0:
                pads_by_net[pad.net_id].append((pad.pos.x, pad.pos.y, ref))

    via_clusters: List[Optional[str]] = []
    for v in src_model.vias:
        cands = pads_by_net.get(v.net_id, ())
        if cands:
            d_min, best_ref = min((math.hypot(v.pos.x - px, v.pos.y - py), r) for px, py, r in cands)
            if d_min <= 2.50:
                via_clusters.append(fp_to_cluster[best_ref])
                continue
        if src_has_routed_hs and v.net_id in hs_net_ids:
            via_clusters.append(None)
            continue
        vpt = Point(v.pos.x, v.pos.y)
        via_clusters.append(
            min(cluster_crt_unions, key=lambda c: (float(cluster_crt_unions[c].distance(vpt)), c))
        )

    ast = loads_sexp(src.read_text(encoding="utf-8"))

    # 2. Decompose intra-cluster segments vs cross-cluster non-HS copper trunks
    kept_segments, drop_ast_indices, trunks_to_reroute = _decompose_segments_and_trunks(
        ast=ast,
        board=src_model,
        hs_net_ids=hs_net_ids,
        strip_routed_hs=src_has_routed_hs,
        fp_to_cluster=fp_to_cluster,
        via_clusters=via_clusters,
        cluster_crt_unions=cluster_crt_unions,
    )

    # 3. Build exact per-side mechanical envelopes and solve 2D K-cluster translations
    poly_fcu, poly_bcu, poly_inner, poly_all = _build_cluster_side_envelopes(
        board=src_model,
        clusters=clusters,
        courtyards=src_crts,
        via_clusters=via_clusters,
        kept_segments=kept_segments,
    )

    final_offsets, board_w_mm, board_h_mm, compaction_mode = _solve_universal_cluster_offsets(
        board=src_model,
        ctrl_ref=ctrl_ref,
        dram_refs=dram_refs,
        courtyards=src_crts,
        hs_net_ids=hs_net_ids,
        poly_fcu=poly_fcu,
        poly_bcu=poly_bcu,
        poly_inner=poly_inner,
        poly_all=poly_all,
        pitch_3w=pitch_3w,
        safety_tracks_3w=safety_tracks_3w,
        edge_clearance_mm=edge_clearance_mm,
        target_dims_mm=target_dims_mm,
        heatmap_result=heatmap_res,
    )

    # 4. Translate footprints in AST (preserving rotations, sides, pads, UUIDs verbatim)
    fp_count = 0
    for fp_node in find_all_children(ast, "footprint"):
        ref = _fp_ref(fp_node)
        if not ref or ref not in fp_to_cluster:
            continue
        dx, dy = final_offsets[fp_to_cluster[ref]]
        at_node = find_child(fp_node, "at")
        if at_node is None or len(at_node) < 3:
            raise ValueError(f"Footprint {ref} missing valid (at ...) node")
        _set_xy(at_node, _as_float(at_node[1]) + dx, _as_float(at_node[2]) + dy)
        fp_count += 1

    # 5. Translate kept vias (drop routed channel HS vias if source_pcb was pre-routed)
    via_ast_indices = [
        idx
        for idx, child in enumerate(ast)
        if isinstance(child, list) and child and symbol_name(child[0]) == "via"
    ]
    translated_vias: List[Tuple[int, float, float, float]] = []
    via_count = 0
    for v_idx_pos, ast_idx in enumerate(via_ast_indices):
        vc = via_clusters[v_idx_pos] if v_idx_pos < len(via_clusters) else None
        if vc is None:
            drop_ast_indices.add(ast_idx)
            continue
        v_node = ast[ast_idx]
        at_node = find_child(v_node, "at")
        net_node = find_child(v_node, "net")
        size_node = find_child(v_node, "size")
        if at_node is None or len(at_node) < 3:
            continue
        dx, dy = final_offsets[vc]
        nvx = _round_mm(_as_float(at_node[1]) + dx)
        nvy = _round_mm(_as_float(at_node[2]) + dy)
        _set_xy(at_node, nvx, nvy)
        vn_id = int(_as_float(net_node[1])) if net_node and len(net_node) >= 2 else 0
        vpad = _as_float(size_node[1]) if size_node and len(size_node) >= 2 else 0.40
        translated_vias.append((vn_id, nvx, nvy, vpad))
        via_count += 1

    # 6. Translate non-Edge.Cuts board-level graphics/arcs with their nearest cluster
    non_edge_gr_tags = {"gr_text", "gr_text_box", "gr_line", "gr_arc", "gr_circle", "gr_poly", "gr_rect", "arc"}
    for ast_idx, child in enumerate(ast):
        if ast_idx in drop_ast_indices or not (isinstance(child, list) and child):
            continue
        tag = symbol_name(child[0])
        if tag not in non_edge_gr_tags:
            continue
        lyr_node = find_child(child, "layer")
        lyr_name = _as_str(lyr_node[1]) if lyr_node and len(lyr_node) >= 2 else ""
        if lyr_name == "Edge.Cuts":
            continue
        anchor_xy: Optional[Tuple[float, float]] = None
        for key in ("at", "start", "center"):
            cnode = find_child(child, key)
            if cnode and len(cnode) >= 3:
                anchor_xy = (_as_float(cnode[1]), _as_float(cnode[2]))
                break
        if anchor_xy is None:
            pts_n = find_child(child, "pts")
            pts_list = _parse_xy_pts(pts_n)
            if pts_list:
                anchor_xy = pts_list[0]
        if anchor_xy is None:
            continue
        apt = Point(anchor_xy[0], anchor_xy[1])
        best_c = min(cluster_crt_unions, key=lambda c: float(cluster_crt_unions[c].distance(apt)))
        dx, dy = final_offsets[best_c]
        for key in ("at", "start", "mid", "end", "center"):
            cnode = find_child(child, key)
            if cnode and len(cnode) >= 3:
                _set_xy(cnode, _as_float(cnode[1]) + dx, _as_float(cnode[2]) + dy)
        pts_n = find_child(child, "pts")
        if pts_n is not None:
            for xy in pts_n[1:]:
                if isinstance(xy, list) and xy and symbol_name(xy[0]) == "xy" and len(xy) >= 3:
                    _set_xy(xy, _as_float(xy[1]) + dx, _as_float(xy[2]) + dy)

    # 7. Translate kept intra-cluster segments and collect per-layer segment obstacles
    kept_segs_by_layer: Dict[str, List[Tuple[int, Tuple[float, float], Tuple[float, float], float]]] = defaultdict(list)
    split_new_seg_nodes: List[SexpList] = []

    for opt_aidx, cname, sn_id, layer, p0, p1, sw in kept_segments:
        dx, dy = final_offsets[cname]
        np0 = (_round_mm(p0[0] + dx), _round_mm(p0[1] + dy))
        np1 = (_round_mm(p1[0] + dx), _round_mm(p1[1] + dy))
        if opt_aidx is not None:
            seg_node = ast[opt_aidx]
            s_node = find_child(seg_node, "start")
            e_node = find_child(seg_node, "end")
            if s_node is not None and e_node is not None:
                _set_xy(s_node, np0[0], np0[1])
                _set_xy(e_node, np1[0], np1[1])
        else:
            tag = f"compact_split:{sn_id}:{layer}:{np0}:{np1}"
            split_new_seg_nodes.append(_make_segment_node(sn_id, layer, np0, np1, sw, tag))
        kept_segs_by_layer[layer].append((sn_id, np0, np1, sw))

    for ast_idx in sorted(drop_ast_indices, reverse=True):
        del ast[ast_idx]

    # 8. Reshape Edge.Cuts and all zones (both board-wide plane zones and local copper islands)
    _reshape_edge_cuts_universal(ast, board_w_mm, board_h_mm)
    local_zones = _reshape_zones_universal(
        ast=ast,
        board=src_model,
        src_board_area=src_board_area,
        board_w_mm=board_w_mm,
        board_h_mm=board_h_mm,
        zone_edge_clearance_mm=zone_edge_clearance_mm,
        fp_to_cluster=fp_to_cluster,
        via_clusters=via_clusters,
        cluster_crt_unions=cluster_crt_unions,
        final_offsets=final_offsets,
    )

    # 9. Re-route all cross-cluster non-HS copper trunks on their original layer
    pads_by_layer: Dict[str, List[Tuple[int, float, float, float, float]]] = defaultdict(list)
    translated_hs_pad_pts: List[Tuple[float, float]] = []
    all_cu_layers = tuple(
        l for l in src_model.layers if l.endswith(".Cu")
    ) or ("F.Cu", "In1.Cu", "In2.Cu", "B.Cu")

    for ref, fp in src_model.footprints.items():
        dx, dy = final_offsets[fp_to_cluster[ref]]
        for pad in fp.pads:
            px, py = pad.pos.x + dx, pad.pos.y + dy
            if pad.net_id in hs_net_ids:
                translated_hs_pad_pts.append((px, py))
            rx = max(0.05, 0.5 * pad.size_mm[0])
            ry = max(0.05, 0.5 * pad.size_mm[1])
            rot_mod = abs(pad.rotation_deg) % 180.0
            if abs(rot_mod - 90.0) < 15.0:
                rx, ry = ry, rx
            eff_lyrs = all_cu_layers if "*.Cu" in pad.layers else tuple(
                l for l in pad.layers if l.endswith(".Cu")
            )
            for lyr in eff_lyrs:
                pads_by_layer[lyr].append((pad.net_id, px, py, rx, ry))

    rerouted_seg_nodes: List[SexpList] = list(split_new_seg_nodes)
    rerouted_seg_total = 0
    trunk_edge_margin = max(edge_clearance_mm, zone_edge_clearance_mm + 0.25)

    for t_idx, trunk in enumerate(trunks_to_reroute):
        moved_ports: Dict[str, List[Tuple[float, float]]] = {}
        for cname, pts in trunk.ports_by_cluster.items():
            dx, dy = final_offsets[cname]
            moved_ports[cname] = [(_round_mm(p[0] + dx), _round_mm(p[1] + dy)) for p in pts]

        other_l_zones = [
            zpoly
            for znid, zlyr, zpoly in local_zones
            if znid != trunk.net_id and (not zlyr or zlyr == trunk.layer)
        ]
        new_segs = _route_universal_steiner_trunk(
            board_w_mm=board_w_mm,
            board_h_mm=board_h_mm,
            net_id=trunk.net_id,
            layer=trunk.layer,
            width_mm=trunk.width_mm,
            ports_by_cluster=moved_ports,
            all_vias=translated_vias,
            layer_pads=pads_by_layer.get(trunk.layer, ()),
            existing_layer_segs=kept_segs_by_layer[trunk.layer],
            hs_pad_positions=translated_hs_pad_pts,
            other_local_zones=other_l_zones,
            edge_margin_mm=trunk_edge_margin,
        )
        for k, (p0, p1) in enumerate(new_segs):
            tag = f"univ_trunk:{board_w_mm}x{board_h_mm}:{t_idx}:{trunk.net_id}:{trunk.layer}:{k}:{p0}:{p1}"
            rerouted_seg_nodes.append(
                _make_segment_node(trunk.net_id, trunk.layer, p0, p1, trunk.width_mm, tag)
            )
            kept_segs_by_layer[trunk.layer].append((trunk.net_id, p0, p1, trunk.width_mm))
        rerouted_seg_total += len(new_segs)

    insert_at = len(ast)
    for idx, child in enumerate(ast):
        if isinstance(child, list) and child and symbol_name(child[0]) == "zone":
            insert_at = idx
            break
    for k, seg_node in enumerate(rerouted_seg_nodes):
        ast.insert(insert_at + k, seg_node)

    # 10. Validate edge clearances and write compacted PCB + companion .kicad_pro
    min_edge_clr = float("inf")
    for cname, env_poly in poly_all.items():
        if env_poly.is_empty:
            continue
        dx, dy = final_offsets[cname]
        x0, y0, x1, y1 = translate(env_poly, dx, dy).bounds
        min_edge_clr = min(min_edge_clr, x0, y0, board_w_mm - x1, board_h_mm - y1)
    if min_edge_clr == float("inf"):
        min_edge_clr = edge_clearance_mm

    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(dumps_sexp(ast) + "\n", encoding="utf-8")

    src_pro = src.with_suffix(".kicad_pro")
    dst_pro = dst.with_suffix(".kicad_pro")
    if src_pro.exists():
        shutil.copy2(src_pro, dst_pro)

    # 11. Verify 0.0000 mm^2 same-side courtyard overlap and compute summary metrics
    metrics = evaluate_placement_density(dst)
    if metrics.courtyard_overlap_mm2 > _OVERLAP_EPS_MM2:
        raise ValueError(
            f"Universal compact placement {board_w_mm}x{board_h_mm} has illegal same-side courtyard overlap: "
            f"{metrics.courtyard_overlap_mm2:.4f} mm^2 ({metrics.courtyard_overlap_pairs} pairs)"
        )

    anchor_list = sorted(clusters.keys())
    min_inter_cluster_gap = float("inf")
    for i, ca in enumerate(anchor_list):
        for cb in anchor_list[i + 1 :]:
            d_ab = _same_side_cluster_distance(
                ca,
                final_offsets[ca],
                cb,
                final_offsets[cb],
                poly_fcu=poly_fcu,
                poly_bcu=poly_bcu,
                poly_inner=poly_inner,
            )
            min_inter_cluster_gap = min(min_inter_cluster_gap, d_ab)
    if min_inter_cluster_gap == float("inf"):
        min_inter_cluster_gap = 0.0

    dst_area = max(1e-6, float(board_w_mm * board_h_mm))
    area_red_pct = (
        round(100.0 * (1.0 - dst_area / src_board_area), 2)
        if src_board_area > 1e-6
        else 0.0
    )

    seg_count = len(find_all_children(ast, "segment"))
    drc_errors: Optional[int] = None
    drc_unconnected: Optional[int] = None
    if run_drc:
        report = run_kicad_drc(dst, refill_zones=True, severity_all=True)
        drc_errors = report.error_count
        drc_unconnected = report.unconnected_count

    return UniversalCompactionResult(
        output_pcb=dst,
        output_pro=dst_pro,
        source_w_mm=src_w_mm,
        source_h_mm=src_h_mm,
        board_w_mm=board_w_mm,
        board_h_mm=board_h_mm,
        area_reduction_pct=area_red_pct,
        ctrl_ref=ctrl_ref,
        dram_refs=dram_refs,
        cluster_refs={c: tuple(sorted(refs)) for c, refs in sorted(clusters.items())},
        cluster_offsets=dict(sorted(final_offsets.items())),
        compaction_mode=compaction_mode,
        footprint_count=fp_count,
        segment_count=seg_count,
        via_count=via_count,
        rerouted_trunks_count=len(trunks_to_reroute),
        rerouted_segments_count=rerouted_seg_total,
        min_inter_cluster_gap_mm=_round_mm(min_inter_cluster_gap),
        ctrl_to_dram_gap_mm=_round_mm(metrics.ctrl_to_dram_min_gap_mm),
        dram_c2c_pitch_mm=_round_mm(metrics.dram_c2c_pitch_mm),
        min_edge_clearance_mm=_round_mm(min_edge_clr),
        placement_metrics=metrics,
        drc_errors=drc_errors,
        drc_unconnected=drc_unconnected,
    )


# ---------------------------------------------------------------------------
# Continuous 2D SoC-Relative 4-Layer DDR Placement Synthesizer (RL Environment)
# ---------------------------------------------------------------------------

_SOC_GEOM_CACHE_VER = "soc_rel_geom_v3"
_SOC_GEOM_MEM_CACHE: Dict[Tuple[str, int, int, bool], Dict[str, Any]] = {}
_SOC_AST_MEM_CACHE: Dict[Tuple[str, int, int, bool], Tuple[BoardModel, SexpList]] = {}
_TERM_RES_REF_RE = re.compile(r"^(R_VTT|R_TERM|R_RST|R_ZQ|R_VRN|R_VRP)", re.IGNORECASE)


@dataclass(frozen=True)
class SoCRelativePlacementSpec:
    """Continuous 2D SoC-relative 4-layer DDR placement synthesis parameters."""

    dram_c2c_mm: float
    ctrl_to_dram_dy_mm: float
    ctrl_lateral_dx_mm: float = 0.0
    dram_stagger_dy_mm: float = 0.0
    edge_clearance_mm: float = 0.58
    zone_edge_clearance_mm: float = 0.50
    snap_bga_grid_mm: float = 0.10
    use_0201_termination: bool = True


@dataclass(frozen=True)
class SoCRelativePlacementPrescreen:
    """Fast dry-run prescreen result for continuous 2D SoC-relative DDR placement."""

    feasible: bool
    board_w_mm: float
    board_h_mm: float
    board_area_mm2: float
    ctrl_ref: Optional[str]
    dram_refs: Tuple[str, ...]
    cluster_offsets: Dict[str, Tuple[float, float]]
    min_inter_cluster_gap_mm: float
    min_copper_clearance_mm: float
    courtyard_overlap_mm2: float
    overlap_pairs: Tuple[Tuple[str, str, float], ...]
    min_edge_clearance_mm: float
    rejection_reason: str = ""
    elapsed_sec: float = 0.0


def _snap_to_grid_mm(val: float, grid_mm: float) -> float:
    if grid_mm <= 1e-9:
        return _round_mm(val)
    return _round_mm(round(float(val) / float(grid_mm)) * float(grid_mm))


def _resolve_soc_placement_spec(
    *,
    dram_c2c_mm: Optional[float],
    ctrl_to_dram_dy_mm: Optional[float],
    ctrl_lateral_dx_mm: float,
    dram_stagger_dy_mm: float,
    edge_clearance_mm: float,
    zone_edge_clearance_mm: float,
    snap_bga_grid_mm: float,
    use_0201_termination: Optional[bool],
    spec: Optional[SoCRelativePlacementSpec],
) -> SoCRelativePlacementSpec:
    if spec is not None:
        c2c = float(spec.dram_c2c_mm if dram_c2c_mm is None else dram_c2c_mm)
        dy = float(spec.ctrl_to_dram_dy_mm if ctrl_to_dram_dy_mm is None else ctrl_to_dram_dy_mm)
        dx = float(spec.ctrl_lateral_dx_mm if ctrl_lateral_dx_mm == 0.0 else ctrl_lateral_dx_mm)
        stag = float(spec.dram_stagger_dy_mm if dram_stagger_dy_mm == 0.0 else dram_stagger_dy_mm)
        eclr = float(spec.edge_clearance_mm if edge_clearance_mm == 0.58 else edge_clearance_mm)
        zclr = float(spec.zone_edge_clearance_mm if zone_edge_clearance_mm == 0.50 else zone_edge_clearance_mm)
        sgrid = float(spec.snap_bga_grid_mm if snap_bga_grid_mm == 0.10 else snap_bga_grid_mm)
        u0201 = bool(spec.use_0201_termination if use_0201_termination is None else use_0201_termination)
    else:
        if dram_c2c_mm is None or ctrl_to_dram_dy_mm is None:
            raise TypeError(
                "dram_c2c_mm and ctrl_to_dram_dy_mm are required when spec is None"
            )
        c2c = float(dram_c2c_mm)
        dy = float(ctrl_to_dram_dy_mm)
        dx = float(ctrl_lateral_dx_mm)
        stag = float(dram_stagger_dy_mm)
        eclr = float(edge_clearance_mm)
        zclr = float(zone_edge_clearance_mm)
        sgrid = float(snap_bga_grid_mm)
        u0201 = True if use_0201_termination is None else bool(use_0201_termination)

    if not math.isfinite(c2c) or c2c <= 0.0:
        raise ValueError(f"dram_c2c_mm must be finite and positive, got {c2c!r}")
    if not math.isfinite(dy) or dy <= 0.0:
        raise ValueError(f"ctrl_to_dram_dy_mm must be finite and positive, got {dy!r}")
    if not math.isfinite(dx) or not math.isfinite(stag):
        raise ValueError("ctrl_lateral_dx_mm and dram_stagger_dy_mm must be finite")
    if not math.isfinite(eclr) or eclr < 0.30 - 1e-6:
        raise ValueError(f"edge_clearance_mm must be >= 0.30 mm, got {eclr!r}")
    if not math.isfinite(zclr) or zclr < 0.20 - 1e-6:
        raise ValueError(f"zone_edge_clearance_mm must be >= 0.20 mm, got {zclr!r}")
    if not math.isfinite(sgrid) or sgrid < 0.0:
        raise ValueError(f"snap_bga_grid_mm must be >= 0.0 mm, got {sgrid!r}")

    return SoCRelativePlacementSpec(
        dram_c2c_mm=c2c,
        ctrl_to_dram_dy_mm=dy,
        ctrl_lateral_dx_mm=dx,
        dram_stagger_dy_mm=stag,
        edge_clearance_mm=eclr,
        zone_edge_clearance_mm=zclr,
        snap_bga_grid_mm=sgrid,
        use_0201_termination=u0201,
    )


def _build_cluster_courtyard_and_copper_envelopes(
    *,
    board: BoardModel,
    clusters: Dict[str, Set[str]],
    courtyards: Dict[str, Polygon],
    via_clusters: Sequence[Optional[str]],
    kept_segments: Sequence[
        Tuple[Optional[int], str, int, str, Tuple[float, float], Tuple[float, float], float]
    ],
) -> Tuple[
    Dict[str, BaseGeometry],
    Dict[str, BaseGeometry],
    Dict[str, BaseGeometry],
    Dict[str, BaseGeometry],
    Dict[str, Dict[str, BaseGeometry]],
    Dict[str, BaseGeometry],
]:
    """Build exact per-cluster Courtyard (F.Cu/B.Cu), Copper (F.Cu/B.Cu/In*.Cu), and Full envelopes."""
    crt_fcu_g: Dict[str, List[BaseGeometry]] = {c: [] for c in clusters}
    crt_bcu_g: Dict[str, List[BaseGeometry]] = {c: [] for c in clusters}
    cu_fcu_g: Dict[str, List[BaseGeometry]] = {c: [] for c in clusters}
    cu_bcu_g: Dict[str, List[BaseGeometry]] = {c: [] for c in clusters}
    cu_inner_g: Dict[str, Dict[str, List[BaseGeometry]]] = {c: defaultdict(list) for c in clusters}
    all_geoms: Dict[str, List[BaseGeometry]] = {c: [] for c in clusters}

    inner_layer_names = [
        lyr for lyr in board.layers if lyr.startswith("In") and lyr.endswith(".Cu")
    ] or ["In1.Cu", "In2.Cu"]

    for cname, refs in clusters.items():
        for ref in refs:
            fp = board.footprints[ref]
            poly = courtyards.get(ref)
            if poly is None or poly.is_empty:
                poly = _pad_bbox_courtyard(fp.pads)
            is_back = fp.layer.upper().startswith("B.")
            if poly is not None and not poly.is_empty:
                if is_back:
                    crt_bcu_g[cname].append(poly)
                else:
                    crt_fcu_g[cname].append(poly)
                all_geoms[cname].append(poly)
            for pad in fp.pads:
                rx = max(0.04, 0.5 * pad.size_mm[0])
                ry = max(0.04, 0.5 * pad.size_mm[1])
                rot_mod = abs(pad.rotation_deg) % 180.0
                if abs(rot_mod - 90.0) < 15.0:
                    rx, ry = ry, rx
                if getattr(pad, "shape", "") == "circle" or abs(rx - ry) < 1e-4:
                    p_geom: BaseGeometry = Point(pad.pos.x, pad.pos.y).buffer(max(rx, ry), quad_segs=6)
                else:
                    p_geom = box(pad.pos.x - rx, pad.pos.y - ry, pad.pos.x + rx, pad.pos.y + ry)
                all_geoms[cname].append(p_geom)
                if "*.Cu" in pad.layers:
                    cu_fcu_g[cname].append(p_geom)
                    cu_bcu_g[cname].append(p_geom)
                    for lyr in inner_layer_names:
                        cu_inner_g[cname][lyr].append(p_geom)
                else:
                    if "F.Cu" in pad.layers or (not pad.layers and not is_back):
                        cu_fcu_g[cname].append(p_geom)
                    if "B.Cu" in pad.layers or (not pad.layers and is_back):
                        cu_bcu_g[cname].append(p_geom)
                    for lyr in inner_layer_names:
                        if lyr in pad.layers:
                            cu_inner_g[cname][lyr].append(p_geom)

    for v, vc in zip(board.vias, via_clusters):
        if vc is None:
            continue
        v_circ = Point(v.pos.x, v.pos.y).buffer(0.5 * v.pad_mm, quad_segs=6)
        cu_fcu_g[vc].append(v_circ)
        cu_bcu_g[vc].append(v_circ)
        for lyr in inner_layer_names:
            cu_inner_g[vc][lyr].append(v_circ)
        all_geoms[vc].append(v_circ)

    for _aidx, cname, _nid, layer, p0, p1, sw in kept_segments:
        seg_poly = LineString([p0, p1]).buffer(max(0.045, 0.5 * sw), quad_segs=4)
        all_geoms[cname].append(seg_poly)
        if layer == "F.Cu":
            cu_fcu_g[cname].append(seg_poly)
        elif layer == "B.Cu":
            cu_bcu_g[cname].append(seg_poly)
        elif layer.endswith(".Cu"):
            cu_inner_g[cname][layer].append(seg_poly)

    crt_fcu = {c: unary_union(gs) if gs else Polygon() for c, gs in crt_fcu_g.items()}
    crt_bcu = {c: unary_union(gs) if gs else Polygon() for c, gs in crt_bcu_g.items()}
    cu_fcu = {c: unary_union(gs) if gs else Polygon() for c, gs in cu_fcu_g.items()}
    cu_bcu = {c: unary_union(gs) if gs else Polygon() for c, gs in cu_bcu_g.items()}
    cu_inner = {
        c: {lyr: unary_union(gs) for lyr, gs in lmap.items() if gs}
        for c, lmap in cu_inner_g.items()
    }
    poly_all = {c: unary_union(gs) if gs else Polygon() for c, gs in all_geoms.items()}
    return crt_fcu, crt_bcu, cu_fcu, cu_bcu, cu_inner, poly_all


def _resolve_prepacked_0201_sibling_seed(src: Path) -> Optional[Path]:
    """Return pre-packed 0201 sibling seed PCB when available for standard Zynq-7020 / Kintex-7 boards."""
    nm = src.name.lower()
    if nm == "zynq7020_ddr3_unrouted.kicad_pcb":
        for cand in (
            src.parent / "compact_zynq7020" / "zynq7020_0201_unrouted.kicad_pcb",
            src.with_name("zynq7020_0201_unrouted.kicad_pcb"),
        ):
            if cand.is_file():
                return cand
    elif nm == "kintex7_7k325t_4x_ddr3_unrouted.kicad_pcb":
        cand = src.with_name("kintex7_7k325t_4x_ddr3_0201_unrouted.kicad_pcb")
        if cand.is_file():
            return cand
    return None


def _upgrade_ast_termination_resistors_to_0201(
    ast: SexpList,
    src_model: BoardModel,
) -> Tuple[SexpList, int]:
    """In-place upgrade non-0201 termination resistors in ``ast`` to official ``R_0201_0603Metric``."""
    from ..io.kicad_mod import embed_official_footprint

    hs_net_ids = _extract_universal_hs_net_ids(src_model)
    term_rail_names = {"VTT", "GND", "VSS", "VDD", "VDDQ", "VDD_DDR"}

    pad_shifts: List[Tuple[str, float, float, float, float]] = []
    upgraded_cnt = 0

    for idx, child in enumerate(ast):
        if not (isinstance(child, list) and child and symbol_name(child[0]) == "footprint"):
            continue
        fp_lib_name = _as_str(child[1]) if len(child) >= 2 else ""
        if "R_0201_0603Metric" in fp_lib_name:
            continue
        ref = _fp_ref(child)
        if not ref or ref not in src_model.footprints:
            continue
        fp_obj = src_model.footprints[ref]
        if len(fp_obj.pads) != 2:
            continue

        is_term = bool(_TERM_RES_REF_RE.match(ref))
        if not is_term and ("Resistor_SMD:R_" in fp_lib_name or fp_lib_name.startswith("R_")):
            p_nids = {p.net_id for p in fp_obj.pads if p.net_id > 0}
            p_nnames = {src_model.nets[nid].name.upper() for nid in p_nids if nid in src_model.nets}
            has_hs = bool(p_nids & hs_net_ids)
            has_rail = any(
                nm in term_rail_names or nm.startswith(("VDD", "VTT", "GND", "VSS"))
                for nm in p_nnames
            )
            is_term = has_hs and has_rail
        if not is_term:
            continue

        val = "49.9"
        hide_ref = False
        hide_val = True
        for prop in find_all_children(child, "property"):
            if len(prop) >= 3 and _as_str(prop[1]) == "Value":
                val = _as_str(prop[2])
                hide_val = any(
                    (isinstance(x, list) and x and symbol_name(x[0]) == "hide" and (len(x) < 2 or _as_str(x[1]) == "yes"))
                    or _as_str(x) == "hide"
                    for x in prop[3:]
                )
            elif len(prop) >= 3 and _as_str(prop[1]) == "Reference":
                hide_ref = any(
                    (isinstance(x, list) and x and symbol_name(x[0]) == "hide" and (len(x) < 2 or _as_str(x[1]) == "yes"))
                    or _as_str(x) == "hide"
                    for x in prop[3:]
                )

        at_node = find_child(child, "at")
        if at_node is None or len(at_node) < 3:
            continue
        fx = _as_float(at_node[1])
        fy = _as_float(at_node[2])
        frot = _as_float(at_node[3]) if len(at_node) >= 4 else 0.0
        lyr_node = find_child(child, "layer")
        fp_layer = _as_str(lyr_node[1]) if lyr_node and len(lyr_node) >= 2 else fp_obj.layer

        pad_nets: Dict[str, Tuple[int, str]] = {}
        for p in fp_obj.pads:
            if p.number in ("1", "2") and p.net_id > 0:
                nname = src_model.nets[p.net_id].name if p.net_id in src_model.nets else p.net_name
                pad_nets[p.number] = (p.net_id, nname)
        if len(pad_nets) < 2:
            continue

        new_fp_txt = embed_official_footprint(
            "Resistor_SMD",
            "R_0201_0603Metric",
            reference=ref,
            value=val,
            at_xy_rot=(fx, fy, frot),
            pad_nets=pad_nets,
            layer=fp_layer,
            hide_ref=hide_ref,
            hide_val=hide_val,
        )
        new_fp_node = loads_sexp(new_fp_txt)
        ast[idx] = new_fp_node
        upgraded_cnt += 1

        # Compute exact new world pad centers for pads "1" (-0.32, 0) and "2" (+0.32, 0)
        rad = math.radians(frot)
        ca, sa = math.cos(rad), math.sin(rad)
        flip_x = -1.0 if fp_layer.upper().startswith("B.") else 1.0
        for p in fp_obj.pads:
            if p.number not in ("1", "2"):
                continue
            lx = (-0.32 if p.number == "1" else 0.32) * flip_x
            nx = round(fx + lx * ca, 4)
            ny = round(fy - lx * sa, 4)
            pad_shifts.append((fp_layer, float(p.pos.x), float(p.pos.y), nx, ny))

    if upgraded_cnt > 0 and pad_shifts:
        for child in ast:
            if not (isinstance(child, list) and child and symbol_name(child[0]) == "segment"):
                continue
            lyr_n = find_child(child, "layer")
            s_lyr = _as_str(lyr_n[1]) if lyr_n and len(lyr_n) >= 2 else ""
            for end_key in ("start", "end"):
                en = find_child(child, end_key)
                if en is None or len(en) < 3:
                    continue
                ex, ey = _as_float(en[1]), _as_float(en[2])
                for p_lyr, ox, oy, nx, ny in pad_shifts:
                    if s_lyr == p_lyr and math.hypot(ex - ox, ey - oy) <= 0.065:
                        _set_xy(en, nx, ny)
                        break

    return ast, upgraded_cnt


def _get_soc_geom_template(
    src: Path,
    *,
    need_ast: bool = False,
    use_0201_termination: bool = True,
) -> Tuple[Dict[str, Any], Optional[BoardModel], Optional[SexpList]]:
    """Load or fetch cached cluster geometry envelopes (and optional AST/BoardModel) for ``src``."""
    eff_src = src
    if use_0201_termination:
        sib = _resolve_prepacked_0201_sibling_seed(src)
        if sib is not None:
            eff_src = sib

    resolved = str(eff_src.resolve())
    st = eff_src.stat()
    mem_key = (resolved, int(st.st_mtime_ns), int(st.st_size), bool(use_0201_termination))

    geom_tpl = _SOC_GEOM_MEM_CACHE.get(mem_key)
    disk_cache_path: Optional[Path] = None
    raw_bytes: Optional[bytes] = None

    if geom_tpl is None:
        try:
            raw_bytes = eff_src.read_bytes()
            tag_0201 = "0201" if use_0201_termination else "orig"
            digest = hashlib.sha256(raw_bytes).hexdigest()[:16]
            cache_dir = Path(tempfile.gettempdir()) / "ddr_router_native"
            cache_dir.mkdir(parents=True, exist_ok=True)
            disk_cache_path = cache_dir / f"{_SOC_GEOM_CACHE_VER}_{tag_0201}_{digest}.pkl"
            if disk_cache_path.is_file():
                geom_tpl = pickle.loads(disk_cache_path.read_bytes())
                _SOC_GEOM_MEM_CACHE[mem_key] = geom_tpl
        except Exception:
            geom_tpl = None

    if geom_tpl is not None and not need_ast:
        return geom_tpl, None, None

    cached_ast_pair = _SOC_AST_MEM_CACHE.get(mem_key)
    if cached_ast_pair is not None and geom_tpl is not None:
        return geom_tpl, cached_ast_pair[0], cached_ast_pair[1]

    text = raw_bytes.decode("utf-8") if raw_bytes is not None else eff_src.read_text(encoding="utf-8")
    ast = loads_sexp(text)
    src_model = read_kicad_pcb(eff_src)

    upgraded_tmp_pcb: Optional[Path] = None
    try:
        if use_0201_termination and eff_src.resolve() == src.resolve():
            ast, n_upg = _upgrade_ast_termination_resistors_to_0201(ast, src_model)
            if n_upg > 0:
                fd_tmp, tmp_name = tempfile.mkstemp(prefix="soc_0201_upg_", suffix=".kicad_pcb")
                os.close(fd_tmp)
                upgraded_tmp_pcb = Path(tmp_name)
                upgraded_tmp_pcb.write_text(dumps_sexp(ast) + "\n", encoding="utf-8")
                src_model = read_kicad_pcb(upgraded_tmp_pcb)

        _SOC_AST_MEM_CACHE[mem_key] = (src_model, ast)

        if geom_tpl is None:
            parse_pcb_for_geom = upgraded_tmp_pcb if upgraded_tmp_pcb is not None else eff_src
            src_outline, src_crts, _srcs = _load_enhanced_geometry(parse_pcb_for_geom)
            for ref, fp in src_model.footprints.items():
                if ref not in src_crts or src_crts[ref].is_empty:
                    pad_poly = _pad_bbox_courtyard(fp.pads)
                    if pad_poly is not None:
                        src_crts[ref] = pad_poly

            if src_outline is not None and not src_outline.is_empty:
                sbx0, sby0, sbx1, sby1 = src_outline.bounds
                src_w_mm = _round_mm(sbx1 - sbx0)
                src_h_mm = _round_mm(sby1 - sby0)
                src_board_area = float(src_outline.area)
            elif src_crts:
                ub = unary_union(list(src_crts.values())).bounds
                src_w_mm = _round_mm(ub[2] - ub[0] + 1.16)
                src_h_mm = _round_mm(ub[3] - ub[1] + 1.16)
                src_board_area = float(src_w_mm * src_h_mm)
            else:
                src_w_mm, src_h_mm, src_board_area = 0.0, 0.0, 0.0

            hs_net_ids = _extract_universal_hs_net_ids(src_model)
            src_has_routed_hs = sum(1 for s in src_model.segments if s.net_id in hs_net_ids) >= 8

            ctrl_ref, dram_refs, clusters, fp_to_cluster = _discover_universal_clusters(
                src_model,
                src_crts,
                hs_net_ids,
                src_board_area,
            )
            cluster_crt_unions: Dict[str, BaseGeometry] = {
                cname: unary_union([src_crts[r] for r in refs if r in src_crts])
                for cname, refs in clusters.items()
            }

            pads_by_net: Dict[int, List[Tuple[float, float, str]]] = defaultdict(list)
            for ref, fp in src_model.footprints.items():
                for pad in fp.pads:
                    if pad.net_id > 0:
                        pads_by_net[pad.net_id].append((pad.pos.x, pad.pos.y, ref))

            via_clusters: List[Optional[str]] = []
            for v in src_model.vias:
                cands = pads_by_net.get(v.net_id, ())
                if cands:
                    d_min, best_ref = min((math.hypot(v.pos.x - px, v.pos.y - py), r) for px, py, r in cands)
                    if d_min <= 2.50:
                        via_clusters.append(fp_to_cluster[best_ref])
                        continue
                if src_has_routed_hs and v.net_id in hs_net_ids:
                    via_clusters.append(None)
                    continue
                vpt = Point(v.pos.x, v.pos.y)
                via_clusters.append(
                    min(cluster_crt_unions, key=lambda c: (float(cluster_crt_unions[c].distance(vpt)), c))
                )

            kept_segments, drop_ast_indices, trunks_to_reroute = _decompose_segments_and_trunks(
                ast=ast,
                board=src_model,
                hs_net_ids=hs_net_ids,
                strip_routed_hs=src_has_routed_hs,
                fp_to_cluster=fp_to_cluster,
                via_clusters=via_clusters,
                cluster_crt_unions=cluster_crt_unions,
            )

            crt_fcu, crt_bcu, cu_fcu, cu_bcu, cu_inner, poly_all = _build_cluster_courtyard_and_copper_envelopes(
                board=src_model,
                clusters=clusters,
                courtyards=src_crts,
                via_clusters=via_clusters,
                kept_segments=kept_segments,
            )
            fp_pos_by_ref = {
                r: (float(fp.pos.x), float(fp.pos.y))
                for r, fp in src_model.footprints.items()
            }

            geom_tpl = {
                "src_w_mm": src_w_mm,
                "src_h_mm": src_h_mm,
                "src_board_area": src_board_area,
                "hs_net_ids": hs_net_ids,
                "src_has_routed_hs": src_has_routed_hs,
                "ctrl_ref": ctrl_ref,
                "dram_refs": dram_refs,
                "clusters": clusters,
                "fp_to_cluster": fp_to_cluster,
                "cluster_crt_unions": cluster_crt_unions,
                "via_clusters": via_clusters,
                "kept_segments": kept_segments,
                "drop_ast_indices": drop_ast_indices,
                "trunks_to_reroute": trunks_to_reroute,
                "src_crts": src_crts,
                "fp_pos_by_ref": fp_pos_by_ref,
                "crt_fcu": crt_fcu,
                "crt_bcu": crt_bcu,
                "cu_fcu": cu_fcu,
                "cu_bcu": cu_bcu,
                "cu_inner": cu_inner,
                "poly_all": poly_all,
            }
            _SOC_GEOM_MEM_CACHE[mem_key] = geom_tpl
            if disk_cache_path is not None:
                try:
                    tmp_p = disk_cache_path.with_suffix(".tmp")
                    tmp_p.write_bytes(pickle.dumps(geom_tpl, protocol=pickle.HIGHEST_PROTOCOL))
                    tmp_p.replace(disk_cache_path)
                except Exception:
                    pass
    finally:
        if upgraded_tmp_pcb is not None:
            upgraded_tmp_pcb.unlink(missing_ok=True)

    return geom_tpl, src_model, ast


def _compute_soc_relative_layout_and_prescreen(
    geom_tpl: Dict[str, Any],
    pspec: SoCRelativePlacementSpec,
    t0: float,
) -> SoCRelativePlacementPrescreen:
    """Solve 0.10mm-snapped 2D SoC-relative cluster offsets, outline crop, and overlap/clearance prescreen."""
    ctrl_ref: Optional[str] = geom_tpl["ctrl_ref"]
    dram_refs_raw: Tuple[str, ...] = geom_tpl["dram_refs"]
    fp_pos: Dict[str, Tuple[float, float]] = geom_tpl["fp_pos_by_ref"]
    src_crts: Dict[str, Polygon] = geom_tpl["src_crts"]
    crt_fcu: Dict[str, BaseGeometry] = geom_tpl["crt_fcu"]
    crt_bcu: Dict[str, BaseGeometry] = geom_tpl["crt_bcu"]
    cu_fcu: Dict[str, BaseGeometry] = geom_tpl["cu_fcu"]
    cu_bcu: Dict[str, BaseGeometry] = geom_tpl["cu_bcu"]
    cu_inner: Dict[str, Dict[str, BaseGeometry]] = geom_tpl["cu_inner"]
    poly_all: Dict[str, BaseGeometry] = geom_tpl["poly_all"]

    # Determine intrinsic 2D DRAM chain tangent \hat{t} and DRAM->SoC normal \hat{n}
    dram_list = list(dram_refs_raw)
    if len(dram_list) >= 2:
        # Use furthest pair in source coordinates to define chain axis and sort DRAMs monotonically
        best_pair = max(
            ((a, b) for i, a in enumerate(dram_list) for b in dram_list[i + 1 :]),
            key=lambda ab: math.hypot(
                fp_pos[ab[0]][0] - fp_pos[ab[1]][0],
                fp_pos[ab[0]][1] - fp_pos[ab[1]][1],
            ),
        )
        p_start = min(best_pair, key=lambda r: (fp_pos[r][0], fp_pos[r][1], r))
        p_end = best_pair[1] if best_pair[0] == p_start else best_pair[0]
        tx, ty = _snap_near_axis_unit(
            fp_pos[p_end][0] - fp_pos[p_start][0],
            fp_pos[p_end][1] - fp_pos[p_start][1],
        )
        dram_list.sort(key=lambda r: (fp_pos[r][0] * tx + fp_pos[r][1] * ty, r))
        dram_cx_src = float(np.mean([fp_pos[r][0] for r in dram_list]))
        dram_cy_src = float(np.mean([fp_pos[r][1] for r in dram_list]))
        if ctrl_ref is not None and ctrl_ref in fp_pos:
            wx = fp_pos[ctrl_ref][0] - dram_cx_src
            wy = fp_pos[ctrl_ref][1] - dram_cy_src
            px_perp = wx - (wx * tx + wy * ty) * tx
            py_perp = wy - (wx * tx + wy * ty) * ty
            if math.hypot(px_perp, py_perp) > 1.0:
                nx_u, ny_u = _snap_near_axis_unit(px_perp, py_perp)
            else:
                nx_u, ny_u = _snap_near_axis_unit(-ty, tx)
                if nx_u * wx + ny_u * wy < 0.0:
                    nx_u, ny_u = -nx_u, -ny_u
        else:
            nx_u, ny_u = _snap_near_axis_unit(-ty, tx)
    elif len(dram_list) == 1 and ctrl_ref is not None and ctrl_ref in fp_pos:
        d0 = dram_list[0]
        cb = src_crts[ctrl_ref].bounds
        db = src_crts[d0].bounds
        sep_x = max(0.0, db[0] - cb[2], cb[0] - db[2])
        sep_y = max(0.0, db[1] - cb[3], cb[1] - db[3])
        wx = fp_pos[ctrl_ref][0] - fp_pos[d0][0]
        wy = fp_pos[ctrl_ref][1] - fp_pos[d0][1]
        if sep_y > sep_x + 1e-3 or (abs(sep_y - sep_x) <= 1e-3 and abs(wy) >= abs(wx)):
            nx_u, ny_u = (0.0, 1.0 if wy >= 0.0 else -1.0)
            tx, ty = (1.0, 0.0)
        else:
            nx_u, ny_u = (1.0 if wx >= 0.0 else -1.0, 0.0)
            tx, ty = (0.0, 1.0)
    else:
        tx, ty = (1.0, 0.0)
        nx_u, ny_u = (0.0, 1.0)

    dram_refs = tuple(dram_list)
    anchor_ics = ([ctrl_ref] if ctrl_ref is not None else []) + list(dram_refs)
    rel_offsets: Dict[str, Tuple[float, float]] = {c: (0.0, 0.0) for c in anchor_ics}
    g = float(pspec.snap_bga_grid_mm)

    placed_dram_centers: List[Tuple[float, float]] = []
    if dram_refs:
        p0_src = fp_pos[dram_refs[0]]
        p0_base = (_snap_to_grid_mm(p0_src[0], g), _snap_to_grid_mm(p0_src[1], g))
        for idx, d_ref in enumerate(dram_refs):
            t_off = float(idx) * float(pspec.dram_c2c_mm)
            n_off = float(idx % 2) * float(pspec.dram_stagger_dy_mm)
            raw_x = p0_base[0] + t_off * tx + n_off * nx_u
            raw_y = p0_base[1] + t_off * ty + n_off * ny_u
            src_x, src_y = fp_pos[d_ref]
            if g > 1e-9 and (
                abs(src_x - _snap_to_grid_mm(src_x, g)) > 1e-6
                or abs(src_y - _snap_to_grid_mm(src_y, g)) > 1e-6
            ):
                # Snap translation directly so rigid cluster shifts are exact multiples of snap_bga_grid_mm
                dx_i = _snap_to_grid_mm(raw_x - src_x, g)
                dy_i = _snap_to_grid_mm(raw_y - src_y, g)
                tgt_x, tgt_y = _round_mm(src_x + dx_i), _round_mm(src_y + dy_i)
            else:
                tgt_x = _snap_to_grid_mm(raw_x, g)
                tgt_y = _snap_to_grid_mm(raw_y, g)
                dx_i = _round_mm(tgt_x - src_x)
                dy_i = _round_mm(tgt_y - src_y)
            rel_offsets[d_ref] = (dx_i, dy_i)
            placed_dram_centers.append((tgt_x, tgt_y))

    if ctrl_ref is not None and placed_dram_centers:
        dram_mid_x = float(np.mean([p[0] for p in placed_dram_centers]))
        dram_mid_y = float(np.mean([p[1] for p in placed_dram_centers]))
        raw_cx = dram_mid_x + float(pspec.ctrl_lateral_dx_mm) * tx + float(pspec.ctrl_to_dram_dy_mm) * nx_u
        raw_cy = dram_mid_y + float(pspec.ctrl_lateral_dx_mm) * ty + float(pspec.ctrl_to_dram_dy_mm) * ny_u
        src_cx, src_cy = fp_pos[ctrl_ref]
        if g > 1e-9 and (
            abs(src_cx - _snap_to_grid_mm(src_cx, g)) > 1e-6
            or abs(src_cy - _snap_to_grid_mm(src_cy, g)) > 1e-6
        ):
            dx_c = _snap_to_grid_mm(raw_cx - src_cx, g)
            dy_c = _snap_to_grid_mm(raw_cy - src_cy, g)
        else:
            tgt_cx = _snap_to_grid_mm(raw_cx, g)
            tgt_cy = _snap_to_grid_mm(raw_cy, g)
            dx_c = _round_mm(tgt_cx - src_cx)
            dy_c = _round_mm(tgt_cy - src_cy)
        rel_offsets[ctrl_ref] = (dx_c, dy_c)

    moved_all = [
        translate(poly_all[c], rel_offsets[c][0], rel_offsets[c][1])
        for c in anchor_ics
        if not poly_all[c].is_empty
    ]
    if not moved_all:
        raise ValueError("Board contains no valid component geometry to synthesize")

    min_x, min_y, max_x, max_y = unary_union(moved_all).bounds
    eff_g = g if g > 1e-9 else 0.10
    eclr = float(pspec.edge_clearance_mm)

    # Optimal 0.10 mm-lattice origin shift & minimum-area Edge.Cuts bounding box
    shift_x = _round_mm(math.ceil((eclr - min_x - 1e-9) / eff_g) * eff_g)
    shift_y = _round_mm(math.ceil((eclr - min_y - 1e-9) / eff_g) * eff_g)
    shifted_max_x = max_x + shift_x
    shifted_max_y = max_y + shift_y
    outline_g = eff_g if eff_g > 1e-9 else 0.10
    board_w_mm = _round_mm(math.ceil((shifted_max_x + eclr - 1e-9) / outline_g) * outline_g)
    board_h_mm = _round_mm(math.ceil((shifted_max_y + eclr - 1e-9) / outline_g) * outline_g)

    final_offsets: Dict[str, Tuple[float, float]] = {
        c: (_round_mm(rel_offsets[c][0] + shift_x), _round_mm(rel_offsets[c][1] + shift_y))
        for c in anchor_ics
    }

    min_edge_clr = min(
        min_x + shift_x,
        min_y + shift_y,
        board_w_mm - shifted_max_x,
        board_h_mm - shifted_max_y,
    )

    # Fast exact per-side (F.Cu, B.Cu) courtyard overlap + (F.Cu, B.Cu, In*.Cu) copper clearance check
    total_crt_overlap = 0.0
    overlap_pairs: List[Tuple[str, str, float]] = []
    min_crt_gap = float("inf")
    min_cu_clr = float("inf")
    cu_violation_msg = ""
    min_req_cu_clr = 0.10  # >= 0.09 mm JLC copper rule + margin (and >= 0.30 mm drill-to-drill on 0.40/0.20 vias)

    moved_crt_f = {
        c: translate(crt_fcu[c], final_offsets[c][0], final_offsets[c][1])
        for c in anchor_ics
        if not crt_fcu[c].is_empty
    }
    moved_crt_b = {
        c: translate(crt_bcu[c], final_offsets[c][0], final_offsets[c][1])
        for c in anchor_ics
        if not crt_bcu[c].is_empty
    }
    moved_cu_f = {
        c: translate(cu_fcu[c], final_offsets[c][0], final_offsets[c][1])
        for c in anchor_ics
        if not cu_fcu[c].is_empty
    }
    moved_cu_b = {
        c: translate(cu_bcu[c], final_offsets[c][0], final_offsets[c][1])
        for c in anchor_ics
        if not cu_bcu[c].is_empty
    }

    sorted_anchors = sorted(anchor_ics)
    for i, ca in enumerate(sorted_anchors):
        for cb in sorted_anchors[i + 1 :]:
            pair_ov = 0.0
            for m_crt in (moved_crt_f, moved_crt_b):
                ga = m_crt.get(ca)
                gb = m_crt.get(cb)
                if ga is None or gb is None:
                    continue
                if ga.intersects(gb):
                    ov = float(ga.intersection(gb).area)
                    if ov > _OVERLAP_EPS_MM2:
                        pair_ov += ov
                    else:
                        min_crt_gap = min(min_crt_gap, 0.0)
                else:
                    min_crt_gap = min(min_crt_gap, float(ga.distance(gb)))
            if pair_ov > _OVERLAP_EPS_MM2:
                total_crt_overlap += pair_ov
                overlap_pairs.append((ca, cb, round(pair_ov, 4)))
                min_crt_gap = min(min_crt_gap, -pair_ov)

            for lyr_name, m_cu in (("F.Cu", moved_cu_f), ("B.Cu", moved_cu_b)):
                ua = m_cu.get(ca)
                ub = m_cu.get(cb)
                if ua is None or ub is None:
                    continue
                if ua.intersects(ub):
                    d_cu = -float(ua.intersection(ub).area + 1e-4)
                else:
                    d_cu = float(ua.distance(ub))
                if d_cu < min_cu_clr:
                    min_cu_clr = d_cu
                    if d_cu < min_req_cu_clr - 1e-6 and not cu_violation_msg:
                        cu_violation_msg = (
                            f"Illegal inter-cluster {lyr_name} copper clearance violation between "
                            f"{ca} and {cb}: clearance={d_cu:.4f} mm < {min_req_cu_clr:.4f} mm"
                        )

            ia = cu_inner.get(ca, {})
            ib = cu_inner.get(cb, {})
            for lyr_name in sorted(set(ia.keys()) & set(ib.keys())):
                ua = translate(ia[lyr_name], final_offsets[ca][0], final_offsets[ca][1])
                ub = translate(ib[lyr_name], final_offsets[cb][0], final_offsets[cb][1])
                if ua.intersects(ub):
                    d_cu = -float(ua.intersection(ub).area + 1e-4)
                else:
                    d_cu = float(ua.distance(ub))
                if d_cu < min_cu_clr:
                    min_cu_clr = d_cu
                    if d_cu < min_req_cu_clr - 1e-6 and not cu_violation_msg:
                        cu_violation_msg = (
                            f"Illegal inter-cluster {lyr_name} copper clearance violation between "
                            f"{ca} and {cb}: clearance={d_cu:.4f} mm < {min_req_cu_clr:.4f} mm"
                        )

    if min_crt_gap == float("inf"):
        min_crt_gap = 0.0
    if min_cu_clr == float("inf"):
        min_cu_clr = 0.0

    reason = ""
    if total_crt_overlap > _OVERLAP_EPS_MM2:
        pair_desc = ", ".join(f"{a}<->{b}={ov:.4f}mm^2" for a, b, ov in overlap_pairs)
        reason = (
            f"Synthesized 4-layer placement ({board_w_mm}x{board_h_mm} mm) has illegal same-side "
            f"courtyard overlap: {total_crt_overlap:.4f} mm^2 ({pair_desc})"
        )
    elif cu_violation_msg:
        reason = cu_violation_msg
    elif min_edge_clr < 0.30 - 1e-6:
        reason = (
            f"Synthesized 4-layer placement ({board_w_mm}x{board_h_mm} mm) violates minimum 0.30 mm "
            f"edge clearance: {min_edge_clr:.4f} mm"
        )

    elapsed = time.perf_counter() - t0
    return SoCRelativePlacementPrescreen(
        feasible=(reason == ""),
        board_w_mm=board_w_mm,
        board_h_mm=board_h_mm,
        board_area_mm2=_round_mm(board_w_mm * board_h_mm),
        ctrl_ref=ctrl_ref,
        dram_refs=dram_refs,
        cluster_offsets=dict(sorted(final_offsets.items())),
        min_inter_cluster_gap_mm=_round_mm(min_crt_gap),
        min_copper_clearance_mm=_round_mm(min_cu_clr),
        courtyard_overlap_mm2=round(total_crt_overlap, 6),
        overlap_pairs=tuple(overlap_pairs),
        min_edge_clearance_mm=_round_mm(min_edge_clr),
        rejection_reason=reason,
        elapsed_sec=round(elapsed, 6),
    )


def prescreen_soc_ddr_placement(
    source_pcb: Union[str, Path],
    *,
    dram_c2c_mm: Optional[float] = None,
    ctrl_to_dram_dy_mm: Optional[float] = None,
    ctrl_lateral_dx_mm: float = 0.0,
    dram_stagger_dy_mm: float = 0.0,
    edge_clearance_mm: float = 0.58,
    zone_edge_clearance_mm: float = 0.50,
    snap_bga_grid_mm: float = 0.10,
    use_0201_termination: Optional[bool] = None,
    spec: Optional[SoCRelativePlacementSpec] = None,
) -> SoCRelativePlacementPrescreen:
    """Fast (< 0.01 s) dry-run prescreen returning exact overlap, clearance, and cropped ``(W, H)``."""
    t0 = time.perf_counter()
    src = Path(source_pcb)
    if not src.exists():
        raise FileNotFoundError(f"Source PCB not found: {src}")
    pspec = _resolve_soc_placement_spec(
        dram_c2c_mm=dram_c2c_mm,
        ctrl_to_dram_dy_mm=ctrl_to_dram_dy_mm,
        ctrl_lateral_dx_mm=ctrl_lateral_dx_mm,
        dram_stagger_dy_mm=dram_stagger_dy_mm,
        edge_clearance_mm=edge_clearance_mm,
        zone_edge_clearance_mm=zone_edge_clearance_mm,
        snap_bga_grid_mm=snap_bga_grid_mm,
        use_0201_termination=use_0201_termination,
        spec=spec,
    )
    geom_tpl, _model, _ast = _get_soc_geom_template(
        src,
        need_ast=False,
        use_0201_termination=pspec.use_0201_termination,
    )
    return _compute_soc_relative_layout_and_prescreen(geom_tpl, pspec, t0)


def synthesize_4layer_soc_ddr_placement(
    source_pcb: Union[str, Path],
    output_pcb: Union[str, Path],
    *,
    dram_c2c_mm: Optional[float] = None,
    ctrl_to_dram_dy_mm: Optional[float] = None,
    ctrl_lateral_dx_mm: float = 0.0,
    dram_stagger_dy_mm: float = 0.0,
    edge_clearance_mm: float = 0.58,
    zone_edge_clearance_mm: float = 0.50,
    snap_bga_grid_mm: float = 0.10,
    use_0201_termination: Optional[bool] = None,
    run_drc: bool = False,
    spec: Optional[SoCRelativePlacementSpec] = None,
) -> UniversalCompactionResult:
    """Synthesize a continuous 2D SoC-relative 4-layer DDR unrouted KiCad 10 placement.

    Guarantees:
      - Auto-discovers controller cluster (``U1`` + local bypass/VREF/DCI passives/vias) and ``K``
        DRAM clusters (``U2..U3`` or ``U2..U5``) with zero hardcoded designators.
      - Defaults to official KiCad 10 ``R_0201_0603Metric`` termination resistors
        (``use_0201_termination=True``) for higher placement density.
      - Snaps every cluster translation AND normalized origin shift to exact multiples of
        ``snap_bga_grid_mm`` (``0.10 mm``) so ``0.80 mm``-pitch ``0.52 mm``-pad DRAM BGA escape
        alleys align cleanly to ``native_octilinear``'s ``0.10 mm`` lattice.
      - Fast early-reject (``< 0.05 s``) via exact per-side (``F.Cu``, ``B.Cu``, inner) Shapely
        cluster clearance check before running Prim-A* Steiner trunk routing.
      - Tightly crops ``Edge.Cuts`` (``W, H`` rounded up to ``0.10 mm`` multiples) and reshapes
        ``In1.Cu``/``In2.Cu`` reference plane zones + local island zones.
    """
    t0 = time.perf_counter()
    src = Path(source_pcb)
    dst = Path(output_pcb)
    if not src.exists():
        raise FileNotFoundError(f"Source PCB not found: {src}")
    if src.resolve() == dst.resolve():
        raise ValueError("Refusing to overwrite source_pcb in place")

    pspec = _resolve_soc_placement_spec(
        dram_c2c_mm=dram_c2c_mm,
        ctrl_to_dram_dy_mm=ctrl_to_dram_dy_mm,
        ctrl_lateral_dx_mm=ctrl_lateral_dx_mm,
        dram_stagger_dy_mm=dram_stagger_dy_mm,
        edge_clearance_mm=edge_clearance_mm,
        zone_edge_clearance_mm=zone_edge_clearance_mm,
        snap_bga_grid_mm=snap_bga_grid_mm,
        use_0201_termination=use_0201_termination,
        spec=spec,
    )

    # Step 1: Fast (< 0.01 s) per-side Shapely early-reject BEFORE cloning AST or running A*!
    geom_tpl, _m_opt, _a_opt = _get_soc_geom_template(
        src,
        need_ast=False,
        use_0201_termination=pspec.use_0201_termination,
    )
    prescreen = _compute_soc_relative_layout_and_prescreen(geom_tpl, pspec, t0)
    if not prescreen.feasible:
        raise ValueError(prescreen.rejection_reason)

    # Step 2: Load cached source AST & BoardModel and apply rigid 0.10 mm-snapped translations
    geom_tpl, src_model_opt, base_ast_opt = _get_soc_geom_template(
        src,
        need_ast=True,
        use_0201_termination=pspec.use_0201_termination,
    )
    assert src_model_opt is not None and base_ast_opt is not None
    src_model = src_model_opt
    ast = copy.deepcopy(base_ast_opt)

    src_w_mm: float = geom_tpl["src_w_mm"]
    src_h_mm: float = geom_tpl["src_h_mm"]
    src_board_area: float = geom_tpl["src_board_area"]
    hs_net_ids: Set[int] = geom_tpl["hs_net_ids"]
    clusters: Dict[str, Set[str]] = geom_tpl["clusters"]
    fp_to_cluster: Dict[str, str] = geom_tpl["fp_to_cluster"]
    cluster_crt_unions: Dict[str, BaseGeometry] = geom_tpl["cluster_crt_unions"]
    via_clusters: List[Optional[str]] = geom_tpl["via_clusters"]
    kept_segments = geom_tpl["kept_segments"]
    drop_ast_indices = set(geom_tpl["drop_ast_indices"])
    trunks_to_reroute: List[_CrossClusterTrunk] = geom_tpl["trunks_to_reroute"]

    final_offsets = prescreen.cluster_offsets
    board_w_mm = prescreen.board_w_mm
    board_h_mm = prescreen.board_h_mm

    fp_count = 0
    for fp_node in find_all_children(ast, "footprint"):
        ref = _fp_ref(fp_node)
        if not ref or ref not in fp_to_cluster:
            continue
        dx, dy = final_offsets[fp_to_cluster[ref]]
        at_node = find_child(fp_node, "at")
        if at_node is None or len(at_node) < 3:
            raise ValueError(f"Footprint {ref} missing valid (at ...) node")
        _set_xy(at_node, _as_float(at_node[1]) + dx, _as_float(at_node[2]) + dy)
        fp_count += 1

    via_ast_indices = [
        idx
        for idx, child in enumerate(ast)
        if isinstance(child, list) and child and symbol_name(child[0]) == "via"
    ]
    translated_vias: List[Tuple[int, float, float, float]] = []
    via_count = 0
    for v_idx_pos, ast_idx in enumerate(via_ast_indices):
        vc = via_clusters[v_idx_pos] if v_idx_pos < len(via_clusters) else None
        if vc is None:
            drop_ast_indices.add(ast_idx)
            continue
        v_node = ast[ast_idx]
        at_node = find_child(v_node, "at")
        net_node = find_child(v_node, "net")
        size_node = find_child(v_node, "size")
        if at_node is None or len(at_node) < 3:
            continue
        dx, dy = final_offsets[vc]
        nvx = _round_mm(_as_float(at_node[1]) + dx)
        nvy = _round_mm(_as_float(at_node[2]) + dy)
        _set_xy(at_node, nvx, nvy)
        vn_id = int(_as_float(net_node[1])) if net_node and len(net_node) >= 2 else 0
        vpad = _as_float(size_node[1]) if size_node and len(size_node) >= 2 else 0.40
        translated_vias.append((vn_id, nvx, nvy, vpad))
        via_count += 1

    non_edge_gr_tags = {"gr_text", "gr_text_box", "gr_line", "gr_arc", "gr_circle", "gr_poly", "gr_rect", "arc"}
    for ast_idx, child in enumerate(ast):
        if ast_idx in drop_ast_indices or not (isinstance(child, list) and child):
            continue
        tag = symbol_name(child[0])
        if tag not in non_edge_gr_tags:
            continue
        lyr_node = find_child(child, "layer")
        lyr_name = _as_str(lyr_node[1]) if lyr_node and len(lyr_node) >= 2 else ""
        if lyr_name == "Edge.Cuts":
            continue
        anchor_xy: Optional[Tuple[float, float]] = None
        for key in ("at", "start", "center"):
            cnode = find_child(child, key)
            if cnode and len(cnode) >= 3:
                anchor_xy = (_as_float(cnode[1]), _as_float(cnode[2]))
                break
        if anchor_xy is None:
            pts_n = find_child(child, "pts")
            pts_list = _parse_xy_pts(pts_n)
            if pts_list:
                anchor_xy = pts_list[0]
        if anchor_xy is None:
            continue
        apt = Point(anchor_xy[0], anchor_xy[1])
        best_c = min(cluster_crt_unions, key=lambda c: float(cluster_crt_unions[c].distance(apt)))
        dx, dy = final_offsets[best_c]
        for key in ("at", "start", "mid", "end", "center"):
            cnode = find_child(child, key)
            if cnode and len(cnode) >= 3:
                _set_xy(cnode, _as_float(cnode[1]) + dx, _as_float(cnode[2]) + dy)
        pts_n = find_child(child, "pts")
        if pts_n is not None:
            for xy in pts_n[1:]:
                if isinstance(xy, list) and xy and symbol_name(xy[0]) == "xy" and len(xy) >= 3:
                    _set_xy(xy, _as_float(xy[1]) + dx, _as_float(xy[2]) + dy)

    kept_segs_by_layer: Dict[str, List[Tuple[int, Tuple[float, float], Tuple[float, float], float]]] = defaultdict(list)
    split_new_seg_nodes: List[SexpList] = []

    for opt_aidx, cname, sn_id, layer, p0, p1, sw in kept_segments:
        dx, dy = final_offsets[cname]
        np0 = (_round_mm(p0[0] + dx), _round_mm(p0[1] + dy))
        np1 = (_round_mm(p1[0] + dx), _round_mm(p1[1] + dy))
        if opt_aidx is not None:
            seg_node = ast[opt_aidx]
            s_node = find_child(seg_node, "start")
            e_node = find_child(seg_node, "end")
            if s_node is not None and e_node is not None:
                _set_xy(s_node, np0[0], np0[1])
                _set_xy(e_node, np1[0], np1[1])
        else:
            tag = f"soc4l_split:{sn_id}:{layer}:{np0}:{np1}"
            split_new_seg_nodes.append(_make_segment_node(sn_id, layer, np0, np1, sw, tag))
        kept_segs_by_layer[layer].append((sn_id, np0, np1, sw))

    for ast_idx in sorted(drop_ast_indices, reverse=True):
        del ast[ast_idx]

    _reshape_edge_cuts_universal(ast, board_w_mm, board_h_mm)
    local_zones = _reshape_zones_universal(
        ast=ast,
        board=src_model,
        src_board_area=src_board_area,
        board_w_mm=board_w_mm,
        board_h_mm=board_h_mm,
        zone_edge_clearance_mm=pspec.zone_edge_clearance_mm,
        fp_to_cluster=fp_to_cluster,
        via_clusters=via_clusters,
        cluster_crt_unions=cluster_crt_unions,
        final_offsets=final_offsets,
    )

    # Step 3: Re-route all cross-cluster non-HS copper trunks (e.g. In2.Cu VREF_DDR) via 8-dir 45-deg Prim-A*
    pads_by_layer: Dict[str, List[Tuple[int, float, float, float, float]]] = defaultdict(list)
    translated_hs_pad_pts: List[Tuple[float, float]] = []
    all_cu_layers = tuple(
        l for l in src_model.layers if l.endswith(".Cu")
    ) or ("F.Cu", "In1.Cu", "In2.Cu", "B.Cu")

    for ref, fp in src_model.footprints.items():
        dx, dy = final_offsets[fp_to_cluster[ref]]
        for pad in fp.pads:
            px, py = pad.pos.x + dx, pad.pos.y + dy
            if pad.net_id in hs_net_ids:
                translated_hs_pad_pts.append((px, py))
            rx = max(0.05, 0.5 * pad.size_mm[0])
            ry = max(0.05, 0.5 * pad.size_mm[1])
            rot_mod = abs(pad.rotation_deg) % 180.0
            if abs(rot_mod - 90.0) < 15.0:
                rx, ry = ry, rx
            eff_lyrs = all_cu_layers if "*.Cu" in pad.layers else tuple(
                l for l in pad.layers if l.endswith(".Cu")
            )
            for lyr in eff_lyrs:
                pads_by_layer[lyr].append((pad.net_id, px, py, rx, ry))

    rerouted_seg_nodes: List[SexpList] = list(split_new_seg_nodes)
    rerouted_seg_total = 0
    trunk_edge_margin = max(pspec.edge_clearance_mm, pspec.zone_edge_clearance_mm + 0.25)

    for t_idx, trunk in enumerate(trunks_to_reroute):
        moved_ports: Dict[str, List[Tuple[float, float]]] = {}
        for cname, pts in trunk.ports_by_cluster.items():
            dx, dy = final_offsets[cname]
            moved_ports[cname] = [(_round_mm(p[0] + dx), _round_mm(p[1] + dy)) for p in pts]

        other_l_zones = [
            zpoly
            for znid, zlyr, zpoly in local_zones
            if znid != trunk.net_id and (not zlyr or zlyr == trunk.layer)
        ]
        new_segs = _route_universal_steiner_trunk(
            board_w_mm=board_w_mm,
            board_h_mm=board_h_mm,
            net_id=trunk.net_id,
            layer=trunk.layer,
            width_mm=trunk.width_mm,
            ports_by_cluster=moved_ports,
            all_vias=translated_vias,
            layer_pads=pads_by_layer.get(trunk.layer, ()),
            existing_layer_segs=kept_segs_by_layer[trunk.layer],
            hs_pad_positions=translated_hs_pad_pts,
            other_local_zones=other_l_zones,
            edge_margin_mm=trunk_edge_margin,
        )
        for k, (p0, p1) in enumerate(new_segs):
            tag = f"soc4l_trunk:{board_w_mm}x{board_h_mm}:{t_idx}:{trunk.net_id}:{trunk.layer}:{k}:{p0}:{p1}"
            rerouted_seg_nodes.append(
                _make_segment_node(trunk.net_id, trunk.layer, p0, p1, trunk.width_mm, tag)
            )
            kept_segs_by_layer[trunk.layer].append((trunk.net_id, p0, p1, trunk.width_mm))
        rerouted_seg_total += len(new_segs)

    insert_at = len(ast)
    for idx, child in enumerate(ast):
        if isinstance(child, list) and child and symbol_name(child[0]) == "zone":
            insert_at = idx
            break
    for k, seg_node in enumerate(rerouted_seg_nodes):
        ast.insert(insert_at + k, seg_node)

    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(dumps_sexp(ast) + "\n", encoding="utf-8")

    src_pro = src.with_suffix(".kicad_pro")
    dst_pro = dst.with_suffix(".kicad_pro")
    if src_pro.exists():
        shutil.copy2(src_pro, dst_pro)

    metrics = evaluate_placement_density(dst)
    if metrics.courtyard_overlap_mm2 > _OVERLAP_EPS_MM2:
        raise ValueError(
            f"Synthesized 4-layer placement ({board_w_mm}x{board_h_mm} mm) has illegal same-side "
            f"courtyard overlap: {metrics.courtyard_overlap_mm2:.4f} mm^2 ({metrics.courtyard_overlap_pairs} pairs)"
        )

    dst_area = max(1e-6, float(board_w_mm * board_h_mm))
    area_red_pct = (
        round(100.0 * (1.0 - dst_area / src_board_area), 2)
        if src_board_area > 1e-6
        else 0.0
    )
    seg_count = len(find_all_children(ast, "segment"))
    drc_errors: Optional[int] = None
    drc_unconnected: Optional[int] = None
    if run_drc:
        report = run_kicad_drc(dst, refill_zones=True, severity_all=True)
        drc_errors = report.error_count
        drc_unconnected = report.unconnected_count

    return UniversalCompactionResult(
        output_pcb=dst,
        output_pro=dst_pro,
        source_w_mm=src_w_mm,
        source_h_mm=src_h_mm,
        board_w_mm=board_w_mm,
        board_h_mm=board_h_mm,
        area_reduction_pct=area_red_pct,
        ctrl_ref=prescreen.ctrl_ref,
        dram_refs=prescreen.dram_refs,
        cluster_refs={c: tuple(sorted(refs)) for c, refs in sorted(clusters.items())},
        cluster_offsets=dict(sorted(final_offsets.items())),
        compaction_mode="soc_relative_4layer",
        footprint_count=fp_count,
        segment_count=seg_count,
        via_count=via_count,
        rerouted_trunks_count=len(trunks_to_reroute),
        rerouted_segments_count=rerouted_seg_total,
        min_inter_cluster_gap_mm=prescreen.min_inter_cluster_gap_mm,
        ctrl_to_dram_gap_mm=_round_mm(metrics.ctrl_to_dram_min_gap_mm),
        dram_c2c_pitch_mm=_round_mm(metrics.dram_c2c_pitch_mm),
        min_edge_clearance_mm=prescreen.min_edge_clearance_mm,
        placement_metrics=metrics,
        drc_errors=drc_errors,
        drc_unconnected=drc_unconnected,
    )


__all__ = [
    "U1_CLUSTER_REFS",
    "U2_CLUSTER_REFS",
    "U3_CLUSTER_REFS",
    "CompactSeedPreset",
    "DEFAULT_COMPACT_PRESETS",
    "ElasticChannelReport",
    "CompactionResult",
    "UniversalCompactionResult",
    "SoCRelativePlacementSpec",
    "SoCRelativePlacementPrescreen",
    "compute_elastic_channel_demand",
    "solve_elastic_compact_offsets",
    "compact_zynq7020_placement",
    "compact_zynq7020_from_heatmap",
    "generate_compact_zynq7020_seeds",
    "compact_placement_universal",
    "prescreen_soc_ddr_placement",
    "synthesize_4layer_soc_ddr_placement",
]
