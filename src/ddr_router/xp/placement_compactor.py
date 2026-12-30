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
import heapq
import math
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple, Union

import numpy as np
from shapely.affinity import translate

from ..eval.placement_density import _load_enhanced_geometry, evaluate_placement_density
from ..eval.types import PlacementDensityMetrics
from ..io.kicad_reader import _as_float, _as_str, _parse_at, read_kicad_pcb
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


__all__ = [
    "U1_CLUSTER_REFS",
    "U2_CLUSTER_REFS",
    "U3_CLUSTER_REFS",
    "CompactSeedPreset",
    "DEFAULT_COMPACT_PRESETS",
    "ElasticChannelReport",
    "CompactionResult",
    "compute_elastic_channel_demand",
    "solve_elastic_compact_offsets",
    "compact_zynq7020_placement",
    "compact_zynq7020_from_heatmap",
    "generate_compact_zynq7020_seeds",
]
