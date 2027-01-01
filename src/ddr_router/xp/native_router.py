"""Python wrapper for the C++17 octilinear corridor and rip-up router."""

from __future__ import annotations

import math
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Set, Tuple

from ..config.presets import build_preset_config
from ..io.kicad_reader import _classify_jedec_stem, _strip_net_hierarchy_and_prefix
from ..model.board import BoardModel
from ..model.geometry import Point2D, TraceSegment, Via
from ..model.netlist import SignalClass
from ..topology.base import resolve_dram_order, resolve_source_ref
from .window import clip_line, routing_window
from .types import OrderedEscapeResult, SketchPlan, XPConfig, count_non_obtuse_bends

_CPP_SOURCE = Path(__file__).resolve().parent / "native_octilinear.cpp"
_ALL_CU_ORDER = ("F.Cu", "In1.Cu", "In2.Cu", "In3.Cu", "In4.Cu", "In5.Cu", "In6.Cu", "B.Cu")
_CU_SORT_RANK = {lyr: idx for idx, lyr in enumerate(_ALL_CU_ORDER)}
_LAYER_NAMES = ("F.Cu", "B.Cu")
_LAYER_TO_IDX = {"F.Cu": 0, "B.Cu": 1}


def _resolve_signal_layers(
    board: BoardModel,
    signal_layers: Optional[Sequence[str]] = None,
) -> Tuple[str, ...]:
    """Resolve ordered signal layers (`F.Cu`, `In*.Cu`, `B.Cu`) for 2/4/6/8-layer stackups."""
    if signal_layers:
        dedup: List[str] = []
        for lyr in signal_layers:
            if lyr and lyr not in dedup:
                dedup.append(str(lyr))
        if len(dedup) >= 2:
            return tuple(dedup)

    detected = [
        name
        for name, linfo in board.layers.items()
        if linfo.layer_type == "signal" and (name in _CU_SORT_RANK or name.endswith(".Cu"))
    ]
    if len(detected) >= 2:
        detected.sort(key=lambda nm: (_CU_SORT_RANK.get(nm, 50), board.layers[nm].layer_id))
        return tuple(detected)
    return _LAYER_NAMES


def _resolve_ordered_copper_layers(
    board: BoardModel,
    sig_layers: Sequence[str],
) -> Tuple[str, ...]:
    """Return all copper layers present on ``board`` in physical top-to-bottom stackup order."""
    present = [
        name
        for name in board.layers
        if name in _CU_SORT_RANK or name.endswith(".Cu")
    ]
    if present:
        present.sort(key=lambda nm: (_CU_SORT_RANK.get(nm, 50), board.layers[nm].layer_id))
        return tuple(present)
    if tuple(sig_layers) == _LAYER_NAMES:
        return ("F.Cu", "In1.Cu", "In2.Cu", "B.Cu")
    return tuple(sorted(set(sig_layers), key=lambda nm: _CU_SORT_RANK.get(nm, 50)))


@dataclass
class NativeRouteResult:
    """Outcome returned by ``route_with_native_octilinear``."""

    success: bool
    topology_mode: str
    segments: List[TraceSegment] = field(default_factory=list)
    vias: List[Via] = field(default_factory=list)
    routed_net_ids: Set[int] = field(default_factory=set)
    unrouted_net_ids: Set[int] = field(default_factory=set)
    locked_net_ids: Set[int] = field(default_factory=set)
    via_count: int = 0
    conflict_count: int = 0
    non_obtuse_bend_count: int = 0
    total_bend_count: int = 0
    elapsed_sec: float = 0.0
    exe_path: Optional[Path] = None
    returncode: int = -1
    stderr_tail: str = ""
    diagnostics: Dict[str, object] = field(default_factory=dict)


def ensure_native_octilinear_binary(
    *,
    force_rebuild: bool = False,
    build_dir: Optional[Path] = None,
) -> Path:
    """Build the native router once per compiler, platform and source revision."""
    from .native_build import build_native

    return build_native(_CPP_SOURCE, force_rebuild=force_rebuild, build_dir=build_dir)

def _discover_ddr_net_ids(board: BoardModel) -> List[int]:
    """Return sorted HS DDR net IDs across arbitrary net naming and 1..N DRAM buses."""
    ids = set(board.ddr_groups.all_ddr_net_ids)
    if board.ddr_groups.explicit_source:
        return sorted(ids)
    for nid, ninfo in board.nets.items():
        if nid <= 0 or nid in ids:
            continue
        leaf, stem = _strip_net_hierarchy_and_prefix(ninfo.name or "")
        if _classify_jedec_stem(leaf, stem) is not None:
            ids.add(nid)
    return sorted(ids)


def _native_name(board: BoardModel, nid: int) -> str:
    """Keep the whitespace-delimited native format unambiguous for any KiCad net."""
    name = board.nets[nid].name
    return f"@id{nid}" if name.startswith("@id") or any(c.isspace() for c in name) else name


def _native_flags(board: BoardModel, nid: int) -> Tuple[bool, bool]:
    signal = board.ddr_groups.get(nid).signal_class
    if signal.is_ddr_high_speed:
        return signal.is_differential, signal in (SignalClass.DDR_DQ, SignalClass.DDR_DM, SignalClass.DDR_DQS)
    name = board.nets[nid].name
    return _is_pair_net(name), _is_data_net(name)


def _is_pair_net(name: str) -> bool:
    leaf, stem = _strip_net_hierarchy_and_prefix(name)
    jedec = _classify_jedec_stem(leaf, stem)
    if jedec is not None:
        return jedec[0] in (SignalClass.DDR_CK, SignalClass.DDR_DQS)
    su = stem.upper()
    return ("DQS" in su) or su.startswith(("CK_", "CLK_", "CK+", "CK-", "CLK+", "CLK-"))


def _is_data_net(name: str) -> bool:
    leaf, stem = _strip_net_hierarchy_and_prefix(name)
    jedec = _classify_jedec_stem(leaf, stem)
    if jedec is not None:
        return jedec[0] in (SignalClass.DDR_DQ, SignalClass.DDR_DM, SignalClass.DDR_DQS)
    su = stem.upper()
    return ("DQ" in su) or ("DM" in su)


def _estimate_ic_pitch_mm(board: BoardModel, ref: str) -> float:
    """Estimate pad lattice pitch (mm) for BGA or multi-pin IC footprint ``ref``."""
    if ref in board.bgas:
        return float(board.bgas[ref].pitch_mm)
    fp = board.footprints.get(ref)
    if fp is None or len(fp.pads) < 4:
        return 0.80
    pts = [(p.pos.x, p.pos.y) for p in fp.pads]
    nn_dists: List[float] = []
    for i, (xi, yi) in enumerate(pts):
        best = 1e9
        for j, (xj, yj) in enumerate(pts):
            if i == j:
                continue
            d = math.hypot(xi - xj, yi - yj)
            if d > 0.20 and d < best:
                best = d
        if best < 1e8:
            nn_dists.append(best)
    if not nn_dists:
        return 0.80
    nn_dists.sort()
    med = nn_dists[len(nn_dists) // 2]
    return max(0.40, min(1.27, float(med)))


def _compute_bga_neck_boxes(
    board: BoardModel,
    *,
    open_r2: int = 6,
    neck_collar_scale: float = 1.0,
) -> Dict[str, Tuple[float, float, float, float]]:
    """Compute per-BGA neckdown bounding boxes (world mm) scaled from ``bga_pitch_mm``.

    Full-matrix controller / large BGAs (``ref == ctrl_ref`` or ``>= 144`` balls) use
    ``1.44 * bga_pitch_mm`` (~1.4 pitches) to escape multi-ring escape peripherals, while
    compact split-wing DRAM BGAs (``< 144`` balls) use ``1.125 * bga_pitch_mm`` so neckdown
    collars do not encroach into adjacent open-board routing channels.
    """
    ctrl_ref = resolve_source_ref(board)
    dram_set = set(resolve_dram_order(board))
    collar = 0.0 if open_r2 <= 6 else min(1.2, 0.10 * (open_r2 - 6))
    collar_scale = float(neck_collar_scale)
    boxes: Dict[str, Tuple[float, float, float, float]] = {}
    for ref, fp in board.footprints.items():
        if ref not in board.bgas and ref != ctrl_ref and ref not in dram_set and len(fp.pads) < 48:
            continue
        xs = [p.pos.x for p in fp.pads]
        ys = [p.pos.y for p in fp.pads]
        if not xs:
            continue
        bga_pitch_mm = _estimate_ic_pitch_mm(board, ref)
        is_large_ctrl = (ref == ctrl_ref) or (len(fp.pads) >= 144)
        pitch_mult = 1.4375 if is_large_ctrl else 1.125
        pad_margin = (pitch_mult * bga_pitch_mm + (collar if is_large_ctrl else 0.75 * collar)) * collar_scale
        boxes[ref] = (
            min(xs) - pad_margin,
            min(ys) - pad_margin,
            max(xs) + pad_margin,
            max(ys) + pad_margin,
        )
    return boxes


def _point_in_any_box(x: float, y: float, boxes: Sequence[Tuple[float, float, float, float]]) -> bool:
    return any(x0 <= x <= x1 and y0 <= y <= y1 for x0, y0, x1, y1 in boxes)


def _point_in_box(x: float, y: float, box: Optional[Tuple[float, float, float, float]]) -> bool:
    return box is not None and box[0] <= x <= box[2] and box[1] <= y <= box[3]


def _order_net_pins(
    board: BoardModel,
    net_id: int,
    topology_mode: str,
    *,
    origin_xy: Tuple[float, float] = (0.0, 0.0),
    ctrl_ref: Optional[str] = None,
    dram_order: Optional[Sequence[str]] = None,
    layer_to_idx: Optional[Mapping[str, int]] = None,
) -> List[Tuple[int, int, int]]:
    """Order pads as local (x_grid, y_grid, layer_idx): ctrl first, 2D-ordered DRAMs, passive tail last."""
    lmap = layer_to_idx if layer_to_idx is not None else _LAYER_TO_IDX
    ox, oy = origin_xy
    src_ref = ctrl_ref if ctrl_ref is not None else resolve_source_ref(board)
    drams = list(dram_order) if dram_order is not None else resolve_dram_order(board)
    dram_rank = {r: idx for idx, r in enumerate(drams)}

    pads = list(board.get_pads_by_net(net_id))
    ctrl_pads = [p for p in pads if p.footprint_ref == src_ref]
    dram_pads = sorted(
        (p for p in pads if p.footprint_ref in dram_rank),
        key=lambda p: (dram_rank[p.footprint_ref], p.number),
    )
    extra_bga_pads = [
        p
        for p in pads
        if p.footprint_ref != src_ref
        and p.footprint_ref not in dram_rank
        and p.footprint_ref in board.bgas
    ]
    if extra_bga_pads:
        anchor = (
            dram_pads[-1].pos
            if dram_pads
            else (ctrl_pads[0].pos if ctrl_pads else Point2D(0.0, 0.0))
        )
        while extra_bga_pads:
            nxt = min(extra_bga_pads, key=lambda p: (round(anchor.distance_to(p.pos), 4), p.footprint_ref))
            dram_pads.append(nxt)
            extra_bga_pads.remove(nxt)
            anchor = nxt.pos

    ic_refs = {src_ref} | set(dram_rank.keys()) | set(board.bgas.keys())
    tail_anchor = (
        dram_pads[-1].pos
        if dram_pads
        else (ctrl_pads[0].pos if ctrl_pads else Point2D(0.0, 0.0))
    )
    other_pads = sorted(
        (p for p in pads if p.footprint_ref not in ic_refs),
        key=lambda p: (round(p.pos.distance_to(tail_anchor), 4), p.footprint_ref, p.number),
    )
    ordered = ctrl_pads + dram_pads + other_pads
    if not ordered:
        ordered = pads
    out: List[Tuple[int, int, int]] = []
    for p in ordered:
        fp_layer = board.footprints[p.footprint_ref].layer if p.footprint_ref in board.footprints else "F.Cu"
        if fp_layer in lmap:
            li = lmap[fp_layer]
        elif "B.Cu" in p.layers and "F.Cu" not in p.layers and "B.Cu" in lmap:
            li = lmap["B.Cu"]
        else:
            li = lmap.get("F.Cu", 0)
        out.append((int(round((p.pos.x - ox) * 10.0)), int(round((p.pos.y - oy) * 10.0)), li))
    return out


def _extract_sketch_guidance(
    board: BoardModel,
    sketch_plan: Optional[SketchPlan],
    topology_mode: str,
    ddr_net_ids: Sequence[int],
    *,
    origin_xy: Tuple[float, float] = (0.0, 0.0),
    layer_to_idx: Optional[Mapping[str, int]] = None,
    hub_normal_offset_ratio: float = 0.50,
    corridor_penalty_scale: float = 1.0,
) -> Tuple[List[Tuple[str, int, int, int, int, int, int]], List[Tuple[str, int, int, int]]]:
    """Convert SketchPlan corridors and 2D-vector Steiner hubs into soft native-router hints."""
    lmap = layer_to_idx if layer_to_idx is not None else _LAYER_TO_IDX
    corridors: List[Tuple[str, int, int, int, int, int, int]] = []
    hubs: List[Tuple[str, int, int, int]] = []
    eff_corr_pen = max(0, int(round(18.0 * float(corridor_penalty_scale))))
    hub_ratio = float(hub_normal_offset_ratio)
    ratio_scale = hub_ratio / 0.50

    minx, miny, maxx, maxy = board.outline.bounds
    ox, oy = origin_xy
    w_g, h_g = int(round((maxx - minx) * 10.0)), int(round((maxy - miny) * 10.0))

    ctrl_ref = resolve_source_ref(board)
    dram_refs = [r for r in resolve_dram_order(board) if r in board.footprints]

    def _local_ic_center(ref: str) -> Tuple[float, float]:
        pt = board.bgas[ref].center if ref in board.bgas else board.footprints[ref].pos
        return (pt.x - ox, pt.y - oy)

    # Compute 2D DRAM chain tangent \hat{t} and DRAM->controller normal \hat{n}
    tx, ty = 1.0, 0.0
    nx, ny = 0.0, 1.0
    ctrl_lx, ctrl_ly = (
        _local_ic_center(ctrl_ref)
        if ctrl_ref in board.footprints
        else (0.5 * (maxx - minx), 0.7 * (maxy - miny))
    )
    dram_lpts = [_local_ic_center(r) for r in dram_refs]
    if dram_lpts:
        dram_cx = sum(p[0] for p in dram_lpts) / len(dram_lpts)
        dram_cy = sum(p[1] for p in dram_lpts) / len(dram_lpts)
        vcx, vcy = ctrl_lx - dram_cx, ctrl_ly - dram_cy
        vc_len = math.hypot(vcx, vcy)
        if len(dram_lpts) >= 2:
            dx_d = dram_lpts[-1][0] - dram_lpts[0][0]
            dy_d = dram_lpts[-1][1] - dram_lpts[0][1]
            d_span = math.hypot(dx_d, dy_d)
            if d_span > 1e-4:
                tx, ty = dx_d / d_span, dy_d / d_span
                nx, ny = -ty, tx
                if nx * vcx + ny * vcy < 0.0:
                    nx, ny = -nx, -ny
            elif vc_len > 1e-4:
                nx, ny = vcx / vc_len, vcy / vc_len
                tx, ty = -ny, nx
        elif vc_len > 1e-4:
            nx, ny = vcx / vc_len, vcy / vc_len
            tx, ty = -ny, nx

    sketch_hub_pts: List[Tuple[int, int, int]] = []
    if sketch_plan is not None:
        for corr in sketch_plan.corridors:
            pts = getattr(corr, "centerline", None) or getattr(corr, "spine", None)
            if not pts:
                continue
            xs = [pt.x - ox for pt in pts]
            ys = [pt.y - oy for pt in pts]
            pad = max(1.8, 0.5 * corr.required_width_mm + 1.0)
            x0 = max(12, int(round((min(xs) - pad) * 10.0)))
            y0 = max(12, int(round((min(ys) - pad) * 10.0)))
            x1 = min(w_g - 12, int(round((max(xs) + pad) * 10.0)))
            y1 = min(h_g - 12, int(round((max(ys) + pad) * 10.0)))
            lpref = lmap.get(corr.layer, -1)
            corr_nids: List[int] = []
            if hasattr(corr, "members") and corr.members:
                for m in corr.members:
                    corr_nids.extend(m.net_ids)
            elif hasattr(corr, "net_ids"):
                corr_nids.extend(corr.net_ids)
            for nid in corr_nids:
                if nid in board.nets and nid in ddr_net_ids:
                    nname = _native_name(board, nid)
                    corridors.append((nname, x0, y0, x1, y1, lpref, eff_corr_pen))
            jp = getattr(corr, "junction_point", None)
            branch_role = str(getattr(corr, "branch_role", ""))
            # Skip vtt_tail dummy junction points (fixes #277 bogus extra hub)
            if jp is not None and branch_role != "vtt_tail":
                sketch_hub_pts.append(
                    (int(round((jp.x - ox) * 10.0)), int(round((jp.y - oy) * 10.0)), max(0, lpref))
                )

    # Extract 2D-vector Steiner hubs for t_topology (M0, M_L, M_R), star (H), or multidrop (CK spine)
    if topology_mode in ("t_topology", "star", "multidrop"):
        hub_pts: List[Tuple[int, int, int]] = []
        seen_h: Set[Tuple[int, int]] = set()
        for hx, hy, hz in sketch_hub_pts:
            if (hx, hy) not in seen_h:
                seen_h.add((hx, hy))
                hub_pts.append((hx, hy, hz))
        if not hub_pts and len(dram_lpts) >= 2:
            mid_x = 0.5 * (dram_lpts[0][0] + dram_lpts[-1][0])
            mid_y = 0.5 * (dram_lpts[0][1] + dram_lpts[-1][1])
            gap_proj = max(4.0, (ctrl_lx - mid_x) * nx + (ctrl_ly - mid_y) * ny)

            def _clamp_hub_grid(px_mm: float, py_mm: float, z_idx: int = 1) -> Tuple[int, int, int]:
                gx = max(14, min(w_g - 14, int(round(px_mm * 10.0))))
                gy = max(14, min(h_g - 14, int(round(py_mm * 10.0))))
                return (gx, gy, z_idx)

            if topology_mode == "t_topology":
                # Place balanced T-hubs along -\hat{n} (DRAM ACC far side, clear of ctrl<->DRAM In2.Cu slots)
                min_m0 = 3.5 if abs(hub_ratio - 0.50) <= 1e-6 else 2.0
                d_m0 = max(min_m0, min(14.5, hub_ratio * gap_proj))
                hub_pts.append(_clamp_hub_grid(mid_x - nx * d_m0, mid_y - ny * d_m0, 1))
                if len(dram_lpts) >= 4:
                    min_leaf = 2.8 if abs(hub_ratio - 0.50) <= 1e-6 else 1.8
                    d_leaf = max(min_leaf, min(11.0, (0.38 * ratio_scale) * gap_proj))
                    ml_x = 0.5 * (dram_lpts[0][0] + dram_lpts[1][0]) - nx * d_leaf
                    ml_y = 0.5 * (dram_lpts[0][1] + dram_lpts[1][1]) - ny * d_leaf
                    mr_x = 0.5 * (dram_lpts[2][0] + dram_lpts[3][0]) - nx * d_leaf
                    mr_y = 0.5 * (dram_lpts[2][1] + dram_lpts[3][1]) - ny * d_leaf
                    hub_pts.append(_clamp_hub_grid(ml_x, ml_y, 1))
                    hub_pts.append(_clamp_hub_grid(mr_x, mr_y, 1))
            elif topology_mode == "star":
                star_r = 0.42 if abs(hub_ratio - 0.50) <= 1e-6 else max(0.20, min(0.80, 0.42 * ratio_scale))
                hx_mm = mid_x + star_r * (ctrl_lx - mid_x)
                hy_mm = mid_y + star_r * (ctrl_ly - mid_y)
                hub_pts.append(_clamp_hub_grid(hx_mm, hy_mm, 1))
            elif topology_mode == "multidrop":
                ck_pts: List[Tuple[float, float]] = []
                for cp in board.ddr_groups.clock_pairs:
                    for ck_nid in (cp.pos_net_id, cp.neg_net_id):
                        for p in board.get_pads_by_net(ck_nid):
                            if p.footprint_ref == ctrl_ref:
                                ck_pts.append((p.pos.x - ox, p.pos.y - oy))
                if ck_pts:
                    ck_cx = sum(pt[0] for pt in ck_pts) / len(ck_pts)
                    ck_cy = sum(pt[1] for pt in ck_pts) / len(ck_pts)
                else:
                    ck_cx, ck_cy = mid_x, mid_y
                d_span = math.hypot(
                    dram_lpts[-1][0] - dram_lpts[0][0],
                    dram_lpts[-1][1] - dram_lpts[0][1],
                )
                s_ck = (ck_cx - dram_lpts[0][0]) * tx + (ck_cy - dram_lpts[0][1]) * ty
                s_ck = max(0.0, min(d_span, s_ck))
                proj_x = dram_lpts[0][0] + s_ck * tx
                proj_y = dram_lpts[0][1] + s_ck * ty
                md_r = 0.35 if abs(hub_ratio - 0.50) <= 1e-6 else max(0.18, min(0.75, 0.35 * ratio_scale))
                d_sp = max(2.5, md_r * max(4.0, (ctrl_lx - proj_x) * nx + (ctrl_ly - proj_y) * ny))
                hub_pts.append(_clamp_hub_grid(proj_x + nx * d_sp, proj_y + ny * d_sp, 1))

        acc_nids = [nid for nid in ddr_net_ids if not _native_flags(board, nid)[1]]
        n_acc = max(1, len(acc_nids))
        used_hub_cells: Set[Tuple[int, int, int]] = set()
        for k_idx, nid in enumerate(acc_nids):
            nname = _native_name(board, nid)
            # Stagger each net cleanly along the 2D DRAM chain axis \hat{t} at 0.30 mm pitch
            off_s = (k_idx - 0.5 * (n_acc - 1)) * 3.0
            for hx, hy, hz in hub_pts:
                shx = max(14, min(w_g - 14, int(round(hx + off_s * tx))))
                shy = max(14, min(h_g - 14, int(round(hy + off_s * ty))))
                if (shx, shy, hz) in used_hub_cells:
                    for nud in range(1, 30):
                        cx_n = max(14, min(w_g - 14, int(round(shx + nud * nx))))
                        cy_n = max(14, min(h_g - 14, int(round(shy + nud * ny))))
                        if (cx_n, cy_n, hz) not in used_hub_cells:
                            shx, shy = cx_n, cy_n
                            break
                used_hub_cells.add((shx, shy, hz))
                hubs.append((nname, shx, shy, hz))

    return corridors, hubs


def _extract_plane_void_penalties(
    board: BoardModel,
    *,
    signal_layers: Optional[Sequence[str]] = None,
    penalty: int = 40,
    seg_clearance_mm: float = 0.30,
    origin_xy: Tuple[float, float] = (0.0, 0.0),
) -> Tuple[
    List[Tuple[int, int, int, int, int, int]],
    List[Tuple[int, float, float, float, float, float, int]],
    List[Tuple[int, int, List[Tuple[float, float]]]],
]:
    """Extract soft signal-layer penalties mirroring adjacent reference-plane macro-voids.

    Only inspects genuine non-signal inner plane layers (`layer_type == "power"` or
    non-signal `In*.Cu` layers carrying zones); NEVER extracts from inner signal layers
    (`In2.Cu`/`In3.Cu`/`In5.Cu` on 6L/8L) and skips completely on 2L boards with 0 inner planes.
    """
    from shapely.geometry import Polygon

    sig_layers = _resolve_signal_layers(board, signal_layers)
    sig_set = set(sig_layers)
    sig_to_idx = {lyr: idx for idx, lyr in enumerate(sig_layers)}
    cu_order = _resolve_ordered_copper_layers(board, sig_layers)

    ox, oy = origin_xy
    void_rects: List[Tuple[int, int, int, int, int, int]] = []
    void_segs: List[Tuple[int, float, float, float, float, float, int]] = []
    void_polys: List[Tuple[int, int, List[Tuple[float, float]]]] = []

    ref_to_sigs: List[Tuple[str, List[int]]] = []
    for k, lyr in enumerate(cu_order):
        if lyr in sig_set or not (lyr.startswith("In") and lyr.endswith(".Cu")):
            continue
        linfo = board.layers.get(lyr)
        zones = board.get_zones_on_layer(lyr)
        is_plane = (
            (linfo is not None and linfo.layer_type == "power")
            or bool(zones)
            or (not board.layers and lyr in ("In1.Cu", "In2.Cu"))
        )
        if not is_plane:
            continue
        adj_sigs: List[int] = []
        if k - 1 >= 0 and cu_order[k - 1] in sig_to_idx:
            adj_sigs.append(sig_to_idx[cu_order[k - 1]])
        if k + 1 < len(cu_order) and cu_order[k + 1] in sig_to_idx:
            adj_sigs.append(sig_to_idx[cu_order[k + 1]])
        if adj_sigs:
            ref_to_sigs.append((lyr, adj_sigs))

    if not ref_to_sigs:
        return void_rects, void_segs, void_polys

    for ref_lyr, adj_sig_idxs in ref_to_sigs:
        zones = board.get_zones_on_layer(ref_lyr)
        prim_net_ids: Set[int] = set()
        if zones:
            ranked = sorted(
                zones,
                key=lambda z: sum(p.area for p in z.active_polygons),
                reverse=True,
            )
            prim_net = ranked[0].net_name
            same_net_zones = [z for z in zones if z.net_name == prim_net]
            prim_net_ids = {z.net_id for z in same_net_zones}
            # Macro interior holes (>= 1.0 mm^2) in primary reference plane
            for z in same_net_zones:
                for p in z.active_polygons:
                    for ring in p.interiors:
                        hole = Polygon(ring)
                        if hole.area >= 1.0:
                            coords = list(hole.exterior.coords)[:-1]
                            if len(coords) >= 3:
                                local_pts = [(float(x) - ox, float(y) - oy) for x, y in coords]
                                for sig_idx in adj_sig_idxs:
                                    void_polys.append((sig_idx, penalty, local_pts))
            # Secondary split-plane islands (>= 1.0 mm^2)
            for z in zones:
                if z.net_name == prim_net:
                    continue
                for p in z.active_polygons:
                    if p.area >= 1.0:
                        coords = list(p.exterior.coords)[:-1]
                        if len(coords) >= 3:
                            local_pts = [(float(x) - ox, float(y) - oy) for x, y in coords]
                            for sig_idx in adj_sig_idxs:
                                void_polys.append((sig_idx, penalty, local_pts))

        # Non-primary-plane copper tracks on reference plane carve void slots when KiCad fills zones
        for seg in board.segments:
            if seg.layer != ref_lyr:
                continue
            if prim_net_ids and seg.net_id in prim_net_ids:
                continue
            r_mm = 0.5 * seg.width_mm + seg_clearance_mm
            for sig_idx in adj_sig_idxs:
                void_segs.append(
                    (
                        sig_idx,
                        seg.start.x - ox,
                        seg.start.y - oy,
                        seg.end.x - ox,
                        seg.end.y - oy,
                        r_mm,
                        penalty,
                    )
                )
    return void_rects, void_segs, void_polys


def export_board_spec(
    board: BoardModel,
    out_path: Path,
    *,
    signal_layers: Optional[Sequence[str]] = None,
    ortho_bias: int = 0,
    inner_bonus: int = 0,
    sketch_plan: Optional[SketchPlan] = None,
    topology_mode: str = "fly_by",
    margin_mm: float = 1.2,
    max_data_vias: int = 2,
    max_acc_vias: int = 4,
    exact_data_vias: int = 0,
    open_r2: int = 6,
    avoid_in2_voids: bool = True,
    in2_void_penalty: int = 12,
    softbox_pad_lateral_mm: Optional[float] = None,
    softbox_pad_far_mm: Optional[float] = None,
    softbox_out_penalty: int = 8,
    hub_normal_offset_ratio: float = 0.50,
    corridor_penalty_scale: float = 1.0,
    neck_collar_scale: float = 1.0,
    extra_soft_penalties: Optional[Sequence[Tuple[int, float, float, float, float, int]]] = None,
    per_net_corridors: Optional[Dict[int, Sequence[Tuple[float, float, float, float, int, int]]]] = None,
    enable_cpp_length_match: bool = False,
    locked_net_ids: Optional[Set[int]] = None,
    locked_segments: Optional[Sequence[TraceSegment]] = None,
    locked_vias: Optional[Sequence[Via]] = None,
    feeder_exits: Optional[Mapping[int, Point2D]] = None,
    extra_fixed_segments: Optional[Sequence[TraceSegment]] = None,
    extra_fixed_vias: Optional[Sequence[Via]] = None,
    exclude_net_ids: Optional[Set[int]] = None,
) -> Tuple[List[int], Dict[str, Tuple[float, float, float, float]]]:
    """Export any BoardModel (any origin, orientation, designators, 2..6 signal layers) to C++ spec."""
    sig_layers = _resolve_signal_layers(board, signal_layers)
    sig_layer_to_idx = {lyr: idx for idx, lyr in enumerate(sig_layers)}
    minx, miny, maxx, maxy = board.outline.bounds
    ox, oy = float(minx), float(miny)
    bw_mm = maxx - minx
    bh_mm = maxy - miny
    w_g = int(round(bw_mm * 10.0))
    h_g = int(round(bh_mm * 10.0))
    m_g = int(round(margin_mm * 10.0))

    ddr_net_ids = _discover_ddr_net_ids(board)
    ddr_set = set(ddr_net_ids)
    locked_set = set(locked_net_ids or ())
    exclude_set = set(exclude_net_ids or ())
    active_ddr_net_ids = [nid for nid in ddr_net_ids if nid not in exclude_set]

    # A partially routed command bus has one front-layer lead per net.
    # Expose just that lead to its owner. The rest of the row remains fixed.
    exits = dict(feeder_exits or {})
    if exits.keys() - (set(active_ddr_net_ids) - locked_set):
        raise ValueError("Feeder exits must belong to active, unlocked DDR nets")
    if exits and "F.Cu" not in sig_layer_to_idx:
        raise ValueError("Feeder exits require a front signal layer")
    contacts = set()
    for seg in locked_segments or ():
        if seg.layer == "F.Cu" and exits.get(seg.net_id) in (seg.start, seg.end):
            contacts.add(seg.net_id)
    if exits.keys() - contacts:
        raise ValueError("Each feeder exit must terminate a fixed front-layer trace")

    # Auto-relax grid edge margin ONLY when a target DDR pad (e.g. condensed R_RST at 0.97 mm)
    # sits closer than margin_mm + 0.25 mm to the board outline; preserves m_g=12 on all standard boards.
    min_ddr_pad_edge_mm = margin_mm + 1.0
    for nid in ddr_net_ids:
        if nid in locked_set:
            continue
        for p in board.get_pads_by_net(nid):
            px_l, py_l = p.pos.x - ox, p.pos.y - oy
            min_ddr_pad_edge_mm = min(
                min_ddr_pad_edge_mm,
                px_l,
                bw_mm - px_l,
                py_l,
                bh_mm - py_l,
            )
    if min_ddr_pad_edge_mm < margin_mm + 0.25:
        m_g = max(5, min(m_g, int(math.floor((min_ddr_pad_edge_mm - 0.30) * 10.0))))
    if bw_mm * bh_mm < 1845.0:
        # On ultra-compact synthesized outlines (< 43x43 mm) where Edge.Cuts is tightly cropped
        # to ~0.58 mm around outer decoupling passives, keep a 0.40 mm grid border (>= 0.33 mm
        # copper-to-edge clearance) so outer passive keepouts do not fuse with the board border.
        m_g = min(m_g, 4)
    ctrl_ref = resolve_source_ref(board)
    dram_order = resolve_dram_order(board)
    dram_set = set(dram_order)
    neck_boxes = _compute_bga_neck_boxes(
        board,
        open_r2=open_r2,
        neck_collar_scale=neck_collar_scale,
    )

    # 2D-vector soft routing box in controller-DRAM frame (\hat{t}, \hat{n}):
    # spans DRAMs +/- 7.5 mm laterally, -14.5 mm past DRAMs, and stops 2.0 mm short of
    # controller centroid so traces never wrap behind the back of the controller BGA
    # or around the outer VTT power rail of termination banks.
    def _local_center(ref: str) -> Tuple[float, float]:
        pt = board.bgas[ref].center if ref in board.bgas else board.footprints[ref].pos
        return (pt.x - ox, pt.y - oy)

    dram_present = [r for r in dram_order if r in board.footprints]
    anti_loop_wall_lines: List[Tuple[int, float, float, float, float, float]] = []
    anti_loop_soft_poly: List[Tuple[float, float]] = []
    has_anti_loop_frame = False
    if ctrl_ref in board.footprints and dram_present:
        cx_l, cy_l = _local_center(ctrl_ref)
        d_lpts = [_local_center(r) for r in dram_present]
        dcx = sum(p[0] for p in d_lpts) / len(d_lpts)
        dcy = sum(p[1] for p in d_lpts) / len(d_lpts)
        vnx, vny = cx_l - dcx, cy_l - dcy
        vlen = math.hypot(vnx, vny)
        if len(d_lpts) >= 2 and math.hypot(d_lpts[-1][0] - d_lpts[0][0], d_lpts[-1][1] - d_lpts[0][1]) > 1e-3:
            tdx = d_lpts[-1][0] - d_lpts[0][0]
            tdy = d_lpts[-1][1] - d_lpts[0][1]
            tlen = math.hypot(tdx, tdy)
            stx, sty = tdx / tlen, tdy / tlen
            snx, sny = -sty, stx
            if snx * vnx + sny * vny < 0.0:
                snx, sny = -snx, -sny
        elif vlen > 1e-3:
            snx, sny = vnx / vlen, vny / vlen
            stx, sty = -sny, snx
        else:
            stx, sty, snx, sny = 1.0, 0.0, 0.0, 1.0

        t_drams = [p[0] * stx + p[1] * sty for p in d_lpts]
        n_drams = [p[0] * snx + p[1] * sny for p in d_lpts]
        t_ctrl = cx_l * stx + cy_l * sty
        n_ctrl = cx_l * snx + cy_l * sny

        # Project active DDR pads (including R_VTT / R_RST) & locked backbones onto (\hat{t}, \hat{n})
        pad_t_vals: List[float] = []
        pad_n_vals: List[float] = []
        for nid in ddr_net_ids:
            for p in board.get_pads_by_net(nid):
                lx_p, ly_p = p.pos.x - ox, p.pos.y - oy
                pad_t_vals.append(lx_p * stx + ly_p * sty)
                pad_n_vals.append(lx_p * snx + ly_p * sny)
        locked_n_vals: List[float] = []
        for lseg in (locked_segments or ()):
            for pt_s in (lseg.start, lseg.end):
                lx_s, ly_s = pt_s.x - ox, pt_s.y - oy
                locked_n_vals.append(lx_s * snx + ly_s * sny)
        for lvia in (locked_vias or ()):
            lx_v, ly_v = lvia.pos.x - ox, lvia.pos.y - oy
            locked_n_vals.append(lx_v * snx + ly_v * sny)

        if softbox_pad_lateral_mm is None or not pad_t_vals:
            t_lo = min(min(t_drams) - 7.5, t_ctrl - 9.0)
            t_hi = max(max(t_drams) + 7.5, t_ctrl + 9.0)
        else:
            lat_pad = float(softbox_pad_lateral_mm)
            t_lo = min(pad_t_vals) - lat_pad
            t_hi = max(pad_t_vals) + lat_pad

        if softbox_pad_far_mm is None or not pad_n_vals:
            n_lo = min(n_drams) - 14.5
        else:
            n_lo = min(pad_n_vals) - float(softbox_pad_far_mm)
        n_hi = max(min(n_drams) + 4.0, n_ctrl - 2.0)

        # Universal 2D backside anti-loop hard barrier walls along +\hat{n} ONLY
        # (leaves north/east/west softbox & R_VTT costs 100% undisturbed while topologically
        # sealing off the empty controller backside at any 2D orientation).
        if pad_n_vals and (n_ctrl - min(n_drams)) > 2.5:
            has_anti_loop_frame = True
            n_max_pad = max(pad_n_vals)
            n_max_active = max(pad_n_vals + locked_n_vals)
            ctrl_fp_layer = (
                board.footprints[ctrl_ref].layer
                if ctrl_ref in board.footprints
                else "F.Cu"
            )
            ctrl_comp_li = sig_layer_to_idx.get(ctrl_fp_layer, 0)
            # Leave inter-ball F.Cu bridge alleys and B.Cu dogbone escape rows inside U1's center field
            # open up to +6.23 mm (>= 6.17 mm NORTH of U1's south edge!) under a gentle tie-breaker
            # penalty (pen=4 above +2.50 mm so free routes hug <=2.90 mm), and hard-seal ALL layers at
            # +6.55 mm (wr=0.15 mm -> <= +6.23 mm <= 6.35 mm), topologically preventing any outside-BGA
            # backside U-turn loop around the controller footprint.
            n_soft_0 = max(n_max_pad + 2.50, n_max_active + 1.80)
            n_all_wall = max(n_max_pad + 6.55, n_max_active + 0.55)
            board_corners_local = [(0.0, 0.0), (bw_mm, 0.0), (bw_mm, bh_mm), (0.0, bh_mm)]
            t_board_min = min(bx * stx + by * sty for bx, by in board_corners_local)
            t_board_max = max(bx * stx + by * sty for bx, by in board_corners_local)
            n_board_max = max(bx * snx + by * sny for bx, by in board_corners_local)
            t_w0 = t_board_min - 2.0
            t_w1 = t_board_max + 2.0
            if n_soft_0 < n_board_max - 0.10 and sketch_plan is not None:
                n_s1 = n_board_max + 2.0
                anti_loop_soft_poly = [
                    (t_w0 * stx + n_soft_0 * snx, t_w0 * sty + n_soft_0 * sny),
                    (t_w1 * stx + n_soft_0 * snx, t_w1 * sty + n_soft_0 * sny),
                    (t_w1 * stx + n_s1 * snx, t_w1 * sty + n_s1 * sny),
                    (t_w0 * stx + n_s1 * snx, t_w0 * sty + n_s1 * sny),
                ]
            for n_w, w_rad in ((n_all_wall, 0.15), (n_all_wall + 0.48, 0.28)):
                if n_w < n_board_max - 0.15:
                    anti_loop_wall_lines.append(
                        (
                            -1,
                            t_w0 * stx + n_w * snx,
                            t_w0 * sty + n_w * sny,
                            t_w1 * stx + n_w * snx,
                            t_w1 * sty + n_w * sny,
                            w_rad,
                        )
                    )

        corners = [
            (t_v * stx + n_v * snx, t_v * sty + n_v * sny)
            for t_v in (t_lo, t_hi)
            for n_v in (n_lo, n_hi)
        ]
        sb_x0 = max(margin_mm, min(c[0] for c in corners))
        sb_x1 = min(bw_mm - margin_mm, max(c[0] for c in corners))
        sb_y0 = max(margin_mm, min(c[1] for c in corners))
        sb_y1 = min(bh_mm - margin_mm, max(c[1] for c in corners))
        if sb_x1 < sb_x0:
            sb_x0 = sb_x1 = 0.5 * (sb_x0 + sb_x1)
        if sb_y1 < sb_y0:
            sb_y0 = sb_y1 = 0.5 * (sb_y0 + sb_y1)
    else:
        sb_x0, sb_y0 = margin_mm, margin_mm
        sb_x1, sb_y1 = max(margin_mm, bw_mm - margin_mm), max(margin_mm, bh_mm - margin_mm)

    corridors, hubs = _extract_sketch_guidance(
        board,
        sketch_plan,
        topology_mode,
        ddr_net_ids,
        origin_xy=(ox, oy),
        layer_to_idx=sig_layer_to_idx,
        hub_normal_offset_ratio=hub_normal_offset_ratio,
        corridor_penalty_scale=corridor_penalty_scale,
    )

    eff_sb_pen = max(0, int(round(float(softbox_out_penalty))))
    _ = has_anti_loop_frame
    eff_in2_pen = max(0, int(round(float(in2_void_penalty))))
    eff_ortho_bias = int(round(float(ortho_bias)))
    eff_inner_bonus = int(round(float(inner_bonus)))
    lines: List[str] = [
        f"board {w_g} {h_g} {m_g} {len(sig_layers)}",
        f"via_caps {max_data_vias} {max_acc_vias}",
        f"exact_data_vias {exact_data_vias}",
        f"open_r2 {open_r2}",
        f"softbox {int(round(sb_x0*10))} {int(round(sb_y0*10))} {int(round(sb_x1*10))} {int(round(sb_y1*10))} {eff_sb_pen}",
    ]
    if eff_ortho_bias > 0:
        lines.append(f"ortho_bias {eff_ortho_bias}")
    if eff_inner_bonus > 0:
        lines.append(f"inner_bonus {eff_inner_bonus}")
    for _ref, (x0, y0, x1, y1) in sorted(neck_boxes.items()):
        if x1 < ox or y1 < oy or x0 > maxx or y0 > maxy:
            continue
        lines.append(
            f"neck {int(round((x0 - ox)*10))} {int(round((y0 - oy)*10))} "
            f"{int(round((x1 - ox)*10))} {int(round((y1 - oy)*10))}"
        )
    for nname, x0, y0, x1, y1, lpref, pen in corridors:
        lines.append(f"corridor {nname} {x0} {y0} {x1} {y1} {lpref} {pen}")
    terminated = {_native_name(board, nid) for nid in exits.keys() | locked_set if nid in board.nets}
    for nname, hx, hy, hz in hubs:
        if nname in terminated:
            continue
        lines.append(f"hub {nname} {hx} {hy} {hz}")

    # Soft reference-plane macro-void avoidance penalties (e.g., In2.Cu voids -> B.Cu penalty)
    if avoid_in2_voids:
        v_rects, v_segs, v_polys = _extract_plane_void_penalties(
            board,
            signal_layers=sig_layers,
            penalty=eff_in2_pen,
            origin_xy=(ox, oy),
        )
        for li, x0g, y0g, x1g, y1g, pen in v_rects:
            lines.append(f"void_rect {li} {x0g} {y0g} {x1g} {y1g} {pen}")
        for li, ax, ay, bx, by, r_mm, pen in v_segs:
            line = clip_line(ax, ay, bx, by, bw_mm, bh_mm, 1.0+r_mm)
            if line is not None:
                ax, ay, bx, by = line
                lines.append(f"void_seg {li} {ax:.4f} {ay:.4f} {bx:.4f} {by:.4f} {r_mm:.4f} {pen}")
        for li, pen, pts in v_polys:
            pts_toks = " ".join(f"{px:.3f} {py:.3f}" for px, py in pts)
            lines.append(f"void_poly {li} {pen} {len(pts)} {pts_toks}")
    if extra_soft_penalties:
        for li, x0_mm, y0_mm, x1_mm, y1_mm, pen in extra_soft_penalties:
            x0g, y0g = int(round((x0_mm - ox) * 10.0)), int(round((y0_mm - oy) * 10.0))
            x1g, y1g = int(round((x1_mm - ox) * 10.0)), int(round((y1_mm - oy) * 10.0))
            lines.append(f"void_rect {li} {x0g} {y0g} {x1g} {y1g} {pen}")
    if anti_loop_soft_poly:
        pts_toks = " ".join(f"{px:.3f} {py:.3f}" for px, py in anti_loop_soft_poly)
        for li in range(len(sig_layers)):
            lines.append(f"void_poly {li} 4 {len(anti_loop_soft_poly)} {pts_toks}")

    def fixed(layer, owner, x, y, u, v, radius):
        line = clip_line(x, y, u, v, bw_mm, bh_mm, 1.0+radius)
        if line is None:
            return
        ax, ay, bx, by = line
        lines.append(f"fixed {layer} {owner} {ax:.4f} {ay:.4f} {bx:.4f} {by:.4f} {radius:.4f}")

    # Fixed footprint pads (locked nets become permanent owner=-1 keepouts)
    for fp in board.footprints.values():
        fp_layer = sig_layer_to_idx.get(fp.layer, 0)
        is_bga = (
            fp.reference in board.bgas
            or fp.reference == ctrl_ref
            or fp.reference in dram_set
            or len(fp.pads) >= 48
        )
        for p in fp.pads:
            owner = (
                p.net_id
                if (p.net_id in ddr_set and p.net_id not in locked_set and p.net_id not in exclude_set)
                else -1
            )
            px_l, py_l = p.pos.x - ox, p.pos.y - oy
            if is_bga:
                r_raw = p.size_mm[0] * 0.5
                fx = abs(px_l * 10.0 - round(px_l * 10.0))
                fy = abs(py_l * 10.0 - round(py_l * 10.0))
                if fx > 0.02 or fy > 0.02:
                    # Compensate worst-case 0.10 mm sub-grid sampling displacement on off-grid compacted BGAs
                    # so 0.80 mm escape channels and 45-deg interstitial via sites remain open on grid;
                    # post-prune continuous-mm centering snaps interstitial BGA vias & tracks cleanly.
                    sub_comp = 0.10 * math.hypot(fx, fy)
                    r = max(0.185, r_raw - sub_comp)
                else:
                    r = r_raw
            else:
                max_dim = max(float(p.size_mm[0]), float(p.size_mm[1]))
                r = 0.41 if max_dim >= 0.58 else round(0.5 * max_dim + 0.035, 4)
            is_tht = ("*.Cu" in p.layers) or (
                getattr(p, "pad_type", "") in ("thru_hole", "np_thru_hole")
            )
            if not is_tht and p.layers and not any(lyr.endswith(".Cu") for lyr in p.layers):
                continue
            if is_tht:
                pad_li = -1
            elif "B.Cu" in p.layers and "F.Cu" not in p.layers:
                pad_li = sig_layer_to_idx.get("B.Cu", fp_layer)
            elif "F.Cu" in p.layers and "B.Cu" not in p.layers:
                pad_li = sig_layer_to_idx.get("F.Cu", fp_layer)
            else:
                pad_li = fp_layer
            fixed(pad_li, owner, px_l, py_l, px_l, py_l, r)

    # Fixed pre-routed support vias (-1 = all signal layers + via hole) and segments (-2 = non-signal plane copper)
    for v in board.vias:
        if exclude_net_ids and v.net_id in exclude_net_ids:
            continue
        vx_l, vy_l = v.pos.x - ox, v.pos.y - oy
        fixed(-1, -1, vx_l, vy_l, vx_l, vy_l, v.pad_mm * 0.5)
    for s in board.segments:
        if s.net_id in ddr_set and (not exclude_net_ids or s.net_id not in exclude_net_ids):
            continue
        li = sig_layer_to_idx.get(s.layer, -2)
        fixed(li, -1, s.start.x-ox, s.start.y-oy, s.end.x-ox, s.end.y-oy, s.width_mm * 0.5)

    # Continuous-mm locked net copper & explicit extra_fixed keepouts (zero grid quantization!)
    for v in list(locked_vias or ()) + list(extra_fixed_vias or ()):
        vx_l, vy_l = v.pos.x - ox, v.pos.y - oy
        fixed(-1, -1, vx_l, vy_l, vx_l, vy_l, v.pad_mm * 0.5)
    for s in locked_segments or ():
        li = sig_layer_to_idx.get(s.layer, -2)
        contact = s.layer == "F.Cu" and exits.get(s.net_id) in (s.start, s.end)
        fixed(li, s.net_id if contact else -1, s.start.x-ox, s.start.y-oy,
              s.end.x-ox, s.end.y-oy, s.width_mm * 0.5)
    for s in extra_fixed_segments or ():
        li = sig_layer_to_idx.get(s.layer, -2)
        fixed(li, -1, s.start.x-ox, s.start.y-oy, s.end.x-ox, s.end.y-oy, s.width_mm * 0.5)
    for wli, wx0, wy0, wx1, wy1, wr in anti_loop_wall_lines:
        lines.append(
            f"fixed {wli} -1 {wx0:.4f} {wy0:.4f} {wx1:.4f} {wy1:.4f} {wr:.4f}"
        )

    # Per-net soft routing corridors (x0, y0, x1, y1 in board mm, layer_pref, penalty)
    if per_net_corridors:
        for cnid, boxes in per_net_corridors.items():
            if cnid in exclude_set or cnid in locked_set or cnid not in board.nets:
                continue
            cname = _native_name(board, cnid)
            for x0_mm, y0_mm, x1_mm, y1_mm, lyr_pref, cpen in boxes:
                x0g = max(m_g, min(w_g - m_g, int(round((float(x0_mm) - ox) * 10.0))))
                y0g = max(m_g, min(h_g - m_g, int(round((float(y0_mm) - oy) * 10.0))))
                x1g = max(x0g + 1, min(w_g - m_g, int(round((float(x1_mm) - ox) * 10.0))))
                y1g = max(y0g + 1, min(h_g - m_g, int(round((float(y1_mm) - oy) * 10.0))))
                lines.append(f"corridor {cname} {x0g} {y0g} {x1g} {y1g} {int(lyr_pref)} {int(cpen)}")

    # Optional byte-lane length-matching hints for native_octilinear.cpp post-convergence pass
    if enable_cpp_length_match:
        dqs_len_by_lane: Dict[int, int] = {}
        for lid_bl, bl_obj in sorted(board.ddr_groups.byte_lanes.items()):
            if bl_obj.dqs_pair is None:
                continue
            dqs_l = sum(
                s.length_mm
                for s in (locked_segments or ())
                if s.net_id == bl_obj.dqs_pair.pos_net_id and s.layer in sig_layer_to_idx
            )
            if dqs_l > 0.0:
                dqs_len_by_lane[lid_bl] = int(round(dqs_l * 100.0))
        for lid_bl, bl_obj in sorted(board.ddr_groups.byte_lanes.items()):
            dqs_octi = dqs_len_by_lane.get(lid_bl, 0)
            for bnid in list(bl_obj.dq_net_ids) + ([bl_obj.dm_net_id] if bl_obj.dm_net_id is not None else []):
                if bnid in exclude_set or bnid in locked_set or bnid not in board.nets:
                    continue
                lines.append(f"byte_group {_native_name(board, bnid)} {lid_bl} {dqs_octi}")

    # Target nets (exclude locked nets stamped as keepouts and subset-excluded nets)
    for nid in active_ddr_net_ids:
        if nid in locked_set:
            continue
        nname = _native_name(board, nid)
        pins = _order_net_pins(
            board,
            nid,
            topology_mode,
            origin_xy=(ox, oy),
            ctrl_ref=ctrl_ref,
            dram_order=dram_order,
            layer_to_idx=sig_layer_to_idx,
        )
        if len(pins) < 2:
            continue
        if nid in exits:
            point = exits[nid]
            x, y = (point.x-ox)*10, (point.y-oy)*10
            if (abs(x-round(x)) + abs(y-round(y)) > 1e-5 or
                    not m_g <= round(x) < w_g-m_g or not m_g <= round(y) < h_g-m_g):
                raise ValueError(f"Feeder exit for {nname} is outside the native grid")
            pins = [pins[0], (round(x), round(y), sig_layer_to_idx["F.Cu"])]
        is_pair, is_data = map(int, _native_flags(board, nid))
        pin_toks = " ".join(f"{x} {y} {z}" for x, y, z in pins)
        lines.append(f"net {nid} {nname} {is_pair} {is_data} {len(pins)} {pin_toks}")
        receiver_count = sum(
            p.footprint_ref != ctrl_ref and (p.footprint_ref in dram_set or p.footprint_ref in board.bgas)
            for p in board.get_pads_by_net(nid)
        )
        if nid in exits:
            receiver_count = 1
        if 0 < receiver_count < len(pins):
            lines.append(f"receivers {nid} {receiver_count}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return active_ddr_net_ids, neck_boxes


def _write_locked_routes_txt(
    board: BoardModel,
    segments: Sequence[TraceSegment],
    vias: Sequence[Via],
    locked_net_ids: Set[int],
    out_path: Path,
    *,
    signal_layers: Optional[Sequence[str]] = None,
) -> int:
    """Serialize pre-locked octilinear segments/vias to ``native_octilinear`` format."""
    sig_layers = _resolve_signal_layers(board, signal_layers)
    sig_layer_to_idx = {lyr: idx for idx, lyr in enumerate(sig_layers)}
    last_li = len(sig_layers) - 1
    ox, oy = (
        (float(board.outline.bounds[0]), float(board.outline.bounds[1]))
        if board.outline is not None
        else (0.0, 0.0)
    )
    lines: List[str] = []
    for nid in sorted(locked_net_ids):
        if nid not in board.nets:
            continue
        nname = _native_name(board, nid)
        nsegs = [s for s in segments if s.net_id == nid and s.layer in sig_layer_to_idx]
        if not nsegs:
            continue
        # Emit each octilinear segment as a 2-point locked path section (zero topology risk)
        for s in nsegs:
            li = sig_layer_to_idx[s.layer]
            ax = int(round((s.start.x - ox) * 10.0))
            ay = int(round((s.start.y - oy) * 10.0))
            bx = int(round((s.end.x - ox) * 10.0))
            by = int(round((s.end.y - oy) * 10.0))
            if (ax, ay) == (bx, by):
                continue
            dx, dy = bx - ax, by - ay
            if dx != 0 and dy != 0 and abs(dx) != abs(dy):
                # Split non-45-deg stub into 1 octilinear chamfer pair
                m = min(abs(dx), abs(dy))
                mx = ax + (m if dx > 0 else -m)
                my = ay + (m if dy > 0 else -m)
                lines.append(f"{nname} {ax} {ay} {li} {mx} {my} {li} {bx} {by} {li}")
            else:
                lines.append(f"{nname} {ax} {ay} {li} {bx} {by} {li}")
        for v in vias:
            if v.net_id == nid:
                vx = int(round((v.pos.x - ox) * 10.0))
                vy = int(round((v.pos.y - oy) * 10.0))
                lines.append(f"{nname} {vx} {vy} 0 {vx} {vy} {last_li}")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(lines)


def _split_segment_at_neck(
    nid: int,
    layer: str,
    p0: Point2D,
    p1: Point2D,
    is_diff: bool,
    neck_boxes: Dict[str, Tuple[float, float, float, float]],
    ctrl_ref: str,
    ctrl_neck_w: float,
    dram_neck_w: float,
    se_w: float,
    diff_w: float,
) -> List[TraceSegment]:
    """Assign full impedance width outside BGA neckdown boxes and neckdown inside."""
    mx, my = 0.5 * (p0.x + p1.x), 0.5 * (p0.y + p1.y)
    if _point_in_box(mx, my, neck_boxes.get(ctrl_ref)):
        w = ctrl_neck_w
    elif any(_point_in_box(mx, my, b) for r, b in neck_boxes.items() if r != ctrl_ref):
        w = dram_neck_w
    else:
        w = diff_w if is_diff else se_w
    return [TraceSegment(nid, layer, p0, p1, w)]


def _parse_routes_txt(
    routes_path: Path,
    board: BoardModel,
    neck_boxes: Dict[str, Tuple[float, float, float, float]],
    xcfg: XPConfig,
    *,
    signal_layers: Optional[Sequence[str]] = None,
    locked_segments: Optional[Sequence[TraceSegment]] = None,
    locked_vias: Optional[Sequence[Via]] = None,
    locked_net_ids: Optional[Set[int]] = None,
) -> Tuple[List[TraceSegment], List[Via], Set[int]]:
    sig_layers = _resolve_signal_layers(board, signal_layers)
    ox, oy = (
        (float(board.outline.bounds[0]), float(board.outline.bounds[1]))
        if board.outline is not None
        else (0.0, 0.0)
    )
    ctrl_ref = resolve_source_ref(board)
    locked_set = set(locked_net_ids or ())
    segs: List[TraceSegment] = list(locked_segments or ())
    vias: List[Via] = list(locked_vias or ())
    seen_vias: Set[Tuple[int, int, int]] = {
        (v.net_id, int(round(v.pos.x * 100)), int(round(v.pos.y * 100))) for v in vias
    }
    routed: Set[int] = set(locked_set)

    # Use 0.090 mm neckdown on dense controller BGAs with >= 0.50 mm pads (e.g. FFG900 1.00 mm pitch)
    ctrl_pad_d = 0.0
    if ctrl_ref in board.footprints and board.footprints[ctrl_ref].pads:
        ctrl_pad_d = board.footprints[ctrl_ref].pads[0].size_mm[0]
    ctrl_neck_w = 0.090 if ctrl_pad_d >= 0.50 else getattr(xcfg, "u1_neck_width_mm", 0.100)
    dram_neck_w = getattr(xcfg, "dram_neck_width_mm", 0.090)
    se_w = getattr(xcfg, "se_width_mm", 0.140)
    diff_w = getattr(xcfg, "diff_width_mm", 0.120)
    via_pad = getattr(xcfg, "via_pad_mm", 0.40)
    via_drill = getattr(xcfg, "via_drill_mm", 0.20)

    se_w_by_lyr: Dict[str, float] = {lyr: se_w for lyr in sig_layers}
    diff_w_by_lyr: Dict[str, float] = {lyr: diff_w for lyr in sig_layers}
    if len(sig_layers) > 2:
        preset_name = getattr(xcfg, "stackup_preset", "") or (
            "JLC08161H-3313" if len(sig_layers) >= 5 else "JLC06161H-3313"
        )
        imp_prof = "40_80_ug933" if se_w >= 0.18 else "50_100"
        try:
            rcfg_tmp = build_preset_config(preset_name, imp_prof)  # type: ignore[arg-type]
            for lyr in sig_layers:
                if lyr.startswith("In"):
                    se_w_by_lyr[lyr] = rcfg_tmp.se_width(lyr)
                    diff_w_by_lyr[lyr] = rcfg_tmp.diff_width(lyr)
        except Exception:
            pass

    if not routes_path.is_file():
        return segs, vias, routed

    native_ids = {_native_name(board, n): n for n in board.nets}
    for line in routes_path.read_text(encoding="utf-8").splitlines():
        toks = line.strip().split()
        if len(toks) < 7:
            continue
        nname = toks[0]
        nid = native_ids.get(nname)
        if nid is None or nid in locked_set:
            continue
        coords = list(map(int, toks[1:]))
        pts = [
            (
                round(ox + coords[k] / 10.0, 6),
                round(oy + coords[k + 1] / 10.0, 6),
                coords[k + 2],
            )
            for k in range(0, len(coords) - 2, 3)
        ]
        is_diff, _ = _native_flags(board, nid)
        for (ax, ay, az), (bx, by, bz) in zip(pts[:-1], pts[1:]):
            if az != bz:
                vkey = (nid, int(round(ax * 100)), int(round(ay * 100)))
                if vkey not in seen_vias:
                    seen_vias.add(vkey)
                    vias.append(Via(nid, Point2D(ax, ay), via_pad, via_drill))
            elif abs(ax - bx) > 1e-6 or abs(ay - by) > 1e-6:
                lyr_name = sig_layers[az] if 0 <= az < len(sig_layers) else sig_layers[-1]
                segs.extend(
                    _split_segment_at_neck(
                        nid,
                        lyr_name,
                        Point2D(ax, ay),
                        Point2D(bx, by),
                        is_diff,
                        neck_boxes,
                        ctrl_ref,
                        ctrl_neck_w,
                        dram_neck_w,
                        se_w_by_lyr.get(lyr_name, se_w),
                        diff_w_by_lyr.get(lyr_name, diff_w),
                    )
                )
        routed.add(nid)
    return segs, vias, routed


def _parse_stderr_conflict_count(stderr_text: str) -> int:
    last_conflict = 0
    for line in stderr_text.splitlines():
        for key in ("conflict=", "errors="):
            if key in line:
                try:
                    val = int(line.split(key, 1)[1].split()[0])
                    last_conflict = val
                except (ValueError, IndexError):
                    pass
    return last_conflict


def _compute_route_via_diagnostics(
    board: BoardModel,
    segs: Sequence[TraceSegment],
    vias: Sequence[Via],
    routed_ids: Set[int],
    locked_set: Set[int],
    exact_data_vias: int,
    sig_layers: Sequence[str] = _LAYER_NAMES,
) -> Dict[str, object]:
    """Summarize exact via counts for unlocked 2-pin data nets & ACC max path vias."""
    from collections import deque

    by_net_vias: Dict[int, List[Via]] = {}
    for v in vias:
        by_net_vias.setdefault(v.net_id, []).append(v)

    by_net_segs: Dict[int, List[TraceSegment]] = {}
    for s in segs:
        by_net_segs.setdefault(s.net_id, []).append(s)

    ctrl_ref = resolve_source_ref(board)
    dram_set = set(resolve_dram_order(board))
    data_via_counts: Dict[str, int] = {}
    bad_data_via_count = 0
    acc_max_path_vias = 0

    for nid in sorted(routed_ids):
        if nid not in board.nets:
            continue
        nname = _native_name(board, nid)
        nv = len(by_net_vias.get(nid, ()))
        _, is_data = _native_flags(board, nid)
        if is_data:
            if nid not in locked_set:
                data_via_counts[nname] = nv
                if exact_data_vias > 0 and nv != exact_data_vias:
                    bad_data_via_count += 1
            continue

        # ACC / CK net: compute exact per-sink ctrl -> DRAM path vias via 0-1 BFS
        pads = board.get_pads_by_net(nid)
        ctrl_pads = [p for p in pads if p.footprint_ref == ctrl_ref]
        dram_pads = [
            p
            for p in pads
            if p.footprint_ref != ctrl_ref
            and (p.footprint_ref in dram_set or p.footprint_ref in board.bgas)
        ]
        if not ctrl_pads or not dram_pads:
            continue
        adj: Dict[Tuple[int, int, str], List[Tuple[Tuple[int, int, str], int]]] = {}
        for s in by_net_segs.get(nid, ()):
            ax, ay = int(round(s.start.x * 100)), int(round(s.start.y * 100))
            bx, by = int(round(s.end.x * 100)), int(round(s.end.y * 100))
            dx, dy = bx - ax, by - ay
            # Subdivide octilinear 0.10 mm grid steps so interior T-junctions connect accurately
            if (dx == 0 or dy == 0 or abs(dx) == abs(dy)) and (dx % 10 == 0 and dy % 10 == 0) and (dx != 0 or dy != 0):
                steps = max(abs(dx), abs(dy)) // 10
                sx, sy = dx // steps, dy // steps
                prev_node = (ax, ay, s.layer)
                for k_step in range(1, steps + 1):
                    cur_node = (ax + k_step * sx, ay + k_step * sy, s.layer)
                    adj.setdefault(prev_node, []).append((cur_node, 0))
                    adj.setdefault(cur_node, []).append((prev_node, 0))
                    prev_node = cur_node
            else:
                a = (ax, ay, s.layer)
                b = (bx, by, s.layer)
                adj.setdefault(a, []).append((b, 0))
                adj.setdefault(b, []).append((a, 0))
        for v in by_net_vias.get(nid, ()):
            vx, vy = int(round(v.pos.x * 100)), int(round(v.pos.y * 100))
            for i_l in range(len(sig_layers)):
                for j_l in range(i_l + 1, len(sig_layers)):
                    a = (vx, vy, sig_layers[i_l])
                    b = (vx, vy, sig_layers[j_l])
                    adj.setdefault(a, []).append((b, 1))
                    adj.setdefault(b, []).append((a, 1))

        def _snap(p_x: float, p_y: float, lyr: str) -> Optional[Tuple[int, int, str]]:
            key = (int(round(p_x * 100)), int(round(p_y * 100)), lyr)
            if key in adj:
                return key
            best_k, best_d = None, 1e18
            px, py = key[0], key[1]
            for k in adj:
                if k[2] != lyr:
                    continue
                d = (k[0] - px) ** 2 + (k[1] - py) ** 2
                if d < best_d:
                    best_d, best_k = d, k
            return best_k if best_d <= 60 * 60 else None

        ctrl_l = board.footprints[ctrl_ref].layer if ctrl_ref in board.footprints else "F.Cu"
        src = _snap(ctrl_pads[0].pos.x, ctrl_pads[0].pos.y, ctrl_l)
        if src is None:
            continue
        dist: Dict[Tuple[int, int, str], int] = {src: 0}
        dq: deque[Tuple[int, int, str]] = deque([src])
        while dq:
            u = dq.popleft()
            du = dist[u]
            for nxt, w in adj.get(u, ()):
                nd = du + w
                if nxt not in dist or nd < dist[nxt]:
                    dist[nxt] = nd
                    if w == 0:
                        dq.appendleft(nxt)
                    else:
                        dq.append(nxt)
        for dp in dram_pads:
            dl = board.footprints[dp.footprint_ref].layer if dp.footprint_ref in board.footprints else "F.Cu"
            tgt = _snap(dp.pos.x, dp.pos.y, dl)
            if tgt is not None and tgt in dist:
                acc_max_path_vias = max(acc_max_path_vias, dist[tgt])

    return {
        "data_via_counts": data_via_counts,
        "bad_data_via_count": bad_data_via_count,
        "acc_max_path_vias": acc_max_path_vias,
    }


def route_with_native_octilinear(
    board: BoardModel,
    *,
    signal_layers: Optional[Sequence[str]] = None,
    ortho_bias: int = 0,
    inner_bonus: int = 0,
    data_inner_cost: int = 0,
    escape_result: Optional[OrderedEscapeResult] = None,
    sketch_plan: Optional[SketchPlan] = None,
    xcfg: Optional[XPConfig] = None,
    locked_segments: Optional[Sequence[TraceSegment]] = None,
    locked_vias: Optional[Sequence[Via]] = None,
    locked_net_ids: Optional[Set[int]] = None,
    extra_fixed_segments: Optional[Sequence[TraceSegment]] = None,
    extra_fixed_vias: Optional[Sequence[Via]] = None,
    exclude_net_ids: Optional[Set[int]] = None,
    feeder_exits: Optional[Mapping[int, Point2D]] = None,
    topology_mode: str = "fly_by",
    style: str = "compact",
    margin_mm: float = 1.2,
    distance_weight_pct: int = 0,
    clean_passes: int = 6,
    seed: int = 1,
    portfolio: int = 1,
    via_cost: int = 420,
    spread: int = 6,
    max_iters: int = 160,
    refine_rounds: int = 4,
    max_data_vias: int = 2,
    max_acc_vias: int = 4,
    exact_data_vias: int = 0,
    open_r2: int = 6,
    avoid_in2_voids: bool = True,
    in2_void_penalty: int = 12,
    softbox_pad_lateral_mm: Optional[float] = None,
    softbox_pad_far_mm: Optional[float] = None,
    softbox_out_penalty: int = 8,
    hub_normal_offset_ratio: float = 0.50,
    corridor_penalty_scale: float = 1.0,
    neck_collar_scale: float = 1.0,
    extra_soft_penalties: Optional[Sequence[Tuple[int, float, float, float, float, int]]] = None,
    per_net_corridors: Optional[Dict[int, Sequence[Tuple[float, float, float, float, int, int]]]] = None,
    enable_cpp_length_match: bool = False,
    timeout_sec: float = 180.0,
    work_dir: Optional[Path] = None,
) -> NativeRouteResult:
    """Run the generalized C++17 octilinear router on ``board`` (2..6 signal layers)."""
    t0 = time.perf_counter()
    cfg_x = xcfg if xcfg is not None else XPConfig()
    sig_layers = _resolve_signal_layers(board, signal_layers)
    physical_bounds = board.outline.bounds
    board = routing_window(board, set(_discover_ddr_net_ids(board)) - set(exclude_net_ids or ()),
                           sketch_plan, per_net_corridors)
    grid_bounds = board.outline.bounds
    exe = ensure_native_octilinear_binary()

    if not 1 <= portfolio <= 16:
        raise ValueError("portfolio must be in [1, 16]")
    eff_seed = int(round(float(seed)))
    eff_via_cost = int(round(float(via_cost)))
    eff_spread = int(round(float(spread)))
    eff_max_iters = int(round(float(max_iters)))
    eff_refine_rounds = int(round(float(refine_rounds)))
    eff_ortho_bias = int(round(float(ortho_bias)))
    eff_inner_bonus = int(round(float(inner_bonus)))
    eff_exact_dv = int(round(float(exact_data_vias)))
    eff_open_r2 = int(round(float(open_r2)))
    eff_max_dv = int(round(float(max_data_vias)))
    eff_max_av = int(round(float(max_acc_vias)))
    eff_in2_pen = int(round(float(in2_void_penalty)))
    eff_sb_pen = int(round(float(softbox_out_penalty)))

    tmp_ctx = tempfile.TemporaryDirectory(prefix="ddr_native_") if work_dir is None else None
    wdir = Path(tmp_ctx.name) if tmp_ctx is not None else Path(work_dir)
    wdir.mkdir(parents=True, exist_ok=True)
    try:
        board_txt = wdir / "board.txt"
        out_txt = wdir / "routes.txt"
        locked_set = set(locked_net_ids or ())
        ddr_net_ids, neck_boxes = export_board_spec(
            board,
            board_txt,
            signal_layers=sig_layers,
            ortho_bias=eff_ortho_bias,
            inner_bonus=eff_inner_bonus,
            sketch_plan=sketch_plan,
            topology_mode=topology_mode,
            margin_mm=margin_mm,
            feeder_exits=feeder_exits,
            max_data_vias=eff_max_dv,
            max_acc_vias=eff_max_av,
            exact_data_vias=eff_exact_dv,
            open_r2=eff_open_r2,
            avoid_in2_voids=avoid_in2_voids,
            in2_void_penalty=eff_in2_pen,
            softbox_pad_lateral_mm=softbox_pad_lateral_mm,
            softbox_pad_far_mm=softbox_pad_far_mm,
            softbox_out_penalty=eff_sb_pen,
            hub_normal_offset_ratio=hub_normal_offset_ratio,
            corridor_penalty_scale=corridor_penalty_scale,
            neck_collar_scale=neck_collar_scale,
            extra_soft_penalties=extra_soft_penalties,
            per_net_corridors=per_net_corridors,
            enable_cpp_length_match=enable_cpp_length_match,
            locked_net_ids=locked_set,
            locked_segments=locked_segments,
            locked_vias=locked_vias,
            extra_fixed_segments=extra_fixed_segments,
            extra_fixed_vias=extra_fixed_vias,
            exclude_net_ids=exclude_net_ids,
        )
        btxt_lines = board_txt.read_text(encoding="utf-8").splitlines()
        void_penalty_count = sum(1 for ln in btxt_lines if ln.startswith(("void_rect ", "void_seg ", "void_poly ")))

        cmd = [
            str(exe),
            "--board", str(board_txt),
            "--out", str(out_txt),
            "--seed", str(eff_seed),
            "--portfolio", str(portfolio),
            "--via-cost", str(eff_via_cost),
            "--spread", str(eff_spread),
            "--iters", str(eff_max_iters),
            "--refine-rounds", str(eff_refine_rounds),
            "--distance-weight-pct", str(int(distance_weight_pct)),
            "--clean-passes", str(int(clean_passes)),
            "--mode", topology_mode,
            "--style", style,
            "--exact-data-vias", str(eff_exact_dv),
            "--open-r2", str(eff_open_r2),
            "--ortho-bias", str(eff_ortho_bias),
            "--inner-bonus", str(eff_inner_bonus),
            "--data-inner-cost", str(int(data_inner_cost)),
            "--max-data-vias", str(eff_max_dv),
            "--max-acc-vias", str(eff_max_av),
            "--length-match", "1" if enable_cpp_length_match else "0",
        ]

        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
        elapsed = time.perf_counter() - t0
        segs, vias, routed = _parse_routes_txt(
            out_txt,
            board,
            neck_boxes,
            cfg_x,
            signal_layers=sig_layers,
            locked_segments=locked_segments,
            locked_vias=locked_vias,
            locked_net_ids=locked_set,
        )
        ddr_set = set(ddr_net_ids)
        unrouted = ddr_set - routed
        conflicts = _parse_stderr_conflict_count(proc.stderr)
        bend_res = count_non_obtuse_bends(segs)
        if isinstance(bend_res, tuple):
            bad_bends, total_bends = int(bend_res[0]), int(bend_res[1])
        else:
            bad_bends, total_bends = int(bend_res), 0
        via_diag = _compute_route_via_diagnostics(
            board, segs, vias, routed, locked_set, eff_exact_dv, sig_layers=sig_layers
        )
        return NativeRouteResult(
            success=(proc.returncode == 0 and not unrouted),
            topology_mode=topology_mode,
            segments=segs,
            vias=vias,
            routed_net_ids=routed,
            unrouted_net_ids=unrouted,
            locked_net_ids=locked_set,
            via_count=len(vias),
            conflict_count=conflicts,
            non_obtuse_bend_count=bad_bends,
            total_bend_count=total_bends,
            elapsed_sec=elapsed,
            exe_path=exe,
            returncode=proc.returncode,
            stderr_tail="\n".join(proc.stderr.splitlines()[-15:]),
            diagnostics={
                "cpp_length_match_ran": any(
                    line.startswith("length_match ") for line in proc.stderr.splitlines()
                ),
                "portfolio": portfolio,
                "physical_bounds_mm": physical_bounds,
                "grid_bounds_mm": grid_bounds,
                "grid_shape": [round((grid_bounds[i+2]-grid_bounds[i])*10) for i in range(2)],
                "total_ddr_nets": len(ddr_set),
                "routed_count": len(routed),
                "segment_count": len(segs),
                "via_count": len(vias),
                "neck_boxes": neck_boxes,
                "signal_layers": list(sig_layers),
                "ortho_bias": eff_ortho_bias,
                "inner_bonus": eff_inner_bonus,
                "exact_data_vias": eff_exact_dv,
                "open_r2": eff_open_r2,
                "avoid_in2_voids": avoid_in2_voids,
                "void_penalty_count": void_penalty_count,
                "softbox_pad_lateral_mm": softbox_pad_lateral_mm,
                "softbox_pad_far_mm": softbox_pad_far_mm,
                "softbox_out_penalty": eff_sb_pen,
                "hub_normal_offset_ratio": float(hub_normal_offset_ratio),
                "corridor_penalty_scale": float(corridor_penalty_scale),
                "neck_collar_scale": float(neck_collar_scale),
                **via_diag,
            },
        )
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()
