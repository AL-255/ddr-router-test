"""Python wrapper for the generalized C++17 ARM64 octilinear corridor &
atomic neighborhood rip-up router (``native_octilinear.cpp``).

Auto-compiles via MSVC ARM64 (``vcvarsarm64.bat`` + ``cl /std:c++17 /EHsc /O2``)
into a temporary cache directory outside the repository working tree.
"""

from __future__ import annotations

import hashlib
import math
import os
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

from ..model.board import BoardModel
from ..model.geometry import Point2D, TraceSegment, Via
from ..model.netlist import SignalClass
from .types import OrderedEscapeResult, SketchPlan, XPConfig, count_non_obtuse_bends

_CPP_SOURCE = Path(__file__).resolve().parent / "native_octilinear.cpp"
_LAYER_NAMES = ("F.Cu", "B.Cu")
_LAYER_TO_IDX = {"F.Cu": 0, "B.Cu": 1}

_VCVARS_CANDIDATES = (
    Path(os.environ.get("ProgramFiles", r"C:\Program Files"))
    / "Microsoft Visual Studio"
    / "18"
    / "Community"
    / "VC"
    / "Auxiliary"
    / "Build"
    / "vcvarsarm64.bat",
    Path(os.environ.get("ProgramFiles", r"C:\Program Files"))
    / "Microsoft Visual Studio"
    / "2022"
    / "Community"
    / "VC"
    / "Auxiliary"
    / "Build"
    / "vcvarsarm64.bat",
    Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"))
    / "Microsoft Visual Studio"
    / "2022"
    / "BuildTools"
    / "VC"
    / "Auxiliary"
    / "Build"
    / "vcvarsarm64.bat",
)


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


def _find_vcvarsarm64() -> Path:
    for cand in _VCVARS_CANDIDATES:
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        "Could not locate vcvarsarm64.bat for MSVC ARM64 compilation. "
        f"Checked: {[str(c) for c in _VCVARS_CANDIDATES]}"
    )


def _default_build_dir() -> Path:
    return Path(tempfile.gettempdir()) / "ddr_router_native"


def ensure_native_octilinear_binary(
    *,
    force_rebuild: bool = False,
    build_dir: Optional[Path] = None,
) -> Path:
    """Compile ``native_octilinear.cpp`` into a cached exe outside the repo."""
    if not _CPP_SOURCE.is_file():
        raise FileNotFoundError(f"Missing C++ source: {_CPP_SOURCE}")
    bdir = Path(build_dir) if build_dir is not None else _default_build_dir()
    bdir.mkdir(parents=True, exist_ok=True)
    src_bytes = _CPP_SOURCE.read_bytes()
    digest = hashlib.sha256(src_bytes).hexdigest()[:12]
    exe = bdir / f"native_octilinear_{digest}.exe"
    obj = bdir / f"native_octilinear_{digest}.obj"
    if exe.is_file() and not force_rebuild:
        return exe

    vcvars = _find_vcvarsarm64()
    pid = os.getpid()
    tmp_obj = bdir / f"native_octilinear_{digest}_{pid}.obj"
    tmp_exe = bdir / f"native_octilinear_{digest}_{pid}.exe"
    cmd_script = bdir / f"compile_{digest}_{pid}.cmd"
    cmd_script.write_text(
        "@echo off\r\n"
        f'call "{vcvars}" >nul\r\n'
        f'cl /std:c++17 /EHsc /O2 /W3 /nologo "{_CPP_SOURCE}" /Fo"{tmp_obj}" /Fe"{tmp_exe}"\r\n',
        encoding="utf-8",
    )
    proc = subprocess.run(
        ["cmd.exe", "/c", str(cmd_script)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0 or not tmp_exe.is_file():
        raise RuntimeError(
            f"MSVC ARM64 compile failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    try:
        os.replace(tmp_exe, exe)
    except OSError:
        if not exe.is_file():
            raise
    for p in (tmp_obj, cmd_script):
        try:
            p.unlink(missing_ok=True)
        except OSError:
            pass
    return exe


def _discover_ddr_net_ids(board: BoardModel) -> List[int]:
    """Return sorted HS DDR3L net IDs, supporting both 32-bit and 64-bit boards."""
    ids = set(board.ddr_groups.all_ddr_net_ids)
    # Also catch any DQ32..63 / DM4..7 / DQS4..7 nets if parsed under default 32-bit config
    for nid, ninfo in board.nets.items():
        nm = (ninfo.name or "").upper()
        if nm.startswith(("DDR_DQ", "DDR_DM", "DDR_DQS", "DDR_A", "DDR_BA", "DDR_CK",
                          "DDR_RAS", "DDR_CAS", "DDR_WE", "DDR_CS", "DDR_CKE",
                          "DDR_ODT", "DDR_DRST", "DDR_RST")):
            if "VRN" not in nm and "VRP" not in nm and "VREF" not in nm:
                ids.add(nid)
    return sorted(ids)


def _is_pair_net(name: str) -> bool:
    u = name.upper()
    return ("DQS" in u) or u.startswith("DDR_CK_") or u.startswith("CK_")


def _is_data_net(name: str) -> bool:
    u = name.upper()
    return ("DQ" in u) or ("DM" in u)


def _compute_bga_neck_boxes(
    board: BoardModel,
    *,
    open_r2: int = 6,
) -> Dict[str, Tuple[float, float, float, float]]:
    """Compute per-BGA neckdown bounding boxes (mm) from pad extents.

    When wide-pitch open-board stamping is requested (``open_r2 > 6``, e.g. ``16``
    for JLC04161H-7628), add a small fanout transition collar so dense BGA escapes
    can spread cleanly from ``0.20 mm`` pitch to ``0.40 mm`` C2C without jamming.
    """
    collar = 0.0 if open_r2 <= 6 else min(1.2, 0.10 * (open_r2 - 6))
    boxes: Dict[str, Tuple[float, float, float, float]] = {}
    for ref, fp in board.footprints.items():
        if ref not in board.bgas and not (ref.startswith("U") and len(fp.pads) >= 48):
            continue
        xs = [p.pos.x for p in fp.pads]
        ys = [p.pos.y for p in fp.pads]
        if not xs:
            continue
        pad_margin = (1.15 if ref == "U1" else 0.90) + (collar if ref == "U1" else 0.75 * collar)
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


def _order_net_pins(board: BoardModel, net_id: int, topology_mode: str) -> List[Tuple[int, int, int]]:
    """Order pads as (x_grid, y_grid, layer_idx): U1 first, DRAMs L->R, passive tail last."""
    pads = list(board.get_pads_by_net(net_id))
    u1_pads = [p for p in pads if p.footprint_ref == "U1"]
    dram_pads = sorted(
        (p for p in pads if p.footprint_ref != "U1" and p.footprint_ref.startswith("U")),
        key=lambda p: (p.pos.x, p.footprint_ref),
    )
    other_pads = sorted(
        (p for p in pads if not p.footprint_ref.startswith("U")),
        key=lambda p: (p.pos.x, p.footprint_ref),
    )
    ordered = u1_pads + dram_pads + other_pads
    if not ordered:
        ordered = pads
    out: List[Tuple[int, int, int]] = []
    for p in ordered:
        fp_layer = board.footprints[p.footprint_ref].layer if p.footprint_ref in board.footprints else "F.Cu"
        li = _LAYER_TO_IDX.get(fp_layer, 0)
        out.append((int(round(p.pos.x * 10.0)), int(round(p.pos.y * 10.0)), li))
    return out


def _extract_sketch_guidance(
    board: BoardModel,
    sketch_plan: Optional[SketchPlan],
    topology_mode: str,
    ddr_net_ids: Sequence[int],
) -> Tuple[List[Tuple[str, int, int, int, int, int, int]], List[Tuple[str, int, int, int]]]:
    """Convert SketchPlan corridors and Steiner hubs into soft native-router hints."""
    corridors: List[Tuple[str, int, int, int, int, int, int]] = []
    hubs: List[Tuple[str, int, int, int]] = []

    minx, miny, maxx, maxy = board.outline.bounds
    w_g, h_g = int(round((maxx - minx) * 10.0)), int(round((maxy - miny) * 10.0))

    sketch_hub_pts: List[Tuple[int, int, int]] = []
    if sketch_plan is not None:
        for corr in sketch_plan.corridors:
            pts = getattr(corr, "centerline", None) or getattr(corr, "spine", None)
            if not pts:
                continue
            xs = [pt.x for pt in pts]
            ys = [pt.y for pt in pts]
            pad = max(1.8, 0.5 * corr.required_width_mm + 1.0)
            x0 = max(12, int(round((min(xs) - pad) * 10.0)))
            y0 = max(12, int(round((min(ys) - pad) * 10.0)))
            x1 = min(w_g - 12, int(round((max(xs) + pad) * 10.0)))
            y1 = min(h_g - 12, int(round((max(ys) + pad) * 10.0)))
            lpref = _LAYER_TO_IDX.get(corr.layer, -1)
            corr_nids: List[int] = []
            if hasattr(corr, "members") and corr.members:
                for m in corr.members:
                    corr_nids.extend(m.net_ids)
            elif hasattr(corr, "net_ids"):
                corr_nids.extend(corr.net_ids)
            for nid in corr_nids:
                if nid in board.nets and nid in ddr_net_ids:
                    nname = board.nets[nid].name
                    corridors.append((nname, x0, y0, x1, y1, lpref, 18))
            jp = getattr(corr, "junction_point", None)
            branch_role = str(getattr(corr, "branch_role", ""))
            # Skip vtt_tail dummy junction points (fixes #277 bogus extra hub at U3 north)
            if jp is not None and branch_role != "vtt_tail":
                sketch_hub_pts.append((int(round(jp.x * 10.0)), int(round(jp.y * 10.0)), max(0, lpref)))

    # Extract Steiner hubs for t_topology (M0, M_L, M_R), star (H), or multidrop (CK x-zone spine)
    if topology_mode in ("t_topology", "star", "multidrop"):
        hub_pts: List[Tuple[int, int, int]] = []
        seen_h: Set[Tuple[int, int]] = set()
        for hx, hy, hz in sketch_hub_pts:
            if (hx, hy) not in seen_h:
                seen_h.add((hx, hy))
                hub_pts.append((hx, hy, hz))
        if not hub_pts:
            dram_refs = sorted(
                (r for r in board.footprints if r.startswith("U") and r != "U1"),
                key=lambda r: board.footprints[r].pos.x,
            )
            dram_xs = [board.footprints[r].pos.x for r in dram_refs]
            dram_y = sum(board.footprints[r].pos.y for r in dram_refs) / max(1, len(dram_refs))
            if topology_mode == "t_topology" and len(dram_xs) >= 2:
                x_mid = 0.5 * (dram_xs[0] + dram_xs[-1])
                y_m0 = max(4.0, dram_y - 13.8)
                hub_pts.append((int(round(x_mid * 10.0)), int(round(y_m0 * 10.0)), 1))
                if len(dram_xs) >= 4:
                    x_ml = 0.5 * (dram_xs[0] + dram_xs[1])
                    x_mr = 0.5 * (dram_xs[2] + dram_xs[3])
                    y_leaf = max(4.0, dram_y - 10.4)
                    hub_pts.append((int(round(x_ml * 10.0)), int(round(y_leaf * 10.0)), 1))
                    hub_pts.append((int(round(x_mr * 10.0)), int(round(y_leaf * 10.0)), 1))
            elif topology_mode == "star" and len(dram_xs) >= 2:
                x_mid = 0.5 * (dram_xs[0] + dram_xs[-1])
                u1_y = board.footprints["U1"].pos.y if "U1" in board.footprints else dram_y + 30.0
                y_h = 0.5 * (dram_y + u1_y) - 4.0
                hub_pts.append((int(round(x_mid * 10.0)), int(round(y_h * 10.0)), 1))
            elif topology_mode == "multidrop" and len(dram_xs) >= 2:
                ck_xs: List[float] = []
                for ck_name in ("DDR_CK_P", "DDR_CK_N"):
                    ck_nid = board.net_name_to_id.get(ck_name)
                    if ck_nid is None:
                        continue
                    for p in board.get_pads_by_net(ck_nid):
                        if p.footprint_ref == "U1":
                            ck_xs.append(p.pos.x)
                x_ck = (sum(ck_xs) / len(ck_xs)) if ck_xs else 0.5 * (dram_xs[0] + dram_xs[-1])
                # Clamp CK x-zone within the DRAM horizontal span
                x_ck = max(dram_xs[0], min(dram_xs[-1], x_ck))
                u1_y = board.footprints["U1"].pos.y if "U1" in board.footprints else dram_y + 25.0
                y_spine = 0.65 * dram_y + 0.35 * u1_y
                hub_pts.append((int(round(x_ck * 10.0)), int(round(y_spine * 10.0)), 1))

        acc_nids = [
            nid for nid in ddr_net_ids
            if not _is_data_net(board.nets[nid].name) and "DQS" not in board.nets[nid].name.upper()
        ]
        n_acc = max(1, len(acc_nids))
        for k_idx, nid in enumerate(acc_nids):
            nname = board.nets[nid].name
            # Stagger each net cleanly across a 0.30 mm pitch hub bar around each Steiner hub
            # so no two nets ever share one jammed single-cell anchor (fixes #277).
            off_x = int(round((k_idx - 0.5 * (n_acc - 1)) * 3.0))
            for hx, hy, hz in hub_pts:
                shx = max(14, min(w_g - 14, hx + off_x))
                hubs.append((nname, shx, hy, hz))

    return corridors, hubs


def _extract_plane_void_penalties(
    board: BoardModel,
    *,
    penalty: int = 40,
    seg_clearance_mm: float = 0.30,
) -> Tuple[
    List[Tuple[int, int, int, int, int, int]],
    List[Tuple[int, float, float, float, float, float, int]],
    List[Tuple[int, int, List[Tuple[float, float]]]],
]:
    """Extract soft outer-layer penalties mirroring In2.Cu (and In1.Cu) macro-voids.

    Returns ``(void_rects, void_segs, void_polys)`` where layer index is
    ``0`` (F.Cu, over In1.Cu voids) or ``1`` (B.Cu, over In2.Cu voids).
    """
    from shapely.geometry import Polygon

    void_rects: List[Tuple[int, int, int, int, int, int]] = []
    void_segs: List[Tuple[int, float, float, float, float, float, int]] = []
    void_polys: List[Tuple[int, int, List[Tuple[float, float]]]] = []

    ref_to_sig = (("In1.Cu", 0), ("In2.Cu", 1))
    for ref_lyr, sig_idx in ref_to_sig:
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
                                void_polys.append((sig_idx, penalty, [(float(x), float(y)) for x, y in coords]))
            # Secondary split-plane islands (>= 1.0 mm^2)
            for z in zones:
                if z.net_name == prim_net:
                    continue
                for p in z.active_polygons:
                    if p.area >= 1.0:
                        coords = list(p.exterior.coords)[:-1]
                        if len(coords) >= 3:
                            void_polys.append((sig_idx, penalty, [(float(x), float(y)) for x, y in coords]))

        # Non-primary-plane copper tracks on In2.Cu / In1.Cu carve void slots when KiCad fills zones
        for seg in board.segments:
            if seg.layer != ref_lyr:
                continue
            if prim_net_ids and seg.net_id in prim_net_ids:
                continue
            r_mm = 0.5 * seg.width_mm + seg_clearance_mm
            void_segs.append(
                (sig_idx, seg.start.x, seg.start.y, seg.end.x, seg.end.y, r_mm, penalty)
            )
    return void_rects, void_segs, void_polys


def export_board_spec(
    board: BoardModel,
    out_path: Path,
    *,
    sketch_plan: Optional[SketchPlan] = None,
    topology_mode: str = "fly_by",
    margin_mm: float = 1.2,
    max_data_vias: int = 2,
    max_acc_vias: int = 4,
    exact_data_vias: int = 0,
    open_r2: int = 6,
    avoid_in2_voids: bool = True,
    in2_void_penalty: int = 12,
    extra_soft_penalties: Optional[Sequence[Tuple[int, float, float, float, float, int]]] = None,
    locked_net_ids: Optional[Set[int]] = None,
    locked_segments: Optional[Sequence[TraceSegment]] = None,
    locked_vias: Optional[Sequence[Via]] = None,
    extra_fixed_segments: Optional[Sequence[TraceSegment]] = None,
    extra_fixed_vias: Optional[Sequence[Via]] = None,
    exclude_net_ids: Optional[Set[int]] = None,
) -> Tuple[List[int], Dict[str, Tuple[float, float, float, float]]]:
    """Export any BoardModel to ``native_octilinear.cpp`` board spec format."""
    minx, miny, maxx, maxy = board.outline.bounds
    w_g = int(round((maxx - minx) * 10.0))
    h_g = int(round((maxy - miny) * 10.0))
    m_g = int(round(margin_mm * 10.0))

    ddr_net_ids = _discover_ddr_net_ids(board)
    ddr_set = set(ddr_net_ids)
    locked_set = set(locked_net_ids or ())
    neck_boxes = _compute_bga_neck_boxes(board, open_r2=open_r2)

    # Global soft routing box spanning DRAMs + U1 active shoreline
    dram_xs = [board.footprints[r].pos.x for r in board.footprints if r.startswith("U") and r != "U1"]
    dram_ys = [board.footprints[r].pos.y for r in board.footprints if r.startswith("U") and r != "U1"]
    u1_pos = board.footprints["U1"].pos if "U1" in board.footprints else Point2D(0.5 * maxx, 0.7 * maxy)
    sb_x0 = max(margin_mm, (min(dram_xs) - 7.5) if dram_xs else margin_mm)
    sb_x1 = min(maxx - margin_mm, (max(dram_xs) + 7.5) if dram_xs else maxx - margin_mm)
    sb_y0 = max(margin_mm, min(dram_ys) - 14.5 if dram_ys else margin_mm)
    sb_y1 = min(maxy - margin_mm, u1_pos.y - 2.0)

    corridors, hubs = _extract_sketch_guidance(board, sketch_plan, topology_mode, ddr_net_ids)

    lines: List[str] = [
        f"board {w_g} {h_g} {m_g}",
        f"via_caps {max_data_vias} {max_acc_vias}",
        f"exact_data_vias {exact_data_vias}",
        f"open_r2 {open_r2}",
        f"softbox {int(round(sb_x0*10))} {int(round(sb_y0*10))} {int(round(sb_x1*10))} {int(round(sb_y1*10))} 8",
    ]
    for _ref, (x0, y0, x1, y1) in sorted(neck_boxes.items()):
        lines.append(f"neck {int(round(x0*10))} {int(round(y0*10))} {int(round(x1*10))} {int(round(y1*10))}")
    for nname, x0, y0, x1, y1, lpref, pen in corridors:
        lines.append(f"corridor {nname} {x0} {y0} {x1} {y1} {lpref} {pen}")
    for nname, hx, hy, hz in hubs:
        lines.append(f"hub {nname} {hx} {hy} {hz}")

    # Soft reference-plane macro-void avoidance penalties (e.g., In2.Cu voids -> B.Cu penalty)
    if avoid_in2_voids:
        v_rects, v_segs, v_polys = _extract_plane_void_penalties(board, penalty=in2_void_penalty)
        for li, x0g, y0g, x1g, y1g, pen in v_rects:
            lines.append(f"void_rect {li} {x0g} {y0g} {x1g} {y1g} {pen}")
        for li, ax, ay, bx, by, r_mm, pen in v_segs:
            lines.append(f"void_seg {li} {ax:.4f} {ay:.4f} {bx:.4f} {by:.4f} {r_mm:.4f} {pen}")
        for li, pen, pts in v_polys:
            pts_toks = " ".join(f"{px:.3f} {py:.3f}" for px, py in pts)
            lines.append(f"void_poly {li} {pen} {len(pts)} {pts_toks}")
    if extra_soft_penalties:
        for li, x0_mm, y0_mm, x1_mm, y1_mm, pen in extra_soft_penalties:
            x0g, y0g = int(round(x0_mm * 10.0)), int(round(y0_mm * 10.0))
            x1g, y1g = int(round(x1_mm * 10.0)), int(round(y1_mm * 10.0))
            lines.append(f"void_rect {li} {x0g} {y0g} {x1g} {y1g} {pen}")

    # Fixed footprint pads (locked nets become permanent owner=-1 keepouts)
    for fp in board.footprints.values():
        fp_layer = _LAYER_TO_IDX.get(fp.layer, 0)
        is_bga = fp.reference in board.bgas or (fp.reference.startswith("U") and len(fp.pads) >= 48)
        for p in fp.pads:
            owner = p.net_id if (p.net_id in ddr_set and p.net_id not in locked_set) else -1
            r = (p.size_mm[0] * 0.5) if is_bga else 0.41
            lines.append(
                f"fixed {fp_layer} {owner} {p.pos.x:.4f} {p.pos.y:.4f} {p.pos.x:.4f} {p.pos.y:.4f} {r:.4f}"
            )

    # Fixed pre-routed support vias and segments from board
    for v in board.vias:
        if exclude_net_ids and v.net_id in exclude_net_ids:
            continue
        lines.append(f"fixed 2 -1 {v.pos.x:.4f} {v.pos.y:.4f} {v.pos.x:.4f} {v.pos.y:.4f} {v.pad_mm * 0.5:.4f}")
    for s in board.segments:
        if s.net_id in ddr_set and (not exclude_net_ids or s.net_id not in exclude_net_ids):
            continue
        li = _LAYER_TO_IDX.get(s.layer, 3)
        lines.append(
            f"fixed {li} -1 {s.start.x:.4f} {s.start.y:.4f} {s.end.x:.4f} {s.end.y:.4f} {s.width_mm * 0.5:.4f}"
        )

    # Continuous-mm locked net copper & explicit extra_fixed keepouts (zero grid quantization!)
    for v in list(locked_vias or ()) + list(extra_fixed_vias or ()):
        lines.append(f"fixed 2 -1 {v.pos.x:.4f} {v.pos.y:.4f} {v.pos.x:.4f} {v.pos.y:.4f} {v.pad_mm * 0.5:.4f}")
    for s in list(locked_segments or ()) + list(extra_fixed_segments or ()):
        li = _LAYER_TO_IDX.get(s.layer, 3)
        lines.append(
            f"fixed {li} -1 {s.start.x:.4f} {s.start.y:.4f} {s.end.x:.4f} {s.end.y:.4f} {s.width_mm * 0.5:.4f}"
        )

    # Target nets (exclude locked nets already stamped as continuous-mm keepouts above)
    for nid in ddr_net_ids:
        if nid in locked_set:
            continue
        nname = board.nets[nid].name
        pins = _order_net_pins(board, nid, topology_mode)
        if len(pins) < 2:
            continue
        is_pair = 1 if _is_pair_net(nname) else 0
        is_data = 1 if _is_data_net(nname) or "DQS" in nname.upper() else 0
        pin_toks = " ".join(f"{x} {y} {z}" for x, y, z in pins)
        lines.append(f"net {nid} {nname} {is_pair} {is_data} {len(pins)} {pin_toks}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return ddr_net_ids, neck_boxes


def _write_locked_routes_txt(
    board: BoardModel,
    segments: Sequence[TraceSegment],
    vias: Sequence[Via],
    locked_net_ids: Set[int],
    out_path: Path,
) -> int:
    """Serialize pre-locked octilinear segments/vias to ``native_octilinear`` format."""
    lines: List[str] = []
    for nid in sorted(locked_net_ids):
        if nid not in board.nets:
            continue
        nname = board.nets[nid].name
        nsegs = [s for s in segments if s.net_id == nid and s.layer in _LAYER_TO_IDX]
        if not nsegs:
            continue
        # Emit each octilinear segment as a 2-point locked path section (zero topology risk)
        for s in nsegs:
            li = _LAYER_TO_IDX[s.layer]
            ax, ay = int(round(s.start.x * 10.0)), int(round(s.start.y * 10.0))
            bx, by = int(round(s.end.x * 10.0)), int(round(s.end.y * 10.0))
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
                vx, vy = int(round(v.pos.x * 10.0)), int(round(v.pos.y * 10.0))
                lines.append(f"{nname} {vx} {vy} 0 {vx} {vy} 1")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(lines)


def _split_segment_at_neck(
    nid: int,
    layer: str,
    p0: Point2D,
    p1: Point2D,
    is_diff: bool,
    neck_boxes: Dict[str, Tuple[float, float, float, float]],
    u1_neck_w: float,
    dram_neck_w: float,
    se_w: float,
    diff_w: float,
) -> List[TraceSegment]:
    """Assign full impedance width outside BGA neckdown boxes and neckdown inside."""
    mx, my = 0.5 * (p0.x + p1.x), 0.5 * (p0.y + p1.y)
    if _point_in_box(mx, my, neck_boxes.get("U1")):
        w = u1_neck_w
    elif any(_point_in_box(mx, my, b) for r, b in neck_boxes.items() if r != "U1"):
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
    locked_segments: Optional[Sequence[TraceSegment]] = None,
    locked_vias: Optional[Sequence[Via]] = None,
    locked_net_ids: Optional[Set[int]] = None,
) -> Tuple[List[TraceSegment], List[Via], Set[int]]:
    locked_set = set(locked_net_ids or ())
    segs: List[TraceSegment] = list(locked_segments or ())
    vias: List[Via] = list(locked_vias or ())
    seen_vias: Set[Tuple[int, int, int]] = {
        (v.net_id, int(round(v.pos.x * 100)), int(round(v.pos.y * 100))) for v in vias
    }
    routed: Set[int] = set(locked_set)

    # Use 0.090 mm neckdown on dense U1 BGAs with >= 0.50 mm pads (e.g. FFG900 1.00 mm pitch)
    # so 2 traces fit cleanly per 1.00 mm channel (0.090 trace + 0.090 space + 0.090 trace = exact);
    # maximize_safe_trace_widths restores unobstructed runs to 0.100 / 0.140 mm afterward.
    u1_pad_d = 0.0
    if "U1" in board.footprints and board.footprints["U1"].pads:
        u1_pad_d = board.footprints["U1"].pads[0].size_mm[0]
    u1_neck_w = 0.090 if u1_pad_d >= 0.50 else getattr(xcfg, "u1_neck_width_mm", 0.100)
    dram_neck_w = getattr(xcfg, "dram_neck_width_mm", 0.090)
    se_w = getattr(xcfg, "se_width_mm", 0.140)
    diff_w = getattr(xcfg, "diff_width_mm", 0.120)

    if not routes_path.is_file():
        return segs, vias, routed

    for line in routes_path.read_text(encoding="utf-8").splitlines():
        toks = line.strip().split()
        if len(toks) < 7:
            continue
        nname = toks[0]
        nid = board.net_name_to_id.get(nname)
        if nid is None or nid in locked_set:
            continue
        coords = list(map(int, toks[1:]))
        pts = [(coords[k] / 10.0, coords[k + 1] / 10.0, coords[k + 2]) for k in range(0, len(coords) - 2, 3)]
        is_diff = _is_pair_net(nname)
        for (ax, ay, az), (bx, by, bz) in zip(pts[:-1], pts[1:]):
            if az != bz:
                vkey = (nid, int(round(ax * 100)), int(round(ay * 100)))
                if vkey not in seen_vias:
                    seen_vias.add(vkey)
                    vias.append(Via(nid, Point2D(ax, ay), 0.40, 0.20))
            elif abs(ax - bx) > 1e-6 or abs(ay - by) > 1e-6:
                segs.extend(
                    _split_segment_at_neck(
                        nid, _LAYER_NAMES[az], Point2D(ax, ay), Point2D(bx, by),
                        is_diff, neck_boxes, u1_neck_w, dram_neck_w, se_w, diff_w,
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
) -> Dict[str, object]:
    """Summarize exact via counts for unlocked 2-pin data nets & ACC max path vias."""
    from collections import deque

    by_net_vias: Dict[int, List[Via]] = {}
    for v in vias:
        by_net_vias.setdefault(v.net_id, []).append(v)

    by_net_segs: Dict[int, List[TraceSegment]] = {}
    for s in segs:
        by_net_segs.setdefault(s.net_id, []).append(s)

    data_via_counts: Dict[str, int] = {}
    bad_data_via_count = 0
    acc_max_path_vias = 0

    for nid in sorted(routed_ids):
        if nid not in board.nets:
            continue
        nname = board.nets[nid].name
        nv = len(by_net_vias.get(nid, ()))
        if _is_data_net(nname) or "DQS" in nname.upper():
            if nid not in locked_set:
                data_via_counts[nname] = nv
                if exact_data_vias > 0 and nv != exact_data_vias:
                    bad_data_via_count += 1
            continue

        # ACC / CK net: compute exact per-sink U1 -> DRAM path vias via 0-1 BFS
        pads = board.get_pads_by_net(nid)
        u1_pads = [p for p in pads if p.footprint_ref == "U1"]
        dram_pads = [p for p in pads if p.footprint_ref != "U1" and p.footprint_ref.startswith("U")]
        if not u1_pads or not dram_pads:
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
            a = (vx, vy, "F.Cu")
            b = (vx, vy, "B.Cu")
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

        u1_l = board.footprints["U1"].layer if "U1" in board.footprints else "F.Cu"
        src = _snap(u1_pads[0].pos.x, u1_pads[0].pos.y, u1_l)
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
    escape_result: Optional[OrderedEscapeResult] = None,
    sketch_plan: Optional[SketchPlan] = None,
    xcfg: Optional[XPConfig] = None,
    locked_segments: Optional[Sequence[TraceSegment]] = None,
    locked_vias: Optional[Sequence[Via]] = None,
    locked_net_ids: Optional[Set[int]] = None,
    extra_fixed_segments: Optional[Sequence[TraceSegment]] = None,
    extra_fixed_vias: Optional[Sequence[Via]] = None,
    exclude_net_ids: Optional[Set[int]] = None,
    topology_mode: str = "fly_by",
    style: str = "compact",
    seed: int = 1,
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
    extra_soft_penalties: Optional[Sequence[Tuple[int, float, float, float, float, int]]] = None,
    timeout_sec: float = 180.0,
    work_dir: Optional[Path] = None,
) -> NativeRouteResult:
    """Run the generalized C++17 ARM64 octilinear router on ``board``."""
    t0 = time.perf_counter()
    cfg_x = xcfg if xcfg is not None else XPConfig()
    exe = ensure_native_octilinear_binary()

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
            sketch_plan=sketch_plan,
            topology_mode=topology_mode,
            max_data_vias=max_data_vias,
            max_acc_vias=max_acc_vias,
            exact_data_vias=exact_data_vias,
            open_r2=open_r2,
            avoid_in2_voids=avoid_in2_voids,
            in2_void_penalty=in2_void_penalty,
            extra_soft_penalties=extra_soft_penalties,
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
            "--seed", str(seed),
            "--via-cost", str(via_cost),
            "--spread", str(spread),
            "--iters", str(max_iters),
            "--refine-rounds", str(refine_rounds),
            "--mode", topology_mode,
            "--style", style,
            "--exact-data-vias", str(exact_data_vias),
            "--open-r2", str(open_r2),
            "--max-data-vias", str(max_data_vias),
            "--max-acc-vias", str(max_acc_vias),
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
        via_diag = _compute_route_via_diagnostics(board, segs, vias, routed, locked_set, exact_data_vias)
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
                "total_ddr_nets": len(ddr_set),
                "routed_count": len(routed),
                "segment_count": len(segs),
                "via_count": len(vias),
                "neck_boxes": neck_boxes,
                "exact_data_vias": exact_data_vias,
                "open_r2": open_r2,
                "avoid_in2_voids": avoid_in2_voids,
                "void_penalty_count": void_penalty_count,
                **via_diag,
            },
        )
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()
