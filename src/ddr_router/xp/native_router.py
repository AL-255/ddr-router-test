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


def _compute_bga_neck_boxes(board: BoardModel) -> Dict[str, Tuple[float, float, float, float]]:
    """Compute per-BGA neckdown bounding boxes (mm) from pad extents."""
    boxes: Dict[str, Tuple[float, float, float, float]] = {}
    for ref, fp in board.footprints.items():
        if ref not in board.bgas and not (ref.startswith("U") and len(fp.pads) >= 48):
            continue
        xs = [p.pos.x for p in fp.pads]
        ys = [p.pos.y for p in fp.pads]
        if not xs:
            continue
        pad_margin = 1.15 if ref == "U1" else 0.90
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

    # Extract Steiner hubs for t_topology (M0, M_L, M_R) or star (H)
    if topology_mode in ("t_topology", "star"):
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


def export_board_spec(
    board: BoardModel,
    out_path: Path,
    *,
    sketch_plan: Optional[SketchPlan] = None,
    topology_mode: str = "fly_by",
    margin_mm: float = 1.2,
    max_data_vias: int = 2,
    max_acc_vias: int = 4,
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
    neck_boxes = _compute_bga_neck_boxes(board)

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
        f"softbox {int(round(sb_x0*10))} {int(round(sb_y0*10))} {int(round(sb_x1*10))} {int(round(sb_y1*10))} 8",
    ]
    for _ref, (x0, y0, x1, y1) in sorted(neck_boxes.items()):
        lines.append(f"neck {int(round(x0*10))} {int(round(y0*10))} {int(round(x1*10))} {int(round(y1*10))}")
    for nname, x0, y0, x1, y1, lpref, pen in corridors:
        lines.append(f"corridor {nname} {x0} {y0} {x1} {y1} {lpref} {pen}")
    for nname, hx, hy, hz in hubs:
        lines.append(f"hub {nname} {hx} {hy} {hz}")

    # Fixed footprint pads
    for fp in board.footprints.values():
        fp_layer = _LAYER_TO_IDX.get(fp.layer, 0)
        is_bga = fp.reference in board.bgas or (fp.reference.startswith("U") and len(fp.pads) >= 48)
        for p in fp.pads:
            owner = p.net_id if p.net_id in ddr_set else -1
            r = (p.size_mm[0] * 0.5) if is_bga else 0.41
            lines.append(
                f"fixed {fp_layer} {owner} {p.pos.x:.4f} {p.pos.y:.4f} {p.pos.x:.4f} {p.pos.y:.4f} {r:.4f}"
            )

    # Fixed pre-routed support vias and segments
    for v in list(board.vias) + list(extra_fixed_vias or ()):
        if exclude_net_ids and v.net_id in exclude_net_ids:
            continue
        lines.append(f"fixed 2 -1 {v.pos.x:.4f} {v.pos.y:.4f} {v.pos.x:.4f} {v.pos.y:.4f} {v.pad_mm * 0.5:.4f}")
    for s in list(board.segments) + list(extra_fixed_segments or ()):
        if s.net_id in ddr_set and (not exclude_net_ids or s.net_id not in exclude_net_ids):
            continue
        li = _LAYER_TO_IDX.get(s.layer, 3)
        lines.append(
            f"fixed {li} -1 {s.start.x:.4f} {s.start.y:.4f} {s.end.x:.4f} {s.end.y:.4f} {s.width_mm * 0.5:.4f}"
        )

    # Target nets
    for nid in ddr_net_ids:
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


def route_with_native_octilinear(
    board: BoardModel,
    *,
    escape_result: Optional[OrderedEscapeResult] = None,
    sketch_plan: Optional[SketchPlan] = None,
    xcfg: Optional[XPConfig] = None,
    locked_segments: Optional[Sequence[TraceSegment]] = None,
    locked_vias: Optional[Sequence[Via]] = None,
    locked_net_ids: Optional[Set[int]] = None,
    topology_mode: str = "fly_by",
    style: str = "compact",
    seed: int = 1,
    via_cost: int = 420,
    spread: int = 6,
    max_iters: int = 160,
    refine_rounds: int = 4,
    max_data_vias: int = 2,
    max_acc_vias: int = 4,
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
        )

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
        ]
        if locked_set and locked_segments:
            locked_txt = wdir / "locked.txt"
            n_locked = _write_locked_routes_txt(board, locked_segments, locked_vias or (), locked_set, locked_txt)
            if n_locked > 0:
                cmd.extend(["--locked", str(locked_txt)])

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
            },
        )
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()
