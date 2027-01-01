"""KiCad 8/9/10 .kicad_pcb reader, BGA auto-detector, and DDR net classifier."""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from shapely.geometry import LineString, MultiPoint, Polygon
from shapely.ops import polygonize, unary_union

from ..config.schema import RouterConfig
from ..model.board import BGAInfo, BoardModel, Footprint, LayerInfo, NetInfo, Pad, Zone
from ..model.geometry import Point2D, TraceArc, TraceSegment, Via
from ..model.netlist import ByteLaneSpec, DDRNetGroups, DiffPairSpec, NetSpec, SignalClass
from .sexp_codec import (
    SexpList,
    find_all_children,
    find_child,
    loads_sexp,
    symbol_name,
)


def transform_local_to_world(
    fp_pos: Point2D,
    fp_rot_deg: float,
    local_pos: Point2D,
) -> Point2D:
    """Transform a footprint-local coordinate into KiCad board world coordinates.

    Verified directly against KiCad 10 pcbnew: in KiCad's Y-down coordinate frame
    with CCW-positive footprint rotation ``theta`` (degrees):
        x_w = fx + lx * cos(theta) + ly * sin(theta)
        y_w = fy - lx * sin(theta) + ly * cos(theta)
    This holds for both F.Cu and B.Cu footprints because KiCad stores B.Cu pad
    local coordinates already mirrored in the .kicad_pcb file.
    """
    rad = math.radians(fp_rot_deg)
    cos_t = math.cos(rad)
    sin_t = math.sin(rad)
    wx = fp_pos.x + local_pos.x * cos_t + local_pos.y * sin_t
    wy = fp_pos.y - local_pos.x * sin_t + local_pos.y * cos_t
    return Point2D(round(wx, 6), round(wy, 6))


def _as_str(val: object) -> str:
    sym = symbol_name(val)
    if sym is not None:
        return sym
    if isinstance(val, str):
        return val
    return str(val)


def _as_float(val: object, default: float = 0.0) -> float:
    if isinstance(val, (int, float)):
        return float(val)
    try:
        return float(str(val))
    except ValueError:
        return default


def _parse_at(node: Optional[SexpList]) -> Tuple[Point2D, float]:
    if not node or len(node) < 3:
        return Point2D(0.0, 0.0), 0.0
    x = _as_float(node[1])
    y = _as_float(node[2])
    rot = _as_float(node[3]) if len(node) >= 4 and isinstance(node[3], (int, float)) else 0.0
    return Point2D(x, y), rot


def _parse_xy_pts(pts_node: Optional[SexpList]) -> List[Tuple[float, float]]:
    if not pts_node:
        return []
    coords: List[Tuple[float, float]] = []
    for child in pts_node[1:]:
        if isinstance(child, list) and child and symbol_name(child[0]) == "xy" and len(child) >= 3:
            coords.append((_as_float(child[1]), _as_float(child[2])))
    return coords


def _parse_uuid(node: Sequence[object]) -> Optional[str]:
    u = find_child(node, "uuid") or find_child(node, "tstamp")
    if u and len(u) >= 2:
        return _as_str(u[1])
    return None


def _parse_footprint(node: SexpList, nets: Dict[int, NetInfo]) -> Footprint:
    lib_id = _as_str(node[1]) if len(node) >= 2 else ""
    layer_node = find_child(node, "layer")
    fp_layer = _as_str(layer_node[1]) if layer_node and len(layer_node) >= 2 else "F.Cu"
    fp_pos, fp_rot = _parse_at(find_child(node, "at"))

    ref = ""
    val = ""
    for prop in find_all_children(node, "property"):
        if len(prop) >= 3:
            key = _as_str(prop[1])
            if key == "Reference":
                ref = _as_str(prop[2])
            elif key == "Value":
                val = _as_str(prop[2])
    # KiCad 6/7 fallback
    if not ref or not val:
        for ft in find_all_children(node, "fp_text"):
            if len(ft) >= 3:
                kind = _as_str(ft[1])
                if kind == "reference" and not ref:
                    ref = _as_str(ft[2])
                elif kind == "value" and not val:
                    val = _as_str(ft[2])

    pads: List[Pad] = []
    for pnode in find_all_children(node, "pad"):
        if len(pnode) < 4:
            continue
        pnum = _as_str(pnode[1])
        ptype = _as_str(pnode[2])
        pshape = _as_str(pnode[3])
        local_pos, pad_rot = _parse_at(find_child(pnode, "at"))
        world_pos = transform_local_to_world(fp_pos, fp_rot, local_pos)

        size_node = find_child(pnode, "size")
        sx = _as_float(size_node[1]) if size_node and len(size_node) >= 3 else 0.0
        sy = _as_float(size_node[2]) if size_node and len(size_node) >= 3 else 0.0

        layers_node = find_child(pnode, "layers")
        pad_layers = (
            tuple(_as_str(x) for x in layers_node[1:]) if layers_node else (fp_layer,)
        )

        net_node = find_child(pnode, "net")
        if net_node and len(net_node) >= 2:
            net_id = int(_as_float(net_node[1]))
            net_name = (
                _as_str(net_node[2])
                if len(net_node) >= 3
                else (nets[net_id].name if net_id in nets else "")
            )
        else:
            net_id = 0
            net_name = ""

        drill_node = find_child(pnode, "drill")
        drill_mm = 0.0
        if drill_node and len(drill_node) >= 2:
            for item in drill_node[1:]:
                if isinstance(item, (int, float)):
                    drill_mm = float(item)
                    break

        is_tht_pad = (ptype in ("thru_hole", "np_thru_hole")) or (drill_mm > 0.0)
        has_cu_layer = any(lyr == "*.Cu" or lyr.endswith(".Cu") for lyr in pad_layers)
        if not is_tht_pad and net_id == 0 and pad_layers and not has_cu_layer:
            # Skip non-copper, non-drilled auxiliary stencil/mask apertures (e.g. R_0201 F.Paste splits)
            continue

        pads.append(
            Pad(
                footprint_ref=ref,
                number=pnum,
                pad_type=ptype,
                shape=pshape,
                pos=world_pos,
                local_pos=local_pos,
                size_mm=(sx, sy),
                rotation_deg=pad_rot,
                layers=pad_layers,
                net_id=net_id,
                net_name=net_name,
                drill_mm=drill_mm,
            )
        )

    courtyard = _extract_courtyard(node, fp_pos, fp_rot, pads)
    return Footprint(
        reference=ref,
        value=val,
        library_id=lib_id,
        layer=fp_layer,
        pos=fp_pos,
        rotation_deg=fp_rot,
        pads=pads,
        uuid=_parse_uuid(node),
        courtyard=courtyard,
    )


def _extract_courtyard(
    fp_node: SexpList,
    fp_pos: Point2D,
    fp_rot: float,
    pads: Sequence[Pad],
) -> Optional[Polygon]:
    """Extract footprint courtyard polygon in world coordinates."""
    polys: List[Polygon] = []
    lines: List[LineString] = []

    for rect in find_all_children(fp_node, "fp_rect"):
        lyr = find_child(rect, "layer")
        if not lyr or "CrtYd" not in _as_str(lyr[1]):
            continue
        s = find_child(rect, "start")
        e = find_child(rect, "end")
        if s and e and len(s) >= 3 and len(e) >= 3:
            x0, y0 = _as_float(s[1]), _as_float(s[2])
            x1, y1 = _as_float(e[1]), _as_float(e[2])
            corners = [
                transform_local_to_world(fp_pos, fp_rot, Point2D(x0, y0)).as_tuple(),
                transform_local_to_world(fp_pos, fp_rot, Point2D(x1, y0)).as_tuple(),
                transform_local_to_world(fp_pos, fp_rot, Point2D(x1, y1)).as_tuple(),
                transform_local_to_world(fp_pos, fp_rot, Point2D(x0, y1)).as_tuple(),
            ]
            poly = Polygon(corners)
            if poly.is_valid and poly.area > 0:
                polys.append(poly)

    for fp_poly in find_all_children(fp_node, "fp_poly"):
        lyr = find_child(fp_poly, "layer")
        if not lyr or "CrtYd" not in _as_str(lyr[1]):
            continue
        pts = _parse_xy_pts(find_child(fp_poly, "pts"))
        if len(pts) >= 3:
            wpts = [
                transform_local_to_world(fp_pos, fp_rot, Point2D(x, y)).as_tuple()
                for x, y in pts
            ]
            poly = Polygon(wpts)
            if poly.is_valid and poly.area > 0:
                polys.append(poly)

    for fl in find_all_children(fp_node, "fp_line"):
        lyr = find_child(fl, "layer")
        if not lyr or "CrtYd" not in _as_str(lyr[1]):
            continue
        s = find_child(fl, "start")
        e = find_child(fl, "end")
        if s and e and len(s) >= 3 and len(e) >= 3:
            p0 = transform_local_to_world(fp_pos, fp_rot, Point2D(_as_float(s[1]), _as_float(s[2])))
            p1 = transform_local_to_world(fp_pos, fp_rot, Point2D(_as_float(e[1]), _as_float(e[2])))
            lines.append(LineString([p0.as_tuple(), p1.as_tuple()]))

    if lines:
        for p in polygonize(lines):
            if p.area > 0:
                polys.append(p)

    if polys:
        merged = unary_union(polys)
        return merged.envelope if not isinstance(merged, Polygon) else merged

    if pads:
        xs = [p.pos.x for p in pads]
        ys = [p.pos.y for p in pads]
        max_r = max(max(p.size_mm) / 2.0 for p in pads) + 0.25
        return Polygon(
            [
                (min(xs) - max_r, min(ys) - max_r),
                (max(xs) + max_r, min(ys) - max_r),
                (max(xs) + max_r, max(ys) + max_r),
                (min(xs) - max_r, max(ys) + max_r),
            ]
        )
    return None


def _parse_outline(ast: SexpList) -> Optional[Polygon]:
    """Extract board Edge.Cuts polygon from gr_rect, gr_poly, or gr_line loops."""
    for rect in find_all_children(ast, "gr_rect"):
        lyr = find_child(rect, "layer")
        if lyr and _as_str(lyr[1]) == "Edge.Cuts":
            s = find_child(rect, "start")
            e = find_child(rect, "end")
            if s and e and len(s) >= 3 and len(e) >= 3:
                x0, y0 = _as_float(s[1]), _as_float(s[2])
                x1, y1 = _as_float(e[1]), _as_float(e[2])
                return Polygon([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])

    for poly_node in find_all_children(ast, "gr_poly"):
        lyr = find_child(poly_node, "layer")
        if lyr and _as_str(lyr[1]) == "Edge.Cuts":
            pts = _parse_xy_pts(find_child(poly_node, "pts"))
            if len(pts) >= 3:
                return Polygon(pts)

    edge_lines: List[LineString] = []
    for gl in find_all_children(ast, "gr_line"):
        lyr = find_child(gl, "layer")
        if lyr and _as_str(lyr[1]) == "Edge.Cuts":
            s = find_child(gl, "start")
            e = find_child(gl, "end")
            if s and e and len(s) >= 3 and len(e) >= 3:
                edge_lines.append(
                    LineString(
                        [
                            (_as_float(s[1]), _as_float(s[2])),
                            (_as_float(e[1]), _as_float(e[2])),
                        ]
                    )
                )
    if edge_lines:
        polys = list(polygonize(edge_lines))
        if polys:
            return max(polys, key=lambda p: p.area)
    return None


def _parse_zone(node: SexpList, nets: Dict[int, NetInfo]) -> Optional[Zone]:
    net_node = find_child(node, "net")
    net_id = int(_as_float(net_node[1])) if net_node and len(net_node) >= 2 else 0
    net_name_node = find_child(node, "net_name")
    net_name = (
        _as_str(net_name_node[1])
        if net_name_node and len(net_name_node) >= 2
        else (nets[net_id].name if net_id in nets else "")
    )
    lyr_node = find_child(node, "layer") or find_child(node, "layers")
    layer = _as_str(lyr_node[1]) if lyr_node and len(lyr_node) >= 2 else ""

    poly_node = find_child(node, "polygon")
    outline_pts = _parse_xy_pts(find_child(poly_node, "pts")) if poly_node else []
    if len(outline_pts) < 3:
        return None
    outline = Polygon(outline_pts)

    filled: List[Polygon] = []
    for fp_node in find_all_children(node, "filled_polygon"):
        pts = _parse_xy_pts(find_child(fp_node, "pts"))
        if len(pts) >= 3:
            p = Polygon(pts)
            if not p.is_valid:
                p = p.buffer(0)
            if p.area > 0:
                if isinstance(p, Polygon):
                    filled.append(p)
                else:
                    filled.extend(list(p.geoms))

    return Zone(
        net_id=net_id,
        net_name=net_name,
        layer=layer,
        outline=outline,
        filled_polygons=filled,
        uuid=_parse_uuid(node),
    )


def detect_bgas(
    footprints: Dict[str, Footprint],
    collar_margin_mm: float = 0.50,
    min_bga_pads: int = 16,
) -> Dict[str, BGAInfo]:
    """Auto-detect BGA footprints from SMD pad lattice geometry."""
    bgas: Dict[str, BGAInfo] = {}
    for ref, fp in footprints.items():
        smd_pads = [p for p in fp.pads if p.pad_type == "smd"]
        if len(smd_pads) < min_bga_pads:
            continue
        # Require majority circular/square pads typical of BGA balls
        square_like = [
            p
            for p in smd_pads
            if p.size_mm[0] > 0 and abs(p.size_mm[0] - p.size_mm[1]) <= 0.05
        ]
        if len(square_like) < 0.8 * len(smd_pads):
            continue

        coords = np.array([[p.pos.x, p.pos.y] for p in square_like], dtype=float)
        # Compute nearest-neighbor distance for each pad
        diff = coords[:, None, :] - coords[None, :, :]
        dists = np.hypot(diff[:, :, 0], diff[:, :, 1])
        np.fill_diagonal(dists, np.inf)
        nn = np.min(dists, axis=1)
        pitch = float(np.median(nn))
        if not (0.35 <= pitch <= 1.50):
            continue
        # Check lattice regularity: >= 75% of pads share the median pitch
        regular_frac = float(np.mean(np.abs(nn - pitch) <= 0.06))
        if regular_frac < 0.75:
            continue

        min_x = float(np.min(coords[:, 0]))
        min_y = float(np.min(coords[:, 1]))
        max_x = float(np.max(coords[:, 0]))
        max_y = float(np.max(coords[:, 1]))

        ball_grid: Dict[Tuple[int, int], Pad] = {}
        max_r = 0
        max_c = 0
        for p in square_like:
            c = int(round((p.pos.x - min_x) / pitch))
            r = int(round((p.pos.y - min_y) / pitch))
            ball_grid[(r, c)] = p
            max_r = max(max_r, r)
            max_c = max(max_c, c)

        # Require at least a 3x3 2D array (rules out 1D/2-row headers/QFN)
        unique_rows = len({r for r, _ in ball_grid})
        unique_cols = len({c for _, c in ball_grid})
        if unique_rows < 3 or unique_cols < 3:
            continue

        pad_diam = float(np.median([p.size_mm[0] for p in square_like]))
        courtyard = fp.courtyard
        if courtyard is None:
            half = pad_diam / 2.0 + 0.25
            courtyard = Polygon(
                [
                    (min_x - half, min_y - half),
                    (max_x + half, min_y - half),
                    (max_x + half, max_y + half),
                    (min_x - half, max_y + half),
                ]
            )
        neckdown_collar = courtyard.buffer(collar_margin_mm)

        bgas[ref] = BGAInfo(
            footprint_ref=ref,
            pitch_mm=round(pitch, 4),
            pad_diameter_mm=round(pad_diam, 4),
            center=Point2D(0.5 * (min_x + max_x), 0.5 * (min_y + max_y)),
            bbox=(min_x, min_y, max_x, max_y),
            courtyard=courtyard,
            neckdown_collar=neckdown_collar,
            ball_grid=ball_grid,
            num_rows=max_r + 1,
            num_cols=max_c + 1,
        )
    return bgas


_RE_BUS_PREFIX = re.compile(
    r"^(?:(?:CH\d+|MC\d*|DDR[234L]*|LPDDR\d*|MEM|DRAM|M)[_.\-]+)+",
    re.IGNORECASE,
)
_RE_JEDEC_DQS_A = re.compile(
    r"^(?:(U|L)DQS|DQS(\d*))(?:[_.\-]*([PNTC])|([+\-]))$",
    re.IGNORECASE,
)
_RE_JEDEC_DQS_B = re.compile(
    r"^DQS[_.\-]*([PNTC])(\d*)$",
    re.IGNORECASE,
)
_RE_JEDEC_CK_A = re.compile(
    r"^(?:CK|CLK)(\d*)(?:[_.\-]*([PNTC])|([+\-]))$",
    re.IGNORECASE,
)
_RE_JEDEC_CK_B = re.compile(
    r"^(?:CK|CLK)[_.\-]*([PNTC])(\d*)$",
    re.IGNORECASE,
)
_RE_JEDEC_DM = re.compile(
    r"^(?:(U|L)D(?:Q)?M|D(?:Q)?M(\d*))(?:[_.\-]*(?:B|N|#))?$",
    re.IGNORECASE,
)
_RE_JEDEC_DQ = re.compile(
    r"^DQ[_.\-]*\[?(\d+)\]?$",
    re.IGNORECASE,
)
_RE_JEDEC_RST = re.compile(
    r"^(?:DRST|RESET|RST)(?:[_.\-]*(?:B|N|#))?$",
    re.IGNORECASE,
)
_RE_JEDEC_ADDR = re.compile(
    r"^(?:A|ADDR)[_.\-]*\[?(\d+)\]?$",
    re.IGNORECASE,
)
_RE_JEDEC_BANK = re.compile(
    r"^(?:BA|BG)[_.\-]*\[?(\d+)\]?$",
    re.IGNORECASE,
)
_RE_JEDEC_CTRL = re.compile(
    r"^(?:RAS|CAS|WE|CS|CKE|ODT|ACT|PAR)(?:\d*)(?:[_.\-]*(?:B|N|#))?$",
    re.IGNORECASE,
)


def _strip_net_hierarchy_and_prefix(name: str) -> Tuple[str, str]:
    """Strip hierarchical ``/sheet/.../`` path and optional bus prefix (``DDR_``, ``MEM_``, etc.)."""
    leaf = name.strip().rsplit("/", 1)[-1].strip()
    stem = _RE_BUS_PREFIX.sub("", leaf)
    return leaf, stem


def _classify_jedec_stem(
    leaf: str,
    stem: str,
) -> Optional[Tuple[SignalClass, Optional[int], Optional[str]]]:
    """Universal JEDEC DDR signal classifier returning ``(signal_class, index, polarity)``."""
    lu = leaf.upper()
    su = stem.upper()
    if not su:
        return None
    if lu in {"GND", "VSS", "VSSQ", "DGND", "AGND"} or lu.startswith("GND"):
        return None
    if any(
        tok in lu
        for tok in (
            "VTT",
            "VREF",
            "VRN",
            "VRP",
            "ZQ",
            "VDD",
            "VCC",
            "1V35",
            "1V5",
            "1V2",
            "1V8",
            "2V5",
            "3V3",
            "PWR",
        )
    ):
        return None

    m = _RE_JEDEC_DQS_A.match(su)
    if m:
        ul, digits, pntc, pm = m.groups()
        lane = 1 if (ul and ul.upper() == "U") else (0 if ul else (int(digits) if digits else 0))
        raw_pol = (pntc or pm or "P").upper()
        pol = "P" if raw_pol in ("P", "T", "+") else "N"
        return (SignalClass.DDR_DQS, lane, pol)

    m = _RE_JEDEC_DQS_B.match(su)
    if m:
        pntc, digits = m.groups()
        lane = int(digits) if digits else 0
        pol = "P" if pntc.upper() in ("P", "T") else "N"
        return (SignalClass.DDR_DQS, lane, pol)

    m = _RE_JEDEC_CK_A.match(su)
    if m:
        digits, pntc, pm = m.groups()
        ck_idx = int(digits) if digits else 0
        raw_pol = (pntc or pm or "P").upper()
        pol = "P" if raw_pol in ("P", "T", "+") else "N"
        return (SignalClass.DDR_CK, ck_idx, pol)

    m = _RE_JEDEC_CK_B.match(su)
    if m:
        pntc, digits = m.groups()
        ck_idx = int(digits) if digits else 0
        pol = "P" if pntc.upper() in ("P", "T") else "N"
        return (SignalClass.DDR_CK, ck_idx, pol)

    m = _RE_JEDEC_DM.match(su)
    if m:
        ul, digits = m.groups()
        lane = 1 if (ul and ul.upper() == "U") else (0 if ul else (int(digits) if digits else 0))
        return (SignalClass.DDR_DM, lane, None)

    m = _RE_JEDEC_DQ.match(su)
    if m:
        bit = int(m.group(1))
        return (SignalClass.DDR_DQ, bit // 8, None)

    if _RE_JEDEC_RST.match(su):
        return (SignalClass.DDR_RST, None, None)

    m = _RE_JEDEC_ADDR.match(su)
    if m and 0 <= int(m.group(1)) <= 20:
        return (SignalClass.DDR_ACC, None, None)

    m = _RE_JEDEC_BANK.match(su)
    if m and 0 <= int(m.group(1)) <= 7:
        return (SignalClass.DDR_ACC, None, None)

    if _RE_JEDEC_CTRL.match(su):
        return (SignalClass.DDR_ACC, None, None)

    return None


def _auto_resolve_source_ref_from_footprints(
    footprints: Optional[Dict[str, Footprint]],
    bgas: Optional[Dict[str, BGAInfo]],
    configured_src: str,
    hs_net_ids: Sequence[int],
    byte_lane_net_ids: Sequence[int] = (),
) -> str:
    """Auto-resolve controller/SoC footprint reference from DDR net connectivity & BGA geometry."""
    if not footprints:
        return configured_src
    if configured_src and configured_src in footprints:
        return configured_src

    hs_set = set(hs_net_ids)
    bl_set = set(byte_lane_net_ids)
    bga_map = bgas or {}

    candidates = [
        ref for ref, fp in footprints.items() if ref in bga_map or len(fp.pads) >= 8
    ]
    if not candidates:
        candidates = [ref for ref, fp in footprints.items() if len(fp.pads) > 2]
    if not candidates:
        candidates = list(footprints.keys())

    def _rank(ref: str) -> Tuple[int, int, int, int, int, str]:
        fp = footprints[ref]
        pad_nids = {p.net_id for p in fp.pads if p.net_id > 0}
        hs_cnt = len(pad_nids & hs_set)
        bl_cnt = len(pad_nids & bl_set)
        is_bga = 1 if ref in bga_map else 0
        meta = f"{ref} {fp.value} {fp.library_id}".upper()
        ctrl_hint = (
            1
            if any(
                tok in meta
                for tok in ("CTRL", "SOC", "FPGA", "CPU", "MCU", "PROC", "ZYNQ", "KINTEX", "XC7")
            )
            else 0
        )
        dram_pen = (
            1
            if any(tok in meta for tok in ("MT41", "DDR3", "DDR4", "SDRAM", "DRAM", "FBGA-96"))
            else 0
        )
        return (-hs_cnt, -bl_cnt, -is_bga, -len(fp.pads), -(ctrl_hint - dram_pen), ref)

    return min(candidates, key=_rank)


def classify_ddr_nets(
    nets: Dict[int, NetInfo],
    config: RouterConfig,
    footprints: Optional[Dict[str, Footprint]] = None,
    bgas: Optional[Dict[str, BGAInfo]] = None,
) -> DDRNetGroups:
    """Classify all PCB nets into DDR byte lanes, ACC, CK, RST, and power/GND groups."""
    groups = DDRNetGroups()
    if not config.net_groups.infer_unlisted_nets:
        groups.explicit_source = config.topology.addr_cmd_ctrl_clock.source_ref
        groups.explicit_drams = list(config.topology.addr_cmd_ctrl_clock.dram_order)
    name_to_id = {info.name: nid for nid, info in nets.items()}
    dram_order_set = set(config.topology.addr_cmd_ctrl_clock.dram_order)

    # 1. Explicit Clock pairs from config
    clock_assigned: Dict[int, Tuple[str, str, int]] = {}
    used_clock_names: set[str] = set()
    for cp in config.net_groups.clock_pairs:
        pid = name_to_id.get(cp.pos)
        nid = name_to_id.get(cp.neg)
        if pid is not None and nid is not None:
            spec = DiffPairSpec(
                name=cp.name,
                signal_class=SignalClass.DDR_CK,
                pos_net_id=pid,
                neg_net_id=nid,
                pos_name=cp.pos,
                neg_name=cp.neg,
                group_id="CLOCK",
            )
            groups.clock_pairs.append(spec)
            used_clock_names.add(cp.name)
            clock_assigned[pid] = (cp.name, "P", nid)
            clock_assigned[nid] = (cp.name, "N", pid)

    # 2. Explicit Byte lanes (DQS, DM, DQ) from config
    lane_assigned: Dict[int, Tuple[SignalClass, int, Optional[Tuple[str, str, int]]]] = {}
    lane_dqs_specs: Dict[int, Optional[DiffPairSpec]] = {}
    lane_dm_ids: Dict[int, Optional[int]] = {}
    lane_dq_ids: Dict[int, List[int]] = {}
    lane_cfg_dram: Dict[int, str] = {}

    for bl in config.net_groups.byte_lanes:
        lane_cfg_dram[bl.id] = bl.dram
        dqs_pid = name_to_id.get(bl.dqs_p)
        dqs_nid = name_to_id.get(bl.dqs_n)
        dqs_spec: Optional[DiffPairSpec] = None
        if dqs_pid is not None and dqs_nid is not None:
            dqs_spec = DiffPairSpec(
                name=f"DQS{bl.id}",
                signal_class=SignalClass.DDR_DQS,
                pos_net_id=dqs_pid,
                neg_net_id=dqs_nid,
                pos_name=bl.dqs_p,
                neg_name=bl.dqs_n,
                group_id=f"BYTE{bl.id}",
                byte_lane_id=bl.id,
            )
            lane_assigned[dqs_pid] = (SignalClass.DDR_DQS, bl.id, (dqs_spec.name, "P", dqs_nid))
            lane_assigned[dqs_nid] = (SignalClass.DDR_DQS, bl.id, (dqs_spec.name, "N", dqs_pid))

        dm_id = name_to_id.get(bl.dm) if bl.dm else None
        if dm_id is not None:
            lane_assigned[dm_id] = (SignalClass.DDR_DM, bl.id, None)

        dq_regex = re.compile(bl.dq_pattern)
        dq_ids: List[int] = []
        for nid, info in sorted(nets.items()):
            if dq_regex.match(info.name):
                dq_ids.append(nid)
                lane_assigned[nid] = (SignalClass.DDR_DQ, bl.id, None)

        if dqs_spec is not None or dm_id is not None or dq_ids:
            lane_dqs_specs[bl.id] = dqs_spec
            lane_dm_ids[bl.id] = dm_id
            lane_dq_ids[bl.id] = dq_ids

    acc_regexes = [re.compile(pat) for pat in config.net_groups.acc_patterns]
    rst_names = set(config.topology.async_reset.nets)
    rst_assigned: set[int] = set()
    acc_assigned: set[int] = set()
    for nid, info in sorted(nets.items()):
        if nid in clock_assigned or nid in lane_assigned:
            continue
        if info.name in rst_names:
            rst_assigned.add(nid)
        elif any(rx.match(info.name) for rx in acc_regexes):
            acc_assigned.add(nid)

    # 2.5. Universal JEDEC regex fallback for hierarchical /sheet/ or custom net naming
    fb_ck_by_idx: Dict[int, Dict[str, Tuple[int, str]]] = {}
    fb_dqs_by_lane: Dict[int, Dict[str, Tuple[int, str]]] = {}

    for nid, info in sorted(nets.items()) if config.net_groups.infer_unlisted_nets else ():
        if nid <= 0 or nid in clock_assigned or nid in lane_assigned or nid in rst_assigned or nid in acc_assigned:
            continue
        leaf, stem = _strip_net_hierarchy_and_prefix(info.name)
        jedec = _classify_jedec_stem(leaf, stem)
        if jedec is None:
            continue
        scls, idx_val, pol = jedec
        if scls == SignalClass.DDR_CK and pol is not None:
            ck_idx = idx_val if idx_val is not None else 0
            fb_ck_by_idx.setdefault(ck_idx, {}).setdefault(pol, (nid, info.name))
        elif scls == SignalClass.DDR_DQS and pol is not None:
            lid = idx_val if idx_val is not None else 0
            fb_dqs_by_lane.setdefault(lid, {}).setdefault(pol, (nid, info.name))
        elif scls == SignalClass.DDR_DM:
            lid = idx_val if idx_val is not None else 0
            if lane_dm_ids.get(lid) is None:
                lane_dm_ids[lid] = nid
                lane_dq_ids.setdefault(lid, [])
                lane_assigned[nid] = (SignalClass.DDR_DM, lid, None)
        elif scls == SignalClass.DDR_DQ:
            lid = idx_val if idx_val is not None else 0
            lane_dq_ids.setdefault(lid, []).append(nid)
            lane_assigned[nid] = (SignalClass.DDR_DQ, lid, None)
        elif scls == SignalClass.DDR_RST:
            rst_assigned.add(nid)
        elif scls == SignalClass.DDR_ACC:
            acc_assigned.add(nid)

    for ck_idx, pol_map in sorted(fb_ck_by_idx.items()):
        if "P" in pol_map and "N" in pol_map:
            pid, pname = pol_map["P"]
            nnid, nname = pol_map["N"]
            cname = "CK" if (ck_idx == 0 and "CK" not in used_clock_names) else f"CK{ck_idx}"
            used_clock_names.add(cname)
            spec = DiffPairSpec(
                name=cname,
                signal_class=SignalClass.DDR_CK,
                pos_net_id=pid,
                neg_net_id=nnid,
                pos_name=pname,
                neg_name=nname,
                group_id="CLOCK",
            )
            groups.clock_pairs.append(spec)
            clock_assigned[pid] = (cname, "P", nnid)
            clock_assigned[nnid] = (cname, "N", pid)

    for lid, pol_map in sorted(fb_dqs_by_lane.items()):
        if lane_dqs_specs.get(lid) is None and "P" in pol_map and "N" in pol_map:
            pid, pname = pol_map["P"]
            nnid, nname = pol_map["N"]
            dqs_spec = DiffPairSpec(
                name=f"DQS{lid}",
                signal_class=SignalClass.DDR_DQS,
                pos_net_id=pid,
                neg_net_id=nnid,
                pos_name=pname,
                neg_name=nname,
                group_id=f"BYTE{lid}",
                byte_lane_id=lid,
            )
            lane_dqs_specs[lid] = dqs_spec
            lane_dq_ids.setdefault(lid, [])
            lane_assigned[pid] = (SignalClass.DDR_DQS, lid, (dqs_spec.name, "P", nnid))
            lane_assigned[nnid] = (SignalClass.DDR_DQS, lid, (dqs_spec.name, "N", pid))

    # Auto-resolve source_ref from net connectivity / BGA geometry when configured "U1" is absent
    all_hs_nids = (
        set(clock_assigned.keys())
        | set(lane_assigned.keys())
        | rst_assigned
        | acc_assigned
    )
    src_ref = _auto_resolve_source_ref_from_footprints(
        footprints,
        bgas,
        config.topology.addr_cmd_ctrl_clock.source_ref,
        list(all_hs_nids),
        list(lane_assigned.keys()),
    )

    # Pre-index net_id -> non-source DRAM candidate references for ByteLaneSpec.dram_ref
    net_to_dram_refs: Dict[int, List[str]] = {}
    if footprints:
        bga_set = set(bgas.keys()) if bgas else set()
        dram_cands = [
            ref
            for ref, fp in footprints.items()
            if ref != src_ref and (ref in bga_set or ref in dram_order_set or len(fp.pads) >= 16)
        ]
        if not dram_cands:
            dram_cands = [
                ref for ref, fp in footprints.items() if ref != src_ref and len(fp.pads) >= 4
            ]
        for ref in dram_cands:
            for pad in footprints[ref].pads:
                if pad.net_id > 0:
                    net_to_dram_refs.setdefault(pad.net_id, []).append(ref)

    all_lane_ids = sorted(
        set(lane_dqs_specs.keys()) | set(lane_dm_ids.keys()) | set(lane_dq_ids.keys())
    )
    for lid in all_lane_ids:
        dqs_spec = lane_dqs_specs.get(lid)
        dm_id = lane_dm_ids.get(lid)
        dq_ids = lane_dq_ids.get(lid, [])
        if dqs_spec is None and dm_id is None and not dq_ids:
            continue
        cfg_dram = lane_cfg_dram.get(lid, f"U{2 + lid // 2}")
        resolved_dram = cfg_dram
        if net_to_dram_refs and config.net_groups.infer_unlisted_nets:
            lane_nids = list(dq_ids)
            if dm_id is not None:
                lane_nids.append(dm_id)
            if dqs_spec is not None:
                lane_nids.extend([dqs_spec.pos_net_id, dqs_spec.neg_net_id])
            counts: Dict[str, int] = {}
            for lnid in lane_nids:
                for dref in net_to_dram_refs.get(lnid, ()):
                    counts[dref] = counts.get(dref, 0) + 1
            if counts:
                resolved_dram = max(counts.items(), key=lambda kv: (kv[1], kv[0] == cfg_dram))[0]
        groups.byte_lanes[lid] = ByteLaneSpec(
            lane_id=lid,
            dram_ref=resolved_dram,
            dqs_pair=dqs_spec,
            dm_net_id=dm_id,
            dq_net_ids=dq_ids,
        )

    # 3. Classify every net
    for nid, info in nets.items():
        name = info.name
        leaf, _ = _strip_net_hierarchy_and_prefix(name)
        upper = leaf.upper()
        if nid in clock_assigned:
            pair_name, pol, partner = clock_assigned[nid]
            ns = NetSpec(
                net_id=nid,
                name=name,
                signal_class=SignalClass.DDR_CK,
                group_id="CLOCK",
                diff_pair_name=pair_name,
                diff_polarity=pol,
                diff_partner_net_id=partner,
            )
        elif nid in lane_assigned:
            scls, lane_id, diff_info = lane_assigned[nid]
            ns = NetSpec(
                net_id=nid,
                name=name,
                signal_class=scls,
                group_id=f"BYTE{lane_id}",
                byte_lane_id=lane_id,
                diff_pair_name=diff_info[0] if diff_info else None,
                diff_polarity=diff_info[1] if diff_info else None,
                diff_partner_net_id=diff_info[2] if diff_info else None,
            )
        elif nid in rst_assigned:
            ns = NetSpec(net_id=nid, name=name, signal_class=SignalClass.DDR_RST, group_id="RST")
            groups.reset_net_ids.append(nid)
        elif nid in acc_assigned:
            ns = NetSpec(net_id=nid, name=name, signal_class=SignalClass.DDR_ACC, group_id="ACC")
            groups.acc_net_ids.append(nid)
        elif upper in {"GND", "VSS", "VSSQ", "DGND", "AGND"} or upper.startswith("GND"):
            ns = NetSpec(net_id=nid, name=name, signal_class=SignalClass.GND, group_id="GND")
            groups.gnd_net_ids.add(nid)
        elif "VTT" in upper:
            ns = NetSpec(net_id=nid, name=name, signal_class=SignalClass.VTT, group_id="VTT")
            groups.vtt_net_ids.add(nid)
        elif "VREF" in upper:
            ns = NetSpec(net_id=nid, name=name, signal_class=SignalClass.VREF, group_id="VREF")
            groups.vref_net_ids.add(nid)
        elif any(tok in upper for tok in ("VDD", "VCC", "1V35", "1V5", "1V2", "1V8", "2V5", "3V3", "PWR")):
            ns = NetSpec(net_id=nid, name=name, signal_class=SignalClass.POWER, group_id="PWR")
            groups.power_net_ids.add(nid)
        else:
            ns = NetSpec(net_id=nid, name=name, signal_class=SignalClass.OTHER, group_id="OTHER")

        groups.specs_by_id[nid] = ns
        groups.specs_by_name[name] = ns

    return groups


def read_kicad_pcb(
    path: Union[str, Path],
    config: Optional[RouterConfig] = None,
) -> BoardModel:
    """Parse a KiCad 8/9/10 ``.kicad_pcb`` file into a canonical ``BoardModel``."""
    cfg = config if config is not None else RouterConfig()
    pcb_path = Path(path)
    ast = loads_sexp(pcb_path.read_text(encoding="utf-8"))
    if not ast or symbol_name(ast[0]) != "kicad_pcb":
        raise ValueError(f"Not a valid KiCad PCB file: {pcb_path}")

    board = BoardModel(source_path=str(pcb_path))

    ver_node = find_child(ast, "version")
    if ver_node and len(ver_node) >= 2:
        board.kicad_version = int(_as_float(ver_node[1], 20241229))

    gen_node = find_child(ast, "general")
    if gen_node:
        th = find_child(gen_node, "thickness")
        if th and len(th) >= 2:
            board.thickness_mm = _as_float(th[1], 1.60)

    setup = find_child(ast, "setup")
    stack = find_child(setup, "stackup") if setup else None
    if stack:
        board.dielectric_gaps_mm = tuple(
            _as_float(th[1]) for layer in find_all_children(stack, "layer")
            if len(layer) > 1 and _as_str(layer[1]).lower().startswith("dielectric")
            if (th := find_child(layer, "thickness")) and len(th) >= 2
        )

    layers_node = find_child(ast, "layers")
    if layers_node:
        for item in layers_node[1:]:
            if isinstance(item, list) and len(item) >= 3:
                lid = int(_as_float(item[0]))
                lname = _as_str(item[1])
                ltype = _as_str(item[2])
                board.layers[lname] = LayerInfo(layer_id=lid, name=lname, layer_type=ltype)

    for net_node in find_all_children(ast, "net"):
        if len(net_node) >= 3:
            nid = int(_as_float(net_node[1]))
            nname = _as_str(net_node[2])
            board.nets[nid] = NetInfo(net_id=nid, name=nname)
            board.net_name_to_id[nname] = nid

    board.outline = _parse_outline(ast)

    for fp_node in find_all_children(ast, "footprint"):
        fp = _parse_footprint(fp_node, board.nets)
        if fp.reference:
            board.footprints[fp.reference] = fp

    for seg_node in find_all_children(ast, "segment"):
        s = find_child(seg_node, "start")
        e = find_child(seg_node, "end")
        w = find_child(seg_node, "width")
        lyr = find_child(seg_node, "layer")
        net = find_child(seg_node, "net")
        if s and e and w and lyr and net:
            board.segments.append(
                TraceSegment(
                    net_id=int(_as_float(net[1])),
                    layer=_as_str(lyr[1]),
                    start=Point2D(_as_float(s[1]), _as_float(s[2])),
                    end=Point2D(_as_float(e[1]), _as_float(e[2])),
                    width_mm=_as_float(w[1]),
                    uuid=_parse_uuid(seg_node),
                )
            )

    for arc_node in find_all_children(ast, "arc"):
        s = find_child(arc_node, "start")
        m = find_child(arc_node, "mid")
        e = find_child(arc_node, "end")
        w = find_child(arc_node, "width")
        lyr = find_child(arc_node, "layer")
        net = find_child(arc_node, "net")
        if s and m and e and w and lyr and net:
            board.arcs.append(
                TraceArc(
                    net_id=int(_as_float(net[1])),
                    layer=_as_str(lyr[1]),
                    start=Point2D(_as_float(s[1]), _as_float(s[2])),
                    mid=Point2D(_as_float(m[1]), _as_float(m[2])),
                    end=Point2D(_as_float(e[1]), _as_float(e[2])),
                    width_mm=_as_float(w[1]),
                    uuid=_parse_uuid(arc_node),
                )
            )

    for via_node in find_all_children(ast, "via"):
        at = find_child(via_node, "at")
        sz = find_child(via_node, "size")
        dr = find_child(via_node, "drill")
        lyrs = find_child(via_node, "layers")
        net = find_child(via_node, "net")
        if at and net:
            pos, _ = _parse_at(at)
            pad_mm = _as_float(sz[1], 0.40) if sz and len(sz) >= 2 else 0.40
            drill_mm = _as_float(dr[1], 0.20) if dr and len(dr) >= 2 else 0.20
            layer_pair = (
                (_as_str(lyrs[1]), _as_str(lyrs[2]))
                if lyrs and len(lyrs) >= 3
                else ("F.Cu", "B.Cu")
            )
            board.vias.append(
                Via(
                    net_id=int(_as_float(net[1])),
                    pos=pos,
                    pad_mm=pad_mm,
                    drill_mm=drill_mm,
                    layers=layer_pair,
                    uuid=_parse_uuid(via_node),
                )
            )

    for znode in find_all_children(ast, "zone"):
        zone = _parse_zone(znode, board.nets)
        if zone is not None:
            board.zones.append(zone)

    board.bgas = detect_bgas(
        board.footprints,
        collar_margin_mm=cfg.impedance.neckdown.bga_collar_margin_mm,
    )
    board.ddr_groups = classify_ddr_nets(
        board.nets,
        cfg,
        footprints=board.footprints,
        bgas=board.bgas,
    )
    return board
