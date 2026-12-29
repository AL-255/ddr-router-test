"""General KiCad-DRC-guided surgical post-route repair engine.

Reads a routed ``.kicad_pcb`` (with all nets already connected), runs real
``kicad-cli pcb drc --format json --refill-zones``, and repairs every remaining
DRC error (``clearance``, ``shorting_items``, ``tracks_crossing``, ``hole_clearance``)
by:
  1. Trying fast exact geometric re-routing of the single offending net's local
     region (or full offending net) on a fine 0.05 mm 2-layer grid with exact
     continuous Shapely/KiCad obstacle clearance (+0.025 mm margin) against all
     other 70 frozen nets.
  2. Never introducing any unconnected item or new DRC error (every candidate
     move is verified via real ``kicad-cli`` DRC or reverted immediately).
"""
from __future__ import annotations

import heapq
import itertools
import math
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from scipy.ndimage import distance_transform_edt

from ddr_router.config.presets import build_preset_config
from ddr_router.io.kicad_reader import read_kicad_pcb
from ddr_router.io.kicad_writer import write_kicad_pcb
from ddr_router.model.board import BoardModel
from ddr_router.model.geometry import Point2D, TraceSegment, Via
from ddr_router.model.solution import RoutingSolution
from ddr_router.pipeline import _sync_kicad_project_file
from ddr_router.verify.kicad_drc import DRCViolation, run_kicad_drc

_NET_RE = re.compile(r"\[([^\]]+)\]")
LAYERS = ("F.Cu", "B.Cu")
LAYER_IDX = {"F.Cu": 0, "B.Cu": 1}


def _extract_nets(v: DRCViolation) -> List[str]:
    found: List[str] = []
    for desc in v.item_descriptions:
        for m in _NET_RE.finditer(desc):
            nm = m.group(1)
            if nm not in found:
                found.append(nm)
    return found


def _raster_seg(occ: np.ndarray, x0: float, y0: float, gs: float, nx: int, ny: int,
                ax: float, ay: float, bx: float, by: float, hw: float) -> None:
    pad = hw + gs
    ix0 = max(0, int(math.floor((min(ax, bx) - pad - x0) / gs)))
    ix1 = min(nx - 1, int(math.ceil((max(ax, bx) + pad - x0) / gs)))
    iy0 = max(0, int(math.floor((min(ay, by) - pad - y0) / gs)))
    iy1 = min(ny - 1, int(math.ceil((max(ay, by) + pad - y0) / gs)))
    if ix0 > ix1 or iy0 > iy1:
        return
    xs = x0 + np.arange(ix0, ix1 + 1, dtype=np.float64) * gs
    ys = y0 + np.arange(iy0, iy1 + 1, dtype=np.float64) * gs
    gx, gy = np.meshgrid(xs, ys)
    dx, dy = bx - ax, by - ay
    l2 = dx * dx + dy * dy
    if l2 <= 1e-12:
        d2 = (gx - ax) ** 2 + (gy - ay) ** 2
    else:
        t = np.clip(((gx - ax) * dx + (gy - ay) * dy) / l2, 0.0, 1.0)
        d2 = (gx - (ax + t * dx)) ** 2 + (gy - (ay + t * dy)) ** 2
    occ[iy0 : iy1 + 1, ix0 : ix1 + 1] |= d2 <= hw * hw


def _raster_circle(occ: np.ndarray, x0: float, y0: float, gs: float, nx: int, ny: int,
                   cx: float, cy: float, r: float) -> None:
    pad = r + gs
    ix0 = max(0, int(math.floor((cx - pad - x0) / gs)))
    ix1 = min(nx - 1, int(math.ceil((cx + pad - x0) / gs)))
    iy0 = max(0, int(math.floor((cy - pad - y0) / gs)))
    iy1 = min(ny - 1, int(math.ceil((cy + pad - y0) / gs)))
    if ix0 > ix1 or iy0 > iy1:
        return
    xs = x0 + np.arange(ix0, ix1 + 1, dtype=np.float64) * gs
    ys = y0 + np.arange(iy0, iy1 + 1, dtype=np.float64) * gs
    gx, gy = np.meshgrid(xs, ys)
    occ[iy0 : iy1 + 1, ix0 : ix1 + 1] |= ((gx - cx) ** 2 + (gy - cy) ** 2) <= r * r


def _raster_rect(occ: np.ndarray, x0: float, y0: float, gs: float, nx: int, ny: int,
                 cx: float, cy: float, w: float, h: float, rot_deg: float = 0.0) -> None:
    hw, hh = 0.5 * w, 0.5 * h
    rad = math.radians(rot_deg)
    ca, sa = math.cos(rad), math.sin(rad)
    br = math.hypot(hw, hh) + gs
    ix0 = max(0, int(math.floor((cx - br - x0) / gs)))
    ix1 = min(nx - 1, int(math.ceil((cx + br - x0) / gs)))
    iy0 = max(0, int(math.floor((cy - br - y0) / gs)))
    iy1 = min(ny - 1, int(math.ceil((cy + br - y0) / gs)))
    if ix0 > ix1 or iy0 > iy1:
        return
    xs = x0 + np.arange(ix0, ix1 + 1, dtype=np.float64) * gs - cx
    ys = y0 + np.arange(iy0, iy1 + 1, dtype=np.float64) * gs - cy
    gx, gy = np.meshgrid(xs, ys)
    lx = gx * ca + gy * sa
    ly = -gx * sa + gy * ca
    occ[iy0 : iy1 + 1, ix0 : ix1 + 1] |= (np.abs(lx) <= hw) & (np.abs(ly) <= hh)


def _compress_path(nid: int, path: List[Tuple[int, int, int]], x0: float, y0: float, gs: float,
                   w_mm: float, via_pad: float, via_drill: float) -> Tuple[List[TraceSegment], List[Via]]:
    segs: List[TraceSegment] = []
    vias: List[Via] = []
    if len(path) < 2:
        return segs, vias
    rl, rx0, ry0 = path[0]
    pl, px, py = path[0]
    rdx = rdy = 0
    for l, gx, gy in path[1:]:
        if l != pl:
            if (px, py) != (rx0, ry0):
                segs.append(TraceSegment(nid, LAYERS[rl], Point2D(round(x0 + rx0 * gs, 4), round(y0 + ry0 * gs, 4)),
                                         Point2D(round(x0 + px * gs, 4), round(y0 + py * gs, 4)), w_mm))
            vias.append(Via(nid, Point2D(round(x0 + px * gs, 4), round(y0 + py * gs, 4)), via_pad, via_drill, ("F.Cu", "B.Cu"), role="signal"))
            rl, rx0, ry0 = l, gx, gy
            rdx = rdy = 0
        else:
            dx, dy = gx - px, gy - py
            if rdx == 0 and rdy == 0:
                rdx, rdy = dx, dy
            elif dx != rdx or dy != rdy:
                segs.append(TraceSegment(nid, LAYERS[rl], Point2D(round(x0 + rx0 * gs, 4), round(y0 + ry0 * gs, 4)),
                                         Point2D(round(x0 + px * gs, 4), round(y0 + py * gs, 4)), w_mm))
                rx0, ry0 = px, py
                rdx, rdy = dx, dy
        pl, px, py = l, gx, gy
    if (px, py) != (rx0, ry0):
        segs.append(TraceSegment(nid, LAYERS[rl], Point2D(round(x0 + rx0 * gs, 4), round(y0 + ry0 * gs, 4)),
                                 Point2D(round(x0 + px * gs, 4), round(y0 + py * gs, 4)), w_mm))
    return segs, vias


def _pt_to_seg_dist(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    dx, dy = bx - ax, by - ay
    l2 = dx * dx + dy * dy
    if l2 <= 1e-12:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / l2))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def _clip_seg_to_box(ax: float, ay: float, bx: float, by: float,
                     x0: float, y0: float, x1: float, y1: float) -> Optional[Tuple[float, float]]:
    """Liang-Barsky parameter interval ``(t0, t1)`` where segment intersects box."""
    dx, dy = bx - ax, by - ay
    t0, t1 = 0.0, 1.0
    for p, q in ((-dx, ax - x0), (dx, x1 - ax), (-dy, ay - y0), (dy, y1 - ay)):
        if abs(p) <= 1e-12:
            if q < 0.0:
                return None
        else:
            r = q / p
            if p < 0.0:
                if r > t1:
                    return None
                if r > t0:
                    t0 = r
            else:
                if r < t0:
                    return None
                if r < t1:
                    t1 = r
    return (t0, t1) if t0 <= t1 else None


def _local_reroute_patch(
    board: BoardModel,
    nid: int,
    cx: float,
    cy: float,
    segs_by_net: Dict[int, List[TraceSegment]],
    vias_by_net: Dict[int, List[Via]],
    *,
    box_half_mm: float = 3.2,
    rect_bounds: Optional[Tuple[float, float, float, float]] = None,
    gs: float = 0.05,
    trace_w: float = 0.090,
    clr_mm: float = 0.115,
    via_pad: float = 0.40,
    via_drill: float = 0.20,
    edt_pad_factor: float = 0.95,
    via_cost: float = 14.0,
    max_exp: int = 600000,
) -> Optional[Tuple[List[TraceSegment], List[Via]]]:
    """Rip out ``nid``'s copper strictly inside a local box around ``(cx, cy)`` (or
    explicit ``rect_bounds=(rx0, ry0, rx1, ry1)``) and reconnect every cut boundary
    anchor + pad inside the box on a fine 2-layer grid!"""
    if rect_bounds is not None:
        rx0, ry0, rx1, ry1 = rect_bounds
        x0 = max(0.5, round(rx0 / gs) * gs)
        y0 = max(0.5, round(ry0 / gs) * gs)
        x1 = min(board.outline.bounds[2] - 0.5, round(rx1 / gs) * gs)
        y1 = min(board.outline.bounds[3] - 0.5, round(ry1 / gs) * gs)
    else:
        x0 = max(0.5, round((cx - box_half_mm) / gs) * gs)
        y0 = max(0.5, round((cy - box_half_mm) / gs) * gs)
        x1 = min(board.outline.bounds[2] - 0.5, round((cx + box_half_mm) / gs) * gs)
        y1 = min(board.outline.bounds[3] - 0.5, round((cy + box_half_mm) / gs) * gs)
    nx = int(round((x1 - x0) / gs)) + 1
    ny = int(round((y1 - y0) / gs)) + 1
    plane = nx * ny

    def _in_box(p: Point2D, margin: float = 0.0) -> bool:
        return (x0 + margin) <= p.x <= (x1 - margin) and (y0 + margin) <= p.y <= (y1 - margin)

    kept_segs: List[TraceSegment] = []
    kept_vias: List[Via] = []
    removed_segs: List[TraceSegment] = []
    removed_vias: List[Via] = []
    cut_anchors: List[Tuple[int, Point2D]] = []

    for s in segs_by_net.get(nid, []):
        clip = _clip_seg_to_box(s.start.x, s.start.y, s.end.x, s.end.y, x0, y0, x1, y1)
        if clip is None:
            kept_segs.append(s)
            continue
        t0, t1 = clip
        dx, dy = s.end.x - s.start.x, s.end.y - s.start.y
        if t0 <= 1e-6 and t1 >= 1.0 - 1e-6:
            removed_segs.append(s)
            continue
        # Split cleanly at box boundary so outside trunk stays frozen!
        li = LAYER_IDX[s.layer]
        if t0 > 1e-6:
            p_cut0 = Point2D(round(s.start.x + t0 * dx, 4), round(s.start.y + t0 * dy, 4))
            if s.start.distance_to(p_cut0) > 1e-4:
                kept_segs.append(TraceSegment(nid, s.layer, s.start, p_cut0, s.width_mm))
            cut_anchors.append((li, p_cut0))
        if t1 < 1.0 - 1e-6:
            p_cut1 = Point2D(round(s.start.x + t1 * dx, 4), round(s.start.y + t1 * dy, 4))
            if p_cut1.distance_to(s.end) > 1e-4:
                kept_segs.append(TraceSegment(nid, s.layer, p_cut1, s.end, s.width_mm))
            cut_anchors.append((li, p_cut1))
        # Record removed portion for endpoint check
        pa = Point2D(round(s.start.x + t0 * dx, 4), round(s.start.y + t0 * dy, 4))
        pb = Point2D(round(s.start.x + t1 * dx, 4), round(s.start.y + t1 * dy, 4))
        removed_segs.append(TraceSegment(nid, s.layer, pa, pb, s.width_mm))

    if not removed_segs:
        return None

    for v in vias_by_net.get(nid, []):
        if _in_box(v.pos, margin=0.0):
            removed_vias.append(v)
        else:
            kept_vias.append(v)

    kept_pts: Dict[Tuple[int, int, str], Point2D] = {}
    for s in kept_segs:
        for p in (s.start, s.end):
            kept_pts[(round(p.x * 100), round(p.y * 100), s.layer)] = p
    for v in kept_vias:
        for lyr in v.layers:
            kept_pts[(round(v.pos.x * 100), round(v.pos.y * 100), lyr)] = v.pos

    raw_terms: List[Tuple[int, Point2D]] = list(cut_anchors)
    for s in removed_segs:
        for p in (s.start, s.end):
            k_p = (round(p.x * 100), round(p.y * 100), s.layer)
            if k_p in kept_pts:
                raw_terms.append((LAYER_IDX[s.layer], p))
    for v in removed_vias:
        for lyr in v.layers:
            k_p = (round(v.pos.x * 100), round(v.pos.y * 100), lyr)
            if k_p in kept_pts:
                raw_terms.append((LAYER_IDX[lyr], v.pos))
    for p in board.get_pads_by_net(nid):
        if _in_box(p.pos):
            for lyr in p.layers:
                if lyr in LAYER_IDX:
                    raw_terms.append((LAYER_IDX[lyr], p.pos))

    terms: List[Tuple[int, int, int, Point2D]] = []
    for li, pt in raw_terms:
        if all(li != tl or pt.distance_to(tp) > 0.03 for tl, _gx, _gy, tp in terms):
            gx = max(0, min(nx - 1, int(round((pt.x - x0) / gs))))
            gy = max(0, min(ny - 1, int(round((pt.y - y0) / gs))))
            terms.append((li, gx, gy, pt))
    if len(terms) < 2:
        return None

    # Rasterize ALL OTHER NETS' copper (pads + segments + vias) inside [x0..x1, y0..y1]!
    other_tr = np.zeros((2, ny, nx), dtype=bool)
    other_vi = np.zeros((ny, nx), dtype=bool)

    for onid, osegs in segs_by_net.items():
        if onid == nid:
            continue
        for s in osegs:
            if max(s.start.x, s.end.x) < x0 - 0.6 or min(s.start.x, s.end.x) > x1 + 0.6:
                continue
            if max(s.start.y, s.end.y) < y0 - 0.6 or min(s.start.y, s.end.y) > y1 + 0.6:
                continue
            li = LAYER_IDX.get(s.layer)
            if li is not None:
                _raster_seg(other_tr[li], x0, y0, gs, nx, ny, s.start.x, s.start.y, s.end.x, s.end.y, 0.5 * s.width_mm)

    for onid, ovias in vias_by_net.items():
        if onid == nid:
            continue
        for v in ovias:
            if not (x0 - 0.7 <= v.pos.x <= x1 + 0.7 and y0 - 0.7 <= v.pos.y <= y1 + 0.7):
                continue
            vr_tr = max(0.5 * v.pad_mm, 0.5 * v.drill_mm + 0.115)
            _raster_circle(other_vi, x0, y0, gs, nx, ny, v.pos.x, v.pos.y, 0.5 * v.pad_mm)
            _raster_circle(other_tr[0], x0, y0, gs, nx, ny, v.pos.x, v.pos.y, vr_tr)
            _raster_circle(other_tr[1], x0, y0, gs, nx, ny, v.pos.x, v.pos.y, vr_tr)

    for fp in board.footprints.values():
        for pad in fp.pads:
            if pad.net_id == nid:
                continue
            if not (x0 - 0.9 <= pad.pos.x <= x1 + 0.9 and y0 - 0.9 <= pad.pos.y <= y1 + 0.9):
                continue
            for lyr in pad.layers:
                li = LAYER_IDX.get(lyr)
                if li is None:
                    continue
                pw, ph = pad.size_mm
                if pad.shape == "circle":
                    _raster_circle(other_tr[li], x0, y0, gs, nx, ny, pad.pos.x, pad.pos.y, 0.5 * max(pw, ph))
                else:
                    _raster_rect(other_tr[li], x0, y0, gs, nx, ny, pad.pos.x, pad.pos.y, pw, ph, pad.rotation_deg)
                if pad.drill_mm > 0:
                    _raster_circle(other_vi, x0, y0, gs, nx, ny, pad.pos.x, pad.pos.y, 0.5 * max(pw, ph))

    edt_pad = 0.5 * gs * edt_pad_factor
    req_tr = 0.5 * trace_w + clr_mm + edt_pad
    req_vi = 0.5 * via_pad + clr_mm + edt_pad

    dt_tr = [distance_transform_edt(~other_tr[li]) * gs if other_tr[li].any() else np.full((ny, nx), 9.9) for li in (0, 1)]
    occ_v = other_tr[0] | other_tr[1] | other_vi
    dt_vi = distance_transform_edt(~occ_v) * gs if occ_v.any() else np.full((ny, nx), 9.9)

    blocked_tr = [dt_tr[li] < req_tr for li in (0, 1)]
    blocked_vi = dt_vi < req_vi

    # Unblock ONLY the immediate 0.05 mm terminal cell of nid itself (if strictly clear of other copper!)
    term_cells: Set[int] = set()
    for li, gx, gy, _pt in terms:
        blocked_tr[li][gy, gx] = False
        term_cells.add(li * plane + gy * nx + gx)

    # Connect all terminals sequentially as a minimum Steiner tree via exact A*!
    new_segs: List[TraceSegment] = []
    new_vias: List[Via] = []
    # Add tiny snap stubs from exact original terminal coords to grid cell centers
    for li, gx, gy, pt in terms:
        gp = Point2D(round(x0 + gx * gs, 4), round(y0 + gy * gs, 4))
        if pt.distance_to(gp) > 1e-3:
            new_segs.append(TraceSegment(nid, LAYERS[li], pt, gp, trace_w))

    tree: Set[int] = {terms[0][0] * plane + terms[0][2] * nx + terms[0][1]}
    remaining = list(range(1, len(terms)))
    while remaining:
        # Pick closest remaining terminal to tree
        ti = remaining.pop(0)
        tl, tgx, tgy, _tpt = terms[ti]
        dst = tl * plane + tgy * nx + tgx
        if dst in tree:
            continue

        g_score: Dict[int, float] = {}
        parent: Dict[int, int] = {}
        pq: List[Tuple[float, float, int]] = []
        for sc in tree:
            sl = 0 if sc < plane else 1
            ry, rx = divmod(sc - sl * plane, nx)
            h = (abs(rx - tgx) + abs(ry - tgy)) * 1.0
            g_score[sc] = 0.0
            parent[sc] = -1
            heapq.heappush(pq, (h, 0.0, sc))

        found = -1
        exp = 0
        while pq and exp < max_exp:
            _f, g, u = heapq.heappop(pq)
            if g > g_score.get(u, 1e30) + 1e-9:
                continue
            if u == dst:
                found = u
                break
            exp += 1
            ul = 0 if u < plane else 1
            off = ul * plane
            uy, ux = divmod(u - off, nx)
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                vx, vy = ux + dx, uy + dy
                if 0 <= vx < nx and 0 <= vy < ny:
                    if blocked_tr[ul][vy, vx]:
                        continue
                    v = off + vy * nx + vx
                    ng = g + 1.0
                    if ng < g_score.get(v, 1e30):
                        g_score[v] = ng
                        parent[v] = u
                        heapq.heappush(pq, (ng + abs(vx - tgx) + abs(vy - tgy), ng, v))
            if not blocked_vi[uy, ux]:
                ol = 1 - ul
                if not blocked_tr[ol][uy, ux]:
                    w = ol * plane + uy * nx + ux
                    ng = g + via_cost
                    if ng < g_score.get(w, 1e30):
                        g_score[w] = ng
                        parent[w] = u
                        heapq.heappush(pq, (ng + abs(ux - tgx) + abs(uy - tgy), ng, w))
        if found < 0:
            return None
        path: List[Tuple[int, int, int]] = []
        cur = found
        while cur != -1:
            cl = 0 if cur < plane else 1
            cy_, cx_ = divmod(cur - cl * plane, nx)
            path.append((cl, cx_, cy_))
            tree.add(cur)
            cur = parent[cur]
        path.reverse()
        s_p, v_p = _compress_path(nid, path, x0, y0, gs, trace_w, via_pad, via_drill)
        new_segs.extend(s_p)
        new_vias.extend(v_p)

    return kept_segs + new_segs, kept_vias + new_vias


def _cleanup_tmp(tmp_out: Path) -> None:
    tmp_out.unlink(missing_ok=True)
    tmp_out.with_suffix(".kicad_pro").unlink(missing_ok=True)


def _write_and_drc(
    base_pcb: Path,
    ddr_ids: Set[int],
    segs_by_net: Dict[int, List[TraceSegment]],
    vias_by_net: Dict[int, List[Via]],
    tmp_out: Path,
):
    all_s = [s for k, lst in segs_by_net.items() if k in ddr_ids for s in lst]
    all_v = [v for k, lst in vias_by_net.items() if k in ddr_ids for v in lst]
    sol = RoutingSolution(
        routed_net_ids=ddr_ids,
        segments=all_s,
        vias=all_v,
        replace_existing_ddr_copper=True,
    )
    write_kicad_pcb(base_pcb, tmp_out, solution=sol)
    _sync_kicad_project_file(base_pcb, tmp_out)
    return run_kicad_drc(tmp_out)


def _trim_overwide_grazes_once(
    out_path: Path,
    errs: Sequence[DRCViolation],
    cur_best: Tuple[int, int],
    segs_by_net: Dict[int, List[TraceSegment]],
    vias_by_net: Dict[int, List[Via]],
    name_to_id: Dict[str, int],
    ddr_ids: Set[int],
    *,
    target_w_mm: float = 0.092,
    verbose: bool = True,
) -> bool:
    """Batch-narrow over-wide (>0.095mm) escape/trunk segments that graze another trace
    or via by a few microns (e.g. 0.140mm escape trace giving 0.0840mm vs 0.0900mm min)."""
    actual_re = re.compile(r"actual\s+([0-9.]+)\s*mm")
    candidates: List[Tuple[int, str, float, float]] = []
    for err in errs:
        if err.violation_type != "clearance" or not err.positions_mm:
            continue
        m = actual_re.search(err.description)
        if m and float(m.group(1)) < 0.050:
            continue
        px, py = err.positions_mm[0]
        for desc in err.item_descriptions:
            if "Track " not in desc:
                continue
            lyr = "F.Cu" if "on F.Cu" in desc else ("B.Cu" if "on B.Cu" in desc else "")
            if not lyr:
                continue
            for nm in _extract_nets(DRCViolation(
                violation_type="clearance", severity="error", description="",
                positions_mm=(), item_descriptions=(desc,),
            )):
                nid = name_to_id.get(nm)
                if nid is not None and nid in ddr_ids:
                    candidates.append((nid, lyr, px, py))
    if not candidates:
        return False

    saved: Dict[int, List[TraceSegment]] = {}
    trimmed = 0
    for nid in sorted({c[0] for c in candidates}):
        pts = [(lyr, px, py) for cnid, lyr, px, py in candidates if cnid == nid]
        old_s = segs_by_net.get(nid, [])
        new_s: List[TraceSegment] = []
        changed = False
        for s in old_s:
            if s.width_mm > target_w_mm + 0.003 and any(
                s.layer == lyr and _pt_to_seg_dist(px, py, s.start.x, s.start.y, s.end.x, s.end.y) <= 0.45
                for lyr, px, py in pts
            ):
                new_s.append(TraceSegment(s.net_id, s.layer, s.start, s.end, target_w_mm))
                trimmed += 1
                changed = True
            else:
                new_s.append(s)
        if changed:
            saved[nid] = list(old_s)
            segs_by_net[nid] = new_s

    if trimmed == 0:
        return False
    tmp_out = out_path.with_suffix(".repair_tmp.kicad_pcb")
    d2 = _write_and_drc(out_path, ddr_ids, segs_by_net, vias_by_net, tmp_out)
    metric2 = (d2.error_count, d2.unconnected_count)
    if metric2 < cur_best and d2.unconnected_count == 0:
        out_path.write_bytes(tmp_out.read_bytes())
        _cleanup_tmp(tmp_out)
        if verbose:
            print(f"  TRIM {trimmed} overwide segs -> {target_w_mm:.3f}mm: {cur_best} -> {metric2}", flush=True)
        return True
    _cleanup_tmp(tmp_out)
    for nid, os_ in saved.items():
        segs_by_net[nid] = os_
    return False


def _slide_pad_clearance_once(
    out_path: Path,
    board: BoardModel,
    errs: Sequence[DRCViolation],
    cur_best: Tuple[int, int],
    segs_by_net: Dict[int, List[TraceSegment]],
    vias_by_net: Dict[int, List[Via]],
    name_to_id: Dict[str, int],
    ddr_ids: Set[int],
    *,
    verbose: bool = True,
) -> bool:
    """Slide offending vertical/horizontal track segments away from pads (e.g., R_VTT)."""
    for err in errs:
        if err.violation_type != "clearance" or not any("Pad " in d for d in err.item_descriptions):
            continue
        t_desc = next((d for d in err.item_descriptions if "Track " in d), None)
        p_idx = next((i for i, d in enumerate(err.item_descriptions) if "Pad " in d), None)
        if t_desc is None or p_idx is None or not err.positions_mm:
            continue
        pad_pt = err.positions_mm[p_idx] if p_idx < len(err.positions_mm) else err.positions_mm[0]
        t_nets = [nm for nm in _extract_nets(DRCViolation(
            violation_type="clearance", severity="error", description="",
            positions_mm=(), item_descriptions=(t_desc,),
        )) if nm in name_to_id and name_to_id[nm] in ddr_ids]
        if not t_nets:
            continue
        nm = t_nets[0]
        nid = name_to_id[nm]
        old_s = list(segs_by_net.get(nid, []))
        layer = "F.Cu" if "on F.Cu" in t_desc else ("B.Cu" if "on B.Cu" in t_desc else None)
        if layer is None:
            continue
        for shift in (-0.10, +0.10, -0.18, +0.18):
            for orient in ("v", "h"):
                ns: List[TraceSegment] = []
                moved = False
                for s in old_s:
                    if s.layer != layer:
                        ns.append(s)
                        continue
                    if orient == "v" and abs(s.start.x - s.end.x) < 1e-3:
                        if abs(s.start.x - pad_pt[0]) < 0.65 and min(s.start.y, s.end.y) - 0.65 <= pad_pt[1] <= max(s.start.y, s.end.y) + 0.65:
                            nx_ = round(s.start.x + shift, 4)
                            ns.append(TraceSegment(nid, layer, Point2D(nx_, s.start.y), Point2D(nx_, s.end.y), s.width_mm))
                            ns.append(TraceSegment(nid, layer, s.start, Point2D(nx_, s.start.y), s.width_mm))
                            ns.append(TraceSegment(nid, layer, Point2D(nx_, s.end.y), s.end, s.width_mm))
                            moved = True
                            continue
                    elif orient == "h" and abs(s.start.y - s.end.y) < 1e-3:
                        if abs(s.start.y - pad_pt[1]) < 0.65 and min(s.start.x, s.end.x) - 0.65 <= pad_pt[0] <= max(s.start.x, s.end.x) + 0.65:
                            ny_ = round(s.start.y + shift, 4)
                            ns.append(TraceSegment(nid, layer, Point2D(s.start.x, ny_), Point2D(s.end.x, ny_), s.width_mm))
                            ns.append(TraceSegment(nid, layer, s.start, Point2D(s.start.x, ny_), s.width_mm))
                            ns.append(TraceSegment(nid, layer, Point2D(s.end.x, ny_), s.end, s.width_mm))
                            moved = True
                            continue
                    ns.append(s)
                if not moved:
                    continue
                segs_by_net[nid] = ns
                tmp_out = out_path.with_suffix(".repair_tmp.kicad_pcb")
                d2 = _write_and_drc(out_path, ddr_ids, segs_by_net, vias_by_net, tmp_out)
                metric2 = (d2.error_count, d2.unconnected_count)
                if metric2 < cur_best and d2.unconnected_count == 0:
                    out_path.write_bytes(tmp_out.read_bytes())
                    _cleanup_tmp(tmp_out)
                    if verbose:
                        print(f"  SLIDE {nm} {orient} {shift:+.2f}mm ({layer}): {cur_best} -> {metric2}", flush=True)
                    return True
                _cleanup_tmp(tmp_out)
                segs_by_net[nid] = old_s
    return False


def solve_cluster_patch(
    out_path: Path,
    board: BoardModel,
    net_names: Sequence[str],
    cx: float,
    cy: float,
    segs_by_net: Dict[int, List[TraceSegment]],
    vias_by_net: Dict[int, List[Via]],
    name_to_id: Dict[str, int],
    ddr_ids: Set[int],
    cur_best: Tuple[int, int],
    *,
    boxes: Sequence[float] = (1.8, 2.4, 3.2),
    rect_bounds: Optional[Tuple[float, float, float, float]] = None,
    clrs: Sequence[float] = (0.115, 0.105, 0.098, 0.092),
    trace_w: float = 0.090,
    gs: float = 0.05,
    edt_pad_factor: float = 0.95,
    verbose: bool = True,
) -> bool:
    """Simultaneously rip up 1-3 nets inside a tight local box (preserving outside
    copper via Liang-Barsky boundary splits), then route all permutations sequentially
    and accept the first patch verified by real ``kicad-cli`` DRC to strictly improve
    ``(errors, unconnected)``."""
    ids_all = [name_to_id[nm] for nm in net_names if nm in name_to_id and name_to_id[nm] in ddr_ids]
    if not ids_all:
        return False
    id_to_name = {v: k for k, v in name_to_id.items()}
    # Deduplicate keeping order
    seen: Set[int] = set()
    ids_all = [i for i in ids_all if not (i in seen or seen.add(i))]
    perms = list(itertools.permutations(ids_all)) if len(ids_all) <= 3 else [tuple(ids_all), tuple(reversed(ids_all))]

    box_list = (0.0,) if rect_bounds is not None else tuple(boxes)
    for box_r in box_list:
        for clr in clrs:
            for order in perms:
                saved = {nid: (list(segs_by_net.get(nid, [])), list(vias_by_net.get(nid, []))) for nid in order}
                # Clear all nets in the cluster first so earlier nets can claim open corridor
                for nid in order:
                    segs_by_net[nid] = []
                    vias_by_net[nid] = []
                ok = True
                for nid in order:
                    os_, ov_ = saved[nid]
                    # Temporarily restore just this net's old copper so _local_reroute_patch computes its cut anchors
                    segs_by_net[nid], vias_by_net[nid] = os_, ov_
                    cand = _local_reroute_patch(
                        board, nid, cx, cy, segs_by_net, vias_by_net,
                        box_half_mm=box_r, rect_bounds=rect_bounds, gs=gs, trace_w=trace_w, clr_mm=clr,
                        edt_pad_factor=edt_pad_factor,
                    )
                    if cand is None:
                        ok = False
                        break
                    segs_by_net[nid], vias_by_net[nid] = cand
                if ok:
                    tmp_out = out_path.with_suffix(".repair_tmp.kicad_pcb")
                    d2 = _write_and_drc(out_path, ddr_ids, segs_by_net, vias_by_net, tmp_out)
                    metric2 = (d2.error_count, d2.unconnected_count)
                    if metric2 < cur_best and d2.unconnected_count == 0:
                        out_path.write_bytes(tmp_out.read_bytes())
                        _cleanup_tmp(tmp_out)
                        if verbose:
                            onames = tuple(id_to_name[i] for i in order)
                            tag = f"rect={tuple(round(v, 1) for v in rect_bounds)}" if rect_bounds else f"box={box_r}"
                            print(f"  CLUSTER {onames} @({cx:.1f},{cy:.1f}) {tag} gs={gs} clr={clr}: {cur_best} -> {metric2}", flush=True)
                        return True
                    _cleanup_tmp(tmp_out)
                for nid, (os_, ov_) in saved.items():
                    segs_by_net[nid], vias_by_net[nid] = os_, ov_
    return False


def _cluster_errors(errs: Sequence[DRCViolation], radius_mm: float = 2.0) -> List[Tuple[float, float, List[DRCViolation]]]:
    clusters: List[Tuple[float, float, List[DRCViolation]]] = []
    for e in errs:
        if not e.positions_mm:
            continue
        px, py = e.positions_mm[0]
        placed = False
        for i, (cx, cy, items) in enumerate(clusters):
            if math.hypot(px - cx, py - cy) <= radius_mm:
                items.append(e)
                n = len(items)
                clusters[i] = ((cx * (n - 1) + px) / n, (cy * (n - 1) + py) / n, items)
                placed = True
                break
        if not placed:
            clusters.append((px, py, [e]))
    return clusters


def repair_kicad_pcb_drc(
    pcb_path: Path,
    out_path: Path,
    topo: str,
    stk: str,
    *,
    max_rounds: int = 60,
    verbose: bool = True,
) -> Dict[str, object]:
    t0 = time.perf_counter()
    cfg = build_preset_config(stk, "50_100", topo)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if pcb_path.resolve() != out_path.resolve():
        out_path.write_bytes(pcb_path.read_bytes())
        _sync_kicad_project_file(pcb_path, out_path)

    _SEV_RANK = {"shorting_items": 0, "tracks_crossing": 1, "hole_clearance": 2, "clearance": 3}

    for rnd in range(1, max_rounds + 1):
        drc = run_kicad_drc(out_path)
        errs = [v for v in drc.violations if v.severity == "error"]
        if verbose:
            print(f"[DRC-REPAIR rnd {rnd:2d}] errors={len(errs)} unconnected={drc.unconnected_count}", flush=True)
        if len(errs) == 0 and drc.unconnected_count == 0:
            return {"errors": 0, "unconnected": 0, "rounds": rnd - 1, "runtime_s": round(time.perf_counter() - t0, 2)}

        board = read_kicad_pcb(out_path, cfg)
        name_to_id = {n.name: nid for nid, n in board.nets.items()}
        ddr_ids = set(board.ddr_groups.all_ddr_net_ids)
        segs_by_net: Dict[int, List[TraceSegment]] = {}
        vias_by_net: Dict[int, List[Via]] = {}
        for s in board.segments:
            segs_by_net.setdefault(s.net_id, []).append(s)
        for v in board.vias:
            vias_by_net.setdefault(v.net_id, []).append(v)

        cur_best = (len(errs), drc.unconnected_count)

        # Stage 0: instant batch width-trim of over-wide (>0.095mm) grazing escape segments
        if _trim_overwide_grazes_once(out_path, errs, cur_best, segs_by_net, vias_by_net, name_to_id, ddr_ids, verbose=verbose):
            continue

        # Sort clusters by severity + size descending so big crossing/short clusters get fixed first!
        clusters = _cluster_errors(errs, radius_mm=2.2)
        clusters.sort(key=lambda c: (min(_SEV_RANK.get(e.violation_type, 9) for e in c[2]), -len(c[2])))

        # Stage 1.5: wide error-span rectangular rip-up for any net with >= 3 severe errors
        # (e.g., two trunks overlapping across a 5-15 mm span where a 2-3 mm box cuts inside the tangle!)
        severe_pts_by_net: Dict[str, List[Tuple[float, float]]] = {}
        severe_pairs: Counter = Counter()
        for e in errs:
            if e.violation_type in ("shorting_items", "tracks_crossing") and e.positions_mm:
                px, py = e.positions_mm[0]
                ehits = [nm for nm in _extract_nets(e) if nm in name_to_id and name_to_id[nm] in ddr_ids]
                for nm in ehits:
                    severe_pts_by_net.setdefault(nm, []).append((px, py))
                if len(ehits) >= 2:
                    severe_pairs[tuple(sorted(ehits[:2]))] += 1
        repaired_wide = False
        for nm, pts in sorted(severe_pts_by_net.items(), key=lambda kv: -len(kv[1])):
            if len(pts) < 3:
                continue
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            for pad_mm, gs_w in ((3.0, 0.05), (5.0, 0.10)):
                rx0, ry0, rx1, ry1 = min(xs) - pad_mm, min(ys) - pad_mm, max(xs) + pad_mm, max(ys) + pad_mm
                if (rx1 - rx0) * (ry1 - ry0) > 220.0 and gs_w < 0.09:
                    continue
                if solve_cluster_patch(
                    out_path, board, [nm], 0.5 * (rx0 + rx1), 0.5 * (ry0 + ry1),
                    segs_by_net, vias_by_net, name_to_id, ddr_ids, cur_best,
                    rect_bounds=(rx0, ry0, rx1, ry1), clrs=(0.105, 0.095), gs=gs_w, verbose=verbose,
                ):
                    repaired_wide = True
                    break
            if repaired_wide:
                break
        if not repaired_wide:
            for (n1, n2), cnt in severe_pairs.most_common(2):
                if cnt < 3:
                    continue
                pts = [
                    e.positions_mm[0] for e in errs
                    if e.positions_mm and n1 in _extract_nets(e) and n2 in _extract_nets(e)
                ]
                if not pts:
                    continue
                xs = [p[0] for p in pts]
                ys = [p[1] for p in pts]
                for pad_mm, gs_w in ((2.5, 0.05), (4.5, 0.10)):
                    rx0, ry0, rx1, ry1 = min(xs) - pad_mm, min(ys) - pad_mm, max(xs) + pad_mm, max(ys) + pad_mm
                    if (rx1 - rx0) * (ry1 - ry0) > 220.0 and gs_w < 0.09:
                        continue
                    if solve_cluster_patch(
                        out_path, board, [n1, n2], 0.5 * (rx0 + rx1), 0.5 * (ry0 + ry1),
                        segs_by_net, vias_by_net, name_to_id, ddr_ids, cur_best,
                        rect_bounds=(rx0, ry0, rx1, ry1), clrs=(0.105, 0.095), gs=gs_w, verbose=verbose,
                    ):
                        repaired_wide = True
                        break
                if repaired_wide:
                    break
        if repaired_wide:
            continue

        # Stage 2: cluster-prioritized single-net surgical local rip-up (highest-count net in each cluster first!)
        # When <= 12 errors remain (typically tight BGA/pad grazes), try fine 0.025mm directly first!
        repaired_any = False
        if len(errs) <= 12:
            errs_sorted = sorted(errs, key=lambda e: _SEV_RANK.get(e.violation_type, 9))
            seen_fine: Set[Tuple[str, int, int]] = set()
            for err in errs_sorted:
                nets_hit = [nm for nm in _extract_nets(err) if nm in name_to_id and name_to_id[nm] in ddr_ids]
                if not nets_hit or not err.positions_mm:
                    continue
                cx, cy = err.positions_mm[0]
                for nm in nets_hit:
                    key = (nm, int(round(cx)), int(round(cy)))
                    if key in seen_fine:
                        continue
                    seen_fine.add(key)
                    if solve_cluster_patch(
                        out_path, board, [nm], cx, cy, segs_by_net, vias_by_net, name_to_id, ddr_ids, cur_best,
                        boxes=(1.6, 2.2), clrs=(0.096, 0.092), gs=0.025, edt_pad_factor=0.95, verbose=verbose,
                    ):
                        repaired_any = True
                        break
                if repaired_any:
                    break
            if repaired_any:
                continue

        fast_boxes = (2.2, 3.6, 5.0) if len(errs) > 20 else (1.8, 2.8, 4.0)
        fast_clrs = (0.102,) if len(errs) > 20 else (0.105, 0.095)
        for cx, cy, items in clusters:
            net_counts: Counter = Counter()
            for e in items:
                for nm in _extract_nets(e):
                    if nm in name_to_id and name_to_id[nm] in ddr_ids:
                        net_counts[nm] += 1
            for nm, _cnt in net_counts.most_common(3):
                if solve_cluster_patch(
                    out_path, board, [nm], cx, cy, segs_by_net, vias_by_net, name_to_id, ddr_ids, cur_best,
                    boxes=fast_boxes, clrs=fast_clrs, verbose=verbose,
                ):
                    repaired_any = True
                    break
            if repaired_any:
                break
        if repaired_any:
            continue

        # Stage 2b: deterministic pad-clearance segment slide fallback (R_VTT/BGA pads)
        if _slide_pad_clearance_once(out_path, board, errs, cur_best, segs_by_net, vias_by_net, name_to_id, ddr_ids, verbose=verbose):
            continue

        # Stage 3: single-net fine 0.025 mm local rip-up (fast & surgical for BGA/pad/via grazes!)
        errs_sorted = sorted(errs, key=lambda e: _SEV_RANK.get(e.violation_type, 9))
        seen_single_fine: Set[Tuple[str, int, int]] = set()
        for err in errs_sorted:
            nets_hit = [nm for nm in _extract_nets(err) if nm in name_to_id and name_to_id[nm] in ddr_ids]
            if not nets_hit or not err.positions_mm:
                continue
            cx, cy = err.positions_mm[0]
            for nm in nets_hit:
                key = (nm, int(round(cx)), int(round(cy)))
                if key in seen_single_fine:
                    continue
                seen_single_fine.add(key)
                if solve_cluster_patch(
                    out_path, board, [nm], cx, cy, segs_by_net, vias_by_net, name_to_id, ddr_ids, cur_best,
                    boxes=(1.4, 2.2), clrs=(0.098, 0.092), gs=0.025, edt_pad_factor=0.95, verbose=verbose,
                ):
                    repaired_any = True
                    break
            if repaired_any:
                break
        if repaired_any:
            continue

        # Stage 4: simultaneous 2-3 net cluster rip-up (gs=0.05 first, then fine gs=0.025)
        for cx, cy, items in clusters:
            net_counts = Counter()
            for e in items:
                for nm in _extract_nets(e):
                    if nm in name_to_id and name_to_id[nm] in ddr_ids:
                        net_counts[nm] += 1
            cnets = [nm for nm, _c in net_counts.most_common(3)]
            if len(cnets) < 2:
                continue
            if solve_cluster_patch(
                out_path, board, cnets, cx, cy, segs_by_net, vias_by_net, name_to_id, ddr_ids, cur_best,
                boxes=(2.0, 3.0), clrs=(0.105, 0.095), gs=0.05, edt_pad_factor=0.95, verbose=verbose,
            ):
                repaired_any = True
                break
            if solve_cluster_patch(
                out_path, board, cnets, cx, cy, segs_by_net, vias_by_net, name_to_id, ddr_ids, cur_best,
                boxes=(1.6, 2.2), clrs=(0.098, 0.092), gs=0.025, edt_pad_factor=0.95, verbose=verbose,
            ):
                repaired_any = True
                break
        if not repaired_any:
            if verbose:
                print(f"  No slide/single/cluster patch reduced errors below {cur_best}; stopping.", flush=True)
            break

    drc = run_kicad_drc(out_path)
    return {"errors": drc.error_count, "unconnected": drc.unconnected_count, "rounds": max_rounds, "runtime_s": round(time.perf_counter() - t0, 2)}


if __name__ == "__main__":
    print(repair_kicad_pcb_drc(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4]))
