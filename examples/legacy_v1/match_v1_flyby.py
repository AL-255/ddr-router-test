"""Surgical length-matcher (v5) for legacy v1 fly-by PCB (zynq7020_ddr3_v1_flyby_orig.kicad_pcb).

Two-tier DRC-clean matching using pure 45-degree obtuse bends (>= 135 deg):
  - Tier A: In-place 45-deg trapezoid bumps & multi-cycle accordions (zero vias).
  - Tier B: Multi-layer octilinear A* round-trip escape from ANY open-board segment
    to dedicated non-overlapping 45-deg serpentine bays in the empty Left/Right/Bottom
    oceans (0 vias preferred; DRC-verified 2-via hop to opposite outer layer allowed).

Closes SK-1 (<= +-2.0 ps), SK-2 (<= +-10.0 ps), SK-3 (<= +-125 ps), and
SK-4 ([-125, +300] ps) as tightly as physically feasible while keeping
0 KiCad 10 DRC errors, 0 unconnected items, and 0 self-shorts.
"""

from __future__ import annotations

import heapq
import json
import math
import shutil
import subprocess
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from shapely.geometry import LineString, Point
from shapely.strtree import STRtree

REPO_ROOT = Path(r"C:\Users\andy1\github\ddr-router-test")
sys.path.insert(0, str(REPO_ROOT / "src"))

from ddr_router.config import build_preset_config
from ddr_router.io import read_kicad_pcb, write_kicad_pcb
from ddr_router.model import BoardModel
from ddr_router.model.geometry import Point2D, TraceSegment, Via
from ddr_router.model.solution import RoutingSolution
from ddr_router.verify import run_kicad_drc

PS_PER_MM_OUTER = 5.75
PS_PER_MM_INNER = 6.70
VIA_DELAY_PS = 10.5

LEGACY_DIR = REPO_ROOT / "examples" / "legacy_v1"
SRC_PCB = LEGACY_DIR / "zynq7020_ddr3_v1_flyby_orig.kicad_pcb"
SRC_PRO = REPO_ROOT / "examples" / "zynq7020_ddr3_routed_flyby.kicad_pro"
OUT_PCB = LEGACY_DIR / "zynq7020_ddr3_v1_flyby_matched.kicad_pcb"
OUT_PRO = LEGACY_DIR / "zynq7020_ddr3_v1_flyby_matched.kicad_pro"
RENDERS_DIR = LEGACY_DIR / "renders"
BRAIN_COPY = Path(r"C:\Users\andy1\.gemini\antigravity-cli\brain\791b30bd-3644-49a1-896c-b3ffa8239368\v1_flyby_matched_composite.png")
KICAD_CLI = Path(r"C:\Program Files\KiCad\10.0\bin\kicad-cli.exe")

BOARD_X0, BOARD_Y0, BOARD_X1, BOARD_Y1 = 1.2, 1.2, 70.8, 62.8


@dataclass
class PathInfo:
    length_mm: float
    delay_ps: float
    via_count: int
    seg_indices: List[int]


def _build_net_graph_and_paths(
    board: BoardModel,
    segs_all: Sequence[TraceSegment],
    vias_all: Sequence[Via],
    nid: int,
) -> Tuple[float, Dict[str, Optional[PathInfo]]]:
    segs = [(i, s) for i, s in enumerate(segs_all) if s.net_id == nid]
    vias = [v for v in vias_all if v.net_id == nid]
    sum_L = sum(s.length_mm for _, s in segs)
    snap = 200.0

    def nk(layer: str, x: float, y: float) -> Tuple[str, int, int]:
        return (layer, int(round(x * snap)), int(round(y * snap)))

    pts_by_lyr: Dict[str, Set[Tuple[float, float]]] = defaultdict(set)
    for _, s in segs:
        pts_by_lyr[s.layer].add((round(s.start.x, 4), round(s.start.y, 4)))
        pts_by_lyr[s.layer].add((round(s.end.x, 4), round(s.end.y, 4)))
    for v in vias:
        for lyr in ("F.Cu", "B.Cu"):
            pts_by_lyr[lyr].add((round(v.pos.x, 4), round(v.pos.y, 4)))

    adj: Dict[Tuple[str, int, int], List[Tuple[Tuple[str, int, int], float, float, int, int]]] = defaultdict(list)
    node_pos: Dict[Tuple[str, int, int], Tuple[float, float]] = {}

    for orig_idx, s in segs:
        p0, p1 = (s.start.x, s.start.y), (s.end.x, s.end.y)
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        L2 = dx * dx + dy * dy
        if L2 < 1e-10:
            continue
        cuts = [(0.0, p0), (1.0, p1)]
        for q in pts_by_lyr[s.layer]:
            t = ((q[0] - p0[0]) * dx + (q[1] - p0[1]) * dy) / L2
            if 1e-4 < t < 1.0 - 1e-4:
                px, py = p0[0] + t * dx, p0[1] + t * dy
                if math.hypot(q[0] - px, q[1] - py) < 0.015:
                    cuts.append((t, q))
        cuts.sort(key=lambda x: x[0])
        rate = PS_PER_MM_OUTER if s.layer in ("F.Cu", "B.Cu") else PS_PER_MM_INNER
        for (_, a_pt), (_, b_pt) in zip(cuts[:-1], cuts[1:]):
            a, b = nk(s.layer, a_pt[0], a_pt[1]), nk(s.layer, b_pt[0], b_pt[1])
            node_pos[a], node_pos[b] = a_pt, b_pt
            if a == b:
                continue
            L = math.hypot(b_pt[0] - a_pt[0], b_pt[1] - a_pt[1])
            adj[a].append((b, L, L * rate, 0, orig_idx))
            adj[b].append((a, L, L * rate, 0, orig_idx))

    by_lyr_nodes: Dict[str, List[Tuple[Tuple[str, int, int], float, float]]] = defaultdict(list)
    for n, (ox, oy) in node_pos.items():
        by_lyr_nodes[n[0]].append((n, ox, oy))
    for v in vias:
        va, vb = nk("F.Cu", v.pos.x, v.pos.y), nk("B.Cu", v.pos.x, v.pos.y)
        node_pos.setdefault(va, (v.pos.x, v.pos.y))
        node_pos.setdefault(vb, (v.pos.x, v.pos.y))
        for vn in (va, vb):
            for on, ox, oy in by_lyr_nodes.get(vn[0], ()):
                if on != vn and math.hypot(ox - v.pos.x, oy - v.pos.y) <= 0.025:
                    adj[vn].append((on, 0.0, 0.0, 0, -1))
                    adj[on].append((vn, 0.0, 0.0, 0, -1))
        adj[va].append((vb, 0.0, VIA_DELAY_PS, 1, -1))
        adj[vb].append((va, 0.0, VIA_DELAY_PS, 1, -1))

    def pad_node(ref: str) -> Optional[Tuple[str, int, int]]:
        fp = board.footprints.get(ref)
        if fp is None:
            return None
        pad = next((p for p in fp.pads if p.net_id == nid), None)
        if pad is None:
            return None
        best, bd = None, 1e9
        for n, (ox, oy) in node_pos.items():
            if n[0] in pad.layers:
                dd = math.hypot(ox - pad.pos.x, oy - pad.pos.y)
                if dd < bd:
                    best, bd = n, dd
        return best if bd <= max(0.05, max(pad.size_mm) / 2.0) else None

    def sp(src_n: Optional[Tuple[str, int, int]], dst_n: Optional[Tuple[str, int, int]]) -> Optional[PathInfo]:
        if src_n is None or dst_n is None:
            return None
        pq: List[Tuple[float, float, int, Tuple[str, int, int]]] = [(0.0, 0.0, 0, src_n)]
        prev: Dict[Tuple[str, int, int], Tuple[Optional[Tuple[str, int, int]], int]] = {src_n: (None, -1)}
        dist_best: Dict[Tuple[str, int, int], float] = {src_n: 0.0}
        while pq:
            dt, dl, dv, u = heapq.heappop(pq)
            if dt > dist_best.get(u, 1e18) + 1e-9:
                continue
            if u == dst_n:
                sids: List[int] = []
                cur: Optional[Tuple[str, int, int]] = dst_n
                while cur is not None:
                    par, sidx = prev[cur]
                    if sidx >= 0 and (not sids or sids[-1] != sidx):
                        sids.append(sidx)
                    cur = par
                sids.reverse()
                return PathInfo(dl, dt, dv, sids)
            for v_, el, edt, ev, sidx in adj[u]:
                ndt = dt + edt
                if ndt + 1e-9 < dist_best.get(v_, 1e18):
                    dist_best[v_] = ndt
                    prev[v_] = (u, sidx)
                    heapq.heappush(pq, (ndt, dl + el, dv + ev, v_))
        return None

    return sum_L, {"U2": sp(pad_node("U1"), pad_node("U2")), "U3": sp(pad_node("U1"), pad_node("U3"))}


def measure_board_skews(board: BoardModel, segs: Sequence[TraceSegment], vias: Sequence[Via]) -> Dict[str, dict]:
    return {
        board.nets[nid].name: {"nid": nid, "sum_L": sL, "U2": p["U2"], "U3": p["U3"]}
        for nid in sorted(board.ddr_groups.all_ddr_net_ids)
        for sL, p in [_build_net_graph_and_paths(board, segs, vias, nid)]
    }


# ---------------------------------------------------------------------------
# Dynamic spatial checker
# ---------------------------------------------------------------------------


class DynamicLayerChecker:
    def __init__(self, board: BoardModel, segs: Sequence[TraceSegment], vias: Sequence[Via]):
        self.segs_by_lyr: Dict[str, List[Tuple[int, float, LineString, int]]] = defaultdict(list)
        self.vias_all: List[Tuple[int, float, Point]] = []
        self.pads_by_lyr: Dict[str, List[Tuple[int, float, Point]]] = defaultdict(list)
        self._trees_dirty: Set[str] = {"F.Cu", "B.Cu"}
        self._via_dirty = True
        self._seg_trees: Dict[str, STRtree] = {}
        self._pad_trees: Dict[str, STRtree] = {}
        self._via_tree: Optional[STRtree] = None
        for idx, s in enumerate(segs):
            if s.length_mm > 1e-6:
                self.segs_by_lyr[s.layer].append(
                    (s.net_id, 0.5 * s.width_mm, LineString([s.start.as_tuple(), s.end.as_tuple()]), idx)
                )
        for v in vias:
            self.vias_all.append((v.net_id, 0.5 * v.pad_mm, Point(v.pos.x, v.pos.y)))
        for fp in board.footprints.values():
            for p in fp.pads:
                rad = 0.5 * math.hypot(*p.size_mm) if p.shape in ("rect", "roundrect") else 0.5 * max(p.size_mm)
                pt = Point(p.pos.x, p.pos.y)
                for lyr in p.layers:
                    if lyr in ("F.Cu", "B.Cu"):
                        self.pads_by_lyr[lyr].append((p.net_id, rad, pt))
        for lyr, items in self.pads_by_lyr.items():
            self._pad_trees[lyr] = STRtree([pt for _, _, pt in items])
        self._next_tag = len(segs) + 1

    def _ensure_trees(self, layer: str) -> Tuple[Optional[STRtree], Optional[STRtree]]:
        if layer in self._trees_dirty or layer not in self._seg_trees:
            items = self.segs_by_lyr.get(layer)
            if items:
                self._seg_trees[layer] = STRtree([ls for _, _, ls, _ in items])
            self._trees_dirty.discard(layer)
        if self._via_dirty or self._via_tree is None:
            self._via_tree = STRtree([pt for _, _, pt in self.vias_all]) if self.vias_all else None
            self._via_dirty = False
        return self._seg_trees.get(layer), self._via_tree

    def can_place_via(self, pos: Point2D, net_id: int, pad_mm: float = 0.40, drill_mm: float = 0.20, min_clr: float = 0.11) -> bool:
        if not (BOARD_X0 + 0.4 <= pos.x <= BOARD_X1 - 0.4 and BOARD_Y0 + 0.4 <= pos.y <= BOARD_Y1 - 0.4):
            return False
        pt = Point(pos.x, pos.y)
        r = 0.5 * pad_mm
        qbox = pt.buffer(r + 0.45)
        for lyr in ("F.Cu", "B.Cu"):
            stree, _ = self._ensure_trees(lyr)
            if stree is not None:
                items = self.segs_by_lyr[lyr]
                for idx in stree.query(qbox):
                    onid, ohw, ols, _ = items[int(idx)]
                    if onid != net_id and float(pt.distance(ols)) < r + ohw + min_clr:
                        return False
            ptree = self._pad_trees.get(lyr)
            if ptree is not None:
                pitems = self.pads_by_lyr[lyr]
                for idx in ptree.query(qbox):
                    pnid, prad, ppt = pitems[int(idx)]
                    if pnid != net_id and float(pt.distance(ppt)) < r + prad + min_clr:
                        return False
        _, vtree = self._ensure_trees("F.Cu")
        if vtree is not None:
            for idx in vtree.query(qbox):
                vnid, vrad, vpt = self.vias_all[int(idx)]
                if vnid != net_id:
                    d = float(pt.distance(vpt))
                    if d < r + vrad + min_clr or d < drill_mm + 0.26:
                        return False
        return True

    def can_place_polyline(
        self,
        pts: Sequence[Point2D],
        layer: str,
        net_id: int,
        width_mm: float,
        *,
        replaced_seg_tag: int = -1,
        replaced_orig_pts: Optional[Tuple[Point2D, Point2D]] = None,
        min_clr_other: float = 0.110,
        min_clr_self: float = 0.145,
        via_endpoints: Sequence[Point2D] = (),
    ) -> bool:
        hw = 0.5 * width_mm
        for p in pts:
            if not (BOARD_X0 <= p.x <= BOARD_X1 and BOARD_Y0 <= p.y <= BOARD_Y1):
                return False
        edges = [(a, b, LineString([a.as_tuple(), b.as_tuple()])) for a, b in zip(pts[:-1], pts[1:]) if a.distance_to(b) > 1e-5]
        if not edges:
            return False
        for i in range(len(edges)):
            for j in range(i + 2, len(edges)):
                if edges[i][2].distance(edges[j][2]) < width_mm + min_clr_self:
                    return False

        orig_ls = LineString([replaced_orig_pts[0].as_tuple(), replaced_orig_pts[1].as_tuple()]) if replaced_orig_pts else None
        stree, vtree = self._ensure_trees(layer)
        items = self.segs_by_lyr.get(layer, [])
        ptree = self._pad_trees.get(layer)
        pitems = self.pads_by_lyr.get(layer, [])
        m = len(edges)

        for ei, (ea, eb, els) in enumerate(edges):
            if orig_ls is not None and orig_ls.distance(Point(ea.x, ea.y)) < 0.004 and orig_ls.distance(Point(eb.x, eb.y)) < 0.004:
                continue
            qbox = els.buffer(max(min_clr_other, min_clr_self) + hw + 0.35)
            if stree is not None:
                for idx in stree.query(qbox):
                    onid, ohw, ols, otag = items[int(idx)]
                    if otag == replaced_seg_tag:
                        continue
                    dist = float(els.distance(ols))
                    if onid != net_id:
                        if dist < hw + ohw + min_clr_other:
                            return False
                    else:
                        touches_ok = False
                        if replaced_orig_pts is not None:
                            oa, ob = replaced_orig_pts
                            if (ei == 0 and ols.distance(Point(oa.x, oa.y)) < 0.025) or (ei == m - 1 and ols.distance(Point(ob.x, ob.y)) < 0.025):
                                touches_ok = True
                        if via_endpoints and (ei == 0 or ei == m - 1):
                            if any(ols.distance(Point(vp.x, vp.y)) < 0.04 for vp in via_endpoints):
                                touches_ok = True
                        if not touches_ok and dist < hw + ohw + min_clr_self:
                            return False
            if ptree is not None:
                for idx in ptree.query(qbox):
                    pnid, prad, ppt = pitems[int(idx)]
                    if pnid != net_id and float(els.distance(ppt)) < hw + prad + min_clr_other:
                        return False
            if vtree is not None:
                for idx in vtree.query(qbox):
                    vnid, vrad, vpt = self.vias_all[int(idx)]
                    if vnid != net_id and float(els.distance(vpt)) < hw + vrad + min_clr_other:
                        return False
        return True

    def commit_replace(self, layer: str, net_id: int, width_mm: float, removed_tag: int, new_pts: Sequence[Point2D]) -> List[int]:
        if removed_tag >= 0:
            self.segs_by_lyr[layer] = [it for it in self.segs_by_lyr[layer] if it[3] != removed_tag]
        new_tags: List[int] = []
        for a, b in zip(new_pts[:-1], new_pts[1:]):
            if a.distance_to(b) > 1e-5:
                tag = self._next_tag
                self._next_tag += 1
                self.segs_by_lyr[layer].append((net_id, 0.5 * width_mm, LineString([a.as_tuple(), b.as_tuple()]), tag))
                new_tags.append(tag)
        self._trees_dirty.add(layer)
        return new_tags

    def commit_via(self, via: Via) -> None:
        self.vias_all.append((via.net_id, 0.5 * via.pad_mm, Point(via.pos.x, via.pos.y)))
        self._via_dirty = True


# ---------------------------------------------------------------------------
# Pure 45-deg geometry helpers
# ---------------------------------------------------------------------------


def _chamfer_90(pts: Sequence[Point2D], chamfer_mm: float = 0.13) -> List[Point2D]:
    cleaned: List[Point2D] = []
    for p in pts:
        if not cleaned or cleaned[-1].distance_to(p) > 1e-4:
            cleaned.append(p)
    if len(cleaned) <= 2:
        return cleaned
    out = [cleaned[0]]
    for i in range(1, len(cleaned) - 1):
        a, b, c = out[-1], cleaned[i], cleaned[i + 1]
        v1x, v1y = a.x - b.x, a.y - b.y
        v2x, v2y = c.x - b.x, c.y - b.y
        l1, l2 = math.hypot(v1x, v1y), math.hypot(v2x, v2y)
        if l1 < 1e-5 or l2 < 1e-5:
            continue
        ang = math.degrees(math.acos(max(-1.0, min(1.0, (v1x * v2x + v1y * v2y) / (l1 * l2)))))
        if ang > 179.0:
            continue
        if ang < 134.5:
            cm = min(chamfer_mm, 0.40 * l1, 0.40 * l2)
            p1 = Point2D(round(b.x + (v1x / l1) * cm, 5), round(b.y + (v1y / l1) * cm, 5))
            p2 = Point2D(round(b.x + (v2x / l2) * cm, 5), round(b.y + (v2y / l2) * cm, 5))
            if p1.distance_to(a) > 1e-4:
                out.append(p1)
            out.append(p2)
        else:
            out.append(b)
    out.append(cleaned[-1])
    return out


def _single_45_bump(seg: TraceSegment, amp: float, side: float, us: float, ue: float) -> Tuple[List[Point2D], float]:
    p0, p1 = seg.start, seg.end
    L = seg.length_mm
    ux, uy = (p1.x - p0.x) / L, (p1.y - p0.y) / L
    nx, ny = -uy * side, ux * side
    span = ue - us
    if span < 0.35 or amp < 0.05:
        return [p0, p1], 0.0
    ramp = min(amp, 0.45 * span)
    if ramp < 0.05:
        return [p0, p1], 0.0

    def pt(u: float, v: float) -> Point2D:
        return Point2D(round(p0.x + u * ux + v * nx, 5), round(p0.y + u * uy + v * ny, 5))

    pts = [p0]
    if us > 0.01:
        pts.append(pt(us, 0.0))
    pts.append(pt(us + ramp, amp))
    if (ue - ramp) - (us + ramp) > 0.01:
        pts.append(pt(ue - ramp, amp))
    pts.append(pt(ue, 0.0))
    if ue < L - 0.01:
        pts.append(p1)
    else:
        pts[-1] = p1
    return pts, sum(a.distance_to(b) for a, b in zip(pts[:-1], pts[1:])) - L


def _multi_45_wave(seg: TraceSegment, amp: float, cycles: int, side: float, u0: float, half_pitch: float = 0.42, mode: str = "unilateral") -> Tuple[List[Point2D], float]:
    p0, p1 = seg.start, seg.end
    L = seg.length_mm
    ux, uy = (p1.x - p0.x) / L, (p1.y - p0.y) / L
    nx, ny = -uy * side, ux * side
    m = min(0.45 * half_pitch, 0.45 * amp)
    total_span = (2 * cycles - 1) * half_pitch + 2.0 * m
    if u0 + total_span > L - 0.04 or amp < 0.06:
        return [p0, p1], 0.0

    def pt(u: float, v: float) -> Point2D:
        return Point2D(round(p0.x + u * ux + v * nx, 5), round(p0.y + u * uy + v * ny, 5))

    pts = [p0]
    if u0 > 0.01:
        pts.append(pt(u0, 0.0))
    uc = u0
    for c in range(cycles):
        av = (1.0 if (c % 2 == 0 or mode != "bilateral") else -1.0) * amp
        pts.append(pt(uc + m, av))
        pts.append(pt(uc + half_pitch - m, av))
        pts.append(pt(uc + half_pitch, 0.0))
        uc += half_pitch
        if c < cycles - 1:
            pts.append(pt(uc + half_pitch, 0.0))
            uc += half_pitch
    if uc < L - 0.01:
        pts.append(p1)
    else:
        pts[-1] = p1
    return pts, sum(a.distance_to(b) for a, b in zip(pts[:-1], pts[1:])) - L


# ---------------------------------------------------------------------------
# Fast Free-Ocean A* escape + dedicated non-overlapping 45-deg coil bays
# ---------------------------------------------------------------------------


def _make_coil_h(x0: float, y0: float, x1: float, y1: float, need_len: float, from_left: bool, pitch: float = 0.42) -> List[Point2D]:
    w_max = max(0.8, x1 - x0)
    h_max = max(pitch, y1 - y0)
    n_max = int(h_max // pitch) + 1
    if n_max % 2 == 1:
        n_max -= 1
    n_max = max(2, n_max)
    bars = max(2, int(math.ceil(need_len / w_max)))
    if bars % 2 == 1:
        bars += 1
    bars = min(bars, n_max)
    m = min(0.13, 0.35 * pitch)
    csub = 2.0 * (2.0 * m - math.sqrt(2.0) * m)
    per_bar = max(0.5, min(w_max, (need_len - (bars - 1) * pitch + (bars - 1) * csub) / bars))

    pts: List[Point2D] = []
    for i in range(bars):
        yv = round(y0 + i * pitch, 4)
        go_r = (i % 2 == 0) if from_left else (i % 2 == 1)
        xs = x0 if from_left else x1
        xe = (x0 + per_bar) if from_left else (x1 - per_bar)
        a_x, b_x = (xs, xe) if go_r else (xe, xs)
        dx = 1.0 if go_r else -1.0
        if i == 0:
            pts.append(Point2D(round(a_x, 4), yv))
        else:
            pts.append(Point2D(round(a_x + dx * m, 4), yv))
        if i < bars - 1:
            pts.append(Point2D(round(b_x - dx * m, 4), yv))
            pts.append(Point2D(round(b_x, 4), round(yv + m, 4)))
            pts.append(Point2D(round(b_x, 4), round(yv + pitch - m, 4)))
        else:
            pts.append(Point2D(round(b_x, 4), yv))
    return pts


def _make_grid_occ(board: BoardModel, segs: Sequence[TraceSegment], vias: Sequence[Via], layer: str, step: float = 0.25, clr: float = 0.145) -> Tuple[int, int, Set[Tuple[int, int]]]:
    nx_ = int(round((BOARD_X1 - BOARD_X0) / step)) + 1
    ny_ = int(round((BOARD_Y1 - BOARD_Y0) / step)) + 1
    occ: Set[Tuple[int, int]] = set()
    for s in segs:
        if s.layer != layer:
            continue
        r = 0.5 * s.width_mm + clr
        p0, p1 = s.start.as_tuple(), s.end.as_tuple()
        ix0 = max(0, int(math.floor((min(p0[0], p1[0]) - r - BOARD_X0) / step)))
        ix1 = min(nx_ - 1, int(math.ceil((max(p0[0], p1[0]) + r - BOARD_X0) / step)))
        iy0 = max(0, int(math.floor((min(p0[1], p1[1]) - r - BOARD_Y0) / step)))
        iy1 = min(ny_ - 1, int(math.ceil((max(p0[1], p1[1]) + r - BOARD_Y0) / step)))
        ls = LineString([p0, p1])
        for iy in range(iy0, iy1 + 1):
            cy = BOARD_Y0 + iy * step
            for ix in range(ix0, ix1 + 1):
                if ls.distance(Point(BOARD_X0 + ix * step, cy)) <= r:
                    occ.add((ix, iy))
    for v in vias:
        r = 0.5 * v.pad_mm + clr
        ix0 = max(0, int(math.floor((v.pos.x - r - BOARD_X0) / step)))
        ix1 = min(nx_ - 1, int(math.ceil((v.pos.x + r - BOARD_X0) / step)))
        iy0 = max(0, int(math.floor((v.pos.y - r - BOARD_Y0) / step)))
        iy1 = min(ny_ - 1, int(math.ceil((v.pos.y + r - BOARD_Y0) / step)))
        for iy in range(iy0, iy1 + 1):
            for ix in range(ix0, ix1 + 1):
                if math.hypot(BOARD_X0 + ix * step - v.pos.x, BOARD_Y0 + iy * step - v.pos.y) <= r:
                    occ.add((ix, iy))
    for fp in board.footprints.values():
        for p in fp.pads:
            if layer in p.layers:
                r = 0.5 * math.hypot(*p.size_mm) + clr
                ix0 = max(0, int(math.floor((p.pos.x - r - BOARD_X0) / step)))
                ix1 = min(nx_ - 1, int(math.ceil((p.pos.x + r - BOARD_X0) / step)))
                iy0 = max(0, int(math.floor((p.pos.y - r - BOARD_Y0) / step)))
                iy1 = min(ny_ - 1, int(math.ceil((p.pos.y + r - BOARD_Y0) / step)))
                for iy in range(iy0, iy1 + 1):
                    for ix in range(ix0, ix1 + 1):
                        if math.hypot(BOARD_X0 + ix * step - p.pos.x, BOARD_Y0 + iy * step - p.pos.y) <= r:
                            occ.add((ix, iy))
    return nx_, ny_, occ


def _astar(start: Tuple[int, int], goal: Tuple[int, int], occ: Set[Tuple[int, int]], nx_: int, ny_: int, max_exp: int = 16000) -> Optional[List[Tuple[int, int]]]:
    if start in occ or goal in occ:
        return None
    pq = [(math.hypot(goal[0] - start[0], goal[1] - start[1]), 0.0, start)]
    came: Dict[Tuple[int, int], Optional[Tuple[int, int]]] = {start: None}
    gs = {start: 0.0}
    exp = 0
    while pq and exp < max_exp:
        _, g, u = heapq.heappop(pq)
        exp += 1
        if u == goal:
            out = []
            c: Optional[Tuple[int, int]] = u
            while c is not None:
                out.append(c)
                c = came[c]
            out.reverse()
            return out
        if g > gs.get(u, 1e18) + 1e-6:
            continue
        ux, uy = u
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
            vx, vy = ux + dx, uy + dy
            if not (0 <= vx < nx_ and 0 <= vy < ny_) or (vx, vy) in occ:
                continue
            ng = g + (1.4142 if (dx and dy) else 1.0)
            if ng + 1e-6 < gs.get((vx, vy), 1e18):
                gs[(vx, vy)] = ng
                came[(vx, vy)] = u
                heapq.heappush(pq, (ng + math.hypot(goal[0] - vx, goal[1] - vy), ng, (vx, vy)))
    return None


def _simplify(pts: Sequence[Point2D]) -> List[Point2D]:
    if len(pts) <= 2:
        return list(pts)
    out = [pts[0]]
    for i in range(1, len(pts) - 1):
        a, b, c = out[-1], pts[i], pts[i + 1]
        v1x, v1y = b.x - a.x, b.y - a.y
        v2x, v2y = c.x - b.x, c.y - b.y
        l1, l2 = math.hypot(v1x, v1y), math.hypot(v2x, v2y)
        if l1 < 1e-5 or l2 < 1e-5:
            continue
        if (v1x * v2x + v1y * v2y) / (l1 * l2) > 0.999:
            continue
        out.append(b)
    out.append(pts[-1])
    return out


class OceanBayPool:
    """Hands out non-overlapping 45-deg coil bands inside F.Cu/B.Cu empty bottom/left/right oceans."""

    def __init__(self) -> None:
        self.bottom_y: Dict[str, float] = {"F.Cu": 49.0, "B.Cu": 49.0}
        self.left_x: Dict[str, float] = {"F.Cu": 2.2, "B.Cu": 2.2}
        self.right_x: Dict[str, float] = {"F.Cu": 69.8, "B.Cu": 69.8}
        self.grid_cache: Dict[str, Tuple[int, int, Set[Tuple[int, int]]]] = {}

    def invalidate(self, layer: str) -> None:
        self.grid_cache.pop(layer, None)

    def get_grid(self, board: BoardModel, segs: Sequence[TraceSegment], vias: Sequence[Via], layer: str, step: float = 0.30) -> Tuple[int, int, Set[Tuple[int, int]]]:
        if layer not in self.grid_cache:
            self.grid_cache[layer] = _make_grid_occ(board, segs, vias, layer, step=step, clr=0.145)
        return self.grid_cache[layer]


def _try_astar_ocean_detour(
    board: BoardModel,
    segs: List[TraceSegment],
    vias: List[Via],
    checker: DynamicLayerChecker,
    seg_tags: List[int],
    nid: int,
    cand_indices: Sequence[int],
    need_ps: float,
    pool: OceanBayPool,
    *,
    allow_via_hop: bool = True,
) -> float:
    """Route a round-trip 45-deg coil using octilinear A* out to empty bottom ocean."""
    step = 0.30
    cands = sorted(
        [i for i in cand_indices if 0 <= i < len(segs) and segs[i].net_id == nid and segs[i].layer in ("F.Cu", "B.Cu") and segs[i].length_mm >= 0.70],
        key=lambda i: (-segs[i].midpoint.y, -segs[i].length_mm),
    )
    if not cands:
        return 0.0

    for use_via in ((False, True) if allow_via_hop else (False,)):
        via_ps = (2.0 * VIA_DELAY_PS) if use_via else 0.0
        eff_need_mm = (need_ps - via_ps) / PS_PER_MM_OUTER
        if eff_need_mm <= 0.3:
            continue
        for idx in cands[:6]:
            seg = segs[idx]
            src_lyr = seg.layer
            dst_lyr = ("B.Cu" if src_lyr == "F.Cu" else "F.Cu") if use_via else src_lyr
            L = seg.length_mm
            ux, uy = (seg.end.x - seg.start.x) / L, (seg.end.y - seg.start.y) / L
            gap = min(0.55 if use_via else 0.44, 0.55 * L)
            if use_via and gap < 0.50:
                continue
            ua = 0.5 * (L - gap)
            ub = ua + gap
            pa = Point2D(round(seg.start.x + ua * ux, 5), round(seg.start.y + ua * uy, 5))
            pb = Point2D(round(seg.start.x + ub * ux, 5), round(seg.start.y + ub * uy, 5))
            if use_via and not (checker.can_place_via(pa, nid) and checker.can_place_via(pb, nid)):
                continue

            # Target bottom ocean y=yc..62.0 (left/right half matching anchor X)
            yc = pool.bottom_y[dst_lyr]
            if yc > 61.5:
                continue
            on_left = pa.x < 35.8
            bx0, bx1 = (3.0, 35.0) if on_left else (37.0, 69.0)
            entry_x = max(bx0 + 1.0, min(bx1 - 1.0, pa.x))
            exit_x = max(bx0 + 1.0, min(bx1 - 1.0, entry_x + (0.44 if entry_x + 0.44 < bx1 else -0.44)))

            nx_, ny_, occ = pool.get_grid(board, segs, vias, dst_lyr, step=step)

            def cg(p: Point2D) -> Tuple[int, int]:
                return (int(round((p.x - BOARD_X0) / step)), int(round((p.y - BOARD_Y0) / step)))

            sa, sb = cg(pa), cg(pb)
            p_in = Point2D(round(entry_x, 4), round(yc, 4))
            ga = cg(p_in)

            blk_a = set(occ)
            for dx in range(-1, 2):
                for dy in range(-1, 2):
                    blk_a.discard((sa[0] + dx, sa[1] + dy))
                    blk_a.discard((ga[0] + dx, ga[1] + dy))
            path_a = _astar(sa, ga, blk_a, nx_, ny_, max_exp=14000)
            if not path_a or len(path_a) < 2:
                continue
            out_pts = _simplify([Point2D(round(BOARD_X0 + cx * step, 4), round(BOARD_Y0 + cy * step, 4)) for cx, cy in path_a])

            # Block path_a + 1-cell halo so return path NEVER overlaps!
            blk_b = set(occ)
            for cx, cy in path_a[1:-1]:
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        blk_b.add((cx + dx, cy + dy))

            lead_a_L = pa.distance_to(out_pts[0]) + sum(a.distance_to(b) for a, b in zip(out_pts[:-1], out_pts[1:]))
            coil_est = max(1.0, eff_need_mm + gap - 2.0 * lead_a_L)
            # Determine bar count & exit y
            pitch = 0.44
            go_r = (bx1 - entry_x) >= (entry_x - bx0)
            cx0, cx1 = (entry_x, bx1) if go_r else (bx0, entry_x)
            bars_est = max(2, int(math.ceil(coil_est / max(1.0, cx1 - cx0))))
            if bars_est % 2 == 1:
                bars_est += 1
            by1 = min(62.2, yc + bars_est * pitch)
            coil = _make_coil_h(cx0, yc, cx1, by1, coil_est, from_left=go_r, pitch=pitch)
            if not coil:
                continue
            coil_end = coil[-1]
            # Nudge exit 0.42mm sideways if needed to keep return clear of entry vertical drop
            p_out_ret = Point2D(round(exit_x, 4), coil_end.y)
            gb = cg(p_out_ret)
            for dx in range(-1, 2):
                for dy in range(-1, 2):
                    blk_b.discard((sb[0] + dx, sb[1] + dy))
                    blk_b.discard((gb[0] + dx, gb[1] + dy))
            path_b = _astar(gb, sb, blk_b, nx_, ny_, max_exp=14000)
            if not path_b or len(path_b) < 2:
                continue
            back_pts = _simplify([Point2D(round(BOARD_X0 + cx * step, 4), round(BOARD_Y0 + cy * step, 4)) for cx, cy in path_b])

            lead_b_L = coil_end.distance_to(back_pts[0]) + sum(a.distance_to(b) for a, b in zip(back_pts[:-1], back_pts[1:])) + back_pts[-1].distance_to(pb)
            exact_coil_need = eff_need_mm + gap - lead_a_L - lead_b_L
            if exact_coil_need > 0.6:
                coil = _make_coil_h(cx0, yc, cx1, by1, exact_coil_need, from_left=go_r, pitch=pitch) or coil

            loop_pts = _chamfer_90([pa] + out_pts + coil + [p_out_ret] + back_pts + [pb], chamfer_mm=0.12)
            loop_L = sum(a.distance_to(b) for a, b in zip(loop_pts[:-1], loop_pts[1:]))
            dl = loop_L - gap
            added_ps = dl * PS_PER_MM_OUTER + via_ps
            if dl <= 0.2 or added_ps > need_ps + 12.0:
                continue

            if use_via:
                ok = checker.can_place_polyline(loop_pts, dst_lyr, nid, seg.width_mm, min_clr_other=0.11, min_clr_self=0.145)
            else:
                full_pts = [seg.start] + loop_pts + [seg.end]
                ok = checker.can_place_polyline(full_pts, src_lyr, nid, seg.width_mm, replaced_seg_tag=seg_tags[idx], replaced_orig_pts=(seg.start, seg.end), min_clr_other=0.11, min_clr_self=0.145)
            if not ok:
                continue

            # Commit!
            if use_via:
                va = Via(nid, pa, 0.40, 0.20, ("F.Cu", "B.Cu"), role="signal")
                vb = Via(nid, pb, 0.40, 0.20, ("F.Cu", "B.Cu"), role="signal")
                checker.segs_by_lyr[src_lyr] = [it for it in checker.segs_by_lyr[src_lyr] if it[3] != seg_tags[idx]]
                t_a = checker.commit_replace(src_lyr, nid, seg.width_mm, -1, [seg.start, pa])
                t_b = checker.commit_replace(src_lyr, nid, seg.width_mm, -1, [pb, seg.end])
                t_c = checker.commit_replace(dst_lyr, nid, seg.width_mm, -1, loop_pts)
                checker.commit_via(va)
                checker.commit_via(vb)
                vias.extend([va, vb])
                segs[idx] = TraceSegment(nid, src_lyr, seg.start, pa, seg.width_mm)
                seg_tags[idx] = t_a[0]
                segs.append(TraceSegment(nid, src_lyr, pb, seg.end, seg.width_mm))
                seg_tags.append(t_b[0])
                for (a, b), nt in zip([(x, y) for x, y in zip(loop_pts[:-1], loop_pts[1:]) if x.distance_to(y) > 1e-5], t_c):
                    segs.append(TraceSegment(nid, dst_lyr, a, b, seg.width_mm, is_meander=True))
                    seg_tags.append(nt)
                pool.invalidate(src_lyr)
            else:
                full_pts = [seg.start] + loop_pts + [seg.end]
                new_tags = checker.commit_replace(src_lyr, nid, seg.width_mm, seg_tags[idx], full_pts)
                new_segs = [TraceSegment(nid, src_lyr, a, b, seg.width_mm, is_meander=True) for a, b in zip(full_pts[:-1], full_pts[1:]) if a.distance_to(b) > 1e-5]
                segs[idx] = new_segs[0]
                seg_tags[idx] = new_tags[0]
                for ns, nt in zip(new_segs[1:], new_tags[1:]):
                    segs.append(ns)
                    seg_tags.append(nt)
            pool.invalidate(dst_lyr)
            pool.bottom_y[dst_lyr] = max(pool.bottom_y[dst_lyr], max(p.y for p in coil) + 0.50)
            return added_ps
    return 0.0


def splice_length_on_net(
    board: BoardModel,
    segs: List[TraceSegment],
    vias: List[Via],
    checker: DynamicLayerChecker,
    seg_tags: List[int],
    nid: int,
    cand_indices: Sequence[int],
    need_ps: float,
    pool: OceanBayPool,
) -> float:
    rem_ps = need_ps
    added_ps = 0.0
    if rem_ps <= 0.4:
        return 0.0

    # Tier A: In-place 45-deg trapezoid bumps & multi-cycle accordions (zero vias!)
    sorted_cands = sorted(
        [i for i in cand_indices if 0 <= i < len(segs) and segs[i].net_id == nid and segs[i].layer in ("F.Cu", "B.Cu") and segs[i].length_mm >= 0.85],
        key=lambda i: segs[i].length_mm,
        reverse=True,
    )
    for idx in sorted_cands:
        rem_mm = rem_ps / PS_PER_MM_OUTER
        if rem_mm <= 0.08:
            break
        seg = segs[idx]
        L = seg.length_mm
        tag = seg_tags[idx]
        best_pts: Optional[List[Point2D]] = None
        best_dl = 0.0
        for side in (1.0, -1.0):
            for u0, u1 in ((0.06, 0.94), (0.06, 0.52), (0.48, 0.94), (0.20, 0.80)):
                us, ue = u0 * L, u1 * L
                if ue - us < 0.50:
                    continue
                for amp in (0.22, 0.38, 0.60, 0.95, 1.45, 2.20, 3.20, 4.60, 6.50, 9.00, 12.50):
                    pts, dl = _single_45_bump(seg, amp, side, us, ue)
                    if dl > rem_mm + 0.20:
                        lo, hi = 0.06, amp
                        for _ in range(11):
                            mid = 0.5 * (lo + hi)
                            pm, dm = _single_45_bump(seg, mid, side, us, ue)
                            if dm >= rem_mm:
                                hi, pts, dl = mid, pm, dm
                            else:
                                lo = mid
                    if dl <= best_dl + 0.04 or dl > rem_mm + 0.20:
                        continue
                    if checker.can_place_polyline(pts, seg.layer, nid, seg.width_mm, replaced_seg_tag=tag, replaced_orig_pts=(seg.start, seg.end), min_clr_other=0.115, min_clr_self=0.145):
                        best_pts, best_dl = pts, dl
                        if abs(best_dl - rem_mm) <= 0.10:
                            break
                if best_pts is not None and abs(best_dl - rem_mm) <= 0.10:
                    break
            if best_pts is not None and abs(best_dl - rem_mm) <= 0.10:
                break

        if L >= 2.0 and (best_pts is None or best_dl < min(rem_mm - 0.15, 0.5 * rem_mm)):
            max_cyc = min(14, max(1, int((L - 0.25) // 0.84)))
            for mode in ("unilateral", "bilateral"):
                for side in (1.0, -1.0):
                    for amp in (0.35, 0.60, 0.95, 1.40, 2.10, 3.00):
                        for cyc in (max_cyc, max(1, max_cyc // 2), 2):
                            pts, dl = _multi_45_wave(seg, amp, cyc, side, 0.10, half_pitch=0.42, mode=mode)
                            if dl <= best_dl + 0.08 or dl > rem_mm + 0.20:
                                continue
                            if checker.can_place_polyline(pts, seg.layer, nid, seg.width_mm, replaced_seg_tag=tag, replaced_orig_pts=(seg.start, seg.end), min_clr_other=0.115, min_clr_self=0.145):
                                best_pts, best_dl = pts, dl
                                if abs(best_dl - rem_mm) <= 0.15:
                                    break
                        if best_pts is not None and abs(best_dl - rem_mm) <= 0.15:
                            break

        if best_pts is not None and best_dl > 0.05:
            new_tags = checker.commit_replace(seg.layer, nid, seg.width_mm, tag, best_pts)
            new_segs = [TraceSegment(nid, seg.layer, a, b, seg.width_mm, is_meander=True) for a, b in zip(best_pts[:-1], best_pts[1:]) if a.distance_to(b) > 1e-5]
            segs[idx] = new_segs[0]
            seg_tags[idx] = new_tags[0]
            for ns, nt in zip(new_segs[1:], new_tags[1:]):
                segs.append(ns)
                seg_tags.append(nt)
            pool.invalidate(seg.layer)
            d_ps = best_dl * PS_PER_MM_OUTER
            added_ps += d_ps
            rem_ps -= d_ps

    # Tier B: Multi-layer octilinear A* round-trip to empty bottom ocean coil!
    if rem_ps > 4.0:
        d_ps = _try_astar_ocean_detour(board, segs, vias, checker, seg_tags, nid, cand_indices, rem_ps, pool, allow_via_hop=True)
        added_ps += d_ps
        rem_ps -= d_ps

    return added_ps


def _print_summary(title: str, stats: Dict[str, dict]) -> dict:
    print(f"\n==================== {title} ====================")
    summary: dict = {"sk1": {}, "sk2": {}, "sk3": {}, "sk4": {}}
    print("SK-1 (diff intra-pair <= +-2.0 ps):")
    for pname, pn, nn in [
        ("CK", "DDR_CK_P", "DDR_CK_N"),
        ("DQS0", "DDR_DQS0_P", "DDR_DQS0_N"),
        ("DQS1", "DDR_DQS1_P", "DDR_DQS1_N"),
        ("DQS2", "DDR_DQS2_P", "DDR_DQS2_N"),
        ("DQS3", "DDR_DQS3_P", "DDR_DQS3_N"),
    ]:
        for chip in ("U2", "U3"):
            a, b = stats[pn][chip], stats[nn][chip]
            if a and b:
                dt = a.delay_ps - b.delay_ps
                summary["sk1"][f"{pname}@{chip}"] = round(dt, 2)
                print(f"  {pname:<4s}@{chip}: P={a.length_mm:7.3f}mm/{a.delay_ps:6.2f}ps({a.via_count}v) N={b.length_mm:7.3f}mm/{b.delay_ps:6.2f}ps({b.via_count}v) delta={dt:+7.2f}ps [{'PASS' if abs(dt)<=2.0 else 'FAIL'}]")
    print("SK-2 (DQ/DM vs DQS <= +-10.0 ps):")
    for b, chip, dp, dn in [(0,"U3","DDR_DQS0_P","DDR_DQS0_N"), (1,"U3","DDR_DQS1_P","DDR_DQS1_N"), (2,"U2","DDR_DQS2_P","DDR_DQS2_N"), (3,"U2","DDR_DQS3_P","DDR_DQS3_N")]:
        ref_t = 0.5 * (stats[dp][chip].delay_ps + stats[dn][chip].delay_ps)
        nets = [f"DDR_DQ{8*b+i}" for i in range(8)] + [f"DDR_DM{b}"]
        dts = [stats[n][chip].delay_ps - ref_t for n in nets if stats[n][chip]]
        mx = max(abs(x) for x in dts)
        summary["sk2"][f"BYTE{b}@{chip}"] = round(mx, 2)
        print(f"  BYTE{b}@{chip}: ref={ref_t:6.2f}ps  range=[{min(dts):+7.2f}, {max(dts):+7.2f}]ps  max|skew|={mx:6.2f}ps [{'PASS' if mx<=10.0 else 'FAIL'}]")
    acc_names = [f"DDR_A{i}" for i in range(15)] + [f"DDR_BA{i}" for i in range(3)] + ["DDR_RAS_B","DDR_CAS_B","DDR_WE_B","DDR_CS_B","DDR_CKE","DDR_ODT"]
    print("SK-3 (ACC vs CK <= +-125 ps):")
    for chip in ("U2", "U3"):
        ck_t = 0.5 * (stats["DDR_CK_P"][chip].delay_ps + stats["DDR_CK_N"][chip].delay_ps)
        dts = [stats[n][chip].delay_ps - ck_t for n in acc_names if stats[n][chip]]
        mx = max(abs(x) for x in dts)
        summary["sk3"][chip] = round(mx, 2)
        print(f"  ACC@{chip}: CK={ck_t:6.2f}ps  range=[{min(dts):+7.2f}, {max(dts):+7.2f}]ps  max|skew|={mx:6.2f}ps [{'PASS' if mx<=125.0 else 'FAIL'}]")
    print("SK-4 (DQS - CK in [-125, +300] ps):")
    for b, chip, dp, dn in [(0,"U3","DDR_DQS0_P","DDR_DQS0_N"), (1,"U3","DDR_DQS1_P","DDR_DQS1_N"), (2,"U2","DDR_DQS2_P","DDR_DQS2_N"), (3,"U2","DDR_DQS3_P","DDR_DQS3_N")]:
        ck_t = 0.5 * (stats["DDR_CK_P"][chip].delay_ps + stats["DDR_CK_N"][chip].delay_ps)
        dqs_t = 0.5 * (stats[dp][chip].delay_ps + stats[dn][chip].delay_ps)
        dt = dqs_t - ck_t
        summary["sk4"][f"BYTE{b}@{chip}"] = round(dt, 2)
        print(f"  BYTE{b}@{chip}: DQS={dqs_t:6.2f}ps  CK={ck_t:6.2f}ps  DQS-CK={dt:+7.2f}ps [{'PASS' if -125.0<=dt<=300.0 else 'FAIL'}]")
    return summary


def _render_composite(board: BoardModel, segs: Sequence[TraceSegment], vias: Sequence[Via], title: str, out_png: Path) -> None:
    RENDERS_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(16, 7.6), dpi=180)
    fig.patch.set_facecolor("#0d1117")
    ddr_ids = board.ddr_groups.all_ddr_net_ids
    for ax, layer, color, ltitle in [(axes[0], "F.Cu", "#f43f5e", "F.Cu (Top — Green=Added 45-deg Accordions)"), (axes[1], "B.Cu", "#38bdf8", "B.Cu (Bottom — Green=Added 45-deg Accordions)")]:
        ax.set_facecolor("#111820")
        ax.plot([0, 72, 72, 0, 0], [0, 0, 64, 64, 0], color="#475569", lw=1.2, zorder=1)
        for s in segs:
            if s.layer != layer:
                continue
            spec = board.ddr_groups.get(s.net_id)
            if s.net_id not in ddr_ids:
                c, lw, z = "#334155", 0.55, 2
            elif s.is_meander:
                c, lw, z = "#34d399", 1.0, 5
            elif spec.signal_class.is_differential:
                c, lw, z = "#facc15", 1.1, 4
            else:
                c, lw, z = color, 0.72, 3
            ax.plot([s.start.x, s.end.x], [s.start.y, s.end.y], color=c, lw=lw, solid_capstyle="round", zorder=z)
        for v in vias:
            if v.net_id in ddr_ids:
                ax.add_patch(Circle((v.pos.x, v.pos.y), v.pad_mm / 2.0, facecolor="#e2e8f0", edgecolor="none", zorder=6))
        for fp in board.footprints.values():
            if fp.reference in ("U1", "U2", "U3"):
                for p in fp.pads:
                    if layer in p.layers:
                        ax.add_patch(Circle((p.pos.x, p.pos.y), max(p.size_mm) / 2.0, facecolor="#64748b", edgecolor="none", zorder=2))
                ax.text(fp.pos.x, fp.pos.y, fp.reference, color="#ffffff", fontsize=9, fontweight="bold", ha="center", va="center", zorder=8)
        ax.set_xlim(-1, 73)
        ax.set_ylim(65, -1)
        ax.set_aspect("equal")
        ax.set_title(ltitle, color="#f8fafc", fontsize=11, fontweight="bold", pad=6)
        ax.tick_params(colors="#94a3b8", labelsize=7.5)
        for sp in ax.spines.values():
            sp.set_edgecolor("#334155")
    fig.suptitle(title, color="#f8fafc", fontsize=12.5, fontweight="bold", y=0.97)
    handles = [
        plt.Line2D([0], [0], color="#f43f5e", lw=2, label="F.Cu orig"),
        plt.Line2D([0], [0], color="#38bdf8", lw=2, label="B.Cu orig"),
        plt.Line2D([0], [0], color="#34d399", lw=2, label="Added 45-deg accordion/coil"),
        plt.Line2D([0], [0], color="#facc15", lw=2, label="Diff pair (CK / DQS0..3)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=9, labelcolor="#e2e8f0", bbox_to_anchor=(0.5, 0.015))
    plt.tight_layout(rect=[0, 0.05, 1, 0.94])
    fig.savefig(out_png, dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    cfg = build_preset_config("JLC04161H-3313", "50_100", "fly_by")
    board = read_kicad_pcb(SRC_PCB, cfg)
    segs: List[TraceSegment] = list(board.segments)
    vias: List[Via] = list(board.vias)
    seg_tags: List[int] = list(range(len(segs)))
    pool = OceanBayPool()

    before_stats = measure_board_skews(board, segs, vias)
    before_sum = _print_summary("BEFORE (v1_flyby_orig)", before_stats)
    checker = DynamicLayerChecker(board, segs, vias)

    # 1. BYTE0..3 (SK-1 & SK-2)
    byte_defs = [(0,"U3","DDR_DQS0_P","DDR_DQS0_N"), (1,"U3","DDR_DQS1_P","DDR_DQS1_N"), (2,"U2","DDR_DQS2_P","DDR_DQS2_N"), (3,"U2","DDR_DQS3_P","DDR_DQS3_N")]
    print("\n--- Step 1: Matching BYTE0..3 (SK-1 & SK-2) ---")
    for b, chip, dp, dn in byte_defs:
        all_nets = [dp, dn, f"DDR_DM{b}"] + [f"DDR_DQ{8*b+i}" for i in range(8)]
        cur_delays = {n: before_stats[n][chip].delay_ps for n in all_nets}
        tgt_ps = max(cur_delays.values()) + 0.5
        for n in sorted(all_nets, key=lambda x: cur_delays[x]):
            cur_st = _build_net_graph_and_paths(board, segs, vias, before_stats[n]["nid"])[1][chip]
            if cur_st is None:
                continue
            need_ps = tgt_ps - cur_st.delay_ps
            if need_ps <= 0.5:
                continue
            add_ps = splice_length_on_net(board, segs, vias, checker, seg_tags, before_stats[n]["nid"], cur_st.seg_indices, need_ps, pool)
            print(f"  BYTE{b} {n:<11s}: need={need_ps:6.2f}ps  added={add_ps:6.2f}ps")

    # 2. CK_P/N (SK-1)
    mid_stats = measure_board_skews(board, segs, vias)
    ck_u2_tgt = max(mid_stats["DDR_CK_P"]["U2"].delay_ps, mid_stats["DDR_CK_N"]["U2"].delay_ps)
    ck_u3_tgt = max(mid_stats["DDR_CK_P"]["U3"].delay_ps, mid_stats["DDR_CK_N"]["U3"].delay_ps)
    print(f"\n--- Step 2: Matching CK_P/N (SK-1): U2={ck_u2_tgt:.2f}ps, U3={ck_u3_tgt:.2f}ps ---")
    for cn in ("DDR_CK_P", "DDR_CK_N"):
        nid = mid_stats[cn]["nid"]
        for chip, tgt in (("U3", ck_u3_tgt), ("U2", ck_u2_tgt)):
            other = "U2" if chip == "U3" else "U3"
            _, paths = _build_net_graph_and_paths(board, segs, vias, nid)
            pc, po = paths[chip], paths[other]
            if pc is None or po is None:
                continue
            excl = [i for i in pc.seg_indices if i not in set(po.seg_indices)]
            need_ps = tgt - pc.delay_ps
            if need_ps > 0.5:
                add_ps = splice_length_on_net(board, segs, vias, checker, seg_tags, nid, excl or pc.seg_indices, need_ps, pool)
                print(f"  {cn}@{chip}: need={need_ps:6.2f}ps  added={add_ps:6.2f}ps")

    # 3. ACC -> CK (SK-3)
    mid2 = measure_board_skews(board, segs, vias)
    ck_u2 = 0.5 * (mid2["DDR_CK_P"]["U2"].delay_ps + mid2["DDR_CK_N"]["U2"].delay_ps)
    ck_u3 = 0.5 * (mid2["DDR_CK_P"]["U3"].delay_ps + mid2["DDR_CK_N"]["U3"].delay_ps)
    acc_names = [f"DDR_A{i}" for i in range(15)] + [f"DDR_BA{i}" for i in range(3)] + ["DDR_RAS_B","DDR_CAS_B","DDR_WE_B","DDR_CS_B","DDR_CKE","DDR_ODT"]
    print(f"\n--- Step 3: Matching ACC@U2 ({ck_u2:.2f}ps) & ACC@U3 ({ck_u3:.2f}ps) ---")
    for an in acc_names:
        nid = mid2[an]["nid"]
        _, paths = _build_net_graph_and_paths(board, segs, vias, nid)
        p2, p3 = paths["U2"], paths["U3"]
        if p2 is None or p3 is None:
            continue
        s2, s3 = set(p2.seg_indices), set(p3.seg_indices)
        shared = [i for i in p2.seg_indices if i in s3]
        ex2 = [i for i in p2.seg_indices if i not in s3]
        ex3 = [i for i in p3.seg_indices if i not in s2]
        n2_ps, n3_ps = ck_u2 - p2.delay_ps, ck_u3 - p3.delay_ps
        if n2_ps > 6.0 and n3_ps > 6.0 and shared:
            sh_add = splice_length_on_net(board, segs, vias, checker, seg_tags, nid, shared, min(n2_ps, n3_ps), pool)
            if sh_add > 0:
                n2_ps -= sh_add
                n3_ps -= sh_add
                print(f"  {an:<10s}@SH: added={sh_add:6.2f}ps")
        for chip, excl, n_ps in (("U2", ex2, n2_ps), ("U3", ex3, n3_ps)):
            if n_ps > 6.0 and excl:
                add_ps = splice_length_on_net(board, segs, vias, checker, seg_tags, nid, excl, n_ps, pool)
                if add_ps > 0:
                    print(f"  {an:<10s}@{chip}: need={n_ps:6.2f}ps  added={add_ps:6.2f}ps")

    after_stats = measure_board_skews(board, segs, vias)
    after_sum = _print_summary("AFTER (v1_flyby_matched)", after_stats)

    OUT_PCB.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(SRC_PRO, OUT_PRO)
    ddr_ids = board.ddr_groups.all_ddr_net_ids
    write_kicad_pcb(
        SRC_PCB, OUT_PCB,
        solution=RoutingSolution(
            routed_net_ids=ddr_ids,
            segments=[s for s in segs if s.net_id in ddr_ids],
            vias=[v for v in vias if v.net_id in ddr_ids],
            replace_existing_ddr_copper=True,
        ),
    )

    drc = run_kicad_drc(OUT_PCB, refill_zones=True, severity_all=True)
    print(f"\nKiCad 10 DRC on {OUT_PCB}: errors={drc.error_count}, warnings={drc.warning_count}, unconnected={drc.unconnected_count}")
    if drc.error_count > 0:
        for v in drc.violations[:20]:
            if v.severity == "error":
                print(f"  [ERR] {v.violation_type}: {v.description} | {v.item_descriptions}")

    RENDERS_DIR.mkdir(parents=True, exist_ok=True)
    comp_png = RENDERS_DIR / "v1_flyby_matched_composite.png"
    _render_composite(board, segs, vias, f"Legacy v1 Fly-By Surgically Matched | DRC: {drc.error_count} err / {drc.unconnected_count} unc", comp_png)
    shutil.copy2(comp_png, BRAIN_COPY)
    for side, out_3d in (("top", RENDERS_DIR / "v1_flyby_matched_3d_top.png"), ("bottom", RENDERS_DIR / "v1_flyby_matched_3d_bottom.png")):
        subprocess.run([str(KICAD_CLI), "pcb", "render", "--side", side, "--width", "1280", "--height", "960", "--output", str(out_3d), str(OUT_PCB)], check=False, capture_output=True)
    (LEGACY_DIR / "v1_flyby_match_metrics.json").write_text(
        json.dumps({"before": before_sum, "after": after_sum, "drc_errors": drc.error_count, "drc_unconnected": drc.unconnected_count}, indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved composite: {comp_png}")


if __name__ == "__main__":
    main()
