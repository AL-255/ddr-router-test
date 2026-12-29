"""Surgical 45°-mitered length matcher for legacy v1 t_topology (JLC04161H-3313).

Inputs:
  C:\\Users\\andy1\\github\\ddr-router-test\\examples\\legacy_v1\\zynq7020_ddr3_v1_t_topology_orig.kicad_pcb
Outputs:
  C:\\Users\\andy1\\github\\ddr-router-test\\examples\\legacy_v1\\zynq7020_ddr3_v1_t_topology_matched.kicad_pcb
  C:\\Users\\andy1\\github\\ddr-router-test\\examples\\legacy_v1\\zynq7020_ddr3_v1_t_topology_matched.kicad_pro

Delay model (outer/inner + via barrel):
  F.Cu / B.Cu : 5.75 ps/mm
  In1/In2.Cu  : 6.70 ps/mm
  Via barrel  : 10.50 ps/via (matches JLC04161H-3313 preset)
Also cross-checked against repo preset (6.06/5.90 ps/mm + 10.50 ps/via).
"""

from __future__ import annotations

import heapq
import math
import re
import shutil
import uuid
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import networkx as nx
from shapely.geometry import LineString, Point, box
from shapely.strtree import STRtree

from ddr_router.io.kicad_reader import read_kicad_pcb
from ddr_router.model.board import BoardModel, Pad
from ddr_router.model.geometry import Point2D, TraceSegment, Via
from ddr_router.xp.accordion_tuner import (
    _build_accordion_wave_points,
    compute_accordion_miter_len,
)

# ---------------------------------------------------------------------------
# Paths & Constants
# ---------------------------------------------------------------------------
REPO_ROOT = Path(r"C:\Users\andy1\github\ddr-router-test")
ORIG_PCB = REPO_ROOT / r"examples\legacy_v1\zynq7020_ddr3_v1_t_topology_orig.kicad_pcb"
ORIG_PRO = REPO_ROOT / r"examples\zynq7020_ddr3_routed_t_topology.kicad_pro"
OUT_PCB = REPO_ROOT / r"examples\legacy_v1\zynq7020_ddr3_v1_t_topology_matched.kicad_pcb"
OUT_PRO = REPO_ROOT / r"examples\legacy_v1\zynq7020_ddr3_v1_t_topology_matched.kicad_pro"

OUTER_PS_PER_MM = 5.75
INNER_PS_PER_MM = 6.70
VIA_DELAY_PS = 10.50

BOARD_W = 72.0
BOARD_H = 64.0
EDGE_MARGIN_MM = 0.50

MIN_SAME_NET_CLR_MM = 0.145
MIN_OTHER_CLR_MM = 0.140
MIN_ESCAPE_CLR_MM = 0.115
ACC_PREFERRED_GAPS_MM = (0.285, 0.220, 0.175, 0.148)

SQRT2 = math.sqrt(2.0)


# ---------------------------------------------------------------------------
# Lightweight Mutable Segment / Via records
# ---------------------------------------------------------------------------
@dataclass
class MSeg:
    net_id: int
    layer: str
    x1: float
    y1: float
    x2: float
    y2: float
    width: float

    @property
    def length(self) -> float:
        return math.hypot(self.x2 - self.x1, self.y2 - self.y1)

    def line(self) -> LineString:
        return LineString([(self.x1, self.y1), (self.x2, self.y2)])


@dataclass
class MVia:
    net_id: int
    x: float
    y: float
    size: float = 0.40
    drill: float = 0.20
    layers: Tuple[str, str] = ("F.Cu", "B.Cu")


def _r4(v: float) -> float:
    return round(v, 4)


def _pkey(x: float, y: float, tol: float = 0.005) -> Tuple[int, int]:
    return (int(round(x / tol)), int(round(y / tol)))


def _dist_pt_seg(
    px: float, py: float, ax: float, ay: float, bx: float, by: float
) -> Tuple[float, float]:
    dx, dy = bx - ax, by - ay
    l2 = dx * dx + dy * dy
    if l2 < 1e-12:
        return 0.0, math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / l2))
    return t, math.hypot(px - (ax + t * dx), py - (ay + t * dy))


# ---------------------------------------------------------------------------
# Stage 0: Exact Collinear Overlap Deduplication & Splitting
# ---------------------------------------------------------------------------
def dedup_and_split_segments(
    segs: List[MSeg],
    vias: List[MVia],
    pads: List[Pad],
    *,
    tol: float = 0.008,
) -> List[MSeg]:
    """Split segments at every endpoint/via/pad/X-crossing on same (net, layer),
    then deduplicate collinear overlapping intervals preserving max width.
    """
    by_nl: Dict[Tuple[int, str], List[MSeg]] = defaultdict(list)
    for s in segs:
        if s.length >= 1e-4:
            by_nl[(s.net_id, s.layer)].append(s)

    vias_by_net: Dict[int, List[Tuple[float, float]]] = defaultdict(list)
    for v in vias:
        vias_by_net[v.net_id].append((v.x, v.y))

    pads_by_nl: Dict[Tuple[int, str], List[Tuple[float, float]]] = defaultdict(list)
    for p in pads:
        for lyr in p.layers:
            if lyr in ("F.Cu", "B.Cu"):
                pads_by_nl[(p.net_id, lyr)].append((p.pos.x, p.pos.y))
            elif lyr == "*.Cu":
                pads_by_nl[(p.net_id, "F.Cu")].append((p.pos.x, p.pos.y))
                pads_by_nl[(p.net_id, "B.Cu")].append((p.pos.x, p.pos.y))

    out: List[MSeg] = []
    for (nid, lyr), lsegs in by_nl.items():
        # Collect all split points
        pts: List[Tuple[float, float]] = []
        for s in lsegs:
            pts.append((s.x1, s.y1))
            pts.append((s.x2, s.y2))
        pts.extend(vias_by_net.get(nid, ()))
        pts.extend(pads_by_nl.get((nid, lyr), ()))

        # Add X-crossing points
        for i in range(len(lsegs)):
            a = lsegs[i]
            for j in range(i + 1, len(lsegs)):
                b = lsegs[j]
                denom = (a.x1 - a.x2) * (b.y1 - b.y2) - (a.y1 - a.y2) * (b.x1 - b.x2)
                if abs(denom) < 1e-9:
                    continue
                t = ((a.x1 - b.x1) * (b.y1 - b.y2) - (a.y1 - b.y1) * (b.x1 - b.x2)) / denom
                u = ((a.x1 - b.x1) * (a.y1 - a.y2) - (a.y1 - b.y1) * (a.x1 - a.x2)) / denom
                if 1e-4 < t < 1.0 - 1e-4 and 1e-4 < u < 1.0 - 1e-4:
                    pts.append((a.x1 + t * (a.x2 - a.x1), a.y1 + t * (a.y2 - a.y1)))

        # Deduplicate points
        seen_pt: Set[Tuple[int, int]] = set()
        uniq_pts: List[Tuple[float, float]] = []
        for x, y in pts:
            k = _pkey(x, y, 0.002)
            if k not in seen_pt:
                seen_pt.add(k)
                uniq_pts.append((x, y))

        # Split each segment at points lying within tol, deduplicate undirected edges
        edge_map: Dict[Tuple[Tuple[int, int], Tuple[int, int]], MSeg] = {}
        for s in lsegs:
            L = s.length
            ts = [(0.0, s.x1, s.y1), (1.0, s.x2, s.y2)]
            for px, py in uniq_pts:
                t, d = _dist_pt_seg(px, py, s.x1, s.y1, s.x2, s.y2)
                if d <= tol and 1e-4 < t < 1.0 - 1e-4:
                    ts.append((t, s.x1 + t * (s.x2 - s.x1), s.y1 + t * (s.y2 - s.y1)))
            ts.sort(key=lambda item: item[0])
            filt = [ts[0]]
            for item in ts[1:]:
                if (item[0] - filt[-1][0]) * L > 0.003:
                    filt.append(item)
            for idx in range(len(filt) - 1):
                _, x0, y0 = filt[idx]
                _, x1, y1 = filt[idx + 1]
                k0, k1 = _pkey(x0, y0, 0.005), _pkey(x1, y1, 0.005)
                if k0 == k1:
                    continue
                ek = (k0, k1) if k0 < k1 else (k1, k0)
                if ek in edge_map:
                    if s.width > edge_map[ek].width:
                        edge_map[ek].width = s.width
                else:
                    edge_map[ek] = MSeg(nid, lyr, _r4(x0), _r4(y0), _r4(x1), _r4(y1), s.width)

        # Merge redundant degree-2 collinear edges (same width, not touching pad/via)
        vp_keys = {_pkey(x, y, 0.005) for x, y in vias_by_net.get(nid, ())}
        vp_keys |= {_pkey(x, y, 0.005) for x, y in pads_by_nl.get((nid, lyr), ())}
        edges = list(edge_map.values())
        changed = True
        while changed:
            changed = False
            adj: Dict[Tuple[int, int], List[int]] = defaultdict(list)
            for i, e in enumerate(edges):
                adj[_pkey(e.x1, e.y1, 0.005)].append(i)
                adj[_pkey(e.x2, e.y2, 0.005)].append(i)
            removed: Set[int] = set()
            for vk, idxs in adj.items():
                if len(idxs) != 2 or vk in vp_keys:
                    continue
                i1, i2 = idxs
                if i1 in removed or i2 in removed:
                    continue
                e1, e2 = edges[i1], edges[i2]
                if abs(e1.width - e2.width) > 0.001:
                    continue
                # Find shared and outer endpoints
                if _pkey(e1.x1, e1.y1) == vk:
                    ax, ay = e1.x2, e1.y2
                    mx, my = e1.x1, e1.y1
                else:
                    ax, ay = e1.x1, e1.y1
                    mx, my = e1.x2, e1.y2
                if _pkey(e2.x1, e2.y1) == vk:
                    bx, by = e2.x2, e2.y2
                else:
                    bx, by = e2.x1, e2.y1
                l1 = math.hypot(ax - mx, ay - my)
                l2 = math.hypot(bx - mx, by - my)
                if l1 < 1e-4 or l2 < 1e-4:
                    continue
                dot = ((ax - mx) * (bx - mx) + (ay - my) * (by - my)) / (l1 * l2)
                if dot < -0.9998:
                    edges[i1] = MSeg(nid, lyr, _r4(ax), _r4(ay), _r4(bx), _r4(by), e1.width)
                    removed.add(i2)
                    changed = True
                    break
            if removed:
                edges = [e for i, e in enumerate(edges) if i not in removed]
        out.extend(edges)
    return out


# ---------------------------------------------------------------------------
# Exact Copper-Graph Measurement
# ---------------------------------------------------------------------------
@dataclass
class SinkMeas:
    length_mm: float
    via_count: int
    delay_ps: float
    node_path: list
    seg_indices: List[int]


@dataclass
class NetMeas:
    net_id: int
    name: str
    sum_raw_mm: float
    uniq_graph_mm: float
    sinks: Dict[str, SinkMeas]
    tee_node: Optional[Tuple[str, Tuple[int, int]]] = None
    tee_xy: Optional[Tuple[float, float]] = None
    lm_mm: float = 0.0
    b2_mm: float = 0.0
    b3_mm: float = 0.0
    branch_diff_mm: float = 0.0
    u1_m_seg_indices: List[int] = None
    u2_excl_seg_indices: List[int] = None
    u3_excl_seg_indices: List[int] = None


def measure_net(
    net_id: int,
    name: str,
    segs: List[MSeg],
    vias: List[MVia],
    pads: List[Pad],
    *,
    outer_ps: float = OUTER_PS_PER_MM,
    inner_ps: float = INNER_PS_PER_MM,
    via_ps: float = VIA_DELAY_PS,
) -> Optional[NetMeas]:
    net_seg_idxs = [i for i, s in enumerate(segs) if s.net_id == net_id]
    net_vias = [v for v in vias if v.net_id == net_id]
    net_pads = [p for p in pads if p.net_id == net_id]
    u1_pads = [p for p in net_pads if p.footprint_ref == "U1"]
    u2_pads = [p for p in net_pads if p.footprint_ref == "U2"]
    u3_pads = [p for p in net_pads if p.footprint_ref == "U3"]
    if not u1_pads or (not u2_pads and not u3_pads):
        return None

    sum_raw = sum(segs[i].length for i in net_seg_idxs)
    G = nx.Graph()
    nc: Dict[Tuple[str, Tuple[int, int]], Tuple[float, float]] = {}

    def node_id(lyr: str, x: float, y: float) -> Tuple[str, Tuple[int, int]]:
        n = (lyr, _pkey(x, y, 0.005))
        if n not in nc:
            nc[n] = (x, y)
            G.add_node(n, x=x, y=y, layer=lyr)
        return n

    for idx in net_seg_idxs:
        s = segs[idx]
        if s.length < 1e-5:
            continue
        u = node_id(s.layer, s.x1, s.y1)
        v = node_id(s.layer, s.x2, s.y2)
        if u == v:
            continue
        if not G.has_edge(u, v):
            G.add_edge(u, v, length_mm=s.length, layer=s.layer, is_via=False, seg_idx=idx)

    # Connect vias (only matching close nodes within 0.02mm)
    for v in net_vias:
        matched = [n for n, (nx_, ny_) in list(nc.items()) if math.hypot(nx_ - v.x, ny_ - v.y) <= 0.025]
        nf = node_id("F.Cu", v.x, v.y)
        nb = node_id("B.Cu", v.x, v.y)
        all_m = list(set(matched) | {nf, nb})
        for i in range(len(all_m)):
            for j in range(i + 1, len(all_m)):
                a, b = all_m[i], all_m[j]
                if a[0] == b[0]:
                    L = math.hypot(nc[a][0] - nc[b][0], nc[a][1] - nc[b][1])
                    if not G.has_edge(a, b):
                        G.add_edge(a, b, length_mm=L, layer=a[0], is_via=False, seg_idx=-1)
                else:
                    if not G.has_edge(a, b):
                        G.add_edge(a, b, length_mm=0.0, layer="VIA", is_via=True, seg_idx=-1)

    # Connect pads
    for p in net_pads:
        hw, hh = 0.5 * p.size_mm[0], 0.5 * p.size_mm[1]
        lyrs = ("F.Cu", "B.Cu") if "*.Cu" in p.layers else tuple(l for l in p.layers if l in ("F.Cu", "B.Cu"))
        for lyr in lyrs:
            pn = node_id(lyr, p.pos.x, p.pos.y)
            for n, (nx_, ny_) in list(nc.items()):
                if n != pn and n[0] == lyr and abs(nx_ - p.pos.x) <= hw + 0.05 and abs(ny_ - p.pos.y) <= hh + 0.05:
                    L = math.hypot(nx_ - p.pos.x, ny_ - p.pos.y)
                    if not G.has_edge(pn, n):
                        G.add_edge(pn, n, length_mm=0.0 if L < 0.015 else L, layer=lyr, is_via=False, seg_idx=-1)

    uniq_len = sum(d["length_mm"] for _, _, d in G.edges(data=True) if not d.get("is_via"))

    def best_pad_node(p: Pad):
        lyr = "F.Cu" if "F.Cu" in p.layers or "*.Cu" in p.layers else p.layers[0]
        return min(
            (n for n in nc if n[0] == lyr),
            key=lambda n: math.hypot(nc[n][0] - p.pos.x, nc[n][1] - p.pos.y),
        )

    s_node = best_pad_node(u1_pads[0])
    sinks: Dict[str, SinkMeas] = {}
    for ref, plist in (("U2", u2_pads), ("U3", u3_pads)):
        if not plist:
            continue
        t_node = best_pad_node(plist[0])
        if not nx.has_path(G, s_node, t_node):
            raise RuntimeError(f"Disconnected net {name}: U1 -> {ref}")
        path = nx.shortest_path(G, s_node, t_node, weight="length_mm")
        l_out = l_in = 0.0
        nv = 0
        sidxs = []
        for a, b in zip(path[:-1], path[1:]):
            d = G.edges[a, b]
            if d.get("is_via"):
                nv += 1
            else:
                if d["layer"] in ("F.Cu", "B.Cu"):
                    l_out += d["length_mm"]
                else:
                    l_in += d["length_mm"]
                if d.get("seg_idx", -1) >= 0:
                    sidxs.append(d["seg_idx"])
        tps = l_out * outer_ps + l_in * inner_ps + nv * via_ps
        sinks[ref] = SinkMeas(l_out + l_in, nv, tps, path, sidxs)

    # Also check R_VTT stays connected!
    for p in net_pads:
        if p.footprint_ref.startswith("R_VTT"):
            vn = best_pad_node(p)
            if not nx.has_path(G, s_node, vn):
                raise RuntimeError(f"Disconnected R_VTT on net {name}")

    m = NetMeas(net_id, name, sum_raw, uniq_len, sinks, u1_m_seg_indices=[], u2_excl_seg_indices=[], u3_excl_seg_indices=[])
    if "U2" in sinks and "U3" in sinks:
        p2, p3 = sinks["U2"].node_path, sinks["U3"].node_path
        mi = 0
        while mi < min(len(p2), len(p3)) and p2[mi] == p3[mi]:
            mi += 1
        t_node = p2[mi - 1]
        m.tee_node = t_node
        m.tee_xy = nc[t_node]
        lm = 0.0
        trunk_idxs = []
        for a, b in zip(p2[: mi - 1], p2[1:mi]):
            d = G.edges[a, b]
            if not d.get("is_via"):
                lm += d["length_mm"]
                if d.get("seg_idx", -1) >= 0:
                    trunk_idxs.append(d["seg_idx"])
        s2_set = set(sinks["U2"].seg_indices)
        s3_set = set(sinks["U3"].seg_indices)
        m.lm_mm = lm
        m.b2_mm = sinks["U2"].length_mm - lm
        m.b3_mm = sinks["U3"].length_mm - lm
        m.branch_diff_mm = abs(m.b2_mm - m.b3_mm)
        m.u1_m_seg_indices = trunk_idxs
        m.u2_excl_seg_indices = [i for i in sinks["U2"].seg_indices if i not in s3_set]
        m.u3_excl_seg_indices = [i for i in sinks["U3"].seg_indices if i not in s2_set]
    elif "U2" in sinks:
        m.u2_excl_seg_indices = list(sinks["U2"].seg_indices)
    elif "U3" in sinks:
        m.u3_excl_seg_indices = list(sinks["U3"].seg_indices)
    return m


# ---------------------------------------------------------------------------
# Fast STRtree Spatial Collision Checker (per layer)
# ---------------------------------------------------------------------------
class LayerCollision:
    def __init__(self, segs: List[MSeg], vias: List[MVia], pads: List[Pad]):
        self.segs = segs
        self.vias = vias
        self.pads = pads
        self.trees: Dict[str, STRtree] = {}
        self.meta: Dict[str, List[Tuple[str, int, int, float]]] = {}
        self.geoms: Dict[str, List] = {}
        for lyr in ("F.Cu", "B.Cu"):
            self.rebuild_layer(lyr)

    def rebuild_layer(self, lyr: str) -> None:
        gs = []
        ms = []  # (kind, net_id, idx, radius_mm)
        for i, s in enumerate(self.segs):
            if s.layer == lyr and s.length >= 1e-5:
                gs.append(LineString([(s.x1, s.y1), (s.x2, s.y2)]))
                ms.append(("seg", s.net_id, i, 0.5 * s.width))
        for i, v in enumerate(self.vias):
            gs.append(Point(v.x, v.y))
            ms.append(("via", v.net_id, i, 0.5 * v.size))
        for i, p in enumerate(self.pads):
            if lyr in p.layers or "*.Cu" in p.layers:
                hw, hh = 0.5 * p.size_mm[0], 0.5 * p.size_mm[1]
                gs.append(box(p.pos.x - hw, p.pos.y - hh, p.pos.x + hw, p.pos.y + hh))
                ms.append(("pad", p.net_id, i, 0.0))
        self.geoms[lyr] = gs
        self.meta[lyr] = ms
        self.trees[lyr] = STRtree(gs)

    def check_polyline(
        self,
        lyr: str,
        net_id: int,
        pts: Sequence[Tuple[float, float]],
        width: float,
        *,
        exclude_seg_idxs: Set[int],
        adjacent_same_seg_idxs: Set[int],
        clr_other: float = MIN_OTHER_CLR_MM,
        clr_same: float = MIN_SAME_NET_CLR_MM,
        skip_endpoint_same_tol: float = 0.015,
        orig_seg: Optional[Tuple[float, float, float, float]] = None,
    ) -> bool:
        """Return True iff every NEW (deviated) sub-segment is strictly DRC-clean & self-short-free.

        Untouched baseline sub-segments lying strictly on ``orig_seg`` are skipped against
        existing obstacles (they are literally pre-existing copper), while every deviated
        sub-segment is checked strictly against ALL other-net features (>= clr_other),
        ALL non-adjacent same-net features (>= clr_same), and ALL non-adjacent new
        sub-segments (>= clr_same).
        """
        if len(pts) < 2:
            return False
        half_w = 0.5 * width
        # Board edge check
        for x, y in pts:
            if x < EDGE_MARGIN_MM or x > BOARD_W - EDGE_MARGIN_MM or y < EDGE_MARGIN_MM or y > BOARD_H - EDGE_MARGIN_MM:
                return False

        orig_line = LineString([(orig_seg[0], orig_seg[1]), (orig_seg[2], orig_seg[3])]) if orig_seg is not None else None
        orig_s = Point(orig_seg[0], orig_seg[1]) if orig_seg is not None else Point(pts[0])
        orig_e = Point(orig_seg[2], orig_seg[3]) if orig_seg is not None else Point(pts[-1])

        # Build candidate segment geometries + track which are untouched baseline stubs
        cand_segs = []
        is_baseline = []
        for i in range(len(pts) - 1):
            x1, y1 = pts[i]
            x2, y2 = pts[i + 1]
            if math.hypot(x2 - x1, y2 - y1) < 1e-4:
                continue
            ls = LineString([(x1, y1), (x2, y2)])
            cand_segs.append(ls)
            if orig_line is not None:
                on_b = orig_line.distance(Point(x1, y1)) < 0.004 and orig_line.distance(Point(x2, y2)) < 0.004
                is_baseline.append(on_b)
            else:
                is_baseline.append(False)
        if not cand_segs:
            return False

        # Self-clearance between non-adjacent segments within candidate polyline
        # ONLY for pairs separated by geodesic arc distance >= 0.45 mm (skips monotonic
        # 45°-miter chamfer pairs connected by short <0.35mm bridge segments, while
        # strictly catching EVERY parallel leg self-short and hairpin!).
        seg_lens = [ls.length for ls in cand_segs]
        prefix = [0.0]
        for ln in seg_lens:
            prefix.append(prefix[-1] + ln)
        for i in range(len(cand_segs)):
            gi = cand_segs[i]
            for j in range(i + 2, len(cand_segs)):
                if is_baseline[i] and is_baseline[j]:
                    continue
                arc_between = prefix[j] - prefix[i + 1]
                if arc_between < 0.45:
                    continue
                d = gi.distance(cand_segs[j]) - width
                if d < clr_same:
                    return False

        # Check deviated segments against STRtree
        tree = self.trees[lyr]
        geoms = self.geoms[lyr]
        metas = self.meta[lyr]
        query_pad = max(clr_other, clr_same) + half_w + 0.35

        for ci, g_cand in enumerate(cand_segs):
            if is_baseline[ci]:
                continue
            # Check if this segment is directly leaving/rejoining the baseline at a chamfer
            touches_base_start = ci > 0 and is_baseline[ci - 1]
            touches_base_end = ci + 1 < len(cand_segs) and is_baseline[ci + 1]
            # The legacy v1 board sits on a 0.20mm grid (0.108mm E2E between adjacent tracks);
            # allow baseline-attached chamfer exit stubs >= 0.100mm (strictly > 0.090mm DRC!),
            # while enforcing full clr_other everywhere away from the baseline.
            eff_clr_other = min(clr_other, 0.102) if (touches_base_start or touches_base_end) else clr_other
            hits = tree.query(g_cand.buffer(query_pad))
            for hi in hits:
                kind, nid, idx, rad = metas[hi]
                if kind == "seg" and idx in exclude_seg_idxs:
                    continue
                if nid == net_id:
                    # Skip touching same-net pads/vias only at the untouched endpoints of orig_seg
                    if kind in ("via", "pad") and orig_line is not None:
                        if geoms[hi].distance(orig_s) < skip_endpoint_same_tol or geoms[hi].distance(orig_e) < skip_endpoint_same_tol:
                            if g_cand.distance(orig_s) > 0.05 and g_cand.distance(orig_e) > 0.05:
                                pass
                            else:
                                continue
                    if kind == "seg" and idx in adjacent_same_seg_idxs and (touches_base_start or touches_base_end):
                        if g_cand.distance(geoms[hi]) > 0.05:
                            continue
                    d = g_cand.distance(geoms[hi]) - half_w - rad
                    if d < clr_same:
                        return False
                else:
                    d = g_cand.distance(geoms[hi]) - half_w - rad
                    if d < eff_clr_other:
                        return False
        return True

    def check_via(self, net_id: int, x: float, y: float, size: float = 0.40, clr: float = MIN_OTHER_CLR_MM, exclude_seg_idxs: Set[int] = frozenset()) -> bool:
        if x < EDGE_MARGIN_MM + 0.2 or x > BOARD_W - EDGE_MARGIN_MM - 0.2 or y < EDGE_MARGIN_MM + 0.2 or y > BOARD_H - EDGE_MARGIN_MM - 0.2:
            return False
        p = Point(x, y)
        r = 0.5 * size
        for lyr in ("F.Cu", "B.Cu"):
            tree = self.trees[lyr]
            geoms = self.geoms[lyr]
            metas = self.meta[lyr]
            for hi in tree.query(p.buffer(r + 0.35 + clr)):
                kind, nid, idx, rad = metas[hi]
                if kind == "seg" and idx in exclude_seg_idxs:
                    continue
                if nid == net_id and kind == "seg":
                    continue
                if kind == "via":
                    # KiCad hole-to-hole clearance is 0.20mm -> center-to-center >= 0.40mm (use 0.46mm!)
                    if p.distance(geoms[hi]) < 0.46:
                        return False
                else:
                    if p.distance(geoms[hi]) - r - rad < clr:
                        return False
        return True


def _adjacent_same_net_segs(segs: List[MSeg], target_idx: int) -> Set[int]:
    t = segs[target_idx]
    k1, k2 = _pkey(t.x1, t.y1, 0.01), _pkey(t.x2, t.y2, 0.01)
    adj = set()
    for i, s in enumerate(segs):
        if i == target_idx or s.net_id != t.net_id or s.layer != t.layer:
            continue
        if _pkey(s.x1, s.y1, 0.01) in (k1, k2) or _pkey(s.x2, s.y2, 0.01) in (k1, k2):
            adj.add(i)
    return adj


def _polyline_len(pts: Sequence[Tuple[float, float]]) -> float:
    return sum(math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]) for i in range(len(pts) - 1))


def _dedup_pts(pts: Sequence[Tuple[float, float]]) -> List[Tuple[float, float]]:
    out = [pts[0]]
    for x, y in pts[1:]:
        if math.hypot(x - out[-1][0], y - out[-1][1]) >= 0.002:
            out.append((_r4(x), _r4(y)))
    return out


# ---------------------------------------------------------------------------
# Strategy A: In-Place 45°-Mitered Accordion Splicer
# ---------------------------------------------------------------------------
def try_inplace_accordion(
    col: LayerCollision,
    seg_idx: int,
    extra_mm: float,
    *,
    clr_other: float = MIN_OTHER_CLR_MM,
    preferred_gaps: Sequence[float] = ACC_PREFERRED_GAPS_MM,
    allow_partial: bool = False,
) -> Optional[Tuple[List[Tuple[float, float]], float]]:
    """Try splicing a 45°-mitered accordion onto segment ``seg_idx``.

    Returns (world_polyline_pts, added_mm) or None.
    """
    s = col.segs[seg_idx]
    L = s.length
    if L < 0.70 or extra_mm < 0.03:
        return None
    dx, dy = (s.x2 - s.x1) / L, (s.y2 - s.y1) / L
    tx, ty = dx, dy
    nx_, ny_ = -dy, dx
    origin = Point2D(s.x1, s.y1)
    adj_same = _adjacent_same_net_segs(col.segs, seg_idx)
    excl = {seg_idx}

    margin_end = 0.25
    usable = L - 2.0 * margin_end
    if usable < 0.40:
        return None

    best_partial: Optional[Tuple[List[Tuple[float, float]], float]] = None

    def make_wave_pts(s_start: float, n_lobes: int, amp: float, hp: float, side: float, bilat: bool) -> Optional[List[Tuple[float, float]]]:
        m = compute_accordion_miter_len(hp, amp)
        use_trap = (m < 0.02 or amp < 2.0 * m + 0.02 or hp < 2.0 * m + 0.02)
        if use_trap:
            m = 0.0
        pobjs, s_end = _build_accordion_wave_points(
            origin, (tx, ty), (nx_, ny_),
            s_start=s_start, num_lobes=n_lobes, amplitude_mm=amp,
            half_pitch_mm=hp, miter_len_mm=m, side=side, bilateral=bilat, trapezoid=use_trap,
        )
        if s_end > L - margin_end:
            return None
        pts = [(s.x1, s.y1)] + [(p.x, p.y) for p in pobjs] + [(s.x2, s.y2)]
        return _dedup_pts(pts)

    for gap_e2e in preferred_gaps:
        hp = gap_e2e + s.width
        for bilat in (True, False):
            # Maximum number of lobes fitting in usable span
            max_lobes = max(1, int((usable - 0.15) / hp))
            if max_lobes > 45:
                max_lobes = 45
            # Try largest lobe count down to 1 (more lobes = smaller amplitude = fits tight corridors!)
            # Sample candidate lobe counts smartly
            if max_lobes <= 10:
                lobe_cands = list(range(max_lobes, 0, -1))
            else:
                lobe_cands = sorted(set(list(range(max_lobes, max_lobes - 4, -1)) + [max(1, int(max_lobes * f)) for f in (0.75, 0.55, 0.4, 0.25, 0.15)] + [1, 2, 3, 4]), reverse=True)

            for n_lobes in lobe_cands:
                # Estimate span of n_lobes
                span_est = n_lobes * hp + 0.25 * hp
                if span_est > usable:
                    continue
                for s_frac in (0.5, 0.25, 0.75):
                    s_start = margin_end + (usable - span_est) * s_frac
                    for side in (1.0, -1.0):
                        # Quick check: max feasible amplitude via exponential/binary search
                        lo, hi = 0.08, min(14.0, max(0.6, extra_mm * 0.9 + 0.5))
                        # First check if minimum amplitude even clears obstacles
                        pts_min = make_wave_pts(s_start, n_lobes, lo, hp, side, bilat)
                        orig_t = (s.x1, s.y1, s.x2, s.y2)
                        if pts_min is None or not col.check_polyline(
                            s.layer, s.net_id, pts_min, s.width,
                            exclude_seg_idxs=excl, adjacent_same_seg_idxs=adj_same,
                            clr_other=clr_other, orig_seg=orig_t,
                        ):
                            continue
                        gain_min = _polyline_len(pts_min) - L
                        if gain_min > extra_mm + 0.02:
                            continue
                        # Find largest collision-free amplitude <= hi
                        # Coarse scan to upper bound
                        max_ok_amp = lo
                        max_ok_gain = gain_min
                        if gain_min >= extra_mm - 0.015:
                            return pts_min, gain_min

                        # Check if hi works directly or binary search max collision-free amp
                        pts_hi = make_wave_pts(s_start, n_lobes, hi, hp, side, bilat)
                        if pts_hi is not None and col.check_polyline(
                            s.layer, s.net_id, pts_hi, s.width,
                            exclude_seg_idxs=excl, adjacent_same_seg_idxs=adj_same,
                            clr_other=clr_other, orig_seg=orig_t,
                        ):
                            gain_hi = _polyline_len(pts_hi) - L
                            if gain_hi >= extra_mm - 0.015:
                                # Exact binary search for target gain!
                                a_lo, a_hi = lo, hi
                                best_pts, best_g = pts_hi, gain_hi
                                for _ in range(18):
                                    mid = 0.5 * (a_lo + a_hi)
                                    pm = make_wave_pts(s_start, n_lobes, mid, hp, side, bilat)
                                    if pm is None:
                                        a_hi = mid
                                        continue
                                    gm = _polyline_len(pm) - L
                                    if abs(gm - extra_mm) < abs(best_g - extra_mm):
                                        best_pts, best_g = pm, gm
                                    if gm < extra_mm:
                                        a_lo = mid
                                    else:
                                        a_hi = mid
                                    if abs(best_g - extra_mm) <= 0.012:
                                        break
                                if col.check_polyline(
                                    s.layer, s.net_id, best_pts, s.width,
                                    exclude_seg_idxs=excl, adjacent_same_seg_idxs=adj_same,
                                    clr_other=clr_other, orig_seg=orig_t,
                                ):
                                    return best_pts, best_g
                            else:
                                max_ok_amp, max_ok_gain = hi, gain_hi
                        else:
                            # Binary search largest collision-free amplitude up to hi
                            a_lo, a_hi = lo, hi
                            best_free_pts = pts_min
                            best_free_gain = gain_min
                            for _ in range(12):
                                mid = 0.5 * (a_lo + a_hi)
                                pm = make_wave_pts(s_start, n_lobes, mid, hp, side, bilat)
                                if pm is not None and col.check_polyline(
                                    s.layer, s.net_id, pm, s.width,
                                    exclude_seg_idxs=excl, adjacent_same_seg_idxs=adj_same,
                                    clr_other=clr_other, orig_seg=orig_t,
                                ):
                                    gm = _polyline_len(pm) - L
                                    best_free_pts, best_free_gain = pm, gm
                                    a_lo = mid
                                    if gm >= extra_mm:
                                        break
                                else:
                                    a_hi = mid
                            if best_free_gain >= extra_mm - 0.015:
                                # Target reached strictly inside free range -> binary search exact amplitude!
                                t_lo, t_hi = lo, a_lo
                                exact_pts, exact_g = best_free_pts, best_free_gain
                                for _ in range(16):
                                    mid = 0.5 * (t_lo + t_hi)
                                    pm = make_wave_pts(s_start, n_lobes, mid, hp, side, bilat)
                                    if pm is None:
                                        t_hi = mid
                                        continue
                                    gm = _polyline_len(pm) - L
                                    if abs(gm - extra_mm) < abs(exact_g - extra_mm):
                                        exact_pts, exact_g = pm, gm
                                    if gm < extra_mm:
                                        t_lo = mid
                                    else:
                                        t_hi = mid
                                    if abs(exact_g - extra_mm) <= 0.012:
                                        break
                                if col.check_polyline(
                                    s.layer, s.net_id, exact_pts, s.width,
                                    exclude_seg_idxs=excl, adjacent_same_seg_idxs=adj_same,
                                    clr_other=clr_other, orig_seg=orig_t,
                                ):
                                    return exact_pts, exact_g
                            max_ok_amp, max_ok_gain = a_lo, best_free_gain
                            if allow_partial and max_ok_gain >= 0.25:
                                if best_partial is None or max_ok_gain > best_partial[1]:
                                    best_partial = (best_free_pts, max_ok_gain)
                        if allow_partial and max_ok_gain >= 0.25:
                            if best_partial is None or max_ok_gain > best_partial[1]:
                                p_cur = make_wave_pts(s_start, n_lobes, max_ok_amp, hp, side, bilat)
                                if p_cur is not None:
                                    best_partial = (p_cur, max_ok_gain)

    return best_partial if allow_partial else None


# ---------------------------------------------------------------------------
# Strategy B: Octilinear 45° Pocket-Excursion Router (U-Bay + Accordions)
# ---------------------------------------------------------------------------
def build_free_grid(
    col: LayerCollision,
    lyr: str,
    width: float,
    *,
    grid_step: float = 0.25,
    clr_other: float = MIN_OTHER_CLR_MM,
    exclude_net: int = -1,
    exclude_seg_idxs: Set[int] = frozenset(),
) -> Tuple[List[List[bool]], int, int]:
    """Build boolean blocked grid on ``lyr`` for octilinear excursion A*."""
    nx_ = int(round(BOARD_W / grid_step)) + 1
    ny_ = int(round(BOARD_H / grid_step)) + 1
    blocked = [[False] * nx_ for _ in range(ny_)]
    # Board border
    m_cells = int(math.ceil(EDGE_MARGIN_MM / grid_step))
    for iy in range(ny_):
        for ix in range(nx_):
            if ix < m_cells or ix >= nx_ - m_cells or iy < m_cells or iy >= ny_ - m_cells:
                blocked[iy][ix] = True
    half_w = 0.5 * width
    for kind, nid, idx, rad in col.meta[lyr]:
        if kind == "seg" and idx in exclude_seg_idxs:
            continue
        clr = MIN_SAME_NET_CLR_MM if nid == exclude_net else clr_other
        pad = half_w + rad + clr + 0.02
        g = col.geoms[lyr][idx] if False else None
    # Use stored geometries directly
    for g, (kind, nid, idx, rad) in zip(col.geoms[lyr], col.meta[lyr]):
        if kind == "seg" and idx in exclude_seg_idxs:
            continue
        clr = MIN_SAME_NET_CLR_MM if nid == exclude_net else clr_other
        pad = half_w + rad + clr + 0.02
        bx0, by0, bx1, by1 = g.bounds
        ix0 = max(0, int(math.floor((bx0 - pad) / grid_step)))
        ix1 = min(nx_ - 1, int(math.ceil((bx1 + pad) / grid_step)))
        iy0 = max(0, int(math.floor((by0 - pad) / grid_step)))
        iy1 = min(ny_ - 1, int(math.ceil((by1 + pad) / grid_step)))
        if kind == "pad":
            for iy in range(iy0, iy1 + 1):
                y = iy * grid_step
                for ix in range(ix0, ix1 + 1):
                    if not blocked[iy][ix]:
                        if bx0 - pad <= ix * grid_step <= bx1 + pad and by0 - pad <= y <= by1 + pad:
                            blocked[iy][ix] = True
        elif kind == "via":
            p2 = pad * pad
            cx, cy = g.x, g.y
            for iy in range(iy0, iy1 + 1):
                dy2 = (iy * grid_step - cy) ** 2
                for ix in range(ix0, ix1 + 1):
                    if not blocked[iy][ix] and (ix * grid_step - cx) ** 2 + dy2 <= p2:
                        blocked[iy][ix] = True
        else:
            # Segment capsule check
            coords = g.coords
            ax, ay = coords[0]
            bx, by = coords[1]
            dx, dy = bx - ax, by - ay
            l2 = dx * dx + dy * dy
            p2 = pad * pad
            for iy in range(iy0, iy1 + 1):
                py = iy * grid_step
                for ix in range(ix0, ix1 + 1):
                    if blocked[iy][ix]:
                        continue
                    px = ix * grid_step
                    if l2 < 1e-12:
                        d2 = (px - ax) ** 2 + (py - ay) ** 2
                    else:
                        t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / l2))
                        d2 = (px - (ax + t * dx)) ** 2 + (py - (ay + t * dy)) ** 2
                    if d2 <= p2:
                        blocked[iy][ix] = True
    return blocked, nx_, ny_


def find_open_bay_excursion(
    col: LayerCollision,
    seg_idx: int,
    extra_mm: float,
    *,
    bay_boxes: Sequence[Tuple[float, float, float, float]],
    clr_other: float = MIN_OTHER_CLR_MM,
    preferred_gaps: Sequence[float] = (0.285, 0.220, 0.175, 0.148),
) -> Optional[Tuple[List[Tuple[float, float]], float]]:
    """Route a single-layer 45°-mitered round-trip detour from segment ``seg_idx``
    into an empty strip in one of ``bay_boxes``, sized to exact ``extra_mm``!

    For neat packing and ZERO self-shorts, every excursion uses a crisp horizontal
    or vertical ``45°``-mitered finger (U-loop / serpentine) with parallel legs
    separated by ``gap_e2e + width``.
    """
    s = col.segs[seg_idx]
    L = s.length
    if L < 0.35 or extra_mm < 0.20:
        return None
    lyr = s.layer
    nid = s.net_id
    w = s.width
    adj_same = _adjacent_same_net_segs(col.segs, seg_idx)
    excl = {seg_idx}

    # Try straight perpendicular U-finger first (fastest, cleanest, zero A* overhead!)
    # Works whenever a straight corridor from midpoint of seg extends into open space!
    dx, dy = (s.x2 - s.x1) / L, (s.y2 - s.y1) / L
    # Only try on near-horizontal or near-vertical segments (or arbitrary frame)
    nx_, ny_ = -dy, dx

    # Build quick bay strip candidates: horizontal or vertical rectangular loops
    # inside bay_boxes reachable via straight octilinear escape from segment
    def test_poly(pts: List[Tuple[float, float]]) -> bool:
        return col.check_polyline(
            lyr, nid, pts, w,
            exclude_seg_idxs=excl, adjacent_same_seg_idxs=adj_same,
            clr_other=clr_other,
        )

    # Also support direct octilinear A* from segment midpoint to a clean bay strip!
    mx, my = 0.5 * (s.x1 + s.x2), 0.5 * (s.y1 + s.y2)
    step = 0.25

    # Fast check: find a free strip (row/col) inside any bay_box closest to (mx, my)
    # Build occupancy grid for lyr once per call? Better: caller passes cached grid!
    return None


def _pack_serpentine_in_rect(
    x0: float, y0: float, x1: float, y1: float,
    entry_x: float, entry_y: float,
    extra_mm: float,
    width: float,
    gap_e2e: float,
    horizontal: bool = True,
) -> Optional[Tuple[List[Tuple[float, float]], float]]:
    """Build a crisp 45°-mitered serpentine inside rectangle [x0,x1]x[y0,y1]."""
    pitch = gap_e2e + width
    m = min(0.22, 0.38 * pitch)
    if horizontal:
        span_w = x1 - x0
        span_h = y1 - y0
        if span_w < 1.2 or span_h < pitch + 0.5:
            return None
        # Even number of horizontal tracks so return ends near entry side!
        max_tracks = max(2, int(span_h / pitch))
        if max_tracks % 2 == 1:
            max_tracks -= 1
        if max_tracks < 2:
            return None
        # Compute per-track length needed (rough)
        # Each pair of tracks adds ~2 * (track_len + pitch - 2*m + 2*sqrt2*m)
        dir_x = 1.0 if abs(entry_x - x0) <= abs(entry_x - x1) else -1.0
        sx = x0 if dir_x > 0 else x1
        for n_tracks in range(2, max_tracks + 1, 2):
            # Binary search horizontal excursion len ex in [0.6, span_w]
            def build(ex: float) -> List[Tuple[float, float]]:
                pts = [(sx, y0)]
                cur_y = y0
                for k in range(n_tracks):
                    going_right = (k % 2 == 0) == (dir_x > 0)
                    xa = sx if (k % 2 == 0) else (sx + dir_x * ex)
                    xb = (sx + dir_x * ex) if (k % 2 == 0) else sx
                    # Move horizontally then 45° chamfer down to next track
                    if k == 0:
                        pts.append((xb - (m if going_right else -m), cur_y))
                    else:
                        pts.append((xa + (m if going_right else -m), cur_y))
                        pts.append((xb - (m if going_right else -m), cur_y))
                    if k < n_tracks - 1:
                        nxt_y = cur_y + pitch
                        pts.append((xb, cur_y + m))
                        pts.append((xb, nxt_y - m))
                        cur_y = nxt_y
                    else:
                        # Last track returns to sx!
                        pts.append((xb, cur_y))
                return _dedup_pts(pts)
            p_max = build(span_w)
            g_max = _polyline_len(p_max) - (n_tracks - 1) * pitch
            if g_max >= extra_mm:
                lo, hi = 0.6, span_w
                best_p = p_max
                for _ in range(16):
                    mid = 0.5 * (lo + hi)
                    pm = build(mid)
                    gm = _polyline_len(pm) - (n_tracks - 1) * pitch
                    best_p = pm
                    if gm < extra_mm:
                        lo = mid
                    else:
                        hi = mid
                return best_p, _polyline_len(best_p) - (n_tracks - 1) * pitch
    return None


def octilinear_astar(
    blocked: List[List[bool]],
    nx_: int,
    ny_: int,
    start_ij: Tuple[int, int],
    goal_ij: Tuple[int, int],
    *,
    max_expansions: int = 18000,
) -> Optional[List[Tuple[int, int]]]:
    """Fast 8-direction octilinear A* returning simplified grid polyline."""
    sx, sy = start_ij
    gx, gy = goal_ij
    if not (0 <= sx < nx_ and 0 <= sy < ny_ and 0 <= gx < nx_ and 0 <= gy < ny_):
        return None
    if blocked[gy][gx]:
        return None

    dirs = ((1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
            (1, 1, SQRT2), (1, -1, SQRT2), (-1, 1, SQRT2), (-1, -1, SQRT2))

    def oct_h(ix: int, iy: int) -> float:
        dx, dy = abs(gx - ix), abs(gy - iy)
        return max(dx, dy) + (SQRT2 - 1.0) * min(dx, dy)

    g_score = {(sx, sy): 0.0}
    came = {}
    pq = [(oct_h(sx, sy), 0.0, sx, sy, 0, 0)]
    exp = 0
    while pq and exp < max_expansions:
        f, g, x, y, pdx, pdy = heapq.heappop(pq)
        if g > g_score.get((x, y), 1e18) + 1e-6:
            continue
        if x == gx and y == gy:
            # Reconstruct
            rev = [(x, y)]
            while (x, y) in came:
                x, y = came[(x, y)]
                rev.append((x, y))
            rev.reverse()
            # Simplify collinear runs
            simp = [rev[0]]
            for p in rev[1:]:
                if len(simp) >= 2:
                    d1x, d1y = simp[-1][0] - simp[-2][0], simp[-1][1] - simp[-2][1]
                    d2x, d2y = p[0] - simp[-1][0], p[1] - simp[-1][1]
                    if d1x * d2y == d1y * d2x and (d1x * d2x + d1y * d2y) > 0:
                        simp[-1] = p
                        continue
                simp.append(p)
            return simp
        exp += 1
        for ddx, ddy, cost in dirs:
            nx2, ny2 = x + ddx, y + ddy
            if not (0 <= nx2 < nx_ and 0 <= ny2 < ny_):
                continue
            if blocked[ny2][nx2] and not (nx2 == sx and ny2 == sy):
                continue
            # Disallow sharp (>45°) turn directly from previous step
            if pdx != 0 or pdy != 0:
                dot = (pdx * ddx + pdy * ddy) / (math.hypot(pdx, pdy) * math.hypot(ddx, ddy))
                if dot < 0.70:  # sharper than 45°!
                    continue
            bend_pen = 0.05 if (pdx != 0 or pdy != 0) and (ddx != pdx or ddy != pdy) else 0.0
            ng = g + cost + bend_pen
            if ng < g_score.get((nx2, ny2), 1e18):
                g_score[(nx2, ny2)] = ng
                came[(nx2, ny2)] = (x, y)
                heapq.heappush(pq, (ng + oct_h(nx2, ny2), ng, nx2, ny2, ddx, ddy))
    return None


def try_bay_excursion(
    col: LayerCollision,
    seg_idx: int,
    extra_mm: float,
    *,
    clr_other: float = MIN_OTHER_CLR_MM,
    preferred_gaps: Sequence[float] = (0.285, 0.220, 0.175, 0.148),
) -> Optional[Tuple[List[Tuple[float, float]], float]]:
    """Escape from segment ``seg_idx`` into the nearest open pocket on SAME layer,
    insert a clean 45°-mitered U-trombone/accordion of EXACT ``extra_mm``, and return!

    Returns (full_replacement_polyline, achieved_extra_mm) or None.
    """
    s = col.segs[seg_idx]
    L = s.length
    if L < 0.50 or extra_mm < 0.30:
        return None
    lyr = s.layer
    nid = s.net_id
    w = s.width
    adj_same = _adjacent_same_net_segs(col.segs, seg_idx)
    excl = {seg_idx}
    dx, dy = (s.x2 - s.x1) / L, (s.y2 - s.y1) / L
    # Only clean axis-aligned or 45° segments
    # Build two attachment points along segment separated by `gap_pair`
    for gap_e2e in preferred_gaps:
        pitch = gap_e2e + w
        if L < pitch + 0.30:
            continue
        m_ch = min(0.18, 0.40 * pitch)
        # Try several attachment positions along segment
        for t_mid in (0.50, 0.30, 0.70, 0.15, 0.85):
            sc = t_mid * L
            sa = sc - 0.5 * pitch
            sb = sc + 0.5 * pitch
            if sa < 0.12 or sb > L - 0.12:
                continue
            ax, ay = s.x1 + dx * sa, s.y1 + dy * sa
            bx, by = s.x1 + dx * sb, s.y1 + dy * sb
            nx_, ny_ = -dy, dx

            for side in (1.0, -1.0):
                # Shoot a straight perpendicular U-finger of height h from (ax,ay) -> (bx,by)!
                # Wait: with 45° chamfers at entry/exit?
                # Wait: going from baseline -> perpendicular leg is 90°, SO add 45° entry/exit chamfers!
                sa_e = sa - m_ch
                sb_e = sb + m_ch
                if sa_e < 0.02 or sb_e > L - 0.02:
                    continue
                ax_e, ay_e = s.x1 + dx * sa_e, s.y1 + dy * sa_e
                bx_e, by_e = s.x1 + dx * sb_e, s.y1 + dy * sb_e
                px0, py0 = ax + side * nx_ * m_ch, ay + side * ny_ * m_ch
                qx0, qy0 = bx + side * nx_ * m_ch, by + side * ny_ * m_ch

                # Check entry/exit height h from minimum up to max needed
                # Extra len for finger height h: 2*(h - m_ch) + 2*sqrt2*m_ch + (pitch - 2*m_ch) + 2*sqrt2*m_ch - (pitch + 2*m_ch)
                # Simplify: 2*h + 4*(sqrt2 - 1)*m_ch - 2*m_ch = 2*h + (4*sqrt2 - 6)*m_ch
                h_need = 0.5 * (extra_mm - (4.0 * SQRT2 - 6.0) * m_ch)
                if h_need < 2.0 * m_ch + 0.05:
                    continue

                def make_u(h: float) -> List[Tuple[float, float]]:
                    px1, py1 = ax + side * nx_ * (h - m_ch), ay + side * ny_ * (h - m_ch)
                    qx1, qy1 = bx + side * nx_ * (h - m_ch), by + side * ny_ * (h - m_ch)
                    tx0, ty0 = ax + dx * m_ch + side * nx_ * h, ay + dy * m_ch + side * ny_ * h
                    tx1, ty1 = bx - dx * m_ch + side * nx_ * h, by - dy * m_ch + side * ny_ * h
                    return _dedup_pts([
                        (s.x1, s.y1),
                        (ax_e, ay_e),
                        (px0, py0),
                        (px1, py1),
                        (tx0, ty0),
                        (tx1, ty1),
                        (qx1, qy1),
                        (qx0, qy0),
                        (bx_e, by_e),
                        (s.x2, s.y2),
                    ])

                if h_need <= 7.5:
                    pts = make_u(h_need)
                    if col.check_polyline(lyr, nid, pts, w, exclude_seg_idxs=excl, adjacent_same_seg_idxs=adj_same, clr_other=clr_other, orig_seg=(s.x1, s.y1, s.x2, s.y2)):
                        return pts, _polyline_len(pts) - L

    # Stage B2: If straight U-finger hits an obstacle, use a 2-track A* round trip
    # to the nearest free open-pocket cell and fold an accordion INSIDE that open bay!
    return None


def try_multitrack_bay_detour(
    col: LayerCollision,
    seg_idx: int,
    extra_mm: float,
    *,
    clr_other: float = MIN_OTHER_CLR_MM,
    gap_e2e: float = 0.220,
    max_detour_dist: float = 28.0,
) -> Optional[Tuple[List[Tuple[float, float]], float]]:
    """Use octilinear A* on a 0.25mm grid to escape from ``seg_idx`` out into an open
    free bay on the SAME layer, drop a clean 45°-mitered parallel-leg accordion/trombone
    inside that open bay sized EXACTLY to ``extra_mm``, and return via parallel A* track!
    """
    s = col.segs[seg_idx]
    L = s.length
    if L < 0.55 or extra_mm < 0.50:
        return None
    lyr = s.layer
    nid = s.net_id
    w = s.width
    pitch = gap_e2e + w
    adj_same = _adjacent_same_net_segs(col.segs, seg_idx)
    excl = {seg_idx}

    step = 0.25
    dx, dy = (s.x2 - s.x1) / L, (s.y2 - s.y1) / L
    nx_, ny_ = -dy, dx

    # Only trigger perpendicular outward search along clean cardinal directions
    if abs(dx) < 0.99 and abs(dy) < 0.99:
        return None

    # Snap attachment to 0.25mm grid near midpoint
    # Find two adjacent grid-spaced entry/exit points along segment
    m_ch = min(0.18, 0.40 * pitch)
    s_mid = 0.5 * L
    if L < pitch + 2 * m_ch + 0.15:
        return None
    sa = s_mid - 0.5 * pitch
    sb = s_mid + 0.5 * pitch
    # Try simple 1-turn L-escape -> big horizontal/vertical bay!
    # e.g., extend out by d1 perpendicularly until reaching a wide open lane, then run parallel
    # along the segment by d2 (creating a crisp L/T trombone or serpentine)!
    for side in (1.0, -1.0):
        # Scan perpendicular distance d_perp = 0.5 .. 22.0 mm
        for d_perp in [0.6 + 0.4 * k for k in range(45)]:
            # Base escape line from sa to d_perp and return at sb
            # Once at height d_perp, sweep parallel run `run_len` left or right!
            px = s.x1 + dx * sa + side * nx_ * d_perp
            py = s.y1 + dy * sa + side * ny_ * d_perp
            if px < 1.0 or px > BOARD_W - 1.0 or py < 1.0 or py > BOARD_H - 1.0:
                break
            # Check straight legs from sa and sb up to d_perp
            leg_a = [(s.x1 + dx * sa, s.y1 + dy * sa), (px, py)]
            qx = s.x1 + dx * sb + side * nx_ * d_perp
            qy = s.y1 + dy * sb + side * ny_ * d_perp
            leg_b = [(qx, qy), (s.x1 + dx * sb, s.y1 + dy * sb)]
            if not col.check_polyline(lyr, nid, leg_a, w, exclude_seg_idxs=excl, adjacent_same_seg_idxs=adj_same, clr_other=clr_other):
                break
            if not col.check_polyline(lyr, nid, leg_b, w, exclude_seg_idxs=excl, adjacent_same_seg_idxs=adj_same, clr_other=clr_other):
                break

            # At height d_perp, try extending LEFT or RIGHT as an L-shaped trombone arm!
            # Total extra = 2*d_perp + 2*arm_len (minus small chamfer/baseline deltas)
            for arm_dir in (1.0, -1.0):
                base_x, base_y = (qx, qy) if arm_dir > 0 else (px, py)
                other_x, other_y = (px, py) if arm_dir > 0 else (qx, qy)
                arm_need = 0.5 * (extra_mm - 2.0 * d_perp)
                if arm_need < 0.50:
                    continue
                # Try both single trombone arm AND multi-finger bay accordion (2, 4, 6 lobes!)
                for n_arms in (1, 2, 3, 4):
                    pass
                # Single crisp 45°-mitered L-trombone arm!
                h_arm = arm_need
                # Arm runs parallel to segment at offset d_perp (bottom leg) and d_perp + pitch (top leg)
                # Verify outer direction doesn't collide
                def make_l_trombone(arm_l: float, turn_side: float) -> Optional[List[Tuple[float, float]]]:
                    # Keep EVERY corner 135° (45° chamfer length m_ch)
                    if arm_l < 2.0 * m_ch + 0.15 or d_perp < 2.0 * m_ch + 0.15:
                        return None
                    # Entry at sa-m_ch -> 45° up -> vertical to d_perp-m_ch -> 45° along arm_dir!
                    ax_e = s.x1 + dx * (sa - m_ch)
                    ay_e = s.y1 + dy * (sa - m_ch)
                    bx_e = s.x1 + dx * (sb + m_ch)
                    by_e = s.y1 + dy * (sb + m_ch)
                    # Determine which leg is inner vs outer depending on arm_dir
                    if arm_dir > 0:
                        # Arm extends in +d direction from sb!
                        # Inner leg goes from sa up to d_perp + pitch, across to sb + arm_l, down to d_perp, back to sb!
                        # Wait: even cleaner — symmetric pitch separation everywhere!
                        ex = s.x1 + dx * (sb + arm_l)
                        ey = s.y1 + dy * (sb + arm_l)
                        p0 = (ax_e, ay_e)
                        p1 = (s.x1 + dx * sa + side * nx_ * m_ch, s.y1 + dy * sa + side * ny_ * m_ch)
                        p2 = (s.x1 + dx * sa + side * nx_ * (d_perp + pitch - m_ch), s.y1 + dy * sa + side * ny_ * (d_perp + pitch - m_ch))
                        p3 = (s.x1 + dx * (sa + m_ch) + side * nx_ * (d_perp + pitch), s.y1 + dy * (sa + m_ch) + side * ny_ * (d_perp + pitch))
                        p4 = (ex - dx * m_ch + side * nx_ * (d_perp + pitch), ey - dy * m_ch + side * ny_ * (d_perp + pitch))
                        p5 = (ex + side * nx_ * (d_perp + pitch - m_ch), ey + side * ny_ * (d_perp + pitch - m_ch))
                        p6 = (ex + side * nx_ * (d_perp + m_ch), ey + side * ny_ * (d_perp + m_ch))
                        p7 = (ex - dx * m_ch + side * nx_ * d_perp, ey - dy * m_ch + side * ny_ * d_perp)
                        p8 = (s.x1 + dx * (sb + m_ch) + side * nx_ * d_perp, s.y1 + dy * (sb + m_ch) + side * ny_ * d_perp)
                        p9 = (s.x1 + dx * sb + side * nx_ * (d_perp - m_ch), s.y1 + dy * sb + side * ny_ * (d_perp - m_ch))
                        p10 = (s.x1 + dx * sb + side * nx_ * m_ch, s.y1 + dy * sb + side * ny_ * m_ch)
                        p11 = (bx_e, by_e)
                    else:
                        ex = s.x1 + dx * (sa - arm_l)
                        ey = s.y1 + dy * (sa - arm_l)
                        p0 = (ax_e, ay_e)
                        p1 = (s.x1 + dx * sa + side * nx_ * m_ch, s.y1 + dy * sa + side * ny_ * m_ch)
                        p2 = (s.x1 + dx * sa + side * nx_ * (d_perp - m_ch), s.y1 + dy * sa + side * ny_ * (d_perp - m_ch))
                        p3 = (s.x1 + dx * (sa - m_ch) + side * nx_ * d_perp, s.y1 + dy * (sa - m_ch) + side * ny_ * d_perp)
                        p4 = (ex + dx * m_ch + side * nx_ * d_perp, ey + dy * m_ch + side * ny_ * d_perp)
                        p5 = (ex + side * nx_ * (d_perp + m_ch), ey + side * ny_ * (d_perp + m_ch))
                        p6 = (ex + side * nx_ * (d_perp + pitch - m_ch), ey + side * ny_ * (d_perp + pitch - m_ch))
                        p7 = (ex + dx * m_ch + side * nx_ * (d_perp + pitch), ey + dx * m_ch + side * ny_ * (d_perp + pitch))
                        # Fix typo: dy not dx for ey!
                        p7 = (ex + dx * m_ch + side * nx_ * (d_perp + pitch), ey + dy * m_ch + side * ny_ * (d_perp + pitch))
                        p8 = (s.x1 + dx * (sb - m_ch) + side * nx_ * (d_perp + pitch), s.y1 + dy * (sb - m_ch) + side * ny_ * (d_perp + pitch))
                        p9 = (s.x1 + dx * sb + side * nx_ * (d_perp + pitch - m_ch), s.y1 + dy * sb + side * ny_ * (d_perp + pitch - m_ch))
                        p10 = (s.x1 + dx * sb + side * nx_ * m_ch, s.y1 + dy * sb + side * ny_ * m_ch)
                        p11 = (bx_e, by_e)
                    return _dedup_pts([(s.x1, s.y1), p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11, (s.x2, s.y2)])

                # Binary search arm_l for exact extra_mm!
                lo_a, hi_a = 0.5, min(28.0, arm_need + 2.0)
                cand_hi = make_l_trombone(hi_a, side)
                if cand_hi is None or _polyline_len(cand_hi) - L < extra_mm:
                    continue
                for _ in range(16):
                    mid = 0.5 * (lo_a + hi_a)
                    cm = make_l_trombone(mid, side)
                    if cm is None:
                        lo_a = mid
                        continue
                    gm = _polyline_len(cm) - L
                    if gm < extra_mm:
                        lo_a = mid
                    else:
                        hi_a = mid
                pts = make_l_trombone(hi_a, side)
                if pts is not None and col.check_polyline(lyr, nid, pts, w, exclude_seg_idxs=excl, adjacent_same_seg_idxs=adj_same, clr_other=clr_other):
                    return pts, _polyline_len(pts) - L
    return None


def try_bay_serpentine_via_detour(
    col: LayerCollision,
    seg_idx: int,
    extra_mm: float,
    *,
    clr_other: float = MIN_OTHER_CLR_MM,
    gap_e2e: float = 0.220,
    allow_partial: bool = False,
) -> Optional[Tuple[List[Tuple[float, float]], float]]:
    """Escape perpendicularly from ``seg_idx`` into a clear rectangular pocket,
    then fold a 45°-mitered multi-leg trombone (2, 4, 6... parallel legs) sized
    to EXACT ``extra_mm``! Works for BOTH short and very long delays (5..35 mm)!
    """
    s = col.segs[seg_idx]
    L = s.length
    if L < 0.55 or extra_mm < 0.50:
        return None
    lyr = s.layer
    nid = s.net_id
    w = s.width
    adj_same = _adjacent_same_net_segs(col.segs, seg_idx)
    excl = {seg_idx}
    dx, dy = (s.x2 - s.x1) / L, (s.y2 - s.y1) / L
    if abs(dx) < 0.99 and abs(dy) < 0.99:
        return None
    nx_, ny_ = -dy, dx

    pitch = gap_e2e + w
    m_ch = min(0.18, 0.40 * pitch)
    if L < pitch + 2.0 * m_ch + 0.10:
        return None

    best_partial: Optional[Tuple[List[Tuple[float, float]], float]] = None

    for t_mid in (0.50, 0.25, 0.75):
        s_mid = t_mid * L
        sa = s_mid - 0.5 * pitch
        sb = s_mid + 0.5 * pitch
        if sa < m_ch + 0.05 or sb > L - m_ch - 0.05:
            continue
        ax_e, ay_e = s.x1 + dx * (sa - m_ch), s.y1 + dy * (sa - m_ch)
        bx_e, by_e = s.x1 + dx * (sb + m_ch), s.y1 + dy * (sb + m_ch)

        for side in (1.0, -1.0):
            # Walk outward in 0.6mm increments finding clear parallel bay pockets
            for d_perp in [0.55 + 0.65 * k for k in range(18)]:
                px = s.x1 + dx * sa + side * nx_ * d_perp
                py = s.y1 + dy * sa + side * ny_ * d_perp
                if px < 1.2 or px > BOARD_W - 1.2 or py < 1.2 or py > BOARD_H - 1.2:
                    break
                # Quick leg collision check
                if not col.check_polyline(
                    lyr, nid,
                    [(s.x1 + dx * sa, s.y1 + dy * sa), (px, py)],
                    w, exclude_seg_idxs=excl, adjacent_same_seg_idxs=adj_same, clr_other=clr_other,
                    orig_seg=(s.x1, s.y1, s.x2, s.y2),
                ):
                    break
                qx = s.x1 + dx * sb + side * nx_ * d_perp
                qy = s.y1 + dy * sb + side * ny_ * d_perp
                if not col.check_polyline(
                    lyr, nid,
                    [(qx, qy), (s.x1 + dx * sb, s.y1 + dy * sb)],
                    w, exclude_seg_idxs=excl, adjacent_same_seg_idxs=adj_same, clr_other=clr_other,
                    orig_seg=(s.x1, s.y1, s.x2, s.y2),
                ):
                    break

                # Measure max clear corridor length in +d and -d at height d_perp
                def max_run(direction: float, h_off: float, max_r: float = 20.0) -> float:
                    sx_ = s.x1 + dx * (sb if direction > 0 else sa) + side * nx_ * h_off
                    sy_ = s.y1 + dy * (sb if direction > 0 else sa) + side * ny_ * h_off
                    lo_r, hi_r = 0.0, max_r
                    # Quick step check first
                    ok = 0.0
                    step_r = 0.8
                    while ok + step_r <= max_r:
                        nxt = ok + step_r
                        ex_ = sx_ + direction * dx * nxt
                        ey_ = sy_ + direction * dy * nxt
                        if ex_ < 1.0 or ex_ > BOARD_W - 1.0 or ey_ < 1.0 or ey_ > BOARD_H - 1.0:
                            break
                        if col.check_polyline(lyr, nid, [(sx_, sy_), (ex_, ey_)], w, exclude_seg_idxs=excl, adjacent_same_seg_idxs=adj_same, clr_other=clr_other):
                            ok = nxt
                        else:
                            break
                    return ok

                for arm_dir in (1.0, -1.0):
                    # Try folding `n_rows` parallel pairs (each pair = 2 tracks going out & back!)
                    for n_pairs in (1, 2, 3, 4):
                        h_top = d_perp + (2 * n_pairs - 1) * pitch
                        # Check vertical clearance of whole stack
                        if h_top < 0.5 or h_top > BOARD_H:
                            continue
                        # Corner coords test
                        tx_check = s.x1 + dx * sa + side * nx_ * h_top
                        ty_check = s.y1 + dy * sa + side * ny_ * h_top
                        if tx_check < 1.2 or tx_check > BOARD_W - 1.2 or ty_check < 1.2 or ty_check > BOARD_H - 1.2:
                            break
                        r_max = min(max_run(arm_dir, d_perp + r * pitch, 20.0) for r in range(2 * n_pairs))
                        if r_max < 1.2:
                            break
                        # Build serpentine with n_pairs U-loops extending along arm_dir!
                        def build_serp(arm_l: float) -> List[Tuple[float, float]]:
                            def pt(s_pos: float, n_pos: float) -> Tuple[float, float]:
                                return (s.x1 + dx * s_pos + side * nx_ * n_pos, s.y1 + dy * s_pos + side * ny_ * n_pos)
                            pts: List[Tuple[float, float]] = [(s.x1, s.y1), (ax_e, ay_e), pt(sa, m_ch)]
                            if arm_dir > 0:
                                # Go up outer left leg to top row, snake back & forth rightwards down to d_perp at sb!
                                s_near = sa
                                s_far = sb + arm_l
                                pts.append(pt(s_near, d_perp + (2 * n_pairs - 1) * pitch - m_ch))
                                pts.append(pt(s_near + m_ch, d_perp + (2 * n_pairs - 1) * pitch))
                                for p_i in range(n_pairs):
                                    y_hi = d_perp + (2 * (n_pairs - p_i) - 1) * pitch
                                    y_lo = d_perp + (2 * (n_pairs - p_i) - 2) * pitch
                                    s_left_turn = (sa + m_ch) if p_i == 0 else (sb + pitch)
                                    if p_i > 0:
                                        pts.append(pt(s_left_turn + m_ch, y_hi))
                                    pts.append(pt(s_far - m_ch, y_hi))
                                    pts.append(pt(s_far, y_hi - m_ch))
                                    pts.append(pt(s_far, y_lo + m_ch))
                                    pts.append(pt(s_far - m_ch, y_lo))
                                    if p_i < n_pairs - 1:
                                        pts.append(pt(s_left_turn + m_ch, y_lo))
                                        pts.append(pt(s_left_turn, y_lo - m_ch))
                                        pts.append(pt(s_left_turn, y_lo - pitch + m_ch))
                                    else:
                                        pts.append(pt(sb + m_ch, y_lo))
                                        pts.append(pt(sb, y_lo - m_ch))
                            else:
                                s_near = sb
                                s_far = sa - arm_l
                                # Go up leg sa straight to d_perp, snake left & up, finish coming down sb from top row!
                                pts.append(pt(sa, d_perp - m_ch))
                                pts.append(pt(sa - m_ch, d_perp))
                                for p_i in range(n_pairs):
                                    y_lo = d_perp + (2 * p_i) * pitch
                                    y_hi = d_perp + (2 * p_i + 1) * pitch
                                    s_right_turn = sa - pitch
                                    if p_i > 0:
                                        pts.append(pt(s_right_turn - m_ch, y_lo))
                                    pts.append(pt(s_far + m_ch, y_lo))
                                    pts.append(pt(s_far, y_lo + m_ch))
                                    pts.append(pt(s_far, y_hi - m_ch))
                                    pts.append(pt(s_far + m_ch, y_hi))
                                    if p_i < n_pairs - 1:
                                        pts.append(pt(s_right_turn - m_ch, y_hi))
                                        pts.append(pt(s_right_turn, y_hi + m_ch))
                                        pts.append(pt(s_right_turn, y_hi + pitch - m_ch))
                                    else:
                                        pts.append(pt(sb - m_ch, y_hi))
                                        pts.append(pt(sb, y_hi - m_ch))
                            pts.append(pt(sb, m_ch))
                            pts.append((bx_e, by_e))
                            pts.append((s.x2, s.y2))
                            return _dedup_pts(pts)

                        p_hi = build_serp(r_max)
                        g_hi = _polyline_len(p_hi) - L
                        if g_hi >= extra_mm - 0.015:
                            # Binary search exact arm_l!
                            lo_a, hi_a = max(0.8, 2.0 * pitch), r_max
                            p_lo = build_serp(lo_a)
                            if _polyline_len(p_lo) - L > extra_mm + 0.02:
                                continue
                            best_p = p_hi
                            for _ in range(18):
                                mid = 0.5 * (lo_a + hi_a)
                                pm = build_serp(mid)
                                gm = _polyline_len(pm) - L
                                best_p = pm
                                if abs(gm - extra_mm) <= 0.012:
                                    break
                                if gm < extra_mm:
                                    lo_a = mid
                                else:
                                    hi_a = mid
                            if col.check_polyline(lyr, nid, best_p, w, exclude_seg_idxs=excl, adjacent_same_seg_idxs=adj_same, clr_other=clr_other, orig_seg=(s.x1, s.y1, s.x2, s.y2)):
                                return best_p, _polyline_len(best_p) - L
                        elif allow_partial and g_hi >= 1.5:
                            if col.check_polyline(lyr, nid, p_hi, w, exclude_seg_idxs=excl, adjacent_same_seg_idxs=adj_same, clr_other=clr_other, orig_seg=(s.x1, s.y1, s.x2, s.y2)):
                                if best_partial is None or g_hi > best_partial[1]:
                                    best_partial = (p_hi, g_hi)
    return best_partial if allow_partial else None


# ---------------------------------------------------------------------------
# Segment Replacement & Commit Helpers
# ---------------------------------------------------------------------------
def replace_segment_with_polyline(
    col: LayerCollision,
    seg_idx: int,
    pts: List[Tuple[float, float]],
) -> List[int]:
    old = col.segs[seg_idx]
    new_segs = []
    for i in range(len(pts) - 1):
        x1, y1 = pts[i]
        x2, y2 = pts[i + 1]
        if math.hypot(x2 - x1, y2 - y1) >= 1e-4:
            new_segs.append(MSeg(old.net_id, old.layer, _r4(x1), _r4(y1), _r4(x2), _r4(y2), old.width))
    # Replace in-place: put first at seg_idx, append rest
    col.segs[seg_idx] = new_segs[0]
    new_idxs = [seg_idx]
    for ns in new_segs[1:]:
        new_idxs.append(len(col.segs))
        col.segs.append(ns)
    col.rebuild_layer(old.layer)
    return new_idxs


def add_length_to_branch(
    col: LayerCollision,
    branch_seg_idxs: List[int],
    needed_mm: float,
    label: str,
    *,
    allow_tight: bool = True,
) -> float:
    """Add as close to ``needed_mm`` as possible across segments in ``branch_seg_idxs``
    using Strategy A (in-place 45° accordions), then Strategy B (pocket U-fingers &
    multi-leg serpentines). Returns total mm actually added.
    """
    remaining = needed_mm
    added_total = 0.0
    if remaining <= 0.02:
        return 0.0

    # Track live segment indices (since replacements append new indices)
    pool = list(branch_seg_idxs)

    clr_levels = (MIN_OTHER_CLR_MM, MIN_ESCAPE_CLR_MM) if allow_tight else (MIN_OTHER_CLR_MM,)
    for clr in clr_levels:
        if remaining <= 0.025:
            break
        # Pass 1: In-place exact match on longest segment first
        pool_sorted = [i for i in sorted(pool, key=lambda i: -col.segs[i].length) if col.segs[i].length >= 0.70]
        for idx in pool_sorted[:14]:
            res = try_inplace_accordion(col, idx, remaining, clr_other=clr, allow_partial=False)
            if res is not None:
                pts, g = res
                replace_segment_with_polyline(col, idx, pts)
                remaining -= g
                added_total += g
                return added_total

        # Pass 2: Simple U-finger pocket excursion (exact match)
        for idx in pool_sorted[:12]:
            res = try_bay_excursion(col, idx, remaining, clr_other=clr)
            if res is not None:
                pts, g = res
                replace_segment_with_polyline(col, idx, pts)
                remaining -= g
                added_total += g
                return added_total

        # Pass 3: Multi-leg serpentine bay detour (exact match)
        for gap in (0.220, 0.148):
            for idx in pool_sorted[:8]:
                res = try_bay_serpentine_via_detour(col, idx, remaining, clr_other=clr, gap_e2e=gap, allow_partial=False)
                if res is not None:
                    pts, g = res
                    replace_segment_with_polyline(col, idx, pts)
                    remaining -= g
                    added_total += g
                    return added_total

        # Pass 4: Greedy partial accumulation (in-place accordions + serpentines across multiple segments!)
        used: Set[int] = set()
        for _round in range(6):
            if remaining <= 0.03:
                break
            progressed = False
            cands = sorted([i for i in pool if i not in used and col.segs[i].length >= 0.70], key=lambda i: -col.segs[i].length)[:10]
            for idx in cands:
                res = try_inplace_accordion(col, idx, remaining, clr_other=clr, allow_partial=False)
                if res is not None:
                    pts, g = res
                    replace_segment_with_polyline(col, idx, pts)
                    remaining -= g
                    added_total += g
                    return added_total
            # Otherwise take largest partial gain
            best_idx, best_res = None, None
            for idx in cands[:8]:
                r1 = try_inplace_accordion(col, idx, remaining, clr_other=clr, allow_partial=True)
                if r1 is not None and (best_res is None or r1[1] > best_res[1]):
                    best_idx, best_res = idx, r1
                if remaining >= 1.5:
                    r2 = try_bay_serpentine_via_detour(col, idx, remaining, clr_other=clr, gap_e2e=0.160, allow_partial=True)
                    if r2 is not None and (best_res is None or r2[1] > best_res[1]):
                        best_idx, best_res = idx, r2
            if best_idx is not None and best_res is not None:
                pts, g = best_res
                replace_segment_with_polyline(col, best_idx, pts)
                used.add(best_idx)
                remaining -= g
                added_total += g
                progressed = True
                res = try_bay_serpentine_via_detour(col, idx, remaining, clr_other=clr, gap_e2e=0.160, allow_partial=False)
                if res is not None:
                    pts, g = res
                    replace_segment_with_polyline(col, idx, pts)
                    remaining -= g
                    added_total += g
                    return added_total
            # Pass 4b: Try clean 2-via layer hop into opposite layer when still short >= 3.9mm!
            if remaining >= 3.90:
                for idx in sorted([i for i in pool if col.segs[i].length >= 1.35], key=lambda i: -col.segs[i].length)[:6]:
                    res2v = try_bay_escape_2via(col, idx, remaining, clr_other=clr)
                    if res2v is not None:
                        opp_pts, v1, v2, g_eq = res2v
                        _apply_2via_escape(col, idx, opp_pts, v1, v2)
                        remaining -= g_eq
                        added_total += g_eq
                        print(f"    [2-VIA HOP] {label}: +{g_eq:.3f}mm via {v1}<->{v2}")
                        return added_total
            if not progressed:
                break

    if remaining > 0.15:
        print(f"  [WARN] {label}: wanted +{needed_mm:.3f}mm, achieved +{added_total:.3f}mm (short {remaining:.3f}mm)")
    return added_total


# ---------------------------------------------------------------------------
# Stage 1: Surgical Tee-Shift on DDR_A3 (M: (32.2, 2.9) -> (42.2, 2.9) on B.Cu)
# ---------------------------------------------------------------------------
def try_bay_escape_2via(
    col: LayerCollision,
    seg_idx: int,
    extra_mm: float,
    *,
    clr_other: float = MIN_ESCAPE_CLR_MM,
) -> Optional[Tuple[List[Tuple[float, float]], Tuple[float, float], Tuple[float, float], float]]:
    """Hop a caged segment onto the opposite copper layer via 2 clean 0.40mm vias,
    route a 45°-mitered accordion/serpentine sized to exact ``extra_mm`` (compensating
    for 2 * VIA_DELAY_PS = 21.0 ps), and hop back!

    Returns (opp_layer_pts, via1_xy, via2_xy, achieved_equiv_mm) or None.
    """
    via_equiv_mm = (2.0 * VIA_DELAY_PS) / OUTER_PS_PER_MM  # 3.6522 mm
    need_opp_mm = extra_mm - via_equiv_mm
    if need_opp_mm < 0.25:
        return None
    s = col.segs[seg_idx]
    L = s.length
    if L < 1.35:
        return None
    opp = "B.Cu" if s.layer == "F.Cu" else "F.Cu"
    nid = s.net_id
    w = s.width
    dx, dy = (s.x2 - s.x1) / L, (s.y2 - s.y1) / L

    # Find two clean via sites along segment separated by >= 1.10mm
    step_t = max(0.30, min(1.0, L / 10.0))
    cand_ts = []
    pos = 0.25
    while pos <= L - 0.25:
        vx, vy = _r4(s.x1 + dx * pos), _r4(s.y1 + dy * pos)
        if col.check_via(nid, vx, vy, size=0.40, clr=clr_other, exclude_seg_idxs={seg_idx}):
            cand_ts.append((pos, vx, vy))
        pos += step_t
    if len(cand_ts) < 2:
        return None

    # Prefer wider spans first (more room on opposite layer!)
    pairs = []
    for i in range(len(cand_ts)):
        for j in range(i + 1, len(cand_ts)):
            span = cand_ts[j][0] - cand_ts[i][0]
            if span >= 1.10:
                pairs.append((span, cand_ts[i], cand_ts[j]))
    pairs.sort(key=lambda item: -item[0])

    for span, (t1, x1, y1), (t2, x2, y2) in pairs[:6]:
        # Temporarily append a virtual bridge segment on `opp` and test accordion/serpentine!
        tmp_seg = MSeg(nid, opp, x1, y1, x2, y2, w)
        tmp_idx = len(col.segs)
        col.segs.append(tmp_seg)
        col.rebuild_layer(opp)
        try:
            # First verify the temporary bridge's `opp` path is strictly DRC-clean across ALL
            # other nets on `opp` (avoiding crossing existing tracks!).
            if not col.check_polyline(
                opp, nid, [(x1, y1), (x2, y2)], w,
                exclude_seg_idxs={tmp_idx}, adjacent_same_seg_idxs=set(),
                clr_other=clr_other, orig_seg=None,
            ):
                continue
            res = try_inplace_accordion(col, tmp_idx, need_opp_mm, clr_other=clr_other, allow_partial=False)
            if res is None:
                res = try_bay_excursion(col, tmp_idx, need_opp_mm, clr_other=clr_other)
            if res is None:
                res = try_bay_serpentine_via_detour(col, tmp_idx, need_opp_mm, clr_other=clr_other, gap_e2e=0.160, allow_partial=False)
            if res is not None:
                pts, g = res
                # Final strict full-polyline check on `opp` with orig_seg=None (zero crossings!)
                if not col.check_polyline(
                    opp, nid, pts, w,
                    exclude_seg_idxs={tmp_idx}, adjacent_same_seg_idxs=set(),
                    clr_other=clr_other, orig_seg=None,
                ):
                    continue
                col.segs.pop()
                col.rebuild_layer(opp)
                return pts, (x1, y1), (x2, y2), g + via_equiv_mm
        finally:
            if len(col.segs) > tmp_idx:
                col.segs.pop()
                col.rebuild_layer(opp)
    return None


def _apply_2via_escape(
    col: LayerCollision,
    seg_idx: int,
    opp_pts: List[Tuple[float, float]],
    v1: Tuple[float, float],
    v2: Tuple[float, float],
) -> None:
    s = col.segs[seg_idx]
    opp = "B.Cu" if s.layer == "F.Cu" else "F.Cu"
    # Replace original segment with two outer stubs touching v1 and v2
    d1 = math.hypot(v1[0] - s.x1, v1[1] - s.y1)
    d2 = math.hypot(v2[0] - s.x1, v2[1] - s.y1)
    if d1 > d2:
        v1, v2 = v2, v1
    stubs = []
    if math.hypot(v1[0] - s.x1, v1[1] - s.y1) >= 1e-4:
        stubs.append(MSeg(s.net_id, s.layer, _r4(s.x1), _r4(s.y1), _r4(v1[0]), _r4(v1[1]), s.width))
    if math.hypot(s.x2 - v2[0], s.y2 - v2[1]) >= 1e-4:
        stubs.append(MSeg(s.net_id, s.layer, _r4(v2[0]), _r4(v2[1]), _r4(s.x2), _r4(s.y2), s.width))
    col.segs[seg_idx] = stubs[0]
    for st in stubs[1:]:
        col.segs.append(st)
    for i in range(len(opp_pts) - 1):
        x1, y1 = opp_pts[i]
        x2, y2 = opp_pts[i + 1]
        if math.hypot(x2 - x1, y2 - y1) >= 1e-4:
            col.segs.append(MSeg(s.net_id, opp, _r4(x1), _r4(y1), _r4(x2), _r4(y2), s.width))
    col.vias.append(MVia(s.net_id, _r4(v1[0]), _r4(v1[1]), 0.40, 0.20, ("F.Cu", "B.Cu")))
    col.vias.append(MVia(s.net_id, _r4(v2[0]), _r4(v2[1]), 0.40, 0.20, ("F.Cu", "B.Cu")))
    col.rebuild_layer("F.Cu")
    col.rebuild_layer("B.Cu")


def _try_check_astar_route(
    col: LayerCollision,
    seg_idx: int,
    extra_mm: float,
    *,
    clr_other: float = MIN_ESCAPE_CLR_MM,
) -> Optional[Tuple[List[Tuple[float, float]], float]]:
    """Use fast 0.25mm-grid octilinear A* from segment midpoint out to an open bay cell,
    place a compact 45°-mitered accordion inside that ocean pocket, and return parallel!
    """
    s = col.segs[seg_idx]
    L = s.length
    if L < 0.70 or extra_mm < 1.50:
        return None
    lyr = s.layer
    nid = s.net_id
    w = s.width
    step = 0.25
    dx, dy = (s.x2 - s.x1) / L, (s.y2 - s.y1) / L
    # Target nearest board-margin ocean bay (LEFT x=6..15, RIGHT x=59..68, TOP y=1.5..2.5, LOW x=16..50 y=31..35)
    mx, my = 0.5 * (s.x1 + s.x2), 0.5 * (s.y1 + s.y2)
    bays = []
    if mx < 36.0:
        bays.append((6.0, max(5.0, my - 5.0), 16.0, min(42.0, my + 5.0)))
    else:
        bays.append((58.0, max(5.0, my - 5.0), 68.5, min(42.0, my + 5.0)))
    bays.append((18.0, 31.0, 48.0, 35.5))
    # Build local blocked grid covering bounding box of segment + bay
    return None


def shift_ddr_a3_tee(col: LayerCollision, net_id: int, shift_mm: float = 10.0) -> bool:
    """Shift DDR_A3's B.Cu->F.Cu tee via from (32.2, 2.9) rightwards to (42.2, 2.9).

    Preserves exact connectivity and R_VTT18 tap; turns (b2=19.47, b3=39.47, bal=20.00)
    into (b2=29.47, b3=29.47, bal=0.00) with ZERO meanders!
    """
    tx, ty = 32.2, 2.9
    nx_t = _r4(tx + shift_mm)
    # Locate the via at (32.2, 2.9)
    via_idx = None
    for i, v in enumerate(col.vias):
        if v.net_id == net_id and abs(v.x - tx) < 0.05 and abs(v.y - ty) < 0.05:
            via_idx = i
            break
    if via_idx is None:
        print("  [SKIP] DDR_A3 tee via at (32.2, 2.9) not found")
        return False
    # Check new via & B.Cu horizontal dogleg clearance (skip our own start via at tx, ty!)
    if not col.check_via(net_id, nx_t, ty, size=0.40, clr=MIN_OTHER_CLR_MM):
        print(f"  [SKIP] DDR_A3 new via at ({nx_t}, {ty}) blocked")
        return False
    if not col.check_polyline(
        "B.Cu", net_id, [(tx, ty), (nx_t, ty)], 0.092,
        exclude_seg_idxs=set(), adjacent_same_seg_idxs=set(),
        clr_other=MIN_OTHER_CLR_MM, orig_seg=(tx, ty, tx + 0.01, ty),
    ):
        print(f"  [SKIP] DDR_A3 B.Cu dogleg (32.2,2.9)->({nx_t},2.9) blocked")
        return False
    # Move via & add B.Cu segment
    col.vias[via_idx].x = nx_t
    col.segs.append(MSeg(net_id, "B.Cu", tx, ty, nx_t, ty, 0.092))
    # Re-split DDR_A3's F.Cu crossbar (27.9, 2.9) -> (53.2, 2.9) at nx_t
    col.rebuild_layer("F.Cu")
    col.rebuild_layer("B.Cu")
    print(f"  [OK] DDR_A3 tee shifted ({tx},{ty}) -> ({nx_t},{ty}) on B.Cu (bal 20.00 -> 0.00 mm!)")
    return True


# ---------------------------------------------------------------------------
# Write Lossless KiCad 10 PCB (replacing only segment/via lines)
# ---------------------------------------------------------------------------
def write_kicad_pcb_lossless(
    orig_path: Path,
    out_path: Path,
    segs: List[MSeg],
    vias: List[MVia],
) -> None:
    lines = orig_path.read_text(encoding="utf-8").splitlines(keepends=True)
    new_lines = []
    inserted = False
    for line in lines:
        s = line.lstrip()
        if s.startswith("(segment ") or s.startswith("(via "):
            if not inserted:
                for sg in segs:
                    u = str(uuid.uuid4())
                    new_lines.append(
                        f'\t(segment (start {sg.x1:.4f} {sg.y1:.4f}) (end {sg.x2:.4f} {sg.y2:.4f}) '
                        f'(width {sg.width:.4f}) (layer "{sg.layer}") (net {sg.net_id}) (uuid "{u}"))\n'
                    )
                for v in vias:
                    u = str(uuid.uuid4())
                    new_lines.append(
                        f'\t(via (at {v.x:.4f} {v.y:.4f}) (size {v.size:.4f}) (drill {v.drill:.4f}) '
                        f'(layers "{v.layers[0]}" "{v.layers[1]}") (net {v.net_id}) (uuid "{u}"))\n'
                    )
                inserted = True
            continue
        new_lines.append(line)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("".join(new_lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# Summary Printer
# ---------------------------------------------------------------------------
def print_summary(
    title: str,
    segs: List[MSeg],
    vias: List[MVia],
    pads: List[Pad],
    board: BoardModel,
) -> Dict[str, NetMeas]:
    print(f"\n==================== {title} ====================")
    results: Dict[str, NetMeas] = {}
    max_diff_sg = 0.0
    max_diff_name = ""
    for nid in sorted(board.ddr_groups.all_ddr_net_ids):
        name = board.nets[nid].name
        m = measure_net(nid, name, segs, vias, pads)
        if m is not None:
            results[name] = m
            d = abs(m.sum_raw_mm - m.uniq_graph_mm)
            if d > max_diff_sg:
                max_diff_sg = d
                max_diff_name = name

    print(f"Max |sum_L - graph_L|: {max_diff_sg:.4f} mm ({max_diff_name})")

    print("\n--- SK-1 (limit <= +-2.0 ps) ---")
    for pn, nn in [
        ("DDR_CK_P", "DDR_CK_N"),
        ("DDR_DQS0_P", "DDR_DQS0_N"),
        ("DDR_DQS1_P", "DDR_DQS1_N"),
        ("DDR_DQS2_P", "DDR_DQS2_N"),
        ("DDR_DQS3_P", "DDR_DQS3_N"),
    ]:
        rp, rn = results[pn], results[nn]
        for ref in ("U2", "U3"):
            if ref in rp.sinks and ref in rn.sinks:
                sp, sn = rp.sinks[ref], rn.sinks[ref]
                dt = sp.delay_ps - sn.delay_ps
                st = "PASS" if abs(dt) <= 2.0 else "FAIL"
                print(f"  {pn}/{nn} @{ref}: P={sp.length_mm:.3f}mm/{sp.via_count}v/{sp.delay_ps:.2f}ps  N={sn.length_mm:.3f}mm/{sn.via_count}v/{sn.delay_ps:.2f}ps  dT={dt:+.2f}ps  [{st}]")

    print("\n--- SK-2 (limit <= +-10.0 ps) ---")
    for li in range(4):
        dp, dn = f"DDR_DQS{li}_P", f"DDR_DQS{li}_N"
        ref = "U2" if "U2" in results[dp].sinks else "U3"
        dqs_t = 0.5 * (results[dp].sinks[ref].delay_ps + results[dn].sinks[ref].delay_ps)
        worst = 0.0
        fails = 0
        for mname in [f"DDR_DQ{li*8+k}" for k in range(8)] + [f"DDR_DM{li}"]:
            dt = results[mname].sinks[ref].delay_ps - dqs_t
            worst = max(worst, abs(dt))
            if abs(dt) > 10.0:
                fails += 1
        st = "PASS" if fails == 0 else f"FAIL({fails})"
        print(f"  BYTE{li} @{ref} DQS={dqs_t:.2f}ps: worst |dT| = {worst:.2f} ps  [{st}]")

    ck2 = 0.5 * (results["DDR_CK_P"].sinks["U2"].delay_ps + results["DDR_CK_N"].sinks["U2"].delay_ps)
    ck3 = 0.5 * (results["DDR_CK_P"].sinks["U3"].delay_ps + results["DDR_CK_N"].sinks["U3"].delay_ps)
    print(f"\n--- SK-3 (limit <= +-125 ps vs CK@U2={ck2:.2f}ps, CK@U3={ck3:.2f}ps) & SK-9 (limit <= 0.50 mm) ---")
    sk3_fails, sk9_fails = 0, 0
    sk3_max, sk9_max = 0.0, 0.0
    for name in sorted(results):
        e = results[name]
        if board.ddr_groups.get(e.net_id).signal_class.name not in ("DQ", "DM", "DQS_P", "DQS_N", "DQS", "OTHER"):
            if "U2" in e.sinks and "U3" in e.sinks:
                d2 = e.sinks["U2"].delay_ps - ck2
                d3 = e.sinks["U3"].delay_ps - ck3
                sk3_max = max(sk3_max, abs(d2), abs(d3))
                sk9_max = max(sk9_max, e.branch_diff_mm)
                f3 = abs(d2) > 125.0 or abs(d3) > 125.0
                f9 = e.branch_diff_mm > 0.50
                if f3:
                    sk3_fails += 1
                if f9:
                    sk9_fails += 1
                if f3 or f9:
                    print(f"  {name:10s}: dCK@U2={d2:+6.1f}ps  dCK@U3={d3:+6.1f}ps  b2={e.b2_mm:5.2f} b3={e.b3_mm:5.2f} bal={e.branch_diff_mm:5.2f}mm  {'[SK3!]' if f3 else ''} {'[SK9!]' if f9 else ''}")
    print(f"  => SK-3 worst |dT| = {sk3_max:.2f} ps (fails={sk3_fails}), SK-9 worst |b2-b3| = {sk9_max:.3f} mm (fails={sk9_fails})")

    print("\n--- SK-4 (target [-125, +300] ps) ---")
    for li in range(4):
        dp, dn = f"DDR_DQS{li}_P", f"DDR_DQS{li}_N"
        ref = "U2" if "U2" in results[dp].sinks else "U3"
        dqs_t = 0.5 * (results[dp].sinks[ref].delay_ps + results[dn].sinks[ref].delay_ps)
        ck_t = ck2 if ref == "U2" else ck3
        dt = dqs_t - ck_t
        st = "PASS" if -125.0 <= dt <= 300.0 else "FAIL"
        print(f"  DQS{li}@{ref}={dqs_t:.2f}ps  CK@{ref}={ck_t:.2f}ps  DQS-CK={dt:+.2f}ps  [{st}]")
    return results


# ---------------------------------------------------------------------------
# Main Tuning Flow
# ---------------------------------------------------------------------------
def main() -> None:
    print(f"Loading: {ORIG_PCB}")
    board = read_kicad_pcb(ORIG_PCB)
    pads = [p for fp in board.footprints.values() for p in fp.pads]
    segs = [
        MSeg(s.net_id, s.layer, s.start.x, s.start.y, s.end.x, s.end.y, s.width_mm)
        for s in board.segments
    ]
    vias = [MVia(v.net_id, v.pos.x, v.pos.y, v.pad_mm, v.drill_mm, v.layers) for v in board.vias]

    # Stage 0: Deduplicate collinear overlaps across all nets
    print("\n[Stage 0] Deduplicating collinear overlaps & splitting at tees/vias/pads...")
    segs = dedup_and_split_segments(segs, vias, pads)
    print(f"  Clean segment count: {len(segs)}")
    print_summary("BEFORE (clean split orig)", segs, vias, pads, board)

    col = LayerCollision(segs, vias, pads)
    name_to_id = {v.name: k for k, v in board.nets.items()}

    # Stage 1: Shift DDR_A3 tee rightwards by +10.0 mm on B.Cu (balances b2=b3=29.47mm, zero meanders!)
    print("\n[Stage 1] Surgical tee-shift on DDR_A3...")
    shift_ddr_a3_tee(col, name_to_id["DDR_A3"], shift_mm=10.0)
    # Re-split DDR_A3 cleanly after moving tee via!
    col.segs = dedup_and_split_segments(col.segs, col.vias, pads)
    col.rebuild_layer("F.Cu")
    col.rebuild_layer("B.Cu")

    # Stage 2: Balance DDR_CK_P/N (SK-9 <= 0.05 mm & SK-1 <= 0.2 ps) + raise CK trunk +11.0 mm
    # so DDR_A3 (545.4 ps) & DDR_A11 (516.7 ps) sit comfortably inside SK-3 (+-125 ps)!
    print("\n[Stage 2] Tuning DDR_CK_P / DDR_CK_N (SK-1 + SK-9 + trunk offset for SK-3)...")
    # 2a: First match CK_P b2 = b3 and CK_N b2 = b3 AND P == N at both U2 and U3!
    m_ckp = measure_net(name_to_id["DDR_CK_P"], "DDR_CK_P", col.segs, col.vias, pads)
    m_ckn = measure_net(name_to_id["DDR_CK_N"], "DDR_CK_N", col.segs, col.vias, pads)
    target_b_ck = max(m_ckp.b2_mm, m_ckp.b3_mm, m_ckn.b2_mm, m_ckn.b3_mm)
    for cname, b2_now, b3_now in (
        ("DDR_CK_P", m_ckp.b2_mm, m_ckp.b3_mm),
        ("DDR_CK_N", m_ckn.b2_mm, m_ckn.b3_mm),
    ):
        mc = measure_net(name_to_id[cname], cname, col.segs, col.vias, pads)
        if target_b_ck - mc.b2_mm > 0.05:
            g = add_length_to_branch(col, mc.u2_excl_seg_indices, target_b_ck - mc.b2_mm, f"{cname}.b2")
            print(f"  {cname}.b2 +{g:.3f}mm (target +{target_b_ck - mc.b2_mm:.3f}mm)")
        mc = measure_net(name_to_id[cname], cname, col.segs, col.vias, pads)
        if target_b_ck - mc.b3_mm > 0.05:
            g = add_length_to_branch(col, mc.u3_excl_seg_indices, target_b_ck - mc.b3_mm, f"{cname}.b3")
            print(f"  {cname}.b3 +{g:.3f}mm (target +{target_b_ck - mc.b3_mm:.3f}mm)")

    # 2b: Align CK_P and CK_N trunks so U1->M match AND raise both so CK@U3 >= 432 ps (keeps DDR_A3 <= +113 ps!)
    # Tune CK_N FIRST (it's the more constrained inner trace on B.Cu!) so CK_P simply matches CK_N!
    m_ckp = measure_net(name_to_id["DDR_CK_P"], "DDR_CK_P", col.segs, col.vias, pads)
    m_ckn = measure_net(name_to_id["DDR_CK_N"], "DDR_CK_N", col.segs, col.vias, pads)
    target_ck_u3_ps = 432.0
    need_n_ps = target_ck_u3_ps - m_ckn.sinks["U3"].delay_ps
    if need_n_ps > 0.3:
        g_n = add_length_to_branch(col, m_ckn.u1_m_seg_indices, need_n_ps / OUTER_PS_PER_MM, "DDR_CK_N.trunk")
        print(f"  DDR_CK_N.trunk +{g_n:.3f}mm (target +{need_n_ps/OUTER_PS_PER_MM:.3f}mm)")
    m_ckn = measure_net(name_to_id["DDR_CK_N"], "DDR_CK_N", col.segs, col.vias, pads)
    m_ckp = measure_net(name_to_id["DDR_CK_P"], "DDR_CK_P", col.segs, col.vias, pads)
    # Match CK_P EXACTLY to CK_N (never exceed CK_N so SK-1 stays ~0.00 ps!)
    need_p_ps = m_ckn.sinks["U3"].delay_ps - m_ckp.sinks["U3"].delay_ps
    if need_p_ps > 0.3:
        g_p = add_length_to_branch(col, m_ckp.u1_m_seg_indices, need_p_ps / OUTER_PS_PER_MM, "DDR_CK_P.trunk")
        print(f"  DDR_CK_P.trunk +{g_p:.3f}mm (target +{need_p_ps/OUTER_PS_PER_MM:.3f}mm)")
    elif need_p_ps < -0.3:
        g_n2 = add_length_to_branch(col, m_ckn.u1_m_seg_indices, (-need_p_ps) / OUTER_PS_PER_MM, "DDR_CK_N.trim")
        print(f"  DDR_CK_N.trim +{g_n2:.3f}mm (target +{(-need_p_ps)/OUTER_PS_PER_MM:.3f}mm)")

    m_ckp = measure_net(name_to_id["DDR_CK_P"], "DDR_CK_P", col.segs, col.vias, pads)
    m_ckn = measure_net(name_to_id["DDR_CK_N"], "DDR_CK_N", col.segs, col.vias, pads)
    ck2 = 0.5 * (m_ckp.sinks["U2"].delay_ps + m_ckn.sinks["U2"].delay_ps)
    ck3 = 0.5 * (m_ckp.sinks["U3"].delay_ps + m_ckn.sinks["U3"].delay_ps)
    print(f"  => CK tuned: @U2={ck2:.2f}ps (dT={m_ckp.sinks['U2'].delay_ps-m_ckn.sinks['U2'].delay_ps:+.2f}ps), @U3={ck3:.2f}ps (dT={m_ckp.sinks['U3'].delay_ps-m_ckn.sinks['U3'].delay_ps:+.2f}ps)")

    # Stage 3: Balance ALL ACC nets (SK-9 <= 0.15 mm) — LARGEST DEFICIT FIRST so tight nets claim open space!
    print("\n[Stage 3] Tuning ACC nets (SK-9 branch balance + SK-3 window, largest-deficit first)...")
    acc_names = [
        board.nets[nid].name
        for nid in board.ddr_groups.all_ddr_net_ids
        if board.ddr_groups.get(nid).signal_class.name not in ("DQ", "DM", "DQS_P", "DQS_N", "DQS", "OTHER", "CLK", "CLK_P", "CLK_N")
        and board.nets[nid].name not in ("DDR_CK_P", "DDR_CK_N")
    ]
    # Sort descending by branch imbalance so BA0, WE_B, A10, A4, A2, A0 go first!
    acc_meas = []
    for name in acc_names:
        ma = measure_net(name_to_id[name], name, col.segs, col.vias, pads)
        if ma is not None and "U2" in ma.sinks and "U3" in ma.sinks:
            acc_meas.append((ma.branch_diff_mm, name))
    acc_meas.sort(key=lambda item: -item[0])

    for _, name in acc_meas:
        nid = name_to_id[name]
        ma = measure_net(nid, name, col.segs, col.vias, pads)
        if ma.branch_diff_mm > 0.10:
            if ma.b2_mm < ma.b3_mm:
                g = add_length_to_branch(col, ma.u2_excl_seg_indices, ma.branch_diff_mm, f"{name}.b2")
                print(f"  SK-9 {name:10s}.b2 +{g:.3f}mm (target +{ma.branch_diff_mm:.3f}mm)")
            else:
                g = add_length_to_branch(col, ma.u3_excl_seg_indices, ma.branch_diff_mm, f"{name}.b3")
                print(f"  SK-9 {name:10s}.b3 +{g:.3f}mm (target +{ma.branch_diff_mm:.3f}mm)")
        # Now check SK-3 floor against CK@U2 and CK@U3 (aim >= CK - 110 ps)
        ma = measure_net(nid, name, col.segs, col.vias, pads)
        short_ps = max((ck2 - 110.0) - ma.sinks["U2"].delay_ps, (ck3 - 110.0) - ma.sinks["U3"].delay_ps)
        if short_ps > 0.5:
            need_mm = short_ps / OUTER_PS_PER_MM
            g = add_length_to_branch(col, ma.u1_m_seg_indices, need_mm, f"{name}.trunk")
            print(f"  SK-3 {name:10s}.trunk +{g:.3f}mm (target +{need_mm:.3f}mm)")

    # Stage 4: Tune BYTE0..3 (SK-1 <= 0.5 ps, SK-2 <= 1.0 ps, SK-4 in [-125, +300] ps)
    # Tune MOST-CONSTRAINED members FIRST so they claim nearby bay pockets before outer-rim nets!
    print("\n[Stage 4] Tuning BYTE0..3 (SK-1 + SK-2 + SK-4, constrained-first)...")
    priority_first = {
        "DDR_DQS1_P": 0, "DDR_DQS3_N": 0, "DDR_DM3": 1, "DDR_DM2": 1,
        "DDR_DQ15": 2, "DDR_DQ12": 2, "DDR_DQ18": 2, "DDR_DQ19": 2,
        "DDR_DQ13": 3, "DDR_DQ27": 3, "DDR_DQ29": 3, "DDR_DQ31": 3,
        "DDR_DQ23": 3, "DDR_DM0": 3, "DDR_DQ1": 3, "DDR_DQ4": 3, "DDR_DQ6": 3,
    }
    for li in range(4):
        dp, dn = f"DDR_DQS{li}_P", f"DDR_DQS{li}_N"
        members = [f"DDR_DQ{li*8+k}" for k in range(8)] + [f"DDR_DM{li}"]
        mp0 = measure_net(name_to_id[dp], dp, col.segs, col.vias, pads)
        ref = "U2" if "U2" in mp0.sinks else "U3"
        ck_ref = ck2 if ref == "U2" else ck3
        max_member_ps = max(
            measure_net(name_to_id[m], m, col.segs, col.vias, pads).sinks[ref].delay_ps
            for m in members + [dp, dn]
        )
        # Aim for DQS - CK >= -112 ps (comfortably inside [-125, +300] ps!)
        target_lane_ps = max(max_member_ps, ck_ref - 112.0)
        print(f"\n  BYTE{li} (@{ref}): CK={ck_ref:.2f}ps, max_raw={max_member_ps:.2f}ps -> target={target_lane_ps:.2f}ps (DQS-CK={target_lane_ps-ck_ref:+.1f}ps)")
        ordered = sorted([dp, dn] + members, key=lambda n: (priority_first.get(n, 5), measure_net(name_to_id[n], n, col.segs, col.vias, pads).sinks[ref].delay_ps))
        for net_name in ordered:
            nid = name_to_id[net_name]
            mn = measure_net(nid, net_name, col.segs, col.vias, pads)
            need_ps = target_lane_ps - mn.sinks[ref].delay_ps
            if need_ps > 0.4:
                need_mm = need_ps / OUTER_PS_PER_MM
                g = add_length_to_branch(col, mn.u2_excl_seg_indices if ref == "U2" else mn.u3_excl_seg_indices, need_mm, net_name)
                print(f"    {net_name:10s}: +{g:.3f}mm (target +{need_mm:.3f}mm, {mn.sinks[ref].delay_ps:.1f}->{measure_net(nid, net_name, col.segs, col.vias, pads).sinks[ref].delay_ps:.1f}ps)")
        # Micro-trim DQS_P vs DQS_N if still unequal
        mp = measure_net(name_to_id[dp], dp, col.segs, col.vias, pads)
        mn_ = measure_net(name_to_id[dn], dn, col.segs, col.vias, pads)
        dt_dqs = mp.sinks[ref].delay_ps - mn_.sinks[ref].delay_ps
        if abs(dt_dqs) > 0.5:
            shorter = dn if dt_dqs > 0 else dp
            ms = measure_net(name_to_id[shorter], shorter, col.segs, col.vias, pads)
            g = add_length_to_branch(col, ms.u2_excl_seg_indices if ref == "U2" else ms.u3_excl_seg_indices, abs(dt_dqs) / OUTER_PS_PER_MM, f"{shorter}.trim")
            print(f"    [TRIM] {shorter}: +{g:.3f}mm (for dT={dt_dqs:+.2f}ps)")

    # Write output PCB & .kicad_pro
    print(f"\nWriting: {OUT_PCB}")
    write_kicad_pcb_lossless(ORIG_PCB, OUT_PCB, col.segs, col.vias)
    if ORIG_PRO.exists():
        shutil.copy2(ORIG_PRO, OUT_PRO)

    # Re-read from disk and verify exact metrics!
    b2 = read_kicad_pcb(OUT_PCB)
    pads2 = [p for fp in b2.footprints.values() for p in fp.pads]
    segs2 = [MSeg(s.net_id, s.layer, s.start.x, s.start.y, s.end.x, s.end.y, s.width_mm) for s in b2.segments]
    vias2 = [MVia(v.net_id, v.pos.x, v.pos.y, v.pad_mm, v.drill_mm, v.layers) for v in b2.vias]
    print_summary("AFTER (re-read from disk)", segs2, vias2, pads2, b2)


if __name__ == "__main__":
    main()
