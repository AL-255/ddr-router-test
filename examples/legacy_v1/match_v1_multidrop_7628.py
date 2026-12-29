"""Surgical 45°-mitered length matching for legacy v1 multidrop & flyby_7628 boards.

Strictly owns:
  - examples/legacy_v1/match_v1_multidrop_7628.py
  - examples/legacy_v1/zynq7020_ddr3_v1_multidrop_matched.kicad_pcb (+ .kicad_pro)
  - examples/legacy_v1/zynq7020_ddr3_v1_flyby_7628_matched.kicad_pcb (+ .kicad_pro)
  - examples/legacy_v1/renders/v1_multidrop_*.png
  - examples/legacy_v1/renders/v1_flyby_7628_*.png

Never touches *_orig.kicad_pcb, examples/zynq7020_ddr3_routed_*.kicad_pcb,
or baseline_codex/.
"""

from __future__ import annotations

import heapq
import json
import math
import shutil
import subprocess
import sys
from collections import defaultdict, deque
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from shapely.geometry import LineString, Point, box
from shapely.strtree import STRtree

REPO_ROOT = Path(r"C:\Users\andy1\github\ddr-router-test")
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from ddr_router.config import build_preset_config
from ddr_router.io.kicad_reader import read_kicad_pcb
from ddr_router.io.kicad_writer import _segment_to_sexp, _via_to_sexp
from ddr_router.io.sexp_codec import (
    SexpList,
    dumps_sexp,
    find_child,
    loads_sexp,
    symbol_name,
)
from ddr_router.length_tune.delay_model import DelayModel
from ddr_router.length_tune.meander_synth import _build_local_frame
from ddr_router.model.board import BoardModel
from ddr_router.model.geometry import Point2D, TraceSegment, Via
from ddr_router.verify.kicad_drc import run_kicad_drc
from ddr_router.verify.renderer import render_board_views
from ddr_router.xp.accordion_tuner import (
    _build_accordion_wave_points,
    compute_accordion_miter_len,
)

OUTER_PS_PER_MM = 5.75
INNER_PS_PER_MM = 6.70
VIA_DELAY_PS = 10.50
KICAD_CLI = Path(r"C:\Program Files\KiCad\10.0\bin\kicad-cli.exe")
LEGACY_DIR = REPO_ROOT / "examples" / "legacy_v1"
RENDERS_DIR = LEGACY_DIR / "renders"

# Inside 72 x 64 mm Edge.Cuts (rule min_copper_edge_clearance = 0.30 mm)
BOARD_X_MIN = 0.80
BOARD_X_MAX = 71.20
BOARD_Y_MIN = 0.80
BOARD_Y_MAX = 63.20

# Safe clearances strictly above .kicad_pro rules (0.090 cu, 0.200 hole, 0.140 same-net)
CU_CLR_MM = 0.096
HOLE_CLR_MM = 0.206
SAME_NET_CLR_MM = 0.145
VIA_PAD_MM = 0.400
VIA_DRILL_MM = 0.200
SNAP_MM = 0.005

GRID_MM = 0.10
GRID_W = int(round(72.0 / GRID_MM))  # 720
GRID_H = int(round(64.0 / GRID_MM))  # 640

# Empty board-margin "ocean" rectangles (x0, y0, x1, y1, prefer_vertical)
OCEANS = [
    ("N_STRIP", 14.0, 1.2, 57.5, 5.5, False),
    ("W_TOP", 1.2, 2.0, 11.5, 13.5, True),
    ("W_MID", 1.2, 15.0, 11.5, 36.5, True),
    ("W_BOT", 1.2, 43.0, 26.5, 62.5, False),
    ("E_TOP", 60.0, 2.0, 70.8, 29.0, True),
    ("E_BOT", 45.0, 38.5, 70.8, 62.5, False),
]


def _pt_key(pt: Point2D, snap: float = SNAP_MM) -> Tuple[int, int]:
    return (int(round(pt.x / snap)), int(round(pt.y / snap)))


def _dist(a: Point2D, b: Point2D) -> float:
    return math.hypot(a.x - b.x, a.y - b.y)


def _round_pt(pt: Point2D) -> Point2D:
    return Point2D(round(pt.x, 4), round(pt.y, 4))


def _seg_poly(seg: TraceSegment):
    return LineString([(seg.start.x, seg.start.y), (seg.end.x, seg.end.y)]).buffer(
        0.5 * seg.width_mm, cap_style=1, join_style=1
    )


def _pts_to_segs(
    pts: Sequence[Point2D], net_id: int, layer: str, width_mm: float
) -> List[TraceSegment]:
    out: List[TraceSegment] = []
    for a, b in zip(pts[:-1], pts[1:]):
        pa, pb = _round_pt(a), _round_pt(b)
        if _dist(pa, pb) >= 0.005:
            out.append(TraceSegment(net_id=net_id, layer=layer, start=pa, end=pb, width_mm=width_mm))
    return out


def _clean_collinear_pts(pts: Sequence[Point2D]) -> List[Point2D]:
    if len(pts) <= 2:
        return [_round_pt(p) for p in pts]
    out = [_round_pt(pts[0])]
    for i in range(1, len(pts) - 1):
        p0, p1, p2 = out[-1], _round_pt(pts[i]), _round_pt(pts[i + 1])
        if _dist(p0, p1) < 0.005:
            continue
        v1x, v1y = p1.x - p0.x, p1.y - p0.y
        v2x, v2y = p2.x - p1.x, p2.y - p1.y
        l1, l2 = math.hypot(v1x, v1y), math.hypot(v2x, v2y)
        if l1 < 1e-4 or l2 < 1e-4:
            continue
        if (v1x * v2x + v1y * v2y) / (l1 * l2) > 0.9995:
            continue
        out.append(p1)
    end = _round_pt(pts[-1])
    if _dist(out[-1], end) >= 0.005:
        out.append(end)
    return out


# =============================================================================
# Phase 1: Exact Lossless Deduplication & Dead-Stub Pruning (Zero Broken Nets!)
# =============================================================================


def _dedup_segments(segs: List[TraceSegment]) -> Tuple[List[TraceSegment], int]:
    seen: Set[Tuple[int, str, Tuple[int, int], Tuple[int, int]]] = set()
    kept: List[TraceSegment] = []
    removed = 0
    for s in segs:
        if s.length_mm < 0.002:
            removed += 1
            continue
        k0, k1 = _pt_key(s.start), _pt_key(s.end)
        if k0 == k1:
            removed += 1
            continue
        canon = (s.net_id, s.layer, min(k0, k1), max(k0, k1))
        if canon in seen:
            removed += 1
            continue
        seen.add(canon)
        kept.append(s)
    return kept, removed


def _prune_p2p_and_stubs(
    board: BoardModel,
    dm: DelayModel,
    segs_by_net: Dict[int, List[TraceSegment]],
    vias_by_net: Dict[int, List[Via]],
) -> Tuple[int, int]:
    """Remove exact/reversed duplicate segments only (guarantees 0 unconnected items).

    Note: pruning non-duplicate tiny segments using DelayModel's pad snap
    tolerance previously disconnected Pad C2 [DDR_DQS0_P] in KiCad's exact DRC.
    Deduplicating exact/reversed overlaps safely cleans e.g. DDR_DQ6's 5.000 mm
    duplicate on flyby_7628 while keeping 100% native KiCad connectivity.
    """
    rem_s = 0
    for nid in sorted(board.ddr_groups.all_ddr_net_ids):
        segs, r = _dedup_segments(segs_by_net.get(nid, []))
        rem_s += r
        segs_by_net[nid] = segs
    return rem_s, 0


# =============================================================================
# Phase 2: Exact Dual-Model Flight-Time Calculator (5.75 ps/mm & DelayModel)
# =============================================================================


def compute_branch_metrics(
    board: BoardModel,
    dm: DelayModel,
    segs_by_net: Dict[int, List[TraceSegment]],
    vias_by_net: Dict[int, List[Via]],
    nid: int,
    sink_ref: str,
) -> Optional[dict]:
    segs = segs_by_net.get(nid, [])
    vias = vias_by_net.get(nid, [])
    ft = dm.compute_net_flight_time(board, nid, segs, (), vias)
    br = ft.branches.get(sink_ref)
    if br is None:
        return None
    outer_mm = br.layer_lengths_mm.get("F.Cu", 0.0) + br.layer_lengths_mm.get("B.Cu", 0.0)
    inner_mm = br.layer_lengths_mm.get("In1.Cu", 0.0) + br.layer_lengths_mm.get("In2.Cu", 0.0)
    ps_575 = outer_mm * OUTER_PS_PER_MM + inner_mm * INNER_PS_PER_MM + br.via_count * VIA_DELAY_PS
    return {
        "length_mm": br.length_mm,
        "outer_mm": outer_mm,
        "inner_mm": inner_mm,
        "via_count": br.via_count,
        "ps_575": ps_575,
        "ps_dm": br.total_delay_ps,
        "branch": br,
        "ft": ft,
    }


def evaluate_sk_table(
    board: BoardModel,
    dm: DelayModel,
    segs_by_net: Dict[int, List[TraceSegment]],
    vias_by_net: Dict[int, List[Via]],
) -> dict:
    res = {"SK-1": [], "SK-2": [], "SK-3_U2": [], "SK-3_U3": [], "SK-4": []}
    ck = board.ddr_groups.clock_pairs[0]

    for ref in ("U2", "U3"):
        mp = compute_branch_metrics(board, dm, segs_by_net, vias_by_net, ck.pos_net_id, ref)
        mn = compute_branch_metrics(board, dm, segs_by_net, vias_by_net, ck.neg_net_id, ref)
        res["SK-1"].append({
            "pair": f"CK@{ref}",
            "len_p_mm": round(mp["length_mm"], 4),
            "len_n_mm": round(mn["length_mm"], 4),
            "vias_p": mp["via_count"],
            "vias_n": mn["via_count"],
            "skew_ps_575": round(mp["ps_575"] - mn["ps_575"], 3),
            "skew_ps_dm": round(mp["ps_dm"] - mn["ps_dm"], 3),
            "pass_2ps_575": abs(mp["ps_575"] - mn["ps_575"]) <= 2.0,
            "pass_2ps_dm": abs(mp["ps_dm"] - mn["ps_dm"]) <= 2.0,
        })

    t_ck_u2_575 = 0.5 * (
        compute_branch_metrics(board, dm, segs_by_net, vias_by_net, ck.pos_net_id, "U2")["ps_575"]
        + compute_branch_metrics(board, dm, segs_by_net, vias_by_net, ck.neg_net_id, "U2")["ps_575"]
    )
    t_ck_u3_575 = 0.5 * (
        compute_branch_metrics(board, dm, segs_by_net, vias_by_net, ck.pos_net_id, "U3")["ps_575"]
        + compute_branch_metrics(board, dm, segs_by_net, vias_by_net, ck.neg_net_id, "U3")["ps_575"]
    )
    t_ck_u2_dm = 0.5 * (
        compute_branch_metrics(board, dm, segs_by_net, vias_by_net, ck.pos_net_id, "U2")["ps_dm"]
        + compute_branch_metrics(board, dm, segs_by_net, vias_by_net, ck.neg_net_id, "U2")["ps_dm"]
    )
    t_ck_u3_dm = 0.5 * (
        compute_branch_metrics(board, dm, segs_by_net, vias_by_net, ck.pos_net_id, "U3")["ps_dm"]
        + compute_branch_metrics(board, dm, segs_by_net, vias_by_net, ck.neg_net_id, "U3")["ps_dm"]
    )

    for bl_idx, bl in sorted(board.ddr_groups.byte_lanes.items()):
        dp = bl.dqs_pair
        mp = compute_branch_metrics(board, dm, segs_by_net, vias_by_net, dp.pos_net_id, bl.dram_ref)
        mn = compute_branch_metrics(board, dm, segs_by_net, vias_by_net, dp.neg_net_id, bl.dram_ref)
        res["SK-1"].append({
            "pair": f"DQS{bl_idx}@{bl.dram_ref}",
            "len_p_mm": round(mp["length_mm"], 4),
            "len_n_mm": round(mn["length_mm"], 4),
            "vias_p": mp["via_count"],
            "vias_n": mn["via_count"],
            "skew_ps_575": round(mp["ps_575"] - mn["ps_575"], 3),
            "skew_ps_dm": round(mp["ps_dm"] - mn["ps_dm"], 3),
            "pass_2ps_575": abs(mp["ps_575"] - mn["ps_575"]) <= 2.0,
            "pass_2ps_dm": abs(mp["ps_dm"] - mn["ps_dm"]) <= 2.0,
        })
        t_dqs_575 = 0.5 * (mp["ps_575"] + mn["ps_575"])
        t_dqs_dm = 0.5 * (mp["ps_dm"] + mn["ps_dm"])
        ck_575 = t_ck_u2_575 if bl.dram_ref == "U2" else t_ck_u3_575
        ck_dm = t_ck_u2_dm if bl.dram_ref == "U2" else t_ck_u3_dm
        res["SK-4"].append({
            "byte": f"BYTE{bl_idx}@{bl.dram_ref}",
            "dqs_minus_ck_575": round(t_dqs_575 - ck_575, 3),
            "dqs_minus_ck_dm": round(t_dqs_dm - ck_dm, 3),
            "pass_jedec_575": -125.0 <= (t_dqs_575 - ck_575) <= 300.0,
            "pass_jedec_dm": -125.0 <= (t_dqs_dm - ck_dm) <= 300.0,
        })
        max_abs_575 = 0.0
        max_abs_dm = 0.0
        worst_net = ""
        worst_mm = 0.0
        for nid in list(bl.dq_net_ids) + ([bl.dm_net_id] if bl.dm_net_id is not None else []):
            m = compute_branch_metrics(board, dm, segs_by_net, vias_by_net, nid, bl.dram_ref)
            d575 = m["ps_575"] - t_dqs_575
            ddm = m["ps_dm"] - t_dqs_dm
            if abs(d575) >= max_abs_575:
                max_abs_575 = abs(d575)
                max_abs_dm = abs(ddm)
                worst_net = board.ddr_groups.get(nid).name
                worst_mm = m["length_mm"] - 0.5 * (mp["length_mm"] + mn["length_mm"])
        res["SK-2"].append({
            "byte": f"BYTE{bl_idx}@{bl.dram_ref}",
            "dqs_len_mm": round(0.5 * (mp["length_mm"] + mn["length_mm"]), 4),
            "dqs_ps_575": round(t_dqs_575, 3),
            "dqs_ps_dm": round(t_dqs_dm, 3),
            "worst_net": worst_net,
            "worst_mm": round(worst_mm, 4),
            "max_abs_575": round(max_abs_575, 3),
            "max_abs_dm": round(max_abs_dm, 3),
            "pass_10ps_575": max_abs_575 <= 10.0,
            "pass_10ps_dm": max_abs_dm <= 10.0,
        })

    acc_ids = [
        nid for nid in sorted(board.ddr_groups.all_ddr_net_ids)
        if board.ddr_groups.get(nid).signal_class.value in ("DDR_ADDR", "DDR_CMD", "DDR_CTRL", "DDR_ACC")
    ]
    for nid in acc_ids:
        name = board.ddr_groups.get(nid).name
        m2 = compute_branch_metrics(board, dm, segs_by_net, vias_by_net, nid, "U2")
        m3 = compute_branch_metrics(board, dm, segs_by_net, vias_by_net, nid, "U3")
        if m2:
            res["SK-3_U2"].append({
                "net": name, "len_mm": round(m2["length_mm"], 3),
                "delta_575": round(m2["ps_575"] - t_ck_u2_575, 2),
                "delta_dm": round(m2["ps_dm"] - t_ck_u2_dm, 2),
            })
        if m3:
            res["SK-3_U3"].append({
                "net": name, "len_mm": round(m3["length_mm"], 3),
                "delta_575": round(m3["ps_575"] - t_ck_u3_575, 2),
                "delta_dm": round(m3["ps_dm"] - t_ck_u3_dm, 2),
            })

    max_par = 0.0
    worst_par_net = ""
    for bl in board.ddr_groups.byte_lanes.values():
        ids = list(bl.dq_net_ids) + ([bl.dm_net_id] if bl.dm_net_id is not None else [])
        if bl.dqs_pair:
            ids += [bl.dqs_pair.pos_net_id, bl.dqs_pair.neg_net_id]
        for nid in ids:
            sl = sum(s.length_mm for s in segs_by_net.get(nid, []) if s.layer in ("F.Cu", "B.Cu"))
            m = compute_branch_metrics(board, dm, segs_by_net, vias_by_net, nid, bl.dram_ref)
            if m:
                d = abs(sl - m["length_mm"])
                if d >= max_par:
                    max_par = d
                    worst_par_net = board.ddr_groups.get(nid).name
    res["max_parity_mm"] = round(max_par, 4)
    res["worst_parity_net"] = worst_par_net
    res["total_ddr_vias"] = sum(len(vias_by_net.get(n, ())) for n in board.ddr_groups.all_ddr_net_ids)
    res["total_ddr_segs"] = sum(len(segs_by_net.get(n, ())) for n in board.ddr_groups.all_ddr_net_ids)
    return res


# =============================================================================
# Phase 3: Exact Dynamic Obstacle Index + Fast 0.10mm Escape Flood-Fill
# =============================================================================


class DynamicObstacleIndex:
    def __init__(
        self,
        board: BoardModel,
        segs_by_net: Dict[int, List[TraceSegment]],
        vias_by_net: Dict[int, List[Via]],
    ) -> None:
        self.cu_clr = CU_CLR_MM
        self.hole_clr = HOLE_CLR_MM
        self.same_net_clr = SAME_NET_CLR_MM

        self.fixed_geoms: Dict[str, List] = {"F.Cu": [], "B.Cu": []}
        self.fixed_meta: Dict[str, List[Tuple[int, str]]] = {"F.Cu": [], "B.Cu": []}

        for fp in board.footprints.values():
            for pad in fp.pads:
                px, py = pad.pos.x, pad.pos.y
                hw, hh = 0.5 * pad.size_mm[0], 0.5 * pad.size_mm[1]
                if abs(pad.rotation_deg % 180.0 - 90.0) < 10.0:
                    hw, hh = hh, hw
                r = 0.015
                g = box(px - hw - r, py - hh - r, px + hw + r, py + hh + r)
                lyrs = ("F.Cu", "B.Cu") if "*.Cu" in pad.layers else [l for l in pad.layers if l in ("F.Cu", "B.Cu")]
                for lyr in lyrs:
                    self.fixed_geoms[lyr].append(g)
                    self.fixed_meta[lyr].append((pad.net_id, "pad"))
                if pad.drill_mm > 0:
                    hg = Point(px, py).buffer(0.5 * pad.drill_mm)
                    for lyr in ("F.Cu", "B.Cu"):
                        self.fixed_geoms[lyr].append(hg)
                        self.fixed_meta[lyr].append((pad.net_id, "hole"))

        ddr_ids = board.ddr_groups.all_ddr_net_ids
        for s in board.segments:
            if s.net_id in ddr_ids or s.layer not in ("F.Cu", "B.Cu"):
                continue
            self.fixed_geoms[s.layer].append(_seg_poly(s))
            self.fixed_meta[s.layer].append((s.net_id, "seg"))

        for v in board.vias:
            if v.net_id in ddr_ids:
                continue
            pg = Point(v.pos.x, v.pos.y).buffer(0.5 * v.pad_mm)
            hg = Point(v.pos.x, v.pos.y).buffer(0.5 * v.drill_mm)
            for lyr in ("F.Cu", "B.Cu"):
                self.fixed_geoms[lyr].append(pg); self.fixed_meta[lyr].append((v.net_id, "via"))
                self.fixed_geoms[lyr].append(hg); self.fixed_meta[lyr].append((v.net_id, "hole"))

        self.fixed_trees: Dict[str, STRtree] = {
            lyr: STRtree(self.fixed_geoms[lyr]) for lyr in ("F.Cu", "B.Cu")
        }

        self.dyn_vias: Dict[int, Tuple[int, object, object]] = {}
        self._v_next = 1
        self._v_dirty = True
        self._v_tree: Optional[STRtree] = None
        self._v_geoms: List = []
        self._v_meta: List[Tuple[int, str]] = []
        for nid, vlist in vias_by_net.items():
            for v in vlist:
                self.add_via(v)

        self.dyn_segs: Dict[str, Dict[int, TraceSegment]] = {"F.Cu": {}, "B.Cu": {}}
        self.dyn_polys: Dict[str, Dict[int, object]] = {"F.Cu": {}, "B.Cu": {}}
        self._next_id = 1
        self._dirty: Dict[str, bool] = {"F.Cu": True, "B.Cu": True}
        self._dyn_tree: Dict[str, Optional[STRtree]] = {"F.Cu": None, "B.Cu": None}
        self._dyn_keys: Dict[str, List[int]] = {"F.Cu": [], "B.Cu": []}
        self._dyn_list: Dict[str, List] = {"F.Cu": [], "B.Cu": []}
        self.seg_obj_to_id: Dict[int, int] = {}
        for nid, slist in segs_by_net.items():
            for s in slist:
                if s.layer in ("F.Cu", "B.Cu"):
                    self.add_segment(s)

    def add_via(self, via: Via) -> int:
        vid = self._v_next
        self._v_next += 1
        pg = Point(via.pos.x, via.pos.y).buffer(0.5 * via.pad_mm)
        hg = Point(via.pos.x, via.pos.y).buffer(0.5 * via.drill_mm)
        self.dyn_vias[vid] = (via.net_id, pg, hg)
        self._v_dirty = True
        return vid

    def add_segment(self, seg: TraceSegment) -> int:
        sid = self._next_id
        self._next_id += 1
        self.dyn_segs[seg.layer][sid] = seg
        self.dyn_polys[seg.layer][sid] = _seg_poly(seg)
        self.seg_obj_to_id[id(seg)] = sid
        self._dirty[seg.layer] = True
        return sid

    def remove_segment_id(self, layer: str, sid: int) -> Optional[TraceSegment]:
        seg = self.dyn_segs[layer].pop(sid, None)
        if seg is not None:
            self.dyn_polys[layer].pop(sid, None)
            self.seg_obj_to_id.pop(id(seg), None)
            self._dirty[layer] = True
        return seg

    def _ensure_tree(self, layer: str) -> None:
        if self._dirty[layer]:
            keys = list(self.dyn_polys[layer].keys())
            plist = [self.dyn_polys[layer][k] for k in keys]
            self._dyn_keys[layer] = keys
            self._dyn_list[layer] = plist
            self._dyn_tree[layer] = STRtree(plist) if plist else None
            self._dirty[layer] = False
        if self._v_dirty:
            gs, ms = [], []
            for nid, pg, hg in self.dyn_vias.values():
                gs.append(pg); ms.append((nid, "via"))
                gs.append(hg); ms.append((nid, "hole"))
            self._v_geoms = gs
            self._v_meta = ms
            self._v_tree = STRtree(gs) if gs else None
            self._v_dirty = False

    def rasterize_layer(self, layer: str, width_mm: float = 0.095) -> np.ndarray:
        """Rasterize all copper/holes on `layer` onto a 0.10mm boolean blocked grid (H, W)."""
        occ = np.zeros((GRID_H, GRID_W), dtype=np.bool_)
        pad_cu = 0.5 * width_mm + self.cu_clr
        pad_ho = 0.5 * width_mm + self.hole_clr
        # Mark board edges
        m = int(math.ceil((BOARD_X_MIN + 0.5 * width_mm) / GRID_MM))
        occ[:, :m] = True
        occ[:, GRID_W - m:] = True
        occ[:m, :] = True
        occ[GRID_H - m:, :] = True

        def mark_box(x0, y0, x1, y1):
            c0 = max(0, int(math.floor(x0 / GRID_MM)))
            c1 = min(GRID_W - 1, int(math.ceil(x1 / GRID_MM)))
            r0 = max(0, int(math.floor(y0 / GRID_MM)))
            r1 = min(GRID_H - 1, int(math.ceil(y1 / GRID_MM)))
            if c1 >= c0 and r1 >= r0:
                occ[r0:r1 + 1, c0:c1 + 1] = True

        def mark_seg(ax, ay, bx, by, r):
            if abs(ax - bx) < 0.01:
                mark_box(ax - r, min(ay, by) - r, ax + r, max(ay, by) + r)
            elif abs(ay - by) < 0.01:
                mark_box(min(ax, bx) - r, ay - r, max(ax, bx) + r, ay + r)
            else:
                ln = math.hypot(bx - ax, by - ay)
                steps = max(2, int(math.ceil(ln / 0.10)))
                for k in range(steps + 1):
                    t = k / steps
                    px = ax + t * (bx - ax)
                    py = ay + t * (by - ay)
                    mark_box(px - r, py - r, px + r, py + r)

        self._ensure_tree(layer)
        for g, (_, kind) in zip(self.fixed_geoms[layer], self.fixed_meta[layer]):
            bx0, by0, bx1, by1 = g.bounds
            pad = pad_ho if kind == "hole" else pad_cu
            mark_box(bx0 - pad, by0 - pad, bx1 + pad, by1 + pad)
        if self._v_tree is not None:
            for g, (_, kind) in zip(self._v_geoms, self._v_meta):
                bx0, by0, bx1, by1 = g.bounds
                pad = pad_ho if kind == "hole" else pad_cu
                mark_box(bx0 - pad, by0 - pad, bx1 + pad, by1 + pad)
        for s in self.dyn_segs[layer].values():
            mark_seg(s.start.x, s.start.y, s.end.x, s.end.y, 0.5 * s.width_mm + pad_cu)
        return occ

    def is_segment_clear(
        self,
        layer: str,
        p0: Point2D,
        p1: Point2D,
        width_mm: float,
        net_id: int,
        *,
        ignore_sids: Set[int] = frozenset(),
        allow_same_net_touch_pts: Sequence[Point2D] = (),
        extra_same_segs: Sequence[Tuple[Point2D, Point2D, float]] = (),
    ) -> bool:
        hw = 0.5 * width_mm
        if (
            min(p0.x, p1.x) - hw < BOARD_X_MIN
            or max(p0.x, p1.x) + hw > BOARD_X_MAX
            or min(p0.y, p1.y) - hw < BOARD_Y_MIN
            or max(p0.y, p1.y) + hw > BOARD_Y_MAX
        ):
            return False

        poly = LineString([(p0.x, p0.y), (p1.x, p1.y)]).buffer(hw, cap_style=1, join_style=1)
        pad_q = poly.buffer(max(self.cu_clr, self.hole_clr, self.same_net_clr) + 0.02)
        self._ensure_tree(layer)

        for idx in self.fixed_trees[layer].query(pad_q):
            o_net, kind = self.fixed_meta[layer][idx]
            if o_net == net_id:
                continue
            if poly.distance(self.fixed_geoms[layer][idx]) < (self.hole_clr if kind == "hole" else self.cu_clr):
                return False

        if self._v_tree is not None:
            for idx in self._v_tree.query(pad_q):
                o_net, kind = self._v_meta[idx]
                if o_net == net_id:
                    continue
                if poly.distance(self._v_geoms[idx]) < (self.hole_clr if kind == "hole" else self.cu_clr):
                    return False

        dtree = self._dyn_tree[layer]
        if dtree is not None:
            keys, dpolys, dsegs = self._dyn_keys[layer], self._dyn_list[layer], self.dyn_segs[layer]
            for idx in dtree.query(pad_q):
                sid = keys[idx]
                if sid in ignore_sids:
                    continue
                other = dsegs[sid]
                if other.net_id != net_id:
                    if poly.distance(dpolys[idx]) < self.cu_clr:
                        return False
                else:
                    touch = False
                    for tp in allow_same_net_touch_pts:
                        if (_dist(other.start, tp) <= 0.015 or _dist(other.end, tp) <= 0.015) and (
                            _dist(p0, tp) <= 0.015 or _dist(p1, tp) <= 0.015
                        ):
                            touch = True
                            break
                    if not touch and poly.distance(dpolys[idx]) < self.same_net_clr:
                        return False

        for ea, eb, ew in extra_same_segs:
            ep = LineString([(ea.x, ea.y), (eb.x, eb.y)]).buffer(0.5 * ew, cap_style=1, join_style=1)
            if poly.distance(ep) < self.same_net_clr:
                return False
        return True

    def is_polyline_clear(
        self,
        pts: Sequence[Point2D],
        layer: str,
        width_mm: float,
        net_id: int,
        *,
        ignore_sids: Set[int] = frozenset(),
        touch_start: bool = True,
        touch_end: bool = True,
        external_self_segs: Sequence[Tuple[Point2D, Point2D, float]] = (),
    ) -> bool:
        segs_w = [(pts[i], pts[i + 1], width_mm) for i in range(len(pts) - 1) if _dist(pts[i], pts[i + 1]) >= 0.002]
        m = len(segs_w)
        if m == 0:
            return False
        for i, (a, b, w) in enumerate(segs_w):
            allow_pts = []
            if touch_start and i == 0:
                allow_pts.append(pts[0])
            if touch_end and i == m - 1:
                allow_pts.append(pts[-1])
            non_adj = [segs_w[j] for j in range(m) if abs(j - i) >= 3]
            if external_self_segs:
                non_adj.extend(external_self_segs)
            for j in (i - 2, i + 2):
                if 0 <= j < m:
                    ea, eb, ew = segs_w[j]
                    p1 = LineString([(a.x, a.y), (b.x, b.y)]).buffer(0.5 * w, cap_style=1)
                    p2 = LineString([(ea.x, ea.y), (eb.x, eb.y)]).buffer(0.5 * ew, cap_style=1)
                    if p1.distance(p2) < 0.080:
                        return False
            if not self.is_segment_clear(
                layer, a, b, w, net_id,
                ignore_sids=ignore_sids,
                allow_same_net_touch_pts=allow_pts,
                extra_same_segs=non_adj,
            ):
                return False
        return True

    def is_bay_free(self, layer: str, x0: float, y0: float, x1: float, y1: float, pad: float = 0.22) -> bool:
        if x0 < BOARD_X_MIN + pad or x1 > BOARD_X_MAX - pad or y0 < BOARD_Y_MIN + pad or y1 > BOARD_Y_MAX - pad:
            return False
        rect = box(x0 - pad, y0 - pad, x1 + pad, y1 + pad)
        self._ensure_tree(layer)
        if len(self.fixed_trees[layer].query(rect)) > 0:
            return False
        if self._v_tree is not None and len(self._v_tree.query(rect)) > 0:
            return False
        dtree = self._dyn_tree[layer]
        if dtree is not None:
            for idx in dtree.query(rect):
                if rect.intersects(self._dyn_list[layer][idx]):
                    return False
        return True


def _is_in_ocean(x: float, y: float) -> bool:
    for _, x0, y0, x1, y1, _ in OCEANS:
        if x0 <= x <= x1 and y0 <= y <= y1:
            return True
    return False


def _find_escape_to_ocean(
    occ_base: np.ndarray,
    start: Point2D,
    layer: str,
    obs: DynamicObstacleIndex,
    seg: TraceSegment,
    sid: int,
    *,
    max_cells: int = 3500,
) -> Optional[List[Point2D]]:
    """Fast BFS flood-fill on 0.10mm occupancy grid from start out to any open margin ocean."""
    sc = (int(round(start.x / GRID_MM)), int(round(start.y / GRID_MM)))
    if not (0 <= sc[0] < GRID_W and 0 <= sc[1] < GRID_H):
        return None
    # Quick local check: step out perpendicular by 0.20..0.40mm into a free cell
    tx, ty = 0.0, 0.0
    tl = seg.length_mm
    if tl > 1e-4:
        tx, ty = (seg.end.x - seg.start.x) / tl, (seg.end.y - seg.start.y) / tl
    nx, ny = -ty, tx
    seeds = []
    for sgn in (1.0, -1.0):
        for step in (0.20, 0.30, 0.40):
            px = start.x + sgn * step * nx
            py = start.y + sgn * step * ny
            cx, cy = int(round(px / GRID_MM)), int(round(py / GRID_MM))
            if 0 <= cx < GRID_W and 0 <= cy < GRID_H and not occ_base[cy, cx]:
                if obs.is_segment_clear(layer, start, Point2D(round(cx * GRID_MM, 4), round(cy * GRID_MM, 4)), seg.width_mm, seg.net_id, ignore_sids={sid}, allow_same_net_touch_pts=(start,)):
                    seeds.append((cx, cy))
                    break
    if not seeds:
        return None

    q = deque()
    parent: Dict[Tuple[int, int], Optional[Tuple[int, int]]] = {}
    for sd in seeds:
        q.append(sd)
        parent[sd] = None
    dirs = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]
    goal = None
    seen_cnt = 0
    while q and seen_cnt < max_cells:
        cx, cy = q.popleft()
        seen_cnt += 1
        wx, wy = cx * GRID_MM, cy * GRID_MM
        if _is_in_ocean(wx, wy):
            goal = (cx, cy)
            break
        for dx, dy in dirs:
            nc = (cx + dx, cy + dy)
            if nc in parent or not (0 <= nc[0] < GRID_W and 0 <= nc[1] < GRID_H):
                continue
            if occ_base[nc[1], nc[0]]:
                continue
            parent[nc] = (cx, cy)
            q.append(nc)
    if goal is None:
        return None
    cells = [goal]
    cur = goal
    while parent[cur] is not None:
        cur = parent[cur]
        cells.append(cur)
    cells.reverse()
    pts = [start] + [Point2D(round(cx * GRID_MM, 4), round(cy * GRID_MM, 4)) for cx, cy in cells]
    return _clean_collinear_pts(pts)


def _splice_in_place_accordion(
    obs: DynamicObstacleIndex,
    seg: TraceSegment,
    sid: int,
    extra_len_mm: float,
    *,
    max_amp_mm: float = 12.0,
    tol_mm: float = 0.03,
) -> Optional[Tuple[List[TraceSegment], float]]:
    seg_len = seg.length_mm
    if seg_len < 0.45 or extra_len_mm <= 0.04:
        return None
    tangent, normal, _ = _build_local_frame(seg.start, seg.end)
    w = seg.width_mm
    ignore = {sid}

    best: Optional[Tuple[List[TraceSegment], float, float]] = None
    for e2e in (0.30, 0.28, 0.22, 0.165, 0.148):
        hp = round(w + e2e, 4)
        lead = max(0.18, 0.50 * hp)
        avail_s = seg_len - 2.0 * lead
        if avail_s < 0.40:
            continue
        max_lobes = max(1, min(22, int((avail_s - 0.08) // hp)))
        for side in (1.0, -1.0):
            for n_lobes in range(1, max_lobes + 1):
                for bilateral in (False, True):
                    if bilateral and n_lobes < 2:
                        continue
                    def make_pts(amp: float):
                        m = compute_accordion_miter_len(hp, amp)
                        trap = amp <= 2.0 * m + 0.02
                        if trap:
                            m = 0.0
                        if trap:
                            span = n_lobes * (2.0 * amp + max(0.08, hp)) + (n_lobes - 1) * max(0.08, hp)
                        elif not bilateral:
                            span = n_lobes * hp + (n_lobes - 1) * max(0.02, hp - 2.0 * m) + 2.0 * m
                        else:
                            span = n_lobes * hp + 2.0 * m
                        if span > avail_s:
                            return None
                        s0 = 0.5 * (seg_len - span)
                        wpts, s_end = _build_accordion_wave_points(
                            seg.start, tangent, normal,
                            s_start=s0, num_lobes=n_lobes, amplitude_mm=amp,
                            half_pitch_mm=hp, miter_len_mm=m, side=side,
                            bilateral=bilateral, trapezoid=trap,
                        )
                        if s_end > seg_len - lead + 1e-4:
                            return None
                        full = [seg.start] + wpts + [seg.end]
                        tot = sum(_dist(a, b) for a, b in zip(full[:-1], full[1:]))
                        return full, tot - seg_len

                    hi_info = make_pts(max_amp_mm)
                    if hi_info is None:
                        continue
                    _, hi_ext = hi_info
                    if hi_ext < extra_len_mm - 0.4:
                        lo_c, hi_c = 0.14, max_amp_mm
                        cand_best = None
                        for _ in range(8):
                            mid = 0.5 * (lo_c + hi_c)
                            inf = make_pts(mid)
                            if inf is None:
                                hi_c = mid
                                continue
                            if obs.is_polyline_clear(inf[0], seg.layer, w, seg.net_id, ignore_sids=ignore):
                                cand_best = inf
                                lo_c = mid
                            else:
                                hi_c = mid
                        if cand_best and cand_best[1] >= 0.12:
                            err = abs(cand_best[1] - extra_len_mm)
                            if best is None or err < best[2]:
                                best = (_pts_to_segs(cand_best[0], seg.net_id, seg.layer, w), cand_best[1], err)
                        continue
                    lo, hi = 0.14, max_amp_mm
                    fpts, fext = None, 0.0
                    for _ in range(15):
                        mid = 0.5 * (lo + hi)
                        inf = make_pts(mid)
                        if inf is None:
                            hi = mid
                            continue
                        if inf[1] < extra_len_mm:
                            lo = mid
                        else:
                            hi = mid
                        fpts, fext = inf
                        if abs(fext - extra_len_mm) <= tol_mm:
                            break
                    if fpts is not None and fext >= 0.08:
                        if obs.is_polyline_clear(fpts, seg.layer, w, seg.net_id, ignore_sids=ignore):
                            err = abs(fext - extra_len_mm)
                            if best is None or err < best[2]:
                                best = (_pts_to_segs(fpts, seg.net_id, seg.layer, w), fext, err)
                            if err <= tol_mm:
                                return best[0], best[1]
    if best is not None and best[1] >= 0.12:
        return best[0], best[1]
    return None


def _try_ocean_detour_accordion(
    obs: DynamicObstacleIndex,
    occ_cache: Dict[str, np.ndarray],
    seg: TraceSegment,
    sid: int,
    extra_len_mm: float,
) -> Optional[Tuple[List[TraceSegment], float]]:
    """Try escaping ANY sample point on `seg` out to an empty margin ocean via 2-leg 0.10mm BFS."""
    if seg.length_mm < 0.60 or extra_len_mm < 0.30:
        return None
    occ = occ_cache[seg.layer]
    tangent, _, seg_len = _build_local_frame(seg.start, seg.end)
    w = seg.width_mm
    gap = max(0.30, w + obs.same_net_clr + 0.06)
    n_samp = max(2, min(9, int(seg_len / 0.6)))
    for k in range(1, n_samp + 1):
        s_mid = seg_len * (k / (n_samp + 1.0))
        if s_mid - 0.5 * gap < 0.05 or s_mid + 0.5 * gap > seg_len - 0.05:
            continue
        p0 = _round_pt(Point2D(seg.start.x + tangent[0] * (s_mid - 0.5 * gap), seg.start.y + tangent[1] * (s_mid - 0.5 * gap)))
        p1 = _round_pt(Point2D(seg.start.x + tangent[0] * (s_mid + 0.5 * gap), seg.start.y + tangent[1] * (s_mid + 0.5 * gap)))
        esc = _find_escape_to_ocean(occ, p0, seg.layer, obs, seg, sid, max_cells=4500)
        if esc is None:
            continue
        if not obs.is_polyline_clear(esc, seg.layer, w, seg.net_id, ignore_sids={sid}, touch_start=True, touch_end=False):
            continue
        e_pt = esc[-1]
        ov = next((o for o in OCEANS if o[1] <= e_pt.x <= o[3] and o[2] <= e_pt.y <= o[4]), None)
        if ov is None:
            continue
        hp = round(w + 0.28, 4)
        esc_len = sum(_dist(a, b) for a, b in zip(esc[:-1], esc[1:]))
        rem_bay = extra_len_mm + gap - 2.0 * esc_len
        if rem_bay < 0.4:
            rem_bay = 0.4
        _, rx0, ry0, rx1, ry1, vert = ov
        amp = min(max(1.5, rem_bay / 2.5), (ry1 - ry0 - 0.6) if vert else (rx1 - rx0 - 0.6), 9.0)
        n_pairs = max(1, int(math.ceil(rem_bay / (2.0 * max(amp, 1.0)))))
        bw = (n_pairs * 2.0 * hp + 0.4) if vert else (amp + 0.4)
        bh = (amp + 0.4) if vert else (n_pairs * 2.0 * hp + 0.4)
        # Try pushing bay 1.0..10.0 mm DEEPER into the ocean away from the doorway!
        best_wpts = None
        offsets = [
            (0.0, 0.0), (1.0, 1.0), (-1.0, 1.0), (1.0, -1.0), (-1.0, -1.0),
            (0.0, 2.0), (0.0, 4.0), (0.0, 6.0), (2.0, 0.0), (-2.0, 0.0),
            (4.0, 0.0), (-4.0, 0.0), (2.0, 2.0), (-2.0, 2.0), (4.0, 4.0), (-4.0, 4.0),
            (6.0, 2.0), (8.0, 4.0), (10.0, 6.0), (-6.0, 2.0),
        ]
        for dx_o, dy_o in offsets:
            bx0 = max(rx0 + 0.25, min(e_pt.x + dx_o, rx1 - bw - 0.25))
            by0 = max(ry0 + 0.25, min(e_pt.y + dy_o, ry1 - bh - 0.25))
            if not obs.is_bay_free(seg.layer, bx0, by0, bx0 + bw, by0 + bh, pad=0.20):
                continue
            lo, hi = 0.35, amp
            cand_best = None
            for _ in range(14):
                a_try = 0.5 * (lo + hi)
                m = compute_accordion_miter_len(hp, a_try)
                if a_try <= 2.0 * m + 0.04:
                    lo = a_try
                    continue
                pts_uv = []
                for j in range(n_pairs):
                    u0, u1 = j * 2.0 * hp, j * 2.0 * hp + hp
                    pts_uv.append((u0, 0.0 if j == 0 else m))
                    pts_uv.append((u0, a_try - m))
                    pts_uv.append((u0 + m, a_try))
                    pts_uv.append((u1 - m, a_try))
                    pts_uv.append((u1, a_try - m))
                    if j < n_pairs - 1:
                        pts_uv.append((u1, m))
                        pts_uv.append((u1 + m, 0.0))
                        pts_uv.append((u1 + hp - m, 0.0))
                    else:
                        pts_uv.append((u1, 0.0))
                cand_w = [Point2D(round(bx0 + u, 4), round(by0 + v, 4)) for u, v in pts_uv] if vert else [Point2D(round(bx0 + v, 4), round(by0 + u, 4)) for u, v in pts_uv]
                tot = sum(_dist(a, b) for a, b in zip(cand_w[:-1], cand_w[1:]))
                if tot >= rem_bay:
                    cand_best = cand_w
                    hi = a_try
                else:
                    lo = a_try
            if cand_best is not None and obs.is_polyline_clear(cand_best, seg.layer, w, seg.net_id, ignore_sids={sid}, touch_start=False, touch_end=False):
                best_wpts = cand_best
                break
        if best_wpts is None:
            continue

        # Block outgoing escape + serpentine on a temporary grid slice, then BFS p1 -> best_wpts[-1]
        # r_blk = 2 cells (0.20 mm) -> C2C >= 0.25 mm (> 0.092 + 0.145 = 0.237 mm!)
        occ_tmp = occ.copy()
        r_blk = 2
        for a, b in list(zip(esc[:-1], esc[1:])) + list(zip(best_wpts[:-1], best_wpts[1:])):
            ln = _dist(a, b)
            steps = max(2, int(math.ceil(ln / 0.10)))
            for st in range(steps + 1):
                t = st / steps
                cx = int(round((a.x + t * (b.x - a.x)) / GRID_MM))
                cy = int(round((a.y + t * (b.y - a.y)) / GRID_MM))
                occ_tmp[max(0, cy - r_blk):min(GRID_H, cy + r_blk + 1), max(0, cx - r_blk):min(GRID_W, cx + r_blk + 1)] = True
        # Clear goal neighborhood around best_wpts[-1] and seed around p1
        gc = (int(round(best_wpts[-1].x / GRID_MM)), int(round(best_wpts[-1].y / GRID_MM)))
        occ_tmp[max(0, gc[1] - 1):min(GRID_H, gc[1] + 2), max(0, gc[0] - 1):min(GRID_W, gc[0] + 2)] = False
        sc = (int(round(p1.x / GRID_MM)), int(round(p1.y / GRID_MM)))
        occ_tmp[max(0, sc[1] - 1):min(GRID_H, sc[1] + 2), max(0, sc[0] - 1):min(GRID_W, sc[0] + 2)] = False

        # A* on 0.10mm occ_tmp from p1 -> best_wpts[-1]
        pq = [(math.hypot(sc[0] - gc[0], sc[1] - gc[1]), 0.0, sc)]
        g_sc = {sc: 0.0}
        cf = {}
        found_g = None
        exp = 0
        dirs8 = [(1,0,1.0),(-1,0,1.0),(0,1,1.0),(0,-1,1.0),(1,1,1.4142),(1,-1,1.4142),(-1,1,1.4142),(-1,-1,1.4142)]
        while pq and exp < 18000:
            _, g, c = heapq.heappop(pq)
            if abs(c[0] - gc[0]) <= 1 and abs(c[1] - gc[1]) <= 1:
                found_g = c
                break
            if g > g_sc.get(c, 1e18) + 1e-6:
                continue
            exp += 1
            for dx, dy, dc in dirs8:
                nc = (c[0] + dx, c[1] + dy)
                if not (0 <= nc[0] < GRID_W and 0 <= nc[1] < GRID_H) or occ_tmp[nc[1], nc[0]]:
                    continue
                ng = g + dc
                if ng < g_sc.get(nc, 1e18):
                    g_sc[nc] = ng
                    cf[nc] = c
                    heapq.heappush(pq, (ng + math.hypot(nc[0] - gc[0], nc[1] - gc[1]), ng, nc))
        if found_g is None:
            continue
        rcells = [found_g]
        while rcells[-1] in cf:
            rcells.append(cf[rcells[-1]])
        # rcells goes best_wpts[-1] -> p1 directly!
        ret_pts = [best_wpts[-1]] + [Point2D(round(cx * GRID_MM, 4), round(cy * GRID_MM, 4)) for cx, cy in rcells[1:-1]] + [p1]
        full = _clean_collinear_pts([seg.start] + esc + best_wpts + ret_pts + [seg.end])
        if obs.is_polyline_clear(full, seg.layer, w, seg.net_id, ignore_sids={sid}):
            new_len = sum(_dist(a, b) for a, b in zip(full[:-1], full[1:]))
            if new_len - seg_len > 0.15:
                return _pts_to_segs(full, seg.net_id, seg.layer, w), new_len - seg_len
    return None


def measure_board_ocean_reachability(
    board: BoardModel,
    obs: DynamicObstacleIndex,
    segs_by_net: Dict[int, List[TraceSegment]],
) -> dict:
    """Exact 0.10mm flood-fill reachability audit for every DDR net to margin oceans."""
    occ = {
        "F.Cu": obs.rasterize_layer("F.Cu", 0.092),
        "B.Cu": obs.rasterize_layer("B.Cu", 0.092),
    }
    reachable = []
    caged = []
    ddr_ids = board.ddr_groups.all_ddr_net_ids
    for nid in sorted(ddr_ids):
        nm = board.ddr_groups.get(nid).name
        if nm in ("DDR_VREF", "DDR_VRN", "DDR_VRP", "DDR_DRST_B"):
            continue
        ok = False
        for s in sorted(segs_by_net.get(nid, []), key=lambda x: -x.length_mm)[:10]:
            if s.length_mm < 0.25 or s.layer not in occ:
                continue
            sid = obs.seg_obj_to_id.get(id(s))
            if sid is None:
                continue
            for frac in (0.25, 0.5, 0.75):
                pt = Point2D(s.start.x + frac * (s.end.x - s.start.x), s.start.y + frac * (s.end.y - s.start.y))
                if _find_escape_to_ocean(occ[s.layer], pt, s.layer, obs, s, sid, max_cells=2500) is not None:
                    ok = True
                    break
            if ok:
                break
        if ok:
            reachable.append(nm)
        else:
            caged.append(nm)
    return {"reachable_count": len(reachable), "caged_count": len(caged), "reachable": reachable, "caged": caged, "occ": occ}


def lengthen_branch_segments(
    board: BoardModel,
    obs: DynamicObstacleIndex,
    occ_cache: Dict[str, np.ndarray],
    segs_by_net: Dict[int, List[TraceSegment]],
    nid: int,
    eligible_seg_indices: Sequence[int],
    extra_len_mm: float,
    *,
    tol_mm: float = 0.06,
) -> float:
    remaining = extra_len_mm
    total_added = 0.0
    segs = segs_by_net[nid]
    cands = [segs[i] for i in eligible_seg_indices if i < len(segs) and segs[i].layer in ("F.Cu", "B.Cu")]
    cands.sort(key=lambda s: -s.length_mm)

    # Pass 1: accumulate clean in-place 45°-mitered accordions across ALL eligible straight segments
    for target_seg in list(cands):
        if remaining <= tol_mm:
            break
        sid = obs.seg_obj_to_id.get(id(target_seg))
        if sid is None:
            continue
        res = _splice_in_place_accordion(obs, target_seg, sid, remaining, max_amp_mm=min(10.0, max(2.5, remaining * 0.65)))
        if res is None:
            continue
        new_segs, added = res
        obs.remove_segment_id(target_seg.layer, sid)
        idx = segs.index(target_seg)
        segs[idx:idx + 1] = new_segs
        for ns in new_segs:
            obs.add_segment(ns)
        remaining -= added
        total_added += added

    # Pass 2: if still short, try 0.10mm ocean-escape 45° bay detour (update occ_cache after commit!)
    if remaining > 0.35:
        live = [s for s in cands if id(s) in obs.seg_obj_to_id and s.length_mm >= 0.60]
        for target_seg in live[:12]:
            if remaining <= 0.25:
                break
            sid = obs.seg_obj_to_id.get(id(target_seg))
            if sid is None:
                continue
            res = _try_ocean_detour_accordion(obs, occ_cache, target_seg, sid, remaining)
            if res is None:
                continue
            new_segs, added = res
            obs.remove_segment_id(target_seg.layer, sid)
            idx = segs.index(target_seg)
            segs[idx:idx + 1] = new_segs
            for ns in new_segs:
                obs.add_segment(ns)
            occ_cache[target_seg.layer] = obs.rasterize_layer(target_seg.layer, 0.092)
            remaining -= added
            total_added += added
            if remaining <= 0.25:
                break

    return total_added


def check_added_self_clearance(segs_by_net: Dict[int, List[TraceSegment]], ddr_ids: Set[int]) -> Tuple[int, float]:
    """Count non-adjacent same-net pairs < 0.140 mm (endpoints >= 0.35 mm apart)."""
    bad = 0
    min_d = 99.0
    for nid in ddr_ids:
        by_lyr: Dict[str, List[TraceSegment]] = defaultdict(list)
        for s in segs_by_net.get(nid, []):
            if s.layer in ("F.Cu", "B.Cu") and s.length_mm >= 0.01:
                by_lyr[s.layer].append(s)
        for lyr, slist in by_lyr.items():
            polys = [_seg_poly(s) for s in slist]
            tree = STRtree(polys)
            for i, si in enumerate(slist):
                for j in tree.query(polys[i].buffer(0.140)):
                    if j <= i:
                        continue
                    sj = slist[j]
                    ep_d = min(
                        _dist(si.start, sj.start), _dist(si.start, sj.end),
                        _dist(si.end, sj.start), _dist(si.end, sj.end),
                    )
                    if ep_d < 0.35:
                        continue
                    d = float(polys[i].distance(polys[j]))
                    if d < min_d:
                        min_d = d
                    if d < 0.140:
                        bad += 1
    return bad, (min_d if min_d < 90.0 else 99.0)


def write_matched_board(
    src_pcb: Path,
    src_pro: Path,
    dst_pcb: Path,
    dst_pro: Path,
    ddr_ids: Set[int],
    segs_by_net: Dict[int, List[TraceSegment]],
    vias_by_net: Dict[int, List[Via]],
) -> None:
    ast = loads_sexp(src_pcb.read_text(encoding="utf-8"))
    new_ast: SexpList = []
    for item in ast:
        if isinstance(item, list) and item:
            tag = symbol_name(item[0])
            if tag in ("segment", "via"):
                net_node = find_child(item, "net")
                if net_node and len(net_node) >= 2 and int(net_node[1]) in ddr_ids:
                    continue
        new_ast.append(item)

    idx_s = 0
    for nid in sorted(ddr_ids):
        for seg in segs_by_net.get(nid, []):
            new_ast.append(_segment_to_sexp(seg, idx_s))
            idx_s += 1
    idx_v = 0
    for nid in sorted(ddr_ids):
        for via in vias_by_net.get(nid, []):
            new_ast.append(_via_to_sexp(via, idx_v))
            idx_v += 1

    dst_pcb.parent.mkdir(parents=True, exist_ok=True)
    dst_pcb.write_text(dumps_sexp(new_ast) + "\n", encoding="utf-8")
    if src_pro.exists():
        shutil.copy2(src_pro, dst_pro)


def match_board(
    name: str,
    orig_pcb: Path,
    src_pro: Path,
    dst_pcb: Path,
    dst_pro: Path,
    topo: str,
    stackup: str,
    *,
    render: bool = True,
) -> dict:
    print(f"\n==================== MATCHING {name} ({stackup} / {topo}) ====================")
    cfg = build_preset_config(stackup, "50_100", topo)
    board = read_kicad_pcb(orig_pcb, cfg)
    dm = DelayModel(cfg)
    ps_per_mm_dm = dm.delay_ps_per_mm("F.Cu")
    ddr_ids = board.ddr_groups.all_ddr_net_ids

    segs_by_net: Dict[int, List[TraceSegment]] = defaultdict(list)
    vias_by_net: Dict[int, List[Via]] = defaultdict(list)
    for s in board.segments:
        if s.net_id in ddr_ids:
            segs_by_net[s.net_id].append(s)
    for v in board.vias:
        if v.net_id in ddr_ids:
            vias_by_net[v.net_id].append(v)

    before = evaluate_sk_table(board, dm, segs_by_net, vias_by_net)
    before_self_bad, before_self_min = check_added_self_clearance(segs_by_net, ddr_ids)
    # Width histogram (honest reporting for JLC04161H-7628!)
    w_tot = sum(s.length_mm for n in ddr_ids for s in segs_by_net[n] if s.layer in ("F.Cu", "B.Cu"))
    w_nom_se = cfg.se_width("F.Cu")
    w_nom_diff = cfg.diff_width("F.Cu")
    w_nom_len = sum(
        s.length_mm for n in ddr_ids for s in segs_by_net[n]
        if s.layer in ("F.Cu", "B.Cu") and abs(s.width_mm - (w_nom_diff if board.ddr_groups.get(n).signal_class.is_differential else w_nom_se)) <= 0.008
    )
    w_nom_pct = 0.0 if w_tot == 0 else round(100.0 * w_nom_len / w_tot, 2)
    print(
        f"BEFORE: segs={before['total_ddr_segs']} vias={before['total_ddr_vias']} "
        f"parity={before['max_parity_mm']:.4f}mm ({before['worst_parity_net']}) "
        f"self_bad={before_self_bad} nom_width={w_nom_pct:.1f}% (target SE={w_nom_se:.3f}/diff={w_nom_diff:.3f}mm)"
    )

    rem_s, rem_v = _prune_p2p_and_stubs(board, dm, segs_by_net, vias_by_net)
    print(f"Phase 1 Cleanup: removed {rem_s} duplicate/stub segs, {rem_v} orphaned vias")

    obs = DynamicObstacleIndex(board, segs_by_net, vias_by_net)
    reach = measure_board_ocean_reachability(board, obs, segs_by_net)
    occ_cache = reach.pop("occ")
    print(f"0.10mm flood-fill reachability: {reach['reachable_count']} reachable / {reach['caged_count']} caged")
    print(f"  Reachable: {reach['reachable']}")
    print(f"  Caged:     {reach['caged']}")

    ck = board.ddr_groups.clock_pairs[0]
    added_log = []

    # SK-1: CK_P/N @ U2 then U3
    mp2 = compute_branch_metrics(board, dm, segs_by_net, vias_by_net, ck.pos_net_id, "U2")
    mn2 = compute_branch_metrics(board, dm, segs_by_net, vias_by_net, ck.neg_net_id, "U2")
    d2 = mp2["ps_dm"] - mn2["ps_dm"]
    if abs(d2) > 1.0:
        sn = ck.neg_net_id if d2 > 0 else ck.pos_net_id
        ft_s = dm.compute_net_flight_time(board, sn, segs_by_net[sn], (), vias_by_net[sn])
        shared = ft_s.shared_trunk_segment_indices(["U2", "U3"]) or list(ft_s.branches["U2"].segment_indices)
        req = abs(d2) / ps_per_mm_dm
        got = lengthen_branch_segments(board, obs, occ_cache, segs_by_net, sn, shared, req)
        if got > 0.01:
            added_log.append((board.ddr_groups.get(sn).name + "@U2", round(req, 3), round(got, 3)))
        print(f"  SK-1 CK@U2 ({board.ddr_groups.get(sn).name}): req={req:.3f}mm got={got:.3f}mm")

    mp3 = compute_branch_metrics(board, dm, segs_by_net, vias_by_net, ck.pos_net_id, "U3")
    mn3 = compute_branch_metrics(board, dm, segs_by_net, vias_by_net, ck.neg_net_id, "U3")
    d3 = mp3["ps_dm"] - mn3["ps_dm"]
    if abs(d3) > 1.0:
        sn = ck.neg_net_id if d3 > 0 else ck.pos_net_id
        ft_s = dm.compute_net_flight_time(board, sn, segs_by_net[sn], (), vias_by_net[sn])
        excl = ft_s.exclusive_branch_segment_indices("U3", ["U2"]) or list(ft_s.branches["U3"].segment_indices)
        req = abs(d3) / ps_per_mm_dm
        got = lengthen_branch_segments(board, obs, occ_cache, segs_by_net, sn, excl, req)
        if got > 0.01:
            added_log.append((board.ddr_groups.get(sn).name + "@U3", round(req, 3), round(got, 3)))
        print(f"  SK-1 CK@U3 ({board.ddr_groups.get(sn).name}): req={req:.3f}mm got={got:.3f}mm")

    # SK-1 & SK-2 per BYTE0..3
    for bl_idx, bl in sorted(board.ddr_groups.byte_lanes.items()):
        dp = bl.dqs_pair
        data_ids = list(bl.dq_net_ids) + ([bl.dm_net_id] if bl.dm_net_id is not None else [])
        ck_u = 0.5 * (
            compute_branch_metrics(board, dm, segs_by_net, vias_by_net, ck.pos_net_id, bl.dram_ref)["ps_dm"]
            + compute_branch_metrics(board, dm, segs_by_net, vias_by_net, ck.neg_net_id, bl.dram_ref)["ps_dm"]
        )
        delays = [
            (compute_branch_metrics(board, dm, segs_by_net, vias_by_net, nid, bl.dram_ref)["ps_dm"], board.ddr_groups.get(nid).name)
            for nid in data_ids + [dp.pos_net_id, dp.neg_net_id]
        ]
        max_d, _ = max(delays)
        target_ps = min(max_d, ck_u - 5.0)

        # First tighten DQS intra-pair skew directly (SK-1 <= 2 ps!)
        mp = compute_branch_metrics(board, dm, segs_by_net, vias_by_net, dp.pos_net_id, bl.dram_ref)
        mn = compute_branch_metrics(board, dm, segs_by_net, vias_by_net, dp.neg_net_id, bl.dram_ref)
        if abs(mp["ps_dm"] - mn["ps_dm"]) > 0.8:
            sn = dp.neg_net_id if mp["ps_dm"] > mn["ps_dm"] else dp.pos_net_id
            ms = mn if mp["ps_dm"] > mn["ps_dm"] else mp
            req = abs(mp["ps_dm"] - mn["ps_dm"]) / ps_per_mm_dm
            got = lengthen_branch_segments(board, obs, occ_cache, segs_by_net, sn, list(ms["branch"].segment_indices), req, tol_mm=0.04)
            if got > 0.01:
                added_log.append((board.ddr_groups.get(sn).name + "_SK1", round(req, 3), round(got, 3)))
            print(f"  BYTE{bl_idx} SK-1 trim {board.ddr_groups.get(sn).name}: req={req:.3f}mm got={got:.3f}mm")

        # Also attempt matching shorter DQ/DM nets toward current DQS ref
        mp = compute_branch_metrics(board, dm, segs_by_net, vias_by_net, dp.pos_net_id, bl.dram_ref)
        mn = compute_branch_metrics(board, dm, segs_by_net, vias_by_net, dp.neg_net_id, bl.dram_ref)
        dqs_ref_now = 0.5 * (mp["ps_dm"] + mn["ps_dm"])
        for nid in data_ids:
            m = compute_branch_metrics(board, dm, segs_by_net, vias_by_net, nid, bl.dram_ref)
            dp_ps = min(target_ps, dqs_ref_now) - m["ps_dm"]
            if dp_ps > 0.5:
                req = dp_ps / ps_per_mm_dm
                got = lengthen_branch_segments(board, obs, occ_cache, segs_by_net, nid, list(m["branch"].segment_indices), req)
                if got > 0.01:
                    added_log.append((board.ddr_groups.get(nid).name, round(req, 3), round(got, 3)))
                print(f"  BYTE{bl_idx} {board.ddr_groups.get(nid).name:11s}: req={req:6.3f}mm got={got:6.3f}mm")

    # SK-3: lengthen short ACC nets (< -105 ps) toward -50 ps
    acc_ids = [
        nid for nid in sorted(board.ddr_groups.all_ddr_net_ids)
        if board.ddr_groups.get(nid).signal_class.value in ("DDR_ADDR", "DDR_CMD", "DDR_CTRL", "DDR_ACC")
    ]
    ck_u2_dm = 0.5 * (
        compute_branch_metrics(board, dm, segs_by_net, vias_by_net, ck.pos_net_id, "U2")["ps_dm"]
        + compute_branch_metrics(board, dm, segs_by_net, vias_by_net, ck.neg_net_id, "U2")["ps_dm"]
    )
    ck_u3_dm = 0.5 * (
        compute_branch_metrics(board, dm, segs_by_net, vias_by_net, ck.pos_net_id, "U3")["ps_dm"]
        + compute_branch_metrics(board, dm, segs_by_net, vias_by_net, ck.neg_net_id, "U3")["ps_dm"]
    )
    for nid in acc_ids:
        nm = board.ddr_groups.get(nid).name
        m2 = compute_branch_metrics(board, dm, segs_by_net, vias_by_net, nid, "U2")
        m3 = compute_branch_metrics(board, dm, segs_by_net, vias_by_net, nid, "U3")
        d2a = (m2["ps_dm"] - ck_u2_dm) if m2 else 0.0
        d3a = (m3["ps_dm"] - ck_u3_dm) if m3 else 0.0
        if d2a < -105.0:
            ft_a = dm.compute_net_flight_time(board, nid, segs_by_net[nid], (), vias_by_net[nid])
            excl = ft_a.exclusive_branch_segment_indices("U2", ["U3"])
            if excl:
                req = (-50.0 - d2a) / ps_per_mm_dm
                got = lengthen_branch_segments(board, obs, occ_cache, segs_by_net, nid, excl, req)
                if got > 0.01:
                    added_log.append((nm + "@U2", round(req, 3), round(got, 3)))
                print(f"  SK-3 {nm:11s}@U2: req={req:.2f}mm got={got:.2f}mm")
        if d3a < -105.0:
            ft_a = dm.compute_net_flight_time(board, nid, segs_by_net[nid], (), vias_by_net[nid])
            excl = ft_a.exclusive_branch_segment_indices("U3", ["U2"])
            if excl:
                req = (-50.0 - d3a) / ps_per_mm_dm
                got = lengthen_branch_segments(board, obs, occ_cache, segs_by_net, nid, excl, req)
                if got > 0.01:
                    added_log.append((nm + "@U3", round(req, 3), round(got, 3)))
                print(f"  SK-3 {nm:11s}@U3: req={req:.2f}mm got={got:.2f}mm")

    after = evaluate_sk_table(board, dm, segs_by_net, vias_by_net)
    after_self_bad, after_self_min = check_added_self_clearance(segs_by_net, ddr_ids)
    write_matched_board(orig_pcb, src_pro, dst_pcb, dst_pro, ddr_ids, segs_by_net, vias_by_net)

    drc = run_kicad_drc(dst_pcb, refill_zones=True, severity_all=True)
    tot_added_mm = round(sum(x[2] for x in added_log), 3)
    print(
        f"AFTER {name}: DRC err={drc.error_count} unc={drc.unconnected_count} warn={drc.warning_count} | "
        f"segs={before['total_ddr_segs']}->{after['total_ddr_segs']} vias={before['total_ddr_vias']}->{after['total_ddr_vias']} | "
        f"added=+{tot_added_mm:.3f}mm ({len(added_log)} edits) | parity={after['max_parity_mm']:.4f}mm ({after['worst_parity_net']}) | "
        f"self_bad={before_self_bad}->{after_self_bad}"
    )

    if render:
        prefix = f"v1_{name}"
        render_board_views(dst_pcb, RENDERS_DIR, prefix=prefix, zoom=4.0)
        for side in ("top", "bottom"):
            out_png = RENDERS_DIR / f"{prefix}_3d_{side}.png"
            subprocess.run(
                [
                    str(KICAD_CLI), "pcb", "render",
                    "--side", side, "--width", "1600", "--height", "1200",
                    "--background", "opaque", "--quality", "basic",
                    "--zoom", "1.15", "--output", str(out_png), str(dst_pcb),
                ],
                check=False, capture_output=True, timeout=120,
            )
        print(f"  Rendered 2D + 3D views -> {RENDERS_DIR}\\{prefix}_*.png")

    return {
        "name": name, "stackup": stackup, "topology": topo,
        "dst_pcb": str(dst_pcb), "nominal_width_pct": w_nom_pct,
        "nominal_se_mm": w_nom_se, "nominal_diff_mm": w_nom_diff,
        "removed_stub_segs": rem_s, "removed_orphan_vias": rem_v,
        "added_mm": tot_added_mm, "edits": added_log,
        "reachability": reach,
        "self_bad_before": before_self_bad, "self_bad_after": after_self_bad,
        "drc_errors": drc.error_count, "drc_unconnected": drc.unconnected_count,
        "drc_warnings": drc.warning_count, "before": before, "after": after,
    }


def main() -> None:
    RENDERS_DIR.mkdir(parents=True, exist_ok=True)
    results = {
        "multidrop": match_board(
            "multidrop",
            LEGACY_DIR / "zynq7020_ddr3_v1_multidrop_orig.kicad_pcb",
            REPO_ROOT / "examples" / "zynq7020_ddr3_routed_multidrop.kicad_pro",
            LEGACY_DIR / "zynq7020_ddr3_v1_multidrop_matched.kicad_pcb",
            LEGACY_DIR / "zynq7020_ddr3_v1_multidrop_matched.kicad_pro",
            "multidrop", "JLC04161H-3313", render=True,
        ),
        "flyby_7628": match_board(
            "flyby_7628",
            LEGACY_DIR / "zynq7020_ddr3_v1_flyby_7628_orig.kicad_pcb",
            REPO_ROOT / "examples" / "zynq7020_ddr3_routed_flyby_7628.kicad_pro",
            LEGACY_DIR / "zynq7020_ddr3_v1_flyby_7628_matched.kicad_pcb",
            LEGACY_DIR / "zynq7020_ddr3_v1_flyby_7628_matched.kicad_pro",
            "fly_by", "JLC04161H-7628", render=True,
        ),
    }
    out_json = Path(r"C:\Users\andy1\.gemini\antigravity-cli\brain\5400b43f-8c8a-4ecb-831e-52757209c762\scratch\v1_multidrop_7628_metrics.json")
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved metrics JSON -> {out_json}")


if __name__ == "__main__":
    main()
