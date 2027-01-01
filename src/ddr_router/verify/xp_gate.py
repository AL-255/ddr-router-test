"""XP Visual & Signal-Integrity Quality Gate Auditor (`G0`–`G6`).

Audits any routed KiCad 10 DDR3L PCB against strict production quality gates:
  - ``G0``: Board layout (`72.0 × 64.0 mm`, `26.0 mm` DRAM C2C), verbatim official
    KiCad 10 `.kicad_mod` footprint geometry, `0` courtyard overlaps, `71/71` HS nets.
  - ``G1``: Bend-angle purity (`0` `90°`/acute bends, `>= 99%` `135°`/`180°` octilinear).
  - ``G2``: Via discipline (`44/44` byte lanes `<= 2`, `ACC/CK/RST <= 4`, total DDR vias `<= 165`, `0` measles).
  - ``G3``: Coupled differential pairs (`CK_P/N` & `DQS0..3_P/N` matched via parity + `0.120/0.180 mm` coupling).
  - ``G4``: Controlled-impedance width (`>= 90%` open-board wirelength at nominal `0.140 / 0.120 mm`).
  - ``G5``: `0/0` KiCad 10 DRC, `>= 93%` `3W/4W/5W` compliance, solid `In1.Cu`/`In2.Cu` (0 HS traces on
    inner planes in automated runs), and `SK-1..SK-9` skew closure.
  - ``G6``: Anti-self-short integrity: copper-graph length parity (`|sum_L - graph_L| < 0.05 mm` on P2P
    nets) and same-net non-adjacent segment clearance (`>= 0.140 mm` E2E for graph hop distance `>= 3`).
"""

from __future__ import annotations

import argparse
import heapq
import json
import math
import sys
from collections import defaultdict, deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union

import networkx as nx
from shapely.geometry import LineString

from ..config.presets import build_preset_config
from ..config.schema import ByteLaneConfig, RouterConfig
from ..io.kicad_mod import find_kicad_footprint_root
from ..io.kicad_reader import read_kicad_pcb
from ..io.sexp_codec import find_all_children, find_child, loads_sexp
from ..model.board import BoardModel
from ..model.geometry import Point2D, SpatialIndex, TraceSegment
from .hs_auditor import audit_board
from .kicad_drc import DRCReport, run_kicad_drc
from .renderer import render_board_views

_OFFICIAL_MOD_PATHS = {
    "U1_CLG400": "Package_BGA.pretty/Xilinx_CLG400.kicad_mod",
    "U1_FFG900": "Package_BGA.pretty/Xilinx_FFG900_FFG901.kicad_mod",
    "DRAM": "Package_BGA.pretty/Micron_FBGA-96_7.5x13.5mm_Layout9x16_P0.8mm.kicad_mod",
    "R": "Resistor_SMD.pretty/R_0402_1005Metric.kicad_mod",
    "C": "Capacitor_SMD.pretty/C_0402_1005Metric.kicad_mod",
    "R_0201": "Resistor_SMD.pretty/R_0201_0603Metric.kicad_mod",
    "C_0201": "Capacitor_SMD.pretty/C_0201_0603Metric.kicad_mod",
}

BoardProfileName = Literal["zynq7020_2x_ddr3", "kintex7_4x_ddr3"]


@dataclass(frozen=True)
class XPGateThresholds:
    """Configurable pass/fail thresholds for XP Visual & SI quality gates."""

    profile_name: str = "zynq7020_2x_ddr3"
    expected_board_w_mm: Optional[float] = 72.0
    expected_board_h_mm: Optional[float] = 64.0
    expected_u1_xy_rot: Optional[Tuple[float, float, float]] = (35.8, 46.8, 270.0)
    expected_u2_xy_rot: Optional[Tuple[float, float, float]] = (22.8, 19.2, 180.0)
    expected_u3_xy_rot: Optional[Tuple[float, float, float]] = (48.8, 19.2, 180.0)
    expected_extra_xy_rot: Tuple[Tuple[str, Tuple[float, float, float]], ...] = ()
    expected_dram_refs: Tuple[str, ...] = ("U2", "U3")
    expected_u1_mod_key: str = "U1_CLG400"
    expected_dram_c2c_mm: Optional[float] = 26.0
    enforce_dram_collinear_y_mm: Optional[float] = 0.010
    expected_hs_net_count: Optional[int] = 71
    expected_diff_pair_count: Optional[int] = 5
    verify_official_kicad_mods: bool = True

    min_obtuse_bend_pct: float = 99.0
    max_90_deg_bends: int = 0
    max_acute_bends: int = 0

    max_byte_lane_vias: int = 2
    max_acc_ck_vias: int = 4
    max_total_ddr_vias: int = 165
    measles_via_threshold: int = 6

    min_diff_coupled_pct: float = 80.0
    min_diff_width_ok_pct: float = 90.0
    diff_gap_tolerance_mm: float = 0.050

    min_open_nominal_width_pct: float = 90.0
    min_3w_spacing_pct: float = 93.0
    forbid_inner_plane_hs_traces: bool = True

    max_p2p_length_parity_delta_mm: float = 0.050
    min_same_net_non_adj_clearance_mm: float = 0.140
    same_net_min_geodesic_mm: float = 0.600


def thresholds_for_profile(
    profile: BoardProfileName,
    *,
    forbid_inner_plane_hs_traces: bool = True,
) -> XPGateThresholds:
    """Return calibrated XP quality gate thresholds for Profile 1 or Profile 2."""
    if profile == "kintex7_4x_ddr3":
        return XPGateThresholds(
            profile_name="kintex7_4x_ddr3",
            expected_board_w_mm=108.0,
            expected_board_h_mm=80.0,
            expected_u1_xy_rot=(49.5, 58.0, 180.0),
            expected_u2_xy_rot=(20.4, 21.6, 180.0),
            expected_u3_xy_rot=(42.8, 21.6, 180.0),
            expected_extra_xy_rot=(
                ("U4", (65.2, 21.6, 180.0)),
                ("U5", (87.6, 21.6, 180.0)),
            ),
            expected_dram_refs=("U2", "U3", "U4", "U5"),
            expected_u1_mod_key="U1_FFG900",
            expected_dram_c2c_mm=22.4,
            enforce_dram_collinear_y_mm=0.010,
            expected_hs_net_count=115,
            expected_diff_pair_count=9,
            max_byte_lane_vias=2,
            max_acc_ck_vias=4,
            max_total_ddr_vias=310,
            forbid_inner_plane_hs_traces=forbid_inner_plane_hs_traces,
        )
    return XPGateThresholds(
        profile_name="zynq7020_2x_ddr3",
        forbid_inner_plane_hs_traces=forbid_inner_plane_hs_traces,
    )


def detect_board_profile(raw_ast: Sequence[Any]) -> BoardProfileName:
    """Auto-detect Profile 1 (`zynq7020_2x_ddr3`) vs Profile 2 (`kintex7_4x_ddr3`) from a PCB AST."""
    refs: set[str] = set()
    u1_lib = ""
    u1_pad_count = 0
    for fp_node in find_all_children(raw_ast, "footprint"):
        lib_id = str(fp_node[1]) if len(fp_node) >= 2 else ""
        ref = ""
        for prop in find_all_children(fp_node, "property"):
            if len(prop) >= 3 and str(prop[1]) == "Reference":
                ref = str(prop[2])
                break
        if ref:
            refs.add(ref)
        if ref == "U1":
            u1_lib = lib_id
            u1_pad_count = len(find_all_children(fp_node, "pad"))

    has_high_dq = False
    for net_node in find_all_children(raw_ast, "net"):
        if len(net_node) >= 3:
            nname = str(net_node[2])
            if nname.startswith(("DDR_DQ32", "DDR_DQ63", "DDR_DQS4_", "DDR_DQS7_")):
                has_high_dq = True
                break

    if (
        ("U4" in refs and "U5" in refs)
        or "FFG900" in u1_lib.upper()
        or u1_pad_count >= 800
        or has_high_dq
    ):
        return "kintex7_4x_ddr3"
    return "zynq7020_2x_ddr3"


def build_profile_config(
    profile: BoardProfileName,
    stackup: Literal["JLC04161H-3313", "JLC06161H-3313", "JLC08161H-3313"] = "JLC04161H-3313",
    topology: Literal["fly_by", "t_topology", "daisy_chain", "star", "multidrop"] = "fly_by",
) -> RouterConfig:
    """Build a RouterConfig matching the detected board profile (`2×` or `4×` inline DDR3L)."""
    cfg = build_preset_config(stackup, "50_100", topology)
    if profile == "kintex7_4x_ddr3":
        cfg.project_name = f"kintex7_4x_ddr3l_{stackup.lower()}_{topology}"
        cfg.topology.addr_cmd_ctrl_clock.dram_order = ["U2", "U3", "U4", "U5"]
        dq_patterns = [
            r"^DDR_DQ[0-7]$",
            r"^DDR_DQ(8|9|1[0-5])$",
            r"^DDR_DQ(1[6-9]|2[0-3])$",
            r"^DDR_DQ(2[4-9]|3[0-1])$",
            r"^DDR_DQ(3[2-9])$",
            r"^DDR_DQ(4[0-7])$",
            r"^DDR_DQ(4[8-9]|5[0-5])$",
            r"^DDR_DQ(5[6-9]|6[0-3])$",
        ]
        drams = ["U2", "U2", "U3", "U3", "U4", "U4", "U5", "U5"]
        cfg.net_groups.byte_lanes = [
            ByteLaneConfig(
                id=i,
                dram=drams[i],
                dqs_p=f"DDR_DQS{i}_P",
                dqs_n=f"DDR_DQS{i}_N",
                dm=f"DDR_DM{i}",
                dq_pattern=dq_patterns[i],
            )
            for i in range(8)
        ]
    return cfg


@dataclass
class XPGateReport:
    """Structured report covering Gates G0 through G6."""

    pcb_path: str
    topology: str
    stackup: str
    overall_passed: bool
    profile: str = "zynq7020_2x_ddr3"
    gates: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    rendered_views: Dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)


def _pt_key(pt: Point2D, snap_mm: float = 0.005) -> Tuple[int, int]:
    return (int(round(pt.x / snap_mm)), int(round(pt.y / snap_mm)))


def _parse_official_mod_pads(mod_path: Path) -> Dict[str, Dict[str, Tuple[float, float]]]:
    ast = loads_sexp(mod_path.read_text(encoding="utf-8"))
    pads: Dict[str, Dict[str, Tuple[float, float]]] = {}
    for p in find_all_children(ast, "pad"):
        num = str(p[1])
        at = find_child(p, "at")
        sz = find_child(p, "size")
        if at and sz and len(at) >= 3 and len(sz) >= 3:
            pads[num] = {
                "at": (round(float(at[1]), 4), round(float(at[2]), 4)),
                "size": (round(float(sz[1]), 4), round(float(sz[2]), 4)),
            }
    return pads


def audit_bend_purity(
    board: BoardModel,
    thresholds: XPGateThresholds,
) -> Tuple[Dict[str, Any], List[Tuple[str, str, float]]]:
    """Evaluate Gate G1 (bend-angle purity) and collect inner-plane HS segments."""
    ddr_ids = board.ddr_groups.all_ddr_net_ids
    pin_keys_by_nl: Dict[Tuple[int, str], set[Tuple[int, int]]] = defaultdict(set)

    for v in board.vias:
        if v.net_id in ddr_ids:
            for lyr in ("F.Cu", "B.Cu"):
                pin_keys_by_nl[(v.net_id, lyr)].add(_pt_key(v.pos))
    for fp in board.footprints.values():
        for p in fp.pads:
            if p.net_id in ddr_ids:
                for lyr in ("F.Cu", "B.Cu"):
                    if lyr in p.layers or "*.Cu" in p.layers:
                        pin_keys_by_nl[(p.net_id, lyr)].add(_pt_key(p.pos))

    adj: Dict[Tuple[int, str], Dict[Tuple[int, int], List[Tuple[float, float]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    total_ddr_segs = 0
    non_oct_segs = 0
    inner_plane_segs: List[Tuple[str, str, float]] = []

    for seg in board.segments:
        if seg.net_id not in ddr_ids or seg.length_mm < 1e-4:
            continue
        if seg.layer in ("In1.Cu", "In2.Cu"):
            inner_plane_segs.append(
                (board.ddr_groups.get(seg.net_id).name, seg.layer, round(seg.length_mm, 4))
            )
            continue
        total_ddr_segs += 1
        dx = seg.end.x - seg.start.x
        dy = seg.end.y - seg.start.y
        ang_mod = math.degrees(math.atan2(dy, dx)) % 45.0
        if min(ang_mod, 45.0 - ang_mod) > 1.5 and seg.length_mm > 0.05:
            non_oct_segs += 1
        k0 = _pt_key(seg.start)
        k1 = _pt_key(seg.end)
        adj[(seg.net_id, seg.layer)][k0].append((dx, dy))
        adj[(seg.net_id, seg.layer)][k1].append((-dx, -dy))

    total_bends = 0
    obtuse_bends = 0
    right_90_bends = 0
    acute_bends = 0
    bad_samples: List[str] = []

    for (nid, lyr), vmap in adj.items():
        pin_keys = pin_keys_by_nl[(nid, lyr)]
        nname = board.ddr_groups.get(nid).name
        for vkey, vecs in vmap.items():
            if len(vecs) != 2 or vkey in pin_keys:
                continue
            (vx1, vy1), (vx2, vy2) = vecs
            l1 = math.hypot(vx1, vy1)
            l2 = math.hypot(vx2, vy2)
            if l1 < 1e-4 or l2 < 1e-4:
                continue
            cos_t = max(-1.0, min(1.0, (vx1 * vx2 + vy1 * vy2) / (l1 * l2)))
            theta = math.degrees(math.acos(cos_t))
            total_bends += 1
            if theta >= 134.0:
                obtuse_bends += 1
            elif theta >= 88.0:
                right_90_bends += 1
                if len(bad_samples) < 12:
                    bad_samples.append(
                        f"{nname}@{lyr} ({vkey[0]*0.005:.2f},{vkey[1]*0.005:.2f})={theta:.1f}deg"
                    )
            else:
                acute_bends += 1
                if len(bad_samples) < 12:
                    bad_samples.append(
                        f"{nname}@{lyr} ({vkey[0]*0.005:.2f},{vkey[1]*0.005:.2f})={theta:.1f}deg"
                    )

    obtuse_pct = 100.0 if total_bends == 0 else round(100.0 * obtuse_bends / total_bends, 2)
    passed = (
        right_90_bends <= thresholds.max_90_deg_bends
        and acute_bends <= thresholds.max_acute_bends
        and obtuse_pct >= thresholds.min_obtuse_bend_pct
    )
    gate1 = {
        "passed": passed,
        "total_ddr_segs": total_ddr_segs,
        "non_octilinear_segs": non_oct_segs,
        "total_bends": total_bends,
        "obtuse_135_180_pct": obtuse_pct,
        "right_90_bends": right_90_bends,
        "acute_bends": acute_bends,
        "bad_bend_samples": bad_samples,
    }
    return gate1, inner_plane_segs


def check_copper_graph_length_parity(
    board: BoardModel,
    config: RouterConfig,
    *,
    max_delta_mm: float = 0.050,
    snap_mm: float = 0.010,
) -> Dict[str, Any]:
    """Compare raw copper length ``sum_L`` vs true shortest-path ``graph_L`` on 2-pin P2P DDR nets.

    Builds an exact endpoint-snapped copper graph (without coarse via-radius shortcutting
    of nearby chamfer corners) and injects ``0.0 mm`` shortcut edges wherever non-adjacent
    same-net segments touch or overlap (``<= 0.005 mm``). Any net with
    ``|sum_L - graph_L| >= max_delta_mm`` indicates a short-circuited meander loop,
    duplicate overlapping trace, or dangling/backtrack stub.
    """
    src_ref = config.topology.addr_cmd_ctrl_clock.source_ref
    sig_layers = set(config.stackup.signal_layers)
    checked = 0
    violations: List[Dict[str, Any]] = []
    max_delta_seen = 0.0

    def _q(lyr: str, pt: Point2D) -> Tuple[str, int, int]:
        return (lyr, int(round(pt.x / snap_mm)), int(round(pt.y / snap_mm)))

    for bl in sorted(board.ddr_groups.byte_lanes.values(), key=lambda x: x.lane_id):
        for nid in bl.all_net_ids:
            spec = board.ddr_groups.get(nid)
            segs = [
                s
                for s in board.get_segments_by_net(nid)
                if s.layer in sig_layers and s.length_mm >= 1e-4
            ]
            if not segs:
                continue
            sum_len = sum(s.length_mm for s in segs)

            g: nx.Graph = nx.Graph()
            nodes_by_layer: Dict[str, Dict[Tuple[str, int, int], Point2D]] = defaultdict(dict)
            segs_by_layer: Dict[str, List[TraceSegment]] = defaultdict(list)

            for s in segs:
                u = _q(s.layer, s.start)
                v = _q(s.layer, s.end)
                nodes_by_layer[s.layer][u] = s.start
                nodes_by_layer[s.layer][v] = s.end
                segs_by_layer[s.layer].append(s)
                if u != v:
                    if g.has_edge(u, v):
                        if s.length_mm < g[u][v]["length_mm"]:
                            g[u][v]["length_mm"] = s.length_mm
                    else:
                        g.add_edge(u, v, length_mm=s.length_mm)

            # Build fast per-layer geodesic lookup to distinguish real self-shorts from tiny corner chamfers
            for lyr, lsegs in segs_by_layer.items():
                if len(lsegs) < 2:
                    continue
                ladj: Dict[Tuple[str, int, int], List[Tuple[Tuple[str, int, int], float]]] = defaultdict(list)
                lends: List[Tuple[Tuple[str, int, int], Tuple[str, int, int]]] = []
                for s in lsegs:
                    su = _q(lyr, s.start)
                    sv = _q(lyr, s.end)
                    lends.append((su, sv))
                    if su != sv:
                        ladj[su].append((sv, s.length_mm))
                        ladj[sv].append((su, s.length_mm))

                def _lgeo(i: int, j: int, cutoff: float = 0.55) -> float:
                    st = lends[i]
                    tg = set(lends[j])
                    if st[0] in tg or st[1] in tg:
                        return 0.0
                    dm: Dict[Tuple[str, int, int], float] = {st[0]: 0.0, st[1]: 0.0}
                    pq: List[Tuple[float, Tuple[str, int, int]]] = [(0.0, st[0]), (0.0, st[1])]
                    while pq:
                        d, u = heapq.heappop(pq)
                        if d > cutoff:
                            return 999.0
                        if d > dm.get(u, 999.0) + 1e-9:
                            continue
                        if u in tg:
                            return d
                        for nb, w in ladj.get(u, ()):
                            nd = d + w
                            if nd < dm.get(nb, 999.0) and nd <= cutoff:
                                dm[nb] = nd
                                heapq.heappush(pq, (nd, nb))
                    return 999.0

                sidx = SpatialIndex()
                polys = [s.to_copper_polygon() for s in lsegs]
                lines = [LineString([(s.start.x, s.start.y), (s.end.x, s.end.y)]) for s in lsegs]
                for idx, s in enumerate(lsegs):
                    sidx.add_geometry(
                        layer=lyr,
                        net_id=idx,
                        kind="segment",
                        geometry=polys[idx],
                        width_mm=s.width_mm,
                    )
                for i, si in enumerate(lsegs):
                    for item, dist in sidx.query_nearby(lyr, polys[i], 0.01):
                        j = item.net_id
                        if j <= i or dist > 0.005:
                            continue
                        sj = lsegs[j]
                        if (
                            si.start.distance_to(sj.start) <= 0.025
                            or si.start.distance_to(sj.end) <= 0.025
                            or si.end.distance_to(sj.start) <= 0.025
                            or si.end.distance_to(sj.end) <= 0.025
                        ):
                            continue
                        geo = _lgeo(i, j, cutoff=0.50)
                        center_touch = lines[i].distance(lines[j]) <= 0.005
                        if geo < 0.45 and not center_touch:
                            continue
                        # Connect closest endpoints with a 0-length short-circuit edge
                        best_pair = min(
                            (
                                (p1.distance_to(p2), _q(lyr, p1), _q(lyr, p2))
                                for p1 in (si.start, si.end)
                                for p2 in (sj.start, sj.end)
                            ),
                            key=lambda x: x[0],
                        )
                        g.add_edge(best_pair[1], best_pair[2], length_mm=0.0)

            # Attach vias strictly to exact endpoints (or single closest endpoint per layer)
            for vidx, via in enumerate(board.vias):
                if via.net_id != nid:
                    continue
                vnode = ("VIA", vidx, 0)
                v_layers = (
                    sig_layers
                    if "*.Cu" in via.layers
                    else (set(via.layers) & sig_layers)
                )
                for lyr in v_layers:
                    lmap = nodes_by_layer.get(lyr)
                    if not lmap:
                        continue
                    exact = [n for n, pt in lmap.items() if pt.distance_to(via.pos) <= 0.030]
                    if exact:
                        for n in exact:
                            g.add_edge(vnode, n, length_mm=0.0)
                    else:
                        best_n = None
                        best_d = via.pad_mm * 0.5 + 0.06
                        for n, pt in lmap.items():
                            d = pt.distance_to(via.pos)
                            if d <= best_d:
                                best_d = d
                                best_n = n
                        if best_n is not None:
                            g.add_edge(vnode, best_n, length_mm=0.0)

            # Attach source and destination pads strictly
            ref_nodes: Dict[str, List[Any]] = defaultdict(list)
            for ref in (src_ref, bl.dram_ref):
                fp = board.footprints.get(ref)
                if fp is None:
                    continue
                for pidx, pad in enumerate(fp.pads):
                    if pad.net_id != nid:
                        continue
                    pnode = ("PAD", ref, pidx)
                    p_layers = (
                        sig_layers
                        if "*.Cu" in pad.layers
                        else (set(pad.layers) & sig_layers)
                    )
                    attached = False
                    for lyr in p_layers:
                        lmap = nodes_by_layer.get(lyr)
                        if not lmap:
                            continue
                        exact = [n for n, pt in lmap.items() if pt.distance_to(pad.pos) <= 0.030]
                        if exact:
                            for n in exact:
                                g.add_edge(pnode, n, length_mm=0.0)
                            attached = True
                        else:
                            best_n = None
                            best_d = max(pad.size_mm) * 0.5 + 0.08
                            for n, pt in lmap.items():
                                d = pt.distance_to(pad.pos)
                                if d <= best_d:
                                    best_d = d
                                    best_n = n
                            if best_n is not None:
                                g.add_edge(pnode, best_n, length_mm=0.0)
                                attached = True
                    if attached:
                        ref_nodes[ref].append(pnode)

            src_nodes = ref_nodes.get(src_ref, [])
            dst_nodes = ref_nodes.get(bl.dram_ref, [])
            if not src_nodes or not dst_nodes:
                violations.append(
                    {
                        "net": spec.name,
                        "sum_l_mm": round(sum_len, 4),
                        "graph_l_mm": None,
                        "delta_mm": None,
                        "reason": "missing_pad_attachment",
                    }
                )
                continue

            best_len: Optional[float] = None
            for sn in src_nodes:
                for dn in dst_nodes:
                    try:
                        dlen = float(nx.shortest_path_length(g, sn, dn, weight="length_mm"))
                    except nx.NetworkXNoPath:
                        continue
                    if best_len is None or dlen < best_len:
                        best_len = dlen

            if best_len is None:
                violations.append(
                    {
                        "net": spec.name,
                        "sum_l_mm": round(sum_len, 4),
                        "graph_l_mm": None,
                        "delta_mm": None,
                        "reason": "disconnected_in_copper_graph",
                    }
                )
                continue

            delta = abs(sum_len - best_len)
            checked += 1
            if delta > max_delta_seen:
                max_delta_seen = delta
            if delta >= max_delta_mm - 1e-6:
                violations.append(
                    {
                        "net": spec.name,
                        "sum_l_mm": round(sum_len, 4),
                        "graph_l_mm": round(best_len, 4),
                        "delta_mm": round(delta, 4),
                        "reason": "meander_self_short_or_dangling_stub",
                    }
                )

    return {
        "passed": len(violations) == 0,
        "p2p_nets_checked": checked,
        "max_delta_mm": round(max_delta_seen, 4),
        "limit_mm": max_delta_mm,
        "violations": violations,
    }


def check_same_net_self_shorts(
    board: BoardModel,
    config: RouterConfig,
    *,
    min_clearance_mm: float = 0.140,
    min_geodesic_mm: float = 0.600,
    snap_mm: float = 0.015,
) -> Dict[str, Any]:
    """Detect same-net non-adjacent segment overlaps/pinches (``< min_clearance_mm`` E2E).

    Uses geodesic copper-path distance along each ``(net, layer)`` graph so normal
    adjacent corners and short monotonic chamfered S-jogs are never false-positived,
    while folded-back meander fingers, hairpins, or non-adjacent copper overlaps
    violating ``min_clearance_mm`` are caught immediately.
    """
    ddr_ids = board.ddr_groups.all_ddr_net_ids
    sig_layers = set(config.stackup.signal_layers)

    segs_by_nl: Dict[Tuple[int, str], List[TraceSegment]] = defaultdict(list)
    for seg in board.segments:
        if seg.net_id in ddr_ids and seg.layer in sig_layers and seg.length_mm >= 1e-4:
            segs_by_nl[(seg.net_id, seg.layer)].append(seg)

    violations: List[Dict[str, Any]] = []
    min_clr_seen: Optional[float] = None
    pairs_checked = 0

    def _qpt(pt: Point2D) -> Tuple[int, int]:
        return (int(round(pt.x / snap_mm)), int(round(pt.y / snap_mm)))

    for (nid, lyr), segs in sorted(segs_by_nl.items()):
        n = len(segs)
        if n < 2:
            continue
        spec = board.ddr_groups.get(nid)

        # Build weighted endpoint graph for geodesic path queries
        adj: Dict[Tuple[int, int], List[Tuple[Tuple[int, int], float]]] = defaultdict(list)
        end_keys: List[Tuple[Tuple[int, int], Tuple[int, int]]] = []
        for s in segs:
            u = _qpt(s.start)
            v = _qpt(s.end)
            end_keys.append((u, v))
            if u != v:
                adj[u].append((v, s.length_mm))
                adj[v].append((u, s.length_mm))

        def _geodesic_between(i: int, j: int, cutoff: float = 2.5) -> float:
            starts = end_keys[i]
            targets = set(end_keys[j])
            if starts[0] in targets or starts[1] in targets:
                return 0.0
            dist_map: Dict[Tuple[int, int], float] = {starts[0]: 0.0, starts[1]: 0.0}
            pq: List[Tuple[float, Tuple[int, int]]] = [(0.0, starts[0]), (0.0, starts[1])]
            while pq:
                d, u = heapq.heappop(pq)
                if d > cutoff:
                    return 999.0
                if d > dist_map.get(u, 999.0) + 1e-9:
                    continue
                if u in targets:
                    return d
                for nb, w in adj.get(u, ()):
                    nd = d + w
                    if nd < dist_map.get(nb, 999.0) and nd <= cutoff:
                        dist_map[nb] = nd
                        heapq.heappush(pq, (nd, nb))
            return 999.0

        sidx = SpatialIndex()
        polys = [s.to_copper_polygon() for s in segs]
        lines = [LineString([(s.start.x, s.start.y), (s.end.x, s.end.y)]) for s in segs]
        for idx, s in enumerate(segs):
            sidx.add_geometry(
                layer=lyr,
                net_id=idx,
                kind="segment",
                geometry=polys[idx],
                width_mm=s.width_mm,
            )

        for i in range(n):
            si = segs[i]
            hits = sidx.query_nearby(lyr, polys[i], min_clearance_mm + 0.05)
            for item, dist in hits:
                j = item.net_id
                if j <= i:
                    continue
                sj = segs[j]
                # Skip directly adjacent segments sharing an endpoint
                euc_end = min(
                    si.start.distance_to(sj.start),
                    si.start.distance_to(sj.end),
                    si.end.distance_to(sj.start),
                    si.end.distance_to(sj.end),
                )
                if euc_end <= snap_mm * 1.8:
                    continue

                geo = _geodesic_between(i, j, cutoff=max(min_geodesic_mm * 2.5, 2.0))
                center_overlap = lines[i].distance(lines[j]) <= 0.005
                is_far_fold = geo >= min_geodesic_mm
                is_hairpin = geo > 2.2 * (euc_end + 0.05)
                if not (center_overlap or is_far_fold or is_hairpin):
                    continue

                pairs_checked += 1
                if min_clr_seen is None or dist < min_clr_seen:
                    min_clr_seen = dist
                if dist + 1e-4 < min_clearance_mm:
                    violations.append(
                        {
                            "net": spec.name,
                            "layer": lyr,
                            "actual_mm": round(dist, 4),
                            "required_mm": min_clearance_mm,
                            "geodesic_mm": round(geo, 3) if geo < 900.0 else None,
                            "seg_a": (
                                round(si.start.x, 3),
                                round(si.start.y, 3),
                                round(si.end.x, 3),
                                round(si.end.y, 3),
                            ),
                            "seg_b": (
                                round(sj.start.x, 3),
                                round(sj.start.y, 3),
                                round(sj.end.x, 3),
                                round(sj.end.y, 3),
                            ),
                        }
                    )

    by_net: Dict[str, int] = defaultdict(int)
    for v in violations:
        by_net[f"{v['net']}({v['layer']})"] += 1

    return {
        "passed": len(violations) == 0,
        "pairs_checked": pairs_checked,
        "min_clearance_mm": round(min_clr_seen, 4) if min_clr_seen is not None else None,
        "limit_mm": min_clearance_mm,
        "violation_count": len(violations),
        "violations_by_net": dict(sorted(by_net.items())),
        "violations_sample": violations[:12],
    }


def evaluate_xp_gates(
    pcb_path: Union[str, Path],
    *,
    topology: Literal["fly_by", "t_topology", "daisy_chain", "star", "multidrop"] = "fly_by",
    stackup: Literal["JLC04161H-3313", "JLC06161H-3313", "JLC08161H-3313"] = "JLC04161H-3313",
    profile: Literal["auto", "zynq7020_2x_ddr3", "kintex7_4x_ddr3"] = "auto",
    config: Optional[RouterConfig] = None,
    thresholds: Optional[XPGateThresholds] = None,
    run_drc: bool = True,
    drc_output_json: Optional[Union[str, Path]] = None,
    render_dir: Optional[Union[str, Path]] = None,
    render_prefix: str = "xp_gate",
    kicad_cli: Optional[Union[str, Path]] = None,
) -> XPGateReport:
    """Run all XP Visual & SI quality gates (`G0`–`G6`) on a KiCad 10 `.kicad_pcb`."""
    pcb = Path(pcb_path)
    raw_ast = loads_sexp(pcb.read_text(encoding="utf-8"))
    detected_profile: BoardProfileName = (
        detect_board_profile(raw_ast) if profile == "auto" else profile
    )
    cfg = (
        config
        if config is not None
        else build_profile_config(detected_profile, stackup, topology)
    )
    th = (
        thresholds
        if thresholds is not None
        else thresholds_for_profile(detected_profile)
    )

    board = read_kicad_pcb(pcb, cfg)
    ddr_ids = board.ddr_groups.all_ddr_net_ids

    # ------------------------------------------------------------------
    # G0: Layout, Official Footprints, Courtyards, HS Netlist
    # ------------------------------------------------------------------
    fp_ast_by_ref: Dict[str, Any] = {}
    for fp_node in find_all_children(raw_ast, "footprint"):
        ref = ""
        for prop in find_all_children(fp_node, "property"):
            if len(prop) >= 3 and str(prop[1]) == "Reference":
                ref = str(prop[2])
                break
        if ref:
            fp_ast_by_ref[ref] = fp_node

    bounds = [round(x, 3) for x in board.outline.bounds] if board.outline else None
    bw = round(bounds[2] - bounds[0], 3) if bounds else None
    bh = round(bounds[3] - bounds[1], 3) if bounds else None
    layout_issues: List[str] = []
    if th.expected_board_w_mm is not None and bw != th.expected_board_w_mm:
        layout_issues.append(f"board_w={bw} != {th.expected_board_w_mm}")
    if th.expected_board_h_mm is not None and bh != th.expected_board_h_mm:
        layout_issues.append(f"board_h={bh} != {th.expected_board_h_mm}")

    pose_checks: List[Tuple[str, Optional[Tuple[float, float, float]]]] = [
        ("U1", th.expected_u1_xy_rot),
        ("U2", th.expected_u2_xy_rot),
        ("U3", th.expected_u3_xy_rot),
    ] + list(th.expected_extra_xy_rot)

    for ref, exp in pose_checks:
        if exp is None:
            continue
        fp = board.footprints.get(ref)
        if fp is None:
            layout_issues.append(f"Missing {ref}")
            continue
        ex, ey, er = exp
        if abs(fp.pos.x - ex) > 0.05 or abs(fp.pos.y - ey) > 0.05 or abs(fp.rotation_deg - er) > 0.1:
            layout_issues.append(
                f"{ref} at ({fp.pos.x},{fp.pos.y},{fp.rotation_deg}) != ({ex},{ey},{er})"
            )

    present_drams = [r for r in th.expected_dram_refs if r in board.footprints]
    dram_c2c_list: List[float] = []
    for k in range(len(present_drams) - 1):
        d_prev = board.footprints[present_drams[k]].pos
        d_next = board.footprints[present_drams[k + 1]].pos
        pitch = round(d_prev.distance_to(d_next), 3)
        dram_c2c_list.append(pitch)
        if th.expected_dram_c2c_mm is not None and abs(pitch - th.expected_dram_c2c_mm) > 0.05:
            layout_issues.append(
                f"DRAM C2C {present_drams[k]}-{present_drams[k + 1]}={pitch} != {th.expected_dram_c2c_mm}"
            )

    dram_y_spread_mm: Optional[float] = None
    if len(present_drams) >= 2:
        ys = [board.footprints[r].pos.y for r in present_drams]
        dram_y_spread_mm = round(max(ys) - min(ys), 4)
        if (
            th.enforce_dram_collinear_y_mm is not None
            and dram_y_spread_mm >= th.enforce_dram_collinear_y_mm
        ):
            layout_issues.append(
                f"DRAM Y spread={dram_y_spread_mm} >= {th.enforce_dram_collinear_y_mm} mm"
            )

    dram_c2c = dram_c2c_list[0] if dram_c2c_list else None

    fp_mismatches: List[str] = []
    missing_models: List[str] = []
    official_pads: Dict[str, Dict[str, Dict[str, Tuple[float, float]]]] = {}
    if th.verify_official_kicad_mods:
        try:
            root = find_kicad_footprint_root()
        except FileNotFoundError:
            fp_mismatches.append("KiCad footprint library unavailable")
        else:
            for k, rel_path in _OFFICIAL_MOD_PATHS.items():
                if (root / rel_path).is_file():
                    official_pads[k] = _parse_official_mod_pads(root / rel_path)

    dram_ref_set = set(th.expected_dram_refs)
    for ref, fp in sorted(board.footprints.items()):
        fp_node = fp_ast_by_ref.get(ref)
        if th.verify_official_kicad_mods and fp_node is not None and not find_all_children(fp_node, "model"):
            missing_models.append(ref)
        off_key = (
            th.expected_u1_mod_key
            if ref == "U1"
            else ("DRAM" if ref in dram_ref_set else ("R" if ref.startswith("R") else ("C" if ref.startswith("C") else None)))
        )
        if off_key in ("R", "C") and fp.library_id.endswith(f"{off_key}_0201_0603Metric"):
            off_key += "_0201"
        if th.verify_official_kicad_mods and official_pads and off_key and off_key not in official_pads:
            fp_mismatches.append(f"{ref}: missing {_OFFICIAL_MOD_PATHS.get(off_key, off_key)}")
        if off_key not in official_pads:
            continue
        opads = official_pads[off_key]
        if len(fp.pads) != len(opads):
            fp_mismatches.append(f"{ref}: {len(fp.pads)} != {len(opads)}")
            continue
        for p in fp.pads:
            op = opads.get(p.number)
            if op is None:
                fp_mismatches.append(f"{ref}.{p.number}: unknown pad")
                break
            if fp.layer == "B.Cu":
                pos_ok = (
                    (abs(p.local_pos.x - op["at"][0]) <= 1e-3 and abs(p.local_pos.y + op["at"][1]) <= 1e-3)
                    or (abs(p.local_pos.x + op["at"][0]) <= 1e-3 and abs(p.local_pos.y - op["at"][1]) <= 1e-3)
                )
            else:
                pos_ok = abs(p.local_pos.x - op["at"][0]) <= 1e-3 and abs(p.local_pos.y - op["at"][1]) <= 1e-3
            if not pos_ok or abs(p.size_mm[0] - op["size"][0]) > 1e-3 or abs(p.size_mm[1] - op["size"][1]) > 1e-3:
                fp_mismatches.append(f"{ref}.{p.number}: pad geometry mismatch")
                break

    crtyd_overlaps: List[Tuple[str, str, str, float]] = []
    refs = sorted(board.footprints.keys())
    for i in range(len(refs)):
        f1 = board.footprints[refs[i]]
        if f1.courtyard is None:
            continue
        for j in range(i + 1, len(refs)):
            f2 = board.footprints[refs[j]]
            if f2.courtyard is None or f1.layer != f2.layer:
                continue
            inter = f1.courtyard.intersection(f2.courtyard)
            if inter.area > 0.01:
                crtyd_overlaps.append((refs[i], refs[j], f1.layer, round(inter.area, 3)))

    hs_count_ok = (
        th.expected_hs_net_count is None or len(ddr_ids) == th.expected_hs_net_count
    )
    gate0 = {
        "passed": (
            not layout_issues
            and not fp_mismatches
            and not crtyd_overlaps
            and hs_count_ok
        ),
        "profile": detected_profile,
        "board_dims_mm": [bw, bh],
        "dram_refs": present_drams,
        "dram_c2c_mm": dram_c2c,
        "dram_c2c_all_mm": dram_c2c_list,
        "dram_y_spread_mm": dram_y_spread_mm,
        "footprint_count": len(board.footprints),
        "ddr_hs_nets": len(ddr_ids),
        "layout_issues": layout_issues,
        "footprint_mismatches": fp_mismatches,
        "missing_3d_models": missing_models,
        "courtyard_overlaps": crtyd_overlaps,
    }

    # ------------------------------------------------------------------
    # G1: Bend-Angle Purity
    # ------------------------------------------------------------------
    gate1, inner_plane_segs = audit_bend_purity(board, th)

    # ------------------------------------------------------------------
    # G2: Via Discipline
    # ------------------------------------------------------------------
    via_by_net: Dict[int, int] = {nid: 0 for nid in ddr_ids}
    for v in board.vias:
        if v.net_id in via_by_net:
            via_by_net[v.net_id] += 1
    total_ddr_vias = sum(via_by_net.values())
    byte_over: Dict[str, int] = {}
    acc_over: Dict[str, int] = {}
    measles: Dict[str, int] = {}
    for nid, cnt in sorted(via_by_net.items()):
        spec = board.ddr_groups.get(nid)
        if spec.signal_class.value in ("DDR_DQ", "DDR_DM", "DDR_DQS") and cnt > th.max_byte_lane_vias:
            byte_over[spec.name] = cnt
        if spec.signal_class.value in ("DDR_ACC", "DDR_CK", "DDR_RST") and cnt > th.max_acc_ck_vias:
            acc_over[spec.name] = cnt
        if cnt >= th.measles_via_threshold:
            measles[spec.name] = cnt

    gate2 = {
        "passed": (
            not byte_over
            and not acc_over
            and not measles
            and total_ddr_vias <= th.max_total_ddr_vias
        ),
        "total_ddr_vias": total_ddr_vias,
        "max_vias": max(via_by_net.values()) if via_by_net else 0,
        "mean_vias": round(total_ddr_vias / len(via_by_net), 2) if via_by_net else 0.0,
        "byte_lane_over_limit": byte_over,
        "acc_ck_over_limit": acc_over,
        "measles_nets": measles,
    }

    # ------------------------------------------------------------------
    # G3: Coupled Differential Pairs
    # ------------------------------------------------------------------
    nom_diff_w = cfg.diff_width("F.Cu")
    nom_diff_g = cfg.diff_gap("F.Cu")
    all_pairs = list(board.ddr_groups.clock_pairs) + [
        bl.dqs_pair for bl in board.ddr_groups.byte_lanes.values() if bl.dqs_pair is not None
    ]
    pair_reports: Dict[str, Dict[str, Any]] = {}
    gate3_pass = True
    for dp in all_pairs:
        vp = via_by_net.get(dp.pos_net_id, 0)
        vn = via_by_net.get(dp.neg_net_id, 0)
        via_match = vp == vn
        n_idx = SpatialIndex()
        for seg in board.get_segments_by_net(dp.neg_net_id):
            if seg.layer in ("F.Cu", "B.Cu"):
                n_idx.add_segment(seg)
        open_len = 0.0
        coupled_len = 0.0
        w_ok_len = 0.0
        for seg in board.get_segments_by_net(dp.pos_net_id):
            if seg.layer not in ("F.Cu", "B.Cu") or seg.length_mm < 1e-4:
                continue
            if board.segment_in_bga_neckdown_collar(seg):
                continue
            open_len += seg.length_mm
            if abs(seg.width_mm - nom_diff_w) <= 0.008:
                w_ok_len += seg.length_mm
            hits = n_idx.query_nearby(
                seg.layer, seg.to_copper_polygon(), nom_diff_g + th.diff_gap_tolerance_mm + 0.10
            )
            min_g = min((d for _, d in hits), default=99.0)
            if abs(min_g - nom_diff_g) <= th.diff_gap_tolerance_mm:
                coupled_len += seg.length_mm
        coupled_pct = 100.0 if open_len == 0 else round(100.0 * coupled_len / open_len, 1)
        w_pct = 100.0 if open_len == 0 else round(100.0 * w_ok_len / open_len, 1)
        ok = (
            via_match
            and coupled_pct >= th.min_diff_coupled_pct
            and w_pct >= th.min_diff_width_ok_pct
        )
        if not ok:
            gate3_pass = False
        pair_reports[dp.name] = {
            "vias_p": vp,
            "vias_n": vn,
            "via_match": via_match,
            "open_len_mm": round(open_len, 2),
            "coupled_pct": coupled_pct,
            "width_ok_pct": w_pct,
            "passed": ok,
        }
    pair_count_ok = (
        th.expected_diff_pair_count is None
        or len(pair_reports) == th.expected_diff_pair_count
    )
    gate3 = {
        "passed": gate3_pass and pair_count_ok,
        "pair_count": len(pair_reports),
        "expected_pair_count": th.expected_diff_pair_count,
        "pairs": pair_reports,
    }

    # ------------------------------------------------------------------
    # G4: Controlled-Impedance Width
    # ------------------------------------------------------------------
    nom_se_w = cfg.se_width("F.Cu")
    open_total_mm = 0.0
    open_nom_mm = 0.0
    neck_outside_mm = 0.0
    for seg in board.segments:
        if seg.net_id not in ddr_ids or seg.layer not in ("F.Cu", "B.Cu"):
            continue
        if board.segment_in_bga_neckdown_collar(seg):
            continue
        spec = board.ddr_groups.get(seg.net_id)
        target_w = nom_diff_w if spec.signal_class.is_differential else nom_se_w
        open_total_mm += seg.length_mm
        if abs(seg.width_mm - target_w) <= 0.008:
            open_nom_mm += seg.length_mm
        elif seg.width_mm < target_w - 0.008:
            neck_outside_mm += seg.length_mm

    nom_pct = 100.0 if open_total_mm == 0 else round(100.0 * open_nom_mm / open_total_mm, 2)
    gate4 = {
        "passed": nom_pct >= th.min_open_nominal_width_pct,
        "open_total_mm": round(open_total_mm, 2),
        "open_nominal_pct": nom_pct,
        "neckdown_outside_bga_mm": round(neck_outside_mm, 2),
    }

    # ------------------------------------------------------------------
    # G5: KiCad 10 DRC, 3W/4W/5W Spacing, Solid Inner Planes, Skews
    # ------------------------------------------------------------------
    drc: Optional[DRCReport] = (
        run_kicad_drc(
            pcb,
            output_json_path=drc_output_json,
            refill_zones=True,
            severity_all=True,
            kicad_cli=kicad_cli,
        )
        if run_drc
        else None
    )
    hs = audit_board(board, cfg)
    failed_sk = [
        {
            "rule": c.rule_id,
            "desc": c.description,
            "meas_ps": c.measured_ps,
            "lim_ps": c.limit_ps,
            "detail": c.detail,
        }
        for c in hs.skew_checks
        if not c.passed
    ]
    drc_ok = True if drc is None else drc.passed
    inner_ok = (len(inner_plane_segs) == 0) if th.forbid_inner_plane_hs_traces else True
    gate5 = {
        "passed": (
            drc_ok
            and hs.spacing_compliance_pct >= th.min_3w_spacing_pct
            and inner_ok
            and not failed_sk
            and not hs.stub_violations
        ),
        "drc_errors": drc.error_count if drc is not None else None,
        "drc_unconnected": drc.unconnected_count if drc is not None else None,
        "drc_warnings": drc.warning_count if drc is not None else None,
        "spacing_3w_pct": hs.spacing_compliance_pct,
        "inner_plane_ddr_segs_count": len(inner_plane_segs),
        "return_path_violations": len(hs.return_path_violations),
        "stub_violations": [
            f"{s.kind}:{s.net_name}({s.actual_mm}>{s.limit_mm})" for s in hs.stub_violations
        ],
        "failed_skew_checks": failed_sk,
    }

    # ------------------------------------------------------------------
    # G6: Anti-Self-Short Integrity (Length Parity + Same-Net Clearance)
    # ------------------------------------------------------------------
    parity = check_copper_graph_length_parity(
        board, cfg, max_delta_mm=th.max_p2p_length_parity_delta_mm
    )
    self_short = check_same_net_self_shorts(
        board,
        cfg,
        min_clearance_mm=th.min_same_net_non_adj_clearance_mm,
        min_geodesic_mm=th.same_net_min_geodesic_mm,
    )
    gate6 = {
        "passed": bool(parity["passed"] and self_short["passed"]),
        "length_parity": parity,
        "same_net_clearance": self_short,
    }

    rendered: Dict[str, str] = {}
    if render_dir is not None:
        views = render_board_views(
            pcb, render_dir, prefix=render_prefix, zoom=4.0, kicad_cli=kicad_cli
        )
        rendered = {k: str(v) for k, v in views.items()}

    gates = {
        "G0_layout_footprints": gate0,
        "G1_bend_purity": gate1,
        "G2_via_discipline": gate2,
        "G3_diff_pairs": gate3,
        "G4_impedance_width": gate4,
        "G5_drc_si_skews": gate5,
        "G6_anti_self_short": gate6,
    }
    return XPGateReport(
        pcb_path=str(pcb),
        topology=topology,
        stackup=stackup,
        overall_passed=all(bool(g["passed"]) for g in gates.values()),
        profile=detected_profile,
        gates=gates,
        rendered_views=rendered,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="XP Visual & SI Quality Gate (G0..G6)")
    parser.add_argument("--pcb", required=True, help="Path to KiCad 10 .kicad_pcb file")
    parser.add_argument(
        "--topology",
        default="fly_by",
        choices=("fly_by", "t_topology", "daisy_chain", "star", "multidrop"),
    )
    parser.add_argument(
        "--stackup",
        default="JLC04161H-3313",
        choices=("JLC04161H-3313", "JLC06161H-3313", "JLC08161H-3313"),
    )
    parser.add_argument(
        "--profile",
        default="auto",
        choices=("auto", "zynq7020_2x_ddr3", "kintex7_4x_ddr3"),
    )
    parser.add_argument("--baseline", action="store_true", help="Allow baseline inner-plane jumpers")
    parser.add_argument("--no-drc", action="store_true", help="Skip kicad-cli DRC execution")
    parser.add_argument("--json-out", default=None, help="Optional JSON output path")
    parser.add_argument("--render-dir", default=None, help="Optional render output directory")
    parser.add_argument("--render-prefix", default="xp_gate", help="Prefix for rendered views")
    args = parser.parse_args(argv)

    raw_ast = loads_sexp(Path(args.pcb).read_text(encoding="utf-8"))
    det_prof: BoardProfileName = (
        detect_board_profile(raw_ast) if args.profile == "auto" else args.profile
    )
    th = thresholds_for_profile(det_prof, forbid_inner_plane_hs_traces=not args.baseline)
    rep = evaluate_xp_gates(
        args.pcb,
        topology=args.topology,
        stackup=args.stackup,
        profile=det_prof,
        thresholds=th,
        run_drc=not args.no_drc,
        render_dir=args.render_dir,
        render_prefix=args.render_prefix,
    )
    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(rep.to_json(indent=2), encoding="utf-8")
    summary = {k: v["passed"] for k, v in rep.gates.items()}
    print(f"PROFILE={rep.profile} | OVERALL={'PASS' if rep.overall_passed else 'FAIL'} | {summary}")
    return 0 if rep.overall_passed else 1


if __name__ == "__main__":
    sys.exit(main())
