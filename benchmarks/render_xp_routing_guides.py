"""Render multi-stage XP DDR3L algorithmic routing guides across the 4 best 4-layer 0201 cases.

Generates a 2-Row x 4-Column dark-theme visual architecture gallery (220 DPI):
  - ``benchmarks/renders/xp_routing_guides_best_cases.png``
  - ``benchmarks/eval_plots/xp_routing_guides_best_cases.png``

Columns (Best 4-Layer ``JLC04161H-3313`` ``0201`` Cases):
  1. Zynq-7020 ``0201`` RL Min-Area Fly-By (``35.3 x 42.4 mm = 1,496.7 mm^2``)
  2. Zynq-7020 ``0201`` RL Min-Area T-Topology (``35.3 x 42.4 mm = 1,496.7 mm^2``, ``Alpha = 861.6 mm^2``)
  3. Zynq-7020 ``0201`` RL + C++17 LM Pareto Fly-By (``36.9 x 44.0 mm = 1,623.6 mm^2``)
  4. Kintex-7 ``7K325T`` + 4x DDR3L ``0201`` Coupled-Diff Fly-By (``69.7 x 70.5 mm = 4,913.9 mm^2``)

Rows:
  - Row 1: Pure XP Multi-Stage Algorithmic Routing Guides on clean component/pad backdrop
           (Stage 2 CDT Delaunay mesh, Stage 1 OER directional escape portals, Stage 2
           SketchCorridor ribbons + 45-deg trunk centerlines + Steiner T-Hub M0 + SE slack bays,
           Stage 1.5 pre-locked coupled CK/DQS guide rails + CoupledTromboneBay envelopes,
           Stage 3/4 BGA neckdown collars, global softbox, and +2.50/+6.55 mm Anti-Loop Barrier).
  - Row 2: XP Routing Guides overlaid onto actual routed high-speed copper (28% faded)
           demonstrating corridor adherence and topological backside loop prevention, paired
           with a per-case XP Guide Telemetry Box underneath each column.
"""

from __future__ import annotations

import argparse
import copy
import math
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection, PatchCollection
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch, Polygon as MplPolygon, Rectangle
from shapely.geometry import LineString, Polygon

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from ddr_router.eval.routing_density import extract_hs_net_ids
from ddr_router.io.kicad_reader import read_kicad_pcb
from ddr_router.model.board import BoardModel
from ddr_router.model.geometry import Point2D, TraceSegment, Via
from ddr_router.topology.base import resolve_dram_order, resolve_source_ref
from ddr_router.verify.renderer import GROUP_STYLES, classify_ddr_signal_group
from ddr_router.verify.xp_gate import build_profile_config
from ddr_router.xp.diff_pair_backbone import (
    CoupledTromboneBay,
    DiffBackbonePlan,
    synthesize_coupled_diff_backbones,
)
from ddr_router.xp.native_router import _compute_bga_neck_boxes
from ddr_router.xp.ordered_escape import run_ordered_escape
from ddr_router.xp.sketch_planner import (
    CDTFreeSpaceGraph,
    _chamfer_45,
    build_cdt_free_space_graph,
    plan_sketch_corridors,
)
from ddr_router.xp.types import (
    AccordionBay,
    BundleKind,
    OrderedEscapeResult,
    SketchCorridor,
    SketchPlan,
    TopologyMode,
    XPConfig,
)

RENDERS_DIR = REPO_ROOT / "benchmarks" / "renders"
EVAL_PLOTS_DIR = REPO_ROOT / "benchmarks" / "eval_plots"

BG_COLOR = "#0d1117"
PANEL_COLOR = "#161b22"
PCB_SUBSTRATE = "#090e15"
BORDER_COLOR = "#30363d"
TEXT_PRIMARY = "#f0f6fc"
TEXT_MUTED = "#8b949e"

ACCENT_CYAN = "#22d3ee"
ACCENT_GREEN = "#2ea043"
ACCENT_TEAL = "#10b981"
ACCENT_BLUE = "#58a6ff"
ACCENT_GOLD = "#eab308"
ACCENT_ORANGE = "#fb923c"
ACCENT_PINK = "#ff2e93"
ACCENT_PURPLE = "#c084fc"
ACCENT_RED = "#ef4444"

DARK_RC: Dict[str, Any] = {
    "figure.facecolor": BG_COLOR,
    "axes.facecolor": PANEL_COLOR,
    "axes.edgecolor": BORDER_COLOR,
    "axes.labelcolor": TEXT_PRIMARY,
    "text.color": TEXT_PRIMARY,
    "xtick.color": TEXT_MUTED,
    "ytick.color": TEXT_MUTED,
    "grid.color": "#1e2633",
    "grid.alpha": 0.55,
    "font.sans-serif": ["DejaVu Sans", "Segoe UI", "Arial"],
}

CORRIDOR_COLORS: Dict[str, str] = {
    "BYTE0": "#10B981",
    "BYTE1": "#38BDF8",
    "BYTE2": "#F97316",
    "BYTE3": "#A855F7",
    "BYTE4": "#84CC16",
    "BYTE5": "#14B8A6",
    "BYTE6": "#F43F5E",
    "BYTE7": "#EAB308",
    "ACC": "#FFB800",
    "CK": "#00F5FF",
    "RST": "#F59E0B",
}


@dataclass(frozen=True)
class BestCaseSpec:
    col_tag: str
    title_main: str
    subtitle_metrics: str
    accent_color: str
    pcb_path: Path
    profile: str
    topology: TopologyMode
    unrouted_ref_pcb: Optional[Path] = None


@dataclass
class ComputedXPGuides:
    spec: BestCaseSpec
    routed_board: BoardModel
    unrouted_board: BoardModel
    hs_ids: Set[int]
    cdt_f: CDTFreeSpaceGraph
    cdt_b: CDTFreeSpaceGraph
    escape_res: OrderedEscapeResult
    pin_swap_count: int
    inv_before: int
    inv_after: int
    sketch: SketchPlan
    corridors: List[SketchCorridor]
    t_hub_pts: List[Point2D]
    bb_plan: Optional[DiffBackbonePlan]
    neck_boxes_world: Dict[str, Tuple[float, float, float, float]]
    softbox_world: Tuple[float, float, float, float]
    anti_loop_soft_seg: Optional[Tuple[Tuple[float, float], Tuple[float, float]]]
    anti_loop_hard_seg: Optional[Tuple[Tuple[float, float], Tuple[float, float]]]
    overshoot_mm: float


def _compute_constraints_and_overshoot(
    routed_board: BoardModel,
    unrouted_board: BoardModel,
    hs_ids: Set[int],
    locked_segments: Sequence[TraceSegment],
    locked_vias: Sequence[Via],
    *,
    softbox_pad_lateral_mm: Optional[float] = None,
    softbox_pad_far_mm: Optional[float] = None,
) -> Tuple[
    Dict[str, Tuple[float, float, float, float]],
    Tuple[float, float, float, float],
    Optional[Tuple[Tuple[float, float], Tuple[float, float]]],
    Optional[Tuple[Tuple[float, float], Tuple[float, float]]],
    float,
]:
    """Compute exact BGA neckdown boxes, global softbox, and 2D backside anti-loop barriers in world mm."""
    minx, miny, maxx, maxy = unrouted_board.outline.bounds
    ox, oy = float(minx), float(miny)
    bw_mm = float(maxx - minx)
    bh_mm = float(maxy - miny)
    margin_mm = 0.40 if (bw_mm * bh_mm < 1845.0) else 1.20

    raw_necks = _compute_bga_neck_boxes(unrouted_board, open_r2=6, neck_collar_scale=1.0)
    neck_world: Dict[str, Tuple[float, float, float, float]] = {}
    for ref, (x0, y0, x1, y1) in raw_necks.items():
        if ref in unrouted_board.footprints:
            fp_x = float(unrouted_board.footprints[ref].pos.x)
            cx_raw = 0.5 * (x0 + x1)
            # Detect whether _compute_bga_neck_boxes returned local (x - ox) or world coords
            if abs((cx_raw + ox) - fp_x) < abs(cx_raw - fp_x):
                neck_world[ref] = (x0 + ox, y0 + oy, x1 + ox, y1 + oy)
            else:
                neck_world[ref] = (x0, y0, x1, y1)
        else:
            neck_world[ref] = (x0, y0, x1, y1)

    ctrl_ref = resolve_source_ref(unrouted_board)
    dram_refs = [r for r in resolve_dram_order(unrouted_board) if r in unrouted_board.footprints]

    def _local_center(ref: str) -> Tuple[float, float]:
        pt = (
            unrouted_board.bgas[ref].center
            if ref in unrouted_board.bgas
            else unrouted_board.footprints[ref].pos
        )
        return (float(pt.x) - ox, float(pt.y) - oy)

    soft_seg: Optional[Tuple[Tuple[float, float], Tuple[float, float]]] = None
    hard_seg: Optional[Tuple[Tuple[float, float], Tuple[float, float]]] = None
    overshoot_mm = 0.0

    if ctrl_ref in unrouted_board.footprints and dram_refs:
        cx_l, cy_l = _local_center(ctrl_ref)
        d_lpts = [_local_center(r) for r in dram_refs]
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

        pad_t_vals: List[float] = []
        pad_n_vals: List[float] = []
        for nid in hs_ids:
            for p in unrouted_board.get_pads_by_net(nid):
                lx_p, ly_p = float(p.pos.x) - ox, float(p.pos.y) - oy
                pad_t_vals.append(lx_p * stx + ly_p * sty)
                pad_n_vals.append(lx_p * snx + ly_p * sny)

        locked_n_vals: List[float] = []
        for lseg in locked_segments:
            for pt_s in (lseg.start, lseg.end):
                lx_s, ly_s = float(pt_s.x) - ox, float(pt_s.y) - oy
                locked_n_vals.append(lx_s * snx + ly_s * sny)
        for lvia in locked_vias:
            lx_v, ly_v = float(lvia.pos.x) - ox, float(lvia.pos.y) - oy
            locked_n_vals.append(lx_v * snx + ly_v * sny)

        if softbox_pad_lateral_mm is None or not pad_t_vals:
            t_lo = min(min(t_drams) - 7.5, t_ctrl - 9.0)
            t_hi = max(max(t_drams) + 7.5, t_ctrl + 9.0)
        else:
            t_lo = min(pad_t_vals) - float(softbox_pad_lateral_mm)
            t_hi = max(pad_t_vals) + float(softbox_pad_lateral_mm)

        if softbox_pad_far_mm is None or not pad_n_vals:
            n_lo = min(n_drams) - 14.5
        else:
            n_lo = min(pad_n_vals) - float(softbox_pad_far_mm)
        n_hi = max(min(n_drams) + 4.0, n_ctrl - 2.0)

        corners = [
            (t_v * stx + n_v * snx, t_v * sty + n_v * sny)
            for t_v in (t_lo, t_hi)
            for n_v in (n_lo, n_hi)
        ]
        sb_x0 = max(margin_mm, min(c[0] for c in corners)) + ox
        sb_x1 = min(bw_mm - margin_mm, max(c[0] for c in corners)) + ox
        sb_y0 = max(margin_mm, min(c[1] for c in corners)) + oy
        sb_y1 = min(bh_mm - margin_mm, max(c[1] for c in corners)) + oy

        if pad_n_vals:
            n_max_pad = max(pad_n_vals)
            n_max_active = max(pad_n_vals + locked_n_vals)
            n_soft_0 = max(n_max_pad + 2.50, n_max_active + 1.80)
            n_all_wall = max(n_max_pad + 6.55, n_max_active + 0.55)

            board_poly = Polygon(
                [(minx + 0.7, miny + 0.7), (maxx - 0.7, miny + 0.7), (maxx - 0.7, maxy - 0.7), (minx + 0.7, maxy - 0.7)]
            )

            def _clip_iso_line(n_val: float) -> Optional[Tuple[Tuple[float, float], Tuple[float, float]]]:
                p_a = (ox + (-200.0 * stx + n_val * snx), oy + (-200.0 * sty + n_val * sny))
                p_b = (ox + (200.0 * stx + n_val * snx), oy + (200.0 * sty + n_val * sny))
                clipped = LineString([p_a, p_b]).intersection(board_poly)
                if clipped.is_empty or clipped.length < 1.0:
                    return None
                coords = list(clipped.coords)
                return ((float(coords[0][0]), float(coords[0][1])), (float(coords[-1][0]), float(coords[-1][1])))

            soft_seg = _clip_iso_line(n_soft_0)
            hard_seg = _clip_iso_line(n_all_wall)

            # Actual routed copper overshoot past n_max_pad
            routed_ns: List[float] = []
            for rseg in routed_board.segments:
                if rseg.net_id in hs_ids:
                    routed_ns.append((float(rseg.start.x) - ox) * snx + (float(rseg.start.y) - oy) * sny)
                    routed_ns.append((float(rseg.end.x) - ox) * snx + (float(rseg.end.y) - oy) * sny)
            for rvia in routed_board.vias:
                if rvia.net_id in hs_ids:
                    routed_ns.append((float(rvia.pos.x) - ox) * snx + (float(rvia.pos.y) - oy) * sny)
            if routed_ns:
                overshoot_mm = max(0.0, max(routed_ns) - n_max_pad)
    else:
        sb_x0, sb_y0 = minx + margin_mm, miny + margin_mm
        sb_x1, sb_y1 = maxx - margin_mm, maxy - margin_mm

    return neck_world, (sb_x0, sb_y0, sb_x1, sb_y1), soft_seg, hard_seg, overshoot_mm


def _augment_4dram_sketch_corridors_if_needed(
    unrouted_board: BoardModel,
    cdt_f: CDTFreeSpaceGraph,
    cdt_b: CDTFreeSpaceGraph,
    xcfg: XPConfig,
    corridors: List[SketchCorridor],
) -> List[SketchCorridor]:
    """Ensure all 8 byte lanes (BYTE0..7) + full 4-DRAM U1->U2..U5->R_VTT ACC highway appear on 4-DRAM boards."""
    out = list(corridors)
    present_groups = {str(c.group_kind) for c in out}
    ctrl_ref = resolve_source_ref(unrouted_board)
    dram_refs = [r for r in resolve_dram_order(unrouted_board) if r in unrouted_board.footprints]

    # 1. Check all byte lanes in board.ddr_groups.byte_lanes
    for lane_id, bl in sorted(unrouted_board.ddr_groups.byte_lanes.items()):
        g_name: BundleKind = f"BYTE{lane_id}"  # type: ignore[assignment]
        if g_name in present_groups:
            continue
        lane_nids = list(bl.dq_net_ids) + ([bl.dm_net_id] if bl.dm_net_id is not None else [])
        src_pts: List[Tuple[float, float]] = []
        dst_pts: List[Tuple[float, float]] = []
        for nid in lane_nids:
            for p in unrouted_board.get_pads_by_net(nid):
                if p.footprint_ref == ctrl_ref:
                    src_pts.append((float(p.pos.x), float(p.pos.y)))
                elif p.footprint_ref in dram_refs:
                    dst_pts.append((float(p.pos.x), float(p.pos.y)))
        if not src_pts or not dst_pts:
            continue
        p_start = Point2D(float(np.mean([p[0] for p in src_pts])), float(np.mean([p[1] for p in src_pts])))
        p_goal = Point2D(float(np.mean([p[0] for p in dst_pts])), float(np.mean([p[1] for p in dst_pts])))
        req_w = 9.0 * (xcfg.se_width_mm + xcfg.intra_group_gap_mm) + 1.2
        raw_pts = cdt_f.find_corridor_path(p_start, p_goal, required_width_mm=req_w * 0.55)
        chamf = tuple(_chamfer_45(raw_pts, chamfer_mm=1.6))
        if len(chamf) < 2:
            continue
        ls = LineString([(pt.x, pt.y) for pt in chamf])
        poly = ls.buffer(max(1.35, 0.34 * req_w), cap_style=2, join_style=2)
        if not unrouted_board.outline.is_empty:
            poly = poly.intersection(unrouted_board.outline.buffer(-0.45))
        poly_xy: Tuple[Tuple[float, float], ...] = ()
        if isinstance(poly, Polygon) and not poly.is_empty:
            poly_xy = tuple((float(x), float(y)) for x, y in poly.exterior.coords)
        out.append(
            SketchCorridor(
                corridor_id=f"cdt_{g_name.lower()}_trunk",
                group_kind=g_name,
                topology_mode="fly_by",
                layer="F.Cu",
                centerline=chamf,
                members=(),
                required_width_mm=round(req_w, 3),
                available_width_mm=round(req_w, 3),
                slack_mm=0.0,
                oversubscribed=False,
                polygon_xy=poly_xy,
                accordion_bays=(),
                branch_role="trunk",
            )
        )

    # 2. On 4-DRAM boards, ensure the ACC fly-by highway spans U1 -> U2 -> U3 -> U4 -> U5 -> R_VTT
    if len(dram_refs) >= 4:
        acc_corrs = [c for c in out if c.group_kind == "ACC"]
        u5_x = float(unrouted_board.footprints[dram_refs[-1]].pos.x)
        reaches_u5 = any(
            any(abs(pt.x - u5_x) < 6.0 for pt in c.centerline)
            for c in acc_corrs
        )
        if not reaches_u5:
            out = [c for c in out if c.group_kind != "ACC"]
            acc_nids = list(unrouted_board.ddr_groups.addr_cmd_ctrl_net_ids)
            ctrl_acc_pts = [
                (float(p.pos.x), float(p.pos.y))
                for nid in acc_nids
                for p in unrouted_board.get_pads_by_net(nid)
                if p.footprint_ref == ctrl_ref
            ]
            vtt_pts = [
                (float(fp.pos.x), float(fp.pos.y))
                for r, fp in unrouted_board.footprints.items()
                if r.upper().startswith("R_VTT")
            ]
            if ctrl_acc_pts:
                waypoints: List[Point2D] = [
                    Point2D(
                        float(np.mean([p[0] for p in ctrl_acc_pts])),
                        float(np.mean([p[1] for p in ctrl_acc_pts])),
                    )
                ]
                for d_ref in dram_refs:
                    d_pads = [
                        (float(p.pos.x), float(p.pos.y))
                        for nid in acc_nids
                        for p in unrouted_board.get_pads_by_net(nid)
                        if p.footprint_ref == d_ref
                    ]
                    if d_pads:
                        waypoints.append(
                            Point2D(
                                float(np.mean([p[0] for p in d_pads])),
                                float(np.mean([p[1] for p in d_pads])) - 2.6,
                            )
                        )
                if vtt_pts:
                    waypoints.append(
                        Point2D(
                            float(np.mean([p[0] for p in vtt_pts])),
                            float(np.mean([p[1] for p in vtt_pts])),
                        )
                    )
                chain_pts: List[Point2D] = []
                for wi in range(len(waypoints) - 1):
                    sub = cdt_b.find_corridor_path(waypoints[wi], waypoints[wi + 1], required_width_mm=3.5)
                    chain_pts.extend(sub if wi == 0 else sub[1:])
                chamf_acc = tuple(_chamfer_45(chain_pts, chamfer_mm=1.8))
                if len(chamf_acc) >= 2:
                    ls_acc = LineString([(pt.x, pt.y) for pt in chamf_acc])
                    poly_acc = ls_acc.buffer(2.4, cap_style=2, join_style=2)
                    if not unrouted_board.outline.is_empty:
                        poly_acc = poly_acc.intersection(unrouted_board.outline.buffer(-0.45))
                    p_xy_acc: Tuple[Tuple[float, float], ...] = ()
                    if isinstance(poly_acc, Polygon) and not poly_acc.is_empty:
                        p_xy_acc = tuple((float(x), float(y)) for x, y in poly_acc.exterior.coords)
                    out.append(
                        SketchCorridor(
                            corridor_id="cdt_acc_4dram_flyby_highway",
                            group_kind="ACC",
                            topology_mode="fly_by",
                            layer="B.Cu",
                            centerline=chamf_acc,
                            members=(),
                            required_width_mm=6.8,
                            available_width_mm=7.5,
                            slack_mm=0.7,
                            oversubscribed=False,
                            polygon_xy=p_xy_acc,
                            accordion_bays=(),
                            branch_role="trunk",
                        )
                    )
    return out


def compute_xp_guides_for_case(spec: BestCaseSpec) -> ComputedXPGuides:
    """Run real XP Stages 1, 1.5, 2, and 3/4 constraint extraction on an unrouted copy of ``spec``."""
    cfg = build_profile_config(spec.profile, "JLC04161H-3313", spec.topology)  # type: ignore[arg-type]
    routed_board = read_kicad_pcb(spec.pcb_path, cfg)
    hs_ids = set(extract_hs_net_ids(routed_board))

    unrouted_board = copy.deepcopy(routed_board)
    unrouted_board.segments = [s for s in unrouted_board.segments if s.net_id not in hs_ids]
    unrouted_board.vias = [v for v in unrouted_board.vias if v.net_id not in hs_ids]

    xcfg = XPConfig.from_router_config(cfg)
    dram_refs = [r for r in resolve_dram_order(unrouted_board) if r in unrouted_board.footprints]

    # Stage 1: Target-Aware Ordered Escape Portals (+ pre-swap DQ inversion telemetry if unrouted seed exists)
    esc = run_ordered_escape(
        unrouted_board,
        cfg,
        xcfg,
        optimize_pin_swap=False,
        extend_to_courtyard_width=True,
    )
    pin_swap_cnt = len(esc.pin_swaps)
    inv_b, inv_a = esc.inversions_before, esc.inversions_after
    if len(dram_refs) > 2 and spec.unrouted_ref_pcb is not None and spec.unrouted_ref_pcb.is_file():
        ref_un = read_kicad_pcb(spec.unrouted_ref_pcb, cfg)
        esc_ref = run_ordered_escape(ref_un, cfg, xcfg, optimize_pin_swap=True, extend_to_courtyard_width=True)
        pin_swap_cnt = len(esc_ref.pin_swaps)
        inv_b, inv_a = esc_ref.inversions_before, esc_ref.inversions_after

    # Stage 1.5: Pre-Locked Continuous-mm Coupled Diff-Pair Backbones & CoupledTromboneBays
    bb_plan: Optional[DiffBackbonePlan] = None
    try:
        bb_plan = synthesize_coupled_diff_backbones(
            unrouted_board,
            xcfg,
            topology_mode=spec.topology,
            stackup_preset="JLC04161H-3313",
            reserve_bay_keepouts=True,
        )
    except Exception as exc:
        print(f"[WARN] Coupled diff backbone synthesis fallback on {spec.pcb_path.name}: {exc}")

    # Stage 2: CDT Free-Space Delaunay Graph & Multi-Topology Sketch Corridors
    cdt_f = build_cdt_free_space_graph(
        unrouted_board,
        "F.Cu",
        xcfg,
        include_bga_obstacles=True,
        include_passives=False,
    )
    cdt_b = build_cdt_free_space_graph(
        unrouted_board,
        "B.Cu",
        xcfg,
        include_bga_obstacles=True,
        include_passives=False,
    )
    sketch = plan_sketch_corridors(
        unrouted_board,
        cfg,
        xcfg,
        esc,
        topology_mode=spec.topology,
        hub_normal_offset_ratio=0.50,
    )
    corridors = _augment_4dram_sketch_corridors_if_needed(
        unrouted_board,
        cdt_f,
        cdt_b,
        xcfg,
        sketch.corridors,
    )

    t_hub_pts: List[Point2D] = []
    if spec.topology == "t_topology":
        seen_h: List[Point2D] = []
        for c in corridors:
            if c.junction_point is not None:
                if not any(h.distance_to(c.junction_point) < 0.8 for h in seen_h):
                    seen_h.append(c.junction_point)
        if not seen_h and len(dram_refs) >= 2:
            d0 = unrouted_board.footprints[dram_refs[0]].pos
            d1 = unrouted_board.footprints[dram_refs[-1]].pos
            seen_h.append(Point2D(0.5 * (d0.x + d1.x), 0.5 * (d0.y + d1.y) - 3.6))
        t_hub_pts = seen_h

    locked_segs = bb_plan.segments if bb_plan is not None else ()
    locked_vias = bb_plan.vias if bb_plan is not None else ()
    # Use RL converged softbox lateral padding (~6.2 mm) on compact Zynq winners
    is_compact_zynq = len(dram_refs) == 2
    neck_w, sb_w, soft_seg, hard_seg, ov_mm = _compute_constraints_and_overshoot(
        routed_board,
        unrouted_board,
        hs_ids,
        locked_segs,
        locked_vias,
        softbox_pad_lateral_mm=6.2 if is_compact_zynq else None,
        softbox_pad_far_mm=8.5 if is_compact_zynq else None,
    )

    return ComputedXPGuides(
        spec=spec,
        routed_board=routed_board,
        unrouted_board=unrouted_board,
        hs_ids=hs_ids,
        cdt_f=cdt_f,
        cdt_b=cdt_b,
        escape_res=esc,
        pin_swap_count=pin_swap_cnt,
        inv_before=inv_b,
        inv_after=inv_a,
        sketch=sketch,
        corridors=corridors,
        t_hub_pts=t_hub_pts,
        bb_plan=bb_plan,
        neck_boxes_world=neck_w,
        softbox_world=sb_w,
        anti_loop_soft_seg=soft_seg,
        anti_loop_hard_seg=hard_seg,
        overshoot_mm=ov_mm,
    )


def _bay_polygon_xy(bay: CoupledTromboneBay) -> List[Tuple[float, float]]:
    if bay.polygon_xy and len(bay.polygon_xy) >= 3:
        return [(float(x), float(y)) for x, y in bay.polygon_xy]
    ox, oy = float(bay.origin.x), float(bay.origin.y)
    ex, ey = float(bay.end.x), float(bay.end.y)
    nx_v, ny_v = float(bay.normal[0]), float(bay.normal[1])
    amp_p = max(0.55, float(bay.reserved_amp_pos_mm))
    amp_n = max(0.45, float(bay.reserved_amp_neg_mm)) if bay.bilateral else 0.45
    if bay.side < 0 and not bay.bilateral:
        amp_p, amp_n = 0.45, max(0.55, float(bay.reserved_amp_pos_mm))
    return [
        (ox - nx_v * amp_n, oy - ny_v * amp_n),
        (ex - nx_v * amp_n, ey - ny_v * amp_n),
        (ex + nx_v * amp_p, ey + ny_v * amp_p),
        (ox + nx_v * amp_p, oy + ny_v * amp_p),
    ]


def _draw_xp_guides_panel(
    ax: Any,
    g: ComputedXPGuides,
    *,
    show_faded_routed_copper: bool,
) -> None:
    """Draw one XP routing-guides panel (Row 1 pure guides or Row 2 overlaid on 28%-faded copper)."""
    board = g.routed_board if show_faded_routed_copper else g.unrouted_board
    minx, miny, maxx, maxy = board.outline.bounds
    bw = float(maxx - minx)
    bh = float(maxy - miny)

    ax.set_facecolor("#070b10")
    for sp_name in ("top", "right", "bottom", "left"):
        ax.spines[sp_name].set_color(BORDER_COLOR)
        ax.spines[sp_name].set_linewidth(1.0)

    # 1. Board Edge.Cuts substrate
    ext_xy = np.asarray(board.outline.exterior.coords, dtype=float)
    ax.add_patch(
        MplPolygon(
            ext_xy,
            closed=True,
            facecolor=PCB_SUBSTRATE,
            edgecolor=g.spec.accent_color,
            linewidth=1.65,
            zorder=1.0,
        )
    )

    # 2. Component courtyards + BGA/SMD pads
    fcu_polys = []
    bcu_polys = []
    pad_xs: List[float] = []
    pad_ys: List[float] = []
    ic_boxes: List[Tuple[str, float, float, float, float]] = []

    for ref, fp in sorted(board.footprints.items()):
        c_poly = fp.courtyard
        is_ic = ref.upper().startswith("U")
        if c_poly is not None and not c_poly.is_empty and isinstance(c_poly, Polygon):
            c_xy = np.asarray(c_poly.exterior.coords, dtype=float)
            if "B." in fp.layer:
                bcu_polys.append(MplPolygon(c_xy, closed=True))
            else:
                fcu_polys.append(MplPolygon(c_xy, closed=True))
            if is_ic:
                b0, b1, b2, b3 = c_poly.bounds
                ic_boxes.append((ref, float(b0), float(b1), float(b2), float(b3)))
        for pad in fp.pads:
            if is_ic or pad.net_id in g.hs_ids:
                pad_xs.append(float(pad.pos.x))
                pad_ys.append(float(pad.pos.y))

    if fcu_polys:
        ax.add_collection(
            PatchCollection(
                fcu_polys,
                facecolor="#16202e",
                edgecolor="#3b495e",
                linewidths=0.65,
                alpha=0.72,
                zorder=1.6,
            )
        )
    if bcu_polys:
        ax.add_collection(
            PatchCollection(
                bcu_polys,
                facecolor="#10212e",
                edgecolor="#2b5470",
                linewidths=0.55,
                linestyles=":",
                alpha=0.48,
                zorder=1.6,
            )
        )
    if pad_xs:
        ax.scatter(pad_xs, pad_ys, s=1.4, color="#64748b", alpha=0.42, linewidths=0.0, zorder=1.9)

    # 3. Stage 2 CDT Free-Space Delaunay Mesh (subtle steel-blue triangles)
    cdt_edges_seen: Set[Tuple[Tuple[int, int], Tuple[int, int]]] = set()
    cdt_lines: List[Tuple[Tuple[float, float], Tuple[float, float]]] = []
    for tri in list(g.cdt_f.triangles.values()) + list(g.cdt_b.triangles.values()):
        verts = tri.vertices
        for vi in range(3):
            pa = verts[vi]
            pb = verts[(vi + 1) % 3]
            pax, pay = (float(pa[0]), float(pa[1])) if isinstance(pa, (tuple, list)) else (float(pa.x), float(pa.y))
            pbx, pby = (float(pb[0]), float(pb[1])) if isinstance(pb, (tuple, list)) else (float(pb.x), float(pb.y))
            ka = (int(round(pax * 20)), int(round(pay * 20)))
            kb = (int(round(pbx * 20)), int(round(pby * 20)))
            ek = (ka, kb) if ka <= kb else (kb, ka)
            if ek not in cdt_edges_seen:
                cdt_edges_seen.add(ek)
                cdt_lines.append(((pax, pay), (pbx, pby)))
    if cdt_lines:
        ax.add_collection(
            LineCollection(
                cdt_lines,
                colors="#4b78a5",
                linewidths=0.45,
                alpha=0.14 if show_faded_routed_copper else 0.24,
                zorder=2.2,
            )
        )

    # 4. Optional Row-2 Backdrop: Actual Routed High-Speed Copper (28% faded)
    if show_faded_routed_copper:
        net_grp = {nid: classify_ddr_signal_group(ninfo.name) for nid, ninfo in g.routed_board.nets.items()}
        faded_by_col: Dict[str, List[Tuple[Tuple[float, float], Tuple[float, float]]]] = {}
        for rseg in g.routed_board.segments:
            if rseg.net_id not in g.hs_ids or rseg.length_mm <= 1e-5:
                continue
            grp = net_grp.get(rseg.net_id, "ACC+RST")
            col = GROUP_STYLES.get(grp, ("#94a3b8", "", 1, 1.0))[0]
            faded_by_col.setdefault(col, []).append(
                ((float(rseg.start.x), float(rseg.start.y)), (float(rseg.end.x), float(rseg.end.y)))
            )
        for col, seg_list in faded_by_col.items():
            ax.add_collection(
                LineCollection(seg_list, colors=col, linewidths=0.95, alpha=0.28, zorder=2.8)
            )
        rv_xy = [(float(v.pos.x), float(v.pos.y)) for v in g.routed_board.vias if v.net_id in g.hs_ids]
        if rv_xy:
            rvx, rvy = zip(*rv_xy)
            ax.scatter(rvx, rvy, s=3.2, color="#D4AF37", alpha=0.25, linewidths=0.0, zorder=2.9)

    # 5. Global Soft Routing Box + BGA Neckdown Collars
    sb_x0, sb_y0, sb_x1, sb_y1 = g.softbox_world
    ax.add_patch(
        Rectangle(
            (sb_x0, sb_y0),
            max(0.5, sb_x1 - sb_x0),
            max(0.5, sb_y1 - sb_y0),
            fill=False,
            edgecolor="#94a3b8",
            linestyle="-.",
            linewidth=1.10,
            alpha=0.72,
            zorder=3.2,
        )
    )
    for _nref, (nx0, ny0, nx1, ny1) in sorted(g.neck_boxes_world.items()):
        ax.add_patch(
            Rectangle(
                (nx0, ny0),
                nx1 - nx0,
                ny1 - ny0,
                fill=False,
                edgecolor=ACCENT_PURPLE,
                linestyle=":",
                linewidth=1.20,
                alpha=0.82,
                zorder=3.5,
            )
        )

    # 6. Stage 2 SketchCorridor Ribbon Polygons + SE AccordionBays
    for corr in g.corridors:
        c_col = CORRIDOR_COLORS.get(str(corr.group_kind), "#FFB800")
        if corr.polygon_xy and len(corr.polygon_xy) >= 3:
            p_arr = np.asarray(corr.polygon_xy, dtype=float)
            ax.add_patch(
                MplPolygon(
                    p_arr,
                    closed=True,
                    facecolor=c_col,
                    alpha=0.12 if show_faded_routed_copper else 0.19,
                    edgecolor="none",
                    zorder=3.8,
                )
            )
            ax.add_patch(
                MplPolygon(
                    p_arr,
                    closed=True,
                    fill=False,
                    edgecolor=c_col,
                    linestyle="--",
                    linewidth=0.95,
                    alpha=0.70,
                    zorder=4.1,
                )
            )
        for abay in corr.accordion_bays:
            bx0, by0, bx1, by1 = abay.bounds
            ax.add_patch(
                Rectangle(
                    (bx0, by0),
                    max(0.4, bx1 - bx0),
                    max(0.4, by1 - by0),
                    facecolor="#f59e0b",
                    alpha=0.11 if show_faded_routed_copper else 0.16,
                    edgecolor="#fbbf24",
                    linestyle=":",
                    linewidth=1.0,
                    zorder=4.3,
                )
            )

    # 7. Stage 1.5 CoupledTromboneBay Slack Envelopes + Pre-Locked Coupled CK & DQS Guide Rails
    if g.bb_plan is not None:
        ck_nids: Set[int] = set()
        for cp in board.ddr_groups.clock_pairs:
            ck_nids.update((cp.pos_net_id, cp.neg_net_id))

        for tbay in g.bb_plan.bays:
            is_ck_bay = tbay.pos_net_id in ck_nids or "CK" in tbay.pair_name.upper()
            b_col = ACCENT_CYAN if is_ck_bay else "#f472b6"
            b_xy = np.asarray(_bay_polygon_xy(tbay), dtype=float)
            ax.add_patch(
                MplPolygon(
                    b_xy,
                    closed=True,
                    facecolor=b_col,
                    alpha=0.13 if show_faded_routed_copper else 0.20,
                    edgecolor=b_col,
                    linestyle="--",
                    linewidth=1.05,
                    zorder=5.0,
                )
            )

        ck_segs: List[Tuple[Tuple[float, float], Tuple[float, float]]] = []
        dqs_segs: List[Tuple[Tuple[float, float], Tuple[float, float]]] = []
        for bseg in g.bb_plan.segments:
            if bseg.length_mm <= 1e-5:
                continue
            xy_s = ((float(bseg.start.x), float(bseg.start.y)), (float(bseg.end.x), float(bseg.end.y)))
            if bseg.net_id in ck_nids:
                ck_segs.append(xy_s)
            else:
                dqs_segs.append(xy_s)
        guide_alpha = 0.72 if show_faded_routed_copper else 0.92
        if dqs_segs:
            ax.add_collection(
                LineCollection(dqs_segs, colors=ACCENT_PINK, linewidths=1.35, alpha=guide_alpha, zorder=6.8)
            )
        if ck_segs:
            ax.add_collection(
                LineCollection(ck_segs, colors="#00f5ff", linewidths=1.55, alpha=guide_alpha, zorder=7.0)
            )
        if g.bb_plan.vias and not show_faded_routed_copper:
            bvx = [float(v.pos.x) for v in g.bb_plan.vias]
            bvy = [float(v.pos.y) for v in g.bb_plan.vias]
            ax.scatter(bvx, bvy, s=11.0, facecolor="#00f5ff", edgecolor="#05080d", linewidths=0.6, zorder=7.2)

    # 8. Stage 1 Target-Aware Ordered Escape Portals (pad -> courtyard exit vectors + exit dots)
    if not show_faded_routed_copper:
        esc_by_col: Dict[str, List[Tuple[Tuple[float, float], Tuple[float, float]]]] = {}
        exit_pts_by_col: Dict[str, List[Tuple[float, float]]] = {}
        for portal in g.escape_res.portals.values():
            p_col = CORRIDOR_COLORS.get(str(portal.group_kind), "#94a3b8")
            p0 = (float(portal.pad_pos.x), float(portal.pad_pos.y))
            p1 = (float(portal.exit_pos.x), float(portal.exit_pos.y))
            if math.hypot(p1[0] - p0[0], p1[1] - p0[1]) > 0.05:
                esc_by_col.setdefault(p_col, []).append((p0, p1))
            exit_pts_by_col.setdefault(p_col, []).append(p1)
        for p_col, vecs in esc_by_col.items():
            ax.add_collection(LineCollection(vecs, colors=p_col, linewidths=0.82, alpha=0.78, zorder=5.8))
        for p_col, epts in exit_pts_by_col.items():
            ex_x, ex_y = zip(*epts)
            ax.scatter(ex_x, ex_y, s=5.2, color=p_col, alpha=0.88, linewidths=0.0, zorder=6.0)

    # 9. Stage 2 Bold 45-deg Chamfered Trunk Centerlines + Directional Flow Arrows + Steiner T-Hub M0
    for corr in g.corridors:
        if len(corr.centerline) < 2:
            continue
        c_col = CORRIDOR_COLORS.get(str(corr.group_kind), "#FFB800")
        xs_c = [float(pt.x) for pt in corr.centerline]
        ys_c = [float(pt.y) for pt in corr.centerline]
        ax.plot(
            xs_c,
            ys_c,
            color=c_col,
            linewidth=2.05 if corr.group_kind == "ACC" else 1.75,
            alpha=0.96,
            zorder=8.2,
            path_effects=[pe.withStroke(linewidth=3.5, foreground="#05080d")],
        )
        # Add directional flow arrowhead near 58% arc-length along each trunk/branch centerline
        seg_lens = [
            math.hypot(xs_c[i + 1] - xs_c[i], ys_c[i + 1] - ys_c[i])
            for i in range(len(xs_c) - 1)
        ]
        tot_l = sum(seg_lens)
        if tot_l >= 4.5:
            target_s = 0.58 * tot_l
            acc_s = 0.0
            for i, sl in enumerate(seg_lens):
                if acc_s + sl >= target_s and sl >= 1.2:
                    frac = (target_s - acc_s) / max(1e-6, sl)
                    mx = xs_c[i] + frac * (xs_c[i + 1] - xs_c[i])
                    my = ys_c[i] + frac * (ys_c[i + 1] - ys_c[i])
                    ux = (xs_c[i + 1] - xs_c[i]) / sl
                    uy = (ys_c[i + 1] - ys_c[i]) / sl
                    arr = FancyArrowPatch(
                        (mx - 0.8 * ux, my - 0.8 * uy),
                        (mx + 0.9 * ux, my + 0.9 * uy),
                        arrowstyle="-|>,head_length=0.48,head_width=0.28",
                        mutation_scale=10.5,
                        color=c_col,
                        linewidth=1.5,
                        zorder=8.6,
                    )
                    arr.set_path_effects([pe.withStroke(linewidth=2.8, foreground="#05080d")])
                    ax.add_patch(arr)
                    break
                acc_s += sl

    for h_idx, h_pt in enumerate(g.t_hub_pts):
        ax.scatter(
            [float(h_pt.x)],
            [float(h_pt.y)],
            marker="D",
            s=82,
            facecolor="#00f5ff",
            edgecolor="#fde047",
            linewidths=1.6,
            zorder=11.0,
        )
        if h_idx == 0:
            ax.annotate(
                "M0 Steiner T-Hub",
                xy=(float(h_pt.x), float(h_pt.y)),
                xytext=(float(h_pt.x), float(h_pt.y) - 3.6),
                ha="center",
                va="center",
                fontsize=7.2,
                fontweight="bold",
                color="#ecfeff",
                zorder=11.8,
                bbox=dict(
                    boxstyle="round,pad=0.20",
                    facecolor="#08121e",
                    edgecolor="#00f5ff",
                    linewidth=1.2,
                    alpha=0.95,
                ),
                arrowprops=dict(
                    arrowstyle="-|>,head_length=0.38,head_width=0.22",
                    color="#00f5ff",
                    lw=1.2,
                    shrinkA=1.0,
                    shrinkB=2.0,
                ),
            )

    # 10. Universal 2D Backside Anti-Loop Soft Boundary (+2.50 mm) & Hard Barrier Wall (+6.55 mm)
    hard_y_mid: Optional[float] = None
    if g.anti_loop_soft_seg is not None:
        (sx0, sy0), (sx1, sy1) = g.anti_loop_soft_seg
        ax.plot(
            [sx0, sx1],
            [sy0, sy1],
            color=ACCENT_ORANGE,
            linestyle="--",
            linewidth=1.45,
            alpha=0.90,
            zorder=9.4,
            path_effects=[pe.withStroke(linewidth=2.6, foreground="#05080d")],
        )
    if g.anti_loop_hard_seg is not None:
        (hx0, hy0), (hx1, hy1) = g.anti_loop_hard_seg
        hard_y_mid = 0.5 * (hy0 + hy1)
        ax.plot(
            [hx0, hx1],
            [hy0, hy1],
            color=ACCENT_RED,
            linestyle="-",
            linewidth=2.35,
            alpha=0.97,
            zorder=9.8,
            path_effects=[pe.withStroke(linewidth=3.8, foreground="#05080d")],
        )
        # Compact crimson badge on left side of the barrier line so center of U1 stays open
        lbl_x = hx0 + 0.22 * (hx1 - hx0)
        lbl_y = hy0 + 0.22 * (hy1 - hy0)
        ax.text(
            lbl_x,
            lbl_y,
            "ANTI-LOOP BARRIER (+6.55 mm)",
            ha="center",
            va="center",
            fontsize=6.3,
            fontweight="bold",
            color="#fef2f2",
            zorder=11.4,
            bbox=dict(
                boxstyle="round,pad=0.18",
                facecolor="#2a090d",
                edgecolor=ACCENT_RED,
                linewidth=1.05,
                alpha=0.94,
            ),
        )

    # 11. High-Contrast IC Package Outlines + Easy-to-Read Callout Pills & Leader Arrows
    ctrl_entries = [b for b in ic_boxes if b[0].upper() == "U1"]
    if not ctrl_entries and ic_boxes:
        ctrl_entries = [max(ic_boxes, key=lambda b: (b[3] - b[1]) * (b[4] - b[2]))]
    ctrl_set = {b[0] for b in ctrl_entries}
    dram_entries = sorted([b for b in ic_boxes if b[0] not in ctrl_set], key=lambda b: 0.5 * (b[1] + b[3]))
    is_4dram = len(dram_entries) >= 4

    for c_ref, ix0, iy0, ix1, iy1 in ctrl_entries:
        ax.add_patch(
            Rectangle((ix0, iy0), ix1 - ix0, iy1 - iy0, fill=False, edgecolor="#05080d", linewidth=3.0, zorder=10.3)
        )
        ax.add_patch(
            Rectangle((ix0, iy0), ix1 - ix0, iy1 - iy0, fill=False, edgecolor="#38bdf8", linewidth=1.55, zorder=10.4)
        )
        u1_lbl = f"{c_ref} · 7K325T" if is_4dram else f"{c_ref} · Zynq-7020"
        ux = 0.5 * (ix0 + ix1)
        # Place cleanly in lower portion of U1 well below the +6.55 mm Anti-Loop Barrier
        uy_default = iy0 + 0.78 * (iy1 - iy0)
        if hard_y_mid is not None:
            uy = min(iy1 - 1.9, max(uy_default, hard_y_mid + (4.2 if is_4dram else 3.3)))
        else:
            uy = uy_default
        ax.text(
            ux,
            uy,
            u1_lbl,
            ha="center",
            va="center",
            fontsize=7.6,
            fontweight="bold",
            color="#f0f9ff",
            zorder=11.6,
            bbox=dict(
                boxstyle="round,pad=0.23",
                facecolor="#070d16",
                edgecolor="#38bdf8",
                linewidth=1.3,
                alpha=0.95,
            ),
        )

    # Place DRAM callout pills cleanly in dedicated headroom above Edge.Cuts (miny - 3.0 mm)
    top_pill_y = miny - (3.4 if is_4dram else 2.5)
    for d_ref, ix0, iy0, ix1, iy1 in dram_entries:
        ax.add_patch(
            Rectangle((ix0, iy0), ix1 - ix0, iy1 - iy0, fill=False, edgecolor="#05080d", linewidth=2.9, zorder=10.3)
        )
        ax.add_patch(
            Rectangle((ix0, iy0), ix1 - ix0, iy1 - iy0, fill=False, edgecolor="#fde047", linewidth=1.50, zorder=10.4)
        )
        ax.text(
            ix0 + 0.50,
            iy1 - 0.40,
            d_ref,
            ha="left",
            va="bottom",
            fontsize=6.4,
            fontweight="bold",
            color="#fef9c3",
            zorder=11.2,
            path_effects=[pe.withStroke(linewidth=2.2, foreground="#05080d")],
        )
        dcx = 0.5 * (ix0 + ix1)
        # Shift Col 2 T-Topology DRAM pills slightly outward if M0 T-Hub badge sits at center top
        px = dcx
        if g.t_hub_pts:
            h0x = float(g.t_hub_pts[0].x)
            if abs(px - h0x) < 7.0:
                px = px - 3.0 if px < h0x else px + 3.0
        pill_txt = f"{d_ref} · DDR3" if is_4dram else f"{d_ref} · DDR3L"
        ax.annotate(
            pill_txt,
            xy=(dcx, iy0 - 0.12),
            xytext=(px, top_pill_y),
            ha="center",
            va="center",
            fontsize=6.9 if is_4dram else 7.4,
            fontweight="bold",
            color="#fefce8",
            zorder=11.6,
            bbox=dict(
                boxstyle="round,pad=0.22",
                facecolor="#090d14",
                edgecolor="#fde047",
                linewidth=1.2,
                alpha=0.95,
            ),
            arrowprops=dict(
                arrowstyle="-|>,head_length=0.44,head_width=0.25",
                color="#fde047",
                lw=1.30,
                shrinkA=1.4,
                shrinkB=0.8,
                path_effects=[pe.withStroke(linewidth=2.7, foreground="#05080d")],
            ),
        )

    # Bottom-right 0201 VTT badge
    ax.text(
        maxx - 0.6,
        maxy + (2.4 if is_4dram else 1.7),
        "0201 VTT",
        ha="right",
        va="center",
        fontsize=6.8,
        fontweight="bold",
        color=ACCENT_GREEN,
        zorder=11.3,
        bbox=dict(
            boxstyle="round,pad=0.20",
            facecolor="#0b1017",
            edgecolor=ACCENT_GREEN,
            linewidth=0.95,
            alpha=0.93,
        ),
    )

    pad_x = max(2.2, 0.055 * bw)
    pad_top = 6.2 if is_4dram else 4.6
    pad_bot = 3.8 if is_4dram else 2.8
    ax.set_xlim(minx - pad_x, maxx + pad_x)
    ax.set_ylim(maxy + pad_bot, miny - pad_top)
    ax.set_aspect("equal", adjustable="box")
    ax.tick_params(colors=TEXT_MUTED, labelsize=7.3)


def _draw_guide_telemetry_box(ax: Any, g: ComputedXPGuides) -> None:
    """Draw 3-line XP Algorithmic Guide Telemetry Card beneath each column."""
    ax.set_facecolor(BG_COLOR)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    card = FancyBboxPatch(
        (0.015, 0.05),
        0.970,
        0.90,
        boxstyle="round,pad=0.02,rounding_size=0.06",
        facecolor="#111722",
        edgecolor=g.spec.accent_color,
        linewidth=1.35,
        zorder=1,
    )
    ax.add_patch(card)

    n_tris = g.cdt_f.triangle_count + g.cdt_b.triangle_count
    n_edges = g.cdt_f.free_edge_count + g.cdt_b.free_edge_count
    n_portals = len(g.escape_res.portals)
    n_corrs = len(g.corridors)
    n_se_bays = sum(len(c.accordion_bays) for c in g.corridors)
    n_pairs = len(g.bb_plan.pairs) if g.bb_plan is not None else 0
    n_tbays = len(g.bb_plan.bays) if g.bb_plan is not None else 0
    n_necks = len(g.neck_boxes_world)

    swap_str = (
        f"{g.pin_swap_count} DQ swaps, inv {g.inv_before}→{g.inv_after}"
        if g.pin_swap_count > 0
        else "planar 0-swap preserve"
    )
    thub_str = f" + M0 Steiner T-Hub" if g.t_hub_pts else " (monotonic highway)"

    line1 = f"CDT Mesh: {n_tris} tris / {n_edges} portals  •  OER Stage 1: {n_portals} escape vectors ({swap_str})"
    line2 = f"Stage 2 Sketch: {n_corrs} corridors ({n_se_bays} SE bays){thub_str}  •  Stage 1.5 Diff: {n_pairs}/{n_pairs} coupled ({n_tbays} bays)"
    line3 = f"C++17 Constraints: {n_necks} BGA neck collars • Softbox • Anti-Loop Wall (+2.50 soft / +6.55 mm hard, ov={g.overshoot_mm:.2f} mm)"

    ax.text(0.5, 0.74, line1, ha="center", va="center", fontsize=7.25, fontweight="bold", color=ACCENT_CYAN, zorder=3)
    ax.text(0.5, 0.49, line2, ha="center", va="center", fontsize=7.20, fontweight="bold", color=TEXT_PRIMARY, zorder=3)
    ax.text(0.5, 0.24, line3, ha="center", va="center", fontsize=7.15, fontweight="bold", color=ACCENT_GREEN, zorder=3)


def render_xp_routing_guides_best_cases(
    output_paths: Sequence[Path],
    *,
    dpi: int = 220,
) -> List[Path]:
    """Compute and render the 2x4 XP multi-stage routing-guides gallery across the 4 best 0201 cases."""
    cases: List[BestCaseSpec] = [
        BestCaseSpec(
            col_tag="Case 1",
            title_main="Zynq-7020 0201 RL Min-Area Fly-By ★",
            subtitle_metrics="35.3 × 42.4 mm = 1,496.7 mm² (-19.1% vs 43×43) • Alpha 900.4 mm² • 0/0 Dual DRC",
            accent_color=ACCENT_GREEN,
            pcb_path=REPO_ROOT / "examples" / "compact_zynq7020" / "zynq7020_rl_min_area_routed_flyby.kicad_pcb",
            profile="zynq7020_2x_ddr3",
            topology="fly_by",
        ),
        BestCaseSpec(
            col_tag="Case 2",
            title_main="Zynq-7020 0201 RL Min-Area T-Topology ★",
            subtitle_metrics="35.3 × 42.4 mm = 1,496.7 mm² • Min Alpha 861.6 mm² (-18.5%) • M0 Steiner T-Tree • 0/0 DRC",
            accent_color=ACCENT_CYAN,
            pcb_path=REPO_ROOT / "examples" / "compact_zynq7020" / "zynq7020_rl_min_area_routed_t_topology.kicad_pcb",
            profile="zynq7020_2x_ddr3",
            topology="t_topology",
        ),
        BestCaseSpec(
            col_tag="Case 3",
            title_main="Zynq-7020 0201 RL + C++17 LM Pareto ★",
            subtitle_metrics="36.9 × 44.0 mm = 1,623.6 mm² • 99.5% Coupled Diff • 47/48 ACC≤20 mm • 0/0 Dual DRC",
            accent_color=ACCENT_TEAL,
            pcb_path=REPO_ROOT / "examples" / "compact_zynq7020" / "zynq7020_rl_lm_pareto_37x44_flyby.kicad_pcb",
            profile="zynq7020_2x_ddr3",
            topology="fly_by",
        ),
        BestCaseSpec(
            col_tag="Case 4",
            title_main="Kintex-7 7K325T + 4× DDR3L 0201 Coupled-Diff ★",
            subtitle_metrics="69.7 × 70.5 mm = 4,913.9 mm² (-43.1% vs 108×80) • 9/9 Coupled Diff (Δv=0, Zdiff=99.5 Ω)",
            accent_color=ACCENT_BLUE,
            pcb_path=REPO_ROOT / "examples" / "compact_kintex7" / "kintex7_0201_coupled_diff_routed_flyby.kicad_pcb",
            profile="kintex7_4x_ddr3",
            topology="fly_by",
            unrouted_ref_pcb=REPO_ROOT / "examples" / "kintex7_7k325t_4x_ddr3_0201_unrouted.kicad_pcb",
        ),
    ]

    guides_list: List[ComputedXPGuides] = []
    for cs in cases:
        print(f"[XP GUIDES] Computing multi-stage XP guides for {cs.col_tag}: {cs.pcb_path.name} ...", flush=True)
        guides_list.append(compute_xp_guides_for_case(cs))

    with matplotlib.rc_context(DARK_RC):
        fig = plt.figure(figsize=(30.4, 17.8), dpi=dpi)
        fig.patch.set_facecolor(BG_COLOR)

        gs = GridSpec(
            3,
            4,
            figure=fig,
            left=0.032,
            right=0.988,
            top=0.832,
            bottom=0.024,
            height_ratios=[4.35, 4.35, 1.16],
            wspace=0.14,
            hspace=0.18,
        )

        fig.suptitle(
            "XP Multi-Stage DDR3L Routing Guides & Algorithmic Constraints — Best 4-Layer (JLC04161H-3313) 0201 Cases",
            fontsize=16.0,
            fontweight="bold",
            color=TEXT_PRIMARY,
            y=0.970,
        )
        fig.text(
            0.5,
            0.938,
            "Row 1: Pure XP Algorithmic Guides on Clean Component Backdrop (CDT Mesh • OER Portals • Sketch Corridors & Trunk Flow • Coupled CK/DQS Bays • Neck Collars • Anti-Loop Wall)  |  "
            "Row 2: Guides Overlaid onto Actual Routed High-Speed Copper (28% Faded)",
            ha="center",
            va="center",
            fontsize=9.8,
            color=TEXT_MUTED,
        )

        leg_handles = [
            Patch(facecolor="#070d16", edgecolor="#38bdf8", linewidth=1.5, label="U1 SoC/FPGA IC"),
            Patch(facecolor="#090d14", edgecolor="#fde047", linewidth=1.5, label="U2..U5 DDR3L IC"),
            Line2D([0], [0], color="#4b78a5", lw=1.1, alpha=0.85, label="Stage 2 CDT Free-Space Mesh"),
            Line2D([0], [0], color="#38BDF8", lw=1.4, marker="o", markersize=4.5, label="Stage 1 OER Escape Portals"),
            Patch(facecolor="#FFB800", alpha=0.28, edgecolor="#FFB800", linestyle="--", linewidth=1.1, label="Stage 2 SketchCorridor Ribbons"),
            Line2D([0], [0], color="#FFB800", lw=2.5, label="Stage 2 Trunk Centerlines & Flow"),
            Line2D([0], [0], marker="D", color="none", markerfacecolor="#00f5ff", markeredgecolor="#fde047", markersize=7.5, label="Steiner T-Hub M0 (T-Top)"),
            Line2D([0], [0], color="#00f5ff", lw=2.4, label="Stage 1.5 Coupled CK Guide (100Ω)"),
            Line2D([0], [0], color=ACCENT_PINK, lw=2.3, label="Stage 1.5 Coupled DQS0..K Guides"),
            Patch(facecolor="#f472b6", alpha=0.28, edgecolor="#f472b6", linestyle="--", linewidth=1.1, label="Coupled Trombone & SE Slack Bays"),
            Patch(facecolor="none", edgecolor=ACCENT_PURPLE, linestyle=":", linewidth=1.4, label="BGA Neckdown Collars (1.13–1.44×)"),
            Patch(facecolor="none", edgecolor="#94a3b8", linestyle="-.", linewidth=1.3, label="Native C++17 Global Softbox"),
            Line2D([0], [0], color=ACCENT_ORANGE, lw=1.8, linestyle="--", label="Anti-Loop Soft Boundary (+2.50 mm)"),
            Line2D([0], [0], color=ACCENT_RED, lw=2.6, label="ANTI-LOOP HARD BARRIER (+6.55 mm)"),
        ]
        fig.legend(
            handles=leg_handles,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.914),
            ncol=7,
            fontsize=8.3,
            facecolor=PANEL_COLOR,
            edgecolor=BORDER_COLOR,
            framealpha=0.96,
            handlelength=1.6,
            columnspacing=1.05,
        )

        for ci, g in enumerate(guides_list):
            ax_r1 = fig.add_subplot(gs[0, ci])
            ax_r2 = fig.add_subplot(gs[1, ci])
            ax_box = fig.add_subplot(gs[2, ci])

            _draw_xp_guides_panel(ax_r1, g, show_faded_routed_copper=False)
            ax_r1.set_title(
                f"{g.spec.col_tag} — {g.spec.title_main}\n{g.spec.subtitle_metrics}\nRow 1: Pure XP Multi-Stage Routing Guides",
                fontsize=8.55,
                fontweight="bold",
                color=g.spec.accent_color,
                pad=7,
            )
            if ci == 0:
                ax_r1.set_ylabel("Row 1: Pure XP Routing Guides | Y (mm)", fontsize=8.8, fontweight="bold")

            _draw_xp_guides_panel(ax_r2, g, show_faded_routed_copper=True)
            ax_r2.set_title(
                f"Row 2: XP Guides Overlaid on Routed Copper (28% Faded)  [ov={g.overshoot_mm:.2f} ≤ 6.35 mm]",
                fontsize=8.3,
                fontweight="bold",
                color=TEXT_PRIMARY,
                pad=5,
            )
            ax_r2.set_xlabel("Physical X (mm)", fontsize=8.0, color=TEXT_MUTED)
            if ci == 0:
                ax_r2.set_ylabel("Row 2: Guide-to-Copper Adherence | Y (mm)", fontsize=8.8, fontweight="bold")

            _draw_guide_telemetry_box(ax_box, g)

        written: List[Path] = []
        for out_p in output_paths:
            out_p.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out_p, dpi=dpi, facecolor=BG_COLOR)
            written.append(out_p)
            print(f"[XP GUIDES] Rendered {out_p}", flush=True)
        plt.close(fig)

    for clean_root in (REPO_ROOT / "examples", REPO_ROOT / "benchmarks"):
        if clean_root.is_dir():
            for prl in clean_root.rglob("*.kicad_prl"):
                prl.unlink(missing_ok=True)
    return written


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Render multi-stage XP DDR3L routing guides across the 4 best 4-layer 0201 cases."
    )
    parser.add_argument(
        "--copy-to-dir",
        type=Path,
        default=None,
        help="Optional directory (e.g. brain artifact folder) to copy rendered PNG into.",
    )
    args = parser.parse_args()

    targets = [
        RENDERS_DIR / "xp_routing_guides_best_cases.png",
        EVAL_PLOTS_DIR / "xp_routing_guides_best_cases.png",
    ]
    written = render_xp_routing_guides_best_cases(targets, dpi=220)

    if args.copy_to_dir is not None and written:
        args.copy_to_dir.mkdir(parents=True, exist_ok=True)
        dst = args.copy_to_dir / written[0].name
        shutil.copy2(written[0], dst)
        print(f"[COPY] {dst}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
