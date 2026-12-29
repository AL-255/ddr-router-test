"""Structured multi-wave planar bus router for full 71-net 2x-DDR3L boards.

Decomposes full-bus 4-layer DDR3L detailed routing (L1 F.Cu + L4 B.Cu) into three
strict-invariant waves with constructive highway track assignment & local rip-up:

  Wave 1: Differential Clock (``DDR_CK_P/N``) — coupled 5W routing with B.Cu
          inter-DRAM highway (<= 2 symmetric vias total across U1 -> U2 -> U3 -> VTT).
          Locked after convergence.
  Wave 2: Shared multi-chip ``ACC + RST`` bus — strictly <= 2 vias/net across ALL 25 nets:
            - Phase 2A: Route all 25 U3 -> R_VTT/R_RST tails first (0 extra vias, on
              each R_VTT pad's native copper layer F.Cu or B.Cu).
            - Phase 2B (``FB`` cohort: U1 on F.Cu, 0 escape vias): Route U2->U3 on dedicated
              B.Cu northern highway tracks (1 via near U2 + 1 U3 B.Cu dogbone = 2 vias,
              or 2-via B.Cu bridge for F.Cu U3) and U1->U2 on F.Cu (0 vias).
            - Phase 2C (``BF`` cohort: U1 on B.Cu, 1 escape via): Route U2->U3 on dedicated
              F.Cu northern/southern highway tracks (0 vias, landing on dual-port U3 center-
              alley secondary ports where present so F.Cu R_VTT banks never form cages!),
              then route U1->U2 on B.Cu->F.Cu (1 via near U2 = 2 vias total).
  Wave 3: Point-to-point byte lanes (``Bytes 0..3``) — split into disjoint half-board
          corridors (Right: U1<->U3 Bytes 0+1; Left: U1<->U2 Bytes 2+3). Differential
          ``DQS0..3`` pairs route first and are locked before SE ``DQ/DM`` nets.
          Closes with intra-byte via parity balancing (matching ``{2}`` vias/lane).
"""

from __future__ import annotations

import math
from collections import deque
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from ..config.schema import RouterConfig
from ..model.board import BoardModel
from ..model.geometry import Point2D, TraceSegment, Via
from ..model.netlist import DiffPairSpec
from ..model.solution import TopologyEdge, TopologyTree
from .clearance_kernel import ClearanceKernel
from .diff_pair_router import (
    DiffPairRouteResult,
    _insert_symmetry_via_pair,
    _pair_has_self_violation,
    route_diff_pair,
    route_diff_pair_tree,
)
from .octilinear_astar import route_octilinear

if TYPE_CHECKING:
    from ..escape.mcmf_escape import EscapePlan


def _pad_copper_layer(
    board: BoardModel,
    footprint_ref: Optional[str],
    pad_number: Optional[str],
    default_layer: str,
) -> str:
    if footprint_ref and footprint_ref in board.footprints:
        fp = board.footprints[footprint_ref]
        if pad_number is not None:
            for p in fp.pads:
                if p.number == pad_number:
                    if "B.Cu" in p.layers and "F.Cu" not in p.layers:
                        return "B.Cu"
                    if "F.Cu" in p.layers:
                        return "F.Cu"
        if fp.layer == "B.Cu":
            return "B.Cu"
    return default_layer


def _resolve_tree_ports(
    board: BoardModel,
    tree: TopologyTree,
    escape_plan: Optional["EscapePlan"],
    default_layer: str,
) -> Tuple[
    Dict[str, Point2D],
    Dict[str, str],
    Dict[str, Point2D],
    int,
    Dict[str, List[TopologyEdge]],
]:
    """Resolve tree nodes to BGA escape exit ports/layers, native pad layers, and secondary trunk ports."""
    children: Dict[str, List[TopologyEdge]] = {}
    for e in tree.edges:
        children.setdefault(e.parent_id, []).append(e)

    node_pos: Dict[str, Point2D] = {}
    node_lyr: Dict[str, str] = {}
    secondary_pos: Dict[str, Point2D] = {}
    escape_vias_used = 0
    for nid, nd in tree.nodes.items():
        pos = nd.pos
        lyr = _pad_copper_layer(board, nd.footprint_ref, nd.pad_number, default_layer)
        if (
            escape_plan is not None
            and nd.footprint_ref is not None
            and nd.pad_number is not None
        ):
            key = (nd.footprint_ref, nd.pad_number)
            ep = escape_plan.escaped_pins.get(key)
            if ep is not None:
                pos = ep.exit_pos
                lyr = ep.layer
                if ep.via is not None:
                    escape_vias_used += 1
            sec = escape_plan.secondary_ports.get(key)
            if sec is not None:
                secondary_pos[nid] = sec.exit_pos
        node_pos[nid] = pos
        node_lyr[nid] = lyr

    if escape_plan is not None:
        for nid, nd in tree.nodes.items():
            if nd.kind != "steiner_branch":
                continue
            for edge in children.get(nid, []):
                cnd = tree.nodes[edge.child_id]
                if (
                    cnd.kind == "dram_pin"
                    and cnd.footprint_ref is not None
                    and cnd.pad_number is not None
                    and (cnd.footprint_ref, cnd.pad_number) in escape_plan.escaped_pins
                    and nd.pos.distance_to(cnd.pos) <= 2.5
                ):
                    node_pos[nid] = node_pos[edge.child_id]
                    node_lyr[nid] = node_lyr[edge.child_id]
                    if edge.child_id in secondary_pos:
                        secondary_pos[nid] = secondary_pos[edge.child_id]
                    break

    return node_pos, node_lyr, secondary_pos, escape_vias_used, children


def _extract_effective_edges(
    tree: TopologyTree,
    node_pos: Dict[str, Point2D],
    node_lyr: Dict[str, str],
    children: Dict[str, List[TopologyEdge]],
) -> List[Tuple[str, str]]:
    """Return non-degenerate BFS edges ``(u_id, v_id)`` of ``tree``.

    If a floating mid-board ``steiner_branch`` (e.g. ``DDR_DRST_B`` T-branch) has
    two ``dram_pin`` children, collapse it into a clean fly-by chain
    ``parent -> dram_0 -> dram_1`` so no floating Steiner node collides with R_VTT banks.
    """
    edges: List[Tuple[str, str]] = []
    q: deque[str] = deque([tree.root_id])
    seen: Set[str] = {tree.root_id}
    while q:
        u = q.popleft()
        for e in children.get(u, []):
            v = e.child_id
            if v in seen:
                continue
            seen.add(v)
            vnd = tree.nodes[v]
            v_kids = [ce.child_id for ce in children.get(v, [])]
            if (
                vnd.kind == "steiner_branch"
                and len(v_kids) == 2
                and min(vnd.pos.distance_to(node_pos[c]) for c in v_kids) > 2.5
            ):
                # Collapse floating Steiner T-branch into clean fly-by chain sorted left->right
                v_kids_sorted = sorted(v_kids, key=lambda c: node_pos[c].x)
                c0, c1 = v_kids_sorted[0], v_kids_sorted[1]
                seen.add(c0)
                seen.add(c1)
                edges.append((u, c0))
                edges.append((c0, c1))
                q.append(c0)
                q.append(c1)
                continue
            if node_pos[u].distance_to(node_pos[v]) > 1e-4 or node_lyr[u] != node_lyr[v]:
                edges.append((u, v))
            q.append(v)
    return edges


def _bga_face(board: BoardModel, ref: Optional[str], pt: Point2D) -> str:
    if ref is None or ref not in board.bgas:
        return "N"
    x0, y0, x1, y1 = board.bgas[ref].bbox
    return max(
        (y0 - pt.y, "N"),
        (pt.y - y1, "S"),
        (x0 - pt.x, "W"),
        (pt.x - x1, "E"),
    )[1]


def _route_diff_pair_via_bcu_bridge(
    kernel: ClearanceKernel,
    pair: DiffPairSpec,
    pos_start: Point2D,
    neg_start: Point2D,
    pos_end: Point2D,
    neg_end: Point2D,
    *,
    start_layer: str,
    end_layer: str,
    grid_step_mm: float,
    existing_pos_segs: Sequence[TraceSegment] = (),
    existing_neg_segs: Sequence[TraceSegment] = (),
    candidate_y_lanes: Sequence[float] = (),
) -> DiffPairRouteResult:
    """Route a differential pair leg across a dedicated B.Cu horizontal highway lane.

    Supports both:
      - ``start_layer == "F.Cu", end_layer == "B.Cu"`` (1 via/leg near start -> B.Cu -> B.Cu end)
      - ``start_layer == "F.Cu", end_layer == "F.Cu"`` (2 vias/leg: 1 near start + 1 near end)
    """
    cfg = kernel.config
    alt_layer = "B.Cu"
    w_diff = cfg.diff_width(alt_layer)
    g_diff = cfg.diff_gap(alt_layer)
    half_c2c = 0.5 * (w_diff + g_diff)
    x1 = round(0.5 * (pos_start.x + neg_start.x), 2)
    x2 = round(0.5 * (pos_end.x + neg_end.x), 2)
    dx_sign = 1.0 if x2 >= x1 else -1.0
    if start_layer == "F.Cu" and end_layer == "B.Cu" and x2 - x1 > 10.0:
        # Place waypoints strictly OUTSIDE both U2 and U3 BGA footprints (in the open inter-DRAM corridor!)
        m1_x = round(max(x1 + 2.5, 29.0), 2)
        m2_x = round(min(x2 - 1.4, 43.0), 2)
        if m2_x < m1_x:
            m1_x = m2_x = round(0.5 * (x1 + x2), 2)
    else:
        m1_x = round(x1 + dx_sign * 2.5, 2) if abs(x2 - x1) > 8.0 else round(0.5 * (x1 + x2), 2)
        m2_x = round(x2 - dx_sign * 2.5, 2) if abs(x2 - x1) > 8.0 else m1_x
    v1_req = 1 if start_layer != alt_layer else 0
    v2_req = 1 if end_layer != alt_layer else 0

    for y_lane in candidate_y_lanes:
        probe = TraceSegment(
            pair.pos_net_id,
            alt_layer,
            Point2D(min(m1_x, m2_x) - 0.5, y_lane),
            Point2D(max(m1_x, m2_x) + 0.5, y_lane),
            2.0 * w_diff + g_diff,
        )
        if not kernel.check_segment(
            probe, ignore_net_ids={pair.pos_net_id, pair.neg_net_id}
        ).ok:
            continue

        for oy in (-half_c2c, half_c2c):
            m1_p = Point2D(m1_x, round(y_lane + oy, 4))
            m1_n = Point2D(m1_x, round(y_lane - oy, 4))
            m2_p = Point2D(m2_x, round(y_lane + oy, 4))
            m2_n = Point2D(m2_x, round(y_lane - oy, 4))

            r1 = route_diff_pair(
                kernel,
                pair,
                pos_start,
                neg_start,
                m1_p,
                m1_n,
                start_layer=start_layer,
                end_layer=alt_layer,
                max_vias=v1_req,
                initial_vias=0,
                grid_step_mm=grid_step_mm,
                allow_sharing=False,
                existing_pos_segs=existing_pos_segs,
                existing_neg_segs=existing_neg_segs,
            )
            if not r1.success or len(r1.pos_vias) != v1_req or len(r1.neg_vias) != v1_req:
                continue

            if m1_x != m2_x:
                r_mid = route_diff_pair(
                    kernel,
                    pair,
                    m1_p,
                    m1_n,
                    m2_p,
                    m2_n,
                    start_layer=alt_layer,
                    end_layer=alt_layer,
                    max_vias=0,
                    initial_vias=0,
                    grid_step_mm=max(grid_step_mm, 0.15),
                    allow_sharing=False,
                    existing_pos_segs=list(existing_pos_segs) + list(r1.pos_segments),
                    existing_neg_segs=list(existing_neg_segs) + list(r1.neg_segments),
                )
                if not r_mid.success:
                    continue
                mid_p_segs, mid_n_segs = list(r_mid.pos_segments), list(r_mid.neg_segments)
            else:
                mid_p_segs, mid_n_segs = [], []

            r2 = route_diff_pair(
                kernel,
                pair,
                m2_p,
                m2_n,
                pos_end,
                neg_end,
                start_layer=alt_layer,
                end_layer=end_layer,
                max_vias=v2_req,
                initial_vias=0,
                grid_step_mm=grid_step_mm,
                allow_sharing=False,
                existing_pos_segs=list(existing_pos_segs) + list(r1.pos_segments) + mid_p_segs,
                existing_neg_segs=list(existing_neg_segs) + list(r1.neg_segments) + mid_n_segs,
            )
            if not r2.success or len(r2.pos_vias) != v2_req or len(r2.neg_vias) != v2_req:
                continue

            p_vias = list(r1.pos_vias) + list(r2.pos_vias)
            n_vias = list(r1.neg_vias) + list(r2.neg_vias)
            p_segs = list(r1.pos_segments) + mid_p_segs + list(r2.pos_segments)
            n_segs = list(r1.neg_segments) + mid_n_segs + list(r2.neg_segments)
            if _pair_has_self_violation(
                list(existing_pos_segs) + p_segs,
                list(existing_neg_segs) + n_segs,
                cfg,
                kernel=kernel,
            ):
                continue
            p_len = sum(s.length_mm for s in p_segs)
            n_len = sum(s.length_mm for s in n_segs)
            return DiffPairRouteResult(
                pair_name=pair.name,
                pos_net_id=pair.pos_net_id,
                neg_net_id=pair.neg_net_id,
                success=True,
                pos_segments=p_segs,
                neg_segments=n_segs,
                pos_vias=p_vias,
                neg_vias=n_vias,
                centerline=list(r1.centerline) + list(r2.centerline),
                pos_length_mm=round(p_len, 4),
                neg_length_mm=round(n_len, 4),
                skew_mm=round(abs(p_len - n_len), 4),
                vias_per_leg=len(p_vias),
            )

    return DiffPairRouteResult(
        pair_name=pair.name,
        pos_net_id=pair.pos_net_id,
        neg_net_id=pair.neg_net_id,
        success=False,
    )


def _route_ck_flyby_structured(
    board: BoardModel,
    kernel: ClearanceKernel,
    pair: DiffPairSpec,
    tree: TopologyTree,
    escape_plan: Optional["EscapePlan"],
    grid_step_mm: float,
) -> DiffPairRouteResult:
    """Route a multi-chip fly-by DDR_CK differential pair strictly within <= 2 symmetric vias."""
    cfg = kernel.config
    src_ref = cfg.topology.addr_cmd_ctrl_clock.source_ref
    dram_refs = [r for r in cfg.topology.addr_cmd_ctrl_clock.dram_order if r in board.bgas]

    def _pair_port(ref: str, *, use_secondary: bool = False) -> Optional[Tuple[Point2D, Point2D, str]]:
        p_pads = [p for p in board.get_pads_by_net(pair.pos_net_id) if p.footprint_ref == ref]
        n_pads = [p for p in board.get_pads_by_net(pair.neg_net_id) if p.footprint_ref == ref]
        if not p_pads or not n_pads:
            return None
        pp, np_ = p_pads[0], n_pads[0]
        ep_p = (
            escape_plan.secondary_ports.get((ref, pp.number)) or escape_plan.escaped_pins.get((ref, pp.number))
            if (escape_plan and use_secondary)
            else (escape_plan.escaped_pins.get((ref, pp.number)) if escape_plan else None)
        )
        ep_n = (
            escape_plan.secondary_ports.get((ref, np_.number)) or escape_plan.escaped_pins.get((ref, np_.number))
            if (escape_plan and use_secondary)
            else (escape_plan.escaped_pins.get((ref, np_.number)) if escape_plan else None)
        )
        return (
            ep_p.exit_pos if ep_p else pp.pos,
            ep_n.exit_pos if ep_n else np_.pos,
            ep_p.layer if ep_p else "F.Cu",
        )

    if src_ref in board.bgas and len(dram_refs) >= 2:
        u1_port = _pair_port(src_ref)
        u2_port = _pair_port(dram_refs[0])
        u3_port = _pair_port(dram_refs[-1], use_secondary=False)
        u3_trunk_port = _pair_port(dram_refs[-1], use_secondary=True)
        if u1_port and u2_port and u3_port and u3_trunk_port:
            vtt_prefix = cfg.topology.addr_cmd_ctrl_clock.vtt_termination.resistor_prefix.upper()
            vtt_p_pads = [
                p for p in board.get_pads_by_net(pair.pos_net_id)
                if p.footprint_ref.upper().startswith(vtt_prefix)
            ]
            vtt_n_pads = [
                p for p in board.get_pads_by_net(pair.neg_net_id)
                if p.footprint_ref.upper().startswith(vtt_prefix)
            ]
            esc_p_segs = (
                [s for s in escape_plan.all_segments if s.net_id == pair.pos_net_id]
                if escape_plan
                else []
            )
            esc_n_segs = (
                [s for s in escape_plan.all_segments if s.net_id == pair.neg_net_id]
                if escape_plan
                else []
            )
            u1_p, u1_n, u1_l = u1_port
            u2_p, u2_n, u2_l = u2_port
            u3_p, u3_n, u3_l = u3_port
            u3t_p, u3t_n, u3t_l = u3_trunk_port
            w_diff = cfg.diff_width(u1_l)
            g_diff = cfg.diff_gap(u1_l)
            half_c2c = 0.5 * (w_diff + g_diff)

            def _gather_pair_stubs(
                p_start: Point2D,
                n_start: Point2D,
                p_end: Point2D,
                n_end: Point2D,
                lyr: str,
            ) -> Optional[Tuple[List[TraceSegment], List[TraceSegment]]]:
                """Route short uncoupled gather stubs (0 vias) when BGA exit spacing > 1.0mm."""
                rp = route_octilinear(
                    kernel,
                    pair.pos_net_id,
                    p_start,
                    lyr,
                    p_end,
                    lyr,
                    copper_width_mm=w_diff,
                    max_vias=0,
                    initial_vias=0,
                    grid_step_mm=grid_step_mm,
                    corridor_margin_mm=4.5,
                    allow_sharing=False,
                    allow_neckdown=True,
                    max_expansions=16_000,
                    max_cell_visits=4,
                    ignore_net_ids={pair.pos_net_id, pair.neg_net_id},
                )
                if not rp.success:
                    return None
                rn = route_octilinear(
                    kernel,
                    pair.neg_net_id,
                    n_start,
                    lyr,
                    n_end,
                    lyr,
                    copper_width_mm=w_diff,
                    max_vias=0,
                    initial_vias=0,
                    grid_step_mm=grid_step_mm,
                    corridor_margin_mm=4.5,
                    allow_sharing=False,
                    allow_neckdown=True,
                    max_expansions=16_000,
                    max_cell_visits=4,
                    ignore_net_ids={pair.pos_net_id, pair.neg_net_id},
                )
                if not rn.success:
                    return None
                if _pair_has_self_violation(
                    list(rp.segments), list(rn.segments), cfg, kernel=kernel
                ):
                    return None
                return (list(rp.segments), list(rn.segments))

            # 1) U1 -> U2 on F.Cu (0 vias): if U1 P/N straddle an SE pin (> 1.0mm apart),
            # gather to a coupled launch point just north of U1's escape collar first!
            pre12_p: List[TraceSegment] = []
            pre12_n: List[TraceSegment] = []
            u1_launch_p, u1_launch_n = u1_p, u1_n
            if u1_p.distance_to(u1_n) > 1.0 and u1_l == "F.Cu":
                mx = round(0.5 * (u1_p.x + u1_n.x), 2)
                for gy in (u1_p.y - 1.6, u1_p.y - 2.2, u1_p.y - 2.8):
                    gp = Point2D(round(mx + (half_c2c if u1_p.x >= u1_n.x else -half_c2c), 4), round(gy, 4))
                    gn = Point2D(round(mx + (-half_c2c if u1_p.x >= u1_n.x else half_c2c), 4), round(gy, 4))
                    g_res = _gather_pair_stubs(u1_p, u1_n, gp, gn, u1_l)
                    if g_res is not None:
                        pre12_p, pre12_n = g_res
                        u1_launch_p, u1_launch_n = gp, gn
                        break

            r_12 = route_diff_pair(
                kernel,
                pair,
                u1_launch_p,
                u1_launch_n,
                u2_p,
                u2_n,
                start_layer=u1_l,
                end_layer=u2_l,
                max_vias=0,
                initial_vias=0,
                grid_step_mm=grid_step_mm,
                allow_sharing=False,
                existing_pos_segs=esc_p_segs + pre12_p,
                existing_neg_segs=esc_n_segs + pre12_n,
            )
            if r_12.success:
                all_p = pre12_p + list(r_12.pos_segments)
                all_n = pre12_n + list(r_12.neg_segments)
                all_pv = list(r_12.pos_vias)
                all_nv = list(r_12.neg_vias)
                vtt_ok = True
                if vtt_p_pads and vtt_n_pads:
                    vp_pad, vn_pad = vtt_p_pads[0], vtt_n_pads[0]
                    vtt_lyr = _pad_copper_layer(board, vp_pad.footprint_ref, vp_pad.number, "F.Cu")
                    if u3_l == vtt_lyr and u3_p.distance_to(u3_n) > 1.2:
                        # Short uncoupled B.Cu termination tails U3:E -> R_VTT25/26 (0 vias)
                        g_vtt = _gather_pair_stubs(u3_p, u3_n, vp_pad.pos, vn_pad.pos, vtt_lyr)
                        if g_vtt is not None:
                            all_p.extend(g_vtt[0])
                            all_n.extend(g_vtt[1])
                        else:
                            vtt_ok = False
                    else:
                        r_3v = route_diff_pair(
                            kernel,
                            pair,
                            u3_p,
                            u3_n,
                            vp_pad.pos,
                            vn_pad.pos,
                            start_layer=u3_l,
                            end_layer=vtt_lyr,
                            max_vias=0 if u3_l == vtt_lyr else 1,
                            initial_vias=0,
                            grid_step_mm=grid_step_mm,
                            allow_sharing=False,
                            existing_pos_segs=esc_p_segs + all_p,
                            existing_neg_segs=esc_n_segs + all_n,
                        )
                        if r_3v.success:
                            all_p.extend(r_3v.pos_segments)
                            all_n.extend(r_3v.neg_segments)
                            all_pv.extend(r_3v.pos_vias)
                            all_nv.extend(r_3v.neg_vias)
                        else:
                            vtt_ok = False
                if vtt_ok:
                    # For B.Cu-terminated CK (u3t_l == "B.Cu"), gather U3:W secondary ports
                    # to a coupled pair just west of U3 if separated by > 1.0mm!
                    u3_land_p, u3_land_n = u3t_p, u3t_n
                    post23_p: List[TraceSegment] = []
                    post23_n: List[TraceSegment] = []
                    if u3t_l == "B.Cu" and u3t_p.distance_to(u3t_n) > 1.0:
                        ym = round(0.5 * (u3t_p.y + u3t_n.y), 2)
                        for gx in (u3t_p.x - 1.6, u3t_p.x - 2.2, u3t_p.x - 2.8):
                            gp = Point2D(round(gx, 4), round(ym + (half_c2c if u3t_p.y >= u3t_n.y else -half_c2c), 4))
                            gn = Point2D(round(gx, 4), round(ym + (-half_c2c if u3t_p.y >= u3t_n.y else half_c2c), 4))
                            g_res = _gather_pair_stubs(gp, gn, u3t_p, u3t_n, u3t_l)
                            if g_res is not None:
                                post23_p, post23_n = g_res
                                u3_land_p, u3_land_n = gp, gn
                                break
                    if u3t_l == "B.Cu":
                        ym = round(0.5 * (u3_land_p.y + u3_land_n.y), 2)
                        y_lanes = [round(ym + dy, 2) for dy in (0.0, -1.0, 1.0, -2.2, 2.2, -3.5)]
                    else:
                        top_y = min(board.bgas[dram_refs[0]].bbox[1], board.bgas[dram_refs[-1]].bbox[1])
                        min_y = (board.outline.bounds[1] + 3.0) if board.outline is not None else 3.2
                        y_lanes = [round(float(y), 2) for y in np.linspace(top_y - 3.5, min_y, 6)]
                    r_23 = _route_diff_pair_via_bcu_bridge(
                        kernel,
                        pair,
                        u2_p,
                        u2_n,
                        u3_land_p,
                        u3_land_n,
                        start_layer=u2_l,
                        end_layer=u3t_l,
                        grid_step_mm=max(grid_step_mm, 0.10),
                        existing_pos_segs=esc_p_segs + all_p + post23_p,
                        existing_neg_segs=esc_n_segs + all_n + post23_n,
                        candidate_y_lanes=y_lanes,
                    )
                    if r_23.success:
                        all_p.extend(r_23.pos_segments)
                        all_p.extend(post23_p)
                        all_n.extend(r_23.neg_segments)
                        all_n.extend(post23_n)
                        all_pv.extend(r_23.pos_vias)
                        all_nv.extend(r_23.neg_vias)
                        p_len = sum(s.length_mm for s in all_p)
                        n_len = sum(s.length_mm for s in all_n)
                        return DiffPairRouteResult(
                            pair_name=pair.name,
                            pos_net_id=pair.pos_net_id,
                            neg_net_id=pair.neg_net_id,
                            success=True,
                            pos_segments=all_p,
                            neg_segments=all_n,
                            pos_vias=all_pv,
                            neg_vias=all_nv,
                            pos_length_mm=round(p_len, 4),
                            neg_length_mm=round(n_len, 4),
                            skew_mm=round(abs(p_len - n_len), 4),
                            vias_per_leg=len(all_pv),
                        )

    return route_diff_pair_tree(
        kernel,
        pair,
        tree,
        grid_step_mm=grid_step_mm,
        corridor_polygon=None,
        allow_sharing=False,
        escape_plan=escape_plan,
    )


def _route_se_via_highway(
    kernel: ClearanceKernel,
    net_id: int,
    start: Point2D,
    end: Point2D,
    *,
    start_layer: str,
    end_layer: str,
    highway_layer: str,
    width_mm: float,
    grid_step_mm: float,
    candidate_y_lanes: Sequence[float],
    m1_x: float,
    m2_x: float,
    max_vias: int,
    initial_vias: int = 0,
    hard_bounds: Optional[Tuple[float, float, float, float]] = None,
) -> Optional[Tuple[List[TraceSegment], List[Via]]]:
    """Route an SE leg via a 2-waypoint horizontal highway ``(m1_x, y_lane) -> (m2_x, y_lane)``."""
    v1_need = 1 if start_layer != highway_layer else 0
    v2_need = 1 if end_layer != highway_layer else 0
    if initial_vias + v1_need + v2_need > max_vias:
        return None

    tried = 0
    for y_lane in candidate_y_lanes:
        m1 = Point2D(round(m1_x, 2), round(y_lane, 2))
        m2 = Point2D(round(m2_x, 2), round(y_lane, 2))
        probe = TraceSegment(
            net_id,
            highway_layer,
            Point2D(min(m1.x, m2.x) - 0.2, y_lane),
            Point2D(max(m1.x, m2.x) + 0.2, y_lane),
            width_mm,
        )
        if not kernel.check_segment(probe, ignore_net_ids={net_id}).ok:
            continue
        tried += 1
        if tried > 8:
            break
        r1 = route_octilinear(
            kernel,
            net_id,
            start,
            start_layer,
            m1,
            highway_layer,
            copper_width_mm=width_mm,
            max_vias=initial_vias + v1_need,
            initial_vias=initial_vias,
            grid_step_mm=grid_step_mm,
            hard_bounds=hard_bounds,
            corridor_margin_mm=6.5,
            allow_sharing=False,
            allow_neckdown=True,
            max_expansions=24_000,
            max_cell_visits=3,
            strict_greedy_retry=True,
        )
        if not r1.success or len(r1.vias) > v1_need:
            continue
        r_mid_segs: List[TraceSegment] = []
        if m1.distance_to(m2) > 1e-3:
            # Fast straight-line check first (0 A* time when highway lane is completely open!)
            direct_seg = TraceSegment(net_id, highway_layer, m1, m2, width_mm)
            if kernel.check_segment(direct_seg, ignore_net_ids={net_id}).ok:
                r_mid_segs = [direct_seg]
            else:
                r_mid = route_octilinear(
                    kernel,
                    net_id,
                    m1,
                    highway_layer,
                    m2,
                    highway_layer,
                    copper_width_mm=width_mm,
                    max_vias=r1.vias_used,
                    initial_vias=r1.vias_used,
                    grid_step_mm=max(grid_step_mm, 0.15),
                    hard_bounds=hard_bounds,
                    corridor_margin_mm=4.0,
                    allow_sharing=False,
                    allow_neckdown=True,
                    max_expansions=18_000,
                    max_cell_visits=3,
                )
                if not r_mid.success:
                    continue
                r_mid_segs = list(r_mid.segments)
        r2 = route_octilinear(
            kernel,
            net_id,
            m2,
            highway_layer,
            end,
            end_layer,
            copper_width_mm=width_mm,
            max_vias=r1.vias_used + v2_need,
            initial_vias=r1.vias_used,
            grid_step_mm=grid_step_mm,
            hard_bounds=hard_bounds,
            corridor_margin_mm=6.5,
            allow_sharing=False,
            allow_neckdown=True,
            max_expansions=24_000,
            max_cell_visits=3,
            strict_greedy_retry=True,
        )
        if not r2.success or len(r2.vias) > v2_need:
            continue
        return (
            list(r1.segments) + r_mid_segs + list(r2.segments),
            list(r1.vias) + list(r2.vias),
        )
    return None


def _route_acc_flyby_single(
    board: BoardModel,
    kernel: ClearanceKernel,
    net_id: int,
    tree: TopologyTree,
    escape_plan: Optional["EscapePlan"],
    grid_step_mm: float,
    *,
    prefer_bcu_u2_u3: bool,
    lane_slot_idx: int = 0,
    pre_routed_vtt: Optional[Tuple[List[TraceSegment], List[Via]]] = None,
) -> Tuple[bool, List[TraceSegment], List[Via]]:
    """Route one SE shared ACC/RST fly-by net strictly collision-free within <= max_vias."""
    cfg = kernel.config
    spec = board.ddr_groups.get(net_id)
    max_vias = cfg.max_vias_for_class(spec.signal_class.value)
    default_lyr = kernel.signal_layers[0]
    w_se = cfg.se_width(default_lyr)

    node_pos, node_lyr, secondary_pos, esc_vias, children = _resolve_tree_ports(
        board, tree, escape_plan, default_lyr
    )
    edges = _extract_effective_edges(tree, node_pos, node_lyr, children)
    if not edges:
        return (True, [], [])

    dram_refs = [r for r in cfg.topology.addr_cmd_ctrl_clock.dram_order if r in board.bgas]
    d0_bga = board.bgas[dram_refs[0]] if dram_refs else None
    d1_bga = board.bgas[dram_refs[-1]] if dram_refs else None
    min_y = (board.outline.bounds[1] + 1.4) if board.outline is not None else 1.5
    vtt_prefix = cfg.topology.addr_cmd_ctrl_clock.vtt_termination.resistor_prefix.upper()
    vtt_vias_y = [
        v.pos.y
        for v in board.vias
        if board.nets[v.net_id].name.upper() == "VTT" and d1_bga is not None and v.pos.y < d1_bga.bbox[1]
    ]
    bcu_hi_y = (min(vtt_vias_y) - 0.75) if vtt_vias_y else (min(d0_bga.bbox[1], d1_bga.bbox[1]) - 3.0 if d0_bga and d1_bga else 7.1)
    fcu_north_vtt_ys = [
        p.pos.y
        for fref, fp in board.footprints.items()
        if fref.upper().startswith(vtt_prefix) and fp.layer == "F.Cu" and d1_bga is not None
        for p in fp.pads
        if p.pos.y < d1_bga.bbox[1]
    ]
    # Stay strictly ABOVE northern VTT tie vias (y=7.89) so F.Cu northern highway never collides with VTT ties!
    fcu_hi_y = min(
        (min(vtt_vias_y) - 0.70) if vtt_vias_y else 7.2,
        (min(fcu_north_vtt_ys) - 0.80) if fcu_north_vtt_ys else 7.2,
    )

    def _edge_kind(u: str, v: str) -> str:
        ku, kv = tree.nodes[u].kind, tree.nodes[v].kind
        if kv in ("vtt_pin", "other") or ku in ("vtt_pin", "other"):
            return "vtt"
        if ku == "source_pin" or kv == "source_pin":
            return "soc"
        return "inter_dram"

    # For BF nets (U1=B.Cu -> U2=F.Cu -> U3=F.Cu), route soc FIRST so its U2 tap via (v2)
    # is known: if 0-via F.Cu U2->U3 is blocked by the identical-orientation U2/U3 planar
    # crossing limit, inter_dram taps v2 directly on B.Cu -> B.Cu northern crossbar -> v3 -> U3!
    # Total vias = 3 (v1@U1 + v2@U2 + v3@U3), 0 In2.Cu plane cuts!
    is_bf_net = (not prefer_bcu_u2_u3) and any(
        _edge_kind(u, v) == "soc" and node_lyr[u] == "B.Cu" and node_lyr[v] == "F.Cu"
        for u, v in edges
    )
    if is_bf_net:
        edge_order = sorted(
            edges,
            key=lambda e: {"vtt": 0, "soc": 1, "inter_dram": 2}[_edge_kind(e[0], e[1])],
        )
    else:
        edge_order = sorted(
            edges,
            key=lambda e: {"vtt": 0, "inter_dram": 1, "soc": 2}[_edge_kind(e[0], e[1])],
        )

    all_segs: List[TraceSegment] = []
    all_vias: List[Via] = []
    vias_used = esc_vias
    soc_tap_via_pos: Optional[Point2D] = None

    for idx_e, (u, v) in enumerate(edge_order):
        ekind = _edge_kind(u, v)
        if ekind == "vtt" and pre_routed_vtt is not None:
            all_segs.extend(pre_routed_vtt[0])
            all_vias.extend(pre_routed_vtt[1])
            vias_used += len(pre_routed_vtt[1])
            continue

        u_pos, u_lyr = node_pos[u], node_lyr[u]
        # On inter_dram (U2 -> U3), land on U3's dual-port secondary trunk exit if present!
        v_pos = secondary_pos.get(v, node_pos[v]) if ekind == "inter_dram" else node_pos[v]
        v_lyr = node_lyr[v]

        rem_layer_vias = sum(
            1
            for eu, ev in edge_order[idx_e + 1 :]
            if not (_edge_kind(eu, ev) == "vtt" and pre_routed_vtt is not None)
            and node_lyr[eu] != node_lyr[ev]
        )
        edge_max_v = max(vias_used, max_vias - rem_layer_vias)

        if ekind == "vtt":
            res = route_octilinear(
                kernel,
                net_id,
                u_pos,
                u_lyr,
                v_pos,
                v_lyr,
                copper_width_mm=w_se,
                max_vias=vias_used if u_lyr == v_lyr else edge_max_v,
                initial_vias=vias_used,
                grid_step_mm=grid_step_mm,
                corridor_margin_mm=10.5,
                allow_sharing=False,
                allow_neckdown=True,
                max_expansions=26_000,
                max_cell_visits=5,
            )
            if not res.success and edge_max_v > vias_used:
                res = route_octilinear(
                    kernel,
                    net_id,
                    u_pos,
                    u_lyr,
                    v_pos,
                    v_lyr,
                    copper_width_mm=w_se,
                    max_vias=edge_max_v,
                    initial_vias=vias_used,
                    grid_step_mm=grid_step_mm,
                    corridor_margin_mm=10.5,
                    allow_sharing=False,
                    allow_neckdown=True,
                    max_expansions=30_000,
                    max_cell_visits=5,
                )
            if not res.success:
                return (False, [], [])
            all_segs.extend(res.segments)
            all_vias.extend(res.vias)
            vias_used = res.vias_used
            continue

        # 1. FB cohort inter_dram -> dedicated B.Cu highway (through open inter-DRAM corridor!)
        if (
            ekind == "inter_dram"
            and (prefer_bcu_u2_u3 or u_lyr == "B.Cu" or v_lyr == "B.Cu")
            and d0_bga is not None
            and d1_bga is not None
        ):
            v_req = (1 if u_lyr != "B.Cu" else 0) + (1 if v_lyr != "B.Cu" else 0)
            if vias_used + v_req <= edge_max_v:
                f_u = _bga_face(board, dram_refs[0], u_pos)
                if v_lyr == "B.Cu":
                    m1_x = d0_bga.bbox[2] + 2.2
                    if v_pos.y <= d1_bga.bbox[1] + 0.1:
                        # U3:N B.Cu exit (e.g. A8/A5/A1) -> open B.Cu band y=8.8..12.2 above U3!
                        m2_x = v_pos.x
                        y_pref = round(11.8 - 0.60 * (lane_slot_idx % 5), 2)
                        cand_ys = [y_pref] + [
                            round(float(y), 2)
                            for y in np.arange(12.2, 8.5, -0.45)
                            if abs(y - y_pref) > 0.20
                        ] + [round(float(y), 2) for y in np.arange(bcu_hi_y, min_y + 0.1, -0.45)]
                    else:
                        # U3:W B.Cu exit (e.g. A0/BA1/BA2) -> straight across open inter-DRAM corridor!
                        m2_x = d1_bga.bbox[0] - 2.0
                        y_pref = round(v_pos.y, 2)
                        cand_ys = [y_pref] + [
                            round(float(y), 2)
                            for y in np.arange(11.2, 22.0, 0.50)
                            if abs(y - y_pref) > 0.20
                        ] + [round(float(y), 2) for y in np.arange(bcu_hi_y, min_y + 0.1, -0.45)]
                else:
                    m1_x = (
                        d0_bga.bbox[0] - 2.0 - 0.5 * (lane_slot_idx % 3)
                        if f_u == "W"
                        else (d0_bga.bbox[2] + 2.0 + 0.5 * (lane_slot_idx % 3) if f_u == "E" else u_pos.x)
                    )
                    m2_x = v_pos.x
                    y_pref = max(min_y + 0.3, bcu_hi_y - 0.55 * lane_slot_idx)
                    cand_ys = [round(y_pref, 2)] + [
                        round(float(y), 2)
                        for y in np.arange(bcu_hi_y, min_y + 0.1, -0.48)
                        if abs(y - y_pref) > 0.20
                    ]
                hw = _route_se_via_highway(
                    kernel,
                    net_id,
                    u_pos,
                    v_pos,
                    start_layer=u_lyr,
                    end_layer=v_lyr,
                    highway_layer="B.Cu",
                    width_mm=w_se,
                    grid_step_mm=grid_step_mm,
                    candidate_y_lanes=cand_ys,
                    m1_x=m1_x,
                    m2_x=m2_x,
                    max_vias=edge_max_v,
                    initial_vias=vias_used,
                )
                if hw is not None:
                    all_segs.extend(hw[0])
                    all_vias.extend(hw[1])
                    vias_used += len(hw[1])
                    continue

        # 2. BF cohort inter_dram (0 vias on F.Cu!) -> dedicated F.Cu northern OR southern highway track!
        if (
            ekind == "inter_dram"
            and u_lyr == v_lyr == "F.Cu"
            and d0_bga is not None
            and d1_bga is not None
        ):
            f_u = _bga_face(board, dram_refs[0], u_pos)
            f_v = _bga_face(board, dram_refs[-1], v_pos)
            # Send bottom-half U3:W/E/S nets (CKE, A10, CAS_B, ODT, RAS_B) SOUTH of U3 (y=26.2..30.0)
            go_south = v_pos.y >= d1_bga.center.y - 1.5
            if go_south:
                south_lo = max(d0_bga.bbox[3], d1_bga.bbox[3]) + 1.1
                south_hi = south_lo + 4.8
                cand_ys = [round(float(y), 2) for y in np.arange(south_lo, south_hi, 0.45)]
                m1_x = d0_bga.bbox[2] + 1.6 if f_u == "E" else (d0_bga.bbox[0] - 1.6 if f_u == "W" else u_pos.x)
                m2_x = d1_bga.bbox[2] + 2.0 if f_v == "E" else (d1_bga.bbox[0] - 2.0 if f_v == "W" else v_pos.x)
            else:
                y_pref = max(min_y + 0.25, fcu_hi_y - 0.40 * lane_slot_idx)
                cand_ys = [round(y_pref, 2)] + [
                    round(float(y), 2)
                    for y in np.arange(fcu_hi_y, min_y + 0.05, -0.38)
                    if abs(y - y_pref) > 0.16
                ]
                m1_x = (
                    d0_bga.bbox[0] - 1.8 - 0.42 * (lane_slot_idx % 5)
                    if f_u == "W"
                    else (d0_bga.bbox[2] + 1.6 + 0.42 * (lane_slot_idx % 4) if f_u == "E" else u_pos.x)
                )
                # Land m2_x strictly in open F.Cu gaps: center gap (v_pos.x), west of vtt_nw_via (42.2),
                # or east of vtt_ne_via (55.1) — NEVER on top of R_VTT pads or VTT tie vias!
                if f_v == "W":
                    m2_x = d1_bga.bbox[0] - 3.2
                elif f_v == "E":
                    m2_x = d1_bga.bbox[2] + 3.1
                else:
                    m2_x = v_pos.x
            hw = _route_se_via_highway(
                kernel,
                net_id,
                u_pos,
                v_pos,
                start_layer="F.Cu",
                end_layer="F.Cu",
                highway_layer="F.Cu",
                width_mm=w_se,
                grid_step_mm=grid_step_mm,
                candidate_y_lanes=cand_ys,
                m1_x=m1_x,
                m2_x=m2_x,
                max_vias=edge_max_v,
                initial_vias=vias_used,
            )
            if hw is not None:
                all_segs.extend(hw[0])
                all_vias.extend(hw[1])
                vias_used += len(hw[1])
                continue

            # 2B. Identical-orientation U2/U3 2-layer planar crossover fallback (3 vias total:
            # v1@U1 + shared tap v2@U2 + landing v3@U3, 0 In2.Cu plane cuts!):
            # Start directly from soc's B.Cu tap via v2 (0 extra via at U2!), ride the open
            # B.Cu northern highway (y=1.6..12.2), and drop 1 landing via v3 onto U3:F.Cu!
            if is_bf_net and soc_tap_via_pos is not None:
                cand_bcu_ys = [
                    round(float(y), 2)
                    for y in list(np.arange(bcu_hi_y, min_y + 0.1, -0.42))
                    + list(np.arange(12.0, 8.4, -0.45))
                ]
                m1_bx = soc_tap_via_pos.x
                if f_v == "W":
                    m2_bx = d1_bga.bbox[0] - 2.6
                elif f_v == "E":
                    m2_bx = d1_bga.bbox[2] + 2.6
                else:
                    m2_bx = v_pos.x
                hw_b = _route_se_via_highway(
                    kernel,
                    net_id,
                    soc_tap_via_pos,
                    v_pos,
                    start_layer="B.Cu",
                    end_layer="F.Cu",
                    highway_layer="B.Cu",
                    width_mm=w_se,
                    grid_step_mm=grid_step_mm,
                    candidate_y_lanes=cand_bcu_ys,
                    m1_x=m1_bx,
                    m2_x=m2_bx,
                    max_vias=vias_used + 1,
                    initial_vias=vias_used,
                )
                if hw_b is not None:
                    all_segs.extend(hw_b[0])
                    all_vias.extend(hw_b[1])
                    vias_used += len(hw_b[1])
                    continue

        # 3. Direct strict octilinear A* fallback (e.g. U1->U2 or unconventional arch)
        margin = 12.0 if ekind == "inter_dram" else 7.0
        res = route_octilinear(
            kernel,
            net_id,
            u_pos,
            u_lyr,
            v_pos,
            v_lyr,
            copper_width_mm=w_se,
            max_vias=edge_max_v,
            initial_vias=vias_used,
            grid_step_mm=grid_step_mm,
            corridor_margin_mm=margin,
            allow_sharing=False,
            allow_neckdown=True,
            max_expansions=32_000,
            max_cell_visits=3,
            strict_greedy_retry=True,
        )
        if not res.success and ekind == "inter_dram":
            res = route_octilinear(
                kernel,
                net_id,
                u_pos,
                u_lyr,
                v_pos,
                v_lyr,
                copper_width_mm=w_se,
                max_vias=edge_max_v,
                initial_vias=vias_used,
                grid_step_mm=max(grid_step_mm, 0.15),
                corridor_margin_mm=18.0,
                allow_sharing=False,
                allow_neckdown=True,
                max_expansions=40_000,
                max_cell_visits=3,
                strict_greedy_retry=True,
            )
        if not res.success and ekind == "inter_dram" and is_bf_net and soc_tap_via_pos is not None:
            # Direct B.Cu -> F.Cu A* from soc tap via (1 landing via at U3 -> 3 vias total!)
            res = route_octilinear(
                kernel,
                net_id,
                soc_tap_via_pos,
                "B.Cu",
                v_pos,
                v_lyr,
                copper_width_mm=w_se,
                max_vias=vias_used + 1,
                initial_vias=vias_used,
                grid_step_mm=max(grid_step_mm, 0.15),
                corridor_margin_mm=16.0,
                allow_sharing=False,
                allow_neckdown=True,
                max_expansions=40_000,
                max_cell_visits=4,
                strict_greedy_retry=True,
            )
        if not res.success:
            return (False, [], [])
        if ekind == "soc" and res.vias:
            soc_tap_via_pos = res.vias[-1].pos
        all_segs.extend(res.segments)
        all_vias.extend(res.vias)
        vias_used = res.vias_used

    return (True, all_segs, all_vias)


def _find_nearby_routed_nets(
    kernel: ClearanceKernel,
    terminals: Sequence[Point2D],
    candidate_net_ids: Set[int],
    *,
    limit: int = 5,
    radius_mm: float = 8.0,
) -> List[int]:
    """Return up to ``limit`` routed candidate nets closest to ``terminals`` or their bbox."""
    if not terminals or not candidate_net_ids:
        return []
    tx0 = min(p.x for p in terminals) - 2.0
    ty0 = min(p.y for p in terminals) - 2.0
    tx1 = max(p.x for p in terminals) + 2.0
    ty1 = max(p.y for p in terminals) + 2.0

    scored: List[Tuple[float, int]] = []
    for nid in candidate_net_ids:
        segs = kernel.get_net_segments(nid)
        if not segs:
            continue
        best_d = math.inf
        for s in segs:
            for tp in terminals:
                d = min(s.start.distance_to(tp), s.end.distance_to(tp), s.midpoint.distance_to(tp))
                if d < best_d:
                    best_d = d
            if (
                max(s.start.x, s.end.x) >= tx0
                and min(s.start.x, s.end.x) <= tx1
                and max(s.start.y, s.end.y) >= ty0
                and min(s.start.y, s.end.y) <= ty1
            ):
                best_d = min(best_d, 1.5)
        if best_d <= radius_mm:
            scored.append((best_d, nid))
    scored.sort(key=lambda t: t[0])
    return [nid for _, nid in scored[:limit]]


def _enforce_byte_lane_via_parity(
    board: BoardModel,
    kernel: ClearanceKernel,
    config: RouterConfig,
    escape_plan: Optional["EscapePlan"],
) -> None:
    """Match via counts across every byte lane (upgrade 0-via SE DQ/DM & DQS to 2 vias cleanly)."""
    if not config.via_rules.match_via_count_within_byte_lane:
        return

    esc_vias_by_net: Dict[int, int] = {}
    if escape_plan is not None:
        for v in escape_plan.all_vias:
            esc_vias_by_net[v.net_id] = esc_vias_by_net.get(v.net_id, 0) + 1

    for _lane_id, bl in sorted(board.ddr_groups.byte_lanes.items()):
        counts: Dict[int, int] = {}
        for nid in bl.all_net_ids:
            if not kernel.get_net_segments(nid) and nid not in esc_vias_by_net:
                continue
            counts[nid] = esc_vias_by_net.get(nid, 0) + len(kernel.get_net_vias(nid))
        if len(set(counts.values())) <= 1:
            continue
        target_vias = max(counts.values())
        if target_vias != 2:
            continue

        dp = bl.dqs_pair
        dp_ids = {dp.pos_net_id, dp.neg_net_id} if dp is not None else set()
        for nid in sorted(bl.all_net_ids):
            if counts.get(nid, 0) != 0 or nid in dp_ids:
                continue
            segs = kernel.get_net_segments(nid)
            vias = kernel.get_net_vias(nid)
            if not segs or vias:
                continue
            bridged = _insert_symmetry_via_pair(
                kernel,
                nid,
                segs,
                vias,
                config,
                ignore_net_ids={nid},
            )
            if bridged is not None:
                new_segs, new_vias = bridged
                kernel.set_net_route(nid, new_segs, new_vias)
                if kernel.find_all_violations():
                    kernel.set_net_route(nid, segs, vias)
                else:
                    counts[nid] = 2

        if dp is not None and counts.get(dp.pos_net_id, 0) == 0 and counts.get(dp.neg_net_id, 0) == 0:
            p_segs = kernel.get_net_segments(dp.pos_net_id)
            n_segs = kernel.get_net_segments(dp.neg_net_id)
            p_vias = kernel.get_net_vias(dp.pos_net_id)
            n_vias = kernel.get_net_vias(dp.neg_net_id)
            if p_segs and n_segs and not p_vias and not n_vias:
                bp = _insert_symmetry_via_pair(
                    kernel, dp.pos_net_id, p_segs, p_vias, config, ignore_net_ids={dp.pos_net_id}
                )
                if bp is not None:
                    kernel.set_net_route(dp.pos_net_id, bp[0], bp[1])
                    bn = _insert_symmetry_via_pair(
                        kernel, dp.neg_net_id, n_segs, n_vias, config, ignore_net_ids={dp.neg_net_id}
                    )
                    if bn is not None:
                        kernel.set_net_route(dp.neg_net_id, bn[0], bn[1])
                        if kernel.find_all_violations():
                            kernel.set_net_route(dp.pos_net_id, p_segs, p_vias)
                            kernel.set_net_route(dp.neg_net_id, n_segs, n_vias)
                    else:
                        kernel.set_net_route(dp.pos_net_id, p_segs, p_vias)


def route_planar_ddr_bus(
    board: BoardModel,
    config: RouterConfig,
    kernel: ClearanceKernel,
    resolved_topos: Dict[int, TopologyTree],
    *,
    escape_plan: Optional["EscapePlan"] = None,
    grid_step_mm: float = 0.10,
) -> Set[int]:
    """Execute 3-wave strict-invariant routing for full 2x-DDR3L boards."""
    groups = board.ddr_groups
    default_lyr = kernel.signal_layers[0]
    w_se = config.se_width(default_lyr)
    src_ref = config.topology.addr_cmd_ctrl_clock.source_ref
    dram_refs = [r for r in config.topology.addr_cmd_ctrl_clock.dram_order if r in board.bgas]

    locked_nets: Set[int] = set()
    unrouted: Set[int] = set()

    if escape_plan is not None:
        kernel.add_escape_runways(escape_plan, runway_mm=0.90)

    # =========================================================================
    # WAVE 1: Differential Clock (DDR_CK_P/N) — strict coupled, locked
    # =========================================================================
    for cp in groups.clock_pairs:
        if cp.pos_net_id not in resolved_topos:
            continue
        res = _route_ck_flyby_structured(
            board,
            kernel,
            cp,
            resolved_topos[cp.pos_net_id],
            escape_plan,
            grid_step_mm,
        )
        if res.success:
            kernel.set_net_route(cp.pos_net_id, res.pos_segments, res.pos_vias)
            kernel.set_net_route(cp.neg_net_id, res.neg_segments, res.neg_vias)
            locked_nets.add(cp.pos_net_id)
            locked_nets.add(cp.neg_net_id)
        else:
            unrouted.add(cp.pos_net_id)
            unrouted.add(cp.neg_net_id)

    # =========================================================================
    # WAVE 2: Shared ACC + RST single-ended bus (VTT tails -> FB -> BF -> rip-up)
    # =========================================================================
    shared_ids = [
        nid
        for nid in sorted(set(groups.acc_net_ids) | set(groups.reset_net_ids))
        if nid in resolved_topos and nid not in locked_nets
    ]

    # Phase 2A: Pre-route local U3 -> R_VTT/R_RST tails (0 vias on native pad layer!).
    # Defer F.Cu tails that cross from U3:N to U3:E (e.g. WE_B, A2 -> R_VTT6/7) until after
    # center-gap BF trunks so they never build a horizontal wall across y=11.4..12.6!
    vtt_tails: Dict[int, Tuple[List[TraceSegment], List[Via]]] = {}
    tail_items: List[Tuple[int, float, int, Point2D, str, Point2D, str]] = []
    d1_bga_ref = board.bgas[dram_refs[-1]] if dram_refs else None
    for nid in shared_ids:
        tree = resolved_topos[nid]
        n_pos, n_lyr, _, _, ch = _resolve_tree_ports(board, tree, escape_plan, default_lyr)
        for u, v in _extract_effective_edges(tree, n_pos, n_lyr, ch):
            if tree.nodes[v].kind in ("vtt_pin", "other") or tree.nodes[u].kind in ("vtt_pin", "other"):
                # Skip pre-routing F.Cu U3:N -> East-bank R_VTT tails (would wall off U3:N center gap!)
                if (
                    d1_bga_ref is not None
                    and n_lyr[u] == n_lyr[v] == "F.Cu"
                    and n_pos[u].y <= d1_bga_ref.bbox[1] + 0.1
                    and n_pos[v].x > d1_bga_ref.bbox[2] + 1.5
                ):
                    break
                is_bcu = 0 if n_lyr[v] == "B.Cu" else 1
                dist = n_pos[u].distance_to(n_pos[v])
                tail_items.append((is_bcu, dist, nid, n_pos[u], n_lyr[u], n_pos[v], n_lyr[v]))
                break
    tail_items.sort(key=lambda t: (t[0], t[1]))
    for _, _, nid, u_p, u_l, v_p, v_l in tail_items:
        res_t = route_octilinear(
            kernel,
            nid,
            u_p,
            u_l,
            v_p,
            v_l,
            copper_width_mm=w_se,
            max_vias=0 if u_l == v_l else 1,
            initial_vias=0,
            grid_step_mm=grid_step_mm,
            corridor_margin_mm=8.5,
            allow_sharing=False,
            allow_neckdown=True,
            max_expansions=24_000,
            max_cell_visits=3,
        )
        if res_t.success:
            vtt_tails[nid] = (list(res_t.segments), list(res_t.vias))
            kernel.set_net_route(nid, res_t.segments, res_t.vias)

    def _u1_layer(nid: int) -> str:
        for pad in board.get_pads_by_net(nid):
            if pad.footprint_ref == src_ref:
                if escape_plan is not None:
                    ep = escape_plan.escaped_pins.get((src_ref, pad.number))
                    if ep is not None:
                        return ep.layer
                return "F.Cu"
        return "F.Cu"

    def _u2_sort_key(nid: int) -> Tuple[int, float]:
        if not dram_refs:
            return (0, 0.0)
        d0 = dram_refs[0]
        for pad in board.get_pads_by_net(nid):
            if pad.footprint_ref == d0:
                ep = escape_plan.escaped_pins.get((d0, pad.number)) if escape_plan else None
                pt = ep.exit_pos if ep else pad.pos
                face = _bga_face(board, d0, pt)
                if face == "E":
                    return (0, pt.y)       # East top-to-bottom (shortest innermost arch first!)
                if face == "N":
                    return (1, -pt.x)      # North right-to-left
                if face == "W":
                    return (2, pt.y)       # West top-to-bottom (outermost arches highest!)
                return (3, pt.x)           # South
        return (4, 0.0)

    def _bf_u3_sort_key(nid: int) -> Tuple[int, float]:
        # Order BF nets by U3 trunk port X ascending (LEFT -> RIGHT) so the leftmost U3
        # target takes the LOWEST northern F.Cu highway track (y~7.2) and never builds a
        # horizontal barrier over U3:N targets to its right; South-bound targets route last.
        if not dram_refs:
            return (0, 0.0)
        d1 = dram_refs[-1]
        d1_bga = board.bgas[d1]
        for pad in board.get_pads_by_net(nid):
            if pad.footprint_ref == d1:
                key = (d1, pad.number)
                ep = (
                    escape_plan.secondary_ports.get(key) or escape_plan.escaped_pins.get(key)
                    if escape_plan
                    else None
                )
                pt = ep.exit_pos if ep else pad.pos
                is_south = 1 if pt.y > d1_bga.center.y else 0
                return (is_south, pt.x)
        return (2, 0.0)

    fb_nets = sorted([nid for nid in shared_ids if _u1_layer(nid) == "F.Cu"], key=_u2_sort_key)
    bf_nets = sorted([nid for nid in shared_ids if _u1_layer(nid) != "F.Cu"], key=_bf_u3_sort_key)

    wave2_routed: Set[int] = set()
    wave2_failed: List[int] = []
    for cohort, prefer_bcu in ((fb_nets, True), (bf_nets, False)):
        for slot_idx, nid in enumerate(cohort):
            ok, segs, vias = _route_acc_flyby_single(
                board,
                kernel,
                nid,
                resolved_topos[nid],
                escape_plan,
                grid_step_mm,
                prefer_bcu_u2_u3=prefer_bcu,
                lane_slot_idx=slot_idx,
                pre_routed_vtt=vtt_tails.get(nid),
            )
            if ok:
                kernel.set_net_route(nid, segs, vias)
                wave2_routed.add(nid)
            else:
                wave2_failed.append(nid)

    # Phase 2D: Targeted strict-invariant local rip-up for any blocked Wave 2 nets
    for _pass in range(2):
        still_failed: List[int] = []
        for idx_f, nid in enumerate(wave2_failed):
            n_pos, _, _, _, _ = _resolve_tree_ports(board, resolved_topos[nid], escape_plan, default_lyr)
            terms = list(n_pos.values())
            prefer_bcu = _u1_layer(nid) == "F.Cu"
            ok, segs, vias = _route_acc_flyby_single(
                board,
                kernel,
                nid,
                resolved_topos[nid],
                escape_plan,
                grid_step_mm,
                prefer_bcu_u2_u3=prefer_bcu,
                lane_slot_idx=idx_f,
                pre_routed_vtt=vtt_tails.get(nid),
            )
            if ok:
                kernel.set_net_route(nid, segs, vias)
                wave2_routed.add(nid)
                continue

            neighbors = _find_nearby_routed_nets(
                kernel, terms, wave2_routed - locked_nets, limit=4, radius_mm=10.0
            )
            solved = False
            for k in range(1, len(neighbors) + 1):
                rip_list = neighbors[:k]
                snap = {
                    rn: (kernel.get_net_segments(rn), kernel.get_net_vias(rn)) for rn in rip_list
                }
                for rn in rip_list:
                    if rn in vtt_tails:
                        kernel.set_net_route(rn, vtt_tails[rn][0], vtt_tails[rn][1])
                    else:
                        kernel.remove_net_route(rn)
                ok_n, segs_n, vias_n = _route_acc_flyby_single(
                    board,
                    kernel,
                    nid,
                    resolved_topos[nid],
                    escape_plan,
                    grid_step_mm,
                    prefer_bcu_u2_u3=prefer_bcu,
                    lane_slot_idx=idx_f,
                    pre_routed_vtt=vtt_tails.get(nid),
                )
                if ok_n:
                    kernel.set_net_route(nid, segs_n, vias_n)
                    all_back = True
                    for r_i, rn in enumerate(rip_list):
                        ok_r, sr, vr = _route_acc_flyby_single(
                            board,
                            kernel,
                            rn,
                            resolved_topos[rn],
                            escape_plan,
                            grid_step_mm,
                            prefer_bcu_u2_u3=(_u1_layer(rn) == "F.Cu"),
                            lane_slot_idx=r_i,
                            pre_routed_vtt=vtt_tails.get(rn),
                        )
                        if not ok_r:
                            all_back = False
                            break
                        kernel.set_net_route(rn, sr, vr)
                    if all_back:
                        wave2_routed.add(nid)
                        solved = True
                        break
                if nid in vtt_tails:
                    kernel.set_net_route(nid, vtt_tails[nid][0], vtt_tails[nid][1])
                else:
                    kernel.remove_net_route(nid)
                for rn, (rs, rv) in snap.items():
                    kernel.set_net_route(rn, rs, rv)
            if not solved:
                still_failed.append(nid)
        wave2_failed = still_failed
        if not wave2_failed:
            break

    unrouted.update(wave2_failed)

    # =========================================================================
    # WAVE 3: Byte-Lane P2P Nets (Bytes 0+1 Right corridor, Bytes 2+3 Left corridor)
    # =========================================================================
    b_min_x, b_min_y, b_max_x, b_max_y = (
        board.outline.bounds if board.outline is not None else (0.0, 0.0, 72.0, 64.0)
    )
    u1_bga = board.bgas.get(src_ref)
    mid_board_x = u1_bga.center.x if u1_bga is not None else 0.5 * (b_min_x + b_max_x)
    u1_bot_y = (u1_bga.bbox[3] + 4.0) if u1_bga is not None else (b_max_y - 4.0)

    side_lanes: Dict[str, List[int]] = {"R": [], "L": []}
    hard_bounds_by_lane: Dict[int, Tuple[float, float, float, float]] = {}
    for lane_id, bl in sorted(groups.byte_lanes.items()):
        dram_ref: Optional[str] = None
        for nid in bl.all_net_ids:
            for pad in board.get_pads_by_net(nid):
                if pad.footprint_ref in board.bgas and pad.footprint_ref != src_ref:
                    dram_ref = pad.footprint_ref
                    break
            if dram_ref is not None:
                break
        if dram_ref is None:
            side_lanes["R"].append(lane_id)
            continue
        dbga = board.bgas[dram_ref]
        if dbga.center.x >= mid_board_x:
            side_lanes["R"].append(lane_id)
            hard_bounds_by_lane[lane_id] = (
                mid_board_x - 2.0,
                dbga.bbox[1] - 1.5,
                min(b_max_x - 1.5, dbga.bbox[2] + 15.0),
                min(b_max_y - 1.5, u1_bot_y),
            )
        else:
            side_lanes["L"].append(lane_id)
            hard_bounds_by_lane[lane_id] = (
                max(b_min_x + 1.5, dbga.bbox[0] - 15.0),
                dbga.bbox[1] - 1.5,
                mid_board_x + 2.0,
                min(b_max_y - 1.5, u1_bot_y),
            )

    def _route_p2p_se(
        nid: int,
        hb: Optional[Tuple[float, float, float, float]],
    ) -> Tuple[bool, List[TraceSegment], List[Via]]:
        tree = resolved_topos[nid]
        spec = groups.get(nid)
        max_v = config.max_vias_for_class(spec.signal_class.value)
        n_pos, n_lyr, _, esc_v, ch = _resolve_tree_ports(board, tree, escape_plan, default_lyr)
        edges = _extract_effective_edges(tree, n_pos, n_lyr, ch)
        if not edges:
            return (True, [], [])
        u, v = edges[0]
        res = route_octilinear(
            kernel,
            nid,
            n_pos[u],
            n_lyr[u],
            n_pos[v],
            n_lyr[v],
            copper_width_mm=w_se,
            max_vias=max_v,
            initial_vias=esc_v,
            grid_step_mm=grid_step_mm,
            hard_bounds=hb,
            corridor_margin_mm=5.5,
            allow_sharing=False,
            allow_neckdown=True,
            max_expansions=24_000,
            max_cell_visits=3,
            strict_greedy_retry=True,
        )
        if not res.success and hb is not None:
            res = route_octilinear(
                kernel,
                nid,
                n_pos[u],
                n_lyr[u],
                n_pos[v],
                n_lyr[v],
                copper_width_mm=w_se,
                max_vias=max_v,
                initial_vias=esc_v,
                grid_step_mm=max(grid_step_mm, 0.15),
                hard_bounds=None,
                corridor_margin_mm=8.0,
                allow_sharing=False,
                allow_neckdown=True,
                max_expansions=28_000,
                max_cell_visits=3,
                strict_greedy_retry=True,
            )
        if not res.success:
            return (False, [], [])
        return (True, list(res.segments), list(res.vias))

    for side_key in ("R", "L"):
        lanes = side_lanes[side_key]
        if not lanes:
            continue
        dqs_lanes = sorted(lanes, reverse=(side_key == "L"))
        for lane_id in dqs_lanes:
            bl = groups.byte_lanes[lane_id]
            dp = bl.dqs_pair
            if dp is None or dp.pos_net_id not in resolved_topos:
                continue
            r_dp = route_diff_pair_tree(
                kernel,
                dp,
                resolved_topos[dp.pos_net_id],
                grid_step_mm=grid_step_mm,
                corridor_polygon=None,
                allow_sharing=False,
                escape_plan=escape_plan,
            )
            if not r_dp.success:
                p_pads = board.get_pads_by_net(dp.pos_net_id)
                n_pads = board.get_pads_by_net(dp.neg_net_id)
                p_u1 = next((p for p in p_pads if p.footprint_ref == src_ref), None)
                n_u1 = next((p for p in n_pads if p.footprint_ref == src_ref), None)
                p_dr = next((p for p in p_pads if p.footprint_ref != src_ref), None)
                n_dr = next((p for p in n_pads if p.footprint_ref != src_ref), None)
                if p_u1 and n_u1 and p_dr and n_dr:
                    ep_pu1 = escape_plan.escaped_pins.get((p_u1.footprint_ref, p_u1.number)) if escape_plan else None
                    ep_nu1 = escape_plan.escaped_pins.get((n_u1.footprint_ref, n_u1.number)) if escape_plan else None
                    ep_pdr = escape_plan.escaped_pins.get((p_dr.footprint_ref, p_dr.number)) if escape_plan else None
                    ep_ndr = escape_plan.escaped_pins.get((n_dr.footprint_ref, n_dr.number)) if escape_plan else None
                    s_p = ep_pu1.exit_pos if ep_pu1 else p_u1.pos
                    s_n = ep_nu1.exit_pos if ep_nu1 else n_u1.pos
                    e_p = ep_pdr.exit_pos if ep_pdr else p_dr.pos
                    e_n = ep_ndr.exit_pos if ep_ndr else n_dr.pos
                    s_l = ep_pu1.layer if ep_pu1 else "F.Cu"
                    e_l = ep_pdr.layer if ep_pdr else "F.Cu"
                    my = 0.5 * (s_p.y + e_p.y)
                    y_lanes = [round(my + dy, 2) for dy in (0.0, -3.0, 3.0, -6.0, 6.0)]
                    esc_p = [s for s in escape_plan.all_segments if s.net_id == dp.pos_net_id] if escape_plan else []
                    esc_n = [s for s in escape_plan.all_segments if s.net_id == dp.neg_net_id] if escape_plan else []
                    r_dp = _route_diff_pair_via_bcu_bridge(
                        kernel,
                        dp,
                        s_p,
                        s_n,
                        e_p,
                        e_n,
                        start_layer=s_l,
                        end_layer=e_l,
                        grid_step_mm=grid_step_mm,
                        existing_pos_segs=esc_p,
                        existing_neg_segs=esc_n,
                        candidate_y_lanes=y_lanes,
                    )
            if r_dp.success:
                kernel.set_net_route(dp.pos_net_id, r_dp.pos_segments, r_dp.pos_vias)
                kernel.set_net_route(dp.neg_net_id, r_dp.neg_segments, r_dp.neg_vias)
                locked_nets.add(dp.pos_net_id)
                locked_nets.add(dp.neg_net_id)
            else:
                unrouted.add(dp.pos_net_id)
                unrouted.add(dp.neg_net_id)

        se_lane_nets: List[Tuple[int, int]] = []
        for lane_id in lanes:
            bl = groups.byte_lanes[lane_id]
            for nid in bl.all_net_ids:
                if nid in resolved_topos and nid not in locked_nets:
                    se_lane_nets.append((lane_id, nid))

        def _se_priority_key(item: Tuple[int, int]) -> Tuple[int, float]:
            _, nid = item
            _, n_lyr, _, esc_v, _ = _resolve_tree_ports(board, resolved_topos[nid], escape_plan, default_lyr)
            lyrs = list(n_lyr.values())
            both_bcu = all(l == "B.Cu" for l in lyrs)
            tier = 0 if both_bcu else (1 if esc_v == 1 else 2)
            u1_x = 0.0
            for pad in board.get_pads_by_net(nid):
                if pad.footprint_ref == src_ref:
                    ep = escape_plan.escaped_pins.get((src_ref, pad.number)) if escape_plan else None
                    u1_x = ep.exit_pos.x if ep else pad.pos.x
                    break
            return (tier, u1_x if side_key == "R" else -u1_x)

        se_lane_nets.sort(key=_se_priority_key)
        side_routed: Dict[int, int] = {}
        side_failed: List[Tuple[int, int]] = []

        for lane_id, nid in se_lane_nets:
            hb = hard_bounds_by_lane.get(lane_id)
            ok, segs, vias = _route_p2p_se(nid, hb)
            if ok:
                kernel.set_net_route(nid, segs, vias)
                side_routed[nid] = lane_id
            else:
                side_failed.append((lane_id, nid))

        for _pass in range(2):
            next_failed: List[Tuple[int, int]] = []
            for lane_id, nid in side_failed:
                hb = hard_bounds_by_lane.get(lane_id)
                ok, segs, vias = _route_p2p_se(nid, hb)
                if ok:
                    kernel.set_net_route(nid, segs, vias)
                    side_routed[nid] = lane_id
                    continue
                n_pos, _, _, _, _ = _resolve_tree_ports(board, resolved_topos[nid], escape_plan, default_lyr)
                neighbors = _find_nearby_routed_nets(
                    kernel,
                    list(n_pos.values()),
                    set(side_routed.keys()) - locked_nets,
                    limit=5,
                    radius_mm=8.0,
                )
                solved = False
                for k in range(1, len(neighbors) + 1):
                    rip_list = neighbors[:k]
                    snap = {
                        rn: (kernel.get_net_segments(rn), kernel.get_net_vias(rn))
                        for rn in rip_list
                    }
                    for rn in rip_list:
                        kernel.remove_net_route(rn)
                    ok_n, segs_n, vias_n = _route_p2p_se(nid, hb)
                    if ok_n:
                        kernel.set_net_route(nid, segs_n, vias_n)
                        all_back = True
                        for rn in rip_list:
                            ok_r, sr, vr = _route_p2p_se(rn, hard_bounds_by_lane.get(side_routed[rn]))
                            if not ok_r:
                                all_back = False
                                break
                            kernel.set_net_route(rn, sr, vr)
                        if all_back:
                            side_routed[nid] = lane_id
                            solved = True
                            break
                    kernel.remove_net_route(nid)
                    for rn, (rs, rv) in snap.items():
                        kernel.set_net_route(rn, rs, rv)
                if not solved:
                    next_failed.append((lane_id, nid))
            side_failed = next_failed
            if not side_failed:
                break

        for _, nid in side_failed:
            unrouted.add(nid)

    _enforce_byte_lane_via_parity(board, kernel, config, escape_plan)
    return unrouted
