"""Balanced binary T-topology / H-tree synthesizer with >=3W staggered branch points."""

from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

from ..config.schema import RouterConfig
from ..model.board import BoardModel, Pad
from ..model.geometry import Point2D
from ..model.solution import TopologyEdge, TopologyNode, TopologyTree
from .base import NetTerminals, attach_other_pads, bus_stagger_pitch_mm, project_point_outside_courtyards


def synthesize_t_topology(
    net_id: int,
    net_name: str,
    terminals: NetTerminals,
    config: RouterConfig,
    board: BoardModel,
    *,
    bus_index: int = 0,
    bus_count: int = 1,
) -> TopologyTree:
    """Synthesize a recursive balanced binary T-branch / H-tree topology.

    Split points ``M`` lie on the perpendicular bisector of each child pair so
    left/right branches are geometrically equidistant (``|M-A| == |M-B|``) while
    staggered along the bisector by ``>= 3W`` across the 26 ACC+CK nets so split
    nodes never collide at a single coordinate.
    """
    assert terminals.source_pad is not None and terminals.dram_pads
    src = terminals.source_pad
    drams = list(terminals.dram_pads)
    pitch = bus_stagger_pitch_mm(config)
    vtt_cfg = config.topology.addr_cmd_ctrl_clock.vtt_termination

    root_id = f"{src.footprint_ref}.{src.number}"
    nodes: Dict[str, TopologyNode] = {
        root_id: TopologyNode(
            node_id=root_id,
            kind="source_pin",
            pos=src.pos,
            footprint_ref=src.footprint_ref,
            pad_number=src.number,
        )
    }
    edges: List[TopologyEdge] = []
    split_counter = [0]

    def _build_subtree(
        subset: Sequence[Pad],
        parent_ref_pos: Point2D,
        level: int,
    ) -> Tuple[str, Point2D]:
        if len(subset) == 1:
            pad = subset[0]
            pid = f"{pad.footprint_ref}.{pad.number}"
            nodes[pid] = TopologyNode(
                node_id=pid,
                kind="dram_pin",
                pos=pad.pos,
                footprint_ref=pad.footprint_ref,
                pad_number=pad.number,
            )
            return pid, pad.pos

        mid = len(subset) // 2
        left_sub = subset[:mid]
        right_sub = subset[mid:]

        # Anchor stagger center to shared DRAM footprint centroids (not individual pad jitter)
        # so consecutive bus_index split points are guaranteed >= 3W apart along the bisector!
        left_centers = [
            board.bgas[p.footprint_ref].center if p.footprint_ref in board.bgas else p.pos
            for p in left_sub
        ]
        right_centers = [
            board.bgas[p.footprint_ref].center if p.footprint_ref in board.bgas else p.pos
            for p in right_sub
        ]
        src_center = (
            board.bgas[src.footprint_ref].center
            if (level == 0 and src.footprint_ref in board.bgas)
            else parent_ref_pos
        )
        clx = sum(c.x for c in left_centers) / len(left_centers)
        cly = sum(c.y for c in left_centers) / len(left_centers)
        crx = sum(c.x for c in right_centers) / len(right_centers)
        cry = sum(c.y for c in right_centers) / len(right_centers)

        mid_x = 0.5 * (clx + crx)
        mid_y = 0.5 * (cly + cry)
        dx = crx - clx
        dy = cry - cly
        span = math.hypot(dx, dy)
        if span > 1e-6:
            bx, by = -dy / span, dx / span
            if bx * (src_center.x - mid_x) + by * (src_center.y - mid_y) < 0:
                bx, by = -bx, -by
        else:
            bx, by = 0.0, 1.0

        proj_dist = max(
            3.0,
            0.30 * ((src_center.x - mid_x) * bx + (src_center.y - mid_y) * by),
        )
        # Stagger high-index nets (e.g. rightmost CK) closest to DRAMs so their F.Cu left
        # branch sits above lower-index ACC trunks instead of slicing across them.
        # Add extra 5W guard separation for DDR_CK so adjacent ACC split nodes sit cleanly outside CK's 5W halo.
        spec = board.ddr_groups.get(net_id)
        ck_extra = 0.70 if spec.signal_class.value == "DDR_CK" else 0.0
        m_along = proj_dist - (bus_index - 0.5 * (bus_count - 1)) * pitch - ck_extra
        raw_m = Point2D(mid_x + bx * m_along, mid_y + by * m_along)
        m_pos = project_point_outside_courtyards(raw_m, board, margin_mm=0.60, prefer_dir=(bx, by))

        left_id, left_pos = _build_subtree(left_sub, m_pos, level + 1)
        right_id, right_pos = _build_subtree(right_sub, m_pos, level + 1)

        # Re-project M onto the EXACT perpendicular bisector of (left_pos, right_pos)
        # keeping its staggered coordinate along (bx, by) fixed so >= 3W spacing holds!
        alx, aly = left_pos.x, left_pos.y
        arx, ary = right_pos.x, right_pos.y
        adx, ady = arx - alx, ary - aly
        aspan = math.hypot(adx, ady)
        if aspan > 1e-6:
            amx, amy = 0.5 * (alx + arx), 0.5 * (aly + ary)
            abx, aby = -ady / aspan, adx / aspan
            if abx * bx + aby * by < 0:
                abx, aby = -abx, -aby
            # Solve for point on bisector whose projection along (bx, by) matches raw_m
            denom = abx * bx + aby * by
            if abs(denom) > 0.2:
                t_bis = ((raw_m.x - amx) * bx + (raw_m.y - amy) * by) / denom
            else:
                t_bis = (m_pos.x - amx) * abx + (m_pos.y - amy) * aby
            m_pos = Point2D(round(amx + abx * t_bis, 4), round(amy + aby * t_bis, 4))

        split_idx = split_counter[0]
        split_counter[0] += 1
        split_id = f"t_split_{net_id}_{split_idx}"
        bal_group = f"T_BAL_{net_id}_L{level}_{split_idx}"

        nodes[split_id] = TopologyNode(
            node_id=split_id,
            kind="steiner_branch",
            pos=m_pos,
        )
        edges.append(
            TopologyEdge(parent_id=split_id, child_id=left_id, balance_group_id=bal_group)
        )
        edges.append(
            TopologyEdge(parent_id=split_id, child_id=right_id, balance_group_id=bal_group)
        )
        return split_id, m_pos

    top_child_id, _ = _build_subtree(drams, src.pos, level=0)
    edges.append(TopologyEdge(parent_id=root_id, child_id=top_child_id))

    # Attach optional leaf VTT termination resistors to nearest DRAM leaf
    if vtt_cfg.enabled and terminals.vtt_pads:
        for vpad in terminals.vtt_pads:
            nearest_dram = min(drams, key=lambda d: d.pos.distance_to(vpad.pos))
            dram_id = f"{nearest_dram.footprint_ref}.{nearest_dram.number}"
            vtt_id = f"{vpad.footprint_ref}.{vpad.number}"
            if vtt_id not in nodes:
                nodes[vtt_id] = TopologyNode(
                    node_id=vtt_id,
                    kind="vtt_pin",
                    pos=vpad.pos,
                    footprint_ref=vpad.footprint_ref,
                    pad_number=vpad.number,
                )
                edges.append(
                    TopologyEdge(
                        parent_id=dram_id,
                        child_id=vtt_id,
                        max_stub_mm=vtt_cfg.max_distance_after_last_dram_mm,
                        layer_hint="F.Cu",
                    )
                )

    attach_other_pads(nodes, edges, terminals.other_pads)
    return TopologyTree(
        net_id=net_id,
        net_name=net_name,
        topology_mode="t_topology",
        root_id=root_id,
        nodes=nodes,
        edges=edges,
    )
