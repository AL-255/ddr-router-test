"""Star topology synthesizer (constrained minimax hub + staggered equal-length spokes)."""

from __future__ import annotations

import math
from typing import Dict, List

import numpy as np
from scipy.optimize import minimize

from ..config.schema import RouterConfig
from ..model.board import BoardModel
from ..model.geometry import Point2D
from ..model.solution import TopologyEdge, TopologyNode, TopologyTree
from .base import NetTerminals, attach_other_pads, bus_stagger_pitch_mm, project_point_outside_courtyards


def synthesize_star(
    net_id: int,
    net_name: str,
    terminals: NetTerminals,
    config: RouterConfig,
    board: BoardModel,
    *,
    bus_index: int = 0,
    bus_count: int = 1,
) -> TopologyTree:
    """Synthesize a Star topology with a staggered minimax central hub and equal spokes."""
    assert terminals.source_pad is not None and terminals.dram_pads
    src = terminals.source_pad
    drams = terminals.dram_pads
    pitch = bus_stagger_pitch_mm(config)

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

    if len(drams) == 1:
        dpad = drams[0]
        pid = f"{dpad.footprint_ref}.{dpad.number}"
        nodes[pid] = TopologyNode(
            node_id=pid,
            kind="dram_pin",
            pos=dpad.pos,
            footprint_ref=dpad.footprint_ref,
            pad_number=dpad.number,
        )
        edges.append(TopologyEdge(parent_id=root_id, child_id=pid))
        return TopologyTree(
            net_id=net_id,
            net_name=net_name,
            topology_mode="star",
            root_id=root_id,
            nodes=nodes,
            edges=edges,
        )

    # Anchor minimax hub around DRAM footprint centroids (avoiding per-pad jitter)
    # so all 26 ACC+CK star hubs are strictly staggered by >= 3W!
    dram_pts = np.array(
        [
            [
                board.bgas[p.footprint_ref].center.x if p.footprint_ref in board.bgas else p.pos.x,
                board.bgas[p.footprint_ref].center.y if p.footprint_ref in board.bgas else p.pos.y,
            ]
            for p in drams
        ],
        dtype=float,
    )
    src_c = board.bgas[src.footprint_ref].center if src.footprint_ref in board.bgas else src.pos
    src_pt = np.array([src_c.x, src_c.y], dtype=float)
    centroid = np.mean(dram_pts, axis=0)
    x0 = 0.60 * centroid + 0.40 * src_pt

    # Solve minimax hub: minimize max_k ||H - P_k||_2 + 0.25 * ||H - P_src||_2
    def _obj(xy: np.ndarray) -> float:
        d_drams = np.hypot(dram_pts[:, 0] - xy[0], dram_pts[:, 1] - xy[1])
        d_src = float(np.hypot(src_pt[0] - xy[0], src_pt[1] - xy[1]))
        return float(np.max(d_drams)) + 0.25 * d_src

    res = minimize(_obj, x0, method="Nelder-Mead", options={"xatol": 1e-2, "fatol": 1e-2})
    hx, hy = float(res.x[0]), float(res.x[1])

    # Stagger star hubs by >= 3W along the axis toward/away from U1 so 26 hubs never collide
    vx, vy = float(src_pt[0] - centroid[0]), float(src_pt[1] - centroid[1])
    vlen = math.hypot(vx, vy)
    ux, uy = (vx / vlen, vy / vlen) if vlen > 1e-6 else (0.0, 1.0)
    stagger = (bus_index - 0.5 * (bus_count - 1)) * pitch
    hub_pos = project_point_outside_courtyards(
        Point2D(hx + ux * stagger, hy + uy * stagger),
        board,
        margin_mm=0.60,
        prefer_dir=(ux, uy),
    )

    hub_id = f"star_hub_{net_id}"
    nodes[hub_id] = TopologyNode(
        node_id=hub_id,
        kind="steiner_branch",
        pos=hub_pos,
    )
    edges.append(TopologyEdge(parent_id=root_id, child_id=hub_id))

    bal_group = f"STAR_BAL_{net_id}"
    for dpad in drams:
        pid = f"{dpad.footprint_ref}.{dpad.number}"
        nodes[pid] = TopologyNode(
            node_id=pid,
            kind="dram_pin",
            pos=dpad.pos,
            footprint_ref=dpad.footprint_ref,
            pad_number=dpad.number,
        )
        edges.append(
            TopologyEdge(parent_id=hub_id, child_id=pid, balance_group_id=bal_group)
        )

    # Attach optional VTT termination resistors to nearest DRAM leaf
    vtt_cfg = config.topology.addr_cmd_ctrl_clock.vtt_termination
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
        topology_mode="star",
        root_id=root_id,
        nodes=nodes,
        edges=edges,
    )
