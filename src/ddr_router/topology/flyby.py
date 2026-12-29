"""Fly-by topology synthesizer (U1 -> U2 -> U3 -> VTT with bounded short tap stubs)."""

from __future__ import annotations

import math
from typing import Dict, List

from ..config.schema import RouterConfig
from ..model.board import BoardModel
from ..model.geometry import Point2D
from ..model.solution import TopologyEdge, TopologyNode, TopologyTree
from .base import NetTerminals, attach_other_pads, bus_stagger_pitch_mm


def synthesize_flyby(
    net_id: int,
    net_name: str,
    terminals: NetTerminals,
    config: RouterConfig,
    board: BoardModel,
    *,
    bus_index: int = 0,
    bus_count: int = 1,
) -> TopologyTree:
    """Synthesize a monotonic Fly-by trunk visiting DRAMs in order and ending at VTT.

    For each DRAM ``U_k``, places a trunk tap node ``t_k`` strictly within
    ``<= max_stub_length_mm`` (targeting ``<= 1.0 mm``) of the DRAM ball so the
    main trunk forms an orderly, staggered parallel bus without stub ringing.
    """
    assert terminals.source_pad is not None and terminals.dram_pads
    src = terminals.source_pad
    drams = terminals.dram_pads
    max_stub = config.topology.addr_cmd_ctrl_clock.max_stub_length_mm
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

    # Determine perpendicular offset direction away from source (toward DRAM ACC edge)
    dram_cx = sum(p.pos.x for p in drams) / len(drams)
    dram_cy = sum(p.pos.y for p in drams) / len(drams)
    if len(drams) >= 2:
        ax = drams[-1].pos.x - drams[0].pos.x
        ay = drams[-1].pos.y - drams[0].pos.y
        alen = math.hypot(ax, ay)
        if alen > 1e-6:
            # Perpendicular to DRAM array axis, pointing away from source U1
            nx, ny = -ay / alen, ax / alen
            if nx * (dram_cx - src.pos.x) + ny * (dram_cy - src.pos.y) < 0:
                nx, ny = -nx, -ny
        else:
            nx, ny = 0.0, -1.0
    else:
        dx = dram_cx - src.pos.x
        dy = dram_cy - src.pos.y
        dlen = math.hypot(dx, dy) or 1.0
        nx, ny = dx / dlen, dy / dlen

    # Bounded tap offset clears neighboring pads under 3W spacing while strictly <= max_stub
    pitch = bus_stagger_pitch_mm(config)
    se_w = config.se_width("F.Cu")
    min_3w_clear = 0.30 + 0.5 * se_w + (config.spacing_rules.intra_group_kw - 1.0) * se_w
    min_tap_off = min(max(0.95, min_3w_clear), max_stub * 0.70)
    max_tap_off = min(1.80, max_stub * 0.90)
    band_slots = max(1, int((max_tap_off - min_tap_off) / max(pitch * 0.5, 0.20)) + 1)
    tap_offset = min_tap_off + (bus_index % band_slots) * (
        (max_tap_off - min_tap_off) / max(1, band_slots)
    )
    tap_offset = min(tap_offset, max_tap_off)

    prev_trunk_id = root_id
    for idx, dpad in enumerate(drams):
        tap_id = f"tap_{net_id}_{idx}_{dpad.footprint_ref}"
        pin_id = f"{dpad.footprint_ref}.{dpad.number}"

        tap_pos = Point2D(
            round(dpad.pos.x + nx * tap_offset, 4),
            round(dpad.pos.y + ny * tap_offset, 4),
        )
        nodes[tap_id] = TopologyNode(
            node_id=tap_id,
            kind="steiner_branch",
            pos=tap_pos,
        )
        nodes[pin_id] = TopologyNode(
            node_id=pin_id,
            kind="dram_pin",
            pos=dpad.pos,
            footprint_ref=dpad.footprint_ref,
            pad_number=dpad.number,
        )

        # Trunk segment (prefer F.Cu on DRAM-to-DRAM fly-by hops to respect <= 2 via cap)
        layer_hint = "F.Cu" if idx > 0 else None
        edges.append(
            TopologyEdge(
                parent_id=prev_trunk_id,
                child_id=tap_id,
                layer_hint=layer_hint,
            )
        )
        # Ultra-short tap stub to DRAM ball
        edges.append(
            TopologyEdge(
                parent_id=tap_id,
                child_id=pin_id,
                max_stub_mm=max_stub,
                layer_hint="F.Cu",
            )
        )
        prev_trunk_id = tap_id

    # Attach VTT termination resistor at the end of the fly-by chain
    if vtt_cfg.enabled and terminals.vtt_pads:
        vpad = terminals.vtt_pads[0]
        vtt_id = f"{vpad.footprint_ref}.{vpad.number}"
        nodes[vtt_id] = TopologyNode(
            node_id=vtt_id,
            kind="vtt_pin",
            pos=vpad.pos,
            footprint_ref=vpad.footprint_ref,
            pad_number=vpad.number,
        )
        edges.append(
            TopologyEdge(
                parent_id=prev_trunk_id,
                child_id=vtt_id,
                max_stub_mm=vtt_cfg.max_distance_after_last_dram_mm,
                layer_hint="F.Cu",
            )
        )

    attach_other_pads(nodes, edges, terminals.other_pads)
    return TopologyTree(
        net_id=net_id,
        net_name=net_name,
        topology_mode="fly_by",
        root_id=root_id,
        nodes=nodes,
        edges=edges,
    )
