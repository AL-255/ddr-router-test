"""Multidrop topology synthesizer (rectilinear Steiner spine + bounded-stub taps)."""

from __future__ import annotations

from typing import Dict, List, Optional

from ..config.schema import RouterConfig
from ..model.board import BoardModel
from ..model.geometry import Point2D
from ..model.solution import TopologyEdge, TopologyNode, TopologyTree
from .base import NetTerminals, bus_stagger_pitch_mm


def synthesize_multidrop(
    net_id: int,
    net_name: str,
    terminals: NetTerminals,
    config: RouterConfig,
    board: BoardModel,
    *,
    bus_index: int = 0,
    bus_count: int = 1,
    max_stub_override: Optional[float] = None,
) -> TopologyTree:
    """Synthesize a rectilinear Steiner trunk-and-branch multidrop tree.

    Drops orthogonal stubs capped by ``max_stub_length_mm`` from a shared
    rectilinear spine into each DRAM load (and optional VTT resistor).
    """
    assert terminals.source_pad is not None and terminals.dram_pads
    src = terminals.source_pad
    drams = list(terminals.dram_pads)
    max_stub = (
        max_stub_override
        if max_stub_override is not None
        else config.topology.addr_cmd_ctrl_clock.max_stub_length_mm
    )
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

    # Choose spine orientation along the longer span of DRAM pads (horizontal or vertical)
    xs = [p.pos.x for p in drams]
    ys = [p.pos.y for p in drams]
    horizontal_spine = (max(xs) - min(xs)) >= (max(ys) - min(ys))

    if horizontal_spine:
        med_y = sorted(ys)[len(ys) // 2]
        # Shift spine slightly toward source U1 while clamping stub length <= 0.75 * max_stub
        sign = 1.0 if src.pos.y > med_y else -1.0
        max_off = min(1.5, 0.75 * max_stub)
        slots = max(1, int(max_off / max(pitch * 0.5, 0.25)))
        offset = 0.25 + (bus_index % slots) * ((max_off - 0.25) / max(1, slots))
        spine_y = round(med_y + sign * min(offset, max_off), 4)

        ordered = sorted(drams, key=lambda p: p.pos.x)
        # Entry Steiner point where source trunk meets the horizontal spine
        entry_x = round(min(max(src.pos.x, ordered[0].pos.x), ordered[-1].pos.x), 4)
        entry_id = f"md_entry_{net_id}"
        nodes[entry_id] = TopologyNode(
            node_id=entry_id,
            kind="steiner_branch",
            pos=Point2D(entry_x, spine_y),
        )
        edges.append(TopologyEdge(parent_id=root_id, child_id=entry_id))

        # Split ordered DRAMs left and right of entry_x along the spine
        left_drams = [p for p in ordered if p.pos.x <= entry_x][::-1]
        right_drams = [p for p in ordered if p.pos.x > entry_x]
        for branch in (left_drams, right_drams):
            prev = entry_id
            for dpad in branch:
                tap_id = f"md_tap_{net_id}_{dpad.footprint_ref}"
                pin_id = f"{dpad.footprint_ref}.{dpad.number}"
                # Clamp tap_y so |tap_y - dpad.pos.y| <= max_stub
                dy = spine_y - dpad.pos.y
                clamped_y = (
                    dpad.pos.y + (max_stub * 0.85 if dy > 0 else -max_stub * 0.85)
                    if abs(dy) > max_stub * 0.9
                    else spine_y
                )
                nodes[tap_id] = TopologyNode(
                    node_id=tap_id,
                    kind="steiner_branch",
                    pos=Point2D(round(dpad.pos.x, 4), round(clamped_y, 4)),
                )
                nodes[pin_id] = TopologyNode(
                    node_id=pin_id,
                    kind="dram_pin",
                    pos=dpad.pos,
                    footprint_ref=dpad.footprint_ref,
                    pad_number=dpad.number,
                )
                edges.append(TopologyEdge(parent_id=prev, child_id=tap_id))
                edges.append(
                    TopologyEdge(parent_id=tap_id, child_id=pin_id, max_stub_mm=max_stub)
                )
                prev = tap_id
    else:
        med_x = sorted(xs)[len(xs) // 2]
        sign = 1.0 if src.pos.x > med_x else -1.0
        max_off = min(1.5, 0.75 * max_stub)
        spine_x = round(med_x + sign * min(0.5, max_off), 4)
        ordered = sorted(drams, key=lambda p: p.pos.y)
        entry_y = round(min(max(src.pos.y, ordered[0].pos.y), ordered[-1].pos.y), 4)
        entry_id = f"md_entry_{net_id}"
        nodes[entry_id] = TopologyNode(
            node_id=entry_id,
            kind="steiner_branch",
            pos=Point2D(spine_x, entry_y),
        )
        edges.append(TopologyEdge(parent_id=root_id, child_id=entry_id))
        prev = entry_id
        for dpad in ordered:
            tap_id = f"md_tap_{net_id}_{dpad.footprint_ref}"
            pin_id = f"{dpad.footprint_ref}.{dpad.number}"
            nodes[tap_id] = TopologyNode(
                node_id=tap_id,
                kind="steiner_branch",
                pos=Point2D(spine_x, round(dpad.pos.y, 4)),
            )
            nodes[pin_id] = TopologyNode(
                node_id=pin_id,
                kind="dram_pin",
                pos=dpad.pos,
                footprint_ref=dpad.footprint_ref,
                pad_number=dpad.number,
            )
            edges.append(TopologyEdge(parent_id=prev, child_id=tap_id))
            edges.append(
                TopologyEdge(parent_id=tap_id, child_id=pin_id, max_stub_mm=max_stub)
            )
            prev = tap_id

    if vtt_cfg.enabled and terminals.vtt_pads:
        vpad = terminals.vtt_pads[0]
        nearest_tap = min(
            (n for n in nodes.values() if n.kind == "steiner_branch"),
            key=lambda n: n.pos.distance_to(vpad.pos),
        )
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
                parent_id=nearest_tap.node_id,
                child_id=vtt_id,
                max_stub_mm=vtt_cfg.max_distance_after_last_dram_mm,
            )
        )

    return TopologyTree(
        net_id=net_id,
        net_name=net_name,
        topology_mode="multidrop",
        root_id=root_id,
        nodes=nodes,
        edges=edges,
    )
