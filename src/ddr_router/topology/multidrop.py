"""Multidrop topology synthesizer (rectilinear Steiner spine + bounded-stub taps)."""

from __future__ import annotations

from typing import Dict, List, Optional

from ..config.schema import RouterConfig
from ..model.board import BoardModel
from ..model.geometry import Point2D
from ..model.solution import TopologyEdge, TopologyNode, TopologyTree
from .base import NetTerminals, attach_other_pads, bus_stagger_pitch_mm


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
        # Place the multidrop spine on the SoC-facing side of the DRAM row so U1 trunks
        # enter cleanly without piercing through the DRAM pads or VTT termination row.
        # Put CK closest to the DRAMs (smallest offset) and step ACC lanes outward toward U1
        # so left-going branches nest planarly with 0 vias while right-going branches need <=2 vias.
        sign = 1.0 if src.pos.y > med_y else -1.0
        se_w = config.se_width("F.Cu")
        lane_step = max(pitch, 0.55)
        min_off = min(max(0.75, 0.30 + 0.5 * se_w + (config.spacing_rules.intra_group_kw - 1.0) * se_w), 0.45 * max_stub)
        max_off = min(2.35, 0.94 * max_stub)
        spec = board.ddr_groups.get(net_id)
        if spec.signal_class.value == "DDR_CK":
            offset = min_off
        else:
            acc_min_off = min(
                max_off,
                min_off + max(0.75, (config.spacing_rules.ck_to_other_kw - 1.0) * se_w + se_w),
            )
            slots = max(1, int((max_off - acc_min_off) / lane_step) + 1)
            # Higher bus_index (closer to CK) sits closer to DRAMs so branches nest cleanly
            rev_idx = max(0, (bus_count - 1) - bus_index)
            offset = min(max_off, acc_min_off + (rev_idx % slots) * lane_step)
        spine_y = round(med_y + sign * min(offset, max_off), 4)

        ordered = sorted(drams, key=lambda p: p.pos.x)
        # Place entry Steiner point ON the spine side (same y = spine_y) in the open corridor
        # between U2 and U3 so left/right branches run cleanly along spine_y without crossing
        # back through the DRAM bus corridor twice.
        mid_span_x = 0.5 * (ordered[0].pos.x + ordered[-1].pos.x)
        raw_entry_x = 0.5 * (min(max(src.pos.x, ordered[0].pos.x + 2.0), ordered[-1].pos.x - 2.0) + mid_span_x)
        entry_id = f"md_entry_{net_id}"
        nodes[entry_id] = TopologyNode(
            node_id=entry_id,
            kind="steiner_branch",
            pos=Point2D(round(raw_entry_x, 4), spine_y),
        )
        edges.append(TopologyEdge(parent_id=root_id, child_id=entry_id))

        # Split ordered DRAMs left and right of raw_entry_x along the spine
        left_drams = [p for p in ordered if p.pos.x <= raw_entry_x][::-1]
        right_drams = [p for p in ordered if p.pos.x > raw_entry_x]
        if not left_drams:
            left_drams = [right_drams.pop(0)]
        elif not right_drams:
            right_drams = [left_drams.pop(0)]
        for branch in (left_drams, right_drams):
            prev = entry_id
            for dpad in branch:
                tap_id = f"md_tap_{net_id}_{dpad.footprint_ref}"
                pin_id = f"{dpad.footprint_ref}.{dpad.number}"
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
        nearest_dram = min(
            (n for n in nodes.values() if n.kind == "dram_pin"),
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
                parent_id=nearest_dram.node_id,
                child_id=vtt_id,
                max_stub_mm=vtt_cfg.max_distance_after_last_dram_mm,
            )
        )

    attach_other_pads(nodes, edges, terminals.other_pads)
    return TopologyTree(
        net_id=net_id,
        net_name=net_name,
        topology_mode="multidrop",
        root_id=root_id,
        nodes=nodes,
        edges=edges,
    )
