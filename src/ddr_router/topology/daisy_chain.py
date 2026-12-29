"""Daisy-chain topology synthesizer (zero-stub direct pin-to-pin sequential chain)."""

from __future__ import annotations

from typing import Dict, List

from ..config.schema import RouterConfig
from ..model.board import BoardModel
from ..model.solution import TopologyEdge, TopologyNode, TopologyTree
from .base import NetTerminals, attach_other_pads


def synthesize_daisy_chain(
    net_id: int,
    net_name: str,
    terminals: NetTerminals,
    config: RouterConfig,
    board: BoardModel,
    *,
    bus_index: int = 0,
    bus_count: int = 1,
) -> TopologyTree:
    """Synthesize a direct zero-stub pin-to-pin chain ``U1 -> U2 -> U3 (-> VTT)``."""
    assert terminals.source_pad is not None and terminals.dram_pads
    src = terminals.source_pad
    drams = terminals.dram_pads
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

    prev_id = root_id
    for idx, dpad in enumerate(drams):
        pin_id = f"{dpad.footprint_ref}.{dpad.number}"
        nodes[pin_id] = TopologyNode(
            node_id=pin_id,
            kind="dram_pin",
            pos=dpad.pos,
            footprint_ref=dpad.footprint_ref,
            pad_number=dpad.number,
        )
        # Prefer L1 on inter-DRAM hops so total vias stay <= 2 on 4-layer stackup
        edges.append(
            TopologyEdge(
                parent_id=prev_id,
                child_id=pin_id,
                max_stub_mm=0.0,
                layer_hint="F.Cu" if idx > 0 else None,
            )
        )
        prev_id = pin_id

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
                parent_id=prev_id,
                child_id=vtt_id,
                max_stub_mm=vtt_cfg.max_distance_after_last_dram_mm,
                layer_hint="F.Cu",
            )
        )

    attach_other_pads(nodes, edges, terminals.other_pads)
    return TopologyTree(
        net_id=net_id,
        net_name=net_name,
        topology_mode="daisy_chain",
        root_id=root_id,
        nodes=nodes,
        edges=edges,
    )
