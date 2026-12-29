"""Multi-topology synthesizer for DDR3/DDR3L buses (Fly-by, T, Daisy, Star, Multidrop, P2P)."""

from __future__ import annotations

from typing import Dict, List, Optional

from ..config.schema import RouterConfig
from ..model.board import BoardModel
from ..model.netlist import DDRNetGroups, SignalClass
from ..model.solution import TopologyTree
from .base import (
    NetTerminals,
    project_point_outside_courtyards,
    resolve_dram_order,
    resolve_net_terminals,
    synthesize_point_to_point,
)
from .daisy_chain import synthesize_daisy_chain
from .flyby import synthesize_flyby
from .multidrop import synthesize_multidrop
from .star import synthesize_star
from .t_topology import synthesize_t_topology


def _bus_sort_key(board: BoardModel, net_id: int, src_ref: str) -> tuple[float, float, str]:
    """Deterministic spatial ordering of ACC/CK nets along the SoC Bank 502 face."""
    pads = [p for p in board.get_pads_by_net(net_id) if p.footprint_ref == src_ref]
    name = board.nets[net_id].name if net_id in board.nets else str(net_id)
    if pads:
        return (round(pads[0].pos.x, 3), round(pads[0].pos.y, 3), name)
    return (0.0, 0.0, name)


def synthesize_topologies(
    board: BoardModel,
    groups: Optional[DDRNetGroups] = None,
    config: Optional[RouterConfig] = None,
) -> Dict[int, TopologyTree]:
    """Synthesize rooted ``TopologyTree`` graphs for all DDR high-speed nets.

    - Byte-lane nets (``DQ``, ``DM``, ``DQS_P/N``) use ``point_to_point``.
    - ``ACC`` and ``CK`` nets use ``config.topology.addr_cmd_ctrl_clock.mode``
      (``fly_by``, ``t_topology``, ``daisy_chain``, ``star``, or ``multidrop``).
    - Async reset nets (``DDR_DRST_B``) use ``config.topology.async_reset.mode``.
    """
    cfg = config if config is not None else RouterConfig()
    grp = groups if groups is not None else board.ddr_groups
    src_ref = cfg.topology.addr_cmd_ctrl_clock.source_ref
    acc_mode = cfg.topology.addr_cmd_ctrl_clock.mode
    rst_mode = cfg.topology.async_reset.mode

    trees: Dict[int, TopologyTree] = {}

    # 1. Point-to-point byte lanes (DQ, DM, DQS)
    for bl in grp.byte_lanes.values():
        for nid in bl.all_net_ids:
            terms = resolve_net_terminals(board, nid, cfg)
            if terms.source_pad is None or not terms.dram_pads:
                continue
            name = board.nets[nid].name
            trees[nid] = synthesize_point_to_point(nid, name, terms)

    # 2. Shared ACC + Clock nets (ordered monotonically for bus staggering)
    shared_ids: List[int] = []
    for cp in grp.clock_pairs:
        shared_ids.extend([cp.pos_net_id, cp.neg_net_id])
    shared_ids.extend(grp.acc_net_ids)
    # Deduplicate while preserving deterministic spatial bus order
    unique_shared = sorted(set(shared_ids), key=lambda nid: _bus_sort_key(board, nid, src_ref))
    bus_count = max(1, len(unique_shared))

    synth_dispatch = {
        "fly_by": synthesize_flyby,
        "t_topology": synthesize_t_topology,
        "daisy_chain": synthesize_daisy_chain,
        "star": synthesize_star,
        "multidrop": synthesize_multidrop,
    }
    if acc_mode not in synth_dispatch:
        raise ValueError(f"Unsupported ACC/CK topology mode: {acc_mode}")
    acc_fn = synth_dispatch[acc_mode]

    for idx, nid in enumerate(unique_shared):
        terms = resolve_net_terminals(board, nid, cfg)
        if terms.source_pad is None or not terms.dram_pads:
            continue
        name = board.nets[nid].name
        trees[nid] = acc_fn(
            nid,
            name,
            terms,
            cfg,
            board,
            bus_index=idx,
            bus_count=bus_count,
        )

    # 3. Async reset nets (DDR_DRST_B)
    rst_fn = synth_dispatch.get(rst_mode, synthesize_multidrop)
    for idx, nid in enumerate(grp.reset_net_ids):
        terms = resolve_net_terminals(board, nid, cfg)
        if terms.source_pad is None or not terms.dram_pads:
            continue
        name = board.nets[nid].name
        if rst_mode == "multidrop":
            trees[nid] = synthesize_multidrop(
                nid,
                name,
                terms,
                cfg,
                board,
                bus_index=bus_count + idx,
                bus_count=bus_count + len(grp.reset_net_ids),
                max_stub_override=cfg.topology.async_reset.max_stub_length_mm,
            )
        else:
            trees[nid] = rst_fn(
                nid,
                name,
                terms,
                cfg,
                board,
                bus_index=bus_count + idx,
                bus_count=bus_count + len(grp.reset_net_ids),
            )

    return trees


__all__ = [
    "NetTerminals",
    "project_point_outside_courtyards",
    "resolve_dram_order",
    "resolve_net_terminals",
    "synthesize_daisy_chain",
    "synthesize_flyby",
    "synthesize_multidrop",
    "synthesize_point_to_point",
    "synthesize_star",
    "synthesize_t_topology",
    "synthesize_topologies",
]
