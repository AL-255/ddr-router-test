"""Shared topology synthesis helpers, terminal discovery, and P2P synthesis."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from shapely.geometry import Point

from ..config.schema import RouterConfig
from ..model.board import BoardModel, Pad
from ..model.geometry import Point2D
from ..model.solution import TopologyEdge, TopologyNode, TopologyTree


@dataclass
class NetTerminals:
    """Resolved source, ordered DRAM sink pads, and optional VTT termination pads."""

    net_id: int
    source_pad: Optional[Pad]
    dram_pads: List[Pad] = field(default_factory=list)
    vtt_pads: List[Pad] = field(default_factory=list)
    other_pads: List[Pad] = field(default_factory=list)


def resolve_dram_order(
    board: BoardModel,
    config: RouterConfig,
) -> List[str]:
    """Resolve ordered DRAM BGA references present on ``board`` (2x or 4x inline DRAMs).

    Starts with ``config.topology.addr_cmd_ctrl_clock.dram_order`` intersected with
    ``board.bgas`` (excluding ``source_ref``), then appends any additional non-source
    BGAs present on the board sorted left-to-right by ``(center.x, center.y, ref)``.
    """
    src_ref = config.topology.addr_cmd_ctrl_clock.source_ref
    cfg_order = list(config.topology.addr_cmd_ctrl_clock.dram_order)
    present_bgas = {ref for ref in board.bgas if ref != src_ref}

    ordered: List[str] = [r for r in cfg_order if r in present_bgas]
    seen = set(ordered)
    extras = [r for r in present_bgas if r not in seen]
    extras.sort(key=lambda r: (board.bgas[r].center.x, board.bgas[r].center.y, r))
    ordered.extend(extras)
    return ordered if ordered else cfg_order


def resolve_net_terminals(
    board: BoardModel,
    net_id: int,
    config: RouterConfig,
) -> NetTerminals:
    """Discover source SoC pad, ordered DRAM pads, and VTT termination pads for a net."""
    src_ref = config.topology.addr_cmd_ctrl_clock.source_ref
    dram_order = resolve_dram_order(board, config)
    vtt_prefix = config.topology.addr_cmd_ctrl_clock.vtt_termination.resistor_prefix.upper()

    pads = board.get_pads_by_net(net_id)
    source_pad: Optional[Pad] = None
    dram_by_ref: dict[str, Pad] = {}
    extra_drams: List[Pad] = []
    vtt_pads: List[Pad] = []
    other_pads: List[Pad] = []

    for pad in pads:
        ref = pad.footprint_ref
        if ref == src_ref:
            source_pad = pad
        elif ref in dram_order:
            dram_by_ref[ref] = pad
        elif ref in board.bgas and ref != src_ref:
            extra_drams.append(pad)
        elif ref.upper().startswith(vtt_prefix) or (
            ref in board.footprints and board.footprints[ref].is_vtt_resistor
        ):
            vtt_pads.append(pad)
        else:
            other_pads.append(pad)

    ordered_drams: List[Pad] = [dram_by_ref[r] for r in dram_order if r in dram_by_ref]
    if extra_drams:
        # Sort any extra unnamed DRAMs left-to-right (or along principal axis)
        extra_drams.sort(key=lambda p: (p.pos.x, p.pos.y))
        ordered_drams.extend(extra_drams)

    # Sort VTT pads nearest to last DRAM
    if ordered_drams and len(vtt_pads) > 1:
        last_pos = ordered_drams[-1].pos
        vtt_pads.sort(key=lambda p: p.pos.distance_to(last_pos))

    return NetTerminals(
        net_id=net_id,
        source_pad=source_pad,
        dram_pads=ordered_drams,
        vtt_pads=vtt_pads,
        other_pads=other_pads,
    )


def bus_stagger_pitch_mm(config: RouterConfig) -> float:
    """Minimum center-to-center pitch (>= 3W) between adjacent parallel bus tracks."""
    w = config.se_width("F.Cu")
    return round(config.spacing_rules.intra_group_kw * w + 0.03, 4)


def project_point_outside_courtyards(
    pt: Point2D,
    board: BoardModel,
    *,
    margin_mm: float = 0.60,
    prefer_dir: Optional[Tuple[float, float]] = None,
) -> Point2D:
    """Push a virtual Steiner/branch coordinate outside any BGA courtyard + margin."""
    x, y = pt.x, pt.y
    for _ in range(4):
        moved = False
        p_geom = Point(x, y)
        for bga in board.bgas.values():
            inflated = bga.courtyard.buffer(margin_mm)
            if not inflated.contains(p_geom):
                continue
            minx, miny, maxx, maxy = inflated.bounds
            if prefer_dir is not None and math.hypot(prefer_dir[0], prefer_dir[1]) > 1e-6:
                dx, dy = prefer_dir
                norm = math.hypot(dx, dy)
                ux, uy = dx / norm, dy / norm
                # Step outward along prefer_dir until clear
                step = 0.25
                for _k in range(80):
                    x += ux * step
                    y += uy * step
                    if not inflated.contains(Point(x, y)):
                        break
            else:
                # Project to nearest face of the inflated bounding box
                candidates = [
                    (abs(x - minx), minx - 0.05, y),
                    (abs(maxx - x), maxx + 0.05, y),
                    (abs(y - miny), x, miny - 0.05),
                    (abs(maxy - y), x, maxy + 0.05),
                ]
                _, x, y = min(candidates, key=lambda c: c[0])
            moved = True
        if not moved:
            break

    # Clamp inside board outline if available
    if board.outline is not None:
        minx, miny, maxx, maxy = board.outline.bounds
        edge = 1.0
        x = min(max(x, minx + edge), maxx - edge)
        y = min(max(y, miny + edge), maxy - edge)

    return Point2D(round(x, 4), round(y, 4))


def synthesize_point_to_point(
    net_id: int,
    net_name: str,
    terminals: NetTerminals,
) -> TopologyTree:
    """Build a direct 2-terminal point-to-point topology tree for byte-lane nets."""
    assert terminals.source_pad is not None and terminals.dram_pads
    src = terminals.source_pad
    dst = terminals.dram_pads[0]
    root_id = f"{src.footprint_ref}.{src.number}"
    dst_id = f"{dst.footprint_ref}.{dst.number}"
    nodes = {
        root_id: TopologyNode(
            node_id=root_id,
            kind="source_pin",
            pos=src.pos,
            footprint_ref=src.footprint_ref,
            pad_number=src.number,
        ),
        dst_id: TopologyNode(
            node_id=dst_id,
            kind="dram_pin",
            pos=dst.pos,
            footprint_ref=dst.footprint_ref,
            pad_number=dst.number,
        ),
    }
    edges = [TopologyEdge(parent_id=root_id, child_id=dst_id)]
    return TopologyTree(
        net_id=net_id,
        net_name=net_name,
        topology_mode="point_to_point",
        root_id=root_id,
        nodes=nodes,
        edges=edges,
    )


def attach_other_pads(
    nodes: dict[str, TopologyNode],
    edges: List[TopologyEdge],
    other_pads: List[Pad],
) -> None:
    """Attach auxiliary non-DRAM/non-VTT pads (e.g. R_RST pull-down on DDR_DRST_B) to nearest node."""
    if not other_pads or not nodes:
        return
    pin_candidates = [
        n for n in nodes.values() if n.kind in {"source_pin", "dram_pin", "steiner_branch"}
    ]
    if not pin_candidates:
        pin_candidates = list(nodes.values())
    for pad in other_pads:
        pid = f"{pad.footprint_ref}.{pad.number}"
        if pid in nodes:
            continue
        nearest = min(pin_candidates, key=lambda n: n.pos.distance_to(pad.pos))
        nodes[pid] = TopologyNode(
            node_id=pid,
            kind="passive_pin",
            pos=pad.pos,
            footprint_ref=pad.footprint_ref,
            pad_number=pad.number,
        )
        edges.append(TopologyEdge(parent_id=nearest.node_id, child_id=pid, layer_hint="F.Cu"))
