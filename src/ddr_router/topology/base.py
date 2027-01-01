"""Shared topology synthesis helpers, terminal discovery, and P2P synthesis."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Set, Tuple

from shapely.geometry import Point

from ..config.schema import RouterConfig
from ..io.kicad_reader import _auto_resolve_source_ref_from_footprints, _strip_net_hierarchy_and_prefix
from ..model.board import BoardModel, Footprint, Pad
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


def resolve_source_ref(
    board: BoardModel,
    config: Optional[RouterConfig] = None,
) -> str:
    """Resolve controller/SoC source footprint reference on ``board`` without hardcoded designators."""
    if board.ddr_groups.explicit_source:
        return board.ddr_groups.explicit_source
    configured_src = (
        config.topology.addr_cmd_ctrl_clock.source_ref if config is not None else "U1"
    )
    bl_nids = [
        nid
        for bl in board.ddr_groups.byte_lanes.values()
        for nid in bl.all_net_ids
    ]
    return _auto_resolve_source_ref_from_footprints(
        board.footprints,
        board.bgas,
        configured_src,
        list(board.ddr_groups.all_ddr_net_ids),
        bl_nids,
    )


def _rail_net_ids(board: BoardModel) -> Set[int]:
    """Return all VTT, POWER, and GND net IDs on ``board``."""
    rails: Set[int] = (
        set(board.ddr_groups.vtt_net_ids)
        | set(board.ddr_groups.power_net_ids)
        | set(board.ddr_groups.gnd_net_ids)
    )
    for nid, ninfo in board.nets.items():
        if nid <= 0 or nid in rails:
            continue
        leaf, _ = _strip_net_hierarchy_and_prefix(ninfo.name)
        up = leaf.upper()
        if (
            up in {"GND", "VSS", "VSSQ", "DGND", "AGND"}
            or up.startswith("GND")
            or "VTT" in up
            or any(tok in up for tok in ("VDD", "VCC", "1V35", "1V5", "1V2", "1V8", "2V5", "3V3", "PWR"))
        ):
            rails.add(nid)
    return rails


def is_vtt_termination_passive(
    fp: Footprint,
    board: BoardModel,
    config: Optional[RouterConfig] = None,
    *,
    net_id: Optional[int] = None,
    src_ref: Optional[str] = None,
    dram_refs: Optional[Set[str]] = None,
) -> bool:
    """Detect discrete or array VTT/Thevenin termination passives (``<= 10`` pads tied to VTT/POWER/GND)."""
    if not fp.pads or len(fp.pads) > 10:
        return False
    if fp.reference in board.bgas:
        return False
    if src_ref is not None and fp.reference == src_ref:
        return False
    if dram_refs is not None and fp.reference in dram_refs:
        return False

    # On async reset nets (e.g. DDR_DRST_B), pull-down resistors tied solely to GND (e.g. R_RST)
    # remain auxiliary reset passives unless explicitly tied to a VTT rail.
    is_reset_net = net_id is not None and net_id in set(board.ddr_groups.reset_net_ids)

    pad_nids = {p.net_id for p in fp.pads if p.net_id > 0}
    vtt_nids = set(board.ddr_groups.vtt_net_ids)
    for p in fp.pads:
        leaf, _ = _strip_net_hierarchy_and_prefix(p.net_name or "")
        if "VTT" in leaf.upper() and p.net_id > 0:
            vtt_nids.add(p.net_id)

    if pad_nids & vtt_nids:
        return bool(pad_nids - vtt_nids)

    if is_reset_net:
        return False

    if fp.is_vtt_resistor:
        return True

    rails = _rail_net_ids(board)
    has_rail = bool(pad_nids & rails)
    has_signal = bool(pad_nids - rails)
    return has_rail and has_signal


def _ic_center(board: BoardModel, ref: str) -> Point2D:
    if ref in board.bgas:
        return board.bgas[ref].center
    if ref in board.footprints:
        return board.footprints[ref].pos
    return Point2D(0.0, 0.0)


def _greedy_2d_nn_chain(
    board: BoardModel,
    start_ref: str,
    candidates: Sequence[str],
) -> List[str]:
    """Build a deterministic 2D nearest-neighbor chain starting from ``start_ref``."""
    chain: List[str] = [start_ref]
    rem = [r for r in candidates if r != start_ref]
    cur = start_ref
    while rem:
        c_pos = _ic_center(board, cur)
        nxt = min(
            rem,
            key=lambda r: (round(c_pos.distance_to(_ic_center(board, r)), 4), r),
        )
        chain.append(nxt)
        rem.remove(nxt)
        cur = nxt
    return chain


def resolve_dram_order(
    board: BoardModel,
    config: Optional[RouterConfig] = None,
) -> List[str]:
    """Resolve ordered DRAM references via 2D nearest-neighbor chain ordering from ``src_ref``."""
    if board.ddr_groups.explicit_drams:
        return list(board.ddr_groups.explicit_drams)
    src_ref = resolve_source_ref(board, config)
    cfg_order = (
        list(config.topology.addr_cmd_ctrl_clock.dram_order)
        if config is not None
        else []
    )
    present_drams: Set[str] = {ref for ref in board.bgas if ref != src_ref}
    if board.bgas:
        for bl in board.ddr_groups.byte_lanes.values():
            if bl.dram_ref in board.footprints and bl.dram_ref != src_ref:
                present_drams.add(bl.dram_ref)
    else:
        hs_set = set(board.ddr_groups.all_ddr_net_ids)
        for ref, fp in board.footprints.items():
            if ref == src_ref or len(fp.pads) <= 2:
                continue
            if is_vtt_termination_passive(fp, board, config, src_ref=src_ref):
                continue
            if len({p.net_id for p in fp.pads if p.net_id in hs_set}) >= 2:
                present_drams.add(ref)

    ordered: List[str] = [r for r in cfg_order if r in present_drams]
    seen = set(ordered)
    extras = sorted(r for r in present_drams if r not in seen)

    if extras:
        if ordered:
            # Continue 2D nearest-neighbor chain from last configured DRAM
            cur = ordered[-1]
            rem = list(extras)
            while rem:
                c_pos = _ic_center(board, cur)
                nxt = min(
                    rem,
                    key=lambda r: (round(c_pos.distance_to(_ic_center(board, r)), 4), r),
                )
                ordered.append(nxt)
                rem.remove(nxt)
                cur = nxt
        elif len(extras) == 1:
            ordered.extend(extras)
        else:
            src_pos = _ic_center(board, src_ref)
            shared_nids = set(board.ddr_groups.acc_net_ids) | {
                nid
                for cp in board.ddr_groups.clock_pairs
                for nid in (cp.pos_net_id, cp.neg_net_id)
            }
            vtt_pts: List[Point2D] = []
            for fp in board.footprints.values():
                if not is_vtt_termination_passive(
                    fp, board, config, src_ref=src_ref, dram_refs=present_drams
                ):
                    continue
                if not shared_nids or any(p.net_id in shared_nids for p in fp.pads):
                    vtt_pts.append(fp.pos)
            vtt_centroid = (
                Point2D(
                    sum(p.x for p in vtt_pts) / len(vtt_pts),
                    sum(p.y for p in vtt_pts) / len(vtt_pts),
                )
                if vtt_pts
                else None
            )

            cand_chains = [_greedy_2d_nn_chain(board, s, extras) for s in extras]

            def _chain_len(ch: Sequence[str]) -> float:
                return sum(
                    _ic_center(board, a).distance_to(_ic_center(board, b))
                    for a, b in zip(ch, ch[1:])
                )

            lengths = [_chain_len(ch) for ch in cand_chains]
            min_len = min(lengths)
            valid_chains = [
                (ch, clen)
                for ch, clen in zip(cand_chains, lengths)
                if clen <= min_len * 1.05 + 1e-3
            ]

            def _chain_rank(item: Tuple[List[str], float]) -> Tuple[float, float, float, str]:
                ch, clen = item
                d_src = src_pos.distance_to(_ic_center(board, ch[0]))
                if vtt_centroid is not None:
                    d_vtt_end = vtt_centroid.distance_to(_ic_center(board, ch[-1]))
                    return (
                        round(d_src + d_vtt_end, 3),
                        round(d_vtt_end, 3),
                        round(clen, 3),
                        ch[0],
                    )
                return (round(d_src, 3), round(clen, 3), 0.0, ch[0])

            best_chain = min(valid_chains, key=_chain_rank)[0]
            ordered.extend(best_chain)

    return ordered if ordered else cfg_order


def resolve_net_terminals(
    board: BoardModel,
    net_id: int,
    config: RouterConfig,
) -> NetTerminals:
    """Discover source SoC pad, ordered DRAM pads, and generic VTT termination pads for a net."""
    src_ref = resolve_source_ref(board, config)
    dram_order = resolve_dram_order(board, config)
    dram_set = set(dram_order)

    pads = board.get_pads_by_net(net_id)
    source_pad: Optional[Pad] = None
    dram_by_ref: dict[str, Pad] = {}
    extra_drams: List[Pad] = []
    vtt_pads: List[Pad] = []
    other_pads: List[Pad] = []

    for pad in pads:
        ref = pad.footprint_ref
        fp = board.footprints.get(ref)
        if ref == src_ref:
            source_pad = pad
        elif ref in dram_set:
            dram_by_ref[ref] = pad
        elif ref in board.bgas and ref != src_ref:
            extra_drams.append(pad)
        elif fp is not None and is_vtt_termination_passive(
            fp, board, config, net_id=net_id, src_ref=src_ref, dram_refs=dram_set
        ):
            vtt_pads.append(pad)
        else:
            other_pads.append(pad)

    ordered_drams: List[Pad] = [dram_by_ref[r] for r in dram_order if r in dram_by_ref]
    if extra_drams:
        anchor = (
            ordered_drams[-1].pos
            if ordered_drams
            else (source_pad.pos if source_pad is not None else Point2D(0.0, 0.0))
        )
        rem_extra = list(extra_drams)
        while rem_extra:
            nxt_p = min(rem_extra, key=lambda p: (round(anchor.distance_to(p.pos), 4), p.footprint_ref))
            ordered_drams.append(nxt_p)
            rem_extra.remove(nxt_p)
            anchor = nxt_p.pos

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


def synthesize_topologies(
    board: BoardModel,
    groups: Optional[object] = None,
    config: Optional[RouterConfig] = None,
) -> dict[int, TopologyTree]:
    """Convenience wrapper forwarding to ``ddr_router.topology.synthesize_topologies`` with auto-resolved ``source_ref``."""
    from . import synthesize_topologies as _pkg_synthesize_topologies

    cfg = config.model_copy(deep=True) if config is not None else RouterConfig()
    src = resolve_source_ref(board, cfg)
    if src:
        cfg.topology.addr_cmd_ctrl_clock.source_ref = src
    return _pkg_synthesize_topologies(board, groups, cfg)  # type: ignore[arg-type]


__all__ = [
    "NetTerminals",
    "attach_other_pads",
    "bus_stagger_pitch_mm",
    "is_vtt_termination_passive",
    "project_point_outside_courtyards",
    "resolve_dram_order",
    "resolve_net_terminals",
    "resolve_source_ref",
    "synthesize_point_to_point",
    "synthesize_topologies",
]
