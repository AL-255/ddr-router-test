"""Routing solution, topology tree, and pin-swap data models."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from .geometry import Point2D, TraceArc, TraceSegment, Via


@dataclass(frozen=True)
class TopologyNode:
    """Vertex in a net's routing topology tree."""

    node_id: str
    kind: str  # "source_pin" | "dram_pin" | "steiner_branch" | "vtt_pin"
    pos: Point2D
    footprint_ref: Optional[str] = None
    pad_number: Optional[str] = None


@dataclass(frozen=True)
class TopologyEdge:
    """Directed edge in a net's routing topology tree with length/stub bounds."""

    parent_id: str
    child_id: str
    max_stub_mm: Optional[float] = None
    balance_group_id: Optional[str] = None
    layer_hint: Optional[str] = None


@dataclass
class TopologyTree:
    """Rooted routing topology tree for a single DDR net or differential pair."""

    net_id: int
    net_name: str
    topology_mode: str
    root_id: str
    nodes: Dict[str, TopologyNode] = field(default_factory=dict)
    edges: List[TopologyEdge] = field(default_factory=list)


@dataclass
class PinSwapMap:
    """Record of legal intra-byte DQ or atomic byte-lane pin swaps."""

    # Mapping: (footprint_ref, pad_number) -> (old_net_name, new_net_name)
    pad_net_swaps: Dict[Tuple[str, str], Tuple[str, str]] = field(default_factory=dict)
    byte_lane_swaps: List[Tuple[int, int]] = field(default_factory=list)


@dataclass
class RoutingSolution:
    """Output copper geometry produced by the automated DDR router."""

    routed_net_ids: Set[int] = field(default_factory=set)
    segments: List[TraceSegment] = field(default_factory=list)
    arcs: List[TraceArc] = field(default_factory=list)
    vias: List[Via] = field(default_factory=list)
    topologies: Dict[int, TopologyTree] = field(default_factory=dict)
    pin_swaps: PinSwapMap = field(default_factory=PinSwapMap)
    replace_existing_ddr_copper: bool = True
    stitching_via_tag: str = "ddr_router_stitch"
