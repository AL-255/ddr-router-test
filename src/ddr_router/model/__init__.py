"""Canonical data models for boards, nets, geometry, and routing solutions."""

from .board import BGAInfo, BoardModel, Footprint, LayerInfo, NetInfo, Pad, Zone
from .geometry import Point2D, SpatialIndex, TraceArc, TraceSegment, Via
from .netlist import ByteLaneSpec, DDRNetGroups, DiffPairSpec, NetSpec, SignalClass
from .solution import (
    PinSwapMap,
    RoutingSolution,
    TopologyEdge,
    TopologyNode,
    TopologyTree,
)

__all__ = [
    "BGAInfo",
    "BoardModel",
    "ByteLaneSpec",
    "DDRNetGroups",
    "DiffPairSpec",
    "Footprint",
    "LayerInfo",
    "NetInfo",
    "NetSpec",
    "Pad",
    "PinSwapMap",
    "Point2D",
    "RoutingSolution",
    "SignalClass",
    "SpatialIndex",
    "TopologyEdge",
    "TopologyNode",
    "TopologyTree",
    "TraceArc",
    "TraceSegment",
    "Via",
    "Zone",
]
