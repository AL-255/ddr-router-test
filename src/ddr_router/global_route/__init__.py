"""Phase 3: Coarse 2-layer global routing, via-bounded search, and return-path stitching."""

from .stitching import (
    StitchingPlacement,
    StitchingReport,
    plan_stitching_vias,
)
from .tile_grid import (
    GlobalTileGrid,
    TileCoord,
    net_pitch_demand_mm,
)
from .via_bounded_router import (
    GlobalRoutePath,
    GlobalRouter,
    GlobalRoutingResult,
    route_two_point_via_bounded,
    run_global_routing,
    synthesize_default_topology,
)

__all__ = [
    "GlobalRoutePath",
    "GlobalRouter",
    "GlobalRoutingResult",
    "GlobalTileGrid",
    "StitchingPlacement",
    "StitchingReport",
    "TileCoord",
    "net_pitch_demand_mm",
    "plan_stitching_vias",
    "route_two_point_via_bounded",
    "run_global_routing",
    "synthesize_default_topology",
]
