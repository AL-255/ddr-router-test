"""Phase 4: Detailed 45-deg octilinear router, dynamic 3W/4W/5W kernel, diff pairs & PathFinder."""

from .clearance_kernel import (
    ClearanceCheckResult,
    ClearanceKernel,
    ClearanceViolation,
)
from .diff_pair_router import (
    DiffPairRouteResult,
    expand_centerline_to_pair,
    route_diff_pair,
    route_diff_pair_tree,
)
from .octilinear_astar import (
    OctilinearRouteResult,
    check_octilinear_bends,
    route_octilinear,
)
from .pathfinder import (
    DetailRoutingReport,
    PathFinderRouter,
    route_board_detailed,
)

__all__ = [
    "ClearanceCheckResult",
    "ClearanceKernel",
    "ClearanceViolation",
    "DetailRoutingReport",
    "DiffPairRouteResult",
    "OctilinearRouteResult",
    "PathFinderRouter",
    "check_octilinear_bends",
    "expand_centerline_to_pair",
    "route_board_detailed",
    "route_diff_pair",
    "route_diff_pair_tree",
    "route_octilinear",
]
