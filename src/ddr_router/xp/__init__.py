"""XP-grade DDR3/DDR3L routing engine (``--engine xp``).

Architecture (5 decoupled geometric stages + unified pipeline):
  1. ``ordered_escape.py``     — Target-aware Ordered Escape Routing (OER) & joint intra-byte DQ pin-swap
  2. ``sketch_planner.py``     — Constrained Delaunay Triangulation (CDT) free-space graph & multi-topology sketch corridors
  3. ``bus_untangler.py``      — Planar 2-layer via-matrix permutation & Yan-Wong single-detour river untangling
  4. ``hug_contour_router.py`` — SURF Rubber-Band Sketch (RBS) tautening & concentric 45-deg mitered hug-contour ribbons
  5. ``accordion_tuner.py``    — In-corridor 45-deg mitered dynamic accordions & coupled diff-pair phase tuning
  6. ``pipeline_v2.py``        — End-to-end orchestration across all 5 topologies & KiCad 10 DRC verification
"""

from .acc_ck_connector import AccCkSynthesisResult, synthesize_acc_ck_topology
from .native_router import NativeRouteResult, route_with_native_octilinear
from .pipeline_v2 import (
    XPPipelineOptions,
    XPPipelineResult,
    run_xp_pipeline,
    tune_routed_pcb_inplace,
)
from .post_optimize import (
    DualDrcReport,
    lp_channel_spread_and_pretune,
    maximize_safe_trace_widths,
    prune_and_merge_barrels,
    require_connected_dual_drc,
    save_filled_planes,
)
from .ribbon_connector import ByteLaneRibbonResult, synthesize_byte_lane_ribbons
from .types import (
    AccordionBay,
    AccordionNetReport,
    AccordionTuningResult,
    BayAxis,
    BundleKind,
    BundleMember,
    EscapePortal,
    OrderedEscapeResult,
    PortalDirection,
    RibbonPath,
    RibbonSolution,
    SketchCorridor,
    SketchPlan,
    TopologyMode,
    UntangledBundle,
    UntangleStrategy,
    ViaMatrixEntry,
    ViaMatrixPlan,
    XPConfig,
    bend_angle_deg,
    count_non_obtuse_bends,
    polyline_length_mm,
    polyline_to_segments,
)

__all__ = [
    "AccCkSynthesisResult",
    "AccordionBay",
    "AccordionNetReport",
    "AccordionTuningResult",
    "BayAxis",
    "BundleKind",
    "BundleMember",
    "ByteLaneRibbonResult",
    "DualDrcReport",
    "EscapePortal",
    "NativeRouteResult",
    "OrderedEscapeResult",
    "PortalDirection",
    "RibbonPath",
    "RibbonSolution",
    "SketchCorridor",
    "SketchPlan",
    "TopologyMode",
    "UntangledBundle",
    "UntangleStrategy",
    "ViaMatrixEntry",
    "ViaMatrixPlan",
    "XPConfig",
    "XPPipelineOptions",
    "XPPipelineResult",
    "bend_angle_deg",
    "count_non_obtuse_bends",
    "lp_channel_spread_and_pretune",
    "maximize_safe_trace_widths",
    "polyline_length_mm",
    "polyline_to_segments",
    "prune_and_merge_barrels",
    "require_connected_dual_drc",
    "route_with_native_octilinear",
    "run_xp_pipeline",
    "save_filled_planes",
    "synthesize_acc_ck_topology",
    "synthesize_byte_lane_ribbons",
    "tune_routed_pcb_inplace",
]
