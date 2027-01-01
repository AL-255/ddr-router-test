"""Automated DDR3/DDR3L PCB router for KiCad."""

from .pipeline import (
    PipelineOptions,
    PipelineResult,
    run_ddr_routing_pipeline,
    strip_ddr_copper_from_pcb,
)

from .api import RouteReport, evaluate_ddr, plot_ddr, route_ddr
from .config.schema import FlightTime
from .design import Ball, MemoryDesign, Package, route_design
from .interface import ByteLane, Guide, MemoryInterface, MemoryLimits, Pair, Pin
from .rl_planner.area_policy import AreaPolicy
from .search import SearchReport, optimize_ddr

__version__ = "0.1.0"

__all__ = [
    "AreaPolicy",
    "SearchReport",
    "optimize_ddr",
    "Ball",
    "MemoryDesign",
    "Package",
    "route_design",
    "ByteLane",
    "Guide",
    "FlightTime",
    "MemoryInterface",
    "MemoryLimits",
    "Pair",
    "Pin",
    "RouteReport",
    "evaluate_ddr",
    "plot_ddr",
    "route_ddr",
    "PipelineOptions",
    "PipelineResult",
    "__version__",
    "run_ddr_routing_pipeline",
    "strip_ddr_copper_from_pcb",
]
