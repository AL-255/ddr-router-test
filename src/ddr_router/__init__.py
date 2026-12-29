"""Automated DDR3/DDR3L PCB router for KiCad."""

from .pipeline import (
    PipelineOptions,
    PipelineResult,
    run_ddr_routing_pipeline,
    strip_ddr_copper_from_pcb,
)

__version__ = "0.1.0"

__all__ = [
    "PipelineOptions",
    "PipelineResult",
    "__version__",
    "run_ddr_routing_pipeline",
    "strip_ddr_copper_from_pcb",
]
