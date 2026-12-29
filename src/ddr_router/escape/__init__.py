"""4-layer 0.80mm BGA escape routing (MCMF) and legal Zynq-7020 DDR3L pin-swap optimizer."""

from .bga_grid import BGAGridAnalysis, DogboneCandidate, analyze_bga_grid
from .mcmf_escape import EscapedPin, EscapePlan, escape_all_bgas, escape_bga
from .pin_swap import (
    PinSwapResult,
    apply_pin_swaps_to_board,
    count_order_crossings,
    optimize_pin_swaps,
)

__all__ = [
    "BGAGridAnalysis",
    "DogboneCandidate",
    "EscapePlan",
    "EscapedPin",
    "PinSwapResult",
    "analyze_bga_grid",
    "apply_pin_swaps_to_board",
    "count_order_crossings",
    "escape_all_bgas",
    "escape_bga",
    "optimize_pin_swaps",
]
