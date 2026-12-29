"""Phase 5: DDR3L Flight-Time, Phase-Bump, Meander Synthesis & Skew Tuning Engine."""

from .delay_model import (
    BranchFlightTime,
    DelayModel,
    NetFlightTime,
    load_package_delays_csv,
)
from .meander_synth import (
    CoupledSegmentPair,
    MeanderResult,
    ObstacleIndex,
    build_chamfered_wave_points,
    find_coupled_segment_pairs,
    offset_polyline_mitered,
    synthesize_diff_pair_meander,
    synthesize_se_meander,
    synthesize_se_meander_on_segment,
)
from .phase_bump import (
    PhaseBumpResult,
    compensate_branch_skew,
    compensate_diff_pair_skew,
    find_asymmetry_origin,
    insert_phase_bump_on_segment,
)
from .skew_solver import (
    MeanderStarvation,
    NetTuningSummary,
    SkewClosureCheck,
    SkewSolver,
    TuningReport,
    solution_from_board,
    tune_routing_solution,
)

__all__ = [
    "BranchFlightTime",
    "CoupledSegmentPair",
    "DelayModel",
    "MeanderResult",
    "MeanderStarvation",
    "NetFlightTime",
    "NetTuningSummary",
    "ObstacleIndex",
    "PhaseBumpResult",
    "SkewClosureCheck",
    "SkewSolver",
    "TuningReport",
    "build_chamfered_wave_points",
    "compensate_branch_skew",
    "compensate_diff_pair_skew",
    "find_asymmetry_origin",
    "find_coupled_segment_pairs",
    "insert_phase_bump_on_segment",
    "load_package_delays_csv",
    "offset_polyline_mitered",
    "solution_from_board",
    "synthesize_diff_pair_meander",
    "synthesize_se_meander",
    "synthesize_se_meander_on_segment",
    "tune_routing_solution",
]
