"""Comprehensive DDR3/DDR3L PCB evaluation engine package."""

from __future__ import annotations

from .catalog import build_catalog, get_board, list_boards, resolve_pro_path
from .evaluator import (
    apply_pareto_by_task,
    evaluate_board,
    evaluate_boards,
    generate_evaluation_report_markdown,
    load_board_for_spec,
    load_evaluation_json,
    merge_evaluation_jsons,
    rank_pareto_fronts,
    write_evaluation_csv,
    write_evaluation_json,
)
from .types import (
    DEFAULT_PARETO_OBJECTIVES,
    BoardEvaluationResult,
    BoardSpec,
    EmCrosstalkImpedanceMetrics,
    ObjectiveDirection,
    OutlinePolygon,
    PlacementDensityMetrics,
    RoutingDensityMetrics,
    RoutingQualityMetrics,
    StackupPreset,
    TaskName,
    TopologyMode,
    compute_composite_score_100,
)

__all__ = [
    "TaskName",
    "TopologyMode",
    "StackupPreset",
    "ObjectiveDirection",
    "DEFAULT_PARETO_OBJECTIVES",
    "BoardSpec",
    "OutlinePolygon",
    "PlacementDensityMetrics",
    "RoutingDensityMetrics",
    "EmCrosstalkImpedanceMetrics",
    "RoutingQualityMetrics",
    "BoardEvaluationResult",
    "compute_composite_score_100",
    "resolve_pro_path",
    "build_catalog",
    "list_boards",
    "get_board",
    "load_board_for_spec",
    "evaluate_board",
    "evaluate_boards",
    "rank_pareto_fronts",
    "apply_pareto_by_task",
    "write_evaluation_json",
    "load_evaluation_json",
    "write_evaluation_csv",
    "merge_evaluation_jsons",
    "generate_evaluation_report_markdown",
]
