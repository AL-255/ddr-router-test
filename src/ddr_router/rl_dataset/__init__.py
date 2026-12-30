"""RL Testcase & Multi-Pass Trajectory Dataset package for DDR Router."""

from __future__ import annotations

from .generator import (
    DEFAULT_RL_DB_DIR,
    STACKUP_LAYER_COUNTS,
    STACKUP_NOMINAL_SE_WIDTH_MM,
    GeneratedCaseVerification,
    cleanup_kicad_lock_and_prl_files,
    extract_rl_state_features,
    generate_rl_testcase_database,
    upgrade_pcb_stackup_layers,
)
from .schema import (
    RLActionParams,
    RLOutcomeMetrics,
    RLStateFeatures,
    RLTestcaseManifest,
    RLTestcaseSpec,
    RLTrajectoryRecord,
    load_trajectories_jsonl,
    save_trajectories_jsonl,
)

__all__ = [
    "DEFAULT_RL_DB_DIR",
    "STACKUP_LAYER_COUNTS",
    "STACKUP_NOMINAL_SE_WIDTH_MM",
    "GeneratedCaseVerification",
    "RLActionParams",
    "RLOutcomeMetrics",
    "RLStateFeatures",
    "RLTestcaseManifest",
    "RLTestcaseSpec",
    "RLTrajectoryRecord",
    "cleanup_kicad_lock_and_prl_files",
    "extract_rl_state_features",
    "generate_rl_testcase_database",
    "load_trajectories_jsonl",
    "save_trajectories_jsonl",
    "upgrade_pcb_stackup_layers",
]
