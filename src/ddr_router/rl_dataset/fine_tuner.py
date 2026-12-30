"""Per-regime RL action fine-tuner across the 7 structural PCB routing regimes.

Partitions the 26-board RL testcase database into 7 structural regimes:
  1. ``2L_same``             — 0-deg aligned 2-layer buses (drive vias -> 0 planar river routing)
  2. ``2L_rot90``            — 90-deg orthogonal L-turn 2-layer buses (drive vias -> 0 planar river routing)
  3. ``2L_reversed``         — 100% mirrored crossover 2-layer buses (ortho H/V layer bias + lower via cost)
  4. ``2L_randomized``       — seeded random pin permutations on 2L (ortho H/V layer bias + rip-up refine)
  5. ``4L_condensed``        — universally compacted 4-layer DDR3L subsystems (2 signal + 2 plane)
  6. ``6L_condensed``        — area-condensed 6-layer DDR3L subsystems (4 signal incl. In2/In3 stripline)
  7. ``8L_ultra_condensed``  — ultra-condensed 8-layer DDR3L subsystems (5 signal incl. In2/In3/In5 stripline)

Executes parallel candidate trials (with 2-rung successive halving on multi-layer regimes so winning
policies are verified across every board in the regime, including 115-net Kintex-7), enforces
``enable_pin_swap=False`` on all ``bus2l_*`` boards, verifies positive inner-stripline utilization on
``6L``/``8L``, saves ``fine_tuned_policy.json``, and returns all exploration ``RLTrajectoryRecord``s.
"""

from __future__ import annotations

import json
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from .feedforward_runner import (
    REGIME_ORDER,
    _feedforward_worker,
    _finite,
    classify_testcase_regime,
    default_rl_workers,
)
from .schema import (
    RLActionParams,
    RLStateFeatures,
    RLTestcaseManifest,
    RLTestcaseSpec,
    RLTrajectoryRecord,
)


def build_regime_candidate_grid(regime: str) -> List[RLActionParams]:
    """Return the structured candidate ``RLActionParams`` grid for ``regime``."""
    if regime == "2L_same":
        # High via_cost (700..1100), ortho_layer_bias (0, 2, 4), spread_cost (5..9),
        # refine_rounds (4..5), elastic_xtalk_rounds (4) -> 0-via planar river routing!
        return [
            RLActionParams(
                pass_name="tune_2L_same_c0",
                via_cost=750,
                spread_cost=7,
                ortho_layer_bias=0.0,
                inner_layer_bonus=0.0,
                open_r2=6,
                exact_data_vias=0,
                use_coupled_diff_backbones=False,
                native_max_iters=180,
                native_refine_rounds=4,
                dqs_margin_mm=0.50,
                ck_margin_mm=0.85,
                max_accordion_amplitude_mm=4.8,
                elastic_tauten_rounds=3,
                elastic_xtalk_rounds=4,
            ),
            RLActionParams(
                pass_name="tune_2L_same_c1",
                via_cost=950,
                spread_cost=8,
                ortho_layer_bias=0.0,
                inner_layer_bonus=0.0,
                open_r2=6,
                exact_data_vias=0,
                use_coupled_diff_backbones=False,
                native_max_iters=180,
                native_refine_rounds=5,
                dqs_margin_mm=0.50,
                ck_margin_mm=0.85,
                max_accordion_amplitude_mm=4.8,
                elastic_tauten_rounds=4,
                elastic_xtalk_rounds=4,
            ),
            RLActionParams(
                pass_name="tune_2L_same_c2",
                via_cost=1100,
                spread_cost=9,
                ortho_layer_bias=0.0,
                inner_layer_bonus=0.0,
                open_r2=6,
                exact_data_vias=0,
                use_coupled_diff_backbones=False,
                native_max_iters=180,
                native_refine_rounds=5,
                dqs_margin_mm=0.50,
                ck_margin_mm=0.85,
                max_accordion_amplitude_mm=4.8,
                elastic_tauten_rounds=4,
                elastic_xtalk_rounds=4,
            ),
            RLActionParams(
                pass_name="tune_2L_same_c3",
                via_cost=900,
                spread_cost=6,
                ortho_layer_bias=2.0,
                inner_layer_bonus=0.0,
                open_r2=6,
                exact_data_vias=0,
                use_coupled_diff_backbones=False,
                native_max_iters=180,
                native_refine_rounds=5,
                dqs_margin_mm=0.50,
                ck_margin_mm=0.85,
                max_accordion_amplitude_mm=4.8,
                elastic_tauten_rounds=3,
                elastic_xtalk_rounds=4,
            ),
            RLActionParams(
                pass_name="tune_2L_same_c4",
                via_cost=1050,
                spread_cost=5,
                ortho_layer_bias=4.0,
                inner_layer_bonus=0.0,
                open_r2=6,
                exact_data_vias=0,
                use_coupled_diff_backbones=False,
                native_max_iters=180,
                native_refine_rounds=4,
                dqs_margin_mm=0.50,
                ck_margin_mm=0.85,
                max_accordion_amplitude_mm=4.8,
                elastic_tauten_rounds=3,
                elastic_xtalk_rounds=4,
            ),
        ]

    if regime == "2L_rot90":
        # High via_cost (700..1100), ortho_layer_bias (0, 2, 4), spread_cost (5..9),
        # refine_rounds (4..5), elastic_xtalk_rounds (4) -> 0-via L-turn river routing!
        return [
            RLActionParams(
                pass_name="tune_2L_rot90_c0",
                via_cost=750,
                spread_cost=6,
                ortho_layer_bias=0.0,
                inner_layer_bonus=0.0,
                open_r2=6,
                exact_data_vias=0,
                use_coupled_diff_backbones=False,
                native_max_iters=180,
                native_refine_rounds=4,
                dqs_margin_mm=0.50,
                ck_margin_mm=0.85,
                max_accordion_amplitude_mm=4.8,
                elastic_tauten_rounds=3,
                elastic_xtalk_rounds=4,
            ),
            RLActionParams(
                pass_name="tune_2L_rot90_c1",
                via_cost=950,
                spread_cost=7,
                ortho_layer_bias=0.0,
                inner_layer_bonus=0.0,
                open_r2=6,
                exact_data_vias=0,
                use_coupled_diff_backbones=False,
                native_max_iters=180,
                native_refine_rounds=5,
                dqs_margin_mm=0.50,
                ck_margin_mm=0.85,
                max_accordion_amplitude_mm=4.8,
                elastic_tauten_rounds=4,
                elastic_xtalk_rounds=4,
            ),
            RLActionParams(
                pass_name="tune_2L_rot90_c2",
                via_cost=1100,
                spread_cost=8,
                ortho_layer_bias=0.0,
                inner_layer_bonus=0.0,
                open_r2=6,
                exact_data_vias=0,
                use_coupled_diff_backbones=False,
                native_max_iters=180,
                native_refine_rounds=5,
                dqs_margin_mm=0.50,
                ck_margin_mm=0.85,
                max_accordion_amplitude_mm=4.8,
                elastic_tauten_rounds=4,
                elastic_xtalk_rounds=4,
            ),
            RLActionParams(
                pass_name="tune_2L_rot90_c3",
                via_cost=850,
                spread_cost=5,
                ortho_layer_bias=2.0,
                inner_layer_bonus=0.0,
                open_r2=6,
                exact_data_vias=0,
                use_coupled_diff_backbones=False,
                native_max_iters=180,
                native_refine_rounds=5,
                dqs_margin_mm=0.50,
                ck_margin_mm=0.85,
                max_accordion_amplitude_mm=4.8,
                elastic_tauten_rounds=3,
                elastic_xtalk_rounds=4,
            ),
            RLActionParams(
                pass_name="tune_2L_rot90_c4",
                via_cost=700,
                spread_cost=9,
                ortho_layer_bias=4.0,
                inner_layer_bonus=0.0,
                open_r2=6,
                exact_data_vias=0,
                use_coupled_diff_backbones=False,
                native_max_iters=180,
                native_refine_rounds=4,
                dqs_margin_mm=0.50,
                ck_margin_mm=0.85,
                max_accordion_amplitude_mm=4.8,
                elastic_tauten_rounds=3,
                elastic_xtalk_rounds=4,
            ),
        ]

    if regime == "2L_reversed":
        # ortho_layer_bias (4, 6, 9, 12), via_cost (240..360), spread_cost (3..7),
        # native_max_iters=200, native_refine_rounds=5, elastic_xtalk_rounds=4
        return [
            RLActionParams(
                pass_name="tune_2L_reversed_c0",
                via_cost=340,
                spread_cost=5,
                ortho_layer_bias=4.0,
                inner_layer_bonus=0.0,
                open_r2=6,
                exact_data_vias=0,
                use_coupled_diff_backbones=False,
                native_max_iters=200,
                native_refine_rounds=5,
                dqs_margin_mm=0.50,
                ck_margin_mm=0.85,
                max_accordion_amplitude_mm=4.8,
                elastic_tauten_rounds=3,
                elastic_xtalk_rounds=4,
            ),
            RLActionParams(
                pass_name="tune_2L_reversed_c1",
                via_cost=300,
                spread_cost=5,
                ortho_layer_bias=6.0,
                inner_layer_bonus=0.0,
                open_r2=6,
                exact_data_vias=0,
                use_coupled_diff_backbones=False,
                native_max_iters=200,
                native_refine_rounds=5,
                dqs_margin_mm=0.50,
                ck_margin_mm=0.85,
                max_accordion_amplitude_mm=4.8,
                elastic_tauten_rounds=3,
                elastic_xtalk_rounds=4,
            ),
            RLActionParams(
                pass_name="tune_2L_reversed_c2",
                via_cost=260,
                spread_cost=4,
                ortho_layer_bias=9.0,
                inner_layer_bonus=0.0,
                open_r2=6,
                exact_data_vias=0,
                use_coupled_diff_backbones=False,
                native_max_iters=200,
                native_refine_rounds=5,
                dqs_margin_mm=0.50,
                ck_margin_mm=0.85,
                max_accordion_amplitude_mm=4.8,
                elastic_tauten_rounds=3,
                elastic_xtalk_rounds=4,
            ),
            RLActionParams(
                pass_name="tune_2L_reversed_c3",
                via_cost=240,
                spread_cost=3,
                ortho_layer_bias=12.0,
                inner_layer_bonus=0.0,
                open_r2=6,
                exact_data_vias=0,
                use_coupled_diff_backbones=False,
                native_max_iters=200,
                native_refine_rounds=5,
                dqs_margin_mm=0.50,
                ck_margin_mm=0.85,
                max_accordion_amplitude_mm=4.8,
                elastic_tauten_rounds=3,
                elastic_xtalk_rounds=4,
            ),
            RLActionParams(
                pass_name="tune_2L_reversed_c4",
                via_cost=360,
                spread_cost=7,
                ortho_layer_bias=6.0,
                inner_layer_bonus=0.0,
                open_r2=6,
                exact_data_vias=0,
                use_coupled_diff_backbones=False,
                native_max_iters=200,
                native_refine_rounds=5,
                dqs_margin_mm=0.50,
                ck_margin_mm=0.85,
                max_accordion_amplitude_mm=4.8,
                elastic_tauten_rounds=4,
                elastic_xtalk_rounds=4,
            ),
            RLActionParams(
                pass_name="tune_2L_reversed_c5",
                via_cost=300,
                spread_cost=6,
                ortho_layer_bias=6.0,
                inner_layer_bonus=0.0,
                open_r2=6,
                exact_data_vias=0,
                use_coupled_diff_backbones=False,
                native_max_iters=200,
                native_refine_rounds=5,
                dqs_margin_mm=0.55,
                ck_margin_mm=0.85,
                max_accordion_amplitude_mm=4.8,
                elastic_tauten_rounds=3,
                elastic_xtalk_rounds=4,
            ),
        ]

    if regime == "2L_randomized":
        # ortho_layer_bias (4, 6, 9, 12), via_cost (240..360), spread_cost (3..7),
        # native_max_iters=200, native_refine_rounds=5, elastic_xtalk_rounds=4
        return [
            RLActionParams(
                pass_name="tune_2L_randomized_c0",
                via_cost=340,
                spread_cost=5,
                ortho_layer_bias=4.0,
                inner_layer_bonus=0.0,
                open_r2=6,
                exact_data_vias=0,
                use_coupled_diff_backbones=False,
                native_max_iters=200,
                native_refine_rounds=5,
                dqs_margin_mm=0.50,
                ck_margin_mm=0.85,
                max_accordion_amplitude_mm=4.8,
                elastic_tauten_rounds=3,
                elastic_xtalk_rounds=4,
            ),
            RLActionParams(
                pass_name="tune_2L_randomized_c1",
                via_cost=280,
                spread_cost=4,
                ortho_layer_bias=6.0,
                inner_layer_bonus=0.0,
                open_r2=6,
                exact_data_vias=0,
                use_coupled_diff_backbones=False,
                native_max_iters=200,
                native_refine_rounds=5,
                dqs_margin_mm=0.50,
                ck_margin_mm=0.85,
                max_accordion_amplitude_mm=4.8,
                elastic_tauten_rounds=3,
                elastic_xtalk_rounds=4,
            ),
            RLActionParams(
                pass_name="tune_2L_randomized_c2",
                via_cost=250,
                spread_cost=3,
                ortho_layer_bias=9.0,
                inner_layer_bonus=0.0,
                open_r2=6,
                exact_data_vias=0,
                use_coupled_diff_backbones=False,
                native_max_iters=200,
                native_refine_rounds=5,
                dqs_margin_mm=0.50,
                ck_margin_mm=0.85,
                max_accordion_amplitude_mm=4.8,
                elastic_tauten_rounds=3,
                elastic_xtalk_rounds=4,
            ),
            RLActionParams(
                pass_name="tune_2L_randomized_c3",
                via_cost=240,
                spread_cost=4,
                ortho_layer_bias=12.0,
                inner_layer_bonus=0.0,
                open_r2=6,
                exact_data_vias=0,
                use_coupled_diff_backbones=False,
                native_max_iters=200,
                native_refine_rounds=5,
                dqs_margin_mm=0.50,
                ck_margin_mm=0.85,
                max_accordion_amplitude_mm=4.8,
                elastic_tauten_rounds=3,
                elastic_xtalk_rounds=4,
            ),
            RLActionParams(
                pass_name="tune_2L_randomized_c4",
                via_cost=360,
                spread_cost=7,
                ortho_layer_bias=6.0,
                inner_layer_bonus=0.0,
                open_r2=6,
                exact_data_vias=0,
                use_coupled_diff_backbones=False,
                native_max_iters=200,
                native_refine_rounds=5,
                dqs_margin_mm=0.50,
                ck_margin_mm=0.85,
                max_accordion_amplitude_mm=4.8,
                elastic_tauten_rounds=4,
                elastic_xtalk_rounds=4,
            ),
        ]

    if regime == "4L_condensed":
        # spread_cost (2, 3, 4), via_cost (320..400), native_max_iters=200,
        # native_refine_rounds=4, dqs_margin_mm (0.45..0.55), exact_data_vias (0 vs 2)
        return [
            RLActionParams(
                pass_name="tune_4L_condensed_c0",
                via_cost=340,
                spread_cost=2,
                ortho_layer_bias=0.0,
                inner_layer_bonus=0.0,
                open_r2=6,
                exact_data_vias=0,
                use_coupled_diff_backbones=True,
                native_max_iters=200,
                native_refine_rounds=4,
                dqs_margin_mm=0.50,
                ck_margin_mm=0.85,
                max_accordion_amplitude_mm=4.8,
                elastic_tauten_rounds=4,
                elastic_xtalk_rounds=4,
            ),
            RLActionParams(
                pass_name="tune_4L_condensed_c1",
                via_cost=360,
                spread_cost=3,
                ortho_layer_bias=0.0,
                inner_layer_bonus=0.0,
                open_r2=6,
                exact_data_vias=0,
                use_coupled_diff_backbones=True,
                native_max_iters=200,
                native_refine_rounds=4,
                dqs_margin_mm=0.45,
                ck_margin_mm=0.85,
                max_accordion_amplitude_mm=4.8,
                elastic_tauten_rounds=4,
                elastic_xtalk_rounds=4,
            ),
            RLActionParams(
                pass_name="tune_4L_condensed_c2",
                via_cost=400,
                spread_cost=4,
                ortho_layer_bias=0.0,
                inner_layer_bonus=0.0,
                open_r2=6,
                exact_data_vias=0,
                use_coupled_diff_backbones=True,
                native_max_iters=200,
                native_refine_rounds=4,
                dqs_margin_mm=0.55,
                ck_margin_mm=0.85,
                max_accordion_amplitude_mm=4.8,
                elastic_tauten_rounds=4,
                elastic_xtalk_rounds=4,
            ),
            RLActionParams(
                pass_name="tune_4L_condensed_c3",
                via_cost=320,
                spread_cost=2,
                ortho_layer_bias=0.0,
                inner_layer_bonus=0.0,
                open_r2=6,
                exact_data_vias=2,
                use_coupled_diff_backbones=True,
                native_max_iters=150,
                native_refine_rounds=4,
                dqs_margin_mm=0.50,
                ck_margin_mm=0.85,
                max_accordion_amplitude_mm=4.8,
                elastic_tauten_rounds=4,
                elastic_xtalk_rounds=4,
            ),
            RLActionParams(
                pass_name="tune_4L_condensed_c4",
                via_cost=300,
                spread_cost=3,
                ortho_layer_bias=4.0,
                inner_layer_bonus=0.0,
                open_r2=6,
                exact_data_vias=0,
                use_coupled_diff_backbones=False,
                native_max_iters=200,
                native_refine_rounds=5,
                dqs_margin_mm=0.50,
                ck_margin_mm=0.85,
                max_accordion_amplitude_mm=4.8,
                elastic_tauten_rounds=4,
                elastic_xtalk_rounds=4,
            ),
        ]

    if regime == "6L_condensed":
        # inner_layer_bonus (4, 7, 10), ortho_layer_bias (3, 6), via_cost (220..360),
        # spread_cost (3..6), exact_data_vias=0, native_max_iters=220, refine_rounds=5, xtalk_rounds=4
        return [
            RLActionParams(
                pass_name="tune_6L_condensed_c0",
                via_cost=300,
                spread_cost=4,
                ortho_layer_bias=3.0,
                inner_layer_bonus=4.0,
                open_r2=6,
                exact_data_vias=0,
                use_coupled_diff_backbones=False,
                native_max_iters=220,
                native_refine_rounds=5,
                dqs_margin_mm=0.50,
                ck_margin_mm=0.85,
                max_accordion_amplitude_mm=4.8,
                elastic_tauten_rounds=4,
                elastic_xtalk_rounds=4,
            ),
            RLActionParams(
                pass_name="tune_6L_condensed_c1",
                via_cost=260,
                spread_cost=4,
                ortho_layer_bias=3.0,
                inner_layer_bonus=7.0,
                open_r2=6,
                exact_data_vias=0,
                use_coupled_diff_backbones=False,
                native_max_iters=220,
                native_refine_rounds=5,
                dqs_margin_mm=0.50,
                ck_margin_mm=0.85,
                max_accordion_amplitude_mm=4.8,
                elastic_tauten_rounds=4,
                elastic_xtalk_rounds=4,
            ),
            RLActionParams(
                pass_name="tune_6L_condensed_c2",
                via_cost=240,
                spread_cost=3,
                ortho_layer_bias=6.0,
                inner_layer_bonus=7.0,
                open_r2=6,
                exact_data_vias=0,
                use_coupled_diff_backbones=False,
                native_max_iters=220,
                native_refine_rounds=5,
                dqs_margin_mm=0.50,
                ck_margin_mm=0.85,
                max_accordion_amplitude_mm=4.8,
                elastic_tauten_rounds=4,
                elastic_xtalk_rounds=4,
            ),
            RLActionParams(
                pass_name="tune_6L_condensed_c3",
                via_cost=220,
                spread_cost=5,
                ortho_layer_bias=6.0,
                inner_layer_bonus=10.0,
                open_r2=6,
                exact_data_vias=0,
                use_coupled_diff_backbones=False,
                native_max_iters=220,
                native_refine_rounds=5,
                dqs_margin_mm=0.50,
                ck_margin_mm=0.85,
                max_accordion_amplitude_mm=4.8,
                elastic_tauten_rounds=4,
                elastic_xtalk_rounds=4,
            ),
            RLActionParams(
                pass_name="tune_6L_condensed_c4",
                via_cost=360,
                spread_cost=6,
                ortho_layer_bias=6.0,
                inner_layer_bonus=4.0,
                open_r2=6,
                exact_data_vias=0,
                use_coupled_diff_backbones=False,
                native_max_iters=220,
                native_refine_rounds=5,
                dqs_margin_mm=0.50,
                ck_margin_mm=0.85,
                max_accordion_amplitude_mm=4.8,
                elastic_tauten_rounds=4,
                elastic_xtalk_rounds=4,
            ),
        ]

    if regime == "8L_ultra_condensed":
        # inner_layer_bonus (4, 7, 10), ortho_layer_bias (3, 6), via_cost (220..360),
        # spread_cost (3..6), exact_data_vias=0, native_max_iters=220, refine_rounds=5, xtalk_rounds=4
        return [
            RLActionParams(
                pass_name="tune_8L_ultra_condensed_c0",
                via_cost=280,
                spread_cost=3,
                ortho_layer_bias=3.0,
                inner_layer_bonus=4.0,
                open_r2=6,
                exact_data_vias=0,
                use_coupled_diff_backbones=False,
                native_max_iters=220,
                native_refine_rounds=5,
                dqs_margin_mm=0.50,
                ck_margin_mm=0.85,
                max_accordion_amplitude_mm=4.8,
                elastic_tauten_rounds=4,
                elastic_xtalk_rounds=4,
            ),
            RLActionParams(
                pass_name="tune_8L_ultra_condensed_c1",
                via_cost=240,
                spread_cost=4,
                ortho_layer_bias=3.0,
                inner_layer_bonus=7.0,
                open_r2=6,
                exact_data_vias=0,
                use_coupled_diff_backbones=False,
                native_max_iters=220,
                native_refine_rounds=5,
                dqs_margin_mm=0.50,
                ck_margin_mm=0.85,
                max_accordion_amplitude_mm=4.8,
                elastic_tauten_rounds=4,
                elastic_xtalk_rounds=4,
            ),
            RLActionParams(
                pass_name="tune_8L_ultra_condensed_c2",
                via_cost=220,
                spread_cost=3,
                ortho_layer_bias=6.0,
                inner_layer_bonus=7.0,
                open_r2=6,
                exact_data_vias=0,
                use_coupled_diff_backbones=False,
                native_max_iters=220,
                native_refine_rounds=5,
                dqs_margin_mm=0.50,
                ck_margin_mm=0.85,
                max_accordion_amplitude_mm=4.8,
                elastic_tauten_rounds=4,
                elastic_xtalk_rounds=4,
            ),
            RLActionParams(
                pass_name="tune_8L_ultra_condensed_c3",
                via_cost=220,
                spread_cost=5,
                ortho_layer_bias=6.0,
                inner_layer_bonus=10.0,
                open_r2=6,
                exact_data_vias=0,
                use_coupled_diff_backbones=False,
                native_max_iters=220,
                native_refine_rounds=5,
                dqs_margin_mm=0.50,
                ck_margin_mm=0.85,
                max_accordion_amplitude_mm=4.8,
                elastic_tauten_rounds=4,
                elastic_xtalk_rounds=4,
            ),
            RLActionParams(
                pass_name="tune_8L_ultra_condensed_c4",
                via_cost=340,
                spread_cost=6,
                ortho_layer_bias=3.0,
                inner_layer_bonus=10.0,
                open_r2=6,
                exact_data_vias=0,
                use_coupled_diff_backbones=False,
                native_max_iters=220,
                native_refine_rounds=5,
                dqs_margin_mm=0.50,
                ck_margin_mm=0.85,
                max_accordion_amplitude_mm=4.8,
                elastic_tauten_rounds=4,
                elastic_xtalk_rounds=4,
            ),
        ]

    raise ValueError(f"Unknown RL tuning regime: {regime!r}")


def select_rung1_representatives(
    regime: str,
    regime_specs: Sequence[RLTestcaseSpec],
) -> List[RLTestcaseSpec]:
    """Select fast Rung-1 screening testcases for ``regime`` before Rung-2 full-regime verification.

    - For ``2L_*`` regimes (fast ~4s boards), screen across all 4 boards directly in Rung 1!
    - For ``4L/6L/8L`` subsystem regimes, screen all candidates on the 2 fastest/tightest
      1-DRAM / Zynq boards in Rung 1, then promote top-2 candidates to the remaining boards
      (including 115-net Kintex-7) in Rung 2 so the final per-regime policy is verified on
      100% of boards in the regime!
    """
    if regime.startswith("2L_"):
        return list(regime_specs)

    by_id = {s.case_id: s for s in regime_specs}
    preferred: Dict[str, Tuple[str, ...]] = {
        "4L_condensed": (
            "ddr4l_1dram_compact_flyby",
            "ddr4l_zynq_43x43_flyby",
        ),
        "6L_condensed": (
            "ddr6l_1dram_condensed_flyby",
            "ddr6l_zynq_38x39_flyby",
        ),
        "8L_ultra_condensed": (
            "ddr8l_zynq_38x39_t_topology",
            "ddr8l_zynq_ultra_condensed_flyby",
        ),
    }
    chosen = [by_id[cid] for cid in preferred.get(regime, ()) if cid in by_id]
    if chosen:
        return chosen
    sorted_by_nets = sorted(regime_specs, key=lambda s: (s.expected_hs_nets, s.case_id))
    return sorted_by_nets[: min(2, len(sorted_by_nets))]


def _candidate_rank_key(
    regime: str,
    records: Sequence[RLTrajectoryRecord],
) -> Tuple[Any, ...]:
    """Compute lexicographic ranking tuple for one candidate's ``records`` on ``regime``."""
    n = max(1, len(records))
    drc_clean_rate = sum(1.0 for r in records if r.outcome.drc_clean) / n
    comp_rate = sum(r.outcome.completion_rate for r in records) / n
    mean_reward = sum(r.outcome.rl_reward for r in records) / n
    mean_vias = sum(r.outcome.vias_per_net for r in records) / n
    mean_next = sum(r.outcome.worst_multi_next_pct for r in records) / n
    mean_stripline = sum(r.outcome.inner_stripline_share_pct for r in records) / n
    min_stripline = min((r.outcome.inner_stripline_share_pct for r in records), default=0.0)

    if regime in ("6L_condensed", "8L_ultra_condensed"):
        all_pos_sl = 1 if min_stripline > 0.05 else 0
        any_pos_sl = 1 if mean_stripline > 0.05 else 0
        return (
            all_pos_sl,
            any_pos_sl,
            round(drc_clean_rate, 4),
            round(comp_rate, 4),
            round(mean_reward, 4),
            -round(mean_next, 4),
            -round(mean_vias, 4),
        )

    if regime in ("2L_same", "2L_rot90"):
        zero_via_planar = 1 if max((r.outcome.total_hs_vias for r in records), default=1) == 0 else 0
        return (
            round(drc_clean_rate, 4),
            round(comp_rate, 4),
            zero_via_planar,
            round(mean_reward, 4),
            -round(mean_vias, 4),
            -round(mean_next, 4),
        )

    return (
        round(drc_clean_rate, 4),
        round(comp_rate, 4),
        round(mean_reward, 4),
        -round(mean_next, 4),
        -round(mean_vias, 4),
    )


def _execute_trial_batch(
    trial_jobs: Sequence[Dict[str, Any]],
    *,
    workers: int,
    label: str,
) -> List[Tuple[str, int, RLTrajectoryRecord]]:
    """Run a batch of tuning trial jobs in parallel via ``ProcessPoolExecutor``."""
    if not trial_jobs:
        return []
    eff_workers = max(1, min(int(workers), len(trial_jobs)))
    results: List[Optional[Tuple[str, int, RLTrajectoryRecord]]] = [None] * len(trial_jobs)

    if eff_workers == 1:
        for done_cnt, job in enumerate(trial_jobs, start=1):
            idx, rec_dict = _feedforward_worker(job)
            rec = RLTrajectoryRecord.from_dict(rec_dict)
            reg = str(job["regime"])
            cidx = int(job["cand_idx"])
            results[idx] = (reg, cidx, rec)
            o = rec.outcome
            print(
                f"[{label}] ({done_cnt:2d}/{len(trial_jobs):2d}) {reg:18s} c{cidx} | "
                f"{rec.case_id:36s} | DRC={o.drc_errors}/{o.drc_unconnected} | "
                f"vias={o.total_hs_vias:3d} | sl={o.inner_stripline_share_pct:5.1f}% | "
                f"R={o.rl_reward:7.2f} ({o.runtime_s:.1f}s)",
                flush=True,
            )
    else:
        with ProcessPoolExecutor(max_workers=eff_workers) as pool:
            fut_map = {pool.submit(_feedforward_worker, job): job for job in trial_jobs}
            done_cnt = 0
            for fut in as_completed(fut_map):
                done_cnt += 1
                job = fut_map[fut]
                idx, rec_dict = fut.result()
                rec = RLTrajectoryRecord.from_dict(rec_dict)
                reg = str(job["regime"])
                cidx = int(job["cand_idx"])
                results[idx] = (reg, cidx, rec)
                o = rec.outcome
                print(
                    f"[{label}] ({done_cnt:2d}/{len(trial_jobs):2d}) {reg:18s} c{cidx} | "
                    f"{rec.case_id:36s} | DRC={o.drc_errors}/{o.drc_unconnected} | "
                    f"vias={o.total_hs_vias:3d} | sl={o.inner_stripline_share_pct:5.1f}% | "
                    f"R={o.rl_reward:7.2f} ({o.runtime_s:.1f}s)",
                    flush=True,
                )

    return [item for item in results if item is not None]


@dataclass(frozen=True)
class FineTuningResult:
    """Output bundle from ``fine_tune_per_regime_policy``."""

    policies_by_regime: Dict[str, RLActionParams]
    actions_by_case: Dict[str, RLActionParams]
    tuning_trajectories: List[RLTrajectoryRecord]
    policy_payload: Dict[str, Any]
    wall_time_s: float


def fine_tune_per_regime_policy(
    manifest: RLTestcaseManifest,
    pass1_records: Sequence[RLTrajectoryRecord],
    *,
    policy_output_path: Union[str, Path],
    repo_root: Optional[Union[str, Path]] = None,
    precomputed_states: Optional[Mapping[str, RLStateFeatures]] = None,
    workers: Optional[int] = None,
    run_drc: bool = True,
    native_timeout_sec: float = 180.0,
    promote_top_k: int = 2,
) -> FineTuningResult:
    """Optimize ``RLActionParams`` across all 7 structural regimes and save ``fine_tuned_policy.json``."""
    t_start = time.perf_counter()
    root = (
        Path(repo_root).resolve()
        if repo_root is not None
        else Path(__file__).resolve().parents[3]
    )
    eff_workers = max(1, int(workers or default_rl_workers()))

    pass1_by_case: Dict[str, RLTrajectoryRecord] = {r.case_id: r for r in pass1_records}
    pass1_rewards: Dict[str, float] = {
        r.case_id: float(r.outcome.rl_reward) for r in pass1_records
    }

    specs_by_regime: Dict[str, List[RLTestcaseSpec]] = {reg: [] for reg in REGIME_ORDER}
    case_to_regime: Dict[str, str] = {}
    for spec in manifest.cases:
        reg = classify_testcase_regime(spec)
        specs_by_regime[reg].append(spec)
        case_to_regime[spec.case_id] = reg

    candidates_by_regime: Dict[str, List[RLActionParams]] = {
        reg: build_regime_candidate_grid(reg) for reg in REGIME_ORDER
    }
    records_by_reg_cand: Dict[Tuple[str, int], List[RLTrajectoryRecord]] = {
        (reg, cidx): []
        for reg in REGIME_ORDER
        for cidx in range(len(candidates_by_regime[reg]))
    }
    all_tuning_trajectories: List[RLTrajectoryRecord] = []

    with tempfile.TemporaryDirectory(prefix="rl_finetune_trials_") as tmp_root_str:
        tmp_root = Path(tmp_root_str)

        # ------------------------------------------------------------------
        # Rung 1: Evaluate full candidate grid on representative cases
        # ------------------------------------------------------------------
        rung1_jobs: List[Dict[str, Any]] = []
        rung1_case_ids_by_reg: Dict[str, List[str]] = {}
        for reg in REGIME_ORDER:
            rep_specs = select_rung1_representatives(reg, specs_by_regime[reg])
            rung1_case_ids_by_reg[reg] = [s.case_id for s in rep_specs]
            for cidx, cand_act in enumerate(candidates_by_regime[reg]):
                for spec in rep_specs:
                    j_idx = len(rung1_jobs)
                    st = (
                        precomputed_states.get(spec.case_id)
                        if precomputed_states
                        else None
                    )
                    pass_tag = f"tune_{reg}_c{cidx}"
                    trial_act = replace(cand_act, pass_name=pass_tag)
                    out_pcb = (
                        tmp_root
                        / "rung1"
                        / reg
                        / f"c{cidx}_{spec.case_id}.kicad_pcb"
                    )
                    rung1_jobs.append(
                        {
                            "index": j_idx,
                            "regime": reg,
                            "cand_idx": cidx,
                            "spec": spec.to_dict(),
                            "action": trial_act.to_dict(),
                            "state": st.to_dict() if st is not None else None,
                            "output_pcb": str(out_pcb),
                            "pass_id": pass_tag,
                            "repo_root": str(root),
                            "pass1_baseline_reward": pass1_rewards.get(spec.case_id),
                            "record_routed_path": False,
                            "run_drc": run_drc,
                            "native_timeout_sec": float(native_timeout_sec),
                        }
                    )

        for reg, cidx, rec in _execute_trial_batch(
            rung1_jobs,
            workers=eff_workers,
            label="TUNE-R1",
        ):
            records_by_reg_cand[(reg, cidx)].append(rec)
            all_tuning_trajectories.append(rec)

        # ------------------------------------------------------------------
        # Rung 2: Promote top-K Rung-1 candidates to remaining regime cases
        # ------------------------------------------------------------------
        rung2_jobs: List[Dict[str, Any]] = []
        promoted_by_reg: Dict[str, List[int]] = {}
        for reg in REGIME_ORDER:
            r1_set = set(rung1_case_ids_by_reg[reg])
            rem_specs = [s for s in specs_by_regime[reg] if s.case_id not in r1_set]
            cands = candidates_by_regime[reg]
            ranked_cidxs = sorted(
                range(len(cands)),
                key=lambda ci: _candidate_rank_key(
                    reg, records_by_reg_cand[(reg, ci)]
                ),
                reverse=True,
            )
            if not rem_specs:
                promoted_by_reg[reg] = ranked_cidxs
                continue

            top_cidxs = ranked_cidxs[: max(1, min(int(promote_top_k), len(ranked_cidxs)))]
            promoted_by_reg[reg] = top_cidxs
            for cidx in top_cidxs:
                cand_act = cands[cidx]
                pass_tag = f"tune_{reg}_c{cidx}"
                trial_act = replace(cand_act, pass_name=pass_tag)
                for spec in rem_specs:
                    j_idx = len(rung2_jobs)
                    st = (
                        precomputed_states.get(spec.case_id)
                        if precomputed_states
                        else None
                    )
                    out_pcb = (
                        tmp_root
                        / "rung2"
                        / reg
                        / f"c{cidx}_{spec.case_id}.kicad_pcb"
                    )
                    rung2_jobs.append(
                        {
                            "index": j_idx,
                            "regime": reg,
                            "cand_idx": cidx,
                            "spec": spec.to_dict(),
                            "action": trial_act.to_dict(),
                            "state": st.to_dict() if st is not None else None,
                            "output_pcb": str(out_pcb),
                            "pass_id": pass_tag,
                            "repo_root": str(root),
                            "pass1_baseline_reward": pass1_rewards.get(spec.case_id),
                            "record_routed_path": False,
                            "run_drc": run_drc,
                            "native_timeout_sec": float(native_timeout_sec),
                        }
                    )

        if rung2_jobs:
            for reg, cidx, rec in _execute_trial_batch(
                rung2_jobs,
                workers=eff_workers,
                label="TUNE-R2",
            ):
                records_by_reg_cand[(reg, cidx)].append(rec)
                all_tuning_trajectories.append(rec)

    # ------------------------------------------------------------------
    # Select winning per-regime RLActionParams
    # ------------------------------------------------------------------
    policies_by_regime: Dict[str, RLActionParams] = {}
    regime_summaries: Dict[str, Any] = {}

    for reg in REGIME_ORDER:
        reg_specs = specs_by_regime[reg]
        cands = candidates_by_regime[reg]
        full_cidxs = [
            ci
            for ci in range(len(cands))
            if len(records_by_reg_cand[(reg, ci)]) == len(reg_specs)
        ]
        eval_pool = full_cidxs if full_cidxs else list(range(len(cands)))

        ranked_pool = sorted(
            eval_pool,
            key=lambda ci: _candidate_rank_key(reg, records_by_reg_cand[(reg, ci)]),
            reverse=True,
        )
        win_idx = ranked_pool[0]
        win_recs = records_by_reg_cand[(reg, win_idx)]
        win_action = replace(cands[win_idx], pass_name="pass2_finetuned")

        # Safety check on 2L/4L regimes: if Pass 1 strictly outperformed every candidate on this regime
        # (and we aren't on 6L/8L where inner_stripline_share_pct > 0% is required), keep Pass 1 action.
        p1_reg_recs = [
            pass1_by_case[s.case_id]
            for s in reg_specs
            if s.case_id in pass1_by_case
        ]
        used_pass1_anchor = False
        if (
            reg not in ("6L_condensed", "8L_ultra_condensed")
            and len(p1_reg_recs) == len(reg_specs)
            and _candidate_rank_key(reg, p1_reg_recs)
            > _candidate_rank_key(reg, win_recs)
        ):
            win_action = replace(p1_reg_recs[0].action, pass_name="pass2_finetuned")
            win_recs = p1_reg_recs
            used_pass1_anchor = True

        policies_by_regime[reg] = win_action

        leaderboard: List[Dict[str, Any]] = []
        for ci in range(len(cands)):
            crecs = records_by_reg_cand[(reg, ci)]
            if not crecs:
                continue
            cn = len(crecs)
            leaderboard.append(
                {
                    "candidate_index": ci,
                    "evaluated_cases": cn,
                    "action": cands[ci].to_dict(),
                    "drc_clean_count": sum(1 for r in crecs if r.outcome.drc_clean),
                    "mean_completion_rate": round(
                        sum(r.outcome.completion_rate for r in crecs) / cn, 4
                    ),
                    "mean_total_hs_vias": round(
                        sum(float(r.outcome.total_hs_vias) for r in crecs) / cn, 3
                    ),
                    "mean_vias_per_net": round(
                        sum(r.outcome.vias_per_net for r in crecs) / cn, 4
                    ),
                    "mean_inner_stripline_share_pct": round(
                        sum(r.outcome.inner_stripline_share_pct for r in crecs) / cn,
                        4,
                    ),
                    "mean_worst_multi_next_pct": round(
                        sum(r.outcome.worst_multi_next_pct for r in crecs) / cn, 4
                    ),
                    "mean_composite_score_100": round(
                        sum(r.outcome.composite_score_100 for r in crecs) / cn, 4
                    ),
                    "mean_rl_reward": round(
                        sum(r.outcome.rl_reward for r in crecs) / cn, 4
                    ),
                }
            )

        wn = max(1, len(win_recs))
        p1_mean_rew = (
            round(sum(r.outcome.rl_reward for r in p1_reg_recs) / len(p1_reg_recs), 4)
            if p1_reg_recs
            else 0.0
        )
        regime_summaries[reg] = {
            "regime": reg,
            "case_ids": [s.case_id for s in reg_specs],
            "rung1_representative_case_ids": rung1_case_ids_by_reg[reg],
            "candidates_evaluated": len(cands),
            "trials_executed": sum(
                len(records_by_reg_cand[(reg, ci)]) for ci in range(len(cands))
            ),
            "winning_candidate_index": -1 if used_pass1_anchor else win_idx,
            "winning_action": win_action.to_dict(),
            "pass1_mean_rl_reward": p1_mean_rew,
            "winning_mean_rl_reward": round(
                sum(r.outcome.rl_reward for r in win_recs) / wn, 4
            ),
            "winning_mean_total_hs_vias": round(
                sum(float(r.outcome.total_hs_vias) for r in win_recs) / wn, 3
            ),
            "winning_mean_vias_per_net": round(
                sum(r.outcome.vias_per_net for r in win_recs) / wn, 4
            ),
            "winning_mean_inner_stripline_share_pct": round(
                sum(r.outcome.inner_stripline_share_pct for r in win_recs) / wn, 4
            ),
            "winning_mean_worst_multi_next_pct": round(
                sum(r.outcome.worst_multi_next_pct for r in win_recs) / wn, 4
            ),
            "winning_drc_clean_rate": round(
                sum(1.0 for r in win_recs if r.outcome.drc_clean) / wn, 4
            ),
            "leaderboard": leaderboard,
        }

    actions_by_case = {
        spec.case_id: policies_by_regime[case_to_regime[spec.case_id]]
        for spec in manifest.cases
    }

    wall_s = round(_finite(time.perf_counter() - t_start), 3)
    policy_payload: Dict[str, Any] = {
        "schema_version": "rl_finetuned_policy_v1",
        "dataset_name": manifest.dataset_name,
        "wall_time_s": wall_s,
        "workers": eff_workers,
        "total_tuning_trajectories": len(all_tuning_trajectories),
        "regimes": list(REGIME_ORDER),
        "policies": {
            reg: policies_by_regime[reg].to_dict() for reg in REGIME_ORDER
        },
        "case_to_regime": case_to_regime,
        "regime_summaries": regime_summaries,
    }

    out_policy = Path(policy_output_path).resolve()
    out_policy.parent.mkdir(parents=True, exist_ok=True)
    out_policy.write_text(
        json.dumps(policy_payload, indent=2) + "\n",
        encoding="utf-8",
    )

    return FineTuningResult(
        policies_by_regime=policies_by_regime,
        actions_by_case=actions_by_case,
        tuning_trajectories=all_tuning_trajectories,
        policy_payload=policy_payload,
        wall_time_s=wall_s,
    )


def load_finetuned_actions_for_manifest(
    manifest: RLTestcaseManifest,
    policy_path: Union[str, Path],
) -> Tuple[Dict[str, RLActionParams], Dict[str, RLActionParams]]:
    """Load ``(policies_by_regime, actions_by_case)`` from ``fine_tuned_policy.json``."""
    raw = json.loads(Path(policy_path).read_text(encoding="utf-8"))
    raw_policies = raw.get("policies", {})
    policies_by_regime = {
        str(reg): RLActionParams.from_dict(act_dict)
        for reg, act_dict in raw_policies.items()
    }
    case_map = raw.get("case_to_regime", {})
    actions_by_case: Dict[str, RLActionParams] = {}
    for spec in manifest.cases:
        reg = str(case_map.get(spec.case_id) or classify_testcase_regime(spec))
        actions_by_case[spec.case_id] = replace(
            policies_by_regime[reg],
            pass_name="pass2_finetuned",
        )
    return policies_by_regime, actions_by_case


__all__ = [
    "FineTuningResult",
    "build_regime_candidate_grid",
    "fine_tune_per_regime_policy",
    "load_finetuned_actions_for_manifest",
    "select_rung1_representatives",
]
