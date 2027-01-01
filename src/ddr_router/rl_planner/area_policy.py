"""Offline contextual bandit for area-efficient routing on a placed board.

The reward model uses measured outcomes, with one action per complete routing
attempt. Estimate expected reward locally in geometry space. Keeping the
outcomes allows the model to be rescored for a new interface's constraints.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from ..interface import MemoryLimits
from ..rl_dataset.schema import RLActionParams, RLStateFeatures


@dataclass(frozen=True)
class Feedback:
    area_mm2: float
    completion: float
    errors: int
    unconnected: int
    pair_ps: float
    byte_ps: float
    command_ps: float
    next_pct: float
    se_pct: float
    diff_pct: float
    # Historical trials only logged a subset of today's checks.
    verified: bool | None = None
    measurements: dict[str, float] | None = None
    expected: dict[str, int] | None = None

    @classmethod
    def from_report(cls, report: dict) -> Feedback:
        """Retain the path denominators so changed timing limits can be rescored."""
        checks = {c["name"]: c for c in report["checks"]}
        m = {name: c["measured"] for name, c in checks.items()}
        expected = {name: int(checks[name]["maximum"])
                    for name in ("nets", "paths", "data_paths", "pair_paths", "command_paths")}
        completion = min(m[name] / max(1, n) for name, n in expected.items())
        return cls(
            report["routing_area_mm2"], completion,
            max(m["refilled_errors"], m["saved_errors"]),
            max(m["refilled_unconnected"], m["saved_unconnected"]),
            m["pair_ps"], m["dq_dqs_ps"], m["acc_ck_ps"], m["next_pct"],
            m["se_pct"], m["diff_pct"], report["passed"], m, expected,
        )

    def reward(self, state: RLStateFeatures, limits: MemoryLimits) -> float:
        """Return a bounded reward, reserving the top tier for verified copper."""
        values = [v for v in asdict(self).values() if isinstance(v, (int, float))]
        values.extend((self.measurements or {}).values())
        if not all(math.isfinite(v) for v in values):
            raise ValueError("Feedback must be finite")
        if self.area_mm2 <= 0 or not 0 <= self.completion <= 1:
            return -10.0
        if self.completion < 1.0 or self.unconnected:
            return -8.0 + self.completion - min(1, self.unconnected / max(state.hs_net_count, 1))
        if self.errors:
            return -4.0 - min(2, math.log1p(self.errors) / 2)
        coverage = self.area_mm2 / max(1.0, state.board_area_mm2)
        area_reward = 1.0 / (1.0 + coverage)
        if self.measurements:
            m = self.measurements
            if not self.expected or any(n <= 0 or m.get(key) != n for key, n in self.expected.items()):
                return -8.0
            if (not m.get("drc_clean") or not m.get("drc_ran") or m.get("native_conflicts")
                    or m.get("plane_segments") != 0):
                return -4.0
            costs = []
            for name, (low, high) in limits.bounds().items():
                value = m[name]
                if low is not None and value < low:
                    costs.append(math.log1p((low - value) / max(abs(low), 0.1)))
                if high is not None and value > high:
                    costs.append(math.log1p((value - high) / max(abs(high), 0.1)))
            if not costs:
                return 2.0 + area_reward
            return area_reward - min(3.0, sum(costs) + 0.15 * len(costs))
        # The archive contains delays only. Approximate mm budgets at 6 ps/mm
        # for historical reward shaping. Verification uses the measured paths.
        excess = [
            self.next_pct - limits.max_next_pct,
            limits.min_se_in_tolerance_pct - self.se_pct,
            limits.min_diff_in_tolerance_pct - self.diff_pct,
        ]
        if state.num_copper_layers > 2:
            excess += [
                self.pair_ps / (limits.pair_ps or limits.pair_mm * 6) - 1,
                self.byte_ps / (limits.dq_dqs_ps or limits.dq_dqs_mm * 6) - 1,
                self.command_ps / (limits.acc_ck_ps or limits.acc_ck_mm * 6) - 1,
            ]
        penalty = sum(math.log1p(max(0, e)) for e in excess)
        return area_reward - min(3, penalty * 0.08) - int(self.verified is False)


# Geometry and channel pressure, with scales in their native physical units.
# Constant stackup-dependent fields are handled by separating action sets.
_SCALES = {
    "hs_net_count": 48.0, "byte_lane_count": 4.0, "shared_acc_count": 24.0,
    "kendall_tau_inversion_ratio": 0.3, "orientation_angle_delta_deg": 90.0,
    "ctrl_to_dram_gap_mm": 8.0, "mean_pin_span_mm": 8.0,
    "channel_capacity_ratio_kappa": 2.0, "placement_density_pct": 30.0,
    "aspect_ratio": 0.6,
}


def _features(state: RLStateFeatures) -> tuple[float, ...]:
    return tuple(float(getattr(state, key)) / scale for key, scale in _SCALES.items())


@dataclass(frozen=True)
class Trial:
    state: RLStateFeatures
    action: RLActionParams
    outcome: Feedback
    stackup: str | None = None
    topology: str | None = None


class AreaPolicy:
    """Kernel regression of action values, with optional online observations."""

    def __init__(self, trials: list[Trial] | None = None):
        self.trials = list(trials or ())

    def observe(
        self, state: RLStateFeatures, action: RLActionParams, outcome: Feedback, *,
        stackup: str | None = None, topology: str | None = None,
    ) -> None:
        outcome.reward(state, MemoryLimits())  # reject nonfinite data at ingestion
        self.trials.append(Trial(state, action, outcome, stackup, topology))

    def rank(
        self, state: RLStateFeatures, limits: MemoryLimits, *,
        stackup: str | None = None, topology: str | None = None, allow_channel: bool = True,
        receivers: int | None = None,
    ) -> list[tuple[RLActionParams, float]]:
        examples = [t for t in self.trials if t.state.num_copper_layers == state.num_copper_layers]
        if not examples:
            raise ValueError(f"No observations for {state.num_copper_layers} copper layers")
        if not allow_channel:
            examples = [t for t in examples if not t.action.aligned_channel]
        if receivers == 1:
            # The first hop can reserve length for any clock. Only shared
            # clock branches require a second receiver.
            examples = [t for t in examples if t.action.clock_branch_mm is None]
        if not examples:
            return [(RLActionParams(), 0.0)]
        delta = np.array([_features(t.state) for t in examples]) - _features(state)
        dist2 = np.sum(delta ** 2, axis=1)
        # Unlabelled archive data supplies a prior. Prefer measurements in
        # the requested electrical environment and branch topology.
        for i, t in enumerate(examples):
            if state.surface_access is not None and t.state.surface_access is not None:
                dist2[i] += ((state.surface_access - t.state.surface_access) / 0.12) ** 2
            # Regular monotone pin banks have different escape options
            # from crossed banks even at the same pitch and surface access.
            if (state.kendall_tau_inversion_ratio == 0) != (t.state.kendall_tau_inversion_ratio == 0):
                dist2[i] += 8.0
            if topology and t.topology and topology != t.topology:
                dist2[i] += 6.0
            if stackup and t.stackup and stackup != t.stackup:
                dist2[i] += 4.0
        weights = np.exp(-0.5 * np.minimum(100.0, dist2 - dist2.min()))
        scores = {}
        for t, weight in zip(examples, weights):
            # An identically configured action from a different generation is the same arm.
            arm = replace(t.action, pass_name="area_policy")
            value, count = scores.get(arm, (0.0, 0.0))
            scores[arm] = value + weight * t.outcome.reward(t.state, limits), count + weight
        prior = sum(v for v, _ in scores.values()) / sum(w for _, w in scores.values())
        estimates = [(arm, float((v + 0.1 * prior) / (w + 0.1))) for arm, (v, w) in scores.items()]
        return sorted(estimates, key=lambda x: -x[1])

    def choose(
        self, state: RLStateFeatures, limits: MemoryLimits, *,
        stackup: str | None = None, topology: str | None = None, allow_channel: bool = True,
        receivers: int | None = None,
    ) -> RLActionParams:
        return self.rank(state, limits, stackup=stackup, topology=topology,
                         allow_channel=allow_channel, receivers=receivers)[0][0]

    def save(self, path: str | Path) -> None:
        data = {"version": 1, "trials": [asdict(t) for t in self.trials]}
        Path(path).write_text(json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n",
                              encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path | None = None) -> AreaPolicy:
        path = Path(path) if path else Path(__file__).with_name("area_policy.json")
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("version") != 1:
            raise ValueError("Unsupported area policy version")
        policy = cls()
        for row in data["trials"]:
            policy.observe(RLStateFeatures.from_dict(row["state"]),
                           RLActionParams.from_dict(row["action"]), Feedback(**row["outcome"]),
                           stackup=row.get("stackup"), topology=row.get("topology"))
        return policy
