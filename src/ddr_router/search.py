"""Bounded, feedback-driven search across legal placements and routing actions."""

from __future__ import annotations

import math
import shutil
import tempfile
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from time import perf_counter

from .api import InterfaceInput, RouteReport, _prepare, route_ddr
from .design import MemoryDesign
from .interface import MemoryInterface, MemoryLimits
from .rl_dataset.generator import extract_rl_state_features
from .rl_dataset.schema import RLActionParams, RLStateFeatures
from .rl_planner.area_policy import AreaPolicy, Feedback
from .xp.channel import aligned_channel


@dataclass(frozen=True)
class Attempt:
    action: RLActionParams
    channel_mm: float | None
    runtime_s: float
    failures: list[str]
    measurements: dict[str, int | float]
    reward: float | None
    error: str | None = None
    stage_timings_s: dict[str, float] = field(default_factory=dict)


@dataclass
class SearchReport:
    """The best saved attempt, with a compact history for comparison."""

    best: RouteReport
    selected: int
    runtime_s: float
    attempts: list[Attempt] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return self.best.passed

    def to_dict(self) -> dict:
        return {**self.best.to_dict(), "search": {
            "selected": self.selected, "runtime_s": self.runtime_s,
            "attempts": [asdict(a) for a in self.attempts],
        }}


@dataclass
class _Layout:
    pcb: Path
    spec: MemoryInterface | None
    stackup: str
    topology: str
    state: RLStateFeatures
    channel_mm: float | None
    allow_channel: bool
    receivers: int
    tried: set[RLActionParams] = field(default_factory=set)
    timing_misses: list[RLActionParams] = field(default_factory=list)

    def options(self, model: AreaPolicy, limits: MemoryLimits):
        if not any(t.state.num_copper_layers == self.state.num_copper_layers for t in model.trials):
            ranking = [(RLActionParams(), 0.0)]
        else:
            ranking = model.rank(self.state, limits, stackup=self.stackup, topology=self.topology,
                                 allow_channel=self.allow_channel, receivers=self.receivers)
        # Different training passes may reduce to the same executable command.
        def normalize(a):
            surface = a.surface_data or limits.max_byte_vias < 2
            return replace(
                a, pass_name="area_policy", use_coupled_diff_backbones=True,
                exact_data_vias=2 if limits.equal_byte_vias and not surface else 0,
                surface_data=surface, surface_clock=a.surface_clock or limits.max_acc_vias < 2,
                strobe_pattern=() if surface else a.strobe_pattern,
                native_refine_rounds=0, elastic_tauten_rounds=0, elastic_xtalk_rounds=0,
            )

        base, value = ranking[0]
        candidates = [(normalize(a), q) for a, q in ranking]
        # Explore the two physical routing styles and aperture settings even
        # when the user's checkpoint contains only one observed action.
        if self.allow_channel:
            candidates.append((normalize(RLActionParams(aligned_channel=True)), value - 0.025))
        base = replace(base, aligned_channel=False)
        # Do not force an untried surface-only breakout ahead of observed
        # actions on crossed pin banks with limited row access.
        crossed = self.state.kendall_tau_inversion_ratio > 0 and (
            self.state.surface_access is None or self.state.surface_access < 0.95
        )
        fallback = min(q for _, q in candidates) if crossed else value
        for i, change in enumerate((
            dict(surface_data=True, surface_clock=True),
            dict(surface_data=False, surface_clock=False, open_r2=4 if base.open_r2 != 4 else 6),
            dict(surface_data=True, surface_clock=False),
            dict(surface_data=False, surface_clock=True),
        )):
            candidates.append((normalize(replace(base, **change)), fallback - 0.05 * (i + 1)))
        for i in range(1, len(self.tried) + 2):
            candidates.append((normalize(replace(base, native_seed=base.native_seed + 6*i)),
                               fallback - 0.25 - 0.01 * i))
        # Repeating the same opening and seed often reproduces the same
        # escape geometry even with a different requested strobe length.
        if crossed and self.timing_misses:
            def retry_value(a, q):
                similar = sum(t.open_r2 == a.open_r2 for t in self.timing_misses)
                same_seed = sum(t.open_r2 == a.open_r2 and t.native_seed == a.native_seed
                                for t in self.timing_misses)
                return q - 0.10 * similar - 0.25 * same_seed

            candidates = [(a, retry_value(a, q)) for a, q in candidates]
        return [(a, q) for a, q in candidates if a not in self.tried]


def _layout(pcb, spec, channel):
    spec, cfg, board = _prepare(pcb, spec)
    state = extract_rl_state_features(board, stackup_preset=cfg.stackup.preset)
    limits = spec.limits if spec else MemoryLimits()
    eligible = not (spec and spec.guides) and aligned_channel(
        board, cfg, max_byte_vias=limits.max_byte_vias, max_acc_vias=limits.max_acc_vias,
    ) is not None
    return _Layout(pcb, spec, cfg.stackup.preset, cfg.topology.addr_cmd_ctrl_clock.mode,
                   state, channel, eligible, len(cfg.topology.addr_cmd_ctrl_clock.dram_order))


def _layouts(source, interface, folder, channels):
    if isinstance(source, MemoryDesign):
        if interface is not None:
            raise ValueError("MemoryDesign already declares its interface")
        if source.packages[source.interface.controller].at_mm is not None:
            if channels:
                raise ValueError("Cannot change the channel of a fixed placement")
            values = [None]
        else:
            values = list(dict.fromkeys([source.channel_mm, *channels]))
        for i, channel in enumerate(values):
            data = source.model_dump()
            if channel is not None:
                data["channel_mm"] = channel
            choice = MemoryDesign.model_validate(data)
            path = choice.write_pcb(folder / f"placement_{i}.kicad_pcb")
            yield _layout(path, choice.interface, channel)
    else:
        if channels:
            raise ValueError("Channel search requires an automatically placed MemoryDesign")
        yield _layout(Path(source), interface, None)


def optimize_ddr(
    source: MemoryDesign | str | Path, output: str | Path, *,
    interface: InterfaceInput = None, policy: AreaPolicy | None = None,
    attempts: int = 4, channels_mm: tuple[float, ...] = (),
    search_budget_s: float | None = None, first_pass: bool = False, portfolio: int = 1,
    native_timeout_s: float = 120.0, kicad_cli: Path | None = None,
) -> SearchReport:
    """Choose a verified route by absolute DDR area, learning after each attempt.

    A source path names a placed PCB. Use MemoryDesign.load for package maps.
    A search budget limits the launch of additional attempts. The current
    attempt always finishes its checks, so this is not a hard timeout.
    Set first_pass to stop as soon as any candidate passes all checks.
    """
    start = perf_counter()
    if not 1 <= attempts <= 256:
        raise ValueError("Expected 1-256 attempts")
    if search_budget_s is not None and (not math.isfinite(search_budget_s) or search_budget_s <= 0):
        raise ValueError("Search budget must be positive and finite")
    dest = Path(output)
    if dest.suffix != ".kicad_pcb":
        raise ValueError("Expected a .kicad_pcb output")
    if not isinstance(source, MemoryDesign):
        if Path(source).resolve() == dest.resolve() or (dest.exists() and Path(source).samefile(dest)):
            raise ValueError("Use a separate output PCB")
    model = policy if policy is not None else AreaPolicy.load()
    history = []
    winner = None
    with tempfile.TemporaryDirectory(prefix="ddr_search_") as tmp:
        folder = Path(tmp)
        layouts = list(_layouts(source, interface, folder, channels_mm))
        limits = layouts[0].spec.limits if layouts[0].spec else MemoryLimits()
        for i in range(attempts):
            if i and search_budget_s is not None:
                elapsed = perf_counter() - start
                expected = max(a.runtime_s for a in history)
                if elapsed + expected > search_budget_s:
                    break
            # Sample each authorized placement, then revisit promising ones.
            choices = []
            for j, layout in enumerate(layouts):
                options = layout.options(model, limits)
                if not options:
                    continue
                action, value = max(options, key=lambda item: item[1])
                bonus = math.sqrt(2 * math.log(i+1) / max(1, len(layout.tried)))
                choices.append((not layout.tried, -j if not layout.tried else value + bonus,
                                -j, action))
            if not choices:
                break
            _, _, neg_index, action = max(choices)
            layout = layouts[-neg_index]
            layout.tried.add(action)
            t0 = perf_counter()
            timeout = native_timeout_s
            if search_budget_s is not None:
                timeout = min(timeout, max(0.1, search_budget_s - (t0 - start)))
            try:
                report = route_ddr(
                    layout.pcb, folder / f"trial_{i}.kicad_pcb", interface=layout.spec,
                    action_override=action, policy=model, portfolio=portfolio,
                    native_timeout_s=timeout, kicad_cli=kicad_cli, retry_channel=False,
                )
            except (TimeoutError, RuntimeError) as exc:
                history.append(Attempt(action, layout.channel_mm, perf_counter()-t0,
                                       ["route_error"], {}, None, str(exc)))
                continue
            reward = Feedback.from_report(report.to_dict()).reward(layout.state, limits)
            layout.tried.add(report.action or action)
            history.append(Attempt(report.action or action, layout.channel_mm, report.runtime_s, report.failures,
                                   report.measurements(), reward, stage_timings_s=report.stage_timings_s))
            if any(k in report.failures for k in ("dq_dqs_ps", "dq_dqs_mm", "acc_ck_ps", "acc_ck_mm")):
                layout.timing_misses.append(report.action or action)
            # A failed route is only a diagnostic fallback. Never compare
            # densities across board sizes when an absolute area is available.
            score = (report.passed, -report.routing_area_mm2 if report.passed else reward)
            if winner is None or score > winner[0]:
                winner = score, i, report
            if report.passed and first_pass:
                break
        if winner is None:
            raise RuntimeError(f"No route could be evaluated. Last failure: {history[-1].error}")
        _, selected, best = winner
        dest.parent.mkdir(parents=True, exist_ok=True)
        for ext in (".kicad_pro", ".kicad_dru", ".kicad_pcb"):
            path = best.pcb.with_suffix(ext)
            if path.exists():
                shutil.copyfile(path, dest.with_suffix(ext))
        best.pcb = dest
    best.search_runtime_s = perf_counter() - start
    best.search_attempts = len(history)
    return SearchReport(best, selected, best.search_runtime_s, history)
