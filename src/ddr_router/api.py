"""Public KiCad integration for a placed, netlisted DDR interface."""

from __future__ import annotations

import json
from copy import copy
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from .config.presets import build_preset_config
from .config.schema import RouterConfig
from .eval.em_solver import evaluate_em_crosstalk_impedance
from .eval.quality_metrics import evaluate_routing_quality
from .eval.routing_density import evaluate_routing_density
from .interface import MemoryInterface, MemoryLimits, net_name
from .io.kicad_reader import read_kicad_pcb
from .io.kicad_writer import write_kicad_pcb
from .pipeline import _sync_kicad_project_file
from .io.kicad_stackup import dielectric_gaps_mm
from .model.board import BoardModel
from .rl_dataset.feedforward_runner import options_for_action
from .rl_dataset.generator import extract_rl_state_features
from .rl_dataset.schema import RLActionParams
from .rl_planner.area_policy import AreaPolicy, Feedback
from .rl_planner.env_4layer import measure_backside_overshoot_mm
from .topology import resolve_dram_order
from .topology.base import resolve_source_ref
from .xp.channel import aligned_channel
from .xp.pipeline_v2 import (
    _auto_compute_dqs_pre_expansion_slack, _detect_stackup_preset_from_board,
    add_ground_stitches, run_xp_pipeline, save_filled_planes,
)
from .xp.types import XPConfig


@dataclass(frozen=True)
class Check:
    name: str
    measured: int | float
    minimum: int | float | None = None
    maximum: int | float | None = None

    @property
    def passed(self) -> bool:
        return ((self.minimum is None or self.measured >= self.minimum)
                and (self.maximum is None or self.measured <= self.maximum))


@dataclass
class RouteReport:
    pcb: Path
    stackup: str
    topology: str
    routing_area_mm2: float
    board_area_mm2: float
    checks: list[Check]
    runtime_s: float
    stage_timings_s: dict[str, float] = field(default_factory=dict)
    action: RLActionParams | None = None
    pin_swaps: dict[str, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    flight_time: dict = field(default_factory=dict)
    routing_guides: dict = field(default_factory=dict)
    interface: MemoryInterface | None = None
    search_runtime_s: float | None = None
    search_attempts: int | None = None

    @classmethod
    def load(cls, path: str | Path, *, pcb: str | Path | None = None) -> RouteReport:
        """Reopen a saved report for inspection. This does not re-run the checks."""
        path = Path(path)
        data = json.loads(path.read_text(encoding="utf-8"))
        board = Path(pcb or data["pcb"])
        if pcb is None and not board.is_absolute():
            local = path.parent / board.name
            if local.exists() or not board.exists():
                board = local
        checks = [Check(item["name"], item["measured"], item.get("minimum"), item.get("maximum"))
                  for item in data["checks"]]
        action = data.get("action")
        if action:
            action = RLActionParams.from_dict(action)
        search = data.get("search", {})
        return cls(pcb=board, stackup=data["stackup"], topology=data["topology"],
                   routing_area_mm2=data["routing_area_mm2"], board_area_mm2=data["board_area_mm2"],
                   runtime_s=data["runtime_s"], checks=checks,
                   action=action,
                   stage_timings_s=data.get("stage_timings_s", {}), warnings=data.get("warnings", []),
                   pin_swaps=data.get("pin_swaps", {}), flight_time=data.get("flight_time", {}),
                   routing_guides=data.get("routing_guides", {}),
                   search_runtime_s=search.get("runtime_s", data.get("search_runtime_s")),
                   search_attempts=len(search["attempts"]) if "attempts" in search else data.get("search_attempts"),
                   interface=MemoryInterface.model_validate(data["interface"]) if data.get("interface") else None)

    @property
    def failures(self) -> list[str]:
        return [check.name for check in self.checks if not check.passed]

    @property
    def passed(self) -> bool:
        return bool(self.checks) and not self.failures

    def measurements(self) -> dict[str, int | float]:
        return {c.name: c.measured for c in self.checks}

    def to_dict(self) -> dict:
        return {**asdict(self), "pcb": str(self.pcb), "passed": self.passed,
                "interface": self.interface.model_dump(mode="json") if self.interface else None,
                "failures": self.failures,
                "checks": [dict(asdict(c), passed=c.passed) for c in self.checks]}


InterfaceInput = MemoryInterface | str | Path | None


def _distinct_paths(*paths: Path | None) -> None:
    seen = []
    for path in paths:
        if path is None:
            continue
        absolute = path.resolve()
        if absolute in seen or (absolute.exists() and any(
                other.exists() and absolute.samefile(other) for other in seen)):
            raise ValueError(f"Use a separate output path for {path}")
        seen.append(absolute)


def _plot_path(output: str | Path) -> Path:
    path = Path(output)
    if path.suffix.lower() not in (".png", ".pdf", ".svg"):
        raise ValueError("Use a .png, .pdf or .svg output path")
    return path


def plot_ddr(report: RouteReport, output: str | Path, *, interface: InterfaceInput = None) -> Path:
    """Plot recorded guides and saved copper on the same scale. Use SearchReport.best for searches."""
    from .plot import render_report

    path = _plot_path(output)
    _distinct_paths(path, report.pcb, Path(interface) if isinstance(interface, (str, Path)) else None)
    return render_report(report, path, interface if interface is not None else report.interface)


def _prepare(path: Path, interface: InterfaceInput) -> tuple[MemoryInterface | None, RouterConfig, BoardModel]:
    spec = MemoryInterface.load(interface) if isinstance(interface, (Path, str)) else interface
    board = read_kicad_pcb(path)
    if spec is not None:
        cfg = spec.bind(board)
        board = read_kicad_pcb(path, cfg)
    else:
        preset = _detect_stackup_preset_from_board(board)
        cfg = build_preset_config(preset)
        board = read_kicad_pcb(path, cfg)
        cfg.topology.addr_cmd_ctrl_clock.source_ref = resolve_source_ref(board, cfg)
        cfg.topology.addr_cmd_ctrl_clock.dram_order = resolve_dram_order(board, cfg)
    groups = board.ddr_groups
    if (len(groups.clock_pairs) != 1 or not groups.byte_lanes or not groups.acc_net_ids
            or any(not lane.dqs_pair or not lane.dq_net_ids for lane in groups.byte_lanes.values())):
        raise ValueError("Expected one CK pair, commands, and data lanes with strobes. Supply a MemoryInterface.")
    return spec, cfg, board


def _audit(
    pcb: Path, board: BoardModel, cfg: RouterConfig, limits: MemoryLimits,
    start: float, kicad_cli: Path | None,
) -> RouteReport:
    stackup = cfg.stackup.preset
    em = evaluate_em_crosstalk_impedance(pcb, stackup=stackup, board=board)
    q = evaluate_routing_quality(pcb, stackup, board=board, run_drc=True,
                                 em_metrics=em, kicad_cli=kicad_cli, flight_time=cfg.flight_time)
    area = evaluate_routing_density(pcb, board=board).routing_alpha_area_mm2
    topo = cfg.topology.addr_cmd_ctrl_clock
    groups = board.ddr_groups
    drams = set(topo.dram_order)
    endpoints = {nid: {p.footprint_ref for p in board.get_pads_by_net(nid)} - {topo.source_ref}
                 for nid in groups.all_ddr_net_ids}
    pairs = len(groups.byte_lanes) + len(drams)
    data = sum(len(l.dq_net_ids) + int(l.dm_net_id is not None) for l in groups.byte_lanes.values())
    commands = sum(len(endpoints[nid] & drams) for nid in groups.acc_net_ids)
    sinks = sum(map(len, endpoints.values()))
    checks = [
        Check("drc_ran", int(q.drc_ran), 1),
        Check("drc_clean", int(q.drc_clean), 1),
        Check("saved_errors", q.drc_as_saved_errors, maximum=0),
        Check("saved_unconnected", q.drc_as_saved_unconnected, maximum=0),
        Check("refilled_errors", q.drc_refilled_errors, maximum=0),
        Check("refilled_unconnected", q.drc_unconnected, maximum=0),
        Check("nets", q.hs_nets_routed, len(endpoints), len(endpoints)),
        Check("paths", q.paths_found, max(sinks, 1), sinks),
        Check("pair_paths", q.sk1_total_pairs, pairs, pairs),
        Check("data_paths", q.sk2_total_signals, data, data),
        Check("command_paths", q.sk4_total_paths, max(commands, 1), commands),
        Check("routing_area_mm2", area, 1e-6),
        Check("plane_segments", q.inner_plane_hs_segs, maximum=0),
        Check("mean_coupled_pct", q.sk9_mean_diff_coupled_pct, 0, 100),
    ]
    electrical = {
        "pair_mm": q.sk1_worst_diff_pair_mm,
        "pair_via_difference": q.sk1_worst_via_diff,
        "dq_dqs_mm": q.sk2_worst_byte_dq_dqs_mm,
        "acc_ck_mm": q.acc_ck_worst_mm,
        "pair_ps": q.sk1_worst_diff_pair_ps,
        "dq_dqs_ps": q.sk2_worst_byte_dq_dqs_ps,
        "acc_ck_ps": q.sk4_worst_acc_ck_ps,
        "byte_vias": q.sk2_max_byte_vias,
        "acc_vias": q.acc_ck_max_path_vias,
        "byte_via_difference": q.sk2_worst_via_diff,
        "next_pct": em.worst_victim_multi_next_pct,
        "se_pct": em.se_within_10pct_length_pct,
        "diff_pct": em.diff_within_10pct_length_pct,
        "coupled_pct": q.sk9_min_diff_coupled_pct,
        "min_ck_minus_dqs_mm": q.wl_min_ck_minus_dqs_mm,
        "max_ck_minus_dqs_mm": q.wl_max_ck_minus_dqs_mm,
        "dq_length_mm": q.max_dq_trace_length_mm,
        "acc_length_mm": q.max_acc_ck_trace_length_mm,
        "stub_mm": q.max_stub_length_mm,
        "overshoot_mm": measure_backside_overshoot_mm(board, cfg=cfg),
    }
    checks.extend(Check(name, electrical[name], *bounds) for name, bounds in limits.bounds().items())
    result = RouteReport(pcb, stackup, topo.mode, area, board.outline.area if board.outline else 0.0,
                         checks, perf_counter() - start)
    result.flight_time = cfg.flight_time.model_dump()
    actual = board.dielectric_gaps_mm
    model = dielectric_gaps_mm(stackup)
    if not actual:
        result.warnings.append(f"No PCB dielectric data. Electrical estimates use {stackup}.")
    elif len(actual) != len(model) or any(abs(a - b) > 0.001 for a, b in zip(actual, model)):
        result.warnings.append(
            f"PCB dielectric gaps {actual} mm differ from {stackup} {model} mm. "
            "Electrical estimates use the selected preset. Confirm with your fabricator."
        )
    return result


def evaluate_ddr(
    pcb: str | Path, *, interface: InterfaceInput = None, kicad_cli: Path | None = None,
) -> RouteReport:
    """Check saved and refilled copper, reconstruct sink paths, and screen electrical limits."""
    start = perf_counter()
    path = Path(pcb)
    spec, cfg, board = _prepare(path, interface)
    report = _audit(path, board, cfg, spec.limits if spec else MemoryLimits(), start, kicad_cli)
    report.interface = spec.resolved(board) if spec else None
    return report


def _margin_score(report: RouteReport) -> float:
    """Fraction of the tightest pair, data or command timing budget used."""
    names = {"dq_dqs_ps", "dq_dqs_mm", "acc_ck_ps", "acc_ck_mm", "pair_ps", "pair_mm"}
    return max((c.measured / c.maximum for c in report.checks if c.name in names and c.maximum),
               default=0.0)


def _improve_margin(
    original: RouteReport, board: BoardModel, cfg: RouterConfig, limits: MemoryLimits,
    start: float, kicad_cli: Path | None,
) -> RouteReport:
    """Test extra timing margin without sacrificing a verified board."""
    from .model.solution import RoutingSolution
    from .xp.sink_trim import trim_sink_lengths

    if not original.passed or _margin_score(original) < .97:
        return original
    ids = set(board.ddr_groups.all_ddr_net_ids)
    if any(a.net_id in ids for a in board.arcs):
        return original
    obstacles = copy(board)
    obstacles.segments = [s for s in board.segments if s.net_id not in ids]
    obstacles.vias = [v for v in board.vias if v.net_id not in ids]
    segments = [s for s in board.segments if s.net_id in ids]
    vias = [v for v in board.vias if v.net_id in ids]

    def reserve(value, margin):
        return None if value is None else value - min(value * .08, margin)

    trial = trim_sink_lengths(
        obstacles, segments, vias, cfg, restore_widths=False,
        byte_limit_mm=reserve(limits.dq_dqs_mm, .13), byte_limit_ps=reserve(limits.dq_dqs_ps, .6),
        command_limit_mm=reserve(limits.acc_ck_mm, .7), command_limit_ps=reserve(limits.acc_ck_ps, 4),
        pair_limit_mm=reserve(limits.pair_mm, .01), pair_limit_ps=reserve(limits.pair_ps, .1),
        min_coupled_pct=limits.min_coupled_pct,
    )
    if trial == segments:
        return original
    # Reject a worse delay before paying for another fill and dual DRC.
    view = copy(obstacles)
    view.segments = [*obstacles.segments, *trial]
    view.vias = board.vias
    quality = evaluate_routing_quality(original.pcb, original.stackup, board=view,
                                       run_drc=False, flight_time=cfg.flight_time)
    ratios = (
        (quality.sk1_worst_diff_pair_mm, limits.pair_mm),
        (quality.sk1_worst_diff_pair_ps, limits.pair_ps),
        (quality.sk2_worst_byte_dq_dqs_mm, limits.dq_dqs_mm),
        (quality.sk2_worst_byte_dq_dqs_ps, limits.dq_dqs_ps),
        (quality.acc_ck_worst_mm, limits.acc_ck_mm),
        (quality.sk4_worst_acc_ck_ps, limits.acc_ck_ps),
    )
    if max(value / limit for value, limit in ratios if limit) >= _margin_score(original) - 1e-4:
        return original
    solution = RoutingSolution(segments=trial, vias=vias, routed_net_ids=ids,
                               replace_existing_ddr_copper=True)
    with TemporaryDirectory(prefix=".margin-", dir=original.pcb.parent) as folder:
        path = Path(folder) / original.pcb.name
        write_kicad_pcb(original.pcb, path, solution=solution)
        _sync_kicad_project_file(original.pcb, path)
        save_filled_planes(path, kicad_cli=kicad_cli)
        candidate = _audit(path, read_kicad_pcb(path, cfg), cfg, limits, start, kicad_cli)
        if (not candidate.passed or candidate.routing_area_mm2 > original.routing_area_mm2
                or _margin_score(candidate) >= _margin_score(original) - 1e-4):
            return original
        path.replace(original.pcb)
        candidate.pcb = original.pcb
        return candidate


def route_ddr(
    input_pcb: str | Path, output_pcb: str | Path, *,
    interface: InterfaceInput = None, policy: AreaPolicy | None = None,
    action_override: RLActionParams | None = None,
    portfolio: int = 1, native_timeout_s: float = 120.0, kicad_cli: Path | None = None,
    verbose: bool = False, retry_channel: bool = True,
) -> RouteReport:
    """Route and evaluate one clock domain. Pass a persistent policy to learn from each call."""
    start = perf_counter()
    source, dest = Path(input_pcb), Path(output_pcb)
    _distinct_paths(source, dest)
    if dest.suffix != ".kicad_pcb":
        raise ValueError("Expected a .kicad_pcb output")
    if not 1 <= portfolio <= 16 or native_timeout_s <= 0:
        raise ValueError("Expected 1-16 portfolio workers and a positive timeout")
    spec, cfg, board = _prepare(source, interface)
    resolved = spec.resolved(board) if spec else None
    limits = spec.limits if spec else MemoryLimits()
    state = extract_rl_state_features(board, stackup_preset=cfg.stackup.preset)
    model = policy if policy is not None else AreaPolicy.load()
    context = dict(stackup=cfg.stackup.preset, topology=cfg.topology.addr_cmd_ctrl_clock.mode)
    channel = None
    if not (spec and spec.guides) and (action_override is None or action_override.aligned_channel):
        channel = aligned_channel(board, cfg, max_byte_vias=limits.max_byte_vias,
                                  max_acc_vias=limits.max_acc_vias)
    choice = action_override or model.choose(
        state, limits, **context, allow_channel=channel is not None,
        receivers=len(cfg.topology.addr_cmd_ctrl_clock.dram_order),
    )
    # Enforce differential coupling and the device's via budget before routing.
    byte_vias = 0 if choice.surface_data else limits.max_byte_vias
    acc_vias = 0 if choice.surface_clock else limits.max_acc_vias
    exact = 2 if limits.equal_byte_vias and byte_vias >= 2 else 0
    action = replace(choice, use_coupled_diff_backbones=True, exact_data_vias=exact,
                     native_refine_rounds=0, elastic_tauten_rounds=0, elastic_xtalk_rounds=0)
    options = options_for_action(
        action, num_copper_layers=state.num_copper_layers,
        allow_pin_swap=bool(spec and spec.allow_dq_swaps),
        native_timeout_sec=native_timeout_s, verbose=verbose,
    )
    options.optimize_dq_assignment = bool(spec and spec.allow_dq_swaps)
    options.enable_lp_spread = False
    options.elastic_breathe_rounds = options.elastic_plow_rounds = 1
    options.native_portfolio = portfolio
    options.kicad_cli = kicad_cli
    options.compact_escapes = action.compact_escapes
    if action.strobe_headroom_mm is not None:
        if not 0 <= action.strobe_headroom_mm <= 10:
            raise ValueError("Strobe headroom must be between 0 and 10 mm")
        options.backbone_extra_slack_mm = _auto_compute_dqs_pre_expansion_slack(
            board, max_slack_mm=6.0, pad_over_octi_mm=action.strobe_headroom_mm,
        )
        options.reserve_bay_keepouts = False
    if action.clock_stem_mm is not None or action.clock_branch_mm is not None:
        stem = action.clock_stem_mm if action.clock_stem_mm is not None else 0.0
        branch = action.clock_branch_mm if action.clock_branch_mm is not None else 0.0
        if not (0 <= stem <= 60 and 0 <= branch <= 60):
            raise ValueError("Clock headroom must be between 0 and 60 mm")
        options.backbone_extra_slack_mm = {
            **(options.backbone_extra_slack_mm or {}),
            "CK_STEM": stem, "CK_HOP0": stem, "CK_BRANCH": branch, "CK_HOP1": branch,
        }
        options.reserve_bay_keepouts = False
    if action.strobe_pattern and byte_vias >= 2:
        inner = cfg.stackup.signal_layers[1:-1]
        if any(v < 0 or v > len(inner) for v in action.strobe_pattern):
            raise ValueError("The action requests a strobe layer outside this stackup")
        options.strobe_layers = {}
        for i, lane in enumerate(sorted(board.ddr_groups.byte_lanes)):
            slot = action.strobe_pattern[i % len(action.strobe_pattern)]
            if slot:
                options.strobe_layers[lane] = inner[slot - 1]
    options.max_byte_vias = byte_vias
    options.max_acc_vias = acc_vias
    options.trim_byte_limit_mm = limits.dq_dqs_mm
    options.trim_command_limit_mm = limits.acc_ck_mm
    options.trim_pair_limit_mm = limits.pair_mm
    options.trim_byte_limit_ps = limits.dq_dqs_ps
    options.trim_command_limit_ps = limits.acc_ck_ps
    options.trim_pair_limit_ps = limits.pair_ps
    options.trim_min_coupled_pct = limits.min_coupled_pct
    options.trim_min_se_pct = limits.min_se_in_tolerance_pct
    options.enable_clock_recenter = True
    options.skip_unroutable_tuning = True
    options.repair_crossings = not (spec and spec.guides)
    if spec and spec.guides:
        options.per_net_corridors = {}
        strobe_ids = {
            nid: lane_id for lane_id, lane in board.ddr_groups.byte_lanes.items() if lane.dqs_pair
            for nid in (lane.dqs_pair.pos_net_id, lane.dqs_pair.neg_net_id)
        }
        for guide in sorted(spec.guides, key=lambda g: g.penalty):
            layer = cfg.stackup.signal_layers.index(guide.layer) if guide.layer else -1
            for signal in guide.nets:
                nid = board.net_name_to_id[net_name(board, signal)]
                options.per_net_corridors.setdefault(nid, []).append((*guide.bounds_mm, layer, guide.penalty))
                if nid in strobe_ids and layer > 0 and byte_vias >= 2:
                    if options.strobe_layers is None:
                        options.strobe_layers = {}
                    options.strobe_layers[strobe_ids[nid]] = guide.layer
    dest.parent.mkdir(parents=True, exist_ok=True)
    # A repeated, terminated row can share one backside track per command.
    # Keep custom corridor requests and explicit general-router actions intact.
    topology = cfg.topology.addr_cmd_ctrl_clock
    use_row = (len(topology.dram_order) >= 4 and limits.max_byte_vias >= 2
               and limits.max_acc_vias >= 4 and not options.per_net_corridors
               and (action_override is None or action_override.pass_name == "memory_row"))
    if use_row:
        from .xp.row_route import route_row

        row_action = action_override or RLActionParams(
            pass_name="memory_row", via_cost=240, spread_cost=7, open_r2=4,
            exact_data_vias=2, native_seed=23, native_max_iters=92, compact_escapes=True,
            elastic_tauten_rounds=0, elastic_xtalk_rounds=0,
        )
        row = route_row(board, cfg, timeout_s=native_timeout_s, seed=row_action.native_seed,
                        spread=row_action.spread_cost, via_cost=row_action.via_cost,
                        iterations=row_action.native_max_iters, limits=limits,
                        compact_escapes=row_action.compact_escapes)
        if row is not None:
            plan = {"requested": [], "sketch": [], "channels": [], "backbone": []}
            for s in row.planned:
                kind = "backbone" if board.ddr_groups.get(s.net_id).signal_class.is_differential else "channels"
                plan[kind].append((board.nets[s.net_id].name, s.layer, s.start.as_tuple(), s.end.as_tuple()))
            write_kicad_pcb(source, dest, solution=row.solution)
            _sync_kicad_project_file(source, dest)
            save_filled_planes(dest, kicad_cli=kicad_cli)
            candidate = _audit(dest, read_kicad_pcb(dest, cfg), cfg, limits, start, kicad_cli)
            candidate.action = row_action
            candidate.interface = resolved
            candidate.routing_guides = plan
            candidate.stage_timings_s.update(row.timings)
            if policy is not None:
                model.observe(state, row_action, Feedback.from_report(candidate.to_dict()), **context)
            candidate.runtime_s = perf_counter() - start
            return candidate
    if action.aligned_channel and not options.per_net_corridors:
        solution = channel
        if byte_vias != limits.max_byte_vias or acc_vias != limits.max_acc_vias:
            solution = aligned_channel(board, cfg, max_byte_vias=byte_vias, max_acc_vias=acc_vias)
        if solution is not None:
            plan = {"requested": [], "sketch": [], "channels": [], "backbone": []}
            for s in solution.segments:
                kind = "backbone" if board.ddr_groups.get(s.net_id).signal_class.is_differential else "channels"
                plan[kind].append((board.nets[s.net_id].name, s.layer, s.start.as_tuple(), s.end.as_tuple()))
            channel_time = perf_counter() - start
            add_ground_stitches(board, solution, XPConfig.from_router_config(cfg), solution.routed_net_ids)
            write_kicad_pcb(source, dest, solution=solution)
            _sync_kicad_project_file(source, dest)
            save_filled_planes(dest, kicad_cli=kicad_cli)
            candidate = _audit(dest, read_kicad_pcb(dest, cfg), cfg, limits, start, kicad_cli)
            candidate.action = action
            candidate.interface = resolved
            candidate.routing_guides = plan
            candidate.stage_timings_s["aligned_channel"] = channel_time
            if policy is not None:
                model.observe(state, action, Feedback.from_report(candidate.to_dict()), **context)
            if candidate.passed or not retry_channel:
                candidate.runtime_s = perf_counter() - start
                return candidate
    action = replace(action, aligned_channel=False)
    run = run_xp_pipeline(source, dest, cfg, options)
    routed = read_kicad_pcb(dest, cfg)
    result = _audit(dest, routed, cfg, limits, start, kicad_cli)
    if (len(topology.dram_order) > 1 and result.passed and not options.per_net_corridors
            and not (run.native_result and run.native_result.conflict_count)):
        margin_start = perf_counter()
        result = _improve_margin(result, routed, cfg, limits, start, kicad_cli)
        run.stage_timings_s["margin_check"] = perf_counter() - margin_start
    if run.native_result is not None:
        if run.native_result.unrouted_net_ids or run.native_result.conflict_count > 4:
            result.warnings.append("Skipped length tuning because the native route has unresolved conflicts.")
        result.checks.append(Check("native_conflicts", run.native_result.conflict_count, maximum=0))
    result.action = action
    result.interface = resolved
    result.stage_timings_s = dict(run.stage_timings_s)
    result.routing_guides = {
        "requested": [g.model_dump(mode="json") for g in spec.guides] if spec else [],
        "channels": [],
        "sketch": [
            {
                "id": c.corridor_id, "group": c.group_kind, "layer": c.layer,
                "centerline_mm": [p.as_tuple() for p in c.centerline],
                "junction_mm": c.junction_point.as_tuple() if c.junction_point else None,
                "width_mm": c.required_width_mm,
            }
            for c in (run.sketch_plan.corridors if run.sketch_plan else [])
        ],
        "backbone": [
            (board.nets[s.net_id].name, s.layer, s.start.as_tuple(), s.end.as_tuple())
            for s in (run.backbone_plan.segments if run.backbone_plan else [])
        ],
    }
    if run.solution.pin_swaps:
        result.pin_swaps = {f"{ref}.{pad}": target for (ref, pad), (_, target)
                            in run.solution.pin_swaps.pad_net_swaps.items()}
    if policy is not None:
        model.observe(state, action, Feedback.from_report(result.to_dict()), **context)
    result.runtime_s = perf_counter() - start
    return result
