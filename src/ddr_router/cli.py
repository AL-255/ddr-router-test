"""Command-line interface (`ddr-router`) for routing, auditing, rendering, and benchmarking."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional, Sequence, get_args

from .config.presets import build_preset_config
from .config.schema import RouterConfig, load_config
from .interface import Stackup
from .pipeline import PipelineOptions, run_ddr_routing_pipeline
from .verify.benchmark import TopologyName, run_benchmark_suite
from .verify.hs_auditor import audit_kicad_pcb
from .verify.kicad_drc import run_kicad_drc
from .verify.renderer import render_board_views

_TOPOLOGIES = ("fly_by", "t_topology", "daisy_chain", "star", "multidrop")
_STACKUPS = get_args(Stackup)


def _resolve_config(
    *,
    config_path: Optional[str],
    stackup: str,
    topology: str,
    max_vias: Optional[int] = None,
    spacing_mult: Optional[float] = None,
) -> RouterConfig:
    if config_path:
        cfg = load_config(config_path)
        if topology:
            cfg.topology.addr_cmd_ctrl_clock.mode = topology  # type: ignore[assignment]
    else:
        cfg = build_preset_config(stackup, "50_100", topology)  # type: ignore[arg-type]

    if max_vias is not None:
        for key in list(cfg.via_rules.max_vias_per_net.keys()):
            cfg.via_rules.max_vias_per_net[key] = max_vias
    if spacing_mult is not None:
        cfg.spacing_rules.intra_group_kw = spacing_mult
        if cfg.spacing_rules.inter_group_kw < spacing_mult:
            cfg.spacing_rules.inter_group_kw = spacing_mult
    return cfg


def _cmd_route(args: argparse.Namespace) -> int:
    engine = getattr(args, "engine", "xp")
    if engine == "xp":
        from .xp.pipeline_v2 import XPPipelineOptions, run_xp_pipeline

        cfg = _resolve_config(
            config_path=args.config,
            stackup=args.stackup,
            topology=args.topology,
            max_vias=args.max_vias,
            spacing_mult=args.spacing_mult,
        )
        opts = XPPipelineOptions(
            enable_pin_swap=not args.no_pin_swap,
            enable_accordions=not args.no_length_tune,
            run_drc=not args.skip_drc,
            grid_step_mm=args.grid_step,
            max_pf_iters=args.max_iterations,
            render_dir=Path(args.render_dir) if args.render_dir else None,
            verbose=True,
        )
        res = run_xp_pipeline(args.input, args.output, cfg, opts)
        summary = res.to_summary_dict()
        if args.report_json:
            out_j = Path(args.report_json)
            out_j.parent.mkdir(parents=True, exist_ok=True)
            out_j.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2))
        return 0 if res.passed else 1

    if engine == "grid_pf":
        from .detail_route.drc_repair import repair_kicad_pcb_drc
        from .detail_route.grid_pathfinder import route_grid_pathfinder

        res = route_grid_pathfinder(
            Path(args.input),
            Path(args.output),
            args.topology,
            args.stackup,
            grid_step_mm=args.grid_step,
            max_iters=args.max_iterations,
            verbose=True,
        )
        if (res.get("drc_errors", 0) > 0 or res.get("drc_unconnected", 0) > 0) and not args.skip_drc:
            rep = repair_kicad_pcb_drc(
                Path(args.output),
                Path(args.output),
                args.topology,
                args.stackup,
                verbose=True,
            )
            res["repair"] = rep
            res["drc_errors"] = rep["errors"]
            res["drc_unconnected"] = rep["unconnected"]
            res["drc_passed"] = (rep["errors"] == 0 and rep["unconnected"] == 0)
        if args.render_dir:
            render_board_views(
                args.output,
                args.render_dir,
                prefix=f"{Path(args.output).stem}",
                zoom=4.0,
            )
        if args.report_json:
            out_j = Path(args.report_json)
            out_j.parent.mkdir(parents=True, exist_ok=True)
            out_j.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(json.dumps(res, indent=2))
        return 0 if res.get("drc_passed") else 1

    cfg = _resolve_config(
        config_path=args.config,
        stackup=args.stackup,
        topology=args.topology,
        max_vias=args.max_vias,
        spacing_mult=args.spacing_mult,
    )
    opts = PipelineOptions(
        enable_pin_swap=not args.no_pin_swap,
        enable_length_tuning=not args.no_length_tune,
        run_drc=not args.skip_drc,
        render_dir=Path(args.render_dir) if args.render_dir else None,
        grid_step_mm=args.grid_step,
        max_detail_iterations=args.max_iterations,
    )
    res = run_ddr_routing_pipeline(args.input, args.output, cfg, opts)
    summary = res.to_summary_dict()
    if args.report_json:
        out_j = Path(args.report_json)
        out_j.parent.mkdir(parents=True, exist_ok=True)
        out_j.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0 if res.passed else 1


def _cmd_verify(args: argparse.Namespace) -> int:
    cfg = _resolve_config(
        config_path=args.config,
        stackup=args.stackup,
        topology=args.topology,
    )
    audit = audit_kicad_pcb(args.input, cfg)
    drc = None if args.skip_drc else run_kicad_drc(args.input)
    payload = {
        "audit": audit.to_dict(),
        "drc": (
            {
                "passed": drc.passed,
                "kicad_version": drc.kicad_version,
                "error_count": drc.error_count,
                "warning_count": drc.warning_count,
                "unconnected_count": drc.unconnected_count,
            }
            if drc is not None
            else None
        ),
        "overall_passed": audit.passed and (True if drc is None else drc.passed),
    }
    text = json.dumps(payload, indent=2)
    if args.out_json:
        out_j = Path(args.out_json)
        out_j.parent.mkdir(parents=True, exist_ok=True)
        out_j.write_text(text, encoding="utf-8")
    print(text)
    return 0 if payload["overall_passed"] else 1


def _cmd_render(args: argparse.Namespace) -> int:
    outputs = render_board_views(
        args.input,
        args.out_dir,
        prefix=args.prefix,
        zoom=args.zoom,
    )
    print(json.dumps({k: str(v) for k, v in outputs.items()}, indent=2))
    return 0


def _cmd_benchmark(args: argparse.Namespace) -> int:
    topos: List[TopologyName] = [
        t.strip()  # type: ignore[misc]
        for t in args.topologies.split(",")
        if t.strip()
    ]
    for t in topos:
        if t not in _TOPOLOGIES:
            raise ValueError(f"Unsupported topology '{t}'; choose from {_TOPOLOGIES}")
    base_cfg = load_config(args.config) if args.config else None
    suite = run_benchmark_suite(
        args.baseline,
        args.out_dir,
        topologies=topos,
        stackup_preset=args.stackup,
        base_config=base_cfg,
        run_drc=not args.skip_drc,
        render_views=args.render,
    )
    print(suite.to_markdown())
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    from .eval.catalog import get_board, list_boards
    from .eval.evaluator import (
        evaluate_boards,
        write_evaluation_csv,
        write_evaluation_json,
    )

    if args.board:
        tokens = [tok.strip() for raw in args.board for tok in raw.split(",") if tok.strip()]
        specs = [get_board(tok) for tok in tokens]
    else:
        specs = list_boards(args.task)

    results = evaluate_boards(
        specs,
        workers=args.workers,
        run_drc=not args.no_drc,
        rank_pareto_by_task=True,
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.board:
        stem = "evaluation_subset" if len(specs) > 1 else f"eval_{specs[0].board_id}"
    elif args.task == "zynq7020":
        stem = "eval_task1_zynq7020"
    elif args.task == "kintex7":
        stem = "eval_task2_kintex7"
    else:
        stem = "evaluation_results"

    json_path = write_evaluation_json(results, out_dir / f"{stem}.json")
    csv_path = write_evaluation_csv(results, out_dir / f"{stem}.csv")

    plot_paths: dict[str, str] = {}
    if args.plots:
        from .eval.visualizer import generate_evaluation_plots

        plots_dir = out_dir / "eval_plots"
        generated = generate_evaluation_plots(results, plots_dir)
        plot_paths = {k: str(v) for k, v in generated.items()}

    summary = {
        "board_count": len(results),
        "task": args.task,
        "run_drc": not args.no_drc,
        "json_path": str(json_path.resolve()),
        "csv_path": str(csv_path.resolve()),
        "pareto_optimal_boards": [r.spec.board_id for r in results if r.pareto_optimal],
        "plots": plot_paths,
        "boards": [
            {
                "board_id": r.spec.board_id,
                "task": r.spec.task,
                "tier": r.spec.tier,
                "composite_score_100": round(r.composite_score_100, 2),
                "placement_density_score_100": round(r.placement_density_score_100, 2),
                "routing_density_score_100": round(r.routing_density_score_100, 2),
                "routing_quality_score_100": round(r.routing_quality_score_100, 2),
                "em_si_score_100": round(r.em_si_score_100, 2),
                "pareto_optimal": r.pareto_optimal,
                "drc_clean": r.routing_quality.drc_clean,
                "sk1_worst_diff_pair_mm": round(r.routing_quality.sk1_worst_diff_pair_mm, 3),
                "sk1_worst_via_diff": r.routing_quality.sk1_worst_via_diff,
                "sk2_worst_byte_dq_dqs_mm": round(r.routing_quality.sk2_worst_byte_dq_dqs_mm, 3),
                "acc_ck_worst_mm": round(r.routing_quality.acc_ck_worst_mm, 3),
                "meets_ug933_ug586_strict_spec": r.routing_quality.meets_ug933_ug586_strict_spec,
                "meets_jedec_ddr3l_1066_window": r.routing_quality.meets_jedec_ddr3l_1066_window,
                "runtime_s": round(r.runtime_s, 3),
            }
            for r in results
        ],
    }
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_ddr(args: argparse.Namespace) -> int:
    from .api import _distinct_paths, _plot_path, evaluate_ddr, plot_ddr, route_ddr
    from .design import MemoryDesign, route_design
    from .search import SearchReport, optimize_ddr

    plot = _plot_path(args.plot) if getattr(args, "plot", None) else None
    interface = getattr(args, "interface", None)
    output = getattr(args, "output", None)
    _distinct_paths(args.input, interface, args.report, plot, output, getattr(args, "learn", None),
                    output.with_suffix(".kicad_pro") if output else None,
                    output.with_suffix(".kicad_dru") if output else None)
    source = MemoryDesign.load(args.input) if args.command == "route-design" else args.input
    policy = None
    if args.command != "check-ddr" and (args.policy or args.learn):
        from .rl_planner.area_policy import AreaPolicy
        policy = AreaPolicy.load(args.policy)
    if args.command != "check-ddr" and (args.attempts != 1 or args.search_budget is not None
                                       or args.first_pass or getattr(args, "channels", None)):
        report = optimize_ddr(
            source, args.output, interface=interface, policy=policy,
            attempts=args.attempts, channels_mm=tuple(getattr(args, "channels", None) or ()),
            search_budget_s=args.search_budget, first_pass=args.first_pass, portfolio=args.portfolio,
            native_timeout_s=args.native_timeout, kicad_cli=args.kicad_cli,
        )
    elif args.command == "route-design":
        report = route_design(source, args.output, portfolio=args.portfolio, policy=policy,
                              native_timeout_s=args.native_timeout, kicad_cli=args.kicad_cli)
    elif args.command == "route-ddr":
        report = route_ddr(
            args.input, args.output, interface=args.interface, portfolio=args.portfolio, policy=policy,
            native_timeout_s=args.native_timeout, kicad_cli=args.kicad_cli,
        )
    else:
        report = evaluate_ddr(args.input, interface=args.interface, kicad_cli=args.kicad_cli)
    if policy is not None and args.learn:
        args.learn.parent.mkdir(parents=True, exist_ok=True)
        policy.save(args.learn)
    payload = json.dumps(report.to_dict(), indent=2, allow_nan=False)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(payload + "\n", encoding="utf-8")
    if plot:
        selected = report.best if isinstance(report, SearchReport) else report
        plot_ddr(selected, plot)
    print(payload)
    return 0 if report.passed else 1


def _cmd_plot_ddr(args: argparse.Namespace) -> int:
    from .api import RouteReport, _distinct_paths, plot_ddr

    _distinct_paths(args.report, args.pcb, args.interface, args.output)
    report = RouteReport.load(args.report, pcb=args.pcb)
    print(plot_ddr(report, args.output, interface=args.interface))
    return 0


def _cmd_install_plugin(args: argparse.Namespace) -> int:
    from .kicad_action import install

    path = install(args.directory, update=args.update)
    print(f"Installed DDR Router in {path}. Refresh action plugins in PCB Editor.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the ``ddr-router`` top-level CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="ddr-router",
        description="Automated DDR3/DDR3L PCB router, auditor, and benchmark harness for KiCad.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    for name, help_text in (("route-design", "Place and route from a YAML or JSON package map"),
                            ("route-ddr", "Route a memory interface and check the saved PCB"),
                            ("check-ddr", "Evaluate an existing routed memory interface")):
        cmd = sub.add_parser(name, help=help_text)
        cmd.add_argument("--input", type=Path, required=True)
        if name != "route-design":
            cmd.add_argument("--interface", type=Path, help="Interface or package map in YAML or JSON")
        cmd.add_argument("--report", type=Path, help="Write machine-readable results to this JSON path")
        cmd.add_argument("--kicad-cli", type=Path)
        if name in {"route-ddr", "route-design"}:
            cmd.add_argument("--output", type=Path, required=True)
            cmd.add_argument("--plot", type=Path, help="Save the routing guide and copper as PNG, PDF or SVG")
            cmd.add_argument("--portfolio", type=int, default=1, help="Number of concurrent native searches")
            cmd.add_argument("--native-timeout", type=float, default=120.0)
            cmd.add_argument("--attempts", type=int, default=1, help="Maximum full routing trials")
            cmd.add_argument("--policy", type=Path, help="Load a custom area policy checkpoint")
            cmd.add_argument("--learn", type=Path, help="Write a policy checkpoint with these outcomes")
            cmd.add_argument("--first-pass", action="store_true",
                             help="Stop the search after the first fully verified route")
            cmd.add_argument("--search-budget", type=float, help="Soft launch budget in seconds")
            if name == "route-design":
                cmd.add_argument("--channels", type=float, nargs="+",
                                 help="Additional allowed channel widths (mm) for automatic placement")
        cmd.set_defaults(func=_cmd_ddr)

    plot = sub.add_parser("plot-ddr", help="Render a saved routing guide and copper without rerouting")
    plot.add_argument("--report", type=Path, required=True, help="Route or search report in JSON")
    plot.add_argument("--output", type=Path, required=True, help="PNG, PDF or SVG path")
    plot.add_argument("--pcb", type=Path, help="Override the PCB path in the report")
    plot.add_argument("--interface", type=Path, help="Supply an interface for an older report")
    plot.set_defaults(func=_cmd_plot_ddr)

    plugin = sub.add_parser("install-kicad-plugin", help="Install the KiCad 10 pcbnew action")
    plugin.add_argument("--directory", type=Path, required=True, help="KiCad scripting/plugins folder")
    plugin.add_argument("--update", action="store_true", help="Refresh a previous installation")
    plugin.set_defaults(func=_cmd_install_plugin)

    # route
    p_route = sub.add_parser("route", help="Run the full 7-stage automated DDR router")
    p_route.add_argument("--input", required=True, help="Input .kicad_pcb path")
    p_route.add_argument("--output", required=True, help="Output routed .kicad_pcb path")
    p_route.add_argument("--topology", choices=_TOPOLOGIES, default="fly_by")
    p_route.add_argument("--stackup", choices=_STACKUPS, default="JLC04161H-3313")
    p_route.add_argument(
        "--engine",
        choices=("xp", "grid_pf", "legacy"),
        default="xp",
        help="Routing engine (default: xp 5-stage 45-deg ribbon/accordion engine)",
    )
    p_route.add_argument("--config", default=None, help="Optional YAML constraint config")
    p_route.add_argument("--max-vias", type=int, default=None, help="Override max vias/net")
    p_route.add_argument("--spacing-mult", type=float, default=None, help="Override intra-group kW")
    p_route.add_argument("--grid-step", type=float, default=0.10, help="Detail A* grid step (mm)")
    p_route.add_argument("--max-iterations", type=int, default=20, help="PathFinder max iterations")
    p_route.add_argument("--no-pin-swap", action="store_true", help="Disable legal DQ pin swapping")
    p_route.add_argument("--no-length-tune", action="store_true", help="Skip length/skew tuning")
    p_route.add_argument("--render-dir", default=None, help="Optional directory for PNG renders")
    p_route.add_argument("--skip-drc", action="store_true", help="Skip kicad-cli pcb drc check")
    p_route.add_argument("--report-json", default=None, help="Write JSON summary report")
    p_route.set_defaults(func=_cmd_route)

    # verify
    p_ver = sub.add_parser("verify", help="Run independent HS DDR audit + kicad-cli DRC")
    p_ver.add_argument("--input", required=True, help="Input .kicad_pcb path")
    p_ver.add_argument("--config", default=None, help="Optional YAML constraint config")
    p_ver.add_argument("--topology", choices=_TOPOLOGIES, default="fly_by")
    p_ver.add_argument("--stackup", choices=_STACKUPS, default="JLC04161H-3313")
    p_ver.add_argument("--out-json", default=None, help="Write full audit JSON report")
    p_ver.add_argument("--skip-drc", action="store_true", help="Skip kicad-cli pcb drc")
    p_ver.set_defaults(func=_cmd_verify)

    # render
    p_ren = sub.add_parser("render", help="Export composite, F.Cu, and B.Cu PNG renders")
    p_ren.add_argument("--input", required=True, help="Input .kicad_pcb path")
    p_ren.add_argument("--out-dir", required=True, help="Output directory for SVG/PNG renders")
    p_ren.add_argument("--prefix", default="board", help="Filename prefix")
    p_ren.add_argument("--zoom", type=float, default=4.0, help="PNG rasterization zoom")
    p_ren.set_defaults(func=_cmd_render)

    # benchmark
    p_ben = sub.add_parser(
        "benchmark",
        help="Strip baseline DDR copper, route across topologies, and emit scorecard",
    )
    p_ben.add_argument("--baseline", required=True, help="Manual baseline .kicad_pcb path")
    p_ben.add_argument("--out-dir", required=True, help="Output directory for routed PCBs & reports")
    p_ben.add_argument(
        "--topologies",
        default="fly_by,t_topology,daisy_chain,star,multidrop",
        help="Comma-separated list of topologies to benchmark",
    )
    p_ben.add_argument("--stackup", choices=_STACKUPS, default="JLC04161H-3313")
    p_ben.add_argument("--config", default=None, help="Optional YAML constraint config")
    p_ben.add_argument("--skip-drc", action="store_true", help="Skip kicad-cli pcb drc")
    p_ben.add_argument("--render", action="store_true", help="Also render PNG views per topology")
    p_ben.set_defaults(func=_cmd_benchmark)

    # evaluate
    p_eval = sub.add_parser(
        "evaluate",
        help="Run comprehensive 4D DDR PCB evaluation (Placement/Routing Density, Quality/Skew, 2D EM)",
    )
    p_eval.add_argument(
        "--task",
        choices=("all", "zynq7020", "kintex7"),
        default="all",
        help="Catalog task filter (default: all 41 routed boards)",
    )
    p_eval.add_argument(
        "--board",
        action="append",
        default=None,
        help="Evaluate specific board_id(s) or .kicad_pcb path(s) (repeatable or comma-separated)",
    )
    p_eval.add_argument(
        "--output-dir",
        default="benchmarks",
        help="Output directory for JSON/CSV datasets and optional plots (default: benchmarks)",
    )
    p_eval.add_argument(
        "--workers",
        type=int,
        default=8,
        help="Parallel worker processes (default: 8)",
    )
    p_eval.add_argument(
        "--no-drc",
        action="store_true",
        help="Skip read-only cached kicad-cli pcb drc execution",
    )
    p_eval.add_argument(
        "--plots",
        action="store_true",
        help="Also generate dark-theme evaluation dashboard PNGs under <output-dir>/eval_plots",
    )
    p_eval.set_defaults(func=_cmd_evaluate)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entrypoint for ``ddr-router``."""
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
