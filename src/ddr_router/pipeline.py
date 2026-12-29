"""End-to-end 7-stage automated KiCad DDR routing pipeline."""

from __future__ import annotations

import copy
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Union

from .config.schema import RouterConfig
from .detail_route.pathfinder import DetailRoutingReport, route_board_detailed
from .escape.mcmf_escape import EscapePlan, escape_all_bgas
from .escape.pin_swap import (
    PinSwapResult,
    apply_pin_swaps_to_board,
    optimize_pin_swaps,
)
from .global_route.via_bounded_router import GlobalRoutingResult, run_global_routing
from .io.kicad_reader import read_kicad_pcb
from .io.kicad_writer import write_kicad_pcb
from .length_tune.skew_solver import TuningReport, tune_routing_solution
from .model.board import BoardModel
from .model.solution import RoutingSolution, TopologyTree
from .topology import synthesize_topologies
from .verify.hs_auditor import HighSpeedAuditReport, audit_kicad_pcb
from .verify.kicad_drc import DRCReport, run_kicad_drc
from .verify.renderer import render_board_views


@dataclass
class PipelineOptions:
    """Runtime knobs for the end-to-end DDR routing pipeline."""

    enable_pin_swap: bool = True
    enable_bga_escape_plan: bool = True
    enable_length_tuning: bool = True
    run_drc: bool = True
    render_dir: Optional[Path] = None
    render_zoom: float = 4.0
    strip_existing_ddr_copper: bool = True
    tile_size_mm: float = 1.0
    grid_step_mm: float = 0.10
    max_global_iterations: int = 10
    max_detail_iterations: int = 20
    max_meander_amplitude_mm: float = 5.0
    target_net_ids: Optional[Set[int]] = None
    package_delays_ps: Optional[Dict[str, float]] = None
    kicad_cli: Optional[Path] = None


@dataclass
class PipelineResult:
    """Complete result bundle produced by ``run_ddr_routing_pipeline``."""

    input_pcb: Path
    output_pcb: Path
    config: RouterConfig
    runtime_s: float
    stage_timings_s: Dict[str, float]
    topologies: Dict[int, TopologyTree]
    global_result: GlobalRoutingResult
    detail_report: DetailRoutingReport
    solution: RoutingSolution
    audit_report: HighSpeedAuditReport
    pin_swap_result: Optional[PinSwapResult] = None
    escape_plan: Optional[EscapePlan] = None
    tuning_report: Optional[TuningReport] = None
    drc_report: Optional[DRCReport] = None
    rendered_views: Dict[str, Path] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        drc_ok = True if self.drc_report is None else self.drc_report.passed
        return (
            self.detail_report.converged
            and self.audit_report.passed
            and drc_ok
        )

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "input_pcb": str(self.input_pcb),
            "output_pcb": str(self.output_pcb),
            "stackup_preset": self.config.stackup.preset,
            "topology_mode": self.config.topology.addr_cmd_ctrl_clock.mode,
            "runtime_s": round(self.runtime_s, 3),
            "stage_timings_s": {k: round(v, 3) for k, v in self.stage_timings_s.items()},
            "ddr_net_count": self.audit_report.ddr_net_count,
            "detail_converged": self.detail_report.converged,
            "detail_iterations": self.detail_report.iterations,
            "unrouted_nets": len(self.detail_report.unrouted_net_ids),
            "segments_written": len(self.solution.segments),
            "vias_written": len(self.solution.vias),
            "max_vias_per_net": self.audit_report.max_vias_observed,
            "mean_vias_per_net": self.audit_report.mean_vias_observed,
            "spacing_compliance_pct": self.audit_report.spacing_compliance_pct,
            "spacing_violations": len(self.audit_report.spacing_violations),
            "return_path_violations": len(self.audit_report.return_path_violations),
            "stub_violations": len(self.audit_report.stub_violations),
            "tuning_passed": self.tuning_report.passed if self.tuning_report else None,
            "audit_passed": self.audit_report.passed,
            "drc_errors": self.drc_report.error_count if self.drc_report else None,
            "drc_unconnected": self.drc_report.unconnected_count if self.drc_report else None,
            "drc_passed": self.drc_report.passed if self.drc_report else None,
            "overall_passed": self.passed,
        }


def strip_ddr_copper_from_board(board: BoardModel, ddr_net_ids: Set[int]) -> BoardModel:
    """Return a copy of ``board`` with existing DDR segments, arcs, and vias removed."""
    cleaned = copy.deepcopy(board)
    cleaned.segments = [s for s in cleaned.segments if s.net_id not in ddr_net_ids]
    cleaned.arcs = [a for a in cleaned.arcs if a.net_id not in ddr_net_ids]
    cleaned.vias = [v for v in cleaned.vias if v.net_id not in ddr_net_ids]
    return cleaned


def _sync_kicad_project_file(source_pcb: Path, dest_pcb: Path) -> None:
    """Copy companion .kicad_pro design rules if present so kicad-cli DRC inherits JLC rules."""
    src_pro = source_pcb.with_suffix(".kicad_pro")
    dst_pro = dest_pcb.with_suffix(".kicad_pro")
    if src_pro.exists() and src_pro.resolve() != dst_pro.resolve():
        dst_pro.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_pro, dst_pro)


def strip_ddr_copper_from_pcb(
    source_pcb: Union[str, Path],
    output_pcb: Union[str, Path],
    config: Optional[RouterConfig] = None,
) -> Path:
    """Write a clean unrouted copy of ``source_pcb`` with DDR copper stripped."""
    cfg = config if config is not None else RouterConfig()
    src_p = Path(source_pcb)
    out_p = Path(output_pcb)
    board = read_kicad_pcb(src_p, cfg)
    empty_sol = RoutingSolution(
        routed_net_ids=set(board.ddr_groups.all_ddr_net_ids),
        segments=[],
        arcs=[],
        vias=[],
        replace_existing_ddr_copper=True,
    )
    written = write_kicad_pcb(src_p, out_p, solution=empty_sol)
    _sync_kicad_project_file(src_p, out_p)
    return written


def run_ddr_routing_pipeline(
    input_pcb: Union[str, Path],
    output_pcb: Union[str, Path],
    config: Optional[RouterConfig] = None,
    options: Optional[PipelineOptions] = None,
) -> PipelineResult:
    """Execute the full 7-stage automated KiCad DDR routing pipeline.

    Stages:
      (a) Lossless KiCad 10 S-expression reader & BGA/DDR net extractor
      (b) Multi-topology synthesizer (Fly-by / T / Daisy / Star / Multidrop + P2P)
      (c) Legal Zynq-7020 pin-swap optimizer & 4-layer 0.80mm BGA escape analysis
      (d) 3W-capacity via-bounded global router & stitching planner
      (e) 45-deg octilinear PathFinder detailed router + coupled diff-pair router
      (f) Topology-aware flight-time & skew tuning engine (phase bumps + 3W meanders)
      (g) Lossless KiCad writer + independent HS auditor + ``kicad-cli pcb drc`` + PNG renders
    """
    t_start = time.perf_counter()
    cfg = config if config is not None else RouterConfig()
    opts = options if options is not None else PipelineOptions()
    in_path = Path(input_pcb)
    out_path = Path(output_pcb)
    timings: Dict[str, float] = {}

    # Stage (a): Parse KiCad PCB
    t0 = time.perf_counter()
    board = read_kicad_pcb(in_path, cfg)
    target_ids = (
        set(opts.target_net_ids)
        if opts.target_net_ids is not None
        else set(board.ddr_groups.all_ddr_net_ids)
    )
    if opts.strip_existing_ddr_copper:
        board = strip_ddr_copper_from_board(board, target_ids)
    timings["stage_a_read"] = time.perf_counter() - t0

    # Stage (c.1): Legal pin-swap co-optimization (strictly within-byte DQ / optional byte swap)
    t0 = time.perf_counter()
    pin_swap_res: Optional[PinSwapResult] = None
    if opts.enable_pin_swap and (
        cfg.pin_swapping.allow_intra_byte_dq_swap or cfg.pin_swapping.allow_byte_lane_swap
    ):
        pin_swap_res = optimize_pin_swaps(board, cfg, board.ddr_groups)
        if pin_swap_res.pin_swap_map.pad_net_swaps:
            board = apply_pin_swaps_to_board(board, pin_swap_res.pin_swap_map)
    timings["stage_c1_pin_swap"] = time.perf_counter() - t0

    # Stage (b): Multi-topology synthesis (Fly-by, T-topology, Daisy-chain, Star, Multidrop, P2P)
    t0 = time.perf_counter()
    topologies = synthesize_topologies(board, board.ddr_groups, cfg)
    if opts.target_net_ids is not None:
        topologies = {nid: tree for nid, tree in topologies.items() if nid in target_ids}
    timings["stage_b_topology"] = time.perf_counter() - t0

    # Stage (c.2): 4-layer 0.80mm BGA escape analysis
    t0 = time.perf_counter()
    escape_plan: Optional[EscapePlan] = None
    if opts.enable_bga_escape_plan and board.bgas:
        escape_plan = escape_all_bgas(board, cfg, target_net_ids=target_ids)
    timings["stage_c2_escape"] = time.perf_counter() - t0

    # Stage (d): Via-bounded 3W-aware global routing & stitching planning
    t0 = time.perf_counter()
    eff_tile_mm = opts.tile_size_mm
    if board.outline is not None and eff_tile_mm <= 1.05:
        bx0, by0, bx1, by1 = board.outline.bounds
        if max(bx1 - bx0, by1 - by0) > 80.0 and len(topologies) >= 25:
            eff_tile_mm = 2.5
    global_res = run_global_routing(
        board,
        cfg,
        topologies=topologies,
        target_net_ids=target_ids,
        tile_size_mm=eff_tile_mm,
        max_iterations=opts.max_global_iterations,
        plan_stitching=True,
    )
    timings["stage_d_global"] = time.perf_counter() - t0

    # Fast exact-EDT 0.10 mm 2-layer grid PathFinder + surgical KiCad-DRC repair
    # for full-bus multi-DRAM boards (>= 35 DDR nets, >= 2 BGAs).
    if (
        len(target_ids) >= 35
        and len(board.bgas) >= 2
        and opts.enable_bga_escape_plan
        and cfg.topology.addr_cmd_ctrl_clock.mode in ("fly_by", "multidrop", "t_topology", "star", "daisy_chain")
    ):
        from .detail_route.drc_repair import repair_kicad_pcb_drc
        from .detail_route.grid_pathfinder import route_grid_pathfinder

        t0 = time.perf_counter()
        pf_res = route_grid_pathfinder(
            in_path,
            out_path,
            cfg.topology.addr_cmd_ctrl_clock.mode,
            cfg.stackup.preset,
            max_iters=max(opts.max_detail_iterations, 22),
            verbose=False,
        )
        if (
            opts.run_drc
            and pf_res.get("routed") == pf_res.get("total")
            and pf_res.get("drc_unconnected") == 0
            and int(pf_res.get("drc_errors", 0)) > 0
        ):
            repair_kicad_pcb_drc(
                out_path,
                out_path,
                cfg.topology.addr_cmd_ctrl_clock.mode,
                cfg.stackup.preset,
                max_rounds=35,
                verbose=False,
            )
        timings["stage_e_detail"] = time.perf_counter() - t0

        routed_board = read_kicad_pcb(out_path, cfg)
        routed_segs = [s for s in routed_board.segments if s.net_id in target_ids]
        routed_vias = [v for v in routed_board.vias if v.net_id in target_ids]
        routed_nids = {s.net_id for s in routed_segs}
        unrouted_nids = target_ids - routed_nids
        solution = RoutingSolution(
            routed_net_ids=routed_nids,
            segments=routed_segs,
            vias=routed_vias,
            topologies=topologies,
            replace_existing_ddr_copper=True,
        )
        detail_rep = DetailRoutingReport(
            solution=solution,
            iterations=max(opts.max_detail_iterations, 22),
            converged=(len(unrouted_nids) == 0),
            unrouted_net_ids=unrouted_nids,
        )
        t0 = time.perf_counter()
        tuning_rep_gp: Optional[TuningReport] = None
        if opts.enable_length_tuning and len(unrouted_nids) == 0 and solution.segments:
            cand_sol, cand_tune = tune_routing_solution(
                routed_board,
                solution,
                cfg,
                package_delays_ps=opts.package_delays_ps,
                max_meander_amplitude_mm=opts.max_meander_amplitude_mm,
            )
            if opts.run_drc:
                tmp_tune = out_path.with_suffix(".tune_tmp.kicad_pcb")
                write_kicad_pcb(out_path, tmp_tune, solution=cand_sol)
                _sync_kicad_project_file(out_path, tmp_tune)
                cand_drc = run_kicad_drc(tmp_tune, kicad_cli=opts.kicad_cli)
                if cand_drc.error_count == 0 and cand_drc.unconnected_count == 0:
                    out_path.write_bytes(tmp_tune.read_bytes())
                    solution = cand_sol
                    tuning_rep_gp = cand_tune
                tmp_tune.unlink(missing_ok=True)
                tmp_tune.with_suffix(".kicad_pro").unlink(missing_ok=True)
            else:
                write_kicad_pcb(out_path, out_path, solution=cand_sol)
                solution = cand_sol
                tuning_rep_gp = cand_tune
        timings["stage_f_length_tune"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        audit_rep = audit_kicad_pcb(
            out_path,
            cfg,
            package_delays_ps=opts.package_delays_ps,
        )
        drc_rep = run_kicad_drc(out_path, kicad_cli=opts.kicad_cli) if opts.run_drc else None
        rendered: Dict[str, Path] = {}
        if opts.render_dir is not None:
            rendered = render_board_views(
                out_path,
                opts.render_dir,
                prefix=f"{out_path.stem}",
                zoom=opts.render_zoom,
                kicad_cli=opts.kicad_cli,
            )
        timings["stage_g_verify"] = time.perf_counter() - t0
        return PipelineResult(
            input_pcb=in_path,
            output_pcb=out_path,
            config=cfg,
            runtime_s=time.perf_counter() - t_start,
            stage_timings_s=timings,
            topologies=topologies,
            global_result=global_res,
            detail_report=detail_rep,
            solution=solution,
            audit_report=audit_rep,
            pin_swap_result=pin_swap_res,
            escape_plan=escape_plan,
            tuning_report=tuning_rep_gp,
            drc_report=drc_rep,
            rendered_views=rendered,
        )

    # Stage (e): 45-deg octilinear PathFinder detailed routing + diff-pair + stitching
    t0 = time.perf_counter()
    detail_rep = route_board_detailed(
        board,
        cfg,
        topologies=topologies,
        global_result=global_res,
        target_net_ids=target_ids,
        escape_plan=escape_plan,
        grid_step_mm=opts.grid_step_mm,
        max_iterations=opts.max_detail_iterations,
        place_stitching_vias=True,
    )
    solution = detail_rep.solution
    if pin_swap_res is not None:
        solution.pin_swaps = pin_swap_res.pin_swap_map
    solution.topologies = topologies
    timings["stage_e_detail"] = time.perf_counter() - t0

    # Stage (f): Flight-time & skew tuning (phase bumps + 3W meanders)
    t0 = time.perf_counter()
    tuning_rep: Optional[TuningReport] = None
    if opts.enable_length_tuning and solution.segments:
        tuned_sol, tuning_rep = tune_routing_solution(
            board,
            solution,
            cfg,
            package_delays_ps=opts.package_delays_ps,
            max_meander_amplitude_mm=opts.max_meander_amplitude_mm,
        )
        tuned_sol.pin_swaps = solution.pin_swaps
        tuned_sol.topologies = topologies
        solution = tuned_sol
    timings["stage_f_length_tune"] = time.perf_counter() - t0

    # Write-back lossless KiCad 10 .kicad_pcb (and companion .kicad_pro if present)
    t0 = time.perf_counter()
    write_kicad_pcb(in_path, out_path, solution=solution)
    _sync_kicad_project_file(in_path, out_path)
    timings["stage_write"] = time.perf_counter() - t0

    # Stage (g): Independent high-speed audit, KiCad DRC, and optional PNG rendering
    t0 = time.perf_counter()
    audit_rep = audit_kicad_pcb(
        out_path,
        cfg,
        package_delays_ps=opts.package_delays_ps,
    )
    drc_rep: Optional[DRCReport] = None
    if opts.run_drc:
        drc_rep = run_kicad_drc(out_path, kicad_cli=opts.kicad_cli)

    rendered: Dict[str, Path] = {}
    if opts.render_dir is not None:
        prefix = f"{out_path.stem}"
        rendered = render_board_views(
            out_path,
            opts.render_dir,
            prefix=prefix,
            zoom=opts.render_zoom,
            kicad_cli=opts.kicad_cli,
        )
    timings["stage_g_verify"] = time.perf_counter() - t0

    return PipelineResult(
        input_pcb=in_path,
        output_pcb=out_path,
        config=cfg,
        runtime_s=time.perf_counter() - t_start,
        stage_timings_s=timings,
        topologies=topologies,
        global_result=global_res,
        detail_report=detail_rep,
        solution=solution,
        audit_report=audit_rep,
        pin_swap_result=pin_swap_res,
        escape_plan=escape_plan,
        tuning_report=tuning_rep,
        drc_report=drc_rep,
        rendered_views=rendered,
    )
