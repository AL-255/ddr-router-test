"""Plan and route a regular terminated row using staged local escapes."""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass
from time import perf_counter

from ..config.schema import RouterConfig
from ..interface import MemoryLimits
from ..model.board import BoardModel
from ..model.geometry import TraceSegment
from ..model.solution import RoutingSolution
from .clearance_repair import repair_clearance
from .diff_pair_backbone import synthesize_coupled_diff_backbones
from .impedance_trim import adjust_diff_widths, adjust_se_widths
from .native_router import route_with_native_octilinear
from .pipeline_v2 import _enforce_pairwise_clearance_widths
from .row_bus import RowPlan, plan_memory_row
from .row_feeds import plan_row_feeds
from .sink_trim import trim_sink_lengths
from .types import XPConfig


@dataclass
class RowRouting:
    solution: RoutingSolution
    planned: list[TraceSegment]
    timings: dict[str, float]


def _strobe_groups(board: BoardModel, plan: RowPlan, controller: str):
    """Reserve lanes on the clock side and the far escape on the other side."""
    lanes = board.ddr_groups.byte_lanes
    far = plan.refs[0]
    right = set(plan.refs[len(plan.refs)//2:])
    source = {p.net_id: p.pos for p in board.footprints[controller].pads}
    first = {k for k, lane in lanes.items() if lane.dram_ref in right}
    outer = [k for k, lane in lanes.items() if lane.dram_ref == far]
    if not outer or any(lane.dqs_pair.pos_net_id not in source for lane in lanes.values()):
        return None
    first.add(max(outer, key=lambda i: source[lanes[i].dqs_pair.pos_net_id].y))
    second = set(lanes)-first
    guides = {}
    for k in second:
        lane = lanes[k]
        if lane.dram_ref == far:
            continue
        net = lane.dqs_pair.pos_net_id
        src = source[net]
        dst = next((p.pos for p in board.footprints[lane.dram_ref].pads if p.net_id == net), None)
        if dst is None:
            return None
        # Divide the inner corridor along the two possible memory breakouts.
        if dst.x > board.footprints[lane.dram_ref].pos.x:
            x = src.x+.5
            y0, y1 = dst.y+1.5, src.y-1
        else:
            x = round((src.x+dst.x)/2)
            y0, y1 = round(dst.y), src.y-4
        if y1 <= y0:
            return None
        guides[net] = [(x-1, y0, x+1, y1, "B.Cu", 6)]
    return (first, second), guides


def _strobes(
    board: BoardModel, cfg: RouterConfig, plan: RowPlan, sol: RoutingSolution, controller: str,
    *, compact_escapes: bool = False,
) -> bool:
    grouping = _strobe_groups(board, plan, controller)
    if grouping is None:
        return False
    groups, guides = grouping
    for batch, active in enumerate(groups):
        if not active:
            continue
        view = copy(board)
        view.ddr_groups = copy(board.ddr_groups)
        view.ddr_groups.clock_pairs = []
        view.ddr_groups.byte_lanes = {k: lane for k, lane in board.ddr_groups.byte_lanes.items()
                                      if k in active}
        view.segments = [*board.segments, *sol.segments]
        view.vias = [*board.vias, *sol.vias]
        xp = XPConfig.from_router_config(cfg)
        if batch:
            xp.pair_guides.update(guides)
        try:
            pairs = synthesize_coupled_diff_backbones(
                view, xp, topology_mode="t_topology", stackup_preset=cfg.stackup.preset,
                reserve_bay_keepouts=False, max_byte_vias=2, max_acc_vias=4,
                prefer_controller_order=batch == 0, compact_escapes=compact_escapes,
            )
        except RuntimeError:
            return False
        if len(pairs.locked_net_ids) != 2*len(active):
            return False
        sol.segments.extend(pairs.segments)
        sol.vias.extend(pairs.vias)
        sol.routed_net_ids.update(pairs.locked_net_ids)
    return True


def _finish(
    board: BoardModel, cfg: RouterConfig, sol: RoutingSolution, row: RowPlan,
) -> None:
    xp = XPConfig.from_router_config(cfg)

    def fit():
        return _enforce_pairwise_clearance_widths(
            sol.segments, sol.vias, board, xp, min_clr_mm=.0905, min_hole_clr_mm=.2006,
            width_step_mm=.001,
        )

    # Fit neck widths before projecting any unresolved sub-grid violations.
    sol.segments = fit()
    sol.segments, sol.vias = repair_clearance(board, sol.segments, sol.vias, xp, locked=set(row.taps))
    sol.segments = adjust_diff_widths(board, fit(), sol.vias, cfg, preserve_gap=True)
    sol.segments = adjust_se_widths(board, sol.segments, sol.vias, cfg, target_pct=100, fine=True)


def route_row(
    board: BoardModel, cfg: RouterConfig, *, timeout_s: float = 60.0,
    compact_escapes: bool = True, limits: MemoryLimits | None = None,
    seed: int = 23, spread: int = 7, via_cost: int = 240, iterations: int = 92,
) -> RowRouting | None:
    """Return a candidate for the standard saved-board audit or decline unsupported layouts."""
    topo = cfg.topology.addr_cmd_ctrl_clock
    if (cfg.stackup.preset != "JLC04161H-3313" or topo.mode != "t_topology"
            or len(topo.dram_order) < 4 or not topo.source_ref
            or any(l.dqs_pair is None for l in board.ddr_groups.byte_lanes.values())):
        return None
    start = perf_counter()
    plan = plan_memory_row(board, topo.dram_order)
    if not plan:
        return None
    feeds = plan_row_feeds(board, plan, topo.source_ref)
    if not feeds:
        return None
    sol = feeds.solution
    planned_at = perf_counter()
    if not _strobes(board, cfg, plan, sol, topo.source_ref, compact_escapes=compact_escapes):
        return None
    pairs_at = perf_counter()
    native = route_with_native_octilinear(
        board, signal_layers=cfg.stackup.signal_layers, topology_mode=topo.mode,
        xcfg=XPConfig.from_router_config(cfg), margin_mm=.55, max_data_vias=2,
        max_acc_vias=2, exact_data_vias=2, open_r2=4, softbox_out_penalty=0,
        locked_net_ids=sol.routed_net_ids, locked_segments=sol.segments, locked_vias=sol.vias,
        feeder_exits=feeds.exits, avoid_in2_voids=False, style="compact", seed=seed,
        max_iters=iterations, clean_passes=2, via_cost=via_cost, distance_weight_pct=135,
        spread=spread, refine_rounds=0, timeout_sec=timeout_s,
    )
    if not native.success or native.unrouted_net_ids or native.conflict_count:
        return None
    result = RoutingSolution(segments=native.segments, vias=native.vias, routed_net_ids=native.routed_net_ids)
    routed_at = perf_counter()
    _finish(board, cfg, result, plan)
    fitted_at = perf_counter()
    limits = limits or MemoryLimits()
    result.segments = trim_sink_lengths(
        board, result.segments, result.vias, cfg, restore_widths=False, rounds=7,
        byte_limit_mm=limits.dq_dqs_mm, pair_limit_mm=limits.pair_mm,
        command_limit_mm=limits.acc_ck_mm, byte_limit_ps=limits.dq_dqs_ps,
        pair_limit_ps=limits.pair_ps, command_limit_ps=limits.acc_ck_ps,
        min_coupled_pct=limits.min_coupled_pct,
    )
    return RowRouting(result, sol.segments, {
        "row_and_clock": planned_at-start,
        "strobes": pairs_at-planned_at,
        "native": routed_at-pairs_at,
        "widths_and_clearance": fitted_at-routed_at,
        "sink_trim": perf_counter()-fitted_at,
    })
