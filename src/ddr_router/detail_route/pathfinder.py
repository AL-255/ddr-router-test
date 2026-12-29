"""Negotiated-congestion PathFinder rip-up-and-reroute outer loop for DDR routing."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from shapely.geometry import Polygon

from ..config.schema import RouterConfig
from ..global_route.stitching import StitchingReport, plan_stitching_vias
from ..global_route.via_bounded_router import (
    GlobalRoutingResult,
    run_global_routing,
    synthesize_default_topology,
)
from ..model.board import BoardModel
from ..model.geometry import Point2D, TraceSegment, Via
from ..model.netlist import DiffPairSpec, SignalClass
from ..model.solution import RoutingSolution, TopologyEdge, TopologyTree
from .clearance_kernel import ClearanceKernel, ClearanceViolation
from .diff_pair_router import route_diff_pair_tree
from .octilinear_astar import route_octilinear


@dataclass
class DetailRoutingReport:
    """Detailed routing outcome including RoutingSolution, convergence, and stitching."""

    solution: RoutingSolution
    converged: bool
    iterations: int
    unrouted_net_ids: List[int] = field(default_factory=list)
    remaining_violations: List[ClearanceViolation] = field(default_factory=list)
    stitching_report: StitchingReport = field(default_factory=StitchingReport)
    congestion_hotspots: List[Tuple[str, Point2D, float]] = field(default_factory=list)


class PathFinderRouter:
    """Negotiated-congestion PathFinder outer loop orchestrating detailed DDR routing.

    Priority order:
      1. ``DDR_CK`` (differential clock pair, 5W guard)
      2. ``DDR_DQS`` (differential strobes, 4W guard)
      3. ``DDR_DQ`` / ``DDR_DM`` (byte-lane data & mask, 3W intra / 4W inter)
      4. ``DDR_ACC`` (address, bank, command, control)
      5. ``DDR_RST`` / async nets
    """

    def __init__(
        self,
        board: BoardModel,
        config: RouterConfig,
        *,
        grid_step_mm: float = 0.10,
        max_iterations: int = 20,
        history_increment: float = 0.60,
        history_cell_mm: float = 0.50,
        corridor_margin_mm: float = 3.5,
    ) -> None:
        self.board = board
        self.config = config
        self.grid_step_mm = grid_step_mm
        self.max_iterations = max_iterations
        self.history_increment = history_increment
        self.history_cell_mm = history_cell_mm
        self.corridor_margin_mm = corridor_margin_mm

    def _build_history_grid(
        self,
    ) -> Dict[str, Tuple[float, float, float, np.ndarray]]:
        if self.board.outline is not None:
            min_x, min_y, max_x, max_y = self.board.outline.bounds
        else:
            min_x, min_y, max_x, max_y = 0.0, 0.0, 100.0, 100.0
        nx = max(2, int(math.ceil((max_x - min_x) / self.history_cell_mm)))
        ny = max(2, int(math.ceil((max_y - min_y) / self.history_cell_mm)))
        layers = list(self.config.stackup.signal_layers) or ["F.Cu", "B.Cu"]
        return {
            lyr: (min_x, min_y, self.history_cell_mm, np.zeros((ny, nx), dtype=float))
            for lyr in layers
        }

    def _bump_history(
        self,
        history_grid: Dict[str, Tuple[float, float, float, np.ndarray]],
        violations: Sequence[ClearanceViolation],
    ) -> None:
        for v in violations:
            entry = history_grid.get(v.layer)
            if entry is None:
                continue
            hx0, hy0, hstep, arr = entry
            hny, hnx = arr.shape
            ix = int(math.floor((v.pos.x - hx0) / hstep))
            iy = int(math.floor((v.pos.y - hy0) / hstep))
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    tx, ty = ix + dx, iy + dy
                    if 0 <= tx < hnx and 0 <= ty < hny:
                        arr[ty, tx] += self.history_increment

    def _priority_units(
        self,
        target_net_ids: Set[int],
    ) -> List[Tuple[int, str, Optional[DiffPairSpec]]]:
        """Return prioritized detailed routing units: CK -> DQS -> DQ/DM -> ACC -> ASYNC."""
        groups = self.board.ddr_groups
        units: List[Tuple[int, str, Optional[DiffPairSpec]]] = []
        claimed: Set[int] = set()

        # 1. CK differential pairs
        for cp in groups.clock_pairs:
            if cp.pos_net_id in target_net_ids or cp.neg_net_id in target_net_ids:
                units.append((cp.pos_net_id, "diff_pair", cp))
                claimed.add(cp.pos_net_id)
                claimed.add(cp.neg_net_id)

        # 2. DQS differential pairs
        for lane_id in sorted(groups.byte_lanes.keys()):
            bl = groups.byte_lanes[lane_id]
            if bl.dqs_pair is not None:
                dp = bl.dqs_pair
                if dp.pos_net_id in target_net_ids or dp.neg_net_id in target_net_ids:
                    units.append((dp.pos_net_id, "diff_pair", dp))
                    claimed.add(dp.pos_net_id)
                    claimed.add(dp.neg_net_id)

        # 3. DQ & DM nets (by byte lane)
        for lane_id in sorted(groups.byte_lanes.keys()):
            bl = groups.byte_lanes[lane_id]
            for nid in bl.all_net_ids:
                if nid in target_net_ids and nid not in claimed:
                    units.append((nid, "single", None))
                    claimed.add(nid)

        # 4. ACC bus
        for nid in sorted(groups.acc_net_ids):
            if nid in target_net_ids and nid not in claimed:
                units.append((nid, "single", None))
                claimed.add(nid)

        # 5. Async reset & remaining target nets
        for nid in sorted(groups.reset_net_ids):
            if nid in target_net_ids and nid not in claimed:
                units.append((nid, "single", None))
                claimed.add(nid)

        for nid in sorted(target_net_ids):
            if nid not in claimed:
                units.append((nid, "single", None))
                claimed.add(nid)

        return units

    def _corridor_for_net(
        self,
        global_result: Optional[GlobalRoutingResult],
        net_id: int,
    ) -> Optional[Polygon]:
        if global_result is None:
            return None
        gr = global_result.routes.get(net_id)
        if gr is None or not gr.corridor_polygons:
            return None
        from shapely.ops import unary_union

        merged = unary_union(list(gr.corridor_polygons.values()))
        return merged if isinstance(merged, Polygon) else merged.envelope

    def _route_single_tree(
        self,
        kernel: ClearanceKernel,
        net_id: int,
        tree: TopologyTree,
        *,
        corridor: Optional[Polygon],
        allow_sharing: bool,
        present_factor: float,
        history_grid: Dict[str, Tuple[float, float, float, np.ndarray]],
    ) -> Tuple[bool, List[TraceSegment], List[Via]]:
        spec = self.board.ddr_groups.get(net_id)
        max_vias = self.config.max_vias_for_class(spec.signal_class.value)
        children: Dict[str, List[TopologyEdge]] = {}
        for e in tree.edges:
            children.setdefault(e.parent_id, []).append(e)

        all_segs: List[TraceSegment] = []
        all_vias: List[Via] = []
        vias_used = 0
        default_lyr = kernel.signal_layers[0]

        # Resolve virtual steiner_branch tap positions: if a short tap sits inside a
        # higher-priority net's clearance halo (e.g., CK 5W guard), mirror it to the clear
        # opposite side of its DRAM pad while preserving <= max_stub_mm.
        node_pos: Dict[str, Point2D] = {nid: nd.pos for nid, nd in tree.nodes.items()}
        se_w = self.config.se_width(default_lyr)
        for nid, nd in tree.nodes.items():
            if nd.kind != "steiner_branch":
                continue
            probe = TraceSegment(
                net_id,
                default_lyr,
                Point2D(nd.pos.x - 0.05, nd.pos.y),
                Point2D(nd.pos.x + 0.05, nd.pos.y),
                se_w,
            )
            if kernel.check_segment(probe).ok:
                continue
            # Find attached dram_pin child to mirror across; else nudge virtual entry point
            dram_child = None
            for edge in children.get(nid, []):
                cnd = tree.nodes[edge.child_id]
                if cnd.kind == "dram_pin" and nd.pos.distance_to(cnd.pos) <= 2.5:
                    dram_child = cnd
                    break
            if dram_child is not None:
                dx = nd.pos.x - dram_child.pos.x
                dy = nd.pos.y - dram_child.pos.y
                cands = (
                    Point2D(round(dram_child.pos.x - dx, 4), round(dram_child.pos.y - dy, 4)),
                    Point2D(round(dram_child.pos.x + dy, 4), round(dram_child.pos.y - dx, 4)),
                    Point2D(round(dram_child.pos.x - dy, 4), round(dram_child.pos.y + dx, 4)),
                    dram_child.pos,
                )
            else:
                cands = tuple(
                    Point2D(round(nd.pos.x + ox, 4), round(nd.pos.y + oy, 4))
                    for ox, oy in (
                        (0.0, 0.8),
                        (0.0, -0.8),
                        (0.0, 1.6),
                        (0.0, -1.6),
                        (0.8, 0.0),
                        (-0.8, 0.0),
                        (0.0, 2.5),
                        (0.0, -2.5),
                    )
                )
            for cand_pt in cands:
                cprobe = TraceSegment(
                    net_id,
                    default_lyr,
                    Point2D(cand_pt.x - 0.05, cand_pt.y),
                    Point2D(cand_pt.x + 0.05, cand_pt.y),
                    se_w,
                )
                if kernel.check_segment(cprobe).ok:
                    node_pos[nid] = cand_pt
                    break

        queue = deque([tree.root_id])
        while queue:
            u_id = queue.popleft()
            u_pos = node_pos[u_id]
            for edge in children.get(u_id, []):
                v_id = edge.child_id
                v_pos = node_pos[v_id]
                if u_pos.distance_to(v_pos) <= 1e-4:
                    queue.append(v_id)
                    continue

                # First try within the global corridor; if that fails, widen corridor
                res = route_octilinear(
                    kernel,
                    net_id,
                    u_pos,
                    default_lyr,
                    v_pos,
                    default_lyr,
                    max_vias=max_vias,
                    initial_vias=vias_used,
                    grid_step_mm=self.grid_step_mm,
                    corridor_polygon=corridor,
                    corridor_margin_mm=self.corridor_margin_mm,
                    allow_sharing=allow_sharing,
                    present_factor=present_factor,
                    history_grid=history_grid,
                )
                if not res.success and corridor is not None:
                    res = route_octilinear(
                        kernel,
                        net_id,
                        u_pos,
                        default_lyr,
                        v_pos,
                        default_lyr,
                        max_vias=max_vias,
                        initial_vias=vias_used,
                        grid_step_mm=self.grid_step_mm,
                        corridor_polygon=None,
                        corridor_margin_mm=self.corridor_margin_mm + 4.0,
                        allow_sharing=allow_sharing,
                        present_factor=present_factor,
                        history_grid=history_grid,
                    )
                if not res.success:
                    return (False, [], [])

                all_segs.extend(res.segments)
                all_vias.extend(res.vias)
                vias_used = res.vias_used
                queue.append(v_id)

        return (True, all_segs, all_vias)

    def _route_unit(
        self,
        kernel: ClearanceKernel,
        primary_id: int,
        kind: str,
        dp: Optional[DiffPairSpec],
        topologies: Dict[int, TopologyTree],
        global_result: Optional[GlobalRoutingResult],
        *,
        allow_sharing: bool,
        present_factor: float,
        history_grid: Dict[str, Tuple[float, float, float, np.ndarray]],
    ) -> bool:
        tree = topologies.get(primary_id)
        if tree is None:
            return False
        corridor = self._corridor_for_net(global_result, primary_id)

        if kind == "diff_pair" and dp is not None:
            # Try strict first, then negotiated if allowed
            res = route_diff_pair_tree(
                kernel,
                dp,
                tree,
                grid_step_mm=self.grid_step_mm,
                corridor_polygon=corridor,
                allow_sharing=False,
                present_factor=present_factor,
                history_grid=history_grid,
            )
            if not res.success and allow_sharing:
                res = route_diff_pair_tree(
                    kernel,
                    dp,
                    tree,
                    grid_step_mm=self.grid_step_mm,
                    corridor_polygon=None,
                    allow_sharing=True,
                    present_factor=present_factor,
                    history_grid=history_grid,
                )
            if not res.success:
                return False
            kernel.set_net_route(dp.pos_net_id, res.pos_segments, res.pos_vias)
            kernel.set_net_route(dp.neg_net_id, res.neg_segments, res.neg_vias)
            return True

        # Single-ended net: try strict first, fall back to negotiated sharing when enabled
        ok, segs, vias = self._route_single_tree(
            kernel,
            primary_id,
            tree,
            corridor=corridor,
            allow_sharing=False,
            present_factor=present_factor,
            history_grid=history_grid,
        )
        if not ok and allow_sharing:
            ok, segs, vias = self._route_single_tree(
                kernel,
                primary_id,
                tree,
                corridor=None,
                allow_sharing=True,
                present_factor=present_factor,
                history_grid=history_grid,
            )
        if not ok:
            return False
        kernel.set_net_route(primary_id, segs, vias)
        return True

    def route(
        self,
        *,
        topologies: Optional[Dict[int, TopologyTree]] = None,
        global_result: Optional[GlobalRoutingResult] = None,
        target_net_ids: Optional[Set[int]] = None,
        escape_segments: Sequence[TraceSegment] = (),
        escape_vias: Sequence[Via] = (),
        place_stitching_vias: bool = True,
    ) -> DetailRoutingReport:
        """Execute PathFinder negotiated-congestion detailed routing + stitching placement."""
        if target_net_ids is None:
            target_net_ids = {
                nid
                for nid in self.board.ddr_groups.all_ddr_net_ids
                if len(self.board.get_pads_by_net(nid)) >= 2
            }

        resolved_topos: Dict[int, TopologyTree] = dict(topologies or {})
        if global_result is not None:
            for nid, t in global_result.topologies.items():
                resolved_topos.setdefault(nid, t)
        for nid in sorted(target_net_ids):
            if nid not in resolved_topos:
                t = synthesize_default_topology(self.board, nid, self.config)
                if t is not None:
                    resolved_topos[nid] = t

        if global_result is None:
            global_result = run_global_routing(
                self.board,
                self.config,
                topologies=resolved_topos,
                target_net_ids=set(resolved_topos.keys()),
                plan_stitching=False,
            )

        kernel = ClearanceKernel(
            self.board,
            self.config,
            routed_net_ids=set(resolved_topos.keys()),
        )

        # Pre-seed optional Phase 2 escape segments/vias
        for seg in escape_segments:
            kernel.add_net_copper(seg.net_id, segments=[seg])
        for via in escape_vias:
            kernel.add_net_copper(via.net_id, vias=[via])

        history_grid = self._build_history_grid()
        units = self._priority_units(set(resolved_topos.keys()))

        # Map any net_id -> its unit index for selective rip-up
        net_to_unit: Dict[int, int] = {}
        for idx, (pid, _, dp) in enumerate(units):
            net_to_unit[pid] = idx
            if dp is not None:
                net_to_unit[dp.neg_net_id] = idx

        unrouted: Set[int] = set()
        # Iteration 0: Route all units in strict priority order (allowing negotiated fallback)
        for primary_id, kind, dp in units:
            ok = self._route_unit(
                kernel,
                primary_id,
                kind,
                dp,
                resolved_topos,
                global_result,
                allow_sharing=True,
                present_factor=1.0,
                history_grid=history_grid,
            )
            if not ok:
                unrouted.add(primary_id)
                if dp is not None:
                    unrouted.add(dp.neg_net_id)

        violations = kernel.find_all_violations()
        iterations_used = 1

        # Negotiated-congestion rip-up-and-reroute outer loop
        for it in range(1, self.max_iterations):
            if not violations and not unrouted:
                break
            iterations_used = it + 1
            self._bump_history(history_grid, violations)
            present_factor = 1.0 + 0.5 * (1.35**it)

            # Identify units involved in violations or currently unrouted
            rip_unit_indices: Set[int] = set()
            for v in violations:
                if v.net_a in net_to_unit:
                    rip_unit_indices.add(net_to_unit[v.net_a])
                if v.net_b in net_to_unit:
                    rip_unit_indices.add(net_to_unit[v.net_b])
            for nid in unrouted:
                if nid in net_to_unit:
                    rip_unit_indices.add(net_to_unit[nid])

            if not rip_unit_indices:
                break

            # Rip up all affected units cleanly before rerouting
            for uidx in rip_unit_indices:
                pid, _, dp = units[uidx]
                kernel.remove_net_route(pid)
                unrouted.discard(pid)
                if dp is not None:
                    kernel.remove_net_route(dp.neg_net_id)
                    unrouted.discard(dp.neg_net_id)

            # Re-route affected units in priority order (strict preferred as present_factor rises)
            for uidx in sorted(rip_unit_indices):
                pid, kind, dp = units[uidx]
                ok = self._route_unit(
                    kernel,
                    pid,
                    kind,
                    dp,
                    resolved_topos,
                    global_result,
                    allow_sharing=(it < self.max_iterations - 2),
                    present_factor=present_factor,
                    history_grid=history_grid,
                )
                if not ok:
                    unrouted.add(pid)
                    if dp is not None:
                        unrouted.add(dp.neg_net_id)

            violations = kernel.find_all_violations()

        routed_segments = kernel.all_dynamic_segments()
        signal_vias = kernel.all_dynamic_vias()

        # Co-place collision-free GND return-path stitching vias for every L1 <-> L4 signal via
        stitch_report = StitchingReport()
        all_vias = list(signal_vias)
        if place_stitching_vias and signal_vias:
            stitch_report = plan_stitching_vias(
                self.board,
                self.config,
                signal_vias,
                existing_segments=routed_segments,
                existing_vias=signal_vias,
            )
            all_vias.extend(stitch_report.stitching_vias)

        routed_ids = set(kernel._net_segments.keys()) | set(kernel._net_vias.keys())
        solution = RoutingSolution(
            routed_net_ids=routed_ids,
            segments=routed_segments,
            vias=all_vias,
            topologies=resolved_topos,
            replace_existing_ddr_copper=True,
        )

        hotspots = [
            (v.layer, v.pos, max(0.0, v.required_mm - v.actual_mm)) for v in violations
        ]
        return DetailRoutingReport(
            solution=solution,
            converged=(len(violations) == 0 and len(unrouted) == 0),
            iterations=iterations_used,
            unrouted_net_ids=sorted(unrouted),
            remaining_violations=violations,
            stitching_report=stitch_report,
            congestion_hotspots=hotspots,
        )


def route_board_detailed(
    board: BoardModel,
    config: RouterConfig,
    *,
    topologies: Optional[Dict[int, TopologyTree]] = None,
    global_result: Optional[GlobalRoutingResult] = None,
    target_net_ids: Optional[Set[int]] = None,
    grid_step_mm: float = 0.10,
    max_iterations: int = 20,
    place_stitching_vias: bool = True,
) -> DetailRoutingReport:
    """Convenience entry point to run Phase 4 PathFinder detailed routing."""
    router = PathFinderRouter(
        board,
        config,
        grid_step_mm=grid_step_mm,
        max_iterations=max_iterations,
    )
    return router.route(
        topologies=topologies,
        global_result=global_result,
        target_net_ids=target_net_ids,
        place_stitching_vias=place_stitching_vias,
    )
