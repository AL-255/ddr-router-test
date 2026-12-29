"""Negotiated-congestion PathFinder rip-up-and-reroute outer loop for DDR routing."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence, Set, Tuple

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
from .planar_bus_router import route_planar_ddr_bus

if TYPE_CHECKING:
    from ..escape.mcmf_escape import EscapePlan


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

        # 4. ACC bus (in multidrop mode, route nets nearest to CK first so outer ACC
        # trunks never trap inner ACC nets against the already-routed CK trunk)
        acc_ids = [nid for nid in sorted(groups.acc_net_ids) if nid in target_net_ids and nid not in claimed]
        if (
            self.config.topology.addr_cmd_ctrl_clock.mode == "multidrop"
            and groups.clock_pairs
            and len(acc_ids) > 1
        ):
            src_ref = self.config.topology.addr_cmd_ctrl_clock.source_ref
            ck_pads = [p for p in self.board.get_pads_by_net(groups.clock_pairs[0].pos_net_id) if p.footprint_ref == src_ref]
            if ck_pads:
                ck_pt = ck_pads[0].pos

                def _dist_to_ck(nid: int) -> Tuple[float, int]:
                    ps = [p for p in self.board.get_pads_by_net(nid) if p.footprint_ref == src_ref]
                    return (ps[0].pos.distance_to(ck_pt) if ps else 1e9, nid)

                acc_ids.sort(key=_dist_to_ck)
        for nid in acc_ids:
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
        escape_plan: Optional["EscapePlan"] = None,
    ) -> Tuple[bool, List[TraceSegment], List[Via]]:
        spec = self.board.ddr_groups.get(net_id)
        max_vias = self.config.max_vias_for_class(spec.signal_class.value)
        children: Dict[str, List[TopologyEdge]] = {}
        for e in tree.edges:
            children.setdefault(e.parent_id, []).append(e)

        all_segs: List[TraceSegment] = []
        all_vias: List[Via] = []
        default_lyr = kernel.signal_layers[0]

        # Resolve pin endpoints to their BGA escape exit ports/layers when escape_plan exists
        node_pos: Dict[str, Point2D] = {}
        node_lyr: Dict[str, str] = {}
        escape_vias_used = 0
        for nid, nd in tree.nodes.items():
            pos = nd.pos
            lyr = default_lyr
            if (
                escape_plan is not None
                and nd.footprint_ref is not None
                and nd.pad_number is not None
            ):
                ep = escape_plan.escaped_pins.get((nd.footprint_ref, nd.pad_number))
                if ep is not None:
                    pos = ep.exit_pos
                    lyr = ep.layer
                    if ep.via is not None:
                        escape_vias_used += 1
            node_pos[nid] = pos
            node_lyr[nid] = lyr

        vias_used = escape_vias_used

        # Collapse close fly-by/multidrop tap nodes to their escaped BGA exit port when the
        # attached DRAM pin already escaped to the BGA perimeter (avoids re-entering BGA!)
        if escape_plan is not None:
            for nid, nd in tree.nodes.items():
                if nd.kind != "steiner_branch":
                    continue
                for edge in children.get(nid, []):
                    cnd = tree.nodes[edge.child_id]
                    if (
                        cnd.kind == "dram_pin"
                        and cnd.footprint_ref is not None
                        and cnd.pad_number is not None
                        and (cnd.footprint_ref, cnd.pad_number) in escape_plan.escaped_pins
                        and nd.pos.distance_to(cnd.pos) <= 2.5
                    ):
                        node_pos[nid] = node_pos[edge.child_id]
                        node_lyr[nid] = node_lyr[edge.child_id]
                        break

        # Resolve virtual steiner_branch tap positions: if blocked on its layer by a
        # higher-priority net's clearance halo (e.g., CK 5W guard), mirror/nudge to clear space.
        se_w = self.config.se_width(default_lyr)
        for nid, nd in tree.nodes.items():
            if nd.kind != "steiner_branch":
                continue
            cur_pos = node_pos[nid]
            cur_lyr = node_lyr[nid]
            if any(
                cur_pos.distance_to(node_pos[e.child_id]) <= 1e-4
                for e in children.get(nid, [])
            ):
                continue
            probe = TraceSegment(
                net_id,
                cur_lyr,
                Point2D(cur_pos.x - 0.05, cur_pos.y),
                Point2D(cur_pos.x + 0.05, cur_pos.y),
                se_w,
            )
            if kernel.check_segment(probe).ok:
                continue
            dram_child = None
            for edge in children.get(nid, []):
                cnd = tree.nodes[edge.child_id]
                if cnd.kind == "dram_pin" and nd.pos.distance_to(cnd.pos) <= 2.5:
                    dram_child = cnd
                    break
            if dram_child is not None:
                cpos = node_pos[dram_child.node_id]
                dx = cur_pos.x - cpos.x
                dy = cur_pos.y - cpos.y
                cands = (
                    Point2D(round(cpos.x - dx, 4), round(cpos.y - dy, 4)),
                    Point2D(round(cpos.x + dy, 4), round(cpos.y - dx, 4)),
                    Point2D(round(cpos.x - dy, 4), round(cpos.y + dx, 4)),
                    cpos,
                )
            else:
                cands = tuple(
                    Point2D(round(cur_pos.x + ox, 4), round(cur_pos.y + oy, 4))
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
                    cur_lyr,
                    Point2D(cand_pt.x - 0.05, cand_pt.y),
                    Point2D(cand_pt.x + 0.05, cand_pt.y),
                    se_w,
                )
                if kernel.check_segment(cprobe).ok:
                    node_pos[nid] = cand_pt
                    break

        def _route_one_edge(
            u_pos: Point2D,
            u_lyr: str,
            v_pos: Point2D,
            v_lyr: str,
            cur_vias: int,
            edge_max_vias: int,
        ):
            res = route_octilinear(
                kernel,
                net_id,
                u_pos,
                u_lyr,
                v_pos,
                v_lyr,
                max_vias=edge_max_vias,
                initial_vias=cur_vias,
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
                    u_lyr,
                    v_pos,
                    v_lyr,
                    max_vias=edge_max_vias,
                    initial_vias=cur_vias,
                    grid_step_mm=self.grid_step_mm,
                    corridor_polygon=None,
                    corridor_margin_mm=self.corridor_margin_mm + 4.0,
                    allow_sharing=allow_sharing,
                    present_factor=present_factor,
                    history_grid=history_grid,
                )
            return res

        queue = deque([tree.root_id])
        while queue:
            u_id = queue.popleft()
            u_pos = node_pos[u_id]
            u_lyr = node_lyr[u_id]
            out_edges = list(children.get(u_id, []))

            # For a 2-way steiner split (T-topology / Star / Multidrop), compare both
            # branch orderings (trying 0 extra vias on one branch and full budget on the
            # other, plus unconstrained fallback) and pick the shortest valid pair so a
            # planar detour never explodes to 80-140mm just to avoid using 2 vias.
            # For ACC nets on T-topology/Star, also match DDR_CK's per-DRAM via parity so
            # CK and ACC share the same +21ps via z-delay branch and close SK-3 (<=10ps).
            if (
                tree.nodes[u_id].kind == "steiner_branch"
                and len(out_edges) == 2
                and vias_used < max_vias
            ):
                e0, e1 = out_edges[0], out_edges[1]
                p0, l0 = node_pos[e0.child_id], node_lyr[e0.child_id]
                p1, l1 = node_pos[e1.child_id], node_lyr[e1.child_id]
                man0 = abs(u_pos.x - p0.x) + abs(u_pos.y - p0.y)
                man1 = abs(u_pos.x - p1.x) + abs(u_pos.y - p1.y)
                max_len0 = 1.65 * man0 + 8.0
                max_len1 = 1.65 * man1 + 8.0

                # Determine which DRAM branch DDR_CK placed vias on (if CK is already routed)
                ck_via_dram: Optional[str] = None
                if (
                    spec.signal_class == SignalClass.DDR_ACC
                    and tree.topology_mode in {"t_topology", "star"}
                    and self.board.ddr_groups.clock_pairs
                ):
                    ck_pid = self.board.ddr_groups.clock_pairs[0].pos_net_id
                    ck_segs = kernel.get_net_segments(ck_pid)
                    ck_vias = kernel.get_net_vias(ck_pid)
                    if ck_segs and ck_vias:
                        from ..length_tune.delay_model import DelayModel

                        ck_ft = DelayModel(self.config).compute_net_flight_time(
                            self.board, ck_pid, ck_segs, (), ck_vias
                        )
                        ref0 = tree.nodes[e0.child_id].footprint_ref
                        ref1 = tree.nodes[e1.child_id].footprint_ref
                        if ref0 in ck_ft.branches and ref1 in ck_ft.branches:
                            v0 = ck_ft.branches[ref0].via_count
                            v1 = ck_ft.branches[ref1].via_count
                            if v0 > v1:
                                ck_via_dram = ref0
                            elif v1 > v0:
                                ck_via_dram = ref1

                best_pair = None  # (score, segs_list, vias_list, new_vias_used, child_order)
                for (ea, pa, la, lim_a, eb, pb, lb, lim_b) in (
                    (e0, p0, l0, max_len0, e1, p1, l1, max_len1),
                    (e1, p1, l1, max_len1, e0, p0, l0, max_len0),
                ):
                    ra = _route_one_edge(u_pos, u_lyr, pa, la, vias_used, vias_used)
                    if not ra.success or ra.length_mm > lim_a:
                        continue
                    rb = _route_one_edge(u_pos, u_lyr, pb, lb, ra.vias_used, max_vias)
                    if not rb.success:
                        continue
                    via_parity_pen = 0.0
                    if ck_via_dram is not None:
                        eb_ref = tree.nodes[eb.child_id].footprint_ref
                        rb_used_vias = len(rb.vias) > 0
                        if rb_used_vias and eb_ref != ck_via_dram:
                            via_parity_pen = 35.0
                    score = (
                        ra.length_mm
                        + rb.length_mm
                        + 2.0 * abs(ra.length_mm - rb.length_mm)
                        + via_parity_pen
                    )
                    if best_pair is None or score < best_pair[0]:
                        best_pair = (
                            score,
                            list(ra.segments) + list(rb.segments),
                            list(ra.vias) + list(rb.vias),
                            rb.vias_used,
                            (ea.child_id, eb.child_id),
                        )

                if best_pair is not None:
                    _, segs_ab, vias_ab, new_v, child_order = best_pair
                    all_segs.extend(segs_ab)
                    all_vias.extend(vias_ab)
                    vias_used = new_v
                    queue.append(child_order[0])
                    queue.append(child_order[1])
                    continue

            for edge in out_edges:
                v_id = edge.child_id
                v_pos = node_pos[v_id]
                v_lyr = node_lyr[v_id]
                if u_pos.distance_to(v_pos) <= 1e-4 and u_lyr == v_lyr:
                    queue.append(v_id)
                    continue

                res = _route_one_edge(u_pos, u_lyr, v_pos, v_lyr, vias_used, max_vias)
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
        escape_plan: Optional["EscapePlan"] = None,
    ) -> bool:
        tree = topologies.get(primary_id)
        if tree is None:
            return False
        corridor = self._corridor_for_net(global_result, primary_id)

        if kind == "diff_pair" and dp is not None:
            res = route_diff_pair_tree(
                kernel,
                dp,
                tree,
                grid_step_mm=self.grid_step_mm,
                corridor_polygon=corridor,
                allow_sharing=False,
                present_factor=present_factor,
                history_grid=history_grid,
                escape_plan=escape_plan,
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
                    escape_plan=escape_plan,
                )
            if not res.success:
                return False
            kernel.set_net_route(dp.pos_net_id, res.pos_segments, res.pos_vias)
            kernel.set_net_route(dp.neg_net_id, res.neg_segments, res.neg_vias)
            return True

        ok, segs, vias = self._route_single_tree(
            kernel,
            primary_id,
            tree,
            corridor=corridor,
            allow_sharing=False,
            present_factor=present_factor,
            history_grid=history_grid,
            escape_plan=escape_plan,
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
                escape_plan=escape_plan,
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
        escape_plan: Optional["EscapePlan"] = None,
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

        # Register Phase 2 BGA escape segments & dogbone vias as persistent per-net static obstacles
        pre_segs: List[TraceSegment] = list(escape_segments)
        pre_vias: List[Via] = list(escape_vias)
        if escape_plan is not None:
            pre_segs.extend(escape_plan.all_segments)
            pre_vias.extend(escape_plan.all_vias)
        if pre_segs or pre_vias:
            kernel.add_static_copper(segments=pre_segs, vias=pre_vias)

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
                escape_plan=escape_plan,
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

            # Identify units involved in violations or currently unrouted.
            # Protect the highest-priority DDR_CK pair from being ripped up by lower-priority
            # SE collisions on early iterations so CK keeps its clean, coupled 0/2-via geometry.
            ck_unit_indices = {
                idx
                for idx, (_, knd, dp) in enumerate(units)
                if knd == "diff_pair" and dp is not None and dp.signal_class == SignalClass.DDR_CK
            }
            rip_unit_indices: Set[int] = set()
            for v in violations:
                ua = net_to_unit.get(v.net_a)
                ub = net_to_unit.get(v.net_b)
                if (
                    it < max(3, self.max_iterations // 2)
                    and ua is not None
                    and ub is not None
                    and (ua in ck_unit_indices) != (ub in ck_unit_indices)
                ):
                    rip_unit_indices.add(ub if ua in ck_unit_indices else ua)
                    continue
                if ua is not None:
                    rip_unit_indices.add(ua)
                if ub is not None:
                    rip_unit_indices.add(ub)
            for nid in unrouted:
                if nid in net_to_unit:
                    rip_unit_indices.add(net_to_unit[nid])
                # Also rip up any routed net whose copper sits within 2.5mm of this
                # unrouted net's terminals/escape ports so PathFinder can untangle BGA collars
                if nid in resolved_topos:
                    t_pts: List[Point2D] = []
                    for nd in resolved_topos[nid].nodes.values():
                        pt = nd.pos
                        if (
                            escape_plan is not None
                            and nd.footprint_ref is not None
                            and nd.pad_number is not None
                        ):
                            ep = escape_plan.escaped_pins.get((nd.footprint_ref, nd.pad_number))
                            if ep is not None:
                                pt = ep.exit_pos
                        t_pts.append(pt)
                    for other_nid, segs in list(kernel._net_segments.items()):
                        if other_nid == nid or other_nid not in net_to_unit:
                            continue
                        if (
                            it < max(3, self.max_iterations // 2)
                            and net_to_unit[other_nid] in ck_unit_indices
                        ):
                            continue
                        if any(
                            min(s.start.distance_to(tp), s.end.distance_to(tp), s.midpoint.distance_to(tp)) <= 2.5
                            for s in segs
                            for tp in t_pts
                        ):
                            rip_unit_indices.add(net_to_unit[other_nid])

            if not rip_unit_indices:
                break

            # Remember which units were unrouted so we route them FIRST on retry
            # (letting them claim their BGA exit channel before neighbors route around them)
            prev_unrouted_units = {
                net_to_unit[nid] for nid in unrouted if nid in net_to_unit
            }

            # Rip up all affected units cleanly before rerouting
            for uidx in rip_unit_indices:
                pid, _, dp = units[uidx]
                kernel.remove_net_route(pid)
                unrouted.discard(pid)
                if dp is not None:
                    kernel.remove_net_route(dp.neg_net_id)
                    unrouted.discard(dp.neg_net_id)

            # Re-route diff pairs first, then previously-unrouted SE units, then remaining SE units
            reroute_order = sorted(
                rip_unit_indices,
                key=lambda u: (
                    0 if units[u][1] == "diff_pair" else (1 if u in prev_unrouted_units else 2),
                    u,
                ),
            )
            for uidx in reroute_order:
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
                    escape_plan=escape_plan,
                )
                if not ok:
                    unrouted.add(pid)
                    if dp is not None:
                        unrouted.add(dp.neg_net_id)

            violations = kernel.find_all_violations()

        routed_segments = list(pre_segs) + kernel.all_dynamic_segments()
        signal_vias = list(pre_vias) + kernel.all_dynamic_vias()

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

        routed_ids = (
            set(kernel._net_segments.keys())
            | set(kernel._net_vias.keys())
            | {s.net_id for s in pre_segs}
        )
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
    escape_plan: Optional["EscapePlan"] = None,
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
        escape_plan=escape_plan,
        place_stitching_vias=place_stitching_vias,
    )
