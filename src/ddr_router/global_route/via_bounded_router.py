"""Augmented state-space (tile, layer, vias_used <= K_max) global router."""

from __future__ import annotations

import heapq
import math
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from shapely.geometry import Polygon

from ..config.schema import RouterConfig
from ..model.board import BoardModel, Pad
from ..model.geometry import Point2D, Via
from ..model.netlist import DiffPairSpec, NetSpec, SignalClass
from ..model.solution import TopologyEdge, TopologyNode, TopologyTree
from .stitching import StitchingReport, plan_stitching_vias
from .tile_grid import GlobalTileGrid, TileCoord, net_pitch_demand_mm


@dataclass
class GlobalRoutePath:
    """Global routing corridor and layer/via plan for one net or differential pair."""

    net_id: int
    net_name: str
    is_diff_pair: bool = False
    partner_net_id: Optional[int] = None
    # Each leg is an ordered list of ((gx, gy), layer_name) waypoints
    legs: List[List[Tuple[TileCoord, str]]] = field(default_factory=list)
    corridor_tiles: Dict[str, Set[TileCoord]] = field(default_factory=dict)
    corridor_polygons: Dict[str, Polygon] = field(default_factory=dict)
    via_tiles: List[TileCoord] = field(default_factory=list)
    via_positions: List[Point2D] = field(default_factory=list)
    total_vias: int = 0
    estimated_length_mm: float = 0.0
    demand_mm: float = 0.42
    # Internal edge ledger: list of (layer, u_tile, v_tile) for clean rip-up
    used_edges: List[Tuple[str, TileCoord, TileCoord]] = field(default_factory=list)


@dataclass
class GlobalRoutingResult:
    """Complete output of Phase 3 global routing and stitching planning."""

    grid: GlobalTileGrid
    routes: Dict[int, GlobalRoutePath] = field(default_factory=dict)
    diff_pair_routes: Dict[str, GlobalRoutePath] = field(default_factory=dict)
    topologies: Dict[int, TopologyTree] = field(default_factory=dict)
    meander_pockets: Dict[int, Set[TileCoord]] = field(default_factory=dict)
    stitching_report: StitchingReport = field(default_factory=StitchingReport)
    unrouted_net_ids: List[int] = field(default_factory=list)
    iterations: int = 1
    overflow_edges: int = 0


def _pad_default_layer(pad: Pad, signal_layers: Sequence[str]) -> str:
    for lyr in signal_layers:
        if lyr in pad.layers or "*.Cu" in pad.layers:
            return lyr
    return signal_layers[0] if signal_layers else "F.Cu"


def synthesize_default_topology(
    board: BoardModel,
    net_id: int,
    config: RouterConfig,
) -> Optional[TopologyTree]:
    """Build a fallback TopologyTree directly from board pads when Phase 2 is not supplied."""
    pads = board.get_pads_by_net(net_id)
    if len(pads) < 2:
        return None

    spec = board.ddr_groups.get(net_id)
    topo_cfg = config.topology.addr_cmd_ctrl_clock
    src_ref = topo_cfg.source_ref
    dram_order = list(topo_cfg.dram_order)
    vtt_prefix = topo_cfg.vtt_termination.resistor_prefix.upper()

    # Find root (source) pad
    src_pad = next((p for p in pads if p.footprint_ref == src_ref), pads[0])
    other_pads = [p for p in pads if p is not src_pad]

    root_id = f"{src_pad.footprint_ref}:{src_pad.number}"
    nodes: Dict[str, TopologyNode] = {
        root_id: TopologyNode(
            node_id=root_id,
            kind="source_pin",
            pos=src_pad.pos,
            footprint_ref=src_pad.footprint_ref,
            pad_number=src_pad.number,
        )
    }
    edges: List[TopologyEdge] = []

    if len(other_pads) == 1:
        p = other_pads[0]
        nid = f"{p.footprint_ref}:{p.number}"
        nodes[nid] = TopologyNode(
            node_id=nid,
            kind="dram_pin",
            pos=p.pos,
            footprint_ref=p.footprint_ref,
            pad_number=p.number,
        )
        edges.append(TopologyEdge(parent_id=root_id, child_id=nid))
        return TopologyTree(
            net_id=net_id,
            net_name=spec.name,
            topology_mode="point_to_point",
            root_id=root_id,
            nodes=nodes,
            edges=edges,
        )

    # Multi-terminal net: separate DRAM pads and VTT resistor pads
    dram_pads: List[Pad] = []
    vtt_pads: List[Pad] = []
    misc_pads: List[Pad] = []
    for p in other_pads:
        fp = board.get_footprint(p.footprint_ref)
        if p.footprint_ref in dram_order:
            dram_pads.append(p)
        elif p.footprint_ref.upper().startswith(vtt_prefix) or (fp and fp.is_vtt_resistor):
            vtt_pads.append(p)
        else:
            misc_pads.append(p)

    dram_pads.sort(key=lambda p: dram_order.index(p.footprint_ref))
    mode = (
        config.topology.async_reset.mode
        if spec.signal_class == SignalClass.DDR_RST
        else topo_cfg.mode
    )

    if mode in {"t_topology", "star"} and len(dram_pads) >= 2:
        mx = sum(p.pos.x for p in dram_pads) / len(dram_pads)
        my = sum(p.pos.y for p in dram_pads) / len(dram_pads)
        # Shift split slightly toward source so it sits outside DRAM courtyards
        my = 0.75 * my + 0.25 * src_pad.pos.y
        branch_id = f"branch_{net_id}"
        nodes[branch_id] = TopologyNode(
            node_id=branch_id,
            kind="steiner_branch",
            pos=Point2D(mx, my),
        )
        edges.append(TopologyEdge(parent_id=root_id, child_id=branch_id))
        for p in dram_pads:
            cid = f"{p.footprint_ref}:{p.number}"
            nodes[cid] = TopologyNode(
                node_id=cid,
                kind="dram_pin",
                pos=p.pos,
                footprint_ref=p.footprint_ref,
                pad_number=p.number,
            )
            edges.append(
                TopologyEdge(
                    parent_id=branch_id,
                    child_id=cid,
                    balance_group_id=f"bal_{net_id}",
                )
            )
        last_id = branch_id
        for p in vtt_pads + misc_pads:
            cid = f"{p.footprint_ref}:{p.number}"
            nodes[cid] = TopologyNode(
                node_id=cid,
                kind="vtt_pin" if p in vtt_pads else "dram_pin",
                pos=p.pos,
                footprint_ref=p.footprint_ref,
                pad_number=p.number,
            )
            edges.append(TopologyEdge(parent_id=last_id, child_id=cid))
    else:
        # Fly-by / daisy-chain / multidrop sequential chain: src -> dram_0 -> dram_1 -> ... -> vtt
        ordered = dram_pads + misc_pads + vtt_pads
        prev_id = root_id
        for p in ordered:
            cid = f"{p.footprint_ref}:{p.number}"
            kind = "vtt_pin" if p in vtt_pads else "dram_pin"
            nodes[cid] = TopologyNode(
                node_id=cid,
                kind=kind,
                pos=p.pos,
                footprint_ref=p.footprint_ref,
                pad_number=p.number,
            )
            edges.append(
                TopologyEdge(
                    parent_id=prev_id,
                    child_id=cid,
                    max_stub_mm=topo_cfg.max_stub_length_mm if kind == "dram_pin" else None,
                )
            )
            prev_id = cid

    return TopologyTree(
        net_id=net_id,
        net_name=spec.name,
        topology_mode=mode,
        root_id=root_id,
        nodes=nodes,
        edges=edges,
    )


def route_two_point_via_bounded(
    grid: GlobalTileGrid,
    start_pt: Point2D,
    start_layer: str,
    goal_pt: Point2D,
    goal_layer: str,
    *,
    max_vias: int = 2,
    initial_vias: int = 0,
    demand_mm: float = 0.42,
    net_byte_lane: Optional[int] = None,
    via_penalty_mm: float = 6.0,
    present_factor: float = 1.0,
    allowed_bga_tiles: Optional[Set[TileCoord]] = None,
) -> Optional[Tuple[List[Tuple[TileCoord, str]], List[TileCoord], int, float]]:
    """Augmented state-space A* search on ``(gx, gy, layer_idx, vias_used <= max_vias)``.

    Returns ``(path_waypoints, via_tiles, final_vias_used, total_cost)`` or ``None`` if
    no legal path exists within the hard ``max_vias`` budget and L3 plane-split rules.
    """
    if initial_vias > max_vias:
        return None
    if start_layer not in grid.layers or goal_layer not in grid.layers:
        return None

    s_tile = grid.world_to_tile(start_pt)
    t_tile = grid.world_to_tile(goal_pt)
    s_lyr = grid.layers.index(start_layer)
    t_lyr = grid.layers.index(goal_layer)

    if s_tile == t_tile and s_lyr == t_lyr:
        return ([(s_tile, start_layer)], [], initial_vias, 0.0)

    local_bga_allow: Set[TileCoord] = set(allowed_bga_tiles or ())
    local_bga_allow.add(s_tile)
    local_bga_allow.add(t_tile)
    # Allow 1-tile halo around start/goal so pads inside BGA can exit cleanly
    for base in (s_tile, t_tile):
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                tx, ty = base[0] + dx, base[1] + dy
                if 0 <= tx < grid.nx and 0 <= ty < grid.ny:
                    local_bga_allow.add((tx, ty))

    ts = grid.tile_size_mm

    def _heuristic(tile: TileCoord, lyr_idx: int) -> float:
        md = (abs(tile[0] - t_tile[0]) + abs(tile[1] - t_tile[1])) * ts
        if lyr_idx != t_lyr:
            md += via_penalty_mm
        return md

    State = Tuple[int, int, int, int]  # (gx, gy, lyr_idx, vias_used)
    start_state: State = (s_tile[0], s_tile[1], s_lyr, initial_vias)

    g_score: Dict[State, float] = {start_state: 0.0}
    parent: Dict[State, Optional[State]] = {start_state: None}
    pq: List[Tuple[float, float, State]] = [(_heuristic(s_tile, s_lyr), 0.0, start_state)]

    num_layers = len(grid.layers)
    goal_state: Optional[State] = None

    while pq:
        _, cur_g, state = heapq.heappop(pq)
        if cur_g > g_score.get(state, math.inf) + 1e-9:
            continue

        gx, gy, lyr_idx, k_vias = state
        if (gx, gy) == t_tile and lyr_idx == t_lyr:
            goal_state = state
            break

        # Prune states that cannot possibly switch back to goal layer within max_vias
        if lyr_idx != t_lyr and k_vias >= max_vias:
            continue

        u = (gx, gy)
        lyr_name = grid.layers[lyr_idx]

        # 1. Same-layer 4-neighbor moves
        for v in grid.neighbors(lyr_name, u):
            step_cost = grid.edge_cost(
                lyr_name,
                u,
                v,
                demand_mm,
                net_byte_lane=net_byte_lane,
                allowed_bga_tiles=local_bga_allow,
                present_factor=present_factor,
            )
            if math.isinf(step_cost):
                continue
            nxt: State = (v[0], v[1], lyr_idx, k_vias)
            ng = cur_g + step_cost
            if ng + 1e-9 < g_score.get(nxt, math.inf):
                g_score[nxt] = ng
                parent[nxt] = state
                heapq.heappush(pq, (ng + _heuristic(v, lyr_idx), ng, nxt))

        # 2. Layer-switch via transition (strictly bounded by k_vias + 1 <= max_vias)
        if k_vias + 1 <= max_vias and num_layers > 1:
            allow_bga_via = u in local_bga_allow
            if grid.can_place_via(u, allow_in_bga=allow_bga_via):
                # Do not waste the last via switching AWAY from goal layer unless already there
                for nxt_lyr in range(num_layers):
                    if nxt_lyr == lyr_idx:
                        continue
                    if nxt_lyr != t_lyr and (k_vias + 1) >= max_vias:
                        continue
                    if not grid.tile_valid[grid.layers[nxt_lyr]][gy, gx]:
                        continue
                    via_cong = 2.0 * max(
                        0, int(grid.via_usage[gy, gx]) - int(grid.via_capacity[gy, gx]) + 1
                    )
                    ng = cur_g + via_penalty_mm + via_cong
                    nxt = (gx, gy, nxt_lyr, k_vias + 1)
                    if ng + 1e-9 < g_score.get(nxt, math.inf):
                        g_score[nxt] = ng
                        parent[nxt] = state
                        heapq.heappush(pq, (ng + _heuristic(u, nxt_lyr), ng, nxt))

    if goal_state is None:
        return None

    # Reconstruct path
    rev_states: List[State] = []
    cur: Optional[State] = goal_state
    while cur is not None:
        rev_states.append(cur)
        cur = parent[cur]
    rev_states.reverse()

    waypoints: List[Tuple[TileCoord, str]] = []
    via_tiles: List[TileCoord] = []
    for idx, st in enumerate(rev_states):
        tile = (st[0], st[1])
        lyr = grid.layers[st[2]]
        waypoints.append((tile, lyr))
        if idx > 0 and rev_states[idx - 1][2] != st[2]:
            via_tiles.append(tile)

    return (waypoints, via_tiles, goal_state[3], g_score[goal_state])


class GlobalRouter:
    """Congestion-aware, via-bounded 2-layer global router with meander pocket reservation."""

    def __init__(
        self,
        board: BoardModel,
        config: RouterConfig,
        *,
        tile_size_mm: float = 1.0,
        via_penalty_mm: float = 6.0,
        max_iterations: int = 10,
        corridor_margin_mm: float = 2.5,
    ) -> None:
        self.board = board
        self.config = config
        self.tile_size_mm = tile_size_mm
        self.via_penalty_mm = via_penalty_mm
        self.max_iterations = max_iterations
        self.corridor_margin_mm = corridor_margin_mm
        self.grid = GlobalTileGrid(board, config, tile_size_mm=tile_size_mm)

    def _routing_priority_items(
        self,
        target_net_ids: Set[int],
    ) -> List[Tuple[int, str, Optional[DiffPairSpec]]]:
        """Return ordered routing units: (primary_net_id, kind, diff_pair_or_None).

        Order: DDR_CK -> DDR_DQS -> DDR_ACC -> DDR_DQ/DDR_DM -> DDR_RST/OTHER.
        """
        groups = self.board.ddr_groups
        items: List[Tuple[int, str, Optional[DiffPairSpec]]] = []
        claimed: Set[int] = set()

        # 1. Clock differential pairs
        for cp in groups.clock_pairs:
            if cp.pos_net_id in target_net_ids or cp.neg_net_id in target_net_ids:
                items.append((cp.pos_net_id, "diff_pair", cp))
                claimed.add(cp.pos_net_id)
                claimed.add(cp.neg_net_id)

        # 2. DQS differential pairs
        for lane_id in sorted(groups.byte_lanes.keys()):
            bl = groups.byte_lanes[lane_id]
            if bl.dqs_pair is not None:
                dp = bl.dqs_pair
                if dp.pos_net_id in target_net_ids or dp.neg_net_id in target_net_ids:
                    items.append((dp.pos_net_id, "diff_pair", dp))
                    claimed.add(dp.pos_net_id)
                    claimed.add(dp.neg_net_id)

        # 3. ACC bus
        for nid in sorted(groups.acc_net_ids):
            if nid in target_net_ids and nid not in claimed:
                items.append((nid, "single", None))
                claimed.add(nid)

        # 4. Byte-lane DQ and DM
        for lane_id in sorted(groups.byte_lanes.keys()):
            bl = groups.byte_lanes[lane_id]
            for nid in bl.all_net_ids:
                if nid in target_net_ids and nid not in claimed:
                    items.append((nid, "single", None))
                    claimed.add(nid)

        # 5. Reset & any remaining target nets
        for nid in sorted(target_net_ids):
            if nid not in claimed:
                items.append((nid, "single", None))
                claimed.add(nid)

        return items

    def _plan_meander_pockets(self) -> Dict[int, Set[TileCoord]]:
        """Reserve low-congestion meander expansion pockets per byte lane between U1 and DRAM."""
        src_ref = self.config.topology.addr_cmd_ctrl_clock.source_ref
        src_fp = self.board.get_footprint(src_ref)
        pockets: Dict[int, Set[TileCoord]] = {}

        for lane_id, bl in sorted(self.board.ddr_groups.byte_lanes.items()):
            dram_fp = self.board.get_footprint(bl.dram_ref)
            if src_fp is None or dram_fp is None:
                continue

            # Collect pad positions for this byte lane on source and DRAM
            lane_pts: List[Point2D] = []
            for nid in bl.all_net_ids:
                for p in self.board.get_pads_by_net(nid):
                    lane_pts.append(p.pos)
            if not lane_pts:
                continue

            cx = sum(p.x for p in lane_pts) / len(lane_pts)
            cy = sum(p.y for p in lane_pts) / len(lane_pts)
            center_tile = self.grid.world_to_tile(Point2D(cx, cy))

            # Select a 3x3 open region centered near the byte lane midpoint outside BGA courtyards
            pocket_tiles: Set[TileCoord] = set()
            for radius in range(0, 5):
                for dy in range(-radius, radius + 1):
                    for dx in range(-radius, radius + 1):
                        tx, ty = center_tile[0] + dx, center_tile[1] + dy
                        if not (0 <= tx < self.grid.nx and 0 <= ty < self.grid.ny):
                            continue
                        if self.grid.bga_mask[ty, tx]:
                            continue
                        if not self.grid.tile_valid[self.grid.layers[0]][ty, tx]:
                            continue
                        pocket_tiles.add((tx, ty))
                        if len(pocket_tiles) >= 9:
                            break
                    if len(pocket_tiles) >= 9:
                        break
                if len(pocket_tiles) >= 9:
                    break

            if pocket_tiles:
                self.grid.reserve_meander_pocket(lane_id, pocket_tiles)
                pockets[lane_id] = pocket_tiles

        return pockets

    def _commit_route(self, route: GlobalRoutePath) -> None:
        for lyr, u, v in route.used_edges:
            self.grid.add_edge_usage(lyr, u, v, route.demand_mm)
        for vt in route.via_tiles:
            self.grid.via_usage[vt[1], vt[0]] += 1

    def _rip_up_route(self, route: GlobalRoutePath) -> None:
        for lyr, u, v in route.used_edges:
            self.grid.remove_edge_usage(lyr, u, v, route.demand_mm)
        for vt in route.via_tiles:
            self.grid.via_usage[vt[1], vt[0]] = max(0, int(self.grid.via_usage[vt[1], vt[0]]) - 1)

    def _route_tree(
        self,
        net_id: int,
        tree: TopologyTree,
        spec: NetSpec,
        *,
        is_diff_pair: bool = False,
        partner_net_id: Optional[int] = None,
        present_factor: float = 1.0,
        escape_layer_overrides: Optional[Dict[str, Tuple[Point2D, str, int]]] = None,
    ) -> Optional[GlobalRoutePath]:
        max_vias = self.config.max_vias_for_class(spec.signal_class.value)
        demand = net_pitch_demand_mm(
            spec, self.config, self.grid.layers[0], as_diff_pair=is_diff_pair
        )

        # Build adjacency list from tree edges
        children: Dict[str, List[TopologyEdge]] = {}
        for e in tree.edges:
            children.setdefault(e.parent_id, []).append(e)

        # Track pad tiles to permit BGA entry/exit around net's own terminals
        own_bga_tiles: Set[TileCoord] = set()
        for nd in tree.nodes.values():
            own_bga_tiles.add(self.grid.world_to_tile(nd.pos))

        # Initial layer & via state at root
        default_lyr = self.grid.layers[0]
        root_override = (escape_layer_overrides or {}).get(tree.root_id)
        node_pos: Dict[str, Point2D] = {nid: nd.pos for nid, nd in tree.nodes.items()}
        node_layer: Dict[str, str] = {}
        vias_used = 0
        if root_override is not None:
            node_pos[tree.root_id] = root_override[0]
            node_layer[tree.root_id] = root_override[1]
            vias_used += root_override[2]
        else:
            node_layer[tree.root_id] = default_lyr

        route = GlobalRoutePath(
            net_id=net_id,
            net_name=spec.name,
            is_diff_pair=is_diff_pair,
            partner_net_id=partner_net_id,
            demand_mm=demand,
        )

        seen_edges: Set[Tuple[str, TileCoord, TileCoord]] = set()
        queue = deque([tree.root_id])

        while queue:
            u_id = queue.popleft()
            for edge in children.get(u_id, []):
                v_id = edge.child_id
                p_start = node_pos[u_id]
                l_start = node_layer[u_id]

                child_override = (escape_layer_overrides or {}).get(v_id)
                if child_override is not None:
                    p_goal, l_goal, extra_v = child_override
                    node_pos[v_id] = p_goal
                    vias_used += extra_v
                else:
                    p_goal = node_pos[v_id]
                    l_goal = edge.layer_hint if edge.layer_hint in self.grid.layers else default_lyr

                res = route_two_point_via_bounded(
                    self.grid,
                    p_start,
                    l_start,
                    p_goal,
                    l_goal,
                    max_vias=max_vias,
                    initial_vias=vias_used,
                    demand_mm=demand,
                    net_byte_lane=spec.byte_lane_id,
                    via_penalty_mm=self.via_penalty_mm,
                    present_factor=present_factor,
                    allowed_bga_tiles=own_bga_tiles,
                )
                if res is None:
                    return None

                waypoints, leg_vias, new_vias_used, _ = res
                vias_used = new_vias_used
                node_layer[v_id] = l_goal
                route.legs.append(waypoints)

                for tile, lyr in waypoints:
                    route.corridor_tiles.setdefault(lyr, set()).add(tile)

                for idx in range(len(waypoints) - 1):
                    t0, l0 = waypoints[idx]
                    t1, l1 = waypoints[idx + 1]
                    if l0 == l1 and t0 != t1:
                        ek = (l0, min(t0, t1), max(t0, t1))
                        if ek not in seen_edges:
                            seen_edges.add(ek)
                            route.used_edges.append((l0, t0, t1))
                            route.estimated_length_mm += self.tile_size_mm

                for vt in leg_vias:
                    route.via_tiles.append(vt)
                    route.via_positions.append(self.grid.tile_to_world(vt))

                queue.append(v_id)

        route.total_vias = vias_used
        for lyr, tiles in route.corridor_tiles.items():
            poly = self.grid.corridor_polygon(list(tiles), margin_mm=self.corridor_margin_mm)
            if poly is not None:
                route.corridor_polygons[lyr] = poly
        return route

    def route_all(
        self,
        *,
        topologies: Optional[Dict[int, TopologyTree]] = None,
        target_net_ids: Optional[Set[int]] = None,
        escape_overrides: Optional[Dict[int, Dict[str, Tuple[Point2D, str, int]]]] = None,
        plan_stitching: bool = True,
    ) -> GlobalRoutingResult:
        """Globally route all target DDR nets with congestion rip-up & via cap enforcement."""
        if target_net_ids is None:
            target_net_ids = {
                nid
                for nid in self.board.ddr_groups.all_ddr_net_ids
                if len(self.board.get_pads_by_net(nid)) >= 2
            }

        # Synthesize default topologies for any net missing from caller-supplied dict
        resolved_topos: Dict[int, TopologyTree] = dict(topologies or {})
        for nid in sorted(target_net_ids):
            if nid not in resolved_topos:
                t = synthesize_default_topology(self.board, nid, self.config)
                if t is not None:
                    resolved_topos[nid] = t

        pockets = self._plan_meander_pockets()
        priority_items = self._routing_priority_items(set(resolved_topos.keys()))

        routes: Dict[int, GlobalRoutePath] = {}
        diff_pair_routes: Dict[str, GlobalRoutePath] = {}
        unrouted: List[int] = []

        # Pass 0: Initial prioritized global route
        for primary_id, kind, dp in priority_items:
            spec = self.board.ddr_groups.get(primary_id)
            tree = resolved_topos.get(primary_id)
            if tree is None:
                continue
            r = self._route_tree(
                primary_id,
                tree,
                spec,
                is_diff_pair=(kind == "diff_pair"),
                partner_net_id=dp.neg_net_id if dp is not None else None,
                present_factor=1.0,
                escape_layer_overrides=(escape_overrides or {}).get(primary_id),
            )
            if r is None:
                unrouted.append(primary_id)
                if dp is not None:
                    unrouted.append(dp.neg_net_id)
                continue

            self._commit_route(r)
            routes[primary_id] = r
            if dp is not None:
                diff_pair_routes[dp.name] = r
                # Mirror corridor to negative partner so detailed router sees it directly
                routes[dp.neg_net_id] = r

        # Negotiated congestion rip-up-and-reroute iterations if any tile edge overflows
        iters_used = 1
        overflow = self.grid.count_overflow_edges()
        for it in range(1, self.max_iterations):
            if overflow == 0:
                break
            iters_used = it + 1
            self.grid.increment_history(delta=0.75)
            bad_edges = self.grid.overflow_edge_set()
            present_factor = 1.0 + 0.5 * (1.35**it)

            for primary_id, kind, dp in priority_items:
                cur_route = routes.get(primary_id)
                if cur_route is None:
                    continue
                touches_bad = False
                for lyr, u, v in cur_route.used_edges:
                    ek = self.grid._edge_index(u, v)
                    if (lyr, ek[0], ek[1], ek[2]) in bad_edges:
                        touches_bad = True
                        break
                if not touches_bad:
                    continue

                self._rip_up_route(cur_route)
                spec = self.board.ddr_groups.get(primary_id)
                tree = resolved_topos[primary_id]
                new_r = self._route_tree(
                    primary_id,
                    tree,
                    spec,
                    is_diff_pair=(kind == "diff_pair"),
                    partner_net_id=dp.neg_net_id if dp is not None else None,
                    present_factor=present_factor,
                    escape_layer_overrides=(escape_overrides or {}).get(primary_id),
                )
                chosen = new_r if new_r is not None else cur_route
                self._commit_route(chosen)
                routes[primary_id] = chosen
                if dp is not None:
                    diff_pair_routes[dp.name] = chosen
                    routes[dp.neg_net_id] = chosen

            overflow = self.grid.count_overflow_edges()

        # Plan global return-path stitching vias for planned signal vias
        stitch_report = StitchingReport()
        if plan_stitching:
            planned_signal_vias: List[Via] = []
            seen_route_ids: Set[int] = set()
            sig_via_cfg = self.config.via_rules.signal_via
            for primary_id, r in routes.items():
                if id(r) in seen_route_ids:
                    continue
                seen_route_ids.add(id(r))
                for vp in r.via_positions:
                    planned_signal_vias.append(
                        Via(
                            net_id=r.net_id,
                            pos=vp,
                            pad_mm=sig_via_cfg.pad_mm,
                            drill_mm=sig_via_cfg.drill_mm,
                            layers=("F.Cu", "B.Cu"),
                            role="signal",
                        )
                    )
            stitch_report = plan_stitching_vias(
                self.board, self.config, planned_signal_vias
            )

        return GlobalRoutingResult(
            grid=self.grid,
            routes=routes,
            diff_pair_routes=diff_pair_routes,
            topologies=resolved_topos,
            meander_pockets=pockets,
            stitching_report=stitch_report,
            unrouted_net_ids=sorted(set(unrouted)),
            iterations=iters_used,
            overflow_edges=overflow,
        )


def run_global_routing(
    board: BoardModel,
    config: RouterConfig,
    *,
    topologies: Optional[Dict[int, TopologyTree]] = None,
    target_net_ids: Optional[Set[int]] = None,
    tile_size_mm: float = 1.0,
    via_penalty_mm: float = 6.0,
    max_iterations: int = 10,
    plan_stitching: bool = True,
) -> GlobalRoutingResult:
    """Convenience entry point to run Phase 3 global routing and stitching planning."""
    router = GlobalRouter(
        board,
        config,
        tile_size_mm=tile_size_mm,
        via_penalty_mm=via_penalty_mm,
        max_iterations=max_iterations,
    )
    return router.route_all(
        topologies=topologies,
        target_net_ids=target_net_ids,
        plan_stitching=plan_stitching,
    )
