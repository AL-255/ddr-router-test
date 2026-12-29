"""Coarse 2-layer (F.Cu, B.Cu) global tile grid with 3W/4W/5W capacities and L3 split barriers."""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
from shapely.geometry import LineString, Point, Polygon, box
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

from ..config.schema import RouterConfig
from ..model.board import BoardModel
from ..model.geometry import Point2D
from ..model.netlist import NetSpec, SignalClass

TileCoord = Tuple[int, int]  # (gx, gy)


def net_pitch_demand_mm(
    spec: NetSpec,
    config: RouterConfig,
    layer: str = "F.Cu",
    *,
    as_diff_pair: bool = False,
) -> float:
    """Return effective routing-channel pitch demand (mm) including 3W/4W/5W guard spacing.

    Matches Section 5.1 of docs/ALGORITHM_PLAN.md:
      - SE DDR net (3W): k_intra * W_se (0.420 mm on JLC04161H-3313)
      - DQS coupled pair (4W guard): 2*W_diff + S_diff + (k_dqs - 1)*max(W_se, W_diff) (0.840 mm)
      - CK coupled pair (5W guard): 2*W_diff + S_diff + (k_ck - 1)*max(W_se, W_diff) (0.980 mm)
    """
    se_w = config.se_width(layer)
    diff_w = config.diff_width(layer)
    diff_g = config.diff_gap(layer)
    rules = config.spacing_rules

    if as_diff_pair or spec.signal_class == SignalClass.DDR_CK:
        if spec.signal_class == SignalClass.DDR_CK:
            guard = (rules.ck_to_other_kw - 1.0) * max(se_w, diff_w)
            return (2.0 * diff_w + diff_g + guard) if as_diff_pair else (diff_w + 0.5 * (diff_g + guard))
        if spec.signal_class == SignalClass.DDR_DQS:
            guard = (rules.dqs_to_other_kw - 1.0) * max(se_w, diff_w)
            return (2.0 * diff_w + diff_g + guard) if as_diff_pair else (diff_w + 0.5 * (diff_g + guard))

    if spec.signal_class == SignalClass.DDR_DQS:
        guard = (rules.dqs_to_other_kw - 1.0) * max(se_w, diff_w)
        return diff_w + 0.5 * (diff_g + guard)

    if spec.signal_class in {
        SignalClass.DDR_DQ,
        SignalClass.DDR_DM,
        SignalClass.DDR_ACC,
        SignalClass.DDR_RST,
    }:
        return rules.intra_group_kw * se_w

    return config.manufacturing.min_trace_width_mm + config.manufacturing.min_clearance_mm


class GlobalTileGrid:
    """Coarse 2-layer tile graph encoding 3W/4W/5W capacities, BGA obstacles, and L3 splits.

    Each signal layer (`F.Cu`, `B.Cu`) has an ``nx x ny`` grid of square tiles of side
    ``tile_size_mm`` (default 1.0 mm). Horizontal and vertical tile boundaries store physical
    available routing width (mm), accumulated demand (mm), historical congestion penalty,
    and hard reference-plane split barriers.
    """

    def __init__(
        self,
        board: BoardModel,
        config: RouterConfig,
        tile_size_mm: float = 1.0,
    ) -> None:
        if tile_size_mm <= 0:
            raise ValueError("tile_size_mm must be positive")
        self.board = board
        self.config = config
        self.tile_size_mm = float(tile_size_mm)
        self.layers: List[str] = list(config.stackup.signal_layers)
        if not self.layers:
            self.layers = ["F.Cu", "B.Cu"]

        min_x, min_y, max_x, max_y = self._compute_bounds()
        self.origin_x = min_x
        self.origin_y = min_y
        self.nx = max(2, int(math.ceil((max_x - min_x) / self.tile_size_mm)))
        self.ny = max(2, int(math.ceil((max_y - min_y) / self.tile_size_mm)))

        # Reference plane domains grouped by net_name (In1.Cu for F.Cu, In2.Cu for B.Cu)
        self._plane_domains: Dict[str, Dict[str, BaseGeometry]] = {}
        self._build_plane_domains()

        # Per-layer tile validity & reference plane metadata
        self.tile_valid: Dict[str, np.ndarray] = {
            lyr: np.ones((self.ny, self.nx), dtype=bool) for lyr in self.layers
        }
        self.plane_net_at: Dict[str, List[List[Optional[str]]]] = {
            lyr: [[None for _ in range(self.nx)] for _ in range(self.ny)]
            for lyr in self.layers
        }

        # BGA occupancy masks
        self.bga_mask: np.ndarray = np.zeros((self.ny, self.nx), dtype=bool)
        self.bga_ref_at: Dict[TileCoord, str] = {}

        # Horizontal edges (between (gx, gy) and (gx+1, gy)): shape (ny, nx-1)
        # Vertical edges (between (gx, gy) and (gx, gy+1)): shape (ny-1, nx)
        self.h_cap: Dict[str, np.ndarray] = {
            lyr: np.full((self.ny, self.nx - 1), self.tile_size_mm, dtype=float)
            for lyr in self.layers
        }
        self.v_cap: Dict[str, np.ndarray] = {
            lyr: np.full((self.ny - 1, self.nx), self.tile_size_mm, dtype=float)
            for lyr in self.layers
        }
        self.h_usage: Dict[str, np.ndarray] = {
            lyr: np.zeros((self.ny, self.nx - 1), dtype=float) for lyr in self.layers
        }
        self.v_usage: Dict[str, np.ndarray] = {
            lyr: np.zeros((self.ny - 1, self.nx), dtype=float) for lyr in self.layers
        }
        self.h_history: Dict[str, np.ndarray] = {
            lyr: np.zeros((self.ny, self.nx - 1), dtype=float) for lyr in self.layers
        }
        self.v_history: Dict[str, np.ndarray] = {
            lyr: np.zeros((self.ny - 1, self.nx), dtype=float) for lyr in self.layers
        }
        self.h_split_blocked: Dict[str, np.ndarray] = {
            lyr: np.zeros((self.ny, self.nx - 1), dtype=bool) for lyr in self.layers
        }
        self.v_split_blocked: Dict[str, np.ndarray] = {
            lyr: np.zeros((self.ny - 1, self.nx), dtype=bool) for lyr in self.layers
        }

        # Via eligibility and usage per tile
        base_via_cap = max(1, int(math.floor(self.tile_size_mm / 0.65)) ** 2)
        self.via_allowed: np.ndarray = np.ones((self.ny, self.nx), dtype=bool)
        self.via_capacity: np.ndarray = np.full((self.ny, self.nx), base_via_cap, dtype=int)
        self.via_usage: np.ndarray = np.zeros((self.ny, self.nx), dtype=int)

        # Reserved meander pockets per byte lane
        self.meander_pockets: Dict[int, Set[TileCoord]] = {}
        self.meander_owner: Dict[TileCoord, int] = {}

        self._populate_board_constraints()

    def _compute_bounds(self) -> Tuple[float, float, float, float]:
        if self.board.outline is not None:
            min_x, min_y, max_x, max_y = self.board.outline.bounds
            return (float(min_x), float(min_y), float(max_x), float(max_y))
        xs: List[float] = []
        ys: List[float] = []
        for fp in self.board.footprints.values():
            xs.append(fp.pos.x)
            ys.append(fp.pos.y)
            for p in fp.pads:
                xs.append(p.pos.x)
                ys.append(p.pos.y)
        if not xs:
            return (0.0, 0.0, 80.0, 60.0)
        return (min(xs) - 5.0, min(ys) - 5.0, max(xs) + 5.0, max(ys) + 5.0)

    def _build_plane_domains(self) -> None:
        """Build continuous reference plane domains per signal layer."""
        ref_map = {"F.Cu": "In1.Cu", "B.Cu": "In2.Cu"}
        for sig_lyr in self.layers:
            plane_lyr = ref_map.get(sig_lyr)
            if not plane_lyr:
                self._plane_domains[sig_lyr] = {}
                continue
            zones = self.board.get_zones_on_layer(plane_lyr)
            domains: Dict[str, BaseGeometry] = {}
            for z in zones:
                key = z.net_name or f"NET_{z.net_id}"
                domains[key] = (
                    unary_union([domains[key], z.outline]) if key in domains else z.outline
                )
            self._plane_domains[sig_lyr] = domains

    def _populate_board_constraints(self) -> None:
        edge_margin = self.config.manufacturing.board_edge_clearance_mm
        safe_outline: Optional[BaseGeometry] = None
        if self.board.outline is not None:
            shrunk = self.board.outline.buffer(-max(0.0, edge_margin * 0.5))
            safe_outline = shrunk if not shrunk.is_empty else self.board.outline

        forbid_splits = self.config.via_rules.return_path.forbid_plane_split_crossing

        # 1. Tile validity (outline + reference plane coverage + BGA courtyard tagging)
        for gy in range(self.ny):
            for gx in range(self.nx):
                center = self.tile_to_world((gx, gy))
                pt = Point(center.x, center.y)
                tpoly = self.tile_polygon((gx, gy))

                in_board = True if safe_outline is None else bool(safe_outline.covers(pt))
                if not in_board:
                    for lyr in self.layers:
                        self.tile_valid[lyr][gy, gx] = False
                    self.via_allowed[gy, gx] = False
                    continue

                for ref, bga in self.board.bgas.items():
                    if bga.courtyard.intersects(tpoly):
                        self.bga_mask[gy, gx] = True
                        self.bga_ref_at[(gx, gy)] = ref
                        break

                for lyr in self.layers:
                    domains = self._plane_domains.get(lyr, {})
                    if domains:
                        covering_net: Optional[str] = None
                        for net_name, dom in domains.items():
                            if dom.buffer(0.03).covers(pt):
                                covering_net = net_name
                                break
                        self.plane_net_at[lyr][gy][gx] = covering_net
                        if forbid_splits and covering_net is None:
                            self.tile_valid[lyr][gy, gx] = False
                            if lyr == "B.Cu":
                                self.via_allowed[gy, gx] = False

        # 2. Reference plane split barriers along horizontal & vertical tile edges
        for lyr in self.layers:
            domains = self._plane_domains.get(lyr, {})
            if not domains:
                continue
            buffered_domains = [dom.buffer(0.03) for dom in domains.values()]
            for gy in range(self.ny):
                for gx in range(self.nx - 1):
                    p0 = self.tile_to_world((gx, gy))
                    p1 = self.tile_to_world((gx + 1, gy))
                    line = LineString([p0.as_tuple(), p1.as_tuple()])
                    covered_single = any(dom.covers(line) for dom in buffered_domains)
                    if not covered_single:
                        self.h_split_blocked[lyr][gy, gx] = True
                        if forbid_splits:
                            self.h_cap[lyr][gy, gx] = 0.0
            for gy in range(self.ny - 1):
                for gx in range(self.nx):
                    p0 = self.tile_to_world((gx, gy))
                    p1 = self.tile_to_world((gx, gy + 1))
                    line = LineString([p0.as_tuple(), p1.as_tuple()])
                    covered_single = any(dom.covers(line) for dom in buffered_domains)
                    if not covered_single:
                        self.v_split_blocked[lyr][gy, gx] = True
                        if forbid_splits:
                            self.v_cap[lyr][gy, gx] = 0.0

        # 3. Deduct pad & existing via blockage from tile capacities
        for fp in self.board.footprints.values():
            is_bga = fp.reference in self.board.bgas
            for pad in fp.pads:
                gx, gy = self.world_to_tile(pad.pos)
                block_w = max(pad.size_mm) + self.config.manufacturing.min_clearance_mm
                pad_layers = [
                    lyr
                    for lyr in self.layers
                    if lyr in pad.layers or "*.Cu" in pad.layers
                ]
                for lyr in pad_layers:
                    # Reduce incident edges proportionally to pad footprint
                    deduct = min(self.tile_size_mm * 0.45, block_w * 0.5)
                    if is_bga:
                        # Inside BGA on F.Cu, outer channels fit at most 1 neckdown trace per 0.8mm pitch
                        deduct = min(self.tile_size_mm * 0.55, block_w * 0.7)
                    self._deduct_tile_incident_capacity(lyr, (gx, gy), deduct)
                if pad.pad_type == "thru_hole" or (not is_bga and pad.size_mm[0] >= 0.45):
                    self.via_capacity[gy, gx] = max(0, self.via_capacity[gy, gx] - 1)
                if is_bga and self.bga_mask[gy, gx]:
                    # Keep via capacity modest inside BGA interior unless dogbone needed
                    self.via_capacity[gy, gx] = min(self.via_capacity[gy, gx], 1)

        # Existing non-DDR vias consume via capacity
        ddr_ids = self.board.ddr_groups.all_ddr_net_ids
        for via in self.board.vias:
            if via.net_id in ddr_ids:
                continue
            gx, gy = self.world_to_tile(via.pos)
            self.via_capacity[gy, gx] = max(0, self.via_capacity[gy, gx] - 1)
            for lyr in self.layers:
                self._deduct_tile_incident_capacity(lyr, (gx, gy), via.pad_mm * 0.5)

        # Existing non-DDR copper segments consume channel capacity
        for seg in self.board.segments:
            if seg.net_id in ddr_ids or seg.layer not in self.h_cap:
                continue
            gx0, gy0 = self.world_to_tile(seg.start)
            gx1, gy1 = self.world_to_tile(seg.end)
            for gy in range(min(gy0, gy1), max(gy0, gy1) + 1):
                for gx in range(min(gx0, gx1), max(gx0, gx1) + 1):
                    self._deduct_tile_incident_capacity(
                        seg.layer, (gx, gy), seg.width_mm + self.config.manufacturing.min_clearance_mm
                    )

    def _deduct_tile_incident_capacity(
        self, layer: str, tile: TileCoord, amount_mm: float
    ) -> None:
        gx, gy = tile
        if gx > 0:
            self.h_cap[layer][gy, gx - 1] = max(0.0, self.h_cap[layer][gy, gx - 1] - amount_mm)
        if gx < self.nx - 1:
            self.h_cap[layer][gy, gx] = max(0.0, self.h_cap[layer][gy, gx] - amount_mm)
        if gy > 0:
            self.v_cap[layer][gy - 1, gx] = max(0.0, self.v_cap[layer][gy - 1, gx] - amount_mm)
        if gy < self.ny - 1:
            self.v_cap[layer][gy, gx] = max(0.0, self.v_cap[layer][gy, gx] - amount_mm)

    def world_to_tile(self, pt: Point2D) -> TileCoord:
        gx = int(math.floor((pt.x - self.origin_x) / self.tile_size_mm))
        gy = int(math.floor((pt.y - self.origin_y) / self.tile_size_mm))
        gx = max(0, min(self.nx - 1, gx))
        gy = max(0, min(self.ny - 1, gy))
        return (gx, gy)

    def tile_to_world(self, tile: TileCoord) -> Point2D:
        gx, gy = tile
        return Point2D(
            self.origin_x + (gx + 0.5) * self.tile_size_mm,
            self.origin_y + (gy + 0.5) * self.tile_size_mm,
        )

    def tile_polygon(self, tile: TileCoord) -> Polygon:
        gx, gy = tile
        x0 = self.origin_x + gx * self.tile_size_mm
        y0 = self.origin_y + gy * self.tile_size_mm
        return box(x0, y0, x0 + self.tile_size_mm, y0 + self.tile_size_mm)

    def _edge_index(self, u: TileCoord, v: TileCoord) -> Tuple[str, int, int]:
        ux, uy = u
        vx, vy = v
        if uy == vy and abs(ux - vx) == 1:
            return ("h", uy, min(ux, vx))
        if ux == vx and abs(uy - vy) == 1:
            return ("v", min(uy, vy), ux)
        raise ValueError(f"Non-adjacent tiles: {u} and {v}")

    def is_edge_split_blocked(self, layer: str, u: TileCoord, v: TileCoord) -> bool:
        kind, r, c = self._edge_index(u, v)
        if kind == "h":
            return bool(self.h_split_blocked[layer][r, c])
        return bool(self.v_split_blocked[layer][r, c])

    def edge_capacity(self, layer: str, u: TileCoord, v: TileCoord) -> float:
        kind, r, c = self._edge_index(u, v)
        return float(self.h_cap[layer][r, c] if kind == "h" else self.v_cap[layer][r, c])

    def edge_usage(self, layer: str, u: TileCoord, v: TileCoord) -> float:
        kind, r, c = self._edge_index(u, v)
        return float(self.h_usage[layer][r, c] if kind == "h" else self.v_usage[layer][r, c])

    def edge_history(self, layer: str, u: TileCoord, v: TileCoord) -> float:
        kind, r, c = self._edge_index(u, v)
        return float(self.h_history[layer][r, c] if kind == "h" else self.v_history[layer][r, c])

    def add_edge_usage(self, layer: str, u: TileCoord, v: TileCoord, demand_mm: float) -> None:
        kind, r, c = self._edge_index(u, v)
        if kind == "h":
            self.h_usage[layer][r, c] += demand_mm
        else:
            self.v_usage[layer][r, c] += demand_mm

    def remove_edge_usage(self, layer: str, u: TileCoord, v: TileCoord, demand_mm: float) -> None:
        kind, r, c = self._edge_index(u, v)
        if kind == "h":
            self.h_usage[layer][r, c] = max(0.0, self.h_usage[layer][r, c] - demand_mm)
        else:
            self.v_usage[layer][r, c] = max(0.0, self.v_usage[layer][r, c] - demand_mm)

    def can_place_via(
        self,
        tile: TileCoord,
        *,
        allow_in_bga: bool = False,
    ) -> bool:
        gx, gy = tile
        if not self.via_allowed[gy, gx]:
            return False
        if self.bga_mask[gy, gx] and not allow_in_bga:
            return False
        # Both signal layers must be valid (e.g., over continuous reference planes)
        for lyr in self.layers:
            if not self.tile_valid[lyr][gy, gx]:
                return False
        return True

    def neighbors(self, layer: str, u: TileCoord) -> List[TileCoord]:
        gx, gy = u
        forbid_splits = self.config.via_rules.return_path.forbid_plane_split_crossing
        result: List[TileCoord] = []
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nx_, ny_ = gx + dx, gy + dy
            if not (0 <= nx_ < self.nx and 0 <= ny_ < self.ny):
                continue
            if not self.tile_valid[layer][ny_, nx_]:
                continue
            v = (nx_, ny_)
            if forbid_splits and self.is_edge_split_blocked(layer, u, v):
                continue
            result.append(v)
        return result

    def edge_cost(
        self,
        layer: str,
        u: TileCoord,
        v: TileCoord,
        demand_mm: float,
        *,
        net_byte_lane: Optional[int] = None,
        allowed_bga_tiles: Optional[Set[TileCoord]] = None,
        present_factor: float = 1.0,
    ) -> float:
        """Compute congestion-aware global routing cost for crossing edge (u -> v) on layer."""
        if self.config.via_rules.return_path.forbid_plane_split_crossing and self.is_edge_split_blocked(
            layer, u, v
        ):
            return math.inf

        cap = max(0.05, self.edge_capacity(layer, u, v))
        usage = self.edge_usage(layer, u, v) + demand_mm
        hist = self.edge_history(layer, u, v)

        # Congestion penalty grows smoothly below capacity and sharply above capacity
        ratio = usage / cap
        if ratio <= 0.85:
            cong = 0.25 * ratio
        elif ratio <= 1.0:
            cong = 0.25 * 0.85 + 3.0 * (ratio - 0.85)
        else:
            cong = 0.66 + 12.0 * (ratio - 1.0) ** 1.5

        cost = self.tile_size_mm * (1.0 + hist + present_factor * cong)

        # Penalize through-traffic inside BGA courtyards not belonging to this net's pads
        vx, vy = v
        if self.bga_mask[vy, vx]:
            if allowed_bga_tiles is None or v not in allowed_bga_tiles:
                # F.Cu BGA pad field is very expensive to cut through; B.Cu slightly less
                cost += 8.0 * self.tile_size_mm if layer == "F.Cu" else 3.0 * self.tile_size_mm

        # Protect reserved meander pockets from non-owner byte lanes / ACC nets
        pocket_owner = self.meander_owner.get(v)
        if pocket_owner is not None and pocket_owner != net_byte_lane:
            cost += 2.5 * self.tile_size_mm

        return cost

    def reserve_meander_pocket(self, lane_id: int, tiles: Iterable[TileCoord]) -> None:
        """Reserve a set of open tiles as a meander expansion pocket for a byte lane."""
        pocket = self.meander_pockets.setdefault(lane_id, set())
        for t in tiles:
            gx, gy = t
            if 0 <= gx < self.nx and 0 <= gy < self.ny and not self.bga_mask[gy, gx]:
                pocket.add(t)
                self.meander_owner.setdefault(t, lane_id)

    def count_overflow_edges(self) -> int:
        """Return total number of tile boundaries where usage exceeds physical capacity."""
        overflow = 0
        for lyr in self.layers:
            overflow += int(np.sum(self.h_usage[lyr] > self.h_cap[lyr] + 1e-6))
            overflow += int(np.sum(self.v_usage[lyr] > self.v_cap[lyr] + 1e-6))
        return overflow

    def overflow_edge_set(self) -> Set[Tuple[str, str, int, int]]:
        """Return set of (layer, 'h'|'v', r, c) keys for all currently overflowed edges."""
        bad: Set[Tuple[str, str, int, int]] = set()
        for lyr in self.layers:
            hr, hc = np.where(self.h_usage[lyr] > self.h_cap[lyr] + 1e-6)
            for r, c in zip(hr.tolist(), hc.tolist()):
                bad.add((lyr, "h", r, c))
            vr, vc = np.where(self.v_usage[lyr] > self.v_cap[lyr] + 1e-6)
            for r, c in zip(vr.tolist(), vc.tolist()):
                bad.add((lyr, "v", r, c))
        return bad

    def increment_history(self, delta: float = 0.75) -> int:
        """Bump historical congestion cost on every overflowed tile boundary."""
        overflow = 0
        for lyr in self.layers:
            h_ov = self.h_usage[lyr] > self.h_cap[lyr] + 1e-6
            v_ov = self.v_usage[lyr] > self.v_cap[lyr] + 1e-6
            self.h_history[lyr][h_ov] += delta
            self.v_history[lyr][v_ov] += delta
            overflow += int(np.sum(h_ov)) + int(np.sum(v_ov))
        return overflow

    def corridor_polygon(
        self, tiles: Sequence[TileCoord], margin_mm: float = 2.0
    ) -> Optional[Polygon]:
        """Convert a collection of tiles into a buffered corridor polygon for detailed routing."""
        if not tiles:
            return None
        polys = [self.tile_polygon(t) for t in tiles]
        merged = unary_union(polys).buffer(margin_mm)
        if self.board.outline is not None:
            clipped = merged.intersection(
                self.board.outline.buffer(-self.config.manufacturing.board_edge_clearance_mm * 0.5)
            )
            if not clipped.is_empty:
                merged = clipped
        if isinstance(merged, Polygon):
            return merged
        return merged.envelope
