"""Return-path GND stitching via co-planner for L1 <-> L4 DDR signal transitions."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from shapely.geometry import Point
from shapely.ops import unary_union

from ..config.schema import RouterConfig
from ..model.board import BoardModel
from ..model.geometry import Point2D, SpatialIndex, TraceSegment, Via


@dataclass(frozen=True)
class StitchingPlacement:
    """Return-path resolution outcome for a single L1 <-> L4 DDR signal via."""

    signal_via: Via
    status: str  # "placed" | "existing_gnd_via" | "existing_decap" | "failed"
    stitching_via: Optional[Via]
    distance_mm: float
    detail: str


@dataclass
class StitchingReport:
    """Summary of return-path stitching placement across all L1 <-> L4 transitions."""

    placements: List[StitchingPlacement] = field(default_factory=list)
    stitching_vias: List[Via] = field(default_factory=list)

    @property
    def total_signal_vias(self) -> int:
        return len(self.placements)

    @property
    def unprotected_count(self) -> int:
        return sum(1 for p in self.placements if p.status == "failed")

    @property
    def coverage_pct(self) -> float:
        if not self.placements:
            return 100.0
        ok = sum(1 for p in self.placements if p.status != "failed")
        return round(100.0 * ok / len(self.placements), 2)


def _find_gnd_net_id(board: BoardModel, config: RouterConfig) -> int:
    stitch_net = config.via_rules.stitching_via.net or "GND"
    if stitch_net in board.net_name_to_id:
        return board.net_name_to_id[stitch_net]
    if board.ddr_groups.gnd_net_ids:
        return min(board.ddr_groups.gnd_net_ids)
    return 1


def _l3_plane_net_at(board: BoardModel, pt: Point2D) -> Optional[str]:
    zones = board.get_zones_on_layer("In2.Cu")
    if not zones:
        return None
    p = Point(pt.x, pt.y)
    by_net: Dict[str, object] = {}
    for z in zones:
        key = z.net_name or f"NET_{z.net_id}"
        by_net[key] = unary_union([by_net[key], z.outline]) if key in by_net else z.outline
    for net_name, dom in by_net.items():
        if dom.buffer(0.03).covers(p):
            return net_name
    return None


def plan_stitching_vias(
    board: BoardModel,
    config: RouterConfig,
    signal_vias: Sequence[Via],
    *,
    existing_segments: Sequence[TraceSegment] = (),
    existing_vias: Sequence[Via] = (),
    allow_decap_coverage: bool = True,
    always_place_gnd_via: bool = False,
) -> StitchingReport:
    """Co-place GND return-path stitching vias within <= 1.5 mm of every L1 <-> L4 signal via.

    Avoids all pads (including BGA balls), existing copper segments, existing vias,
    and board edges. Newly placed GND stitching vias are added to the return-path pool
    so adjacent signal vias (e.g. a symmetric differential via pair) can cleanly share
    a return via when within ``max_gnd_via_distance_mm``.
    """
    report = StitchingReport()
    if not signal_vias:
        return report

    gnd_net_id = _find_gnd_net_id(board, config)
    stitch_spec = config.via_rules.stitching_via
    rp_cfg = config.via_rules.return_path
    max_gnd_d = rp_cfg.max_gnd_via_distance_mm
    max_decap_d = rp_cfg.max_decap_distance_mm
    edge_margin = config.manufacturing.board_edge_clearance_mm + stitch_spec.pad_mm / 2.0
    min_clr = config.manufacturing.min_clearance_mm

    safe_board = (
        board.outline.buffer(-edge_margin)
        if board.outline is not None
        else None
    )

    # Build obstacle SpatialIndex on both outer signal layers
    obs_index = SpatialIndex()
    sig_layers = tuple(config.stackup.signal_layers) or ("F.Cu", "B.Cu")

    # 1. Footprint pads (including all BGA balls)
    for fp in board.footprints.values():
        for pad in fp.pads:
            poly = pad.to_copper_polygon()
            pad_lyrs = [
                lyr for lyr in sig_layers if lyr in pad.layers or "*.Cu" in pad.layers
            ]
            if not pad_lyrs:
                pad_lyrs = ["F.Cu"]
            for lyr in pad_lyrs:
                obs_index.add_geometry(
                    layer=lyr,
                    net_id=pad.net_id,
                    kind="pad",
                    geometry=poly,
                    width_mm=max(pad.size_mm),
                    payload=pad,
                )

    # 2. Existing copper segments (board + newly routed)
    for seg in list(board.segments) + list(existing_segments):
        if seg.layer in sig_layers:
            obs_index.add_segment(seg)
    for arc in board.arcs:
        if arc.layer in sig_layers:
            obs_index.add_arc(arc)

    # 3. Existing vias (board + newly routed + target signal vias)
    seen_via_keys: set[Tuple[int, int, int]] = set()
    all_initial_vias = list(board.vias) + list(existing_vias) + list(signal_vias)
    for v in all_initial_vias:
        vkey = (v.net_id, int(round(v.pos.x * 1000)), int(round(v.pos.y * 1000)))
        if vkey in seen_via_keys:
            continue
        seen_via_keys.add(vkey)
        obs_index.add_via(v, layers=sig_layers)

    # Pool of active GND return-path locations (GND vias + GND thru-hole pads)
    gnd_points: List[Point2D] = [
        v.pos
        for v in list(board.vias) + list(existing_vias)
        if v.net_id in board.ddr_groups.gnd_net_ids or v.net_id == gnd_net_id
    ]
    for fp in board.footprints.values():
        for pad in fp.pads:
            if (
                pad.net_id in board.ddr_groups.gnd_net_ids or pad.net_id == gnd_net_id
            ) and pad.pad_type == "thru_hole":
                gnd_points.append(pad.pos)

    decap_positions = [pos for _, pos, _ in board.decoupling_cap_positions()]

    # Concentric ring search radii (prefer 0.70 - 1.00 mm; stay strictly <= max_gnd_d - 0.02)
    preferred_radii = [0.75, 0.85, 0.95, 1.05, 1.15, 1.25, 1.35, 1.42, 0.65, 1.47]
    radii = [r for r in preferred_radii if r <= max_gnd_d - 0.015]
    if not radii:
        radii = [max(0.55, max_gnd_d * 0.7)]
    num_angles = 24
    angles = [2.0 * math.pi * i / num_angles for i in range(num_angles)]

    # Clearance tiers: prefer generous KiCad-DRC-safe clearance outside BGA, relax safely if crowded
    clearance_tiers = [
        (max(min_clr, 0.22), True),   # (min_e2e_mm, avoid_bga_courtyard)
        (max(min_clr, 0.16), True),
        (max(min_clr, 0.12), False),  # allows placement near BGA edge while still clearing every ball
        (min_clr + 0.01, False),
    ]

    for sv in signal_vias:
        # Step 1: Check existing GND stitching via / TH pad within max_gnd_d
        nearest_gnd = min((sv.pos.distance_to(p) for p in gnd_points), default=math.inf)
        if nearest_gnd <= max_gnd_d - 1e-4:
            report.placements.append(
                StitchingPlacement(
                    signal_via=sv,
                    status="existing_gnd_via",
                    stitching_via=None,
                    distance_mm=round(nearest_gnd, 4),
                    detail=f"Covered by GND return via at distance {nearest_gnd:.2f} mm",
                )
            )
            continue

        # Step 2: Check decoupling cap coverage when L3 is power (e.g. VDD_DDR)
        if allow_decap_coverage and not always_place_gnd_via:
            l3_net = _l3_plane_net_at(board, sv.pos)
            is_l3_gnd = l3_net is not None and l3_net.upper() in {"GND", "VSS", "VSSQ"}
            nearest_cap = min(
                (sv.pos.distance_to(p) for p in decap_positions), default=math.inf
            )
            if not is_l3_gnd and nearest_cap <= max_decap_d - 1e-4:
                report.placements.append(
                    StitchingPlacement(
                        signal_via=sv,
                        status="existing_decap",
                        stitching_via=None,
                        distance_mm=round(nearest_cap, 4),
                        detail=(
                            f"Covered by decoupling capacitor at {nearest_cap:.2f} mm "
                            f"(L3={l3_net or 'PWR'})"
                        ),
                    )
                )
                continue

        # Step 3: Search for best collision-free GND stitching via within <= max_gnd_d
        best_via: Optional[Via] = None
        best_dist = math.inf

        for req_clr, avoid_bga in clearance_tiers:
            best_score = -math.inf
            tier_cand: Optional[Tuple[Point2D, float]] = None

            for r in radii:
                for ang in angles:
                    cx = round(sv.pos.x + r * math.cos(ang), 4)
                    cy = round(sv.pos.y + r * math.sin(ang), 4)
                    cand_pt = Point2D(cx, cy)
                    p_geom = Point(cx, cy)

                    if safe_board is not None and not safe_board.covers(p_geom):
                        continue
                    if avoid_bga and any(
                        bga.courtyard.covers(p_geom) for bga in board.bgas.values()
                    ):
                        continue

                    cand_poly = p_geom.buffer(stitch_spec.pad_mm / 2.0, quad_segs=10)
                    min_obs_d = math.inf
                    blocked = False
                    for lyr in sig_layers:
                        hits = obs_index.query_nearby(
                            lyr,
                            cand_poly,
                            req_clr + 0.05,
                            exclude_net_id=gnd_net_id,
                        )
                        for it, dist in hits:
                            if dist < req_clr - 1e-6:
                                blocked = True
                                break
                            if dist < min_obs_d:
                                min_obs_d = dist
                        if blocked:
                            break
                        # Also avoid overlapping another GND via/pad center-to-center
                        same_hits = obs_index.query_nearby(lyr, cand_poly, 0.05)
                        for it, dist in same_hits:
                            if it.kind in {"pad", "via"} and dist < min_clr:
                                blocked = True
                                break
                        if blocked:
                            break

                    if blocked:
                        continue

                    # Score: favor high clearance and proximity to ideal 0.80 mm radius
                    clr_cap = min(min_obs_d, 1.0)
                    score = clr_cap - 0.35 * abs(r - 0.80)
                    if score > best_score:
                        best_score = score
                        tier_cand = (cand_pt, r)

            if tier_cand is not None:
                cand_pt, cand_r = tier_cand
                best_via = Via(
                    net_id=gnd_net_id,
                    pos=cand_pt,
                    pad_mm=stitch_spec.pad_mm,
                    drill_mm=stitch_spec.drill_mm,
                    layers=("F.Cu", "B.Cu"),
                    role="stitching",
                )
                best_dist = cand_r
                break

        if best_via is not None:
            obs_index.add_via(best_via, layers=sig_layers)
            gnd_points.append(best_via.pos)
            report.stitching_vias.append(best_via)
            report.placements.append(
                StitchingPlacement(
                    signal_via=sv,
                    status="placed",
                    stitching_via=best_via,
                    distance_mm=round(best_dist, 4),
                    detail=(
                        f"Placed GND stitching via at ({best_via.pos.x:.2f}, {best_via.pos.y:.2f}), "
                        f"dist={best_dist:.2f} mm"
                    ),
                )
            )
        else:
            report.placements.append(
                StitchingPlacement(
                    signal_via=sv,
                    status="failed",
                    stitching_via=None,
                    distance_mm=math.inf,
                    detail=(
                        f"Could not place collision-free GND stitching via within "
                        f"{max_gnd_d:.2f} mm of ({sv.pos.x:.2f}, {sv.pos.y:.2f})"
                    ),
                )
            )

    return report
