"""Planar 1-trace/channel Min-Cost Max-Flow (MCMF) 4-layer 0.80mm BGA escape router."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

import networkx as nx

from ..config.schema import RouterConfig
from ..model.board import BGAInfo, BoardModel, Pad
from ..model.geometry import Point2D, TraceSegment, Via
from .bga_grid import BGAGridAnalysis, DogboneCandidate, analyze_bga_grid


@dataclass
class EscapedPin:
    """Single escaped BGA signal pin with its layer, exit port, segments, and optional dogbone via."""

    net_id: int
    net_name: str
    footprint_ref: str
    pad_number: str
    layer: str  # "F.Cu" (0 vias) | "B.Cu" (1 dogbone via)
    pad_pos: Point2D
    exit_pos: Point2D
    via: Optional[Via] = None
    segments: List[TraceSegment] = field(default_factory=list)


@dataclass
class EscapePlan:
    """Complete escape routing plan for one or more BGAs."""

    escaped_pins: Dict[Tuple[str, str], EscapedPin] = field(default_factory=dict)
    unrouted_pins: List[Tuple[str, str]] = field(default_factory=list)
    all_segments: List[TraceSegment] = field(default_factory=list)
    all_vias: List[Via] = field(default_factory=list)
    l1_count: int = 0
    l4_count: int = 0

    @property
    def success_rate(self) -> float:
        total = len(self.escaped_pins) + len(self.unrouted_pins)
        return 1.0 if total == 0 else len(self.escaped_pins) / total


def _chamfer_polyline(pts: Sequence[Point2D], chamfer_mm: float = 0.10) -> List[Point2D]:
    """Replace 90-degree interior corners with 45-degree mitered chamfers (>= 135 deg bends)."""
    if len(pts) <= 2:
        return list(pts)
    out: List[Point2D] = [pts[0]]
    for i in range(1, len(pts) - 1):
        p_prev, p_curr, p_next = pts[i - 1], pts[i], pts[i + 1]
        v1x, v1y = p_curr.x - p_prev.x, p_curr.y - p_prev.y
        v2x, v2y = p_next.x - p_curr.x, p_next.y - p_curr.y
        l1 = math.hypot(v1x, v1y)
        l2 = math.hypot(v2x, v2y)
        if l1 < 1e-6 or l2 < 1e-6:
            continue
        dot = (v1x * v2x + v1y * v2y) / (l1 * l2)
        # Collinear -> drop redundant midpoint
        if dot > 0.999:
            continue
        # Apply 45-deg chamfer on sharp turns (~90 deg)
        if dot < 0.35:
            c = min(chamfer_mm, 0.35 * l1, 0.35 * l2)
            p_a = Point2D(round(p_curr.x - (v1x / l1) * c, 6), round(p_curr.y - (v1y / l1) * c, 6))
            p_b = Point2D(round(p_curr.x + (v2x / l2) * c, 6), round(p_curr.y + (v2y / l2) * c, 6))
            out.append(p_a)
            out.append(p_b)
        else:
            out.append(p_curr)
    out.append(pts[-1])
    return out


def _polyline_to_segments(
    pts: Sequence[Point2D],
    net_id: int,
    layer: str,
    width_mm: float,
) -> List[TraceSegment]:
    segs: List[TraceSegment] = []
    for p0, p1 in zip(pts[:-1], pts[1:]):
        if p0.distance_to(p1) > 1e-5:
            segs.append(
                TraceSegment(
                    net_id=net_id,
                    layer=layer,
                    start=p0,
                    end=p1,
                    width_mm=width_mm,
                    is_neckdown=True,
                )
            )
    return segs


def _assign_dogbones(
    l4_pins: Sequence[Tuple[int, int]],
    analysis: BGAGridAnalysis,
    l1_pin_set: Set[Tuple[int, int]],
) -> Dict[Tuple[int, int], DogboneCandidate]:
    """Assign a unique, collision-free diagonal dogbone via cell to every L4 pin via MCMF."""
    if not l4_pins:
        return {}
    g = nx.DiGraph()
    src, snk = "SRC", "SNK"
    bga = analysis.bga
    cx, cy = bga.center.x, bga.center.y

    for rc in l4_pins:
        pin_node = ("P", rc)
        g.add_edge(src, pin_node, capacity=1, weight=0)
        for cand in analysis.dogbone_candidates.get(rc, []):
            if not cand.valid:
                continue
            via_node = ("V", cand.grid_via_rc)
            # Prefer outward quadrants & avoid crowding L1 pins
            outward = -int(round(10 * math.hypot(cand.via_pos.x - cx, cand.via_pos.y - cy)))
            adj_l1 = sum(
                1
                for dr in (-1, 1)
                for dc in (-1, 1)
                if ((cand.grid_via_rc[0] + dr) // 2, (cand.grid_via_rc[1] + dc) // 2) in l1_pin_set
            )
            weight = 1000 + outward + 40 * adj_l1
            g.add_edge(pin_node, via_node, capacity=1, weight=weight)
            if not g.has_edge(via_node, snk):
                g.add_edge(via_node, snk, capacity=1, weight=0)

    flow = nx.max_flow_min_cost(g, src, snk)
    assigned: Dict[Tuple[int, int], DogboneCandidate] = {}
    for rc in l4_pins:
        pin_node = ("P", rc)
        fmap = flow.get(pin_node, {})
        for vnode, fval in fmap.items():
            if fval > 0 and isinstance(vnode, tuple) and vnode[0] == "V":
                vrc = vnode[1]
                cand = next(c for c in analysis.dogbone_candidates[rc] if c.grid_via_rc == vrc)
                assigned[rc] = cand
                break
    return assigned


def _solve_layer_mcmf(
    start_nodes: Dict[Tuple[int, int], Tuple[int, int]],
    blocked_nodes: Set[Tuple[int, int]],
    r_min: int,
    r_max: int,
    c_min: int,
    c_max: int,
    *,
    allow_start_diagonals: bool = True,
    preferred_side_vec: Optional[Tuple[float, float]] = None,
) -> Dict[Tuple[int, int], List[Tuple[int, int]]]:
    """Solve node-disjoint planar escape on the half-pitch lattice using MCMF.

    Parameters
    ----------
    start_nodes:
        Mapping ``pin_key -> (gr, gc)`` start coordinate on the half-pitch grid.
    blocked_nodes:
        Half-pitch coordinates occupied by other pads/vias that cannot be traversed.
    r_min..c_max:
        Inclusive lattice bounds; perimeter cells are exit ports connected to SINK.

    Returns mapping ``pin_key -> list of (gr, gc)`` grid coordinates from start to perimeter.
    """
    if not start_nodes:
        return {}

    g = nx.DiGraph()
    src, snk = "SRC", "SNK"
    start_coords = set(start_nodes.values())
    coord_to_pin = {v: k for k, v in start_nodes.items()}

    def _in(rc: Tuple[int, int]) -> Tuple[str, int, int]:
        return ("IN", rc[0], rc[1])

    def _out(rc: Tuple[int, int]) -> Tuple[str, int, int]:
        return ("OUT", rc[0], rc[1])

    # Node-splitting (capacity=1) enforces strictly 1 trace per 0.80mm channel & zero crossings
    mid_r = 0.5 * (r_min + r_max)
    mid_c = 0.5 * (c_min + c_max)
    for r in range(r_min, r_max + 1):
        for c in range(c_min, c_max + 1):
            rc = (r, c)
            if rc in blocked_nodes and rc not in start_coords:
                continue
            g.add_edge(_in(rc), _out(rc), capacity=1, weight=0)

            is_perimeter = r in (r_min, r_max) or c in (c_min, c_max)
            if is_perimeter:
                side_bias = 0
                if preferred_side_vec is not None:
                    # Gentle tie-breaker toward facing peer without forcing long interior detours
                    dr = r - mid_r
                    dc = c - mid_c
                    norm = math.hypot(dr, dc) or 1.0
                    align = (dc * preferred_side_vec[0] + dr * preferred_side_vec[1]) / norm
                    side_bias = int(round((1.0 - align) * 4.0))
                # Strongly prefer full-pitch (0.80mm-separated, even along edge) exit ports
                # so adjacent escaped traces leave the BGA collar with >= 0.80mm pitch!
                on_h_edge = r in (r_min, r_max)
                on_v_edge = c in (c_min, c_max)
                is_even_port = (on_h_edge and (c % 2 == 0)) or (on_v_edge and (r % 2 == 0))
                half_pitch_pen = 0 if is_even_port else 18
                g.add_edge(_out(rc), snk, capacity=1, weight=10 + side_bias + half_pitch_pen)

    # Connect SRC -> start pins
    for pin_key, s_rc in start_nodes.items():
        g.add_edge(src, _in(s_rc), capacity=1, weight=0)

    # Add edges:
    # - Orthogonal channel moves everywhere (keeps >= 0.40mm center distance from balls/vias!)
    # - Diagonal exit allowed ONLY on the first hop leaving a ball/via center to an open diagonal cell
    for r in range(r_min, r_max + 1):
        for c in range(c_min, c_max + 1):
            rc = (r, c)
            if rc in blocked_nodes and rc not in start_coords:
                continue
            u_out = _out(rc)
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                if not (r_min <= nr <= r_max and c_min <= nc <= c_max):
                    continue
                nrc = (nr, nc)
                if nrc in blocked_nodes or nrc in start_coords:
                    continue
                g.add_edge(u_out, _in(nrc), capacity=1, weight=20)

            if allow_start_diagonals and rc in start_coords:
                for dr, dc in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
                    nr, nc = r + dr, c + dc
                    if not (r_min <= nr <= r_max and c_min <= nc <= c_max):
                        continue
                    nrc = (nr, nc)
                    if nrc in blocked_nodes or nrc in start_coords:
                        continue
                    g.add_edge(u_out, _in(nrc), capacity=1, weight=28)

    flow = nx.max_flow_min_cost(g, src, snk)

    # Trace each unit flow from start_coords to snk
    paths: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
    for s_rc, pin_key in coord_to_pin.items():
        if flow.get(src, {}).get(_in(s_rc), 0) <= 0:
            continue
        path: List[Tuple[int, int]] = [s_rc]
        curr = s_rc
        visited = {curr}
        for _ in range((r_max - r_min + 2) * (c_max - c_min + 2)):
            out_flows = flow.get(_out(curr), {})
            if out_flows.get(snk, 0) > 0:
                paths[pin_key] = path
                break
            nxt: Optional[Tuple[int, int]] = None
            for target_node, fval in out_flows.items():
                if fval > 0 and isinstance(target_node, tuple) and target_node[0] == "IN":
                    cand_rc = (target_node[1], target_node[2])
                    if cand_rc not in visited:
                        nxt = cand_rc
                        break
            if nxt is None:
                break
            path.append(nxt)
            visited.add(nxt)
            curr = nxt
    return paths


def escape_bga(
    board: BoardModel,
    bga_ref: str,
    config: Optional[RouterConfig] = None,
    *,
    target_net_ids: Optional[Set[int]] = None,
    preferred_side_vec: Optional[Tuple[float, float]] = None,
) -> EscapePlan:
    """Escape all DDR signal pins of a 0.80mm BGA on 4 layers (L1 direct + L4 dogbone).

    Guarantees:
      - Strictly 1 trace per 0.80 mm BGA ball/via channel on both ``F.Cu`` and ``B.Cu``.
      - ``0`` vias for L1-escaped outer pins; ``1`` dogbone via (`0.20/0.40 mm`) for L4 pins.
      - Zero trace-to-trace crossings and ``>= 0.15 mm`` pad/via clearance on 0.80 mm pitch.
      - 45-degree chamfered turns (all interior angles ``>= 135 deg``).
    """
    cfg = config if config is not None else RouterConfig()
    bga = board.bgas[bga_ref]
    analysis = analyze_bga_grid(bga, cfg)
    ddr_ids = target_net_ids if target_net_ids is not None else board.ddr_groups.all_ddr_net_ids

    signal_rcs: List[Tuple[int, int]] = [
        rc for rc, pad in sorted(bga.ball_grid.items()) if pad.net_id in ddr_ids
    ]
    if not signal_rcs:
        return EscapePlan()

    # Initial layer partition: outer rings (0, 1) and center-alley-adjacent -> L1; inner rings -> L4
    l1_pins: Set[Tuple[int, int]] = set()
    l4_pins: Set[Tuple[int, int]] = set()
    net_to_rc: Dict[int, Tuple[int, int]] = {bga.ball_grid[rc].net_id: rc for rc in signal_rcs}
    for rc in signal_rcs:
        depth = analysis.ring_depth.get(rc, 0)
        if depth <= 1 or rc in analysis.center_alley_adjacent:
            l1_pins.add(rc)
        else:
            l4_pins.add(rc)

    def _sync_diff_pair_layers() -> None:
        """Keep differential pair partners (CK_P/N, DQS_P/N) on the same escape layer."""
        for rc in list(l4_pins):
            spec = board.ddr_groups.get(bga.ball_grid[rc].net_id)
            if spec.diff_partner_net_id is not None and spec.diff_partner_net_id in net_to_rc:
                prc = net_to_rc[spec.diff_partner_net_id]
                if prc in l1_pins:
                    l1_pins.remove(prc)
                    l4_pins.add(prc)

    _sync_diff_pair_layers()

    # Half-pitch grid bounds with 1 half-step (0.40mm) outer escape collar right at BGA edge
    # (keeps neckdown length compact <= 2.5mm/BGA while maintaining >= 0.16mm outer ball clearance)
    r_min, r_max = -1, 2 * (bga.num_rows - 1) + 1
    c_min, c_max = -1, 2 * (bga.num_cols - 1) + 1
    all_ball_half = {(2 * r, 2 * c) for (r, c) in bga.ball_grid.keys()}

    l1_paths: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
    l4_paths: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
    dogbones: Dict[Tuple[int, int], DogboneCandidate] = {}

    # Iterative promotion: any pin unable to escape on L1 promotes to L4 (with dogbone via)
    for _round in range(4):
        _sync_diff_pair_layers()
        dogbones = _assign_dogbones(sorted(l4_pins), analysis, l1_pins)
        dogbone_half = {cand.grid_via_rc for cand in dogbones.values()}

        # Pre-assign outer-ring adjacent differential pairs (CK_P/N, DQS_P/N) on L1 so both
        # legs exit side-by-side on the SAME BGA face with no SE trace squeezed between them.
        fixed_l1_paths: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
        fixed_l1_cells: Set[Tuple[int, int]] = set()
        seen_dp: Set[Tuple[int, int]] = set()
        for rc in sorted(l1_pins):
            if rc in seen_dp:
                continue
            spec = board.ddr_groups.get(bga.ball_grid[rc].net_id)
            if spec.diff_partner_net_id is None or spec.diff_partner_net_id not in net_to_rc:
                continue
            prc = net_to_rc[spec.diff_partner_net_id]
            if prc not in l1_pins:
                continue
            seen_dp.add(rc)
            seen_dp.add(prc)
            r1, c1 = rc
            r2, c2 = prc
            # Check if both balls share an outer BGA face and are adjacent
            face_step: Optional[Tuple[int, int]] = None
            if c1 == c2 == bga.num_cols - 1 and abs(r1 - r2) == 1:
                face_step = (0, 1)
            elif c1 == c2 == 0 and abs(r1 - r2) == 1:
                face_step = (0, -1)
            elif r1 == r2 == 0 and abs(c1 - c2) == 1:
                face_step = (-1, 0)
            elif r1 == r2 == bga.num_rows - 1 and abs(c1 - c2) == 1:
                face_step = (1, 0)
            if face_step is not None:
                e1 = (2 * r1 + face_step[0], 2 * c1 + face_step[1])
                e2 = (2 * r2 + face_step[0], 2 * c2 + face_step[1])
                mid_e = ((e1[0] + e2[0]) // 2, (e1[1] + e2[1]) // 2)
                if e1 not in dogbone_half and e2 not in dogbone_half:
                    fixed_l1_paths[rc] = [(2 * r1, 2 * c1), e1]
                    fixed_l1_paths[prc] = [(2 * r2, 2 * c2), e2]
                    fixed_l1_cells.update({e1, e2, mid_e})

        # L1 blocks all balls + all dogbone via locations + reserved diff-pair exit cells
        l1_blocked = all_ball_half | dogbone_half | fixed_l1_cells
        l1_starts = {
            rc: (2 * rc[0], 2 * rc[1]) for rc in sorted(l1_pins) if rc not in fixed_l1_paths
        }
        l1_paths = dict(fixed_l1_paths)
        l1_paths.update(
            _solve_layer_mcmf(
                l1_starts,
                l1_blocked,
                r_min,
                r_max,
                c_min,
                c_max,
                allow_start_diagonals=True,
                preferred_side_vec=preferred_side_vec,
            )
        )

        failed_l1 = [rc for rc in l1_pins if rc not in l1_paths]
        if not failed_l1:
            break
        # Promote unescaped L1 pins to L4 if they have a valid dogbone candidate
        promoted_any = False
        for rc in failed_l1:
            if any(c.valid for c in analysis.dogbone_candidates.get(rc, [])):
                l1_pins.remove(rc)
                l4_pins.add(rc)
                promoted_any = True
        _sync_diff_pair_layers()
        if not promoted_any:
            break

    # Final dogbone & L4 MCMF pass
    dogbones = _assign_dogbones(sorted(l4_pins), analysis, l1_pins)
    dogbone_half = {cand.grid_via_rc for cand in dogbones.values()}
    l4_starts = {rc: dogbones[rc].grid_via_rc for rc in sorted(dogbones.keys())}
    l4_paths = _solve_layer_mcmf(
        l4_starts,
        dogbone_half,
        r_min,
        r_max,
        c_min,
        c_max,
        allow_start_diagonals=True,
        preferred_side_vec=preferred_side_vec,
    )

    # Convert grid paths into exact world coordinates, chamfered TraceSegments, and Vias
    half_p = 0.5 * bga.pitch_mm
    min_x, min_y = bga.bbox[0], bga.bbox[1]
    neck_w = cfg.impedance.neckdown.width_mm
    via_pad = cfg.via_rules.signal_via.pad_mm
    via_drill = cfg.via_rules.signal_via.drill_mm

    def _to_world(grc: Tuple[int, int]) -> Point2D:
        return Point2D(round(min_x + grc[1] * half_p, 6), round(min_y + grc[0] * half_p, 6))

    plan = EscapePlan()
    for rc in signal_rcs:
        pad = bga.ball_grid[rc]
        key = (bga_ref, pad.number)
        if rc in l1_paths:
            raw_pts = [_to_world(grc) for grc in l1_paths[rc]]
            raw_pts[0] = pad.pos
            pts = _chamfer_polyline(raw_pts, chamfer_mm=0.10)
            segs = _polyline_to_segments(pts, pad.net_id, "F.Cu", neck_w)
            ep = EscapedPin(
                net_id=pad.net_id,
                net_name=pad.net_name,
                footprint_ref=bga_ref,
                pad_number=pad.number,
                layer="F.Cu",
                pad_pos=pad.pos,
                exit_pos=pts[-1],
                via=None,
                segments=segs,
            )
            plan.escaped_pins[key] = ep
            plan.all_segments.extend(segs)
            plan.l1_count += 1
        elif rc in l4_paths and rc in dogbones:
            cand = dogbones[rc]
            via = Via(
                net_id=pad.net_id,
                pos=cand.via_pos,
                pad_mm=via_pad,
                drill_mm=via_drill,
                layers=("F.Cu", "B.Cu"),
                role="dogbone",
            )
            # L1 dogbone stub from BGA ball -> dogbone via
            stub_segs = _polyline_to_segments([pad.pos, cand.via_pos], pad.net_id, "F.Cu", neck_w)
            # L4 escape segments from dogbone via -> collar perimeter
            raw_l4 = [_to_world(grc) for grc in l4_paths[rc]]
            raw_l4[0] = cand.via_pos
            pts_l4 = _chamfer_polyline(raw_l4, chamfer_mm=0.10)
            l4_segs = _polyline_to_segments(pts_l4, pad.net_id, "B.Cu", neck_w)
            ep = EscapedPin(
                net_id=pad.net_id,
                net_name=pad.net_name,
                footprint_ref=bga_ref,
                pad_number=pad.number,
                layer="B.Cu",
                pad_pos=pad.pos,
                exit_pos=pts_l4[-1],
                via=via,
                segments=stub_segs + l4_segs,
            )
            plan.escaped_pins[key] = ep
            plan.all_segments.extend(stub_segs)
            plan.all_segments.extend(l4_segs)
            plan.all_vias.append(via)
            plan.l4_count += 1
        else:
            plan.unrouted_pins.append(key)

    return plan


def escape_all_bgas(
    board: BoardModel,
    config: Optional[RouterConfig] = None,
    *,
    target_net_ids: Optional[Set[int]] = None,
) -> EscapePlan:
    """Escape DDR signal pins across every BGA (SoC + DRAMs) in the board."""
    cfg = config if config is not None else RouterConfig()
    src_ref = cfg.topology.addr_cmd_ctrl_clock.source_ref
    dram_refs = [r for r in cfg.topology.addr_cmd_ctrl_clock.dram_order if r in board.bgas]

    combined = EscapePlan()
    for ref, bga in sorted(board.bgas.items()):
        # Compute preferred exit direction toward facing peer(s)
        pref: Optional[Tuple[float, float]] = None
        if ref == src_ref and dram_refs:
            tx = sum(board.bgas[r].center.x for r in dram_refs) / len(dram_refs)
            ty = sum(board.bgas[r].center.y for r in dram_refs) / len(dram_refs)
            dx, dy = tx - bga.center.x, ty - bga.center.y
            norm = math.hypot(dx, dy) or 1.0
            pref = (dx / norm, dy / norm)
        elif ref in dram_refs and src_ref in board.bgas:
            dx = board.bgas[src_ref].center.x - bga.center.x
            dy = board.bgas[src_ref].center.y - bga.center.y
            norm = math.hypot(dx, dy) or 1.0
            pref = (dx / norm, dy / norm)

        sub = escape_bga(
            board,
            ref,
            cfg,
            target_net_ids=target_net_ids,
            preferred_side_vec=pref,
        )
        combined.escaped_pins.update(sub.escaped_pins)
        combined.unrouted_pins.extend(sub.unrouted_pins)
        combined.all_segments.extend(sub.all_segments)
        combined.all_vias.extend(sub.all_vias)
        combined.l1_count += sub.l1_count
        combined.l4_count += sub.l4_count

    return combined
