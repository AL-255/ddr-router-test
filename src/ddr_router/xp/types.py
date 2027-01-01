"""Frozen interface contract for the XP-grade DDR routing engine.

All five parallel XP engine modules build strictly against these
dataclasses and geometry helpers:
  1. ``ordered_escape.py``     -> ``EscapePortal``, ``OrderedEscapeResult``
  2. ``sketch_planner.py``     -> ``BundleMember``, ``AccordionBay``, ``SketchCorridor``, ``SketchPlan``
  3. ``bus_untangler.py``      -> ``ViaMatrixEntry``, ``ViaMatrixPlan``, ``UntangledBundle``
  4. ``hug_contour_router.py`` -> ``RibbonPath``, ``RibbonSolution``
  5. ``accordion_tuner.py``    -> ``AccordionNetReport``, ``AccordionTuningResult``
  6. ``pipeline_v2.py``        -> ``XPConfig`` orchestrating stages 1-5 -> ``RoutingSolution``
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

from ..config.schema import RouterConfig
from ..model.geometry import Point2D, TraceSegment, Via

TopologyMode = Literal["fly_by", "t_topology", "daisy_chain", "star", "multidrop"]
PortalDirection = Literal["NORTH", "SOUTH", "EAST", "WEST", "NE", "NW", "SE", "SW"]
BundleKind = Literal[
    "BYTE0",
    "BYTE1",
    "BYTE2",
    "BYTE3",
    "BYTE4",
    "BYTE5",
    "BYTE6",
    "BYTE7",
    "ACC",
    "CK",
    "RST",
]
UntangleStrategy = Literal["planar_direct", "yan_wong_detour", "via_matrix_2layer", "hybrid"]
BayAxis = Literal["H", "V", "DIAG45", "DIAG135"]


@dataclass
class XPConfig:
    """Stackup-aware electrical, spacing, via, and bend-angle rules for XP routing."""

    stackup_preset: str = "JLC04161H-3313"
    pair_guides: dict[int, list[tuple[float, float, float, float, str | None, int]]] = field(default_factory=dict)
    topology_mode: TopologyMode = "fly_by"

    # Controlled-impedance widths & coupled diff-pair geometry (open board, >= 90% wirelength)
    se_width_mm: float = 0.140
    diff_width_mm: float = 0.120
    diff_gap_mm: float = 0.180

    # Local BGA / pad-collar neckdown widths (strictly inside courtyard/pad collars!)
    u1_neck_width_mm: float = 0.100
    dram_neck_width_mm: float = 0.090
    min_clearance_mm: float = 0.090

    # Crosstalk kW edge-to-edge clearances (3W = 2*W, 4W = 3*W, 5W = 4*W)
    intra_group_gap_mm: float = 0.280
    inter_group_gap_mm: float = 0.420
    clock_gap_mm: float = 0.560

    # Via geometry & discipline (JLCPCB 4-layer 0.40/0.20mm standard micro-via)
    via_pad_mm: float = 0.40
    via_drill_mm: float = 0.20
    min_via_hole_clearance_mm: float = 0.20
    min_via_pitch_mm: float = 0.52  # >= via_pad + min_clearance + margin
    max_vias_byte_lane: int = 2
    max_vias_acc: int = 4
    max_vias_ck: int = 2
    stitching_max_dist_mm: float = 1.50

    # In-corridor 45-deg mitered dynamic accordion tuning targets
    accordion_min_gap_mm: float = 0.280
    accordion_pref_gap_mm: float = 0.360
    accordion_ck_gap_mm: float = 0.560
    accordion_tol_mm: float = 0.10
    sk1_limit_ps: float = 2.0
    sk2_limit_ps: float = 10.0
    sk3_limit_ps: float = 10.0
    sk9_limit_mm: float = 0.50

    # Bend purity: strictly obtuse 45-deg bends (>= 135 deg); ZERO 90-deg or acute corners!
    min_bend_angle_deg: float = 135.0

    @classmethod
    def from_router_config(cls, cfg: RouterConfig) -> "XPConfig":
        """Derive an ``XPConfig`` directly from a canonical ``RouterConfig``."""
        se_w = cfg.se_width("F.Cu")
        diff_w = cfg.diff_width("F.Cu")
        diff_g = cfg.diff_gap("F.Cu")
        kw_intra = max(1.0, cfg.spacing_rules.intra_group_kw)
        kw_inter = max(kw_intra, cfg.spacing_rules.inter_group_kw)
        kw_ck = max(kw_inter, cfg.spacing_rules.ck_to_other_kw)
        intra_gap = max(cfg.manufacturing.min_clearance_mm, (kw_intra - 1.0) * se_w)
        inter_gap = max(intra_gap, (kw_inter - 1.0) * se_w)
        ck_gap = max(inter_gap, (kw_ck - 1.0) * se_w)
        v_pad = cfg.via_rules.signal_via.pad_mm
        v_drill = cfg.via_rules.signal_via.drill_mm
        return cls(
            stackup_preset=cfg.stackup.preset,
            topology_mode=cfg.topology.addr_cmd_ctrl_clock.mode,
            se_width_mm=round(se_w, 4),
            diff_width_mm=round(diff_w, 4),
            diff_gap_mm=round(diff_g, 4),
            u1_neck_width_mm=min(round(se_w, 4), max(cfg.manufacturing.min_trace_width_mm, 0.100)),
            dram_neck_width_mm=min(round(se_w, 4), max(cfg.manufacturing.min_trace_width_mm, 0.090)),
            min_clearance_mm=cfg.manufacturing.min_clearance_mm,
            intra_group_gap_mm=round(intra_gap, 4),
            inter_group_gap_mm=round(inter_gap, 4),
            clock_gap_mm=round(ck_gap, 4),
            via_pad_mm=v_pad,
            via_drill_mm=v_drill,
            min_via_hole_clearance_mm=0.20,
            min_via_pitch_mm=round(max(v_pad + cfg.manufacturing.min_clearance_mm + 0.03, v_drill + 0.25), 4),
            max_vias_byte_lane=int(cfg.via_rules.max_vias_per_net.get("DDR_DQ", 2)),
            max_vias_acc=int(cfg.via_rules.max_vias_per_net.get("DDR_ACC", 4)),
            max_vias_ck=int(cfg.via_rules.max_vias_per_net.get("DDR_CK", 2)),
            stitching_max_dist_mm=cfg.via_rules.return_path.max_gnd_via_distance_mm,
            accordion_min_gap_mm=round(intra_gap, 4),
            accordion_pref_gap_mm=round(max(intra_gap, 2.5 * se_w), 4),
            accordion_ck_gap_mm=round(ck_gap, 4),
            sk1_limit_ps=cfg.skew_budgets.intra_pair_diff_ps,
            sk2_limit_ps=cfg.skew_budgets.dq_to_dqs_ps,
            sk3_limit_ps=cfg.skew_budgets.acc_to_ck_ps,
            sk9_limit_mm=cfg.topology.addr_cmd_ctrl_clock.max_branch_mismatch_mm,
        )


# ---------------------------------------------------------------------------
# Stage 1: Target-Aware Ordered Escape Routing (OER) & Joint DQ Pin-Swap
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EscapePortal:
    """One escaped BGA pin emerging cleanly at the BGA courtyard edge."""

    net_id: int
    net_name: str
    bga_ref: str
    pad_number: str
    pad_pos: Point2D
    exit_pos: Point2D
    layer: str  # "F.Cu" | "B.Cu"
    direction: PortalDirection
    order_index: int
    width_mm: float
    is_diff: bool = False
    diff_role: Optional[Literal["P", "N"]] = None
    diff_partner_net_id: Optional[int] = None
    group_kind: BundleKind = "ACC"
    escape_segments: Tuple[TraceSegment, ...] = ()
    escape_vias: Tuple[Via, ...] = ()
    secondary_exit_pos: Optional[Point2D] = None
    secondary_layer: Optional[str] = None


@dataclass
class OrderedEscapeResult:
    """Complete output of Stage 1 target-aware ordered BGA escape + DQ pin-swap."""

    portals: Dict[Tuple[str, str], EscapePortal]  # (bga_ref, pad_number) -> EscapePortal
    portals_by_net: Dict[int, List[EscapePortal]]
    segments: List[TraceSegment]
    vias: List[Via]
    unrouted_pins: List[Tuple[str, str]] = field(default_factory=list)
    pin_swaps: Dict[Tuple[str, str], Tuple[int, str]] = field(default_factory=dict)
    inversions_before: int = 0
    inversions_after: int = 0
    diff_pair_via_parity_ok: bool = True
    diagnostics: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Stage 2: CDT Free-Space Graph & Multi-Topology Sketch/Trunk Corridor Plan
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BundleMember:
    """Atomic single-ended trace or coupled differential pair inside a routing bundle."""

    member_id: str
    is_diff: bool
    net_ids: Tuple[int, ...]  # (nid,) for SE; (p_nid, n_nid) for diff
    net_names: Tuple[str, ...]
    width_mm: float
    diff_gap_mm: float = 0.0
    outer_clearance_mm: float = 0.280  # 3W / 4W / 5W E2E clearance to neighbors
    group_kind: BundleKind = "ACC"

    @property
    def footprint_width_mm(self) -> float:
        """Total copper width occupied by this member (1 SE trace or coupled P+N pair)."""
        if self.is_diff:
            return 2.0 * self.width_mm + self.diff_gap_mm
        return self.width_mm


@dataclass(frozen=True)
class AccordionBay:
    """Reserved open-board slack bay inside a trunk corridor for 45-deg accordions."""

    bay_id: str
    corridor_id: str
    layer: str
    bounds: Tuple[float, float, float, float]  # (xmin, ymin, xmax, ymax)
    axis: BayAxis
    available_depth_mm: float
    available_length_mm: float
    max_extra_length_mm: float


@dataclass
class SketchCorridor:
    """One non-overlapping multi-net trunk corridor planned on the CDT free-space graph."""

    corridor_id: str
    group_kind: BundleKind
    topology_mode: str
    layer: str
    centerline: Tuple[Point2D, ...]
    members: Tuple[BundleMember, ...]
    required_width_mm: float
    available_width_mm: float
    slack_mm: float
    oversubscribed: bool
    polygon_xy: Tuple[Tuple[float, float], ...] = ()
    accordion_bays: Tuple[AccordionBay, ...] = ()
    branch_role: str = "trunk"  # trunk | u2_branch | u3_branch | vtt_tail | spoke | spine | drop_tap
    junction_point: Optional[Point2D] = None


@dataclass
class SketchPlan:
    """Complete multi-topology corridor & CDT free-space plan for the board."""

    topology_mode: str
    stackup_preset: str
    corridors: List[SketchCorridor]
    cdt_triangle_count: int = 0
    cdt_free_edges: int = 0
    warnings: List[str] = field(default_factory=list)
    diagnostics: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Stage 3: Planar 2-Layer Via-Matrix Permutation & Yan-Wong River Untangling
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ViaMatrixEntry:
    """One SE signal or coupled diff-pair transition inside a structured 2-layer via matrix."""

    member_id: str
    net_ids: Tuple[int, ...]
    src_pos: Point2D
    dst_pos: Point2D
    via_positions: Tuple[Point2D, ...]  # 1 pos for SE; 2 symmetric paired positions for diff
    src_layer: str
    dst_layer: str
    is_diff: bool = False
    vias: Tuple[Via, ...] = ()
    stitching_vias: Tuple[Via, ...] = ()


@dataclass
class ViaMatrixPlan:
    """Structured 45-deg staggered 2-layer via permutation matrix (zero measles vias!)."""

    bundle_id: str
    origin: Point2D
    bounds: Tuple[float, float, float, float]
    entries: List[ViaMatrixEntry]
    segments: List[TraceSegment]
    vias: List[Via]
    stitching_vias: List[Via] = field(default_factory=list)
    crossings_before: int = 0
    crossings_after: int = 0
    max_vias_per_net: int = 0


@dataclass
class UntangledBundle:
    """Result of untangling source portal order ``src_order`` into target order ``dst_order``."""

    bundle_id: str
    group_kind: BundleKind
    src_order: Tuple[str, ...]
    dst_order: Tuple[str, ...]
    strategy: UntangleStrategy
    via_matrix: Optional[ViaMatrixPlan] = None
    detour_segments: List[TraceSegment] = field(default_factory=list)
    vias: List[Via] = field(default_factory=list)
    stitching_vias: List[Via] = field(default_factory=list)
    exit_portals: Dict[str, Tuple[Point2D, ...]] = field(default_factory=dict)
    exit_layer: str = "F.Cu"
    crossings_remaining: int = 0
    diagnostics: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Stage 4: SURF Rubber-Band Sketch & Concentric 45-deg Hug-Contour Ribbons
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RibbonPath:
    """One SE trace or coupled diff-pair expanded inside a concentric 45-deg ribbon."""

    member_id: str
    net_ids: Tuple[int, ...]
    is_diff: bool
    layer: str
    polylines: Tuple[Tuple[Point2D, ...], ...]  # (pts,) for SE; (p_pts, n_pts) for diff
    segments: Tuple[TraceSegment, ...]
    width_mm: float
    diff_gap_mm: float = 0.0
    min_clearance_achieved_mm: float = 0.280
    length_mm: Tuple[float, ...] = ()
    corridor_id: str = ""


@dataclass
class RibbonSolution:
    """Complete concentric 45-deg mitered ribbon expansion + fan-in/fan-out transitions."""

    corridor_id: str
    layer: str
    taut_centerline: Tuple[Point2D, ...]
    ribbons: List[RibbonPath]
    fan_in_segments: List[TraceSegment] = field(default_factory=list)
    fan_out_segments: List[TraceSegment] = field(default_factory=list)
    vias: List[Via] = field(default_factory=list)
    min_clearance_achieved_mm: float = 0.280
    obtuse_bend_pct: float = 100.0
    right_angle_count: int = 0
    diagnostics: Dict[str, Any] = field(default_factory=dict)

    @property
    def all_segments(self) -> List[TraceSegment]:
        out: List[TraceSegment] = list(self.fan_in_segments)
        for r in self.ribbons:
            out.extend(r.segments)
        out.extend(self.fan_out_segments)
        return out


# ---------------------------------------------------------------------------
# Stage 5: In-Corridor 45-deg Mitered Dynamic Accordions & Diff Phase Tuning
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AccordionNetReport:
    """Per-net flight-time, accordion geometry, and bend-purity summary."""

    net_id: int
    net_name: str
    before_length_mm: float
    after_length_mm: float
    target_length_mm: float
    added_length_mm: float
    before_delay_ps: float
    after_delay_ps: float
    target_delay_ps: float
    residual_skew_ps: float
    cycle_count: int = 0
    amplitude_mm: float = 0.0
    phase_bumps_inserted: int = 0
    min_self_gap_mm: float = 0.280
    right_angle_count: int = 0


@dataclass
class AccordionTuningResult:
    """Complete output of Stage 5 dynamic 45-deg accordion & coupled phase tuning."""

    segments: List[TraceSegment]
    vias: List[Via]
    net_reports: Dict[int, AccordionNetReport] = field(default_factory=dict)
    sk1_max_ps: float = 0.0
    sk2_max_ps: float = 0.0
    sk3_max_ps: float = 0.0
    sk4_min_margin_ps: float = 0.0
    sk9_max_mm: float = 0.0
    all_skews_passed: bool = False
    right_angle_count: int = 0
    diagnostics: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Shared Geometry & Bend-Purity Helpers (identical metric across all 5 modules)
# ---------------------------------------------------------------------------


def polyline_length_mm(pts: Sequence[Point2D]) -> float:
    """Total Euclidean length of a polyline in millimeters."""
    if len(pts) < 2:
        return 0.0
    return sum(pts[i].distance_to(pts[i + 1]) for i in range(len(pts) - 1))


def polyline_to_segments(
    net_id: int,
    layer: str,
    pts: Sequence[Point2D],
    width_mm: float,
    *,
    min_seg_len_mm: float = 1e-4,
) -> List[TraceSegment]:
    """Convert a polyline into deduplicated ``TraceSegment`` objects."""
    segs: List[TraceSegment] = []
    if len(pts) < 2:
        return segs
    prev = pts[0]
    for cur in pts[1:]:
        if prev.distance_to(cur) > min_seg_len_mm:
            segs.append(TraceSegment(net_id, layer, prev, cur, width_mm))
            prev = cur
    return segs


def bend_angle_deg(a: Point2D, b: Point2D, c: Point2D) -> float:
    """Interior angle in degrees at vertex ``b`` between segments ``b->a`` and ``b->c``.

    - ``180.0`` = straight colinear continuation
    - ``135.0`` = crisp 45-deg octilinear obtuse bend (PREFERRED!)
    - ``90.0``  = forbidden right-angle corner
    - ``< 90.0`` = forbidden acute corner
    """
    v1x, v1y = a.x - b.x, a.y - b.y
    v2x, v2y = c.x - b.x, c.y - b.y
    l1 = math.hypot(v1x, v1y)
    l2 = math.hypot(v2x, v2y)
    if l1 <= 1e-9 or l2 <= 1e-9:
        return 180.0
    cos_a = max(-1.0, min(1.0, (v1x * v2x + v1y * v2y) / (l1 * l2)))
    return math.degrees(math.acos(cos_a))


def count_non_obtuse_bends(
    segments: Sequence[TraceSegment],
    *,
    min_angle_deg: float = 130.0,
    snap_tol_mm: float = 0.005,
) -> Tuple[int, int]:
    """Count ``(non_obtuse_bends, total_bends)`` across all degree-2 vertices of ``segments``.

    T-junctions (degree >= 3) are excluded from the bend check since intentional
    branch taps naturally join trunks at 90 deg or 45 deg.
    """
    adj: Dict[Tuple[int, str, int, int], List[Point2D]] = {}
    scale = 1.0 / max(snap_tol_mm, 1e-4)

    def _key(nid: int, layer: str, pt: Point2D) -> Tuple[int, str, int, int]:
        return (nid, layer, int(round(pt.x * scale)), int(round(pt.y * scale)))

    centers: Dict[Tuple[int, str, int, int], Point2D] = {}
    for seg in segments:
        if seg.length_mm <= 1e-4:
            continue
        ka = _key(seg.net_id, seg.layer, seg.start)
        kb = _key(seg.net_id, seg.layer, seg.end)
        if ka == kb:
            continue
        centers.setdefault(ka, seg.start)
        centers.setdefault(kb, seg.end)
        adj.setdefault(ka, []).append(seg.end)
        adj.setdefault(kb, []).append(seg.start)

    total = 0
    bad = 0
    for k, nbrs in adj.items():
        if len(nbrs) != 2:
            continue
        ang = bend_angle_deg(nbrs[0], centers[k], nbrs[1])
        if ang < 179.0:
            total += 1
            if ang < min_angle_deg:
                bad += 1
    return bad, total
