"""Frozen data contracts and schema helpers for the DDR PCB evaluation engine."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

TaskName = Literal["zynq7020", "kintex7"]
TopologyMode = Literal["fly_by", "t_topology", "daisy_chain", "star", "multidrop"]
StackupPreset = Literal[
    "JLC02161H-2L",
    "JLC04161H-3313",
    "JLC04161H-7628",
    "JLC06161H-3313",
    "JLC08161H-3313",
    "custom",
]
ObjectiveDirection = Literal["max", "min"]

# Canonical multi-objective Pareto set evaluated per task across boards.
DEFAULT_PARETO_OBJECTIVES: Tuple[Tuple[str, ObjectiveDirection], ...] = (
    ("placement_density_score_100", "max"),
    ("routing_density_score_100", "max"),
    ("routing_quality_score_100", "max"),
    ("em_si_score_100", "max"),
    ("em_worst_victim_multi_next_pct", "min"),
    ("total_hs_vias", "min"),
    ("sk1_worst_diff_pair_ps", "min"),
)


@dataclass(frozen=True)
class BoardSpec:
    """Catalog specification for a single routed DDR3/DDR3L KiCad PCB."""

    board_id: str
    task: TaskName
    tier: str
    topology: TopologyMode
    stackup: StackupPreset
    pcb_path: str
    pro_path: Optional[str]
    readonly: bool = False
    notes: str = ""

    @property
    def pcb_file(self) -> Path:
        return Path(self.pcb_path)

    @property
    def pro_file(self) -> Optional[Path]:
        return Path(self.pro_path) if self.pro_path else None

    @property
    def expected_hs_nets(self) -> int:
        return 115 if self.task == "kintex7" else 71

    @property
    def expected_sink_paths(self) -> int:
        return 223 if self.task == "kintex7" else 125

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "BoardSpec":
        allowed = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in allowed})


@dataclass(frozen=True)
class OutlinePolygon:
    """2D outline polygon summary + simplified exterior ring coordinates (mm)."""

    kind: str  # "aabb" | "convex_hull" | "alpha_concave" | "board_edge_cuts"
    area_mm2: float
    perimeter_mm: float
    vertex_count: int
    width_mm: float
    height_mm: float
    component_count: int = 1
    rings: Tuple[Tuple[Tuple[float, float], ...], ...] = ()

    @property
    def exterior_coords(self) -> Tuple[Tuple[float, float], ...]:
        """Primary (largest) exterior ring coordinates."""
        return self.rings[0] if self.rings else ()

    def to_dict(self, include_rings: bool = True) -> Dict[str, Any]:
        d = {
            "kind": self.kind,
            "area_mm2": self.area_mm2,
            "perimeter_mm": self.perimeter_mm,
            "vertex_count": self.vertex_count,
            "width_mm": self.width_mm,
            "height_mm": self.height_mm,
            "component_count": self.component_count,
        }
        if include_rings:
            d["rings"] = [
                [[round(float(pt[0]), 3), round(float(pt[1]), 3)] for pt in ring]
                for ring in self.rings
            ]
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "OutlinePolygon":
        raw_rings = data.get("rings") or ()
        rings = tuple(
            tuple((float(pt[0]), float(pt[1])) for pt in ring)
            for ring in raw_rings
        )
        return cls(
            kind=str(data.get("kind", "")),
            area_mm2=float(data.get("area_mm2", 0.0)),
            perimeter_mm=float(data.get("perimeter_mm", 0.0)),
            vertex_count=int(data.get("vertex_count", 0)),
            width_mm=float(data.get("width_mm", 0.0)),
            height_mm=float(data.get("height_mm", 0.0)),
            component_count=int(data.get("component_count", 1)),
            rings=rings,
        )


@dataclass(frozen=True)
class PlacementDensityMetrics:
    """Component placement compactness, courtyard utilization, and overlap metrics.

    Higher density percentages and ``placement_density_score_100`` indicate a tighter,
    more area-efficient non-overlapping placement.
    """

    board_area_mm2: float
    board_width_mm: float
    board_height_mm: float
    footprint_count: int
    fcu_footprint_count: int
    bcu_footprint_count: int
    component_courtyard_area_fcu_mm2: float
    component_courtyard_area_bcu_mm2: float
    component_courtyard_area_total_mm2: float
    component_projected_footprint_area_mm2: float
    board_placement_density_pct: float
    projected_placement_density_pct: float
    placement_hull_area_mm2: float
    placement_hull_density_pct: float
    placement_bbox_area_mm2: float
    placement_bbox_density_pct: float
    active_pin_count: int
    active_pin_density_per_cm2: float
    ctrl_to_dram_min_gap_mm: float
    dram_c2c_pitch_mm: float
    courtyard_overlap_mm2: float
    courtyard_overlap_pairs: int
    placement_density_score_100: float
    active_pin_hull_density_per_cm2: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PlacementDensityMetrics":
        allowed = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in allowed})


@dataclass(frozen=True)
class RoutingDensityMetrics:
    """Whole-routing-area outlines (AABB, convex hull, concave alpha-shape) & copper density."""

    hs_net_count: int
    board_area_mm2: float
    routing_aabb_area_mm2: float
    routing_aabb_width_mm: float
    routing_aabb_height_mm: float
    routing_aabb_perimeter_mm: float
    routing_hull_area_mm2: float
    routing_hull_perimeter_mm: float
    routing_hull_vertices: int
    routing_alpha_area_mm2: float
    routing_alpha_perimeter_mm: float
    routing_alpha_vertices: int
    routing_alpha_components: int
    routing_board_utilization_pct: float
    routing_compactness_vs_components_pct: float
    total_hs_wirelength_mm: float
    wirelength_per_alpha_area_mm_per_mm2: float
    wirelength_per_hull_area_mm_per_mm2: float
    outer_copper_fill_pct: float
    fcu_copper_fill_pct: float
    bcu_copper_fill_pct: float
    fcu_share_pct: float
    bcu_share_pct: float
    inner_layer_hs_length_mm: float
    octile_lower_bound_mm: float
    octile_detour_ratio: float
    routing_density_score_100: float
    aabb_outline: OutlinePolygon
    hull_outline: OutlinePolygon
    alpha_outline: OutlinePolygon
    mean_routable_vacancy_pct: float = 0.0
    middle_channel_vacancy_pct: float = 0.0
    inter_dram_compressible_mm: float = 0.0
    ctrl_dram_compressible_mm: float = 0.0
    channel_vacancy_verdict: str = ""

    def to_dict(self, include_rings: bool = True) -> Dict[str, Any]:
        d = asdict(self)
        d["aabb_outline"] = self.aabb_outline.to_dict(include_rings=include_rings)
        d["hull_outline"] = self.hull_outline.to_dict(include_rings=include_rings)
        d["alpha_outline"] = self.alpha_outline.to_dict(include_rings=include_rings)
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RoutingDensityMetrics":
        kwargs: Dict[str, Any] = {}
        allowed = {f.name for f in fields(cls)}
        for k, v in data.items():
            if k not in allowed:
                continue
            if k in ("aabb_outline", "hull_outline", "alpha_outline") and isinstance(v, dict):
                kwargs[k] = OutlinePolygon.from_dict(v)
            else:
                kwargs[k] = v
        return cls(**kwargs)


@dataclass(frozen=True)
class EmCrosstalkImpedanceMetrics:
    """2D Laplace PDE + Multi-conductor Transmission Line (MTL) modal SI metrics."""

    stackup: str
    vddq_mv: float
    rise_time_ps: float
    eval_freq_mhz: float

    # Single-ended 2D Laplace PDE impedance (target = 50 Ohm)
    se_target_z0_ohm: float
    se_nominal_z0_ohm: float
    se_mean_z0_ohm: float
    se_min_z0_ohm: float
    se_max_z0_ohm: float
    se_rms_error_ohm: float
    se_worst_error_pct: float
    se_within_10pct_length_pct: float

    # Differential 2D Laplace PDE impedance (target = 100 Ohm)
    diff_target_zdiff_ohm: float
    diff_nominal_zdiff_ohm: float
    diff_mean_zdiff_ohm: float
    diff_min_zdiff_ohm: float
    diff_max_zdiff_ohm: float
    diff_rms_error_ohm: float
    diff_worst_error_pct: float
    diff_within_10pct_length_pct: float
    overall_impedance_within_10pct_pct: float

    # EM phase velocity & propagation delay at nominal stackup geometry
    nominal_se_vp_mm_per_ns: float
    nominal_se_delay_ps_per_mm: float
    nominal_diff_odd_vp_mm_per_ns: float
    nominal_diff_odd_delay_ps_per_mm: float

    # MTL modal NEXT / FEXT crosstalk & 800 MHz S-parameters
    coupled_pair_count: int
    total_coupled_parallel_mm: float
    worst_pair_next_mv: float
    worst_pair_next_pct: float
    worst_pair_fext_mv: float
    worst_pair_fext_pct: float
    worst_victim_multi_next_mv: float
    worst_victim_multi_next_pct: float
    worst_victim_multi_fext_mv: float
    worst_victim_multi_fext_pct: float
    rms_victim_next_pct: float
    worst_victim_net: str
    worst_aggressor_net: str
    worst_s31_800mhz_db: float
    worst_s41_800mhz_db: float

    # Reference-plane void / split crossings
    ref_plane_void_crossing_count: int
    ref_plane_void_crossing_mm: float
    ref_plane_coverage_pct: float

    # Same-net accordion meander self-coupling push-out
    accordion_coupled_segments: int
    accordion_coupled_length_mm: float
    accordion_worst_delay_pushout_ps: float
    accordion_worst_z0_shift_ohm: float

    # Composite 0..100 EM SI score (higher = cleaner impedance + lower crosstalk)
    em_si_score_100: float

    # Optional rich 2D PDE / MTL diagnostic fields
    se_median_z0_ohm: float = 50.0
    se_std_z0_ohm: float = 0.0
    diff_coupled_length_mm: float = 0.0
    er_eff_se: float = 3.2
    er_eff_diff_odd: float = 3.0
    worst_pair_layer: str = ""
    worst_pair_gap_mm: float = 0.0
    worst_pair_length_mm: float = 0.0
    multi_agg_count: int = 0
    ref_plane_antipad_crossing_count: int = 0
    accordion_avg_gap_mm: float = 0.0
    pde_solves_performed: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EmCrosstalkImpedanceMetrics":
        allowed = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in allowed})


@dataclass(frozen=True)
class RoutingQualityMetrics:
    """KiCad 10 DRC, copper graph connectivity/parity, EM-velocity skew, vias, and bends."""

    # Read-only cached KiCad 10 DRC
    drc_ran: bool
    drc_clean: bool
    drc_errors: int
    drc_unconnected: int
    drc_warnings: int
    drc_as_saved_errors: int
    drc_as_saved_unconnected: int
    drc_refilled_errors: int

    # Graph extraction, G6 parity, and stubs
    hs_nets_expected: int
    hs_nets_routed: int
    paths_expected: int
    paths_found: int
    connectivity_complete: bool
    g6_parity_max_delta_mm: float
    g6_parity_pass: bool
    same_net_min_clearance_mm: float
    stub_count: int
    total_stub_length_mm: float
    max_stub_length_mm: float

    # EM-velocity flight-time skews (ps)
    sk1_worst_diff_pair_ps: float
    sk1_rms_diff_pair_ps: float
    sk1_pass_count: int
    sk1_total_pairs: int
    sk1_pass: bool

    sk2_worst_byte_dq_dqs_ps: float
    sk2_rms_byte_dq_dqs_ps: float
    sk2_pass_count: int
    sk2_total_signals: int
    sk2_pass: bool

    sk3_worst_dqs_ck_ps: float
    sk3_write_leveling_pass: bool

    sk4_worst_acc_ck_ps: float
    sk4_rms_acc_ck_ps: float
    sk4_pass_count: int
    sk4_total_paths: int
    sk4_pass: bool

    sk9_min_diff_coupled_pct: float
    sk9_mean_diff_coupled_pct: float
    sk9_pass: bool

    # Vias, layers, return-path
    total_hs_vias: int
    max_vias_per_net: int
    mean_vias_per_net: float
    layer_transitions_total: int
    return_path_coverage_pct: float
    inner_plane_hs_mm: float
    inner_plane_hs_segs: int

    # Geometry & rule compliance
    bend_obtuse_pct: float
    bend_90_count: int
    bend_acute_count: int
    clearance_3w_pct: float
    nominal_width_pct: float

    # Composite quality score & Pareto status
    routing_quality_score_100: float
    pareto_optimal: bool = False

    # Uncontrolled-via-length (0.0 mm / 0.0 ps per via) Trace Skew + Via Parity
    # & JEDEC / Xilinx UG933 / UG586 Memory Specification Compliance (#326)
    via_controlled_length_assumed: bool = False

    # SPEC-1: Differential intra-pair trace skew (mm) + via symmetry
    sk1_worst_diff_pair_mm: float = 0.0
    sk1_rms_diff_pair_mm: float = 0.0
    sk1_worst_via_diff: int = 0
    sk1_via_symmetric_count: int = 0
    sk1_max_pair_vias: int = 0
    sk1_mem_spec_pass: bool = False

    # SPEC-2: Intra-byte DQ/DM to DQS trace skew (mm) + via parity
    sk2_worst_byte_dq_dqs_mm: float = 0.0
    sk2_rms_byte_dq_dqs_mm: float = 0.0
    sk2_worst_via_diff: int = 0
    sk2_via_parity_count: int = 0
    sk2_max_byte_vias: int = 0
    sk2_pass_ug586_0p83mm_count: int = 0
    sk2_pass_ug933_1p65mm_count: int = 0
    sk2_pass_jedec_4p13mm_count: int = 0
    sk2_mem_spec_pass: bool = False

    # SPEC-4: Write-leveling window (L_CK - L_DQS in mm) + via delta
    wl_min_ck_minus_dqs_mm: float = 0.0
    wl_max_ck_minus_dqs_mm: float = 0.0
    wl_worst_via_diff: int = 0
    wl_ug933_strict_pass: bool = False
    wl_mig_capture_pass: bool = False

    # SPEC-3: ACC (24 clocked signals) to CK at every DRAM trace skew (mm) + via delta
    acc_ck_worst_mm: float = 0.0
    acc_ck_rms_mm: float = 0.0
    acc_ck_worst_via_diff: int = 0
    acc_ck_via_parity_count: int = 0
    acc_ck_max_path_vias: int = 0
    acc_ck_pass_ug933_1p65mm_count: int = 0
    acc_ck_pass_25ps_4p13mm_count: int = 0
    acc_ck_pass_jedec_20mm_count: int = 0
    acc_ck_mem_spec_pass: bool = False

    # SPEC-5: Max trace lengths, via caps, and overall memory spec verdicts
    max_dq_trace_length_mm: float = 0.0
    max_acc_ck_trace_length_mm: float = 0.0
    byte_via_cap_2_pass: bool = False
    acc_ck_via_cap_4_pass: bool = False
    meets_ug933_ug586_strict_spec: bool = False
    meets_jedec_ddr3l_1066_window: bool = False
    memory_spec_summary: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RoutingQualityMetrics":
        allowed = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in allowed})


@dataclass(frozen=True)
class BoardEvaluationResult:
    """Unified multi-dimensional evaluation result for a single routed DDR board."""

    spec: BoardSpec
    placement_density: PlacementDensityMetrics
    routing_density: RoutingDensityMetrics
    routing_quality: RoutingQualityMetrics
    em_crosstalk_impedance: EmCrosstalkImpedanceMetrics
    placement_density_score_100: float
    routing_density_score_100: float
    routing_quality_score_100: float
    em_si_score_100: float
    composite_score_100: float
    pareto_optimal: bool = False
    pareto_rank: int = 1
    runtime_s: float = 0.0
    errors: Tuple[str, ...] = ()

    def get_objective_value(self, key: str) -> float:
        """Lookup any top-level or nested scalar metric by name for Pareto/ranking."""
        alias_map = {
            "em_worst_next_pct": self.em_crosstalk_impedance.worst_victim_multi_next_pct,
            "em_worst_victim_multi_next_pct": self.em_crosstalk_impedance.worst_victim_multi_next_pct,
            "em_worst_pair_next_pct": self.em_crosstalk_impedance.worst_pair_next_pct,
            "em_worst_fext_pct": self.em_crosstalk_impedance.worst_victim_multi_fext_pct,
            "worst_sk1_ps": self.routing_quality.sk1_worst_diff_pair_ps,
            "worst_sk2_ps": self.routing_quality.sk2_worst_byte_dq_dqs_ps,
            "worst_sk4_ps": self.routing_quality.sk4_worst_acc_ck_ps,
            "total_hs_vias": float(self.routing_quality.total_hs_vias),
            "drc_errors": float(
                self.routing_quality.drc_errors + self.routing_quality.drc_unconnected
            ),
        }
        if key in alias_map:
            return float(alias_map[key])
        for obj in (
            self,
            self.placement_density,
            self.routing_density,
            self.routing_quality,
            self.em_crosstalk_impedance,
        ):
            if hasattr(obj, key):
                val = getattr(obj, key)
                if isinstance(val, (int, float, bool)):
                    return float(val)
        raise KeyError(f"Unknown objective metric key: {key!r}")

    def to_dict(self, include_rings: bool = True) -> Dict[str, Any]:
        return {
            "spec": self.spec.to_dict(),
            "placement_density_score_100": round(self.placement_density_score_100, 3),
            "routing_density_score_100": round(self.routing_density_score_100, 3),
            "routing_quality_score_100": round(self.routing_quality_score_100, 3),
            "em_si_score_100": round(self.em_si_score_100, 3),
            "composite_score_100": round(self.composite_score_100, 3),
            "pareto_optimal": self.pareto_optimal,
            "pareto_rank": self.pareto_rank,
            "runtime_s": round(self.runtime_s, 3),
            "errors": list(self.errors),
            "placement_density": self.placement_density.to_dict(),
            "routing_density": self.routing_density.to_dict(include_rings=include_rings),
            "routing_quality": self.routing_quality.to_dict(),
            "em_crosstalk_impedance": self.em_crosstalk_impedance.to_dict(),
        }

    def to_flat_csv_row(self) -> Dict[str, Any]:
        """Flatten all scalar board metadata, scores, and sub-metrics into a CSV row."""
        row: Dict[str, Any] = {
            "board_id": self.spec.board_id,
            "task": self.spec.task,
            "tier": self.spec.tier,
            "topology": self.spec.topology,
            "stackup": self.spec.stackup,
            "readonly": self.spec.readonly,
            "pcb_path": self.spec.pcb_path,
            "pro_path": self.spec.pro_path or "",
            "composite_score_100": round(self.composite_score_100, 3),
            "placement_density_score_100": round(self.placement_density_score_100, 3),
            "routing_density_score_100": round(self.routing_density_score_100, 3),
            "routing_quality_score_100": round(self.routing_quality_score_100, 3),
            "em_si_score_100": round(self.em_si_score_100, 3),
            "pareto_optimal": self.pareto_optimal,
            "pareto_rank": self.pareto_rank,
            "runtime_s": round(self.runtime_s, 3),
            "error_count": len(self.errors),
            "errors": "; ".join(self.errors),
        }
        for prefix, sub_dict in (
            ("pd_", self.placement_density.to_dict()),
            ("rd_", self.routing_density.to_dict(include_rings=False)),
            ("rq_", self.routing_quality.to_dict()),
            ("em_", self.em_crosstalk_impedance.to_dict()),
        ):
            for k, v in sub_dict.items():
                if isinstance(v, dict):
                    continue
                if isinstance(v, float):
                    row[f"{prefix}{k}"] = round(v, 4)
                else:
                    row[f"{prefix}{k}"] = v
        return row

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "BoardEvaluationResult":
        return cls(
            spec=BoardSpec.from_dict(data["spec"]),
            placement_density=PlacementDensityMetrics.from_dict(data["placement_density"]),
            routing_density=RoutingDensityMetrics.from_dict(data["routing_density"]),
            routing_quality=RoutingQualityMetrics.from_dict(data["routing_quality"]),
            em_crosstalk_impedance=EmCrosstalkImpedanceMetrics.from_dict(
                data["em_crosstalk_impedance"]
            ),
            placement_density_score_100=float(data["placement_density_score_100"]),
            routing_density_score_100=float(data["routing_density_score_100"]),
            routing_quality_score_100=float(data["routing_quality_score_100"]),
            em_si_score_100=float(data["em_si_score_100"]),
            composite_score_100=float(data["composite_score_100"]),
            pareto_optimal=bool(data.get("pareto_optimal", False)),
            pareto_rank=int(data.get("pareto_rank", 1)),
            runtime_s=float(data.get("runtime_s", 0.0)),
            errors=tuple(str(e) for e in data.get("errors", ())),
        )


def compute_composite_score_100(
    *,
    placement_density_score_100: float,
    routing_density_score_100: float,
    routing_quality_score_100: float,
    em_si_score_100: float,
) -> float:
    """Weighted 0..100 overall board score across all four engineering dimensions.

    Weights:
      - 35% Routing Quality (DRC, connectivity, vias, EM-velocity skew, return-path, bends)
      - 30% 2D EM Signal Integrity (Laplace Z0/Zdiff accuracy, MTL NEXT/FEXT, plane voids)
      - 20% Placement Density (board/hull courtyard utilization, zero courtyard overlap)
      - 15% Routing Density (tight concave alpha-outline area & wirelength packing)
    """
    raw = (
        0.35 * float(routing_quality_score_100)
        + 0.30 * float(em_si_score_100)
        + 0.20 * float(placement_density_score_100)
        + 0.15 * float(routing_density_score_100)
    )
    return round(max(0.0, min(100.0, raw)), 3)


__all__ = [
    "TaskName",
    "TopologyMode",
    "StackupPreset",
    "ObjectiveDirection",
    "DEFAULT_PARETO_OBJECTIVES",
    "BoardSpec",
    "OutlinePolygon",
    "PlacementDensityMetrics",
    "RoutingDensityMetrics",
    "EmCrosstalkImpedanceMetrics",
    "RoutingQualityMetrics",
    "BoardEvaluationResult",
    "compute_composite_score_100",
]
