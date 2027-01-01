"""Pydantic v2 constraint and stackup configuration schema for ddr_router."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Dict, List, Literal, Optional, Union

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class PlaneLayerConfig(BaseModel):
    """Reference plane layer definition (L2 GND or L3 VDD_DDR/GND)."""

    net: str
    role: Literal["ground_ref", "power_ref"]
    allow_gnd_pour: bool = False
    island_nets: List[str] = Field(default_factory=list)


class DielectricConfig(BaseModel):
    """Physical dielectric and copper thicknesses (mm) and permittivities."""

    prepreg_thickness_mm: float = Field(0.0994, gt=0)
    prepreg_er: float = Field(4.05, gt=1.0)
    core_thickness_mm: float = Field(1.2650, gt=0)
    core_er: float = Field(4.60, gt=1.0)
    outer_copper_mm: float = Field(0.0350, gt=0)
    inner_copper_mm: float = Field(0.0152, gt=0)
    soldermask_thickness_mm: float = Field(0.0180, ge=0)
    soldermask_er: float = Field(3.80, gt=1.0)
    stripline_h_lower_mm: Dict[str, float] = Field(default_factory=dict)
    stripline_h_upper_mm: Dict[str, float] = Field(default_factory=dict)
    stripline_er: Optional[float] = Field(default=None, gt=1.0)


class PropagationConfig(BaseModel):
    """Layer/mode propagation delays (ps/mm) and through-hole via z-delay (ps)."""

    se_ps_per_mm: Dict[str, float] = Field(
        default_factory=lambda: {"F.Cu": 6.06, "B.Cu": 6.06}
    )
    diff_ps_per_mm: Dict[str, float] = Field(
        default_factory=lambda: {"F.Cu": 5.90, "B.Cu": 5.90}
    )
    via_z_delay_ps: float = Field(10.5, ge=0.0)


class StackupConfig(BaseModel):
    """2/4/6/8-layer PCB stackup specification."""

    preset: Literal[
        "JLC02161H-2L",
        "JLC04161H-3313",
        "JLC04161H-7628",
        "JLC06161H-3313",
        "JLC08161H-3313",
        "custom",
    ] = "JLC04161H-3313"
    board_thickness_mm: float = Field(1.60, gt=0)
    signal_layers: List[str] = Field(default_factory=lambda: ["F.Cu", "B.Cu"])
    plane_layers: Dict[str, PlaneLayerConfig] = Field(
        default_factory=lambda: {
            "In1.Cu": PlaneLayerConfig(net="GND", role="ground_ref"),
            "In2.Cu": PlaneLayerConfig(
                net="VDD_DDR",
                role="power_ref",
                allow_gnd_pour=True,
                island_nets=["VTT", "VREF"],
            ),
        }
    )
    dielectric: DielectricConfig = Field(default_factory=DielectricConfig)
    propagation: PropagationConfig = Field(default_factory=PropagationConfig)


class ManufacturingConfig(BaseModel):
    """JLCPCB 4-layer fabrication limits (mm)."""

    min_trace_width_mm: float = Field(0.090, gt=0)
    min_clearance_mm: float = Field(0.090, gt=0)
    min_via_drill_mm: float = Field(0.200, gt=0)
    min_via_pad_mm: float = Field(0.400, gt=0)
    inner_plane_hole_clearance_mm: float = Field(0.250, gt=0)
    board_edge_clearance_mm: float = Field(0.500, gt=0)
    bga_pad_diameter_mm: float = Field(0.380, gt=0)
    via_in_pad: bool = False

    @model_validator(mode="after")
    def _validate_via_ring(self) -> "ManufacturingConfig":
        if self.min_via_pad_mm <= self.min_via_drill_mm:
            raise ValueError("min_via_pad_mm must exceed min_via_drill_mm")
        return self


class SingleEndedImpedanceConfig(BaseModel):
    """Single-ended microstrip impedance and per-layer width."""

    target_ohm: float = Field(50.0, gt=0)
    tolerance_pct: float = Field(10.0, gt=0)
    width_mm: Dict[str, float] = Field(
        default_factory=lambda: {"F.Cu": 0.140, "B.Cu": 0.140}
    )


class DiffImpedanceConfig(BaseModel):
    """Edge-coupled differential microstrip impedance, width, and gap."""

    target_ohm: float = Field(100.0, gt=0)
    tolerance_pct: float = Field(10.0, gt=0)
    width_mm: Dict[str, float] = Field(
        default_factory=lambda: {"F.Cu": 0.120, "B.Cu": 0.120}
    )
    gap_mm: Dict[str, float] = Field(
        default_factory=lambda: {"F.Cu": 0.180, "B.Cu": 0.180}
    )


class NeckdownConfig(BaseModel):
    """BGA escape neckdown rule strictly inside the BGA courtyard collar."""

    enabled: bool = True
    width_mm: float = Field(0.100, gt=0)
    clearance_mm: float = Field(0.100, gt=0)
    max_length_mm: float = Field(2.50, gt=0)
    bga_collar_margin_mm: float = Field(0.50, ge=0)


class ImpedanceConfig(BaseModel):
    """Controlled impedance profile."""

    profile: Literal["50_100", "40_80_ug933", "custom"] = "50_100"
    single_ended: SingleEndedImpedanceConfig = Field(
        default_factory=SingleEndedImpedanceConfig
    )
    differential: DiffImpedanceConfig = Field(default_factory=DiffImpedanceConfig)
    neckdown: NeckdownConfig = Field(default_factory=NeckdownConfig)


class SpacingRulesConfig(BaseModel):
    """kW center-to-center crosstalk rules: E2E clearance = (k - 1) * W."""

    intra_group_kw: float = Field(3.0, ge=2.0)
    inter_group_kw: float = Field(4.0, ge=2.0)
    dqs_to_other_kw: float = Field(4.0, ge=2.0)
    ck_to_other_kw: float = Field(5.0, ge=2.0)
    meander_self_kw: float = Field(3.5, ge=2.0)
    non_ddr_to_ddr_mm: float = Field(0.500, ge=0.0)


class ViaSpecConfig(BaseModel):
    """Via geometry (mm) and optional net name."""

    drill_mm: float = Field(0.200, gt=0)
    pad_mm: float = Field(0.400, gt=0)
    net: Optional[str] = None


class ReturnPathConfig(BaseModel):
    """Return-path continuity and plane-split constraints."""

    enforce_stitching_or_decap: bool = True
    max_gnd_via_distance_mm: float = Field(1.50, gt=0)
    max_decap_distance_mm: float = Field(2.00, gt=0)
    forbid_plane_split_crossing: bool = True


class ViaRulesConfig(BaseModel):
    """Via geometry, via count limits, parity, and return-path rules."""

    signal_via: ViaSpecConfig = Field(
        default_factory=lambda: ViaSpecConfig(drill_mm=0.200, pad_mm=0.400)
    )
    stitching_via: ViaSpecConfig = Field(
        default_factory=lambda: ViaSpecConfig(drill_mm=0.200, pad_mm=0.400, net="GND")
    )
    max_vias_per_net: Dict[str, int] = Field(
        default_factory=lambda: {
            "default": 2,
            "DDR_DQ": 2,
            "DDR_DM": 2,
            "DDR_DQS": 2,
            "DDR_ACC": 2,
            "DDR_CK": 2,
            "DDR_RST": 2,
        }
    )
    match_via_count_within_byte_lane: bool = True
    diff_pair_symmetric_vias: bool = True
    return_path: ReturnPathConfig = Field(default_factory=ReturnPathConfig)


class VttTerminationConfig(BaseModel):
    """VTT end-of-chain resistor bank specification."""

    enabled: bool = True
    resistor_prefix: str = "R_VTT"
    max_distance_after_last_dram_mm: float = Field(12.0, gt=0)


class DataLaneTopologyConfig(BaseModel):
    """Point-to-point byte-lane topology settings."""

    mode: Literal["point_to_point"] = "point_to_point"


class DDRTopologyConfig(BaseModel):
    """User-selectable topology settings for shared ACC/Clock nets."""

    mode: Literal["fly_by", "t_topology", "daisy_chain", "star", "multidrop"] = "fly_by"
    source_ref: str = "U1"
    dram_order: List[str] = Field(default_factory=lambda: ["U2", "U3"])
    vtt_termination: VttTerminationConfig = Field(default_factory=VttTerminationConfig)
    max_stub_length_mm: float = Field(2.0, gt=0)
    max_branch_mismatch_mm: float = Field(0.50, gt=0)


class AsyncResetTopologyConfig(BaseModel):
    """Asynchronous reset net topology (e.g. DDR_DRST_B)."""

    nets: List[str] = Field(default_factory=lambda: ["DDR_DRST_B"])
    mode: Literal["multidrop", "fly_by", "daisy_chain", "star", "t_topology"] = "multidrop"
    max_stub_length_mm: float = Field(5.0, gt=0)


class TopologyConfig(BaseModel):
    """Combined topology configuration."""

    data_lanes: DataLaneTopologyConfig = Field(default_factory=DataLaneTopologyConfig)
    addr_cmd_ctrl_clock: DDRTopologyConfig = Field(default_factory=DDRTopologyConfig)
    async_reset: AsyncResetTopologyConfig = Field(default_factory=AsyncResetTopologyConfig)


class PinSwappingConfig(BaseModel):
    """Zynq-7020 PS DDR3L pin-swapping legality rules (UG933)."""

    allow_intra_byte_dq_swap: bool = True
    allow_byte_lane_swap: bool = False
    forbid_dm_dq_swap: bool = True
    forbid_dqs_polarity_swap: bool = True


class SkewBudgetsConfig(BaseModel):
    """DDR3L flight-time and skew tolerances (ps)."""

    include_via_z_delay: bool = True
    package_delay_csv: Optional[str] = None
    intra_pair_diff_ps: float = Field(2.0, gt=0)
    dq_to_dqs_ps: float = Field(10.0, gt=0)
    acc_to_ck_ps: float = Field(10.0, gt=0)
    ck_minus_dqs_min_ps: float = 0.0
    ck_minus_dqs_max_ps: float = Field(500.0, gt=0)
    max_byte_to_byte_spread_ps: float = Field(250.0, gt=0)
    max_dq_delay_ps: float = Field(850.0, gt=0)
    max_acc_ck_delay_ps: float = Field(1200.0, gt=0)


class ClockPairConfig(BaseModel):
    """Differential clock pair net names."""

    name: str = "CK"
    pos: str = "DDR_CK_P"
    neg: str = "DDR_CK_N"


class ByteLaneConfig(BaseModel):
    """Single 8-bit DDR byte lane specification."""

    id: int = Field(..., ge=0)
    dram: str
    dqs_p: str
    dqs_n: str
    dm: str
    dq_pattern: str


class NetGroupsConfig(BaseModel):
    """Regex and explicit net-group classifiers for 2x DDR3L (32-bit) and 4x DDR3L (64-bit)."""

    infer_unlisted_nets: bool = True
    clock_pairs: List[ClockPairConfig] = Field(
        default_factory=lambda: [ClockPairConfig(name="CK", pos="DDR_CK_P", neg="DDR_CK_N")]
    )
    byte_lanes: List[ByteLaneConfig] = Field(
        default_factory=lambda: [
            ByteLaneConfig(
                id=0, dram="U2", dqs_p="DDR_DQS0_P", dqs_n="DDR_DQS0_N", dm="DDR_DM0", dq_pattern=r"^DDR_DQ[0-7]$"
            ),
            ByteLaneConfig(
                id=1, dram="U2", dqs_p="DDR_DQS1_P", dqs_n="DDR_DQS1_N", dm="DDR_DM1", dq_pattern=r"^DDR_DQ(8|9|1[0-5])$"
            ),
            ByteLaneConfig(
                id=2, dram="U3", dqs_p="DDR_DQS2_P", dqs_n="DDR_DQS2_N", dm="DDR_DM2", dq_pattern=r"^DDR_DQ(1[6-9]|2[0-3])$"
            ),
            ByteLaneConfig(
                id=3, dram="U3", dqs_p="DDR_DQS3_P", dqs_n="DDR_DQS3_N", dm="DDR_DM3", dq_pattern=r"^DDR_DQ(2[4-9]|3[0-1])$"
            ),
            ByteLaneConfig(
                id=4, dram="U4", dqs_p="DDR_DQS4_P", dqs_n="DDR_DQS4_N", dm="DDR_DM4", dq_pattern=r"^DDR_DQ(3[2-9])$"
            ),
            ByteLaneConfig(
                id=5, dram="U4", dqs_p="DDR_DQS5_P", dqs_n="DDR_DQS5_N", dm="DDR_DM5", dq_pattern=r"^DDR_DQ(4[0-7])$"
            ),
            ByteLaneConfig(
                id=6, dram="U5", dqs_p="DDR_DQS6_P", dqs_n="DDR_DQS6_N", dm="DDR_DM6", dq_pattern=r"^DDR_DQ(4[8-9]|5[0-5])$"
            ),
            ByteLaneConfig(
                id=7, dram="U5", dqs_p="DDR_DQS7_P", dqs_n="DDR_DQS7_N", dm="DDR_DM7", dq_pattern=r"^DDR_DQ(5[6-9]|6[0-3])$"
            ),
        ]
    )
    acc_patterns: List[str] = Field(
        default_factory=lambda: [
            r"^DDR_A([0-9]|1[0-4])$",
            r"^DDR_BA[0-2]$",
            r"^DDR_(RAS|CAS|WE|CS|CKE|ODT)(_B)?$",
        ]
    )


class FlightTime(BaseModel):
    """Electrical delay additions in ps, indexed by component and physical pad."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    via_ps: float = Field(0.0, ge=0)
    pads_ps: Dict[str, Dict[str, Annotated[float, Field(ge=0)]]] = Field(default_factory=dict)


class RouterConfig(BaseModel):
    """Top-level configuration model for the automated DDR router and auditor."""

    schema_version: str = "1.0"
    project_name: str = "zynq7020_2x_ddr3l_jlc3313_flyby"
    stackup: StackupConfig = Field(default_factory=StackupConfig)
    manufacturing: ManufacturingConfig = Field(default_factory=ManufacturingConfig)
    impedance: ImpedanceConfig = Field(default_factory=ImpedanceConfig)
    spacing_rules: SpacingRulesConfig = Field(default_factory=SpacingRulesConfig)
    via_rules: ViaRulesConfig = Field(default_factory=ViaRulesConfig)
    topology: TopologyConfig = Field(default_factory=TopologyConfig)
    pin_swapping: PinSwappingConfig = Field(default_factory=PinSwappingConfig)
    flight_time: FlightTime = Field(default_factory=FlightTime)
    skew_budgets: SkewBudgetsConfig = Field(default_factory=SkewBudgetsConfig)
    net_groups: NetGroupsConfig = Field(default_factory=NetGroupsConfig)

    @field_validator("schema_version")
    @classmethod
    def _validate_version(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("schema_version cannot be empty")
        return value

    def se_width(self, layer: str = "F.Cu") -> float:
        """Return target single-ended trace width (mm) on the given layer."""
        widths = self.impedance.single_ended.width_mm
        if layer in widths:
            return widths[layer]
        if "F.Cu" in widths:
            return widths["F.Cu"]
        return next(iter(widths.values()), 0.140)

    def diff_width(self, layer: str = "F.Cu") -> float:
        """Return target differential trace width (mm) on the given layer."""
        widths = self.impedance.differential.width_mm
        if layer in widths:
            return widths[layer]
        if "F.Cu" in widths:
            return widths["F.Cu"]
        return next(iter(widths.values()), 0.120)

    def diff_gap(self, layer: str = "F.Cu") -> float:
        """Return target intra-pair differential gap (mm) on the given layer."""
        gaps = self.impedance.differential.gap_mm
        if layer in gaps:
            return gaps[layer]
        if "F.Cu" in gaps:
            return gaps["F.Cu"]
        return next(iter(gaps.values()), 0.180)

    def delay_ps_per_mm(self, layer: str = "F.Cu", is_diff: bool = False) -> float:
        """Return propagation delay (ps/mm) for the given layer and signaling mode."""
        table = (
            self.stackup.propagation.diff_ps_per_mm
            if is_diff
            else self.stackup.propagation.se_ps_per_mm
        )
        if layer in table:
            return table[layer]
        if "F.Cu" in table:
            return table["F.Cu"]
        return next(iter(table.values()), 6.06 if not is_diff else 5.90)

    def max_vias_for_class(self, signal_class: str) -> int:
        """Return maximum permitted vias for a DDR net class."""
        return self.via_rules.max_vias_per_net.get(
            signal_class,
            self.via_rules.max_vias_per_net.get("default", 2),
        )

    def required_e2e_clearance_mm(
        self,
        class_a: str,
        group_a: str,
        width_a: float,
        class_b: str,
        group_b: str,
        width_b: float,
        *,
        is_diff_partner: bool = False,
        in_neckdown: bool = False,
        layer: str = "F.Cu",
    ) -> float:
        """Compute required edge-to-edge clearance (mm) between two signal segments.

        Implements the kW center-to-center convention: E2E = (k - 1) * max(W_a, W_b).
        """
        if is_diff_partner:
            if in_neckdown and self.impedance.neckdown.enabled:
                return min(self.diff_gap(layer), self.impedance.neckdown.clearance_mm)
            return self.diff_gap(layer)
        if in_neckdown and self.impedance.neckdown.enabled:
            return self.impedance.neckdown.clearance_mm

        ddr_classes = {"DDR_DQ", "DDR_DM", "DDR_DQS", "DDR_ACC", "DDR_CK", "DDR_RST"}
        a_ddr = class_a in ddr_classes
        b_ddr = class_b in ddr_classes
        if a_ddr != b_ddr:
            return self.spacing_rules.non_ddr_to_ddr_mm
        if not a_ddr and not b_ddr:
            return self.manufacturing.min_clearance_mm

        # Clock takes highest isolation multiplier (5W C2C -> 4W E2E)
        if class_a == "DDR_CK" or class_b == "DDR_CK":
            kw = self.spacing_rules.ck_to_other_kw
            ref_w = max(self.se_width(layer), width_a, width_b)
            return (kw - 1.0) * ref_w

        # DQS to any other net (4W C2C -> 3W E2E)
        if class_a == "DDR_DQS" or class_b == "DDR_DQS":
            kw = self.spacing_rules.dqs_to_other_kw
            ref_w = max(self.se_width(layer), width_a, width_b)
            return (kw - 1.0) * ref_w

        # Same group (e.g. same byte lane or both ACC) -> 3W C2C (2W E2E); inter-group -> 4W C2C
        kw = (
            self.spacing_rules.intra_group_kw
            if (group_a and group_a == group_b)
            else self.spacing_rules.inter_group_kw
        )
        ref_w = max(width_a, width_b)
        return (kw - 1.0) * ref_w

    @classmethod
    def from_yaml(cls, yaml_text: str) -> "RouterConfig":
        """Parse and validate a RouterConfig from a YAML string."""
        data = yaml.safe_load(yaml_text)
        return cls.model_validate(data or {})

    def to_yaml(self) -> str:
        """Serialize this RouterConfig to YAML."""
        return yaml.safe_dump(self.model_dump(mode="json"), sort_keys=False)


def load_config(path: Union[str, Path]) -> RouterConfig:
    """Load and validate a RouterConfig from a YAML or JSON file."""
    return RouterConfig.from_yaml(Path(path).read_text(encoding="utf-8"))


def save_config(config: RouterConfig, path: Union[str, Path]) -> None:
    """Write a RouterConfig to a YAML file."""
    Path(path).write_text(config.to_yaml(), encoding="utf-8")
