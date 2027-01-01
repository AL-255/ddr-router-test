"""Frozen, JSON-serializable schema dataclasses for the DDR Router RL testcase & trajectory database."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union


def _opt_int(val: Any) -> Optional[int]:
    if val is None:
        return None
    return int(val)


def _opt_float(val: Any) -> Optional[float]:
    if val is None:
        return None
    return float(val)


@dataclass(frozen=True)
class RLTestcaseSpec:
    """Metadata and ground-truth expectations for one unrouted RL benchmark testcase."""

    case_id: str
    family: str
    tier: str
    stackup_preset: str
    num_copper_layers: int
    num_signal_layers: int
    topology_mode: str
    orientation_tag: str
    expected_hs_nets: int
    expected_sink_paths: int
    unrouted_pcb_path: str
    board_w_mm: float
    board_h_mm: float
    seed: int = 0
    notes: str = ""

    @property
    def board_area_mm2(self) -> float:
        return round(float(self.board_w_mm) * float(self.board_h_mm), 4)

    @property
    def num_plane_layers(self) -> int:
        return max(0, int(self.num_copper_layers) - int(self.num_signal_layers))

    def resolve_pcb_path(self, repo_root: Optional[Union[str, Path]] = None) -> Path:
        p = Path(self.unrouted_pcb_path)
        if p.is_absolute():
            return p
        root = Path(repo_root).resolve() if repo_root is not None else Path(__file__).resolve().parents[3]
        return (root / p).resolve()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "case_id": str(self.case_id),
            "family": str(self.family),
            "tier": str(self.tier),
            "stackup_preset": str(self.stackup_preset),
            "num_copper_layers": int(self.num_copper_layers),
            "num_signal_layers": int(self.num_signal_layers),
            "topology_mode": str(self.topology_mode),
            "orientation_tag": str(self.orientation_tag),
            "expected_hs_nets": int(self.expected_hs_nets),
            "expected_sink_paths": int(self.expected_sink_paths),
            "unrouted_pcb_path": str(self.unrouted_pcb_path),
            "board_w_mm": float(self.board_w_mm),
            "board_h_mm": float(self.board_h_mm),
            "seed": int(self.seed),
            "notes": str(self.notes),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "RLTestcaseSpec":
        return cls(
            case_id=str(data["case_id"]),
            family=str(data["family"]),
            tier=str(data["tier"]),
            stackup_preset=str(data["stackup_preset"]),
            num_copper_layers=int(data["num_copper_layers"]),
            num_signal_layers=int(data["num_signal_layers"]),
            topology_mode=str(data["topology_mode"]),
            orientation_tag=str(data["orientation_tag"]),
            expected_hs_nets=int(data["expected_hs_nets"]),
            expected_sink_paths=int(data["expected_sink_paths"]),
            unrouted_pcb_path=str(data["unrouted_pcb_path"]),
            board_w_mm=float(data["board_w_mm"]),
            board_h_mm=float(data["board_h_mm"]),
            seed=int(data.get("seed", 0)),
            notes=str(data.get("notes", "")),
        )


@dataclass(frozen=True)
class RLStateFeatures:
    """22-dimensional pre-routing PCB & netlist state vector for contextual RL / policy learning."""

    num_copper_layers: int
    num_signal_layers: int
    num_plane_layers: int
    board_width_mm: float
    board_height_mm: float
    board_area_mm2: float
    aspect_ratio: float
    placement_density_pct: float
    ctrl_to_dram_gap_mm: float
    min_inter_ic_gap_mm: float
    hs_net_count: int
    diff_pair_count: int
    byte_lane_count: int
    shared_acc_count: int
    kendall_tau_inversion_ratio: float
    mean_pin_span_mm: float
    orientation_angle_delta_deg: float
    pitch_3w_mm: float
    se_width_mm: float
    min_clearance_mm: float
    channel_capacity_ratio_kappa: float
    p15_free_3w_tracks: float
    # Additional bandit context. Keep the PPO/CEM vector schema intact.
    surface_access: Optional[float] = None

    FEATURE_NAMES: ClassVar[Tuple[str, ...]] = (
        "num_copper_layers",
        "num_signal_layers",
        "num_plane_layers",
        "board_width_mm",
        "board_height_mm",
        "board_area_mm2",
        "aspect_ratio",
        "placement_density_pct",
        "ctrl_to_dram_gap_mm",
        "min_inter_ic_gap_mm",
        "hs_net_count",
        "diff_pair_count",
        "byte_lane_count",
        "shared_acc_count",
        "kendall_tau_inversion_ratio",
        "mean_pin_span_mm",
        "orientation_angle_delta_deg",
        "pitch_3w_mm",
        "se_width_mm",
        "min_clearance_mm",
        "channel_capacity_ratio_kappa",
        "p15_free_3w_tracks",
    )

    def to_vector(self) -> Tuple[float, ...]:
        return tuple(float(getattr(self, name)) for name in self.FEATURE_NAMES)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "num_copper_layers": int(self.num_copper_layers),
            "num_signal_layers": int(self.num_signal_layers),
            "num_plane_layers": int(self.num_plane_layers),
            "board_width_mm": float(self.board_width_mm),
            "board_height_mm": float(self.board_height_mm),
            "board_area_mm2": float(self.board_area_mm2),
            "aspect_ratio": float(self.aspect_ratio),
            "placement_density_pct": float(self.placement_density_pct),
            "ctrl_to_dram_gap_mm": float(self.ctrl_to_dram_gap_mm),
            "min_inter_ic_gap_mm": float(self.min_inter_ic_gap_mm),
            "hs_net_count": int(self.hs_net_count),
            "diff_pair_count": int(self.diff_pair_count),
            "byte_lane_count": int(self.byte_lane_count),
            "shared_acc_count": int(self.shared_acc_count),
            "kendall_tau_inversion_ratio": float(self.kendall_tau_inversion_ratio),
            "mean_pin_span_mm": float(self.mean_pin_span_mm),
            "orientation_angle_delta_deg": float(self.orientation_angle_delta_deg),
            "pitch_3w_mm": float(self.pitch_3w_mm),
            "se_width_mm": float(self.se_width_mm),
            "min_clearance_mm": float(self.min_clearance_mm),
            "channel_capacity_ratio_kappa": float(self.channel_capacity_ratio_kappa),
            "p15_free_3w_tracks": float(self.p15_free_3w_tracks),
            "surface_access": self.surface_access,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "RLStateFeatures":
        return cls(
            num_copper_layers=int(data["num_copper_layers"]),
            num_signal_layers=int(data["num_signal_layers"]),
            num_plane_layers=int(data["num_plane_layers"]),
            board_width_mm=float(data["board_width_mm"]),
            board_height_mm=float(data["board_height_mm"]),
            board_area_mm2=float(data["board_area_mm2"]),
            aspect_ratio=float(data["aspect_ratio"]),
            placement_density_pct=float(data["placement_density_pct"]),
            ctrl_to_dram_gap_mm=float(data["ctrl_to_dram_gap_mm"]),
            min_inter_ic_gap_mm=float(data["min_inter_ic_gap_mm"]),
            hs_net_count=int(data["hs_net_count"]),
            diff_pair_count=int(data["diff_pair_count"]),
            byte_lane_count=int(data["byte_lane_count"]),
            shared_acc_count=int(data["shared_acc_count"]),
            kendall_tau_inversion_ratio=float(data["kendall_tau_inversion_ratio"]),
            mean_pin_span_mm=float(data["mean_pin_span_mm"]),
            orientation_angle_delta_deg=float(data["orientation_angle_delta_deg"]),
            pitch_3w_mm=float(data["pitch_3w_mm"]),
            se_width_mm=float(data["se_width_mm"]),
            min_clearance_mm=float(data["min_clearance_mm"]),
            channel_capacity_ratio_kappa=float(data["channel_capacity_ratio_kappa"]),
            p15_free_3w_tracks=float(data["p15_free_3w_tracks"]),
            surface_access=float(data["surface_access"]) if data.get("surface_access") is not None else None,
        )


@dataclass(frozen=True)
class RLActionParams:
    """Routing engine & elastic post-optimizer action hyperparameters for one RL pass."""

    pass_name: str = "pass1_baseline"
    via_cost: int = 420
    spread_cost: int = 6
    ortho_layer_bias: float = 0.0
    inner_layer_bonus: float = 0.0
    open_r2: Optional[int] = 6
    exact_data_vias: Optional[int] = 2
    use_coupled_diff_backbones: bool = True
    native_max_iters: int = 150
    native_refine_rounds: int = 0
    dqs_margin_mm: float = 0.55
    ck_margin_mm: Optional[float] = 0.85
    max_accordion_amplitude_mm: float = 4.8
    elastic_tauten_rounds: int = 4
    elastic_xtalk_rounds: int = 4
    # 0 selects the back layer. Positive entries index the inner signal layers.
    strobe_pattern: Tuple[int, ...] = ()
    native_seed: int = 1
    surface_data: bool = False
    surface_clock: bool = False
    aligned_channel: bool = False
    strobe_headroom_mm: float | None = None
    clock_stem_mm: float | None = None
    clock_branch_mm: float | None = None
    compact_escapes: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "pass_name": str(self.pass_name),
            "strobe_pattern": list(self.strobe_pattern),
            "native_seed": int(self.native_seed),
            "surface_data": self.surface_data,
            "surface_clock": self.surface_clock,
            "aligned_channel": self.aligned_channel,
            "strobe_headroom_mm": self.strobe_headroom_mm,
            "clock_stem_mm": self.clock_stem_mm,
            "clock_branch_mm": self.clock_branch_mm,
            "compact_escapes": self.compact_escapes,
            "via_cost": int(self.via_cost),
            "spread_cost": int(self.spread_cost),
            "ortho_layer_bias": float(self.ortho_layer_bias),
            "inner_layer_bonus": float(self.inner_layer_bonus),
            "open_r2": _opt_int(self.open_r2),
            "exact_data_vias": _opt_int(self.exact_data_vias),
            "use_coupled_diff_backbones": bool(self.use_coupled_diff_backbones),
            "native_max_iters": int(self.native_max_iters),
            "native_refine_rounds": int(self.native_refine_rounds),
            "dqs_margin_mm": float(self.dqs_margin_mm),
            "ck_margin_mm": _opt_float(self.ck_margin_mm),
            "max_accordion_amplitude_mm": float(self.max_accordion_amplitude_mm),
            "elastic_tauten_rounds": int(self.elastic_tauten_rounds),
            "elastic_xtalk_rounds": int(self.elastic_xtalk_rounds),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "RLActionParams":
        return cls(
            pass_name=str(data.get("pass_name", "pass1_baseline")),
            strobe_pattern=tuple(int(v) for v in data.get("strobe_pattern", ())),
            native_seed=int(data.get("native_seed", 1)),
            surface_data=bool(data.get("surface_data", False)),
            surface_clock=bool(data.get("surface_clock", False)),
            aligned_channel=bool(data.get("aligned_channel", False)),
            strobe_headroom_mm=_opt_float(data.get("strobe_headroom_mm")),
            clock_stem_mm=_opt_float(data.get("clock_stem_mm")),
            clock_branch_mm=_opt_float(data.get("clock_branch_mm")),
            compact_escapes=bool(data.get("compact_escapes", False)),
            via_cost=int(data.get("via_cost", 420)),
            spread_cost=int(data.get("spread_cost", 6)),
            ortho_layer_bias=float(data.get("ortho_layer_bias", 0.0)),
            inner_layer_bonus=float(data.get("inner_layer_bonus", 0.0)),
            open_r2=_opt_int(data.get("open_r2", 6)),
            exact_data_vias=_opt_int(data.get("exact_data_vias", 2)),
            use_coupled_diff_backbones=bool(data.get("use_coupled_diff_backbones", True)),
            native_max_iters=int(data.get("native_max_iters", 150)),
            native_refine_rounds=int(data.get("native_refine_rounds", 0)),
            dqs_margin_mm=float(data.get("dqs_margin_mm", 0.55)),
            ck_margin_mm=_opt_float(data.get("ck_margin_mm", 0.85)),
            max_accordion_amplitude_mm=float(data.get("max_accordion_amplitude_mm", 4.8)),
            elastic_tauten_rounds=int(data.get("elastic_tauten_rounds", 4)),
            elastic_xtalk_rounds=int(data.get("elastic_xtalk_rounds", 4)),
        )


@dataclass(frozen=True)
class RLOutcomeMetrics:
    """Complete physical, DRC, 2D-EM SI, skew, and composite outcome metrics of one routing pass."""

    routed_nets: int
    total_nets: int
    completion_rate: float
    native_conflicts: int
    drc_errors: int
    drc_unconnected: int
    drc_clean: bool
    total_hs_vias: int
    vias_per_net: float
    total_wirelength_mm: float
    layer_wirelength_mm: Dict[str, float] = field(default_factory=dict)
    inner_stripline_share_pct: float = 0.0
    non_obtuse_bends: int = 0
    se_within_10pct_pct: float = 0.0
    diff_within_10pct_pct: float = 0.0
    worst_multi_next_pct: float = 0.0
    sk1_ps: float = 0.0
    sk2_ps: float = 0.0
    sk3_ps: float = 0.0
    placement_density_score_100: float = 0.0
    routing_density_score_100: float = 0.0
    routing_quality_score_100: float = 0.0
    em_si_score_100: float = 0.0
    composite_score_100: float = 0.0
    runtime_s: float = 0.0
    rl_reward: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "routed_nets": int(self.routed_nets),
            "total_nets": int(self.total_nets),
            "completion_rate": float(self.completion_rate),
            "native_conflicts": int(self.native_conflicts),
            "drc_errors": int(self.drc_errors),
            "drc_unconnected": int(self.drc_unconnected),
            "drc_clean": bool(self.drc_clean),
            "total_hs_vias": int(self.total_hs_vias),
            "vias_per_net": float(self.vias_per_net),
            "total_wirelength_mm": float(self.total_wirelength_mm),
            "layer_wirelength_mm": {str(k): float(v) for k, v in self.layer_wirelength_mm.items()},
            "inner_stripline_share_pct": float(self.inner_stripline_share_pct),
            "non_obtuse_bends": int(self.non_obtuse_bends),
            "se_within_10pct_pct": float(self.se_within_10pct_pct),
            "diff_within_10pct_pct": float(self.diff_within_10pct_pct),
            "worst_multi_next_pct": float(self.worst_multi_next_pct),
            "sk1_ps": float(self.sk1_ps),
            "sk2_ps": float(self.sk2_ps),
            "sk3_ps": float(self.sk3_ps),
            "placement_density_score_100": float(self.placement_density_score_100),
            "routing_density_score_100": float(self.routing_density_score_100),
            "routing_quality_score_100": float(self.routing_quality_score_100),
            "em_si_score_100": float(self.em_si_score_100),
            "composite_score_100": float(self.composite_score_100),
            "runtime_s": float(self.runtime_s),
            "rl_reward": float(self.rl_reward),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "RLOutcomeMetrics":
        raw_layer_wl = data.get("layer_wirelength_mm") or {}
        return cls(
            routed_nets=int(data["routed_nets"]),
            total_nets=int(data["total_nets"]),
            completion_rate=float(data["completion_rate"]),
            native_conflicts=int(data["native_conflicts"]),
            drc_errors=int(data["drc_errors"]),
            drc_unconnected=int(data["drc_unconnected"]),
            drc_clean=bool(data["drc_clean"]),
            total_hs_vias=int(data["total_hs_vias"]),
            vias_per_net=float(data["vias_per_net"]),
            total_wirelength_mm=float(data["total_wirelength_mm"]),
            layer_wirelength_mm={str(k): float(v) for k, v in dict(raw_layer_wl).items()},
            inner_stripline_share_pct=float(data.get("inner_stripline_share_pct", 0.0)),
            non_obtuse_bends=int(data.get("non_obtuse_bends", 0)),
            se_within_10pct_pct=float(data.get("se_within_10pct_pct", 0.0)),
            diff_within_10pct_pct=float(data.get("diff_within_10pct_pct", 0.0)),
            worst_multi_next_pct=float(data.get("worst_multi_next_pct", 0.0)),
            sk1_ps=float(data.get("sk1_ps", 0.0)),
            sk2_ps=float(data.get("sk2_ps", 0.0)),
            sk3_ps=float(data.get("sk3_ps", 0.0)),
            placement_density_score_100=float(data.get("placement_density_score_100", 0.0)),
            routing_density_score_100=float(data.get("routing_density_score_100", 0.0)),
            routing_quality_score_100=float(data.get("routing_quality_score_100", 0.0)),
            em_si_score_100=float(data.get("em_si_score_100", 0.0)),
            composite_score_100=float(data.get("composite_score_100", 0.0)),
            runtime_s=float(data.get("runtime_s", 0.0)),
            rl_reward=float(data.get("rl_reward", 0.0)),
        )


@dataclass(frozen=True)
class RLTrajectoryRecord:
    """Single contextual-bandit / RL episode record `(state, action, outcome, advantage)`."""

    case_id: str
    pass_id: Union[str, int]
    state: RLStateFeatures
    action: RLActionParams
    outcome: RLOutcomeMetrics
    counterfactual_advantage_vs_pass1: float = 0.0
    routed_pcb_path: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "case_id": str(self.case_id),
            "pass_id": self.pass_id if isinstance(self.pass_id, int) else str(self.pass_id),
            "state": self.state.to_dict(),
            "action": self.action.to_dict(),
            "outcome": self.outcome.to_dict(),
            "counterfactual_advantage_vs_pass1": float(self.counterfactual_advantage_vs_pass1),
            "routed_pcb_path": str(self.routed_pcb_path),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "RLTrajectoryRecord":
        raw_pid = data["pass_id"]
        pid: Union[str, int] = raw_pid if isinstance(raw_pid, int) and not isinstance(raw_pid, bool) else str(raw_pid)
        return cls(
            case_id=str(data["case_id"]),
            pass_id=pid,
            state=RLStateFeatures.from_dict(data["state"]),
            action=RLActionParams.from_dict(data["action"]),
            outcome=RLOutcomeMetrics.from_dict(data["outcome"]),
            counterfactual_advantage_vs_pass1=float(data.get("counterfactual_advantage_vs_pass1", 0.0)),
            routed_pcb_path=str(data.get("routed_pcb_path", "")),
        )


@dataclass(frozen=True)
class RLTestcaseManifest:
    """Top-level manifest container for the 26-case RL benchmark database."""

    cases: Tuple[RLTestcaseSpec, ...]
    schema_version: str = "1.0"
    dataset_name: str = "ddr_router_rl_testcase_db_v1"

    @property
    def total_cases(self) -> int:
        return len(self.cases)

    def by_id(self) -> Dict[str, RLTestcaseSpec]:
        return {c.case_id: c for c in self.cases}

    def to_dict(self) -> Dict[str, Any]:
        by_stackup: Dict[str, int] = {}
        by_family: Dict[str, int] = {}
        for c in self.cases:
            by_stackup[c.stackup_preset] = by_stackup.get(c.stackup_preset, 0) + 1
            by_family[c.family] = by_family.get(c.family, 0) + 1
        return {
            "schema_version": str(self.schema_version),
            "dataset_name": str(self.dataset_name),
            "total_cases": len(self.cases),
            "counts_by_family": by_family,
            "counts_by_stackup": by_stackup,
            "cases": [c.to_dict() for c in self.cases],
        }

    @classmethod
    def from_dict(cls, data: Union[Mapping[str, Any], Sequence[Mapping[str, Any]]]) -> "RLTestcaseManifest":
        if isinstance(data, Sequence):
            return cls(cases=tuple(RLTestcaseSpec.from_dict(item) for item in data))
        raw_cases = data.get("cases", ())
        return cls(
            cases=tuple(RLTestcaseSpec.from_dict(item) for item in raw_cases),
            schema_version=str(data.get("schema_version", "1.0")),
            dataset_name=str(data.get("dataset_name", "ddr_router_rl_testcase_db_v1")),
        )

    def save_json(self, path: Union[str, Path]) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return out

    @classmethod
    def load_json(cls, path: Union[str, Path]) -> "RLTestcaseManifest":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(raw)


def save_trajectories_jsonl(
    records: Iterable[RLTrajectoryRecord],
    path: Union[str, Path],
) -> Path:
    """Write a sequence of `RLTrajectoryRecord` entries to JSON Lines format."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(rec.to_dict(), separators=(",", ":")) for rec in records]
    out.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return out


def load_trajectories_jsonl(path: Union[str, Path]) -> List[RLTrajectoryRecord]:
    """Load `RLTrajectoryRecord` entries from a JSON Lines file."""
    p = Path(path)
    records: List[RLTrajectoryRecord] = []
    for line in p.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s:
            records.append(RLTrajectoryRecord.from_dict(json.loads(s)))
    return records
