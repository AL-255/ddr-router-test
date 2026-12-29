"""Automated benchmarking harness comparing ddr_router topologies vs manual baseline."""

from __future__ import annotations

import copy
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Literal, Optional, Sequence, Union

from ..config.presets import build_preset_config
from ..config.schema import RouterConfig
from .hs_auditor import HighSpeedAuditReport, audit_kicad_pcb
from .kicad_drc import DRCReport, run_kicad_drc

if TYPE_CHECKING:
    from ..pipeline import PipelineOptions

TopologyName = Literal["fly_by", "t_topology", "daisy_chain", "star", "multidrop"]


@dataclass
class BenchmarkEntry:
    """Quantitative scorecard row for one routed board (manual baseline or automated run)."""

    label: str
    topology_mode: str
    stackup_preset: str
    pcb_path: str
    runtime_s: Optional[float]
    ddr_net_count: int
    unrouted_nets: int
    drc_errors: Optional[int]
    drc_unconnected: Optional[int]
    max_vias_per_net: int
    mean_vias_per_net: float
    spacing_compliance_pct: float
    spacing_violations: int
    return_path_violations: int
    stub_violations: int
    worst_diff_skew_ps: Optional[float]
    worst_dq_dqs_skew_ps: Optional[float]
    worst_acc_ck_skew_ps: Optional[float]
    write_leveling_passed: Optional[bool]
    total_wirelength_mm: float
    overall_passed: bool


@dataclass
class BenchmarkSuiteResult:
    """Side-by-side comparison scorecard between manual baseline and automated router runs."""

    baseline: BenchmarkEntry
    automated: List[BenchmarkEntry] = field(default_factory=list)
    stripped_pcb_path: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "baseline": asdict(self.baseline),
            "automated": [asdict(e) for e in self.automated],
            "stripped_pcb_path": self.stripped_pcb_path,
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    def to_markdown(self) -> str:
        """Render a GitHub-flavored Markdown comparison table."""
        rows = [self.baseline] + list(self.automated)
        headers = [
            "Variant",
            "Topology",
            "DRC Err/Unc",
            "Max/Mean Vias",
            "3W Compl.",
            "Ret-Path Viol.",
            "Diff Skew (ps)",
            "DQ-DQS (ps)",
            "ACC-CK (ps)",
            "WL (CK>=DQS)",
            "Wirelen (mm)",
            "Time (s)",
            "Pass",
        ]
        lines = [
            "# Automated DDR Router vs Manual Baseline Benchmark Scorecard",
            "",
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join(["---"] * len(headers)) + " |",
        ]
        for r in rows:
            drc_str = (
                f"{r.drc_errors}/{r.drc_unconnected}"
                if r.drc_errors is not None
                else "skipped"
            )
            diff_str = f"{r.worst_diff_skew_ps:.2f}" if r.worst_diff_skew_ps is not None else "—"
            dq_str = f"{r.worst_dq_dqs_skew_ps:.2f}" if r.worst_dq_dqs_skew_ps is not None else "—"
            acc_str = f"{r.worst_acc_ck_skew_ps:.2f}" if r.worst_acc_ck_skew_ps is not None else "—"
            wl_str = (
                "PASS"
                if r.write_leveling_passed is True
                else ("FAIL" if r.write_leveling_passed is False else "—")
            )
            rt_str = f"{r.runtime_s:.2f}" if r.runtime_s is not None else "manual"
            pass_str = "PASS" if r.overall_passed else "FAIL"
            cells = [
                r.label,
                r.topology_mode,
                drc_str,
                f"{r.max_vias_per_net}/{r.mean_vias_per_net:.2f}",
                f"{r.spacing_compliance_pct:.1f}%",
                str(r.return_path_violations),
                diff_str,
                dq_str,
                acc_str,
                wl_str,
                f"{r.total_wirelength_mm:.1f}",
                rt_str,
                pass_str,
            ]
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
        return "\n".join(lines)


def _entry_from_audit(
    *,
    label: str,
    pcb_path: Path,
    audit: HighSpeedAuditReport,
    drc: Optional[DRCReport],
    runtime_s: Optional[float],
    unrouted_nets: int = 0,
) -> BenchmarkEntry:
    sk1 = [c.measured_ps for c in audit.skew_checks if c.rule_id == "SK-1"]
    sk2 = [c.measured_ps for c in audit.skew_checks if c.rule_id == "SK-2"]
    sk3 = [c.measured_ps for c in audit.skew_checks if c.rule_id == "SK-3"]
    sk4 = [c.passed for c in audit.skew_checks if c.rule_id == "SK-4"]
    total_wl = sum(m.total_length_mm for m in audit.net_metrics.values())
    drc_ok = True if drc is None else drc.passed
    return BenchmarkEntry(
        label=label,
        topology_mode=audit.topology_mode,
        stackup_preset=audit.stackup_preset,
        pcb_path=str(pcb_path),
        runtime_s=round(runtime_s, 3) if runtime_s is not None else None,
        ddr_net_count=audit.ddr_net_count,
        unrouted_nets=unrouted_nets,
        drc_errors=drc.error_count if drc is not None else None,
        drc_unconnected=drc.unconnected_count if drc is not None else None,
        max_vias_per_net=audit.max_vias_observed,
        mean_vias_per_net=audit.mean_vias_observed,
        spacing_compliance_pct=audit.spacing_compliance_pct,
        spacing_violations=len(audit.spacing_violations),
        return_path_violations=len(audit.return_path_violations),
        stub_violations=len(audit.stub_violations),
        worst_diff_skew_ps=round(max(sk1), 3) if sk1 else None,
        worst_dq_dqs_skew_ps=round(max(sk2), 3) if sk2 else None,
        worst_acc_ck_skew_ps=round(max(sk3), 3) if sk3 else None,
        write_leveling_passed=all(sk4) if sk4 else None,
        total_wirelength_mm=round(total_wl, 2),
        overall_passed=audit.passed and drc_ok and unrouted_nets == 0,
    )


def run_benchmark_suite(
    baseline_pcb: Union[str, Path],
    output_dir: Union[str, Path],
    *,
    topologies: Sequence[TopologyName] = (
        "fly_by",
        "t_topology",
        "daisy_chain",
        "star",
        "multidrop",
    ),
    stackup_preset: Literal["JLC04161H-3313", "JLC04161H-7628"] = "JLC04161H-3313",
    base_config: Optional[RouterConfig] = None,
    run_drc: bool = True,
    render_views: bool = False,
    pipeline_options: Optional[PipelineOptions] = None,
) -> BenchmarkSuiteResult:
    """Strip DDR copper from ``baseline_pcb``, route across topologies, and score side-by-side."""
    from ..pipeline import (
        PipelineOptions,
        run_ddr_routing_pipeline,
        strip_ddr_copper_from_pcb,
    )

    base_path = Path(baseline_pcb)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    base_cfg = (
        copy.deepcopy(base_config)
        if base_config is not None
        else build_preset_config(stackup_preset, "50_100", "fly_by")
    )

    # 1. Audit manual baseline as ground truth
    base_audit = audit_kicad_pcb(base_path, base_cfg)
    base_drc = run_kicad_drc(base_path) if run_drc else None
    baseline_entry = _entry_from_audit(
        label="Manual Baseline",
        pcb_path=base_path,
        audit=base_audit,
        drc=base_drc,
        runtime_s=None,
        unrouted_nets=base_drc.unconnected_count if base_drc is not None else 0,
    )

    # 2. Strip DDR copper from baseline to create a fair unrouted starting board
    stripped_path = out_dir / f"{base_path.stem}_stripped.kicad_pcb"
    strip_ddr_copper_from_pcb(base_path, stripped_path, base_cfg)

    # 3. Route across each requested topology
    automated_entries: List[BenchmarkEntry] = []
    for topo in topologies:
        topo_cfg = copy.deepcopy(base_cfg)
        topo_cfg.topology.addr_cmd_ctrl_clock.mode = topo
        opts = (
            copy.deepcopy(pipeline_options)
            if pipeline_options is not None
            else PipelineOptions()
        )
        opts.run_drc = run_drc
        opts.strip_existing_ddr_copper = False
        if render_views:
            opts.render_dir = out_dir / "renders" / topo

        routed_pcb = out_dir / f"routed_{topo}.kicad_pcb"
        res = run_ddr_routing_pipeline(stripped_path, routed_pcb, topo_cfg, opts)
        automated_entries.append(
            _entry_from_audit(
                label=f"Auto ({topo})",
                pcb_path=routed_pcb,
                audit=res.audit_report,
                drc=res.drc_report,
                runtime_s=res.runtime_s,
                unrouted_nets=len(res.detail_report.unrouted_net_ids),
            )
        )

    suite = BenchmarkSuiteResult(
        baseline=baseline_entry,
        automated=automated_entries,
        stripped_pcb_path=str(stripped_path),
    )

    # Emit Markdown and JSON scorecards
    (out_dir / "benchmark_scorecard.md").write_text(suite.to_markdown(), encoding="utf-8")
    (out_dir / "benchmark_scorecard.json").write_text(suite.to_json(), encoding="utf-8")
    return suite
