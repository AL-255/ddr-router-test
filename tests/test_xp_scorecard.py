"""Unit & integration tests for benchmarks/generate_xp_scorecard.py."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = REPO_ROOT / "benchmarks"
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from generate_xp_scorecard import (
    _infer_meta_from_path,
    _infer_tier_from_path,
    evaluate_board_scorecard,
    generate_scorecard,
    render_scorecard_markdown,
)


def test_infer_meta_from_path() -> None:
    assert _infer_meta_from_path(Path("baseline/zynq7020_ddr3_baseline.kicad_pcb")) == (
        "baseline", "fly_by", "JLC04161H-3313", False
    )
    assert _infer_meta_from_path(Path("examples/zynq7020_ddr3_routed_flyby_7628.kicad_pcb")) == (
        "flyby_7628", "fly_by", "JLC04161H-7628", True
    )
    assert _infer_meta_from_path(Path("examples/zynq7020_ddr3_routed_t_topology.kicad_pcb")) == (
        "t_topology", "t_topology", "JLC04161H-3313", True
    )
    assert _infer_meta_from_path(Path("examples/zynq7020_ddr3_routed_daisy_chain.kicad_pcb")) == (
        "daisy_chain", "daisy_chain", "JLC04161H-3313", True
    )
    assert _infer_meta_from_path(Path("examples/zynq7020_ddr3_routed_star.kicad_pcb")) == (
        "star", "star", "JLC04161H-3313", True
    )
    assert _infer_meta_from_path(Path("examples/zynq7020_ddr3_routed_multidrop.kicad_pcb")) == (
        "multidrop", "multidrop", "JLC04161H-3313", True
    )


def test_scorecard_evaluates_baseline_and_writes_md_json(tmp_path: Path) -> None:
    baseline_pcb = REPO_ROOT / "baseline" / "zynq7020_ddr3_baseline.kicad_pcb"
    if not baseline_pcb.exists():
        pytest.skip("baseline PCB not present")

    out_md = tmp_path / "scorecard.md"
    out_json = tmp_path / "scorecard.json"
    rows = generate_scorecard(
        [(baseline_pcb, "baseline", "fly_by", "JLC04161H-3313", False)],
        out_md=out_md,
        out_json=out_json,
        run_drc=True,
    )
    assert len(rows) == 1
    r = rows[0]
    assert r.ddr_net_count == 71
    assert r.drc_errors == 0
    assert r.drc_unconnected == 0
    assert r.byte_lanes_total == 44
    assert r.byte_lanes_le2 == 44
    assert r.nominal_width_pct >= 90.0
    assert r.outer_layer_length_mm > 500.0
    assert len(r.diff_pairs) == 5  # CK + DQS0..3
    assert "SK-1" in r.sk_summary and "SK-2" in r.sk_summary

    assert out_md.exists() and out_json.exists()
    md_text = out_md.read_text(encoding="utf-8")
    assert "# XP DDR3L Benchmark Scorecard (6-Tier Comparison)" in md_text
    assert "| Tier | Board | Profile |" in md_text
    assert "`baseline`" in md_text
    assert "SK-1..SK-9" in md_text

    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert len(payload["boards"]) == 1
    assert payload["boards"][0]["label"] == "baseline"
    assert payload["boards"][0]["tier"] == "baseline"
    assert payload["boards"][0]["profile"] == "zynq7020_2x"
    assert payload["boards"][0]["dram_count"] == 2
    assert payload["boards"][0]["ddr_net_count"] == 71


def test_5tier_discovery_and_tier_classification() -> None:
    assert _infer_tier_from_path(Path("examples/legacy_v1/zynq7020_ddr3_v1_flyby_orig.kicad_pcb")) == "legacy_v1_orig"
    assert _infer_tier_from_path(Path("examples/legacy_v1/zynq7020_ddr3_v1_flyby_matched.kicad_pcb")) == "legacy_v1_matched"
    assert _infer_tier_from_path(Path("baseline/zynq7020_ddr3_baseline.kicad_pcb")) == "baseline"
    assert _infer_tier_from_path(Path("baseline_codex/results/flyby_tuned.kicad_pcb")) == "baseline_codex"
    assert _infer_tier_from_path(Path("examples/zynq7020_ddr3_xp_flyby.kicad_pcb")) == "zynq7020_xp"
    assert _infer_tier_from_path(Path("examples/kintex7_7k325t_4x_ddr3_xp_t_topology.kicad_pcb")) == "kintex7_xp"
    lbl, topo, stk, auto = _infer_meta_from_path(Path("examples/kintex7_7k325t_4x_ddr3_xp_t_topology.kicad_pcb"))
    assert (lbl, topo, stk, auto) == ("k7_t_topology", "t_topology", "JLC04161H-3313", True)
