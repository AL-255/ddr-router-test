"""Tests for deterministic multi-DRAM ACC/CK/RST connector across all 5 topologies."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from ddr_router.config.presets import build_preset_config
from ddr_router.io.kicad_reader import read_kicad_pcb
from ddr_router.io.kicad_writer import write_kicad_pcb
from ddr_router.io.sexp_codec import dumps_sexp, loads_sexp
from ddr_router.model.solution import RoutingSolution
from ddr_router.xp import TopologyMode, XPConfig, count_non_obtuse_bends
from ddr_router.xp.acc_ck_connector import (
    AccCkSynthesisResult,
    synthesize_acc_ck_topology,
)
from ddr_router.xp.bus_untangler import (
    compute_crossing_segments,
    compute_min_copper_clearance,
    compute_min_hole_clearance,
)
from ddr_router.xp.ordered_escape import run_ordered_escape
from ddr_router.xp.sketch_planner import plan_sketch_corridors

REPO_ROOT = Path(__file__).resolve().parent.parent
ZYNQ_PCB = REPO_ROOT / "examples" / "zynq7020_ddr3_unrouted.kicad_pcb"
ZYNQ_PRO = REPO_ROOT / "examples" / "zynq7020_ddr3_unrouted.kicad_pro"
KICAD_CLI = Path(r"C:\Program Files\KiCad\10.0\bin\kicad-cli.exe")
TOPOLOGIES: tuple[TopologyMode, ...] = (
    "fly_by",
    "t_topology",
    "daisy_chain",
    "star",
    "multidrop",
)


@pytest.mark.parametrize("topo", TOPOLOGIES)
def test_zynq_acc_ck_connector_all_5_topologies(topo: TopologyMode) -> None:
    if not ZYNQ_PCB.exists():
        pytest.skip(f"Missing board: {ZYNQ_PCB}")
    board = read_kicad_pcb(ZYNQ_PCB)
    rcfg = build_preset_config("JLC04161H-3313", "50_100")
    xcfg = XPConfig.from_router_config(rcfg)
    xcfg.topology_mode = topo
    esc = run_ordered_escape(board, config=rcfg, xp_config=xcfg)
    plan = plan_sketch_corridors(board, rcfg, xcfg, esc, topology_mode=topo)

    res = synthesize_acc_ck_topology(board, esc, plan, xcfg, topology_mode=topo)
    assert isinstance(res, AccCkSynthesisResult)
    assert res.topology_mode == topo
    assert len(res.routed_net_ids) == 27
    assert res.unrouted_net_ids == set()
    assert res.dram_refs == ("U2", "U3")

    bad_b, tot_b = count_non_obtuse_bends(res.segments)
    assert bad_b == 0, f"{topo}: found {bad_b}/{tot_b} non-obtuse bends"
    assert res.right_angle_count == 0

    crossings = compute_crossing_segments(res.segments)
    assert crossings == [], f"{topo}: found {len(crossings)} crossings: {crossings[:3]}"

    if topo in ("t_topology", "star"):
        assert res.sk9_max_mm == 0.0, f"{topo}: SK-9 mismatch = {res.sk9_max_mm}"
        assert len(res.t_split_plans) >= 1
    else:
        assert len(res.comb_plans) == 2
        assert res.vtt_plan is not None

    all_vias = list(res.vias) + list(res.stitching_vias)
    min_hole = compute_min_hole_clearance(all_vias)
    assert min_hole >= xcfg.min_via_hole_clearance_mm - 1e-3, (
        f"{topo}: min_hole={min_hole:.4f} < {xcfg.min_via_hole_clearance_mm}"
    )

    min_cu, desc = compute_min_copper_clearance(res.segments, all_vias)
    assert min_cu >= xcfg.min_clearance_mm - 1e-3, (
        f"{topo}: min_cu={min_cu:.4f} < {xcfg.min_clearance_mm} at {desc}"
    )


def test_zynq_flyby_acc_ck_kicad10_drc_clean_copper(tmp_path: Path) -> None:
    if not KICAD_CLI.exists() or not ZYNQ_PCB.exists() or not ZYNQ_PRO.exists():
        pytest.skip("KiCad 10 CLI or unrouted board missing")
    board = read_kicad_pcb(ZYNQ_PCB)
    rcfg = build_preset_config("JLC04161H-3313", "50_100")
    xcfg = XPConfig.from_router_config(rcfg)
    esc = run_ordered_escape(board, config=rcfg, xp_config=xcfg)
    plan = plan_sketch_corridors(board, rcfg, xcfg, esc, topology_mode="fly_by")
    res = synthesize_acc_ck_topology(board, esc, plan, xcfg, topology_mode="fly_by")

    # Strip existing footprints/tracks to validate pure ACC/CK copper geometry under exact JLC rules
    tree = loads_sexp(ZYNQ_PCB.read_text(encoding="utf-8"))
    clean_tree = [
        node
        for node in tree
        if not (isinstance(node, list) and node and str(node[0]) in ("footprint", "segment", "arc", "via"))
    ]
    clean_in = tmp_path / "clean_zynq_jlc.kicad_pcb"
    clean_in.write_text(dumps_sexp(clean_tree), encoding="utf-8")

    out_pcb = tmp_path / "acc_ck_flyby_drc.kicad_pcb"
    shutil.copy2(ZYNQ_PRO, out_pcb.with_suffix(".kicad_pro"))
    write_kicad_pcb(
        clean_in,
        out_pcb,
        RoutingSolution(
            routed_net_ids=res.routed_net_ids,
            segments=res.segments,
            vias=list(res.vias) + list(res.stitching_vias),
            replace_existing_ddr_copper=True,
        ),
    )
    out_json = out_pcb.with_suffix(".drc.json")
    subprocess.run(
        [
            str(KICAD_CLI), "pcb", "drc",
            "--format", "json",
            "--severity-all",
            "--refill-zones",
            "--output", str(out_json),
            str(out_pcb),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    data = json.loads(out_json.read_text(encoding="utf-8"))
    errs = [v for v in data.get("violations", []) if v.get("severity") == "error"]
    assert errs == [], f"fly_by KiCad 10 DRC errors ({len(errs)}): {errs[:5]}"
