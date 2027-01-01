"""End-to-end integration tests for the 4D DDR PCB evaluation engine, CLI, and plots."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from ddr_router.eval.catalog import build_catalog, get_board, list_boards
from ddr_router.eval.evaluator import (
    evaluate_boards,
    load_evaluation_json,
    merge_evaluation_jsons,
    write_evaluation_csv,
    write_evaluation_json,
)
from ddr_router.eval.visualizer import (
    _boxes_overlap,
    _place_non_overlapping_annotations,
    generate_evaluation_plots,
    load_evaluation_results,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _snapshot_readonly_catalog_dirs() -> Dict[str, Tuple[int, int]]:
    """Snapshot all catalog readonly board directories under baseline_codex/."""
    watched_dirs = (
        REPO_ROOT / "baseline_codex" / "results",
        REPO_ROOT / "baseline_codex" / "kintex7" / "results",
        REPO_ROOT / "baseline_codex" / "kintex7" / "compact" / "results",
    )
    snap: Dict[str, Tuple[int, int]] = {}
    for d in watched_dirs:
        if not d.exists():
            continue
        for p in sorted(d.rglob("*")):
            if p.is_file():
                st = p.stat()
                snap[str(p.relative_to(REPO_ROOT))] = (st.st_size, st.st_mtime_ns)
    return snap


def test_catalog_discovers_all_46_boards_and_resolves_pro_paths() -> None:
    all_specs = list_boards("all")
    t1_specs = list_boards("zynq7020")
    t2_specs = list_boards("kintex7")

    # The 21 external reference experiments are distributed separately.
    assert sum("baseline_codex" not in s.pcb_path for s in t1_specs) == 20
    assert sum("baseline_codex" not in s.pcb_path for s in t2_specs) == 5
    assert len(all_specs) == len(t1_specs) + len(t2_specs)
    if (REPO_ROOT / "baseline_codex/results").is_dir() and (REPO_ROOT / "baseline_codex/kintex7").is_dir():
        assert (len(t1_specs), len(t2_specs)) == (25, 21)
    assert len({s.board_id for s in all_specs}) == len(all_specs)
    assert len({s.pcb_path for s in all_specs}) == len(all_specs)

    for sp in all_specs:
        assert sp.pcb_file.is_file(), f"Missing PCB file for {sp.board_id}: {sp.pcb_path}"
        assert sp.pro_file is not None and sp.pro_file.is_file(), (
            f"Missing resolved .kicad_pro for {sp.board_id}: {sp.pro_path}"
        )
        if "baseline_codex" in sp.pcb_path.lower():
            assert sp.readonly is True, f"baseline_codex board must be readonly: {sp.board_id}"

    # Verify lookup by board_id and by path (including new compact Zynq-7020 boards)
    sp_by_id = get_board("zynq_xp_flyby")
    sp_by_path = get_board(sp_by_id.pcb_path)
    assert sp_by_id == sp_by_path
    sp_compact = get_board("zynq_xp_compact_46x45_t_topology")
    assert sp_compact.tier == "xp_compact"
    assert len(build_catalog()) == len(all_specs)


def test_end_to_end_evaluate_boards_json_csv_pareto_and_plots(tmp_path: Path) -> None:
    before_snap = _snapshot_readonly_catalog_dirs()

    sample_ids = [
        "zynq_baseline",
        "zynq_xp_flyby",
        "kintex7_xp_flyby",
        "kintex7_compact_58x55_guided_tuned",
    ]
    external = sample_ids[-1] in {sp.board_id for sp in list_boards("kintex7")}
    if not external:
        sample_ids[-1] = "kintex7_xp_t_topology"
    specs = [get_board(bid) for bid in sample_ids]
    results = evaluate_boards(specs, workers=1, run_drc=False, rank_pareto_by_task=True)
    assert len(results) == 4

    by_id = {r.spec.board_id: r for r in results}

    # 1. Verify uncontrolled-via-length (#326) & connectivity contracts
    for r in results:
        rq = r.routing_quality
        assert rq.via_controlled_length_assumed is False
        assert rq.sk1_worst_diff_pair_mm >= 0.0
        assert rq.sk2_worst_byte_dq_dqs_mm >= 0.0
        assert rq.acc_ck_worst_mm >= 0.0
        assert rq.sk1_worst_via_diff >= 0
        assert rq.sk2_worst_via_diff >= 0
        assert rq.acc_ck_worst_via_diff >= 0
        assert isinstance(rq.memory_spec_summary, str) and len(rq.memory_spec_summary) > 0
        assert 0.0 <= r.composite_score_100 <= 100.0
        assert len(r.errors) == 0

        # Outline polygons populated with closed exterior rings
        rd = r.routing_density
        assert len(rd.aabb_outline.rings) >= 1
        assert len(rd.hull_outline.rings) >= 1
        assert len(rd.alpha_outline.rings) >= 1
        assert rd.routing_aabb_area_mm2 + 1e-2 >= rd.routing_hull_area_mm2

        # Genuine 2D Laplace PDE + MTL modal EM metrics sanity
        em = r.em_crosstalk_impedance
        assert 42.0 <= em.se_nominal_z0_ohm <= 60.0
        assert 88.0 <= em.diff_nominal_zdiff_ohm <= 112.0
        assert em.worst_pair_next_mv > 0.0
        assert em.worst_victim_multi_next_mv + 1e-3 >= em.worst_pair_next_mv
        assert em.worst_s31_800mhz_db < 0.0

    # Zynq manual baseline uses In2.Cu jumpers yet connects all 125 paths
    assert by_id["zynq_baseline"].routing_quality.inner_plane_hs_mm > 300.0
    assert by_id["zynq_baseline"].routing_quality.paths_found == 125
    assert by_id["zynq_xp_flyby"].routing_quality.inner_plane_hs_mm == 0.0
    assert by_id["zynq_xp_flyby"].routing_quality.paths_found == 125
    assert by_id["kintex7_xp_flyby"].routing_quality.paths_found == 223
    assert by_id[sample_ids[-1]].routing_quality.paths_found == 223

    # Kintex-7 compact 58x55 must have strictly higher placement density than 108x80
    if external:
        pd_58 = by_id["kintex7_compact_58x55_guided_tuned"].placement_density
        pd_108 = by_id["kintex7_xp_flyby"].placement_density
        assert pd_58.board_placement_density_pct > pd_108.board_placement_density_pct
        assert pd_58.placement_density_score_100 > pd_108.placement_density_score_100

    # At least one Pareto-optimal board per task
    assert any(r.pareto_optimal for r in results if r.spec.task == "zynq7020")
    assert any(r.pareto_optimal for r in results if r.spec.task == "kintex7")

    # 2. JSON / CSV serialization & merge round-trip
    t1_json = write_evaluation_json(
        [r for r in results if r.spec.task == "zynq7020"],
        tmp_path / "t1.json",
    )
    t2_json = write_evaluation_json(
        [r for r in results if r.spec.task == "kintex7"],
        tmp_path / "t2.json",
    )
    merged = merge_evaluation_jsons(
        [t1_json, t2_json],
        tmp_path / "merged.json",
        tmp_path / "merged.csv",
    )
    assert len(merged) == 4
    reloaded_a = load_evaluation_json(tmp_path / "merged.json")
    reloaded_b = load_evaluation_results(t1_json, t2_json)
    assert [r.spec.board_id for r in reloaded_a] == sample_ids
    assert [r.spec.board_id for r in reloaded_b] == sample_ids

    csv_path = write_evaluation_csv(results, tmp_path / "direct.csv")
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 4
    assert "rq_sk1_worst_diff_pair_mm" in rows[0]
    assert "rq_meets_jedec_ddr3l_1066_window" in rows[0]

    # 3. Generate all 6 board-driven dark-theme visualizations & verify dark background + dimensions
    plots_dir = tmp_path / "eval_plots"
    plot_map = generate_evaluation_plots(results, plots_dir, dpi=130)
    expected_keys = {
        "task1_zynq7020_dashboard",
        "task1_zynq7020_pareto_push",
        "task2_kintex7_dashboard",
        "task2_density_vs_em_pareto",
        "routing_area_outlines_gallery",
        "routing_channel_heatmap_gallery",
    }
    assert set(plot_map.keys()) == expected_keys
    for key, png_path in plot_map.items():
        assert png_path.is_file() and png_path.stat().st_size > 25_000, f"Empty plot {key}"
        with Image.open(png_path) as img:
            w, h = img.size
            assert w >= 1200 and h >= 700, f"Unexpected dimensions for {key}: {(w, h)}"
            rgb = img.convert("RGB")
            r0, g0, b0 = rgb.getpixel((6, 6))
            assert r0 < 35 and g0 < 40 and b0 < 45, (
                f"Plot {key} corner is not dark theme: {(r0, g0, b0)}"
            )

    # 4. Strictly read-only guarantee on catalog baseline_codex results directories
    after_snap = _snapshot_readonly_catalog_dirs()
    assert before_snap == after_snap, "baseline_codex results directory was modified during evaluation!"


def test_pareto_annotation_collision_avoidance_zero_overlap() -> None:
    """Verify deterministic label placement produces zero overlapping callouts on tight clusters."""
    fig, ax = plt.subplots(figsize=(8.0, 6.0), dpi=150)
    try:
        # Simulate 8 tightly clustered points sharing identical X values (like five 58x55 boards)
        pts = [
            (56.36, 12.1),
            (56.36, 12.5),
            (56.36, 13.0),
            (56.36, 13.6),
            (56.36, 14.2),
            (20.81, 15.0),
            (20.81, 15.5),
            (39.02, 11.4),
        ]
        ax.set_xlim(14.0, 66.0)
        ax.set_ylim(8.0, 20.0)
        radii = [10.0] * len(pts)
        items = [
            (i, f"★ 58x55_var_{i} (Δv=0)", "#3fb950", i % 2 == 0)
            for i in range(len(pts))
        ]
        boxes = _place_non_overlapping_annotations(fig, ax, pts, radii, items)
        assert len(boxes) == len(pts)
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                assert not _boxes_overlap(boxes[i], boxes[j], pad=1.0), (
                    f"Callout boxes {i} and {j} overlapped: {boxes[i]} vs {boxes[j]}"
                )
    finally:
        plt.close(fig)


def test_cli_evaluate_subcommand_help_and_single_board_no_drc(tmp_path: Path) -> None:
    help_proc = subprocess.run(
        [sys.executable, "-m", "ddr_router.cli", "evaluate", "--help"],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert help_proc.returncode == 0
    assert "--task" in help_proc.stdout
    assert "--plots" in help_proc.stdout
    assert "--no-drc" in help_proc.stdout

    run_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "ddr_router.cli",
            "evaluate",
            "--board",
            "zynq_xp_flyby",
            "--no-drc",
            "--workers",
            "1",
            "--output-dir",
            str(tmp_path),
            "--plots",
        ],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert run_proc.returncode == 0, f"CLI evaluate failed: {run_proc.stderr}"
    summary = json.loads(run_proc.stdout)
    assert summary["board_count"] == 1
    assert Path(summary["json_path"]).is_file()
    assert Path(summary["csv_path"]).is_file()
    assert "task1_zynq7020_dashboard" in summary["plots"]
    assert Path(summary["plots"]["task1_zynq7020_dashboard"]).is_file()
    b0 = summary["boards"][0]
    assert b0["board_id"] == "zynq_xp_flyby"
    assert "sk1_worst_diff_pair_mm" in b0
    assert "meets_jedec_ddr3l_1066_window" in b0


def test_persisted_benchmark_datasets_and_plots_consistency_if_present() -> None:
    """When full 46-board benchmark outputs exist, lock 1:1 parity, monotonicity, EM, and 7 PNGs."""
    bench = REPO_ROOT / "benchmarks"
    merged_json = bench / "evaluation_results.json"
    merged_csv = bench / "evaluation_results.csv"
    t1_json = bench / "eval_task1_zynq7020.json"
    t2_json = bench / "eval_task2_kintex7.json"

    if not (merged_json.is_file() and merged_csv.is_file() and t1_json.is_file() and t2_json.is_file()):
        return

    t1 = load_evaluation_json(t1_json)
    t2 = load_evaluation_json(t2_json)
    all_res = load_evaluation_json(merged_json)
    assert len(t1) == 25
    assert len(t2) == 21
    assert len(all_res) == 46

    by_id = {r.spec.board_id: r for r in all_res}
    for sub in (*t1, *t2):
        m = by_id[sub.spec.board_id]
        assert abs(m.composite_score_100 - sub.composite_score_100) < 1e-3
        assert m.routing_quality.drc_errors == sub.routing_quality.drc_errors
        assert m.routing_quality.via_controlled_length_assumed is False

    # CSV 1:1 parity
    with merged_csv.open("r", encoding="utf-8", newline="") as fh:
        csv_rows = list(csv.DictReader(fh))
    assert len(csv_rows) == 46
    for row in csv_rows:
        bid = row["board_id"]
        assert bid in by_id
        assert abs(float(row["composite_score_100"]) - by_id[bid].composite_score_100) < 1e-2

    # Upgraded 3313 Zynq-7020 XP + Compact boards: 0/0 dual DRC, SPEC-1=0.00mm/0v, Byte Δv=0, >=93% 2D-EM Z0, >70.930 composite
    upgraded_z7_3313 = [
        r
        for r in t1
        if r.spec.tier in ("xp", "xp_compact") and r.spec.stackup == "JLC04161H-3313"
    ]
    assert len(upgraded_z7_3313) == 10
    for r in upgraded_z7_3313:
        rq = r.routing_quality
        em = r.em_crosstalk_impedance
        assert rq.drc_clean and rq.drc_errors == 0 and rq.drc_unconnected == 0
        assert rq.drc_as_saved_errors == 0 and rq.drc_as_saved_unconnected == 0
        assert rq.sk1_mem_spec_pass and rq.sk1_worst_diff_pair_mm <= 0.25 and rq.sk1_worst_via_diff == 0
        assert rq.sk2_worst_via_diff == 0 and rq.sk2_max_byte_vias <= 2
        assert rq.acc_ck_max_path_vias <= 4
        assert rq.wl_ug933_strict_pass is True
        assert em.overall_impedance_within_10pct_pct >= 93.0
        assert em.se_within_10pct_length_pct >= 93.0
        assert em.diff_within_10pct_length_pct >= 93.0
        assert r.composite_score_100 > 70.930

    # Zynq-7020 compact placement density monotonicity: 43x43 > 45x43 > 46x45 > 52x50 > 72x64
    z_43 = by_id["zynq_xp_compact_43x43_flyby"].placement_density.board_placement_density_pct
    z_45 = by_id["zynq_xp_compact_45x43_flyby"].placement_density.board_placement_density_pct
    z_46 = by_id["zynq_xp_compact_46x45_flyby"].placement_density.board_placement_density_pct
    z_52 = by_id["zynq_xp_compact_52x50_flyby"].placement_density.board_placement_density_pct
    z_72 = by_id["zynq_xp_flyby"].placement_density.board_placement_density_pct
    assert z_43 > z_45 > z_46 > z_52 > z_72

    # Kintex-7 compact placement density monotonicity: 58x55 > 72x64 > 80x68 > 108x80
    d_58 = by_id["kintex7_compact_58x55_routed"].placement_density.board_placement_density_pct
    d_72 = by_id["kintex7_compact_72x64_routed"].placement_density.board_placement_density_pct
    d_80 = by_id["kintex7_compact_80x68_routed"].placement_density.board_placement_density_pct
    d_108 = by_id["kintex7_xp_flyby"].placement_density.board_placement_density_pct
    assert d_58 > d_72 > d_80 > d_108

    # All 7 required dark-theme PNG figures exist and decode cleanly
    plots_dir = bench / "eval_plots"
    for fname in (
        "em_cross_section_fields.png",
        "task1_zynq7020_dashboard.png",
        "task1_zynq7020_pareto_push.png",
        "task2_kintex7_dashboard.png",
        "task2_density_vs_em_pareto.png",
        "routing_area_outlines_gallery.png",
        "routing_channel_heatmap_gallery.png",
    ):
        fpath = plots_dir / fname
        assert fpath.is_file() and fpath.stat().st_size > 30_000, f"Missing plot: {fpath}"
        with Image.open(fpath) as im:
            w, h = im.size
            assert w >= 1600 and h >= 900
