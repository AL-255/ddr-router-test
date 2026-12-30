"""Independent verification suite for the 26-case 2/4/6/8-layer RL testcase & trajectory database."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import pytest

from ddr_router.config.presets import build_preset_config
from ddr_router.eval.em_solver import (
    EPS0,
    MU0,
    build_cross_section,
    solve_2d_laplace_fvm,
    solve_mtl_modal,
)
from ddr_router.eval.placement_density import evaluate_placement_density
from ddr_router.io.kicad_reader import read_kicad_pcb
from ddr_router.rl_dataset import (
    DEFAULT_RL_DB_DIR,
    RLActionParams,
    RLStateFeatures,
    RLTestcaseManifest,
    RLTrajectoryRecord,
    extract_rl_state_features,
    load_trajectories_jsonl,
)
from ddr_router.rl_dataset.feedforward_runner import (
    build_pipeline_options_for_action,
    run_single_feedforward_case,
)
from ddr_router.verify.kicad_drc import run_kicad_drc
from ddr_router.xp.placement_compactor import compact_placement_universal

REPO_ROOT = Path(__file__).resolve().parents[1]
RL_DB_DIR = DEFAULT_RL_DB_DIR
MANIFEST_PATH = RL_DB_DIR / "manifest.json"


def _extract_records_by_case(payload: Any) -> Dict[str, Mapping[str, Any]]:
    """Normalize pass1/pass2 JSON payload into `{case_id: record_dict}`."""
    if isinstance(payload, list):
        items = payload
    elif isinstance(payload, Mapping):
        items = (
            payload.get("records")
            or payload.get("results")
            or payload.get("trajectories")
            or payload.get("cases")
            or []
        )
        if isinstance(items, Mapping):
            items = list(items.values())
    else:
        raise TypeError(f"Unsupported pass results JSON structure: {type(payload)!r}")

    by_case: Dict[str, Mapping[str, Any]] = {}
    for entry in items:
        if not isinstance(entry, Mapping):
            continue
        cid = str(entry.get("case_id", "")).strip()
        if cid:
            by_case[cid] = entry
    return by_case


def _record_rl_reward(entry: Mapping[str, Any]) -> float:
    if "outcome" in entry and isinstance(entry["outcome"], Mapping):
        return float(entry["outcome"]["rl_reward"])
    return float(entry["rl_reward"])


def _record_inner_stripline_share(entry: Mapping[str, Any]) -> float:
    if "outcome" in entry and isinstance(entry["outcome"], Mapping):
        return float(entry["outcome"].get("inner_stripline_share_pct", 0.0))
    return float(entry.get("inner_stripline_share_pct", 0.0))


def _assert_all_numeric_finite(obj: Any, path: str = "root") -> None:
    """Recursively verify every int/float inside a nested dict/list/tuple is finite (no NaN/Inf)."""
    if isinstance(obj, bool) or obj is None or isinstance(obj, str):
        return
    if isinstance(obj, (int, float, np.floating, np.integer)):
        val = float(obj)
        assert math.isfinite(val), f"Non-finite numeric value at {path}: {obj!r}"
        return
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            _assert_all_numeric_finite(v, f"{path}.{k}")
        return
    if isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            _assert_all_numeric_finite(item, f"{path}[{idx}]")
        return


def _pad_net_map(pcb_path: Path) -> Dict[Tuple[str, str], str]:
    board = read_kicad_pcb(pcb_path)
    out: Dict[Tuple[str, str], str] = {}
    for ref, fp in board.footprints.items():
        for pad in fp.pads:
            out[(ref, str(pad.number))] = str(pad.net_name or "")
    return out


# ---------------------------------------------------------------------------
# 1. Manifest & Unrouted 26-Board Database Integrity + 0.0000 mm^2 Overlap
# ---------------------------------------------------------------------------


def test_all_26_manifest_cases_exist_and_zero_courtyard_overlap() -> None:
    assert MANIFEST_PATH.is_file(), f"Missing RL testcase manifest: {MANIFEST_PATH}"
    manifest = RLTestcaseManifest.load_json(MANIFEST_PATH)
    assert manifest.total_cases == 26
    assert len(manifest.cases) == 26

    bus2l_cases = [c for c in manifest.cases if c.family == "bus_2l"]
    subsys_cases = [c for c in manifest.cases if c.family == "ddr3l_subsystem"]
    assert len(bus2l_cases) == 16
    assert len(subsys_cases) == 10

    # 16 JLC02161H-2L bus-to-bus boards evenly spanning 4 structural regimes
    assert all(c.stackup_preset == "JLC02161H-2L" for c in bus2l_cases)
    bus2l_tiers: Dict[str, int] = {}
    for c in bus2l_cases:
        bus2l_tiers[c.tier] = bus2l_tiers.get(c.tier, 0) + 1
    assert bus2l_tiers == {
        "T1_2l_same": 4,
        "T2_2l_ortho90": 4,
        "T3_2l_reversed": 4,
        "T4_2l_random": 4,
    }

    # 10 condensed 4L / 6L / 8L DDR3L subsystem boards
    subsys_stackups: Dict[str, int] = {}
    for c in subsys_cases:
        subsys_stackups[c.stackup_preset] = subsys_stackups.get(c.stackup_preset, 0) + 1
    assert subsys_stackups == {
        "JLC04161H-3313": 3,
        "JLC06161H-3313": 4,
        "JLC08161H-3313": 3,
    }

    # Zero stray KiCad lock / local preferences files inside benchmarks/rl_testcase_db/
    stray_files = [
        p
        for pat in ("*.kicad_prl", "*.lck", "~*.lck")
        for p in RL_DB_DIR.rglob(pat)
        if p.is_file()
    ]
    assert not stray_files, f"Found stray KiCad lock/prl files: {stray_files}"

    for spec in manifest.cases:
        pcb_path = spec.resolve_pcb_path(REPO_ROOT)
        pro_path = pcb_path.with_suffix(".kicad_pro")
        assert pcb_path.is_file(), f"Missing unrouted PCB for {spec.case_id}: {pcb_path}"
        assert pro_path.is_file(), f"Missing companion .kicad_pro for {spec.case_id}: {pro_path}"

        board = read_kicad_pcb(pcb_path)
        hs_ids = board.ddr_groups.all_ddr_net_ids
        assert len(hs_ids) == spec.expected_hs_nets, (
            f"{spec.case_id}: expected {spec.expected_hs_nets} HS DDR nets, got {len(hs_ids)}"
        )

        cu_layers = [li for name, li in board.layers.items() if name.endswith(".Cu")]
        sig_layers = [li for li in cu_layers if li.layer_type == "signal"]
        assert len(cu_layers) == spec.num_copper_layers
        assert len(sig_layers) == spec.num_signal_layers

        # Unrouted boards must have zero pre-routed HS DDR segments
        hs_segs = [s for s in board.segments if s.net_id in hs_ids]
        assert len(hs_segs) == 0, f"{spec.case_id} has {len(hs_segs)} pre-routed HS segments"

        if spec.stackup_preset == "JLC06161H-3313":
            striplines = {"In2.Cu", "In3.Cu"}
        elif spec.stackup_preset == "JLC08161H-3313":
            striplines = {"In2.Cu", "In3.Cu", "In5.Cu"}
        else:
            striplines = set()
        if striplines:
            assert not [s for s in board.segments if s.layer in striplines]
            assert not [z for z in board.zones if z.layer in striplines]

        pd = evaluate_placement_density(pcb_path)
        assert pd.courtyard_overlap_mm2 == pytest.approx(0.0, abs=1e-4), (
            f"{spec.case_id} has non-zero courtyard overlap: {pd.courtyard_overlap_mm2:.6f} mm^2"
        )
        assert pd.courtyard_overlap_pairs == 0

        state = extract_rl_state_features(board, stackup_preset=spec.stackup_preset)
        vec = state.to_vector()
        assert len(vec) == len(RLStateFeatures.FEATURE_NAMES) == 22
        _assert_all_numeric_finite(vec, f"state[{spec.case_id}]")


# ---------------------------------------------------------------------------
# 2. 2D Laplace FVM Stripline Physics on JLC06161H-3313 & JLC08161H-3313
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("stackup", "stripline_layers"),
    [
        ("JLC06161H-3313", ("In2.Cu", "In3.Cu")),
        ("JLC08161H-3313", ("In2.Cu", "In3.Cu", "In5.Cu")),
    ],
)
def test_2d_laplace_fvm_stripline_physics_6l_and_8l(
    stackup: str,
    stripline_layers: Sequence[str],
) -> None:
    cfg = build_preset_config(stackup_preset=stackup, impedance_profile="50_100")

    # Outer microstrip reference on the same stackup
    x_outer = build_cross_section(stackup, "F.Cu")
    assert x_outer.mode == "microstrip"
    assert not x_outer.top_ground_plane
    w_outer = float(cfg.se_width("F.Cu"))
    sol_outer = solve_2d_laplace_fvm([(-0.5 * w_outer, 0.5 * w_outer)], x_outer, fine_mm=0.0045)
    z0_outer = math.sqrt(float(sol_outer.L[0, 0] / sol_outer.C[0, 0]))
    delay_outer_ps_mm = 1e9 * math.sqrt(float(sol_outer.L[0, 0] * sol_outer.C[0, 0]))
    assert 45.0 <= z0_outer <= 55.0
    assert 5.5 <= delay_outer_ps_mm < 6.4

    for lyr in stripline_layers:
        xsec = build_cross_section(stackup, lyr)
        assert xsec.mode == "inner_embedded"
        assert xsec.top_ground_plane is True

        w_se = float(cfg.se_width(lyr))
        pitch_3w = 3.0 * w_se

        # 3-conductor coupled FVM check: SPD, symmetry, and L @ C0 == mu0 * eps0 * I
        conds_3 = [
            (-pitch_3w - 0.5 * w_se, -pitch_3w + 0.5 * w_se),
            (-0.5 * w_se, 0.5 * w_se),
            (pitch_3w - 0.5 * w_se, pitch_3w + 0.5 * w_se),
        ]
        sol_3 = solve_2d_laplace_fvm(conds_3, xsec, fine_mm=0.005, ratio=1.26)
        assert sol_3.C.shape == (3, 3)
        assert sol_3.L.shape == (3, 3)
        assert np.allclose(sol_3.C, sol_3.C.T, rtol=0.0, atol=1e-13 * np.max(np.abs(sol_3.C)))
        assert np.allclose(sol_3.L, sol_3.L.T, rtol=0.0, atol=1e-13 * np.max(np.abs(sol_3.L)))
        assert np.all(np.linalg.eigvalsh(sol_3.C) > 0.0)
        assert np.all(np.linalg.eigvalsh(sol_3.L) > 0.0)
        assert sol_3.C[0, 1] < 0.0 and sol_3.L[0, 1] > 0.0
        assert np.allclose(
            sol_3.L @ sol_3.C0,
            (MU0 * EPS0) * np.eye(3),
            rtol=1e-11,
            atol=1e-28,
        )

        # Single-conductor stripline Z0 in [45, 55] Ohm and delay > 6.5 ps/mm > outer microstrip
        sol_se = solve_2d_laplace_fvm([(-0.5 * w_se, 0.5 * w_se)], xsec, fine_mm=0.0045)
        assert np.allclose(
            sol_se.L @ sol_se.C0,
            (MU0 * EPS0) * np.eye(1),
            rtol=1e-11,
            atol=1e-28,
        )
        z0_sl = math.sqrt(float(sol_se.L[0, 0] / sol_se.C[0, 0]))
        delay_sl_ps_mm = 1e9 * math.sqrt(float(sol_se.L[0, 0] * sol_se.C[0, 0]))
        assert 45.0 <= z0_sl <= 55.0, f"{stackup} {lyr}: Z0={z0_sl:.2f} Ohm outside [45, 55]"
        assert delay_sl_ps_mm > 6.5, f"{stackup} {lyr}: delay={delay_sl_ps_mm:.3f} ps/mm <= 6.5"
        assert delay_sl_ps_mm > delay_outer_ps_mm

        # Differential stripline Zdiff in [90, 110] Ohm & homogeneous TEM near-zero FEXT
        w_diff = float(cfg.diff_width(lyr))
        g_diff = float(cfg.diff_gap(lyr))
        sol_dp = solve_2d_laplace_fvm(
            [(-0.5 * g_diff - w_diff, -0.5 * g_diff), (0.5 * g_diff, 0.5 * g_diff + w_diff)],
            xsec,
            fine_mm=0.005,
        )
        c_odd = float(sol_dp.C[0, 0] - sol_dp.C[0, 1])
        l_odd = float(sol_dp.L[0, 0] - sol_dp.L[0, 1])
        c_even = float(sol_dp.C[0, 0] + sol_dp.C[0, 1])
        l_even = float(sol_dp.L[0, 0] + sol_dp.L[0, 1])
        z_odd = math.sqrt(l_odd / c_odd)
        z_even = math.sqrt(l_even / c_even)
        zdiff_sl = 2.0 * z_odd
        assert 90.0 <= zdiff_sl <= 110.0

        z_match = math.sqrt(z_even * z_odd)
        mtl_sl = solve_mtl_modal(sol_dp.C, sol_dp.L, length_m=0.020, victim_idx=1, z_term_ohm=z_match)
        assert abs(
            float(mtl_sl.modal_delays_ps_per_mm[0]) - float(mtl_sl.modal_delays_ps_per_mm[1])
        ) < 1e-4
        assert mtl_sl.fext_peak_mv < 0.05


# ---------------------------------------------------------------------------
# 3. Multi-Layer Area Condensation Progression (Zynq-7020, Kintex-7, 1-DRAM)
# ---------------------------------------------------------------------------


def test_multilayer_area_condensation_progression(tmp_path: Path) -> None:
    manifest = RLTestcaseManifest.load_json(MANIFEST_PATH)
    by_id = manifest.by_id()

    def _outline_area(pcb_path: Path) -> float:
        b = read_kicad_pcb(pcb_path)
        assert b.outline is not None and not b.outline.is_empty
        return float(b.outline.area)

    # Zynq-7020 progression: 8L < 6L < 4L (43x43) < 4L (72x64 full reference)
    area_zynq_4l_full = _outline_area(REPO_ROOT / "examples" / "zynq7020_ddr3_unrouted.kicad_pcb")
    area_zynq_4l_43x43 = _outline_area(by_id["ddr4l_zynq_43x43_flyby"].resolve_pcb_path(REPO_ROOT))
    area_zynq_6l_40x43 = _outline_area(by_id["ddr6l_zynq_40x43_flyby"].resolve_pcb_path(REPO_ROOT))
    area_zynq_6l_38x39 = _outline_area(by_id["ddr6l_zynq_38x39_flyby"].resolve_pcb_path(REPO_ROOT))
    area_zynq_8l_ttopo = _outline_area(by_id["ddr8l_zynq_38x39_t_topology"].resolve_pcb_path(REPO_ROOT))
    area_zynq_8l_ultra = _outline_area(by_id["ddr8l_zynq_ultra_condensed_flyby"].resolve_pcb_path(REPO_ROOT))

    assert (
        area_zynq_8l_ultra
        < area_zynq_8l_ttopo
        < area_zynq_6l_38x39
        < area_zynq_6l_40x43
        < area_zynq_4l_43x43
        < area_zynq_4l_full
    )

    # Kintex-7 progression: 8L < 6L < 4L universally-compacted (71x73.5) < 4L full (108x80)
    k7_4l_full_pcb = REPO_ROOT / "examples" / "kintex7_7k325t_4x_ddr3_unrouted.kicad_pcb"
    area_k7_4l_full = _outline_area(k7_4l_full_pcb)
    k7_4l_compact_pcb = tmp_path / "kintex7_4l_universal_compact.kicad_pcb"
    compact_placement_universal(k7_4l_full_pcb, k7_4l_compact_pcb, run_drc=False)
    area_k7_4l_compact = _outline_area(k7_4l_compact_pcb)

    area_k7_6l = _outline_area(by_id["ddr6l_kintex7_condensed_flyby"].resolve_pcb_path(REPO_ROOT))
    area_k7_8l = _outline_area(by_id["ddr8l_kintex7_ultra_condensed_flyby"].resolve_pcb_path(REPO_ROOT))

    assert area_k7_8l < area_k7_6l < area_k7_4l_compact < area_k7_4l_full

    # 1-DRAM progression: 6L < 4L
    area_1dram_4l = _outline_area(by_id["ddr4l_1dram_compact_flyby"].resolve_pcb_path(REPO_ROOT))
    area_1dram_6l = _outline_area(by_id["ddr6l_1dram_condensed_flyby"].resolve_pcb_path(REPO_ROOT))
    assert area_1dram_6l < area_1dram_4l


# ---------------------------------------------------------------------------
# 4. Multi-Layer Inner Stripline Routing & 2L Bus Pin-Swap Invariance
# ---------------------------------------------------------------------------


def test_pass2_multilayer_inner_stripline_routing_and_bus2l_no_pinswap(tmp_path: Path) -> None:
    manifest = RLTestcaseManifest.load_json(MANIFEST_PATH)
    routed_pass2_dir = RL_DB_DIR / "routed_pass2"
    assert routed_pass2_dir.is_dir(), f"Missing Pass-2 routed directory: {routed_pass2_dir}"

    # 4a. All 6L / 8L Pass-2 boards actively route onto inner stripline layers (wirelength > 0 mm)
    multilayer_cases = [
        c for c in manifest.cases if c.stackup_preset in {"JLC06161H-3313", "JLC08161H-3313"}
    ]
    assert len(multilayer_cases) == 7

    for spec in multilayer_cases:
        routed_pcb = routed_pass2_dir / f"{spec.case_id}.kicad_pcb"
        assert routed_pcb.is_file(), f"Missing Pass-2 routed PCB: {routed_pcb}"
        board = read_kicad_pcb(routed_pcb)
        hs_ids = board.ddr_groups.all_ddr_net_ids

        if spec.stackup_preset == "JLC06161H-3313":
            stripline_layers = {"In2.Cu", "In3.Cu"}
            plane_layers = {"In1.Cu", "In4.Cu"}
        else:
            stripline_layers = {"In2.Cu", "In3.Cu", "In5.Cu"}
            plane_layers = {"In1.Cu", "In4.Cu", "In6.Cu"}

        stripline_wl = sum(
            s.length_mm for s in board.segments if s.net_id in hs_ids and s.layer in stripline_layers
        )
        plane_wl = sum(
            s.length_mm for s in board.segments if s.net_id in hs_ids and s.layer in plane_layers
        )
        assert stripline_wl > 0.0, (
            f"{spec.case_id} ({spec.stackup_preset}) has 0.0 mm inner stripline wirelength on {stripline_layers}"
        )
        assert plane_wl == pytest.approx(0.0, abs=1e-6), (
            f"{spec.case_id} routed {plane_wl:.3f} mm of HS copper onto reference plane layers {plane_layers}"
        )

    # 4b. All 16 bus2l_* Pass-2 boards preserve 100% unrouted pad-net assignments (enable_pin_swap=False)
    bus2l_cases = [c for c in manifest.cases if c.family == "bus_2l"]
    assert len(bus2l_cases) == 16
    for spec in bus2l_cases:
        unrouted_pcb = spec.resolve_pcb_path(REPO_ROOT)
        routed_pcb = routed_pass2_dir / f"{spec.case_id}.kicad_pcb"
        assert routed_pcb.is_file(), f"Missing Pass-2 bus2l PCB: {routed_pcb}"
        assert _pad_net_map(routed_pcb) == _pad_net_map(unrouted_pcb), (
            f"{spec.case_id}: pad-to-net assignment changed (enable_pin_swap must be False!)"
        )
        r_board = read_kicad_pcb(routed_pcb)
        assert all(s.layer in {"F.Cu", "B.Cu"} for s in r_board.segments)
        gnd_vias = [
            v
            for v in r_board.vias
            if v.net_id == 0 or r_board.nets.get(v.net_id, None) is None or r_board.nets[v.net_id].name in {"", "GND"}
        ]
        assert not gnd_vias, f"{spec.case_id}: found {len(gnd_vias)} floating GND stitching vias on 2L board"

    # 4c. Live single-shot feed-forward check on reversed 2L bus with enable_pin_swap=False
    rev_spec = manifest.by_id()["bus2l_reversed_11n"]
    rev_in = rev_spec.resolve_pcb_path(REPO_ROOT)
    rev_out = tmp_path / "bus2l_reversed_11n_smoke.kicad_pcb"
    cfg_2l = build_preset_config(stackup_preset="JLC02161H-2L", topology_mode="fly_by")
    act_2l = RLActionParams(
        pass_name="pass2_finetuned",
        via_cost=420,
        spread_cost=6,
        ortho_layer_bias=0.0,
        inner_layer_bonus=0.0,
        open_r2=6,
        exact_data_vias=0,
        use_coupled_diff_backbones=False,
        native_max_iters=140,
        native_refine_rounds=0,
        elastic_tauten_rounds=2,
        elastic_xtalk_rounds=2,
    )
    opts_2l = build_pipeline_options_for_action(rev_spec, act_2l)
    assert opts_2l.enable_pin_swap is False
    traj_2l = run_single_feedforward_case(
        rev_spec,
        act_2l,
        rev_out,
        pass_id="pass2_finetuned",
        repo_root=REPO_ROOT,
        run_drc=True,
    )
    assert rev_out.is_file()
    assert traj_2l.outcome.native_conflicts == 0
    assert traj_2l.outcome.routed_nets == rev_spec.expected_hs_nets
    assert _pad_net_map(rev_out) == _pad_net_map(rev_in)
    drc_2l = run_kicad_drc(rev_out, refill_zones=False, severity_all=True)
    assert drc_2l.error_count == 0
    assert drc_2l.unconnected_count == 0


# ---------------------------------------------------------------------------
# 5. Pass-1, Fine-Tuned Policy, Pass-2 & JSONL RL Trajectory Dataset Checks
# ---------------------------------------------------------------------------


def test_pass1_pass2_policy_and_rl_dataset_integrity_and_reward_gain() -> None:
    manifest = RLTestcaseManifest.load_json(MANIFEST_PATH)
    expected_ids = {c.case_id for c in manifest.cases}
    assert len(expected_ids) == 26

    pass1_path = RL_DB_DIR / "pass1_results.json"
    pass2_path = RL_DB_DIR / "pass2_results.json"
    policy_path = RL_DB_DIR / "fine_tuned_policy.json"
    dataset_path = RL_DB_DIR / "rl_routing_dataset.jsonl"

    for p in (pass1_path, pass2_path, policy_path, dataset_path):
        assert p.is_file(), f"Missing required RL artifact: {p}"

    pass1_raw = json.loads(pass1_path.read_text(encoding="utf-8"))
    pass2_raw = json.loads(pass2_path.read_text(encoding="utf-8"))
    policy_raw = json.loads(policy_path.read_text(encoding="utf-8"))
    _assert_all_numeric_finite(pass1_raw, "pass1_results")
    _assert_all_numeric_finite(pass2_raw, "pass2_results")
    _assert_all_numeric_finite(policy_raw, "fine_tuned_policy")

    p1_by_case = _extract_records_by_case(pass1_raw)
    p2_by_case = _extract_records_by_case(pass2_raw)
    assert set(p1_by_case.keys()) == expected_ids
    assert set(p2_by_case.keys()) == expected_ids

    # All 26 Pass-1 and Pass-2 routed PCBs exist on disk
    for cid in expected_ids:
        assert (RL_DB_DIR / "routed_pass1" / f"{cid}.kicad_pcb").is_file()
        assert (RL_DB_DIR / "routed_pass2" / f"{cid}.kicad_pcb").is_file()

    # Fine-tuned policy covers the structural regimes
    assert isinstance(policy_raw, Mapping) and len(policy_raw) > 0

    # JSONL trajectory dataset check
    trajectories: List[RLTrajectoryRecord] = load_trajectories_jsonl(dataset_path)
    assert len(trajectories) >= 52

    jsonl_p1: Dict[str, RLTrajectoryRecord] = {}
    jsonl_p2: Dict[str, RLTrajectoryRecord] = {}
    for rec in trajectories:
        vec = rec.state.to_vector()
        assert len(vec) == 22
        _assert_all_numeric_finite(vec, f"jsonl[{rec.case_id}:{rec.pass_id}].state")
        _assert_all_numeric_finite(rec.action.to_dict(), f"jsonl[{rec.case_id}:{rec.pass_id}].action")
        _assert_all_numeric_finite(rec.outcome.to_dict(), f"jsonl[{rec.case_id}:{rec.pass_id}].outcome")
        assert math.isfinite(rec.counterfactual_advantage_vs_pass1)

        pid = str(rec.pass_id)
        if pid in {"pass1_baseline", "pass1", "1"}:
            jsonl_p1[rec.case_id] = rec
        elif pid in {"pass2_finetuned", "pass2", "2"}:
            jsonl_p2[rec.case_id] = rec

    assert set(jsonl_p1.keys()) == expected_ids
    assert set(jsonl_p2.keys()) == expected_ids

    for cid in sorted(expected_ids):
        adv = jsonl_p2[cid].counterfactual_advantage_vs_pass1
        expected_adv = jsonl_p2[cid].outcome.rl_reward - jsonl_p1[cid].outcome.rl_reward
        assert adv == pytest.approx(expected_adv, abs=1e-3)

    # Multi-layer Pass-2 outcomes record positive inner stripline utilization
    for spec in manifest.cases:
        if spec.stackup_preset in {"JLC06161H-3313", "JLC08161H-3313"}:
            assert _record_inner_stripline_share(p2_by_case[spec.case_id]) > 0.0
            assert jsonl_p2[spec.case_id].outcome.inner_stripline_share_pct > 0.0

    # Strict RL fine-tuning improvement: mean(rl_reward_pass2) > mean(rl_reward_pass1)
    p1_rewards = [_record_rl_reward(p1_by_case[cid]) for cid in sorted(expected_ids)]
    p2_rewards = [_record_rl_reward(p2_by_case[cid]) for cid in sorted(expected_ids)]
    mean_r1 = float(np.mean(p1_rewards))
    mean_r2 = float(np.mean(p2_rewards))
    assert mean_r2 > mean_r1, (
        f"Expected mean(rl_reward_pass2) > mean(rl_reward_pass1), got {mean_r2:.3f} <= {mean_r1:.3f}"
    )
