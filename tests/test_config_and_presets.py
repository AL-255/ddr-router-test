"""Tests for Pydantic constraint schema, YAML round-trip, and JLCPCB presets."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from ddr_router.config import (
    RouterConfig,
    build_preset_config,
    diff_microstrip_impedance,
    load_config,
    microstrip_impedance,
    save_config,
    via_z_delay_ps,
)


def test_default_config_matches_baseline_3313() -> None:
    cfg = RouterConfig()
    assert cfg.stackup.preset == "JLC04161H-3313"
    assert cfg.se_width("F.Cu") == pytest.approx(0.140)
    assert cfg.diff_width("F.Cu") == pytest.approx(0.120)
    assert cfg.diff_gap("F.Cu") == pytest.approx(0.180)
    assert cfg.delay_ps_per_mm("F.Cu", is_diff=False) == pytest.approx(6.06)
    assert cfg.delay_ps_per_mm("F.Cu", is_diff=True) == pytest.approx(5.90)
    assert cfg.stackup.propagation.via_z_delay_ps == pytest.approx(10.5)
    assert cfg.max_vias_for_class("DDR_DQ") == 2
    assert cfg.max_vias_for_class("DDR_CK") == 2


def test_required_clearance_3w_4w_5w_and_neckdown() -> None:
    cfg = RouterConfig()
    # Intra-group DQ-DQ: 3W C2C -> 2W E2E = 0.280 mm
    assert cfg.required_e2e_clearance_mm(
        "DDR_DQ", "BYTE0", 0.140, "DDR_DQ", "BYTE0", 0.140
    ) == pytest.approx(0.280)
    # Inter-group Byte0-Byte1: 4W C2C -> 3W E2E = 0.420 mm
    assert cfg.required_e2e_clearance_mm(
        "DDR_DQ", "BYTE0", 0.140, "DDR_DQ", "BYTE1", 0.140
    ) == pytest.approx(0.420)
    # DQS to DQ: 4W C2C -> 3W E2E = 0.420 mm
    assert cfg.required_e2e_clearance_mm(
        "DDR_DQS", "BYTE0", 0.120, "DDR_DQ", "BYTE0", 0.140
    ) == pytest.approx(0.420)
    # CK to any signal: 5W C2C -> 4W E2E = 0.560 mm
    assert cfg.required_e2e_clearance_mm(
        "DDR_CK", "CLOCK", 0.120, "DDR_ACC", "ACC", 0.140
    ) == pytest.approx(0.560)
    # Intra-pair diff partner: fixed gap 0.180 mm
    assert cfg.required_e2e_clearance_mm(
        "DDR_CK", "CLOCK", 0.120, "DDR_CK", "CLOCK", 0.120, is_diff_partner=True
    ) == pytest.approx(0.180)
    # Inside BGA neckdown collar: 0.100 mm
    assert cfg.required_e2e_clearance_mm(
        "DDR_DQ", "BYTE0", 0.100, "DDR_DQ", "BYTE0", 0.100, in_neckdown=True
    ) == pytest.approx(0.100)


def test_presets_3313_and_7628_and_topologies() -> None:
    for preset, exp_se in [("JLC04161H-3313", 0.140), ("JLC04161H-7628", 0.340)]:
        for topo in ("fly_by", "t_topology", "daisy_chain", "star", "multidrop"):
            cfg = build_preset_config(preset, "50_100", topo)  # type: ignore[arg-type]
            assert cfg.stackup.preset == preset
            assert cfg.se_width("F.Cu") == pytest.approx(exp_se)
            assert cfg.topology.addr_cmd_ctrl_clock.mode == topo

    ug933 = build_preset_config("JLC04161H-3313", "40_80_ug933", "fly_by")
    assert ug933.impedance.single_ended.target_ohm == 40.0
    assert ug933.impedance.differential.target_ohm == 80.0
    assert ug933.se_width("F.Cu") == pytest.approx(0.215)


def test_analytical_microstrip_and_via_physics() -> None:
    # JLC04161H-3313 50 ohm SE (~0.140-0.150 mm) and 100 ohm diff (0.12/0.18 mm)
    se_3313 = microstrip_impedance(0.145, 0.0994, 0.035, 4.05)
    assert 48.0 <= se_3313.z0_coated_ohm <= 54.0
    assert 5.8 <= se_3313.delay_ps_per_mm <= 6.3

    diff_3313 = diff_microstrip_impedance(0.120, 0.180, 0.0994, 0.035, 4.05)
    assert 96.0 <= diff_3313.zdiff_coated_ohm <= 106.0
    assert diff_3313.delay_ps_per_mm < se_3313.delay_ps_per_mm

    # JLC04161H-7628 50 ohm SE (~0.34 mm)
    se_7628 = microstrip_impedance(0.340, 0.2104, 0.035, 4.40)
    assert 48.0 <= se_7628.z0_coated_ohm <= 53.0

    # Via z-delay for 1.60 mm board ~10.5 ps
    vz = via_z_delay_ps(1.60, 4.60)
    assert 9.5 <= vz <= 12.0


def test_yaml_round_trip_and_doc_schema_parse(tmp_path: Path) -> None:
    cfg = build_preset_config("JLC04161H-7628", "50_100", "t_topology")
    yml = tmp_path / "cfg.yaml"
    save_config(cfg, yml)
    loaded = load_config(yml)
    assert loaded.model_dump() == cfg.model_dump()

    # Validate the canonical YAML embedded in docs/STACKUP_AND_CONSTRAINTS.md
    doc = Path("docs/STACKUP_AND_CONSTRAINTS.md")
    if doc.exists():
        m = re.search(r"```yaml\n(.*?)\n```", doc.read_text(encoding="utf-8"), re.S)
        assert m is not None
        doc_cfg = RouterConfig.from_yaml(m.group(1))
        assert doc_cfg.stackup.preset == "JLC04161H-3313"
        assert doc_cfg.stackup.plane_layers["In2.Cu"].net == "VDD_DDR"
