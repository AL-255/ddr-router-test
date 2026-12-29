"""Tests for dual-mode (by-layer and by-signal-group) PCB rendering."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from ddr_router.verify.renderer import (
    classify_ddr_signal_group,
    render_pcb_by_group,
    render_pcb_by_layer,
    render_pcb_by_layer_and_group,
    render_pcb_split_layers_by_group,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
BASELINE_PCB = REPO_ROOT / "baseline" / "zynq7020_ddr3_baseline.kicad_pcb"
V1_MATCHED_PCB = REPO_ROOT / "examples" / "legacy_v1" / "zynq7020_ddr3_v1_flyby_matched.kicad_pcb"
KINTEX7_PCB = REPO_ROOT / "examples" / "kintex7_7k325t_4x_ddr3_unrouted.kicad_pcb"


@pytest.mark.parametrize(
    ("net_name", "expected"),
    [
        ("DDR_CK_P", "CK"),
        ("DDR_CK_N", "CK"),
        ("DDR_DQS0_P", "DQS"),
        ("DDR_DQS7_N", "DQS"),
        ("DDR_DQ0", "BYTE0"),
        ("DDR_DQ7", "BYTE0"),
        ("DDR_DM0", "BYTE0"),
        ("DDR_DQ8", "BYTE1"),
        ("DDR_DQ16", "BYTE2"),
        ("DDR_DQ31", "BYTE3"),
        ("DDR_DQ32", "BYTE4"),
        ("DDR_DQ40", "BYTE5"),
        ("DDR_DQ48", "BYTE6"),
        ("DDR_DQ63", "BYTE7"),
        ("DDR_DM7", "BYTE7"),
        ("DDR_A0", "ACC+RST"),
        ("DDR_A14", "ACC+RST"),
        ("DDR_BA2", "ACC+RST"),
        ("DDR_RAS_B", "ACC+RST"),
        ("DDR_CAS_B", "ACC+RST"),
        ("DDR_WE_B", "ACC+RST"),
        ("DDR_CS_B", "ACC+RST"),
        ("DDR_CKE", "ACC+RST"),
        ("DDR_ODT", "ACC+RST"),
        ("DDR_DRST_B", "ACC+RST"),
        ("/DDR/DDR_DQ19", "BYTE2"),
        ("VDD_DDR", "PWR/SUP"),
        ("VTT", "PWR/SUP"),
        ("VREF_DDR", "PWR/SUP"),
        ("GND", "PWR/SUP"),
        ("U2_ZQ", "PWR/SUP"),
    ],
)
def test_classify_ddr_signal_group(net_name: str, expected: str) -> None:
    assert classify_ddr_signal_group(net_name) == expected


@pytest.mark.skipif(not BASELINE_PCB.exists(), reason="baseline PCB not present")
def test_render_baseline_dual_mode(tmp_path: Path) -> None:
    res = render_pcb_by_layer_and_group(BASELINE_PCB, tmp_path, prefix="test_base", width_px=2400)
    assert set(res.keys()) == {"by_layer", "by_group", "layer_vs_group"}
    for key, p in res.items():
        assert p.exists() and p.stat().st_size > 10_000, f"missing/tiny {key}: {p}"
    with Image.open(res["by_layer"]) as im_l, Image.open(res["by_group"]) as im_g, Image.open(
        res["layer_vs_group"]
    ) as im_p:
        assert im_l.width >= 2400
        assert im_g.width >= 2400
        assert im_p.width > im_l.width


@pytest.mark.skipif(not BASELINE_PCB.exists(), reason="baseline PCB not present")
def test_render_split_layers_by_group_baseline(tmp_path: Path) -> None:
    p = render_pcb_split_layers_by_group(BASELINE_PCB, tmp_path / "base_split.png", width_px=2400)
    assert p.exists() and p.stat().st_size > 10_000
    with Image.open(p) as im:
        assert im.width == 2400


@pytest.mark.skipif(not KINTEX7_PCB.exists(), reason="kintex7 PCB not present")
def test_render_split_layers_by_group_kintex7(tmp_path: Path) -> None:
    p = render_pcb_split_layers_by_group(KINTEX7_PCB, tmp_path / "k7_split.png", width_px=2400)
    assert p.exists() and p.stat().st_size > 10_000
    with Image.open(p) as im:
        assert im.width == 2400


@pytest.mark.skipif(not V1_MATCHED_PCB.exists(), reason="v1 matched PCB not present")
def test_render_v1_matched_standalone(tmp_path: Path) -> None:
    p_l = render_pcb_by_layer(V1_MATCHED_PCB, tmp_path / "v1_layer.png", width_px=2400)
    p_g = render_pcb_by_group(V1_MATCHED_PCB, tmp_path / "v1_group.png", width_px=2400)
    assert p_l.exists() and p_l.stat().st_size > 10_000
    assert p_g.exists() and p_g.stat().st_size > 10_000
    with Image.open(p_g) as im:
        assert im.width >= 2400
