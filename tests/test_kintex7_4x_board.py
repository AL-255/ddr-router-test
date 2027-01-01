"""Comprehensive tests for the Kintex-7 XC7K325T-FFG900 + 4x Inline DDR3L benchmark board."""

from __future__ import annotations

import json
import os
import re
import subprocess
from collections import Counter
from pathlib import Path

import pytest

from ddr_router.config import RouterConfig
from ddr_router.io import read_kicad_pcb
from ddr_router.io.sexp_codec import loads_sexp
from ddr_router.verify.xp_gate import detect_board_profile
from ddr_router.verify.kicad_drc import copy_drc_bundle, find_kicad_cli

REPO_ROOT = Path(__file__).resolve().parents[1]
PCB_PATH = REPO_ROOT / "examples" / "kintex7_7k325t_4x_ddr3_unrouted.kicad_pcb"
PRO_PATH = REPO_ROOT / "examples" / "kintex7_7k325t_4x_ddr3_unrouted.kicad_pro"
try:
    KICAD_CLI = find_kicad_cli()
except FileNotFoundError:
    KICAD_CLI = Path("kicad-cli")
_SYMBOL_ROOTS = [
    Path(os.environ.get("KICAD10_SYMBOL_DIR", "/usr/share/kicad/symbols")),
    KICAD_CLI.parent.parent / "SharedSupport/symbols",
    KICAD_CLI.parent.parent / "share/kicad/symbols",
]
KINTEX7_SYM = next((p for root in _SYMBOL_ROOTS
                   if (p := root / "FPGA_Xilinx_Kintex7.kicad_sym").is_file()), None)


def _load_xc7k325t_symbol_pins() -> dict[str, str]:
    if KINTEX7_SYM is None:
        pytest.skip("Kintex-7 symbol library unavailable. Set KICAD10_SYMBOL_DIR.")
    txt = KINTEX7_SYM.read_text(encoding="utf-8")
    start = txt.find('(symbol "XC7K325T-FFG900"')
    assert start >= 0
    depth = 0
    end = start
    for i in range(start, len(txt)):
        if txt[i] == "(":
            depth += 1
        elif txt[i] == ")":
            depth -= 1
            if depth == 0:
                end = i + 1
                break
    pins = re.findall(
        r'\(pin\s+\w+\s+\w+\s+\(at\s+[-\d.]+\s+[-\d.]+\s+\d+\)\s+\(length\s+[-\d.]+\)\s+\(name\s+"([^"]+)".*?\(number\s+"([^"]+)"',
        txt[start:end],
        re.S,
    )
    return {num: name for name, num in pins}


def test_board_files_exist_and_profile2_detected() -> None:
    assert PCB_PATH.is_file()
    assert PRO_PATH.is_file()
    cfg = RouterConfig()
    board = read_kicad_pcb(PCB_PATH, cfg)
    minx, miny, maxx, maxy = board.outline.bounds
    assert abs((maxx - minx) - 108.0) < 0.05
    assert abs((maxy - miny) - 80.0) < 0.05
    raw_ast = loads_sexp(PCB_PATH.read_text(encoding="utf-8"))
    assert detect_board_profile(raw_ast) == "kintex7_4x_ddr3"


def test_footprints_pad_counts_and_inline_placement() -> None:
    board = read_kicad_pcb(PCB_PATH, RouterConfig())
    fp_by_ref = board.footprints
    assert len(fp_by_ref) == 75

    # Official KiCad 10 BGA footprints & pad counts
    assert fp_by_ref["U1"].library_id == "Package_BGA:Xilinx_FFG900_FFG901"
    assert len(fp_by_ref["U1"].pads) == 900
    assert (round(fp_by_ref["U1"].pos.x, 2), round(fp_by_ref["U1"].pos.y, 2)) == (49.5, 58.0)
    assert abs(fp_by_ref["U1"].rotation_deg - 180.0) < 0.01

    expected_drams = [
        ("U2", 20.4, 21.6),
        ("U3", 42.8, 21.6),
        ("U4", 65.2, 21.6),
        ("U5", 87.6, 21.6),
    ]
    ys = []
    for ref, ex, ey in expected_drams:
        fp = fp_by_ref[ref]
        assert fp.library_id == "Package_BGA:Micron_FBGA-96_7.5x13.5mm_Layout9x16_P0.8mm"
        assert len(fp.pads) == 96
        assert abs(fp.pos.x - ex) < 0.01
        assert abs(fp.pos.y - ey) < 0.01
        assert abs(fp.rotation_deg - 180.0) < 0.01
        ys.append(fp.pos.y)
    # Strictly collinear horizontally, 22.4 mm C2C pitch
    assert max(ys) - min(ys) < 0.01
    for (_, x0, _), (_, x1, _) in zip(expected_drams[:-1], expected_drams[1:]):
        assert abs((x1 - x0) - 22.4) < 0.01

    # 26 VTT termination resistors (13 F.Cu + 13 B.Cu), 4 ZQ, 4 DCI, 1 RST, 2 VREF, 33 decaps
    vtt_refs = [r for r in fp_by_ref if r.startswith("R_VTT")]
    assert len(vtt_refs) == 26
    assert sum(1 for r in vtt_refs if fp_by_ref[r].layer == "B.Cu") == 13
    assert sum(1 for r in vtt_refs if fp_by_ref[r].layer == "F.Cu") == 13
    assert all(fp_by_ref[f"R_ZQ{i}"].value == "240" for i in range(1, 5))
    assert "R_RST" in fp_by_ref
    for dci in ("R_VRN_32", "R_VRP_32", "R_VRN_33", "R_VRP_33"):
        assert dci in fp_by_ref


def test_net_counts_and_ug586_byte_group_integrity() -> None:
    board = read_kicad_pcb(PCB_PATH, RouterConfig())
    named_nets = {n.name for n in board.nets.values() if n.name}
    hs_nets = {n for n in named_nets if n.startswith("DDR_") and "VRN" not in n and "VRP" not in n}
    pwr_nets = named_nets - hs_nets

    assert len(hs_nets) == 115
    assert len(pwr_nets) == 12
    assert len(named_nets) == 127

    sym_pins = _load_xc7k325t_symbol_pins()
    u1_fp = board.footprints["U1"]
    u1_pads = {p.number: board.nets[p.net_id].name for p in u1_fp.pads if p.net_id > 0}
    u1_pad_xy = {p.number: p.pos for p in u1_fp.pads}

    # Check every byte lane stays inside one real UG586 Tk group and has monotonic board_x
    avg_xs = []
    for byte_id in range(8):
        expected_bank = "32" if byte_id < 4 else "34"
        expected_names = (
            {f"DDR_DQS{byte_id}_P", f"DDR_DQS{byte_id}_N", f"DDR_DM{byte_id}"}
            | {f"DDR_DQ{byte_id * 8 + k}" for k in range(8)}
        )
        matched = [(ball, nname) for ball, nname in u1_pads.items() if nname in expected_names]
        assert len(matched) == 11, (byte_id, len(matched))
        tks = set()
        for ball, nname in matched:
            sname = sym_pins[ball]
            assert sname.endswith(f"_{expected_bank}"), (byte_id, ball, sname)
            assert "VREF" not in sname
            m = re.search(r"_(T\d)_", sname)
            assert m, (byte_id, ball, sname)
            tks.add(m.group(1))
            if "DQS" in nname:
                assert "_DQS_" in sname, (byte_id, ball, sname)
                pol = "P_" if nname.endswith("_P") else "N_"
                assert pol in sname, (byte_id, ball, sname)
        assert len(tks) == 1, (byte_id, tks)
        avg_xs.append(sum(u1_pad_xy[b].x for b, _ in matched) / 11.0)
    assert avg_xs == sorted(avg_xs) and len(set(avg_xs)) == 8

    # Check Bank 33 carries all 25 ACC/RST + real MRCC differential CK_P/N
    acc_nets = hs_nets - {
        f"DDR_DQ{i}" for i in range(64)
    } - {
        f"DDR_DM{i}" for i in range(8)
    } - {
        f"DDR_DQS{i}_{s}" for i in range(8) for s in ("P", "N")
    }
    assert len(acc_nets) == 27
    for ball, nname in u1_pads.items():
        if nname in acc_nets:
            sname = sym_pins[ball]
            assert sname.endswith("_33"), (ball, nname, sname)
            assert "VREF" not in sname and "VRN" not in sname and "VRP" not in sname
            if nname == "DDR_CK_P":
                assert "MRCC_33" in sname and "P_" in sname
            elif nname == "DDR_CK_N":
                assert "MRCC_33" in sname and "N_" in sname


def test_in2_vtt_island_and_vref_outside_dram_dogbones() -> None:
    board = read_kicad_pcb(PCB_PATH, RouterConfig())
    # Verify VTT, GND, and VDD_DDR copper zones exist on the right layers
    raw = re.sub(r"\s+", " ", PCB_PATH.read_text(encoding="utf-8"))
    assert '(net_name "VTT") (layer "In2.Cu")' in raw
    assert '(net_name "GND") (layer "In1.Cu")' in raw
    assert '(net_name "VDD_DDR") (layer "In2.Cu")' in raw

    # Verify VREF_DDR In2.Cu segments never cut across mid-board (Y=28.8..42.0) or north highway (Y=3.5..14.0)
    # except vertical drops in each DRAM's depopulated center alley (X = 20.4, 42.8, 65.2, 87.6) or X = 11.0 west feeder
    dram_xs = (20.4, 42.8, 65.2, 87.6)
    for seg in board.segments:
        if seg.layer != "In2.Cu" or board.nets[seg.net_id].name != "VREF_DDR":
            continue
        mid_x = 0.5 * (seg.start.x + seg.end.x)
        mid_y = 0.5 * (seg.start.y + seg.end.y)
        if 3.5 <= mid_y <= 14.0 or 28.8 <= mid_y <= 42.0:
            near_alley = any(abs(mid_x - dx) <= 1.2 for dx in dram_xs)
            near_west = abs(mid_x - 11.0) <= 1.2
            assert near_alley or near_west, f"VREF_DDR In2.Cu intrudes highway: {seg}"


@pytest.mark.skipif(not KICAD_CLI.is_file(), reason="kicad-cli 10 not installed")
def test_kicad10_drc_zero_errors_only_115_hs_unconnected(tmp_path: Path) -> None:
    out_json = tmp_path / "k7_drc.json"
    res = subprocess.run(
        [
            str(KICAD_CLI), "pcb", "drc",
            "--format", "json",
            "--severity-all",
            "--refill-zones",
            "--output", str(out_json),
            str(copy_drc_bundle(PCB_PATH, tmp_path)),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert res.returncode == 0
    data = json.loads(out_json.read_text(encoding="utf-8"))
    errors = [v for v in data["violations"] if v.get("severity") == "error"]
    assert errors == [], f"Unexpected DRC errors: {errors[:5]}"

    unconn_nets = Counter()
    for item in data["unconnected_items"]:
        m = re.search(r"\[([^\]]+)\]", item["items"][0]["description"])
        assert m is not None
        nname = m.group(1)
        assert nname.startswith("DDR_") and "VRN" not in nname and "VRP" not in nname, (
            f"Non-HS net unconnected: {item}"
        )
        unconn_nets[nname] += 1
    assert len(unconn_nets) == 115
    assert len(data["unconnected_items"]) == 223
