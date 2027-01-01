"""Build the 115-HS-net (127 total named nets) Xilinx Kintex-7 XC7K325T-FFG900
+ 4x Inline MT41K256M16TW-107 DDR3L (64-bit) unrouted KiCad 10 benchmark board.

Uses ONLY real official KiCad 10 footprints & symbol pinouts:
  - U1: Package_BGA:Xilinx_FFG900_FFG901 (900-ball, 1.00 mm pitch, 0.53 mm SMD pads)
    with authentic pinout parsed directly from FPGA_Xilinx_Kintex7.kicad_sym
    (symbol "XC7K325T-FFG900"), HP Banks 32, 33, 34 facing north (-Y).
  - U2..U5: 4x Package_BGA:Micron_FBGA-96_7.5x13.5mm_Layout9x16_P0.8mm
    strictly inline at Y = 21.6 mm, 22.4 mm center-to-center pitch.
  - Passives: Resistor_SMD:R_0402_1005Metric & Capacitor_SMD:C_0402_1005Metric.

Board: 108.0 x 80.0 mm, 4-layer JLC04161H-3313 (F.Cu / In1.Cu GND / In2.Cu VDD_DDR+VTT / B.Cu).
Pre-escapes ALL power, GND, VTT, VREF_DDR, ZQ, and DCI calibration pads so KiCad 10 DRC
reports 0 DRC errors and ONLY the 115 high-speed DDR3L signal nets unconnected.

Note on DCI cascading (Xilinx UG471):
  Banks 32, 33, and 34 are adjacent HP banks in the same I/O column.
  Banks 32 and 33 carry dedicated 80.6-ohm VRN/VRP reference resistors
  (DDR_VRN_32/VRP_32, DDR_VRN_33/VRP_33); Bank 34 cascades DCI from master Bank 33.
  This yields exactly 12 power/ref/cal nets + 115 HS nets = 127 total named nets.
"""

from __future__ import annotations

import heapq
import json
import math
import os
import re
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np

from ddr_router.io.kicad_mod import embed_official_footprint, find_kicad_footprint_root, resolve_kicad_mod_path
from ddr_router.io.kicad_writer import deterministic_uuid
from ddr_router.model.geometry import Point2D, TraceSegment

# ---------------------------------------------------------------------------
# Locked Compact 4-Layer Floorplan (108.0 x 80.0 mm)
# ---------------------------------------------------------------------------
BOARD_W = 108.0
BOARD_H = 80.0

U1_POS = (49.5, 58.0, 180.0)   # XC7K325T-FFG900, HP Banks 32/33/34 facing north (-Y)
U2_POS = (20.4, 21.6, 180.0)   # MT41K256M16TW #1 (BYTE0, BYTE1 -> DQ[15:0])
U3_POS = (42.8, 21.6, 180.0)   # MT41K256M16TW #2 (BYTE2, BYTE3 -> DQ[31:16])
U4_POS = (65.2, 21.6, 180.0)   # MT41K256M16TW #3 (BYTE4, BYTE5 -> DQ[47:32])
U5_POS = (87.6, 21.6, 180.0)   # MT41K256M16TW #4 (BYTE6, BYTE7 -> DQ[63:48])

DRAM_PLACEMENTS: List[Tuple[str, Tuple[float, float, float], Tuple[int, int]]] = [
    ("U2", U2_POS, (0, 1)),
    ("U3", U3_POS, (2, 3)),
    ("U4", U4_POS, (4, 5)),
    ("U5", U5_POS, (6, 7)),
]

FBGA96_ROWS = [
    "A", "B", "C", "D", "E", "F", "G", "H",
    "J", "K", "L", "M", "N", "P", "R", "T",
]

# ---------------------------------------------------------------------------
# Authentic Micron MT41K256M16TW-107 FBGA-96 Pinout
# ---------------------------------------------------------------------------
DRAM_PIN_FUNC: Dict[str, str] = {
    "A1": "VDDQ", "A2": "DQ13", "A3": "DQ15", "A7": "DQ12", "A8": "VDDQ", "A9": "VSS",
    "B1": "VSSQ", "B2": "VDD",  "B3": "VSS",  "B7": "UDQS#", "B8": "DQ14", "B9": "VSSQ",
    "C1": "VDDQ", "C2": "DQ11", "C3": "DQ9",  "C7": "UDQS",  "C8": "DQ10", "C9": "VDDQ",
    "D1": "VSSQ", "D2": "VDDQ", "D3": "UDM",  "D7": "DQ8",   "D8": "VSSQ", "D9": "VDD",
    "E1": "VSS",  "E2": "VSSQ", "E3": "DQ0",  "E7": "LDM",   "E8": "VSSQ", "E9": "VDDQ",
    "F1": "VDDQ", "F2": "DQ2",  "F3": "LDQS", "F7": "DQ1",   "F8": "DQ3",  "F9": "VSSQ",
    "G1": "VSSQ", "G2": "DQ6",  "G3": "LDQS#", "G7": "VDD",  "G8": "VSS",  "G9": "VSSQ",
    "H1": "VREFDQ", "H2": "VDDQ", "H3": "DQ4", "H7": "DQ7",  "H8": "DQ5",  "H9": "VDDQ",
    "J1": "NC",   "J2": "VSS",  "J3": "RAS#", "J7": "CK",    "J8": "VSS",  "J9": "NC",
    "K1": "ODT",  "K2": "VDD",  "K3": "CAS#", "K7": "CK#",   "K8": "VDD",  "K9": "CKE",
    "L1": "NC",   "L2": "CS#",  "L3": "WE#",  "L7": "A10",   "L8": "ZQ",   "L9": "NC",
    "M1": "VSS",  "M2": "BA0",  "M3": "BA2",  "M7": "NC",    "M8": "VREFCA", "M9": "VSS",
    "N1": "VDD",  "N2": "A3",   "N3": "A0",   "N7": "A12",   "N8": "BA1",  "N9": "VDD",
    "P1": "VSS",  "P2": "A5",   "P3": "A2",   "P7": "A1",    "P8": "A4",   "P9": "VSS",
    "R1": "VDD",  "R2": "A7",   "R3": "A9",   "R7": "A11",   "R8": "A6",   "R9": "VDD",
    "T1": "VSS",  "T2": "RESET#", "T3": "A13", "T7": "A14",  "T8": "A8",   "T9": "VSS",
}

DRAM_ACC_NET_MAP: Dict[str, str] = {
    "A0": "DDR_A0", "A1": "DDR_A1", "A2": "DDR_A2", "A3": "DDR_A3",
    "A4": "DDR_A4", "A5": "DDR_A5", "A6": "DDR_A6", "A7": "DDR_A7",
    "A8": "DDR_A8", "A9": "DDR_A9", "A10": "DDR_A10", "A11": "DDR_A11",
    "A12": "DDR_A12", "A13": "DDR_A13", "A14": "DDR_A14",
    "BA0": "DDR_BA0", "BA1": "DDR_BA1", "BA2": "DDR_BA2",
    "RAS#": "DDR_RAS_B", "CAS#": "DDR_CAS_B", "WE#": "DDR_WE_B",
    "CS#": "DDR_CS_B", "CKE": "DDR_CKE", "ODT": "DDR_ODT",
    "RESET#": "DDR_DRST_B", "CK": "DDR_CK_P", "CK#": "DDR_CK_N",
}


def _dram_byte_map(low_byte: int, high_byte: int) -> Dict[str, str]:
    """Map Micron FBGA-96 lower (LDQS/E..H) and upper (UDQS/A..D) byte lanes."""
    lo = low_byte * 8
    hi = high_byte * 8
    return {
        # Lower byte (E..H, north-middle DQ rows under rot=180)
        "E7": f"DDR_DM{low_byte}",
        "F3": f"DDR_DQS{low_byte}_P", "G3": f"DDR_DQS{low_byte}_N",
        "H8": f"DDR_DQ{lo + 7}", "H7": f"DDR_DQ{lo + 6}",
        "H3": f"DDR_DQ{lo + 5}", "G2": f"DDR_DQ{lo + 2}",
        "F8": f"DDR_DQ{lo + 4}", "F7": f"DDR_DQ{lo + 1}",
        "F2": f"DDR_DQ{lo + 3}", "E3": f"DDR_DQ{lo + 0}",
        # Upper byte (A..D, south DQ rows under rot=180)
        "D3": f"DDR_DM{high_byte}",
        "C7": f"DDR_DQS{high_byte}_P", "B7": f"DDR_DQS{high_byte}_N",
        "A7": f"DDR_DQ{hi + 7}", "B8": f"DDR_DQ{hi + 6}",
        "C8": f"DDR_DQ{hi + 5}", "D7": f"DDR_DQ{hi + 4}",
        "A3": f"DDR_DQ{hi + 3}", "A2": f"DDR_DQ{hi + 0}",
        "C3": f"DDR_DQ{hi + 2}", "C2": f"DDR_DQ{hi + 1}",
    }


def _dram_nets(ref: str, low_byte: int, high_byte: int) -> Dict[str, str]:
    bmap = _dram_byte_map(low_byte, high_byte)
    out: Dict[str, str] = {}
    for ball, func in DRAM_PIN_FUNC.items():
        if ball in bmap:
            out[ball] = bmap[ball]
        elif func in DRAM_ACC_NET_MAP:
            out[ball] = DRAM_ACC_NET_MAP[func]
        elif func in ("VDD", "VDDQ"):
            out[ball] = "VDD_DDR"
        elif func in ("VSS", "VSSQ"):
            out[ball] = "GND"
        elif func in ("VREFCA", "VREFDQ"):
            out[ball] = "VREF_DDR"
        elif func == "ZQ":
            out[ball] = f"{ref}_ZQ"
        elif func == "NC":
            out[ball] = ""
    return out


# ---------------------------------------------------------------------------
# Coordinate helpers & official KiCad 10 symbol/footprint parsers
# ---------------------------------------------------------------------------
def kicad_world(cx: float, cy: float, deg: float, lx: float, ly: float) -> Tuple[float, float]:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return (round(cx + lx * c + ly * s, 4), round(cy - lx * s + ly * c, 4))


def parse_ffg900_pad_local_xy(mod_path: Path | None = None) -> Dict[str, Tuple[float, float]]:
    """Parse exact local pad coordinates directly from Xilinx_FFG900_FFG901.kicad_mod."""
    mod_path = mod_path or resolve_kicad_mod_path("Package_BGA", "Xilinx_FFG900_FFG901")
    txt = mod_path.read_text(encoding="utf-8")
    pads = re.findall(
        r'\(pad\s+"([^"]+)"\s+smd\s+circle\s+\(at\s+([-\d.]+)\s+([-\d.]+)\)',
        txt,
    )
    assert len(pads) == 900, f"Expected 900 pads in {mod_path}, got {len(pads)}"
    return {p[0]: (float(p[1]), float(p[2])) for p in pads}


def parse_xc7k325t_ffg900_symbol(sym_path: Path | None = None) -> Dict[str, str]:
    """Parse exact ball -> pin_name mapping from KiCad 10 FPGA_Xilinx_Kintex7.kicad_sym."""
    if sym_path is None:
        directory = os.getenv("KICAD10_SYMBOL_DIR") or os.getenv("KICAD_SYMBOL_DIR")
        root = Path(directory) if directory else find_kicad_footprint_root().parent / "symbols"
        sym_path = root / "FPGA_Xilinx_Kintex7.kicad_sym"
    txt = sym_path.read_text(encoding="utf-8")
    start = txt.find('(symbol "XC7K325T-FFG900"')
    assert start >= 0, f'Symbol "XC7K325T-FFG900" not found in {sym_path}'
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
    sym_txt = txt[start:end]
    pins = re.findall(
        r'\(pin\s+\w+\s+\w+\s+\(at\s+[-\d.]+\s+[-\d.]+\s+\d+\)\s+\(length\s+[-\d.]+\)\s+\(name\s+"([^"]+)".*?\(number\s+"([^"]+)"',
        sym_txt,
        re.S,
    )
    mapping = {num: name for name, num in pins}
    assert len(mapping) == 900, f"Expected 900 pins in XC7K325T-FFG900, got {len(mapping)}"
    return mapping


def dram_pad_world(pos: Tuple[float, float, float], ball: str) -> Tuple[float, float]:
    r = FBGA96_ROWS.index(ball[0])
    c = int(ball[1:]) - 1
    return kicad_world(*pos, round(-3.2 + c * 0.8, 4), round(-6.0 + r * 0.8, 4))


# ---------------------------------------------------------------------------
# Authentic XC7K325T-FFG900 HP Bank 32 / 33 / 34 Signal Assignments
# Strictly UG586 compliant: each byte lane stays inside one real Tk byte group,
# uses its real IO_L*_Tk_DQS_* diff pair, avoids VREF/VRN/VRP pins, and is
# ordered monotonically left-to-right by board_x across Banks 32 & 34.
# Bank 33 (dead-center facing U3..U4 gap) carries ALL 25 ACC + real MRCC CK_P/N.
# ---------------------------------------------------------------------------
U1_BYTE_GROUPS: List[Tuple[int, int, str, Tuple[str, str], List[str]]] = [
    # (byte_id, bank, tk, (dqs_p, dqs_n), [dm, dq0..dq7] = 9 SE pins)
    # Bank 32 (Left, board_x = 46.0..51.0 mm) -> BYTE0..3 (U2, U3)
    (0, 32, "T1", ("AJ18", "AK18"), ["AG17", "AK19", "AJ19", "AH19", "AG19", "AE19", "AD19", "AG18", "AF18"]),
    (1, 32, "T2", ("Y19", "Y18"),   ["AB17", "AC19", "AB19", "AE18", "AD18", "AB18", "AA18", "AD17", "AC17"]),
    (2, 32, "T0", ("AH16", "AJ16"), ["AG14", "AJ17", "AH17", "AK16", "AE16", "AK15", "AH15", "AG15", "AF15"]),
    (3, 32, "T3", ("AC16", "AC15"), ["AC14", "AA17", "AA16", "Y16",  "AE15", "AB15", "AA15", "Y15",  "AD14"]),
    # Bank 34 (Right, board_x = 57.0..64.0 mm) -> BYTE4..7 (U4, U5)
    (4, 34, "T3", ("AH7", "AJ7"),   ["AF8",  "AK8",  "AJ8",  "AG7",  "AF7",  "AK6",  "AJ6",  "AK5",  "AK4"]),
    (5, 34, "T0", ("AD2", "AD1"),   ["AC7",  "AE6",  "AD6",  "AC5",  "AD4",  "AC4",  "AD3",  "AC2",  "AC1"]),
    (6, 34, "T1", ("AG4", "AG3"),   ["AE5",  "AG5",  "AF5",  "AE4",  "AF3",  "AE3",  "AF2",  "AF1",  "AE1"]),
    (7, 34, "T2", ("AG2", "AH1"),   ["AH5",  "AJ4",  "AH4",  "AK3",  "AJ3",  "AJ2",  "AH2",  "AK1",  "AJ1"]),
]

# Bank 33 (Center, board_x = 51.0..56.0 mm, board_y = 43.5..49.5 mm) -> 25 ACC + MRCC CK_P/N
U1_BANK33_CK_PAIR: Tuple[str, str] = ("AG10", "AH10")  # IO_L13P_T2_MRCC_33 / IO_L13N_T2_MRCC_33
U1_BANK33_ACC_BALLS: List[Tuple[str, str]] = [
    # T3 (11 non-VREF pins, west side of Bank 33: wx = 51..53)
    ("AK14", "DDR_A14"),
    ("AJ14", "DDR_A13"),
    ("AH14", "DDR_A12"),
    ("AK13", "DDR_A11"),
    ("AJ13", "DDR_A10"),
    ("AG13", "DDR_A9"),
    ("AE13", "DDR_A8"),
    ("AJ12", "DDR_A7"),
    ("AH12", "DDR_A6"),
    ("AG12", "DDR_A5"),
    ("AF12", "DDR_A4"),
    # T2 (10 non-CK pins, center/east of Bank 33: wx = 54..56)
    ("AK11", "DDR_A3"),
    ("AJ11", "DDR_A2"),
    ("AH11", "DDR_A1"),
    ("AK10", "DDR_A0"),
    ("AF10", "DDR_BA0"),
    ("AE10", "DDR_BA1"),
    ("AK9",  "DDR_BA2"),
    ("AJ9",  "DDR_RAS_B"),
    ("AH9",  "DDR_CAS_B"),
    ("AG9",  "DDR_WE_B"),
    # T1 (4 northmost pins in wx = 53..54, zero column overlap with Bank 34)
    ("AF11", "DDR_CS_B"),
    ("AE11", "DDR_CKE"),
    ("AD12", "DDR_ODT"),
    ("AD11", "DDR_DRST_B"),
]

# 26 terminated fly-by nets (24 SE ACC + CK_P/N), ordered on 2x13 B.Cu/F.Cu columns east of U5.
# DDR_CK_P / DDR_CK_N are placed adjacent on B.Cu right at the north end facing U5's ACC/CK row.
VTT_BCU_NETS: List[str] = [
    "DDR_CK_P", "DDR_CK_N",
    "DDR_A0", "DDR_A1", "DDR_A2", "DDR_A3", "DDR_A4", "DDR_A5",
    "DDR_A6", "DDR_A7", "DDR_A8", "DDR_A9", "DDR_A10",
]
VTT_FCU_NETS: List[str] = [
    "DDR_A11", "DDR_A12", "DDR_A13", "DDR_A14",
    "DDR_BA0", "DDR_BA1", "DDR_BA2",
    "DDR_RAS_B", "DDR_CAS_B", "DDR_WE_B",
    "DDR_CS_B", "DDR_CKE", "DDR_ODT",
]
assert len(VTT_BCU_NETS) == 13 and len(VTT_FCU_NETS) == 13

# Backside termination placement for the inline command bus. The pull-down
# splits the VTT bar into two sections with separate ties to the island.
ROW_TERM_ORDER = (
    "DDR_A8", "DDR_A14", "DDR_A6", "DDR_A11", "DDR_A4", "DDR_A1", "DDR_A13",
    "DDR_DRST_B", "DDR_BA1", "DDR_A9", "DDR_A7", "DDR_A12", "DDR_A5", "DDR_A10",
    "DDR_A2", "DDR_A0", "DDR_BA2", "DDR_A3", "DDR_CKE", "DDR_CK_N", "DDR_CK_P",
    "DDR_BA0", "DDR_WE_B", "DDR_CS_B", "DDR_CAS_B", "DDR_ODT", "DDR_RAS_B",
)

# 12 non-HS power/ref/cal nets -> 12 + 115 = 127 total named nets
POWER_REF_CAL_NETS: List[str] = [
    "GND", "VDD_DDR", "VTT", "VREF_DDR",
    "U2_ZQ", "U3_ZQ", "U4_ZQ", "U5_ZQ",
    "DDR_VRN_32", "DDR_VRP_32", "DDR_VRN_33", "DDR_VRP_33",
]


def build_u1_maps(
    pin_name: Dict[str, str],
    pad_local_xy: Dict[str, Tuple[float, float]],
) -> Tuple[Dict[str, str], Dict[str, str], List[dict]]:
    """Build and strictly verify U1 signal + power/ref/cal pin maps against KiCad 10 symbol."""
    sig_map: Dict[str, str] = {}
    summary: List[dict] = []

    prev_avg_x = -1.0
    for byte_id, bank, tk, (dp, dn), se_balls in U1_BYTE_GROUPS:
        assert dp not in sig_map and dn not in sig_map
        assert f"_{tk}_DQS_{bank}" in pin_name[dp] and "P_" in pin_name[dp], (byte_id, dp, pin_name[dp])
        assert f"_{tk}_DQS_{bank}" in pin_name[dn] and "N_" in pin_name[dn], (byte_id, dn, pin_name[dn])
        sig_map[dp] = f"DDR_DQS{byte_id}_P"
        sig_map[dn] = f"DDR_DQS{byte_id}_N"
        assert len(se_balls) == 9
        dm_ball = se_balls[0]
        dq_balls = se_balls[1:]
        for b, nname in [(dm_ball, f"DDR_DM{byte_id}")] + [
            (qb, f"DDR_DQ{byte_id * 8 + j}") for j, qb in enumerate(dq_balls)
        ]:
            assert b not in sig_map
            nm = pin_name[b]
            assert f"_{tk}_" in nm and nm.endswith(f"_{bank}") and "VREF" not in nm and "DQS" not in nm, (
                byte_id, b, nm
            )
            sig_map[b] = nname
        grp_balls = [dp, dn] + se_balls
        wpts = [kicad_world(*U1_POS, *pad_local_xy[b]) for b in grp_balls]
        avg_x = sum(p[0] for p in wpts) / len(wpts)
        assert avg_x > prev_avg_x, f"BYTE{byte_id} avg_x={avg_x:.2f} not > {prev_avg_x:.2f}"
        prev_avg_x = avg_x
        summary.append({
            "group": f"BYTE{byte_id}",
            "bank": bank,
            "tk": tk,
            "dqs": f"{dp}/{dn}",
            "x_min": min(p[0] for p in wpts),
            "x_max": max(p[0] for p in wpts),
            "avg_x": round(avg_x, 2),
            "y_min": min(p[1] for p in wpts),
            "y_max": max(p[1] for p in wpts),
        })

    # Bank 33 ACC + MRCC CK pair
    ck_p, ck_n = U1_BANK33_CK_PAIR
    assert "MRCC_33" in pin_name[ck_p] and "P_" in pin_name[ck_p]
    assert "MRCC_33" in pin_name[ck_n] and "N_" in pin_name[ck_n]
    sig_map[ck_p] = "DDR_CK_P"
    sig_map[ck_n] = "DDR_CK_N"
    assert len(U1_BANK33_ACC_BALLS) == 25
    for b, nname in U1_BANK33_ACC_BALLS:
        assert b not in sig_map
        nm = pin_name[b]
        assert nm.startswith("IO_") and nm.endswith("_33") and "VREF" not in nm and "VRN" not in nm and "VRP" not in nm
        sig_map[b] = nname

    b33_balls = [ck_p, ck_n] + [b for b, _ in U1_BANK33_ACC_BALLS]
    b33_wpts = [kicad_world(*U1_POS, *pad_local_xy[b]) for b in b33_balls]
    summary.append({
        "group": "ACC+CK",
        "bank": 33,
        "tk": "T1..T3",
        "dqs": f"{ck_p}/{ck_n} (MRCC)",
        "x_min": min(p[0] for p in b33_wpts),
        "x_max": max(p[0] for p in b33_wpts),
        "avg_x": round(sum(p[0] for p in b33_wpts) / len(b33_wpts), 2),
        "y_min": min(p[1] for p in b33_wpts),
        "y_max": max(p[1] for p in b33_wpts),
    })

    # Power, VREF, DCI, and nearby GND balls in Banks 32/33/34
    pwr_map: Dict[str, str] = {}
    for ball, nm in pin_name.items():
        if nm in ("VCCO_32", "VCCO_33", "VCCO_34"):
            pwr_map[ball] = "VDD_DDR"
        elif nm in (
            "IO_L6N_T0_VREF_32", "IO_L19N_T3_VREF_32",
            "IO_L6N_T0_VREF_33", "IO_L19N_T3_VREF_33",
            "IO_L6N_T0_VREF_34", "IO_L19N_T3_VREF_34",
        ):
            pwr_map[ball] = "VREF_DDR"
        elif nm == "IO_0_VRN_32":
            pwr_map[ball] = "DDR_VRN_32"
        elif nm == "IO_25_VRP_32":
            pwr_map[ball] = "DDR_VRP_32"
        elif nm == "IO_0_VRN_33":
            pwr_map[ball] = "DDR_VRN_33"
        elif nm == "IO_25_VRP_33":
            pwr_map[ball] = "DDR_VRP_33"
        elif nm == "GND":
            wx, wy = kicad_world(*U1_POS, *pad_local_xy[ball])
            if 44.5 <= wx <= 65.0 and 42.5 <= wy <= 55.0:
                pwr_map[ball] = "GND"

    assert not (set(sig_map) & set(pwr_map)), f"Overlap: {set(sig_map) & set(pwr_map)}"
    assert len(sig_map) == 115, f"Expected 115 HS nets on U1, got {len(sig_map)}"
    assert len(set(sig_map.values())) == 115
    return sig_map, pwr_map, summary


def _seg(nid: int, layer: str, x0: float, y0: float, x1: float, y1: float, w: float, tag: str) -> str:
    return (
        f'\t(segment (start {x0:.4f} {y0:.4f}) (end {x1:.4f} {y1:.4f}) '
        f'(width {w:.3f}) (layer "{layer}") (net {nid}) (uuid "{deterministic_uuid(tag)}"))'
    )


def _via(nid: int, x: float, y: float, tag: str, size: float = 0.40, drill: float = 0.20) -> str:
    return (
        f'\t(via (at {x:.4f} {y:.4f}) (size {size:.3f}) (drill {drill:.3f}) '
        f'(layers "F.Cu" "B.Cu") (net {nid}) (uuid "{deterministic_uuid(tag)}"))'
    )


def build_kintex7_4x_ddr3_unrouted_board(
    out_pcb: Path,
    *,
    termination_package: str = "0201",
    row_fanout: bool = False,
) -> Dict[str, object]:
    """Emit the real official-footprint 115-HS-net Kintex-7 XC7K325T + 4x DDR3L board."""
    if termination_package not in ("0201", "0402"):
        raise ValueError(
            f"Unsupported termination_package={termination_package!r}; expected '0201' or '0402'"
        )
    is_0201 = termination_package == "0201"
    if row_fanout and not is_0201:
        raise ValueError("The row fanout uses 0201 terminations")
    term_fp_name = "R_0201_0603Metric" if is_0201 else "R_0402_1005Metric"
    term_pad_dx = 0.32 if is_0201 else 0.51
    pad_local_xy = parse_ffg900_pad_local_xy()
    pin_name = parse_xc7k325t_ffg900_symbol()
    u1_sig, u1_pwr, bank_summary = build_u1_maps(pin_name, pad_local_xy)

    all_hs = sorted(set(u1_sig.values()))
    assert len(all_hs) == 115
    assert len(POWER_REF_CAL_NETS) == 12
    net_names = [""] + POWER_REF_CAL_NETS + all_hs
    assert len(net_names) == 128  # net 0 + 127 named nets
    nid = {n: i for i, n in enumerate(net_names)}

    u1_map = {**u1_sig, **u1_pwr}
    dram_maps: Dict[str, Dict[str, str]] = {
        ref: _dram_nets(ref, lo, hi) for ref, _pos, (lo, hi) in DRAM_PLACEMENTS
    }

    footprints: List[str] = []
    segs: List[str] = []
    vias: List[str] = []
    used_vias: Dict[Tuple[int, int], int] = {}

    def _add_via(n: int, x: float, y: float, tag: str) -> None:
        key = (int(round(x * 100)), int(round(y * 100)))
        if key not in used_vias:
            used_vias[key] = n
            vias.append(_via(n, x, y, tag))

    # 1. Embed real official KiCad 10 BGA footprints verbatim
    footprints.append(
        embed_official_footprint(
            "Package_BGA",
            "Xilinx_FFG900_FFG901",
            reference="U1",
            value="XC7K325T-FFG900",
            at_xy_rot=U1_POS,
            pad_nets={b: (nid[n], n) for b, n in u1_map.items() if n},
        )
    )
    for ref, pos, _bytes in DRAM_PLACEMENTS:
        dmap = dram_maps[ref]
        footprints.append(
            embed_official_footprint(
                "Package_BGA",
                "Micron_FBGA-96_7.5x13.5mm_Layout9x16_P0.8mm",
                reference=ref,
                value="MT41K256M16TW-107",
                at_xy_rot=pos,
                pad_nets={b: (nid[n], n) for b, n in dmap.items() if n},
            )
        )

    # 2. Fan out ALL non-DDR BGA balls (GND, VDD_DDR, VREF_DDR, ZQ, VRN, VRP)
    non_ddr_bga_vias: Dict[str, List[Tuple[float, float]]] = {}
    fanout_nets = {
        "VREF_DDR", "DDR_VRN_32", "DDR_VRP_32", "DDR_VRN_33", "DDR_VRP_33",
        "U2_ZQ", "U3_ZQ", "U4_ZQ", "U5_ZQ", "GND", "VDD_DDR",
    }

    def _fanout_bga_non_ddr(
        ref: str,
        pos: Tuple[float, float, float],
        bmap: Dict[str, str],
        is_u1: bool,
    ) -> None:
        ordered_balls = sorted(
            (b for b, n in bmap.items() if n in fanout_nets),
            key=lambda b: (0 if bmap[b] not in ("GND", "VDD_DDR") else 1, b),
        )
        cx, cy = pos[0], pos[1]
        step = 0.50 if is_u1 else 0.40
        min_via_dist = 0.90 if is_u1 else 0.72
        for b in ordered_balls:
            n = bmap[b]
            px, py = (
                kicad_world(*U1_POS, *pad_local_xy[b])
                if is_u1
                else dram_pad_world(pos, b)
            )
            cands: List[Tuple[float, float, float, bool]] = []
            if row_fanout and not is_u1:
                # Leave ordered B.Cu lanes for the repeated command bus.
                # Stagger the outer power fence, then escape the inner pads
                # into the open interstices between the command vias.
                offsets = {"L8": (.4, -.4), "K2": (.4, .4),
                           "J2": (-.4, .4), "H2": (-.4, .4)}
                if b in offsets:
                    dx, dy = offsets[b]
                    cands.append((-200.0, round(px + dx, 4), round(py + dy, 4), False))
                if abs(px-cx) > 2.6 and py < cy-2:
                    half = 4.4 if n == "GND" else 5.0
                    cands.append((-200.0, round(cx + math.copysign(half, px-cx), 4), py, False))
            if not is_u1 and abs(px - cx) > 2.6:
                # Micron TN-41-01 outer-column straight-out power fanout (leaves row channels clear)
                sx = 1.0 if px > cx else -1.0
                cands.append((-50.0, round(px + sx * 0.80, 4), round(py, 4), False))
            for dx in (-step, step):
                for dy in (-step, step):
                    vx, vy = round(px + dx, 4), round(py + dy, 4)
                    vkey = (int(round(vx * 100)), int(round(vy * 100)))
                    if n in ("GND", "VDD_DDR") and used_vias.get(vkey) == nid[n]:
                        cands.append((-100.0, vx, vy, True))
                        continue
                    score = math.hypot(vx - cx, vy - cy)
                    if is_u1:
                        # Prefer south/inward diagonal on U1 so north shoreline stays unobstructed
                        if dy < 0:
                            score += 5.0
                    else:
                        dist_x_ball = abs(px - cx)
                        dist_x_via = abs(vx - cx)
                        if dist_x_ball > 2.6:
                            score = -dist_x_via * 3.0 + abs(vy - cy) * 0.1
                        elif dist_x_ball < 1.8:
                            score = dist_x_via * 3.0 + abs(vy - cy) * 0.1
                        else:
                            score = -dist_x_via * 1.5 + abs(vy - cy) * 0.1
                    cands.append((score, vx, vy, False))
            cands.sort(key=lambda t: t[0])
            placed = False
            for _, vx, vy, is_shared in cands:
                if not is_shared and any(
                    math.hypot(vx - ux / 100.0, vy - uy / 100.0) < min_via_dist
                    for ux, uy in used_vias
                ):
                    continue
                if not is_shared:
                    _add_via(nid[n], vx, vy, f"pwr_via:{ref}:{b}")
                segs.append(
                    _seg(
                        nid[n],
                        "F.Cu",
                        px, py, vx, vy,
                        0.10 if is_u1 else 0.09,
                        f"pwr_dog:{ref}:{b}",
                    )
                )
                if n not in ("GND", "VDD_DDR"):
                    non_ddr_bga_vias.setdefault(n, []).append((vx, vy))
                placed = True
                break
            assert placed, f"Could not place non-DDR via for {ref}.{b} ({n})"

    _fanout_bga_non_ddr("U1", U1_POS, u1_map, is_u1=True)
    for ref, pos, _bytes in DRAM_PLACEMENTS:
        _fanout_bga_non_ddr(ref, pos, dram_maps[ref], is_u1=False)

    # -----------------------------------------------------------------------
    # 3. 26x R_VTT (39.2 ohm) east of U5
    # -----------------------------------------------------------------------
    vtt_rx = 94.62 if is_0201 else 95.2
    vtt_y0 = 14.50 if is_0201 else 14.8
    vtt_step = 0.90 if is_0201 else 1.05
    if row_fanout:
        vtt_rx, vtt_y0, vtt_step = 100.32, 9.05, .75
    vtt_bar_x = round(vtt_rx + term_pad_dx, 4)
    vtt_via_dx = 0.76 if is_0201 else 0.90
    r_idx = 1
    for i, tnet in enumerate(VTT_BCU_NETS + VTT_FCU_NETS):
        rear = row_fanout or i < len(VTT_BCU_NETS)
        slot = ROW_TERM_ORDER.index(tnet) if row_fanout else i % len(VTT_BCU_NETS)
        ry = round(vtt_y0 + slot * vtt_step, 4)
        footprints.append(
            embed_official_footprint(
                "Resistor_SMD",
                term_fp_name,
                reference=f"R_VTT{r_idx}",
                value="39.2",
                at_xy_rot=(vtt_rx, ry, 180.0 if rear else 0.0),
                pad_nets={"1": (nid[tnet], tnet), "2": (nid["VTT"], "VTT")},
                layer="B.Cu" if rear else "F.Cu",
                hide_ref=True,
                hide_val=True,
            )
        )
        r_idx += 1
    assert r_idx == 27
    if row_fanout:
        bars = [("B.Cu", 0, 6, "b1"), ("B.Cu", 8, 26, "b2")]
        ties = (0, 5, 9, 14, 19, 24, 26)
    else:
        bars = [("F.Cu", 0, 12, "f"), ("B.Cu", 0, 12, "b")]
        ties = (0, 4, 8, 12)
    for layer, first, last, tag in bars:
        segs.append(_seg(nid["VTT"], layer, vtt_bar_x, vtt_y0+first*vtt_step,
                         vtt_bar_x, vtt_y0+last*vtt_step, .25 if is_0201 else .30, "vtt_bar_"+tag))
    for k, slot in enumerate(ties):
        vy = round(vtt_y0 + slot*vtt_step, 4)
        vx = round(vtt_bar_x + vtt_via_dx, 4)
        _add_via(nid["VTT"], vx, vy, f"vtt_island_via_{k}")
        for layer, tag in (("F.Cu", "f"), ("B.Cu", "b")):
            if layer == "F.Cu" and row_fanout:
                continue
            segs.append(_seg(nid["VTT"], layer, vtt_bar_x, vy, vx, vy, .22 if is_0201 else .25,
                             f"vtt_tie_{tag}_{k}"))

    # 4. R_RST (4.7k pull-down on DDR_DRST_B to GND) tucked east of U5
    rst_rx = 94.62 if is_0201 else 98.8
    rst_ry = 26.40 if is_0201 else 15.0
    rst_gnd_vx = 95.70 if is_0201 else 100.2
    rst_layer = "B.Cu" if row_fanout else "F.Cu"
    if row_fanout:
        rst_rx = vtt_rx
        rst_ry = vtt_y0 + ROW_TERM_ORDER.index("DDR_DRST_B") * vtt_step
        rst_gnd_vx = round(vtt_bar_x + vtt_via_dx, 4)
    footprints.append(
        embed_official_footprint(
            "Resistor_SMD",
            term_fp_name,
            reference="R_RST",
            value="4.7k",
            at_xy_rot=(rst_rx, rst_ry, 180.0 if row_fanout else 0.0),
            layer=rst_layer,
            pad_nets={"1": (nid["DDR_DRST_B"], "DDR_DRST_B"), "2": (nid["GND"], "GND")},
            hide_ref=False,
            hide_val=True,
        )
    )
    _add_via(nid["GND"], rst_gnd_vx, rst_ry, "rst_gnd_via")
    segs.append(_seg(nid["GND"], rst_layer, round(rst_rx + term_pad_dx, 4), rst_ry,
                     rst_gnd_vx, rst_ry, 0.20, "rst_gnd_seg"))

    # 5. 4x R_ZQ (240 ohm to GND) tucked cleanly west of U2..U5
    aux_in2_links: List[Tuple[str, Tuple[float, float], Tuple[float, float]]] = []
    aux_bcu_links: List[Tuple[str, Tuple[float, float], Tuple[float, float]]] = []
    for zidx, (ref, pos, _bytes) in enumerate(DRAM_PLACEMENTS, start=1):
        zqnet = f"{ref}_ZQ"
        rx = round(pos[0] - (5.48 if is_0201 else 6.2), 4)
        ry = (26.5 if ref == 'U2' else 25.5) if row_fanout else (19.6 if ref == "U2" else 21.6)
        footprints.append(
            embed_official_footprint(
                "Resistor_SMD",
                term_fp_name,
                reference=f"R_ZQ{zidx}",
                value="240",
                at_xy_rot=(rx, ry, 180.0),
                pad_nets={"1": (nid[zqnet], zqnet), "2": (nid["GND"], "GND")},
                hide_ref=True,
                hide_val=True,
            )
        )
        r1x = round(rx + term_pad_dx, 4)
        rvx, rvy = r1x, round(ry + 0.95, 4)
        _add_via(nid[zqnet], rvx, rvy, f"R_ZQ{zidx}_pad_via")
        segs.append(_seg(nid[zqnet], "F.Cu", r1x, ry, rvx, rvy, 0.14, f"R_ZQ{zidx}_f1"))
        aux_in2_links.append((zqnet, non_ddr_bga_vias[zqnet][0], (rvx, rvy)))
        gvx = round(rx - (1.02 if is_0201 else 1.25), 4)
        _add_via(nid["GND"], gvx, ry, f"R_ZQ{zidx}_gnd_via")
        segs.append(_seg(nid["GND"], "F.Cu", round(rx - term_pad_dx, 4), ry, gvx, ry, 0.20, f"R_ZQ{zidx}_gnd"))

    # 6. DCI VRN/VRP resistors (80.6 ohm) for Bank 32 (west of U1) & Bank 33 (east of U1)
    dci_specs = [
        ("R_VRN_32", "DDR_VRN_32", "VDD_DDR", 30.8, 54.0, 0.0),
        ("R_VRP_32", "DDR_VRP_32", "GND",     30.8, 52.0, 0.0),
        ("R_VRN_33", "DDR_VRN_33", "VDD_DDR", 68.2, 54.0, 180.0),
        ("R_VRP_33", "DDR_VRP_33", "GND",     68.2, 52.0, 180.0),
    ]
    for rref, vnet, pwr_net, rx, ry, rrot in dci_specs:
        footprints.append(
            embed_official_footprint(
                "Resistor_SMD",
                term_fp_name,
                reference=rref,
                value="80.6",
                at_xy_rot=(rx, ry, rrot),
                pad_nets={"1": (nid[vnet], vnet), "2": (nid[pwr_net], pwr_net)},
                hide_ref=True,
                hide_val=True,
            )
        )
        sx = -1.0 if rrot == 0.0 else 1.0
        r1x = round(rx + sx * term_pad_dx, 4)
        r2x = round(rx - sx * term_pad_dx, 4)
        # VRN (ry=54.0) drops south (+0.85) directly to bus_y=56.0;
        # VRP (ry=52.0) goes north (-0.85), steps outward 1.0 mm, then drops to bus_y=56.8 (zero crossing!).
        dy_sign = 1.0 if "VRN" in rref else -1.0
        rvx, rvy = r1x, round(ry + dy_sign * 0.85, 4)
        _add_via(nid[vnet], rvx, rvy, f"{rref}_pad_via")
        segs.append(_seg(nid[vnet], "F.Cu", r1x, ry, rvx, rvy, 0.14, f"{rref}_f1"))
        pvx, pvy = r2x, round(ry + dy_sign * 0.85, 4)
        _add_via(nid[pwr_net], pvx, pvy, f"{rref}_pwr_via")
        segs.append(_seg(nid[pwr_net], "F.Cu", r2x, ry, pvx, pvy, 0.20, f"{rref}_pwr"))
        target_pt = non_ddr_bga_vias[vnet][0]
        if "VRN" in rref:
            ex = 50.0 if "32" in rref else 52.0
            aux_bcu_links.append((vnet, (rvx, rvy), (rvx, 56.0)))
            aux_bcu_links.append((vnet, (rvx, 56.0), (ex, 56.0)))
            aux_bcu_links.append((vnet, (ex, 56.0), target_pt))
        else:
            ox = round(rvx + sx * 1.0, 4)
            ex = 49.0 if "32" in rref else 52.5
            aux_bcu_links.append((vnet, (rvx, rvy), (ox, rvy)))
            aux_bcu_links.append((vnet, (ox, rvy), (ox, 56.8)))
            aux_bcu_links.append((vnet, (ox, 56.8), (ex, 56.8)))
            aux_bcu_links.append((vnet, (ex, 56.8), target_pt))

    # 7. VREF_DDR divider (R_VREF1, R_VREF2) + C_VREF tucked west of U1 (X=30.8, Y=45.6..48.8)
    footprints.append(
        embed_official_footprint(
            "Resistor_SMD", "R_0402_1005Metric",
            reference="R_VREF1", value="1k", at_xy_rot=(30.8, 45.6, 0.0),
            pad_nets={"1": (nid["VDD_DDR"], "VDD_DDR"), "2": (nid["VREF_DDR"], "VREF_DDR")},
            hide_ref=True, hide_val=True,
        )
    )
    footprints.append(
        embed_official_footprint(
            "Resistor_SMD", "R_0402_1005Metric",
            reference="R_VREF2", value="1k", at_xy_rot=(30.8, 47.2, 0.0),
            pad_nets={"1": (nid["GND"], "GND"), "2": (nid["VREF_DDR"], "VREF_DDR")},
            hide_ref=True, hide_val=True,
        )
    )
    footprints.append(
        embed_official_footprint(
            "Capacitor_SMD", "C_0402_1005Metric",
            reference="C_VREF", value="100nF", at_xy_rot=(30.8, 48.8, 0.0),
            pad_nets={"1": (nid["GND"], "GND"), "2": (nid["VREF_DDR"], "VREF_DDR")},
            hide_ref=True, hide_val=True,
        )
    )
    _add_via(nid["VDD_DDR"], 29.4, 45.6, "vref1_vdd")
    segs.append(_seg(nid["VDD_DDR"], "F.Cu", 29.4, 45.6, 30.29, 45.6, 0.20, "vref1_vdd_s"))
    _add_via(nid["GND"], 29.4, 47.2, "vref2_gnd")
    segs.append(_seg(nid["GND"], "F.Cu", 29.4, 47.2, 30.29, 47.2, 0.20, "vref2_gnd_s"))
    _add_via(nid["GND"], 29.4, 48.8, "cvref_gnd")
    segs.append(_seg(nid["GND"], "F.Cu", 29.4, 48.8, 30.32, 48.8, 0.20, "cvref_gnd_s"))
    segs.append(_seg(nid["VREF_DDR"], "F.Cu", 31.31, 45.6, 31.31, 48.8, 0.20, "vref_join"))
    segs.append(_seg(nid["VREF_DDR"], "F.Cu", 31.28, 48.8, 31.31, 48.8, 0.20, "cvref_join"))
    vref_src = (32.2, 47.2)
    _add_via(nid["VREF_DDR"], vref_src[0], vref_src[1], "vref_src_via")
    segs.append(_seg(nid["VREF_DDR"], "F.Cu", 31.31, 47.2, vref_src[0], vref_src[1], 0.20, "vref_src_s"))

    # Clean In2.Cu VREF_DDR star distribution STRICTLY outside U1 & U2..U5 BGA dogbone sites!
    # - U1 feeder runs south to Y=57.2 (below Bank 32/33/34 HS rows) then spurs north to each VREF ball.
    # - DRAM feeder runs west outside U2 (X=11.0) to Y=2.0 (north of Y=3.5..14.0 highway),
    #   then drops vertically down each DRAM's depopulated center alley (cols 4-6: X=20.4, 42.8, 65.2, 87.6).
    u1_vrefs = sorted((p for p in non_ddr_bga_vias["VREF_DDR"] if p[1] > 35.0), key=lambda p: p[0])
    dram_vrefs = sorted((p for p in non_ddr_bga_vias["VREF_DDR"] if p[1] <= 35.0), key=lambda p: (p[0], p[1]))

    aux_in2_links.append(("VREF_DDR", vref_src, (32.2, 57.6)))
    if u1_vrefs:
        u1_bus_y = 57.6
        prev_x = 32.2
        for pt in u1_vrefs:
            # Share the x=50.00 mm vertical trunk for (50.5, 49.0) so (50.5, 50.0)/(50.5, 51.0)
            # remain unobstructed for U1.AC14/AB15 escape dogbones (see #260).
            if abs(pt[0] - 50.5) < 0.05 and abs(pt[1] - 49.0) < 0.05:
                aux_in2_links.append(("VREF_DDR", (50.0, 49.5), pt))
                continue
            aux_in2_links.append(("VREF_DDR", (prev_x, u1_bus_y), (pt[0], u1_bus_y)))
            aux_in2_links.append(("VREF_DDR", (pt[0], u1_bus_y), pt))
            prev_x = pt[0]

    # Route DRAM star feeder around outside of U1 & U2 (Y=2.0 spine)
    aux_in2_links.append(("VREF_DDR", (32.2, 57.6), (11.0, 57.6)))
    aux_in2_links.append(("VREF_DDR", (11.0, 57.6), (11.0, 2.0)))
    prev_spine_x = 11.0
    for ref, pos, _bytes in DRAM_PLACEMENTS:
        cx, cy = pos[0], pos[1]
        dv = sorted(p for p in dram_vrefs if abs(p[0] - cx) < 5.0)
        aux_in2_links.append(("VREF_DDR", (prev_spine_x, 2.0), (cx, 2.0)))
        aux_in2_links.append(("VREF_DDR", (cx, 2.0), (cx, cy)))
        for pt in dv:
            aux_in2_links.append(("VREF_DDR", (cx, cy), pt))
        prev_spine_x = cx

    # -----------------------------------------------------------------------
    # 8. Decoupling Capacitors (official C_0402_1005Metric)
    #    Strictly outside mid-board (Y=28.8..42.0) and north (Y=3.5..14.0) highways!
    # -----------------------------------------------------------------------
    decap_specs: List[Tuple[str, str, float, float, str]] = [
        # U1 south perimeter (8x VDD_DDR, Y=76.4, clear of U1 crtyd Y=74.5 and edge Y=80.0)
        ("C1", "100nF", 36.0, 76.4, "VDD_DDR"),
        ("C2", "100nF", 39.8, 76.4, "VDD_DDR"),
        ("C3", "100nF", 43.6, 76.4, "VDD_DDR"),
        ("C4", "4.7uF", 47.4, 76.4, "VDD_DDR"),
        ("C5", "4.7uF", 51.2, 76.4, "VDD_DDR"),
        ("C6", "100nF", 55.0, 76.4, "VDD_DDR"),
        ("C7", "100nF", 58.8, 76.4, "VDD_DDR"),
        ("C8", "100nF", 62.6, 76.4, "VDD_DDR"),
        # U1 west & east bulk decaps
        ("C9",  "4.7uF", 30.8, 57.6, "VDD_DDR"),
        ("C10", "4.7uF", 30.8, 60.4, "VDD_DDR"),
        ("C11", "4.7uF", 68.2, 57.6, "VDD_DDR"),
        ("C12", "4.7uF", 68.2, 60.4, "VDD_DDR"),
        # U2 west edge (X=13.8)
        ("C13", "100nF", 13.8, 15.6, "VDD_DDR"),
        ("C14", "100nF", 13.8, 23.0, "VDD_DDR"),
        ("C15", "100nF", 13.8, 25.4, "VDD_DDR"),
        ("C16", "4.7uF", 13.8, 27.6, "VDD_DDR"),
        # U2..U5 north edge (Y=1.9, strictly north of Y=3.5..14.0 routing highway!)
        ("C17", "100nF", 17.6, 1.9, "VDD_DDR"),
        ("C18", "100nF", 20.4, 1.9, "VDD_DDR"),
        ("C19", "4.7uF", 23.2, 1.9, "VDD_DDR"),
        ("C20", "100nF", 40.0, 1.9, "VDD_DDR"),
        ("C21", "100nF", 42.8, 1.9, "VDD_DDR"),
        ("C22", "4.7uF", 45.6, 1.9, "VDD_DDR"),
        ("C23", "100nF", 62.4, 1.9, "VDD_DDR"),
        ("C24", "100nF", 65.2, 1.9, "VDD_DDR"),
        ("C25", "4.7uF", 68.0, 1.9, "VDD_DDR"),
        ("C26", "100nF", 84.8, 1.9, "VDD_DDR"),
        ("C27", "100nF", 87.6, 1.9, "VDD_DDR"),
        ("C28", "4.7uF", 90.4, 1.9, "VDD_DDR"),
        # U5 east VTT island decaps (drop directly into In2.Cu VTT island!)
        ("C_VTT1", "100nF", 102.8 if row_fanout else 97.3 if is_0201 else 98.8, 15.6 if is_0201 else 17.8, "VTT"),
        ("C_VTT2", "100nF", 102.8 if row_fanout else 97.3 if is_0201 else 98.8, 18.2 if is_0201 else 20.8, "VTT"),
        ("C_VTT3", "100nF", 102.8 if row_fanout else 97.3 if is_0201 else 98.8, 20.8 if is_0201 else 23.8, "VTT"),
        ("C_VTT4", "4.7uF", 102.8 if row_fanout else 97.3 if is_0201 else 98.8, 23.4 if is_0201 else 26.8, "VTT"),
    ]
    for cref, cval, cx, cy, pnet in decap_specs:
        footprints.append(
            embed_official_footprint(
                "Capacitor_SMD",
                "C_0402_1005Metric",
                reference=cref,
                value=cval,
                at_xy_rot=(cx, cy, 0.0),
                pad_nets={"1": (nid[pnet], pnet), "2": (nid["GND"], "GND")},
                hide_ref=True,
                hide_val=True,
            )
        )
        p1x, p2x = round(cx - 0.48, 4), round(cx + 0.48, 4)
        # North edge caps drop vias to Y=1.0 (away from Y=3.5 highway); others drop +0.95 mm south
        vy = round(cy - 0.95, 4) if cy < 3.0 else round(cy + 0.95, 4)
        _add_via(nid[pnet], p1x, vy, f"{cref}_pwr_via")
        segs.append(_seg(nid[pnet], "F.Cu", p1x, cy, p1x, vy, 0.20, f"{cref}_pwr_s"))
        _add_via(nid["GND"], p2x, vy, f"{cref}_gnd_via")
        segs.append(_seg(nid["GND"], "F.Cu", p2x, cy, p2x, vy, 0.20, f"{cref}_gnd_s"))

    # -----------------------------------------------------------------------
    # Write initial PCB with zones, then route In2.Cu DC links with 8-dir A*
    # -----------------------------------------------------------------------
    net_lines = "\n".join(f'\t(net {i} "{n}")' for i, n in enumerate(net_names))
    pcb_text = (
        '(kicad_pcb\n'
        '\t(version 20241229)\n'
        '\t(generator "ddr_router_kintex7_4x_builder")\n'
        '\t(generator_version "1.0")\n'
        '\t(general (thickness 1.6))\n'
        '\t(paper "A4")\n'
        '\t(layers\n'
        '\t\t(0 "F.Cu" signal)\n'
        '\t\t(1 "In1.Cu" power)\n'
        '\t\t(2 "In2.Cu" power)\n'
        '\t\t(31 "B.Cu" signal)\n'
        '\t\t(36 "B.SilkS" user "B.Silkscreen")\n'
        '\t\t(37 "F.SilkS" user "F.Silkscreen")\n'
        '\t\t(38 "B.Mask" user)\n'
        '\t\t(39 "F.Mask" user)\n'
        '\t\t(40 "Dwgs.User" user "User.Drawings")\n'
        '\t\t(41 "Cmts.User" user "User.Comments")\n'
        '\t\t(44 "Edge.Cuts" user)\n'
        '\t\t(46 "B.CrtYd" user "B.Courtyard")\n'
        '\t\t(47 "F.CrtYd" user "F.Courtyard")\n'
        '\t\t(48 "B.Fab" user)\n'
        '\t\t(49 "F.Fab" user)\n'
        '\t)\n'
        '\t(setup\n'
        '\t\t(stackup\n'
        '\t\t\t(layer "F.SilkS" (type "Top Silk Screen"))\n'
        '\t\t\t(layer "F.Paste" (type "Top Solder Paste"))\n'
        '\t\t\t(layer "F.Mask" (type "Top Solder Mask") (thickness 0.01))\n'
        '\t\t\t(layer "F.Cu" (type "copper") (thickness 0.035))\n'
        '\t\t\t(layer "dielectric 1" (type "prepreg") (thickness 0.0994) (material "FR4") (epsilon_r 4.05) (loss_tangent 0.02))\n'
        '\t\t\t(layer "In1.Cu" (type "copper") (thickness 0.0152))\n'
        '\t\t\t(layer "dielectric 2" (type "core") (thickness 1.265) (material "FR4") (epsilon_r 4.6) (loss_tangent 0.02))\n'
        '\t\t\t(layer "In2.Cu" (type "copper") (thickness 0.0152))\n'
        '\t\t\t(layer "dielectric 3" (type "prepreg") (thickness 0.0994) (material "FR4") (epsilon_r 4.05) (loss_tangent 0.02))\n'
        '\t\t\t(layer "B.Cu" (type "copper") (thickness 0.035))\n'
        '\t\t\t(layer "B.Mask" (type "Bottom Solder Mask") (thickness 0.01))\n'
        '\t\t\t(layer "B.Paste" (type "Bottom Solder Paste"))\n'
        '\t\t\t(layer "B.SilkS" (type "Bottom Silk Screen"))\n'
        '\t\t\t(copper_finish "ENIG")\n'
        '\t\t)\n'
        '\t\t(pad_to_mask_clearance 0.05)\n'
        '\t)\n'
        + net_lines + "\n"
        f'\t(gr_rect (start 0 0) (end {BOARD_W} {BOARD_H}) (stroke (width 0.15) (type default)) (fill none) (layer "Edge.Cuts") (uuid "{deterministic_uuid("k7_edge_cuts")}"))\n'
        + "\n".join("\t" + fp for fp in footprints) + "\n"
        + "\n".join(segs) + "\n"
        + "\n".join(vias) + "\n"
        f'\t(zone (net {nid["GND"]}) (net_name "GND") (layer "In1.Cu") (uuid "{deterministic_uuid("k7_zone_gnd")}")\n'
        '\t\t(connect_pads (clearance 0.15))\n'
        '\t\t(min_thickness 0.10)\n'
        '\t\t(fill yes (thermal_gap 0.25) (thermal_bridge_width 0.25))\n'
        f'\t\t(polygon (pts (xy 0.5 0.5) (xy {BOARD_W - 0.5} 0.5) (xy {BOARD_W - 0.5} {BOARD_H - 0.5}) (xy 0.5 {BOARD_H - 0.5})))\n'
        '\t)\n'
        f'\t(zone (net {nid["VDD_DDR"]}) (net_name "VDD_DDR") (layer "In2.Cu") (priority 0) (uuid "{deterministic_uuid("k7_zone_vdd")}")\n'
        '\t\t(connect_pads (clearance 0.15))\n'
        '\t\t(min_thickness 0.10)\n'
        '\t\t(fill yes (thermal_gap 0.25) (thermal_bridge_width 0.25))\n'
        f'\t\t(polygon (pts (xy 0.5 0.5) (xy {BOARD_W - 0.5} 0.5) (xy {BOARD_W - 0.5} {BOARD_H - 0.5}) (xy 0.5 {BOARD_H - 0.5})))\n'
        '\t)\n'
        f'\t(zone (net {nid["VTT"]}) (net_name "VTT") (layer "In2.Cu") (priority 1) (uuid "{deterministic_uuid("k7_zone_vtt")}")\n'
        '\t\t(connect_pads (clearance 0.15))\n'
        '\t\t(min_thickness 0.10)\n'
        '\t\t(fill yes (thermal_gap 0.25) (thermal_bridge_width 0.25))\n'
        f'\t\t(polygon (pts (xy {100.4 if row_fanout else 94.9 if is_0201 else 94.0} {8.6 if row_fanout else 14.0}) (xy {104.5 if row_fanout else 98.9 if is_0201 else 105.0} {8.6 if row_fanout else 14.0}) (xy {104.5 if row_fanout else 98.9 if is_0201 else 105.0} {29.0 if row_fanout else 25.4 if is_0201 else 29.0}) (xy {100.4 if row_fanout else 94.9 if is_0201 else 94.0} {29.0 if row_fanout else 25.4 if is_0201 else 29.0})))\n'
        '\t)\n'
        ')\n'
    )
    out_pcb.parent.mkdir(parents=True, exist_ok=True)
    out_pcb.write_text(pcb_text, encoding="utf-8")

    # Route static DC In2.Cu links (VREF_DDR, U2..U5_ZQ, DDR_VRN_32/33, DDR_VRP_32/33)
    # strictly avoiding all other-net through-vias with >= 0.26 mm margin (0 DRC errors!).
    from ddr_router.config import RouterConfig
    from ddr_router.io import read_kicad_pcb, write_kicad_pcb
    from ddr_router.model.solution import RoutingSolution

    cfg = RouterConfig()
    b_pre = read_kicad_pcb(out_pcb, cfg)

    dc_obstacles = list(b_pre.vias)
    if row_fanout:
        from ddr_router.xp.row_bus import plan_memory_row

        row = plan_memory_row(b_pre, [ref for ref, _, _ in DRAM_PLACEMENTS])
        if row is None:
            raise ValueError("Cannot reserve the repeated command-bus vias")
        dc_obstacles.extend(row.copper().vias)

    in2_segs_routed: List[TraceSegment] = []

    def _route_dc_layer(
        layer: str,
        existing: List[TraceSegment],
        net_id: int,
        p0: Tuple[float, float],
        p1: Tuple[float, float],
        w_mm: float,
    ) -> List[TraceSegment]:
        fine = row_fanout and max(p0[1], p1[1]) < 35.0
        gs_in2 = 0.10 if fine else 0.20
        nx_i = int(round(BOARD_W / gs_in2)) + 1
        ny_i = int(round(BOARD_H / gs_in2)) + 1
        occ = np.zeros((ny_i, nx_i), dtype=bool)
        occ[:4, :] = occ[-4:, :] = occ[:, :4] = occ[:, -4:] = True
        # Keep In2.Cu VREF_DDR DRAM feeder strictly outside U1 active Bank 32/33/34 north rows
        if layer == "In2.Cu" and net_id == nid["VREF_DDR"]:
            if max(p0[1], p1[1]) < 40.0 or min(p0[1], p1[1]) > 56.5:
                bx0, bx1 = int(math.floor(44.5 / gs_in2)), int(math.ceil(65.0 / gs_in2))
                by0, by1 = int(math.floor(42.5 / gs_in2)), int(math.ceil(54.5 / gs_in2))
                occ[by0 : by1 + 1, bx0 : bx1 + 1] = True
        # Keep U1 VREF_DDR/DCI spurs strictly south of their target ball (never wrap north out of U1!)
        is_u1_spur = (
            (layer == "In2.Cu" and net_id == nid["VREF_DDR"] and max(p0[1], p1[1]) > 44.0 and min(p0[1], p1[1]) < 57.0 and max(p0[0], p1[0]) > 44.0)
            or (layer == "B.Cu" and min(p0[1], p1[1]) < 55.4)
        )
        if is_u1_spur:
            y_ceil = max(0, int(math.floor((min(p0[1], p1[1]) - 0.4) / gs_in2)))
            occ[: y_ceil + 1, :] = True
        # Keep B.Cu DCI horizontal buses strictly below U1 Bank 32/33/34 rows
        if layer == "B.Cu" and min(p0[1], p1[1]) >= 55.4:
            bx0, bx1 = int(math.floor(44.5 / gs_in2)), int(math.ceil(65.0 / gs_in2))
            by0, by1 = int(math.floor(42.5 / gs_in2)), int(math.ceil(55.0 / gs_in2))
            occ[by0 : by1 + 1, bx0 : bx1 + 1] = True
        for v in dc_obstacles:
            if v.net_id == net_id:
                continue
            r_blk = 0.5 * v.pad_mm + 0.5 * w_mm + (0.10 if fine else 0.15)
            ix0 = max(0, int(math.floor((v.pos.x - r_blk) / gs_in2)))
            ix1 = min(nx_i - 1, int(math.ceil((v.pos.x + r_blk) / gs_in2)))
            iy0 = max(0, int(math.floor((v.pos.y - r_blk) / gs_in2)))
            iy1 = min(ny_i - 1, int(math.ceil((v.pos.y + r_blk) / gs_in2)))
            xs = np.arange(ix0, ix1 + 1) * gs_in2
            ys = np.arange(iy0, iy1 + 1) * gs_in2
            gx, gy = np.meshgrid(xs, ys)
            occ[iy0 : iy1 + 1, ix0 : ix1 + 1] |= ((gx - v.pos.x) ** 2 + (gy - v.pos.y) ** 2) <= r_blk * r_blk
        for s in existing:
            if s.net_id == net_id:
                continue
            r_blk = 0.5 * s.width_mm + 0.5 * w_mm + 0.16
            ax, ay, bx, by = s.start.x, s.start.y, s.end.x, s.end.y
            ix0 = max(0, int(math.floor((min(ax, bx) - r_blk) / gs_in2)))
            ix1 = min(nx_i - 1, int(math.ceil((max(ax, bx) + r_blk) / gs_in2)))
            iy0 = max(0, int(math.floor((min(ay, by) - r_blk) / gs_in2)))
            iy1 = min(ny_i - 1, int(math.ceil((max(ay, by) + r_blk) / gs_in2)))
            xs = np.arange(ix0, ix1 + 1) * gs_in2
            ys = np.arange(iy0, iy1 + 1) * gs_in2
            gx, gy = np.meshgrid(xs, ys)
            dx, dy = bx - ax, by - ay
            l2 = dx * dx + dy * dy
            t = np.clip(((gx - ax) * dx + (gy - ay) * dy) / max(l2, 1e-12), 0.0, 1.0)
            d2 = (gx - (ax + t * dx)) ** 2 + (gy - (ay + t * dy)) ** 2
            occ[iy0 : iy1 + 1, ix0 : ix1 + 1] |= d2 <= r_blk * r_blk

        sx, sy = int(round(p0[0] / gs_in2)), int(round(p0[1] / gs_in2))
        tx, ty = int(round(p1[0] / gs_in2)), int(round(p1[1] / gs_in2))
        occ[sy, sx] = False
        occ[ty, tx] = False
        g_sc = {(sx, sy): 0.0}
        par: Dict[Tuple[int, int], Tuple[int, int] | None] = {(sx, sy): None}
        pq = [(math.hypot(tx - sx, ty - sy), 0.0, sx, sy)]
        dirs = (
            (1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
            (1, 1, 1.4142), (1, -1, 1.4142), (-1, 1, 1.4142), (-1, -1, 1.4142),
        )
        found = False
        while pq:
            _f, g, ux, uy = heapq.heappop(pq)
            if (ux, uy) == (tx, ty):
                found = True
                break
            if g > g_sc[(ux, uy)] + 1e-9:
                continue
            for dx, dy, st in dirs:
                vx, vy = ux + dx, uy + dy
                if 0 <= vx < nx_i and 0 <= vy < ny_i and not occ[vy, vx]:
                    step_cost = st
                    if dx != 0:
                        wx_v, wy_v = vx * gs_in2, vy * gs_in2
                        if 44.5 <= wx_v <= 64.0 and 44.0 <= wy_v <= 55.2:
                            step_cost *= 1.8
                    ng = g + step_cost
                    if ng < g_sc.get((vx, vy), 1e30):
                        g_sc[(vx, vy)] = ng
                        par[(vx, vy)] = (ux, uy)
                        heapq.heappush(pq, (ng + math.hypot(tx - vx, ty - vy), ng, vx, vy))
        assert found, f"Failed to route {layer} DC net {net_id}: {p0}->{p1}"
        pts_g = []
        cur: Tuple[int, int] | None = (tx, ty)
        while cur is not None:
            pts_g.append(cur)
            cur = par[cur]
        pts_g.reverse()
        wpts = [Point2D(round(p0[0], 4), round(p0[1], 4))]
        for gx_, gy_ in pts_g[1:-1]:
            wpts.append(Point2D(round(gx_ * gs_in2, 4), round(gy_ * gs_in2, 4)))
        wpts.append(Point2D(round(p1[0], 4), round(p1[1], 4)))
        simp = [wpts[0]]
        for pt in wpts[1:]:
            if len(simp) >= 2:
                a, b = simp[-2], simp[-1]
                if abs((b.x - a.x) * (pt.y - b.y) - (b.y - a.y) * (pt.x - b.x)) < 1e-5:
                    simp[-1] = pt
                    continue
            if simp[-1].distance_to(pt) > 1e-4:
                simp.append(pt)
        return [TraceSegment(net_id, layer, a, b, w_mm) for a, b in zip(simp[:-1], simp[1:])]

    for nname, p0, p1 in aux_in2_links:
        net_id = b_pre.net_name_to_id[nname]
        in2_segs_routed.extend(_route_dc_layer("In2.Cu", in2_segs_routed, net_id, p0, p1, 0.16))

    bcu_segs_routed: List[TraceSegment] = []
    for nname, p0, p1 in aux_bcu_links:
        net_id = b_pre.net_name_to_id[nname]
        bcu_segs_routed.extend(_route_dc_layer("B.Cu", bcu_segs_routed, net_id, p0, p1, 0.14))

    sol = RoutingSolution(
        routed_net_ids=set(),
        segments=in2_segs_routed + bcu_segs_routed,
        vias=[],
        replace_existing_ddr_copper=False,
    )
    write_kicad_pcb(out_pcb, out_pcb, solution=sol)

    # Matching JLC04161H-3313 4-layer .kicad_pro DRC rules (3.5mil = 0.09mm min trace/space)
    pro = {
        "board": {
            "design_settings": {
                "rules": {
                    "min_clearance": 0.09,
                    "min_track_width": 0.09,
                    "min_via_diameter": 0.35,
                    "min_through_hole_diameter": 0.18,
                    "min_via_annular_width": 0.075,
                    "min_copper_edge_clearance": 0.3,
                    "min_hole_clearance": 0.2,
                }
            }
        },
        "net_settings": {
            "classes": [
                {
                    "name": "Default",
                    "clearance": 0.09,
                    "track_width": 0.14,
                    "via_diameter": 0.4,
                    "via_drill": 0.2,
                    "diff_pair_width": 0.12,
                    "diff_pair_gap": 0.18,
                }
            ]
        },
    }
    out_pcb.with_suffix(".kicad_pro").write_text(json.dumps(pro, indent=2), encoding="utf-8")

    return {
        "footprints": len(footprints),
        "hs_nets": len(all_hs),
        "power_ref_cal_nets": len(POWER_REF_CAL_NETS),
        "total_named_nets": len(net_names) - 1,
        "bank_summary": bank_summary,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Build the 115-HS-net Kintex-7 XC7K325T + 4x DDR3L unrouted KiCad 10 PCB."
    )
    parser.add_argument(
        "--termination-package",
        choices=("0201", "0402"),
        default="0201",
        help="SMD package size for termination/calibration resistors (default: 0201).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output .kicad_pcb path (defaults to kintex7_7k325t_4x_ddr3_0201_unrouted.kicad_pcb for 0201).",
    )
    parser.add_argument("--row-fanout", action="store_true",
                        help="Stagger power vias to allow repeated memory tracks.")
    args = parser.parse_args()
    default_out = (
        Path(__file__).resolve().parent / "kintex7_row_0201.kicad_pcb" if args.row_fanout else
        Path(__file__).resolve().parent / "kintex7_7k325t_4x_ddr3_0201_unrouted.kicad_pcb"
        if args.termination_package == "0201"
        else Path(__file__).resolve().parent / "kintex7_7k325t_4x_ddr3_unrouted.kicad_pcb"
    )
    target = args.out if args.out is not None else default_out
    info = build_kintex7_4x_ddr3_unrouted_board(
        target,
        termination_package=args.termination_package,
        row_fanout=args.row_fanout,
    )
    print(
        f"Generated {target} ({target.stat().st_size} bytes, termination_package={args.termination_package})"
    )
    print(json.dumps(info, indent=2))
