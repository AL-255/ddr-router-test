"""Authentic pinout definitions and netlist for the Zynq-7020 + 2x DDR3L baseline.

Sources:
- Xilinx official package file: xc7z020clg400pkg.txt (UG865 Bank 502)
- Micron MT41K256M16TW-107 (Rev. P, 96-ball FBGA, 0.80 mm pitch, 8x14 mm)
  verified against KiCad 10 official Memory_RAM.kicad_sym.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

# ---------------------------------------------------------------------------
# Board & Stackup Constants (synced 1:1 with docs/STACKUP_AND_CONSTRAINTS.md)
# Compact 4-layer midpoint layout (#87): 72.0 x 64.0 mm, 26.0 mm DRAM C2C
# ---------------------------------------------------------------------------
BOARD_W = 72.0
BOARD_H = 64.0

U1_POS = (35.8, 46.8, 270.0)   # XC7Z020-CLG400, Bank 502 facing UP (-Y) [shift (-19.2, -19.2)]
U2_POS = (22.8, 19.2, 180.0)   # MT41K256M16TW #1 (Fly-by DRAM1: Bytes 3 & 2) [shift (-11.2, -12.8)]
U3_POS = (48.8, 19.2, 180.0)   # MT41K256M16TW #2 (Fly-by DRAM2: Bytes 1 & 0) [shift (-27.2, -12.8)]

# JLC04161H-3313 (50 ohm SE / 100 ohm Diff)
W_SE = 0.140
W_DIFF = 0.120
GAP_DIFF = 0.180
W_NECK = 0.100
W_DRAM_NECK = 0.090  # JLCPCB 4-layer 3.5 mil min inside 0.52mm SMD Micron FBGA-96
CLR_NECK = 0.090
CLR_3W = 0.280
CLR_4W = 0.420
CLR_5W = 0.560

VIA_DRILL = 0.200
VIA_PAD = 0.400
BGA_PAD = 0.400       # Official KiCad Xilinx_CLG400 NSMD pad diameter
BGA_PAD_U1 = 0.400    # Package_BGA:Xilinx_CLG400
BGA_PAD_DRAM = 0.520  # Package_BGA:Micron_FBGA-96_7.5x13.5mm_Layout9x16_P0.8mm (SMD)

TPD_SE = 6.06       # ps/mm on L1/L4 (3313 prepreg)
TPD_DIFF = 5.90     # ps/mm odd-mode on L1/L4
T_VIA = 10.50       # ps/via (1.6mm through-hole)

# ---------------------------------------------------------------------------
# Footprint Grid Helpers (verified against KiCad 10 pcbnew)
# ---------------------------------------------------------------------------
CLG400_ROWS = [
    "A", "B", "C", "D", "E", "F", "G", "H", "J", "K",
    "L", "M", "N", "P", "R", "T", "U", "V", "W", "Y",
]
FBGA96_ROWS = [
    "A", "B", "C", "D", "E", "F", "G", "H",
    "J", "K", "L", "M", "N", "P", "R", "T",
]
FBGA96_COLS = [1, 2, 3, 7, 8, 9]


def kicad_world(cx: float, cy: float, deg: float, lx: float, ly: float) -> tuple[float, float]:
    """Convert footprint-local (lx, ly) to KiCad board world (x, y)."""
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return (round(cx + lx * c + ly * s, 4), round(cy - lx * s + ly * c, 4))


def u1_pad_local(ball: str) -> tuple[float, float]:
    r = CLG400_ROWS.index(ball[0])
    c = int(ball[1:]) - 1
    return (round(-7.6 + c * 0.8, 4), round(-7.6 + r * 0.8, 4))


def u1_pad_world(ball: str) -> tuple[float, float]:
    lx, ly = u1_pad_local(ball)
    return kicad_world(*U1_POS, lx, ly)


def dram_pad_local(ball: str) -> tuple[float, float]:
    r = FBGA96_ROWS.index(ball[0])
    c = int(ball[1:]) - 1
    return (round(-3.2 + c * 0.8, 4), round(-6.0 + r * 0.8, 4))


def dram_pad_world(pos: tuple[float, float, float], ball: str) -> tuple[float, float]:
    lx, ly = dram_pad_local(ball)
    return kicad_world(*pos, lx, ly)


# ---------------------------------------------------------------------------
# Official Xilinx XC7Z020-CLG400 Bank 502 Pinout (from xc7z020clg400pkg.txt)
# ---------------------------------------------------------------------------
# Maps CLG400 ball -> canonical net name (for Bank 502 + Bank-502-area GND)
U1_BANK502_SIGNALS: dict[str, str] = {
    # Byte 0 (DQ[7:0], DM0, DQS0_P/N)
    "C3": "DDR_DQ0",
    "B3": "DDR_DQ1",
    "A2": "DDR_DQ2",
    "A4": "DDR_DQ3",
    "D3": "DDR_DQ4",
    "D1": "DDR_DQ5",
    "C1": "DDR_DQ6",
    "E1": "DDR_DQ7",
    "A1": "DDR_DM0",
    "C2": "DDR_DQS0_P",
    "B2": "DDR_DQS0_N",
    # Byte 1 (DQ[15:8], DM1, DQS1_P/N)
    "E2": "DDR_DQ8",
    "E3": "DDR_DQ9",
    "G3": "DDR_DQ10",
    "H3": "DDR_DQ11",
    "J3": "DDR_DQ12",
    "H2": "DDR_DQ13",
    "H1": "DDR_DQ14",
    "J1": "DDR_DQ15",
    "F1": "DDR_DM1",
    "G2": "DDR_DQS1_P",
    "F2": "DDR_DQS1_N",
    # Byte 2 (DQ[23:16], DM2, DQS2_P/N)
    "P1": "DDR_DQ16",
    "P3": "DDR_DQ17",
    "R3": "DDR_DQ18",
    "R1": "DDR_DQ19",
    "T4": "DDR_DQ20",
    "U4": "DDR_DQ21",
    "U2": "DDR_DQ22",
    "U3": "DDR_DQ23",
    "T1": "DDR_DM2",
    "R2": "DDR_DQS2_P",
    "T2": "DDR_DQS2_N",
    # Byte 3 (DQ[31:24], DM3, DQS3_P/N)
    "V1": "DDR_DQ24",
    "Y3": "DDR_DQ25",
    "W1": "DDR_DQ26",
    "Y4": "DDR_DQ27",
    "Y2": "DDR_DQ28",
    "W3": "DDR_DQ29",
    "V2": "DDR_DQ30",
    "V3": "DDR_DQ31",
    "Y1": "DDR_DM3",
    "W5": "DDR_DQS3_P",
    "W4": "DDR_DQS3_N",
    # Address A[14:0]
    "N2": "DDR_A0",
    "K2": "DDR_A1",
    "M3": "DDR_A2",
    "K3": "DDR_A3",
    "M4": "DDR_A4",
    "L1": "DDR_A5",
    "L4": "DDR_A6",
    "K4": "DDR_A7",
    "K1": "DDR_A8",
    "J4": "DDR_A9",
    "F5": "DDR_A10",
    "G4": "DDR_A11",
    "E4": "DDR_A12",
    "D4": "DDR_A13",
    "F4": "DDR_A14",
    # Bank Address BA[2:0]
    "L5": "DDR_BA0",
    "R4": "DDR_BA1",
    "J5": "DDR_BA2",
    # Command / Control / Reset
    "P4": "DDR_RAS_B",
    "P5": "DDR_CAS_B",
    "M5": "DDR_WE_B",
    "N1": "DDR_CS_B",
    "N3": "DDR_CKE",
    "N5": "DDR_ODT",
    "B4": "DDR_DRST_B",
    # Differential Clock
    "L2": "DDR_CK_P",
    "M2": "DDR_CK_N",
}

U1_BANK502_POWER: dict[str, str] = {
    # VCCO_DDR_502 (1.35 V)
    "A3": "VDD_DDR",
    "D2": "VDD_DDR",
    "E5": "VDD_DDR",
    "G1": "VDD_DDR",
    "H4": "VDD_DDR",
    "L3": "VDD_DDR",
    "P2": "VDD_DDR",
    "R5": "VDD_DDR",
    "U1": "VDD_DDR",
    "V4": "VDD_DDR",
    # VREF & DCI Calibration
    "H6": "VREF_DDR",
    "P6": "VREF_DDR",
    "G5": "DDR_VRN",
    "H5": "DDR_VRP",
    # GND balls in cols 1..6 (Bank 502 perimeter & return balls)
    "B1": "GND",
    "C4": "GND",
    "F3": "GND",
    "J2": "GND",
    "K5": "GND",
    "M1": "GND",
    "N4": "GND",
    "T3": "GND",
    "U6": "GND",
    "W2": "GND",
    "Y5": "GND",
}

# ---------------------------------------------------------------------------
# Official Micron MT41K256M16TW-107 (96-ball FBGA) Pinout
# ---------------------------------------------------------------------------
DRAM_PIN_FUNC: dict[str, str] = {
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

DRAM_ACC_NET_MAP: dict[str, str] = {
    "A0": "DDR_A0", "A1": "DDR_A1", "A2": "DDR_A2", "A3": "DDR_A3",
    "A4": "DDR_A4", "A5": "DDR_A5", "A6": "DDR_A6", "A7": "DDR_A7",
    "A8": "DDR_A8", "A9": "DDR_A9", "A10": "DDR_A10", "A11": "DDR_A11",
    "A12": "DDR_A12", "A13": "DDR_A13", "A14": "DDR_A14",
    "BA0": "DDR_BA0", "BA1": "DDR_BA1", "BA2": "DDR_BA2",
    "RAS#": "DDR_RAS_B", "CAS#": "DDR_CAS_B", "WE#": "DDR_WE_B",
    "CS#": "DDR_CS_B", "CKE": "DDR_CKE", "ODT": "DDR_ODT",
    "RESET#": "DDR_DRST_B",
    "CK": "DDR_CK_P", "CK#": "DDR_CK_N",
}

# ---------------------------------------------------------------------------
# Legal Byte-Lane & Within-Byte DQ Pin-Swap Mapping (Zynq-7020 UG933)
# ---------------------------------------------------------------------------
# Placement geometry:
#   U1 (rot=270, Bank 502 facing UP): Left -> Right is Byte3, Byte2, ACC, Byte1, Byte0.
#   U2 (left DRAM,  (34,32), rot=180): Bottom half facing U1 has Rows A..D (Upper) at bottom,
#                                      Rows E..H (Lower) above it.
#     -> U2 Upper Byte (A..D) = Byte 2 (DDR_DQ[23:16], DDR_DM2, DDR_DQS2_P/N)
#     -> U2 Lower Byte (E..H) = Byte 3 (DDR_DQ[31:24], DDR_DM3, DDR_DQS3_P/N)
#   U3 (right DRAM, (76,32), rot=180): Bottom half facing U1 has Rows A..D (Upper) at bottom,
#                                      Rows E..H (Lower) above it.
#     -> U3 Upper Byte (A..D) = Byte 1 (DDR_DQ[15:8],  DDR_DM1, DDR_DQS1_P/N)
#     -> U3 Lower Byte (E..H) = Byte 0 (DDR_DQ[7:0],   DDR_DM0, DDR_DQS0_P/N)
#
# Within each byte lane, the 8 DQ pins are legally permuted to match planar exit
# order between U1 and the DRAM (DM and DQS_P/N are NEVER swapped!).

# Each dict maps DRAM ball -> Zynq net name
U2_BYTE2_MAP: dict[str, str] = {
    # Fixed DM / DQS
    "D3": "DDR_DM2",
    "C7": "DDR_DQS2_P",
    "B7": "DDR_DQS2_N",
    # Legal within-byte DQ[23:16] permutation (optimized for planar routing)
    "A7": "DDR_DQ22",   # DQ12 ball -> DQ22 (U2 bottom-left)
    "B8": "DDR_DQ23",   # DQ14 ball -> DQ23
    "C8": "DDR_DQ21",   # DQ10 ball -> DQ21
    "D7": "DDR_DQ20",   # DQ8  ball -> DQ20
    "A3": "DDR_DQ19",   # DQ15 ball -> DQ19 (U2 bottom-right)
    "A2": "DDR_DQ16",   # DQ13 ball -> DQ16
    "C3": "DDR_DQ18",   # DQ9  ball -> DQ18
    "C2": "DDR_DQ17",   # DQ11 ball -> DQ17
}

U2_BYTE3_MAP: dict[str, str] = {
    # Fixed DM / DQS
    "E7": "DDR_DM3",
    "F3": "DDR_DQS3_P",
    "G3": "DDR_DQS3_N",
    # Legal within-byte DQ[31:24] permutation (100% monotone C-bend planar order!)
    "F8": "DDR_DQ26",   # DQ3 ball -> DQ26 (F.Cu left edge of U2)
    "H8": "DDR_DQ28",   # DQ5 ball -> DQ28 (F.Cu left edge of U2)
    "F7": "DDR_DQ24",   # DQ1 ball -> DQ24 (F.Cu left edge of U2)
    "H7": "DDR_DQ30",   # DQ7 ball -> DQ30 (F.Cu trunk -> via outside U2 LEFT 32.4)
    "H3": "DDR_DQ27",   # DQ4 ball -> DQ27 (B.Cu U2 LEFT 34.80)
    "E3": "DDR_DQ25",   # DQ0 ball -> DQ25 (B.Cu U2 LEFT 35.20)
    "F2": "DDR_DQ29",   # DQ2 ball -> DQ29 (B.Cu U2 LEFT 35.60)
    "G2": "DDR_DQ31",   # DQ6 ball -> DQ31 (B.Cu U2 LEFT 36.40)
}

U3_BYTE1_MAP: dict[str, str] = {
    # Fixed DM / DQS
    "D3": "DDR_DM1",
    "C7": "DDR_DQS1_P",
    "B7": "DDR_DQS1_N",
    # Legal within-byte DQ[15:8] permutation (100% monotone planar order with U1!)
    "C8": "DDR_DQ15",   # DQ10 ball -> DQ15 (U3 LEFT 36.0, matches U1 56.2)
    "B8": "DDR_DQ13",   # DQ14 ball -> DQ13 (U3 LEFT 37.6, matches U1 56.6)
    "A7": "DDR_DQ14",   # DQ12 ball -> DQ14 (U3 BOT 74.4, matches U1 57.0)
    "D7": "DDR_DQ12",   # DQ8  ball -> DQ12 (U3 B.Cu BOT 74.8, matches U1 57.0)
    "C3": "DDR_DQ11",   # DQ9  ball -> DQ11 (U3 B.Cu BOT 76.6, matches U1 57.4)
    "A3": "DDR_DQ10",   # DQ15 ball -> DQ10 (U3 B.Cu BOT 77.2, matches U1 58.6)
    "C2": "DDR_DQ9",    # DQ11 ball -> DQ9  (U3 B.Cu BOT 78.8, matches U1 59.0)
    "A2": "DDR_DQ8",    # DQ13 ball -> DQ8  (U3 F.Cu BOT 78.4, matches U1 59.0)
}

U3_BYTE0_MAP: dict[str, str] = {
    # Fixed DM / DQS
    "E7": "DDR_DM0",
    "F3": "DDR_DQS0_P",
    "G3": "DDR_DQS0_N",
    # Legal within-byte DQ[7:0] permutation:
    #   Rows H/G (Y=32.4..33.2) hold the 4 F.Cu DQs (DQ7, DQ6, DQ5, DQ2) so U3 B.Cu
    #   Y=32.0..33.6 is 100% open for A5/A3/CS_B; Rows F/E (Y=34.0..34.8) hold B.Cu DQs.
    "H8": "DDR_DQ7",    # DQ5 ball -> DQ7 (F.Cu, BOT 75.20)
    "H7": "DDR_DQ5",    # DQ7 ball -> DQ5 (F.Cu, BOT 75.56)
    "H3": "DDR_DQ6",    # DQ4 ball -> DQ6 (F.Cu, BOT 75.80)
    "G2": "DDR_DQ2",    # DQ6 ball -> DQ2 (F.Cu, RIGHT)
    "F8": "DDR_DQ4",    # DQ3 ball -> DQ4 (B.Cu, RIGHT 34.0)
    "F7": "DDR_DQ0",    # DQ1 ball -> DQ0 (B.Cu, RIGHT 34.8)
    "F2": "DDR_DQ3",    # DQ2 ball -> DQ3 (B.Cu, RIGHT 33.2)
    "E3": "DDR_DQ1",    # DQ0 ball -> DQ1 (B.Cu, RIGHT 35.0)
}


def build_dram_pin_nets(ref: str) -> dict[str, str]:
    """Return complete ball -> net mapping for U2 or U3."""
    assert ref in ("U2", "U3")
    byte_maps = (U2_BYTE2_MAP, U2_BYTE3_MAP) if ref == "U2" else (U3_BYTE1_MAP, U3_BYTE0_MAP)
    dq_override = {**byte_maps[0], **byte_maps[1]}
    res: dict[str, str] = {}
    for ball, func in DRAM_PIN_FUNC.items():
        if ball in dq_override:
            res[ball] = dq_override[ball]
        elif func in DRAM_ACC_NET_MAP:
            res[ball] = DRAM_ACC_NET_MAP[func]
        elif func in ("VDD", "VDDQ"):
            res[ball] = "VDD_DDR"
        elif func in ("VSS", "VSSQ"):
            res[ball] = "GND"
        elif func in ("VREFCA", "VREFDQ"):
            res[ball] = "VREF_DDR"
        elif func == "ZQ":
            res[ball] = f"{ref}_ZQ"
        elif func == "NC":
            res[ball] = ""
        else:
            raise ValueError(f"Unhandled DRAM func {ball}: {func}")
    return res


def build_u1_pin_nets() -> dict[str, str]:
    """Return ball -> net mapping for U1 Bank 502 + Bank-502-area power/GND."""
    return {**U1_BANK502_SIGNALS, **U1_BANK502_POWER}


# High-speed signal group classifications
BYTE_LANES: dict[int, list[str]] = {
    b: [f"DDR_DQ{8*b + i}" for i in range(8)] + [f"DDR_DM{b}", f"DDR_DQS{b}_P", f"DDR_DQS{b}_N"]
    for b in range(4)
}
ACC_NETS: list[str] = (
    [f"DDR_A{i}" for i in range(15)]
    + [f"DDR_BA{i}" for i in range(3)]
    + ["DDR_RAS_B", "DDR_CAS_B", "DDR_WE_B", "DDR_CS_B", "DDR_CKE", "DDR_ODT"]
)
CK_NETS: list[str] = ["DDR_CK_P", "DDR_CK_N"]
RST_NETS: list[str] = ["DDR_DRST_B"]
FLYBY_TERMINATED_NETS: list[str] = ACC_NETS + CK_NETS  # 26 nets with 49.9 ohm VTT termination
ALL_HS_NETS: list[str] = (
    [n for b in range(4) for n in BYTE_LANES[b]] + ACC_NETS + CK_NETS + RST_NETS
)

# Verify exact 71 high-speed nets and 1-to-1 pin bijections
def self_test() -> None:
    assert len(ALL_HS_NETS) == 71, f"Expected 71 HS nets, got {len(ALL_HS_NETS)}"
    assert len(set(ALL_HS_NETS)) == 71
    assert set(U1_BANK502_SIGNALS.values()) == set(ALL_HS_NETS)
    u2_nets = build_dram_pin_nets("U2")
    u3_nets = build_dram_pin_nets("U3")
    assert len(u2_nets) == 96 and len(u3_nets) == 96
    # Check every DQ/DM/DQS appears on exactly one of U2 or U3
    for b in range(4):
        for n in BYTE_LANES[b]:
            in_u2 = sum(1 for v in u2_nets.values() if v == n)
            in_u3 = sum(1 for v in u3_nets.values() if v == n)
            assert in_u2 + in_u3 == 1, f"{n}: u2={in_u2}, u3={in_u3}"
    # Check every ACC/CK/RST appears on BOTH U2 and U3
    for n in ACC_NETS + CK_NETS + RST_NETS:
        assert sum(1 for v in u2_nets.values() if v == n) == 1, f"{n} missing on U2"
        assert sum(1 for v in u3_nets.values() if v == n) == 1, f"{n} missing on U3"


if __name__ == "__main__":
    self_test()
    print(f"pinouts.py self-test PASSED: {len(ALL_HS_NETS)} HS nets, 96-ball U2/U3, 85+11 U1 Bank 502 balls.")
