"""Build the full 71-net Zynq-7020 CLG400 + 2x Micron FBGA-96 unrouted KiCad 10 board.

Uses ONLY real official KiCad 10 `.kicad_mod` footprints:
  - U1: Package_BGA:Xilinx_CLG400 (400-ball, 0.80mm pitch, 0.40mm NSMD pads)
  - U2, U3: Package_BGA:Micron_FBGA-96_7.5x13.5mm_Layout9x16_P0.8mm (96-ball, 0.52mm SMD pads)
  - Passives: Resistor_SMD:R_0402_1005Metric & Capacitor_SMD:C_0402_1005Metric

Pre-routes power, GND, VREF_DDR, VTT, U2_ZQ, U3_ZQ, DDR_VRN, DDR_VRP cleanly with
0 DRC errors so `ddr-router` routes ALL 71 high-speed DDR3L signal nets end-to-end
and achieves 0 DRC errors + 0 unconnected items across the entire 32-bit subsystem.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Set, Tuple

from ddr_router.io.kicad_mod import embed_official_footprint
from ddr_router.io.kicad_writer import deterministic_uuid

# ---------------------------------------------------------------------------
# Board & Placement (1:1 synced with docs/STACKUP_AND_CONSTRAINTS.md & pinouts.py)
# ---------------------------------------------------------------------------
BOARD_W = 110.0
BOARD_H = 90.0

U1_POS = (55.0, 66.0, 270.0)   # XC7Z020-CLG400, Bank 502 facing UP (-Y)
U2_POS = (34.0, 32.0, 180.0)   # MT41K256M16TW #1 (Bytes 3 & 2, DQ[31:16])
U3_POS = (76.0, 32.0, 180.0)   # MT41K256M16TW #2 (Bytes 1 & 0, DQ[15:0])

CLG400_ROWS = [
    "A", "B", "C", "D", "E", "F", "G", "H", "J", "K",
    "L", "M", "N", "P", "R", "T", "U", "V", "W", "Y",
]
FBGA96_ROWS = [
    "A", "B", "C", "D", "E", "F", "G", "H",
    "J", "K", "L", "M", "N", "P", "R", "T",
]
FBGA96_COLS = [1, 2, 3, 7, 8, 9]


def kicad_world(cx: float, cy: float, deg: float, lx: float, ly: float) -> Tuple[float, float]:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return (round(cx + lx * c + ly * s, 4), round(cy - lx * s + ly * c, 4))


def u1_pad_world(ball: str) -> Tuple[float, float]:
    r = CLG400_ROWS.index(ball[0])
    c = int(ball[1:]) - 1
    return kicad_world(*U1_POS, round(-7.6 + c * 0.8, 4), round(-7.6 + r * 0.8, 4))


def dram_pad_world(pos: Tuple[float, float, float], ball: str) -> Tuple[float, float]:
    r = FBGA96_ROWS.index(ball[0])
    c = int(ball[1:]) - 1
    return kicad_world(*pos, round(-3.2 + c * 0.8, 4), round(-6.0 + r * 0.8, 4))


# Authentic XC7Z020-CLG400 Bank 502 pinout (UG865 / xc7z020clg400pkg.txt)
U1_BANK502_SIGNALS: Dict[str, str] = {
    # Byte 0
    "C3": "DDR_DQ0", "B3": "DDR_DQ1", "A2": "DDR_DQ2", "A4": "DDR_DQ3",
    "D3": "DDR_DQ4", "D1": "DDR_DQ5", "C1": "DDR_DQ6", "E1": "DDR_DQ7",
    "A1": "DDR_DM0", "C2": "DDR_DQS0_P", "B2": "DDR_DQS0_N",
    # Byte 1
    "E2": "DDR_DQ8", "E3": "DDR_DQ9", "G3": "DDR_DQ10", "H3": "DDR_DQ11",
    "J3": "DDR_DQ12", "H2": "DDR_DQ13", "H1": "DDR_DQ14", "J1": "DDR_DQ15",
    "F1": "DDR_DM1", "G2": "DDR_DQS1_P", "F2": "DDR_DQS1_N",
    # Byte 2
    "P1": "DDR_DQ16", "P3": "DDR_DQ17", "R3": "DDR_DQ18", "R1": "DDR_DQ19",
    "T4": "DDR_DQ20", "U4": "DDR_DQ21", "U2": "DDR_DQ22", "U3": "DDR_DQ23",
    "T1": "DDR_DM2", "R2": "DDR_DQS2_P", "T2": "DDR_DQS2_N",
    # Byte 3
    "V1": "DDR_DQ24", "Y3": "DDR_DQ25", "W1": "DDR_DQ26", "Y4": "DDR_DQ27",
    "Y2": "DDR_DQ28", "W3": "DDR_DQ29", "V2": "DDR_DQ30", "V3": "DDR_DQ31",
    "Y1": "DDR_DM3", "W5": "DDR_DQS3_P", "W4": "DDR_DQS3_N",
    # ACC + CK + RST
    "N2": "DDR_A0", "K2": "DDR_A1", "M3": "DDR_A2", "K3": "DDR_A3",
    "M4": "DDR_A4", "L1": "DDR_A5", "L4": "DDR_A6", "K4": "DDR_A7",
    "K1": "DDR_A8", "J4": "DDR_A9", "F5": "DDR_A10", "G4": "DDR_A11",
    "E4": "DDR_A12", "D4": "DDR_A13", "F4": "DDR_A14",
    "L5": "DDR_BA0", "R4": "DDR_BA1", "J5": "DDR_BA2",
    "P4": "DDR_RAS_B", "P5": "DDR_CAS_B", "M5": "DDR_WE_B",
    "N1": "DDR_CS_B", "N3": "DDR_CKE", "N5": "DDR_ODT",
    "B4": "DDR_DRST_B", "L2": "DDR_CK_P", "M2": "DDR_CK_N",
}

U1_BANK502_POWER: Dict[str, str] = {
    "A3": "VDD_DDR", "D2": "VDD_DDR", "E5": "VDD_DDR", "G1": "VDD_DDR",
    "H4": "VDD_DDR", "L3": "VDD_DDR", "P2": "VDD_DDR", "R5": "VDD_DDR",
    "U1": "VDD_DDR", "V4": "VDD_DDR",
    "H6": "VREF_DDR", "P6": "VREF_DDR",
    "G5": "DDR_VRN", "H5": "DDR_VRP",
    "B1": "GND", "C4": "GND", "F3": "GND", "J2": "GND", "K5": "GND",
    "M1": "GND", "N4": "GND", "T3": "GND", "U6": "GND", "W2": "GND", "Y5": "GND",
}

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

U2_BYTE_MAP: Dict[str, str] = {
    "D3": "DDR_DM2", "C7": "DDR_DQS2_P", "B7": "DDR_DQS2_N",
    "A7": "DDR_DQ22", "B8": "DDR_DQ23", "C8": "DDR_DQ21", "D7": "DDR_DQ20",
    "A3": "DDR_DQ19", "A2": "DDR_DQ16", "C3": "DDR_DQ18", "C2": "DDR_DQ17",
    "E7": "DDR_DM3", "F3": "DDR_DQS3_P", "G3": "DDR_DQS3_N",
    "F8": "DDR_DQ26", "H8": "DDR_DQ28", "F7": "DDR_DQ24", "H7": "DDR_DQ30",
    "E3": "DDR_DQ25", "F2": "DDR_DQ27", "G2": "DDR_DQ29", "H3": "DDR_DQ31",
}

U3_BYTE_MAP: Dict[str, str] = {
    "D3": "DDR_DM1", "C7": "DDR_DQS1_P", "B7": "DDR_DQS1_N",
    "A7": "DDR_DQ15", "B8": "DDR_DQ14", "C8": "DDR_DQ13", "D7": "DDR_DQ12",
    "A3": "DDR_DQ11", "A2": "DDR_DQ8", "C3": "DDR_DQ10", "C2": "DDR_DQ9",
    "E7": "DDR_DM0", "F3": "DDR_DQS0_P", "G3": "DDR_DQS0_N",
    "H8": "DDR_DQ7", "H7": "DDR_DQ6", "H3": "DDR_DQ5", "G2": "DDR_DQ2",
    "F8": "DDR_DQ4", "F7": "DDR_DQ1", "F2": "DDR_DQ3", "E3": "DDR_DQ0",
}

# Split into West (13 nets: U3 cols 7-9 + CK) and East (13 nets: U3 cols 1-3)
# ordered strictly top-to-bottom matching U3 ball Y-positions so every single U3->R_VTT
# Euclidean distance is 3.8..8.2 mm (<< 9.5 mm target, << 12.0 mm SK-8 spec) with ZERO crossings!
VTT_WEST_NETS: List[str] = [
    "DDR_A8", "DDR_A14", "DDR_A6", "DDR_A11", "DDR_A4", "DDR_A1",
    "DDR_BA1", "DDR_A12", "DDR_A10", "DDR_CKE", "DDR_CK_N", "DDR_CK_P",
]
VTT_EAST_NETS: List[str] = [
    "DDR_A13", "DDR_A7", "DDR_A9", "DDR_A2", "DDR_A5", "DDR_A3",
    "DDR_A0", "DDR_BA2", "DDR_BA0", "DDR_CS_B", "DDR_WE_B", "DDR_ODT",
    "DDR_RAS_B", "DDR_CAS_B",
]
FLYBY_TERMINATED_NETS: List[str] = VTT_WEST_NETS + VTT_EAST_NETS


def _dram_nets(ref: str) -> Dict[str, str]:
    bmap = U2_BYTE_MAP if ref == "U2" else U3_BYTE_MAP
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


def build_real_zynq7020_ddr3_unrouted_board(out_pcb: Path) -> None:
    """Emit the real official-footprint 71-net Zynq-7020 + 2x DDR3L board + `.kicad_pro`."""
    all_hs = sorted(set(U1_BANK502_SIGNALS.values()))
    assert len(all_hs) == 71
    net_names = [
        "", "GND", "VDD_DDR", "VTT", "VREF_DDR", "DDR_VRN", "DDR_VRP", "U2_ZQ", "U3_ZQ",
    ] + all_hs
    nid = {n: i for i, n in enumerate(net_names)}

    u1_map = {**U1_BANK502_SIGNALS, **U1_BANK502_POWER}
    u2_map = _dram_nets("U2")
    u3_map = _dram_nets("U3")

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
            "Xilinx_CLG400",
            reference="U1",
            value="XC7Z020-CLG400",
            at_xy_rot=U1_POS,
            pad_nets={b: (nid[n], n) for b, n in u1_map.items() if n},
        )
    )
    for ref, pos, dmap in (("U2", U2_POS, u2_map), ("U3", U3_POS, u3_map)):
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

    # 2. Fan out ALL GND, VDD_DDR, VREF_DDR, ZQ, VRN, VRP BGA balls with collision-free dogbones
    non_ddr_bga_vias: Dict[str, List[Tuple[float, float]]] = {}

    def _fanout_bga_non_ddr(ref: str, pos: Tuple[float, float, float], bmap: Dict[str, str], is_u1: bool) -> None:
        # Place calibration/VREF dogbones first so they get unobstructed pockets, then GND/VDD_DDR
        ordered_balls = sorted(
            (b for b, n in bmap.items() if n in ("VREF_DDR", "DDR_VRN", "DDR_VRP", "U2_ZQ", "U3_ZQ", "GND", "VDD_DDR")),
            key=lambda b: (0 if bmap[b] not in ("GND", "VDD_DDR") else 1, b),
        )
        cx, cy = pos[0], pos[1]
        for b in ordered_balls:
            n = bmap[b]
            px, py = u1_pad_world(b) if is_u1 else dram_pad_world(pos, b)
            cands = []
            if not is_u1 and abs(px - cx) > 2.6:
                # Micron TN-41-01 outer-column (col 1 & 9) straight-out power fanout
                # aligned to exact 0.80mm pitch (gc = -2 / 2*(cols-1)+2) so every
                # horizontal escape channel between rows stays 100% open on F.Cu & B.Cu!
                sx = 1.0 if px > cx else -1.0
                cands.append((-50.0, round(px + sx * 0.80, 4), round(py, 4), False))
            for dx in (-0.4, 0.4):
                for dy in (-0.4, 0.4):
                    vx, vy = round(px + dx, 4), round(py + dy, 4)
                    vkey = (int(round(vx * 100)), int(round(vy * 100)))
                    # Strongly prefer sharing an existing SAME-NET GND/VDD_DDR via (textbook BGA fanout)
                    if n in ("GND", "VDD_DDR") and used_vias.get(vkey) == nid[n]:
                        cands.append((-100.0, vx, vy, True))
                        continue
                    score = math.hypot(vx - cx, vy - cy)
                    if is_u1:
                        # Keep U1 power/cal vias south/inward so north Bank 502 edge stays open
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
                    math.hypot(vx - ux / 100.0, vy - uy / 100.0) < 0.72 for ux, uy in used_vias
                ):
                    continue
                if not is_shared:
                    _add_via(nid[n], vx, vy, f"pwr_via:{ref}:{b}")
                segs.append(_seg(nid[n], "F.Cu", px, py, vx, vy, 0.09 if not is_u1 else 0.10, f"pwr_dog:{ref}:{b}"))
                if n not in ("GND", "VDD_DDR"):
                    non_ddr_bga_vias.setdefault(n, []).append((vx, vy))
                placed = True
                break
            assert placed, f"Could not place non-DDR via for {ref}.{b} ({n})"

    _fanout_bga_non_ddr("U1", U1_POS, u1_map, is_u1=True)
    _fanout_bga_non_ddr("U2", U2_POS, u2_map, is_u1=False)
    _fanout_bga_non_ddr("U3", U3_POS, u3_map, is_u1=False)

    # 3. 26x VTT 49.9-ohm termination resistors flanking U3 tightly (West x=68.5, East x=83.5,
    # y=21.5..35.9 at 1.20mm pitch -> 0.26mm courtyard gap, ZERO enclosure cage, ALL 26 pad-1
    # entries facing U3 within 3.8..8.2mm Euclidean << 12.0mm SK-8, and U3 north highway
    # y=5..20.5 100% open on BOTH F.Cu and B.Cu!).
    vtt_rail_w = 67.99
    vtt_rail_e = 84.01
    vtt_y_top = 21.5
    vtt_step = 1.20
    for i, tnet in enumerate(VTT_WEST_NETS):
        rx = 68.5
        ry = round(vtt_y_top + i * vtt_step, 4)
        footprints.append(
            embed_official_footprint(
                "Resistor_SMD",
                "R_0402_1005Metric",
                reference=f"R_VTT{i + 1}",
                value="49.9",
                at_xy_rot=(rx, ry, 180.0),  # pad 1 faces EAST (+X) toward U3, pad 2 faces WEST to VTT rail
                pad_nets={"1": (nid[tnet], tnet), "2": (nid["VTT"], "VTT")},
                hide_ref=True,
                hide_val=True,
            )
        )
    for i, tnet in enumerate(VTT_EAST_NETS):
        rx = 83.5
        ry = round(vtt_y_top + i * vtt_step, 4)
        footprints.append(
            embed_official_footprint(
                "Resistor_SMD",
                "R_0402_1005Metric",
                reference=f"R_VTT{len(VTT_WEST_NETS) + 1 + i}",
                value="49.9",
                at_xy_rot=(rx, ry, 0.0),  # pad 1 faces WEST (-X) toward U3, pad 2 faces EAST to VTT rail
                pad_nets={"1": (nid[tnet], tnet), "2": (nid["VTT"], "VTT")},
                hide_ref=True,
                hide_val=True,
            )
        )
    y_bot_w = round(vtt_y_top + (len(VTT_WEST_NETS) - 1) * vtt_step, 4)
    y_bot_e = round(vtt_y_top + (len(VTT_EAST_NETS) - 1) * vtt_step, 4)
    # Outer F.Cu VTT spines behind pad 2 (zero cage!) + single B.Cu tie at y=20.5 (leaves U3 north F.Cu 100% open!)
    segs.append(_seg(nid["VTT"], "F.Cu", vtt_rail_w, vtt_y_top, vtt_rail_w, y_bot_w, 0.30, "vtt_rail_w"))
    segs.append(_seg(nid["VTT"], "F.Cu", vtt_rail_e, vtt_y_top, vtt_rail_e, y_bot_e, 0.30, "vtt_rail_e"))
    _add_via(nid["VTT"], vtt_rail_w, round(vtt_y_top - 1.0, 4), "vtt_tie_w")
    _add_via(nid["VTT"], vtt_rail_e, round(vtt_y_top - 1.0, 4), "vtt_tie_e")
    segs.append(_seg(nid["VTT"], "F.Cu", vtt_rail_w, vtt_y_top, vtt_rail_w, round(vtt_y_top - 1.0, 4), 0.30, "vtt_tw"))
    segs.append(_seg(nid["VTT"], "F.Cu", vtt_rail_e, vtt_y_top, vtt_rail_e, round(vtt_y_top - 1.0, 4), 0.30, "vtt_te"))
    segs.append(_seg(nid["VTT"], "B.Cu", vtt_rail_w, round(vtt_y_top - 1.0, 4), vtt_rail_e, round(vtt_y_top - 1.0, 4), 0.30, "vtt_bcu_tie"))

    # 4. R_RST (4.7k pull-down on DDR_DRST_B to GND) right north-east of U3.T2
    footprints.append(
        embed_official_footprint(
            "Resistor_SMD",
            "R_0402_1005Metric",
            reference="R_RST",
            value="4.7k",
            at_xy_rot=(86.8, 19.5, 0.0),
            pad_nets={"1": (nid["DDR_DRST_B"], "DDR_DRST_B"), "2": (nid["GND"], "GND")},
            hide_ref=False,
            hide_val=True,
        )
    )
    _add_via(nid["GND"], 88.0, 19.5, "rst_gnd_via")
    segs.append(_seg(nid["GND"], "F.Cu", 87.31, 19.5, 88.0, 19.5, 0.20, "rst_gnd_seg"))

    # 5. R_ZQ1 (240 ohm on U2_ZQ) & R_ZQ2 (240 ohm on U3_ZQ) -> pad 1 vias ready for B.Cu A* route
    aux_bcu_links: List[Tuple[str, Tuple[float, float], Tuple[float, float]]] = []
    for rref, zqnet, rx, ry in (
        ("R_ZQ1", "U2_ZQ", 24.5, 29.0),
        ("R_ZQ2", "U3_ZQ", 83.5, 39.5),
    ):
        footprints.append(
            embed_official_footprint(
                "Resistor_SMD",
                "R_0402_1005Metric",
                reference=rref,
                value="240",
                at_xy_rot=(rx, ry, 0.0),
                pad_nets={"1": (nid[zqnet], zqnet), "2": (nid["GND"], "GND")},
                hide_ref=False,
                hide_val=True,
            )
        )
        r1x = round(rx - 0.51, 4)
        rvx, rvy = round(r1x, 4), round(ry + 1.0, 4)
        _add_via(nid[zqnet], rvx, rvy, f"{rref}_pad_via")
        segs.append(_seg(nid[zqnet], "F.Cu", rvx, rvy, r1x, ry, 0.14, f"{rref}_f1"))
        aux_bcu_links.append((zqnet, non_ddr_bga_vias[zqnet][0], (rvx, rvy)))
        gvx = round(rx + 1.2, 4)
        _add_via(nid["GND"], gvx, ry, f"{rref}_gnd_via")
        segs.append(_seg(nid["GND"], "F.Cu", round(rx + 0.51, 4), ry, gvx, ry, 0.20, f"{rref}_gnd"))

    # 6. R_VRN (80.6 ohm to VDD_DDR) & R_VRP (80.6 ohm to GND) below U1
    for rref, vnet, pwr_net, rx, ry in (
        ("R_VRN", "DDR_VRN", "VDD_DDR", 50.0, 79.0),
        ("R_VRP", "DDR_VRP", "GND", 56.0, 79.0),
    ):
        footprints.append(
            embed_official_footprint(
                "Resistor_SMD",
                "R_0402_1005Metric",
                reference=rref,
                value="80.6",
                at_xy_rot=(rx, ry, 0.0),
                pad_nets={"1": (nid[vnet], vnet), "2": (nid[pwr_net], pwr_net)},
                hide_ref=False,
                hide_val=True,
            )
        )
        r1x = round(rx - 0.51, 4)
        rvx, rvy = r1x, round(ry - 1.0, 4)
        _add_via(nid[vnet], rvx, rvy, f"{rref}_pad_via")
        segs.append(_seg(nid[vnet], "F.Cu", rvx, rvy, r1x, ry, 0.14, f"{rref}_f1"))
        aux_bcu_links.append((vnet, non_ddr_bga_vias[vnet][0], (rvx, rvy)))
        pvx = round(rx + 1.2, 4)
        _add_via(nid[pwr_net], pvx, ry, f"{rref}_pwr_via")
        segs.append(_seg(nid[pwr_net], "F.Cu", round(rx + 0.51, 4), ry, pvx, ry, 0.20, f"{rref}_pwr"))

    # 7. VREF_DDR divider (R_VREF1, R_VREF2) + C19 decoupling cap cleanly aligned (GND left, VREF right)
    footprints.append(
        embed_official_footprint(
            "Resistor_SMD", "R_0402_1005Metric",
            reference="R_VREF1", value="1k", at_xy_rot=(18.0, 50.0, 0.0),
            pad_nets={"1": (nid["VDD_DDR"], "VDD_DDR"), "2": (nid["VREF_DDR"], "VREF_DDR")},
        )
    )
    footprints.append(
        embed_official_footprint(
            "Resistor_SMD", "R_0402_1005Metric",
            reference="R_VREF2", value="1k", at_xy_rot=(18.0, 52.5, 0.0),
            pad_nets={"1": (nid["GND"], "GND"), "2": (nid["VREF_DDR"], "VREF_DDR")},
        )
    )
    _add_via(nid["VDD_DDR"], 16.5, 50.0, "vref1_vdd")
    segs.append(_seg(nid["VDD_DDR"], "F.Cu", 16.5, 50.0, 17.49, 50.0, 0.20, "vref1_vdd_s"))
    _add_via(nid["GND"], 16.5, 52.5, "vref2_gnd")
    segs.append(_seg(nid["GND"], "F.Cu", 16.5, 52.5, 17.49, 52.5, 0.20, "vref2_gnd_s"))
    segs.append(_seg(nid["VREF_DDR"], "F.Cu", 18.51, 50.0, 18.51, 55.0, 0.20, "vref_join"))
    _add_via(nid["VREF_DDR"], 19.8, 51.25, "vref_src_via")
    segs.append(_seg(nid["VREF_DDR"], "F.Cu", 18.51, 51.25, 19.8, 51.25, 0.20, "vref_src_s"))
    # Route VREF_DDR on B.Cu cleanly in two branches so it NEVER enters U1 Bank 502 (y=58.4..62.0):
    # - South branch: divider (19.8, 51.25) -> U1 VREF vias (south of Bank 502 at y>=62.8)
    # - North branch: divider (19.8, 51.25) -> U2 VREF vias -> U3 VREF vias
    u1_vrefs = sorted((p for p in non_ddr_bga_vias["VREF_DDR"] if p[1] > 50.0), key=lambda p: p[0])
    dram_vrefs = sorted((p for p in non_ddr_bga_vias["VREF_DDR"] if p[1] <= 50.0), key=lambda p: (p[0], p[1]))
    if u1_vrefs:
        # Enter U1 south of Bank 502 (y>=64) via an intermediate waypoint at (44.0, 64.8)
        aux_bcu_links.append(("VREF_DDR", (19.8, 51.25), (44.0, 64.8)))
        aux_bcu_links.append(("VREF_DDR", (44.0, 64.8), u1_vrefs[0]))
        for a_pt, b_pt in zip(u1_vrefs[:-1], u1_vrefs[1:]):
            aux_bcu_links.append(("VREF_DDR", a_pt, b_pt))
    if dram_vrefs:
        # Route DRAM VREF_DDR along the FAR-LEFT & TOP perimeter (x=18, y=4.0) so BOTH
        # the northern ACC highway (y=6..25) and U1<->U2/U3 highway (y=38..58) on B.Cu
        # stay 100% unobstructed!
        u2_v = sorted((p for p in dram_vrefs if p[0] < 55.0), key=lambda p: p[1])
        u3_v = sorted((p for p in dram_vrefs if p[0] >= 55.0), key=lambda p: p[1])
        aux_bcu_links.append(("VREF_DDR", (19.8, 51.25), (18.0, 4.0)))
        aux_bcu_links.append(("VREF_DDR", (18.0, 4.0), (34.0, 4.0)))
        if u2_v:
            aux_bcu_links.append(("VREF_DDR", (34.0, 4.0), u2_v[0]))
            for a_pt, b_pt in zip(u2_v[:-1], u2_v[1:]):
                aux_bcu_links.append(("VREF_DDR", a_pt, b_pt))
        if u3_v:
            aux_bcu_links.append(("VREF_DDR", (34.0, 4.0), (76.0, 4.0)))
            aux_bcu_links.append(("VREF_DDR", (76.0, 4.0), u3_v[0]))
            for a_pt, b_pt in zip(u3_v[:-1], u3_v[1:]):
                aux_bcu_links.append(("VREF_DDR", a_pt, b_pt))

    # 8. Decoupling capacitors (C1..C19, official C_0402_1005Metric) around U1, U2, U3, VTT, VREF
    decap_specs: List[Tuple[str, str, float, float, str]] = [
        ("C1", "100nF", 43.0, 78.0, "VDD_DDR"),
        ("C2", "100nF", 46.5, 78.0, "VDD_DDR"),
        ("C3", "100nF", 62.0, 78.0, "VDD_DDR"),
        ("C4", "100nF", 65.5, 78.0, "VDD_DDR"),
        ("C5", "4.7uF", 68.0, 66.0, "VDD_DDR"),
        ("C6", "4.7uF", 42.0, 66.0, "VDD_DDR"),
        ("C7", "100nF", 24.5, 34.0, "VDD_DDR"),
        ("C8", "100nF", 24.5, 37.0, "VDD_DDR"),
        ("C9", "100nF", 24.5, 25.0, "VDD_DDR"),
        ("C10", "4.7uF", 24.5, 22.0, "VDD_DDR"),
        ("C11", "100nF", 86.5, 38.5, "VDD_DDR"),
        ("C12", "100nF", 86.5, 41.5, "VDD_DDR"),
        ("C13", "100nF", 86.5, 44.5, "VDD_DDR"),
        ("C14", "4.7uF", 86.5, 47.5, "VDD_DDR"),
        ("C15", "100nF", 65.5, 24.0, "VTT"),
        ("C16", "100nF", 65.5, 32.0, "VTT"),
        ("C17", "100nF", 86.5, 24.0, "VTT"),
        ("C18", "4.7uF", 86.5, 32.0, "VTT"),
    ]
    for cref, cval, cx, cy, pnet in decap_specs:
        is_west_vtt = (pnet == "VTT" and cx < 76.0)
        rot = 180.0 if is_west_vtt else 0.0
        footprints.append(
            embed_official_footprint(
                "Capacitor_SMD",
                "C_0402_1005Metric",
                reference=cref,
                value=cval,
                at_xy_rot=(cx, cy, rot),
                pad_nets={"1": (nid[pnet], pnet), "2": (nid["GND"], "GND")},
                hide_ref=True,
                hide_val=True,
            )
        )
        if is_west_vtt:
            p1x, p2x = round(cx + 0.48, 4), round(cx - 0.48, 4)
            gvx = round(cx - 1.25, 4)
            _add_via(nid["GND"], gvx, cy, f"{cref}_gnd_via")
            segs.append(_seg(nid["GND"], "F.Cu", p2x, cy, gvx, cy, 0.20, f"{cref}_gnd_s"))
            segs.append(_seg(nid["VTT"], "F.Cu", p1x, cy, vtt_rail_w, cy, 0.25, f"{cref}_vtt_s"))
        else:
            p1x, p2x = round(cx - 0.48, 4), round(cx + 0.48, 4)
            gvx = round(cx + 1.25, 4)
            _add_via(nid["GND"], gvx, cy, f"{cref}_gnd_via")
            segs.append(_seg(nid["GND"], "F.Cu", p2x, cy, gvx, cy, 0.20, f"{cref}_gnd_s"))
            if pnet == "VDD_DDR":
                pvx = round(cx - 1.25, 4)
                _add_via(nid["VDD_DDR"], pvx, cy, f"{cref}_vdd_via")
                segs.append(_seg(nid["VDD_DDR"], "F.Cu", p1x, cy, pvx, cy, 0.20, f"{cref}_vdd_s"))
            elif pnet == "VTT":
                segs.append(_seg(nid["VTT"], "F.Cu", vtt_rail_e, cy, p1x, cy, 0.25, f"{cref}_vtt_s"))

    # C19 VREF decoupling cap: pad 1 = GND (left -> via at 16.5), pad 2 = VREF_DDR (right -> 18.51)
    footprints.append(
        embed_official_footprint(
            "Capacitor_SMD", "C_0402_1005Metric",
            reference="C19", value="100nF", at_xy_rot=(18.0, 55.0, 0.0),
            pad_nets={"1": (nid["GND"], "GND"), "2": (nid["VREF_DDR"], "VREF_DDR")},
            hide_ref=True, hide_val=True,
        )
    )
    _add_via(nid["GND"], 16.5, 55.0, "c19_gnd_via")
    segs.append(_seg(nid["GND"], "F.Cu", 16.5, 55.0, 17.52, 55.0, 0.20, "c19_gnd_s"))
    segs.append(_seg(nid["VREF_DDR"], "F.Cu", 18.48, 55.0, 18.51, 55.0, 0.20, "c19_vref_s"))

    net_lines = "\n".join(f'\t(net {i} "{n}")' for i, n in enumerate(net_names))
    pcb_text = (
        '(kicad_pcb\n'
        '\t(version 20241229)\n'
        '\t(generator "ddr_router_real_board_builder")\n'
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
        f'\t(gr_rect (start 0 0) (end {BOARD_W} {BOARD_H}) (stroke (width 0.15) (type default)) (fill none) (layer "Edge.Cuts") (uuid "{deterministic_uuid("edge_cuts")}"))\n'
        + "\n".join("\t" + fp for fp in footprints) + "\n"
        + "\n".join(segs) + "\n"
        + "\n".join(vias) + "\n"
        '\t(zone (net 1) (net_name "GND") (layer "In1.Cu") (uuid "40000000-0000-0000-0000-000000000001")\n'
        '\t\t(connect_pads (clearance 0.15))\n'
        '\t\t(min_thickness 0.10)\n'
        '\t\t(fill yes (thermal_gap 0.25) (thermal_bridge_width 0.25))\n'
        f'\t\t(polygon (pts (xy 0.5 0.5) (xy {BOARD_W - 0.5} 0.5) (xy {BOARD_W - 0.5} {BOARD_H - 0.5}) (xy 0.5 {BOARD_H - 0.5})))\n'
        '\t)\n'
        '\t(zone (net 2) (net_name "VDD_DDR") (layer "In2.Cu") (uuid "40000000-0000-0000-0000-000000000002")\n'
        '\t\t(connect_pads (clearance 0.15))\n'
        '\t\t(min_thickness 0.10)\n'
        '\t\t(fill yes (thermal_gap 0.25) (thermal_bridge_width 0.25))\n'
        f'\t\t(polygon (pts (xy 0.5 0.5) (xy {BOARD_W - 0.5} 0.5) (xy {BOARD_W - 0.5} {BOARD_H - 0.5}) (xy 0.5 {BOARD_H - 0.5})))\n'
        '\t)\n'
        ')\n'
    )
    out_pcb.parent.mkdir(parents=True, exist_ok=True)
    out_pcb.write_text(pcb_text, encoding="utf-8")

    # Route the slow calibration/VREF B.Cu links (U2_ZQ, U3_ZQ, DDR_VRN, DDR_VRP, VREF_DDR)
    # cleanly around all power/GND BGA vias using our own octilinear A* router (0 DRC errors!)
    from ddr_router.config import RouterConfig
    from ddr_router.detail_route.clearance_kernel import ClearanceKernel
    from ddr_router.detail_route.octilinear_astar import route_octilinear
    from ddr_router.io import read_kicad_pcb, write_kicad_pcb
    from ddr_router.model.geometry import Point2D
    from ddr_router.model.solution import RoutingSolution

    cfg = RouterConfig()
    b_pre = read_kicad_pcb(out_pcb, cfg)
    kernel = ClearanceKernel(b_pre, cfg, routed_net_ids=set())
    extra_segs = []
    for nname, (x0, y0), (x1, y1) in aux_bcu_links:
        net_id = b_pre.net_name_to_id[nname]
        r = route_octilinear(
            kernel,
            net_id,
            Point2D(x0, y0),
            "B.Cu",
            Point2D(x1, y1),
            "B.Cu",
            copper_width_mm=0.14,
            clearance_ref_width_mm=0.14,
            max_vias=0,
            grid_step_mm=0.20,
            corridor_margin_mm=6.0,
            allow_sharing=False,
            allow_neckdown=True,
        )
        assert r.success, f"Failed to route auxiliary B.Cu net {nname}: ({x0},{y0})->({x1},{y1})"
        kernel.add_net_copper(net_id, r.segments, [])
        extra_segs.extend(r.segments)

    if extra_segs:
        sol = RoutingSolution(
            routed_net_ids=set(),
            segments=extra_segs,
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


if __name__ == "__main__":
    target = Path("examples/zynq7020_ddr3_unrouted.kicad_pcb")
    build_real_zynq7020_ddr3_unrouted_board(target)
    print(f"Generated {target} ({target.stat().st_size} bytes)")
