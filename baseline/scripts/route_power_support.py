"""Passive placement (all 62 official 0402 parts) and power/ground/support routing.

Target board geometry: compact 4-layer midpoint 72.0 x 64.0 mm
  - U1_POS = (35.8, 46.8, 270.0)  [shift (-19.2, -19.2) from (55.0, 66.0)]
  - U2_POS = (22.8, 19.2, 180.0)  [shift (-11.2, -12.8) from (34.0, 32.0)]
  - U3_POS = (48.8, 19.2, 180.0)  [shift (-27.2, -12.8) from (76.0, 32.0)]

Owns:
  - 26x R_VTT (49.9R, R_0402_1005Metric) dynamically mapped 1:1 from escapes["u3_vtt_ports"]
      * Group A (8 nets, B.Cu TOP of U3)
      * Group B (2 nets, B.Cu under U3: CK_N, CK_P)
      * Group C (6 nets, F.Cu LEFT of U3)
      * Group D (3 nets, F.Cu TOP of U3, all <= 56.80, inside VTT island & tail <= 12.0 mm)
      * Group E (7 nets, F.Cu RIGHT of U3)
  - 7x support R (R_0402_1005Metric): R_RST, R_ZQ1, R_ZQ2, R_VRP, R_VRN, R_VREF1, R_VREF2
  - 5x C_VREF (100nF, C_0402_1005Metric): C_VREF1..C_VREF5
  - 4x C_VTT  (100nF, C_0402_1005Metric): C_VTT1..C_VTT4
  - 20x C_DECAP (100nF, C_0402_1005Metric): C1..C20
      * C1..C12 on B.Cu under U1 with vias snapped strictly to free U1 interstitial
        grid centers so ZERO __NC_U1_* pad or F.Cu escape collisions occur.
      * C13..C20 around U2/U3 perimeters clear of DDR signal corridors.

All VTT vias lie strictly inside the In2.Cu VTT island [39.3..57.6, 6.6..8.2].
All passives are verified against official KiCad 10 0402 courtyard bounds:
  - R_0402_1005Metric: +/-0.93 x +/-0.47 mm
  - C_0402_1005Metric: +/-0.91 x +/-0.46 mm

Public API:
  build_passives_and_power(escapes) -> tuple[list[PassiveComponent], list[Segment], list[Via]]
"""

from __future__ import annotations

import math
import sys
from collections import defaultdict
from pathlib import Path

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from bga_escapes import EscapePort, build_all_escapes  # noqa: E402
from geometry_primitives import (  # noqa: E402
    PassiveComponent,
    Segment,
    Via,
    check_clearances,
    clean_points,
)
from pinouts import (  # noqa: E402
    BGA_PAD_DRAM,
    BGA_PAD_U1,
    BOARD_H,
    BOARD_W,
    CLG400_ROWS,
    FBGA96_COLS,
    FBGA96_ROWS,
    FLYBY_TERMINATED_NETS,
    U1_BANK502_POWER,
    U1_BANK502_SIGNALS,
    U1_POS,
    U2_POS,
    U3_POS,
    W_NECK,
    W_SE,
    build_dram_pin_nets,
    dram_pad_world,
    u1_pad_world,
)

W_PWR = 0.250
W_VREF = 0.200
W_VTT = 0.300

# Exact 0.80 mm-lattice rigid shifts relative to original 110x90 mm design
DX1, DY1 = round(U1_POS[0] - 55.0, 4), round(U1_POS[1] - 66.0, 4)  # (-19.2, -19.2)
DX2, DY2 = round(U2_POS[0] - 34.0, 4), round(U2_POS[1] - 32.0, 4)  # (-11.2, -12.8)
DX3, DY3 = round(U3_POS[0] - 76.0, 4), round(U3_POS[1] - 32.0, 4)  # (-27.2, -12.8)

# In2.Cu VTT island bounds for export_kicad.py (priority 1)
# On 72x64 mm: (39.3, 57.6) x (6.6, 8.2)
VTT_ISLAND_X: tuple[float, float] = (round(66.5 + DX3, 4), round(84.8 + DX3, 4))
VTT_ISLAND_Y: tuple[float, float] = (round(19.4 + DY3, 4), round(21.0 + DY3, 4))

# Slot arrays for U3 TOP VTT resistors (all >= 1.05 mm pitch, 0 courtyard overlaps)
# Group A gap between slot 1 (47.55) & slot 2 (49.45) centers CK VTT feed at X=48.90 (DX3+76.10)
# and keeps DDR_RAS_B directly above U3 exit (49.11) so ALL 26/26 VTT tails stay <= 12.0 mm!
_BOT_TOP_VTT_SLOTS = [round(x + DX3, 4) for x in (73.70, 74.75, 76.65, 77.70, 78.75, 79.80, 80.85, 81.90)]
_FCU_TOP_VTT_SLOTS = [round(x + DX3, 4) for x in (81.90, 82.95, 84.00)]
_FCU_LEFT_VTT_SLOTS = [round(y + DY3, 4) for y in (25.80, 26.90, 28.00, 29.10, 30.20, 31.30)]
_FCU_RIGHT_VTT_SLOTS = [round(y + DY3, 4) for y in (24.80, 25.90, 27.00, 28.10, 29.20, 30.30, 31.40)]

# Populated dynamically in _build_passives() to reflect actual escapes["u3_vtt_ports"]
U3_TOP_VTT_X: dict[str, float] = {}
U3_BOT_VTT_X: dict[str, float] = {}


def _add_poly(
    segs: list[Segment],
    net: str,
    layer: str,
    pts: list[tuple[float, float]],
    width: float,
    tag: str = "",
) -> None:
    pts = clean_points(pts)
    for (x1, y1), (x2, y2) in zip(pts[:-1], pts[1:]):
        if math.hypot(x2 - x1, y2 - y1) > 1e-4:
            segs.append(Segment(net, layer, x1, y1, x2, y2, width, tag=tag))


def _u1_interstitial(k: int, m: int) -> tuple[float, float]:
    """Return U1 interstitial center (pad_x0 + 0.4 + 0.8*k, pad_y0 + 0.4 + 0.8*m)."""
    x0, y0 = U1_POS[0] - 7.6 + 0.4, U1_POS[1] - 7.6 + 0.4
    return (round(x0 + 0.8 * k, 4), round(y0 + 0.8 * m, 4))


def _build_passives(escapes: dict) -> list[PassiveComponent]:
    """Place all 62 official KiCad 10 0402 passives with 0 courtyard overlaps."""
    u3_vtt: dict[str, EscapePort] = escapes["u3_vtt_ports"]
    comps: list[PassiveComponent] = []
    vtt_idx = 1

    # Partition the 26 terminated nets dynamically from escapes["u3_vtt_ports"]
    grp_a = sorted((n for n, p in u3_vtt.items() if p.layer == "B.Cu" and p.side == "TOP"), key=lambda n: u3_vtt[n].x)
    grp_b = sorted((n for n, p in u3_vtt.items() if p.layer == "B.Cu" and p.side == "RIGHT"), key=lambda n: u3_vtt[n].y)
    grp_c = sorted((n for n, p in u3_vtt.items() if p.layer == "F.Cu" and p.side == "LEFT"), key=lambda n: u3_vtt[n].y)
    grp_d = sorted((n for n, p in u3_vtt.items() if p.layer == "F.Cu" and p.side == "TOP"), key=lambda n: u3_vtt[n].x)
    grp_e = sorted((n for n, p in u3_vtt.items() if p.layer == "F.Cu" and p.side == "RIGHT"), key=lambda n: u3_vtt[n].y)

    # Allow flexible slot assignment if #79/#81 swap alters Group A/C/D/E sizes by 1..2
    def _lin_slots(start: float, pitch: float, count: int) -> list[float]:
        return [round(start + i * pitch, 4) for i in range(count)]

    U3_BOT_VTT_X.clear()
    U3_TOP_VTT_X.clear()

    # Group A: B.Cu TOP of U3 (rot=90: pad1=(x, y+0.51) signal, pad2=(x, y-0.51) VTT)
    y_rvtt_top = round(21.80 + DY3, 4)
    a_slots = _BOT_TOP_VTT_SLOTS if len(grp_a) == len(_BOT_TOP_VTT_SLOTS) else _lin_slots(round(71.10 + DX3, 4), 1.40, len(grp_a))
    for net, rx in zip(grp_a, a_slots):
        U3_BOT_VTT_X[net] = rx
        comps.append(PassiveComponent(f"R_VTT{vtt_idx}", "49.9R", "R_0402", rx, y_rvtt_top, 90.0, net, "VTT", "B.Cu"))
        vtt_idx += 1

    # Group B: B.Cu UNDER U3 (CK_N, CK_P -> rot=0, 1.10 mm Y pitch, 0 courtyard overlap)
    for net, y0 in zip(grp_b, (28.90, 30.00)):
        comps.append(PassiveComponent(
            f"R_VTT{vtt_idx}", "49.9R", "R_0402",
            round(75.42 + DX3, 4), round(y0 + DY3, 4), 0.0, net, "VTT", "B.Cu",
        ))
        vtt_idx += 1

    # Group C: F.Cu LEFT of U3 (rot=180: pad1 right signal, pad2 left VTT)
    c_slots = _FCU_LEFT_VTT_SLOTS if len(grp_c) == len(_FCU_LEFT_VTT_SLOTS) else _lin_slots(round(24.70 + DY3, 4), 1.10, len(grp_c))
    for net, ry in zip(grp_c, c_slots):
        comps.append(PassiveComponent(
            f"R_VTT{vtt_idx}", "49.9R", "R_0402",
            round(68.40 + DX3, 4), ry, 180.0, net, "VTT", "F.Cu",
        ))
        vtt_idx += 1

    # Group D: F.Cu TOP of U3 (rot=90, inside VTT island & left of fly-by)
    # Place nets left of U3 center (e.g. DDR_A14@46.98) strictly left of U3 F:TOP A8@46.40 so 0 F.Cu crossings!
    grp_d_left = [n for n in grp_d if u3_vtt[n].x < U3_POS[0]]
    grp_d_right = [n for n in grp_d if u3_vtt[n].x >= U3_POS[0]]
    d_left_slots = _lin_slots(round(72.55 + DX3, 4), -1.05, len(grp_d_left))     # 45.35, ...
    d_right_slots = _FCU_TOP_VTT_SLOTS[1:] if len(grp_d_right) == len(_FCU_TOP_VTT_SLOTS) - 1 else _lin_slots(round(82.95 + DX3, 4), 1.05, len(grp_d_right))
    for net, rx in list(zip(grp_d_left, d_left_slots)) + list(zip(grp_d_right, d_right_slots)):
        U3_TOP_VTT_X[net] = rx
        comps.append(PassiveComponent(f"R_VTT{vtt_idx}", "49.9R", "R_0402", rx, y_rvtt_top, 90.0, net, "VTT", "F.Cu"))
        vtt_idx += 1

    # Group E: F.Cu RIGHT of U3 (rot=0: pad1 left signal, pad2 right VTT)
    e_slots = _FCU_RIGHT_VTT_SLOTS if len(grp_e) == len(_FCU_RIGHT_VTT_SLOTS) else _lin_slots(round(24.80 + DY3, 4), 1.10, len(grp_e))
    for net, ry in zip(grp_e, e_slots):
        comps.append(PassiveComponent(
            f"R_VTT{vtt_idx}", "49.9R", "R_0402",
            round(83.00 + DX3, 4), ry, 0.0, net, "VTT", "F.Cu",
        ))
        vtt_idx += 1

    assert vtt_idx - 1 == 26, f"Expected 26 VTT resistors, got {vtt_idx - 1}"
    assert {c.pad1_net for c in comps} == set(FLYBY_TERMINATED_NETS)

    # --- 7 Support Resistors (R_0402_1005Metric, pad offset +/-0.51 mm) ---
    # R_RST on F.Cu above U2, clamped strictly inside board margins (GND via at Y=2.34, below VREF rail Y=1.40)
    r_rst_y = max(3.60, round(9.60 + DY2, 4))
    comps.append(PassiveComponent("R_RST",   "4.7k",  "R_0402", round(36.40 + DX2, 4), r_rst_y,               90.0, "DDR_DRST_B", "GND",      "F.Cu"))
    comps.append(PassiveComponent("R_ZQ1",   "240R",  "R_0402", round(26.80 + DX2, 4), round(30.08 + DY2, 4), 180.0, "U2_ZQ",      "GND",      "B.Cu"))
    comps.append(PassiveComponent("R_ZQ2",   "240R",  "R_0402", round(69.56 + DX3, 4), round(28.29 + DY3, 4),  90.0, "U3_ZQ",      "GND",      "B.Cu"))
    comps.append(PassiveComponent("R_VRP",   "80.6R", "R_0402", round(56.55 + DX1, 4), round(64.00 + DY1, 4),  90.0, "DDR_VRP",    "GND",      "B.Cu"))
    comps.append(PassiveComponent("R_VRN",   "80.6R", "R_0402", round(58.15 + DX1, 4), round(64.00 + DY1, 4), 270.0, "DDR_VRN",    "VDD_DDR",  "B.Cu"))
    comps.append(PassiveComponent("R_VREF1", "1.0k",  "R_0402", round(43.20 + DX1, 4), round(68.40 + DY1, 4),   0.0, "VDD_DDR",    "VREF_DDR", "B.Cu"))
    comps.append(PassiveComponent("R_VREF2", "1.0k",  "R_0402", round(43.20 + DX1, 4), round(69.80 + DY1, 4), 180.0, "VREF_DDR",   "GND",      "B.Cu"))

    # --- 5 VREF Bypass Capacitors (100nF, C_0402_1005Metric, pad offset +/-0.48 mm) ---
    comps.append(PassiveComponent("C_VREF1", "100nF", "C_0402", round(43.20 + DX1, 4), round(71.20 + DY1, 4), 180.0, "VREF_DDR", "GND", "B.Cu"))
    comps.append(PassiveComponent("C_VREF2", "100nF", "C_0402", round(64.00 + DX1, 4), round(71.20 + DY1, 4),  90.0, "VREF_DDR", "GND", "B.Cu"))
    comps.append(PassiveComponent("C_VREF3", "100nF", "C_0402", round(26.80 + DX2, 4), round(29.00 + DY2, 4), 180.0, "VREF_DDR", "GND", "B.Cu"))
    comps.append(PassiveComponent("C_VREF4", "100nF", "C_0402", round(40.80 + DX2, 4), round(32.40 + DY2, 4),   0.0, "VREF_DDR", "GND", "F.Cu"))
    comps.append(PassiveComponent("C_VREF5", "100nF", "C_0402", round(82.40 + DX3, 4), round(33.40 + DY3, 4),   0.0, "VREF_DDR", "GND", "F.Cu"))

    # --- 4 VTT Bypass Capacitors (100nF, C_0402_1005Metric) ---
    c_vtt1_y = round(max(32.52 + DY3, max(c_slots) + 1.22), 4)
    c_vtt4_y = round(max(33.00 + DY3, max(e_slots) + 1.60), 4)
    comps.append(PassiveComponent("C_VTT1", "100nF", "C_0402", round(67.00 + DX3, 4), c_vtt1_y,               270.0, "VTT", "GND", "F.Cu"))
    comps.append(PassiveComponent("C_VTT2", "100nF", "C_0402", round(68.40 + DX3, 4), round(19.72 + DY3, 4),   90.0, "VTT", "GND", "B.Cu"))
    comps.append(PassiveComponent("C_VTT3", "100nF", "C_0402", round(80.20 + DX3, 4), round(19.72 + DY3, 4),   90.0, "VTT", "GND", "B.Cu"))
    comps.append(PassiveComponent("C_VTT4", "100nF", "C_0402", round(84.65 + DX3, 4), c_vtt4_y,               270.0, "VTT", "GND", "F.Cu"))

    # --- 20 VDD_DDR Decoupling Capacitors (C1..C20, 100nF C_0402_1005Metric) ---
    # C1..C12 on B.Cu under U1: snapped strictly to free U1 interstitial grid centers
    u1_decap_cols_rows = [
        (0,  11, 13), (2,  11, 13), (4,  11, 13), (8,  11, 13), (12, 11, 13), (15, 11, 13),
        (0,  15, 17), (2,  15, 17), (4,  15, 17), (8,  15, 17), (12, 15, 17), (15, 15, 17),
    ]
    for idx, (k, m_top, m_bot) in enumerate(u1_decap_cols_rows, start=1):
        cx, y_top = _u1_interstitial(k, m_top)
        _,  y_bot = _u1_interstitial(k, m_bot)
        cy = round(0.5 * (y_top + y_bot), 4)
        comps.append(PassiveComponent(f"C{idx}", "100nF", "C_0402", cx, cy, 90.0, "VDD_DDR", "GND", "B.Cu"))

    # C13..C20 around U2/U3 perimeters
    perim_decaps = [
        (round(26.60 + DX2, 4), round(38.20 + DY2, 4), 90.0, "F.Cu"),
        (round(26.60 + DX2, 4), round(41.20 + DY2, 4), 90.0, "F.Cu"),
        (round(41.20 + DX2, 4), round(38.20 + DY2, 4), 90.0, "F.Cu"),
        (round(41.20 + DX2, 4), round(38.20 + DY2, 4), 90.0, "B.Cu"),
        (round(68.20 + DX3, 4), round(38.20 + DY3, 4), 90.0, "F.Cu"),
        (round(68.20 + DX3, 4), round(38.20 + DY3, 4), 90.0, "B.Cu"),
        (round(83.20 + DX3, 4), round(38.20 + DY3, 4), 90.0, "F.Cu"),
        (round(83.20 + DX3, 4), round(38.20 + DY3, 4), 90.0, "B.Cu"),
    ]
    for idx, (cx, cy, rot, lyr) in enumerate(perim_decaps, start=13):
        comps.append(PassiveComponent(f"C{idx}", "100nF", "C_0402", cx, cy, rot, "VDD_DDR", "GND", lyr))

    assert len(comps) == 62, f"Expected 62 passives, got {len(comps)}"
    return comps


def _route_power_support(
    escapes: dict,
    passives: list[PassiveComponent],
) -> tuple[list[Segment], list[Via]]:
    segs: list[Segment] = []
    vias: list[Via] = []

    comp_map = {c.ref: c for c in passives}
    u1_p: dict[str, EscapePort] = escapes["u1_ports"]
    u2_fp: dict[str, EscapePort] = escapes["u2_fcu_ports"]
    u2_bp: dict[str, EscapePort] = escapes["u2_bcu_ports"]
    u3_fp: dict[str, EscapePort] = escapes["u3_fcu_ports"]
    u3_bp: dict[str, EscapePort] = escapes["u3_bcu_ports"]

    # ------------------------------------------------------------------
    # 1. VTT Power Rail (ALL 26 R_VTT pad2 + C_VTT1..4 pad1)
    # ------------------------------------------------------------------
    y_vtt_rail = round(20.20 + DY3, 4)    # 7.40 on 72x64 mm
    x_vtt_l = round(67.00 + DX3, 4)       # 39.80
    x_vtt_r = round(84.65 + DX3, 4)       # 57.45
    y_rvtt_top = round(21.80 + DY3, 4)    # 9.00
    x_rvtt_l = round(68.40 + DX3, 4)      # 41.20
    x_rvtt_r = round(83.00 + DX3, 4)      # 55.80

    # B.Cu main trunk centered in In2.Cu VTT island
    _add_poly(segs, "VTT", "B.Cu", [(x_vtt_l, y_vtt_rail), (x_vtt_r, y_vtt_rail)], W_VTT, tag="vtt_rail")

    # Group A (B.Cu TOP): pad2 -> (x, y_vtt_rail)
    for c in passives:
        if c.ref.startswith("R_VTT") and c.layer == "B.Cu" and abs(c.y - y_rvtt_top) < 0.2:
            _, p2 = c.pad_positions()
            _add_poly(segs, "VTT", "B.Cu", [p2, (p2[0], y_vtt_rail)], W_PWR, tag="vtt_rail")

    # Group B (B.Cu UNDER U3, CK_N/P): pad2 -> X=76.10+DX3 -> y_vtt_rail
    x_ck_vtt = round(76.10 + DX3, 4)
    ck_vtt_pts = [
        (round(75.93 + DX3, 4), round(30.00 + DY3, 4)),
        (round(75.93 + DX3, 4), round(28.90 + DY3, 4)),
        (x_ck_vtt, round(28.73 + DY3, 4)),
        (x_ck_vtt, y_vtt_rail),
    ]
    _add_poly(segs, "VTT", "B.Cu", ck_vtt_pts, 0.120, tag="vtt_rail")

    # Group D (F.Cu TOP): pad2 -> via (x, y_vtt_rail) straight into B.Cu rail & In2.Cu VTT island
    for c in passives:
        if c.ref.startswith("R_VTT") and c.layer == "F.Cu" and abs(c.y - y_rvtt_top) < 0.2:
            _, p2 = c.pad_positions()
            _add_poly(segs, "VTT", "F.Cu", [p2, (p2[0], y_vtt_rail)], W_PWR, tag="vtt_rail")
            vias.append(Via("VTT", p2[0], y_vtt_rail, tag="vtt_via"))

    # Group C (F.Cu LEFT): vertical bus x_vtt_l from y_vtt_rail to C_VTT1.pad1 + via
    cvtt1_p1, cvtt1_p2 = comp_map["C_VTT1"].pad_positions()
    _add_poly(segs, "VTT", "F.Cu", [(x_vtt_l, y_vtt_rail), cvtt1_p1], W_VTT, tag="vtt_rail")
    vias.append(Via("VTT", x_vtt_l, y_vtt_rail, tag="vtt_via"))
    for c in passives:
        if c.ref.startswith("R_VTT") and c.layer == "F.Cu" and abs(c.x - x_rvtt_l) < 0.2 and abs(c.y - y_rvtt_top) >= 0.2:
            _, p2 = c.pad_positions()
            _add_poly(segs, "VTT", "F.Cu", [p2, (x_vtt_l, p2[1])], W_PWR, tag="vtt_rail")

    # Group E (F.Cu RIGHT): vertical bus x_vtt_r from y_vtt_rail to C_VTT4.pad1 + via
    cvtt4_p1, cvtt4_p2 = comp_map["C_VTT4"].pad_positions()
    _add_poly(segs, "VTT", "F.Cu", [(x_vtt_r, y_vtt_rail), cvtt4_p1], W_VTT, tag="vtt_rail")
    vias.append(Via("VTT", x_vtt_r, y_vtt_rail, tag="vtt_via"))
    for c in passives:
        if c.ref.startswith("R_VTT") and c.layer == "F.Cu" and abs(c.x - x_rvtt_r) < 0.2 and abs(c.y - y_rvtt_top) >= 0.2:
            _, p2 = c.pad_positions()
            _add_poly(segs, "VTT", "F.Cu", [p2, (x_vtt_r, p2[1])], W_PWR, tag="vtt_rail")

    # C_VTT1..4 GND vias
    _add_poly(segs, "GND", "F.Cu", [cvtt1_p2, (cvtt1_p2[0], round(cvtt1_p2[1] + 0.75, 4))], W_PWR, tag="vtt_cap")
    vias.append(Via("GND", cvtt1_p2[0], round(cvtt1_p2[1] + 0.75, 4), tag="vtt_cap"))

    for ref in ("C_VTT2", "C_VTT3"):
        _, p2 = comp_map[ref].pad_positions()
        vy = round(p2[1] - 0.70, 4)
        _add_poly(segs, "GND", "B.Cu", [p2, (p2[0], vy)], W_PWR, tag="vtt_cap")
        vias.append(Via("GND", p2[0], vy, tag="vtt_cap"))

    _add_poly(segs, "GND", "F.Cu", [cvtt4_p2, (cvtt4_p2[0], round(cvtt4_p2[1] + 0.75, 4))], W_PWR, tag="vtt_cap")
    vias.append(Via("GND", cvtt4_p2[0], round(cvtt4_p2[1] + 0.75, 4), tag="vtt_cap"))

    # ------------------------------------------------------------------
    # 2. Support Resistors: R_RST, R_ZQ1, R_ZQ2, R_VRP, R_VRN
    # ------------------------------------------------------------------
    _, rrst_p2 = comp_map["R_RST"].pad_positions()
    v_rst_gnd = (rrst_p2[0], round(rrst_p2[1] - 0.75, 4))
    _add_poly(segs, "GND", "F.Cu", [rrst_p2, v_rst_gnd], W_PWR, tag="rst_gnd")
    vias.append(Via("GND", v_rst_gnd[0], v_rst_gnd[1], tag="rst_gnd"))

    # R_ZQ1 (B.Cu left of U2)
    p1, p2 = comp_map["R_ZQ1"].pad_positions()
    pzq1 = u2_bp["U2_L8_ZQ"]
    _add_poly(segs, "U2_ZQ", "B.Cu", [(pzq1.x, pzq1.y), p1], W_SE, tag="zq")
    v_zq1_gnd = (round(p2[0] - 0.75, 4), round(29.60 + DY2, 4))
    _add_poly(segs, "GND", "B.Cu", [p2, v_zq1_gnd], W_PWR, tag="zq")
    vias.append(Via("GND", v_zq1_gnd[0], v_zq1_gnd[1], tag="zq"))

    # R_ZQ2 (B.Cu vertical left of U3)
    p1, p2 = comp_map["R_ZQ2"].pad_positions()
    pzq2 = u3_bp["U3_L8_ZQ"]
    _add_poly(segs, "U3_ZQ", "B.Cu", [(pzq2.x, pzq2.y), p1], W_SE, tag="zq")
    vias.append(Via("GND", p2[0], p2[1], tag="zq"))

    # R_VRP & R_VRN strictly inside U1 B.Cu pocket
    p_vrp = u1_p["U1_H5_DDR_VRP"]
    p_vrn = u1_p["U1_G5_DDR_VRN"]

    rp1, rp2 = comp_map["R_VRP"].pad_positions()
    _add_poly(
        segs, "DDR_VRP", "B.Cu",
        [(p_vrp.x, p_vrp.y), (round(56.00 + DX1, 4), round(62.60 + DY1, 4)), (round(56.00 + DX1, 4), rp1[1]), rp1],
        W_NECK, tag="vrp",
    )
    _add_poly(segs, "GND", "B.Cu", [rp2, (round(57.40 + DX1, 4), round(63.60 + DY1, 4))], W_NECK, tag="vrp")
    vias.append(Via("GND", round(57.40 + DX1, 4), round(63.60 + DY1, 4), tag="vrp"))

    rn1, rn2 = comp_map["R_VRN"].pad_positions()
    _add_poly(
        segs, "DDR_VRN", "B.Cu",
        [(p_vrn.x, p_vrn.y), (rn1[0], round(62.75 + DY1, 4)), rn1],
        W_NECK, tag="vrn",
    )
    _add_poly(segs, "VDD_DDR", "B.Cu", [rn2, (round(57.40 + DX1, 4), round(64.40 + DY1, 4))], W_NECK, tag="vrn")
    vias.append(Via("VDD_DDR", round(57.40 + DX1, 4), round(64.40 + DY1, 4), tag="vrn"))

    # ------------------------------------------------------------------
    # 3. VREF_DDR Distribution Network (1 single connected component!)
    # ------------------------------------------------------------------
    rv1_p1, rv1_p2 = comp_map["R_VREF1"].pad_positions()
    rv2_p1, rv2_p2 = comp_map["R_VREF2"].pad_positions()
    cv1_p1, cv1_p2 = comp_map["C_VREF1"].pad_positions()
    cv2_p1, cv2_p2 = comp_map["C_VREF2"].pad_positions()
    cv3_p1, cv3_p2 = comp_map["C_VREF3"].pad_positions()
    cv4_p1, cv4_p2 = comp_map["C_VREF4"].pad_positions()
    cv5_p1, cv5_p2 = comp_map["C_VREF5"].pad_positions()

    # Divider power/GND vias (strictly LEFT of divider)
    _add_poly(segs, "VDD_DDR", "B.Cu", [rv1_p1, (round(rv1_p1[0] - 0.75, 4), rv1_p1[1])], W_PWR, tag="vref")
    vias.append(Via("VDD_DDR", round(rv1_p1[0] - 0.75, 4), rv1_p1[1], tag="vref"))
    _add_poly(segs, "GND", "B.Cu", [rv2_p2, (round(rv2_p2[0] - 0.75, 4), rv2_p2[1])], W_PWR, tag="vref")
    vias.append(Via("GND", round(rv2_p2[0] - 0.75, 4), rv2_p2[1], tag="vref"))
    _add_poly(segs, "GND", "B.Cu", [cv1_p2, (round(cv1_p2[0] - 0.75, 4), cv1_p2[1])], W_PWR, tag="vref")
    vias.append(Via("GND", round(cv1_p2[0] - 0.75, 4), cv1_p2[1], tag="vref"))

    # Divider right-side bus + exact shared corner nodes
    _add_poly(segs, "VREF_DDR", "B.Cu", [rv1_p2, rv2_p1, cv1_p1], W_VREF, tag="vref")

    # Clamped outer B.Cu perimeter inside board edges [0..BOARD_W] x [0..BOARD_H]
    y_bot_rail = round(min(BOARD_H - 4.0, 76.20 + DY1), 4)   # 57.00 on 72x64 mm
    x_left_rail = round(max(2.00, 6.00 + DX1), 4)            # 2.00
    x_right_rail = round(min(BOARD_W - 2.00, 94.00 + DX3), 4)  # 66.80
    y_top_rail = 1.40                                        # >= 0.94 mm above R_RST GND via & >= 4.3 mm above C_VTT2/3

    c_bot_div = (round(cv1_p1[0], 4), y_bot_rail)
    c_bot_r = (cv2_p1[0], y_bot_rail)
    c_bot_l = (x_left_rail, y_bot_rail)
    c_top_l = (x_left_rail, y_top_rail)
    c_top_u2 = (round(26.80 + DX2, 4), y_top_rail)           # 15.60
    c_top_r = (x_right_rail, y_top_rail)
    y_cv5_via = round(32.20 + DY3, 4)                        # 19.40

    # C_VREF2 GND via (above C_VREF2)
    _add_poly(segs, "GND", "B.Cu", [cv2_p2, (cv2_p2[0], round(cv2_p2[1] - 0.75, 4))], W_PWR, tag="vref")
    vias.append(Via("GND", cv2_p2[0], round(cv2_p2[1] - 0.75, 4), tag="vref"))

    # Bottom / left / top / right B.Cu VREF_DDR perimeter trunk
    _add_poly(segs, "VREF_DDR", "B.Cu", [cv1_p1, c_bot_div], W_VREF, tag="vref")
    _add_poly(segs, "VREF_DDR", "B.Cu", [c_bot_div, c_bot_r, cv2_p1], W_VREF, tag="vref")
    _add_poly(segs, "VREF_DDR", "B.Cu", [c_bot_div, c_bot_l, c_top_l, c_top_u2], W_VREF, tag="vref")
    _add_poly(segs, "VREF_DDR", "B.Cu", [c_top_u2, c_top_r, (x_right_rail, y_cv5_via), (cv5_p1[0], y_cv5_via)], W_VREF, tag="vref")

    # C_VREF3 (B.Cu left of U2, below GROUP_BF_L BA1): drop from top trunk on In2.Cu, share R_ZQ1 GND via
    vias.append(Via("VREF_DDR", c_top_u2[0], c_top_u2[1], tag="vref_in2"))
    v_u2_vref = (round(28.00 + DX2, 4), round(29.60 + DY2, 4))
    vias.append(Via("VREF_DDR", v_u2_vref[0], v_u2_vref[1], tag="vref_in2"))
    _add_poly(segs, "VREF_DDR", "In2.Cu", [c_top_u2, (c_top_u2[0], round(28.40 + DY2, 4)), v_u2_vref], 0.140, tag="vref_in2")
    p_u2m8 = u2_bp["U2_M8_VREF_DDR"]
    _add_poly(segs, "VREF_DDR", "B.Cu", [v_u2_vref, (p_u2m8.x, p_u2m8.y)], W_NECK, tag="vref")
    _add_poly(segs, "VREF_DDR", "B.Cu", [v_u2_vref, (round(27.60 + DX2, 4), v_u2_vref[1]), (round(27.60 + DX2, 4), cv3_p1[1]), cv3_p1], W_NECK, tag="vref")
    _add_poly(segs, "GND", "B.Cu", [cv3_p2, v_zq1_gnd], W_PWR, tag="vref")

    # C_VREF5 (F.Cu right of U3): U3_H1 -> C_VREF5.pad1 -> via to B.Cu perimeter
    p_u3h1 = u3_fp["U3_H1_VREF_DDR"]
    _add_poly(segs, "VREF_DDR", "F.Cu", [(p_u3h1.x, p_u3h1.y), (cv5_p1[0], p_u3h1.y), (cv5_p1[0], y_cv5_via)], W_NECK, tag="vref")
    _add_poly(segs, "VREF_DDR", "F.Cu", [(cv5_p1[0], p_u3h1.y), cv5_p1], W_NECK, tag="vref")
    vias.append(Via("VREF_DDR", cv5_p1[0], y_cv5_via, tag="vref"))
    _add_poly(segs, "GND", "F.Cu", [cv5_p2, (round(cv5_p2[0] + 0.75, 4), cv5_p2[1])], W_PWR, tag="vref")
    vias.append(Via("GND", round(cv5_p2[0] + 0.75, 4), cv5_p2[1], tag="vref"))

    # U3_M8 -> via -> In2.Cu down X=69.70+DX3 -> Y=34.95+DY3 -> X=56.00+DX1 -> In2.Cu -> (29.12, 22.15) -> (29.12, 20.60)
    # -> via (29.12, 20.60) -> F.Cu straight up to C_VREF4.pad1 (29.12, 19.60) -> U2_H1 (27.60, 19.60)!
    # Keeps inter-DRAM F.Cu corridor (X=29.12..36.80, Y=22.15) 100% OPEN for all 8 GROUP_BF_R nets at 3W!
    p_u3m8 = u3_bp["U3_M8_VREF_DDR"]
    x_u3m8_v = round(69.70 + DX3, 4)
    y_mid_in2 = round(34.95 + DY3, 4)       # 22.15 on 72x64 mm
    x_mid_v = round(56.00 + DX1, 4)         # 36.80 on 72x64 mm
    y_cv4_v = round(cv4_p1[1] + 1.00, 4)    # 20.60 on 72x64 mm
    _add_poly(segs, "VREF_DDR", "B.Cu", [(p_u3m8.x, p_u3m8.y), (x_u3m8_v, p_u3m8.y)], W_NECK, tag="vref")
    vias.append(Via("VREF_DDR", x_u3m8_v, p_u3m8.y, tag="vref"))
    _add_poly(segs, "VREF_DDR", "In2.Cu", [(x_u3m8_v, p_u3m8.y), (x_u3m8_v, y_mid_in2), (cv4_p1[0], y_mid_in2), (cv4_p1[0], y_cv4_v)], 0.140, tag="vref_in2")
    vias.append(Via("VREF_DDR", cv4_p1[0], y_cv4_v, tag="vref_in2"))
    _add_poly(segs, "VREF_DDR", "F.Cu", [(cv4_p1[0], y_cv4_v), cv4_p1], W_NECK, tag="vref")

    p_u2h1 = u2_fp["U2_H1_VREF_DDR"]
    _add_poly(segs, "VREF_DDR", "F.Cu", [(p_u2h1.x, p_u2h1.y), cv4_p1], W_VREF, tag="vref")
    _add_poly(segs, "GND", "F.Cu", [cv4_p2, (round(cv4_p2[0] + 0.75, 4), cv4_p2[1])], W_PWR, tag="vref")
    vias.append(Via("GND", round(cv4_p2[0] + 0.75, 4), cv4_p2[1], tag="vref"))

    # Close U1.H6 <-> U1.P6 <-> divider <-> mid via on In2.Cu (zero F.Cu/B.Cu collisions!)
    v_h6 = (round(57.40 + DX1, 4), round(62.80 + DY1, 4))
    v_p6 = (round(51.80 + DX1, 4), round(62.80 + DY1, 4))
    v_div_in2 = (round(cv1_p1[0], 4), round(74.80 + DY1, 4))
    vias.append(Via("VREF_DDR", v_div_in2[0], v_div_in2[1], tag="vref_in2"))
    _add_poly(segs, "VREF_DDR", "In2.Cu", [v_h6, v_p6], 0.140, tag="vref_in2")
    _add_poly(
        segs, "VREF_DDR", "In2.Cu",
        [v_p6, (round(52.60 + DX1, 4), round(63.60 + DY1, 4)), (round(52.60 + DX1, 4), v_div_in2[1]), v_div_in2],
        0.140, tag="vref_in2",
    )
    _add_poly(
        segs, "VREF_DDR", "In2.Cu",
        [
            (x_mid_v, y_mid_in2),
            (x_mid_v, round(59.80 + DY1, 4)),
            (round(56.80 + DX1, 4), round(60.60 + DY1, 4)),
            (round(56.80 + DX1, 4), round(62.20 + DY1, 4)),
            v_h6,
        ],
        0.140, tag="vref_in2",
    )

    # ------------------------------------------------------------------
    # 4. Decoupling Capacitors C1..C20
    # ------------------------------------------------------------------
    for c in passives:
        if not (c.ref.startswith("C") and c.ref[1:].isdigit()):
            continue
        p1, p2 = c.pad_positions()
        if c.ref in {f"C{i}" for i in range(1, 13)}:
            v1 = (p1[0], round(c.y + 0.80, 4))
            v2 = (p2[0], round(c.y - 0.80, 4))
        elif abs(c.rot % 180.0) < 1.0:
            v1 = (round(p1[0] - 0.75, 4), p1[1])
            v2 = (round(p2[0] + 0.75, 4), p2[1])
        else:
            v1 = (p1[0], round(p1[1] + 0.75, 4))
            v2 = (p2[0], round(p2[1] - 0.75, 4))
        _add_poly(segs, "VDD_DDR", c.layer, [p1, v1], W_PWR, tag="decap")
        vias.append(Via("VDD_DDR", v1[0], v1[1], tag="decap"))
        _add_poly(segs, "GND", c.layer, [p2, v2], W_PWR, tag="decap")
        vias.append(Via("GND", v2[0], v2[1], tag="decap"))

    return segs, vias


def build_passives_and_power(
    escapes: dict,
) -> tuple[list[PassiveComponent], list[Segment], list[Via]]:
    """Build all 62 official 0402 passives and power/ground/support routing."""
    passives = _build_passives(escapes)
    segs, vias = _route_power_support(escapes, passives)
    return passives, segs, vias


# ---------------------------------------------------------------------------
# Standalone Self-Test & Metrics
# ---------------------------------------------------------------------------

def _build_all_pads(passives: list[PassiveComponent]) -> list[tuple[str, str, float, float, float]]:
    pads: list[tuple[str, str, float, float, float]] = []
    u1_nets = {**U1_BANK502_SIGNALS, **U1_BANK502_POWER}
    for r in CLG400_ROWS:
        for c in range(1, 21):
            b = f"{r}{c}"
            px, py = u1_pad_world(b)
            pads.append((u1_nets.get(b, f"__NC_U1_{b}"), "F.Cu", px, py, BGA_PAD_U1 * 0.5))
    for ref, pos in (("U2", U2_POS), ("U3", U3_POS)):
        pn = build_dram_pin_nets(ref)
        for r in FBGA96_ROWS:
            for c in FBGA96_COLS:
                b = f"{r}{c}"
                px, py = dram_pad_world(pos, b)
                pads.append((pn[b] or f"__NC_{ref}_{b}", "F.Cu", px, py, BGA_PAD_DRAM * 0.5))
    for comp in passives:
        p1, p2 = comp.pad_positions()
        rad = 0.32 if comp.footprint.startswith("R_") else 0.31
        pads.append((comp.pad1_net, comp.layer, p1[0], p1[1], rad))
        pads.append((comp.pad2_net, comp.layer, p2[0], p2[1], rad))
    return pads


def _courtyard_overlaps(passives: list[PassiveComponent]) -> list[str]:
    """Check official KiCad 10 0402 courtyard overlaps on same layer."""
    boxes: list[tuple[str, str, float, float, float, float]] = []
    for c in passives:
        hx, hy = (0.93, 0.47) if c.footprint.startswith("R_") else (0.91, 0.46)
        if abs((c.rot % 180.0) - 90.0) < 1.0:
            hx, hy = hy, hx
        boxes.append((c.ref, c.layer, c.x - hx, c.y - hy, c.x + hx, c.y + hy))
    overlaps: list[str] = []
    for i in range(len(boxes)):
        r1, l1, ax0, ay0, ax1, ay1 = boxes[i]
        for j in range(i + 1, len(boxes)):
            r2, l2, bx0, by0, bx1, by1 = boxes[j]
            if l1 != l2:
                continue
            ox = min(ax1, bx1) - max(ax0, bx0)
            oy = min(ay1, by1) - max(ay0, by0)
            if ox > 1e-4 and oy > 1e-4:
                overlaps.append(f"[{l1}] {r1} vs {r2}: {ox:.3f}x{oy:.3f} mm")
    return overlaps


def _check_net_connectivity(
    net: str,
    segs: list[Segment],
    vias: list[Via],
    pads: list[tuple[str, str, float, float, float]],
) -> tuple[int, list[list[str]]]:
    nodes: list[tuple[str, str, float, float, str]] = []
    for n, lyr, px, py, _ in pads:
        if n == net:
            nodes.append(("pad", lyr, px, py, f"pad@{lyr}({px:.2f},{py:.2f})"))
    for v in vias:
        if v.net == net:
            nodes.append(("via", "ALL", v.x, v.y, f"via({v.x:.2f},{v.y:.2f})"))
    parent = list(range(len(nodes)))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    net_segs = [s for s in segs if s.net == net]
    base = len(nodes)
    for s in net_segs:
        nodes.append(("pt", s.layer, s.x1, s.y1, f"pt@{s.layer}({s.x1:.2f},{s.y1:.2f})"))
        parent.append(len(nodes) - 1)
        nodes.append(("pt", s.layer, s.x2, s.y2, f"pt@{s.layer}({s.x2:.2f},{s.y2:.2f})"))
        parent.append(len(nodes) - 1)
        union(len(nodes) - 2, len(nodes) - 1)

    for s_idx, s in enumerate(net_segs):
        p_base = base + 2 * s_idx
        dx, dy = s.x2 - s.x1, s.y2 - s.y1
        l2 = dx * dx + dy * dy
        for i in range(len(nodes)):
            if i == p_base or i == p_base + 1:
                continue
            ki, li, xi, yi, _ = nodes[i]
            if li != s.layer and li != "ALL":
                continue
            t = 0.0 if l2 < 1e-12 else max(0.0, min(1.0, ((xi - s.x1) * dx + (yi - s.y1) * dy) / l2))
            d = math.hypot(xi - (s.x1 + t * dx), yi - (s.y1 + t * dy))
            tol = 0.30 if ki == "pad" else (0.12 if ki == "via" else 0.05)
            if d <= tol:
                union(i, p_base)

    for i in range(len(nodes)):
        k1, l1, x1, y1, _ = nodes[i]
        for j in range(i + 1, len(nodes)):
            k2, l2, x2, y2, _ = nodes[j]
            if l1 != l2 and l1 != "ALL" and l2 != "ALL":
                continue
            tol = 0.05
            if "pad" in (k1, k2) and "via" in (k1, k2):
                tol = 0.32
            elif "pad" in (k1, k2) and "pt" in (k1, k2):
                tol = 0.30
            if math.hypot(x1 - x2, y1 - y2) <= tol:
                union(i, j)

    groups: dict[int, list[str]] = defaultdict(list)
    for i, (k, _, _, _, lbl) in enumerate(nodes):
        if k == "pad":
            groups[find(i)].append(lbl)
    comps = list(groups.values())
    return len(comps), comps


def _self_test() -> None:
    esc = build_all_escapes()
    passives, pwr_segs, pwr_vias = build_passives_and_power(esc)
    pads = _build_all_pads(passives)
    esc_segs, esc_vias = esc["segments"], esc["vias"]

    h_esc, _ = check_clearances(esc_segs, esc_vias, pads)
    h_all, w_all = check_clearances(esc_segs + pwr_segs, esc_vias + pwr_vias, pads)
    esc_set = set(h_esc)
    new_hard = [x for x in h_all if x not in esc_set]

    cy_ov = _courtyard_overlaps(passives)
    u3_vtt = esc["u3_vtt_ports"]
    rvtts = {c.pad1_net: c for c in passives if c.ref.startswith("R_VTT")}
    bad_vtt_vias = [
        (v.x, v.y) for v in pwr_vias if v.net == "VTT"
        and not (VTT_ISLAND_X[0] <= v.x <= VTT_ISLAND_X[1] and VTT_ISLAND_Y[0] <= v.y <= VTT_ISLAND_Y[1])
    ]
    oob = [
        c.ref for c in passives
        if not (0.6 <= c.x <= BOARD_W - 0.6 and 0.6 <= c.y <= BOARD_H - 0.6)
    ]

    all_segs = esc_segs + pwr_segs
    all_vias = esc_vias + pwr_vias
    print(f"Board={BOARD_W}x{BOARD_H}mm, U1={U1_POS[:2]}, U2={U2_POS[:2]}, U3={U3_POS[:2]}")
    print(f"Passives={len(passives)} (R_VTT={len(rvtts)}), out_of_bounds={oob}, pwr_segs={len(pwr_segs)}, pwr_vias={len(pwr_vias)}")
    print(f"Escape-only HARD (incl. 62 passive pads): {len(h_esc)}")
    print(f"NEW HARD from route_power_support.py: {len(new_hard)}")
    for e in new_hard:
        print("  NEW_HARD:", e)
    print(f"3W warns (esc+pwr): {len(w_all)}")
    print(f"Courtyard overlaps (official KiCad 10 0402): {len(cy_ov)}")
    for ov in cy_ov:
        print("  CRTYD:", ov)
    print(f"VTT vias outside In2.Cu island {VTT_ISLAND_X}x{VTT_ISLAND_Y}: {len(bad_vtt_vias)} {bad_vtt_vias}")

    max_est_tail = 0.0
    max_est_net = ""
    for net, c in rvtts.items():
        p1, _ = c.pad_positions()
        p = u3_vtt[net]
        d = abs(p1[0] - p.x) + abs(p1[1] - p.y)
        if d > max_est_tail:
            max_est_tail, max_est_net = d, net
    print(f"Max est R_VTT Manhattan tail: {max_est_net}={max_est_tail:.2f} mm")

    def _count_missing_plane_vias(net: str) -> tuple[int, int, list[str]]:
        net_vias = [(v.x, v.y) for v in all_vias if v.net == net]
        net_segs = [s for s in all_segs if s.net == net]
        net_pads = [(lyr, px, py) for n, lyr, px, py, _ in pads if n == net]
        nodes: list[tuple[str, str, float, float]] = [("via", "ALL", vx, vy) for vx, vy in net_vias]
        for lyr, px, py in net_pads:
            nodes.append(("pad", lyr, px, py))
        base = len(nodes)
        parent = list(range(base))

        def find(a: int) -> int:
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        def union(a: int, b: int) -> None:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb

        for s in net_segs:
            i1 = len(nodes); nodes.append(("pt", s.layer, s.x1, s.y1)); parent.append(i1)
            i2 = len(nodes); nodes.append(("pt", s.layer, s.x2, s.y2)); parent.append(i2)
            union(i1, i2)
        for si, s in enumerate(net_segs):
            pb = base + 2 * si
            dx, dy = s.x2 - s.x1, s.y2 - s.y1
            l2 = dx * dx + dy * dy
            for i in range(base):
                ki, li, xi, yi = nodes[i]
                if li != s.layer and li != "ALL":
                    continue
                t = 0.0 if l2 < 1e-12 else max(0.0, min(1.0, ((xi - s.x1) * dx + (yi - s.y1) * dy) / l2))
                d = math.hypot(xi - (s.x1 + t * dx), yi - (s.y1 + t * dy))
                if d <= (0.31 if ki == "pad" else 0.12):
                    union(i, pb)
        nv = len(net_vias)
        for ip in range(nv, base):
            _, _, px, py = nodes[ip]
            for iv in range(nv):
                _, _, vx, vy = nodes[iv]
                if math.hypot(px - vx, py - vy) <= 0.32:
                    union(ip, iv)
        for i in range(len(net_segs)):
            s1 = net_segs[i]
            for j in range(i + 1, len(net_segs)):
                s2 = net_segs[j]
                if s1.layer != s2.layer:
                    continue
                if any(
                    math.hypot(a[0] - b[0], a[1] - b[1]) <= 0.05
                    for a in ((s1.x1, s1.y1), (s1.x2, s1.y2))
                    for b in ((s2.x1, s2.y1), (s2.x2, s2.y2))
                ):
                    union(base + 2 * i, base + 2 * j)
        via_roots = {find(iv) for iv in range(nv)}
        missing = [f"{nodes[ip][1]}({nodes[ip][2]:.2f},{nodes[ip][3]:.2f})" for ip in range(nv, base) if find(ip) not in via_roots]
        return len(net_pads), len(net_vias), missing

    for net in ("GND", "VDD_DDR"):
        npads, nvias, missing = _count_missing_plane_vias(net)
        print(f"  {net:8s}: {npads} pads, {nvias} vias, missing plane via={len(missing)} {missing[:5]}")

    for net in ("VTT", "DDR_VRP", "DDR_VRN", "U2_ZQ", "U3_ZQ", "VREF_DDR"):
        nc, groups = _check_net_connectivity(net, all_segs, all_vias, pads)
        print(f"  {net:8s}: {nc} copper components")
        if nc > 1:
            for idx, g in enumerate(groups, 1):
                print(f"    comp {idx}: {g}")

    in2_segs = [s for s in pwr_segs if s.layer == "In2.Cu"]
    in2_bad: list[str] = []
    in2_min_clr = 999.0
    for s in in2_segs:
        dx, dy = s.x2 - s.x1, s.y2 - s.y1
        l2 = dx * dx + dy * dy
        for v in all_vias:
            if v.net == s.net:
                continue
            t = 0.0 if l2 < 1e-12 else max(0.0, min(1.0, ((v.x - s.x1) * dx + (v.y - s.y1) * dy) / l2))
            d = math.hypot(v.x - (s.x1 + t * dx), v.y - (s.y1 + t * dy)) - v.pad * 0.5 - s.width * 0.5
            in2_min_clr = min(in2_min_clr, d)
            if d < 0.15:
                in2_bad.append(f"In2.Cu {s.net} ({s.x1:.2f},{s.y1:.2f})->({s.x2:.2f},{s.y2:.2f}) vs via({v.net} {v.x:.2f},{v.y:.2f}): {d:.4f}mm")
    print(f"In2.Cu segs={len(in2_segs)}, min_via_clr={in2_min_clr:.4f} mm, violations(<0.15mm)={len(in2_bad)}")
    for b in in2_bad:
        print("  IN2_BAD:", b)


if __name__ == "__main__":
    _self_test()
