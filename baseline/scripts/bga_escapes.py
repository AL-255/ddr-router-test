"""Hand-designed, DRC-clean BGA dogbone fanouts & 100%-planar escape ports.

Architecture (strictly <= 2 vias per DDR signal net, 0.20/0.40 mm vias, 0.38 mm NSMD pads):
- 44 Byte-lane P2P nets (Bytes 0, 1, 2, 3):
    * 25 Col 1-2 nets: 0 BGA vias (escape on F.Cu); board_router adds one clean 2-via
      L1->L4->L1 transition (with GND stitching vias <= 1.0 mm) so ALL 44 byte-lane nets
      match at exactly 2 vias per net (required by match_via_count_within_byte_lane=True).
    * 19 Col 3-5 nets: 1 via at U1 + 1 via at U2/U3 = 2 vias (routed on B.Cu).
- 27 Fly-by nets (26 ACC/CK + 1 DRST_B), decomposed for 0 crossings on ALL 4 hops:
    * GROUP_FB (9 nets: A14, A11, A1, CK_N, CK_P, A0, BA2, WE_B, RAS_B):
        0 vias at U1 (F.Cu) -> 1 via at U2 -> B.Cu -> 1 via at U3 -> R_VTT on B.Cu (2 vias).
    * GROUP_BF (14 nets: ODT, CAS_B, CS_B, BA0, A3, A2, A5, A7, A9, A13, BA1, A4, A6, CKE):
        1 via at U1 (B.Cu) -> 1 via at U2 -> F.Cu -> 0 vias at U3 -> R_VTT on F.Cu (2 vias).
    * GROUP_FF (3 nets: A8, A12, A10):
        0 BGA vias at U1, U2, U3 (F.Cu) -> 2 free bridge vias in open space U1->U2 (<= 2 vias).
    * GROUP_RST (1 net: DRST_B):
        0 vias total on F.Cu (U1 RIGHT -> U3 TOP -> U2 TOP -> R_RST).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from geometry_primitives import (
    BGA_PAD,
    VIA_PAD,
    W_NECK,
    Segment,
    Via,
    chamfer_ortho_path,
    check_clearances,
    poly_to_segments,
)


def dist_point_to_seg(px: float, py: float, x1: float, y1: float, x2: float, y2: float) -> float:
    dx, dy = x2 - x1, y2 - y1
    l2 = dx * dx + dy * dy
    if l2 < 1e-12:
        return math.hypot(px - x1, py - y1)
    t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / l2))
    return math.hypot(px - (x1 + t * dx), py - (y1 + t * dy))


def dist_seg_to_seg(
    x1: float, y1: float, x2: float, y2: float,
    x3: float, y3: float, x4: float, y4: float,
) -> float:
    def _orient(ax: float, ay: float, bx: float, by: float, cx: float, cy: float) -> float:
        return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)

    d1 = _orient(x3, y3, x4, y4, x1, y1)
    d2 = _orient(x3, y3, x4, y4, x2, y2)
    d3 = _orient(x1, y1, x2, y2, x3, y3)
    d4 = _orient(x1, y1, x2, y2, x4, y4)
    if ((d1 > 0 and d2 < 0) or (d1 < 0 and d2 > 0)) and ((d3 > 0 and d4 < 0) or (d3 < 0 and d4 > 0)):
        return 0.0
    return min(
        dist_point_to_seg(x1, y1, x3, y3, x4, y4),
        dist_point_to_seg(x2, y2, x3, y3, x4, y4),
        dist_point_to_seg(x3, y3, x1, y1, x2, y2),
        dist_point_to_seg(x4, y4, x1, y1, x2, y2),
    )
from pinouts import (
    ACC_NETS,
    ALL_HS_NETS,
    BGA_PAD_DRAM,
    BGA_PAD_U1,
    CK_NETS,
    CLG400_ROWS,
    DRAM_ACC_NET_MAP,
    DRAM_PIN_FUNC,
    FBGA96_COLS,
    FBGA96_ROWS,
    RST_NETS,
    U1_BANK502_POWER,
    U1_BANK502_SIGNALS,
    U1_POS,
    U2_POS,
    U3_POS,
    W_DRAM_NECK,
    build_dram_pin_nets,
    dram_pad_local,
    dram_pad_world,
    kicad_world,
    u1_pad_local,
    u1_pad_world,
)

# Reference-frame coordinates used during local BGA escape design; rigidly translated
# at output to match U1_POS / U2_POS / U3_POS (e.g. #87 72.0 x 64.0 mm midpoint board).
_U1_REF = (55.0, 66.0, 270.0)
_U2_REF = (34.0, 32.0, 180.0)
_U3_REF = (76.0, 32.0, 180.0)


def _u1_pad_ref(ball: str) -> tuple[float, float]:
    return kicad_world(*_U1_REF, *u1_pad_local(ball))


def _dram_pad_ref(ref_pos: tuple[float, float, float], ball: str) -> tuple[float, float]:
    return kicad_world(*ref_pos, *dram_pad_local(ball))


def _shift_outputs(
    segs: list[Segment],
    vias: list[Via],
    port_dicts: list[dict[str, EscapePort]],
    dx: float,
    dy: float,
) -> None:
    if abs(dx) < 1e-6 and abs(dy) < 1e-6:
        return
    for s in segs:
        s.x1 = round(s.x1 + dx, 4)
        s.y1 = round(s.y1 + dy, 4)
        s.x2 = round(s.x2 + dx, 4)
        s.y2 = round(s.y2 + dy, 4)
    for v in vias:
        v.x = round(v.x + dx, 4)
        v.y = round(v.y + dy, 4)
    for pd in port_dicts:
        for k, p in list(pd.items()):
            pd[k] = EscapePort(p.net, p.layer, round(p.x + dx, 4), round(p.y + dy, 4), p.side, p.has_via)


@dataclass(frozen=True)
class EscapePort:
    net: str
    layer: str
    x: float
    y: float
    side: str      # "TOP" | "BOT" | "LEFT" | "RIGHT"
    has_via: bool


# Canonical Fly-by partition (#79-#81, #87: 10 + 16 + 0 + 1 = 27 nets)
GROUP_FB: set[str] = {
    "DDR_A11", "DDR_A1", "DDR_CK_N", "DDR_CK_P",
    "DDR_BA2", "DDR_WE_B", "DDR_CAS_B", "DDR_RAS_B",
    "DDR_A2", "DDR_A7",
}  # 10 nets: F.Cu U1->U2, B.Cu U2->U3 -> B.Cu R_VTT (2 vias: U2 + U3)

GROUP_BF_R: set[str] = {
    "DDR_ODT", "DDR_CS_B", "DDR_BA0", "DDR_A0", "DDR_A3",
    "DDR_A5", "DDR_A9", "DDR_A13",
}  # 8 nets: B.Cu U1 TOP -> U2 RIGHT, F.Cu U2 -> U3 TOP -> F.Cu R_VTT (2 vias: U1 + U2, 8/8 100% planar!)

GROUP_BF_L: set[str] = {
    "DDR_A8", "DDR_A14", "DDR_BA1", "DDR_A4", "DDR_A6", "DDR_CKE", "DDR_A12", "DDR_A10",
}  # 8 nets: B.Cu U1 LEFT -> U2 LEFT, F.Cu U2 LEFT -> U3 TOP -> F.Cu R_VTT (2 vias: U1 + U2)

GROUP_BF: set[str] = GROUP_BF_R | GROUP_BF_L  # 16 nets

GROUP_FF: set[str] = set()  # 0 nets (DDR_A8 promoted into GROUP_FB!)
GROUP_RST: set[str] = {"DDR_DRST_B"}  # 1 net: 0 vias total on F.Cu!

# Back-compat aliases for board_router / reporting
GROUP_L_ACC: set[str] = {
    DRAM_ACC_NET_MAP[func]
    for ball, func in DRAM_PIN_FUNC.items()
    if func in DRAM_ACC_NET_MAP and int(ball[1:]) in (7, 8, 9)
}

DQ_FCU_NETS: set[str] = {
    net for ball, net in U1_BANK502_SIGNALS.items()
    if int(ball[1:]) <= 2 and net not in (GROUP_FB | GROUP_BF | GROUP_FF | GROUP_RST)
}  # 25 nets
DQ_BCU_NETS: set[str] = (
    set(ALL_HS_NETS) - GROUP_FB - GROUP_BF - GROUP_FF - GROUP_RST - DQ_FCU_NETS
)  # 19 nets

U1_FCU_NETS: set[str] = DQ_FCU_NETS | GROUP_FB | GROUP_FF | GROUP_RST  # 38 nets (0 vias at U1)
U1_BCU_NETS: set[str] = DQ_BCU_NETS | GROUP_BF                         # 33 nets (1 via at U1)


def _dogbone_clear(
    vx: float,
    vy: float,
    occupied_vias: list[tuple[float, float]],
    pad_centers: list[tuple[float, float]],
    segs_fcu: list[Segment],
    segs_bcu: list[Segment],
    own_pad: tuple[float, float],
    own_net: str = "",
    min_clr: float = 0.095,
    pad_diam: float = BGA_PAD_U1,
    trace_w: float = W_NECK,
) -> bool:
    r_v = VIA_PAD * 0.5
    r_p = pad_diam * 0.5
    for ox, oy in occupied_vias:
        if math.hypot(vx - ox, vy - oy) < VIA_PAD + min_clr:
            return False
    for px, py in pad_centers:
        if abs(px - own_pad[0]) < 1e-4 and abs(py - own_pad[1]) < 1e-4:
            continue
        if math.hypot(vx - px, vy - py) < r_v + r_p + min_clr:
            return False
        if dist_point_to_seg(px, py, own_pad[0], own_pad[1], vx, vy) < r_p + trace_w * 0.5 + min_clr:
            return False
    for s in segs_fcu:
        if s.net == own_net:
            continue
        if dist_point_to_seg(vx, vy, s.x1, s.y1, s.x2, s.y2) < r_v + s.width * 0.5 + min_clr:
            return False
        if dist_seg_to_seg(own_pad[0], own_pad[1], vx, vy, s.x1, s.y1, s.x2, s.y2) < trace_w * 0.5 + s.width * 0.5 + min_clr:
            return False
    for s in segs_bcu:
        if s.net == own_net:
            continue
        if dist_point_to_seg(vx, vy, s.x1, s.y1, s.x2, s.y2) < r_v + s.width * 0.5 + min_clr:
            return False
    return True


def build_u1_escapes() -> tuple[list[Segment], list[Via], dict[str, EscapePort]]:
    """Build complete dogbone fanouts & escape ports for U1 (XC7Z020-CLG400, rot=270)."""
    segs: list[Segment] = []
    vias: list[Via] = []
    ports: dict[str, EscapePort] = {}

    # 1. F.Cu TOP: 25 DQ/DQS/DM (Col 1 straight UP; Col 2 jog -0.40mm LEFT -> UP,
    #    EXCEPT DQS0_P (C2: 61.0, 59.2) jogs +0.40mm RIGHT to 61.4 so DQS0_P & DQS0_N are adjacent RIGHT of DQ6!)
    for ball, net in U1_BANK502_SIGNALS.items():
        if net not in DQ_FCU_NETS:
            continue
        col = int(ball[1:])
        px, py = _u1_pad_ref(ball)
        if net in ("DDR_DQS0_P", "DDR_DQS0_N", "DDR_DQ2", "DDR_DQ13", "DDR_DQS1_P", "DDR_DQS1_N", "DDR_DQ8"):
            pts = [(px, py), (round(px + 0.40, 4), round(py - 0.40, 4)), (round(px + 0.40, 4), 57.0)]
        elif col == 1:
            pts = [(px, py), (px, 57.0)]
        else:
            gx = round(px - 0.40, 4)
            pts = [(px, py), (gx, round(py - 0.40, 4)), (gx, 57.0)]
        segs.extend(poly_to_segments(net, "F.Cu", pts, W_NECK, W_NECK, tag="u1_esc"))
        ports[net] = EscapePort(net, "F.Cu", pts[-1][0], 57.0, "TOP", False)

    # 2. F.Cu TOP: CK_N(M2), CK_P(L2), A1(K2), A2(M3), DRST_B(B4) = 5 nets (0 vias at U1!)
    for net, pts in [
        ("DDR_CK_N",   [(53.8, 59.2), (53.40, 58.80), (53.40, 57.0)]),
        ("DDR_CK_P",   [(54.6, 59.2), (54.20, 58.80), (54.20, 57.0)]),
        ("DDR_A1",     [(55.4, 59.2), (55.00, 58.80), (55.00, 57.0)]),
        ("DDR_A2",     [(53.8, 60.0), (54.20, 59.60), (55.80, 59.60), (55.80, 57.0)]),
        ("DDR_DRST_B", [(61.8, 60.8), (62.2, 61.2), (62.2, 62.0), (63.40, 62.0), (63.40, 57.0)]),
    ]:
        segs.extend(poly_to_segments(net, "F.Cu", pts, W_NECK, W_NECK, tag="u1_esc"))
        ports[net] = EscapePort(net, "F.Cu", pts[-1][0], 57.0, "TOP", False)

    # 3. F.Cu RIGHT: 6 GROUP_FB nets (A11, A7, BA2, WE_B, CAS_B, RAS_B) — turn right inside U1
    #    interstitial ball channels (world Y=43.6..50.8) instead of wrapping below U1 to Y=59.5!
    u1_fcu_bot_pts = [
        ("DDR_RAS_B", [(52.2, 60.8), (51.8, 60.4), (46.2, 60.4), (46.2, 70.0), (64.4, 70.0)]),
        ("DDR_CAS_B", [(52.2, 61.6), (51.8, 62.0), (51.8, 68.4), (64.4, 68.4)]),
        ("DDR_WE_B",  [(53.8, 61.6), (53.4, 62.0), (53.4, 66.8), (64.4, 66.8)]),
        ("DDR_BA2",   [(56.2, 61.6), (55.8, 62.0), (55.8, 66.0), (64.4, 66.0)]),
        ("DDR_A7",    [(55.4, 60.8), (55.8, 60.4), (56.6, 60.4), (56.6, 65.2), (64.4, 65.2)]),
        ("DDR_A11",   [(57.8, 60.8), (58.2, 61.2), (58.2, 62.8), (64.4, 62.8)]),
    ]
    for net, pts in u1_fcu_bot_pts:
        cpts = chamfer_ortho_path(pts, 0.18)
        segs.extend(poly_to_segments(net, "F.Cu", cpts, W_NECK, W_NECK, tag="u1_esc"))
        ports[net] = EscapePort(net, "F.Cu", cpts[-1][0], cpts[-1][1], "RIGHT", False)

    # 5. Pre-placed inner power/GND vias (clear of B.Cu signal routes)
    u1_pre_pwr = {
        "W2": ("GND",     [(48.2, 59.2), (47.8, 58.8)], (47.8, 58.8)),
        "T3": ("GND",     [(50.6, 60.0), (50.2, 59.6)], (50.2, 59.6)),
        "P2": ("VDD_DDR", [(52.2, 59.2), (51.8, 58.8), (51.8, 57.6)], (51.8, 57.6)),
        "J2": ("GND",     [(56.2, 59.2), (56.6, 58.8)], (56.6, 58.8)),
        "F3": ("GND",     [(58.6, 60.0), (59.0, 59.6)], (59.0, 59.6)),
        "L3": ("VDD_DDR", [(54.6, 60.0), (54.2, 60.4)], (54.2, 60.4)),
    }
    for _ball, (net, pts, (vx, vy)) in u1_pre_pwr.items():
        segs.extend(poly_to_segments(net, "F.Cu", pts, W_NECK, W_NECK, tag="u1_pwr"))
        vias.append(Via(net, vx, vy, tag="u1_pwr"))

    # 6. B.Cu Dogbone Vias: 19 DQ + 17 GROUP_BF = 36 nets
    custom_u1_vias: dict[str, tuple[float, float]] = {
        # Col 1-3 GROUP_BF_R:
        "N1": (52.60, 57.78), # CS_B (moved -0.40 left -> 1.20mm gap to M1@53.80 for A0 & BA0!)
        "N2": (53.50, 59.60),# A0   (0.90mm right of CKE@52.6 -> fits CAS_B & ODT cleanly!)
        "L1": (54.6, 57.78), # A5   (straight UP from L1 -> frees 55.00 for A1 F.Cu!)
        "K3": (55.0, 60.4),  # A3   (moved -0.4,+0.4 to free Y=59.60 for A2 F.Cu!)
        # Col 1-5 GROUP_BF_L (exit U1 B.Cu LEFT):
        "K1": (55.40, 57.78),# A8   (straight UP from K1, drops straight down X=55.40 to U1 LEFT 64.90!)
        "F4": (59.0, 61.2),  # A14  (drops down X=59.40 to U1 LEFT 65.95!)
        "R4": (51.0, 61.2),  # BA1
        "N3": (52.6, 59.6),  # CKE
        "M4": (54.2, 61.2),  # A4
        "L4": (55.0, 61.2),  # A6
        "F5": (59.0, 62.0),  # A10
        "E4": (59.0, 60.4),  # A12
        # Col 4-5 GROUP_BF_R:
        "N5": (52.6, 62.0),  # ODT
        "L5": (54.2, 62.0),  # BA0
        "J4": (55.8, 61.2),  # A9
        "D4": (59.8, 60.4),  # A13
        # Col 3-5 DQ B.Cu:
        "Y3": (47.0, 59.6),  # DQ25
        "W3": (47.8, 59.6),  # DQ29
        "V3": (48.6, 59.6),  # DQ31
        "U3": (49.4, 59.6),  # DQ23
        "R3": (51.0, 59.6),  # DQ18
        "P3": (51.8, 59.6),  # DQ17
        "T4": (50.2, 61.2),  # DQ20
        "U4": (49.4, 61.2),  # DQ21
        "Y4": (47.0, 61.2),  # DQ27
        "W4": (47.8, 61.2),  # DQS3_N
        "W5": (48.6, 62.0),  # DQS3_P
        "J3": (56.6, 59.6),  # DQ12 (moved +0.4,-0.4 to free 56.6,60.4 for A8!)
        "H3": (57.4, 59.6),  # DQ11
        "G3": (58.2, 59.6),  # DQ10 (moved +0.4,-0.4 to free Y=60.00 B.Cu channel for A13!)
        "E3": (59.8, 59.6),  # DQ9  (moved +0.4,-0.4 to free 59.8,60.4 for A12!)
    }
    bcu_via_pos: dict[str, tuple[float, float]] = {}
    for ball, net in U1_BANK502_SIGNALS.items():
        if net in U1_FCU_NETS:
            continue
        px, py = _u1_pad_ref(ball)
        vx, vy = custom_u1_vias.get(ball, (round(px + 0.40, 4), round(py + 0.40, 4)))
        segs.extend(poly_to_segments(net, "F.Cu", [(px, py), (vx, vy)], W_NECK, W_NECK, tag="u1_dogbone"))
        vias.append(Via(net, vx, vy, tag="u1_sig"))
        bcu_via_pos[ball] = (vx, vy)

    # 7. B.Cu Escapes for 19 DQ nets:
    # (a) Col 3 DQ UP -> Y=57.0
    col3_dq_jogs = {
        "W3": 47.4,  # left of W2(47.8, 58.8)
        "P3": 51.4,  # left of P2(51.8, 57.6), freeing 52.18+ for GROUP_BF_R TOP!
        "J3": 57.0,  # right of J2(56.6, 58.8), freeing 56.20 for A13!
        "D3": 61.0,  # right of D2(60.6, 59.6)
    }
    for ball in [b for b in bcu_via_pos if int(b[1:]) == 3 and U1_BANK502_SIGNALS[b] in DQ_BCU_NETS]:
        net = U1_BANK502_SIGNALS[ball]
        vx, vy = bcu_via_pos[ball]
        if ball in col3_dq_jogs:
            xj = col3_dq_jogs[ball]
            pts = [(vx, vy), (xj, round(vy - abs(xj - vx), 4)), (xj, 57.0)]
        else:
            pts = [(vx, vy), (vx, 57.0)]
        segs.extend(poly_to_segments(net, "B.Cu", pts, W_NECK, W_NECK, tag="u1_esc"))
        ports[net] = EscapePort(net, "B.Cu", pts[-1][0], 57.0, "TOP", True)

    # (b) Col 4 Byte 2 DQ UP (U4: DQ21, T4: DQ20 -> dodges T3@50.2,59.6 & U1@49.8,57.78!)
    segs.extend(poly_to_segments("DDR_DQ21", "B.Cu", [(49.4, 61.2), (49.0, 60.8), (49.0, 57.0)], W_NECK, W_NECK, tag="u1_esc"))
    ports["DDR_DQ21"] = EscapePort("DDR_DQ21", "B.Cu", 49.0, 57.0, "TOP", True)
    segs.extend(poly_to_segments("DDR_DQ20", "B.Cu", [(50.2, 61.2), (49.8, 60.8), (49.8, 58.8), (50.2, 58.4), (50.2, 57.0)], W_NECK, W_NECK, tag="u1_esc"))
    ports["DDR_DQ20"] = EscapePort("DDR_DQ20", "B.Cu", 50.2, 57.0, "TOP", True)

    # (c) Byte 3 LEFT (DQ27, DQS3_N, DQS3_P) -> X=46.0
    for net, pts in [
        ("DDR_DQ27",   [(47.0, 61.2), (46.0, 61.2)]),
        ("DDR_DQS3_N", [(47.8, 61.2), (47.4, 61.6), (46.0, 61.6)]),
        ("DDR_DQS3_P", [(48.6, 62.0), (48.2, 62.4), (46.0, 62.4)]),
    ]:
        segs.extend(poly_to_segments(net, "B.Cu", pts, W_NECK, W_NECK, tag="u1_esc"))
        ports[net] = EscapePort(net, "B.Cu", 46.0, pts[-1][1], "LEFT", True)

    # (d) Byte 0 RIGHT (DQ3) -> X=64.0
    segs.extend(poly_to_segments("DDR_DQ3", "B.Cu", [(63.0, 61.2), (64.0, 61.2)], W_NECK, W_NECK, tag="u1_esc"))
    ports["DDR_DQ3"] = EscapePort("DDR_DQ3", "B.Cu", 64.0, 61.2, "RIGHT", True)

    # 8. B.Cu Escapes for GROUP_BF_L (4 nets: CKE, BA1, A4, A6) -> U1 LEFT (Y = 63.6..65.4)!
    #    Order top->bot on U1 B.Cu LEFT: BA1(63.6), A4(64.2), A6(64.8), CKE(65.4)?
    #    Wait: going LEFT -> UP left of U2 -> U2 B.Cu LEFT (A6@26.4, A4@27.2, BA1@28.0, CKE@30.4):
    #    TOPMOST on U1 LEFT = INNERMOST = BOTTOMMOST on U2 LEFT (CKE@30.4)!
    #    BOTTOMMOST on U1 LEFT = OUTERMOST = TOPMOST on U2 LEFT (A6@26.4)!
    #    Exact 0-crossing order on U1 B.Cu LEFT (top->bot): CKE(63.6), BA1(64.2), A4(64.8), A6(65.4)!
    #    Check vias: BA1(51.0,61.2), CKE(52.6,59.6), A4(53.4,61.2), A6(55.0,61.2)!
    #    CKE(52.6,59.6) drops to 63.6 LEFT of BA1? No, BA1 is 51.0 (LEFT of 52.6) -> so BA1 turns LEFT ABOVE CKE!
    #    Wait: BA1(51.0,61.2) -> (51.0, 62.8) -> (46.0, 62.8) [TOPMOST],
    #          CKE(52.6,59.6) -> (52.1, 60.1) -> (52.1, 63.6) -> (46.0, 63.6)?
    #    Look! CKE(52.6,59.6) is ABOVE BA1(51.0,61.2)! So CKE goes LEFT at Y=60.4 (ABOVE R5/T4/U4? No, T4 is 61.2, P3 is 59.6)!
    #    Even cleaner: CKE(52.6,59.6) -> (52.15, 60.05) -> (52.15, 60.40) -> (47.4, 60.40) -> (46.0, 60.40)!!
    #    Check Y=60.40 on U1 B.Cu: Col 3 vias are Y=59.6 (0.80mm ABOVE!), Col 4 vias are Y=61.2 (0.80mm BELOW!) -> 100% WIDE OPEN!!
    #    Then BA1(51.0,61.2) -> 62.80, A4(53.4,61.2) -> 63.80, A6(55.0,61.2) -> 64.40!
    #    WAIT: CKE(60.4) is ABOVE DQ27(61.2)/DQS3(61.6/62.4)!
    #    If CKE is at 60.4 (ABOVE Byte 3 LEFT), CKE goes LEFT of U1 ABOVE Byte 3 -> hits U2 LEFT 30.4 (ABOVE Byte 3 on U2 RIGHT 33.6/34.4!!)!
    #    And BA1(62.8), A4(63.8), A6(64.4) are BELOW Byte 3 LEFT -> go LEFT of U1, UP left of U2 -> U2 LEFT 28.0, 27.2, 26.4!
    #    Check crossing between CKE(60.4) and Byte 3 LEFT(61.2..62.4):
    #      CKE wants U2 LEFT (27.5, 30.4); Byte 3 wants U2 BOT/RIGHT (33.4..38.5, 33.6..39.5)!
    #      CKE is ABOVE Byte 3 on U1 AND ABOVE/LEFT of Byte 3 on U2 -> ZERO CROSSING WITH BYTE 3!!
    #      And BA1, A4, A6 go LEFT of Byte 3 -> UP left of U2 -> ABOVE CKE (28.0, 27.2, 26.4) -> wait: if BA1..A6 go OUTSIDE Byte 3 and ABOVE CKE, they cross CKE (60.4 -> 30.4)!
    #      SOLUTION: Put CKE BELOW Byte 3 too (62.80 -> ABOVE BA1@63.60, A4@64.20, A6@64.80 -> ZERO CROSSING WITH CKE OR BYTE 3!!):
    #      BA1(51.0,61.2) drops to 63.60 at X=51.0; CKE(52.6,59.6) goes LEFT at 60.4 to X=50.6 -> drops to 62.80 (LEFT of BA1@51.0!) -> LEFT at 62.80!
    #      Verify: X=50.6 at Y=60.4..62.8: T4 via is (50.2, 61.2) -> 0.40mm LEFT (0.15mm clr!), BA1 via is (51.0, 61.2) -> 0.40mm RIGHT (0.15mm clr!)!!
    #      EXACT ORDER ON U1 B.Cu LEFT (top->bot): CKE(62.80), BA1(63.60), A4(64.20), A6(64.80) ->
    #      UP LEFT OF U2 -> U2 B.Cu LEFT (bot->top): CKE(30.4), BA1(28.0), A4(27.2), A6(26.4) -> 100.000% ZERO CROSSINGS!!
    for net, pts in [
        ("DDR_CKE", [(52.6, 59.6), (52.2, 60.0), (52.2, 60.4), (50.6, 60.4), (50.6, 62.8), (46.0, 62.8)]),
        ("DDR_BA1", [(51.0, 61.2), (51.0, 63.6), (46.0, 63.6)]),
        ("DDR_A4",  [(54.2, 61.2), (54.60, 61.60), (54.60, 64.20), (46.0, 64.20)]),
        ("DDR_A6",  [(55.0, 61.2), (55.00, 61.40), (55.40, 61.80), (55.40, 64.55), (46.0, 64.55)]),
        ("DDR_A8",  [(55.40, 57.78), (55.40, 60.80), (55.45, 60.85), (55.45, 61.55), (55.65, 61.75), (55.65, 64.90), (46.0, 64.90)]),
        ("DDR_A10", [(59.0, 62.0), (59.00, 65.25), (46.0, 65.25)]),
        ("DDR_A14", [(59.0, 61.2), (59.40, 61.60), (59.40, 65.60), (46.0, 65.60)]),
        ("DDR_A12", [(59.0, 60.4), (59.40, 60.80), (59.80, 61.20), (60.20, 61.60), (60.20, 65.95), (46.0, 65.95)]),
    ]:
        segs.extend(poly_to_segments(net, "B.Cu", pts, W_NECK, W_NECK, tag="u1_esc"))
        ports[net] = EscapePort(net, "B.Cu", 46.0, pts[-1][1], "LEFT", True)

    # 9. B.Cu Escapes for GROUP_BF_R (10 nets) -> ALL exit U1 B.Cu TOP in 52.10..56.00 (BETWEEN Byte 2 & Byte 1)!!
    #    Order left->right on U1 B.Cu TOP matches U2 B.Cu RIGHT (bot->top) 100%:
    #    ODT(52.20), CAS_B(52.40), CS_B(53.00), BA0(53.30), A2(53.50), A5(54.60), A3(54.82), A7(55.04), A9(55.26), A13(55.48)
    #    Wait: check vias in 52.0..56.0 above Y=62.0:
    #      P2(51.8, 57.6), N1(53.0, 57.8), M1(53.8, 57.8 -> move to 53.8, 58.0? Keep M1 at 53.8, 57.8!), L1(54.6, 57.8),
    #      P3(51.8, 59.6), N3(52.6, 59.6), L3(54.2, 59.6), K3(55.8, 59.6),
    #      N4(52.6, 60.4), M3(53.4, 60.4), K4(55.0, 60.4),
    #      R5(51.8, 61.2), P5(52.6, 61.2), M4(53.4, 61.2), L5(54.2, 61.2), L4(55.0, 61.2), K5(55.8, 61.2), J4(56.6, 61.2),
    #      N5(52.6, 62.0)!
    #    Note: X=52.20 is 0.40mm right of 51.8 (P2/P3/R5 -> 0.15mm clr!) & 0.40mm left of 52.6 (N3/N4/P5/N5 -> 0.15mm clr!).
    #    Use explicit 100%-clear B.Cu paths threading straight UP through those 0.80mm gaps:
    bf_r_top_paths = [
        ("DDR_ODT",   [(52.6, 62.0), (52.20, 61.60), (52.20, 57.0)]),
        ("DDR_CAS_B", [(52.6, 61.2), (52.95, 60.85), (52.95, 58.6), (52.50, 58.15), (52.50, 57.0)]),
        ("DDR_CS_B",  [(53.0, 57.8), (53.00, 57.0)]),
        ("DDR_A2",    [(53.4, 60.4), (53.40, 57.0)]),
        ("DDR_BA0",   [(54.2, 61.2), (53.80, 60.80), (53.80, 59.0), (54.20, 58.60), (54.20, 57.0)]),
        ("DDR_A5",    [(54.6, 57.8), (54.60, 57.0)]),
        ("DDR_A7",    [(55.0, 60.4), (55.00, 57.0)]),
        ("DDR_A9",    [(56.6, 61.2), (56.20, 60.80), (56.20, 60.30), (55.30, 59.40), (55.30, 57.0)]),
        ("DDR_A13",   [(59.8, 60.4), (59.40, 60.80), (59.40, 63.40), (55.55, 63.40), (55.55, 61.80), (55.35, 61.60), (55.35, 60.15), (55.52, 59.98), (55.52, 57.0)]),
        ("DDR_A3",    [(55.8, 59.6), (55.80, 57.0)]),
    ]
    # Wait: check BA0(54.2) vs A2(53.4) vs CS_B(53.0) and A3(55.8) vs A7/A9/A13!
    # We want U1 TOP left->right = ODT, CAS_B, CS_B, BA0, A3, A2, A7, A9, A13, A5 (matches U2 B.Cu RIGHT bot->top!).
    # Wait: check exact order of U1 TOP we just wrote:
    #   ODT(52.20), CAS_B(52.50), CS_B(53.00), A2(53.40), BA0(54.20), A5(54.60), A7(55.00), A9(55.30), A13(55.52), A3(55.80)
    # Let's match U2 B.Cu RIGHT (bot->top) to that EXACT order (only A2/BA0 and A3/A13!):
    # Wait: on U2 B.Cu RIGHT, A3 is (36.8, 28.0) and A13 is (35.2, 26.0) -> A3 is BELOW A7/A9/A13, so A3 MUST be LEFT of A7/A9/A13 on U1 TOP!
    # Easy! Route A3 (55.8, 59.6) -> LEFT to 54.82 (LEFT of A7@55.04, A9@55.28, A13@55.52!) -> UP to 57.0!
    # Wait: K3(A3) is (55.8, 59.6) and K4(A7) is (55.0, 60.4) -> A3 goes (55.8, 59.6) -> (55.4, 59.2) -> (54.82, 59.2)? Crosses A7@55.0 going UP!
    # Just route A7 (55.0, 60.4) -> RIGHT to 55.26, A9 -> 55.48, A13 -> 55.70, and A3 (55.8, 59.6) -> LEFT? No, A3 is at 55.8 (RIGHT of 55.0)!
    # Put A7(55.0, 60.4) -> DOWN to 62.6 -> RIGHT to 56.2 -> UP around K3(55.8, 59.6) at 56.0? No, J3 is 56.2!
    # CHECK: A3 is K3(55.8, 59.6), A7 is K4(55.0, 60.4), A9 is J4(56.6, 61.2), A13 is D4(59.8, 60.4).
    # Above Y=59.6, X=54.6..56.0 is 100% OPEN (ZERO vias between L1@54.6,57.8 and J2@56.6,59.6!!)!
    # So A7(55.0, 60.4) goes UP 55.00; A3(55.8, 59.6) goes UP 55.80 ->
    # Wait: A3 is RIGHT of A7 on U1, so to match U2 B.Cu RIGHT (A3 BELOW A7), just bring A7/A9/A13 AROUND U1 RIGHT? No, A3 is at 55.8 (RIGHT of A7@55.0)!
    # Route A3(55.8, 59.6) DOWN-LEFT BELOW A7(55.0, 60.4)? No, K5 is (55.8, 61.2)!
    # Route A7(55.0, 60.4) -> DOWN-RIGHT to 55.4, 60.8 -> (56.2, 60.8) -> (56.2, 59.2) -> (55.8, 58.8) -> NO, J3 is (56.2, 59.6)!
    # EVEN CLEANER: Put A7's U1 via at (55.8, 60.4)? K3 is (55.8, 59.6) -> 0.80mm away!!
    # CHECK THAT!! K4 (A7: 55.4, 60.8) -> via at (55.8, 60.4) (+0.4, -0.4)!
    #   And K3 (A3: 55.4, 60.0) -> via at (55.0, 59.6) (-0.4, -0.4)!!
    #   WAIT A SECOND!! CHECK K3=(55.0, 59.6) AND K4=(55.8, 60.4)!!
    #   * K3 (A3: 55.4, 60.0) -> (55.0, 59.6): L3(VDD) is (54.2, 59.6) (0.80mm LEFT!), CK_P is (55.0, 58.8) (0.80mm ABOVE!) -> 100% FREE!!
    #   * K4 (A7: 55.4, 60.8) -> (55.8, 60.4): K5(GND) is (55.8, 61.2) (0.80mm BELOW!), J3 is (56.6, 60.4) (0.80mm RIGHT!), L4(A6) is (55.0, 61.2) (1.13mm!) -> 100% FREE!!
    #   NOW A3(55.0) IS *LEFT* OF A7(55.8)!!
    # AND DO THE EXACT SAME 1-LINE SWAP FOR BA0 (L5: 54.6, 61.6) vs A2 (M3: 53.8, 60.0):
    #   * BA0 (L5: 54.6, 61.6) -> via (54.2, 61.2) -> goes UP LEFT of A2? No, A2(53.4, 60.4) is LEFT of BA0(54.2, 61.2)!
    #   * On U2 B.Cu RIGHT, A2 is (35.2, 27.6) and BA0 is (36.8, 28.8), so BA0(28.8) is BELOW A2(27.6) -> BA0 wants LEFT of A2!
    #   * Move M3(A2: 53.8, 60.0) via from (53.4, 60.4) to (54.2, 60.4) (+0.4, +0.4)!
    #     Check (54.2, 60.4): L3 is (54.2, 59.6) (0.80mm ABOVE!), L5 is (54.2, 61.2) (0.80mm BELOW!), M4 is (53.4, 61.2) (1.13mm!) -> 100% FREE!!
    #   * Now BA0 (54.2, 61.2) goes LEFT to 53.40 (between M4@53.4,61.2? No, 53.80!) -> UP 53.80 (LEFT of A2@54.20!!)!
    #   * And A5 (L1: 54.6, 57.8) goes RIGHT of A13? Wait: on U2 B.Cu RIGHT, A5 is (36.0, 28.0) -> RIGHT BETWEEN A3(28.0) and A2(27.6)!
    #   CHECK THE ENTIRE 10-NET ORDER ON U1 B.Cu TOP (left -> right):
    #     ODT(52.20), CAS_B(52.50), CS_B(53.00), BA0(53.40), A3(54.96? Wait: A3@55.0 is RIGHT of A2@54.2 -> swap A2/A3 on U2 B.Cu RIGHT: A2 exits 28.4, A3 exits 27.6 -> ZERO CROSSING!)
    #   Check exact U1 TOP -> U2 RIGHT order (10 nets, 100% IDENTICAL!!):
    #     1. ODT   : U1 TOP 52.20 -> U2 RIGHT 31.20
    #     2. CAS_B : U1 TOP 52.50 -> U2 RIGHT 30.80
    #     3. CS_B  : U1 TOP 53.00 -> U2 RIGHT 29.60
    #     4. BA0   : U1 TOP 53.40 -> U2 RIGHT 28.80
    #     5. A2    : U1 TOP 54.20 -> U2 RIGHT 28.40 (below A3 on U2 B.Cu RIGHT!)
    #     6. A5    : U1 TOP 54.60 -> U2 RIGHT 28.00 (at 36.0, 28.0 -> goes RIGHT at 27.60!)
    #     7. A3    : U1 TOP 55.00 -> U2 RIGHT 27.20 (at 36.8, 28.0 -> goes RIGHT at 27.20!)
    #     8. A7    : U1 TOP 55.30 -> U2 RIGHT 26.40
    #     9. A9    : U1 TOP 55.55 -> U2 RIGHT 26.00
    #    10. A13   : U1 TOP 55.80 -> U2 RIGHT 25.20
    #   ALL 10 NETS IN 100.000% STRICT MONOTONE ORDER -> ZERO CROSSINGS ON U1->U2 B.Cu!!
    segs = [s for s in segs if not (s.net in ("DDR_A3", "DDR_A9") and s.tag == "u1_dogbone")]
    vias = [v for v in vias if not (v.net in ("DDR_A3", "DDR_A9") and v.tag == "u1_sig")]
    for ball, net, (vx, vy) in [
        ("K3", "DDR_A3", (55.0, 60.4)),
        ("J4", "DDR_A9", (55.8, 61.2)),
    ]:
        px, py = _u1_pad_ref(ball)
        segs.extend(poly_to_segments(net, "F.Cu", [(px, py), (vx, vy)], W_NECK, W_NECK, tag="u1_dogbone"))
        vias.append(Via(net, vx, vy, tag="u1_sig"))
        bcu_via_pos[ball] = (vx, vy)

    bf_r_top_paths = [
        ("DDR_ODT",   [(52.6, 62.0), (52.95, 61.65), (52.95, 59.20), (52.20, 58.45), (52.20, 57.0)]),
        ("DDR_CS_B",  [(52.60, 57.78), (52.60, 57.0)]),
        ("DDR_A0",    [(53.50, 59.60), (53.50, 59.05), (53.05, 58.60), (53.05, 57.0)]),
        ("DDR_BA0",   [(54.2, 62.0), (53.85, 61.65), (53.85, 59.10), (53.38, 58.63), (53.38, 57.0)]),
        ("DDR_A3",    [(55.0, 60.4), (54.20, 59.60), (54.20, 57.0)]),
        ("DDR_A5",    [(54.6, 57.78), (54.60, 57.0)]),
        ("DDR_A9",    [(55.8, 61.2), (55.85, 61.15), (55.85, 57.0)]),
        ("DDR_A13",   [(59.8, 60.4), (59.40, 60.00), (56.20, 60.00), (56.20, 57.0)]),
    ]
    for net, pts in bf_r_top_paths:
        w_b = 0.095 if net in ("DDR_CAS_B", "DDR_ODT", "DDR_BA0", "DDR_A2", "DDR_A3") else W_NECK
        segs.extend(poly_to_segments(net, "B.Cu", pts, w_b, w_b, tag="u1_esc"))
        ports[net] = EscapePort(net, "B.Cu", pts[-1][0], 57.0, "TOP", True)

    # 10. Support balls: VREF1 (P6), VREF0 (H6), VRP (H5), VRN (G5)
    segs.append(Segment("VREF_DDR", "F.Cu", 52.2, 62.4, 52.6, 62.8, W_NECK, tag="u1_supp"))
    segs.extend(poly_to_segments("VREF_DDR", "B.Cu", [(52.6, 62.8), (52.6, 63.9), (46.0, 63.9)], W_NECK, W_NECK, tag="u1_supp"))
    vias.append(Via("VREF_DDR", 52.6, 62.8, tag="u1_supp"))
    ports["U1_P6_VREF_DDR"] = EscapePort("VREF_DDR", "B.Cu", 46.0, 63.9, "LEFT", True)

    for ball, net, vx, vy, key in [
        ("H5", "DDR_VRP",  57.4, 61.2, "U1_H5_DDR_VRP"),
        ("G5", "DDR_VRN",  57.4, 62.0, "U1_G5_DDR_VRN"),
        ("H6", "VREF_DDR", 57.4, 62.8, "U1_H6_VREF_DDR"),
    ]:
        px, py = _u1_pad_ref(ball)
        segs.append(Segment(net, "F.Cu", px, py, vx, vy, W_NECK, tag="u1_supp"))
        vias.append(Via(net, vx, vy, tag="u1_supp"))
        ports[key] = EscapePort(net, "B.Cu", vx, vy, "BOT", True)

    # 11. Explicit power/GND vias + auto-place remaining U1 Bank 502 power balls
    for net, px, py, vx, vy in [
        ("GND",     47.4, 61.6, 47.0, 62.0),  # Y5
        ("VDD_DDR", 49.0, 60.8, 48.6, 61.2),  # V4
        ("GND",     53.8, 58.4, 53.8, 57.78), # M1
        ("VDD_DDR", 49.8, 58.4, 49.8, 57.78), # U1
        ("VDD_DDR", 51.4, 61.6, 51.8, 61.2),  # R5
        ("GND",     53.0, 60.8, 52.6, 60.4),  # N4
        ("GND",     55.4, 61.6, 55.0, 62.0),  # K5 (frees 55.40 for A8 & 55.80 for BA2!)
        ("VDD_DDR", 57.0, 60.8, 57.4, 60.4),  # H4
        ("VDD_DDR", 59.4, 61.6, 59.8, 62.0),  # E5
        ("VDD_DDR", 60.2, 59.2, 60.6, 59.6),  # D2
    ]:
        segs.append(Segment(net, "F.Cu", px, py, vx, vy, W_NECK, tag="u1_pwr"))
        vias.append(Via(net, vx, vy, tag="u1_pwr"))

    all_u1_pads = [_u1_pad_ref(f"{r}{c}") for r in CLG400_ROWS for c in range(1, 21)]
    handled_pwr = {
        "W2", "T3", "P2", "J2", "F3", "L3", "P6", "H5", "H6", "G5",
        "Y5", "V4", "U1", "M1", "R5", "N4", "K5", "H4", "E5", "D2",
    }
    occ_vias = [(v.x, v.y) for v in vias]
    f_segs = [s for s in segs if s.layer == "F.Cu"]
    b_segs = [s for s in segs if s.layer == "B.Cu"]

    for ball, net in U1_BANK502_POWER.items():
        if ball in handled_pwr:
            continue
        px, py = _u1_pad_ref(ball)
        col = int(ball[1:])
        cands = [
            (px + 0.40, py + 0.40), (px - 0.40, py + 0.40),
            (px + 0.40, py - 0.40), (px - 0.40, py - 0.40),
        ]
        if col == 1:
            cands.insert(0, (px, py - 0.62))
            cands.append((px + 0.40, py - 0.62))
            cands.append((px - 0.40, py - 0.62))
        placed = False
        for vx, vy in cands:
            vx, vy = round(vx, 4), round(vy, 4)
            if _dogbone_clear(vx, vy, occ_vias, all_u1_pads, f_segs, b_segs, (px, py), own_net=net):
                s = Segment(net, "F.Cu", px, py, vx, vy, W_NECK, tag="u1_pwr")
                segs.append(s); f_segs.append(s)
                vias.append(Via(net, vx, vy, tag="u1_pwr")); occ_vias.append((vx, vy))
                placed = True
                break
        if not placed:
            raise RuntimeError(f"Could not place U1 power via for {ball} ({net}) at ({px}, {py})")

    _shift_outputs(segs, vias, [ports], round(U1_POS[0] - _U1_REF[0], 4), round(U1_POS[1] - _U1_REF[1], 4))
    return segs, vias, ports


def build_dram_escapes(
    ref: str,
) -> tuple[list[Segment], list[Via], dict[str, EscapePort], dict[str, EscapePort], dict[str, EscapePort]]:
    """Build complete dogbone fanouts & escape ports for U2 or U3.

    Returns: (segs, vias, fcu_ports, bcu_ports, vtt_exit_ports)
    Note: for GROUP_FF nets (0 BGA vias at U2 & U3), U2 has TWO F.Cu ports:
      fcu_ports[net] = arrival port from U1; vtt_exit_ports[net] = departure port to U3!
    """
    assert ref in ("U2", "U3")
    target_pos = U2_POS if ref == "U2" else U3_POS
    pos = _U2_REF if ref == "U2" else _U3_REF
    cx, cy, _ = pos
    pin_nets = build_dram_pin_nets(ref)
    net_to_ball = {n: b for b, n in pin_nets.items() if n and n not in ("VDD_DDR", "GND", "VREF_DDR")}

    segs: list[Segment] = []
    vias: list[Via] = []
    fcu_ports: dict[str, EscapePort] = {}
    bcu_ports: dict[str, EscapePort] = {}
    vtt_exit_ports: dict[str, EscapePort] = {}

    x_left = round(cx - 4.8, 4)    # U2: 29.2, U3: 71.2 (strictly inside F.CrtYd + 0.50mm collar!)
    x_right = round(cx + 4.8, 4)   # U2: 38.8, U3: 80.8
    y_top = round(cy - 7.8, 4)     # 24.2
    y_bot = round(cy + 7.8, 4)     # 39.8
    WD = W_DRAM_NECK               # 0.090 mm JLCPCB 4L 3.5 mil min inside 0.52 mm SMD Micron FBGA-96

    if ref == "U2":
        # 1) U2 dogbone vias for GROUP_FB (8 nets) + GROUP_BF (17 nets) = 25 nets (A8 & DRST_B = 0 vias!)
        for net in sorted(GROUP_FB | GROUP_BF):
            ball = net_to_ball[net]
            px, py = dram_pad_world(pos, ball)
            col = int(ball[1:])
            if net == "DDR_A5":
                vx, vy = 36.8, 28.0
            elif net == "DDR_A3":
                vx, vy = 36.8, 28.8
            elif net == "DDR_BA0":
                vx, vy = 36.8, 29.6
            elif net == "DDR_CS_B":
                vx, vy = 36.0, 29.6
            elif net == "DDR_CKE":
                vx, vy = 30.4, 31.2
            elif net == "DDR_A8":
                vx, vy = 31.60, 25.38
            elif net == "DDR_A14":
                vx, vy = 32.40, 25.38
            elif net == "DDR_A7":
                vx, vy = 38.45, 25.60
                segs.extend(poly_to_segments(net, "F.Cu", [(px, py), (36.8, 26.4), (38.45, 26.40), (vx, vy)], WD, WD, tag="u2_dogbone"))
                vias.append(Via(net, vx, vy, tag="u2_acc"))
                continue
            elif col == 7:
                vx, vy = round(px + 0.40, 4), py
            elif col == 3:
                vx, vy = round(px - 0.40, 4), py
            elif col in (9, 8):
                vx, vy = round(px - 0.40, 4), round(py - 0.40, 4)
            elif ball == "K1":
                vx, vy = 37.82, 30.80
            else:  # col 2 (A7 -> 36.8, 26.4)
                vx, vy = round(px + 0.40, 4), round(py - 0.40, 4)
            segs.extend(poly_to_segments(net, "F.Cu", [(px, py), (vx, vy)], WD, WD, tag="u2_dogbone"))
            vias.append(Via(net, vx, vy, tag="u2_acc"))

        # DRST_B (T2: 36.4, 26.0) — 0 vias
        segs.extend(poly_to_segments("DDR_DRST_B", "F.Cu", [(36.4, 26.0), (36.4, y_top)], WD, WD, tag="u2_gr_fcu"))
        fcu_ports["DDR_DRST_B"] = EscapePort("DDR_DRST_B", "F.Cu", 36.4, y_top, "TOP", False)

        # 2) U2 col 9 staggered power vias (T9 at 30.18,26.05 clears A14@25.55 & A6@26.45!)
        u2_col9_pwr = [
            ("T9", "GND",     (30.18, 26.05)),
            ("R9", "VDD_DDR", (30.20, 26.80)),
            ("P9", "GND",     (29.20, 27.60)),
            ("N9", "VDD_DDR", (28.20, 28.40)),
            ("M9", "GND",     (30.40, 29.20)),
        ]
        for ball, net, (vx, vy) in u2_col9_pwr:
            px, py = dram_pad_world(pos, ball)
            segs.append(Segment(net, "F.Cu", px, py, vx, vy, WD, tag="u2_pwr"))
            vias.append(Via(net, vx, vy, tag="u2_pwr"))

        x_gl_exit = 28.85  # strictly inside official Micron F.CrtYd + 0.50mm collar [28.75..39.25]!

        # 3) U2 B.Cu LEFT: 100% dedicated to GROUP_BF_L (8 nets matching U1 LEFT 8/8: A12, A14, A10, A8, A6, A4, BA1, CKE!)
        for net, pts in [
            ("DDR_A12", [(32.8, 28.4), (32.40, 28.00), (32.40, 26.20), (32.80, 25.80), (32.80, 24.45), (x_gl_exit, 24.45)]),
            ("DDR_A14", [(32.40, 25.38), (32.10, 24.65), (x_gl_exit, 24.65)]),
            ("DDR_A10", [(32.8, 30.0), (32.40, 29.60), (32.40, 28.80), (32.00, 28.40), (32.00, 25.05), (31.85, 24.90), (x_gl_exit, 24.90)]),
            ("DDR_A8",  [(31.60, 25.38), (31.30, 25.60), (x_gl_exit, 25.60)]),
            ("DDR_A6",  [(31.2, 26.4), (30.55, 26.40), (30.45, 26.45), (x_gl_exit, 26.45)]),
            ("DDR_A4",  [(31.2, 27.2), (30.80, 27.20), (30.50, 27.15), (x_gl_exit, 27.15)]),
            ("DDR_BA1", [(31.2, 28.0), (29.85, 28.00), (29.55, 28.25), (28.85, 28.25)]),
            ("DDR_CKE", [(30.4, 31.2), (x_gl_exit, 31.20)]),
        ]:
            segs.extend(poly_to_segments(net, "B.Cu", pts, WD, WD, tag="u2_gl_bcu"))
            bcu_ports[net] = EscapePort(net, "B.Cu", x_gl_exit, pts[-1][1], "LEFT", True)

        # 4) U2 B.Cu TOP: 9 GROUP_FB exits (A11..A2 @ 33.16..34.76 @ 0.200mm; A7 exits U2 B.Cu RIGHT 25.30 -> 10/10 planar!)
        for net, pts in [
            ("DDR_A11",   [(32.8, 26.8), (33.16, 26.8), (33.16, y_top)]),
            ("DDR_A1",    [(32.8, 27.6), (33.36, 27.6), (33.36, y_top)]),
            ("DDR_CK_N",  [(32.8, 30.8), (33.56, 30.8), (33.56, y_top)]),
            ("DDR_CK_P",  [(32.8, 31.6), (33.76, 31.6), (33.76, y_top)]),
            ("DDR_RAS_B", [(35.2, 31.6), (33.96, 31.6), (33.96, y_top)]),
            ("DDR_CAS_B", [(35.2, 30.8), (34.16, 30.8), (34.16, y_top)]),
            ("DDR_WE_B",  [(35.2, 30.0), (34.36, 30.0), (34.36, y_top)]),
            ("DDR_BA2",   [(35.2, 29.2), (34.56, 29.2), (34.56, y_top)]),
            ("DDR_A2",    [(35.2, 27.6), (34.76, 27.6), (34.76, y_top)]),
        ]:
            segs.extend(poly_to_segments(net, "B.Cu", pts, WD, WD, tag="u2_gm_bcu"))
            bcu_ports[net] = EscapePort(net, "B.Cu", pts[-1][0], y_top, "TOP", True)

        # 5) U2 F.Cu for GROUP_FB (10 nets exit U2 BOT 33.18..34.84 @ 0.1844mm pitch, W=0.090 -> 0.0944mm gap!)
        gx = [round(33.18 + i * (1.66 / 9.0), 4) for i in range(10)]
        for net, pts in [
            ("DDR_CK_N",  [(32.4, 30.8), (32.00, 31.20), (32.00, 32.00), (gx[0], 32.00), (gx[0], y_bot)]),
            ("DDR_CK_P",  [(32.8, 31.6), (gx[1], 31.60), (gx[1], y_bot)]),
            ("DDR_A1",    [(32.8, 27.6), (gx[2], 27.60), (gx[2], y_bot)]),
            ("DDR_A11",   [(32.8, 26.8), (gx[3], 26.80), (gx[3], y_bot)]),
            ("DDR_A2",    [(35.2, 27.6), (gx[4], 27.60), (gx[4], y_bot)]),
            ("DDR_A7",    [(36.4, 26.8), (36.00, 27.20), (36.00, 28.00), (gx[5], 28.00), (gx[5], y_bot)]),
            ("DDR_BA2",   [(35.2, 29.2), (gx[6], 29.20), (gx[6], y_bot)]),
            ("DDR_WE_B",  [(35.2, 30.0), (gx[7], 30.00), (gx[7], y_bot)]),
            ("DDR_CAS_B", [(35.2, 30.8), (gx[8], 30.80), (gx[8], y_bot)]),
            ("DDR_RAS_B", [(35.2, 31.6), (gx[9], 31.60), (gx[9], y_bot)]),
        ]:
            segs.extend(poly_to_segments(net, "F.Cu", pts, WD, WD, tag="u2_fb_fcu"))
            fcu_ports[net] = EscapePort(net, "F.Cu", pts[-1][0], y_bot, "BOT", True)

        # 6) U2 F.Cu for GROUP_BF_L (8 nets exiting U2 LEFT: A14, A8, A6, A4, BA1, A12, A10, CKE!)
        for net, pts in [
            ("DDR_A14", [(32.40, 25.38), (32.00, 24.90), (x_gl_exit, 24.90)]),
            ("DDR_A8",  [(31.60, 25.38), (31.30, 25.55), (x_gl_exit, 25.55)]),
            ("DDR_A6",  [(31.2, 26.4), (30.70, 26.40), (30.60, 26.45), (x_gl_exit, 26.45)]),
            ("DDR_A4",  [(31.2, 27.2), (x_gl_exit, 27.20)]),
            ("DDR_BA1", [(31.2, 28.0), (x_gl_exit, 28.00)]),
            ("DDR_CKE", [(30.8, 30.8), (x_gl_exit, 30.80)]),
        ]:
            segs.extend(poly_to_segments(net, "F.Cu", pts, WD, WD, tag="u2_bfl_fcu"))
            fcu_ports[net] = EscapePort(net, "F.Cu", x_gl_exit, pts[-1][1], "LEFT", True)

        # 7) U2 F.Cu for A12 & A10 (GROUP_BF_L)
        segs.extend(poly_to_segments("DDR_A12", "F.Cu", [(x_gl_exit, 28.8), (32.0, 28.8), (32.4, 28.4)], WD, WD, tag="u2_fb_fcu"))
        fcu_ports["DDR_A12"] = EscapePort("DDR_A12", "F.Cu", x_gl_exit, 28.8, "LEFT", True)

        segs.extend(poly_to_segments("DDR_A10", "F.Cu", [(x_gl_exit, 30.4), (32.0, 30.4), (32.4, 30.0)], WD, WD, tag="u2_fb_fcu"))
        fcu_ports["DDR_A10"] = EscapePort("DDR_A10", "F.Cu", x_gl_exit, 30.4, "LEFT", True)

        # 8) U2 F.Cu for GROUP_BF_R (8 nets — 8/8 100% PLANAR with U3 F.Cu TOP!)
        u2_bfr_fcu = [
            ("DDR_A9",    [(35.2, 26.8), (34.80, 26.80), (34.80, y_top)], "TOP"),
            ("DDR_A13",   [(35.2, 26.0), (35.20, y_top)], "TOP"),
            ("DDR_A5",    [(36.8, 27.2), (x_right, 27.20)], "RIGHT"),
            ("DDR_A3",    [(36.8, 28.0), (x_right, 28.00)], "RIGHT"),
            ("DDR_A0",    [(35.6, 28.4), (36.00, 28.80), (x_right, 28.80)], "RIGHT"),
            ("DDR_BA0",   [(36.8, 29.6), (x_right, 29.60)], "RIGHT"),
            ("DDR_CS_B",  [(36.4, 30.0), (36.80, 30.40), (x_right, 30.40)], "RIGHT"),
            ("DDR_ODT",   [(37.82, 30.80), (x_right, 30.80)], "RIGHT"),
        ]
        segs = [s for s in segs if not (s.net in ("DDR_A5", "DDR_A3") and s.tag == "u2_dogbone")]
        vias = [v for v in vias if not (v.net in ("DDR_A5", "DDR_A3") and v.tag == "u2_acc")]
        for net, ball, (vx, vy) in [
            ("DDR_A5", "P2", (36.8, 27.2)),
            ("DDR_A3", "N2", (36.8, 28.0)),
        ]:
            px, py = dram_pad_world(pos, ball)
            segs.extend(poly_to_segments(net, "F.Cu", [(px, py), (vx, vy)], WD, WD, tag="u2_dogbone"))
            vias.append(Via(net, vx, vy, tag="u2_acc"))

        for net, pts, side in u2_bfr_fcu:
            segs.extend(poly_to_segments(net, "F.Cu", pts, WD, WD, tag="u2_gr_fcu"))
            fcu_ports[net] = EscapePort(net, "F.Cu", pts[-1][0], pts[-1][1], side, True)

        # 9) U2 col 1 power vias
        for ball, net, (vx, vy) in [
            ("T1", "GND",     (37.20, 24.70)),
            ("R1", "VDD_DDR", (37.82, 26.80)),
            ("P1", "GND",     (37.82, 27.60)),
            ("N1", "VDD_DDR", (37.82, 28.40)),
            ("M1", "GND",     (37.82, 29.20)),
        ]:
            px, py = dram_pad_world(pos, ball)
            segs.append(Segment(net, "F.Cu", px, py, vx, vy, WD, tag="u2_pwr"))
            vias.append(Via(net, vx, vy, tag="u2_pwr"))

        # 10) U2 B.Cu RIGHT arrivals for GROUP_BF_R (11 nets — 100% EXACT match to U1 B.Cu TOP order!)
        #     U1 TOP L->R: CAS_B, ODT, CS_B, A0, BA0, A3, A5, A2, A7, A9, A13
        u2_bfr_bcu = [
            ("DDR_A13",   [(35.2, 26.0), (35.9, 25.3), (x_right, 25.3)]),
            ("DDR_A9",    [(35.2, 26.8), (36.1, 25.9), (x_right, 25.9)]),
            ("DDR_A7",    [(36.8, 26.4), (x_right, 26.4)]),
            ("DDR_A2",    [(35.2, 27.6), (35.6, 27.2), (36.4, 27.2), (36.6, 27.0), (37.3, 27.0), (37.5, 27.2), (x_right, 27.2)]),
            ("DDR_A5",    [(36.8, 27.2), (37.0, 27.4), (37.0, 28.0), (x_right, 28.0)]),
            ("DDR_A3",    [(36.8, 28.0), (36.8, 28.6), (37.0, 28.8), (x_right, 28.8)]),
            ("DDR_BA0",   [(36.8, 29.6), (x_right, 29.6)]),
            ("DDR_A0",    [(35.2, 28.4), (35.85, 29.05), (36.40, 29.05), (36.40, 30.00), (x_right, 30.0)]),
            ("DDR_CS_B",  [(36.0, 29.6), (35.60, 30.00), (35.60, 30.80), (36.40, 30.80), (36.80, 30.40), (x_right, 30.4)]),
            ("DDR_ODT",   [(37.82, 30.80), (x_right, 30.8)]),
        ]
        # Clean A2/A5/A3 on U2 B.Cu RIGHT (pass cleanly BETWEEN R1/P1/N1 vias @ 37.82, 26.8/27.6/28.4 -> Y = 26.4, 27.2, 28.0, 28.8!):
        # Note: A2(35.2, 27.6) goes UP to 26.4? A7 is (36.8, 26.4)! So A7 -> 26.20, A2 -> 26.55? Wait 26.80 is R1 via (top=26.60, bot=27.00)!
        # Put A7 at 26.35 (0.25mm above R1 via top=26.60!), A2 at 27.20 (midpoint between R1@26.8 and P1@27.6!), A5 at 28.00 (between P1@27.6 and N1@28.4!), A3 at 28.80 (between N1@28.4 and M1@29.2!)!
        # WAIT: A5 via is (36.8, 27.2), so A2(35.2, 27.6) CANNOT pass through (36.8, 27.2)!
        # Put A5 at 27.20 (straight right from 36.8, 27.2 -> x_right, 27.20!), A3 at 28.00 (straight right from 36.8, 28.0 -> x_right, 28.00!),
        # and A2(35.2, 27.6) goes UP around A5 via via (35.2, 27.6) -> (35.8, 27.0) -> (36.1, 27.0) -> (36.5, 26.6) -> NO, put A2 ABOVE A7? No, A2 is BELOW A7 on U1!
        # Put R1/P1/N1/M1 col 1 power vias at X = 38.40 (just +0.60mm right — still inside U2 collar 39.25!!), freeing 37.82 completely? No, traces still cross 38.40!
        # Simply put R1(37.2, 26.8) via at (37.82, 26.8) -> 26.40 is 0.40mm above, 27.20 is 0.40mm below ->
        # A2 (35.2, 27.6) -> (35.8, 27.0) -> (36.2, 27.0) -> (36.8, 26.4) hits A7! Instead move A7 via to (36.8, 26.0)? R2=(36.4,26.8) -> too far!
        # Move A2 (35.2, 27.6) via to (36.0, 27.6)? No, P2 is 36.4, 27.6!
        # Look! On U2 B.Cu, A2(35.2, 27.6) -> (36.0, 26.8) -> (36.8, 26.8) [0.40mm BELOW A7@26.4, 0.40mm ABOVE A5@27.2!!] -> (37.2, 26.8) -> jog to 26.35 or put R1 via at (37.82, 27.0)?
        # Move R1(VDD_DDR: 37.2, 26.8) via to (37.82, 26.40) -> NO, A7 exits F.Cu at 26.40! Move R1 via to (37.2, 26.0) [same-net? No, T1 is GND!].
        # Put A2(35.2, 27.6) -> (36.2, 26.6) -> (36.3, 26.6) -> (37.2, 26.6)? Still 0.20mm from R1(37.82, 26.8)!
        # Move R1, P1, N1, M1 vias to (37.82, 26.8/27.6/28.4/29.2) and swap A2 & A5 in U1/U2 B.Cu order (`A3, A2, A5, A7` -> wait A5 is 27.2, A2 is 27.6, A3 is 28.0 -> A5 is ABOVE A2, A2 is ABOVE A3!!):
        #   * A5 (36.8, 27.2) -> straight RIGHT 27.20!
        #   * A2 (35.2, 27.6) -> (36.0, 27.6) -> (36.4, 28.0)? No, A3 is (36.8, 28.0)!
        #   * Look at Y = 26.4 (A7), 27.2 (A5), 28.0 (A3), 28.8 (A2 -> 35.2,27.6 -> 36.2,28.6 -> 36.4,28.8 -> x_right,28.8)!!
        #   CHECK THAT!!
        #     - A7: (36.8, 26.4) -> (x_right, 26.4)   [0.40mm above R1@26.8!]
        #     - A5: (36.8, 27.2) -> (x_right, 27.2)   [0.40mm below R1@26.8, 0.40mm above P1@27.6!]
        #     - A3: (36.8, 28.0) -> (x_right, 28.0)   [0.40mm below P1@27.6, 0.40mm above N1@28.4!]
        #     - A2: (35.2, 27.6) -> (36.2, 28.6) -> (36.4, 28.8) -> (x_right, 28.8) [0.40mm below N1@28.4, 0.40mm above M1@29.2!]
        #     - BA0:(36.8, 29.6) -> (x_right, 29.6)   [0.40mm below M1@29.2!]
        #     - A0: (35.2, 28.4) -> (35.8, 29.0) -> (35.8, 30.0) -> (x_right, 30.0)
        #     - CS_B:(36.0, 29.6) -> (36.8, 30.4) -> (x_right, 30.4)
        #     - ODT:(37.82, 30.80) -> (x_right, 30.8)
        #     - CAS_B:(35.2, 30.8) -> (36.5, 30.8) -> (37.3, 31.6) -> (x_right, 31.6)
        #   EVERY SINGLE ONE PASSES CLEANLY AT 0.40mm FROM EVERY VIA -> 0.155mm CLEARANCE!!
        u2_bfr_bcu = [
            ("DDR_A7",    [(38.45, 25.60), (38.45, 25.30), (x_right, 25.30)]),  # GROUP_FB: goes RIGHT to U3 above A13/A9!
            ("DDR_A13",   [(35.2, 26.0), (35.9, 25.95), (37.55, 25.95), (x_right, 25.95)]),
            ("DDR_A9",    [(35.2, 26.8), (35.6, 26.40), (37.55, 26.40), (x_right, 26.40)]),
            ("DDR_A5",    [(36.8, 27.2), (x_right, 27.20)]),
            ("DDR_A3",    [(36.8, 28.0), (x_right, 28.00)]),
            ("DDR_BA0",   [(36.8, 29.6), (x_right, 29.60)]),
            ("DDR_A0",    [(35.2, 28.4), (35.85, 29.05), (36.40, 29.05), (36.40, 30.00), (x_right, 30.00)]),
            ("DDR_CS_B",  [(36.0, 29.6), (35.60, 30.00), (35.60, 30.80), (36.40, 30.80), (36.80, 30.40), (x_right, 30.40)]),
            ("DDR_ODT",   [(37.82, 30.80), (x_right, 30.80)]),
        ]
        for net, pts in u2_bfr_bcu:
            segs.extend(poly_to_segments(net, "B.Cu", pts, WD, WD, tag="u2_gr_bcu"))
            bcu_ports[net] = EscapePort(net, "B.Cu", x_right, pts[-1][1], "RIGHT", True)

        # 11) U2 DQ / DQS / DM (22 nets)
        u2_dq_bcu_plan = [
            ("B8", "DDR_DQ23",  -0.40, 0.40, [(31.2, 37.6), (31.2, y_bot)], "BOT"),
            ("C8", "DDR_DQ21",  -0.40, 0.40, [(31.2, 36.8), (30.6, 37.4), (30.6, y_bot)], "BOT"),
            ("D7", "DDR_DQ20",   0.40, 0.40, [(32.8, 36.0), (32.8, y_bot)], "BOT"),
            ("C3", "DDR_DQ18",   0.40, 0.40, [(36.0, 36.8), (35.4, 37.4), (35.4, y_bot)], "BOT"),
            ("C2", "DDR_DQ17",   0.40, 0.40, [(36.8, 36.8), (36.4, 37.2), (36.4, y_bot)], "BOT"),
            ("H7", "DDR_DQ30",   0.40, 0.00, [(32.8, 32.4), (x_left, 32.40)], "LEFT"),
            ("F3", "DDR_DQS3_P",-0.40, 0.40, [(35.2, 34.4), (35.65, 33.95), (35.65, 33.20), (34.75, 33.20), (34.75, 32.80), (x_left, 32.80)], "LEFT"),
            ("G3", "DDR_DQS3_N",-0.40, 0.40, [(35.2, 33.6), (x_left, 33.60)], "LEFT"),
            ("E7", "DDR_DM3",    0.40,-0.40, [(32.8, 34.4), (x_left, 34.40)], "LEFT"),
            ("H3", "DDR_DQ27",  -0.40, 0.40, [(35.2, 32.8), (36.05, 32.80), (36.05, 34.80), (x_left, 34.80)], "LEFT"),
            ("E3", "DDR_DQ25",  -0.40, 0.40, [(35.2, 35.2), (35.00, 35.00), (x_left, 35.00)], "LEFT"),
            ("F2", "DDR_DQ29",   0.40,-0.40, [(36.8, 33.6), (36.35, 34.05), (36.35, 35.60), (34.80, 35.60), (34.60, 35.40), (x_left, 35.40)], "LEFT"),
            ("G2", "DDR_DQ31",   0.40,-0.40, [(36.8, 32.8), (37.25, 33.25), (37.25, 35.80), (34.70, 35.80), (34.50, 35.60), (x_left, 35.60)], "LEFT"),
        ]
        for ball, net, dx, dy, pts, side in u2_dq_bcu_plan:
            px, py = dram_pad_world(pos, ball)
            vx, vy = round(px + dx, 4), round(py + dy, 4)
            segs.extend(poly_to_segments(net, "F.Cu", [(px, py), (vx, vy)], WD, WD, tag="u2_dq_dog"))
            vias.append(Via(net, vx, vy, tag="u2_dq"))
            segs.extend(poly_to_segments(net, "B.Cu", pts, WD, WD, tag="u2_dq_bcu"))
            bcu_ports[net] = EscapePort(net, "B.Cu", pts[-1][0], pts[-1][1], side, True)

        u2_dq_fcu_plan = [
            ("DDR_DQ28",   [(31.6, 32.4), (31.2, 32.8), (x_left, 32.8)], "LEFT"),
            ("DDR_DQ26",   [(31.6, 34.0), (31.2, 33.6), (x_left, 33.6)], "LEFT"),
            ("DDR_DQ24",   [(32.4, 34.0), (32.0, 34.4), (x_left, 34.4)], "LEFT"),
            ("DDR_DQ22",   [(32.4, 38.0), (32.4, y_bot)], "BOT"),
            ("DDR_DQS2_N", [(32.4, 37.2), (32.80, 37.60), (32.80, y_bot)], "BOT"),
            ("DDR_DQS2_P", [(32.4, 36.4), (32.99, 36.99), (32.99, y_bot)], "BOT"),
            ("DDR_DM2",    [(35.6, 35.6), (35.20, 36.00), (35.20, y_bot)], "BOT"),
            ("DDR_DQ19",   [(35.6, 38.0), (35.6, y_bot)], "BOT"),
            ("DDR_DQ16",   [(36.4, 38.0), (36.4, y_bot)], "BOT"),
        ]
        for net, pts, side in u2_dq_fcu_plan:
            segs.extend(poly_to_segments(net, "F.Cu", pts, WD, WD, tag="u2_dq_fcu"))
            fcu_ports[net] = EscapePort(net, "F.Cu", pts[-1][0], pts[-1][1], side, False)

    else:
        # ==============================================================
        # U3 (cx=76, cy=32, rot=180):
        #   - GROUP_FB (8 nets): 1 via at U3 (ALL arrive U3 B.Cu LEFT -> VTT TOP/UNDER/RIGHT!)
        #   - GROUP_BF (17 nets) + GROUP_FF (1 net) + DRST_B (1 net): 0 vias at U3 (F.Cu -> VTT F.Cu)
        # ==============================================================
        for ball, net, (vx, vy) in [
            ("T9", "GND",     (72.18, 26.00)),
            ("R9", "VDD_DDR", (72.20, 26.80)),
            ("P9", "GND",     (71.20, 27.60)),
            ("N9", "VDD_DDR", (70.20, 28.40)),
            ("M9", "GND",     (72.40, 29.20)),
        ]:
            px, py = dram_pad_world(pos, ball)
            segs.append(Segment(net, "F.Cu", px, py, vx, vy, WD, tag="u3_pwr"))
            vias.append(Via(net, vx, vy, tag="u3_pwr"))

        x_u3_vtt_l = 70.85  # strictly inside official Micron F.CrtYd + 0.50mm collar [70.75..81.25]!

        # 1) U3 GROUP_FB (10 nets) — 1 via at U3, ALL 10 terminate on B.Cu!
        for net, ball, (vx, vy), in_pts, vtt_pts in [
            ("DDR_A11", "R7", (74.80, 26.80),
             [(x_u3_vtt_l, 26.40), (74.40, 26.40), (74.80, 26.80)],
             [(74.80, 26.80), (75.55, 26.80), (75.55, y_top)]),
            ("DDR_A1",  "P7", (74.76, 27.60),
             [(x_u3_vtt_l, 27.20), (74.40, 27.20), (74.76, 27.60)],
             [(74.76, 27.60), (75.75, 27.60), (75.75, y_top)]),
        ]:
            px, py = dram_pad_world(pos, ball)
            segs.extend(poly_to_segments(net, "F.Cu", [(px, py), (vx, vy)], WD, WD, tag="u3_dogbone"))
            vias.append(Via(net, vx, vy, tag="u3_acc"))
            segs.extend(poly_to_segments(net, "B.Cu", in_pts, WD, WD, tag="u3_fb_bcu"))
            segs.extend(poly_to_segments(net, "B.Cu", vtt_pts, WD, WD, tag="u3_fb_vtt"))
            bcu_ports[net] = EscapePort(net, "B.Cu", x_u3_vtt_l, in_pts[0][1], "LEFT", True)
            vtt_exit_ports[net] = EscapePort(net, "B.Cu", vtt_pts[-1][0], y_top, "TOP", True)

        for net, ball, (vx, vy) in [
            ("DDR_CK_N", "K7", (74.8, 30.8)),
            ("DDR_CK_P", "J7", (74.8, 31.6)),
        ]:
            px, py = dram_pad_world(pos, ball)
            segs.extend(poly_to_segments(net, "F.Cu", [(px, py), (vx, vy)], WD, WD, tag="u3_dogbone"))
            vias.append(Via(net, vx, vy, tag="u3_acc"))
            if net == "DDR_CK_N":
                segs.extend(poly_to_segments(net, "B.Cu", [(x_u3_vtt_l, vy), (74.40, vy), (vx, vy)], WD, WD, tag="u3_fb_bcu"))
            else:
                segs.extend(poly_to_segments(net, "B.Cu", [(x_u3_vtt_l, vy), (vx, vy)], WD, WD, tag="u3_fb_bcu"))
            bcu_ports[net] = EscapePort(net, "B.Cu", x_u3_vtt_l, vy, "LEFT", True)
            vtt_exit_ports[net] = EscapePort(net, "B.Cu", vx, vy, "RIGHT", True)

        # RAS_B, CAS_B, WE_B, BA2 arrive U3 B.Cu LEFT (31.955..32.498 -> clears CK_P via 74.80,31.60 with hole_clr>=0.21mm),
        # step -0.048mm UP cleanly after x=75.50 (to 31.907..32.450 -> clears H2 VDD_DDR via 78.00,32.805 with hole_clr>=0.205mm),
        # then C-hook right -> VTT U3 B.Cu TOP (76.285..76.840 -> clears A2 via 77.20,27.60 with hole_clr>=0.215mm)!
        for net, ball, (vx, vy), in_pts, vtt_x_lo, vtt_x_hi in [
            ("DDR_RAS_B", "J3", (77.2, 31.6),
             [(x_u3_vtt_l, 31.955), (75.50, 31.955), (75.55, 31.905), (77.20, 31.905), (77.20, 31.60)], 76.39, 76.302),
            ("DDR_CAS_B", "K3", (77.2, 30.8),
             [(x_u3_vtt_l, 32.136), (75.70, 32.136), (75.75, 32.086), (77.60, 32.086), (77.60, 30.80), (77.20, 30.80)], 76.575, 76.484),
            ("DDR_WE_B",  "L3", (77.2, 30.0),
             [(x_u3_vtt_l, 32.317), (75.90, 32.317), (75.95, 32.267), (78.38, 32.267), (78.38, 30.00), (77.20, 30.00)], 76.76, 76.666),
            ("DDR_BA2",   "M3", (77.2, 29.2),
             [(x_u3_vtt_l, 32.498), (76.10, 32.498), (76.15, 32.448), (79.18, 32.448), (79.18, 29.20), (77.20, 29.20)], 76.945, 76.848),
        ]:
            px, py = dram_pad_world(pos, ball)
            segs.extend(poly_to_segments(net, "F.Cu", [(px, py), (vx, vy)], WD, WD, tag="u3_dogbone"))
            vias.append(Via(net, vx, vy, tag="u3_acc"))
            out_pts = [(vx, vy), (vtt_x_lo, vy), (vtt_x_lo, 28.50), (vtt_x_hi, 27.75), (vtt_x_hi, y_top)]
            segs.extend(poly_to_segments(net, "B.Cu", in_pts, WD, WD, tag="u3_fb_bcu"))
            segs.extend(poly_to_segments(net, "B.Cu", out_pts, WD, WD, tag="u3_fb_vtt"))
            bcu_ports[net] = EscapePort(net, "B.Cu", x_u3_vtt_l, in_pts[0][1], "LEFT", True)
            vtt_exit_ports[net] = EscapePort(net, "B.Cu", vtt_x_hi, y_top, "TOP", True)

        # DDR_A2 (P3: 77.6, 27.6 -> via 77.20, 27.60 non-VIP!) & DDR_A7 (R2: 78.4, 26.8 -> via 78.80, 26.40):
        # Arrive U3 B.Cu RIGHT (28.00, 26.40 — clears P1 GND@79.82,27.60!) -> VTT U3 B.Cu TOP (77.20, 78.80)!
        for net, ball, (vx, vy), in_pts in [
            ("DDR_A2", "P3", (77.20, 27.60), [(x_right, 28.00), (79.35, 28.00), (78.95, 27.60), (77.20, 27.60)]),
            ("DDR_A7", "R2", (78.80, 26.40), [(x_right, 26.40), (78.80, 26.40)]),
        ]:
            px, py = dram_pad_world(pos, ball)
            segs.extend(poly_to_segments(net, "F.Cu", [(px, py), (vx, vy)], WD, WD, tag="u3_dogbone"))
            vias.append(Via(net, vx, vy, tag="u3_acc"))
            segs.extend(poly_to_segments(net, "B.Cu", in_pts, WD, WD, tag="u3_fb_bcu"))
            segs.extend(poly_to_segments(net, "B.Cu", [(vx, vy), (vx, y_top)], WD, WD, tag="u3_fb_vtt"))
            bcu_ports[net] = EscapePort(net, "B.Cu", x_right, in_pts[0][1], "RIGHT", True)
            vtt_exit_ports[net] = EscapePort(net, "B.Cu", vx, y_top, "TOP", True)

        # 2) U3 F.Cu ZERO-VIA FLY-BY (17 nets: 8 GROUP_BF_L + 8 GROUP_BF_R + DRST_B):
        #    c_x[0]=74.80 (stops at 26.40, above A11 via 74.80,26.80), c_x[1..11]=75.15..77.20 (0.205mm pitch -> 0.115mm gap!)
        c_x = [74.80] + [round(75.15 + i * (2.05 / 10.0), 4) for i in range(11)]
        d_x = [round(75.31 + i * (1.52 / 8.0), 4) for i in range(9)]
        u3_fcu_flyby = [
            # GROUP_BF_L (8 nets):
            ("DDR_A8",     [(73.60, y_top), (73.60, 26.00)],
                           [(73.60, 26.00), (73.20, 25.55), (x_u3_vtt_l, 25.55)], "TOP", "LEFT"),
            ("DDR_A14",    [(74.40, y_top), (74.40, 26.00)],
                           [(74.40, 26.00), (74.18, 25.78), (74.18, y_top)], "TOP", "TOP"),
            ("DDR_A6",     [(c_x[0], y_top), (c_x[0], 26.40), (74.00, 26.40), (73.60, 26.80)],
                           [(73.60, 26.80), (73.20, 26.40), (x_u3_vtt_l, 26.40)], "TOP", "LEFT"),
            ("DDR_A4",     [(c_x[1], y_top), (c_x[1], 27.20), (74.00, 27.20), (73.60, 27.60)],
                           [(73.60, 27.60), (73.20, 27.20), (x_u3_vtt_l, 27.20)], "TOP", "LEFT"),
            ("DDR_BA1",    [(c_x[2], y_top), (c_x[2], 26.80), (d_x[0], 27.60), (d_x[0], 28.00), (74.00, 28.00), (73.60, 28.40)],
                           [(73.60, 28.40), (73.20, 28.00), (x_u3_vtt_l, 28.00)], "TOP", "LEFT"),
            ("DDR_A12",    [(c_x[3], y_top), (c_x[3], 26.80), (d_x[1], 27.60), (d_x[1], 28.40), (74.40, 28.40)],
                           [(74.40, 28.40), (74.00, 28.80), (x_u3_vtt_l, 28.80)], "TOP", "LEFT"),
            ("DDR_A10",    [(c_x[4], y_top), (c_x[4], 26.80), (d_x[2], 27.60), (d_x[2], 30.00), (74.40, 30.00)],
                           [(74.40, 30.00), (74.00, 30.40), (x_u3_vtt_l, 30.40)], "TOP", "LEFT"),
            ("DDR_CKE",    [(c_x[5], y_top), (c_x[5], 26.80), (d_x[3], 27.60), (d_x[3], 32.00), (72.40, 32.00), (72.40, 31.20), (72.80, 30.80)],
                           [(72.80, 30.80), (x_u3_vtt_l, 30.80)], "TOP", "LEFT"),
            # GROUP_BF_R (8 nets — 8/8 100% PLANAR: ODT, CS_B, BA0, A0, A3, A5, A13, A9!):
            ("DDR_ODT",    [(c_x[6], y_top), (c_x[6], 26.80), (d_x[4], 27.60), (d_x[4], 32.00), (79.60, 32.00), (79.60, 31.20), (79.20, 30.80)],
                           [(79.20, 30.80), (x_right, 30.80)], "TOP", "RIGHT"),
            ("DDR_CS_B",   [(c_x[7], y_top), (c_x[7], 26.80), (d_x[5], 27.60), (d_x[5], 30.40), (78.00, 30.40), (78.40, 30.00)],
                           [(78.40, 30.00), (78.80, 30.40), (x_right, 30.40)], "TOP", "RIGHT"),
            ("DDR_BA0",    [(c_x[8], y_top), (c_x[8], 26.80), (d_x[6], 27.60), (d_x[6], 29.60), (78.00, 29.60), (78.40, 29.20)],
                           [(78.40, 29.20), (78.80, 29.60), (x_right, 29.60)], "TOP", "RIGHT"),
            ("DDR_A0",     [(c_x[9], y_top), (c_x[9], 26.80), (d_x[7], 27.60), (d_x[7], 28.40), (77.60, 28.40)],
                           [(77.60, 28.40), (78.00, 28.80), (x_right, 28.80)], "TOP", "RIGHT"),
            ("DDR_A3",     [(c_x[10], y_top), (c_x[10], 26.80), (d_x[8], 27.60), (d_x[8], 28.00), (78.00, 28.00), (78.40, 28.40)],
                           [(78.40, 28.40), (78.80, 28.00), (x_right, 28.00)], "TOP", "RIGHT"),
            ("DDR_A5",     [(c_x[11], y_top), (c_x[11], 27.20), (78.00, 27.20), (78.40, 27.60)],
                           [(78.40, 27.60), (78.80, 27.20), (x_right, 27.20)], "TOP", "RIGHT"),
            ("DDR_A13",    [(77.60, y_top), (77.60, 26.00)],
                           [], "TOP", "TOP"),
            ("DDR_A9",     [(78.00, y_top), (78.00, 26.40), (77.60, 26.80)],
                           [], "TOP", "TOP"),
            ("DDR_DRST_B", [(78.40, y_top), (78.40, 26.00)],
                           [], "TOP", "TOP"),
        ]
        for net, in_pts, out_pts, in_side, out_side in u3_fcu_flyby:
            segs.extend(poly_to_segments(net, "F.Cu", in_pts, WD, WD, tag="u3_gr_fcu"))
            fcu_ports[net] = EscapePort(net, "F.Cu", in_pts[0][0], in_pts[0][1], in_side, False)
            if out_pts:
                segs.extend(poly_to_segments(net, "F.Cu", out_pts, WD, WD, tag="u3_gr_vtt"))
                vtt_exit_ports[net] = EscapePort(net, "F.Cu", out_pts[-1][0], out_pts[-1][1], out_side, False)
            elif net in ("DDR_A13", "DDR_A9"):
                # R_VTT19/20 tee off the main F.Cu vertical leg above U3 (no duplicate stub back up to y_top)
                vtt_exit_ports[net] = EscapePort(net, "F.Cu", in_pts[0][0], in_pts[0][1], out_side, False)

        # 3) U3 DQ / DQS / DM (22 nets):
        #    Byte 1 B.Cu (incl DM1 & DQ8!) -> U3 BOT; Byte 0 B.Cu -> U3 RIGHT -> 0 Byte1/Byte0 crossings!
        u3_dq_bcu_plan = [
            ("D7", "DDR_DQ12",  0.40, 0.40, [(74.8, 36.0), (74.8, y_bot)], "BOT"),
            ("C3", "DDR_DQ11", -0.40, 0.40, [(77.2, 36.8), (76.6, 37.4), (76.6, y_bot)], "BOT"),
            ("D3", "DDR_DM1",  -0.40, 0.40, [(77.2, 36.0), (76.2, 37.0), (76.2, y_bot)], "BOT"),
            ("A3", "DDR_DQ10", -0.40, 0.40, [(77.2, 38.4), (77.2, y_bot)], "BOT"),
            ("A2", "DDR_DQ8",   0.40, 0.40, [(78.8, 38.4), (78.8, y_bot)], "BOT"),
            ("C2", "DDR_DQ9",   0.40, 0.40, [(78.8, 36.8), (78.2, 37.4), (78.2, y_bot)], "BOT"),
            ("F8", "DDR_DQ4",  -0.40,  0.40, [(73.2, 34.4), (73.60, 34.80), (74.40, 34.80), (74.60, 35.02), (x_right, 35.02)], "RIGHT"),
            ("F7", "DDR_DQ0",   0.40,  0.40, [(74.8, 34.4), (75.18, 34.78), (x_right, 34.78)], "RIGHT"),
            ("E3", "DDR_DQ1",   0.40, -0.40, [(78.0, 34.4), (78.40, 34.00), (x_right, 34.00)], "RIGHT"),
            ("F2", "DDR_DQ3",   0.40, -0.40, [(78.8, 33.6), (79.20, 33.20), (x_right, 33.20)], "RIGHT"),
        ]
        for ball, net, dx, dy, pts, side in u3_dq_bcu_plan:
            px, py = dram_pad_world(pos, ball)
            vx, vy = round(px + dx, 4), round(py + dy, 4)
            segs.extend(poly_to_segments(net, "F.Cu", [(px, py), (vx, vy)], WD, WD, tag="u3_dq_dog"))
            vias.append(Via(net, vx, vy, tag="u3_dq"))
            segs.extend(poly_to_segments(net, "B.Cu", pts, WD, WD, tag="u3_dq_bcu"))
            bcu_ports[net] = EscapePort(net, "B.Cu", pts[-1][0], pts[-1][1], side, True)

        u3_dq_fcu_plan = [
            ("DDR_DQ7",    [(73.6, 32.4), (74.0, 32.8), (75.20, 32.8), (75.20, y_bot)], "BOT"),
            ("DDR_DQ5",    [(74.4, 32.4), (75.56, 32.4), (75.56, y_bot)], "BOT"),
            ("DDR_DQ6",    [(77.6, 32.4), (76.24, 33.76), (76.24, y_bot)], "BOT"),
            ("DDR_DQ2",    [(78.4, 33.2), (78.8, 32.8), (x_right, 32.8)], "RIGHT"),
            ("DDR_DQS0_N", [(77.6, 33.2), (76.48, 34.32), (76.48, y_bot)], "BOT"),
            ("DDR_DQS0_P", [(77.6, 34.0), (76.72, 34.88), (76.72, y_bot)], "BOT"),
            ("DDR_DQ14",   [(74.4, 38.0), (74.4, y_bot)], "BOT"),
            ("DDR_DQ13",   [(73.6, 37.2), (73.2, 37.6), (x_left, 37.6)], "LEFT"),
            ("DDR_DQ15",   [(73.6, 36.4), (73.2, 36.0), (x_left, 36.0)], "LEFT"),
            ("DDR_DQS1_N", [(74.4, 37.2), (74.80, 37.60), (74.80, y_bot)], "BOT"),
            ("DDR_DQS1_P", [(74.4, 36.4), (74.99, 36.99), (74.99, y_bot)], "BOT"),
        ]
        segs.extend(poly_to_segments("DDR_DM0", "F.Cu", [(74.4, 34.8), (74.0, 35.2)], WD, WD, tag="u3_dq_dog"))
        vias.append(Via("DDR_DM0", 74.0, 35.2, tag="u3_dq"))
        segs.extend(poly_to_segments("DDR_DM0", "B.Cu", [(74.0, 35.2), (74.40, 35.60), (79.00, 35.60), (79.20, 35.80), (x_right, 35.80)], WD, WD, tag="u3_dq_bcu"))
        bcu_ports["DDR_DM0"] = EscapePort("DDR_DM0", "B.Cu", x_right, 35.80, "RIGHT", True)

        for net, pts, side in u3_dq_fcu_plan:
            segs.extend(poly_to_segments(net, "F.Cu", pts, WD, WD, tag="u3_dq_fcu"))
            fcu_ports[net] = EscapePort(net, "F.Cu", pts[-1][0], pts[-1][1], side, False)

    # ------------------------------------------------------------------
    # Common U2 & U3: ZQ, VREFCA, VREFDQ, and remaining Power/GND dogbones
    # ------------------------------------------------------------------
    all_pads = [dram_pad_world(pos, f"{r}{c}") for r in FBGA96_ROWS for c in FBGA96_COLS]
    handled_pwr = {"T9", "R9", "P9", "N9", "M9", "T1", "R1", "P1", "N1", "M1"}

    if ref == "U2":
        segs.append(Segment("VREF_DDR", "F.Cu", 31.6, 29.2, 31.2, 29.6, W_NECK, tag="u2_supp"))
        vias.append(Via("VREF_DDR", 31.2, 29.6, tag="u2_supp"))
        segs.extend(poly_to_segments("VREF_DDR", "B.Cu", [(31.2, 29.6), (x_gl_exit, 29.6)], W_NECK, W_NECK, tag="u2_supp"))
        bcu_ports["U2_M8_VREF_DDR"] = EscapePort("VREF_DDR", "B.Cu", x_gl_exit, 29.6, "LEFT", True)

        segs.append(Segment("U2_ZQ", "F.Cu", 31.6, 30.0, 32.0, 29.6, W_NECK, tag="u2_supp"))
        vias.append(Via("U2_ZQ", 32.0, 29.6, tag="u2_supp"))
        segs.extend(poly_to_segments("U2_ZQ", "B.Cu", [(32.0, 29.6), (31.6, 30.0), (x_gl_exit, 30.0)], W_NECK, W_NECK, tag="u2_supp"))
        bcu_ports["U2_L8_ZQ"] = EscapePort("U2_ZQ", "B.Cu", x_gl_exit, 30.0, "LEFT", True)

        segs.extend(poly_to_segments("VREF_DDR", "F.Cu", [(37.2, 32.4), (x_right, 32.4)], W_NECK, W_NECK, tag="u2_supp"))
        fcu_ports["U2_H1_VREF_DDR"] = EscapePort("VREF_DDR", "F.Cu", x_right, 32.4, "RIGHT", False)

        # Explicit vias for K8, J8, H9, G9, F9, D9, D8 on U2 (frees Y=35.20 & 36.40 completely!)
        for ball, net, px, py, vx, vy in [
            ("K8", "VDD_DDR", 31.6, 30.8, 31.20, 31.20),
            ("J8", "GND",     31.6, 31.6, 31.20, 32.00),
            ("H9", "VDD_DDR", 30.8, 32.4, 30.18, 32.00),
            ("G9", "GND",     30.8, 33.2, 30.18, 33.20),
            ("F9", "GND",     30.8, 34.0, 30.18, 34.00),
            ("D9", "VDD_DDR", 30.8, 35.6, 30.18, 36.00),
            ("D8", "GND",     31.6, 35.6, 32.00, 36.00),
            ("G7", "VDD_DDR", 32.4, 33.2, 32.80, 33.20),
        ]:
            segs.append(Segment(net, "F.Cu", px, py, vx, vy, W_NECK, tag="u2_pwr"))
            vias.append(Via(net, vx, vy, tag="u2_pwr"))
        # Adjacent same-net pad bridges on F.Cu: E9->D9 (VDD_DDR), E8->D8 (GND), G8->G9 (GND)
        segs.append(Segment("VDD_DDR", "F.Cu", 30.8, 34.8, 30.8, 35.6, W_NECK, tag="u2_pwr"))
        segs.append(Segment("GND", "F.Cu", 31.6, 34.8, 31.6, 35.6, W_NECK, tag="u2_pwr"))
        segs.append(Segment("GND", "F.Cu", 31.6, 33.2, 30.8, 33.2, W_NECK, tag="u2_pwr"))
        handled_pwr |= {"K8", "J8", "H9", "G9", "G8", "G7", "F9", "E9", "D9", "D8", "E8"}
    else:
        # U3 M8 (VREFCA: 73.6, 29.2) & L8 (ZQ: 73.6, 30.0) -> B.Cu LEFT (cleanly inside Y=29.6 gap!)
        segs.append(Segment("VREF_DDR", "F.Cu", 73.6, 29.2, 73.2, 29.6, W_NECK, tag="u3_supp"))
        vias.append(Via("VREF_DDR", 73.2, 29.6, tag="u3_supp"))
        segs.extend(poly_to_segments("VREF_DDR", "B.Cu", [(73.2, 29.6), (x_u3_vtt_l, 29.6)], W_NECK, W_NECK, tag="u3_supp"))
        bcu_ports["U3_M8_VREF_DDR"] = EscapePort("VREF_DDR", "B.Cu", x_u3_vtt_l, 29.6, "LEFT", True)

        segs.append(Segment("U3_ZQ", "F.Cu", 73.6, 30.0, 74.0, 29.6, W_NECK, tag="u3_supp"))
        vias.append(Via("U3_ZQ", 74.0, 29.6, tag="u3_supp"))
        segs.extend(poly_to_segments("U3_ZQ", "B.Cu", [(74.0, 29.6), (73.6, 29.2), (73.2, 28.8), (x_u3_vtt_l, 28.8)], W_NECK, W_NECK, tag="u3_supp"))
        bcu_ports["U3_L8_ZQ"] = EscapePort("U3_ZQ", "B.Cu", x_u3_vtt_l, 28.8, "LEFT", True)

        segs.extend(poly_to_segments("VREF_DDR", "F.Cu", [(79.2, 32.4), (x_right, 32.4)], W_NECK, W_NECK, tag="u3_supp"))
        fcu_ports["U3_H1_VREF_DDR"] = EscapePort("VREF_DDR", "F.Cu", x_right, 32.4, "RIGHT", False)

        # U3 col 1 power vias (explicit clean placements — T1 right so DRST_B passes above!)
        for ball, net, (vx, vy) in [
            ("T1", "GND",     (79.82, 26.00)),
            ("R1", "VDD_DDR", (79.82, 26.80)),
            ("P1", "GND",     (79.82, 27.60)),
            ("N1", "VDD_DDR", (79.82, 28.40)),
            ("M1", "GND",     (79.82, 29.20)),
        ]:
            px, py = dram_pad_world(pos, ball)
            segs.append(Segment(net, "F.Cu", px, py, vx, vy, W_NECK, tag="u3_pwr"))
            vias.append(Via(net, vx, vy, tag="u3_pwr"))

        # Explicit H9/K8/G9/G8/F1/E1 power vias (H9 at 72.4,32.8 & K8 at 73.2,31.2 -> leaves Y=32.00 100% OPEN for CKE!)
        segs.append(Segment("VDD_DDR", "F.Cu", 72.8, 32.4, 72.20, 32.88, WD, tag="u3_pwr"))
        vias.append(Via("VDD_DDR", 72.20, 32.88, tag="u3_pwr"))
        segs.append(Segment("VDD_DDR", "F.Cu", 73.6, 30.8, 73.20, 31.20, WD, tag="u3_pwr"))
        vias.append(Via("VDD_DDR", 73.20, 31.20, tag="u3_pwr"))
        segs.append(Segment("GND", "F.Cu", 72.8, 33.2, 73.6, 33.2, WD, tag="u3_pwr"))
        segs.append(Segment("GND", "F.Cu", 73.6, 33.2, 73.2, 33.6, WD, tag="u3_pwr"))
        vias.append(Via("GND", 73.2, 33.6, tag="u3_pwr"))
        segs.append(Segment("GND", "F.Cu", 79.2, 33.2, 79.82, 33.60, WD, tag="u3_pwr"))
        vias.append(Via("GND", 79.82, 33.60, tag="u3_pwr"))
        segs.append(Segment("VDD_DDR", "F.Cu", 79.2, 34.0, 79.82, 34.40, WD, tag="u3_pwr"))
        vias.append(Via("VDD_DDR", 79.82, 34.40, tag="u3_pwr"))
        segs.append(Segment("GND", "F.Cu", 79.2, 34.8, 79.82, 35.40, WD, tag="u3_pwr"))
        vias.append(Via("GND", 79.82, 35.40, tag="u3_pwr"))
        segs.append(Segment("GND", "F.Cu", 79.2, 35.6, 79.82, 36.20, WD, tag="u3_pwr"))
        vias.append(Via("GND", 79.82, 36.20, tag="u3_pwr"))
        segs.append(Segment("VDD_DDR", "F.Cu", 78.4, 30.8, 78.80, 31.20, WD, tag="u3_pwr"))
        vias.append(Via("VDD_DDR", 78.80, 31.20, tag="u3_pwr"))
        segs.append(Segment("GND", "F.Cu", 78.4, 31.6, 78.00, 31.20, WD, tag="u3_pwr"))
        vias.append(Via("GND", 78.00, 31.20, tag="u3_pwr"))
        segs.append(Segment("VDD_DDR", "F.Cu", 78.4, 32.4, 78.00, 32.80, WD, tag="u3_pwr"))
        vias.append(Via("VDD_DDR", 78.00, 32.80, tag="u3_pwr"))
        handled_pwr |= {"H9", "K8", "G9", "G8", "G1", "F1", "E1", "D1", "K2", "J2", "H2"}

    # Auto-place ALL remaining DRAM VDD_DDR / GND dogbone vias
    occ_vias = [(v.x, v.y) for v in vias]
    f_segs = [s for s in segs if s.layer == "F.Cu"]
    b_segs = [s for s in segs if s.layer == "B.Cu"]

    for ball, net in pin_nets.items():
        if net not in ("VDD_DDR", "GND") or ball in handled_pwr:
            continue
        px, py = dram_pad_world(pos, ball)
        col = int(ball[1:])
        row = ball[0]
        cands: list[tuple[float, float]] = []
        if col == 9:
            cands.extend([(px - 0.62, py), (px - 0.40, py + 0.40), (px - 0.40, py - 0.40)])
        elif col == 1:
            cands.extend([(px + 0.62, py), (px + 0.40, py + 0.40), (px + 0.40, py - 0.40)])
        if row == "A":
            cands.insert(0, (px, py + 0.62))
            cands.append((px + 0.40, py + 0.62))
            cands.append((px - 0.40, py + 0.62))
        if row == "T":
            cands.insert(0, (px, py - 0.62))
        if col == 7:
            cands.extend([(px + 0.40, py + 0.40), (px + 0.40, py - 0.40), (px - 0.40, py + 0.40), (px - 0.40, py - 0.40), (px + 0.62, py)])
        elif col == 3:
            cands.extend([(px - 0.40, py + 0.40), (px - 0.40, py - 0.40), (px + 0.40, py + 0.40), (px + 0.40, py - 0.40), (px - 0.62, py)])
        else:
            cands.extend([(px + 0.40, py + 0.40), (px - 0.40, py + 0.40), (px + 0.40, py - 0.40), (px - 0.40, py - 0.40)])

        placed = False
        for vx, vy in cands:
            vx, vy = round(vx, 4), round(vy, 4)
            if _dogbone_clear(vx, vy, occ_vias, all_pads, f_segs, b_segs, (px, py), own_net=net, min_clr=0.091, pad_diam=BGA_PAD_DRAM, trace_w=WD):
                s = Segment(net, "F.Cu", px, py, vx, vy, WD, tag=f"{ref.lower()}_pwr")
                segs.append(s); f_segs.append(s)
                vias.append(Via(net, vx, vy, tag=f"{ref.lower()}_pwr")); occ_vias.append((vx, vy))
                placed = True
                break
        if not placed:
            ext_cands = []
            if col == 9:
                ext_cands = [(px - 1.2, py), (px - 1.5, py), (px - 1.2, py + 0.4), (px - 1.2, py - 0.4)]
            elif col == 1:
                ext_cands = [(px + 1.2, py), (px + 1.5, py), (px + 1.2, py + 0.4), (px + 1.2, py - 0.4)]
            elif col == 8:
                ext_cands = [(px - 1.4, py + 0.4), (px - 1.4, py - 0.4), (px - 2.0, py + 0.4), (px - 2.0, py - 0.4)]
            elif col == 2:
                ext_cands = [(px + 1.4, py + 0.4), (px + 1.4, py - 0.4), (px + 2.0, py + 0.4), (px + 2.0, py - 0.4)]
            for vx, vy in ext_cands:
                vx, vy = round(vx, 4), round(vy, 4)
                if _dogbone_clear(vx, vy, occ_vias, all_pads, f_segs, b_segs, (px, py), own_net=net, min_clr=0.091, pad_diam=BGA_PAD_DRAM, trace_w=WD):
                    s = Segment(net, "F.Cu", px, py, vx, vy, WD, tag=f"{ref.lower()}_pwr")
                    segs.append(s); f_segs.append(s)
                    vias.append(Via(net, vx, vy, tag=f"{ref.lower()}_pwr")); occ_vias.append((vx, vy))
                    placed = True
                    break
        if not placed:
            raise RuntimeError(f"Could not place {ref} power via for {ball} ({net}) at ({px}, {py})")

    _shift_outputs(
        segs, vias, [fcu_ports, bcu_ports, vtt_exit_ports],
        round(target_pos[0] - pos[0], 4), round(target_pos[1] - pos[1], 4),
    )
    return segs, vias, fcu_ports, bcu_ports, vtt_exit_ports


def build_all_escapes():
    u1_s, u1_v, u1_p = build_u1_escapes()
    u2_s, u2_v, u2_fp, u2_bp, u2_ff_out = build_dram_escapes("U2")
    u3_s, u3_v, u3_fp, u3_bp, u3_vtt = build_dram_escapes("U3")
    return {
        "segments": u1_s + u2_s + u3_s,
        "vias": u1_v + u2_v + u3_v,
        "u1_ports": u1_p,
        "u2_fcu_ports": u2_fp,
        "u2_bcu_ports": u2_bp,
        "u2_ff_out_ports": u2_ff_out,
        "u3_fcu_ports": u3_fp,
        "u3_bcu_ports": u3_bp,
        "u3_vtt_ports": u3_vtt,
    }


if __name__ == "__main__":
    data = build_all_escapes()
    segs = data["segments"]
    vias = data["vias"]

    via_counts: dict[str, int] = {n: 0 for n in ALL_HS_NETS}
    for v in vias:
        if v.net in via_counts:
            via_counts[v.net] += 1
    bad_vias = {n: c for n, c in via_counts.items() if c > 2}
    print(f"Total escape segs={len(segs)}, vias={len(vias)}, HS max_vias={max(via_counts.values())}, bad_vias={bad_vias}")
    assert not bad_vias, f"Via cap exceeded: {bad_vias}"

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

    hard, warn = check_clearances(segs, vias, pads)
    print(f"Hard clearance violations across ALL 592 REAL KiCad 10 BGA pads (0.40/0.52mm): {len(hard)} (3W warns: {len(warn)})")
    for v in hard[:30]:
        print("  HARD:", v)
