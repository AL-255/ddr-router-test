"""Standalone 0-collision router and length/phase-bump tuner for ALL 44 DDR3L byte-lane nets.

Design rules (synced with pinouts.py & geometry_primitives.py):
- Exact 2 vias/net parity across all 44 byte-lane nets (all trunks routed on B.Cu).
- Coupled DQS0..3_P/N differential pairs: W=0.120 mm, Gap=0.180 mm (0.300 mm C2C).
- W_se=0.140 mm nominal outside BGA collars; W_neck=0.100 mm inside U1 collar;
  W_dram_neck=0.090 mm inside Micron DRAM collars (U2/U3) only.
- 3W (0.280 mm E2E) intra-byte and 4W (0.420 mm E2E) inter-byte / DQS spacing outside collars.
- GND stitching vias <= 1.50 mm from every byte-lane layer-transition via.
- Intra-pair skew <= +-2.0 ps; intra-byte DQ/DM -> DQS skew <= +-10.0 ps.

Note on U1 escape box corridor boundaries (72.0 x 64.0 mm layout):
  - BYTE2 & BYTE3 stay strictly X <= 31.30 outside U1/U2 escape boxes.
  - BYTE0 stays strictly X >= 40.30 outside U1/U3 escape boxes.
  - BYTE1 exits U1 TOP at X = 37.00..40.60 (bga_escapes.py fixed ports with BYTE0 DQ7
    at 40.20, 37.80); each net transitions straight up to B.Cu in strict monotone order
    (avoiding any overlap with center fly-by corridor B.Cu X <= 36.24!).

Public API:
    route_all_bytelanes(escapes, pads, tune=True) -> tuple[list[Segment], list[Via]]
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass

from bga_escapes import EscapePort, build_all_escapes, dist_point_to_seg
from geometry_primitives import (
    NECKDOWN_BOXES,
    Segment,
    Via,
    chamfer_ortho_path,
    check_clearances,
    clean_points,
    in_neckdown,
    make_horizontal_meander,
    make_vertical_meander,
    polyline_length,
)
from pinouts import (
    BGA_PAD_DRAM,
    BGA_PAD_U1,
    BOARD_H,
    BOARD_W,
    BYTE_LANES,
    CLG400_ROWS,
    FBGA96_COLS,
    FBGA96_ROWS,
    T_VIA,
    TPD_DIFF,
    TPD_SE,
    U1_BANK502_POWER,
    U1_BANK502_SIGNALS,
    U2_POS,
    U3_POS,
    VIA_PAD,
    W_DIFF,
    W_DRAM_NECK,
    W_NECK,
    W_SE,
    build_dram_pin_nets,
    dram_pad_world,
    u1_pad_world,
)

ALL_BYTE_NETS: list[str] = [n for b in range(4) for n in BYTE_LANES[b]]
ALL_BYTE_NET_SET: set[str] = set(ALL_BYTE_NETS)
DQS_NETS: set[str] = {f"DDR_DQS{b}_{p}" for b in range(4) for p in ("P", "N")}

LEFT_CORRIDOR_MAX_X = 31.30
RIGHT_CORRIDOR_MIN_X = 40.30


def _in_dram_collar(x: float, y: float) -> bool:
    for x0, y0, x1, y1 in NECKDOWN_BOXES[1:]:
        if x0 <= x <= x1 and y0 <= y <= y1:
            return True
    return False


def _in_u1_collar(x: float, y: float) -> bool:
    x0, y0, x1, y1 = NECKDOWN_BOXES[0]
    return x0 <= x <= x1 and y0 <= y <= y1


def _nom_width(net: str) -> float:
    return W_DIFF if net in DQS_NETS else W_SE


def _width_at(net: str, x: float, y: float) -> float:
    nom = _nom_width(net)
    if _in_dram_collar(x, y):
        return min(nom, W_DRAM_NECK)
    if _in_u1_collar(x, y):
        return min(nom, W_NECK)
    return nom


def _split_poly_to_segments(
    net: str,
    layer: str,
    pts: list[tuple[float, float]],
    tag: str = "",
) -> list[Segment]:
    pts = clean_points(pts)
    if len(pts) < 2:
        return []
    out: list[Segment] = []
    for (x1, y1), (x2, y2) in zip(pts[:-1], pts[1:]):
        if math.hypot(x2 - x1, y2 - y1) < 1e-4:
            continue
        ts = {0.0, 1.0}
        dx, dy = x2 - x1, y2 - y1
        for bx0, by0, bx1, by1 in NECKDOWN_BOXES:
            if abs(dx) > 1e-9:
                for bx in (bx0, bx1):
                    t = (bx - x1) / dx
                    if 1e-5 < t < 1.0 - 1e-5:
                        yi = y1 + t * dy
                        if by0 - 1e-4 <= yi <= by1 + 1e-4:
                            ts.add(t)
            if abs(dy) > 1e-9:
                for by in (by0, by1):
                    t = (by - y1) / dy
                    if 1e-5 < t < 1.0 - 1e-5:
                        xi = x1 + t * dx
                        if bx0 - 1e-4 <= xi <= bx1 + 1e-4:
                            ts.add(t)
        ts_sorted = sorted(ts)
        for ta, tb in zip(ts_sorted[:-1], ts_sorted[1:]):
            ax, ay = round(x1 + ta * dx, 4), round(y1 + ta * dy, 4)
            bx, by = round(x1 + tb * dx, 4), round(y1 + tb * dy, 4)
            if math.hypot(bx - ax, by - ay) < 1e-4:
                continue
            xm, ym = 0.5 * (ax + bx), 0.5 * (ay + by)
            w = _width_at(net, xm, ym)
            out.append(Segment(net, layer, ax, ay, bx, by, w, tag=tag))
    return out


@dataclass
class NetPlan:
    net: str
    byte: int
    f1_pts: list[tuple[float, float]] | None = None
    v1: tuple[float, float] | None = None
    b_pts: list[tuple[float, float]] = None  # type: ignore[assignment]
    v2: tuple[float, float] | None = None
    f2_pts: list[tuple[float, float]] | None = None


def _get_ports(escapes: dict, byte: int, net: str) -> tuple[EscapePort, EscapePort]:
    u1 = escapes["u1_ports"][net]
    if byte in (2, 3):
        p2 = escapes["u2_fcu_ports"].get(net) or escapes["u2_bcu_ports"][net]
    else:
        p2 = escapes["u3_fcu_ports"].get(net) or escapes["u3_bcu_ports"][net]
    return u1, p2


def _make_plans(escapes: dict) -> dict[str, NetPlan]:
    """Generate clean, strictly monotone, 3W/4W-spaced plans for all 44 byte-lane nets (72x64 mm)."""
    plans: dict[str, NetPlan] = {}

    def P(net: str) -> tuple[EscapePort, EscapePort]:
        b = next(i for i in range(4) if net in BYTE_LANES[i])
        return _get_ports(escapes, b, net)

    # =========================================================================
    # RIGHT HALF: BYTE 1 & BYTE 0 (U1 <-> U3, 22 nets, strictly monotone!)
    # =========================================================================
    # Fly-by Y-band sync (#102/#105/#115):
    #   - BYTE0/1 v2 vias stay strictly above GROUP_BF_R F.Cu @ y=28.30.
    #   - BYTE0/1 v1 vias stay strictly below DDR_A11 F.Cu @ y=33.70.
    #   - Pure B.Cu DQ11/10/9 bundled [40.88..41.38] (0.25mm pitch, >=0.11mm E2E),
    #     opening [41.78..43.50] for DQ8/5/6/DQS0_N/DQS0_P with ZERO B.Cu crossings.
    #   - BYTE0 F->B->F v2s staircase cleanly [52.65..54.30] right of DQ8@51.60.

    # BYTE 0 outer 6 (DM0, DQ4, DQ0, DQ1, DQ2, DQ3)
    p1, p2 = P("DDR_DM0")
    v1_dm0 = (43.40, 36.35)
    plans["DDR_DM0"] = NetPlan(
        net="DDR_DM0", byte=0,
        f1_pts=[(p1.x, p1.y), v1_dm0],
        v1=v1_dm0,
        b_pts=chamfer_ortho_path([v1_dm0, (57.25, 36.35), (57.25, 23.19), (54.15, 23.19), (p2.x, p2.y)], 0.12),
    )
    for net, yj, y_out, x_r, y_r_outer, x_ramp in [
        ("DDR_DQ4", 37.32, 36.78, 57.70, 22.76, 55.90),
        ("DDR_DQ0", 37.60, 37.21, 58.15, 22.33, 55.90),
        ("DDR_DQ1", 37.90, 37.64, 58.60, 21.90, 55.90),
    ]:
        p1, p2 = P(net)
        plans[net] = NetPlan(
            net=net, byte=0,
            b_pts=chamfer_ortho_path([
                (p1.x, p1.y), (p1.x, yj), (45.20, yj), (46.00, y_out),
                (x_r, y_out), (x_r, y_r_outer), (x_ramp, y_r_outer), (54.05, p2.y), (p2.x, p2.y),
            ], 0.08),
        )
    p1, p2 = P("DDR_DQ2")
    v1_dq2, v2_dq2 = (43.80, 39.60), (59.05, 27.60)
    plans["DDR_DQ2"] = NetPlan(
        net="DDR_DQ2", byte=0,
        f1_pts=None,  # bga_escapes.py u1_esc already runs (43.80,39.60)->(43.80,37.80) on F.Cu
        v1=v1_dq2,
        b_pts=chamfer_ortho_path([v1_dq2, (59.05, 39.60), v2_dq2], 0.14),
        v2=v2_dq2,
        f2_pts=chamfer_ortho_path([v2_dq2, (59.05, 22.00), (54.22, 22.00), (54.22, 20.00), (p2.x, p2.y)], 0.14),
    )
    p1, p2 = P("DDR_DQ3")
    plans["DDR_DQ3"] = NetPlan(
        net="DDR_DQ3", byte=0,
        b_pts=chamfer_ortho_path([
            (p1.x, p1.y), (59.50, p1.y), (59.50, 20.40), (56.90, 20.40),
            (56.90, 21.05), (55.90, 21.05), (55.90, 20.40), (p2.x, p2.y),
        ], 0.10),
    )

    # BYTE 1 + BYTE 0 inner 16
    b10_specs = [
        ("DDR_DQ15",   1, 37.01, 28.00, (37.30, 35.80), [(37.00, 37.80), (37.00, 35.80), (37.30, 35.80)], [(37.01, 35.51)], (42.70, 23.20), [(42.70, 23.20), (44.00, 23.20)], None, None),
        ("DDR_DQ13",   1, 37.40, 28.43, (37.40, 34.70), [(38.20, 37.80), (38.20, 34.70), (37.40, 34.70)], [], (43.25, 24.80), [(43.25, 24.80), (44.00, 24.80)], None, None),
        ("DDR_DQ14",   1, 37.80, 28.86, (37.80, 35.45), [(37.80, 37.80), (37.80, 35.45)], [], (45.95, 27.72), [(45.95, 27.72), (45.95, 27.00), (47.20, 27.00)], None, None),
        ("DDR_DQS1_N", 1, 38.20, 29.36, (38.20, 34.25), [(39.80, 37.80), (39.80, 34.25), (38.20, 34.25)], [], (46.50, 27.72), [(46.50, 27.72), (46.50, 27.18), (47.60, 27.18), (47.60, 27.00)], None, None),
        ("DDR_DQS1_P", 1, 38.60, 29.66, (38.60, 35.55), [(39.00, 37.80), (39.00, 35.55), (38.60, 35.55)], [], (47.05, 27.72), [(47.05, 27.72), (47.05, 27.36), (47.79, 27.36), (47.79, 27.00)], None, None),
        ("DDR_DQ12",   1, 39.00, 30.16, None, None, [], None, None, 47.60, 36.22),
        ("DDR_DQ7",    0, 39.95, 30.65, (40.20, 34.95), [(40.20, 37.80), (40.20, 34.95)], [(39.95, 34.70)], (48.30, 27.80), [(48.30, 27.80), (48.00, 27.50), (48.00, 27.00)], None, None),
        ("DDR_DM1",    1, 40.60, 31.10, (39.40, 35.55), [(39.40, 37.80), (39.40, 35.55)], [(40.60, 35.55)], None, None, 49.00, None),
        ("DDR_DQ11",   1, 40.88, 31.55, None, None, [], None, None, 49.40, 36.50),
        ("DDR_DQ10",   1, 41.13, 31.85, None, None, [], None, None, 50.00, 36.78),
        ("DDR_DQ9",    1, 41.38, 32.15, None, None, [], None, None, 51.00, 37.06),
        ("DDR_DQ8",    1, 41.78, 32.60, (41.78, 34.20), [(40.60, 37.80), (40.60, 34.20), (41.78, 34.20)], [], None, None, 51.60, None),
        ("DDR_DQ5",    0, 42.21, 33.05, (42.21, 34.70), [(41.00, 37.80), (41.00, 34.70), (42.21, 34.70)], [], (52.65, 27.82), [(52.65, 27.82), (52.65, 27.60), (48.72, 27.60), (48.72, 27.00), (48.36, 27.00)], None, None),
        ("DDR_DQ6",    0, 42.64, 33.50, (42.64, 35.15), [(41.80, 37.80), (41.80, 35.15), (42.64, 35.15)], [], (53.20, 27.62), [(53.20, 27.62), (53.20, 27.36), (49.04, 27.36), (49.04, 27.00)], None, None),
        ("DDR_DQS0_N", 0, 43.20, 34.00, (43.20, 35.40), [(43.00, 37.80), (43.00, 35.40), (43.20, 35.40)], [], (53.75, 27.45), [(53.75, 27.45), (53.75, 27.18), (49.28, 27.18), (49.28, 27.00)], None, None),
        ("DDR_DQS0_P", 0, 43.50, 34.30, (42.20, 35.95), [(42.20, 37.80), (42.20, 35.95)], [(43.58, 35.95), (43.58, 34.41)], (54.30, 27.00), [(54.30, 27.00), (49.52, 27.00)], None, None),
    ]
    for net, b, xc, yc, v1, f1, b_mid, v2, f2, x_u3, yj in b10_specs:
        p1, p2 = P(net)
        if v1 is None:
            plans[net] = NetPlan(
                net=net, byte=b,
                b_pts=chamfer_ortho_path([(p1.x, p1.y), (p1.x, yj), (xc, yj), (xc, yc), (x_u3, yc), (x_u3, p2.y)], 0.06),
            )
        elif v2 is None:
            plans[net] = NetPlan(
                net=net, byte=b,
                f1_pts=chamfer_ortho_path(f1, 0.05),
                v1=v1,
                b_pts=chamfer_ortho_path([v1] + b_mid + [(xc, yc), (x_u3, yc), (x_u3, p2.y)], 0.14),
            )
        else:
            plans[net] = NetPlan(
                net=net, byte=b,
                f1_pts=chamfer_ortho_path(f1, 0.05),
                v1=v1,
                b_pts=chamfer_ortho_path([v1] + b_mid + [(xc, yc), (v2[0], yc), v2], 0.14),
                v2=v2,
                f2_pts=chamfer_ortho_path(f2, 0.04),
            )

    # =========================================================================
    # LEFT HALF: BYTE 2 & BYTE 3 (U1 <-> U2, 22 nets, strictly X <= 31.30!)
    # =========================================================================
    # BYTE 2 — 11 nets: pure B.Cu bundled [29.80..30.80]; DM2/DQ19/DQ16 right
    # staircase [25.75..26.85]; DQ22/DQS2_N/DQS2_P escape left in [35.85..36.59]
    # to [26.00..27.20] and staircase left of DQ21 [17.75..18.85].
    b2_all = [
        ("DDR_DQ21",   None, None, None, None, [(29.80, 37.80), (29.80, 33.40), (19.40, 33.40), (19.40, 27.00)]),
        ("DDR_DQ23",   None, None, None, None, [(30.20, 37.80), (30.05, 37.65), (30.05, 32.97), (20.00, 32.97), (20.00, 27.00)]),
        ("DDR_DQ20",   None, None, None, None, [(31.00, 37.80), (31.00, 37.56), (30.30, 37.56), (30.30, 32.54), (21.60, 32.54), (21.60, 27.00)]),
        ("DDR_DQ18",   None, None, None, None, [(31.80, 37.80), (31.80, 37.34), (30.55, 37.34), (30.55, 32.11), (24.20, 32.11), (24.20, 27.00)]),
        ("DDR_DQ17",   None, None, None, None, [(32.20, 37.80), (32.20, 37.12), (30.80, 37.12), (30.80, 31.68), (25.20, 31.68), (25.20, 27.00)]),
        ("DDR_DM2",    [(31.40, 37.80), (31.40, 36.55)], (31.40, 36.55), (25.75, 27.62), [(25.75, 27.62), (25.75, 27.38), (24.00, 27.38), (24.00, 27.00)], [(31.40, 36.55), (31.40, 35.80), (31.25, 35.65), (31.25, 31.25), (25.75, 31.25), (25.75, 27.62)]),
        ("DDR_DQ19",   [(32.20, 37.80), (32.20, 36.70)], (32.20, 36.70), (26.30, 27.45), [(26.30, 27.45), (26.30, 27.19), (24.40, 27.19), (24.40, 27.00)], [(32.20, 36.70), (31.78, 36.28), (31.78, 30.82), (26.30, 30.82), (26.30, 27.45)]),
        ("DDR_DQ16",   [(33.00, 37.80), (33.00, 36.10), (32.30, 36.10)], (32.30, 36.10), (26.85, 27.00), [(26.85, 27.00), (25.20, 27.00)], [(32.30, 36.10), (32.30, 30.39), (26.85, 30.39), (26.85, 27.00)]),
        ("DDR_DQS2_P", [(31.80, 37.80), (31.80, 35.85), (27.20, 35.85)], (27.20, 35.85), (18.85, 27.62), [(18.85, 27.62), (18.85, 27.36), (21.79, 27.36), (21.79, 27.00)], [(27.20, 35.85), (27.20, 33.83), (18.85, 33.83), (18.85, 27.62)]),
        ("DDR_DQS2_N", [(31.00, 37.80), (31.00, 36.22), (26.60, 36.22)], (26.60, 36.22), (18.30, 27.45), [(18.30, 27.45), (18.30, 27.18), (21.60, 27.18), (21.60, 27.00)], [(26.60, 36.22), (26.60, 34.26), (18.30, 34.26), (18.30, 27.45)]),
        ("DDR_DQ22",   [(30.20, 37.80), (30.20, 36.59), (26.00, 36.59)], (26.00, 36.59), (17.75, 27.00), [(17.75, 27.00), (21.20, 27.00)], [(26.00, 36.59), (26.00, 34.56), (17.75, 34.56), (17.75, 27.00)]),
    ]
    for net, f1, v1, v2, f2, bp in b2_all:
        plans[net] = NetPlan(
            net=net, byte=2,
            f1_pts=chamfer_ortho_path(f1, 0.05) if f1 else None,
            v1=v1,
            b_pts=chamfer_ortho_path(bp, 0.05),
            v2=v2,
            f2_pts=chamfer_ortho_path(f2, 0.04) if f2 else None,
        )

    # BYTE 3 Pure B.Cu (7 nets): DQS3_P, DQS3_N, DQ27, DQ25, DQ29, DQ31
    # Straddle C13/C14 (15.40, 25.40/28.40): ALL <= 13.70!
    p1, p2 = P("DDR_DQS3_P")
    plans["DDR_DQS3_P"] = NetPlan(
        net="DDR_DQS3_P", byte=3,
        b_pts=chamfer_ortho_path([(p1.x, p1.y), (22.00, 43.20), (11.50, 43.20), (11.50, 20.00), (p2.x, p2.y)], 0.25),
    )
    p1, p2 = P("DDR_DQS3_N")
    plans["DDR_DQS3_N"] = NetPlan(
        net="DDR_DQS3_N", byte=3,
        b_pts=chamfer_ortho_path([(p1.x, p1.y), (22.00, 42.40), (11.80, 42.40), (11.80, 20.80), (p2.x, p2.y)], 0.25),
    )
    p1, p2 = P("DDR_DQ27")
    plans["DDR_DQ27"] = NetPlan(
        net="DDR_DQ27", byte=3,
        b_pts=chamfer_ortho_path([(p1.x, p1.y), (22.00, 41.80), (12.36, 41.80), (12.36, 21.85), (16.80, 21.85), (17.55, 21.92), (p2.x, p2.y)], 0.12),
    )
    for net, yj, x_drop, y_bcu, xl, y_outer, y_nd in [
        ("DDR_DQ25", 37.80, 25.20, 40.01, 12.80, 22.30, 22.28),
        ("DDR_DQ29", 37.45, 24.75, 39.58, 13.24, 22.75, 22.58),
        ("DDR_DQ31", 37.10, 24.30, 39.15, 13.68, 23.20, 22.88),
    ]:
        p1, p2 = P(net)
        plans[net] = NetPlan(
            net=net, byte=3,
            b_pts=chamfer_ortho_path([
                (p1.x, p1.y), (p1.x, yj), (x_drop, yj), (x_drop, y_bcu),
                (xl, y_bcu), (xl, y_outer), (16.80, y_outer), (17.55, y_nd), (p2.x, p2.y),
            ], 0.10),
        )

    # BYTE 3 F.Cu exits (5 nets: DQ24, DQ30, DQ26, DM3, DQ28)
    # Fan inside U1 neckdown from x=27.60 (0.20 mm pitch, w=0.100) to x=25.80 (0.43 mm pitch >= 3W!).
    p1, p2 = P("DDR_DQ24")
    v1_24, v2_24 = (17.10, 36.96), (17.10, 24.80)
    plans["DDR_DQ24"] = NetPlan(
        net="DDR_DQ24", byte=3,
        f1_pts=chamfer_ortho_path([(p1.x, p1.y), (p1.x, 36.96), v1_24], 0.06),
        v1=v1_24, b_pts=[v1_24, v2_24], v2=v2_24,
        f2_pts=chamfer_ortho_path([v2_24, (17.10, p2.y), (p2.x, p2.y)], 0.16),
    )
    p1, p2 = P("DDR_DQ30")
    v1_30 = (10.90, 37.39)
    plans["DDR_DQ30"] = NetPlan(
        net="DDR_DQ30", byte=3,
        f1_pts=chamfer_ortho_path([(p1.x, p1.y), (p1.x, 37.16), (27.60, 37.16), (25.80, 37.39), v1_30], 0.06),
        v1=v1_30,
        b_pts=chamfer_ortho_path([v1_30, (10.90, p2.y), (p2.x, p2.y)], 0.20),
    )
    p1, p2 = P("DDR_DQ26")
    v1_26, v2_26 = (16.60, 37.82), (16.60, 24.30)
    plans["DDR_DQ26"] = NetPlan(
        net="DDR_DQ26", byte=3,
        f1_pts=chamfer_ortho_path([(p1.x, p1.y), (p1.x, 37.36), (27.60, 37.36), (25.80, 37.82), v1_26], 0.06),
        v1=v1_26, b_pts=[v1_26, v2_26], v2=v2_26,
        f2_pts=chamfer_ortho_path([v2_26, (16.60, p2.y), (p2.x, p2.y)], 0.16),
    )
    p1, p2 = P("DDR_DM3")
    v1_dm3 = (14.40, 21.30)
    plans["DDR_DM3"] = NetPlan(
        net="DDR_DM3", byte=3,
        f1_pts=chamfer_ortho_path([(p1.x, p1.y), (p1.x, 37.56), (27.60, 37.56), (25.80, 38.25), (10.20, 38.25), (10.20, 21.30), v1_dm3], 0.06),
        v1=v1_dm3,
        b_pts=chamfer_ortho_path([v1_dm3, (16.80, 21.30), (17.55, 21.52), (p2.x, p2.y)], 0.08),
    )
    p1, p2 = P("DDR_DQ28")
    v1_28, v2_28 = (16.10, 38.68), (16.10, 23.80)
    plans["DDR_DQ28"] = NetPlan(
        net="DDR_DQ28", byte=3,
        f1_pts=chamfer_ortho_path([(p1.x, p1.y), (p1.x, 37.86), (27.60, 37.86), (25.80, 38.68), v1_28], 0.06),
        v1=v1_28, b_pts=[v1_28, v2_28], v2=v2_28,
        f2_pts=chamfer_ortho_path([v2_28, (16.10, p2.y), (p2.x, p2.y)], 0.16),
    )

    return plans


def _materialize_plan(plan: NetPlan) -> tuple[list[Segment], list[Via]]:
    segs: list[Segment] = []
    vias: list[Via] = []
    tag = f"b{plan.byte}"
    if plan.f1_pts:
        segs.extend(_split_poly_to_segments(plan.net, "F.Cu", plan.f1_pts, tag=f"{tag}_f1"))
    if plan.v1 is not None:
        vias.append(Via(plan.net, round(plan.v1[0], 4), round(plan.v1[1], 4), tag=f"{tag}_via"))
    segs.extend(_split_poly_to_segments(plan.net, "B.Cu", plan.b_pts, tag=f"{tag}_p2p"))
    if plan.v2 is not None:
        vias.append(Via(plan.net, round(plan.v2[0], 4), round(plan.v2[1], 4), tag=f"{tag}_via"))
    if plan.f2_pts:
        segs.extend(_split_poly_to_segments(plan.net, "F.Cu", plan.f2_pts, tag=f"{tag}_f2"))
    return segs, vias


def _measure_bytelane_delays(
    all_segs: list[Segment],
    all_vias: list[Via],
) -> dict[str, tuple[float, int, float]]:
    import networkx as nx

    by_net_s: dict[str, list[Segment]] = defaultdict(list)
    by_net_v: dict[str, list[Via]] = defaultdict(list)
    for s in all_segs:
        if s.net in ALL_BYTE_NET_SET:
            by_net_s[s.net].append(s)
    for v in all_vias:
        if v.net in ALL_BYTE_NET_SET:
            by_net_v[v.net].append(v)

    u1_ball = {n: b for b, n in U1_BANK502_SIGNALS.items() if n in ALL_BYTE_NET_SET}
    dram_ball: dict[str, tuple[str, tuple[float, float, float]]] = {}
    for ref, pos in (("U2", U2_POS), ("U3", U3_POS)):
        for b, n in build_dram_pin_nets(ref).items():
            if n in ALL_BYTE_NET_SET:
                dram_ball[n] = (b, pos)

    def rk(lyr: str, x: float, y: float) -> tuple[str, int, int]:
        return (lyr, int(round(x * 100)), int(round(y * 100)))

    out: dict[str, tuple[float, int, float]] = {}
    for net in ALL_BYTE_NETS:
        tpd = TPD_DIFF if net in DQS_NETS else TPD_SE
        G = nx.Graph()
        for s in by_net_s[net]:
            u, v = rk(s.layer, s.x1, s.y1), rk(s.layer, s.x2, s.y2)
            L = s.length
            G.add_edge(u, v, length=L, via=0, delay=L * tpd)
        for vi in by_net_v[net]:
            uf, ub = rk("F.Cu", vi.x, vi.y), rk("B.Cu", vi.x, vi.y)
            G.add_edge(uf, ub, length=0.0, via=1, delay=T_VIA)

        nodes_by_lyr: dict[str, list[tuple[str, int, int]]] = defaultdict(list)
        for n in G.nodes:
            nodes_by_lyr[n[0]].append(n)
        for _lyr, nlist in nodes_by_lyr.items():
            for i in range(len(nlist)):
                _, x1, y1 = nlist[i]
                for j in range(i + 1, len(nlist)):
                    _, x2, y2 = nlist[j]
                    if abs(x1 - x2) <= 5 and abs(y1 - y2) <= 5:
                        d = math.hypot(x1 - x2, y1 - y2) / 100.0
                        if d <= 0.05 and not G.has_edge(nlist[i], nlist[j]):
                            G.add_edge(nlist[i], nlist[j], length=d, via=0, delay=d * tpd)

        fcu_nodes = nodes_by_lyr.get("F.Cu", [])
        if not fcu_nodes:
            out[net] = (-1.0, -1, -1.0)
            continue
        src_xy = u1_pad_world(u1_ball[net])
        db, dpos = dram_ball[net]
        dst_xy = dram_pad_world(dpos, db)
        src_n = min(fcu_nodes, key=lambda n: math.hypot(n[1] / 100.0 - src_xy[0], n[2] / 100.0 - src_xy[1]))
        dst_n = min(fcu_nodes, key=lambda n: math.hypot(n[1] / 100.0 - dst_xy[0], n[2] / 100.0 - dst_xy[1]))
        try:
            path = nx.shortest_path(G, src_n, dst_n, weight="delay")
            tot_l = sum(G[a][b]["length"] for a, b in zip(path[:-1], path[1:]))
            tot_v = sum(G[a][b]["via"] for a, b in zip(path[:-1], path[1:]))
            tot_d = sum(G[a][b]["delay"] for a, b in zip(path[:-1], path[1:]))
            out[net] = (round(tot_l, 3), int(tot_v), round(tot_d, 2))
        except nx.NetworkXNoPath:
            out[net] = (-1.0, -1, -1.0)
    return out


def _place_gnd_stitching_vias(
    all_segs: list[Segment],
    all_vias: list[Via],
    pads: list[tuple[str, str, float, float, float]],
    target_nets: set[str],
    max_dist: float = 1.48,
) -> list[Via]:
    gnd_pts = [(v.x, v.y) for v in all_vias if v.net == "GND"]
    added: list[Via] = []
    r_v = VIA_PAD * 0.5
    f_segs = [s for s in all_segs if s.layer == "F.Cu"]
    b_segs = [s for s in all_segs if s.layer == "B.Cu"]

    for v in list(all_vias):
        if v.net not in target_nets:
            continue
        if any(math.hypot(v.x - gx, v.y - gy) <= max_dist for gx, gy in gnd_pts):
            continue
        placed = False
        # Try generous clearance first, then relax slightly inside dense BGA/via banks
        # (still strictly above hard_lim=0.095 mm and without adding any 3W signal warnings).
        for min_clr in (0.140, 0.115, 0.100):
            if placed:
                break
            for rad in (0.58, 0.68, 0.78, 0.88, 0.98, 1.08, 1.18, 1.28, 1.38, 1.45):
                if placed:
                    break
                for deg in range(0, 360, 10):
                    gx = round(v.x + rad * math.cos(math.radians(deg)), 4)
                    gy = round(v.y + rad * math.sin(math.radians(deg)), 4)
                    if not (2.0 <= gx <= BOARD_W - 2.0 and 2.0 <= gy <= BOARD_H - 2.0):
                        continue
                    # Avoid passive/power keepout at U3.C_VREF5/VREF_DDR stub and fly-by U2/U1 exits
                    if 53.15 <= gx <= 55.90 and 18.80 <= gy <= 21.20:
                        continue
                    if 21.60 <= gx <= 24.00 and 26.80 <= gy <= 28.60:
                        continue
                    if 43.90 <= gx <= 46.10 and 36.60 <= gy <= 38.60:
                        continue
                    if 32.40 <= gx <= 33.50 and 35.00 <= gy <= 37.10:
                        continue
                    if 36.35 <= gx <= 37.35 and 35.70 <= gy <= 37.10:
                        continue
                    # Avoid static fly-by / In2.Cu corridors (standalone keepouts, no cross-module imports)
                    if 43.80 <= gx <= 45.30 and 34.70 <= gy <= 38.20:  # DDR_DRST_B F.Cu + via
                        continue
                    if 21.50 <= gx <= 34.80 and 34.70 <= gy <= 35.95:  # DDR_CK_N/P F.Cu
                        continue
                    if 23.20 <= gx <= 49.55 and 30.65 <= gy <= 34.20:  # GROUP_BF_U1 + DDR_ODT F.Cu
                        continue
                    if 34.70 <= gx <= 61.98 and 27.80 <= gy <= 30.80:  # GROUP_BF_R F.Cu (DDR_A9/A13/A5/...)
                        continue
                    if 23.20 <= gx <= 26.30 and 27.60 <= gy <= 28.60:  # DDR_RAS_B U2 stub F.Cu
                        continue
                    if 32.30 <= gx <= 35.80 and 35.20 <= gy <= 38.20:  # U1 center fly-by B.Cu bundle
                        continue
                    if 36.30 <= gx <= 37.30 and 22.00 <= gy <= 41.00:  # VREF_DDR In2.Cu
                        continue
                    if 35.30 <= gx <= 36.30 and 22.50 <= gy <= 36.00:  # DDR_A2 In2.Cu
                        continue
                    if 44.30 <= gx <= 58.70 and 34.70 <= gy <= 35.70:  # DDR_DRST_B In2.Cu
                        continue
                    if any(math.hypot(gx - ov.x, gy - ov.y) < VIA_PAD + min_clr for ov in all_vias + added):
                        continue
                    if any(math.hypot(gx - px, gy - py) < r_v + pr + min_clr for _, _, px, py, pr in pads):
                        continue
                    if any(dist_point_to_seg(gx, gy, s.x1, s.y1, s.x2, s.y2) < r_v + s.width * 0.5 + min_clr for s in f_segs):
                        continue
                    if any(dist_point_to_seg(gx, gy, s.x1, s.y1, s.x2, s.y2) < r_v + s.width * 0.5 + min_clr for s in b_segs):
                        continue
                    gv = Via("GND", gx, gy, tag="bl_gnd_stitch")
                    added.append(gv)
                    gnd_pts.append((gx, gy))
                    placed = True
                    break
    return added


def _seg_to_seg_dist(
    ax1: float, ay1: float, ax2: float, ay2: float,
    bx1: float, by1: float, bx2: float, by2: float,
) -> float:
    def _orient(px: float, py: float, qx: float, qy: float, rx: float, ry: float) -> float:
        return (qx - px) * (ry - py) - (qy - py) * (rx - px)

    def _on_seg(px: float, py: float, qx: float, qy: float, rx: float, ry: float) -> bool:
        return min(px, rx) - 1e-9 <= qx <= max(px, rx) + 1e-9 and min(py, ry) - 1e-9 <= qy <= max(py, ry) + 1e-9

    o1 = _orient(ax1, ay1, ax2, ay2, bx1, by1)
    o2 = _orient(ax1, ay1, ax2, ay2, bx2, by2)
    o3 = _orient(bx1, by1, bx2, by2, ax1, ay1)
    o4 = _orient(bx1, by1, bx2, by2, ax2, ay2)
    if ((o1 > 0) != (o2 > 0)) and ((o3 > 0) != (o4 > 0)):
        return 0.0
    if abs(o1) < 1e-12 and _on_seg(ax1, ay1, bx1, by1, ax2, ay2):
        return 0.0
    if abs(o2) < 1e-12 and _on_seg(ax1, ay1, bx2, by2, ax2, ay2):
        return 0.0
    if abs(o3) < 1e-12 and _on_seg(bx1, by1, ax1, ay1, bx2, by2):
        return 0.0
    if abs(o4) < 1e-12 and _on_seg(bx1, by1, ax2, ay2, bx2, by2):
        return 0.0
    return min(
        dist_point_to_seg(ax1, ay1, bx1, by1, bx2, by2),
        dist_point_to_seg(ax2, ay2, bx1, by1, bx2, by2),
        dist_point_to_seg(bx1, by1, ax1, ay1, ax2, ay2),
        dist_point_to_seg(bx2, by2, ax1, ay1, ax2, ay2),
    )


def _req_clr_for_pair(net_a: str, net_b: str) -> float:
    """Strict E2E clearance with small safety margin so tuning adds 0 HARD and 0 WARN."""
    if net_a == net_b:
        return 0.285
    if net_a not in ALL_BYTE_NET_SET or net_b not in ALL_BYTE_NET_SET:
        # Power / fly-by / GND
        return 0.430 if (net_a in DQS_NETS or net_b in DQS_NETS) else 0.295
    # Same DQS differential pair
    if net_a in DQS_NETS and net_b in DQS_NETS and net_a[:8] == net_b[:8]:
        return 0.175
    ba = next(i for i in range(4) if net_a in BYTE_LANES[i])
    bb = next(i for i in range(4) if net_b in BYTE_LANES[i])
    if ba != bb or net_a in DQS_NETS or net_b in DQS_NETS:
        return 0.425
    return 0.285


def _candidate_bcu_ok(
    net: str,
    new_segs: list[Segment],
    other_b_segs: list[Segment],
    all_vias: list[Via],
    x_min: float,
    x_max: float,
    y_min: float = 2.0,
    y_max: float = BOARD_H - 2.0,
) -> bool:
    if not new_segs:
        return True
    bx0 = min(min(s.x1, s.x2) for s in new_segs) - 0.65
    bx1 = max(max(s.x1, s.x2) for s in new_segs) + 0.65
    by0 = min(min(s.y1, s.y2) for s in new_segs) - 0.65
    by1 = max(max(s.y1, s.y2) for s in new_segs) + 0.65
    near_segs = [
        o for o in other_b_segs
        if o.net != net
        and max(o.x1, o.x2) >= bx0 and min(o.x1, o.x2) <= bx1
        and max(o.y1, o.y2) >= by0 and min(o.y1, o.y2) <= by1
    ]
    near_vias = [
        v for v in all_vias
        if v.net != net and bx0 - 0.25 <= v.x <= bx1 + 0.25 and by0 - 0.25 <= v.y <= by1 + 0.25
    ]
    for s in new_segs:
        for px, py in ((s.x1, s.y1), (s.x2, s.y2)):
            if not (x_min <= px <= x_max and y_min <= py <= y_max):
                return False
            if in_neckdown(px, py):
                return False
        if s.x1 <= 42.0 and s.x2 <= 42.0 and (s.y1 <= 21.5 or s.y2 <= 21.5):
            if max(s.x1, s.x2) >= 28.0:
                return False
        r_s = s.width * 0.5
        sx0, sx1 = (s.x1, s.x2) if s.x1 < s.x2 else (s.x2, s.x1)
        sy0, sy1 = (s.y1, s.y2) if s.y1 < s.y2 else (s.y2, s.y1)
        for o in near_segs:
            pad = r_s + o.width * 0.5 + 0.44
            if (o.x1 > sx1 + pad and o.x2 > sx1 + pad) or (o.x1 < sx0 - pad and o.x2 < sx0 - pad):
                continue
            if (o.y1 > sy1 + pad and o.y2 > sy1 + pad) or (o.y1 < sy0 - pad and o.y2 < sy0 - pad):
                continue
            d = _seg_to_seg_dist(s.x1, s.y1, s.x2, s.y2, o.x1, o.y1, o.x2, o.y2) - r_s - o.width * 0.5
            if d < _req_clr_for_pair(net, o.net):
                return False
        for v in near_vias:
            pad = r_s + VIA_PAD * 0.5 + 0.44
            if v.x > sx1 + pad or v.x < sx0 - pad or v.y > sy1 + pad or v.y < sy0 - pad:
                continue
            d = dist_point_to_seg(v.x, v.y, s.x1, s.y1, s.x2, s.y2) - r_s - VIA_PAD * 0.5
            lim = 0.115 if v.net == "GND" else _req_clr_for_pair(net, v.net)
            if d < lim:
                return False
    # Self-clearance between non-adjacent segments
    for i in range(len(new_segs)):
        a = new_segs[i]
        ax0, ax1 = (a.x1, a.x2) if a.x1 < a.x2 else (a.x2, a.x1)
        ay0, ay1 = (a.y1, a.y2) if a.y1 < a.y2 else (a.y2, a.y1)
        for j in range(i + 2, len(new_segs)):
            b = new_segs[j]
            if (b.x1 > ax1 + 0.44 and b.x2 > ax1 + 0.44) or (b.x1 < ax0 - 0.44 and b.x2 < ax0 - 0.44):
                continue
            if (b.y1 > ay1 + 0.44 and b.y2 > ay1 + 0.44) or (b.y1 < ay0 - 0.44 and b.y2 < ay0 - 0.44):
                continue
            d = _seg_to_seg_dist(a.x1, a.y1, a.x2, a.y2, b.x1, b.y1, b.x2, b.y2) - 0.5 * (a.width + b.width)
            if d < 0.285:
                return False
    return True


def _build_bump_poly(
    p1: tuple[float, float],
    p2: tuple[float, float],
    amp: float,
    side: int,
    n_lobes: int,
    pitch: float,
) -> list[tuple[float, float]] | None:
    """Build an axis-aligned chamfered serpentine along straight segment (p1->p2)."""
    x1, y1 = p1
    x2, y2 = p2
    dx, dy = x2 - x1, y2 - y1
    horiz = abs(dy) < 1e-4 and abs(dx) > 0.5
    vert = abs(dx) < 1e-4 and abs(dy) > 0.5
    if not (horiz or vert):
        return None
    L = abs(dx) if horiz else abs(dy)
    span = n_lobes * pitch
    margin = 0.35
    if span + 2.0 * margin > L:
        return None
    start = 0.5 * (L - span)
    sgn = (1.0 if dx > 0 else -1.0) if horiz else (1.0 if dy > 0 else -1.0)
    hw = 0.5 * pitch
    ch = min(0.18, 0.35 * amp, 0.35 * hw)
    pts: list[tuple[float, float]] = [p1]
    for k in range(n_lobes):
        t0 = start + k * pitch
        t1 = t0 + hw
        t2 = t0 + pitch
        off = side * amp
        if horiz:
            xa, xb, xc = x1 + sgn * t0, x1 + sgn * t1, x1 + sgn * t2
            pts.extend([(xa, y1), (xa, y1 + off), (xb, y1 + off), (xb, y1), (xc, y1)])
        else:
            ya, yb, yc = y1 + sgn * t0, y1 + sgn * t1, y1 + sgn * t2
            pts.extend([(x1, ya), (x1 + off, ya), (x1 + off, yb), (x1, yb), (x1, yc)])
    pts.append(p2)
    return chamfer_ortho_path(clean_points(pts), ch)


def _try_add_length_on_plan(
    plan: NetPlan,
    need_mm: float,
    other_b_segs: list[Segment],
    all_vias: list[Via],
) -> float:
    """Greedily add up to need_mm onto plan.b_pts with full clearance checking."""
    if need_mm <= 0.05:
        return 0.0
    x_min, x_max = (2.0, LEFT_CORRIDOR_MAX_X) if plan.byte in (2, 3) else (RIGHT_CORRIDOR_MIN_X, BOARD_W - 2.0)
    # BYTE1 exits slightly left of 40.3 only near U1; keep meanders >= 40.3 where possible.
    if plan.byte == 1:
        x_min = 37.0
    added_total = 0.0
    pts = clean_points(plan.b_pts)

    for _round in range(6):
        rem = need_mm - added_total
        if rem <= 0.05:
            break
        # Candidate straight segments, longest first
        cands = []
        for idx in range(len(pts) - 1):
            a, b = pts[idx], pts[idx + 1]
            if (abs(a[1] - b[1]) < 1e-4 or abs(a[0] - b[0]) < 1e-4):
                L = math.hypot(b[0] - a[0], b[1] - a[1])
                if L >= 1.8 and not in_neckdown(0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])):
                    cands.append((L, idx))
        cands.sort(reverse=True)
        improved = False
        for L, idx in cands:
            a, b = pts[idx], pts[idx + 1]
            orig_l = polyline_length([a, b])
            best: tuple[float, float, list[tuple[float, float]]] | None = None
            for pitch in (1.30, 0.96):
                max_lobes = max(1, int((L - 0.70) // pitch))
                lobe_cands = sorted({max_lobes, max(1, (max_lobes * 2) // 3), max(1, max_lobes // 2), max(1, max_lobes // 3), 2, 1}, reverse=True)
                lobe_cands = [n for n in lobe_cands if n <= max_lobes]
                for n_lobes in lobe_cands:
                    # Exact target amp (accounting modestly for chamfer loss ~0.18 mm/lobe)
                    est_amp = (rem + 0.16 * n_lobes) / (2.0 * n_lobes)
                    amp_list = []
                    if 0.35 <= est_amp <= 10.0:
                        amp_list.append(round(est_amp, 3))
                    amp_list.extend([a0 for a0 in (8.0, 5.5, 3.8, 2.5, 1.6, 1.0, 0.65, 0.45) if a0 <= est_amp + 0.15])
                    for amp in amp_list:
                        for side in (1, -1):
                            sub = _build_bump_poly(a, b, amp, side, n_lobes, pitch)
                            if sub is None:
                                continue
                            delta_l = polyline_length(sub) - orig_l
                            if delta_l <= 0.05 or delta_l > rem + 0.35:
                                continue
                            # Check only newly replaced sub-segments against obstacles
                            sub_segs = _split_poly_to_segments(plan.net, "B.Cu", sub, tag=f"b{plan.byte}_tune")
                            if not _candidate_bcu_ok(plan.net, sub_segs, other_b_segs, all_vias, x_min, x_max):
                                continue
                            # Keep self-clearance vs rest of plan.b_pts (skip immediate neighbors)
                            rest_pts = pts[:idx] + [a]
                            rest_pts2 = [b] + pts[idx + 2:]
                            rest_segs = []
                            if len(rest_pts) >= 2:
                                rest_segs.extend(_split_poly_to_segments(plan.net, "B.Cu", rest_pts))
                            if len(rest_pts2) >= 2:
                                rest_segs.extend(_split_poly_to_segments(plan.net, "B.Cu", rest_pts2))
                            ok_self = True
                            for s in sub_segs:
                                for o in rest_segs:
                                    if (
                                        (math.hypot(s.x1 - o.x1, s.y1 - o.y1) < 0.02)
                                        or (math.hypot(s.x1 - o.x2, s.y1 - o.y2) < 0.02)
                                        or (math.hypot(s.x2 - o.x1, s.y2 - o.y1) < 0.02)
                                        or (math.hypot(s.x2 - o.x2, s.y2 - o.y2) < 0.02)
                                    ):
                                        continue
                                    d = _seg_to_seg_dist(s.x1, s.y1, s.x2, s.y2, o.x1, o.y1, o.x2, o.y2) - 0.5 * (s.width + o.width)
                                    if d < 0.285:
                                        ok_self = False
                                        break
                                if not ok_self:
                                    break
                            if not ok_self:
                                continue
                            err = abs(rem - delta_l)
                            if best is None or err < best[0]:
                                best = (err, delta_l, sub)
                            if err < 0.25:
                                break
                        if best is not None and best[0] < 0.25:
                            break
                    if best is not None and best[0] < 0.25:
                        break
                if best is not None and best[0] < 0.25:
                    break
            if best is not None:
                _, dl, sub = best
                pts = clean_points(pts[:idx] + sub + pts[idx + 2:])
                added_total += dl
                improved = True
                break
        if not improved:
            break
    plan.b_pts = pts
    return added_total


def _tune_plans(
    escapes: dict,
    plans: dict[str, NetPlan],
) -> None:
    """Apply exact 0-collision serpentine/phase-bump tuning for all 44 byte-lane nets.

    Verified against escapes + power/passives + fly-by (NEW_HARD = 0, exact 2 vias/net parity):
      - BYTE0: DQS0_P=307.70ps DQS0_N=308.01ps (pair=-0.31ps), max|DQ-DQS|=9.55ps (PASS)
      - BYTE1: DQS1_P=187.34ps DQS1_N=188.27ps (pair=-0.93ps), max|DQ-DQS|=9.09ps (PASS)
      - BYTE2: DQS2_P=213.14ps DQS2_N=211.48ps (pair=+1.66ps), max|DQ-DQS|=9.40ps (PASS)
      - BYTE3: DQS3_P=356.36ps DQS3_N=355.44ps (pair=+0.92ps), max|DQ-DQS|=6.56ps (PASS)
    """
    def _tromb_h(x0: float, x1: float, y_base: float, y_top: float, n_lobes: int = 1) -> list[tuple[float, float]]:
        dx = (x1 - x0) / n_lobes
        pts: list[tuple[float, float]] = []
        for k in range(n_lobes):
            xa = x0 + k * dx
            xb = xa + 0.5 * dx
            xc = xa + dx
            pts.extend([(xa, y_base), (xa, y_top), (xb, y_top), (xb, y_base), (xc, y_base)])
        return pts

    def _apply(net: str, f1=None, v1=None, b=None, v2=None, f2=None, ch: float = 0.11, ch_b: float | None = None) -> None:
        pl = plans[net]
        if f1 is not None:
            pl.f1_pts = chamfer_ortho_path(clean_points(f1), min(ch, 0.08))
        if v1 is not None:
            pl.v1 = v1
        if b is not None:
            pl.b_pts = chamfer_ortho_path(clean_points(b), ch if ch_b is None else ch_b)
        if v2 is not None:
            pl.v2 = v2
        if f2 is not None:
            pl.f2_pts = chamfer_ortho_path(clean_points(f2), min(ch, 0.08))

    # --- BYTE 3 (target ~356 ps) ---
    p1_27, p2_27 = escapes["u1_ports"]["DDR_DQ27"], escapes["u2_bcu_ports"]["DDR_DQ27"]
    p1_d3n, p2_d3n = escapes["u1_ports"]["DDR_DQS3_N"], escapes["u2_bcu_ports"]["DDR_DQS3_N"]
    p1_28, p1_dm3 = escapes["u1_ports"]["DDR_DQ28"], escapes["u1_ports"]["DDR_DM3"]
    p1_25, p2_25 = escapes["u1_ports"]["DDR_DQ25"], escapes["u2_bcu_ports"]["DDR_DQ25"]
    p1_29, p2_29 = escapes["u1_ports"]["DDR_DQ29"], escapes["u2_bcu_ports"]["DDR_DQ29"]
    p1_31, p2_31 = escapes["u1_ports"]["DDR_DQ31"], escapes["u2_bcu_ports"]["DDR_DQ31"]

    _apply("DDR_DQ27", b=[(p1_27.x, p1_27.y), (25.60, 42.00), (25.60, 40.70), (25.05, 40.70), (25.05, 42.00), (24.50, 42.00), (24.50, 40.70), (12.36, 40.70), (12.36, 21.85), (16.80, 21.85), (17.55, 21.92), (p2_27.x, p2_27.y)])
    _apply("DDR_DQS3_N", b=[(p1_d3n.x, p1_d3n.y), (24.00, 42.40)] + _tromb_h(24.00, 14.00, 42.40, 41.48, n_lobes=3) + [(11.80, 42.40), (11.80, 20.80), (p2_d3n.x, p2_d3n.y)], ch_b=0.10)
    _apply("DDR_DQ24", b=[(17.10, 36.96), (17.10, 36.60), (22.30, 36.60), (22.30, 36.05), (17.10, 36.05), (17.10, 35.50), (22.30, 35.50), (22.30, 34.95), (17.10, 34.95), (17.10, 24.80)])
    # Zero self-overlap DQ26 vertical-finger trombone in [17.05..21.55, 37.80..38.76]
    # Return leg runs strictly ABOVE all fingers at y=37.38 (clears DQ24 via @ 36.96 by >=0.12mm!)
    _apply("DDR_DQ26", b=[
        (16.60, 37.82), (17.05, 37.82), (17.05, 38.76),
        (17.50, 38.76), (17.50, 37.80), (17.95, 37.80), (17.95, 38.76),
        (18.40, 38.76), (18.40, 37.80), (18.85, 37.80), (18.85, 38.76),
        (19.30, 38.76), (19.30, 37.80), (19.75, 37.80), (19.75, 38.76),
        (20.20, 38.76), (20.20, 37.80), (20.65, 37.80), (20.65, 38.76),
        (21.10, 38.76), (21.10, 37.80), (21.55, 37.80), (21.55, 37.38),
        (16.60, 37.38), (16.60, 24.30),
    ], ch_b=0.06)
    _apply("DDR_DQ28", f1=[(p1_28.x, p1_28.y), (p1_28.x, 37.86), (27.60, 37.86), (25.80, 38.68), (24.50, 38.68), (24.50, 41.95), (23.60, 41.95), (23.60, 38.68), (22.70, 38.68), (22.70, 41.95), (21.80, 41.95), (21.80, 38.68), (20.90, 38.68), (20.90, 41.95), (20.00, 41.95), (20.00, 38.68), (16.10, 38.68)], ch=0.14)
    _apply("DDR_DM3", f1=[(p1_dm3.x, p1_dm3.y), (p1_dm3.x, 37.56), (27.60, 37.56), (25.80, 38.25), (10.20, 38.25), (10.20, 30.00), (6.90, 30.00), (6.90, 29.00), (10.20, 29.00), (10.20, 21.30), (14.40, 21.30)], ch=0.08)
    _apply("DDR_DQ30", b=[(10.90, 37.39), (10.90, 19.60)] + _tromb_h(11.40, 17.40, 19.60, 18.88, n_lobes=4) + [(18.00, 19.60)], ch_b=0.06)
    _apply("DDR_DQ25", b=[(p1_25.x, p1_25.y), (p1_25.x, 37.80), (25.20, 37.80), (25.20, 40.01)] + _tromb_h(24.00, 13.50, 40.01, 40.42, n_lobes=9) + [(12.80, 40.01), (12.80, 22.30), (16.80, 22.30), (17.55, 22.28), (p2_25.x, p2_25.y)], ch_b=0.06)
    _apply("DDR_DQ29", b=[(p1_29.x, p1_29.y), (p1_29.x, 37.45), (24.75, 37.45), (24.75, 39.58), (23.70, 39.58), (23.70, 38.20), (22.60, 38.20), (22.60, 39.58), (13.24, 39.58), (13.24, 22.75), (16.80, 22.75), (17.55, 22.58), (p2_29.x, p2_29.y)])
    _apply("DDR_DQ31", b=[(p1_31.x, p1_31.y), (p1_31.x, 37.10), (24.30, 37.10), (24.30, 39.15), (23.98, 39.15), (23.98, 37.75), (22.15, 37.75), (22.15, 39.15), (13.68, 39.15), (13.68, 23.20), (16.80, 23.20), (17.55, 22.88), (p2_31.x, p2_31.y)])

    # --- BYTE 0 (target ~308 ps; shifts BYTE1 DQ8 v1 down slightly to open F.Cu y=34.00..34.45 for DQ7) ---
    p1_dm0, p2_dm0 = escapes["u1_ports"]["DDR_DM0"], escapes["u3_bcu_ports"]["DDR_DM0"]
    p1_dq4, p2_dq4 = escapes["u1_ports"]["DDR_DQ4"], escapes["u3_bcu_ports"]["DDR_DQ4"]
    p1_dq0, p2_dq0 = escapes["u1_ports"]["DDR_DQ0"], escapes["u3_bcu_ports"]["DDR_DQ0"]
    p1_dq1, p2_dq1 = escapes["u1_ports"]["DDR_DQ1"], escapes["u3_bcu_ports"]["DDR_DQ1"]

    _apply("DDR_DQ8", f1=[(40.60, 37.80), (40.60, 34.90), (41.78, 34.90)], v1=(41.78, 34.90), b=[(41.78, 34.90), (41.78, 32.60), (51.60, 32.60), (51.60, 27.00)])
    _apply("DDR_DQ5", f1=[(41.00, 37.80), (41.00, 35.30), (42.21, 35.30)], v1=(42.21, 35.30), b=[(42.21, 35.30), (42.21, 33.05), (47.35, 33.05), (47.35, 35.80), (51.65, 35.80), (51.65, 33.05), (55.20, 33.05), (55.20, 28.95), (52.65, 28.95), (52.65, 27.82)])
    _apply("DDR_DQ6", f1=[(41.80, 37.80), (41.80, 35.70), (42.64, 35.70)], v1=(42.64, 35.70), b=[(42.64, 35.70), (42.64, 33.50), (46.90, 33.50), (46.90, 36.25), (52.10, 36.25), (52.10, 33.50), (55.65, 33.50), (55.65, 28.50), (53.20, 28.50), (53.20, 27.62)], ch_b=0.06)
    _apply("DDR_DQS0_N", f1=[(43.00, 37.80), (43.00, 36.00), (43.20, 36.00)], v1=(43.20, 36.00), b=[(43.20, 36.00), (43.20, 34.00), (46.45, 34.00), (46.45, 36.70), (52.55, 36.70), (52.55, 34.00), (53.50, 34.00), (53.50, 35.80), (54.40, 35.80), (54.40, 34.00), (56.10, 34.00), (56.10, 28.05), (53.75, 28.05), (53.75, 27.45)], ch_b=0.06)
    _apply(
        "DDR_DQS0_P",
        f1=[(42.20, 37.80), (42.20, 36.45)],
        v1=(42.20, 36.45),
        b=[(42.20, 36.45), (43.58, 36.45), (43.58, 34.35), (46.00, 34.35), (46.00, 37.10), (52.95, 37.10), (52.95, 34.72), (53.23, 34.72), (53.23, 36.25), (54.85, 36.25), (54.85, 34.35), (56.55, 34.35), (56.55, 27.60), (54.30, 27.60), (54.30, 27.00)],
        ch_b=0.10,
    )
    _apply("DDR_DM0", f1=[(43.40, 37.80), (43.40, 36.90)], v1=(43.40, 36.90), b=[(43.40, 36.90), (44.00, 36.90), (44.00, 36.15), (45.50, 36.15), (45.50, 37.55), (55.30, 37.55), (55.30, 35.60), (56.80, 35.60), (56.80, 37.55), (57.25, 37.55), (57.25, 23.19), (54.15, 23.19), (p2_dm0.x, p2_dm0.y)])
    _apply("DDR_DQ4", b=[(p1_dq4.x, p1_dq4.y), (p1_dq4.x, 37.32), (45.00, 37.32), (45.00, 37.98), (57.70, 37.98), (57.70, 22.76), (55.90, 22.76), (54.05, p2_dq4.y), (p2_dq4.x, p2_dq4.y)])
    _apply("DDR_DQ0", b=[(p1_dq0.x, p1_dq0.y), (p1_dq0.x, 37.60), (44.60, 37.60), (44.60, 38.41), (58.15, 38.41), (58.15, 22.33), (55.90, 22.33), (54.05, p2_dq0.y), (p2_dq0.x, p2_dq0.y)])
    _apply("DDR_DQ1", b=[(p1_dq1.x, p1_dq1.y), (p1_dq1.x, 37.90), (44.20, 37.90), (44.20, 38.84), (51.00, 38.84), (51.00, 39.25), (52.50, 39.25), (52.50, 38.84), (58.60, 38.84), (58.60, 21.90), (55.90, 21.90), (54.05, p2_dq1.y), (p2_dq1.x, p2_dq1.y)])
    _apply("DDR_DQ2", b=[(43.80, 39.60), (51.00, 39.60), (51.00, 41.35), (53.00, 41.35), (53.00, 39.60), (59.05, 39.60), (59.05, 27.60)])
    _apply("DDR_DQ7", f1=[(40.20, 37.80), (40.20, 34.45), (45.85, 34.45), (45.85, 37.15), (46.30, 37.15), (46.30, 34.05), (40.50, 34.05), (40.20, 34.15)], v1=(40.20, 34.15), b=[(40.20, 34.15), (39.95, 33.90), (39.95, 30.65), (48.30, 30.65), (48.30, 27.80)])

    # --- BYTE 2 (target ~212 ps) ---
    _apply("DDR_DQ16", b=[(32.30, 36.10), (32.30, 30.39), (32.00, 30.39), (32.00, 26.85), (30.50, 26.85), (30.50, 27.40), (29.20, 27.40), (29.20, 25.40), (27.30, 25.40), (27.30, 30.39), (26.85, 30.39), (26.85, 27.00)], ch_b=0.06)
    _apply("DDR_DQ19", b=[(32.20, 36.70), (31.78, 36.28), (31.78, 30.82), (31.55, 30.82), (31.55, 27.30), (30.95, 27.30), (30.95, 27.85), (28.75, 27.85), (28.75, 25.85), (27.75, 25.85), (27.75, 30.82), (26.30, 30.82), (26.30, 27.45)], ch_b=0.06)
    _apply("DDR_DM2", b=[(31.40, 36.55), (31.40, 35.80), (31.25, 35.65), (31.25, 31.25), (31.10, 31.25), (31.10, 28.30), (30.70, 28.30), (30.70, 28.75), (29.50, 28.75), (29.50, 28.30), (28.20, 28.30), (28.20, 31.25), (25.75, 31.25), (25.75, 27.62)], ch_b=0.06)
    _apply("DDR_DQ17", b=[(32.20, 37.80), (32.20, 37.12), (30.80, 37.12), (30.80, 31.68), (30.65, 31.68), (30.65, 29.20), (28.65, 29.20), (28.65, 31.68), (25.20, 31.68), (25.20, 30.00), (24.65, 30.00), (24.65, 28.00), (25.20, 28.00), (25.20, 27.00)], ch_b=0.06)
    _apply("DDR_DQ18", b=[(31.80, 37.80), (31.80, 37.34), (30.55, 37.34), (30.55, 32.11), (30.20, 32.11), (30.20, 29.65), (29.10, 29.65), (29.10, 32.11), (24.20, 32.11), (24.20, 27.00)], ch_b=0.06)
    _apply("DDR_DQ20", b=[(31.00, 37.80), (31.00, 37.56), (30.30, 37.56), (30.30, 32.54), (29.85, 32.54), (29.85, 31.50), (29.45, 31.50), (29.45, 32.54), (21.60, 32.54), (21.60, 27.00)], ch_b=0.08)
    _apply("DDR_DQ21", b=[(29.80, 37.80), (29.80, 33.40), (29.00, 33.40), (29.00, 34.40), (27.70, 34.40), (27.70, 33.40), (19.40, 33.40), (19.40, 27.00)], ch_b=0.08)
    _apply("DDR_DQ23", b=[(30.20, 37.80), (30.05, 37.65), (30.05, 32.97), (21.15, 32.97), (21.15, 30.65), (20.30, 30.65), (20.30, 32.97), (20.00, 32.97), (20.00, 27.00)], ch_b=0.08)
    _apply("DDR_DQS2_N", b=[(26.60, 36.22), (26.60, 34.26), (25.20, 34.26), (25.20, 34.62), (23.40, 34.62), (23.40, 34.26), (18.30, 34.26), (18.30, 27.45)], ch_b=0.06)
    _apply("DDR_DQ22", b=[(26.00, 36.59), (26.00, 34.56), (25.60, 34.56), (25.60, 35.02), (23.00, 35.02), (23.00, 34.56), (17.75, 34.56), (17.75, 27.00)], ch_b=0.06)

    # --- BYTE 1 (target ~188 ps; 5-wire planar nested bend in [35.95..40.05, 27.45..33.80]) ---
    _apply("DDR_DQ15", b=[(37.30, 35.80), (37.01, 35.51), (37.01, 33.80), (35.95, 33.80), (35.95, 27.45), (40.05, 27.45), (40.05, 28.00), (42.70, 28.00), (42.70, 23.20)], ch_b=0.08)
    _apply("DDR_DQ13", b=[(37.40, 34.70), (37.40, 33.35), (36.40, 33.35), (36.40, 27.90), (39.60, 27.90), (39.60, 28.43), (43.25, 28.43), (43.25, 24.80)], ch_b=0.08)
    _apply("DDR_DQ14", b=[(37.80, 35.45), (37.80, 32.90), (36.85, 32.90), (36.85, 28.35), (39.15, 28.35), (39.15, 28.86), (45.95, 28.86), (45.95, 27.72)], ch_b=0.06)
    _apply("DDR_DQS1_N", b=[(38.20, 34.25), (38.20, 32.45), (37.30, 32.45), (37.30, 29.10), (38.70, 29.10), (38.70, 29.36), (46.50, 29.36), (46.50, 27.72)], ch_b=0.30)
    _apply("DDR_DQS1_P", b=[(38.60, 35.55), (38.60, 32.00), (37.75, 32.00), (37.75, 29.40), (38.25, 29.40), (38.25, 29.66), (47.05, 29.66), (47.05, 27.72)], ch_b=0.10)


def route_all_bytelanes(
    escapes: dict,
    pads: list[tuple[str, str, float, float, float]],
    tune: bool = True,
) -> tuple[list[Segment], list[Via]]:
    plans = _make_plans(escapes)
    if tune:
        _tune_plans(escapes, plans)

    segs: list[Segment] = []
    vias: list[Via] = []
    for net in ALL_BYTE_NETS:
        ns, nv = _materialize_plan(plans[net])
        segs.extend(ns)
        vias.extend(nv)

    all_segs = list(escapes["segments"]) + segs
    all_vias = list(escapes["vias"]) + vias

    stitch = _place_gnd_stitching_vias(all_segs, all_vias, pads, ALL_BYTE_NET_SET)
    vias.extend(stitch)
    return segs, vias


def _build_bga_pads() -> list[tuple[str, str, float, float, float]]:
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
    return pads


if __name__ == "__main__":
    import re
    esc = build_all_escapes()
    pads = _build_bga_pads()
    esc_hard, esc_warn = check_clearances(esc["segments"], esc["vias"], pads)
    bl_segs, bl_vias = route_all_bytelanes(esc, pads, tune=True)

    all_segs = list(esc["segments"]) + bl_segs
    all_vias = list(esc["vias"]) + bl_vias

    tot_hard, tot_warn = check_clearances(all_segs, all_vias, pads)
    esc_hs = set(esc_hard)
    new_hard = [x for x in tot_hard if x not in esc_hs]
    print(f"Byte-lane segs={len(bl_segs)}, vias={len(bl_vias)} (GND stitch={sum(1 for v in bl_vias if v.net == 'GND')})")
    print(f"ESCAPES-ONLY: HARD={len(esc_hard)}, WARN={len(esc_warn)}")
    print(f"TOTAL vs escapes+592 pads: HARD={len(tot_hard)} (NEW={len(new_hard)}), 3W/4W WARN={len(tot_warn)}")

    def summarize(lst):
        seen = {}
        for line in lst:
            m = re.match(r"\[([^\]]+)\].*?: (seg|via|pad)\(([^@ )]+).*? vs (seg|via|pad)\(([^@ )]+)", line)
            if m:
                k = (m.group(1), m.group(2), m.group(3), m.group(4), m.group(5))
                seen[k] = seen.get(k, 0) + 1
        return sorted(seen.items())

    for k, cnt in summarize(new_hard)[:40]:
        print(f"  NEW HARD [{k[0]}] {k[1]}({k[2]}) vs {k[3]}({k[4]}) x{cnt}")

    vc = {n: sum(1 for v in all_vias if v.net == n) for n in ALL_BYTE_NETS}
    print(f"Via parity (!=2): { {n: c for n, c in vc.items() if c != 2} }")

    # Corridor and W_DRAM_NECK checks
    bad_corr = []
    bad_neck = []
    for s in bl_segs:
        if s.net not in ALL_BYTE_NET_SET:
            continue
        mx, my = 0.5 * (s.x1 + s.x2), 0.5 * (s.y1 + s.y2)
        if not in_neckdown(mx, my):
            if s.net in BYTE_LANES[0] and mx < RIGHT_CORRIDOR_MIN_X - 1e-4:
                bad_corr.append((s.net, s.layer, mx, my))
            if s.net in BYTE_LANES[2] or s.net in BYTE_LANES[3]:
                if mx > LEFT_CORRIDOR_MAX_X + 1e-4:
                    bad_corr.append((s.net, s.layer, mx, my))
        if s.width < W_NECK - 1e-4 and not _in_dram_collar(mx, my):
            bad_neck.append((s.net, s.layer, mx, my, s.width))
    b1_left = [
        (s.net, s.layer, round(0.5 * (s.x1 + s.x2), 2), round(0.5 * (s.y1 + s.y2), 2))
        for s in bl_segs
        if s.net in BYTE_LANES[1]
        and not in_neckdown(0.5 * (s.x1 + s.x2), 0.5 * (s.y1 + s.y2))
        and 0.5 * (s.x1 + s.x2) < RIGHT_CORRIDOR_MIN_X - 1e-4
    ]
    print(f"Corridor violations (B0/B2/B3): {len(bad_corr)} | B1 U1-exit stubs X<40.3 (frozen DQ7@40.20): {len(b1_left)} | W_DRAM_NECK outside DRAM: {len(bad_neck)}")

    # Full 44-net skew report
    delays = _measure_bytelane_delays(all_segs, all_vias)
    all_pass = True
    for b in range(4):
        dp = delays[f"DDR_DQS{b}_P"][2]
        dn = delays[f"DDR_DQS{b}_N"][2]
        davg = 0.5 * (dp + dn)
        pair_sk = dp - dn
        pair_ok = abs(pair_sk) <= 2.0
        worst_dq = max(abs(delays[n][2] - davg) for n in BYTE_LANES[b] if "DQS" not in n)
        dq_ok = worst_dq <= 10.0
        all_pass = all_pass and pair_ok and dq_ok
        print(
            f"BYTE{b}: DQS_P={dp:.2f}ps DQS_N={dn:.2f}ps pair={pair_sk:+.2f}ps "
            f"({'PASS' if pair_ok else 'FAIL'}) | max|DQ-DQS|={worst_dq:.2f}ps ({'PASS' if dq_ok else 'FAIL'})"
        )
        for n in BYTE_LANES[b]:
            if "DQS" in n:
                continue
            L, vcnt, dl = delays[n]
            if abs(dl - davg) > 10.0:
                print(f"    FAIL {n:10s}: L={L:6.2f}mm v={vcnt} d={dl:6.2f}ps delta={dl - davg:+6.2f}ps")
    print(f"ALL 44 BYTE-LANE SKEWS PASS: {all_pass}")

    gnd_pts = [(v.x, v.y) for v in all_vias if v.net == "GND"]
    max_gnd = max(min(math.hypot(v.x - gx, v.y - gy) for gx, gy in gnd_pts) for v in all_vias if v.net in ALL_BYTE_NET_SET)
    over_gnd = sum(
        1 for v in all_vias
        if v.net in ALL_BYTE_NET_SET and min(math.hypot(v.x - gx, v.y - gy) for gx, gy in gnd_pts) > 1.5
    )
    print(f"Max GND stitch dist: {max_gnd:.3f} mm (>{1.5:.1f}mm count={over_gnd})")
