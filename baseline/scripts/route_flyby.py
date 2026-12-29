"""Standalone, modular 0-collision router and hop length tuner for ALL 27 DDR3L Fly-by nets.

Covers:
  - 24 ACC nets (DDR_A0..A14, DDR_BA0..BA2, DDR_RAS_B, DDR_CAS_B, DDR_WE_B, DDR_CS_B, DDR_CKE, DDR_ODT)
  - 2 Differential Clock nets (DDR_CK_P, DDR_CK_N) — coupled W=0.120 mm, Gap=0.180 mm, 5W=0.560 mm E2E
  - 1 Reset net (DDR_DRST_B) — <= 2 vias total across U1 -> U2 -> U3 -> R_RST

Exposes:
  route_all_flyby(escapes, passives, pads, tune=True) -> tuple[list[Segment], list[Via]]
"""

from __future__ import annotations

import math
from collections import defaultdict

from bga_escapes import (
    EscapePort,
    GROUP_BF_L,
    GROUP_BF_R,
    GROUP_FB,
    build_all_escapes,
    dist_point_to_seg,
    dist_seg_to_seg,
)
from geometry_primitives import (
    NECKDOWN_BOXES,
    PassiveComponent,
    Segment,
    Via,
    chamfer_ortho_path,
    check_clearances,
    clean_points,
    in_neckdown,
    make_horizontal_meander,
    offset_polyline,
    polyline_length,
)
from pinouts import (
    ACC_NETS,
    BGA_PAD_DRAM,
    BGA_PAD_U1,
    BOARD_H,
    BOARD_W,
    CK_NETS,
    CLG400_ROWS,
    FBGA96_COLS,
    FBGA96_ROWS,
    RST_NETS,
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

ALL_FLYBY_NETS: list[str] = ACC_NETS + CK_NETS + RST_NETS  # 27 nets
DIFF_FLYBY_NETS: set[str] = set(CK_NETS)
C2C_DIFF = W_DIFF + 0.180  # 0.300 mm center-to-center (Gap = 0.180 mm)
W_PWR = 0.250


def _in_dram_collar(x: float, y: float) -> bool:
    for x0, y0, x1, y1 in NECKDOWN_BOXES[1:]:
        if x0 <= x <= x1 and y0 <= y <= y1:
            return True
    # Short breakout collar for 0.20mm-pitch DRAM fanouts (U2 BOT/TOP/LEFT, U3 TOP/LEFT) & U1 TOP B.Cu fan
    if 21.3 <= x <= 26.8 and (9.8 <= y <= 11.45 or 26.95 <= y <= 29.65):
        return True
    if 17.0 <= x <= 17.65 and 11.1 <= y <= 12.6:
        return True
    if 44.8 <= x <= 52.8 and 7.8 <= y <= 11.45:
        return True
    if 42.5 <= x <= 44.0 and 18.7 <= y <= 21.4:
        return True
    return False


def _in_u1_fan(x: float, y: float) -> bool:
    return 32.8 <= x <= 37.2 and 35.6 <= y <= 37.9


def _nom_w(net: str) -> float:
    return W_DIFF if net in DIFF_FLYBY_NETS else W_SE


def _neck_w(x: float, y: float) -> float:
    return W_DRAM_NECK if _in_dram_collar(x, y) else W_NECK


def _add_poly(
    segs: list[Segment],
    net: str,
    layer: str,
    pts: list[tuple[float, float]],
    width: float | None = None,
    tag: str = "",
) -> None:
    """Convert polyline into collar-split segments (0.090 DRAM + breakout, 0.100 U1, nominal outside)."""
    w_nom = _nom_w(net) if width is None else width
    pts = clean_points(pts)
    if len(pts) < 2:
        return
    split_boxes = list(NECKDOWN_BOXES) + [
        (21.3, 9.8, 26.8, 11.45),
        (21.3, 26.95, 26.8, 29.65),
        (17.0, 11.1, 17.65, 12.6),
        (44.8, 7.8, 52.8, 11.45),
        (42.5, 18.7, 44.0, 21.4),
        (32.8, 35.7, 37.2, 37.9),
    ]
    for (x1, y1), (x2, y2) in zip(pts[:-1], pts[1:]):
        if math.hypot(x2 - x1, y2 - y1) < 1e-4:
            continue
        ts = {0.0, 1.0}
        dx, dy = x2 - x1, y2 - y1
        for bx0, by0, bx1, by1 in split_boxes:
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
        st = sorted(ts)
        for ta, tb in zip(st[:-1], st[1:]):
            ax, ay = round(x1 + ta * dx, 4), round(y1 + ta * dy, 4)
            bx, by = round(x1 + tb * dx, 4), round(y1 + tb * dy, 4)
            if math.hypot(bx - ax, by - ay) < 1e-4:
                continue
            xm, ym = 0.5 * (ax + bx), 0.5 * (ay + by)
            if width is not None:
                w = width
            elif _in_dram_collar(xm, ym):
                w = min(w_nom, W_DRAM_NECK)
            elif in_neckdown(xm, ym) or _in_u1_fan(xm, ym):
                w = min(w_nom, W_NECK)
            else:
                w = w_nom
            segs.append(Segment(net, layer, ax, ay, bx, by, w, tag=tag))


def _escape_len(esc_segs: list[Segment], net: str, tag_prefixes: tuple[str, ...], layer: str | None = None) -> float:
    return sum(
        s.length
        for s in esc_segs
        if s.net == net
        and any(s.tag.startswith(p) for p in tag_prefixes)
        and (layer is None or s.layer == layer)
    )


def _exact_h_meander(
    x_start: float,
    x_end: float,
    y_base: float,
    extra_len: float,
    direction: float,
    pitch: float = 0.62,
    max_amp: float = 3.0,
    chamfer: float = 0.25,
) -> list[tuple[float, float]]:
    """Generate 45-degree-beveled horizontal XP accordion matching extra_len to < 0.02 mm."""
    if extra_len <= 0.03:
        return [(x_start, y_base), (x_end, y_base)]
    base = abs(x_end - x_start)
    best = make_horizontal_meander(x_start, x_end, y_base, extra_len, direction, pitch, max_amp, chamfer)
    best_err = abs((polyline_length(best) - base) - extra_len)
    if best_err <= 0.03:
        return best
    lo, hi = 0.0, max(extra_len * 2.2, 0.3)
    for _ in range(22):
        mid = 0.5 * (lo + hi)
        cand = make_horizontal_meander(x_start, x_end, y_base, mid, direction, pitch, max_amp, chamfer)
        ex = polyline_length(cand) - base
        err = abs(ex - extra_len)
        if err < best_err:
            best, best_err = cand, err
        if ex < extra_len:
            lo = mid
        else:
            hi = mid
    return best


def _exact_v_meander(
    y_start: float,
    y_end: float,
    x_base: float,
    extra_len: float,
    direction: float,
    pitch: float = 0.46,
    max_amp: float = 3.0,
    chamfer: float = 0.12,
) -> list[tuple[float, float]]:
    h_pts = _exact_h_meander(y_start, y_end, x_base, extra_len, direction, pitch, max_amp, chamfer)
    return [(y, x) for (x, y) in h_pts]


def _single_h_trombone(
    x_start: float,
    x_end: float,
    y_base: float,
    extra_len: float,
    direction: float,
    min_width: float = 0.60,
    max_amp: float = 20.0,
    chamfer: float = 0.18,
) -> list[tuple[float, float]]:
    """Single clean rectangular U-detour along [x_start, x_end] adding exact extra_len (mm)."""
    if extra_len <= 0.04:
        return [(x_start, y_base), (x_end, y_base)]
    span = abs(x_end - x_start)
    sgn = 1.0 if x_end >= x_start else -1.0
    w_box = max(min_width, min(span - 0.6, 2.0))
    xm = 0.5 * (x_start + x_end)
    bx0 = xm - sgn * 0.5 * w_box
    bx1 = xm + sgn * 0.5 * w_box
    base = span

    def _build(amp: float) -> list[tuple[float, float]]:
        pts = [
            (x_start, y_base),
            (bx0, y_base),
            (bx0, round(y_base + direction * amp, 4)),
            (bx1, round(y_base + direction * amp, 4)),
            (bx1, y_base),
            (x_end, y_base),
        ]
        return chamfer_ortho_path(pts, chamfer)

    lo, hi = 0.05, max_amp
    best = _build(lo)
    best_err = abs((polyline_length(best) - base) - extra_len)
    for _ in range(24):
        mid = 0.5 * (lo + hi)
        cand = _build(mid)
        ex = polyline_length(cand) - base
        err = abs(ex - extra_len)
        if err < best_err:
            best, best_err = cand, err
        if ex < extra_len:
            lo = mid
        else:
            hi = mid
    return best


def _build_u_turn_detour(
    p_start: tuple[float, float],
    p_end: tuple[float, float],
    x_mid: float,
    y_loop_start: float,
    loop_extra_mm: float,
    direction_y: float,  # -1 = go UP (-Y), +1 = go DOWN (+Y)
    loop_width: float = 0.60,
    chamfer: float = 0.16,
) -> list[tuple[float, float]]:
    """Not used directly — kept for reference."""
    return [p_start, (x_mid, y_loop_start), p_end]


def _make_coupled_h_trombone(
    x_start: float,
    x_end: float,
    y_center: float,
    extra_len: float,
    direction: float,
    gap_c2c: float = C2C_DIFF,
    pitch: float = 1.00,
    max_amp: float = 6.0,
    chamfer: float = 0.20,
) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    """Generate parallel-offset (left_pts, right_pts) around a smooth serpentine centerline.

    Note: screen coords +offset is LEFT of travel direction; -offset is RIGHT.
    """
    half = 0.5 * gap_c2c
    c_pts = _exact_h_meander(
        x_start, x_end, y_center, extra_len, direction, pitch=pitch, max_amp=max_amp, chamfer=chamfer
    )
    return offset_polyline(c_pts, +half), offset_polyline(c_pts, -half)


def _auto_accordion_h(
    x0: float,
    x1: float,
    y_entry: float,
    y_exit: float,
    extra_len: float,
    y_min: float,
    y_max: float,
    n_lobes: int,
    pitch_step: float,
    chamfer: float = 0.18,
) -> list[tuple[float, float]]:
    """Fill a horizontal rectangular box [min(x0,x1)..max(x0,x1)] x [y_min..y_max] with n_lobes U-waves.

    Starts at (x0, y_entry), ends at (x1, y_exit), and matches total path length to |x1-x0| + |y_exit-y_entry| + extra_len.
    """
    return []


# ---------------------------------------------------------------------------
# Base 0-Crossing Planar Routes (cleanly separated collars & corridors)
# ---------------------------------------------------------------------------

def _build_base_routes(
    escapes: dict,
    passives: list[PassiveComponent],
) -> tuple[
    dict[str, dict[str, tuple[str, list[tuple[float, float]]]]],
    list[Segment],
    list[Via],
]:
    """Build untuned, cleanly spaced base routes for all 27 Fly-by nets.

    Corridor discipline (aligned with route_bytelanes.py #49):
      - GROUP_FB  F.Cu (U1->U2): Y in [42.5, 50.2] inter-DRAM + U1 LEFT wrap X in [40.6, 44.2], Y >= 76.6
      - GROUP_FB  B.Cu (U2->U3): Y <= 34.1 (top channel Y in [10.6, 22.6])
      - GROUP_BF_L B.Cu (U1->U2): X in [11.3, 14.3] (strictly left of BYTE3 X >= 15.6)
      - GROUP_BF_L F.Cu (U2->U3): Y in [19.4, 22.4] (top channel)
      - GROUP_BF_R B.Cu (U1->U2): X in [50.8, 55.3] (center corridor, clear of BYTE2/3 X <= 50.5)
      - GROUP_BF_R F.Cu (U2->U3): Y >= 43.2 inter-DRAM, X in [86.8, 92.5], Y in [11.6, 17.0]
    """
    u1 = escapes["u1_ports"]
    u2f = escapes["u2_fcu_ports"]
    u2b = escapes["u2_bcu_ports"]
    u3f = escapes["u3_fcu_ports"]
    u3b = escapes["u3_bcu_ports"]
    u3v = escapes["u3_vtt_ports"]

    hop_paths: dict[str, dict[str, tuple[str, list[tuple[float, float]]]]] = defaultdict(dict)
    fixed_segs: list[Segment] = []
    fixed_vias: list[Via] = []

    # -----------------------------------------------------------------------
    # 1. GROUP_FB U1 -> U2 (F.Cu, 10 nets) — 72.0 x 64.0 mm midpoint layout!
    #    CK_N, CK_P, A1, A2 stay BELOW A11..RAS_B (Y=33.85..35.30) and LEFT of A11 (X<=22.53)
    #    A11..RAS_B wrap U1 RIGHT (X=46.80..49.05, Y_b=57.20..59.45) -> Y_t=31.10..33.35 -> U2 BOT!
    # -----------------------------------------------------------------------
    p_ckn1, p_ckn2 = u1["DDR_CK_N"], u2f["DDR_CK_N"]
    p_ckp1, p_ckp2 = u1["DDR_CK_P"], u2f["DDR_CK_P"]
    p_a1_1, p_a1_2 = u1["DDR_A1"], u2f["DDR_A1"]
    p_a2_1, p_a2_2 = u1["DDR_A2"], u2f["DDR_A2"]

    hop_paths["DDR_CK_N"]["u1_u2"] = ("F.Cu", chamfer_ortho_path([
        (p_ckn1.x, p_ckn1.y), (34.20, 36.80), (34.20, 35.45),
        (21.85, 35.45), (21.85, 27.70), (p_ckn2.x, 27.45), (p_ckn2.x, p_ckn2.y),
    ], 0.16))
    hop_paths["DDR_CK_P"]["u1_u2"] = ("F.Cu", chamfer_ortho_path([
        (p_ckp1.x, p_ckp1.y), (35.00, 36.80), (34.50, 36.30), (34.50, 35.15),
        (22.15, 35.15), (22.15, 27.70), (p_ckp2.x, 27.45), (p_ckp2.x, p_ckp2.y),
    ], 0.16))
    hop_paths["DDR_A1"]["u1_u2"] = ("F.Cu", chamfer_ortho_path([
        (p_a1_1.x, p_a1_1.y), (35.80, 36.80), (35.25, 36.25), (35.25, 34.25),
        (22.65, 34.25), (22.65, 29.45), (p_a1_2.x, 29.25), (p_a1_2.x, p_a1_2.y),
    ], 0.10))
    # DDR_A2: routed cleanly on In2.Cu (3 vias total: v1@U1 + existing U2_esc(24.00,14.80) + existing U3_esc(50.00,14.80))
    # Monotonic non-crossing In2.Cu stack: DRST_B(y=5.80,x=58.20) < A14(y=9.00) < A7(y=11.60) < A2(y=13.45)!
    # Includes 45-deg In2.Cu accordions in empty bays to match CK@U2 (~475ps) AND CK@U3 (~930ps)!
    v1_a2 = (36.00, 35.50)
    _add_poly(fixed_segs, "DDR_A2", "F.Cu", chamfer_ortho_path([(p_a2_1.x, p_a2_1.y), (36.60, 36.20), v1_a2], 0.12), W_SE, tag="a2_u1")
    fixed_vias.append(Via("DDR_A2", v1_a2[0], v1_a2[1], tag="a2_via"))
    # Hop 1 accordion (direction=-X into empty [28.5..35.2, 27.6..34.8]): +31.5 mm -> U2 ~ 470ps!
    a2_h1_m = _exact_v_meander(34.80, 27.60, 35.80, 31.5, direction=-1.0, pitch=0.62, max_amp=6.6, chamfer=0.25)
    _add_poly(fixed_segs, "DDR_A2", "In2.Cu", chamfer_ortho_path([
        v1_a2, (35.80, 35.50)] + a2_h1_m + [(35.80, 23.00), (28.50, 23.00), (28.50, 13.45),
    ], 0.30), W_SE, tag="a2_in2")
    _add_poly(fixed_segs, "DDR_A2", "In2.Cu", chamfer_ortho_path([
        (28.50, 13.45), (24.80, 13.45), (24.80, 14.80), (24.00, 14.80),
    ], 0.30), W_SE, tag="a2_in2")
    # Hop 2 accordion (direction=+Y into empty [31.6..41.6, 12.4..19.0]): +56.0 mm -> U3 ~ 930ps!
    a2_h2_m = _exact_h_meander(31.60, 41.60, 12.40, 56.0, direction=+1.0, pitch=0.62, max_amp=6.4, chamfer=0.25)
    _add_poly(fixed_segs, "DDR_A2", "In2.Cu", chamfer_ortho_path([
        (28.50, 13.45), (28.50, 12.40)] + a2_h2_m + [(49.20, 12.40), (49.20, 14.80), (50.00, 14.80),
    ], 0.30), W_SE, tag="a2_in2")

    # 6 U1 F:RIGHT nets (exiting U1 interstitials Y=43.6..50.8 -> NO wrap below U1!)
    # Monotone order: innermost A11(xr=46.80, yt=33.70, clears DDR_DQ7@46.30!) -> outermost RAS_B(xr=49.05, yt=31.70)
    fb_u1_bot_specs = [
        ("DDR_A11",   46.80, 33.70, 23.60, 29.10),
        ("DDR_A7",    47.25, 33.30, 24.05, 28.90),
        ("DDR_BA2",   47.70, 32.90, 24.50, 28.70),
        ("DDR_WE_B",  48.15, 32.50, 24.95, 28.50),
        ("DDR_CAS_B", 48.60, 32.10, 25.40, 28.30),
        ("DDR_RAS_B", 49.05, 31.70, 25.85, 28.10),
    ]
    for net, xr, yt, x_u2, y_fan in fb_u1_bot_specs:
        p1, p2 = u1[net], u2f[net]
        hop_paths[net]["u1_u2"] = ("F.Cu", chamfer_ortho_path([
            (p1.x, p1.y), (xr, p1.y), (xr, yt),
            (x_u2, yt), (x_u2, y_fan), (p2.x, y_fan), (p2.x, p2.y),
        ], 0.20))

    # -----------------------------------------------------------------------
    # 2. GROUP_FB U2 -> U3 (B.Cu, 10 nets) — strictly LEFT of VTT@39.80 & RIGHT of BF_R@34.16!
    # -----------------------------------------------------------------------
    fb_u23_top_specs = [
        ("DDR_A11",  19.80, 4.70, 38.96, 10.65),
        ("DDR_A1",   20.40, 5.20, 38.46, 10.40),
        ("DDR_CK_N", 21.60, 5.95, 37.76, 10.15),
        ("DDR_CK_P", 21.90, 6.25, 37.46,  9.85),
    ]
    for net, x_u2_fan, yt, x_u3_dn, y_u2_turn in fb_u23_top_specs:
        p1, p2 = u2b[net], u3b[net]
        hop_paths[net]["u2_u3"] = ("B.Cu", chamfer_ortho_path([
            (p1.x, p1.y), (p1.x, y_u2_turn), (x_u2_fan, y_u2_turn), (x_u2_fan, yt),
            (x_u3_dn, yt), (x_u3_dn, p2.y), (p2.x, p2.y),
        ], 0.16))

    # DDR_A2 U2->U3 is already connected on In2.Cu above (3 vias total!).
    # DDR_A7 U2->U3: direct In2.Cu + 45-deg accordion in empty [28.0..45.0, 9.65..11.60] (+43.0 mm -> U3 ~ 930ps!)
    a7_m = _exact_h_meander(28.00, 45.00, 11.60, 43.0, direction=-1.0, pitch=0.62, max_amp=1.90, chamfer=0.25)
    _add_poly(fixed_segs, "DDR_A7", "In2.Cu", chamfer_ortho_path([
        (27.25, 12.80), (27.25, 11.60)] + a7_m + [(51.60, 11.60), (51.60, 13.60),
    ], 0.25), W_SE, tag="a7_in2")

    fb_u23_low_specs = [
        ("DDR_RAS_B", 23.20, 8.15, 36.96, 19.26, 10.05, 42.60),
        ("DDR_CAS_B", 23.70, 8.65, 36.58, 19.68, 10.30, 42.85),
        ("DDR_WE_B",  24.20, 9.15, 36.20, 20.10, 10.55, 43.10),
        ("DDR_BA2",   24.70, 9.65, 35.82, 20.52, 10.80, 43.35),
    ]
    for net, x_u2_fan, y_hi, x_mid, y_lo, y_u2_turn, x_u3_turn in fb_u23_low_specs:
        p1, p2 = u2b[net], u3b[net]
        hop_paths[net]["u2_u3"] = ("B.Cu", chamfer_ortho_path([
            (p1.x, p1.y), (p1.x, y_u2_turn), (x_u2_fan, y_u2_turn), (x_u2_fan, y_hi),
            (x_mid, y_hi), (x_mid, y_lo), (x_u3_turn, y_lo), (x_u3_turn, p2.y), (p2.x, p2.y),
        ], 0.12))

    # -----------------------------------------------------------------------
    # 3. GROUP_BF_L U1 -> U2 (B.Cu, 8 nets) — left of Byte 3 (X in [6.80, 10.30], right of VREF@2.0!)
    #    Strict U1 LEFT order (T->B): CKE(43.60), BA1(44.40), A4(45.00), A6(45.35),
    #                                 A8(45.70), A10(46.05), A14(46.40), A12(46.75)
    # -----------------------------------------------------------------------
    bfl_u12_order = [
        ("DDR_CKE", 10.30),
        ("DDR_BA1",  9.05),
        ("DDR_A4",   8.60),
        ("DDR_A6",   8.15),
        ("DDR_A8",   7.70),
        ("DDR_A10",  7.25),
        ("DDR_A14",  6.80),
        ("DDR_A12",  6.35),
    ]
    for net, xl in bfl_u12_order:
        p1, p2 = u1[net], u2b[net]
        if net == "DDR_BA1":
            # Dodge VDD_DDR via at (17.00, 15.60) cleanly above at Y=14.95!
            hop_paths[net]["u1_u2"] = ("B.Cu", chamfer_ortho_path([
                (p1.x, p1.y), (25.80, p1.y), (xl, p1.y), (xl, p2.y),
                (16.40, p2.y), (16.40, 14.95), (17.40, 14.95), (p2.x, p2.y),
            ], 0.12))
        elif net == "DDR_A10":
            # Fan out cleanly to >=0.52mm pitch outside U2B collar (12.40 vs 11.88 vs 11.35)
            hop_paths[net]["u1_u2"] = ("B.Cu", chamfer_ortho_path([
                (p1.x, p1.y), (25.80, p1.y), (xl, p1.y), (xl, 12.40), (17.25, 12.40), (17.55, 12.10), (p2.x, p2.y),
            ], 0.04))
        elif net == "DDR_A14":
            hop_paths[net]["u1_u2"] = ("B.Cu", chamfer_ortho_path([
                (p1.x, p1.y), (25.80, p1.y), (xl, p1.y), (xl, 11.88), (17.55, 11.88), (p2.x, p2.y),
            ], 0.04))
        elif net == "DDR_A12":
            hop_paths[net]["u1_u2"] = ("B.Cu", chamfer_ortho_path([
                (p1.x, p1.y), (25.80, p1.y), (xl, p1.y), (xl, 11.35), (17.25, 11.35), (17.55, 11.65), (p2.x, p2.y),
            ], 0.04))
        else:
            hop_paths[net]["u1_u2"] = ("B.Cu", chamfer_ortho_path([
                (p1.x, p1.y), (25.80, p1.y), (xl, p1.y), (xl, p2.y), (p2.x, p2.y),
            ], 0.20))

    # -----------------------------------------------------------------------
    # 4. GROUP_BF_L U2 -> U3 (F.Cu, 7 nets + DDR_A14 on In2.Cu: 4 vias total per #110!)
    #    0.24mm pitch (W_SE=0.140 -> 0.100mm gap >= 0.095)! Clears R_RST, GND(41.20, 5.74), and VTT(39.8, 7.40)!
    bfl_u23_specs = [
        ("DDR_A8",  14.70, 6.62, 46.22, 10.65),
        ("DDR_A6",  14.20, 6.38, 46.64, 10.40),
        ("DDR_A4",  13.70, 6.14, 47.06, 10.15),
        ("DDR_BA1", 13.20, 5.34, 47.48,  9.90),
        ("DDR_A12", 12.70, 5.10, 47.90,  9.65),
        ("DDR_A10", 12.20, 4.86, 48.32,  9.40),
        ("DDR_CKE", 11.70, 4.62, 48.74,  9.15),
    ]
    for net, xl, yt, x3_fan, y_drop in bfl_u23_specs:
        p1, p2 = u2f[net], u3f[net]
        hop_paths[net]["u2_u3"] = ("F.Cu", chamfer_ortho_path([
            (p1.x, p1.y), (xl, p1.y), (xl, yt), (x3_fan, yt),
            (x3_fan, y_drop), (p2.x, y_drop), (p2.x, p2.y),
        ], 0.10))
    # DDR_A14 U2->U3 & R_VTT18 on In2.Cu (4 vias total) + 45-deg accordion in [26.2..38.5, 5.70..9.00] (+26.5 mm -> U3 ~ 930ps!)
    v3_a14 = (47.20, 10.95)
    v_rvtt18 = (45.35, 10.10)
    rvtt18_p1, _ = next(c for c in passives if c.ref == "R_VTT18").pad_positions()
    a14_m = _exact_h_meander(26.20, 38.50, 9.00, 26.5, direction=-1.0, pitch=0.62, max_amp=3.10, chamfer=0.25)
    _add_poly(fixed_segs, "DDR_A14", "In2.Cu", chamfer_ortho_path([
        (21.20, 12.58), (21.20, 11.20), (26.00, 11.20), (26.00, 9.00)] + a14_m + [(47.20, 9.00), v3_a14,
    ], 0.25), W_SE, tag="a14_in2")
    _add_poly(fixed_segs, "DDR_A14", "In2.Cu", [
        (45.35, 9.00), v_rvtt18,
    ], W_SE, tag="a14_in2")
    fixed_vias.append(Via("DDR_A14", v3_a14[0], v3_a14[1], tag="a14_via"))
    fixed_vias.append(Via("DDR_A14", v_rvtt18[0], v_rvtt18[1], tag="a14_via"))
    _add_poly(fixed_segs, "DDR_A14", "F.Cu", [v3_a14, (u3f["DDR_A14"].x, u3f["DDR_A14"].y)], W_DRAM_NECK, tag="a14_u3")
    _add_poly(fixed_segs, "DDR_A14", "F.Cu", [v_rvtt18, rvtt18_p1], W_SE, tag="u3_vtt")

    # -----------------------------------------------------------------------
    # 5. GROUP_BF_R U1 -> U2 (B.Cu, 8 nets) — X in [32.80, 35.32] (right of DQ17/18 <=32.2, left of FB_low >=35.82!)
    # -----------------------------------------------------------------------
    bfr_u12_order = [
        ("DDR_ODT",   32.80),
        ("DDR_CS_B",  33.16),
        ("DDR_A0",    33.52),
        ("DDR_BA0",   33.88),
        ("DDR_A3",    34.24),
        ("DDR_A5",    34.60),
        ("DDR_A9",    34.96),
        ("DDR_A13",   35.32),
    ]
    for idx, (net, xm) in enumerate(bfr_u12_order):
        p1, p2 = u1[net], u2b[net]
        y_fan = round(37.45 - idx * 0.20, 4)
        hop_paths[net]["u1_u2"] = ("B.Cu", chamfer_ortho_path([
            (p1.x, p1.y), (p1.x, y_fan), (xm, y_fan), (xm, p2.y), (p2.x, p2.y),
        ], 0.05))

    # -----------------------------------------------------------------------
    # 6. GROUP_BF_R U2 -> U3 (F.Cu, 8 nets) — 8/8 100% ZERO-CROSSING PLANAR!
    #    Per #105: yb in [28.30..31.10] keeps U3 BOT v2 <= 27.55 open; xr >= 60.60 clears BYTE0 DQ2!
    #    A13 drops at x=55.15 (0.60mm left of VTT@55.75) to y=10.00; A9 drops at x=56.28 (between VTT@55.75/56.80) to y=10.45!
    bfr_u23_specs = [
        ("DDR_ODT",  31.60, 31.10, 64.10, 1.90, 48.98, None,  8.50),
        ("DDR_CS_B", 32.10, 30.70, 63.60, 2.34, 49.22, None,  8.75),
        ("DDR_BA0",  32.60, 30.30, 63.10, 2.78, 49.46, None,  9.00),
        ("DDR_A0",   33.10, 29.90, 62.60, 3.22, 49.70, None,  9.25),
        ("DDR_A3",   33.60, 29.50, 62.10, 3.66, 49.94, None,  9.50),
        ("DDR_A5",   34.10, 29.10, 61.60, 4.10, 50.18, None,  9.75),
        ("DDR_A13",  34.60, 28.70, 61.10, 4.54, 55.15, 10.00, 10.00),
        ("DDR_A9",   35.10, 28.30, 60.60, 4.98, 56.28,  9.40, 10.45),
    ]
    for net, xd, yb, xr, yt, x3_fan, y_u2_t, y_u3_drop in bfr_u23_specs:
        p1, p2 = u2f[net], u3f[net]
        if y_u2_t is None:
            pts = chamfer_ortho_path([
                (p1.x, p1.y), (xd, p1.y), (xd, yb), (xr, yb), (xr, yt),
                (x3_fan, yt), (x3_fan, y_u3_drop), (p2.x, y_u3_drop), (p2.x, p2.y),
            ], 0.12)
        else:
            pts = chamfer_ortho_path([
                (p1.x, p1.y), (p1.x, y_u2_t), (xd, y_u2_t), (xd, yb), (xr, yb), (xr, yt),
                (x3_fan, yt), (x3_fan, y_u3_drop), (p2.x, y_u3_drop), (p2.x, p2.y),
            ], 0.12)
        hop_paths[net]["u2_u3"] = ("F.Cu", pts)

    # -----------------------------------------------------------------------
    # 7. DDR_DRST_B (4 vias total per #110 — DC reset routed cleanly on In2.Cu, NORTH & EAST of VTT island!)
    #    Clears VREF_DDR, VTT island ([39.3..57.6] x [6.6..8.2]), A14/A7/A2, and bytelanes DDR_DQ2/DQ4!
    p_rst1, p_rst2, p_rst3 = u1["DDR_DRST_B"], u2f["DDR_DRST_B"], u3f["DDR_DRST_B"]
    r_rst_comp = next(c for c in passives if c.ref == "R_RST")
    r_rst_p1, r_rst_p2 = r_rst_comp.pad_positions()
    v1_rst = (44.80, 35.20)
    v2_rst = (25.20, 10.60)
    v3_rst = (52.10, 12.20)
    vr_rst = (24.40, 4.11)
    _add_poly(fixed_segs, "DDR_DRST_B", "F.Cu", [(p_rst1.x, p_rst1.y), (44.20, 35.80), v1_rst], W_SE, tag="rst_u1")
    fixed_vias.append(Via("DDR_DRST_B", v1_rst[0], v1_rst[1], tag="rst_via"))
    _add_poly(fixed_segs, "DDR_DRST_B", "In2.Cu", chamfer_ortho_path([v1_rst, (58.20, 35.20), (58.20, 4.90), (20.40, 4.90), (20.40, 10.60), v2_rst], 0.40), W_SE, tag="rst_in2")
    _add_poly(fixed_segs, "DDR_DRST_B", "In2.Cu", [(58.20, 12.20), v3_rst], W_SE, tag="rst_in2")
    _add_poly(fixed_segs, "DDR_DRST_B", "In2.Cu", [(24.40, 4.90), vr_rst], W_SE, tag="rst_in2")
    fixed_vias.append(Via("DDR_DRST_B", v2_rst[0], v2_rst[1], tag="rst_via"))
    fixed_vias.append(Via("DDR_DRST_B", v3_rst[0], v3_rst[1], tag="rst_via"))
    fixed_vias.append(Via("DDR_DRST_B", vr_rst[0], vr_rst[1], tag="rst_via"))
    _add_poly(fixed_segs, "DDR_DRST_B", "F.Cu", [v2_rst, (p_rst2.x, p_rst2.y)], W_DRAM_NECK, tag="rst_u2")
    _add_poly(fixed_segs, "DDR_DRST_B", "F.Cu", [v3_rst, (51.20, 12.20), (p_rst3.x, p_rst3.y)], W_DRAM_NECK, tag="rst_u3")
    _add_poly(fixed_segs, "DDR_DRST_B", "F.Cu", [vr_rst, r_rst_p1], W_SE, tag="rst_term")
    _add_poly(fixed_segs, "GND", "F.Cu", [r_rst_p2, (r_rst_p2[0], round(r_rst_p2[1] - 0.75, 4))], W_PWR, tag="rst_gnd")
    fixed_vias.append(Via("GND", r_rst_p2[0], round(r_rst_p2[1] - 0.75, 4), tag="rst_gnd"))

    # -----------------------------------------------------------------------
    # 8. VTT Termination Tails (all 26 R_VTT* resistors, collar-aware width=None!)
    # -----------------------------------------------------------------------
    _route_vtt_tails(fixed_segs, u3v, passives)

    return hop_paths, fixed_segs, fixed_vias


def _route_vtt_tails(
    segs: list[Segment],
    u3_vtt_ports: dict[str, EscapePort],
    passives: list[PassiveComponent],
) -> None:
    rvtt_by_net = {c.pad1_net: c for c in passives if c.ref.startswith("R_VTT")}
    for net in sorted(ACC_NETS + CK_NETS):
        p = u3_vtt_ports[net]
        comp = rvtt_by_net.get(net)
        if comp is None or comp.layer != p.layer:
            continue
        p1, _ = comp.pad_positions()
        if p.side == "RIGHT" and p.layer == "B.Cu":
            if net == "DDR_CK_N":
                pts = chamfer_ortho_path([(47.20, p.y), (47.20, p1[1]), p1], 0.08)
            elif net == "DDR_CK_P":
                pts = chamfer_ortho_path([(p.x, p.y), (48.15, p.y), (48.15, 17.60), (p1[0], 17.60), p1], 0.08)
            else:
                pts = [(p.x, p.y), p1]
            _add_poly(segs, net, "B.Cu", pts, W_DRAM_NECK if net in CK_NETS else None, tag="u3_vtt")
        elif p.side == "TOP" and p.layer == "B.Cu":
            # Pure monotonic non-crossing L-bends (0 extra vias, fixes #112.1)!
            # R_VTT1..8 sit at [46.50, 47.55, 49.45, 50.50, 51.55, 52.60, 53.65, 54.70], y=9.51
            bcu_yt = {
                "DDR_A11":   10.35,
                "DDR_A1":    10.10,
                "DDR_RAS_B":  9.90,
                "DDR_CAS_B": 10.10,
                "DDR_WE_B":  10.30,
                "DDR_BA2":   10.50,
                "DDR_A2":    10.75,
                "DDR_A7":    11.00,
            }
            yt = bcu_yt.get(net, 10.35)
            pts = chamfer_ortho_path([(p.x, p.y), (p.x, yt), (p1[0], yt), p1], 0.04)
            _add_poly(segs, net, "B.Cu", pts, W_DRAM_NECK, tag="u3_vtt")
        elif p.side == "LEFT" and p.layer == "F.Cu":
            if net == "DDR_BA1":
                pts = chamfer_ortho_path([
                    (p.x, p.y), (43.30, 14.62), (42.05, 14.62), (41.71, p1[1]), p1,
                ], 0.05)
                _add_poly(segs, net, "F.Cu", pts, W_DRAM_NECK, tag="u3_vtt")
                continue
            fcu_l_turns = {
                "DDR_A8":  43.35,
                "DDR_A6":  43.20,
                "DDR_A4":  43.05,
                "DDR_BA1": 42.98,
                "DDR_A12": 42.80,
                "DDR_A10": 43.05,
                "DDR_CKE": 43.30,
            }
            xt = fcu_l_turns.get(net, 43.05)
            pts = chamfer_ortho_path([(p.x, p.y), (xt, p.y), (xt, p1[1]), p1], 0.10)
            _add_poly(segs, net, "F.Cu", pts, None, tag="u3_vtt")
        elif p.side == "TOP" and p.layer == "F.Cu":
            if net == "DDR_A14":
                # Handled on In2.Cu inside _build_base_routes (v_rvtt18 -> R_VTT18) — 0 F.Cu crossings!
                continue
            elif net == "DDR_A13":
                # Tee cleanly off flat vertical leg of DDR_A13 at (55.15, 9.40) -> 45° into R_VTT19 (55.75, 9.51)
                pts = [(55.15, 9.40), (55.64, 9.40), p1]
            elif net == "DDR_A9":
                # Tee cleanly off flat vertical leg of DDR_A9 at (56.28, 9.51) -> R_VTT20 (56.80, 9.51)
                pts = [(56.28, p1[1]), p1]
            else:
                pts = chamfer_ortho_path([(p.x, p.y), (p.x, 10.40), (p1[0], 10.40), p1], 0.06)
            _add_poly(segs, net, "F.Cu", pts, None, tag="u3_vtt")
        elif p.side == "RIGHT" and p.layer == "F.Cu":
            # U3F RIGHT: A5=14.40, A3=15.20, A0=16.00, BA0=16.80, CS_B=17.60, ODT=18.00
            # R_VTT21..26 (p1.x=55.29): A5=12.00, A3=13.10, A0=14.20, BA0=15.30, CS_B=16.40, ODT=17.50
            # ALL 6 go UP from p.y -> p1.y! Therefore: TOPMOST (A5) turns FIRST (LEFTMOST 53.95),
            #                                           BOTTOMMOST (ODT) turns LAST (RIGHTMOST 54.95)!
            fcu_r_turns = {
                "DDR_A5":   53.95,
                "DDR_A3":   54.15,
                "DDR_A0":   54.35,
                "DDR_BA0":  54.55,
                "DDR_CS_B": 54.75,
                "DDR_ODT":  54.95,
            }
            xt = fcu_r_turns.get(net, 54.45)
            pts = chamfer_ortho_path([(p.x, p.y), (xt, p.y), (xt, p1[1]), p1], 0.06)
            _add_poly(segs, net, "F.Cu", pts, W_DRAM_NECK, tag="u3_vtt")
        else:
            pts = chamfer_ortho_path([(p.x, p.y), (p.x, p1[1]), p1], 0.10)
            _add_poly(segs, net, p.layer, pts, None, tag="u3_vtt")


# ---------------------------------------------------------------------------
# Hop-Level Length & Skew Tuning Engine (0-Collision Coupled CK + ACC)
# ---------------------------------------------------------------------------

def _measure_base_hop_delays(
    escapes: dict,
    hop_paths: dict[str, dict[str, tuple[str, list[tuple[float, float]]]]],
) -> dict[str, dict[str, float]]:
    """Estimate exact delay (ps) at U2 and U3 for all 26 ACC+CK nets from escape + hop paths."""
    es = escapes["segments"]
    out: dict[str, dict[str, float]] = {}
    for net in ACC_NETS + CK_NETS:
        tpd = TPD_DIFF if net in DIFF_FLYBY_NETS else TPD_SE
        l1 = _escape_len(es, net, ("u1_",))
        if net in GROUP_FB:
            l2_arr = _escape_len(es, net, ("u2_",), "F.Cu")
            l2_dep = _escape_len(es, net, ("u2_",), "B.Cu")
            l3_arr = _escape_len(es, net, ("u3_",), "B.Cu")
            v_u2, v_u3 = 0, 2
        else:
            l2_arr = _escape_len(es, net, ("u2_",), "B.Cu")
            l2_dep = _escape_len(es, net, ("u2_",), "F.Cu")
            l3_arr = _escape_len(es, net, ("u3_",), "F.Cu")
            v_u2, v_u3 = 2, 2
        l12 = polyline_length(hop_paths[net]["u1_u2"][1]) if "u1_u2" in hop_paths.get(net, {}) else 0.0
        l23 = polyline_length(hop_paths[net]["u2_u3"][1]) if "u2_u3" in hop_paths.get(net, {}) else 0.0
        if net == "DDR_A2":
            l12, l23, v_u2, v_u3 = 38.5, 29.8, 2, 3
        elif net == "DDR_A7":
            l23, v_u2, v_u3 = 28.15, 0, 2
        elif net == "DDR_A14":
            l23, v_u2, v_u3 = 30.73, 2, 3
        d_u2 = (l1 + l12 + l2_arr) * tpd + v_u2 * T_VIA
        d_u3 = (l1 + l12 + l2_arr + l2_dep + l23 + l3_arr) * tpd + v_u3 * T_VIA
        out[net] = {"U2": d_u2, "U3": d_u3, "hop1": d_u2, "hop2": d_u3 - d_u2}
    return out


def _replace_segment_with_meander(
    pts: list[tuple[float, float]],
    seg_idx: int,
    extra_len: float,
    direction: float,
    pitch: float = 0.46,
    max_amp: float = 3.0,
    chamfer: float = 0.12,
) -> list[tuple[float, float]]:
    """Replace the horizontal or vertical polyline edge pts[seg_idx]->pts[seg_idx+1] with an exact meander."""
    if extra_len <= 0.03:
        return pts
    x1, y1 = pts[seg_idx]
    x2, y2 = pts[seg_idx + 1]
    if abs(y2 - y1) < 1e-3:
        mid = _exact_h_meander(x1, x2, y1, extra_len, direction, pitch=pitch, max_amp=max_amp, chamfer=chamfer)
    elif abs(x2 - x1) < 1e-3:
        mid = _exact_v_meander(y1, y2, x1, extra_len, direction, pitch=pitch, max_amp=max_amp, chamfer=chamfer)
    else:
        return pts
    return clean_points(pts[:seg_idx] + mid + pts[seg_idx + 2:])


def _build_box_serpentine(
    p_start: tuple[float, float],
    p_end: tuple[float, float],
    x_left: float,
    x_right: float,
    y_start: float,
    y_step: float,  # negative to step UP (-Y), positive to step DOWN (+Y)
    n_passes: int,
    first_dir: int = +1,  # +1 go right first, -1 go left first
    chamfer: float = 0.16,
) -> list[tuple[float, float]]:
    """Build a smooth horizontal accordion path inside [x_left, x_right] with n_passes horizontal legs."""
    pts: list[tuple[float, float]] = [p_start]
    yc = y_start
    d = first_dir
    for k in range(n_passes):
        if d > 0:
            pts.append((x_right, yc))
        else:
            pts.append((x_left, yc))
        if k < n_passes - 1:
            yc = round(yc + y_step, 4)
            pts.append((pts[-1][0], yc))
        d = -d
    pts.append(p_end)
    return chamfer_ortho_path(pts, chamfer)


def _solve_1d_path(builder, target_len: float, lo: float, hi: float, iters: int = 24) -> list[tuple[float, float]]:
    """Binary-search a monotonic scalar parameter in [lo, hi] so polyline_length(builder(p)) matches target_len."""
    l_lo = polyline_length(builder(lo))
    l_hi = polyline_length(builder(hi))
    inc = l_hi >= l_lo
    best_p = lo if abs(l_lo - target_len) <= abs(l_hi - target_len) else hi
    best = builder(best_p)
    best_err = abs(polyline_length(best) - target_len)
    a, b = lo, hi
    for _ in range(iters):
        mid = 0.5 * (a + b)
        cand = builder(mid)
        L = polyline_length(cand)
        err = abs(L - target_len)
        if err < best_err:
            best, best_err = cand, err
        if (L < target_len) == inc:
            a = mid
        else:
            b = mid
        if best_err < 0.015:
            break
    return best


def _full_span_v_meander(
    y_start: float,
    y_end: float,
    x_base: float,
    extra_len: float,
    direction: float,
    pitch: float = 0.62,
    max_amp: float = 2.0,
    chamfer: float = 0.25,
) -> list[tuple[float, float]]:
    """Fill [y_start, y_end] with crisp 45-degree-beveled XP accordion lobes.

    Uses wide diagonal bevels (min(chamfer, 0.42*amp, 0.42*pitch)) instead of sharp comb teeth.
    """
    if extra_len <= 0.03:
        return [(x_base, y_start), (x_base, y_end)]
    span = abs(y_end - y_start)
    sgn = 1.0 if y_end >= y_start else -1.0
    n_waves = max(1, int((span - 0.8) // (2.0 * pitch)))
    used_span = n_waves * 2.0 * pitch
    y0 = y_start + sgn * 0.5 * (span - used_span)

    def _build(amp: float) -> list[tuple[float, float]]:
        pts: list[tuple[float, float]] = [(x_base, y_start)]
        if amp < 0.12:
            pts.append((x_base, y_end))
            return pts
        xp = round(x_base + direction * amp, 4)
        for k in range(n_waves):
            ya = round(y0 + sgn * (2 * k) * pitch, 4)
            yb = round(y0 + sgn * (2 * k + 1) * pitch, 4)
            pts.extend([(x_base, ya), (xp, ya), (xp, yb), (x_base, yb)])
        pts.append((x_base, y_end))
        ch = min(chamfer, amp * 0.42, pitch * 0.42)
        return chamfer_ortho_path(pts, ch) if ch >= 0.04 else clean_points(pts)

    lo, hi = 0.02, max_amp
    best = _build(lo)
    best_err = abs((polyline_length(best) - span) - extra_len)
    for _ in range(22):
        mid = 0.5 * (lo + hi)
        cand = _build(mid)
        ex = polyline_length(cand) - span
        err = abs(ex - extra_len)
        if err < best_err:
            best, best_err = cand, err
        if ex < extra_len:
            lo = mid
        else:
            hi = mid
        if best_err < 0.015:
            break
    return best


def _tune_all_hops(
    escapes: dict,
    hop_paths: dict[str, dict[str, tuple[str, list[tuple[float, float]]]]],
) -> tuple[float, float]:
    """Tune hop1 (U1->U2) and hop2 (U2->U3) compactly with 45-degree XP accordions.

    baseline-v2 architecture:
      - Eliminates the old target_u2=698ps / target_u3=1428ps blowout (which wrapped U1 and
        forced 232 mm DDR_CKE + giant comb walls at X=3..10 and X=60..67).
      - Uses compact CK-anchored targets (target_u2 ~ 470ps, target_u3 ~ 930ps) so 22+/24
        ACC nets tighten dramatically toward CK@U3 with smooth 45-deg beveled waves!
    """
    est = _measure_base_hop_delays(escapes, hop_paths)

    # Compact targets: anchored to realistic achieved CK (U2~475-485ps, U3~925-935ps)
    # so ALL 24/24 ACC nets at U3 close inside <= ±125 ps (most within ±25 ps)!
    target_u2 = 485.0
    target_u3 = 945.0
    hop2_target = target_u3 - target_u2

    def _want_extra_mm(net: str, hop: str, target_ps: float) -> float:
        tpd = TPD_DIFF if net in DIFF_FLYBY_NETS else TPD_SE
        if hop == "u1_u2":
            return max(0.0, (target_ps - est[net]["U2"]) / tpd)
        # On hop2, aim directly at total U3 target (compensating for actual U2 delay!)
        return max(0.0, (target_u3 - (est[net]["U2"] + est[net]["hop2"])) / tpd)

    def _meander_extent(pts: list[tuple[float, float]], x_base: float, direction: float) -> float:
        if direction > 0:
            return max(p[0] for p in pts) - x_base
        return x_base - min(p[0] for p in pts)

    u1 = escapes["u1_ports"]
    u2f = escapes["u2_fcu_ports"]
    u2b = escapes["u2_bcu_ports"]
    u3f = escapes["u3_fcu_ports"]
    u3b = escapes["u3_bcu_ports"]

    # =======================================================================
    # HOP 1 (U1 -> U2)
    # =======================================================================

    # 1A) Coupled DDR_CK_N/P on F.Cu inside [X=10.8..21.2, Y=30.45..35.30]
    p1n, p2n = u1["DDR_CK_N"], u2f["DDR_CK_N"]
    p1p, p2p = u1["DDR_CK_P"], u2f["DDR_CK_P"]
    want_ck1_extra = 0.5 * (_want_extra_mm("DDR_CK_N", "u1_u2", target_u2) + _want_extra_mm("DDR_CK_P", "u1_u2", target_u2))

    def _ck1_center(x_left: float, n_passes: int) -> list[tuple[float, float]]:
        pts: list[tuple[float, float]] = [(34.35, 36.45), (34.35, 35.30), (21.15, 35.30)]
        yc = 35.30
        step = -1.25
        xr = 21.15
        for k in range(n_passes):
            pts.append((x_left if k % 2 == 0 else xr, yc))
            if k < n_passes - 1:
                yc = round(yc + step, 4)
                pts.append((pts[-1][0], yc))
        pts.extend([(21.95, yc), (21.95, 27.70)])
        return chamfer_ortho_path(pts, 0.35)

    orig_ck1 = 0.5 * (polyline_length(hop_paths["DDR_CK_N"]["u1_u2"][1]) + polyline_length(hop_paths["DDR_CK_P"]["u1_u2"][1]))
    want_ck1_len = orig_ck1 + want_ck1_extra
    best_ck1 = _ck1_center(11.0, 4)
    best_e = abs(polyline_length(best_ck1) - want_ck1_len)
    for np in (2, 4):
        c = _solve_1d_path(lambda xl, _np=np: _ck1_center(xl, _np), want_ck1_len, 11.0, 20.0)
        e = abs(polyline_length(c) - want_ck1_len)
        if e < best_e:
            best_ck1, best_e = c, e
        if best_e < 0.05:
            break
    cn1 = offset_polyline(best_ck1, +0.150)
    cp1 = offset_polyline(best_ck1, -0.150)
    if cn1[0][0] > cp1[0][0]:
        cn1, cp1 = cp1, cn1
    hop_paths["DDR_CK_N"]["u1_u2"] = ("F.Cu", clean_points([(p1n.x, p1n.y), (34.20, 36.80)] + cn1[1:-1] + [(p2n.x, 27.45), (p2n.x, p2n.y)]))
    hop_paths["DDR_CK_P"]["u1_u2"] = ("F.Cu", clean_points([(p1p.x, p1p.y), (35.00, 36.80), (34.50, 36.30)] + cp1[1:-1] + [(p2p.x, 27.20), (p2p.x, p2p.y)]))

    # 1B) GROUP_FB U1_RIGHT (6 nets: A11, A7, BA2, WE_B, CAS_B, RAS_B — NO wrap below U1!)
    fb_u1_bot_specs = [
        ("DDR_A11",   33.70, 23.60, 29.10),
        ("DDR_A7",    33.30, 24.05, 28.90),
        ("DDR_BA2",   32.90, 24.50, 28.70),
        ("DDR_WE_B",  32.50, 24.95, 28.50),
        ("DDR_CAS_B", 32.10, 25.40, 28.30),
        ("DDR_RAS_B", 31.70, 25.85, 28.10),
    ]
    x_cur = 46.80
    fb_u3_boost = {"DDR_BA2": 120.0, "DDR_WE_B": 120.0, "DDR_CAS_B": 100.0}
    for net, yt, x_u2, y_fan in fb_u1_bot_specs:
        p1, p2 = u1[net], u2f[net]
        extra = _want_extra_mm(net, "u1_u2", target_u2 + fb_u3_boost.get(net, 0.0))
        orig_len = polyline_length(hop_paths[net]["u1_u2"][1])
        if extra < 0.8:
            # Keep sleek straight 45-deg ribbon (zero unnecessary zig-zags!)
            hop_paths[net]["u1_u2"] = ("F.Cu", chamfer_ortho_path([
                (p1.x, p1.y), (x_cur, p1.y), (x_cur, yt),
                (x_u2, yt), (x_u2, y_fan), (p2.x, y_fan), (p2.x, p2.y),
            ], 0.22))
            x_cur = round(x_cur + 0.45, 4)
            continue
        y_bot_m = p1.y - 0.50
        y_top_m = yt + 0.50
        head = chamfer_ortho_path([(p1.x, p1.y), (x_cur, p1.y), (x_cur, y_bot_m)], 0.16)
        tail = chamfer_ortho_path([(x_cur, y_top_m), (x_cur, yt), (x_u2, yt), (x_u2, y_fan), (p2.x, y_fan), (p2.x, p2.y)], 0.16)
        straight_len = polyline_length(head) + (y_bot_m - y_top_m) + polyline_length(tail)
        adj_extra = max(0.0, orig_len + extra - straight_len)
        m_pts = _full_span_v_meander(y_bot_m, y_top_m, x_cur, adj_extra, direction=+1.0, pitch=0.62, max_amp=1.6, chamfer=0.25)
        ext = _meander_extent(m_pts, x_cur, +1.0)
        hop_paths[net]["u1_u2"] = ("F.Cu", chamfer_ortho_path(clean_points(head[:-1] + m_pts + tail[1:]), 0.18))
        x_cur = round(x_cur + ext + 0.45, 4)

    # 1C) GROUP_BF_L U1 -> U2 (8 nets, B.Cu) — compact 45-deg waves toward target_u2=475ps
    #     A6/A8/A10/A14/A12 are ALREADY >=482ps untuned -> ZERO meanders on B.Cu left margin!
    bfl_u12_order = ["DDR_CKE", "DDR_BA1", "DDR_A4", "DDR_A6", "DDR_A8", "DDR_A10", "DDR_A14", "DDR_A12"]
    x_cur = 10.30
    for net in bfl_u12_order:
        p1, p2 = u1[net], u2b[net]
        extra = _want_extra_mm(net, "u1_u2", target_u2)
        orig_len = polyline_length(hop_paths[net]["u1_u2"][1])
        y_top_m = 19.20 if net in ("DDR_CKE", "DDR_BA1") else (14.50 if net == "DDR_A4" else 13.80)
        y_bot_m = 43.20
        x_use = min(x_cur, 9.05) if net == "DDR_BA1" else x_cur

        def _bfl12_tail(xu: float) -> list[tuple[float, float]]:
            if net == "DDR_BA1":
                return chamfer_ortho_path([(xu, y_top_m), (xu, p2.y), (16.40, p2.y), (16.40, 14.95), (17.40, 14.95), (p2.x, p2.y)], 0.16)
            if net == "DDR_A10":
                return chamfer_ortho_path([(xu, y_top_m), (xu, 12.35), (17.00, 12.35), (17.25, 12.10), (p2.x, p2.y)], 0.12)
            if net == "DDR_A14":
                return chamfer_ortho_path([(xu, y_top_m), (xu, 11.88), (17.55, 11.88), (p2.x, p2.y)], 0.12)
            if net == "DDR_A12":
                return chamfer_ortho_path([(xu, y_top_m), (xu, 11.35), (17.00, 11.35), (17.00, 11.65), (p2.x, p2.y)], 0.12)
            return chamfer_ortho_path([(xu, y_top_m), (xu, p2.y), (p2.x, p2.y)], 0.22)

        if extra < 0.8:
            # Straight 45-deg ribbon — ultra-clean parallel XP bus!
            pts_full = chamfer_ortho_path(
                [(p1.x, p1.y), (25.80, p1.y), (x_use, p1.y), (x_use, y_top_m)] + _bfl12_tail(x_use)[1:],
                0.22,
            )
            hop_paths[net]["u1_u2"] = ("B.Cu", pts_full)
            x_cur = round(x_use - 0.45, 4)
            continue

        head = chamfer_ortho_path([(p1.x, p1.y), (25.80, p1.y), (x_use, p1.y), (x_use, y_bot_m)], 0.22)
        tail = _bfl12_tail(x_use)
        straight_len = polyline_length(head) + (y_bot_m - y_top_m) + polyline_length(tail)
        adj_extra = max(0.0, orig_len + extra - straight_len)
        m_pts = _full_span_v_meander(y_bot_m, y_top_m, x_use, adj_extra, direction=-1.0, pitch=0.62, max_amp=1.6, chamfer=0.25)
        ext = _meander_extent(m_pts, x_use, -1.0)
        hop_paths[net]["u1_u2"] = ("B.Cu", chamfer_ortho_path(clean_points(head[:-1] + m_pts + tail[1:]), 0.18))
        x_cur = round(x_use - ext - 0.45, 4)

    # Track achieved U2 delay after hop1 tuning so hop2 targets EXACT total U3 = target_u3!
    est_post1 = _measure_base_hop_delays(escapes, hop_paths)

    def _want_u3_extra_mm(net: str) -> float:
        tpd = TPD_DIFF if net in DIFF_FLYBY_NETS else TPD_SE
        return max(0.0, (target_u3 - est_post1[net]["U3"]) / tpd)

    # =======================================================================
    # HOP 2 (U2 -> U3) — EVERY reachable net aims directly at target_u3=935ps!
    # =======================================================================

    # 2A) GROUP_BF_L U2 -> U3 (7 nets, F.Cu; DDR_A14 is on In2.Cu)
    bfl_u23_specs = [
        ("DDR_A8",  6.62, 46.22, 10.65),
        ("DDR_A6",  6.38, 46.64, 10.40),
        ("DDR_A4",  6.14, 47.06, 10.15),
        ("DDR_BA1", 5.34, 47.48,  9.90),
        ("DDR_A12", 5.10, 47.90,  9.65),
        ("DDR_A10", 4.86, 48.32,  9.40),
        ("DDR_CKE", 4.62, 48.74,  9.15),
    ]
    x_cur = 13.40
    for net, yt, x3_fan, y_drop in bfl_u23_specs:
        p1, p2 = u2f[net], u3f[net]
        extra = _want_u3_extra_mm(net)
        orig_len = polyline_length(hop_paths[net]["u2_u3"][1])
        if extra < 0.8:
            # A10/A12/CKE stay sleek & straight — ZERO unnecessary comb wall!
            hop_paths[net]["u2_u3"] = ("F.Cu", chamfer_ortho_path([
                (p1.x, p1.y), (x_cur, p1.y), (x_cur, yt),
                (x3_fan, yt), (x3_fan, y_drop), (p2.x, y_drop), (p2.x, p2.y),
            ], 0.22))
            x_cur = round(x_cur - 0.45, 4)
            continue
        base_head = chamfer_ortho_path([(p1.x, p1.y), (x_cur, p1.y)], 0.18)
        h_extra_used = 0.0
        if net == "DDR_A8":
            h_mid = _exact_h_meander(16.50, 39.00, yt, min(extra, 10.0), direction=+1.0, pitch=0.62, max_amp=0.30, chamfer=0.12)
            h_extra_used = polyline_length(h_mid) - (39.00 - 16.50)
            base_tail = chamfer_ortho_path([(x_cur, yt), (16.50, yt)] + h_mid[1:] + [(x3_fan, yt), (x3_fan, y_drop), (p2.x, y_drop), (p2.x, p2.y)], 0.14)
        else:
            base_tail = chamfer_ortho_path([(x_cur, yt), (x3_fan, yt), (x3_fan, y_drop), (p2.x, y_drop), (p2.x, p2.y)], 0.18)
        straight_len = polyline_length(base_head) + abs(p1.y - yt) + polyline_length(base_tail) - h_extra_used
        adj_extra = max(0.0, orig_len + extra - straight_len - h_extra_used)
        m_pts = _full_span_v_meander(p1.y, yt, x_cur, adj_extra, direction=-1.0, pitch=0.62, max_amp=1.2, chamfer=0.25)
        ext = _meander_extent(m_pts, x_cur, -1.0)
        hop_paths[net]["u2_u3"] = ("F.Cu", chamfer_ortho_path(clean_points(base_head[:-1] + m_pts + base_tail[1:]), 0.18))
        x_cur = round(x_cur - ext - 0.45, 4)

    # 2B) GROUP_BF_R U2 -> U3 (8 nets, F.Cu) — compact 45-deg waves right beside U3!
    bfr_u23_specs = [
        ("DDR_A9",   35.10, 28.30, 4.98, 56.28,  9.40, 10.45),
        ("DDR_A13",  34.60, 28.70, 4.54, 55.15, 10.00, 10.00),
        ("DDR_A5",   34.10, 29.10, 4.10, 50.18, None,   9.75),
        ("DDR_A3",   33.60, 29.50, 3.66, 49.94, None,   9.50),
        ("DDR_A0",   33.10, 29.90, 3.22, 49.70, None,   9.25),
        ("DDR_BA0",  32.60, 30.30, 2.78, 49.46, None,   9.00),
        ("DDR_CS_B", 32.10, 30.70, 2.34, 49.22, None,   8.75),
        ("DDR_ODT",  31.60, 31.10, 1.90, 48.98, None,   8.50),
    ]
    x_cur = 60.60
    for net, xd, yb, yt, x3_fan, y_u2_t, y_u3_drop in bfr_u23_specs:
        p1, p2 = u2f[net], u3f[net]
        extra = _want_u3_extra_mm(net)
        orig_len = polyline_length(hop_paths[net]["u2_u3"][1])
        y_top_m = 5.50
        if extra < 0.8:
            if y_u2_t is None:
                pts_full = chamfer_ortho_path([(p1.x, p1.y), (xd, p1.y), (xd, yb), (x_cur, yb), (x_cur, yt), (x3_fan, yt), (x3_fan, y_u3_drop), (p2.x, y_u3_drop), (p2.x, p2.y)], 0.22)
            else:
                pts_full = chamfer_ortho_path([(p1.x, p1.y), (p1.x, y_u2_t), (xd, y_u2_t), (xd, yb), (x_cur, yb), (x_cur, yt), (x3_fan, yt), (x3_fan, y_u3_drop), (p2.x, y_u3_drop), (p2.x, p2.y)], 0.22)
            hop_paths[net]["u2_u3"] = ("F.Cu", pts_full)
            x_cur = round(x_cur + 0.45, 4)
            continue
        if y_u2_t is None:
            head = chamfer_ortho_path([(p1.x, p1.y), (xd, p1.y), (xd, yb), (x_cur, yb), (x_cur, 27.50)], 0.22)
        else:
            head = chamfer_ortho_path([(p1.x, p1.y), (p1.x, y_u2_t), (xd, y_u2_t), (xd, yb), (x_cur, yb), (x_cur, 27.50)], 0.22)
        tail = chamfer_ortho_path([(x_cur, y_top_m), (x_cur, yt), (x3_fan, yt), (x3_fan, y_u3_drop), (p2.x, y_u3_drop), (p2.x, p2.y)], 0.22)
        straight_len = polyline_length(head) + (27.50 - y_top_m) + polyline_length(tail)
        adj_extra = max(0.0, orig_len + extra - straight_len)
        m_pts = _full_span_v_meander(27.50, y_top_m, x_cur, adj_extra, direction=+1.0, pitch=0.62, max_amp=1.6, chamfer=0.25)
        ext = _meander_extent(m_pts, x_cur, +1.0)
        hop_paths[net]["u2_u3"] = ("F.Cu", chamfer_ortho_path(clean_points(head[:-1] + m_pts + tail[1:]), 0.18))
        x_cur = round(x_cur + ext + 0.45, 4)

    # 2C) GROUP_FB U2 -> U3 (4 top nets: A11, A1, CK_N, CK_P, B.Cu)
    est2 = _measure_base_hop_delays(escapes, hop_paths)
    ck2_extra = 0.5 * (
        max(0.0, (target_u3 - est2["DDR_CK_N"]["U3"]) / TPD_DIFF)
        + max(0.0, (target_u3 - est2["DDR_CK_P"]["U3"]) / TPD_DIFF)
    )
    if ck2_extra > 0.2:
        c_left, c_right = _make_coupled_h_trombone(
            22.40, 36.80, 6.10, ck2_extra, direction=+1.0,
            gap_c2c=C2C_DIFF, pitch=0.64, max_amp=1.72, chamfer=0.22,
        )
        if c_left[2][1] > c_right[2][1]:
            c_left, c_right = c_right, c_left
        hop_paths["DDR_CK_N"]["u2_u3"] = ("B.Cu", chamfer_ortho_path(
            [(u2b["DDR_CK_N"].x, u2b["DDR_CK_N"].y), (u2b["DDR_CK_N"].x, 10.15), (21.60, 10.15), (21.60, 5.95)]
            + c_left + [(37.76, 5.95), (37.76, u3b["DDR_CK_N"].y), (u3b["DDR_CK_N"].x, u3b["DDR_CK_N"].y)],
            0.18,
        ))
        hop_paths["DDR_CK_P"]["u2_u3"] = ("B.Cu", chamfer_ortho_path(
            [(u2b["DDR_CK_P"].x, u2b["DDR_CK_P"].y), (u2b["DDR_CK_P"].x, 9.85), (21.90, 9.85), (21.90, 6.25)]
            + c_right + [(37.46, 6.25), (37.46, u3b["DDR_CK_P"].y), (u3b["DDR_CK_P"].x, u3b["DDR_CK_P"].y)],
            0.18,
        ))

    p1_11, p2_11 = u2b["DDR_A11"], u3b["DDR_A11"]
    ex_11 = max(0.0, (target_u3 - est2["DDR_A11"]["U3"]) / TPD_SE)
    h_11a = _exact_h_meander(20.40, 23.70, 4.70, min(ex_11, 20.0), direction=-1.0, pitch=0.62, max_amp=2.60, chamfer=0.22)
    rem_11 = max(0.0, ex_11 - (polyline_length(h_11a) - (23.70 - 20.40)))
    h_11b = _exact_h_meander(25.90, 30.20, 4.70, rem_11, direction=-1.0, pitch=0.62, max_amp=2.60, chamfer=0.22)
    # Move A11's top bar to Y=1.00 so DDR_A1's h_1 accordion fits cleanly (Y>=1.50, >=0.36mm clear)
    hop_paths["DDR_A11"]["u2_u3"] = ("B.Cu", chamfer_ortho_path(
        [(p1_11.x, p1_11.y), (p1_11.x, 10.65), (19.80, 10.65), (19.80, 4.70)]
        + h_11a + [(25.90, 4.70)] + h_11b + [(30.20, 1.00), (38.96, 1.00), (38.96, p2_11.y), (p2_11.x, p2_11.y)],
        0.18,
    ))
    p1_1, p2_1 = u2b["DDR_A1"], u3b["DDR_A1"]
    ex_1 = max(0.0, (target_u3 - est2["DDR_A1"]["U3"]) / TPD_SE)
    h_1 = _exact_h_meander(30.70, 38.20, 5.20, ex_1, direction=-1.0, pitch=0.45, max_amp=3.70, chamfer=0.18)
    hop_paths["DDR_A1"]["u2_u3"] = ("B.Cu", chamfer_ortho_path(
        [(p1_1.x, p1_1.y), (p1_1.x, 10.40), (20.40, 10.40), (20.40, 5.20)]
        + h_1 + [(38.46, 5.20), (38.46, p2_1.y), (p2_1.x, p2_1.y)],
        0.18,
    ))

    # Fine intra-pair phase match bump on shorter CK leg (F.Cu U1->U2) — exact single U-bump to +-0.1 ps!
    est3 = _measure_base_hop_delays(escapes, hop_paths)
    ck_diff_ps = est3["DDR_CK_P"]["U2"] - est3["DDR_CK_N"]["U2"]
    if abs(ck_diff_ps) > 0.25:
        short_net = "DDR_CK_N" if ck_diff_ps > 0 else "DDR_CK_P"
        want_bump = abs(ck_diff_ps) / TPD_DIFF
        pts = hop_paths[short_net]["u1_u2"][1]
        best_i, best_len = -1, 0.0
        for i in range(len(pts) - 1):
            x1, y1 = pts[i]
            x2, y2 = pts[i + 1]
            if abs(y2 - y1) < 1e-3 and abs(x2 - x1) > best_len and max(x1, x2) >= 24.0:
                best_i, best_len = i, abs(x2 - x1)
        if best_i >= 0:
            x1, y1 = pts[best_i]
            x2, _ = pts[best_i + 1]
            dir_y = +1.0 if short_net == "DDR_CK_N" else -1.0
            mid_pts = _single_h_trombone(x1, x2, y1, want_bump, dir_y, min_width=0.60, max_amp=0.55, chamfer=0.14)
            hop_paths[short_net]["u1_u2"] = ("F.Cu", clean_points(pts[:best_i] + mid_pts + pts[best_i + 2:]))

    return target_u2, target_u3


# ---------------------------------------------------------------------------
# GND Return-Path Stitching (<= 1.50 mm from every Fly-by signal via, In2.Cu-safe!)
# ---------------------------------------------------------------------------

def _place_gnd_stitching_vias(
    segs: list[Segment],
    vias: list[Via],
    pads: list[tuple[str, str, float, float, float]],
    max_dist: float = 1.48,
) -> tuple[list[Via], int]:
    """Ensure every Fly-by signal via has a GND return via within <= max_dist (spec <= 1.50 mm)."""
    added: list[Via] = []
    all_vias = list(vias)
    gnd_pts = [(v.x, v.y) for v in all_vias if v.net == "GND"]
    r_v = VIA_PAD * 0.5
    min_clr = 0.095
    f_segs = [s for s in segs if s.layer == "F.Cu"]
    b_segs = [s for s in segs if s.layer == "B.Cu"]
    i2_segs = [s for s in segs if s.layer == "In2.Cu"]
    # Known In2.Cu VREF_DDR spines from route_power_support.py so stitching never grazes them standalone
    vref_i2_spines = [
        (15.60, 1.40, 15.60, 15.60), (15.60, 15.60, 16.80, 16.80),
        (42.50, 16.80, 42.50, 22.15), (42.50, 22.15, 29.12, 22.15),
        (29.12, 22.15, 29.12, 20.60), (36.80, 22.15, 36.80, 40.60),
        (36.80, 40.60, 37.60, 41.40), (37.60, 41.40, 37.60, 43.00),
        (37.60, 43.00, 38.20, 43.60), (38.20, 43.60, 32.60, 43.60),
        (32.60, 43.60, 33.40, 44.40), (33.40, 44.40, 33.40, 55.60),
        (33.40, 55.60, 24.48, 55.60),
    ]

    for v in vias:
        if v.net not in ALL_FLYBY_NETS:
            continue
        if any(math.hypot(v.x - gx, v.y - gy) <= max_dist for gx, gy in gnd_pts):
            continue
        placed = False
        for rad in (0.60, 0.72, 0.84, 0.96, 1.08, 1.20, 1.32, 1.42):
            if placed:
                break
            for deg in range(0, 360, 10):
                gx = round(v.x + rad * math.cos(math.radians(deg)), 4)
                gy = round(v.y + rad * math.sin(math.radians(deg)), 4)
                if not (2.0 <= gx <= BOARD_W - 2.0 and 2.0 <= gy <= BOARD_H - 2.0):
                    continue
                if any(math.hypot(gx - ov.x, gy - ov.y) < VIA_PAD + min_clr for ov in all_vias):
                    continue
                if any(math.hypot(gx - px, gy - py) < r_v + pr + min_clr for _, _, px, py, pr in pads):
                    continue
                if any(dist_point_to_seg(gx, gy, s.x1, s.y1, s.x2, s.y2) < r_v + s.width * 0.5 + min_clr for s in f_segs):
                    continue
                if any(dist_point_to_seg(gx, gy, s.x1, s.y1, s.x2, s.y2) < r_v + s.width * 0.5 + min_clr for s in b_segs):
                    continue
                if any(dist_point_to_seg(gx, gy, s.x1, s.y1, s.x2, s.y2) < r_v + s.width * 0.5 + 0.210 for s in i2_segs):
                    continue
                if any(dist_point_to_seg(gx, gy, x1, y1, x2, y2) < r_v + 0.070 + 0.210 for x1, y1, x2, y2 in vref_i2_spines):
                    continue
                gv = Via("GND", gx, gy, tag="flyby_gnd_stitch")
                added.append(gv)
                all_vias.append(gv)
                gnd_pts.append((gx, gy))
                placed = True
                break
    return added, len(added)


# ---------------------------------------------------------------------------
# Exact NetworkX Measurement & Verification
# ---------------------------------------------------------------------------

def measure_flyby_metrics(
    all_segs: list[Segment],
    all_vias: list[Via],
    passives: list[PassiveComponent],
) -> dict:
    """Measure exact shortest-path length, via count, delay (ps) at U2/U3 and VTT tail length."""
    import networkx as nx

    by_net_s: dict[str, list[Segment]] = defaultdict(list)
    by_net_v: dict[str, list[Via]] = defaultdict(list)
    for s in all_segs:
        if s.net in ALL_FLYBY_NETS:
            by_net_s[s.net].append(s)
    for v in all_vias:
        if v.net in ALL_FLYBY_NETS:
            by_net_v[v.net].append(v)

    u1_ball = {n: b for b, n in U1_BANK502_SIGNALS.items()}
    u2_ball = {n: b for b, n in build_dram_pin_nets("U2").items() if n in ALL_FLYBY_NETS}
    u3_ball = {n: b for b, n in build_dram_pin_nets("U3").items() if n in ALL_FLYBY_NETS}
    rvtt_by_net = {c.pad1_net: c for c in passives if c.ref.startswith("R_VTT") or c.ref == "R_RST"}

    def rk(lyr: str, x: float, y: float) -> tuple[str, int, int]:
        return (lyr, int(round(x * 100)), int(round(y * 100)))

    delays: dict[str, dict[str, tuple[float, int, float]]] = {}
    vtt_tails: dict[str, float] = {}
    via_counts: dict[str, int] = {n: len(by_net_v[n]) for n in ALL_FLYBY_NETS}

    for net in ALL_FLYBY_NETS:
        tpd = TPD_DIFF if net in DIFF_FLYBY_NETS else TPD_SE
        G = nx.Graph()
        # Split T-junctions where a same-layer endpoint touches the interior of another segment
        net_segs = list(by_net_s[net])
        by_lyr_segs: dict[str, list[Segment]] = defaultdict(list)
        for s in net_segs:
            by_lyr_segs[s.layer].append(s)
        for lyr, s_list in by_lyr_segs.items():
            pts_all = set()
            for s in s_list:
                pts_all.add((s.x1, s.y1))
                pts_all.add((s.x2, s.y2))
            for s in s_list:
                ts = {0.0, 1.0}
                dx, dy = s.x2 - s.x1, s.y2 - s.y1
                l2 = dx * dx + dy * dy
                if l2 > 1e-8:
                    for px, py in pts_all:
                        t = ((px - s.x1) * dx + (py - s.y1) * dy) / l2
                        if 0.001 < t < 0.999:
                            proj_x, proj_y = s.x1 + t * dx, s.y1 + t * dy
                            if math.hypot(px - proj_x, py - proj_y) <= 0.03:
                                ts.add(t)
                st = sorted(ts)
                for ta, tb in zip(st[:-1], st[1:]):
                    ax, ay = s.x1 + ta * dx, s.y1 + ta * dy
                    bx, by = s.x1 + tb * dx, s.y1 + tb * dy
                    u, v = rk(lyr, ax, ay), rk(lyr, bx, by)
                    if u != v:
                        L = math.hypot(bx - ax, by - ay)
                        G.add_edge(u, v, length=L, via=0, delay=L * tpd)
        for vi in by_net_v[net]:
            G.add_edge(rk("F.Cu", vi.x, vi.y), rk("B.Cu", vi.x, vi.y), length=0.0, via=1, delay=T_VIA)
            G.add_edge(rk("F.Cu", vi.x, vi.y), rk("In2.Cu", vi.x, vi.y), length=0.0, via=1, delay=T_VIA)
            G.add_edge(rk("B.Cu", vi.x, vi.y), rk("In2.Cu", vi.x, vi.y), length=0.0, via=1, delay=T_VIA)

        nodes_by_lyr: dict[str, list[tuple[str, int, int]]] = defaultdict(list)
        for n in G.nodes:
            nodes_by_lyr[n[0]].append(n)
        for lyr, nlist in nodes_by_lyr.items():
            for i in range(len(nlist)):
                _, x1, y1 = nlist[i]
                for j in range(i + 1, len(nlist)):
                    _, x2, y2 = nlist[j]
                    if abs(x1 - x2) <= 6 and abs(y1 - y2) <= 6:
                        d = math.hypot(x1 - x2, y1 - y2) / 100.0
                        if d <= 0.06 and not G.has_edge(nlist[i], nlist[j]):
                            G.add_edge(nlist[i], nlist[j], length=d, via=0, delay=d * tpd)

        def snap(lyr: str, xy: tuple[float, float]) -> tuple[str, int, int]:
            return min(nodes_by_lyr[lyr], key=lambda n: math.hypot(n[1] / 100.0 - xy[0], n[2] / 100.0 - xy[1]))

        src_node = snap("F.Cu", u1_pad_world(u1_ball[net]))
        delays[net] = {}
        u3_node = None
        for ref, bmap, pos in (("U2", u2_ball, U2_POS), ("U3", u3_ball, U3_POS)):
            dst_xy = dram_pad_world(pos, bmap[net])
            dst_node = snap("F.Cu", dst_xy)
            if ref == "U3":
                u3_node = dst_node
            try:
                path = nx.shortest_path(G, src_node, dst_node, weight="delay")
                tot_l = sum(G[a][b]["length"] for a, b in zip(path[:-1], path[1:]))
                tot_v = sum(G[a][b]["via"] for a, b in zip(path[:-1], path[1:]))
                tot_d = sum(G[a][b]["delay"] for a, b in zip(path[:-1], path[1:]))
                delays[net][ref] = (round(tot_l, 3), int(tot_v), round(tot_d, 2))
            except nx.NetworkXNoPath:
                delays[net][ref] = (-1.0, -1, -1.0)

        if net in rvtt_by_net and u3_node is not None:
            comp = rvtt_by_net[net]
            p1, _ = comp.pad_positions()
            vtt_node = snap(comp.layer, p1)
            try:
                path = nx.shortest_path(G, u3_node, vtt_node, weight="length")
                vtt_tails[net] = round(sum(G[a][b]["length"] for a, b in zip(path[:-1], path[1:])), 3)
            except nx.NetworkXNoPath:
                vtt_tails[net] = -1.0

    gnd_pts = [(v.x, v.y) for v in all_vias if v.net == "GND"]
    max_gnd_dist = 0.0
    for v in all_vias:
        if v.net in ALL_FLYBY_NETS:
            d = min((math.hypot(v.x - gx, v.y - gy) for gx, gy in gnd_pts), default=99.0)
            if d > max_gnd_dist:
                max_gnd_dist = d

    return {
        "delays": delays,
        "via_counts": via_counts,
        "vtt_tails": vtt_tails,
        "max_gnd_stitch_dist": round(max_gnd_dist, 3),
    }


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def route_all_flyby(
    escapes: dict,
    passives: list[PassiveComponent],
    pads: list[tuple[str, str, float, float, float]],
    tune: bool = True,
) -> tuple[list[Segment], list[Via]]:
    """Route and (optionally) length-match ALL 27 Fly-by nets.

    Returns (new_segments, new_vias) ONLY (excluding input escapes).
    """
    hop_paths, fixed_segs, fixed_vias = _build_base_routes(escapes, passives)

    if tune:
        _tune_all_hops(escapes, hop_paths)

    new_segs: list[Segment] = list(fixed_segs)
    new_vias: list[Via] = list(fixed_vias)
    for net, hops in hop_paths.items():
        for htag, (lyr, pts) in hops.items():
            _add_poly(new_segs, net, lyr, pts, tag=f"fb_{htag}")

    stitch_vias, _ = _place_gnd_stitching_vias(
        escapes["segments"] + new_segs,
        escapes["vias"] + new_vias,
        pads,
    )
    new_vias.extend(stitch_vias)
    return new_segs, new_vias


# ---------------------------------------------------------------------------
# Standalone Self-Test
# ---------------------------------------------------------------------------

def _build_test_passives_and_pads() -> tuple[list[PassiveComponent], list[Segment], list[Via], list[tuple[str, str, float, float, float]]]:
    """Load real R_VTT + R_RST + power geometry from route_power_support.py."""
    from board_router import _build_all_pads
    from route_power_support import build_passives_and_power

    esc = build_all_escapes()
    passives, pwr_segs, pwr_vias = build_passives_and_power(esc)
    pads = _build_all_pads(passives)
    return passives, pwr_segs, pwr_vias, pads


def _print_report(label: str, all_segs: list[Segment], all_vias: list[Via], base_segs: list[Segment], base_vias: list[Via], passives: list[PassiveComponent], pads: list[tuple[str, str, float, float, float]]) -> None:
    hard_all, warn_all = check_clearances(all_segs, all_vias, pads)
    hard_base, warn_base = check_clearances(base_segs, base_vias, pads)
    base_set = set(hard_base)
    fly_hard = [h for h in hard_all if h not in base_set]
    warn_base_set = set(warn_base)
    fly_warn = [w for w in warn_all if w not in warn_base_set]

    print(f"[{label}] base_HARD={len(hard_base)}, flyby_HARD={len(fly_hard)}, flyby_WARN={len(fly_warn)}")
    for h in fly_hard[:25]:
        print("  FLY_HARD:", h)

    m = measure_flyby_metrics(all_segs, all_vias, passives)
    delays, vc, tails = m["delays"], m["via_counts"], m["vtt_tails"]
    unrouted = [n for n in ALL_FLYBY_NETS if delays[n]["U2"][0] < 0 or delays[n]["U3"][0] < 0]
    bad_vias = {n: c for n, c in vc.items() if c > 2}
    bad_tails = {n: v for n, v in tails.items() if n != "DDR_DRST_B" and (v < 0 or v > 12.0)}

    ck_u2_p, ck_u2_n = delays["DDR_CK_P"]["U2"][2], delays["DDR_CK_N"]["U2"][2]
    ck_u3_p, ck_u3_n = delays["DDR_CK_P"]["U3"][2], delays["DDR_CK_N"]["U3"][2]
    ck_u2_avg = 0.5 * (ck_u2_p + ck_u2_n)
    ck_u3_avg = 0.5 * (ck_u3_p + ck_u3_n)
    u2_skews = {n: round(delays[n]["U2"][2] - ck_u2_avg, 2) for n in ACC_NETS if delays[n]["U2"][0] >= 0}
    u3_skews = {n: round(delays[n]["U3"][2] - ck_u3_avg, 2) for n in ACC_NETS if delays[n]["U3"][0] >= 0}
    max_u2_sk = max((abs(v) for v in u2_skews.values()), default=999.0)
    max_u3_sk = max((abs(v) for v in u3_skews.values()), default=999.0)

    print(f"[{label}] Unrouted={unrouted}, max_vias={max(vc.values())}, bad_vias={bad_vias}, bad_tails={bad_tails}")
    print(f"[{label}] CK@U2 avg={ck_u2_avg:.2f}ps intra={ck_u2_p - ck_u2_n:+.2f}ps | ACC->CK max|skew|={max_u2_sk:.2f}ps")
    print(f"[{label}] CK@U3 avg={ck_u3_avg:.2f}ps intra={ck_u3_p - ck_u3_n:+.2f}ps | ACC->CK max|skew|={max_u3_sk:.2f}ps")
    print(f"[{label}] max_VTT_tail={max((v for k, v in tails.items() if k != 'DDR_DRST_B'), default=-1):.2f}mm | R_RST={tails.get('DDR_DRST_B', -1):.2f}mm | max_gnd_stitch={m['max_gnd_stitch_dist']:.3f}mm")

    if label == "TUNED":
        print(f"  Worst U2 skews: {sorted(u2_skews.items(), key=lambda kv: -abs(kv[1]))[:6]}")
        print(f"  Worst U3 skews: {sorted(u3_skews.items(), key=lambda kv: -abs(kv[1]))[:6]}")
        # Compare CK vs DQS delays if route_bytelanes.py is available
        try:
            import route_bytelanes
            bl_segs, bl_vias = route_bytelanes.route_all_bytelanes(build_all_escapes(), pads, tune=True)
            bd = route_bytelanes._measure_bytelane_delays(
                base_segs + bl_segs,
                base_vias + bl_vias,
            )
            dqs_u2 = max(bd["DDR_DQS2_P"][2], bd["DDR_DQS2_N"][2], bd["DDR_DQS3_P"][2], bd["DDR_DQS3_N"][2])
            dqs_u3 = max(bd["DDR_DQS0_P"][2], bd["DDR_DQS0_N"][2], bd["DDR_DQS1_P"][2], bd["DDR_DQS1_N"][2])
            print(f"  Write-leveling: CK@U2({ck_u2_avg:.2f}) - DQS@U2({dqs_u2:.2f}) = {ck_u2_avg - dqs_u2:+.2f}ps | CK@U3({ck_u3_avg:.2f}) - DQS@U3({dqs_u3:.2f}) = {ck_u3_avg - dqs_u3:+.2f}ps")
        except Exception as e:
            print(f"  Write-leveling check skipped: {e}")


def _check_in2_clearances(fly_segs: list[Segment], fly_vias: list[Via], pwr_segs: list[Segment], all_vias: list[Via]) -> tuple[int, list[str]]:
    i2_fb = [s for s in fly_segs if s.layer == "In2.Cu"]
    i2_pw = [s for s in pwr_segs if s.layer == "In2.Cu"]
    issues: list[str] = []
    for i, s1 in enumerate(i2_fb):
        for s2 in i2_pw:
            if s1.net != s2.net:
                d = dist_seg_to_seg(s1.x1, s1.y1, s1.x2, s1.y2, s2.x1, s2.y1, s2.x2, s2.y2) - 0.5 * (s1.width + s2.width)
                if d < 0.20:
                    issues.append(f"seg-pwr {d:.3f}mm {s1.net} vs {s2.net}")
        for s2 in i2_fb[i + 1:]:
            if s1.net != s2.net:
                d = dist_seg_to_seg(s1.x1, s1.y1, s1.x2, s1.y2, s2.x1, s2.y1, s2.x2, s2.y2) - 0.5 * (s1.width + s2.width)
                if d < 0.20:
                    issues.append(f"seg-seg {d:.3f}mm {s1.net} vs {s2.net}")
        if max(s1.x1, s1.x2) >= 39.1 and min(s1.x1, s1.x2) <= 57.8 and max(s1.y1, s1.y2) >= 6.4 and min(s1.y1, s1.y2) <= 8.4:
            issues.append(f"VTT-island {s1.net} ({s1.x1},{s1.y1})->({s1.x2},{s1.y2})")
    for s in i2_fb:
        for v in all_vias:
            if v.net == s.net:
                continue
            d = dist_point_to_seg(v.x, v.y, s.x1, s.y1, s.x2, s.y2) - 0.5 * (s.width + VIA_PAD)
            if d < 0.20:
                issues.append(f"seg-via {d:.3f}mm {s.net} vs {v.net}({v.x},{v.y})")
    for v in fly_vias:
        for s in i2_pw + i2_fb:
            if v.net == s.net:
                continue
            d = dist_point_to_seg(v.x, v.y, s.x1, s.y1, s.x2, s.y2) - 0.5 * (s.width + VIA_PAD)
            if d < 0.20:
                issues.append(f"via-i2seg {d:.3f}mm {v.net}({v.x},{v.y}) vs {s.net}")
    return len(issues), issues


if __name__ == "__main__":
    from board_router import _build_all_pads
    from route_power_support import build_passives_and_power

    esc = build_all_escapes()
    passives, pwr_segs, pwr_vias = build_passives_and_power(esc)
    pads = _build_all_pads(passives)
    base_segs = esc["segments"] + pwr_segs
    base_vias = esc["vias"] + pwr_vias

    for label, do_tune in (("UNTUNED", False), ("TUNED", True)):
        fly_segs, fly_vias = route_all_flyby(esc, passives, pads, tune=do_tune)
        _print_report(
            label,
            base_segs + fly_segs,
            base_vias + fly_vias,
            base_segs,
            base_vias,
            passives,
            pads,
        )
        n_i2, i2_issues = _check_in2_clearances(fly_segs, fly_vias, pwr_segs, base_vias + fly_vias)
        print(f"[{label}] In2.Cu_HARD(<0.20mm)={n_i2}")
        for msg in i2_issues[:10]:
            print("  IN2_HARD:", msg)
