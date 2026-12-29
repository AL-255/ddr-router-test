"""Geometric primitives, 45-degree polyline/diff-pair/meander builders, and fast Shapely checker."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable

from shapely.geometry import LineString, Point, box
from shapely.strtree import STRtree

from pinouts import (
    ACC_NETS,
    BGA_PAD,
    BYTE_LANES,
    CK_NETS,
    CLR_3W,
    CLR_4W,
    CLR_5W,
    CLR_NECK,
    GAP_DIFF,
    RST_NETS,
    T_VIA,
    TPD_DIFF,
    TPD_SE,
    U1_POS,
    U2_POS,
    U3_POS,
    VIA_DRILL,
    VIA_PAD,
    W_DIFF,
    W_NECK,
    W_SE,
)


@dataclass
class Segment:
    net: str
    layer: str  # "F.Cu" or "B.Cu"
    x1: float
    y1: float
    x2: float
    y2: float
    width: float
    tag: str = ""  # optional label e.g. "u1_u2", "u2_u3", "u3_vtt", "stub"

    @property
    def length(self) -> float:
        return math.hypot(self.x2 - self.x1, self.y2 - self.y1)


@dataclass
class Via:
    net: str
    x: float
    y: float
    drill: float = VIA_DRILL
    pad: float = VIA_PAD
    tag: str = ""


@dataclass
class PassiveComponent:
    ref: str
    value: str
    footprint: str  # e.g. "R_0402" or "C_0402"
    x: float
    y: float
    rot: float
    pad1_net: str
    pad2_net: str
    layer: str = "F.Cu"

    def pad_positions(self) -> tuple[tuple[float, float], tuple[float, float]]:
        # Official KiCad 10 footprints: R_0402_1005Metric (±0.51, 0), C_0402_1005Metric (±0.48, 0)
        offset = 0.51 if self.footprint.startswith("R_") else 0.48
        r = math.radians(self.rot)
        c, s = math.cos(r), math.sin(r)
        dx, dy = offset * c, -offset * s
        return (
            (round(self.x - dx, 4), round(self.y - dy, 4)),
            (round(self.x + dx, 4), round(self.y + dy, 4)),
        )


# BGA neckdown regions: exact match to official KiCad 10 F.CrtYd + 0.50 mm collar:
# U1 (Xilinx_CLG400, F.CrtYd ±9.5): [45.00, 56.00]..[65.00, 76.00]
# U2 (Micron_FBGA-96_7.5x13.5mm, F.CrtYd ±4.75 x ±7.75): [28.75, 23.75]..[39.25, 40.25]
# U3 (Micron_FBGA-96_7.5x13.5mm, F.CrtYd ±4.75 x ±7.75): [70.75, 23.75]..[81.25, 40.25]
NECKDOWN_BOXES = [
    (U1_POS[0] - 10.00, U1_POS[1] - 10.00, U1_POS[0] + 10.00, U1_POS[1] + 10.00),
    (U2_POS[0] - 5.25,  U2_POS[1] - 8.25,  U2_POS[0] + 5.25,  U2_POS[1] + 8.25),
    (U3_POS[0] - 5.25,  U3_POS[1] - 8.25,  U3_POS[0] + 5.25,  U3_POS[1] + 8.25),
]
NECKDOWN_SHAPES = [box(*b) for b in NECKDOWN_BOXES]


def in_neckdown(x: float, y: float) -> bool:
    return any(x0 <= x <= x1 and y0 <= y <= y1 for (x0, y0, x1, y1) in NECKDOWN_BOXES)


def net_group(net: str) -> str:
    if net in CK_NETS:
        return "CLOCK"
    if net in ACC_NETS:
        return "ACC"
    if net in RST_NETS:
        return "RST"
    for b, nets in BYTE_LANES.items():
        if net in nets:
            return f"BYTE{b}"
    return "OTHER"


def is_diff_pair(n1: str, n2: str) -> bool:
    if n1 == n2:
        return False
    if {n1, n2} == {"DDR_CK_P", "DDR_CK_N"}:
        return True
    for b in range(4):
        if {n1, n2} == {f"DDR_DQS{b}_P", f"DDR_DQS{b}_N"}:
            return True
    return False


def is_dqs(net: str) -> bool:
    return net.startswith("DDR_DQS")


def required_clearance_e2e(n1: str, n2: str, neckdown: bool = False) -> float:
    """Return required edge-to-edge clearance (mm) per docs/STACKUP_AND_CONSTRAINTS.md §3.3."""
    if n1 == n2:
        return 0.0
    if neckdown:
        return CLR_NECK
    if is_diff_pair(n1, n2):
        return GAP_DIFF - 0.015  # allow minor 45-deg corner rounding tolerance
    g1, g2 = net_group(n1), net_group(n2)
    if g1 == "OTHER" or g2 == "OTHER":
        return 0.150
    if g1 == "CLOCK" or g2 == "CLOCK":
        return CLR_5W
    if is_dqs(n1) or is_dqs(n2):
        return CLR_4W
    if g1 != g2:
        return CLR_4W
    return CLR_3W


def clean_points(pts: list[tuple[float, float]], eps: float = 1e-4) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for x, y in pts:
        xr, yr = round(x, 4), round(y, 4)
        if not out or math.hypot(xr - out[-1][0], yr - out[-1][1]) > eps:
            out.append((xr, yr))
    return out


def chamfer_ortho_path(
    pts: list[tuple[float, float]],
    chamfer: float = 0.25,
) -> list[tuple[float, float]]:
    """Replace 90-degree bends with clean 45-degree chamfers (clamped to 40% of adjacent lengths)."""
    pts = clean_points(pts)
    if len(pts) < 3:
        return pts
    out: list[tuple[float, float]] = [pts[0]]
    for i in range(1, len(pts) - 1):
        x0, y0 = pts[i - 1]
        x1, y1 = pts[i]
        x2, y2 = pts[i + 1]
        dx1, dy1 = x1 - x0, y1 - y0
        dx2, dy2 = x2 - x1, y2 - y1
        l1 = math.hypot(dx1, dy1)
        l2 = math.hypot(dx2, dy2)
        if l1 < 1e-4 or l2 < 1e-4:
            continue
        ux1, uy1 = dx1 / l1, dy1 / l1
        ux2, uy2 = dx2 / l2, dy2 / l2
        dot = ux1 * ux2 + uy1 * uy2
        # Only skip already-straight (>=170 deg) or gentle 135-deg-or-wider bends (dot >= 0.65)
        if dot > 0.65:
            out.append((x1, y1))
            continue
        # For 90-deg bends (dot~0), exact 45-deg bevel takes c on each leg.
        # For sharper corners (dot<0), clamp chamfer safely so segments stay octilinear/obtuse.
        c = min(chamfer, 0.42 * l1, 0.42 * l2)
        if c < 0.015:
            out.append((x1, y1))
            continue
        out.append((round(x1 - ux1 * c, 4), round(y1 - uy1 * c, 4)))
        out.append((round(x1 + ux2 * c, 4), round(y1 + uy2 * c, 4)))
    out.append(pts[-1])
    return clean_points(out)


def polyline_length(pts: list[tuple[float, float]]) -> float:
    return sum(math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]) for i in range(len(pts) - 1))


def poly_to_segments(
    net: str,
    layer: str,
    pts: list[tuple[float, float]],
    width: float,
    neck_width: float | None = W_NECK,
    tag: str = "",
) -> list[Segment]:
    """Convert polyline points into Segment objects, splitting cleanly at BGA neckdown boundaries."""
    pts = clean_points(pts)
    segs: list[Segment] = []
    for i in range(len(pts) - 1):
        x1, y1 = pts[i]
        x2, y2 = pts[i + 1]
        if math.hypot(x2 - x1, y2 - y1) < 1e-4:
            continue
        if neck_width is None or neck_width >= width:
            segs.append(Segment(net, layer, x1, y1, x2, y2, width, tag))
            continue
        # Subdivide at intersections with NECKDOWN_SHAPES
        line = LineString([(x1, y1), (x2, y2)])
        ts = {0.0, 1.0}
        for nb in NECKDOWN_SHAPES:
            inter = line.intersection(nb.boundary)
            if inter.is_empty:
                continue
            geoms = list(inter.geoms) if hasattr(inter, "geoms") else [inter]
            for g in geoms:
                if isinstance(g, Point):
                    t = line.project(g, normalized=True)
                    if 0.001 < t < 0.999:
                        ts.add(t)
        t_list = sorted(ts)
        for a, b in zip(t_list[:-1], t_list[1:]):
            p1 = line.interpolate(a, normalized=True)
            p2 = line.interpolate(b, normalized=True)
            pm = line.interpolate(0.5 * (a + b), normalized=True)
            w = neck_width if in_neckdown(pm.x, pm.y) else width
            if math.hypot(p2.x - p1.x, p2.y - p1.y) > 1e-4:
                segs.append(
                    Segment(
                        net,
                        layer,
                        round(p1.x, 4),
                        round(p1.y, 4),
                        round(p2.x, 4),
                        round(p2.y, 4),
                        w,
                        tag,
                    )
                )
    return segs


def make_horizontal_meander(
    x_start: float,
    x_end: float,
    y_base: float,
    extra_len: float,
    direction: float,  # +1.0 for +Y bumps, -1.0 for -Y bumps
    pitch: float = 0.60,  # center-to-center leg pitch (>= 0.42+0.14 = 0.56 -> E2E >= 0.42mm = 4W!)
    max_amp: float = 3.0,
    chamfer: float = 0.18,
) -> list[tuple[float, float]]:
    """Generate a smooth 45-degree chamfered serpentine along a horizontal span [x_start, x_end].

    Returns intermediate points (inclusive of start/end) whose length equals |x_end - x_start| + extra_len.
    """
    if extra_len <= 0.05:
        return [(x_start, y_base), (x_end, y_base)]

    sgn = 1.0 if x_end >= x_start else -1.0
    span = abs(x_end - x_start)
    margin = 0.25
    avail = span - 2 * margin
    if avail < 2 * pitch:
        return [(x_start, y_base), (x_end, y_base)]

    # Each half-wave (up + flat + down) consumes width `pitch` and adds length:
    # Vertical excursion `amp` with 45-deg chamfers `c` on 4 corners:
    # Straight span for one lobe = 2 * pitch (one lobe up and back down)
    # Wait: a single U-lobe of width `w_lobe = pitch` (center-to-center of vertical legs)
    # has two vertical legs of height `amp` and chamfer `c` at 4 corners.
    # Straight horizontal distance consumed = w_lobe + 2*c (entry/exit chamfers).
    # Extra path length per U-lobe = 2 * amp - 4 * c * (2 - sqrt(2))
    # Let's use clean N lobes spaced at `step = 2 * pitch` (so adjacent vertical legs are `pitch` apart!).
    c = min(chamfer, pitch * 0.30)
    max_lobes = max(1, int(avail // (2.0 * pitch)))

    # Pick minimum number of lobes whose required amp <= max_amp
    # Extra length per lobe of height `amp` (with 45-deg miter c at all 4 corners):
    # Path of one lobe over horizontal span `2*pitch`:
    #   (0,0) -> (pitch - c, 0)? No:
    #   start at x0:
    #     (x0, 0) -> (x0+c, dir*c) -> (x0+c, dir*(amp-c)) -> (x0+2c, dir*amp)
    #     -> (x0+pitch-2c? Wait: leg 1 is at x0+c, leg 2 is at x0+c+pitch!)
    # Let's check leg-to-leg C2C spacing!
    #   Leg 1 vertical at x = x0 + c
    #   Leg 2 vertical at x = x0 + c + pitch  (C2C spacing = pitch!)
    #   Next lobe Leg 1 at x = x0 + c + 2*pitch (C2C spacing = pitch!)
    # Check horizontal width of 1 lobe: from x0 to x0 + 2*pitch!
    # Exact path length of 1 lobe:
    #   (x0, 0) -> (x0+c, d*c): c*sqrt(2)
    #   -> (x0+c, d*(amp-c)): amp - 2c
    #   -> (x0+2c, d*amp): c*sqrt(2)
    #   -> (x0+pitch, d*amp): pitch - 2c
    #   -> (x0+pitch+c, d*(amp-c)): c*sqrt(2)
    #   -> (x0+pitch+c, d*c): amp - 2c
    #   -> (x0+pitch+2c, 0): c*sqrt(2)
    #   -> (x0+2*pitch, 0): pitch - 2c
    # Total lobe path = 2*amp + 2*pitch + 4*c*(sqrt(2) - 2)
    # Straight distance = 2*pitch
    # Exact extra length per lobe = 2*amp - 4*c*(2 - sqrt(2))  (valid for amp >= 2*c)
    loss_per_lobe = 4.0 * c * (2.0 - math.sqrt(2.0))

    n_lobes = max_lobes
    for k in range(1, max_lobes + 1):
        amp_k = (extra_len / k + loss_per_lobe) / 2.0
        if amp_k <= max_amp:
            n_lobes = k
            break

    amp = (extra_len / n_lobes + loss_per_lobe) / 2.0
    amp = min(amp, max_amp)
    if amp < 2.0 * c + 0.02:
        # Use single small triangle bump for tiny extra_len!
        # (x0,0) -> (x0+h, d*h) -> (x0+2h, 0): extra = 2*h*(sqrt(2)-1)
        h = extra_len / (2.0 * (math.sqrt(2.0) - 1.0))
        h = min(h, max_amp, avail / 2.0)
        xm = 0.5 * (x_start + x_end)
        return clean_points([
            (x_start, y_base),
            (xm - sgn * h, y_base),
            (xm, y_base + direction * h),
            (xm + sgn * h, y_base),
            (x_end, y_base),
        ])

    total_w = n_lobes * 2.0 * pitch
    x0 = x_start + sgn * (0.5 * (span - total_w))
    pts: list[tuple[float, float]] = [(x_start, y_base)]
    d = direction
    for i in range(n_lobes):
        bx = x0 + sgn * (i * 2.0 * pitch)
        pts.extend([
            (bx, y_base),
            (bx + sgn * c, y_base + d * c),
            (bx + sgn * c, y_base + d * (amp - c)),
            (bx + sgn * 2 * c, y_base + d * amp),
            (bx + sgn * pitch, y_base + d * amp),
            (bx + sgn * (pitch + c), y_base + d * (amp - c)),
            (bx + sgn * (pitch + c), y_base + d * c),
            (bx + sgn * (pitch + 2 * c), y_base),
        ])
    pts.append((x_end, y_base))
    return clean_points(pts)


def make_vertical_meander(
    y_start: float,
    y_end: float,
    x_base: float,
    extra_len: float,
    direction: float,  # +1.0 for +X bumps, -1.0 for -X bumps
    pitch: float = 0.60,
    max_amp: float = 3.0,
    chamfer: float = 0.18,
) -> list[tuple[float, float]]:
    """Mirror of make_horizontal_meander along a vertical span [y_start, y_end]."""
    h_pts = make_horizontal_meander(y_start, y_end, x_base, extra_len, direction, pitch, max_amp, chamfer)
    return [(y, x) for (x, y) in h_pts]


def offset_polyline(pts: list[tuple[float, float]], offset: float) -> list[tuple[float, float]]:
    """Compute clean miter-joined parallel offset of an octilinear polyline (left = +offset in screen coords)."""
    pts = clean_points(pts)
    if len(pts) < 2:
        return pts

    def unit_normal(p1: tuple[float, float], p2: tuple[float, float]) -> tuple[float, float]:
        dx, dy = p2[0] - p1[0], p2[1] - p1[1]
        L = math.hypot(dx, dy)
        return (-dy / L, dx / L)

    out: list[tuple[float, float]] = []
    for i in range(len(pts)):
        if i == 0:
            nx, ny = unit_normal(pts[0], pts[1])
            out.append((round(pts[0][0] + offset * nx, 4), round(pts[0][1] + offset * ny, 4)))
        elif i == len(pts) - 1:
            nx, ny = unit_normal(pts[-2], pts[-1])
            out.append((round(pts[-1][0] + offset * nx, 4), round(pts[-1][1] + offset * ny, 4)))
        else:
            n1 = unit_normal(pts[i - 1], pts[i])
            n2 = unit_normal(pts[i], pts[i + 1])
            bx, by = n1[0] + n2[0], n1[1] + n2[1]
            denom = bx * n1[0] + by * n1[1]
            if abs(denom) < 1e-4:
                out.append((round(pts[i][0] + offset * n1[0], 4), round(pts[i][1] + offset * n1[1], 4)))
            else:
                scale = offset / denom
                out.append((round(pts[i][0] + scale * bx, 4), round(pts[i][1] + scale * by, 4)))
    return out


def check_clearances(
    segments: list[Segment],
    vias: list[Via],
    pads: list[tuple[str, str, float, float, float]],  # (net, layer, x, y, radius)
) -> tuple[list[str], list[str]]:
    """Fast Shapely clearance checker returning (hard_drc_errors, hs_3w_warnings)."""
    hard_errors: list[str] = []
    hs_warnings: list[str] = []

    for layer in ("F.Cu", "B.Cu"):
        geoms = []
        meta = []  # (kind, net, radius, is_neck, desc)
        for s in segments:
            if s.layer != layer:
                continue
            ls = LineString([(s.x1, s.y1), (s.x2, s.y2)])
            xm, ym = 0.5 * (s.x1 + s.x2), 0.5 * (s.y1 + s.y2)
            neck = in_neckdown(xm, ym) or s.width <= W_NECK + 1e-4
            geoms.append(ls)
            meta.append(("seg", s.net, s.width * 0.5, neck, f"seg({s.net}@{layer} {s.x1:.2f},{s.y1:.2f}->{s.x2:.2f},{s.y2:.2f})"))
        for v in vias:
            geoms.append(Point(v.x, v.y))
            meta.append(("via", v.net, v.pad * 0.5, True, f"via({v.net} {v.x:.2f},{v.y:.2f})"))
        for net, pl, px, py, rad in pads:
            if pl != layer:
                continue
            geoms.append(Point(px, py))
            meta.append(("pad", net, rad, True, f"pad({net}@{layer} {px:.2f},{py:.2f})"))

        tree = STRtree(geoms)
        for i, g in enumerate(geoms):
            k1, n1, r1, nk1, d1 = meta[i]
            # Query within max possible clearance (0.56 + 0.4 = 1.0 mm)
            cand = tree.query(g.buffer(1.05))
            for j in cand:
                if j <= i:
                    continue
                k2, n2, r2, nk2, d2 = meta[j]
                if n1 and n1 == n2:
                    continue
                if k1 == "pad" and k2 == "pad":
                    continue
                dist = g.distance(geoms[j])
                e2e = dist - r1 - r2
                hard_lim = 0.0895 if (nk1 or nk2) else 0.095
                if e2e < hard_lim:
                    hard_errors.append(f"[{layer}] HARD {e2e:.4f}mm < {hard_lim:.4f}mm: {d1} vs {d2}")
                elif k1 == "seg" and k2 == "seg" and not (nk1 or nk2):
                    req = required_clearance_e2e(n1, n2, neckdown=False)
                    if e2e < req - 0.008:
                        hs_warnings.append(f"[{layer}] 3W/kW {e2e:.4f}mm < {req:.3f}mm: {d1} vs {d2}")

    return hard_errors, hs_warnings


def check_bend_angles(
    segments: list[Segment],
    min_angle_deg: float = 130.0,
    hs_only: bool = False,
) -> dict[str, object]:
    """Audit all degree-2 trace corners across layers for bend-angle purity."""
    from collections import defaultdict

    adj: dict[tuple[str, str, int, int], list[tuple[int, int]]] = defaultdict(list)

    def _pk(x: float, y: float) -> tuple[int, int]:
        return (int(round(x * 1000)), int(round(y * 1000)))

    for s in segments:
        if hs_only and (not s.net.startswith("DDR_") or s.net in ("DDR_VRN", "DDR_VRP")):
            continue
        p1, p2 = _pk(s.x1, s.y1), _pk(s.x2, s.y2)
        if p1 == p2:
            continue
        adj[(s.net, s.layer, p1[0], p1[1])].append(p2)
        adj[(s.net, s.layer, p2[0], p2[1])].append(p1)

    total = 0
    acute = 0
    right = 0
    low_obtuse = 0
    obtuse_ok = 0
    bad_list: list[tuple[str, str, float, float, float]] = []

    for (net, lyr, px, py), nbrs in adj.items():
        if len(nbrs) != 2:
            continue
        a, b = nbrs
        v1 = (a[0] - px, a[1] - py)
        v2 = (b[0] - px, b[1] - py)
        l1 = math.hypot(v1[0], v1[1])
        l2 = math.hypot(v2[0], v2[1])
        if l1 < 1e-6 or l2 < 1e-6:
            continue
        cos_t = max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / (l1 * l2)))
        ang = math.degrees(math.acos(cos_t))
        total += 1
        if ang < 85.0:
            acute += 1
            bad_list.append((net, lyr, px / 1000.0, py / 1000.0, round(ang, 1)))
        elif ang < 95.0:
            right += 1
            bad_list.append((net, lyr, px / 1000.0, py / 1000.0, round(ang, 1)))
        elif ang < min_angle_deg:
            low_obtuse += 1
            bad_list.append((net, lyr, px / 1000.0, py / 1000.0, round(ang, 1)))
        else:
            obtuse_ok += 1

    return {
        "total": total,
        "acute": acute,
        "right": right,
        "low_obtuse": low_obtuse,
        "obtuse_ok": obtuse_ok,
        "purity_pct": round(100.0 * obtuse_ok / max(1, total), 2),
        "bad": bad_list,
    }
