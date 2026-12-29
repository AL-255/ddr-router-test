"""PCB copper rendering: kicad-cli SVG views plus dual-mode by-layer & by-group PNGs."""

from __future__ import annotations

import html
import io
import math
import re
import subprocess
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import resvg_py
from PIL import Image

from ..io.kicad_reader import read_kicad_pcb
from ..model.board import BoardModel, Pad
from ..model.geometry import TraceArc, TraceSegment
from .kicad_drc import find_kicad_cli

# Dark PCB theme palette (consistent across by_layer and by_group)
BG_COLOR = "#111317"
BOARD_FILL = "#161A20"
PANEL_FILL = "#0D1014"
EDGE_COLOR = "#E2E8F0"
COURTYARD_COLOR = "#475569"
PAD_FILL = "#5B6573"
PAD_BGA_FILL = "#647080"
VIA_RING_COLOR = "#D4AF37"
TEXT_PRIMARY = "#F1F5F9"
TEXT_MUTED = "#94A3B8"

# Mode 1: By-layer colors (F.Cu Red, B.Cu Blue, In2.Cu Gold)
LAYER_STYLES: Dict[str, Tuple[str, float, str, int]] = {
    # layer_name -> (hex_color, alpha, legend_label, z_order)
    "In1.Cu": ("#94A3B8", 0.55, "In1.Cu", 10),
    "In2.Cu": ("#F59E0B", 0.80, "In2.Cu (Gold)", 20),
    "In3.Cu": ("#A78BFA", 0.65, "In3.Cu", 22),
    "B.Cu": ("#3B82F6", 0.84, "B.Cu (Blue)", 30),
    "F.Cu": ("#E04644", 0.96, "F.Cu (Red)", 40),
}

# Mode 2: By-signal-group colors (32-bit BYTE0..3 and 64-bit BYTE0..7)
GROUP_ORDER: Tuple[str, ...] = (
    "PWR/SUP",
    "ACC+RST",
    "BYTE0",
    "BYTE1",
    "BYTE2",
    "BYTE3",
    "BYTE4",
    "BYTE5",
    "BYTE6",
    "BYTE7",
    "DQS",
    "CK",
)

GROUP_STYLES: Dict[str, Tuple[str, str, int, float]] = {
    # group -> (hex_color, legend_label, z_order, base_opacity_multiplier)
    "PWR/SUP": ("#334155", "PWR / REF / SUP", 10, 0.35),
    "ACC+RST": ("#FFB800", "ACC + RST", 20, 1.00),
    "BYTE0": ("#10B981", "BYTE0 (DQ0-7, DM0)", 30, 1.00),
    "BYTE1": ("#38BDF8", "BYTE1 (DQ8-15, DM1)", 31, 1.00),
    "BYTE2": ("#F97316", "BYTE2 (DQ16-23, DM2)", 32, 1.00),
    "BYTE3": ("#A855F7", "BYTE3 (DQ24-31, DM3)", 33, 1.00),
    "BYTE4": ("#84CC16", "BYTE4 (DQ32-39, DM4)", 34, 1.00),
    "BYTE5": ("#14B8A6", "BYTE5 (DQ40-47, DM5)", 35, 1.00),
    "BYTE6": ("#EF4444", "BYTE6 (DQ48-55, DM6)", 36, 1.00),
    "BYTE7": ("#818CF8", "BYTE7 (DQ56-63, DM7)", 37, 1.00),
    "DQS": ("#FF2E93", "DQS (DQS0-7 P/N)", 50, 1.00),
    "CK": ("#00F5FF", "CK (Diff Clock P/N)", 60, 1.00),
}

_GROUP_LAYER_ALPHA: Dict[str, float] = {
    "F.Cu": 0.96,
    "B.Cu": 0.80,
    "In2.Cu": 0.72,
    "In1.Cu": 0.50,
}

_RE_CK = re.compile(r"^(?:DDR_?)?(?:M_)?(?:CK|CLK)(?:0)?(?:_[PNTC]|[PNTC])?$")
_RE_DQS = re.compile(r"^(?:DDR_?)?DQS(\d+)(?:_[PNTC]|[PNTC])?$")
_RE_DQ = re.compile(r"^(?:DDR_?)?DQ(\d+)$")
_RE_DM = re.compile(r"^(?:DDR_?)?DM(\d+)$")
_RE_ACC = re.compile(
    r"^(?:DDR_?)?(?:"
    r"A\d{1,2}|ADDR\d{1,2}|"
    r"BA\d|BG\d|"
    r"RAS(?:_?B|_?N|#)?|CAS(?:_?B|_?N|#)?|WE(?:_?B|_?N|#)?|"
    r"CS\d*(?:_?B|_?N|#)?|CKE\d*|ODT\d*|"
    r"DRST(?:_?B|_?N|#)?|RESET(?:_?B|_?N|#)?|RST(?:_?B|_?N|#)?|"
    r"ACT(?:_?B|_?N|#)?|PAR(?:ITY)?"
    r")$"
)


def classify_ddr_signal_group(net_name: str) -> str:
    """Classify a KiCad net name into CK, DQS, BYTE0..BYTE7, ACC+RST, or PWR/SUP."""
    raw = (net_name or "").strip()
    if not raw:
        return "PWR/SUP"
    # Strip hierarchical sheet prefix if present (e.g. "/DDR3/DDR_DQ0")
    leaf = raw.split("/")[-1].strip().upper()
    if not leaf:
        return "PWR/SUP"

    # Quick exclusion for termination / reference / power rails
    if any(tok in leaf for tok in ("VTT", "VREF", "VDD", "VCC", "GND", "VSS", "_ZQ", "VRN", "VRP")):
        return "PWR/SUP"

    if _RE_CK.match(leaf):
        return "CK"
    if _RE_DQS.match(leaf):
        return "DQS"
    m_dq = _RE_DQ.match(leaf)
    if m_dq:
        byte_idx = int(m_dq.group(1)) // 8
        if 0 <= byte_idx <= 7:
            return f"BYTE{byte_idx}"
    m_dm = _RE_DM.match(leaf)
    if m_dm:
        byte_idx = int(m_dm.group(1))
        if 0 <= byte_idx <= 7:
            return f"BYTE{byte_idx}"
    if _RE_ACC.match(leaf):
        return "ACC+RST"
    return "PWR/SUP"


def export_pcb_svg(
    pcb_path: Union[str, Path],
    svg_path: Union[str, Path],
    *,
    layers: Sequence[str] = ("F.Cu", "B.Cu", "Edge.Cuts"),
    check_zones: bool = True,
    kicad_cli: Optional[Union[str, Path]] = None,
    timeout_s: float = 120.0,
) -> Path:
    """Export selected layers of a KiCad PCB to a single SVG via ``kicad-cli``."""
    cli = find_kicad_cli(kicad_cli)
    pcb = Path(pcb_path)
    out = Path(svg_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        str(cli),
        "pcb",
        "export",
        "svg",
        "--mode-single",
        "--page-size-mode",
        "2",
        "--exclude-drawing-sheet",
    ]
    if check_zones:
        cmd.append("--check-zones")
    cmd.extend(["--layers", ",".join(layers), "--output", str(out), str(pcb)])

    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )
    if proc.returncode != 0 or not out.exists():
        raise RuntimeError(
            f"kicad-cli pcb export svg failed (rc={proc.returncode}): {proc.stderr.strip()}"
        )
    return out


def svg_to_png(
    svg_path: Union[str, Path],
    png_path: Union[str, Path],
    *,
    zoom: float = 4.0,
    crop_box_frac: Optional[Tuple[float, float, float, float]] = None,
    background: str = BG_COLOR,
) -> Path:
    """Rasterize an SVG file to PNG using ``resvg-py`` with optional fractional crop."""
    svg_text = Path(svg_path).read_text(encoding="utf-8")
    png_bytes = resvg_py.svg_to_bytes(
        svg_string=svg_text,
        zoom=int(max(1, round(zoom))),
        dpi=96.0,
        background=background,
    )
    out = Path(png_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    if crop_box_frac is None:
        out.write_bytes(png_bytes)
        return out

    x0, y0, x1, y1 = crop_box_frac
    with Image.open(io.BytesIO(png_bytes)) as img:
        w, h = img.size
        box = (
            max(0, int(round(x0 * w))),
            max(0, int(round(y0 * h))),
            min(w, int(round(x1 * w))),
            min(h, int(round(y1 * h))),
        )
        img.crop(box).save(out, format="PNG")
    return out


def _board_bounds(board: BoardModel) -> Tuple[float, float, float, float]:
    """Return (min_x, min_y, max_x, max_y) in mm."""
    if board.outline is not None and not board.outline.is_empty:
        return board.outline.bounds
    xs: List[float] = []
    ys: List[float] = []
    for s in board.segments:
        xs.extend((s.start.x, s.end.x))
        ys.extend((s.start.y, s.end.y))
    for fp in board.footprints.values():
        for p in fp.pads:
            xs.append(p.pos.x)
            ys.append(p.pos.y)
    if not xs or not ys:
        return (0.0, 0.0, 72.0, 64.0)
    return (min(xs) - 2.0, min(ys) - 2.0, max(xs) + 2.0, max(ys) + 2.0)


def _pad_svg(pad: Pad, fill: str) -> str:
    w, h = pad.size_mm
    cx, cy = pad.pos.x, pad.pos.y
    if pad.shape == "circle" or (abs(w - h) < 1e-4 and pad.shape in ("oval", "circle")):
        r = max(w, h) * 0.5
        return f'<circle cx="{cx:.4f}" cy="{cy:.4f}" r="{r:.4f}" fill="{fill}"/>'
    rx = min(w, h) * (0.20 if pad.shape == "roundrect" else (0.50 if pad.shape == "oval" else 0.06))
    transform = f' transform="rotate({-pad.rotation_deg:.2f} {cx:.4f} {cy:.4f})"' if abs(pad.rotation_deg) > 1e-3 else ""
    return (
        f'<rect x="{cx - w * 0.5:.4f}" y="{cy - h * 0.5:.4f}" '
        f'width="{w:.4f}" height="{h:.4f}" rx="{rx:.4f}" ry="{rx:.4f}" '
        f'fill="{fill}"{transform}/>'
    )


def _arc_svg(arc: TraceArc, color: str, opacity: float) -> str:
    pts = list(arc.to_centerline(num_steps=12).coords)
    if len(pts) < 2:
        return ""
    d_str = "M " + " L ".join(f"{x:.4f} {y:.4f}" for x, y in pts)
    return (
        f'<path d="{d_str}" fill="none" stroke="{color}" '
        f'stroke-width="{max(arc.width_mm, 0.06):.4f}" '
        f'stroke-linecap="round" stroke-linejoin="round" '
        f'stroke-opacity="{opacity:.3f}"/>'
    )


def _seg_svg(seg: TraceSegment, color: str, opacity: float) -> str:
    return (
        f'<line x1="{seg.start.x:.4f}" y1="{seg.start.y:.4f}" '
        f'x2="{seg.end.x:.4f}" y2="{seg.end.y:.4f}" '
        f'stroke="{color}" stroke-width="{max(seg.width_mm, 0.06):.4f}" '
        f'stroke-linecap="round" stroke-opacity="{opacity:.3f}"/>'
    )


def _render_board_svg(
    board: BoardModel,
    *,
    mode: str,
    title: Optional[str] = None,
    width_px: int = 2400,
) -> str:
    """Build a standalone vector SVG of the PCB colored by ``layer`` or ``group``."""
    if mode not in ("layer", "group"):
        raise ValueError(f"Unsupported render mode: {mode!r}")

    min_x, min_y, max_x, max_y = _board_bounds(board)
    bw = max(max_x - min_x, 1.0)
    bh = max(max_y - min_y, 1.0)

    # Pixel layout: dark frame + top header + board canvas + right legend sidebar
    width_px = max(1200, int(width_px))
    pad_px = max(24, int(round(width_px * 0.014)))
    header_px = max(78, int(round(width_px * 0.036)))
    legend_w = max(360, int(round(width_px * 0.19)))
    board_area_w = width_px - 2 * pad_px - legend_w - pad_px
    scale = board_area_w / (bw + 3.0)
    board_area_h = int(round((bh + 3.0) * scale))
    min_canvas_h = max(620, int(round(width_px * 0.50)))
    canvas_h = max(board_area_h, min_canvas_h)
    height_px = header_px + canvas_h + 2 * pad_px

    # Center board in canvas (mm -> px transform)
    off_x = pad_px + 0.5 * (board_area_w - bw * scale) - min_x * scale
    off_y = header_px + pad_px + 0.5 * (canvas_h - bh * scale) - min_y * scale

    net_id_to_name = {nid: info.name for nid, info in board.nets.items()}
    layer_counts: Counter[str] = Counter()
    group_nets: Dict[str, set[str]] = defaultdict(set)
    group_seg_counts: Counter[str] = Counter()

    for seg in board.segments:
        layer_counts[seg.layer] += 1
        nname = net_id_to_name.get(seg.net_id, "")
        grp = classify_ddr_signal_group(nname)
        if nname:
            group_nets[grp].add(nname)
        group_seg_counts[grp] += 1

    # Also account for routed arcs
    for arc in board.arcs:
        layer_counts[arc.layer] += 1
        nname = net_id_to_name.get(arc.net_id, "")
        grp = classify_ddr_signal_group(nname)
        if nname:
            group_nets[grp].add(nname)
        group_seg_counts[grp] += 1

    if title is None:
        stem = Path(board.source_path).stem if board.source_path else "PCB"
        mode_lbl = "Colored by Layer" if mode == "layer" else "Colored by Byte Group, ACC+RST, CK+DQS"
        title = f"{stem} — {mode_lbl}"
    subtitle = (
        f"{bw:.1f} x {bh:.1f} mm  |  {len(board.footprints)} footprints  |  "
        f"{len(board.segments)} segs  |  {len(board.vias)} vias"
    )

    parts: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width_px}" height="{height_px}" '
        f'viewBox="0 0 {width_px} {height_px}">',
        f'<rect x="0" y="0" width="{width_px}" height="{height_px}" fill="{BG_COLOR}"/>',
        # Header bar
        f'<rect x="0" y="0" width="{width_px}" height="{header_px}" fill="{PANEL_FILL}"/>',
        f'<line x1="0" y1="{header_px}" x2="{width_px}" y2="{header_px}" stroke="#232A35" stroke-width="2"/>',
        f'<text x="{pad_px}" y="{int(header_px * 0.48)}" fill="{TEXT_PRIMARY}" '
        f'font-family="Segoe UI, Arial, sans-serif" font-size="{max(22, int(width_px * 0.0135))}" '
        f'font-weight="700">{html.escape(title)}</text>',
        f'<text x="{pad_px}" y="{int(header_px * 0.80)}" fill="{TEXT_MUTED}" '
        f'font-family="Segoe UI, Arial, sans-serif" font-size="{max(14, int(width_px * 0.0080))}">'
        f'{html.escape(subtitle)}</text>',
        # Board panel background
        f'<rect x="{pad_px}" y="{header_px + pad_px}" width="{board_area_w}" height="{canvas_h}" '
        f'rx="10" fill="{PANEL_FILL}" stroke="#1E242E" stroke-width="1.5"/>',
        # World coordinate group
        f'<g transform="translate({off_x:.3f},{off_y:.3f}) scale({scale:.5f})">',
    ]

    # 1. Board outline
    if board.outline is not None and not board.outline.is_empty:
        coords = list(board.outline.exterior.coords)
        d_out = "M " + " L ".join(f"{x:.4f} {y:.4f}" for x, y in coords) + " Z"
        parts.append(
            f'<path d="{d_out}" fill="{BOARD_FILL}" stroke="{EDGE_COLOR}" stroke-width="0.22"/>'
        )
    else:
        parts.append(
            f'<rect x="{min_x:.4f}" y="{min_y:.4f}" width="{bw:.4f}" height="{bh:.4f}" '
            f'fill="{BOARD_FILL}" stroke="{EDGE_COLOR}" stroke-width="0.22"/>'
        )

    # 2. Footprint courtyards & pads
    bga_refs = set(board.bgas.keys())
    for ref, fp in sorted(board.footprints.items()):
        if fp.courtyard is not None and not fp.courtyard.is_empty:
            pts = list(fp.courtyard.exterior.coords)
            d_cy = "M " + " L ".join(f"{x:.4f} {y:.4f}" for x, y in pts) + " Z"
            sw = 0.14 if ref in bga_refs else 0.07
            parts.append(
                f'<path d="{d_cy}" fill="none" stroke="{COURTYARD_COLOR}" '
                f'stroke-width="{sw}" stroke-dasharray="0.45 0.30" stroke-opacity="0.75"/>'
            )
        pfill = PAD_BGA_FILL if ref in bga_refs else PAD_FILL
        for pad in fp.pads:
            parts.append(_pad_svg(pad, pfill))

    # 3. Copper traces ordered strictly by z-order
    if mode == "layer":
        def _layer_key(seg: TraceSegment) -> int:
            return LAYER_STYLES.get(seg.layer, ("#94A3B8", 0.7, seg.layer, 15))[3]

        for seg in sorted(board.segments, key=_layer_key):
            col, alpha, _, _ = LAYER_STYLES.get(seg.layer, ("#94A3B8", 0.70, seg.layer, 15))
            parts.append(_seg_svg(seg, col, alpha))
        for arc in sorted(board.arcs, key=lambda a: LAYER_STYLES.get(a.layer, ("#94A3B8", 0.7, a.layer, 15))[3]):
            col, alpha, _, _ = LAYER_STYLES.get(arc.layer, ("#94A3B8", 0.70, arc.layer, 15))
            parts.append(_arc_svg(arc, col, alpha))
    else:
        def _group_key(seg: TraceSegment) -> Tuple[int, float]:
            nname = net_id_to_name.get(seg.net_id, "")
            grp = classify_ddr_signal_group(nname)
            _, _, z, _ = GROUP_STYLES[grp]
            la = _GROUP_LAYER_ALPHA.get(seg.layer, 0.75)
            return (z, la)

        for seg in sorted(board.segments, key=_group_key):
            nname = net_id_to_name.get(seg.net_id, "")
            grp = classify_ddr_signal_group(nname)
            col, _, _, mult = GROUP_STYLES[grp]
            alpha = _GROUP_LAYER_ALPHA.get(seg.layer, 0.75) * mult
            parts.append(_seg_svg(seg, col, alpha))
        for arc in sorted(
            board.arcs,
            key=lambda a: (
                GROUP_STYLES[classify_ddr_signal_group(net_id_to_name.get(a.net_id, ""))][2],
                _GROUP_LAYER_ALPHA.get(a.layer, 0.75),
            ),
        ):
            nname = net_id_to_name.get(arc.net_id, "")
            grp = classify_ddr_signal_group(nname)
            col, _, _, mult = GROUP_STYLES[grp]
            alpha = _GROUP_LAYER_ALPHA.get(arc.layer, 0.75) * mult
            parts.append(_arc_svg(arc, col, alpha))

    # 4. Vias (gold ring + dark drill)
    for via in board.vias:
        r_pad = max(via.pad_mm * 0.5, 0.14)
        r_drl = max(via.drill_mm * 0.5, 0.07)
        parts.append(
            f'<circle cx="{via.pos.x:.4f}" cy="{via.pos.y:.4f}" r="{r_pad:.4f}" '
            f'fill="{VIA_RING_COLOR}" fill-opacity="0.90"/>'
            f'<circle cx="{via.pos.x:.4f}" cy="{via.pos.y:.4f}" r="{r_drl:.4f}" '
            f'fill="{BG_COLOR}"/>'
        )

    # 5. Crisp BGA reference labels (U1, U2..U5) placed cleanly on each IC
    for ref in sorted(bga_refs):
        bga = board.bgas[ref]
        bx0, by0, bx1, by1 = bga.bbox
        cx = 0.5 * (bx0 + bx1)
        cy = by1 + 1.55 if (by1 + 2.6) <= max_y else by0 - 0.90
        fsize = 1.65 if (bx1 - bx0) >= 12.0 else 1.45
        label = ref
        tw = len(label) * fsize * 0.72 + 1.2
        th = fsize + 0.7
        parts.append(
            f'<rect x="{cx - tw * 0.5:.3f}" y="{cy - th * 0.62:.3f}" '
            f'width="{tw:.3f}" height="{th:.3f}" rx="0.35" '
            f'fill="{BG_COLOR}" fill-opacity="0.82" stroke="#334155" stroke-width="0.08"/>'
            f'<text x="{cx:.3f}" y="{cy + fsize * 0.22:.3f}" fill="{TEXT_PRIMARY}" '
            f'text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" '
            f'font-size="{fsize:.2f}" font-weight="700">{html.escape(label)}</text>'
        )

    parts.append("</g>")

    # 6. Right-side legend sidebar (never overlaps copper!)
    lx = pad_px + board_area_w + pad_px
    ly = header_px + pad_px
    parts.append(
        f'<rect x="{lx}" y="{ly}" width="{legend_w}" height="{canvas_h}" '
        f'rx="10" fill="{PANEL_FILL}" stroke="#1E242E" stroke-width="1.5"/>'
    )
    font_hdr = max(16, int(width_px * 0.0095))
    font_row = max(14, int(width_px * 0.0076))
    font_sub = max(12, int(width_px * 0.0066))
    row_h = max(34, int(round(width_px * 0.017)))
    cursor_y = ly + int(row_h * 1.15)
    inner_x = lx + 22

    heading = "LAYERS" if mode == "layer" else "SIGNAL GROUPS"
    parts.append(
        f'<text x="{inner_x}" y="{cursor_y}" fill="{TEXT_PRIMARY}" '
        f'font-family="Segoe UI, Arial, sans-serif" font-size="{font_hdr}" '
        f'font-weight="700" letter-spacing="1.2">{heading}</text>'
    )
    cursor_y += int(row_h * 0.45)
    parts.append(
        f'<line x1="{inner_x}" y1="{cursor_y}" x2="{lx + legend_w - 22}" y2="{cursor_y}" '
        f'stroke="#232A35" stroke-width="1.5"/>'
    )
    cursor_y += int(row_h * 0.90)

    if mode == "layer":
        for lname in ("F.Cu", "B.Cu", "In2.Cu", "In1.Cu", "In3.Cu"):
            cnt = layer_counts.get(lname, 0)
            if cnt == 0:
                continue
            col, alpha, label, _ = LAYER_STYLES[lname]
            parts.append(
                f'<rect x="{inner_x}" y="{cursor_y - int(font_row * 0.72)}" '
                f'width="{int(row_h * 0.85)}" height="{max(10, int(row_h * 0.36))}" rx="3" '
                f'fill="{col}" fill-opacity="{alpha:.2f}"/>'
                f'<text x="{inner_x + int(row_h * 1.10)}" y="{cursor_y - int(font_row * 0.16)}" '
                f'fill="{TEXT_PRIMARY}" font-family="Segoe UI, Arial, sans-serif" '
                f'font-size="{font_row}" font-weight="600">{html.escape(label)}</text>'
                f'<text x="{lx + legend_w - 22}" y="{cursor_y - int(font_row * 0.16)}" '
                f'fill="{TEXT_MUTED}" text-anchor="end" '
                f'font-family="Segoe UI, Arial, sans-serif" font-size="{font_sub}">{cnt} segs</text>'
            )
            cursor_y += row_h
    else:
        for grp in reversed(GROUP_ORDER):
            seg_cnt = group_seg_counts.get(grp, 0)
            if seg_cnt == 0:
                continue
            col, label, _, mult = GROUP_STYLES[grp]
            net_cnt = len(group_nets.get(grp, set()))
            parts.append(
                f'<rect x="{inner_x}" y="{cursor_y - int(font_row * 0.72)}" '
                f'width="{int(row_h * 0.85)}" height="{max(10, int(row_h * 0.36))}" rx="3" '
                f'fill="{col}" fill-opacity="{max(0.45, mult):.2f}"/>'
                f'<text x="{inner_x + int(row_h * 1.10)}" y="{cursor_y - int(font_row * 0.16)}" '
                f'fill="{TEXT_PRIMARY}" font-family="Segoe UI, Arial, sans-serif" '
                f'font-size="{font_row}" font-weight="600">{html.escape(label)}</text>'
                f'<text x="{lx + legend_w - 22}" y="{cursor_y - int(font_row * 0.16)}" '
                f'fill="{TEXT_MUTED}" text-anchor="end" '
                f'font-family="Segoe UI, Arial, sans-serif" font-size="{font_sub}">{net_cnt}n</text>'
            )
            cursor_y += row_h

        # Subtle note about layer opacity distinction
        cursor_y += int(row_h * 0.45)
        parts.append(
            f'<line x1="{inner_x}" y1="{cursor_y}" x2="{lx + legend_w - 22}" y2="{cursor_y}" '
            f'stroke="#232A35" stroke-width="1"/>'
        )
        cursor_y += int(row_h * 0.75)
        parts.append(
            f'<text x="{inner_x}" y="{cursor_y}" fill="{TEXT_MUTED}" '
            f'font-family="Segoe UI, Arial, sans-serif" font-size="{font_sub}">'
            f'Opacity: F.Cu 96%  |  B.Cu 80%  |  In2.Cu 72%</text>'
        )
        cursor_y += int(row_h * 0.75)

    # Via & outline key at bottom of legend
    cursor_y = max(cursor_y + int(row_h * 0.4), ly + canvas_h - int(row_h * 2.4))
    parts.append(
        f'<line x1="{inner_x}" y1="{cursor_y}" x2="{lx + legend_w - 22}" y2="{cursor_y}" '
        f'stroke="#232A35" stroke-width="1"/>'
    )
    cursor_y += int(row_h * 0.85)
    parts.append(
        f'<circle cx="{inner_x + 12}" cy="{cursor_y - 6}" r="8" fill="{VIA_RING_COLOR}"/>'
        f'<circle cx="{inner_x + 12}" cy="{cursor_y - 6}" r="4" fill="{BG_COLOR}"/>'
        f'<text x="{inner_x + 32}" y="{cursor_y - 1}" fill="{TEXT_MUTED}" '
        f'font-family="Segoe UI, Arial, sans-serif" font-size="{font_sub}">'
        f'Plated Via ({len(board.vias)} total)</text>'
    )
    cursor_y += int(row_h * 0.80)
    parts.append(
        f'<line x1="{inner_x}" y1="{cursor_y - 6}" x2="{inner_x + 24}" y2="{cursor_y - 6}" '
        f'stroke="{EDGE_COLOR}" stroke-width="2.5"/>'
        f'<text x="{inner_x + 32}" y="{cursor_y - 1}" fill="{TEXT_MUTED}" '
        f'font-family="Segoe UI, Arial, sans-serif" font-size="{font_sub}">'
        f'Edge.Cuts ({bw:.1f} x {bh:.1f} mm)</text>'
    )

    parts.append("</svg>")
    return "\n".join(parts)


def _rasterize_svg_str(svg_text: str, png_path: Union[str, Path]) -> Path:
    png_bytes = resvg_py.svg_to_bytes(svg_string=svg_text, zoom=1, dpi=96.0, background=BG_COLOR)
    out = Path(png_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(png_bytes)
    return out


def render_pcb_by_layer(
    pcb_path: Union[str, Path],
    png_path: Union[str, Path],
    *,
    title: Optional[str] = None,
    width_px: int = 2400,
) -> Path:
    """Render a high-res PCB PNG colored by copper layer (F.Cu Red, B.Cu Blue, In2.Cu Gold)."""
    board = read_kicad_pcb(pcb_path)
    svg = _render_board_svg(board, mode="layer", title=title, width_px=width_px)
    return _rasterize_svg_str(svg, png_path)


def render_pcb_by_group(
    pcb_path: Union[str, Path],
    png_path: Union[str, Path],
    *,
    title: Optional[str] = None,
    width_px: int = 2400,
) -> Path:
    """Render a high-res PCB PNG colored by signal group (BYTE0..7, ACC+RST, CK, DQS)."""
    board = read_kicad_pcb(pcb_path)
    svg = _render_board_svg(board, mode="group", title=title, width_px=width_px)
    return _rasterize_svg_str(svg, png_path)


def render_pcb_layer_vs_group(
    pcb_path: Union[str, Path],
    png_path: Union[str, Path],
    *,
    title: Optional[str] = None,
    panel_width_px: int = 1600,
) -> Path:
    """Render a side-by-side 1x2 comparison PNG: by-layer vs by-signal-group."""
    board = read_kicad_pcb(pcb_path)
    stem = title or (Path(board.source_path).stem if board.source_path else "PCB")
    svg_l = _render_board_svg(
        board,
        mode="layer",
        title=f"1. Colored by Layer  ({stem})",
        width_px=panel_width_px,
    )
    svg_g = _render_board_svg(
        board,
        mode="group",
        title=f"2. Colored by Byte Group, ACC+RST, CK+DQS  ({stem})",
        width_px=panel_width_px,
    )
    b_l = resvg_py.svg_to_bytes(svg_string=svg_l, zoom=1, dpi=96.0, background=BG_COLOR)
    b_g = resvg_py.svg_to_bytes(svg_string=svg_g, zoom=1, dpi=96.0, background=BG_COLOR)
    out = Path(png_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(io.BytesIO(b_l)) as im_l, Image.open(io.BytesIO(b_g)) as im_g:
        gap = 12
        w = im_l.width + gap + im_g.width
        h = max(im_l.height, im_g.height)
        canvas = Image.new("RGB", (w, h), (17, 19, 23))
        canvas.paste(im_l.convert("RGB"), (0, 0))
        canvas.paste(im_g.convert("RGB"), (im_l.width + gap, 0))
        canvas.save(out, format="PNG")
    return out


def render_pcb_by_layer_and_group(
    pcb_path: Union[str, Path],
    output_dir: Union[str, Path],
    *,
    prefix: str = "board",
    width_px: int = 2400,
    panel_width_px: int = 1600,
) -> Dict[str, Path]:
    """Emit ``<prefix>_by_layer.png``, ``<prefix>_by_group.png``, and ``<prefix>_layer_vs_group.png``."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    p_layer = out_dir / f"{prefix}_by_layer.png"
    p_group = out_dir / f"{prefix}_by_group.png"
    p_panel = out_dir / f"{prefix}_layer_vs_group.png"

    board = read_kicad_pcb(pcb_path)
    stem = Path(pcb_path).stem
    svg_l = _render_board_svg(board, mode="layer", title=f"{stem} — 1. Colored by Layer", width_px=width_px)
    svg_g = _render_board_svg(board, mode="group", title=f"{stem} — 2. Colored by Byte Group, ACC+RST, CK+DQS", width_px=width_px)
    _rasterize_svg_str(svg_l, p_layer)
    _rasterize_svg_str(svg_g, p_group)

    svg_lp = _render_board_svg(board, mode="layer", title=f"1. Colored by Layer  ({stem})", width_px=panel_width_px)
    svg_gp = _render_board_svg(board, mode="group", title=f"2. Colored by Byte Group, ACC+RST, CK+DQS  ({stem})", width_px=panel_width_px)
    b_l = resvg_py.svg_to_bytes(svg_string=svg_lp, zoom=1, dpi=96.0, background=BG_COLOR)
    b_g = resvg_py.svg_to_bytes(svg_string=svg_gp, zoom=1, dpi=96.0, background=BG_COLOR)
    with Image.open(io.BytesIO(b_l)) as im_l, Image.open(io.BytesIO(b_g)) as im_g:
        gap = 12
        canvas = Image.new("RGB", (im_l.width + gap + im_g.width, max(im_l.height, im_g.height)), (17, 19, 23))
        canvas.paste(im_l.convert("RGB"), (0, 0))
        canvas.paste(im_g.convert("RGB"), (im_l.width + gap, 0))
        canvas.save(p_panel, format="PNG")

    return {
        "by_layer": p_layer,
        "by_group": p_group,
        "layer_vs_group": p_panel,
    }


def render_pcb_split_layers_by_group(
    pcb_path: Union[str, Path],
    png_path: Union[str, Path],
    *,
    title: Optional[str] = None,
    width_px: int = 2400,
) -> Path:
    """Render side-by-side F.Cu (left) | B.Cu (right), both viewed from above, colored by DDR group.

    Includes group-colored pads, tracks/arcs, plated via rings, BGA labels, inline legend,
    and a 10 mm scale bar auto-scaled for any board outline (72x64 mm, 108x80 mm, etc.).
    """
    board = read_kicad_pcb(pcb_path)
    min_x, min_y, max_x, max_y = _board_bounds(board)
    bw = max(max_x - min_x, 1.0)
    bh = max(max_y - min_y, 1.0)

    net_id_to_name = {nid: info.name for nid, info in board.nets.items()}
    present_groups: set[str] = set()
    for seg in board.segments:
        present_groups.add(classify_ddr_signal_group(net_id_to_name.get(seg.net_id, "")))
    for arc in board.arcs:
        present_groups.add(classify_ddr_signal_group(net_id_to_name.get(arc.net_id, "")))
    for fp in board.footprints.values():
        for p in fp.pads:
            if p.net_name:
                grp = classify_ddr_signal_group(p.net_name)
                if grp != "PWR/SUP":
                    present_groups.add(grp)
    present_groups.add("PWR/SUP")

    # Pixel geometry: 2 equal board panels side by side + header w/ horizontal legend
    width_px = max(1600, int(width_px))
    pad_px = max(22, int(round(width_px * 0.012)))
    gap_px = max(18, int(round(width_px * 0.010)))
    header_px = max(108, int(round(width_px * 0.052)))
    panel_w = (width_px - 2 * pad_px - gap_px) * 0.5
    scale = (panel_w - 16.0) / (bw + 2.0)
    panel_h = int(round((bh + 2.0) * scale)) + 16
    height_px = header_px + panel_h + 2 * pad_px

    stem = title or (Path(pcb_path).stem.replace("_", " ").upper())
    subtitle = (
        f"{bw:.1f} x {bh:.1f} mm  |  {len(board.footprints)} footprints  |  "
        f"{len(board.segments)} segs  |  {len(board.vias)} vias  |  "
        f"BOTH LAYERS VIEWED FROM ABOVE"
    )

    parts: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width_px}" height="{height_px}" '
        f'viewBox="0 0 {width_px} {height_px}">',
        f'<rect x="0" y="0" width="{width_px}" height="{height_px}" fill="{BG_COLOR}"/>',
        f'<rect x="0" y="0" width="{width_px}" height="{header_px}" fill="{PANEL_FILL}"/>',
        f'<line x1="0" y1="{header_px}" x2="{width_px}" y2="{header_px}" stroke="#232A35" stroke-width="2"/>',
        f'<text x="{pad_px}" y="{int(header_px * 0.36)}" fill="{TEXT_PRIMARY}" '
        f'font-family="Segoe UI, Arial, sans-serif" font-size="{max(22, int(width_px * 0.013))}" '
        f'font-weight="700">{html.escape(stem)}</text>',
        f'<text x="{pad_px}" y="{int(header_px * 0.61)}" fill="{TEXT_MUTED}" '
        f'font-family="Segoe UI, Arial, sans-serif" font-size="{max(13, int(width_px * 0.0072))}">'
        f'{html.escape(subtitle)}</text>',
    ]

    # Inline color legend row along bottom of header
    legend_groups = [g for g in GROUP_ORDER if g in present_groups and g != "PWR/SUP"] + ["PWR/SUP"]
    # Order left-to-right: Byte 0..7, ACC+RST, DQS, CK, Support
    ordered_legend = (
        [g for g in legend_groups if g.startswith("BYTE")]
        + [g for g in ("ACC+RST", "DQS", "CK", "PWR/SUP") if g in legend_groups]
    )
    leg_y = int(header_px * 0.86)
    leg_fs = max(13, int(round(width_px * 0.0074)))
    leg_x = pad_px
    short_labels = {
        "ACC+RST": "ACC+RST",
        "DQS": "DQS",
        "CK": "CK",
        "PWR/SUP": "Support",
    }
    for grp in ordered_legend:
        col, _, _, mult = GROUP_STYLES[grp]
        lbl = short_labels.get(grp, grp.replace("BYTE", "Byte "))
        swatch_w = 22
        parts.append(
            f'<rect x="{leg_x}" y="{leg_y - int(leg_fs * 0.72)}" width="{swatch_w}" '
            f'height="{max(9, int(leg_fs * 0.56))}" rx="2.5" fill="{col}" fill-opacity="{max(0.55, mult):.2f}"/>'
            f'<text x="{leg_x + swatch_w + 8}" y="{leg_y}" fill="{col if grp != "PWR/SUP" else TEXT_MUTED}" '
            f'font-family="Segoe UI, Arial, sans-serif" font-size="{leg_fs}" font-weight="700">'
            f'{html.escape(lbl)}</text>'
        )
        leg_x += swatch_w + 8 + int(len(lbl) * leg_fs * 0.62) + max(24, int(width_px * 0.014))

    def _net_color(net_id: int) -> Tuple[str, float]:
        nname = net_id_to_name.get(net_id, "")
        if not nname:
            return ("#263240", 0.70)
        grp = classify_ddr_signal_group(nname)
        col, _, _, mult = GROUP_STYLES[grp]
        return (col, 0.96 if grp != "PWR/SUP" else 0.48)

    bga_refs = set(board.bgas.keys())
    for p_idx, face in enumerate(("F.Cu", "B.Cu")):
        px0 = pad_px + p_idx * (panel_w + gap_px)
        py0 = header_px + pad_px
        parts.append(
            f'<rect x="{px0:.1f}" y="{py0:.1f}" width="{panel_w:.1f}" height="{panel_h}" '
            f'rx="8" fill="{PANEL_FILL}" stroke="#1E242E" stroke-width="1.5"/>'
        )
        off_x = px0 + 0.5 * (panel_w - bw * scale) - min_x * scale
        off_y = py0 + 0.5 * (panel_h - bh * scale) - min_y * scale
        parts.append(f'<g transform="translate({off_x:.3f},{off_y:.3f}) scale({scale:.5f})">')

        # 1. Outline
        if board.outline is not None and not board.outline.is_empty:
            coords = list(board.outline.exterior.coords)
            d_out = "M " + " L ".join(f"{x:.4f} {y:.4f}" for x, y in coords) + " Z"
            parts.append(f'<path d="{d_out}" fill="{BOARD_FILL}" stroke="#4E6073" stroke-width="0.22"/>')
        else:
            parts.append(
                f'<rect x="{min_x:.4f}" y="{min_y:.4f}" width="{bw:.4f}" height="{bh:.4f}" '
                f'fill="{BOARD_FILL}" stroke="#4E6073" stroke-width="0.22"/>'
            )

        # 2. BGA courtyards (solid on face, subtle dashed on opposite face)
        for ref in sorted(bga_refs):
            fp = board.footprints.get(ref)
            if fp is not None and fp.courtyard is not None and not fp.courtyard.is_empty:
                pts = list(fp.courtyard.exterior.coords)
                d_cy = "M " + " L ".join(f"{x:.4f} {y:.4f}" for x, y in pts) + " Z"
                parts.append(
                    f'<path d="{d_cy}" fill="none" stroke="{COURTYARD_COLOR}" '
                    f'stroke-width="0.14" stroke-dasharray="0.55 0.35" stroke-opacity="0.65"/>'
                )

        # 3. Pads on this face colored by functional signal group
        for fp in board.footprints.values():
            for pad in fp.pads:
                if face in pad.layers or "*.Cu" in pad.layers:
                    col, op = _net_color(pad.net_id)
                    if pad.net_id == 0:
                        col = "#2A3442"
                        op = 0.55
                    # Render slightly transparent for Support pads so signals pop
                    p_svg = _pad_svg(pad, col)
                    if op < 0.90:
                        p_svg = p_svg.replace("/>", f' fill-opacity="{op:.2f}"/>')
                    parts.append(p_svg)

        # 4. Traces & arcs on this face ordered by group z-order
        face_segs = [s for s in board.segments if s.layer == face]
        for seg in sorted(
            face_segs,
            key=lambda s: GROUP_STYLES[classify_ddr_signal_group(net_id_to_name.get(s.net_id, ""))][2],
        ):
            grp = classify_ddr_signal_group(net_id_to_name.get(seg.net_id, ""))
            col, _, _, mult = GROUP_STYLES[grp]
            parts.append(_seg_svg(seg, col, 0.96 * mult if grp != "PWR/SUP" else 0.42))

        face_arcs = [a for a in board.arcs if a.layer == face]
        for arc in sorted(
            face_arcs,
            key=lambda a: GROUP_STYLES[classify_ddr_signal_group(net_id_to_name.get(a.net_id, ""))][2],
        ):
            grp = classify_ddr_signal_group(net_id_to_name.get(arc.net_id, ""))
            col, _, _, mult = GROUP_STYLES[grp]
            parts.append(_arc_svg(arc, col, 0.96 * mult if grp != "PWR/SUP" else 0.42))

        # 5. Plated vias (colored by net group with dark drill hole)
        for via in board.vias:
            col, op = _net_color(via.net_id)
            r_pad = max(via.pad_mm * 0.5, 0.14)
            r_drl = max(via.drill_mm * 0.5, 0.07)
            parts.append(
                f'<circle cx="{via.pos.x:.4f}" cy="{via.pos.y:.4f}" r="{r_pad:.4f}" '
                f'fill="{col}" fill-opacity="{op:.2f}"/>'
                f'<circle cx="{via.pos.x:.4f}" cy="{via.pos.y:.4f}" r="{r_drl:.4f}" '
                f'fill="#091018"/>'
            )

        # 6. BGA reference labels
        for ref in sorted(bga_refs):
            bx0, by0, bx1, by1 = board.bgas[ref].bbox
            cx = 0.5 * (bx0 + bx1)
            cy = by1 + 1.75 if (by1 + 2.8) <= max_y else by0 - 1.00
            fsize = 1.95 if bw >= 95.0 else 1.55
            tw = len(ref) * fsize * 0.72 + 1.2
            th = fsize + 0.7
            parts.append(
                f'<rect x="{cx - tw * 0.5:.3f}" y="{cy - th * 0.62:.3f}" '
                f'width="{tw:.3f}" height="{th:.3f}" rx="0.35" '
                f'fill="{BG_COLOR}" fill-opacity="0.80" stroke="#334155" stroke-width="0.09"/>'
                f'<text x="{cx:.3f}" y="{cy + fsize * 0.22:.3f}" fill="{TEXT_PRIMARY}" '
                f'text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" '
                f'font-size="{fsize:.2f}" font-weight="700">{html.escape(ref)}</text>'
            )

        # 7. Face label (bottom-left inside board) & 10 mm scale bar (bottom-right inside board)
        face_fs = max(2.8, bw * 0.040)
        parts.append(
            f'<text x="{min_x + 1.8:.2f}" y="{max_y - 2.0:.2f}" fill="{TEXT_PRIMARY}" '
            f'font-family="Segoe UI, Arial, sans-serif" font-size="{face_fs:.2f}" '
            f'font-weight="700">{face}</text>'
        )
        sb_len = 10.0
        sb_x1 = max_x - 2.0
        sb_x0 = sb_x1 - sb_len
        sb_y = max_y - 2.3
        tick = 0.70
        sb_fs = max(1.65, bw * 0.021)
        parts.append(
            f'<line x1="{sb_x0:.2f}" y1="{sb_y:.2f}" x2="{sb_x1:.2f}" y2="{sb_y:.2f}" '
            f'stroke="{TEXT_PRIMARY}" stroke-width="0.22"/>'
            f'<line x1="{sb_x0:.2f}" y1="{sb_y - tick:.2f}" x2="{sb_x0:.2f}" y2="{sb_y + tick:.2f}" '
            f'stroke="{TEXT_PRIMARY}" stroke-width="0.20"/>'
            f'<line x1="{sb_x1:.2f}" y1="{sb_y - tick:.2f}" x2="{sb_x1:.2f}" y2="{sb_y + tick:.2f}" '
            f'stroke="{TEXT_PRIMARY}" stroke-width="0.20"/>'
            f'<text x="{0.5 * (sb_x0 + sb_x1):.2f}" y="{sb_y - 1.15:.2f}" '
            f'fill="{TEXT_MUTED}" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" '
            f'font-size="{sb_fs:.2f}" font-weight="600">10 mm</text>'
        )
        parts.append("</g>")

    parts.append("</svg>")
    return _rasterize_svg_str("\n".join(parts), png_path)


def render_board_views(
    pcb_path: Union[str, Path],
    output_dir: Union[str, Path],
    *,
    prefix: str = "board",
    zoom: float = 4.0,
    kicad_cli: Optional[Union[str, Path]] = None,
) -> Dict[str, Path]:
    """Export and rasterize composite, L1 (F.Cu), L4 (B.Cu), plus dual-mode by-layer & by-group PNGs."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    views = {
        "composite": ("F.Cu", "B.Cu", "F.SilkS", "Edge.Cuts"),
        "l1_f_cu": ("F.Cu", "Edge.Cuts"),
        "l4_b_cu": ("B.Cu", "Edge.Cuts"),
    }
    outputs: Dict[str, Path] = {}
    for name, layers in views.items():
        svg_file = out_dir / f"{prefix}_{name}.svg"
        png_file = out_dir / f"{prefix}_{name}.png"
        export_pcb_svg(pcb_path, svg_file, layers=layers, kicad_cli=kicad_cli)
        svg_to_png(svg_file, png_file, zoom=zoom)
        outputs[name] = png_file

    outputs.update(render_pcb_by_layer_and_group(pcb_path, out_dir, prefix=prefix))
    split_png = out_dir / f"{prefix}_fcu_bcu_by_group.png"
    render_pcb_split_layers_by_group(pcb_path, split_png)
    outputs["fcu_bcu_by_group"] = split_png
    return outputs
