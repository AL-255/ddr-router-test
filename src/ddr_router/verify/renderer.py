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

# Mode 1: By-layer colors (F.Cu Red, B.Cu Blue, distinct inner stripline & plane colors)
LAYER_STYLES: Dict[str, Tuple[str, float, str, int]] = {
    # layer_name -> (hex_color, alpha, legend_label, z_order)
    "In1.Cu": ("#94A3B8", 0.55, "In1.Cu (Slate)", 10),
    "In4.Cu": ("#64748B", 0.58, "In4.Cu (Slate)", 12),
    "In6.Cu": ("#F59E0B", 0.65, "In6.Cu (Amber)", 14),
    "In2.Cu": ("#10B981", 0.84, "In2.Cu (Emerald)", 20),
    "In3.Cu": ("#A78BFA", 0.84, "In3.Cu (Violet)", 22),
    "In5.Cu": ("#06B6D4", 0.84, "In5.Cu (Cyan)", 24),
    "B.Cu": ("#3B82F6", 0.86, "B.Cu (Blue)", 30),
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
    "B.Cu": 0.82,
    "In2.Cu": 0.76,
    "In3.Cu": 0.74,
    "In5.Cu": 0.72,
    "In6.Cu": 0.55,
    "In4.Cu": 0.52,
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
        for lname in (
            "F.Cu",
            "B.Cu",
            "In2.Cu",
            "In3.Cu",
            "In5.Cu",
            "In1.Cu",
            "In4.Cu",
            "In6.Cu",
        ):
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
            f'Opacity: F.Cu 96%  |  B.Cu 82%  |  In2–5 72–76%</text>'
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


def _gap_rung_tier_style(fit_3w: int) -> Tuple[str, float]:
    """Return ``(hex_color, linewidth_pt)`` for discrete 3W wire-capacity caliper tiers."""
    if fit_3w <= 1:
        return "#38bdf8", 1.10  # 1x3W: Sky Cyan
    if fit_3w <= 3:
        return "#2dd4bf", 1.35  # 2-3x3W: Teal Emerald
    if fit_3w <= 5:
        return "#3fb950", 1.65  # 4-5x3W: Bright Green
    return "#fbbf24", 1.95  # 6+x3W: Warm Gold


def render_pcb_channel_heatmap(
    pcb_path: Union[str, Path],
    png_path: Union[str, Path],
    *,
    stackup: str = "JLC04161H-3313",
    title: Optional[str] = None,
    dpi: int = 220,
) -> Path:
    """Render a crisp 3-panel dark-theme CAD vector Perpendicular (⊥) 3W Channel Capacity PNG.

    Replaces blurred 2D pixel fog with discrete CAD-crisp perpendicular ``├── N×3W ──┤``
    wire-fit calipers across facing walls inside the active routing envelope:
      1. ``1. F.Cu Routing Channels — Perpendicular 3W Gap Gauges``
      2. ``2. B.Cu Routing Channels — Perpendicular 3W Gap Gauges``
      3. ``3. Inter-Chip Corridor Capacity Ladders — Used vs. Free 3W Wires``
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.patheffects as pe
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.collections import LineCollection
    from matplotlib.gridspec import GridSpec
    from matplotlib.patches import Circle, Polygon as MplPolygon, Rectangle

    from ..config.presets import build_preset_config
    from ..eval.channel_heatmap import (
        VERDICT_BALANCED,
        VERDICT_CONGESTED,
        VERDICT_HIGH_VACANCY,
        VERDICT_MODERATE_SLACK,
        _classify_signal_and_diff_nets,
        _footprint_courtyard_polygon,
        _pad_polygon,
        analyze_board_channel_heatmap,
    )

    from ..eval.em_solver import normalize_stackup_name

    pcb = Path(pcb_path)
    out = Path(png_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    canon_stackup = normalize_stackup_name(str(stackup))
    cfg = build_preset_config(canon_stackup, "50_100", "fly_by")
    board = read_kicad_pcb(pcb, cfg)
    hm = analyze_board_channel_heatmap(board, stackup=canon_stackup)
    hs_net_ids, _diff_net_ids = _classify_signal_and_diff_nets(board)

    min_x, min_y, max_x, max_y = hm.bounds_mm
    bw = max(max_x - min_x, 1.0)
    bh = max(max_y - min_y, 1.0)

    # Tight zoom window around active_hull_bounds_mm (eliminating empty outer PCB border ocean)
    hx0, hy0, hx1, hy1 = hm.active_hull_bounds_mm
    if hx1 <= hx0 + 1.0 or hy1 <= hy0 + 1.0:
        hx0, hy0, hx1, hy1 = min_x, min_y, max_x, max_y
    hull_w = max(hx1 - hx0, 4.0)
    hull_h = max(hy1 - hy0, 4.0)
    pad_zoom = max(2.6, 0.065 * max(hull_w, hull_h))
    vx0 = max(min_x - 1.2, hx0 - pad_zoom)
    vy0 = max(min_y - 1.2, hy0 - pad_zoom)
    vx1 = min(max_x + 1.2, hx1 + pad_zoom)
    vy1 = min(max_y + 1.2, hy1 + pad_zoom)
    view_span = max(vx1 - vx0, vy1 - vy0, 8.0)

    # Dark CAD theme palette (zero pixel fog, zero exterior cyan ocean)
    fig_bg = "#0d1117"
    panel_bg = "#0f151d"
    board_fill = "#131a24"
    obs_fill = "#1c2533"
    obs_edge = "#475569"
    pad_fill = "#263346"
    trace_col = "#64748b"
    border_col = "#2b3442"
    txt_pri = "#e6edf3"
    txt_mut = "#94a3b8"

    verdict_colors = {
        VERDICT_HIGH_VACANCY: "#3fb950",
        VERDICT_MODERATE_SLACK: "#2dd4bf",
        VERDICT_BALANCED: "#fbbf24",
        VERDICT_CONGESTED: "#ff7b72",
    }

    fig = plt.figure(figsize=(19.8, 9.4), dpi=dpi, facecolor=fig_bg)
    gs = GridSpec(
        2,
        3,
        figure=fig,
        height_ratios=[4.45, 1.25],
        hspace=0.17,
        wspace=0.105,
        left=0.032,
        right=0.976,
        top=0.865,
        bottom=0.042,
    )

    stem = title or f"{pcb.stem} — Perpendicular (⊥) 3W Routing-Channel Wire-Capacity Analysis"
    v_col_hdr = verdict_colors.get(hm.verdict, "#58a6ff")
    fig.suptitle(
        stem,
        fontsize=14.0,
        fontweight="bold",
        color=txt_pri,
        y=0.964,
    )
    subtitle = (
        f"Board: {hm.board_width_mm:.1f} × {hm.board_height_mm:.1f} mm  |  "
        f"Stackup: {hm.stackup} (W_SE={hm.w_se_mm:.3f} mm, 3W Pitch={hm.pitch_3w_mm:.3f} mm)  |  "
        f"Max Mid-Gap: F.Cu {hm.max_middle_gap_3w_fcu}×3W, B.Cu {hm.max_middle_gap_3w_bcu}×3W  |  "
        f"Corridor P15 Spare: +{hm.p15_corridor_free_3w_wires}×3W  |  "
        f"DRAM Push-Closer: −{hm.recommended_dram_push_closer_mm:.2f} mm ({hm.verdict})"
    )
    fig.text(0.5, 0.922, subtitle, ha="center", va="center", fontsize=9.3, color=v_col_hdr, fontweight="bold")

    # Estimate pt-per-mm scale so copper traces render at true physical millimeter thickness
    panel_w_in = 19.8 * (0.976 - 0.032) / 3.22
    pt_per_mm = (panel_w_in * 72.0) / view_span

    def _layer_trace_segments_and_widths(lyr: str) -> Tuple[List[List[Tuple[float, float]]], List[float]]:
        lines: List[List[Tuple[float, float]]] = []
        lws: List[float] = []
        for s in board.segments:
            if s.layer == lyr and s.length_mm > 1e-4:
                lines.append([(s.start.x, s.start.y), (s.end.x, s.end.y)])
                lws.append(max(0.70, float(s.width_mm) * pt_per_mm))
        for arc in board.arcs:
            if arc.layer == lyr:
                pts = list(arc.to_centerline(num_steps=10).coords)
                for p0, p1 in zip(pts[:-1], pts[1:]):
                    lines.append([(float(p0[0]), float(p0[1])), (float(p1[0]), float(p1[1]))])
                    lws.append(max(0.70, float(arc.width_mm) * pt_per_mm))
        return lines, lws

    segs_f, lws_f = _layer_trace_segments_and_widths("F.Cu")
    segs_b, lws_b = _layer_trace_segments_and_widths("B.Cu")

    ic_refs = set(board.bgas.keys()) | {
        r for r, fp in board.footprints.items() if r.upper().startswith("U") and len(fp.pads) >= 16
    }
    ic_centers: List[Tuple[float, float]] = []
    for ref in sorted(ic_refs):
        fp = board.footprints[ref]
        cpoly = _footprint_courtyard_polygon(fp)
        bx0, by0, bx1, by1 = (
            cpoly.bounds if cpoly is not None else (fp.pos.x - 2.0, fp.pos.y - 2.0, fp.pos.x + 2.0, fp.pos.y + 2.0)
        )
        ic_centers.append((0.5 * (bx0 + bx1), 0.5 * (by0 + by1)))

    hs_vias = [v for v in board.vias if v.net_id in hs_net_ids]

    panel_configs = [
        (
            "F.Cu Routing Channels — Perpendicular 3W Gap Gauges",
            f"Gauges: {len(hm.display_rungs_fcu)} calipers  |  Max Mid-Channel Gap: {hm.max_middle_gap_3w_fcu}×3W  |  Vacancy: {hm.middle_channel_fcu_vacancy_pct:.1f}%",
            "F.Cu",
            hm.display_rungs_fcu,
            hm.channel_spines_fcu,
        ),
        (
            "B.Cu Routing Channels — Perpendicular 3W Gap Gauges",
            f"Gauges: {len(hm.display_rungs_bcu)} calipers  |  Max Mid-Channel Gap: {hm.max_middle_gap_3w_bcu}×3W  |  Vacancy: {hm.middle_channel_bcu_vacancy_pct:.1f}%",
            "B.Cu",
            hm.display_rungs_bcu,
            hm.channel_spines_bcu,
        ),
        (
            "Inter-Chip Corridor Capacity Ladders — Used vs. Free 3W Wires",
            f"P15 Corridor Spare: +{hm.p15_corridor_free_3w_wires}×3W  |  DRAM Squeeze: −{hm.recommended_dram_push_closer_mm:.2f} mm  |  Ctrl ΔY: −{hm.recommended_ctrl_push_closer_mm:.2f} mm",
            "BOTH",
            (),
            (),
        ),
    ]

    for p_idx, (p_title, p_sub, face_mode, disp_rungs, spines) in enumerate(panel_configs):
        ax = fig.add_subplot(gs[0, p_idx], facecolor=panel_bg)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, linestyle=":", linewidth=0.55, color="#1e293b", alpha=0.65, zorder=1)

        # Board Edge.Cuts silhouette + crisp Edge.Cuts outline
        if board.outline is not None and not board.outline.is_empty:
            ox, oy = board.outline.exterior.xy
            ax.fill(ox, oy, facecolor=board_fill, edgecolor="#64748b", linewidth=1.35, zorder=2)
        else:
            ax.add_patch(
                Rectangle(
                    (min_x, min_y),
                    bw,
                    bh,
                    facecolor=board_fill,
                    edgecolor="#64748b",
                    linewidth=1.35,
                    zorder=2,
                )
            )

        # Subtle active routing envelope boundary
        if len(hm.active_hull_xy) >= 3:
            ah_xs = [pt[0] for pt in hm.active_hull_xy]
            ah_ys = [pt[1] for pt in hm.active_hull_xy]
            ax.plot(ah_xs, ah_ys, color="#334155", linewidth=0.85, linestyle="--", alpha=0.80, zorder=2.5)

        # Component courtyards + SMD pads
        for ref, fp in sorted(board.footprints.items()):
            is_ic = ref in ic_refs
            if not is_ic and face_mode in ("F.Cu", "B.Cu") and fp.layer != face_mode:
                continue
            cpoly = _footprint_courtyard_polygon(fp)
            if cpoly is not None and not cpoly.is_empty:
                ax.add_patch(
                    MplPolygon(
                        list(cpoly.exterior.coords),
                        closed=True,
                        facecolor=obs_fill if is_ic else "#17202c",
                        edgecolor="#94a3b8" if is_ic else obs_edge,
                        linewidth=1.15 if is_ic else 0.65,
                        linestyle="-" if is_ic else "--",
                        alpha=0.94 if is_ic else 0.80,
                        zorder=3,
                    )
                )
            if face_mode in ("F.Cu", "B.Cu"):
                for pad in fp.pads:
                    if face_mode in pad.layers or "*.Cu" in pad.layers:
                        ppoly = _pad_polygon(pad, quad_segs=4)
                        if isinstance(ppoly, type(board.outline)) and not ppoly.is_empty:
                            ax.add_patch(
                                MplPolygon(
                                    list(ppoly.exterior.coords),
                                    closed=True,
                                    facecolor=pad_fill,
                                    edgecolor="#3b495e",
                                    linewidth=0.30,
                                    alpha=0.85,
                                    zorder=3.4,
                                )
                            )

        # Crisp true-width copper traces
        if face_mode == "F.Cu" and segs_f:
            ax.add_collection(
                LineCollection(segs_f, colors=trace_col, linewidths=lws_f, capstyle="round", alpha=0.74, zorder=4)
            )
        elif face_mode == "B.Cu" and segs_b:
            ax.add_collection(
                LineCollection(segs_b, colors=trace_col, linewidths=lws_b, capstyle="round", alpha=0.74, zorder=4)
            )
        elif face_mode == "BOTH":
            if segs_f:
                ax.add_collection(
                    LineCollection(segs_f, colors="#64748b", linewidths=lws_f, capstyle="round", alpha=0.28, zorder=3.8)
                )
            if segs_b:
                ax.add_collection(
                    LineCollection(segs_b, colors="#475569", linewidths=lws_b, capstyle="round", alpha=0.26, zorder=3.7)
                )

        # HS signal vias as crisp CAD rings
        if hs_vias:
            v_alpha = 0.72 if face_mode in ("F.Cu", "B.Cu") else 0.30
            for v in hs_vias:
                ax.add_patch(
                    Circle(
                        (v.pos.x, v.pos.y),
                        radius=0.5 * v.pad_mm,
                        facecolor="#0d1117",
                        edgecolor="#94a3b8",
                        linewidth=0.55,
                        alpha=v_alpha,
                        zorder=4.4,
                    )
                )

        # IC reference labels
        for ref in sorted(ic_refs):
            fp = board.footprints[ref]
            cpoly = _footprint_courtyard_polygon(fp)
            bx0, by0, bx1, by1 = (
                cpoly.bounds if cpoly is not None else (fp.pos.x - 2.0, fp.pos.y - 2.0, fp.pos.x + 2.0, fp.pos.y + 2.0)
            )
            txt = ax.text(
                0.5 * (bx0 + bx1),
                0.5 * (by0 + by1),
                ref,
                color=txt_pri,
                fontsize=9.2 if (bx1 - bx0) >= 12.0 else 8.3,
                fontweight="bold",
                ha="center",
                va="center",
                zorder=8.5,
                bbox=dict(boxstyle="round,pad=0.20", facecolor="#0b1017", edgecolor="#64748b", alpha=0.90, lw=0.85),
            )
            txt.set_path_effects([pe.withStroke(linewidth=1.4, foreground="#0b1017")])

        # -------------------------------------------------------------------
        # Panels 1 & 2: Medial-Axis Spines + Perpendicular ├── N×3W ──┤ Calipers
        # -------------------------------------------------------------------
        if p_idx in (0, 1):
            if spines:
                ax.add_collection(
                    LineCollection(
                        spines,
                        colors="#38bdf8",
                        linewidths=0.75,
                        linestyles=":",
                        alpha=0.34,
                        zorder=4.6,
                    )
                )

            # Group caliper segments + end-ticks + 3W pitch notches by discrete tier for fast vector draw
            tier_lines: Dict[Tuple[str, float], List[List[Tuple[float, float]]]] = {}
            for r in disp_rungs:
                col_r, lw_r = _gap_rung_tier_style(r.fit_3w_wires)
                bucket = tier_lines.setdefault((col_r, lw_r), [])
                x0, y0 = r.p0_mm
                x1, y1 = r.p1_mm
                dx_r = x1 - x0
                dy_r = y1 - y0
                L_r = math.hypot(dx_r, dy_r)
                if L_r < 1e-4:
                    continue
                ux_r = dx_r / L_r
                uy_r = dy_r / L_r
                tx_r = -uy_r
                ty_r = ux_r

                # Main perpendicular shaft
                bucket.append([(x0, y0), (x1, y1)])
                # Caliper end-ticks ├ and ┤ flush against facing walls
                th = min(0.40, max(0.16, 0.17 * L_r))
                bucket.append([(x0 - th * tx_r, y0 - th * ty_r), (x0 + th * tx_r, y0 + th * ty_r)])
                bucket.append([(x1 - th * tx_r, y1 - th * ty_r), (x1 + th * tx_r, y1 + th * ty_r)])

                # Individual 3W wire-lane subdivision notches along the caliper shaft (for 2..8 x 3W)
                if 2 <= r.fit_3w_wires <= 8:
                    sub_th = 0.45 * th
                    for slot_i in range(1, r.fit_3w_wires):
                        frac_s = slot_i / float(r.fit_3w_wires)
                        sx = x0 + frac_s * dx_r
                        sy = y0 + frac_s * dy_r
                        bucket.append(
                            [(sx - sub_th * tx_r, sy - sub_th * ty_r), (sx + sub_th * tx_r, sy + sub_th * ty_r)]
                        )

            for (col_r, lw_r), seg_list in tier_lines.items():
                ax.add_collection(
                    LineCollection(
                        seg_list,
                        colors=col_r,
                        linewidths=lw_r,
                        capstyle="round",
                        alpha=0.92,
                        zorder=6.0 + 0.2 * lw_r,
                    )
                )

            # Non-overlapping "N×3W" badges on top interior rungs (fit >= 3)
            placed_pts: List[Tuple[float, float]] = list(ic_centers)
            min_sep = max(4.2, 0.082 * view_span)
            badge_cands = sorted(
                [r for r in disp_rungs if r.fit_3w_wires >= 3],
                key=lambda r: (r.in_middle_corridor, r.fit_3w_wires, r.gap_mm),
                reverse=True,
            )
            shown_b = 0
            for r in badge_cands:
                if shown_b >= 9:
                    break
                mx_r, my_r = r.midpoint_mm
                if any(math.hypot(mx_r - px_o, my_r - py_o) < min_sep for px_o, py_o in placed_pts):
                    continue
                col_r, _ = _gap_rung_tier_style(r.fit_3w_wires)
                ax.text(
                    mx_r,
                    my_r,
                    f"{r.fit_3w_wires}×3W",
                    color=col_r,
                    fontsize=6.8,
                    fontweight="bold",
                    ha="center",
                    va="center",
                    zorder=10,
                    bbox=dict(
                        boxstyle="round,pad=0.17",
                        facecolor="#091019",
                        edgecolor=col_r,
                        alpha=0.92,
                        lw=0.85,
                    ),
                )
                placed_pts.append((mx_r, my_r))
                shown_b += 1

        # -------------------------------------------------------------------
        # Panel 3: Macro Inter-Chip Corridor Capacity Ladders (Used vs +Free 3W)
        # -------------------------------------------------------------------
        if p_idx == 2:
            placed_p3: List[Tuple[float, float, float, float]] = []
            for cx_i, cy_i in ic_centers:
                placed_p3.append((cx_i - 2.6, cy_i - 1.6, cx_i + 2.6, cy_i + 1.6))

            def _box_free_mm(b_cand: Tuple[float, float, float, float]) -> bool:
                for ox0, oy0, ox1, oy1 in placed_p3:
                    if not (b_cand[2] < ox0 or ox1 < b_cand[0] or b_cand[3] < oy0 or oy1 < b_cand[1]):
                        return False
                return True

            for g in hm.corridor_gauge_rungs:
                s0 = g.span_start_mm
                s1 = g.span_end_mm
                span_g = s1 - s0
                if span_g <= 0.40 or g.cap_total_3w <= 0:
                    continue
                frac_u = min(1.0, max(0.0, g.used_total_3w / float(max(g.cap_total_3w, 1))))
                s_split = s0 + frac_u * span_g
                free_col = "#3fb950" if g.free_total_3w >= 16 else ("#2dd4bf" if g.free_total_3w >= 6 else "#fbbf24")
                used_col = "#f59e0b"
                tick_h = 0.48

                if g.orientation == "H":
                    yk = g.station_mm
                    if s_split > s0 + 0.05:
                        ax.plot([s0, s_split], [yk, yk], color=used_col, linewidth=3.0, solid_capstyle="butt", zorder=6.5)
                    if s1 > s_split + 0.05:
                        ax.plot([s_split, s1], [yk, yk], color=free_col, linewidth=3.0, solid_capstyle="butt", zorder=6.6)
                    # End-cap caliper ticks ├ ┼ ┤
                    ax.plot([s0, s0], [yk - tick_h, yk + tick_h], color=used_col if frac_u > 0 else free_col, linewidth=1.6, zorder=7)
                    ax.plot([s1, s1], [yk - tick_h, yk + tick_h], color=free_col, linewidth=1.6, zorder=7)
                    if 0.04 < frac_u < 0.96:
                        ax.plot([s_split, s_split], [yk - 0.34, yk + 0.34], color="#f8fafc", linewidth=1.1, zorder=7.1)

                    mid_gx = 0.5 * (s0 + s1)
                    lbl_box = (mid_gx - 3.6, yk - 0.95, mid_gx + 3.6, yk + 0.95)
                    if _box_free_mm(lbl_box):
                        ax.text(
                            mid_gx,
                            yk,
                            f"+{g.free_total_3w} free / {g.cap_total_3w}×3W",
                            color=free_col,
                            fontsize=6.5,
                            fontweight="bold",
                            ha="center",
                            va="center",
                            zorder=9.5,
                            bbox=dict(
                                boxstyle="round,pad=0.15",
                                facecolor="#091019",
                                edgecolor=free_col,
                                alpha=0.92,
                                lw=0.75,
                            ),
                        )
                        placed_p3.append(lbl_box)
                else:
                    xk = g.station_mm
                    if s_split > s0 + 0.05:
                        ax.plot([xk, xk], [s0, s_split], color=used_col, linewidth=2.8, solid_capstyle="butt", zorder=6.5)
                    if s1 > s_split + 0.05:
                        ax.plot([xk, xk], [s_split, s1], color=free_col, linewidth=2.8, solid_capstyle="butt", zorder=6.6)
                    ax.plot([xk - tick_h, xk + tick_h], [s0, s0], color=used_col if frac_u > 0 else free_col, linewidth=1.5, zorder=7)
                    ax.plot([xk - tick_h, xk + tick_h], [s1, s1], color=free_col, linewidth=1.5, zorder=7)
                    if 0.04 < frac_u < 0.96:
                        ax.plot([xk - 0.34, xk + 0.34], [s_split, s_split], color="#f8fafc", linewidth=1.05, zorder=7.1)

                    mid_gy = 0.5 * (s0 + s1)
                    lbl_box_v = (xk - 1.05, mid_gy - 3.6, xk + 1.05, mid_gy + 3.6)
                    if _box_free_mm(lbl_box_v):
                        ax.text(
                            xk,
                            mid_gy,
                            f"+{g.free_total_3w} free / {g.cap_total_3w}×3W",
                            color=free_col,
                            fontsize=6.2,
                            fontweight="bold",
                            rotation=90,
                            ha="center",
                            va="center",
                            zorder=9.5,
                            bbox=dict(
                                boxstyle="round,pad=0.14",
                                facecolor="#091019",
                                edgecolor=free_col,
                                alpha=0.91,
                                lw=0.70,
                            ),
                        )
                        placed_p3.append(lbl_box_v)

            # Corridor squeeze summary badges placed cleanly outside ladder rungs
            for corr in hm.inter_dram_corridors:
                cx0, cy0, cx1, cy1 = corr.bbox_mm
                cmid_x = 0.5 * (cx0 + cx1)
                c_col = verdict_colors.get(corr.verdict, "#38bdf8")
                badge_y = max(vy0 + 2.2, cy0 - 2.3)
                if corr.recommended_push_closer_mm > 0.05:
                    arr_y = cy0 - 0.65
                    span_h = min(4.2, 0.45 * (cx1 - cx0))
                    ax.annotate(
                        "",
                        xy=(cmid_x - 0.55, arr_y),
                        xytext=(cmid_x - span_h - 0.9, arr_y),
                        arrowprops=dict(arrowstyle="-|>", lw=1.9, color="#38bdf8", mutation_scale=12),
                        zorder=9.6,
                    )
                    ax.annotate(
                        "",
                        xy=(cmid_x + 0.55, arr_y),
                        xytext=(cmid_x + span_h + 0.9, arr_y),
                        arrowprops=dict(arrowstyle="-|>", lw=1.9, color="#38bdf8", mutation_scale=12),
                        zorder=9.6,
                    )
                    lbl_s = (
                        f"{corr.left_or_top_ref} ──▶ ◀── {corr.right_or_bottom_ref}  "
                        f"Push closer: −{corr.recommended_push_closer_mm:.2f} mm"
                    )
                else:
                    lbl_s = f"{corr.left_or_top_ref}↔{corr.right_or_bottom_ref}: Saturated (0.00 mm)"
                ax.text(
                    cmid_x,
                    badge_y,
                    lbl_s,
                    color="#38bdf8" if corr.recommended_push_closer_mm > 0.05 else c_col,
                    fontsize=7.1,
                    fontweight="bold",
                    ha="center",
                    va="center",
                    zorder=10,
                    bbox=dict(
                        boxstyle="round,pad=0.22",
                        facecolor="#091019",
                        edgecolor="#38bdf8" if corr.recommended_push_closer_mm > 0.05 else c_col,
                        alpha=0.94,
                        lw=0.95,
                    ),
                )

            ctrl_c = hm.ctrl_to_dram_corridor
            if ctrl_c is not None and ctrl_c.recommended_push_closer_mm > 0.15:
                vx_c0, vy_c0, _vx_c1, vy_c1 = ctrl_c.bbox_mm
                vmid_y = 0.5 * (vy_c0 + vy_c1)
                lbl_x = max(vx0 + 3.4, vx_c0 + 2.8)
                ax.text(
                    lbl_x,
                    vmid_y,
                    f"Ctrl↔DRAM\nΔY: −{ctrl_c.recommended_push_closer_mm:.2f} mm",
                    color="#3fb950",
                    fontsize=6.8,
                    fontweight="bold",
                    ha="center",
                    va="center",
                    zorder=10,
                    bbox=dict(
                        boxstyle="round,pad=0.20",
                        facecolor="#091019",
                        edgecolor="#3fb950",
                        alpha=0.92,
                        lw=0.85,
                    ),
                )

        ax.set_xlim(vx0, vx1)
        ax.set_ylim(vy1, vy0)
        ax.set_title(f"{p_idx + 1}. {p_title}\n{p_sub}", fontsize=9.4, fontweight="bold", color=txt_pri, pad=7)
        ax.tick_params(colors=txt_mut, labelsize=7.5)
        ax.set_xlabel("X (mm)", fontsize=8.0, color=txt_mut)
        if p_idx == 0:
            ax.set_ylabel("Y (mm)", fontsize=8.0, color=txt_mut)
        for spine in ax.spines.values():
            spine.set_edgecolor(border_col)
            spine.set_linewidth(1.1)

    # -----------------------------------------------------------------------
    # Bottom-Left (cols 0..1): Corridor Capacity & Push-Closer Summary Table
    # -----------------------------------------------------------------------
    ax_tbl = fig.add_subplot(gs[1, 0:2], facecolor=panel_bg)
    ax_tbl.axis("off")
    corridors_all = list(hm.inter_dram_corridors) + (
        [hm.ctrl_to_dram_corridor] if hm.ctrl_to_dram_corridor is not None else []
    )
    gauges_by_cid: Dict[str, List[Any]] = {}
    for g in hm.corridor_gauge_rungs:
        gauges_by_cid.setdefault(g.corridor_id, []).append(g)

    col_labels = [
        "Corridor",
        "Gap (mm)",
        "Cap (3W)",
        "F.Cu Free",
        "B.Cu Free",
        "P15 Spare",
        "Push Closer",
    ]
    rows: List[List[str]] = []
    row_verdicts: List[str] = []
    for c in corridors_all[:5]:
        cg = gauges_by_cid.get(c.corridor_id, [])
        if cg:
            med_cap_f = int(round(float(np.median([g.cap_fcu_3w for g in cg]))))
            med_cap_b = int(round(float(np.median([g.cap_bcu_3w for g in cg]))))
            med_cap_tot = med_cap_f + med_cap_b
            med_free_f = int(round(float(np.median([g.free_fcu_3w for g in cg]))))
            med_free_b = int(round(float(np.median([g.free_bcu_3w for g in cg]))))
            p15_tot = int(math.floor(float(np.percentile([g.free_total_3w for g in cg], 15))))
            p15_lyr = int(math.floor(0.5 * p15_tot))
            cap_str = f"{med_cap_tot}×3W ({med_cap_f}F+{med_cap_b}B)"
            f_str = f"+{med_free_f}×3W"
            b_str = f"+{med_free_b}×3W"
            p15_str = f"+{p15_tot}×3W ({p15_lyr}/lyr)"
        else:
            est_cap = int(math.floor(c.cluster_gap_mm / max(hm.pitch_3w_mm, 1e-4)))
            est_free = int(math.floor(c.p15_dual_cutline_slack_mm / max(hm.pitch_3w_mm, 1e-4)))
            cap_str = f"{2 * est_cap}×3W ({est_cap}/lyr)"
            f_str = f"+{est_free}×3W"
            b_str = f"+{est_free}×3W"
            p15_str = f"+{2 * est_free}×3W ({est_free}/lyr)"

        rows.append(
            [
                c.corridor_id,
                f"{c.cluster_gap_mm:.2f} / {c.ic_only_gap_mm:.2f}",
                cap_str,
                f_str,
                b_str,
                p15_str,
                f"−{c.recommended_push_closer_mm:.2f} mm",
            ]
        )
        row_verdicts.append(c.verdict)

    if not rows:
        rows.append(
            [
                "ACTIVE_CORE",
                f"{hm.board_width_mm:.1f}×{hm.board_height_mm:.1f}",
                "—",
                f"max {hm.max_middle_gap_3w_fcu}×3W",
                f"max {hm.max_middle_gap_3w_bcu}×3W",
                "—",
                "0.00 mm",
            ]
        )
        row_verdicts.append(hm.verdict)

    tbl = ax_tbl.table(
        cellText=rows,
        colLabels=col_labels,
        loc="center",
        cellLoc="center",
        bbox=[0.0, 0.04, 1.0, 0.90],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.1)
    col_widths = [0.15, 0.14, 0.19, 0.12, 0.12, 0.16, 0.12]
    for (r_i, c_i), cell in tbl.get_celld().items():
        cell.set_width(col_widths[c_i])
        cell.set_edgecolor(border_col)
        cell.set_linewidth(0.8)
        if r_i == 0:
            cell.set_facecolor("#1e2633")
            cell.get_text().set_color(txt_pri)
            cell.get_text().set_fontweight("bold")
        else:
            cell.set_facecolor("#111722" if r_i % 2 == 1 else "#161e2b")
            v_str = row_verdicts[r_i - 1]
            if c_i in (5, 6):
                cell.get_text().set_color(verdict_colors.get(v_str, txt_pri))
                cell.get_text().set_fontweight("bold")
            else:
                cell.get_text().set_color(txt_pri)

    # -----------------------------------------------------------------------
    # Bottom-Right (col 2): Discrete Perpendicular 3W Caliper Legend Card
    # -----------------------------------------------------------------------
    ax_leg = fig.add_subplot(gs[1, 2], facecolor=panel_bg)
    ax_leg.set_xlim(0.0, 10.0)
    ax_leg.set_ylim(0.0, 3.2)
    ax_leg.set_xticks([])
    ax_leg.set_yticks([])
    for spine in ax_leg.spines.values():
        spine.set_edgecolor(border_col)
        spine.set_linewidth(1.0)

    ax_leg.text(
        5.0,
        2.82,
        "Perpendicular (⊥) 3W Wire-Capacity Caliper Key  (0 rungs inside full 3W buses)",
        ha="center",
        va="center",
        fontsize=8.0,
        fontweight="bold",
        color=txt_pri,
    )

    legend_tiers = [
        (0.45, 2.15, "#38bdf8", 1.25, "1×3W"),
        (2.85, 4.55, "#2dd4bf", 1.45, "2–3×3W"),
        (5.25, 6.95, "#3fb950", 1.70, "4–5×3W"),
        (7.65, 9.55, "#fbbf24", 1.95, "6+×3W"),
    ]
    y_cal = 1.95
    for x_a, x_b, col_t, lw_t, lbl_t in legend_tiers:
        ax_leg.plot([x_a, x_b], [y_cal, y_cal], color=col_t, linewidth=lw_t + 0.4, zorder=3)
        ax_leg.plot([x_a, x_a], [y_cal - 0.18, y_cal + 0.18], color=col_t, linewidth=lw_t + 0.3, zorder=3)
        ax_leg.plot([x_b, x_b], [y_cal - 0.18, y_cal + 0.18], color=col_t, linewidth=lw_t + 0.3, zorder=3)
        ax_leg.text(
            0.5 * (x_a + x_b),
            y_cal - 0.38,
            lbl_t,
            ha="center",
            va="center",
            fontsize=7.6,
            fontweight="bold",
            color=col_t,
        )

    # Panel 3 two-tone corridor ladder legend bar
    y_lad = 0.85
    ax_leg.plot([0.55, 2.35], [y_lad, y_lad], color="#f59e0b", linewidth=3.2, solid_capstyle="butt")
    ax_leg.plot([2.35, 4.55], [y_lad, y_lad], color="#3fb950", linewidth=3.2, solid_capstyle="butt")
    ax_leg.plot([0.55, 0.55], [y_lad - 0.18, y_lad + 0.18], color="#f59e0b", linewidth=1.6)
    ax_leg.plot([4.55, 4.55], [y_lad - 0.18, y_lad + 0.18], color="#3fb950", linewidth=1.6)
    ax_leg.plot([2.35, 2.35], [y_lad - 0.14, y_lad + 0.14], color="#f8fafc", linewidth=1.2)
    ax_leg.text(
        4.85,
        y_lad,
        "Corridor Ladder: Amber = Used 3W  |  Emerald = +Free 3W",
        ha="left",
        va="center",
        fontsize=7.3,
        color=txt_mut,
        fontweight="bold",
    )

    try:
        fig.savefig(out, dpi=dpi, facecolor=fig_bg)
    finally:
        plt.close(fig)
    return out


def render_board_views(
    pcb_path: Union[str, Path],
    output_dir: Union[str, Path],
    *,
    prefix: str = "board",
    zoom: float = 4.0,
    kicad_cli: Optional[Union[str, Path]] = None,
) -> Dict[str, Path]:
    """Export and rasterize composite, L1 (F.Cu), L4 (B.Cu), dual-mode by-layer/by-group, and channel heatmap PNGs."""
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
    heatmap_png = out_dir / f"{prefix}_channel_heatmap.png"
    render_pcb_channel_heatmap(pcb_path, heatmap_png)
    outputs["channel_heatmap"] = heatmap_png
    return outputs
