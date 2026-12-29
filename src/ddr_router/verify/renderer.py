"""PCB copper SVG export via kicad-cli and PNG rasterization via resvg-py."""

from __future__ import annotations

import io
import subprocess
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple, Union

import resvg_py
from PIL import Image

from .kicad_drc import find_kicad_cli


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
    background: str = "#111317",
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


def render_board_views(
    pcb_path: Union[str, Path],
    output_dir: Union[str, Path],
    *,
    prefix: str = "board",
    zoom: float = 4.0,
    kicad_cli: Optional[Union[str, Path]] = None,
) -> Dict[str, Path]:
    """Export and rasterize composite, L1 (F.Cu), and L4 (B.Cu) PNG views."""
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
    return outputs
