"""Generate matching KiCad 10 schematic (`zynq7020_ddr3_baseline.kicad_sch`) for the baseline PCB.

Includes ALL 65 components (U1 XC7Z020-CLG400 Bank 502, U2 & U3 MT41K256M16TW-107,
26 R_VTT, 7 support resistors, 5 C_VREF, 4 C_VTT, 20 VDD_DDR decoupling capacitors)
with exact footprint assignments and net labels matching `export_kicad.py` 1:1.
"""

from __future__ import annotations

import argparse
import sys
import uuid
from pathlib import Path

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from board_router import build_full_board  # noqa: E402
from pinouts import build_dram_pin_nets, build_u1_pin_nets  # noqa: E402

BASELINE_DIR = _SCRIPTS_DIR.parent
DEFAULT_OUT_SCH = BASELINE_DIR / "zynq7020_ddr3_baseline.kicad_sch"


def det_uuid(key: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"zynq7020-ddr3-baseline-sch/{key}"))


def _lib_ic_symbol(
    lib_id: str,
    ref_prefix: str,
    pin_map: dict[str, str],
    fp_name: str,
) -> tuple[str, dict[str, tuple[float, float, int]]]:
    """Create a clean dual-column IC lib_symbol and return (sexp, pin_offsets[ball]=(dx,dy,angle))."""
    items = sorted((b, n) for b, n in pin_map.items() if n)
    half = (len(items) + 1) // 2
    left_pins = items[:half]
    right_pins = items[half:]
    pitch = 2.54
    body_half_w = 12.7
    pin_len = 5.08
    body_half_h = max(half, 2) * pitch / 2.0 + pitch

    lines = [
        f'\t\t(symbol "{lib_id}" (in_bom yes) (on_board yes)',
        f'\t\t\t(property "Reference" "{ref_prefix}" (at 0 {body_half_h + 2.54:.2f} 0) (effects (font (size 1.27 1.27))))',
        f'\t\t\t(property "Value" "{lib_id.split(":")[-1]}" (at 0 {-body_half_h - 2.54:.2f} 0) (effects (font (size 1.27 1.27))))',
        f'\t\t\t(property "Footprint" "{fp_name}" (at 0 0 0) (effects (font (size 1.27 1.27)) hide))',
        f'\t\t\t(symbol "{lib_id.split(":")[-1]}_0_1"',
        f'\t\t\t\t(rectangle (start {-body_half_w:.2f} {body_half_h:.2f}) (end {body_half_w:.2f} {-body_half_h:.2f}) '
        f'(stroke (width 0.254) (type default)) (fill (type background)))',
        '\t\t\t)',
        f'\t\t\t(symbol "{lib_id.split(":")[-1]}_1_1"',
    ]

    pin_offsets: dict[str, tuple[float, float, int]] = {}
    y_top = (half - 1) * pitch / 2.0
    for i, (ball, net) in enumerate(left_pins):
        py = round(y_top - i * pitch, 2)
        px = round(-body_half_w - pin_len, 2)
        pin_offsets[ball] = (px, py, 180)
        lines.append(
            f'\t\t\t\t(pin bidirectional line (at {px:.2f} {py:.2f} 0) (length {pin_len:.2f}) '
            f'(name "{net}" (effects (font (size 1.0 1.0)))) '
            f'(number "{ball}" (effects (font (size 1.0 1.0)))))'
        )
    for i, (ball, net) in enumerate(right_pins):
        py = round(y_top - i * pitch, 2)
        px = round(body_half_w + pin_len, 2)
        pin_offsets[ball] = (px, py, 0)
        lines.append(
            f'\t\t\t\t(pin bidirectional line (at {px:.2f} {py:.2f} 180) (length {pin_len:.2f}) '
            f'(name "{net}" (effects (font (size 1.0 1.0)))) '
            f'(number "{ball}" (effects (font (size 1.0 1.0)))))'
        )

    lines.append('\t\t\t)')
    lines.append('\t\t)')
    return "\n".join(lines), pin_offsets


def _lib_passive_symbol(lib_id: str, ref_prefix: str, fp_name: str, is_cap: bool) -> str:
    name = lib_id.split(":")[-1]
    if is_cap:
        body = (
            '\t\t\t\t(polyline (pts (xy -2.032 -0.762) (xy 2.032 -0.762)) (stroke (width 0.508) (type default)) (fill (type none)))\n'
            '\t\t\t\t(polyline (pts (xy -2.032 0.762) (xy 2.032 0.762)) (stroke (width 0.508) (type default)) (fill (type none)))'
        )
    else:
        body = (
            '\t\t\t\t(rectangle (start -1.016 -2.54) (end 1.016 2.54) '
            '(stroke (width 0.254) (type default)) (fill (type none)))'
        )
    return (
        f'\t\t(symbol "{lib_id}" (pin_numbers hide) (pin_names (offset 0)) (in_bom yes) (on_board yes)\n'
        f'\t\t\t(property "Reference" "{ref_prefix}" (at 2.032 1.27 0) (effects (font (size 1.27 1.27)) (justify left)))\n'
        f'\t\t\t(property "Value" "{name}" (at 2.032 -1.27 0) (effects (font (size 1.27 1.27)) (justify left)))\n'
        f'\t\t\t(property "Footprint" "{fp_name}" (at 0 0 0) (effects (font (size 1.27 1.27)) hide))\n'
        f'\t\t\t(symbol "{name}_0_1"\n{body}\n\t\t\t)\n'
        f'\t\t\t(symbol "{name}_1_1"\n'
        '\t\t\t\t(pin passive line (at 0 3.81 270) (length 1.27) (name "~" (effects (font (size 1.27 1.27)))) (number "1" (effects (font (size 1.27 1.27)))))\n'
        '\t\t\t\t(pin passive line (at 0 -3.81 90) (length 1.27) (name "~" (effects (font (size 1.27 1.27)))) (number "2" (effects (font (size 1.27 1.27)))))\n'
        '\t\t\t)\n'
        '\t\t)'
    )


def _wire(x1: float, y1: float, x2: float, y2: float, key: str) -> str:
    return (
        f'\t(wire (pts (xy {x1:.2f} {y1:.2f}) (xy {x2:.2f} {y2:.2f})) '
        f'(stroke (width 0) (type default)) (uuid "{det_uuid(key)}"))'
    )


def _glabel(net: str, x: float, y: float, angle: int, key: str) -> str:
    just = "right" if angle == 180 else "left"
    return (
        f'\t(global_label "{net}" (shape bidirectional) (at {x:.2f} {y:.2f} {angle}) '
        f'(effects (font (size 1.0 1.0)) (justify {just})) '
        f'(uuid "{det_uuid(key)}"))'
    )


def generate_baseline_schematic(out_sch: Path = DEFAULT_OUT_SCH) -> dict[str, int | str]:
    u1_map = build_u1_pin_nets()
    u2_map = build_dram_pin_nets("U2")
    u3_map = build_dram_pin_nets("U3")
    passives = build_full_board(tune=False)["passives"]

    lib_u1, u1_pins = _lib_ic_symbol(
        "Baseline:XC7Z020-CLG400_Bank502", "U", u1_map, "Package_BGA:Xilinx_CLG400"
    )
    lib_u2, u2_pins = _lib_ic_symbol(
        "Baseline:MT41K256M16TW_U2", "U", u2_map, "Package_BGA:Micron_FBGA-96_7.5x13.5mm_Layout9x16_P0.8mm"
    )
    lib_u3, u3_pins = _lib_ic_symbol(
        "Baseline:MT41K256M16TW_U3", "U", u3_map, "Package_BGA:Micron_FBGA-96_7.5x13.5mm_Layout9x16_P0.8mm"
    )
    lib_r = _lib_passive_symbol("Baseline:R_0402", "R", "Resistor_SMD:R_0402_1005Metric", is_cap=False)
    lib_c = _lib_passive_symbol("Baseline:C_0402", "C", "Capacitor_SMD:C_0402_1005Metric", is_cap=True)

    instances: list[str] = []
    wires: list[str] = []
    labels: list[str] = []

    def place_ic(
        ref: str,
        val: str,
        lib_id: str,
        fp: str,
        cx: float,
        cy: float,
        pin_map: dict[str, str],
        pin_offsets: dict[str, tuple[float, float, int]],
    ) -> None:
        pin_uuids = "\n".join(
            f'\t\t(pin "{b}" (uuid "{det_uuid(f"icpin:{ref}:{b}")}"))'
            for b in sorted(pin_offsets)
        )
        instances.append(
            f'\t(symbol (lib_id "{lib_id}") (at {cx:.2f} {cy:.2f} 0) (unit 1) (in_bom yes) (on_board yes) '
            f'(uuid "{det_uuid(f"inst:{ref}")}")\n'
            f'\t\t(property "Reference" "{ref}" (at {cx:.2f} {cy - 70.0:.2f} 0) (effects (font (size 1.5 1.5))))\n'
            f'\t\t(property "Value" "{val}" (at {cx:.2f} {cy + 70.0:.2f} 0) (effects (font (size 1.5 1.5))))\n'
            f'\t\t(property "Footprint" "{fp}" (at {cx:.2f} {cy:.2f} 0) (effects (font (size 1.27 1.27)) hide))\n'
            f'{pin_uuids}\n'
            f'\t\t(instances (project "zynq7020_ddr3_baseline" (path "/" (reference "{ref}") (unit 1))))\n'
            '\t)'
        )
        for ball, (dx, dy, ang) in pin_offsets.items():
            net = pin_map[ball]
            # KiCad schematic Y axis increases downward, while lib_symbol Y increases upward
            wx = round(cx + dx, 2)
            wy = round(cy - dy, 2)
            ext = -5.08 if ang == 180 else 5.08
            lx = round(wx + ext, 2)
            wires.append(_wire(wx, wy, lx, wy, f"w:{ref}:{ball}"))
            labels.append(_glabel(net, lx, wy, ang, f"gl:{ref}:{ball}"))

    # Place U1, U2, U3 across an A1 landscape sheet (841 x 594 mm), snapped to 1.27 mm grid
    place_ic("U1", "XC7Z020-CLG400", "Baseline:XC7Z020-CLG400_Bank502", "Package_BGA:Xilinx_CLG400", 127.00, 177.80, u1_map, u1_pins)
    place_ic("U2", "MT41K256M16TW-107", "Baseline:MT41K256M16TW_U2", "Package_BGA:Micron_FBGA-96_7.5x13.5mm_Layout9x16_P0.8mm", 292.10, 177.80, u2_map, u2_pins)
    place_ic("U3", "MT41K256M16TW-107", "Baseline:MT41K256M16TW_U3", "Package_BGA:Micron_FBGA-96_7.5x13.5mm_Layout9x16_P0.8mm", 457.20, 177.80, u3_map, u3_pins)

    # Place all 62 passives in a clean 10-column grid below the ICs, snapped to 1.27 mm grid
    cols = 10
    x0, y0 = 63.50, 355.60
    dx_grid, dy_grid = 50.80, 25.40
    for idx, comp in enumerate(passives):
        col = idx % cols
        row = idx // cols
        cx = round(x0 + col * dx_grid, 2)
        cy = round(y0 + row * dy_grid, 2)
        is_r = comp.footprint.startswith("R_")
        lib_id = "Baseline:R_0402" if is_r else "Baseline:C_0402"
        fp = "Resistor_SMD:R_0402_1005Metric" if is_r else "Capacitor_SMD:C_0402_1005Metric"
        instances.append(
            f'\t(symbol (lib_id "{lib_id}") (at {cx:.2f} {cy:.2f} 0) (unit 1) (in_bom yes) (on_board yes) '
            f'(uuid "{det_uuid(f"inst:{comp.ref}")}")\n'
            f'\t\t(property "Reference" "{comp.ref}" (at {cx + 2.54:.2f} {cy - 1.27:.2f} 0) (effects (font (size 1.27 1.27)) (justify left)))\n'
            f'\t\t(property "Value" "{comp.value}" (at {cx + 2.54:.2f} {cy + 1.27:.2f} 0) (effects (font (size 1.27 1.27)) (justify left)))\n'
            f'\t\t(property "Footprint" "{fp}" (at {cx:.2f} {cy:.2f} 0) (effects (font (size 1.27 1.27)) hide))\n'
            f'\t\t(pin "1" (uuid "{det_uuid(f"ppin:{comp.ref}:1")}"))'
            f'\t\t(pin "2" (uuid "{det_uuid(f"ppin:{comp.ref}:2")}"))\n'
            f'\t\t(instances (project "zynq7020_ddr3_baseline" (path "/" (reference "{comp.ref}") (unit 1))))\n'
            '\t)'
        )
        # Pin 1 is at (cx, cy - 3.81), Pin 2 is at (cx, cy + 3.81)
        p1y, p2y = round(cy - 3.81, 2), round(cy + 3.81, 2)
        wires.append(_wire(cx, p1y, cx - 5.08, p1y, f"pw:{comp.ref}:1"))
        labels.append(_glabel(comp.pad1_net, cx - 5.08, p1y, 180, f"pgl:{comp.ref}:1"))
        wires.append(_wire(cx, p2y, cx - 5.08, p2y, f"pw:{comp.ref}:2"))
        labels.append(_glabel(comp.pad2_net, cx - 5.08, p2y, 180, f"pgl:{comp.ref}:2"))

    sch_text = (
        '(kicad_sch\n'
        '\t(version 20250114)\n'
        '\t(generator "zynq7020_ddr3_baseline_schematic")\n'
        '\t(generator_version "1.0")\n'
        f'\t(uuid "{det_uuid("root_schematic")}")\n'
        '\t(paper "A1")\n'
        '\t(title_block\n'
        '\t\t(title "Zynq-7020 XC7Z020-CLG400 + 2x MT41K256M16TW-107 DDR3L Subsystem")\n'
        '\t\t(date "2026-12-29")\n'
        '\t\t(rev "1.0")\n'
        '\t\t(comment 1 "Manual Reference Baseline | 71 High-Speed DDR3L Nets | 62 Passives")\n'
        '\t)\n'
        '\t(lib_symbols\n'
        + "\n".join([lib_u1, lib_u2, lib_u3, lib_r, lib_c]) + "\n"
        '\t)\n'
        + "\n".join(instances) + "\n"
        + "\n".join(wires) + "\n"
        + "\n".join(labels) + "\n"
        '\t(sheet_instances\n'
        '\t\t(path "/"\n'
        '\t\t\t(page "1")\n'
        '\t\t)\n'
        '\t)\n'
        ')\n'
    )

    out_sch.parent.mkdir(parents=True, exist_ok=True)
    out_sch.write_text(sch_text, encoding="utf-8")
    return {
        "sch_path": str(out_sch),
        "components": 3 + len(passives),
        "labels": len(labels),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate KiCad 10 schematic for baseline DDR3L project.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_SCH, help="Output .kicad_sch path")
    args = parser.parse_args()
    res = generate_baseline_schematic(args.out)
    print(f"Generated {res['sch_path']}: components={res['components']}, net_labels={res['labels']}")


if __name__ == "__main__":
    main()
