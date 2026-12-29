"""Export the manual Zynq-7020 + 2x DDR3L baseline design to KiCad 10 (.kicad_pcb & .kicad_pro).

Embeds ONLY REAL official KiCad 10 `.kicad_mod` footprints verbatim from:
  - Package_BGA.pretty/Xilinx_CLG400.kicad_mod
  - Package_BGA.pretty/Micron_FBGA-96_7.5x13.5mm_Layout9x16_P0.8mm.kicad_mod
  - Resistor_SMD.pretty/R_0402_1005Metric.kicad_mod
  - Capacitor_SMD.pretty/C_0402_1005Metric.kicad_mod

Configures the exact 4-layer JLCPCB JLC04161H-3313 stackup (F.Cu / In1.Cu GND /
In2.Cu VDD_DDR + VTT island / B.Cu) and JLCPCB 4-layer 3.5 mil (0.090 mm) design rules.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import uuid
from pathlib import Path
from typing import Any

from sexpdata import Symbol, dumps, loads

# Ensure baseline/scripts is on sys.path when invoked from anywhere
_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from board_router import build_full_board  # noqa: E402
from pinouts import (  # noqa: E402
    ALL_HS_NETS,
    BOARD_H,
    BOARD_W,
    CK_NETS,
    U1_POS,
    U2_POS,
    U3_POS,
    build_dram_pin_nets,
    build_u1_pin_nets,
)

try:
    from route_power_support import VTT_ISLAND_X, VTT_ISLAND_Y  # noqa: E402
except Exception:
    VTT_ISLAND_X = (U3_POS[0] - 9.5, U3_POS[0] + 8.8)
    VTT_ISLAND_Y = (U3_POS[1] - 12.6, U3_POS[1] - 11.0)

BASELINE_DIR = _SCRIPTS_DIR.parent
DEFAULT_OUT_PCB = BASELINE_DIR / "zynq7020_ddr3_baseline.kicad_pcb"

_KICAD_FP_DIRS = (
    Path(r"C:\Program Files\KiCad\10.0\share\kicad\footprints"),
    Path(r"C:\Program Files\KiCad\9.0\share\kicad\footprints"),
    Path(r"C:\Program Files\KiCad\8.0\share\kicad\footprints"),
)

_LAYER_FLIP_MAP = {
    "F.Cu": "B.Cu",
    "F.Mask": "B.Mask",
    "F.Paste": "B.Paste",
    "F.SilkS": "B.SilkS",
    "F.Silkscreen": "B.Silkscreen",
    "F.CrtYd": "B.CrtYd",
    "F.Courtyard": "B.Courtyard",
    "F.Fab": "B.Fab",
    "F.Adhes": "B.Adhes",
}


def det_uuid(key: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"zynq7020-ddr3-baseline/{key}"))


def sym_name(node: Any) -> str | None:
    if isinstance(node, Symbol):
        return node.value()
    if isinstance(node, str):
        return node
    return None


def find_child(sexp: list[Any], tag: str) -> list[Any] | None:
    for item in sexp[1:]:
        if isinstance(item, list) and item and sym_name(item[0]) == tag:
            return item
    return None


def find_kicad_fp_root() -> Path:
    env = os.environ.get("KICAD10_FOOTPRINT_DIR") or os.environ.get("KICAD_FOOTPRINT_DIR")
    if env and Path(env).is_dir():
        return Path(env)
    for cand in _KICAD_FP_DIRS:
        if cand.is_dir():
            return cand
    raise FileNotFoundError("Official KiCad 10 footprint directory not found.")


def _flip_node_to_bottom(node: Any) -> Any:
    """Recursively flip all F.* layers to B.* and mirror local Y coords for B.Cu placement."""
    if not isinstance(node, list) or not node:
        return node
    tag = sym_name(node[0])
    if tag == "layer" and len(node) >= 2 and isinstance(node[1], str):
        node[1] = _LAYER_FLIP_MAP.get(node[1], node[1])
        return node
    if tag == "layers":
        for i in range(1, len(node)):
            if isinstance(node[i], str):
                node[i] = _LAYER_FLIP_MAP.get(node[i], node[i])
        return node
    if tag in ("start", "end", "center", "xy", "mid") and len(node) >= 3:
        if isinstance(node[2], (int, float)):
            node[2] = round(-float(node[2]), 6)
        return node
    if tag == "at" and len(node) >= 3:
        if isinstance(node[2], (int, float)):
            node[2] = round(-float(node[2]), 6)
        return node
    if tag == "effects":
        just = find_child(node, "justify")
        if just is not None:
            if not any(sym_name(x) == "mirror" for x in just[1:]):
                just.append(Symbol("mirror"))
        else:
            node.append([Symbol("justify"), Symbol("mirror")])
        return node
    for i in range(1, len(node)):
        _flip_node_to_bottom(node[i])
    return node


_MOD_AST_CACHE: dict[tuple[str, str], list[Any]] = {}


def embed_official_kicad_mod(
    lib_name: str,
    fp_name: str,
    *,
    reference: str,
    value: str,
    at_xy_rot: tuple[float, float, float],
    pad_nets: dict[str, tuple[int, str]],
    layer: str = "F.Cu",
    hide_ref: bool = False,
    hide_val: bool = True,
) -> str:
    """Parse an official KiCad 10 `.kicad_mod` file verbatim and instantiate it for `.kicad_pcb`."""
    key = (lib_name, fp_name)
    if key not in _MOD_AST_CACHE:
        root = find_kicad_fp_root()
        mod_path = root / f"{lib_name}.pretty" / f"{fp_name}.kicad_mod"
        if not mod_path.is_file():
            raise FileNotFoundError(f"Official KiCad footprint missing: {mod_path}")
        _MOD_AST_CACHE[key] = loads(mod_path.read_text(encoding="utf-8"))

    ast = copy.deepcopy(_MOD_AST_CACHE[key])
    ast[1] = f"{lib_name}:{fp_name}"

    strip_tags = {
        "version",
        "generator",
        "generator_version",
        "embedded_fonts",
        "duplicate_pad_numbers_are_jumpers",
    }

    x, y, rot = at_xy_rot
    at_node: list[Any] = (
        [Symbol("at"), round(x, 4), round(y, 4), round(rot, 4)]
        if abs(rot) > 1e-6
        else [Symbol("at"), round(x, 4), round(y, 4)]
    )
    uuid_node: list[Any] = [Symbol("uuid"), det_uuid(f"fp:{reference}:{lib_name}:{fp_name}")]

    cleaned: list[Any] = [ast[0], ast[1]]
    inserted_header = False

    for child in ast[2:]:
        tag = sym_name(child[0]) if isinstance(child, list) and child else None
        if tag in strip_tags:
            continue
        if tag == "layer":
            cleaned.append([Symbol("layer"), layer])
            cleaned.append(uuid_node)
            cleaned.append(at_node)
            inserted_header = True
            continue

        if layer == "B.Cu" and tag in ("property", "pad", "fp_line", "fp_rect", "fp_poly", "fp_circle", "fp_arc", "fp_text"):
            _flip_node_to_bottom(child)

        if tag == "property" and len(child) >= 3:
            pname = str(child[1])
            if pname == "KiLib_Generator":
                continue
            if pname == "Reference":
                child[2] = reference
                if hide_ref and find_child(child, "hide") is None:
                    child.append([Symbol("hide"), Symbol("yes")])
            elif pname == "Value":
                child[2] = value
                if hide_val and find_child(child, "hide") is None:
                    child.append([Symbol("hide"), Symbol("yes")])
            if find_child(child, "uuid") is None:
                child.append([Symbol("uuid"), det_uuid(f"prop:{reference}:{pname}")])
            cleaned.append(child)
            continue

        if tag == "pad" and len(child) >= 4:
            pnum = str(child[1])
            if pnum in pad_nets:
                nid, nname = pad_nets[pnum]
                if nid > 0:
                    existing_net = find_child(child, "net")
                    if existing_net is not None:
                        existing_net[1] = nid
                        if len(existing_net) >= 3:
                            existing_net[2] = nname
                        else:
                            existing_net.append(nname)
                    else:
                        child.append([Symbol("net"), nid, nname])
            if find_child(child, "uuid") is None:
                child.append([Symbol("uuid"), det_uuid(f"pad:{reference}:{pnum}")])
            cleaned.append(child)
            continue

        if tag in ("fp_line", "fp_rect", "fp_poly", "fp_circle", "fp_arc", "fp_text"):
            if find_child(child, "uuid") is None:
                child.append([Symbol("uuid"), det_uuid(f"{tag}:{reference}:{len(cleaned)}")])
            cleaned.append(child)
            continue

        cleaned.append(child)

    if not inserted_header:
        cleaned.insert(2, [Symbol("layer"), layer])
        cleaned.insert(3, uuid_node)
        cleaned.insert(4, at_node)

    return dumps(cleaned)


def build_kicad_pro(all_nets: list[str]) -> dict[str, Any]:
    """Build JLC04161H-3313 4-layer 3.5 mil (0.090 mm) KiCad 10 project file."""
    diff_nets = set(CK_NETS) | {f"DDR_DQS{b}_{p}" for b in range(4) for p in ("P", "N")}
    pwr_nets = {"GND", "VDD_DDR", "VTT", "VREF_DDR"}

    netclass_assignments: dict[str, list[str]] = {}
    for n in all_nets:
        if not n:
            continue
        if n in diff_nets:
            netclass_assignments[n] = ["DDR_DIFF"]
        elif n in pwr_nets:
            netclass_assignments[n] = ["PWR"]
        elif n in ALL_HS_NETS:
            netclass_assignments[n] = ["DDR_SE"]

    return {
        "board": {
            "3dviewports": [],
            "design_settings": {
                "defaults": {
                    "board_outline_line_width": 0.15,
                    "copper_line_width": 0.14,
                    "copper_text_size_h": 1.0,
                    "copper_text_size_v": 1.0,
                    "copper_text_thickness": 0.15,
                    "other_line_width": 0.15,
                    "silk_line_width": 0.12,
                },
                "rules": {
                    "min_clearance": 0.09,
                    "min_copper_edge_clearance": 0.3,
                    "min_hole_clearance": 0.2,
                    "min_hole_to_hole": 0.2,
                    "min_microvia_diameter": 0.2,
                    "min_microvia_drill": 0.1,
                    "min_silk_clearance": 0.0,
                    "min_text_height": 0.8,
                    "min_text_thickness": 0.08,
                    "min_through_hole_diameter": 0.18,
                    "min_track_width": 0.09,
                    "min_via_annular_width": 0.075,
                    "min_via_diameter": 0.35,
                    "solder_mask_clearance": 0.05,
                    "solder_mask_min_width": 0.0,
                },
                "rule_severities": {
                    "silk_over_copper": "ignore",
                    "silk_overlap": "ignore",
                    "lib_footprint_mismatch": "ignore",
                    "lib_footprint_issues": "ignore",
                    "via_dangling": "warning",
                    "track_dangling": "warning",
                },
            },
        },
        "meta": {"filename": "zynq7020_ddr3_baseline.kicad_pro", "version": 1},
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
                    "diff_pair_via_gap": 0.25,
                },
                {
                    "name": "DDR_SE",
                    "clearance": 0.09,
                    "track_width": 0.14,
                    "via_diameter": 0.4,
                    "via_drill": 0.2,
                    "diff_pair_width": 0.12,
                    "diff_pair_gap": 0.18,
                },
                {
                    "name": "DDR_DIFF",
                    "clearance": 0.09,
                    "track_width": 0.12,
                    "via_diameter": 0.4,
                    "via_drill": 0.2,
                    "diff_pair_width": 0.12,
                    "diff_pair_gap": 0.18,
                },
                {
                    "name": "PWR",
                    "clearance": 0.09,
                    "track_width": 0.25,
                    "via_diameter": 0.4,
                    "via_drill": 0.2,
                },
            ],
            "netclass_assignments": netclass_assignments,
        },
    }


def export_baseline_kicad(out_pcb: Path = DEFAULT_OUT_PCB, tune: bool = True) -> dict[str, Any]:
    """Generate `zynq7020_ddr3_baseline.kicad_pcb` and `.kicad_pro` from `build_full_board()`."""
    board = build_full_board(tune=tune)
    segs = board["segments"]
    vias = board["vias"]
    passives = board["passives"]

    u1_map = build_u1_pin_nets()
    u2_map = build_dram_pin_nets("U2")
    u3_map = build_dram_pin_nets("U3")

    # Collect complete canonical net list (0 = unconnected)
    fixed_nets = [
        "",
        "GND",
        "VDD_DDR",
        "VTT",
        "VREF_DDR",
        "DDR_VRN",
        "DDR_VRP",
        "U2_ZQ",
        "U3_ZQ",
    ]
    extra_nets: set[str] = set(ALL_HS_NETS)
    for m in (u1_map, u2_map, u3_map):
        extra_nets.update(n for n in m.values() if n)
    for c in passives:
        if c.pad1_net:
            extra_nets.add(c.pad1_net)
        if c.pad2_net:
            extra_nets.add(c.pad2_net)
    for s in segs:
        if s.net:
            extra_nets.add(s.net)
    for v in vias:
        if v.net:
            extra_nets.add(v.net)

    net_names = list(fixed_nets) + sorted(extra_nets - set(fixed_nets))
    nid = {n: i for i, n in enumerate(net_names)}

    # 1. Embed real official KiCad 10 footprints verbatim
    footprints: list[str] = []
    footprints.append(
        embed_official_kicad_mod(
            "Package_BGA",
            "Xilinx_CLG400",
            reference="U1",
            value="XC7Z020-CLG400",
            at_xy_rot=U1_POS,
            pad_nets={b: (nid[n], n) for b, n in u1_map.items() if n},
            layer="F.Cu",
            hide_ref=False,
            hide_val=False,
        )
    )
    for ref, pos, dmap in (("U2", U2_POS, u2_map), ("U3", U3_POS, u3_map)):
        footprints.append(
            embed_official_kicad_mod(
                "Package_BGA",
                "Micron_FBGA-96_7.5x13.5mm_Layout9x16_P0.8mm",
                reference=ref,
                value="MT41K256M16TW-107",
                at_xy_rot=pos,
                pad_nets={b: (nid[n], n) for b, n in dmap.items() if n},
                layer="F.Cu",
                hide_ref=False,
                hide_val=False,
            )
        )

    for comp in passives:
        if comp.footprint.startswith("R_"):
            lib_name, fp_name = "Resistor_SMD", "R_0402_1005Metric"
        else:
            lib_name, fp_name = "Capacitor_SMD", "C_0402_1005Metric"
        pad_nets: dict[str, tuple[int, str]] = {}
        if comp.pad1_net:
            pad_nets["1"] = (nid[comp.pad1_net], comp.pad1_net)
        if comp.pad2_net:
            pad_nets["2"] = (nid[comp.pad2_net], comp.pad2_net)
        footprints.append(
            embed_official_kicad_mod(
                lib_name,
                fp_name,
                reference=comp.ref,
                value=comp.value,
                at_xy_rot=(comp.x, comp.y, comp.rot),
                pad_nets=pad_nets,
                layer=comp.layer,
                hide_ref=comp.ref.startswith("R_VTT") or (comp.ref.startswith("C") and comp.ref[1:].isdigit()),
                hide_val=True,
            )
        )

    # 2. Emit segments (deduplicating zero-length segments)
    seg_lines: list[str] = []
    for idx, s in enumerate(segs):
        if abs(s.x2 - s.x1) < 1e-4 and abs(s.y2 - s.y1) < 1e-4:
            continue
        seg_lines.append(
            f'\t(segment (start {s.x1:.4f} {s.y1:.4f}) (end {s.x2:.4f} {s.y2:.4f}) '
            f'(width {s.width:.4f}) (layer "{s.layer}") (net {nid[s.net]}) '
            f'(uuid "{det_uuid(f"seg:{idx}:{s.net}:{s.layer}:{s.x1:.4f}:{s.y1:.4f}:{s.x2:.4f}:{s.y2:.4f}")}"))'
        )

    # 3. Emit vias (deduplicating exact same-net coincident vias)
    via_lines: list[str] = []
    seen_vias: set[tuple[int, int, int]] = set()
    for idx, v in enumerate(vias):
        key = (nid[v.net], int(round(v.x * 1000)), int(round(v.y * 1000)))
        if key in seen_vias:
            continue
        seen_vias.add(key)
        via_lines.append(
            f'\t(via (at {v.x:.4f} {v.y:.4f}) (size {v.pad:.4f}) (drill {v.drill:.4f}) '
            f'(layers "F.Cu" "B.Cu") (net {nid[v.net]}) '
            f'(uuid "{det_uuid(f"via:{idx}:{v.net}:{v.x:.4f}:{v.y:.4f}")}"))'
        )

    net_lines = "\n".join(f'\t(net {i} "{n}")' for i, n in enumerate(net_names))

    # 4. Assemble full KiCad 10 `.kicad_pcb` with JLC04161H-3313 4-layer stackup & zones
    pcb_text = (
        '(kicad_pcb\n'
        '\t(version 20241229)\n'
        '\t(generator "zynq7020_ddr3_baseline_exporter")\n'
        '\t(generator_version "1.0")\n'
        '\t(general\n'
        '\t\t(thickness 1.6)\n'
        '\t\t(legacy_teardrops no)\n'
        '\t)\n'
        '\t(paper "A4")\n'
        '\t(title_block\n'
        '\t\t(title "Zynq-7020 XC7Z020-CLG400 + 2x MT41K256M16TW-107 DDR3L Manual Baseline")\n'
        '\t\t(date "2026-12-29")\n'
        '\t\t(rev "1.0")\n'
        '\t\t(comment 1 "Stackup: JLCPCB JLC04161H-3313 4-Layer 1.6mm (50R SE / 100R Diff)")\n'
        '\t\t(comment 2 "71 High-Speed DDR3L Nets | 62 Passives | Official KiCad 10 Footprints")\n'
        '\t)\n'
        '\t(layers\n'
        '\t\t(0 "F.Cu" signal)\n'
        '\t\t(1 "In1.Cu" power)\n'
        '\t\t(2 "In2.Cu" power)\n'
        '\t\t(31 "B.Cu" signal)\n'
        '\t\t(32 "B.Adhes" user "B.Adhesive")\n'
        '\t\t(33 "F.Adhes" user "F.Adhesive")\n'
        '\t\t(34 "B.Paste" user)\n'
        '\t\t(35 "F.Paste" user)\n'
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
        '\t\t\t(layer "F.Mask" (type "Top Solder Mask") (thickness 0.02) (epsilon_r 3.8) (loss_tangent 0.025))\n'
        '\t\t\t(layer "F.Cu" (type "copper") (thickness 0.035))\n'
        '\t\t\t(layer "dielectric 1" (type "prepreg") (thickness 0.0994) (material "FR4 3313") (epsilon_r 4.05) (loss_tangent 0.02))\n'
        '\t\t\t(layer "In1.Cu" (type "copper") (thickness 0.0152))\n'
        '\t\t\t(layer "dielectric 2" (type "core") (thickness 1.265) (material "FR4 Core") (epsilon_r 4.6) (loss_tangent 0.02))\n'
        '\t\t\t(layer "In2.Cu" (type "copper") (thickness 0.0152))\n'
        '\t\t\t(layer "dielectric 3" (type "prepreg") (thickness 0.0994) (material "FR4 3313") (epsilon_r 4.05) (loss_tangent 0.02))\n'
        '\t\t\t(layer "B.Cu" (type "copper") (thickness 0.035))\n'
        '\t\t\t(layer "B.Mask" (type "Bottom Solder Mask") (thickness 0.02) (epsilon_r 3.8) (loss_tangent 0.025))\n'
        '\t\t\t(layer "B.Paste" (type "Bottom Solder Paste"))\n'
        '\t\t\t(layer "B.SilkS" (type "Bottom Silk Screen"))\n'
        '\t\t\t(copper_finish "ENIG")\n'
        '\t\t\t(dielectric_constraints yes)\n'
        '\t\t)\n'
        '\t\t(pad_to_mask_clearance 0.05)\n'
        '\t\t(allow_soldermask_bridges_in_footprints no)\n'
        '\t)\n'
        + net_lines + "\n"
        f'\t(gr_rect (start 0 0) (end {BOARD_W:.1f} {BOARD_H:.1f}) '
        f'(stroke (width 0.15) (type default)) (fill none) (layer "Edge.Cuts") '
        f'(uuid "{det_uuid("edge_cuts")}"))\n'
        + "\n".join("\t" + fp for fp in footprints) + "\n"
        + "\n".join(seg_lines) + "\n"
        + "\n".join(via_lines) + "\n"
        # In1.Cu: unbroken solid GND reference plane
        f'\t(zone (net {nid["GND"]}) (net_name "GND") (layer "In1.Cu") (uuid "{det_uuid("zone:In1:GND")}")\n'
        '\t\t(hatch edge 0.5)\n'
        '\t\t(connect_pads yes (clearance 0.15))\n'
        '\t\t(min_thickness 0.10)\n'
        '\t\t(filled_areas_thickness no)\n'
        '\t\t(fill yes (thermal_gap 0.25) (thermal_bridge_width 0.25))\n'
        f'\t\t(polygon (pts (xy 0.5 0.5) (xy {BOARD_W - 0.5:.1f} 0.5) (xy {BOARD_W - 0.5:.1f} {BOARD_H - 0.5:.1f}) (xy 0.5 {BOARD_H - 0.5:.1f})))\n'
        '\t)\n'
        # In2.Cu: continuous 1.35V VDD_DDR power plane (priority 0)
        f'\t(zone (net {nid["VDD_DDR"]}) (net_name "VDD_DDR") (layer "In2.Cu") (uuid "{det_uuid("zone:In2:VDD_DDR")}")\n'
        '\t\t(hatch edge 0.5)\n'
        '\t\t(priority 0)\n'
        '\t\t(connect_pads yes (clearance 0.15))\n'
        '\t\t(min_thickness 0.10)\n'
        '\t\t(filled_areas_thickness no)\n'
        '\t\t(fill yes (thermal_gap 0.25) (thermal_bridge_width 0.25))\n'
        f'\t\t(polygon (pts (xy 0.5 0.5) (xy {BOARD_W - 0.5:.1f} 0.5) (xy {BOARD_W - 0.5:.1f} {BOARD_H - 0.5:.1f}) (xy 0.5 {BOARD_H - 0.5:.1f})))\n'
        '\t)\n'
        # In2.Cu: localized VTT 0.675V island strictly under the VTT termination rail (priority 1, clear of all B.Cu HS traces)
        f'\t(zone (net {nid["VTT"]}) (net_name "VTT") (layer "In2.Cu") (uuid "{det_uuid("zone:In2:VTT")}")\n'
        '\t\t(hatch edge 0.5)\n'
        '\t\t(priority 1)\n'
        '\t\t(connect_pads yes (clearance 0.15))\n'
        '\t\t(min_thickness 0.10)\n'
        '\t\t(filled_areas_thickness no)\n'
        '\t\t(fill yes (thermal_gap 0.25) (thermal_bridge_width 0.25))\n'
        f'\t\t(polygon (pts (xy {VTT_ISLAND_X[0]:.2f} {VTT_ISLAND_Y[0]:.2f}) (xy {VTT_ISLAND_X[1]:.2f} {VTT_ISLAND_Y[0]:.2f}) (xy {VTT_ISLAND_X[1]:.2f} {VTT_ISLAND_Y[1]:.2f}) (xy {VTT_ISLAND_X[0]:.2f} {VTT_ISLAND_Y[1]:.2f})))\n'
        '\t)\n'
        ')\n'
    )

    out_pcb.parent.mkdir(parents=True, exist_ok=True)
    out_pcb.write_text(pcb_text, encoding="utf-8")

    out_pro = out_pcb.with_suffix(".kicad_pro")
    out_pro.write_text(json.dumps(build_kicad_pro(net_names), indent=2) + "\n", encoding="utf-8")

    return {
        "pcb_path": str(out_pcb),
        "pro_path": str(out_pro),
        "net_count": len(net_names) - 1,
        "footprint_count": len(footprints),
        "segment_count": len(seg_lines),
        "via_count": len(via_lines),
        "board": board,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Zynq-7020 + 2x DDR3L baseline to KiCad 10.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_PCB, help="Output .kicad_pcb path")
    parser.add_argument("--no-tune", action="store_true", help="Disable length tuning in build_full_board()")
    args = parser.parse_args()

    res = export_baseline_kicad(args.out, tune=not args.no_tune)
    print(
        f"Exported {res['pcb_path']} & {res['pro_path']}: "
        f"nets={res['net_count']}, footprints={res['footprint_count']}, "
        f"segments={res['segment_count']}, vias={res['via_count']}"
    )


if __name__ == "__main__":
    main()
