"""Official KiCad 8/9/10 `.kicad_mod` footprint library loader and PCB embedder.

Parses real `.kicad_mod` files verbatim from the local KiCad installation so boards
embed authentic pad geometries, solder-mask margins, silkscreen, fab layers, pin-1
markers, courtyards, and 3D STEP model references.
"""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from sexpdata import Symbol

from .kicad_writer import deterministic_uuid
from .sexp_codec import SexpList, dumps_sexp, find_all_children, find_child, loads_sexp, symbol_name

_DEFAULT_FOOTPRINT_DIRS = (
    Path(r"C:\Program Files\KiCad\10.0\share\kicad\footprints"),
    Path(r"C:\Program Files\KiCad\9.0\share\kicad\footprints"),
    Path(r"C:\Program Files\KiCad\8.0\share\kicad\footprints"),
    Path("/usr/share/kicad/footprints"),
    Path("/Applications/KiCad/KiCad.app/Contents/SharedSupport/footprints"),
)


def find_kicad_footprint_root() -> Path:
    """Locate the installed KiCad official footprint library root directory."""
    env = os.environ.get("KICAD10_FOOTPRINT_DIR") or os.environ.get("KICAD_FOOTPRINT_DIR")
    if env and Path(env).is_dir():
        return Path(env)
    for cand in _DEFAULT_FOOTPRINT_DIRS:
        if cand.is_dir():
            return cand
    raise FileNotFoundError(
        "Could not locate KiCad official footprint directory; set KICAD10_FOOTPRINT_DIR"
    )


def resolve_kicad_mod_path(lib_name: str, fp_name: str, root: Optional[Path] = None) -> Path:
    """Resolve ``(lib_name, fp_name)`` to its official ``.kicad_mod`` file path."""
    base = root if root is not None else find_kicad_footprint_root()
    pretty = lib_name if lib_name.endswith(".pretty") else f"{lib_name}.pretty"
    mod_file = fp_name if fp_name.endswith(".kicad_mod") else f"{fp_name}.kicad_mod"
    path = base / pretty / mod_file
    if not path.is_file():
        raise FileNotFoundError(f"Official KiCad footprint not found: {path}")
    return path


def _update_property(fp_ast: SexpList, prop_name: str, new_val: str) -> None:
    for child in fp_ast[1:]:
        if (
            isinstance(child, list)
            and len(child) >= 3
            and symbol_name(child[0]) == "property"
            and str(child[1]) == prop_name
        ):
            child[2] = new_val
            return


_LAYER_FLIP = {
    "F.Cu": "B.Cu",
    "B.Cu": "F.Cu",
    "F.Mask": "B.Mask",
    "B.Mask": "F.Mask",
    "F.Paste": "B.Paste",
    "B.Paste": "F.Paste",
    "F.SilkS": "B.SilkS",
    "B.SilkS": "F.SilkS",
    "F.CrtYd": "B.CrtYd",
    "B.CrtYd": "F.CrtYd",
    "F.Fab": "B.Fab",
    "B.Fab": "F.Fab",
}


def _flip_child_to_bcu(node: object) -> None:
    """Recursively flip an official footprint child AST from F.Cu to B.Cu (layers + X mirror)."""
    if not isinstance(node, list) or not node:
        return
    head = symbol_name(node[0])
    if head == "layer" and len(node) >= 2 and isinstance(node[1], str):
        node[1] = _LAYER_FLIP.get(node[1], node[1])
        return
    if head == "layers":
        for i in range(1, len(node)):
            if isinstance(node[i], str):
                node[i] = _LAYER_FLIP.get(node[i], node[i])
        return
    if head in {"at", "start", "end", "mid", "center", "xy"} and len(node) >= 3:
        if isinstance(node[1], (int, float)):
            node[1] = round(-float(node[1]), 6)
        return
    for item in node[1:]:
        _flip_child_to_bcu(item)


def embed_official_footprint(
    lib_name: str,
    fp_name: str,
    *,
    reference: str,
    value: str,
    at_xy_rot: Tuple[float, float, float],
    pad_nets: Dict[str, Tuple[int, str]],
    layer: str = "F.Cu",
    hide_ref: bool = False,
    hide_val: bool = True,
    root: Optional[Path] = None,
) -> str:
    """Load an official KiCad `.kicad_mod` file and instantiate it for a `.kicad_pcb`.

    Parameters
    ----------
    lib_name:
        Library name (e.g. ``"Package_BGA"``, ``"Resistor_SMD"``, ``"Capacitor_SMD"``).
    fp_name:
        Footprint name (e.g. ``"Xilinx_CLG400"``, ``"Micron_FBGA-96_7.5x13.5mm_Layout9x16_P0.8mm"``).
    reference:
        Component designator (e.g. ``"U1"``, ``"U2"``, ``"R_VTT1"``).
    value:
        Component value (e.g. ``"XC7Z020-CLG400"``, ``"MT41K256M16TW-107"``).
    at_xy_rot:
        ``(x_mm, y_mm, rotation_deg)`` placement on the PCB.
    pad_nets:
        Mapping ``pad_number -> (net_id, net_name)`` for connected pads.
    """
    mod_path = resolve_kicad_mod_path(lib_name, fp_name, root=root)
    ast = copy.deepcopy(loads_sexp(mod_path.read_text(encoding="utf-8")))
    if not ast or symbol_name(ast[0]) != "footprint":
        raise ValueError(f"Invalid .kicad_mod S-expression: {mod_path}")

    # Qualify footprint name with library prefix ("Package_BGA:Xilinx_CLG400")
    ast[1] = f"{lib_name}:{fp_name}"

    # Strip library-file-only header tags not permitted inside embedded PCB footprints
    strip_tags = {"version", "generator", "generator_version", "embedded_fonts", "duplicate_pad_numbers_are_jumpers"}
    cleaned: SexpList = [ast[0], ast[1]]
    x, y, rot = at_xy_rot
    at_node: SexpList = (
        [Symbol("at"), round(x, 4), round(y, 4), round(rot, 4)]
        if abs(rot) > 1e-6
        else [Symbol("at"), round(x, 4), round(y, 4)]
    )
    uuid_node: SexpList = [Symbol("uuid"), deterministic_uuid(f"fp:{reference}:{lib_name}:{fp_name}")]

    inserted_header = False
    for child in ast[2:]:
        tag = symbol_name(child[0]) if isinstance(child, list) and child else None
        if tag in strip_tags:
            continue
        if tag == "layer":
            cleaned.append([Symbol("layer"), layer])
            cleaned.append(uuid_node)
            cleaned.append(at_node)
            inserted_header = True
            continue
        if layer == "B.Cu" and tag in {
            "property", "pad", "fp_line", "fp_rect", "fp_poly", "fp_circle", "fp_arc", "fp_text"
        }:
            _flip_child_to_bcu(child)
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
                child.append([Symbol("uuid"), deterministic_uuid(f"prop:{reference}:{pname}")])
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
                child.append([Symbol("uuid"), deterministic_uuid(f"pad:{reference}:{pnum}")])
            cleaned.append(child)
            continue
        if tag in {"fp_line", "fp_rect", "fp_poly", "fp_circle", "fp_arc", "fp_text"}:
            if find_child(child, "uuid") is None:
                child.append(
                    [Symbol("uuid"), deterministic_uuid(f"{tag}:{reference}:{len(cleaned)}")]
                )
            cleaned.append(child)
            continue
        cleaned.append(child)

    if not inserted_header:
        cleaned.insert(2, [Symbol("layer"), layer])
        cleaned.insert(3, uuid_node)
        cleaned.insert(4, at_node)

    return dumps_sexp(cleaned)
