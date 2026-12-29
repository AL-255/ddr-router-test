"""Lossless KiCad 8/9/10 .kicad_pcb patch writer."""

from __future__ import annotations

import copy
import uuid
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

from ..model.geometry import TraceArc, TraceSegment, Via
from ..model.solution import PinSwapMap, RoutingSolution
from .sexp_codec import (
    SexpList,
    Symbol,
    dumps_sexp,
    find_all_children,
    find_child,
    loads_sexp,
    symbol_name,
)

_DDR_ROUTER_NAMESPACE = uuid.UUID("8e74e180-3f7a-42a5-9941-7e5c5c7f3313")


def deterministic_uuid(tag: str) -> str:
    """Return a deterministic UUIDv5 string for reproducible KiCad S-expressions."""
    return str(uuid.uuid5(_DDR_ROUTER_NAMESPACE, tag))


def _segment_to_sexp(seg: TraceSegment, idx: int) -> SexpList:
    uid = seg.uuid or deterministic_uuid(
        f"seg:{idx}:{seg.net_id}:{seg.layer}:{seg.start.x:.4f},{seg.start.y:.4f}:"
        f"{seg.end.x:.4f},{seg.end.y:.4f}:{seg.width_mm:.4f}"
    )
    return [
        Symbol("segment"),
        [Symbol("start"), round(seg.start.x, 6), round(seg.start.y, 6)],
        [Symbol("end"), round(seg.end.x, 6), round(seg.end.y, 6)],
        [Symbol("width"), round(seg.width_mm, 6)],
        [Symbol("layer"), seg.layer],
        [Symbol("net"), int(seg.net_id)],
        [Symbol("uuid"), uid],
    ]


def _arc_to_sexp(arc: TraceArc, idx: int) -> SexpList:
    uid = arc.uuid or deterministic_uuid(
        f"arc:{idx}:{arc.net_id}:{arc.layer}:{arc.start.x:.4f},{arc.start.y:.4f}:"
        f"{arc.mid.x:.4f},{arc.mid.y:.4f}:{arc.end.x:.4f},{arc.end.y:.4f}"
    )
    return [
        Symbol("arc"),
        [Symbol("start"), round(arc.start.x, 6), round(arc.start.y, 6)],
        [Symbol("mid"), round(arc.mid.x, 6), round(arc.mid.y, 6)],
        [Symbol("end"), round(arc.end.x, 6), round(arc.end.y, 6)],
        [Symbol("width"), round(arc.width_mm, 6)],
        [Symbol("layer"), arc.layer],
        [Symbol("net"), int(arc.net_id)],
        [Symbol("uuid"), uid],
    ]


def _via_to_sexp(via: Via, idx: int) -> SexpList:
    uid = via.uuid or deterministic_uuid(
        f"via:{idx}:{via.net_id}:{via.role}:{via.pos.x:.4f},{via.pos.y:.4f}:"
        f"{via.pad_mm:.4f}:{via.drill_mm:.4f}"
    )
    return [
        Symbol("via"),
        [Symbol("at"), round(via.pos.x, 6), round(via.pos.y, 6)],
        [Symbol("size"), round(via.pad_mm, 6)],
        [Symbol("drill"), round(via.drill_mm, 6)],
        [Symbol("layers"), via.layers[0], via.layers[1]],
        [Symbol("net"), int(via.net_id)],
        [Symbol("uuid"), uid],
    ]


def _extract_node_net_id(node: Sequence[object]) -> Optional[int]:
    net_node = find_child(node, "net")
    if net_node and len(net_node) >= 2 and isinstance(net_node[1], (int, float)):
        return int(net_node[1])
    return None


def _apply_pin_swaps_to_ast(ast: SexpList, pin_swaps: PinSwapMap) -> None:
    """Patch footprint pad `(net id name)` nodes in-place for legal pin swaps."""
    if not pin_swaps.pad_net_swaps:
        return
    name_to_id: Dict[str, int] = {}
    for net_node in find_all_children(ast, "net"):
        if len(net_node) >= 3 and isinstance(net_node[1], (int, float)):
            name_to_id[str(net_node[2])] = int(net_node[1])

    for fp_node in find_all_children(ast, "footprint"):
        ref = ""
        for prop in find_all_children(fp_node, "property"):
            if len(prop) >= 3 and str(prop[1]) == "Reference":
                ref = str(prop[2])
                break
        if not ref:
            continue
        for pad_node in find_all_children(fp_node, "pad"):
            if len(pad_node) < 2:
                continue
            pad_num = str(pad_node[1])
            swap = pin_swaps.pad_net_swaps.get((ref, pad_num))
            if swap is None:
                continue
            _, new_net_name = swap
            if new_net_name not in name_to_id:
                raise KeyError(f"Swapped net '{new_net_name}' not declared in PCB header")
            new_net_id = name_to_id[new_net_name]
            net_child = find_child(pad_node, "net")
            if net_child is not None:
                net_child[1] = new_net_id
                if len(net_child) >= 3:
                    net_child[2] = new_net_name
                else:
                    net_child.append(new_net_name)
            else:
                pad_node.append([Symbol("net"), new_net_id, new_net_name])


def apply_routing_solution(ast: SexpList, solution: RoutingSolution) -> SexpList:
    """Return a patched copy of a parsed KiCad PCB AST with RoutingSolution applied.

    Untouched footprints, zones, graphics, setup, and non-DDR copper are preserved
    verbatim.
    """
    patched: SexpList = copy.deepcopy(ast)
    _apply_pin_swaps_to_ast(patched, solution.pin_swaps)

    if solution.replace_existing_ddr_copper and solution.routed_net_ids:
        filtered: SexpList = [patched[0]]
        for child in patched[1:]:
            if isinstance(child, list) and child:
                head = symbol_name(child[0])
                if head in {"segment", "arc", "via"}:
                    nid = _extract_node_net_id(child)
                    if nid in solution.routed_net_ids:
                        continue
            filtered.append(child)
        patched = filtered

    # Insert new segments, arcs, and vias right before zones (conventional KiCad order)
    new_nodes: List[SexpList] = []
    for idx, seg in enumerate(solution.segments):
        new_nodes.append(_segment_to_sexp(seg, idx))
    for idx, arc in enumerate(solution.arcs):
        new_nodes.append(_arc_to_sexp(arc, idx))
    for idx, via in enumerate(solution.vias):
        new_nodes.append(_via_to_sexp(via, idx))

    insert_pos = len(patched)
    for i in range(1, len(patched)):
        if isinstance(patched[i], list) and patched[i] and symbol_name(patched[i][0]) == "zone":
            insert_pos = i
            break

    patched[insert_pos:insert_pos] = new_nodes
    return patched


def write_kicad_pcb(
    source_pcb_path: Union[str, Path],
    output_pcb_path: Union[str, Path],
    solution: Optional[RoutingSolution] = None,
) -> Path:
    """Read ``source_pcb_path``, optionally apply ``solution``, and write losslessly."""
    ast = loads_sexp(Path(source_pcb_path).read_text(encoding="utf-8"))
    if solution is not None:
        ast = apply_routing_solution(ast, solution)
    out = Path(output_pcb_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(dumps_sexp(ast) + "\n", encoding="utf-8")
    return out
