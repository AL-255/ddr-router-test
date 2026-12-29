"""Lossless KiCad 8/9/10 S-expression parser and canonical serializer."""

from __future__ import annotations

from typing import Any, List, Optional, Sequence, Union

import sexpdata
from sexpdata import Symbol

SexpAtom = Union[Symbol, str, int, float]
SexpList = List[Any]
SexpNode = Union[SexpAtom, SexpList]

# Compact single-line heads (children emitted on one line when all atoms/small)
_INLINE_HEADS = frozenset(
    {
        "xy",
        "at",
        "start",
        "mid",
        "end",
        "size",
        "width",
        "drill",
        "layer",
        "layers",
        "net",
        "net_name",
        "uuid",
        "tstamp",
        "version",
        "generator",
        "generator_version",
        "paper",
        "thickness",
        "stroke",
        "fill",
        "type",
        "font",
        "effects",
        "justify",
        "hide",
        "property",
        "segment",
        "arc",
        "via",
    }
)


def symbol_name(node: Any) -> Optional[str]:
    """Return the bare symbol name if node is a Symbol, else None."""
    if isinstance(node, Symbol):
        return node.value()
    return None


def loads_sexp(text: str) -> SexpList:
    """Parse a KiCad S-expression document into a nested list AST.

    Preserves bare symbols as ``sexpdata.Symbol`` and quoted strings as ``str``.
    """
    ast = sexpdata.loads(text, nil=None, true=None, false=None)
    if not isinstance(ast, list):
        raise ValueError("Expected top-level S-expression list")
    return ast


def _format_number(val: Union[int, float]) -> str:
    if isinstance(val, bool):
        return "yes" if val else "no"
    if isinstance(val, int):
        return str(val)
    if abs(val) < 1e-12:
        return "0"
    s = f"{val:.6f}".rstrip("0").rstrip(".")
    return "0" if s == "-0" else s


def _escape_string(s: str) -> str:
    escaped = s.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
    return f'"{escaped}"'


def _format_atom(atom: Any) -> str:
    if isinstance(atom, Symbol):
        return atom.value()
    if isinstance(atom, str):
        return _escape_string(atom)
    if isinstance(atom, (int, float)):
        return _format_number(atom)
    raise TypeError(f"Unsupported S-expression atom type: {type(atom)!r}")


def _is_flat_list(node: Sequence[Any]) -> bool:
    return all(not isinstance(child, list) for child in node)


def dumps_sexp(node: Any, indent: int = 0) -> str:
    """Serialize a parsed S-expression AST to valid KiCad 8/9/10 text.

    Every ``Symbol`` is emitted unquoted, every ``str`` is emitted double-quoted,
    and numbers never use scientific notation.
    """
    if not isinstance(node, list):
        return _format_atom(node)
    if not node:
        return "()"

    head = symbol_name(node[0])

    # Keep flat lists and small leaf sub-expressions compact on one line
    if _is_flat_list(node):
        return "(" + " ".join(_format_atom(x) for x in node) + ")"

    if head in {"segment", "arc", "via", "gr_line", "gr_rect"} and len(node) <= 12:
        parts = [dumps_sexp(child, indent=0) for child in node]
        single = "(" + " ".join(parts) + ")"
        if "\n" not in single and len(single) <= 140:
            return single

    if head == "pts":
        pts = [dumps_sexp(child, indent=0) for child in node[1:]]
        if len(pts) <= 6:
            return "(pts " + " ".join(pts) + ")"
        pad = "\t" * (indent + 1)
        lines = ["(pts"]
        for i in range(0, len(pts), 4):
            lines.append(pad + " ".join(pts[i : i + 4]))
        lines.append("\t" * indent + ")")
        return "\n".join(lines)

    # Multi-line block formatting for containers (kicad_pcb, footprint, zone, layers, etc.)
    prefix_atoms: List[str] = []
    idx = 0
    while idx < len(node) and not isinstance(node[idx], list):
        prefix_atoms.append(_format_atom(node[idx]))
        idx += 1

    header = "(" + " ".join(prefix_atoms)
    if idx == len(node):
        return header + ")"

    child_indent = indent + 1
    pad = "\t" * child_indent
    lines = [header]
    for child in node[idx:]:
        rendered = dumps_sexp(child, indent=child_indent)
        lines.append(pad + rendered)
    lines.append("\t" * indent + ")")
    return "\n".join(lines)


def find_child(node: Sequence[Any], tag: str) -> Optional[SexpList]:
    """Find the first direct child list starting with Symbol(tag)."""
    for child in node[1:]:
        if isinstance(child, list) and child and symbol_name(child[0]) == tag:
            return child
    return None


def find_all_children(node: Sequence[Any], tag: str) -> List[SexpList]:
    """Find all direct child lists starting with Symbol(tag)."""
    out: List[SexpList] = []
    for child in node[1:]:
        if isinstance(child, list) and child and symbol_name(child[0]) == tag:
            out.append(child)
    return out
