"""KiCad layer tables and nominal stackups for JLC routing presets."""

from __future__ import annotations

from typing import List

from .sexp_codec import SexpList, Symbol


def layers_sexp(num_copper_layers: int) -> SexpList:
    """Build KiCad 10 `(layers ...)` declaration for 2L, 4L, 6L, or 8L stackups."""
    if num_copper_layers == 2:
        cu_entries: List[SexpList] = [
            [0, "F.Cu", Symbol("signal")],
            [31, "B.Cu", Symbol("signal")],
        ]
    elif num_copper_layers == 4:
        cu_entries = [
            [0, "F.Cu", Symbol("signal")],
            [1, "In1.Cu", Symbol("power")],
            [2, "In2.Cu", Symbol("power")],
            [31, "B.Cu", Symbol("signal")],
        ]
    elif num_copper_layers == 6:
        cu_entries = [
            [0, "F.Cu", Symbol("signal")],
            [1, "In1.Cu", Symbol("power")],
            [2, "In2.Cu", Symbol("signal")],
            [3, "In3.Cu", Symbol("signal")],
            [4, "In4.Cu", Symbol("power")],
            [31, "B.Cu", Symbol("signal")],
        ]
    elif num_copper_layers == 8:
        cu_entries = [
            [0, "F.Cu", Symbol("signal")],
            [1, "In1.Cu", Symbol("power")],
            [2, "In2.Cu", Symbol("signal")],
            [3, "In3.Cu", Symbol("signal")],
            [4, "In4.Cu", Symbol("power")],
            [5, "In5.Cu", Symbol("signal")],
            [6, "In6.Cu", Symbol("power")],
            [31, "B.Cu", Symbol("signal")],
        ]
    else:
        raise ValueError(f"Unsupported num_copper_layers={num_copper_layers}")

    user_entries: List[SexpList] = [
        [36, "B.SilkS", Symbol("user"), "B.Silkscreen"],
        [37, "F.SilkS", Symbol("user"), "F.Silkscreen"],
        [38, "B.Mask", Symbol("user")],
        [39, "F.Mask", Symbol("user")],
        [40, "Dwgs.User", Symbol("user"), "User.Drawings"],
        [41, "Cmts.User", Symbol("user"), "User.Comments"],
        [44, "Edge.Cuts", Symbol("user")],
        [46, "B.CrtYd", Symbol("user"), "B.Courtyard"],
        [47, "F.CrtYd", Symbol("user"), "F.Courtyard"],
        [48, "B.Fab", Symbol("user")],
        [49, "F.Fab", Symbol("user")],
    ]
    return [Symbol("layers"), *cu_entries, *user_entries]


def _diel_layer_sexp(idx: int, dtype: str, thickness_mm: float, er: float) -> SexpList:
    return [
        Symbol("layer"),
        f"dielectric {idx}",
        [Symbol("type"), dtype],
        [Symbol("thickness"), round(thickness_mm, 4)],
        [Symbol("material"), "FR4"],
        [Symbol("epsilon_r"), round(er, 2)],
        [Symbol("loss_tangent"), 0.02],
    ]


def _cu_layer_sexp(name: str, thickness_mm: float) -> SexpList:
    return [
        Symbol("layer"),
        name,
        [Symbol("type"), "copper"],
        [Symbol("thickness"), round(thickness_mm, 4)],
    ]


def stackup_sexp(target_stackup: str) -> SexpList:
    """Build physical 1.60 mm KiCad 10 `(stackup ...)` block for 2L, 4L, 6L, or 8L presets."""
    head: List[SexpList] = [
        [Symbol("layer"), "F.SilkS", [Symbol("type"), "Top Silk Screen"]],
        [Symbol("layer"), "F.Paste", [Symbol("type"), "Top Solder Paste"]],
        [Symbol("layer"), "F.Mask", [Symbol("type"), "Top Solder Mask"], [Symbol("thickness"), 0.01]],
    ]
    tail: List[SexpList] = [
        [Symbol("layer"), "B.Mask", [Symbol("type"), "Bottom Solder Mask"], [Symbol("thickness"), 0.01]],
        [Symbol("layer"), "B.Paste", [Symbol("type"), "Bottom Solder Paste"]],
        [Symbol("layer"), "B.SilkS", [Symbol("type"), "Bottom Silk Screen"]],
        [Symbol("copper_finish"), "ENIG"],
    ]

    from ..config.presets import build_preset_config

    preset = build_preset_config(target_stackup).stackup
    d = preset.dielectric
    n = len(preset.signal_layers) + len(preset.plane_layers)
    gaps = dielectric_gaps_mm(target_stackup)
    body = [_cu_layer_sexp("F.Cu", d.outer_copper_mm)]
    for i, gap in enumerate(gaps, start=1):
        kind = "prepreg" if i % 2 and n > 2 else "core"
        er = d.prepreg_er if kind == "prepreg" else d.core_er
        if 1 < i < n - 1 and d.stripline_er:
            er = d.stripline_er
        body.append(_diel_layer_sexp(i, kind, gap, er))
        if i < n - 1:
            body.append(_cu_layer_sexp(f"In{i}.Cu", d.inner_copper_mm))
    body.append(_cu_layer_sexp("B.Cu", d.outer_copper_mm))
    for mask in (head[-1], tail[0]):
        mask[-1][1] = d.soldermask_thickness_mm
    return [Symbol("stackup"), *head, *body, *tail]


def dielectric_gaps_mm(preset: str) -> tuple[float, ...]:
    """Adjacent copper gaps implied by the preset's reference-plane distances."""
    from ..config.presets import build_preset_config

    stack = build_preset_config(preset).stackup
    d = stack.dielectric
    n = len(stack.signal_layers) + len(stack.plane_layers)
    outer = d.prepreg_thickness_mm
    if n == 2:
        return (d.core_thickness_mm,)
    if n == 4:
        return (outer, d.core_thickness_mm, outer)
    first = d.stripline_h_lower_mm["In2.Cu"]
    second = d.stripline_h_lower_mm["In3.Cu"]
    middle = round(d.stripline_h_upper_mm["In2.Cu"] - second - d.inner_copper_mm, 4)
    extra = () if n == 6 else (d.stripline_h_lower_mm["In5.Cu"], d.stripline_h_upper_mm["In5.Cu"])
    return (outer, first, middle, second, *extra, outer)
