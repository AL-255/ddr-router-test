"""Generator for the 26-board RL testcase database (16 two-layer bus-to-bus + 10 4L/6L/8L DDR3L subsystems)."""

from __future__ import annotations

import copy
import json
import math
import random
import re
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

import numpy as np

from ..eval.placement_density import evaluate_placement_density
from ..io.kicad_reader import _as_float, _as_str, read_kicad_pcb
from ..io.kicad_writer import deterministic_uuid
from ..io.sexp_codec import (
    SexpList,
    Symbol,
    dumps_sexp,
    find_all_children,
    find_child,
    loads_sexp,
    symbol_name,
)
from ..model.board import BoardModel
from ..model.netlist import SignalClass
from ..topology.base import resolve_dram_order, resolve_source_ref
from ..verify.kicad_drc import DRCReport, run_kicad_drc
from ..xp.ordered_escape import count_kendall_tau_inversions
from ..xp.placement_compactor import compact_placement_universal
from .schema import RLStateFeatures, RLTestcaseManifest, RLTestcaseSpec

_DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RL_DB_DIR = _DEFAULT_REPO_ROOT / "benchmarks" / "rl_testcase_db"

STACKUP_LAYER_COUNTS: Dict[str, Tuple[int, int, int]] = {
    "JLC02161H-2L": (2, 2, 0),
    "JLC04161H-3313": (4, 2, 2),
    "JLC04161H-7628": (4, 2, 2),
    "JLC06161H-3313": (6, 4, 2),
    "JLC08161H-3313": (8, 5, 3),
}

STACKUP_NOMINAL_SE_WIDTH_MM: Dict[str, float] = {
    "JLC02161H-2L": 0.150,
    "JLC04161H-3313": 0.140,
    "JLC04161H-7628": 0.340,
    "JLC06161H-3313": 0.135,
    "JLC08161H-3313": 0.135,
}

_KICAD_PRO_2L_JSON: Dict[str, object] = {
    "board": {
        "design_settings": {
            "rules": {
                "min_clearance": 0.09,
                "min_track_width": 0.09,
                "min_via_diameter": 0.35,
                "min_through_hole_diameter": 0.18,
                "min_via_annular_width": 0.075,
                "min_copper_edge_clearance": 0.3,
                "min_hole_clearance": 0.2,
            }
        }
    },
    "net_settings": {
        "classes": [
            {
                "name": "Default",
                "clearance": 0.09,
                "track_width": 0.15,
                "via_diameter": 0.4,
                "via_drill": 0.2,
                "diff_pair_width": 0.13,
                "diff_pair_gap": 0.18,
            }
        ]
    },
}


def _fmt_num(val: float) -> Union[int, float]:
    r = round(float(val), 4)
    if abs(r) < 1e-12:
        return 0
    if abs(r - round(r)) < 1e-9:
        return int(round(r))
    return r


def cleanup_kicad_lock_and_prl_files(root_dir: Union[str, Path]) -> List[Path]:
    """Delete any stray `.kicad_prl` or `.lck` files under `root_dir`."""
    root = Path(root_dir)
    removed: List[Path] = []
    if not root.exists():
        return removed
    for pat in ("*.kicad_prl", "*.lck", "~*.lck"):
        for p in root.rglob(pat):
            if p.is_file():
                p.unlink(missing_ok=True)
                removed.append(p)
    return removed


# ---------------------------------------------------------------------------
# Part A: 16 Two-Layer (JLC02161H-2L) Bus-to-Bus KiCad 10 PCB Generator
# ---------------------------------------------------------------------------


def _canonical_bus2l_net_names(net_count: int) -> List[str]:
    """Return canonical JEDEC DDR net list for `11`, `16`, or `22` nets."""
    if net_count == 11:
        return [f"DDR_DQ{i}" for i in range(8)] + [
            "DDR_DM0",
            "DDR_DQS0_P",
            "DDR_DQS0_N",
        ]
    if net_count == 16:
        return [f"DDR_DQ{i}" for i in range(16)]
    if net_count == 22:
        return (
            [f"DDR_DQ{i}" for i in range(8)]
            + ["DDR_DM0", "DDR_DQS0_P", "DDR_DQS0_N"]
            + [f"DDR_DQ{i}" for i in range(8, 16)]
            + ["DDR_DM1", "DDR_DQS1_P", "DDR_DQS1_N"]
        )
    raise ValueError(f"Unsupported 2L bus net_count={net_count} (expected 11, 16, or 22)")


def _default_src_ball_map(net_count: int) -> Tuple[int, int, Dict[Tuple[int, int], str]]:
    """Build canonical source mini-BGA `(num_rows, num_cols, ball_to_net)` facing North (`r=0, 1`).

    Rows `0` (outer North perimeter) and `1` (second row) hold all active bus balls,
    while rows `2..3` (and any spare slots in row `1`) are mechanical `net 0 ""` balls.
    `DQS*_P` and `DQS*_N` always occupy adjacent outer perimeter balls `(0, c)` and `(0, c+1)`.
    """
    if net_count == 11:
        # 4x6 = 24 balls (11 signal + 13 mechanical net 0 "")
        mapping: Dict[Tuple[int, int], str] = {
            (0, 0): "DDR_DQ0",
            (1, 0): "DDR_DQ1",
            (0, 1): "DDR_DQ2",
            (1, 1): "DDR_DQ3",
            (0, 2): "DDR_DQS0_P",
            (1, 2): "DDR_DM0",
            (0, 3): "DDR_DQS0_N",
            (0, 4): "DDR_DQ4",
            (1, 4): "DDR_DQ5",
            (0, 5): "DDR_DQ6",
            (1, 5): "DDR_DQ7",
        }
        return 4, 6, mapping

    if net_count == 16:
        # 4x8 = 32 balls (16 signal + 16 mechanical net 0 "")
        mapping = {}
        for c in range(8):
            mapping[(0, c)] = f"DDR_DQ{2 * c}"
            mapping[(1, c)] = f"DDR_DQ{2 * c + 1}"
        return 4, 8, mapping

    if net_count == 22:
        # 4x12 = 48 balls (22 signal + 26 mechanical net 0 "")
        mapping = {
            # BYTE0 on West half c = 0..5
            (0, 0): "DDR_DQ0",
            (1, 0): "DDR_DQ1",
            (0, 1): "DDR_DQ2",
            (1, 1): "DDR_DQ3",
            (0, 2): "DDR_DQS0_P",
            (1, 2): "DDR_DM0",
            (0, 3): "DDR_DQS0_N",
            (0, 4): "DDR_DQ4",
            (1, 4): "DDR_DQ5",
            (0, 5): "DDR_DQ6",
            (1, 5): "DDR_DQ7",
            # BYTE1 on East half c = 6..11
            (0, 6): "DDR_DQ8",
            (1, 6): "DDR_DQ9",
            (0, 7): "DDR_DQ10",
            (1, 7): "DDR_DQ11",
            (0, 8): "DDR_DQS1_P",
            (1, 8): "DDR_DM1",
            (0, 9): "DDR_DQS1_N",
            (0, 10): "DDR_DQ12",
            (1, 10): "DDR_DQ13",
            (0, 11): "DDR_DQ14",
            (1, 11): "DDR_DQ15",
        }
        return 4, 12, mapping

    raise ValueError(f"Unsupported net_count={net_count}")


def _aligned_dst_ball_map(
    num_rows: int,
    src_map: Mapping[Tuple[int, int], str],
) -> Dict[Tuple[int, int], str]:
    """Mirror `r -> (num_rows - 1 - r)` at identical column `c` so facing edges have 0 inversions."""
    return {(num_rows - 1 - r, c): net for (r, c), net in src_map.items()}


def _reversed_dst_ball_map(net_count: int) -> Dict[Tuple[int, int], str]:
    """Reverse byte bus column order on `U_DST` (`r=3` outer South, `r=2` inner South) while keeping `DQS_P/N` on adjacent outer balls."""
    if net_count == 11:
        # Mirror DQ0..7 + DM0 right-to-left while keeping DQS0_P/N adjacent on outer row (3, 2)-(3, 3)
        return {
            (3, 0): "DDR_DQ7",
            (2, 0): "DDR_DQ6",
            (3, 1): "DDR_DQ5",
            (2, 1): "DDR_DQ4",
            (3, 2): "DDR_DQS0_P",
            (3, 3): "DDR_DQS0_N",
            (2, 3): "DDR_DM0",
            (3, 4): "DDR_DQ3",
            (2, 4): "DDR_DQ2",
            (3, 5): "DDR_DQ1",
            (2, 5): "DDR_DQ0",
        }

    if net_count == 16:
        # Exact full order reversal across all 8 columns (c -> 7 - c, outer/inner swapped)
        out: Dict[Tuple[int, int], str] = {}
        for c in range(8):
            mc = 7 - c
            out[(3, mc)] = f"DDR_DQ{2 * c + 1}"
            out[(2, mc)] = f"DDR_DQ{2 * c}"
        return out

    if net_count == 22:
        # Full dual-byte reversal: BYTE1 on West (c=0..5) and BYTE0 on East (c=6..11),
        # each mirrored right-to-left with DQS1_P/N at (3,2)-(3,3) and DQS0_P/N at (3,8)-(3,9)!
        return {
            # BYTE1 mirrored on West c = 0..5
            (3, 0): "DDR_DQ15",
            (2, 0): "DDR_DQ14",
            (3, 1): "DDR_DQ13",
            (2, 1): "DDR_DQ12",
            (3, 2): "DDR_DQS1_P",
            (3, 3): "DDR_DQS1_N",
            (2, 3): "DDR_DM1",
            (3, 4): "DDR_DQ11",
            (2, 4): "DDR_DQ10",
            (3, 5): "DDR_DQ9",
            (2, 5): "DDR_DQ8",
            # BYTE0 mirrored on East c = 6..11
            (3, 6): "DDR_DQ7",
            (2, 6): "DDR_DQ6",
            (3, 7): "DDR_DQ5",
            (2, 7): "DDR_DQ4",
            (3, 8): "DDR_DQS0_P",
            (3, 9): "DDR_DQS0_N",
            (2, 9): "DDR_DM0",
            (3, 10): "DDR_DQ3",
            (2, 10): "DDR_DQ2",
            (3, 11): "DDR_DQ1",
            (2, 11): "DDR_DQ0",
        }

    raise ValueError(f"Unsupported net_count={net_count}")


def _randomized_ball_maps(
    net_count: int,
    seed: int,
) -> Tuple[int, int, Dict[Tuple[int, int], str], Dict[Tuple[int, int], str]]:
    """Generate deterministic randomized facing-edge ball permutations on `U_SRC` and `U_DST`.

    Preserves `DQS*_P/N` on adjacent outer-row balls so coupled differential escape stays physical,
    while randomly permuting all `DQ` and `DM` balls (including cross-byte interleaving on `22n`).
    """
    rng = random.Random(seed)
    num_rows, num_cols, base_src = _default_src_ball_map(net_count)

    def _random_side_map(outer_r: int, inner_r: int) -> Dict[Tuple[int, int], str]:
        assigned: Dict[Tuple[int, int], str] = {}
        used_slots: Set[Tuple[int, int]] = set()

        if net_count == 11:
            c_dqs = rng.randint(1, num_cols - 3)
            assigned[(outer_r, c_dqs)] = "DDR_DQS0_P"
            assigned[(outer_r, c_dqs + 1)] = "DDR_DQS0_N"
            used_slots.update({(outer_r, c_dqs), (outer_r, c_dqs + 1)})
            se_nets = [f"DDR_DQ{i}" for i in range(8)] + ["DDR_DM0"]
        elif net_count == 16:
            se_nets = [f"DDR_DQ{i}" for i in range(16)]
        elif net_count == 22:
            # Pick two non-overlapping adjacent outer pairs for DQS0 and DQS1 (randomly swapping West/East half!)
            c_west = rng.randint(1, 3)
            c_east = rng.randint(7, 9)
            pairs = [("DDR_DQS0_P", "DDR_DQS0_N"), ("DDR_DQS1_P", "DDR_DQS1_N")]
            rng.shuffle(pairs)
            assigned[(outer_r, c_west)] = pairs[0][0]
            assigned[(outer_r, c_west + 1)] = pairs[0][1]
            assigned[(outer_r, c_east)] = pairs[1][0]
            assigned[(outer_r, c_east + 1)] = pairs[1][1]
            used_slots.update(
                {
                    (outer_r, c_west),
                    (outer_r, c_west + 1),
                    (outer_r, c_east),
                    (outer_r, c_east + 1),
                }
            )
            se_nets = [f"DDR_DQ{i}" for i in range(16)] + ["DDR_DM0", "DDR_DM1"]
        else:
            raise ValueError(f"Unsupported net_count={net_count}")

        all_facing = [(outer_r, c) for c in range(num_cols)] + [(inner_r, c) for c in range(num_cols)]
        avail = [rc for rc in all_facing if rc not in used_slots]
        # Keep all remaining outer-perimeter slots occupied first, then sample needed inner-row slots
        avail_outer = [rc for rc in avail if rc[0] == outer_r]
        avail_inner = [rc for rc in avail if rc[0] == inner_r]
        rng.shuffle(avail_inner)
        chosen_slots = avail_outer + avail_inner[: max(0, len(se_nets) - len(avail_outer))]
        rng.shuffle(chosen_slots)
        shuffled_nets = list(se_nets)
        rng.shuffle(shuffled_nets)
        for rc, nname in zip(chosen_slots, shuffled_nets):
            assigned[rc] = nname
        return assigned

    # For 11n, keep canonical U_SRC and permute U_DST; for 16n/22n, permute both U_SRC and U_DST!
    src_map = dict(base_src) if net_count == 11 else _random_side_map(0, 1)
    dst_map = _random_side_map(num_rows - 1, num_rows - 2)
    return num_rows, num_cols, src_map, dst_map


_ROW_LETTERS = "ABCDEFGHJKLMNPRTUVWY"


def _build_mini_bga_footprint_sexp(
    *,
    case_id: str,
    ref: str,
    value: str,
    pos_xy: Tuple[float, float],
    rot_deg: float,
    num_rows: int,
    num_cols: int,
    ball_to_net: Mapping[Tuple[int, int], str],
    net_name_to_id: Mapping[str, int],
    pitch_mm: float = 0.80,
    pad_diam_mm: float = 0.40,
) -> SexpList:
    """Build a DRC-clean KiCad 10 `0.80 mm`-pitch mini-BGA footprint S-expression."""
    half_span_x = 0.5 * (num_cols - 1) * pitch_mm
    half_span_y = 0.5 * (num_rows - 1) * pitch_mm
    # Body sits 0.60 mm outside ball centers (0.40 mm outside pad copper edge -> 0 silk_over_copper)
    body_hx = round(half_span_x + 0.60, 4)
    body_hy = round(half_span_y + 0.60, 4)
    silk_hx = round(body_hx + 0.08, 4)
    silk_hy = round(body_hy + 0.08, 4)
    crt_hx = round(body_hx + 0.25, 4)
    crt_hy = round(body_hy + 0.25, 4)

    rot_clean = _fmt_num(rot_deg % 360.0)
    at_fp: SexpList = [Symbol("at"), _fmt_num(pos_xy[0]), _fmt_num(pos_xy[1])]
    if rot_clean != 0:
        at_fp.append(rot_clean)

    # Place silkscreen Reference outside the non-facing back edge of the BGA package
    ref_local_y = round(-(crt_hy + 0.75) if ref == "U_DST" else (crt_hy + 0.75), 4)
    prop_ref_at: SexpList = [Symbol("at"), 0, _fmt_num(ref_local_y), rot_clean]
    prop_val_at: SexpList = [Symbol("at"), 0, 0, rot_clean]

    lib_name = f"Package_BGA:MiniBGA_{num_rows}x{num_cols}_{num_rows * num_cols}Ball_P0.8mm"
    fp: SexpList = [
        Symbol("footprint"),
        lib_name,
        [Symbol("layer"), "F.Cu"],
        [Symbol("uuid"), deterministic_uuid(f"{case_id}:fp:{ref}")],
        at_fp,
        [
            Symbol("descr"),
            f"Mini-BGA {num_rows}x{num_cols} ({num_rows * num_cols} balls), 0.80mm pitch, 0.40mm NSMD pads",
        ],
        [Symbol("tags"), f"BGA {num_rows * num_cols} 0.8"],
        [Symbol("solder_mask_margin"), 0.05],
        [
            Symbol("property"),
            "Reference",
            ref,
            prop_ref_at,
            [Symbol("layer"), "F.SilkS"],
            [Symbol("effects"), [Symbol("font"), [Symbol("size"), 0.8, 0.8], [Symbol("thickness"), 0.12]]],
            [Symbol("uuid"), deterministic_uuid(f"{case_id}:fp:{ref}:prop_ref")],
        ],
        [
            Symbol("property"),
            "Value",
            value,
            prop_val_at,
            [Symbol("layer"), "F.Fab"],
            [Symbol("effects"), [Symbol("font"), [Symbol("size"), 0.8, 0.8], [Symbol("thickness"), 0.12]]],
            [Symbol("hide"), Symbol("yes")],
            [Symbol("uuid"), deterministic_uuid(f"{case_id}:fp:{ref}:prop_val")],
        ],
        [Symbol("attr"), Symbol("smd")],
    ]

    # F.SilkS outline with chamfered pin-1 corner (-silk_hx, -silk_hy)
    chamfer = 0.55
    silk_segs = [
        ((-silk_hx, silk_hy), (-silk_hx, -silk_hy + chamfer)),
        ((-silk_hx + chamfer, -silk_hy), (silk_hx, -silk_hy)),
        ((silk_hx, -silk_hy), (silk_hx, silk_hy)),
        ((silk_hx, silk_hy), (-silk_hx, silk_hy)),
        ((-silk_hx, -silk_hy + chamfer), (-silk_hx + chamfer, -silk_hy)),
    ]
    for k, ((x0, y0), (x1, y1)) in enumerate(silk_segs):
        fp.append(
            [
                Symbol("fp_line"),
                [Symbol("start"), _fmt_num(x0), _fmt_num(y0)],
                [Symbol("end"), _fmt_num(x1), _fmt_num(y1)],
                [Symbol("stroke"), [Symbol("width"), 0.12], [Symbol("type"), Symbol("solid")]],
                [Symbol("layer"), "F.SilkS"],
                [Symbol("uuid"), deterministic_uuid(f"{case_id}:fp:{ref}:silk:{k}")],
            ]
        )

    # F.CrtYd rectangle
    fp.append(
        [
            Symbol("fp_rect"),
            [Symbol("start"), _fmt_num(-crt_hx), _fmt_num(-crt_hy)],
            [Symbol("end"), _fmt_num(crt_hx), _fmt_num(crt_hy)],
            [Symbol("stroke"), [Symbol("width"), 0.05], [Symbol("type"), Symbol("solid")]],
            [Symbol("fill"), Symbol("no")],
            [Symbol("layer"), "F.CrtYd"],
            [Symbol("uuid"), deterministic_uuid(f"{case_id}:fp:{ref}:crtyd")],
        ]
    )

    # F.Fab package body outline with chamfered pin-1 corner
    fab_segs = [
        ((-body_hx, body_hy), (-body_hx, -body_hy + 0.50)),
        ((-body_hx, -body_hy + 0.50), (-body_hx + 0.50, -body_hy)),
        ((-body_hx + 0.50, -body_hy), (body_hx, -body_hy)),
        ((body_hx, -body_hy), (body_hx, body_hy)),
        ((body_hx, body_hy), (-body_hx, body_hy)),
    ]
    for k, ((x0, y0), (x1, y1)) in enumerate(fab_segs):
        fp.append(
            [
                Symbol("fp_line"),
                [Symbol("start"), _fmt_num(x0), _fmt_num(y0)],
                [Symbol("end"), _fmt_num(x1), _fmt_num(y1)],
                [Symbol("stroke"), [Symbol("width"), 0.10], [Symbol("type"), Symbol("solid")]],
                [Symbol("layer"), "F.Fab"],
                [Symbol("uuid"), deterministic_uuid(f"{case_id}:fp:{ref}:fab:{k}")],
            ]
        )

    fp.append(
        [
            Symbol("fp_text"),
            Symbol("user"),
            "${REFERENCE}",
            [Symbol("at"), 0, 0, rot_clean],
            [Symbol("layer"), "F.Fab"],
            [Symbol("effects"), [Symbol("font"), [Symbol("size"), 0.7, 0.7], [Symbol("thickness"), 0.10]]],
            [Symbol("uuid"), deterministic_uuid(f"{case_id}:fp:{ref}:fab_ref")],
        ]
    )

    # 0.80mm-pitch circular 0.40mm SMD BGA pads; unused mechanical balls assigned to (net 0 "")
    for r in range(num_rows):
        row_ch = _ROW_LETTERS[r]
        ly = round((r - 0.5 * (num_rows - 1)) * pitch_mm, 4)
        for c in range(num_cols):
            pad_name = f"{row_ch}{c + 1}"
            lx = round((c - 0.5 * (num_cols - 1)) * pitch_mm, 4)
            nname = ball_to_net.get((r, c), "")
            nid = int(net_name_to_id[nname]) if nname else 0
            pad_at: SexpList = [Symbol("at"), _fmt_num(lx), _fmt_num(ly)]
            if rot_clean != 0:
                pad_at.append(rot_clean)
            fp.append(
                [
                    Symbol("pad"),
                    pad_name,
                    Symbol("smd"),
                    Symbol("circle"),
                    pad_at,
                    [Symbol("size"), _fmt_num(pad_diam_mm), _fmt_num(pad_diam_mm)],
                    [Symbol("property"), Symbol("pad_prop_bga")],
                    [Symbol("layers"), "F.Cu", "F.Mask", "F.Paste"],
                    [Symbol("net"), nid, nname],
                    [Symbol("uuid"), deterministic_uuid(f"{case_id}:fp:{ref}:pad:{pad_name}")],
                ]
            )

    return fp


def _build_layers_sexp(num_copper_layers: int) -> SexpList:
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


def _build_stackup_sexp(target_stackup: str) -> SexpList:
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

    if target_stackup == "JLC02161H-2L":
        body: List[SexpList] = [
            _cu_layer_sexp("F.Cu", 0.035),
            _diel_layer_sexp(1, "core", 1.5100, 4.50),
            _cu_layer_sexp("B.Cu", 0.035),
        ]
    elif target_stackup == "JLC04161H-3313":
        body = [
            _cu_layer_sexp("F.Cu", 0.035),
            _diel_layer_sexp(1, "prepreg", 0.0994, 4.05),
            _cu_layer_sexp("In1.Cu", 0.0152),
            _diel_layer_sexp(2, "core", 1.2650, 4.60),
            _cu_layer_sexp("In2.Cu", 0.0152),
            _diel_layer_sexp(3, "prepreg", 0.0994, 4.05),
            _cu_layer_sexp("B.Cu", 0.035),
        ]
    elif target_stackup == "JLC04161H-7628":
        body = [
            _cu_layer_sexp("F.Cu", 0.035),
            _diel_layer_sexp(1, "prepreg", 0.2104, 4.40),
            _cu_layer_sexp("In1.Cu", 0.0152),
            _diel_layer_sexp(2, "core", 1.0650, 4.60),
            _cu_layer_sexp("In2.Cu", 0.0152),
            _diel_layer_sexp(3, "prepreg", 0.2104, 4.40),
            _cu_layer_sexp("B.Cu", 0.035),
        ]
    elif target_stackup == "JLC06161H-3313":
        body = [
            _cu_layer_sexp("F.Cu", 0.035),
            _diel_layer_sexp(1, "prepreg", 0.0994, 4.05),
            _cu_layer_sexp("In1.Cu", 0.0152),
            _diel_layer_sexp(2, "core", 0.1800, 4.40),
            _cu_layer_sexp("In2.Cu", 0.0152),
            _diel_layer_sexp(3, "prepreg", 0.8904, 4.40),
            _cu_layer_sexp("In3.Cu", 0.0152),
            _diel_layer_sexp(4, "core", 0.1800, 4.40),
            _cu_layer_sexp("In4.Cu", 0.0152),
            _diel_layer_sexp(5, "prepreg", 0.0994, 4.05),
            _cu_layer_sexp("B.Cu", 0.035),
        ]
    elif target_stackup == "JLC08161H-3313":
        body = [
            _cu_layer_sexp("F.Cu", 0.035),
            _diel_layer_sexp(1, "prepreg", 0.0994, 4.05),
            _cu_layer_sexp("In1.Cu", 0.0152),
            _diel_layer_sexp(2, "core", 0.1700, 4.40),
            _cu_layer_sexp("In2.Cu", 0.0152),
            _diel_layer_sexp(3, "prepreg", 0.3600, 4.40),
            _cu_layer_sexp("In3.Cu", 0.0152),
            _diel_layer_sexp(4, "core", 0.1700, 4.40),
            _cu_layer_sexp("In4.Cu", 0.0152),
            _diel_layer_sexp(5, "prepreg", 0.2196, 4.40),
            _cu_layer_sexp("In5.Cu", 0.0152),
            _diel_layer_sexp(6, "core", 0.2196, 4.40),
            _cu_layer_sexp("In6.Cu", 0.0152),
            _diel_layer_sexp(7, "prepreg", 0.0994, 4.05),
            _cu_layer_sexp("B.Cu", 0.035),
        ]
    else:
        raise ValueError(f"Unsupported target_stackup={target_stackup!r}")

    return [Symbol("stackup"), *head, *body, *tail]


@dataclass(frozen=True)
class _Bus2LBlueprint:
    case_id: str
    tier: str
    orientation_tag: str
    net_count: int
    board_w_mm: float
    board_h_mm: float
    src_pos: Tuple[float, float]
    src_rot_deg: float
    dst_pos: Tuple[float, float]
    dst_rot_deg: float
    pin_mode: str  # "aligned" | "reversed" | "random"
    seed: int
    notes: str


_BUS2L_BLUEPRINTS: Tuple[_Bus2LBlueprint, ...] = (
    # Group 1: Same orientation (0 deg, 0 inversions, 4 cases)
    _Bus2LBlueprint(
        case_id="bus2l_same_0deg_11n_relaxed",
        tier="T1_2l_same",
        orientation_tag="same_0deg",
        net_count=11,
        board_w_mm=22.0,
        board_h_mm=24.0,
        src_pos=(11.0, 18.8),
        src_rot_deg=0.0,
        dst_pos=(11.0, 5.2),
        dst_rot_deg=0.0,
        pin_mode="aligned",
        seed=11,
        notes="2L BYTE0 (11 nets) 0-deg aligned mini-BGA 4x6 bus with relaxed 9.5 mm courtyard channel.",
    ),
    _Bus2LBlueprint(
        case_id="bus2l_same_0deg_11n_compact",
        tier="T1_2l_same",
        orientation_tag="same_0deg",
        net_count=11,
        board_w_mm=15.0,
        board_h_mm=16.0,
        src_pos=(7.6, 12.0),
        src_rot_deg=0.0,
        dst_pos=(7.6, 4.0),
        dst_rot_deg=0.0,
        pin_mode="aligned",
        seed=12,
        notes="2L BYTE0 (11 nets) 0-deg aligned mini-BGA 4x6 bus with compact 3.9 mm courtyard channel.",
    ),
    _Bus2LBlueprint(
        case_id="bus2l_same_0deg_16n",
        tier="T1_2l_same",
        orientation_tag="same_0deg",
        net_count=16,
        board_w_mm=19.0,
        board_h_mm=20.0,
        src_pos=(9.6, 15.2),
        src_rot_deg=0.0,
        dst_pos=(9.6, 4.8),
        dst_rot_deg=0.0,
        pin_mode="aligned",
        seed=13,
        notes="2L DQ0..15 (16 nets) 0-deg aligned mini-BGA 4x8 bus with 0 Kendall-tau inversions.",
    ),
    _Bus2LBlueprint(
        case_id="bus2l_same_0deg_22n_dualbyte",
        tier="T1_2l_same",
        orientation_tag="same_0deg",
        net_count=22,
        board_w_mm=24.0,
        board_h_mm=22.0,
        src_pos=(12.0, 16.8),
        src_rot_deg=0.0,
        dst_pos=(12.0, 5.2),
        dst_rot_deg=0.0,
        pin_mode="aligned",
        seed=14,
        notes="2L BYTE0+BYTE1 (22 nets) 0-deg aligned dual-byte mini-BGA 4x12 bus.",
    ),
    # Group 2: 90-degree orthogonal L-turn (90 / 270 deg, 4 cases)
    _Bus2LBlueprint(
        case_id="bus2l_rot90_ccw_11n",
        tier="T2_2l_ortho90",
        orientation_tag="rot90_ccw",
        net_count=11,
        board_w_mm=22.0,
        board_h_mm=22.0,
        src_pos=(15.2, 17.2),
        src_rot_deg=0.0,
        dst_pos=(4.8, 7.6),
        dst_rot_deg=90.0,
        pin_mode="aligned",
        seed=21,
        notes="2L BYTE0 (11 nets) 90-deg CCW orthogonal L-turn (U_SRC SE -> U_DST NW).",
    ),
    _Bus2LBlueprint(
        case_id="bus2l_rot90_cw_11n_compact",
        tier="T2_2l_ortho90",
        orientation_tag="rot90_cw",
        net_count=11,
        board_w_mm=18.0,
        board_h_mm=18.0,
        src_pos=(5.6, 13.6),
        src_rot_deg=0.0,
        dst_pos=(13.6, 6.4),
        dst_rot_deg=270.0,
        pin_mode="aligned",
        seed=22,
        notes="2L BYTE0 (11 nets) compact 90-deg CW (270-deg) orthogonal L-turn (U_SRC SW -> U_DST NE).",
    ),
    _Bus2LBlueprint(
        case_id="bus2l_rot90_ccw_16n",
        tier="T2_2l_ortho90",
        orientation_tag="rot90_ccw",
        net_count=16,
        board_w_mm=24.0,
        board_h_mm=24.0,
        src_pos=(16.4, 19.2),
        src_rot_deg=0.0,
        dst_pos=(4.8, 8.8),
        dst_rot_deg=90.0,
        pin_mode="aligned",
        seed=23,
        notes="2L DQ0..15 (16 nets) 90-deg CCW orthogonal L-turn mini-BGA 4x8 bus.",
    ),
    _Bus2LBlueprint(
        case_id="bus2l_rot90_ccw_22n_dualbyte",
        tier="T2_2l_ortho90",
        orientation_tag="rot90_ccw",
        net_count=22,
        board_w_mm=28.0,
        board_h_mm=28.0,
        src_pos=(19.2, 22.8),
        src_rot_deg=0.0,
        dst_pos=(5.2, 10.4),
        dst_rot_deg=90.0,
        pin_mode="aligned",
        seed=24,
        notes="2L BYTE0+BYTE1 (22 nets) 90-deg CCW orthogonal L-turn dual-byte mini-BGA 4x12 bus.",
    ),
    # Group 3: Reversed / mirrored order (max inversions, 4 cases)
    _Bus2LBlueprint(
        case_id="bus2l_reversed_11n",
        tier="T3_2l_reversed",
        orientation_tag="reversed_0deg",
        net_count=11,
        board_w_mm=20.0,
        board_h_mm=22.0,
        src_pos=(10.0, 17.2),
        src_rot_deg=0.0,
        dst_pos=(10.0, 4.8),
        dst_rot_deg=0.0,
        pin_mode="reversed",
        seed=31,
        notes="2L BYTE0 (11 nets) mirrored byte pinout with adjacent DQS0_P/N balls forcing F.Cu/B.Cu crossover.",
    ),
    _Bus2LBlueprint(
        case_id="bus2l_reversed_11n_vertical",
        tier="T3_2l_reversed",
        orientation_tag="reversed_vertical",
        net_count=11,
        board_w_mm=22.0,
        board_h_mm=20.0,
        src_pos=(4.8, 10.0),
        src_rot_deg=270.0,
        dst_pos=(17.2, 10.0),
        dst_rot_deg=270.0,
        pin_mode="reversed",
        seed=32,
        notes="2L BYTE0 (11 nets) West-to-East horizontal flow with vertical reversed pin columns and adjacent DQS0_P/N.",
    ),
    _Bus2LBlueprint(
        case_id="bus2l_reversed_16n",
        tier="T3_2l_reversed",
        orientation_tag="reversed_0deg",
        net_count=16,
        board_w_mm=22.0,
        board_h_mm=24.0,
        src_pos=(11.2, 18.8),
        src_rot_deg=0.0,
        dst_pos=(11.2, 5.2),
        dst_rot_deg=0.0,
        pin_mode="reversed",
        seed=33,
        notes="2L DQ0..15 (16 nets) full mirrored pin reversal (100% Kendall-tau bus inversion).",
    ),
    _Bus2LBlueprint(
        case_id="bus2l_reversed_22n_dualbyte",
        tier="T3_2l_reversed",
        orientation_tag="reversed_0deg",
        net_count=22,
        board_w_mm=26.0,
        board_h_mm=26.0,
        src_pos=(13.0, 20.4),
        src_rot_deg=0.0,
        dst_pos=(13.0, 5.6),
        dst_rot_deg=0.0,
        pin_mode="reversed",
        seed=34,
        notes="2L BYTE0+BYTE1 (22 nets) full dual-byte mirror swap (BYTE0<->BYTE1 crossover, adjacent DQS0/1_P/N).",
    ),
    # Group 4: Randomized pin permutations & poses (4 cases)
    _Bus2LBlueprint(
        case_id="bus2l_random_s101_11n",
        tier="T4_2l_random",
        orientation_tag="random_offset_0deg",
        net_count=11,
        board_w_mm=22.0,
        board_h_mm=22.0,
        src_pos=(8.4, 17.2),
        src_rot_deg=0.0,
        dst_pos=(13.6, 4.8),
        dst_rot_deg=0.0,
        pin_mode="random",
        seed=101,
        notes="2L BYTE0 (11 nets) seed=101 randomized pin permutation with diagonal X-offset pose.",
    ),
    _Bus2LBlueprint(
        case_id="bus2l_random_s202_16n",
        tier="T4_2l_random",
        orientation_tag="random_offset_0deg",
        net_count=16,
        board_w_mm=24.0,
        board_h_mm=24.0,
        src_pos=(14.4, 18.8),
        src_rot_deg=0.0,
        dst_pos=(9.6, 5.2),
        dst_rot_deg=0.0,
        pin_mode="random",
        seed=202,
        notes="2L DQ0..15 (16 nets) seed=202 dual-end randomized pin permutation with diagonal offset.",
    ),
    _Bus2LBlueprint(
        case_id="bus2l_random_s303_16n_rot90",
        tier="T4_2l_random",
        orientation_tag="random_rot90_ccw",
        net_count=16,
        board_w_mm=25.0,
        board_h_mm=25.0,
        src_pos=(16.8, 19.6),
        src_rot_deg=0.0,
        dst_pos=(5.2, 9.2),
        dst_rot_deg=90.0,
        pin_mode="random",
        seed=303,
        notes="2L DQ0..15 (16 nets) seed=303 dual-end randomized pin permutation + 90-deg orthogonal pose.",
    ),
    _Bus2LBlueprint(
        case_id="bus2l_random_s404_22n_dualbyte",
        tier="T4_2l_random",
        orientation_tag="random_offset_0deg",
        net_count=22,
        board_w_mm=28.0,
        board_h_mm=26.0,
        src_pos=(12.0, 20.4),
        src_rot_deg=0.0,
        dst_pos=(16.0, 5.6),
        dst_rot_deg=0.0,
        pin_mode="random",
        seed=404,
        notes="2L BYTE0+BYTE1 (22 nets) seed=404 interleaved dual-byte random permutation with adjacent DQS0/1_P/N.",
    ),
)


def _generate_single_bus2l_pcb(
    bp: _Bus2LBlueprint,
    output_pcb: Path,
) -> Path:
    """Write one 2-layer `JLC02161H-2L` `.kicad_pcb` and `.kicad_pro` pair from `bp`."""
    net_names = _canonical_bus2l_net_names(bp.net_count)
    net_name_to_id: Dict[str, int] = {"": 0}
    for idx, nname in enumerate(net_names, start=1):
        net_name_to_id[nname] = idx

    if bp.pin_mode == "aligned":
        num_rows, num_cols, src_map = _default_src_ball_map(bp.net_count)
        dst_map = _aligned_dst_ball_map(num_rows, src_map)
    elif bp.pin_mode == "reversed":
        num_rows, num_cols, src_map = _default_src_ball_map(bp.net_count)
        dst_map = _reversed_dst_ball_map(bp.net_count)
    elif bp.pin_mode == "random":
        num_rows, num_cols, src_map, dst_map = _randomized_ball_maps(bp.net_count, bp.seed)
    else:
        raise ValueError(f"Unknown pin_mode={bp.pin_mode!r}")

    ast: SexpList = [
        Symbol("kicad_pcb"),
        [Symbol("version"), 20241229],
        [Symbol("generator"), "ddr_router_rl_testcase_generator"],
        [Symbol("generator_version"), "1.0"],
        [Symbol("general"), [Symbol("thickness"), 1.6]],
        [Symbol("paper"), "A4"],
        _build_layers_sexp(2),
        [
            Symbol("setup"),
            _build_stackup_sexp("JLC02161H-2L"),
            [Symbol("pad_to_mask_clearance"), 0.05],
        ],
        [Symbol("net"), 0, ""],
    ]
    for nname in net_names:
        ast.append([Symbol("net"), net_name_to_id[nname], nname])

    ast.append(
        [
            Symbol("gr_rect"),
            [Symbol("start"), 0, 0],
            [Symbol("end"), _fmt_num(bp.board_w_mm), _fmt_num(bp.board_h_mm)],
            [Symbol("stroke"), [Symbol("width"), 0.15], [Symbol("type"), Symbol("default")]],
            [Symbol("fill"), Symbol("none")],
            [Symbol("layer"), "Edge.Cuts"],
            [Symbol("uuid"), deterministic_uuid(f"{bp.case_id}:edge_cuts")],
        ]
    )

    ast.append(
        _build_mini_bga_footprint_sexp(
            case_id=bp.case_id,
            ref="U_SRC",
            value="BUS_SRC_CTRL_BGA",
            pos_xy=bp.src_pos,
            rot_deg=bp.src_rot_deg,
            num_rows=num_rows,
            num_cols=num_cols,
            ball_to_net=src_map,
            net_name_to_id=net_name_to_id,
        )
    )
    ast.append(
        _build_mini_bga_footprint_sexp(
            case_id=bp.case_id,
            ref="U_DST",
            value="BUS_DST_DRAM_BGA",
            pos_xy=bp.dst_pos,
            rot_deg=bp.dst_rot_deg,
            num_rows=num_rows,
            num_cols=num_cols,
            ball_to_net=dst_map,
            net_name_to_id=net_name_to_id,
        )
    )

    output_pcb.parent.mkdir(parents=True, exist_ok=True)
    output_pcb.write_text(dumps_sexp(ast) + "\n", encoding="utf-8")
    pro_path = output_pcb.with_suffix(".kicad_pro")
    pro_path.write_text(json.dumps(_KICAD_PRO_2L_JSON, indent=2) + "\n", encoding="utf-8")
    return output_pcb


# ---------------------------------------------------------------------------
# Part B: Lossless Multi-Stackup Upgrader (4L -> 6L / 8L) & DDR3L Subsystems
# ---------------------------------------------------------------------------


def _clear_zone_fill_cache(z_node: SexpList) -> None:
    for idx in range(len(z_node) - 1, 0, -1):
        ch = z_node[idx]
        if isinstance(ch, list) and ch and symbol_name(ch[0]) in {"filled_polygon", "fill_segments"}:
            del z_node[idx]


def _set_node_layer(node: SexpList, new_layer: str) -> None:
    lyr = find_child(node, "layer")
    if lyr is not None and len(lyr) >= 2:
        lyr[1] = new_layer
        return
    lyrs = find_child(node, "layers")
    if lyrs is not None and len(lyrs) >= 2:
        lyrs[1] = new_layer


def upgrade_pcb_stackup_layers(
    source_pcb: Union[str, Path],
    output_pcb: Union[str, Path],
    target_stackup: str,
) -> Path:
    """Losslessly upgrade a 4-layer (or 6-layer) KiCad 10 `.kicad_pcb` to `target_stackup`.

    - `"JLC06161H-3313"` (6L):
      Updates `(layers ...)` & `(setup (stackup ...))` to
      `F.Cu (sig), In1.Cu (power), In2.Cu (sig), In3.Cu (sig), In4.Cu (power), B.Cu (sig)`,
      and moves all existing `In2.Cu` power/VREF/VTT zones & support segments/arcs cleanly onto
      `In4.Cu` so `In2.Cu` and `In3.Cu` are 100% empty stripline signal layers.
    - `"JLC08161H-3313"` (8L):
      Updates `(layers ...)` & `(setup (stackup ...))` to
      `F.Cu (sig), In1.Cu (power), In2.Cu (sig), In3.Cu (sig), In4.Cu (power), In5.Cu (sig), In6.Cu (power), B.Cu (sig)`,
      moves existing `In2.Cu` (or `In4.Cu` on 6L inputs) power/VREF/VTT zones & support segments/arcs
      onto `In6.Cu`, and duplicates the solid `In1.Cu` `GND` plane onto `In4.Cu` (shielding `In3.Cu`
      from `In5.Cu`) so `In2.Cu`, `In3.Cu`, and `In5.Cu` are 100% empty stripline signal layers.
    """
    if target_stackup not in STACKUP_LAYER_COUNTS:
        raise ValueError(f"Unsupported target_stackup={target_stackup!r}")

    src_path = Path(source_pcb).resolve()
    dst_path = Path(output_pcb).resolve()
    if not src_path.is_file():
        raise FileNotFoundError(f"Source PCB not found: {src_path}")

    ast = copy.deepcopy(loads_sexp(src_path.read_text(encoding="utf-8")))
    if not ast or symbol_name(ast[0]) != "kicad_pcb":
        raise ValueError(f"Invalid KiCad PCB S-expression: {src_path}")

    num_cu, _num_sig, _num_pln = STACKUP_LAYER_COUNTS[target_stackup]

    # Detect current lower power-plane layer before rewriting (In2.Cu on 4L, In4.Cu on 6L)
    old_power_layers: Set[str] = set()
    old_layers_node = find_child(ast, "layers")
    if old_layers_node is not None:
        for item in old_layers_node[1:]:
            if isinstance(item, list) and len(item) >= 3:
                lname = _as_str(item[1])
                ltype = _as_str(item[2])
                if ltype == "power" and lname != "In1.Cu":
                    old_power_layers.add(lname)
    if not old_power_layers:
        old_power_layers = {"In2.Cu"}

    # 1. Replace (layers ...) and (setup (stackup ...))
    new_layers_node = _build_layers_sexp(num_cu)
    if old_layers_node is not None:
        ast[ast.index(old_layers_node)] = new_layers_node
    else:
        ast.insert(4, new_layers_node)

    setup_node = find_child(ast, "setup")
    new_stackup_node = _build_stackup_sexp(target_stackup)
    if setup_node is not None:
        old_stackup = find_child(setup_node, "stackup")
        if old_stackup is not None:
            setup_node[setup_node.index(old_stackup)] = new_stackup_node
        else:
            setup_node.insert(1, new_stackup_node)
    else:
        ast.insert(5, [Symbol("setup"), new_stackup_node, [Symbol("pad_to_mask_clearance"), 0.05]])

    # 2. Relocate lower power/VREF/VTT plane zones & support copper to In4.Cu (6L) or In6.Cu (8L)
    if target_stackup in {"JLC06161H-3313", "JLC08161H-3313"}:
        dst_pwr_layer = "In4.Cu" if target_stackup == "JLC06161H-3313" else "In6.Cu"
        in1_gnd_zones: List[Tuple[int, SexpList]] = []

        for idx, node in enumerate(ast):
            if not (isinstance(node, list) and node):
                continue
            tag = symbol_name(node[0])
            if tag in {"segment", "arc"}:
                lyr = find_child(node, "layer")
                if lyr is not None and len(lyr) >= 2 and _as_str(lyr[1]) in old_power_layers:
                    lyr[1] = dst_pwr_layer
            elif tag == "zone":
                _clear_zone_fill_cache(node)
                lyr = find_child(node, "layer") or find_child(node, "layers")
                lname = _as_str(lyr[1]) if lyr is not None and len(lyr) >= 2 else ""
                if lname in old_power_layers:
                    _set_node_layer(node, dst_pwr_layer)
                elif lname == "In1.Cu":
                    nn = find_child(node, "net_name")
                    nname = _as_str(nn[1]).upper() if nn and len(nn) >= 2 else ""
                    if nname == "GND" or not in1_gnd_zones:
                        in1_gnd_zones.append((idx, node))

        # On 8L, duplicate solid In1.Cu GND plane onto In4.Cu to shield In3.Cu from In5.Cu
        if target_stackup == "JLC08161H-3313":
            has_in4_zone = any(
                isinstance(n, list)
                and n
                and symbol_name(n[0]) == "zone"
                and (find_child(n, "layer") is not None)
                and len(find_child(n, "layer")) >= 2  # type: ignore[arg-type]
                and _as_str(find_child(n, "layer")[1]) == "In4.Cu"  # type: ignore[index]
                for n in ast
            )
            if not has_in4_zone and in1_gnd_zones:
                insert_after_idx, template_gnd = in1_gnd_zones[-1]
                dup_zone = copy.deepcopy(template_gnd)
                _clear_zone_fill_cache(dup_zone)
                _set_node_layer(dup_zone, "In4.Cu")
                u_node = find_child(dup_zone, "uuid")
                new_uuid = deterministic_uuid(f"upgrade_8l_in4_gnd:{dst_path.stem}")
                if u_node is not None and len(u_node) >= 2:
                    u_node[1] = new_uuid
                else:
                    dup_zone.insert(4, [Symbol("uuid"), new_uuid])
                ast.insert(insert_after_idx + 1, dup_zone)

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    dst_path.write_text(dumps_sexp(ast) + "\n", encoding="utf-8")

    src_pro = src_path.with_suffix(".kicad_pro")
    dst_pro = dst_path.with_suffix(".kicad_pro")
    if src_pro.is_file() and src_pro.resolve() != dst_pro.resolve():
        shutil.copy2(src_pro, dst_pro)
    return dst_path


def _build_1dram_subset_unrouted_pcb(
    source_zynq_pcb: Union[str, Path],
    output_pcb: Union[str, Path],
) -> Path:
    """Create a DRC-clean 1-DRAM (16-bit BYTE0..1 + ACC + CK + RST, 49 HS nets) 4L KiCad 10 PCB."""
    src_path = Path(source_zynq_pcb).resolve()
    dst_path = Path(output_pcb).resolve()
    drop_refs = {"U2", "C7", "C8", "C9", "C10", "R_ZQ1"}
    drop_net_re = re.compile(r"^(?:U2_ZQ|DDR_DQ(?:1[6-9]|2\d|3[01])|DDR_DM[23]|DDR_DQS[23]_[PN])$")

    ast = copy.deepcopy(loads_sexp(src_path.read_text(encoding="utf-8")))
    drop_net_ids: Set[int] = set()
    for node in ast[1:]:
        if isinstance(node, list) and node and symbol_name(node[0]) == "net" and len(node) >= 3:
            if drop_net_re.match(_as_str(node[2])):
                drop_net_ids.add(int(_as_float(node[1])))

    new_ast: SexpList = [ast[0]]
    for node in ast[1:]:
        if not isinstance(node, list) or not node:
            new_ast.append(node)
            continue
        tag = symbol_name(node[0])
        if tag == "net" and len(node) >= 3 and int(_as_float(node[1])) in drop_net_ids:
            continue
        if tag == "footprint":
            ref = ""
            for pr in find_all_children(node, "property"):
                if len(pr) >= 3 and _as_str(pr[1]) == "Reference":
                    ref = _as_str(pr[2])
            if ref in drop_refs:
                continue
            for pd in find_all_children(node, "pad"):
                pnet = find_child(pd, "net")
                if pnet and len(pnet) >= 2 and int(_as_float(pnet[1])) in drop_net_ids:
                    pd.remove(pnet)
            new_ast.append(node)
            continue
        if tag == "via":
            at = find_child(node, "at")
            vnet = find_child(node, "net")
            nid = int(_as_float(vnet[1])) if vnet and len(vnet) >= 2 else 0
            vx, vy = _as_float(at[1]), _as_float(at[2])
            if nid in drop_net_ids or (vx < 30.0 and vy < 30.0):
                continue
            new_ast.append(node)
            continue
        if tag == "segment":
            s = find_child(node, "start")
            e = find_child(node, "end")
            snet = find_child(node, "net")
            nid = int(_as_float(snet[1])) if snet and len(snet) >= 2 else 0
            x0, y0 = _as_float(s[1]), _as_float(s[2])
            x1, y1 = _as_float(e[1]), _as_float(e[2])
            if nid in drop_net_ids:
                continue
            if max(x0, x1) < 30.0 and max(y0, y1) <= 29.0 and min(y0, y1) < 29.0:
                continue
            new_ast.append(node)
            continue
        new_ast.append(node)

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    dst_path.write_text(dumps_sexp(new_ast) + "\n", encoding="utf-8")
    pro_src = src_path.with_suffix(".kicad_pro")
    if pro_src.is_file():
        shutil.copy2(pro_src, dst_path.with_suffix(".kicad_pro"))
    return dst_path


def _rename_ref_rot90(ref: str) -> str:
    if ref == "U1":
        return "SOC_CTRL"
    if ref == "U2":
        return "MEM_NORTH"
    if ref == "U3":
        return "MEM_SOUTH"
    if ref.startswith("R_VTT"):
        return f"RN_TERM{ref[len('R_VTT'):]}"
    if ref == "R_ZQ1":
        return "R_CAL_N"
    if ref == "R_ZQ2":
        return "R_CAL_S"
    if ref.startswith("R_VREF"):
        return f"R_DIV_REF{ref[len('R_VREF'):]}"
    if ref == "R_VRN":
        return "R_DCI_N"
    if ref == "R_VRP":
        return "R_DCI_P"
    if ref == "R_RST":
        return "R_PD_RST"
    if re.match(r"^C\d+$", ref):
        return f"C_BYP{ref[1:]}"
    return ref


def _rename_net_rot90(net_name: str) -> str:
    if not net_name:
        return net_name
    if net_name == "U2_ZQ":
        return "MEM_NORTH_ZQ"
    if net_name == "U3_ZQ":
        return "MEM_SOUTH_ZQ"
    if net_name in {"DDR_VRN", "DDR_VRP"}:
        return net_name
    if net_name.startswith("DDR_"):
        return f"/MEM/{net_name[len('DDR_'):]}"
    return net_name


def _rotate_and_rename_kicad_pcb(
    source_pcb: Union[str, Path],
    output_pcb: Union[str, Path],
    *,
    rot_deg: float = 90.0,
    shift_xy_mm: Tuple[float, float] = (0.0, 0.0),
    ref_map: Callable[[str], str] = _rename_ref_rot90,
    net_map: Callable[[str], str] = _rename_net_rot90,
) -> Path:
    """Losslessly rotate, normalize to `(0, 0)`, and rename refs/nets across a KiCad 10 PCB."""
    src_path = Path(source_pcb).resolve()
    dst_path = Path(output_pcb).resolve()
    ast = copy.deepcopy(loads_sexp(src_path.read_text(encoding="utf-8")))

    rad = math.radians(rot_deg)
    cos_t, sin_t = math.cos(rad), math.sin(rad)

    def _rot_pt(x: float, y: float) -> Tuple[float, float]:
        return (x * cos_t + y * sin_t, -x * sin_t + y * cos_t)

    edge_pts: List[Tuple[float, float]] = []
    for node in ast[1:]:
        if isinstance(node, list) and node and symbol_name(node[0]) == "gr_rect":
            lyr = find_child(node, "layer")
            if lyr and len(lyr) >= 2 and _as_str(lyr[1]) == "Edge.Cuts":
                s, e = find_child(node, "start"), find_child(node, "end")
                if s and e:
                    x0, y0 = _as_float(s[1]), _as_float(s[2])
                    x1, y1 = _as_float(e[1]), _as_float(e[2])
                    edge_pts.extend([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])

    off_x, off_y = float(shift_xy_mm[0]), float(shift_xy_mm[1])
    if edge_pts:
        rpts = [_rot_pt(px, py) for px, py in edge_pts]
        off_x -= min(p[0] for p in rpts)
        off_y -= min(p[1] for p in rpts)

    def _map_xy(x: float, y: float) -> Tuple[float, float]:
        rx, ry = _rot_pt(x, y)
        tx = round(rx + off_x, 6)
        ty = round(ry + off_y, 6)
        return (0.0 if abs(tx) < 1e-12 else tx, 0.0 if abs(ty) < 1e-12 else ty)

    def _rot_at_angle(at_node: Optional[SexpList]) -> None:
        if not at_node or len(at_node) < 3:
            return
        has_angle = len(at_node) >= 4 and isinstance(at_node[3], (int, float))
        orig = float(at_node[3]) if has_angle else 0.0
        nd = round((orig + rot_deg) % 360.0, 6)
        if abs(nd - 360.0) < 1e-6:
            nd = 0.0
        if has_angle:
            at_node[3] = nd
        elif abs(nd) > 1e-6:
            at_node.insert(3, nd)

    def _xform_pts(pts_node: Optional[SexpList]) -> None:
        if not pts_node:
            return
        for xy in pts_node[1:]:
            if isinstance(xy, list) and xy and symbol_name(xy[0]) == "xy" and len(xy) >= 3:
                xy[1], xy[2] = _map_xy(_as_float(xy[1]), _as_float(xy[2]))

    for node in ast[1:]:
        if not (isinstance(node, list) and node):
            continue
        tag = symbol_name(node[0])
        if tag == "net" and len(node) >= 3:
            old_n = _as_str(node[2])
            node[2] = net_map(old_n) if old_n else ""
        elif tag == "gr_rect":
            s, e = find_child(node, "start"), find_child(node, "end")
            if s and e:
                x0, y0 = _as_float(s[1]), _as_float(s[2])
                x1, y1 = _as_float(e[1]), _as_float(e[2])
                cs = [_map_xy(x0, y0), _map_xy(x1, y0), _map_xy(x1, y1), _map_xy(x0, y1)]
                s[1], s[2] = min(p[0] for p in cs), min(p[1] for p in cs)
                e[1], e[2] = max(p[0] for p in cs), max(p[1] for p in cs)
        elif tag in {"segment", "gr_line"}:
            for k in ("start", "end"):
                c = find_child(node, k)
                if c and len(c) >= 3:
                    c[1], c[2] = _map_xy(_as_float(c[1]), _as_float(c[2]))
        elif tag in {"arc", "gr_arc"}:
            for k in ("start", "mid", "end"):
                c = find_child(node, k)
                if c and len(c) >= 3:
                    c[1], c[2] = _map_xy(_as_float(c[1]), _as_float(c[2]))
        elif tag in {"gr_poly", "gr_curve"}:
            _xform_pts(find_child(node, "pts"))
        elif tag in {"gr_text", "gr_text_box"}:
            at = find_child(node, "at")
            if at and len(at) >= 3:
                at[1], at[2] = _map_xy(_as_float(at[1]), _as_float(at[2]))
                _rot_at_angle(at)
        elif tag == "via":
            at = find_child(node, "at")
            if at and len(at) >= 3:
                at[1], at[2] = _map_xy(_as_float(at[1]), _as_float(at[2]))
        elif tag == "zone":
            nn = find_child(node, "net_name")
            if nn and len(nn) >= 2:
                old_nn = _as_str(nn[1])
                nn[1] = net_map(old_nn) if old_nn else ""
            for sub in node[1:]:
                if isinstance(sub, list) and sub and symbol_name(sub[0]) in {"polygon", "filled_polygon"}:
                    _xform_pts(find_child(sub, "pts"))
        elif tag == "footprint":
            at = find_child(node, "at")
            if at and len(at) >= 3:
                at[1], at[2] = _map_xy(_as_float(at[1]), _as_float(at[2]))
                _rot_at_angle(at)
            for sub in node[1:]:
                if not (isinstance(sub, list) and sub):
                    continue
                stag = symbol_name(sub[0])
                if stag == "property" and len(sub) >= 3 and _as_str(sub[1]) == "Reference":
                    sub[2] = ref_map(_as_str(sub[2]))
                elif stag == "fp_text" and len(sub) >= 3 and _as_str(sub[1]) == "reference":
                    sub[2] = ref_map(_as_str(sub[2]))
                if stag in {"pad", "property", "fp_text"}:
                    _rot_at_angle(find_child(sub, "at"))
                if stag == "pad":
                    pnet = find_child(sub, "net")
                    if pnet and len(pnet) >= 3:
                        old_pn = _as_str(pnet[2])
                        pnet[2] = net_map(old_pn) if old_pn else ""

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    dst_path.write_text(dumps_sexp(ast) + "\n", encoding="utf-8")
    pro_src = src_path.with_suffix(".kicad_pro")
    if pro_src.is_file():
        shutil.copy2(pro_src, dst_path.with_suffix(".kicad_pro"))
    return dst_path


# ---------------------------------------------------------------------------
# Pre-Routing RL State Feature Extraction
# ---------------------------------------------------------------------------


def _compute_bus_inversion_and_span(board: BoardModel) -> Tuple[float, float, float]:
    """Compute `(kendall_tau_inversion_ratio, mean_pin_span_mm, orientation_angle_delta_deg)`."""
    src_ref = resolve_source_ref(board)
    dram_refs = [r for r in resolve_dram_order(board) if r in board.footprints]
    if src_ref not in board.footprints or not dram_refs:
        return (0.0, 0.0, 0.0)

    src_fp = board.footprints[src_ref]
    dram_angles = [board.footprints[r].rotation_deg for r in dram_refs]
    angle_deltas = []
    for da in dram_angles:
        diff = abs((da - src_fp.rotation_deg) % 360.0)
        if diff > 180.0:
            diff = 360.0 - diff
        angle_deltas.append(diff)
    orient_delta = float(max(angle_deltas)) if angle_deltas else 0.0

    hs_ids = sorted(board.ddr_groups.all_ddr_net_ids)
    dram_set = set(dram_refs)
    spans: List[float] = []
    paired_by_dram: Dict[str, List[Tuple[Tuple[float, float], Tuple[float, float]]]] = {
        r: [] for r in dram_refs
    }

    for nid in hs_ids:
        pads = board.get_pads_by_net(nid)
        spads = [p for p in pads if p.footprint_ref == src_ref]
        dpads = [p for p in pads if p.footprint_ref in dram_set]
        if not spads or not dpads:
            continue
        sp = spads[0]
        spans.append(float(np.mean([sp.pos.distance_to(dp.pos) for dp in dpads])))
        if len(dpads) == 1:
            dp = dpads[0]
            paired_by_dram[dp.footprint_ref].append(((sp.pos.x, sp.pos.y), (dp.pos.x, dp.pos.y)))

    mean_span = round(float(np.mean(spans)), 4) if spans else 0.0

    total_inv = 0
    total_pairs = 0
    for dref, pts in paired_by_dram.items():
        n = len(pts)
        if n < 2:
            continue
        dst_fp = board.footprints[dref]
        # Project each IC's pin cloud onto its own lateral pin-row axis oriented coherently with t_perp
        vx = dst_fp.pos.x - src_fp.pos.x
        vy = dst_fp.pos.y - src_fp.pos.y
        norm = math.hypot(vx, vy)
        t_perp = (1.0, 0.0) if norm < 1e-6 else (-vy / norm, vx / norm)

        def _pin_lateral_axis(fp_rot_deg: float) -> Tuple[float, float]:
            rad = math.radians(fp_rot_deg)
            ax, ay = math.cos(rad), -math.sin(rad)
            if ax * t_perp[0] + ay * t_perp[1] < 0.0:
                ax, ay = -ax, -ay
            return (ax, ay)

        tx_s, ty_s = _pin_lateral_axis(src_fp.rotation_deg)
        tx_d, ty_d = _pin_lateral_axis(dst_fp.rotation_deg)
        src_proj = [round(sx * tx_s + sy * ty_s, 4) for (sx, sy), _ in pts]
        dst_proj = [round(dx * tx_d + dy * ty_d, 4) for _, (dx, dy) in pts]
        inv = count_kendall_tau_inversions(src_proj, dst_proj)
        max_pairs = n * (n - 1) // 2
        total_inv += inv
        total_pairs += max_pairs

    inv_ratio = round(float(total_inv) / float(total_pairs), 4) if total_pairs > 0 else 0.0
    return (inv_ratio, mean_span, round(orient_delta, 2))


def extract_rl_state_features(
    pcb_or_board: Union[str, Path, BoardModel],
    *,
    stackup_preset: str = "JLC04161H-3313",
) -> RLStateFeatures:
    """Extract the 22-dimensional `RLStateFeatures` vector from an unrouted KiCad PCB."""
    if isinstance(pcb_or_board, BoardModel):
        board = pcb_or_board
        pcb_path = Path(board.source_path) if board.source_path else None
    else:
        pcb_path = Path(pcb_or_board)
        board = read_kicad_pcb(pcb_path)

    cu_layers = [li for name, li in board.layers.items() if name.endswith(".Cu")]
    if cu_layers:
        num_cu = len(cu_layers)
        num_sig = sum(1 for li in cu_layers if li.layer_type == "signal")
        num_pln = max(0, num_cu - num_sig)
    else:
        num_cu, num_sig, num_pln = STACKUP_LAYER_COUNTS.get(stackup_preset, (4, 2, 2))

    if board.outline is not None and not board.outline.is_empty:
        bx0, by0, bx1, by1 = board.outline.bounds
        w_mm = round(float(bx1 - bx0), 4)
        h_mm = round(float(by1 - by0), 4)
        area_mm2 = round(float(board.outline.area), 4)
    else:
        w_mm, h_mm, area_mm2 = 0.0, 0.0, 0.0
    aspect = round(w_mm / max(h_mm, 1e-6), 4) if h_mm > 0 else 1.0

    if pcb_path is not None and pcb_path.is_file():
        pd = evaluate_placement_density(pcb_path)
        pd_pct = round(float(pd.board_placement_density_pct), 4)
        ctrl_gap = round(float(pd.ctrl_to_dram_min_gap_mm), 4)
        src_ref_ic = resolve_source_ref(board)
        dram_refs_ic = [r for r in resolve_dram_order(board) if r in board.footprints]
        ic_polys = [
            board.footprints[r].courtyard
            for r in ([src_ref_ic] if src_ref_ic in board.footprints else []) + dram_refs_ic
            if board.footprints[r].courtyard is not None
        ]
        pair_gaps = [
            float(ic_polys[i].distance(ic_polys[j]))
            for i in range(len(ic_polys))
            for j in range(i + 1, len(ic_polys))
        ]
        min_ic_gap = round(min(pair_gaps), 4) if pair_gaps else max(ctrl_gap, 0.0)
    else:
        pd_pct, ctrl_gap, min_ic_gap = 0.0, 0.0, 0.0

    groups = board.ddr_groups
    hs_cnt = len(groups.all_ddr_net_ids)
    diff_cnt = len(groups.clock_pairs) + sum(
        1 for bl in groups.byte_lanes.values() if bl.dqs_pair is not None
    )
    bl_cnt = len(groups.byte_lanes)
    shared_acc_cnt = len(groups.acc_net_ids) + len(groups.reset_net_ids) + 2 * len(groups.clock_pairs)

    inv_ratio, mean_span, orient_delta = _compute_bus_inversion_and_span(board)

    se_w = STACKUP_NOMINAL_SE_WIDTH_MM.get(stackup_preset, 0.140)
    pitch_3w = round(3.0 * se_w, 4)
    min_clr = 0.090

    kappa = 0.0
    p15_free = 0.0
    if pcb_path is not None and pcb_path.is_file():
        try:
            from ..eval.channel_heatmap import analyze_board_channel_heatmap

            hm_stackup = (
                stackup_preset
                if stackup_preset in {"JLC04161H-3313", "JLC04161H-7628"}
                else "JLC04161H-3313"
            )
            hm = analyze_board_channel_heatmap(pcb_path, stackup=hm_stackup, w_se_mm=se_w)
            p15_base = float(getattr(hm, "middle_corridor_p15_free_tracks", 0.0) or 0.0)
            if p15_base <= 0.0 and getattr(hm, "ctrl_to_dram_corridor", None) is not None:
                p15_base = max(0.0, float(hm.ctrl_to_dram_corridor.p15_free_slack_mm) / max(pitch_3w, 1e-6))
            # Scale 2-signal-layer caliper free-track estimate proportionally when 6L/8L stackups aren't yet merged
            sig_scale = float(num_sig) / 2.0 if hm_stackup == "JLC04161H-3313" and num_sig > 2 else 1.0
            p15_free = round(p15_base * sig_scale, 4)
            eff_demand = max(1.0, float(hs_cnt))
            eff_cap = max(p15_free * 2.0, (min(w_mm, h_mm) * 0.65 / max(pitch_3w, 1e-6)) * float(num_sig))
            kappa = round(eff_cap / eff_demand, 4)
        except Exception:
            eff_cap = (min(w_mm, h_mm) * 0.65 / max(pitch_3w, 1e-6)) * float(num_sig)
            p15_free = round(eff_cap / max(float(num_sig), 1.0), 4)
            kappa = round(eff_cap / max(1.0, float(hs_cnt)), 4)

    return RLStateFeatures(
        num_copper_layers=int(num_cu),
        num_signal_layers=int(num_sig),
        num_plane_layers=int(num_pln),
        board_width_mm=w_mm,
        board_height_mm=h_mm,
        board_area_mm2=area_mm2,
        aspect_ratio=aspect,
        placement_density_pct=pd_pct,
        ctrl_to_dram_gap_mm=ctrl_gap,
        min_inter_ic_gap_mm=min_ic_gap,
        hs_net_count=int(hs_cnt),
        diff_pair_count=int(diff_cnt),
        byte_lane_count=int(bl_cnt),
        shared_acc_count=int(shared_acc_cnt),
        kendall_tau_inversion_ratio=inv_ratio,
        mean_pin_span_mm=mean_span,
        orientation_angle_delta_deg=orient_delta,
        pitch_3w_mm=pitch_3w,
        se_width_mm=round(se_w, 4),
        min_clearance_mm=min_clr,
        channel_capacity_ratio_kappa=kappa,
        p15_free_3w_tracks=p15_free,
    )


# ---------------------------------------------------------------------------
# Complete 26-Case RL Testcase Database Builder & DRC Verifier
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GeneratedCaseVerification:
    """Verification summary for one generated unrouted RL testcase PCB."""

    spec: RLTestcaseSpec
    drc_errors: int
    drc_warnings: int
    drc_unconnected: int
    courtyard_overlap_mm2: float
    placement_density_pct: float


def _verify_and_finalize_spec(
    *,
    pcb_path: Path,
    repo_root: Path,
    case_id: str,
    family: str,
    tier: str,
    stackup_preset: str,
    topology_mode: str,
    orientation_tag: str,
    expected_hs_nets: int,
    seed: int,
    notes: str,
    verify_drc: bool = True,
) -> GeneratedCaseVerification:
    """Verify net count, `0.0000 mm^2` courtyard overlap, and `0` KiCad 10 DRC errors."""
    pro_path = pcb_path.with_suffix(".kicad_pro")
    if not pro_path.is_file():
        raise FileNotFoundError(f"Missing companion .kicad_pro for {case_id}: {pro_path}")

    board = read_kicad_pcb(pcb_path)
    actual_hs = len(board.ddr_groups.all_ddr_net_ids)
    if actual_hs != expected_hs_nets:
        raise ValueError(
            f"Case {case_id} expected {expected_hs_nets} HS DDR nets, classified {actual_hs}"
        )

    num_cu, num_sig, _num_pln = STACKUP_LAYER_COUNTS[stackup_preset]
    board_cu_layers = [li for name, li in board.layers.items() if name.endswith(".Cu")]
    board_sig_layers = [li for li in board_cu_layers if li.layer_type == "signal"]
    if len(board_cu_layers) != num_cu or len(board_sig_layers) != num_sig:
        raise ValueError(
            f"Case {case_id} ({stackup_preset}) layer mismatch: got {len(board_cu_layers)} Cu / "
            f"{len(board_sig_layers)} sig, expected {num_cu} Cu / {num_sig} sig"
        )

    # Ensure upgraded 6L / 8L inner stripline signal layers are 100% empty of pre-existing zones/segments
    if stackup_preset == "JLC06161H-3313":
        empty_striplines = {"In2.Cu", "In3.Cu"}
    elif stackup_preset == "JLC08161H-3313":
        empty_striplines = {"In2.Cu", "In3.Cu", "In5.Cu"}
    else:
        empty_striplines = set()
    if empty_striplines:
        bad_segs = [s for s in board.segments if s.layer in empty_striplines]
        bad_zones = [z for z in board.zones if z.layer in empty_striplines]
        if bad_segs or bad_zones:
            raise ValueError(
                f"Case {case_id} ({stackup_preset}) has non-empty stripline layers {empty_striplines}: "
                f"{len(bad_segs)} segments, {len(bad_zones)} zones"
            )

    assert board.outline is not None
    bx0, by0, bx1, by1 = board.outline.bounds
    w_mm = round(float(bx1 - bx0), 4)
    h_mm = round(float(by1 - by0), 4)

    pd = evaluate_placement_density(pcb_path)
    if pd.courtyard_overlap_mm2 > 1e-4:
        raise ValueError(
            f"Case {case_id} has non-zero courtyard overlap: {pd.courtyard_overlap_mm2:.6f} mm^2"
        )

    if verify_drc:
        drc: DRCReport = run_kicad_drc(pcb_path, refill_zones=True, severity_all=True)
        if drc.error_count != 0:
            raise RuntimeError(
                f"Case {case_id} failed KiCad 10 DRC with {drc.error_count} errors: "
                f"{drc.violations[:5]}"
            )
        drc_err = drc.error_count
        drc_warn = drc.warning_count
        sink_paths = drc.unconnected_count
    else:
        drc_err = 0
        drc_warn = 0
        sink_paths = sum(max(0, len(board.get_pads_by_net(nid)) - 1) for nid in board.ddr_groups.all_ddr_net_ids)

    try:
        rel_pcb = pcb_path.resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        rel_pcb = str(pcb_path.resolve())

    spec = RLTestcaseSpec(
        case_id=case_id,
        family=family,
        tier=tier,
        stackup_preset=stackup_preset,
        num_copper_layers=num_cu,
        num_signal_layers=num_sig,
        topology_mode=topology_mode,
        orientation_tag=orientation_tag,
        expected_hs_nets=expected_hs_nets,
        expected_sink_paths=sink_paths,
        unrouted_pcb_path=rel_pcb,
        board_w_mm=w_mm,
        board_h_mm=h_mm,
        seed=seed,
        notes=notes,
    )
    return GeneratedCaseVerification(
        spec=spec,
        drc_errors=drc_err,
        drc_warnings=drc_warn,
        drc_unconnected=sink_paths,
        courtyard_overlap_mm2=round(float(pd.courtyard_overlap_mm2), 6),
        placement_density_pct=round(float(pd.board_placement_density_pct), 2),
    )


def generate_rl_testcase_database(
    db_dir: Optional[Union[str, Path]] = None,
    *,
    repo_root: Optional[Union[str, Path]] = None,
    verify_drc: bool = True,
) -> Tuple[RLTestcaseManifest, List[GeneratedCaseVerification]]:
    """Generate all 26 unrouted RL benchmark PCBs + `.kicad_pro` + `manifest.json` and verify DRC."""
    root = Path(repo_root).resolve() if repo_root is not None else _DEFAULT_REPO_ROOT.resolve()
    out_db = Path(db_dir).resolve() if db_dir is not None else (root / "benchmarks" / "rl_testcase_db").resolve()
    unrouted_dir = out_db / "unrouted"
    unrouted_dir.mkdir(parents=True, exist_ok=True)

    verifications: List[GeneratedCaseVerification] = []

    # ------------------------------------------------------------------
    # Part A: 16 Two-Layer (JLC02161H-2L) Bus-to-Bus Testcases
    # ------------------------------------------------------------------
    for bp in _BUS2L_BLUEPRINTS:
        out_pcb = unrouted_dir / f"{bp.case_id}.kicad_pcb"
        _generate_single_bus2l_pcb(bp, out_pcb)

        # Verify >= 1.5 mm Edge.Cuts margin on U_SRC and U_DST courtyards
        b_chk = read_kicad_pcb(out_pcb)
        assert b_chk.outline is not None
        ox0, oy0, ox1, oy1 = b_chk.outline.bounds
        for ref_name in ("U_SRC", "U_DST"):
            crt = b_chk.footprints[ref_name].courtyard
            assert crt is not None
            cx0, cy0, cx1, cy1 = crt.bounds
            edge_margin = min(cx0 - ox0, cy0 - oy0, ox1 - cx1, oy1 - cy1)
            if edge_margin < 1.50 - 1e-6:
                raise ValueError(
                    f"2L case {bp.case_id} {ref_name} violates >= 1.50 mm board margin: {edge_margin:.3f} mm"
                )

        verifications.append(
            _verify_and_finalize_spec(
                pcb_path=out_pcb,
                repo_root=root,
                case_id=bp.case_id,
                family="bus_2l",
                tier=bp.tier,
                stackup_preset="JLC02161H-2L",
                topology_mode="fly_by",
                orientation_tag=bp.orientation_tag,
                expected_hs_nets=bp.net_count,
                seed=bp.seed,
                notes=bp.notes,
                verify_drc=verify_drc,
            )
        )

    # ------------------------------------------------------------------
    # Part B: 10 Multi-Stackup (4L / 6L / 8L) Condensed DDR3L Subsystems
    # ------------------------------------------------------------------
    zynq_src = root / "examples" / "zynq7020_ddr3_unrouted.kicad_pcb"
    zynq_routed_ref = root / "examples" / "zynq7020_ddr3_routed_flyby.kicad_pcb"
    zynq_43x43_src = root / "examples" / "compact_zynq7020" / "zynq7020_43x43_unrouted.kicad_pcb"
    zynq_40x43_src = root / "examples" / "compact_zynq7020" / "zynq7020_40x43_unrouted.kicad_pcb"
    kintex7_src = root / "examples" / "kintex7_7k325t_4x_ddr3_unrouted.kicad_pcb"

    with tempfile.TemporaryDirectory(prefix="rl_ddr_gen_") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)

        # Intermediate 4L geometries built in temp dir (zero touch to examples/!)
        src_1dram_4l = _build_1dram_subset_unrouted_pcb(zynq_src, tmp_dir / "zynq_1dram_4l.kicad_pcb")
        src_rot90_4l = _rotate_and_rename_kicad_pcb(
            zynq_src,
            tmp_dir / "zynq_rot90_renamed_unrouted.kicad_pcb",
            rot_deg=90.0,
            shift_xy_mm=(17.3, 23.7),
        )
        ref_rot90_4l = _rotate_and_rename_kicad_pcb(
            zynq_routed_ref,
            tmp_dir / "zynq_rot90_renamed_routed.kicad_pcb",
            rot_deg=90.0,
            shift_xy_mm=(17.3, 23.7),
        )

        # 1. ddr4l_1dram_compact_flyby (4L, 49 nets, 27.0 x 44.0 = 1188.0 mm^2)
        p_4l_1dram = unrouted_dir / "ddr4l_1dram_compact_flyby.kicad_pcb"
        compact_placement_universal(src_1dram_4l, p_4l_1dram, run_drc=False)

        # 2. ddr4l_zynq_43x43_flyby (4L, 71 nets, 43.0 x 43.0 = 1849.0 mm^2)
        p_4l_zynq43 = unrouted_dir / "ddr4l_zynq_43x43_flyby.kicad_pcb"
        upgrade_pcb_stackup_layers(zynq_43x43_src, p_4l_zynq43, "JLC04161H-3313")

        # 3. ddr4l_zynq_rot90_compact_flyby (4L, 71 nets, 46.5 x 41.0 = 1906.5 mm^2)
        p_4l_rot90 = unrouted_dir / "ddr4l_zynq_rot90_compact_flyby.kicad_pcb"
        compact_placement_universal(
            src_rot90_4l,
            p_4l_rot90,
            routed_reference_pcb=ref_rot90_4l,
            run_drc=False,
        )

        # 4. ddr6l_1dram_condensed_flyby (6L, 49 nets, 26.5 x 42.0 = 1113.0 mm^2 < 1188.0 mm^2)
        tmp_6l_1dram_4l = tmp_dir / "compact_6l_1dram_base.kicad_pcb"
        compact_placement_universal(
            src_1dram_4l,
            tmp_6l_1dram_4l,
            target_dims_mm=(26.5, 42.0),
            edge_clearance_mm=0.50,
            run_drc=False,
        )
        p_6l_1dram = unrouted_dir / "ddr6l_1dram_condensed_flyby.kicad_pcb"
        upgrade_pcb_stackup_layers(tmp_6l_1dram_4l, p_6l_1dram, "JLC06161H-3313")

        # 5. ddr6l_zynq_40x43_flyby (6L, 71 nets, 40.0 x 43.0 = 1720.0 mm^2 < 1849.0 mm^2)
        p_6l_zynq40 = unrouted_dir / "ddr6l_zynq_40x43_flyby.kicad_pcb"
        upgrade_pcb_stackup_layers(zynq_40x43_src, p_6l_zynq40, "JLC06161H-3313")

        # 6. ddr6l_zynq_38x39_flyby (6L, 71 nets, 38.0 x 41.5 = 1577.0 mm^2, tightest 6L 0-overlap 0-DRC)
        tmp_6l_zynq38_4l = tmp_dir / "compact_6l_zynq38_base.kicad_pcb"
        compact_placement_universal(
            zynq_src,
            tmp_6l_zynq38_4l,
            target_dims_mm=(38.0, 41.5),
            edge_clearance_mm=0.45,
            run_drc=False,
        )
        p_6l_zynq38 = unrouted_dir / "ddr6l_zynq_38x39_flyby.kicad_pcb"
        upgrade_pcb_stackup_layers(tmp_6l_zynq38_4l, p_6l_zynq38, "JLC06161H-3313")

        # 7. ddr6l_kintex7_condensed_flyby (6L, 115 nets, 64.5 x 68.0 = 4386.0 mm^2 < 71.0x73.5 = 5218.5 mm^2)
        tmp_6l_k7_4l = tmp_dir / "compact_6l_k7_base.kicad_pcb"
        compact_placement_universal(
            kintex7_src,
            tmp_6l_k7_4l,
            target_dims_mm=(64.5, 68.0),
            edge_clearance_mm=0.45,
            run_drc=False,
        )
        p_6l_k7 = unrouted_dir / "ddr6l_kintex7_condensed_flyby.kicad_pcb"
        upgrade_pcb_stackup_layers(tmp_6l_k7_4l, p_6l_k7, "JLC06161H-3313")

        # 8. ddr8l_zynq_38x39_t_topology (8L, 71 nets, 37.5 x 41.0 = 1537.5 mm^2 < 6L 1577.0 mm^2)
        tmp_8l_zynq_ttopo_4l = tmp_dir / "compact_8l_zynq_ttopo_base.kicad_pcb"
        compact_placement_universal(
            zynq_src,
            tmp_8l_zynq_ttopo_4l,
            target_dims_mm=(37.5, 41.0),
            edge_clearance_mm=0.38,
            zone_edge_clearance_mm=0.35,
            run_drc=False,
        )
        p_8l_zynq_ttopo = unrouted_dir / "ddr8l_zynq_38x39_t_topology.kicad_pcb"
        upgrade_pcb_stackup_layers(tmp_8l_zynq_ttopo_4l, p_8l_zynq_ttopo, "JLC08161H-3313")

        # 9. ddr8l_zynq_ultra_condensed_flyby (8L, 71 nets, 37.0 x 40.5 = 1498.5 mm^2 < 6L 1577.0 mm^2)
        tmp_8l_zynq_ultra_4l = tmp_dir / "compact_8l_zynq_ultra_base.kicad_pcb"
        compact_placement_universal(
            zynq_src,
            tmp_8l_zynq_ultra_4l,
            target_dims_mm=(37.0, 40.5),
            edge_clearance_mm=0.32,
            zone_edge_clearance_mm=0.30,
            run_drc=False,
        )
        p_8l_zynq_ultra = unrouted_dir / "ddr8l_zynq_ultra_condensed_flyby.kicad_pcb"
        upgrade_pcb_stackup_layers(tmp_8l_zynq_ultra_4l, p_8l_zynq_ultra, "JLC08161H-3313")

        # 10. ddr8l_kintex7_ultra_condensed_flyby (8L, 115 nets, 60.0 x 66.5 = 3990.0 mm^2 < 6L 4386.0 mm^2)
        tmp_8l_k7_ultra_4l = tmp_dir / "compact_8l_k7_ultra_base.kicad_pcb"
        compact_placement_universal(
            kintex7_src,
            tmp_8l_k7_ultra_4l,
            target_dims_mm=(60.0, 66.5),
            edge_clearance_mm=0.45,
            run_drc=False,
        )
        p_8l_k7_ultra = unrouted_dir / "ddr8l_kintex7_ultra_condensed_flyby.kicad_pcb"
        upgrade_pcb_stackup_layers(tmp_8l_k7_ultra_4l, p_8l_k7_ultra, "JLC08161H-3313")

    multistackup_specs = [
        (
            p_4l_1dram,
            "ddr4l_1dram_compact_flyby",
            "T5_4l_compact",
            "JLC04161H-3313",
            "fly_by",
            "horizontal_0deg",
            49,
            401,
            "4L 1-DRAM (16-bit BYTE0..1 + ACC + CK + RST, 49 HS nets) universally compacted fly-by board.",
        ),
        (
            p_4l_zynq43,
            "ddr4l_zynq_43x43_flyby",
            "T5_4l_compact",
            "JLC04161H-3313",
            "fly_by",
            "horizontal_0deg",
            71,
            402,
            "4L Zynq-7020 2-DRAM (32-bit, 71 HS nets) 43x43 mm compact fly-by subsystem.",
        ),
        (
            p_4l_rot90,
            "ddr4l_zynq_rot90_compact_flyby",
            "T5_4l_compact",
            "JLC04161H-3313",
            "fly_by",
            "rot90_ccw_renamed",
            71,
            403,
            "4L 90-deg CCW rotated + renamed (SOC_CTRL/MEM_NORTH/MEM_SOUTH, /MEM/*) universally compacted fly-by subsystem.",
        ),
        (
            p_6l_1dram,
            "ddr6l_1dram_condensed_flyby",
            "T6_6l_condensed",
            "JLC06161H-3313",
            "fly_by",
            "horizontal_0deg",
            49,
            601,
            "6L (4 sig + 2 plane, In2/In3 stripline) condensed 1-DRAM 49-net fly-by subsystem (area < 4L 1-DRAM).",
        ),
        (
            p_6l_zynq40,
            "ddr6l_zynq_40x43_flyby",
            "T6_6l_condensed",
            "JLC06161H-3313",
            "fly_by",
            "horizontal_0deg",
            71,
            602,
            "6L (4 sig + 2 plane, In2/In3 stripline) 40x43 mm condensed Zynq-7020 71-net fly-by subsystem.",
        ),
        (
            p_6l_zynq38,
            "ddr6l_zynq_38x39_flyby",
            "T6_6l_condensed",
            "JLC06161H-3313",
            "fly_by",
            "horizontal_0deg",
            71,
            603,
            "6L (4 sig + 2 plane, In2/In3 stripline) 38.0x41.5 mm high-density Zynq-7020 71-net fly-by subsystem.",
        ),
        (
            p_6l_k7,
            "ddr6l_kintex7_condensed_flyby",
            "T6_6l_condensed",
            "JLC06161H-3313",
            "fly_by",
            "horizontal_0deg",
            115,
            604,
            "6L (4 sig + 2 plane, In2/In3 stripline) 64.5x68.0 mm condensed Kintex-7 4-DRAM 115-net fly-by subsystem.",
        ),
        (
            p_8l_zynq_ttopo,
            "ddr8l_zynq_38x39_t_topology",
            "T7_8l_ultra_condensed",
            "JLC08161H-3313",
            "t_topology",
            "horizontal_0deg",
            71,
            801,
            "8L (5 sig + 3 plane, In2/In3/In5 stripline, dual GND shield) 37.5x41.0 mm Zynq-7020 71-net T-topology subsystem.",
        ),
        (
            p_8l_zynq_ultra,
            "ddr8l_zynq_ultra_condensed_flyby",
            "T7_8l_ultra_condensed",
            "JLC08161H-3313",
            "fly_by",
            "horizontal_0deg",
            71,
            802,
            "8L (5 sig + 3 plane, In2/In3/In5 stripline, dual GND shield) 37.0x40.5 mm ultra-condensed Zynq-7020 71-net fly-by subsystem.",
        ),
        (
            p_8l_k7_ultra,
            "ddr8l_kintex7_ultra_condensed_flyby",
            "T7_8l_ultra_condensed",
            "JLC08161H-3313",
            "fly_by",
            "horizontal_0deg",
            115,
            803,
            "8L (5 sig + 3 plane, In2/In3/In5 stripline, dual GND shield) 60.0x66.5 mm ultra-condensed Kintex-7 4-DRAM 115-net fly-by subsystem.",
        ),
    ]

    for (
        pcb_p,
        cid,
        tier,
        st_preset,
        topo,
        otag,
        exp_nets,
        seed,
        notes,
    ) in multistackup_specs:
        verifications.append(
            _verify_and_finalize_spec(
                pcb_path=pcb_p,
                repo_root=root,
                case_id=cid,
                family="ddr3l_subsystem",
                tier=tier,
                stackup_preset=st_preset,
                topology_mode=topo,
                orientation_tag=otag,
                expected_hs_nets=exp_nets,
                seed=seed,
                notes=notes,
                verify_drc=verify_drc,
            )
        )

    # Assert strict area progression: area(8L) < area(6L) < area(4L) across 1-DRAM, Zynq-7020, and Kintex-7!
    by_id = {v.spec.case_id: v.spec for v in verifications}
    assert by_id["ddr6l_1dram_condensed_flyby"].board_area_mm2 < by_id["ddr4l_1dram_compact_flyby"].board_area_mm2

    zynq_4l_areas = [
        by_id["ddr4l_zynq_43x43_flyby"].board_area_mm2,
        by_id["ddr4l_zynq_rot90_compact_flyby"].board_area_mm2,
    ]
    zynq_6l_areas = [
        by_id["ddr6l_zynq_40x43_flyby"].board_area_mm2,
        by_id["ddr6l_zynq_38x39_flyby"].board_area_mm2,
    ]
    zynq_8l_areas = [
        by_id["ddr8l_zynq_38x39_t_topology"].board_area_mm2,
        by_id["ddr8l_zynq_ultra_condensed_flyby"].board_area_mm2,
    ]
    if not (max(zynq_8l_areas) < min(zynq_6l_areas) and max(zynq_6l_areas) < min(zynq_4l_areas)):
        raise AssertionError(
            f"Zynq area progression violated: 8L={zynq_8l_areas}, 6L={zynq_6l_areas}, 4L={zynq_4l_areas}"
        )

    k7_4l_ref_area = 71.0 * 73.5
    k7_6l_area = by_id["ddr6l_kintex7_condensed_flyby"].board_area_mm2
    k7_8l_area = by_id["ddr8l_kintex7_ultra_condensed_flyby"].board_area_mm2
    if not (k7_8l_area < k7_6l_area < k7_4l_ref_area):
        raise AssertionError(
            f"Kintex-7 area progression violated: 8L={k7_8l_area}, 6L={k7_6l_area}, 4L_ref={k7_4l_ref_area}"
        )

    # Clean up any stray KiCad .kicad_prl / .lck files before writing manifest
    cleanup_kicad_lock_and_prl_files(out_db)

    manifest = RLTestcaseManifest(cases=tuple(v.spec for v in verifications))
    manifest.save_json(out_db / "manifest.json")
    cleanup_kicad_lock_and_prl_files(out_db)

    return manifest, verifications


if __name__ == "__main__":
    mf, verifs = generate_rl_testcase_database(verify_drc=True)
    print(f"Generated & verified {mf.total_cases} RL testcases -> {DEFAULT_RL_DB_DIR / 'manifest.json'}")
    for v in verifs:
        s = v.spec
        print(
            f"  {s.case_id:38s} | {s.stackup_preset:15s} | {s.board_w_mm:5.1f}x{s.board_h_mm:5.1f} "
            f"({s.board_area_mm2:7.2f} mm2) | nets={s.expected_hs_nets:3d} | sinks={s.expected_sink_paths:3d} "
            f"| drc={v.drc_errors} | ov={v.courtyard_overlap_mm2:.4f}"
        )
