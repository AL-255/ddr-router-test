"""End-to-end verification suite for universal arbitrary-layout DDR3/DDR3L routing & analysis.

Verifies zero per-layout hyperparameter tuning across:
  1. Lossless S-expression PCB geometry & netlist transformer (`transform_and_rename_kicad_pcb`)
     with KiCad 10 CLI DRC parity (`0` errors on unrouted & routed rotated/shifted/renamed PCBs).
  2. `90 deg` CCW + `(+17.3, +23.7) mm` shift + full rename (`U1->SOC_CTRL`, `U2->MEM_NORTH`,
     `U3->MEM_SOUTH`, `R_VTT*->RN_TERM*`, `DDR_DQ*->/MEM/DQ*`, etc.).
  3. `180 deg` flipped layout (`U1` North of DRAMs).
  4. `1-DRAM` 16-bit subset layout (`49` HS DDR3L nets, `BYTE0..1` + `ACC` + `CK` + `RST`).
  5. `4-DRAM` 64-bit Kintex-7 layout (`115` HS DDR3L nets, `BYTE0..7` + `ACC` + `CK` + `RST`).

Asserts:
  - Perpendicular `3W` channel-caliper invariance (`+/-0.35 mm`, `squeeze_axis == "Y"` for
    `MEM_NORTH <-> MEM_SOUTH`, `squeeze_axis == "X"` for `SOC_CTRL <-> DRAM_ROW`), plus dark-theme
    CAD-vector perpendicular `3W` caliper PNG rendering.
  - `compact_placement_universal`: `0.0000 mm^2` courtyard overlap & `0` KiCad 10 DRC errors.
  - `synthesize_coupled_diff_backbones`: `0` 4-layer collisions, `0` non-obtuse bends,
    `|L_P - L_N| <= 0.030 mm` across all pairs and sinks.
  - End-to-end default `run_xp_pipeline(rot90_renamed_pcb, out_pcb)`: `71/71` nets routed,
    `0` conflicts, `0/0` KiCad 10 DRC (both as-saved and `--refill-zones`).
"""

from __future__ import annotations

import copy
import math
import re
import shutil
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

import numpy as np
import pytest
from PIL import Image
from sexpdata import Symbol

from ddr_router.config.schema import RouterConfig
from ddr_router.eval.channel_heatmap import (
    analyze_board_channel_heatmap,
    discover_ic_roles_and_clusters,
)
from ddr_router.eval.placement_density import evaluate_placement_density
from ddr_router.io.kicad_reader import _as_float, _as_str, read_kicad_pcb
from ddr_router.io.sexp_codec import (
    SexpList,
    dumps_sexp,
    find_all_children,
    find_child,
    loads_sexp,
    symbol_name,
)
from ddr_router.topology.base import (
    resolve_dram_order,
    resolve_net_terminals,
    resolve_source_ref,
    synthesize_topologies,
)
from ddr_router.verify.kicad_drc import find_kicad_cli, run_kicad_drc
from ddr_router.verify.renderer import render_pcb_channel_heatmap
from ddr_router.xp.diff_pair_backbone import (
    DiffBackbonePlan,
    _BackboneCollisionChecker,
    synthesize_coupled_diff_backbones,
)
from ddr_router.xp.pipeline_v2 import run_xp_pipeline
from ddr_router.xp.placement_compactor import compact_placement_universal
from ddr_router.xp.types import XPConfig, count_non_obtuse_bends

REPO_ROOT = Path(__file__).resolve().parents[1]
ZYNQ_UNROUTED_PCB = REPO_ROOT / "examples" / "zynq7020_ddr3_unrouted.kicad_pcb"
ZYNQ_ROUTED_FLYBY_PCB = REPO_ROOT / "examples" / "zynq7020_ddr3_routed_flyby.kicad_pcb"
KINTEX_UNROUTED_PCB = REPO_ROOT / "examples" / "kintex7_7k325t_4x_ddr3_unrouted.kicad_pcb"
KINTEX_ROUTED_FLYBY_PCB = REPO_ROOT / "examples" / "kintex7_7k325t_4x_ddr3_routed_flyby.kicad_pcb"


def _has_kicad_cli() -> bool:
    try:
        find_kicad_cli()
        return True
    except FileNotFoundError:
        return False


# ---------------------------------------------------------------------------
# 1. Lossless S-Expression KiCad 10 PCB Coordinate & Netlist Transformer
# ---------------------------------------------------------------------------


def rename_ref_arbitrary(ref: str) -> str:
    """Map Zynq-7020 designators to non-standard arbitrary designators (zero U1/U2/U3/R_VTT)."""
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


def rename_net_arbitrary(net_name: str) -> str:
    """Map DDR_* signal nets to hierarchical `/MEM/*` names (`DDR_DQ0 -> /MEM/DQ0`, etc.)."""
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


def _resolve_mapper(
    mapper: Optional[Union[Mapping[str, str], Callable[[str], str]]],
) -> Callable[[str], str]:
    if mapper is None:
        return lambda s: s
    if callable(mapper):
        return mapper
    return lambda s: mapper.get(s, s)


def _rotate_ydown_ccw(x: float, y: float, rot_deg: float) -> Tuple[float, float]:
    """Rotate `(x, y)` by `rot_deg` CCW in KiCad's Y-down board coordinate system."""
    rad = math.radians(rot_deg)
    cos_t = math.cos(rad)
    sin_t = math.sin(rad)
    return (x * cos_t + y * sin_t, -x * sin_t + y * cos_t)


def _extract_edge_cuts_raw_points(ast: SexpList) -> List[Tuple[float, float]]:
    pts: List[Tuple[float, float]] = []
    for node in ast[1:]:
        if not isinstance(node, list) or not node:
            continue
        tag = symbol_name(node[0])
        if tag not in {"gr_rect", "gr_poly", "gr_line", "gr_arc"}:
            continue
        lyr = find_child(node, "layer")
        if not lyr or len(lyr) < 2 or _as_str(lyr[1]) != "Edge.Cuts":
            continue
        if tag == "gr_rect":
            s = find_child(node, "start")
            e = find_child(node, "end")
            if s and e and len(s) >= 3 and len(e) >= 3:
                x0, y0 = _as_float(s[1]), _as_float(s[2])
                x1, y1 = _as_float(e[1]), _as_float(e[2])
                pts.extend([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])
        elif tag == "gr_poly":
            pnode = find_child(node, "pts")
            if pnode:
                for xy in pnode[1:]:
                    if isinstance(xy, list) and xy and symbol_name(xy[0]) == "xy" and len(xy) >= 3:
                        pts.append((_as_float(xy[1]), _as_float(xy[2])))
        elif tag in {"gr_line", "gr_arc"}:
            for sub_tag in ("start", "mid", "end"):
                c = find_child(node, sub_tag)
                if c and len(c) >= 3:
                    pts.append((_as_float(c[1]), _as_float(c[2])))
    return pts


def _rotate_at_angle_inplace(at_node: Optional[SexpList], rot_deg: float, *, always_emit: bool = False) -> None:
    """Update `(at x y [angle] [unlocked])` angle to `(orig + rot_deg) % 360`."""
    if not at_node or len(at_node) < 3:
        return
    has_angle = len(at_node) >= 4 and isinstance(at_node[3], (int, float))
    orig_deg = float(at_node[3]) if has_angle else 0.0
    new_deg = round((orig_deg + rot_deg) % 360.0, 6)
    if abs(new_deg - 360.0) < 1e-6:
        new_deg = 0.0
    if has_angle:
        at_node[3] = new_deg
    elif always_emit or abs(new_deg) > 1e-6:
        at_node.insert(3, new_deg)


def _transform_pts_node_inplace(pts_node: Optional[SexpList], map_xy: Callable[[float, float], Tuple[float, float]]) -> None:
    if not pts_node:
        return
    for xy in pts_node[1:]:
        if isinstance(xy, list) and xy and symbol_name(xy[0]) == "xy" and len(xy) >= 3:
            nx, ny = map_xy(_as_float(xy[1]), _as_float(xy[2]))
            xy[1], xy[2] = nx, ny


def transform_and_rename_kicad_pcb(
    source_pcb: Union[str, Path],
    output_pcb: Union[str, Path],
    *,
    rot_deg: float = 0.0,
    shift_xy_mm: Tuple[float, float] = (0.0, 0.0),
    normalize_outline_to_origin: bool = True,
    ref_map: Optional[Union[Mapping[str, str], Callable[[str], str]]] = None,
    net_map: Optional[Union[Mapping[str, str], Callable[[str], str]]] = None,
) -> Path:
    """Losslessly rotate, translate, and rename refs/nets across an entire KiCad 10 `.kicad_pcb`.

    Parameters
    ----------
    source_pcb, output_pcb:
        Input and output `.kicad_pcb` paths (must differ). Also copies companion `.kicad_pro`.
    rot_deg:
        CCW board rotation in degrees in KiCad's Y-down frame. Updates both footprint AND child
        `pad` / `property` / `fp_text` `(at ... angle)` fields by `(orig + rot_deg) % 360`
        (matching KiCad `.kicad_pcb` world-angle pad semantics).
    shift_xy_mm:
        Translation `(dx_mm, dy_mm)` applied after rotation (and after normalizing the rotated
        `Edge.Cuts` min-corner to `(0, 0)` when `normalize_outline_to_origin=True`).
    ref_map, net_map:
        Dict or callable mapping footprint references and net names 1-to-1.
    """
    src_path = Path(source_pcb).resolve()
    dst_path = Path(output_pcb).resolve()
    if src_path == dst_path:
        raise ValueError("Refusing to overwrite source_pcb in place")

    map_ref = _resolve_mapper(ref_map)
    map_net = _resolve_mapper(net_map)

    ast = copy.deepcopy(loads_sexp(src_path.read_text(encoding="utf-8")))
    if not ast or symbol_name(ast[0]) != "kicad_pcb":
        raise ValueError(f"Invalid KiCad PCB S-expression: {src_path}")

    off_x, off_y = float(shift_xy_mm[0]), float(shift_xy_mm[1])
    if normalize_outline_to_origin:
        edge_pts = _extract_edge_cuts_raw_points(ast)
        if edge_pts:
            rot_pts = [_rotate_ydown_ccw(px, py, rot_deg) for px, py in edge_pts]
            min_rx = min(p[0] for p in rot_pts)
            min_ry = min(p[1] for p in rot_pts)
            off_x -= min_rx
            off_y -= min_ry

    def map_xy(x: float, y: float) -> Tuple[float, float]:
        rx, ry = _rotate_ydown_ccw(x, y, rot_deg)
        tx = round(rx + off_x, 6)
        ty = round(ry + off_y, 6)
        return (0.0 if abs(tx) < 1e-12 else tx, 0.0 if abs(ty) < 1e-12 else ty)

    is_ortho_rot = abs((rot_deg % 90.0)) < 1e-6 or abs((rot_deg % 90.0) - 90.0) < 1e-6
    seen_nets: Dict[str, int] = {}
    seen_refs: Set[str] = set()

    for idx in range(1, len(ast)):
        node = ast[idx]
        if not isinstance(node, list) or not node:
            continue
        tag = symbol_name(node[0])

        if tag == "net" and len(node) >= 3:
            nid = int(_as_float(node[1]))
            old_name = _as_str(node[2])
            new_name = map_net(old_name) if old_name else ""
            if new_name and new_name in seen_nets and seen_nets[new_name] != nid:
                raise ValueError(f"Net rename collision on {new_name!r}: ids {seen_nets[new_name]} vs {nid}")
            if new_name:
                seen_nets[new_name] = nid
            node[2] = new_name

        elif tag == "gr_rect":
            s = find_child(node, "start")
            e = find_child(node, "end")
            if s and e and len(s) >= 3 and len(e) >= 3:
                x0, y0 = _as_float(s[1]), _as_float(s[2])
                x1, y1 = _as_float(e[1]), _as_float(e[2])
                corners = [map_xy(x0, y0), map_xy(x1, y0), map_xy(x1, y1), map_xy(x0, y1)]
                if is_ortho_rot:
                    s[1] = min(p[0] for p in corners)
                    s[2] = min(p[1] for p in corners)
                    e[1] = max(p[0] for p in corners)
                    e[2] = max(p[1] for p in corners)
                else:
                    pts_list: SexpList = [Symbol("pts")] + [[Symbol("xy"), cx, cy] for cx, cy in corners]
                    rest = [
                        ch
                        for ch in node[1:]
                        if not (isinstance(ch, list) and ch and symbol_name(ch[0]) in {"start", "end"})
                    ]
                    ast[idx] = [Symbol("gr_poly"), pts_list] + rest

        elif tag in {"segment", "gr_line"}:
            for key in ("start", "end"):
                c = find_child(node, key)
                if c and len(c) >= 3:
                    c[1], c[2] = map_xy(_as_float(c[1]), _as_float(c[2]))

        elif tag in {"arc", "gr_arc"}:
            for key in ("start", "mid", "end"):
                c = find_child(node, key)
                if c and len(c) >= 3:
                    c[1], c[2] = map_xy(_as_float(c[1]), _as_float(c[2]))

        elif tag == "gr_circle":
            for key in ("center", "end"):
                c = find_child(node, key)
                if c and len(c) >= 3:
                    c[1], c[2] = map_xy(_as_float(c[1]), _as_float(c[2]))

        elif tag in {"gr_poly", "gr_curve"}:
            _transform_pts_node_inplace(find_child(node, "pts"), map_xy)

        elif tag in {"gr_text", "gr_text_box"}:
            at = find_child(node, "at")
            if at and len(at) >= 3:
                at[1], at[2] = map_xy(_as_float(at[1]), _as_float(at[2]))
                _rotate_at_angle_inplace(at, rot_deg)

        elif tag == "via":
            at = find_child(node, "at")
            if at and len(at) >= 3:
                at[1], at[2] = map_xy(_as_float(at[1]), _as_float(at[2]))

        elif tag == "zone":
            nn = find_child(node, "net_name")
            if nn and len(nn) >= 2:
                old_nn = _as_str(nn[1])
                nn[1] = map_net(old_nn) if old_nn else ""
            for sub in node[1:]:
                if isinstance(sub, list) and sub and symbol_name(sub[0]) in {"polygon", "filled_polygon"}:
                    _transform_pts_node_inplace(find_child(sub, "pts"), map_xy)
                elif isinstance(sub, list) and sub and symbol_name(sub[0]) == "fill_segments":
                    for seg_item in sub[1:]:
                        if isinstance(seg_item, list) and seg_item and symbol_name(seg_item[0]) == "pts":
                            _transform_pts_node_inplace(seg_item, map_xy)

        elif tag == "footprint":
            at = find_child(node, "at")
            if at and len(at) >= 3:
                at[1], at[2] = map_xy(_as_float(at[1]), _as_float(at[2]))
                _rotate_at_angle_inplace(at, rot_deg)

            new_fp_ref: Optional[str] = None
            for sub in node[1:]:
                if not isinstance(sub, list) or not sub:
                    continue
                stag = symbol_name(sub[0])
                if stag == "property" and len(sub) >= 3 and _as_str(sub[1]) == "Reference":
                    mapped_ref = map_ref(_as_str(sub[2]))
                    sub[2] = mapped_ref
                    new_fp_ref = mapped_ref
                elif stag == "fp_text" and len(sub) >= 3 and _as_str(sub[1]) == "reference":
                    mapped_ref = map_ref(_as_str(sub[2]))
                    sub[2] = mapped_ref
                    if new_fp_ref is None:
                        new_fp_ref = mapped_ref

                if stag in {"pad", "property", "fp_text"}:
                    _rotate_at_angle_inplace(find_child(sub, "at"), rot_deg)

                if stag == "pad":
                    pnet = find_child(sub, "net")
                    if pnet and len(pnet) >= 3:
                        old_pnet = _as_str(pnet[2])
                        pnet[2] = map_net(old_pnet) if old_pnet else ""

            if new_fp_ref:
                if new_fp_ref in seen_refs:
                    raise ValueError(f"Footprint reference rename collision on {new_fp_ref!r}")
                seen_refs.add(new_fp_ref)

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    dst_path.write_text(dumps_sexp(ast) + "\n", encoding="utf-8")
    pro_src = src_path.with_suffix(".kicad_pro")
    if pro_src.is_file():
        shutil.copy2(pro_src, dst_path.with_suffix(".kicad_pro"))
    return dst_path


def build_1dram_subset_pcb(
    source_pcb: Union[str, Path],
    output_pcb: Union[str, Path],
) -> Path:
    """Build a DRC-clean 1-DRAM (16-bit BYTE0..1 + ACC + CK + RST, 49 HS nets) KiCad 10 PCB."""
    src_path = Path(source_pcb).resolve()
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
            # Prune U2 local VREF_DDR / ZQ branches while keeping (25.8,45.8)->(25.8,29)->(48.8,29) trunk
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


# ---------------------------------------------------------------------------
# Shared Module-Scoped Transformed Board Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def arbitrary_layout_pcbs(tmp_path_factory: pytest.TempPathFactory) -> Dict[str, Path]:
    base_dir = tmp_path_factory.mktemp("universal_layouts")
    rot90_unrouted = transform_and_rename_kicad_pcb(
        ZYNQ_UNROUTED_PCB,
        base_dir / "zynq_rot90_shifted_renamed_unrouted.kicad_pcb",
        rot_deg=90.0,
        shift_xy_mm=(17.3, 23.7),
        ref_map=rename_ref_arbitrary,
        net_map=rename_net_arbitrary,
    )
    rot90_routed = transform_and_rename_kicad_pcb(
        ZYNQ_ROUTED_FLYBY_PCB,
        base_dir / "zynq_rot90_shifted_renamed_routed_flyby.kicad_pcb",
        rot_deg=90.0,
        shift_xy_mm=(17.3, 23.7),
        ref_map=rename_ref_arbitrary,
        net_map=rename_net_arbitrary,
    )
    rot180_unrouted = transform_and_rename_kicad_pcb(
        ZYNQ_UNROUTED_PCB,
        base_dir / "zynq_rot180_flipped_unrouted.kicad_pcb",
        rot_deg=180.0,
        shift_xy_mm=(9.5, 12.5),
    )
    rot180_routed = transform_and_rename_kicad_pcb(
        ZYNQ_ROUTED_FLYBY_PCB,
        base_dir / "zynq_rot180_flipped_routed_flyby.kicad_pcb",
        rot_deg=180.0,
        shift_xy_mm=(9.5, 12.5),
    )
    one_dram_unrouted = build_1dram_subset_pcb(
        ZYNQ_UNROUTED_PCB,
        base_dir / "zynq_1dram_subset_unrouted.kicad_pcb",
    )
    return {
        "rot90_unrouted": rot90_unrouted,
        "rot90_routed": rot90_routed,
        "rot180_unrouted": rot180_unrouted,
        "rot180_routed": rot180_routed,
        "one_dram_unrouted": one_dram_unrouted,
    }


# ---------------------------------------------------------------------------
# 2. Lossless Transformer DRC & Universal Connectivity Discovery Tests
# ---------------------------------------------------------------------------


def test_unrouted_rot90_renamed_passes_kicad_drc_and_default_discovery(
    arbitrary_layout_pcbs: Dict[str, Path],
) -> None:
    """Verify unrouted 90-deg rotated + shifted + renamed PCB has 0 DRC errors & auto-discovers all 71 nets."""
    rot90_pcb = arbitrary_layout_pcbs["rot90_unrouted"]
    # Zero per-layout config tuning: completely default RouterConfig()!
    cfg = RouterConfig()
    board = read_kicad_pcb(rot90_pcb, cfg)

    assert board.outline is not None
    bx0, by0, bx1, by1 = board.outline.bounds
    assert (bx0, by0, bx1, by1) == pytest.approx((17.3, 23.7, 81.3, 95.7), abs=1e-3)
    assert len(board.footprints) == 55
    assert len(board.vias) == 155
    assert {"U1", "U2", "U3"}.isdisjoint(board.footprints.keys())
    assert not any(r.startswith("R_VTT") for r in board.footprints)
    assert {"SOC_CTRL", "MEM_NORTH", "MEM_SOUTH"}.issubset(board.footprints.keys())
    assert sum(1 for r in board.footprints if r.startswith("RN_TERM")) == 26

    # Universal JEDEC hierarchical net classification (`/MEM/DQ*`, `/MEM/DQS*`, `/MEM/CK*`, `/MEM/A*`)
    assert len(board.ddr_groups.all_ddr_net_ids) == 71
    assert len(board.ddr_groups.clock_pairs) == 1
    assert len(board.ddr_groups.byte_lanes) == 4
    assert {bl.dram_ref for bl in board.ddr_groups.byte_lanes.values()} == {"MEM_NORTH", "MEM_SOUTH"}
    for lane_id, bl in board.ddr_groups.byte_lanes.items():
        assert bl.dqs_pair is not None, f"Missing DQS pair on BYTE{lane_id}"
        assert bl.dm_net_id is not None, f"Missing DM net on BYTE{lane_id}"
        assert len(bl.dq_net_ids) == 8, f"Expected 8 DQ nets on BYTE{lane_id}, got {len(bl.dq_net_ids)}"

    # Connectivity-driven source, DRAM chain, and RN_TERM* VTT passive discovery
    src_ref = resolve_source_ref(board, cfg)
    assert src_ref == "SOC_CTRL"
    dram_order = resolve_dram_order(board, cfg)
    assert set(dram_order) == {"MEM_NORTH", "MEM_SOUTH"}
    assert len(dram_order) == 2

    topos = synthesize_topologies(board, board.ddr_groups, cfg)
    ck_p_id = board.ddr_groups.clock_pairs[0].pos_net_id
    assert ck_p_id in topos
    terms = resolve_net_terminals(board, ck_p_id, cfg)
    assert terms.source_pad is not None and terms.source_pad.footprint_ref == "SOC_CTRL"
    assert terms.vtt_pads and terms.vtt_pads[0].footprint_ref.startswith("RN_TERM")
    assert any(
        n.kind == "vtt_pin" and str(n.footprint_ref).startswith("RN_TERM")
        for n in topos[ck_p_id].nodes.values()
    )

    # ICClusterDiscovery & placement density invariance (zero hardcoded "U1")
    disc = discover_ic_roles_and_clusters(board)
    ctrl_discovered = getattr(disc, "controller_ref", None) or getattr(disc, "ctrl_ref", None)
    drams_discovered = getattr(disc, "dram_refs", None) or getattr(disc, "dram_order", None)
    assert ctrl_discovered == "SOC_CTRL"
    assert set(drams_discovered) == {"MEM_NORTH", "MEM_SOUTH"}

    pd_orig = evaluate_placement_density(ZYNQ_UNROUTED_PCB)
    pd_rot90 = evaluate_placement_density(rot90_pcb)
    assert pd_rot90.courtyard_overlap_mm2 == pytest.approx(0.0, abs=1e-4)
    assert pd_rot90.board_placement_density_pct == pytest.approx(pd_orig.board_placement_density_pct, abs=0.05)
    assert pd_rot90.ctrl_to_dram_min_gap_mm == pytest.approx(pd_orig.ctrl_to_dram_min_gap_mm, abs=0.05)

    # Default RouterConfig() must also auto-discover all 115 HS nets (BYTE0..7) on 4-DRAM Kintex-7
    k7_board = read_kicad_pcb(KINTEX_UNROUTED_PCB, RouterConfig())
    assert len(k7_board.ddr_groups.all_ddr_net_ids) == 115
    assert len(k7_board.ddr_groups.byte_lanes) == 8
    assert resolve_source_ref(k7_board, RouterConfig()) == "U1"
    assert resolve_dram_order(k7_board, RouterConfig()) == ["U2", "U3", "U4", "U5"]

    if _has_kicad_cli():
        drc = run_kicad_drc(rot90_pcb, refill_zones=True, severity_all=True)
        assert drc.error_count == 0, f"Unrouted 90-deg rotated renamed PCB had DRC errors: {drc.violations[:5]}"
        assert drc.unconnected_count == 125


# ---------------------------------------------------------------------------
# 3. Perpendicular 3W Channel-Caliper Invariance & Dark-Theme Caliper Render
# ---------------------------------------------------------------------------


def test_channel_caliper_invariance_and_rot90_dark_png_render(
    arbitrary_layout_pcbs: Dict[str, Path],
    tmp_path: Path,
) -> None:
    """Verify +/-0.35 mm caliper invariance, axis flip (`Y` & `X`), and dark-theme 3W caliper PNG."""
    rot90_routed = arbitrary_layout_pcbs["rot90_routed"]
    rot180_routed = arbitrary_layout_pcbs["rot180_routed"]

    # Omit grid_mm / elastic_buffer_mm / sigma_mm -> auto-scaled from stackup 3W pitch!
    hm_orig = analyze_board_channel_heatmap(ZYNQ_ROUTED_FLYBY_PCB)
    hm_rot90 = analyze_board_channel_heatmap(rot90_routed)
    hm_rot180 = analyze_board_channel_heatmap(rot180_routed)

    # Board dimensions rotate cleanly 72x64 -> 64x72
    assert hm_rot90.board_width_mm == pytest.approx(64.0, abs=0.05)
    assert hm_rot90.board_height_mm == pytest.approx(72.0, abs=0.05)

    # Inter-DRAM corridor: MEM_NORTH <-> MEM_SOUTH on vertical axis -> squeeze_axis == "Y"
    assert len(hm_rot90.inter_dram_corridors) == 1
    c0 = hm_orig.inter_dram_corridors[0]
    c90 = hm_rot90.inter_dram_corridors[0]
    assert {c90.left_or_top_ref, c90.right_or_bottom_ref} == {"MEM_NORTH", "MEM_SOUTH"}
    assert c90.squeeze_axis == "Y"
    assert c90.c2c_pitch_mm == pytest.approx(c0.c2c_pitch_mm, abs=0.35)
    assert c90.ic_only_gap_mm == pytest.approx(c0.ic_only_gap_mm, abs=0.35)
    assert c90.courtyard_gap_mm == pytest.approx(c0.courtyard_gap_mm, abs=0.35)
    assert c90.cluster_gap_mm == pytest.approx(c0.cluster_gap_mm, abs=0.35)
    assert c90.p15_dual_cutline_slack_mm == pytest.approx(c0.p15_dual_cutline_slack_mm, abs=0.35)
    assert c90.recommended_push_closer_mm == pytest.approx(c0.recommended_push_closer_mm, abs=0.35)

    # Controller <-> DRAM_ROW corridor: SOC_CTRL sits East of vertical DRAM column -> squeeze_axis == "X"
    assert hm_orig.ctrl_to_dram_corridor is not None
    assert hm_rot90.ctrl_to_dram_corridor is not None
    ctrl0 = hm_orig.ctrl_to_dram_corridor
    ctrl90 = hm_rot90.ctrl_to_dram_corridor
    assert ctrl90.corridor_id == "SOC_CTRL<->DRAM_ROW"
    assert ctrl90.squeeze_axis == "X"
    assert ctrl90.ic_only_gap_mm == pytest.approx(ctrl0.ic_only_gap_mm, abs=0.35)
    assert ctrl90.courtyard_gap_mm == pytest.approx(ctrl0.courtyard_gap_mm, abs=0.35)
    assert ctrl90.cluster_gap_mm == pytest.approx(ctrl0.cluster_gap_mm, abs=0.35)
    assert ctrl90.recommended_push_closer_mm == pytest.approx(ctrl0.recommended_push_closer_mm, abs=0.35)

    # 180-deg flipped invariance (`squeeze_axis == "X"` for DRAMs, `"Y"` for Ctrl<->DRAM_ROW)
    assert len(hm_rot180.inter_dram_corridors) == 1
    c180 = hm_rot180.inter_dram_corridors[0]
    assert c180.squeeze_axis == "X"
    assert c180.cluster_gap_mm == pytest.approx(c0.cluster_gap_mm, abs=0.35)
    assert c180.recommended_push_closer_mm == pytest.approx(c0.recommended_push_closer_mm, abs=0.35)
    assert hm_rot180.ctrl_to_dram_corridor is not None
    assert hm_rot180.ctrl_to_dram_corridor.squeeze_axis == "Y"
    assert hm_rot180.ctrl_to_dram_corridor.cluster_gap_mm == pytest.approx(ctrl0.cluster_gap_mm, abs=0.35)

    # Render dark-theme CAD-vector perpendicular 3W caliper PNG of the 90-deg rotated renamed board
    out_png = tmp_path / "rot90_renamed_3w_channel_calipers.png"
    rendered = render_pcb_channel_heatmap(rot90_routed, out_png, dpi=220)
    assert rendered == out_png and out_png.is_file()
    assert out_png.stat().st_size > 60_000
    with Image.open(out_png) as img:
        w_px, h_px = img.size
        assert w_px > 1200 and h_px > 800
        arr = np.asarray(img.convert("RGB"), dtype=float)
        # Verify dark theme background (corner & overall mean luminance strictly dark)
        assert float(arr[:20, :20].mean()) < 45.0
        assert float(arr.mean()) < 90.0


# ---------------------------------------------------------------------------
# 4. Universal K-Cluster Arbitrary-Axis Placement Compactor Tests
# ---------------------------------------------------------------------------


def test_compact_placement_universal_across_4_arbitrary_layouts(
    arbitrary_layout_pcbs: Dict[str, Path],
    tmp_path: Path,
) -> None:
    """Verify `compact_placement_universal` achieves 0.0000 mm^2 overlap & 0 DRC errors on all 4 layouts."""
    check_drc = _has_kicad_cli()
    cases: List[Tuple[str, Path, Optional[Path], int]] = [
        (
            "rot90_renamed",
            arbitrary_layout_pcbs["rot90_unrouted"],
            arbitrary_layout_pcbs["rot90_routed"],
            55,
        ),
        (
            "rot180_flipped",
            arbitrary_layout_pcbs["rot180_unrouted"],
            arbitrary_layout_pcbs["rot180_routed"],
            55,
        ),
        (
            "one_dram_subset",
            arbitrary_layout_pcbs["one_dram_unrouted"],
            None,
            49,
        ),
        (
            "kintex7_4dram",
            KINTEX_UNROUTED_PCB,
            KINTEX_ROUTED_FLYBY_PCB if KINTEX_ROUTED_FLYBY_PCB.is_file() else None,
            75,
        ),
    ]

    for tag, src_pcb, ref_routed_pcb, expected_fps in cases:
        src_board = read_kicad_pcb(src_pcb)
        assert src_board.outline is not None
        sx0, sy0, sx1, sy1 = src_board.outline.bounds
        src_area = (sx1 - sx0) * (sy1 - sy0)

        out_pcb = tmp_path / f"compacted_{tag}.kicad_pcb"
        res = compact_placement_universal(
            src_pcb,
            out_pcb,
            routed_reference_pcb=ref_routed_pcb,
            run_drc=check_drc,
        )
        assert out_pcb.is_file(), f"Missing compacted output for {tag}"
        comp_board = read_kicad_pcb(out_pcb)
        assert len(comp_board.footprints) == expected_fps, f"{tag}: footprint count mismatch"
        assert comp_board.outline is not None
        cx0, cy0, cx1, cy1 = comp_board.outline.bounds
        assert (cx0, cy0) == pytest.approx((0.0, 0.0), abs=1e-3)
        comp_area = (cx1 - cx0) * (cy1 - cy0)
        assert comp_area < src_area - 50.0, f"{tag}: expected compacted area < {src_area:.1f}, got {comp_area:.1f}"

        pd = evaluate_placement_density(out_pcb)
        assert pd.courtyard_overlap_mm2 == pytest.approx(0.0, abs=1e-4), (
            f"{tag}: courtyard overlap {pd.courtyard_overlap_mm2:.6f} mm^2 != 0"
        )
        assert pd.courtyard_overlap_pairs == 0

        if check_drc:
            drc_err = getattr(res, "drc_errors", None)
            if drc_err is None:
                drc_err = run_kicad_drc(out_pcb, refill_zones=True, severity_all=True).error_count
            assert drc_err == 0, f"{tag}: universal compacted PCB failed KiCad DRC with {drc_err} errors"


# ---------------------------------------------------------------------------
# 5. Universal Coupled Differential-Pair Backbone Synthesis Tests
# ---------------------------------------------------------------------------


def _assert_universal_backbone_clean(
    pcb_path: Path,
    plan: DiffBackbonePlan,
    *,
    expected_pair_count: int,
    max_phase_skew_mm: float = 0.030,
) -> None:
    cfg = RouterConfig()
    board = read_kicad_pcb(pcb_path, cfg)
    xcfg = XPConfig.from_router_config(cfg)

    assert len(plan.pairs) == expected_pair_count
    assert len(plan.locked_net_ids) == 2 * expected_pair_count

    bad_bends, total_bends = count_non_obtuse_bends(plan.segments)
    assert total_bends > 0
    assert bad_bends == 0, f"{pcb_path.name}: found {bad_bends} non-obtuse bends in coupled backbones"

    for pname, pr in plan.pairs.items():
        assert pr.sink_refs, f"{pcb_path.name}: {pname} has empty sink_refs"
        for sref in pr.sink_refs:
            vp = pr.sink_path_vias_pos[sref]
            vn = pr.sink_path_vias_neg[sref]
            assert vp == vn, f"{pcb_path.name} {pname}->{sref}: via parity mismatch P={vp}, N={vn}"
            lp = pr.sink_lengths_pos_mm[sref]
            ln = pr.sink_lengths_neg_mm[sref]
            assert abs(lp - ln) <= max_phase_skew_mm, (
                f"{pcb_path.name} {pname}->{sref}: |L_P - L_N| = {abs(lp - ln):.4f} mm > {max_phase_skew_mm}"
            )

    checker = _BackboneCollisionChecker(board, xcfg, exclude_net_ids=plan.locked_net_ids)
    for v in plan.vias:
        ok_v, mv = checker.via_is_clean(v.pos, v.net_id)
        assert ok_v, f"{pcb_path.name}: via collision on net {board.nets[v.net_id].name}@{v.pos} (margin={mv:.4f})"
        checker.register_via(v)
    for pr in plan.pairs.values():
        p_segs = [s for s in pr.segments if s.net_id == pr.pos_net_id]
        n_segs = [s for s in pr.segments if s.net_id == pr.neg_net_id]
        ok_p, mp = checker.segments_are_clean(p_segs, partner_net_id=pr.neg_net_id)
        ok_n, mn = checker.segments_are_clean(n_segs, partner_net_id=pr.pos_net_id)
        assert ok_p, f"{pcb_path.name}: {pr.pos_net_name} segment collision (margin={mp:.4f})"
        assert ok_n, f"{pcb_path.name}: {pr.neg_net_name} segment collision (margin={mn:.4f})"
        checker.register_segments(pr.segments)


def test_universal_coupled_diff_backbones_across_4_arbitrary_layouts(
    arbitrary_layout_pcbs: Dict[str, Path],
) -> None:
    """Verify `synthesize_coupled_diff_backbones` yields 0 collisions, 0 bad bends, |L_P-L_N|<=0.030 mm."""
    cases: Sequence[Tuple[Path, int]] = (
        (arbitrary_layout_pcbs["rot90_unrouted"], 5),
        (arbitrary_layout_pcbs["rot180_unrouted"], 5),
        (arbitrary_layout_pcbs["one_dram_unrouted"], 3),
        (KINTEX_UNROUTED_PCB, 9),
    )
    for pcb_path, expected_pairs in cases:
        cfg = RouterConfig()
        board = read_kicad_pcb(pcb_path, cfg)
        xcfg = XPConfig.from_router_config(cfg)
        plan = synthesize_coupled_diff_backbones(board, xcfg)
        _assert_universal_backbone_clean(pcb_path, plan, expected_pair_count=expected_pairs)


# ---------------------------------------------------------------------------
# 6. End-to-End Default Hyperparameter `run_xp_pipeline` Verification
# ---------------------------------------------------------------------------


def test_end_to_end_default_pipeline_rot90_renamed_71_nets_zero_drc(
    arbitrary_layout_pcbs: Dict[str, Path],
    tmp_path: Path,
) -> None:
    """Run default `run_xp_pipeline(rot90_renamed_pcb, out_pcb)` with ZERO per-layout tuning."""
    rot90_unrouted = arbitrary_layout_pcbs["rot90_unrouted"]
    out_pcb = tmp_path / "rot90_renamed_routed_default.kicad_pcb"

    # Strictly default hyperparameters: no custom config, no custom options!
    res = run_xp_pipeline(rot90_unrouted, out_pcb)

    assert out_pcb.is_file()
    assert res.total_net_count == 71
    assert res.routed_net_count == 71
    assert res.native_result is not None
    assert res.native_result.conflict_count == 0
    assert len(res.native_result.unrouted_net_ids) == 0

    if _has_kicad_cli():
        assert res.drc_report is not None
        assert res.drc_report.error_count == 0, f"DRC errors: {res.drc_report.violations[:5]}"
        assert res.drc_report.unconnected_count == 0
        assert res.dual_drc_report is not None
        assert res.dual_drc_report.passed, f"Dual DRC failed: {res.dual_drc_report}"
        assert res.passed


@pytest.mark.parametrize(
    "fixture_key,expected_nets",
    [
        ("rot180_unrouted", 71),
        ("one_dram_unrouted", 49),
    ],
)
def test_end_to_end_default_pipeline_rot180_and_1dram_zero_drc(
    arbitrary_layout_pcbs: Dict[str, Path],
    tmp_path: Path,
    fixture_key: str,
    expected_nets: int,
) -> None:
    """Run default `run_xp_pipeline` on 180-deg flipped and 1-DRAM subset layouts."""
    in_pcb = arbitrary_layout_pcbs[fixture_key]
    out_pcb = tmp_path / f"{fixture_key}_routed_default.kicad_pcb"

    res = run_xp_pipeline(in_pcb, out_pcb)

    assert out_pcb.is_file()
    assert res.total_net_count == expected_nets
    assert res.routed_net_count == expected_nets
    assert res.native_result is not None
    assert res.native_result.conflict_count == 0
    assert len(res.native_result.unrouted_net_ids) == 0

    if _has_kicad_cli():
        assert res.drc_report is not None
        assert res.drc_report.error_count == 0, f"{fixture_key} DRC errors: {res.drc_report.violations[:5]}"
        assert res.drc_report.unconnected_count == 0
        assert res.dual_drc_report is not None
        assert res.dual_drc_report.passed, f"{fixture_key} Dual DRC failed: {res.dual_drc_report}"
        assert res.passed
