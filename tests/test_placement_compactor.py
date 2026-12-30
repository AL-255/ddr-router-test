"""Unit and real-board integration tests for the lossless Zynq-7020 placement compactor."""

from __future__ import annotations

import copy
import math
import shutil
from pathlib import Path
from typing import Callable, Optional, Tuple

import pytest
from sexpdata import Symbol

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
from ddr_router.verify.kicad_drc import find_kicad_cli, run_kicad_drc
from ddr_router.xp.placement_compactor import (
    DEFAULT_COMPACT_PRESETS,
    U1_CLUSTER_REFS,
    U2_CLUSTER_REFS,
    U3_CLUSTER_REFS,
    UniversalCompactionResult,
    compact_placement_universal,
    compact_zynq7020_placement,
    compute_elastic_channel_demand,
    solve_elastic_compact_offsets,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SOURCE_PCB = REPO_ROOT / "examples" / "zynq7020_ddr3_unrouted.kicad_pcb"
ROUTED_ZYNQ_FLYBY_PCB = REPO_ROOT / "examples" / "zynq7020_ddr3_routed_flyby.kicad_pcb"
KINTEX7_UNROUTED_PCB = REPO_ROOT / "examples" / "kintex7_7k325t_4x_ddr3_unrouted.kicad_pcb"
KINTEX7_ROUTED_FLYBY_PCB = REPO_ROOT / "examples" / "kintex7_7k325t_4x_ddr3_routed_flyby.kicad_pcb"
COMPACT_DIR = REPO_ROOT / "examples" / "compact_zynq7020"


def _has_kicad_cli() -> bool:
    try:
        find_kicad_cli()
        return True
    except FileNotFoundError:
        return False


def test_cluster_partition_is_disjoint_and_complete() -> None:
    assert len(U1_CLUSTER_REFS) == 12
    assert len(U2_CLUSTER_REFS) == 6
    assert len(U3_CLUSTER_REFS) == 37
    assert U1_CLUSTER_REFS.isdisjoint(U2_CLUSTER_REFS)
    assert U1_CLUSTER_REFS.isdisjoint(U3_CLUSTER_REFS)
    assert U2_CLUSTER_REFS.isdisjoint(U3_CLUSTER_REFS)
    src = read_kicad_pcb(SOURCE_PCB)
    assert (U1_CLUSTER_REFS | U2_CLUSTER_REFS | U3_CLUSTER_REFS) == set(src.footprints.keys())


def test_refuses_inplace_overwrite() -> None:
    with pytest.raises(ValueError, match="in place"):
        compact_zynq7020_placement(
            SOURCE_PCB,
            SOURCE_PCB,
            board_w_mm=52.0,
            board_h_mm=50.0,
            u1_offset=(-9.8, -9.8),
            u2_offset=(-6.8, -7.2),
            u3_offset=(-12.8, -7.2),
        )


def test_rejects_illegal_same_side_overlap(tmp_path: Path) -> None:
    out = tmp_path / "overlap.kicad_pcb"
    with pytest.raises(ValueError, match="courtyard overlap"):
        compact_zynq7020_placement(
            SOURCE_PCB,
            out,
            board_w_mm=52.0,
            board_h_mm=50.0,
            u1_offset=(-9.8, -9.8),
            u2_offset=(-6.8, -7.2),
            # Push U3 straight on top of U2
            u3_offset=(-32.8, -7.2),
            raise_on_overlap=True,
        )


def test_rejects_edge_clearance_violation(tmp_path: Path) -> None:
    out = tmp_path / "edge_violation.kicad_pcb"
    with pytest.raises(ValueError, match="edge clearance"):
        compact_zynq7020_placement(
            SOURCE_PCB,
            out,
            board_w_mm=30.0,
            board_h_mm=30.0,
            u1_offset=(-10.0, -20.0),
            u2_offset=(-10.0, -8.0),
            u3_offset=(-10.0, -8.0),
            raise_on_edge_violation=True,
        )


def test_compact_seeds_preserve_footprints_netlist_vias_and_zones() -> None:
    src = read_kicad_pcb(SOURCE_PCB)
    for preset in DEFAULT_COMPACT_PRESETS:
        pcb = COMPACT_DIR / f"{preset.name}.kicad_pcb"
        pro = COMPACT_DIR / f"{preset.name}.kicad_pro"
        assert pcb.exists(), f"Missing generated seed: {pcb}"
        assert pro.exists(), f"Missing companion .kicad_pro: {pro}"
        assert pro.read_text(encoding="utf-8") == SOURCE_PCB.with_suffix(".kicad_pro").read_text(encoding="utf-8")

        dst = read_kicad_pcb(pcb)
        assert len(dst.footprints) == 55
        assert set(dst.footprints.keys()) == set(src.footprints.keys())
        assert len(dst.vias) == len(src.vias) == 155
        assert {n.name for n in dst.nets.values()} == {n.name for n in src.nets.values()}

        # Exact conservation of rotations, sides (incl. 9 B.Cu R_VTT18..26), pads, and net assignments
        bcu_refs = set()
        for ref, sfp in src.footprints.items():
            dfp = dst.footprints[ref]
            assert dfp.layer == sfp.layer
            assert dfp.rotation_deg == pytest.approx(sfp.rotation_deg)
            assert dfp.library_id == sfp.library_id
            assert len(dfp.pads) == len(sfp.pads)
            if dfp.layer == "B.Cu":
                bcu_refs.add(ref)
            s_pad_nets = {p.number: p.net_name for p in sfp.pads}
            d_pad_nets = {p.number: p.net_name for p in dfp.pads}
            assert d_pad_nets == s_pad_nets
        assert bcu_refs == {f"R_VTT{i}" for i in range(18, 27)}

        # Verify Edge.Cuts & In1.Cu/In2.Cu zone polygons match compact outline with 0.5 mm inset
        ast = loads_sexp(pcb.read_text(encoding="utf-8"))
        rects = [r for r in find_all_children(ast, "gr_rect") if str(find_child(r, "layer")[1]) == "Edge.Cuts"]
        assert len(rects) == 1
        end = find_child(rects[0], "end")
        assert float(end[1]) == pytest.approx(preset.board_w_mm)
        assert float(end[2]) == pytest.approx(preset.board_h_mm)

        zones = find_all_children(ast, "zone")
        assert len(zones) == 2
        for z in zones:
            pts = find_child(find_child(z, "polygon"), "pts")
            coords = [(float(p[1]), float(p[2])) for p in pts[1:]]
            assert coords == [
                (0.5, 0.5),
                (preset.board_w_mm - 0.5, 0.5),
                (preset.board_w_mm - 0.5, preset.board_h_mm - 0.5),
                (0.5, preset.board_h_mm - 0.5),
            ]

        # Verify In2.Cu VREF_DDR stays clear of U1's Bank 502 signal dogbone field
        u1 = dst.footprints["U1"].pos
        bx0, bx1, by0, by1 = u1.x - 8.6, u1.x + 8.6, u1.y - 8.4, u1.y - 3.6
        vrefs = [s for s in dst.segments if s.layer == "In2.Cu" and dst.nets[s.net_id].name == "VREF_DDR"]
        assert vrefs
        for seg in vrefs:
            for t in (0.0, 0.25, 0.5, 0.75, 1.0):
                x = seg.start.x + t * (seg.end.x - seg.start.x)
                y = seg.start.y + t * (seg.end.y - seg.start.y)
                assert not (bx0 <= x <= bx1 and by0 <= y <= by1), f"VREF_DDR crossed U1 Bank 502 on {pcb.name}"


def test_zero_overlap_and_strict_density_monotonicity() -> None:
    m_base = evaluate_placement_density(SOURCE_PCB)
    m_52 = evaluate_placement_density(COMPACT_DIR / "zynq7020_52x50_unrouted.kicad_pcb")
    m_46 = evaluate_placement_density(COMPACT_DIR / "zynq7020_46x45_unrouted.kicad_pcb")
    m_45 = evaluate_placement_density(COMPACT_DIR / "zynq7020_45x43_unrouted.kicad_pcb")
    m_40 = evaluate_placement_density(COMPACT_DIR / "zynq7020_40x43_unrouted.kicad_pcb")

    for m in (m_base, m_52, m_46, m_45, m_40):
        assert m.footprint_count == 55
        assert m.courtyard_overlap_mm2 == pytest.approx(0.0, abs=1e-4)
        assert m.courtyard_overlap_pairs == 0

    assert m_40.board_placement_density_pct > m_45.board_placement_density_pct > m_46.board_placement_density_pct > m_52.board_placement_density_pct > m_base.board_placement_density_pct
    assert m_40.projected_placement_density_pct > m_45.projected_placement_density_pct > m_46.projected_placement_density_pct > m_52.projected_placement_density_pct > m_base.projected_placement_density_pct
    assert m_40.active_pin_density_per_cm2 > m_45.active_pin_density_per_cm2 > m_46.active_pin_density_per_cm2 > m_52.active_pin_density_per_cm2 > m_base.active_pin_density_per_cm2
    assert m_40.placement_hull_density_pct > m_45.placement_hull_density_pct > m_46.placement_hull_density_pct > m_52.placement_hull_density_pct > m_base.placement_hull_density_pct
    assert m_40.placement_density_score_100 > m_45.placement_density_score_100 > m_46.placement_density_score_100 > m_52.placement_density_score_100 > m_base.placement_density_score_100
    assert m_45.board_placement_density_pct >= 38.0
    assert m_40.board_placement_density_pct >= 43.0


def test_api_supports_44x41_overlap_free(tmp_path: Path) -> None:
    out = tmp_path / "zynq7020_44x41_unrouted.kicad_pcb"
    res = compact_zynq7020_placement(
        SOURCE_PCB,
        out,
        board_w_mm=44.0,
        board_h_mm=41.0,
        u1_offset=(-14.0, -18.2),
        u2_offset=(-11.0, -8.0),
        u3_offset=(-16.95, -8.0),
        run_drc=False,
    )
    assert res.footprint_count == 55
    assert res.placement_metrics.courtyard_overlap_mm2 == pytest.approx(0.0, abs=1e-4)
    assert res.placement_metrics.board_placement_density_pct >= 41.0


@pytest.mark.skipif(not _has_kicad_cli(), reason="kicad-cli not installed")
def test_compact_seeds_pass_kicad10_support_copper_drc() -> None:
    for preset in DEFAULT_COMPACT_PRESETS:
        pcb = COMPACT_DIR / f"{preset.name}.kicad_pcb"
        rep = run_kicad_drc(pcb, refill_zones=True, severity_all=True)
        assert rep.error_count == 0, f"{pcb.name} has {rep.error_count} DRC errors: {rep.violations[:5]}"
        assert rep.unconnected_count == 125, f"{pcb.name} expected 125 DDR opens, got {rep.unconnected_count}"


def test_elastic_channel_demand_and_solver() -> None:
    by_name = {p.name: p for p in DEFAULT_COMPACT_PRESETS}
    r52, r46, r45 = [
        compute_elastic_channel_demand(
            u1_offset=by_name[n].u1_offset,
            u2_offset=by_name[n].u2_offset,
            u3_offset=by_name[n].u3_offset,
        )
        for n in ("zynq7020_52x50_unrouted", "zynq7020_46x45_unrouted", "zynq7020_45x43_unrouted")
    ]
    # First 3 seeds satisfy default elastic ACC + inter-DRAM demand and are strictly centered
    for rep in (r52, r46, r45):
        assert rep.adequately_buffered_min is True
        assert abs(rep.u1_center_symmetry_offset_mm) <= 1e-3

    # Strict monotonic channel taper: 52x50 > 46x45 > 45x43
    assert r52.vertical_dogbone_gap_mm > r46.vertical_dogbone_gap_mm > r45.vertical_dogbone_gap_mm
    assert r52.inter_dram_via_gap_mm > r46.inter_dram_via_gap_mm > r45.inter_dram_via_gap_mm

    # 40x43 heatmap-guided seed relaxes inter-DRAM floor from 3.50 to 2.00 mm while keeping >= 5.00 mm vertical gap
    p40 = by_name["zynq7020_40x43_unrouted"]
    r40_strict = compute_elastic_channel_demand(
        u1_offset=p40.u1_offset, u2_offset=p40.u2_offset, u3_offset=p40.u3_offset
    )
    r40_hm = compute_elastic_channel_demand(
        u1_offset=p40.u1_offset,
        u2_offset=p40.u2_offset,
        u3_offset=p40.u3_offset,
        heatmap_confirmed_slack=True,
    )
    assert r40_strict.adequately_buffered_min is False
    assert r40_hm.adequately_buffered_min is True
    assert r40_hm.inter_dram_demand_min_mm == pytest.approx(2.00, abs=1e-3)
    assert r40_hm.inter_dram_via_gap_mm == pytest.approx(2.20, abs=1e-3)
    assert r40_hm.inter_dram_via_gap_mm < r45.inter_dram_via_gap_mm
    assert r40_hm.vertical_dogbone_gap_mm >= 5.00
    assert abs(r40_hm.u1_center_symmetry_offset_mm) <= 1e-3

    # 44x41 falls below the 5.00 mm elastic vertical demand floor (3.00 mm dogbone-to-dogbone)
    r44 = compute_elastic_channel_demand(
        u1_offset=(-14.0, -18.2),
        u2_offset=(-11.0, -8.0),
        u3_offset=(-16.95, -8.0),
    )
    assert r44.vertical_dogbone_gap_mm == pytest.approx(3.0, abs=1e-3)
    assert r44.adequately_buffered_min is False

    # Solver yields overlap-free, symmetric offsets for arbitrary compact dimensions
    d1, d2, d3 = solve_elastic_compact_offsets(48.0, 47.0)
    r_sol = compute_elastic_channel_demand(u1_offset=d1, u2_offset=d2, u3_offset=d3)
    assert r_sol.adequately_buffered_nominal is True
    assert abs(r_sol.u1_center_symmetry_offset_mm) <= 1e-3


def test_compact_zynq7020_from_heatmap_integration(tmp_path: Path) -> None:
    try:
        import ddr_router.eval.channel_heatmap  # noqa: F401
    except ImportError:
        pytest.skip("ddr_router.eval.channel_heatmap not landed yet")

    from ddr_router.xp.placement_compactor import compact_zynq7020_from_heatmap

    routed_flyby = REPO_ROOT / "examples" / "zynq7020_ddr3_routed_flyby.kicad_pcb"
    out = tmp_path / "heatmap_compact.kicad_pcb"
    res = compact_zynq7020_from_heatmap(
        routed_flyby,
        SOURCE_PCB,
        out,
        run_drc=_has_kicad_cli(),
    )
    assert res.footprint_count == 55
    assert res.via_count == 155
    assert res.placement_metrics.courtyard_overlap_mm2 == pytest.approx(0.0, abs=1e-4)
    assert res.dram_c2c_pitch_mm < 22.0
    assert res.board_w_mm <= 42.0
    if _has_kicad_cli():
        assert res.drc_errors == 0
        assert res.drc_unconnected == 125


# ---------------------------------------------------------------------------
# Universal K-Cluster Arbitrary-Axis Placement Compactor Tests
# ---------------------------------------------------------------------------


def _rotate_and_rename_pcb(
    src_pcb: Path,
    dst_pcb: Path,
    *,
    rot_deg: float = 90.0,
    shift_xy: Tuple[float, float] = (17.3, 23.7),
    ref_fn: Optional[Callable[[str], str]] = None,
    net_fn: Optional[Callable[[str], str]] = None,
) -> Path:
    """Losslessly rotate, shift, and rename a KiCad 10 PCB for arbitrary-layout compaction tests."""
    ast = copy.deepcopy(loads_sexp(src_pcb.read_text(encoding="utf-8")))
    rad = math.radians(rot_deg)
    cos_t, sin_t = math.cos(rad), math.sin(rad)

    def _rot(x: float, y: float) -> Tuple[float, float]:
        return (x * cos_t + y * sin_t, -x * sin_t + y * cos_t)

    edge_pts = []
    for rnode in find_all_children(ast, "gr_rect"):
        lyr = find_child(rnode, "layer")
        if lyr and _as_str(lyr[1]) == "Edge.Cuts":
            s, e = find_child(rnode, "start"), find_child(rnode, "end")
            if s and e:
                x0, y0, x1, y1 = _as_float(s[1]), _as_float(s[2]), _as_float(e[1]), _as_float(e[2])
                edge_pts.extend([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])

    rot_edge = [_rot(px, py) for px, py in edge_pts]
    ox = shift_xy[0] - (min(p[0] for p in rot_edge) if rot_edge else 0.0)
    oy = shift_xy[1] - (min(p[1] for p in rot_edge) if rot_edge else 0.0)

    def _mxy(x: float, y: float) -> Tuple[float, float]:
        rx, ry = _rot(x, y)
        return (round(rx + ox, 6), round(ry + oy, 6))

    def _rot_at(at_node: Optional[SexpList]) -> None:
        if not at_node or len(at_node) < 3:
            return
        has_ang = len(at_node) >= 4 and isinstance(at_node[3], (int, float))
        nd = round(((float(at_node[3]) if has_ang else 0.0) + rot_deg) % 360.0, 6)
        if abs(nd - 360.0) < 1e-6:
            nd = 0.0
        if has_ang:
            at_node[3] = nd
        elif abs(nd) > 1e-6:
            at_node.insert(3, nd)

    for node in ast[1:]:
        if not isinstance(node, list) or not node:
            continue
        tag = symbol_name(node[0])
        if tag == "net" and len(node) >= 3 and net_fn is not None:
            old_n = _as_str(node[2])
            node[2] = net_fn(old_n) if old_n else ""
        elif tag == "gr_rect":
            s, e = find_child(node, "start"), find_child(node, "end")
            if s and e:
                cs = [
                    _mxy(_as_float(s[1]), _as_float(s[2])),
                    _mxy(_as_float(e[1]), _as_float(s[2])),
                    _mxy(_as_float(e[1]), _as_float(e[2])),
                    _mxy(_as_float(s[1]), _as_float(e[2])),
                ]
                s[1], s[2] = min(p[0] for p in cs), min(p[1] for p in cs)
                e[1], e[2] = max(p[0] for p in cs), max(p[1] for p in cs)
        elif tag in ("segment", "gr_line"):
            for key in ("start", "end"):
                c = find_child(node, key)
                if c and len(c) >= 3:
                    c[1], c[2] = _mxy(_as_float(c[1]), _as_float(c[2]))
        elif tag in ("arc", "gr_arc"):
            for key in ("start", "mid", "end"):
                c = find_child(node, key)
                if c and len(c) >= 3:
                    c[1], c[2] = _mxy(_as_float(c[1]), _as_float(c[2]))
        elif tag == "via":
            at = find_child(node, "at")
            if at and len(at) >= 3:
                at[1], at[2] = _mxy(_as_float(at[1]), _as_float(at[2]))
        elif tag == "zone":
            nn = find_child(node, "net_name")
            if nn and len(nn) >= 2 and net_fn is not None:
                old_nn = _as_str(nn[1])
                nn[1] = net_fn(old_nn) if old_nn else ""
            for sub in node[1:]:
                if isinstance(sub, list) and sub and symbol_name(sub[0]) in ("polygon", "filled_polygon"):
                    pts = find_child(sub, "pts")
                    if pts:
                        for xy in pts[1:]:
                            if isinstance(xy, list) and xy and symbol_name(xy[0]) == "xy" and len(xy) >= 3:
                                xy[1], xy[2] = _mxy(_as_float(xy[1]), _as_float(xy[2]))
        elif tag == "footprint":
            at = find_child(node, "at")
            if at and len(at) >= 3:
                at[1], at[2] = _mxy(_as_float(at[1]), _as_float(at[2]))
                _rot_at(at)
            for sub in node[1:]:
                if not isinstance(sub, list) or not sub:
                    continue
                stag = symbol_name(sub[0])
                if stag == "property" and len(sub) >= 3 and _as_str(sub[1]) == "Reference" and ref_fn is not None:
                    sub[2] = ref_fn(_as_str(sub[2]))
                elif stag == "fp_text" and len(sub) >= 3 and _as_str(sub[1]) == "reference" and ref_fn is not None:
                    sub[2] = ref_fn(_as_str(sub[2]))
                if stag in ("pad", "property", "fp_text"):
                    _rot_at(find_child(sub, "at"))
                if stag == "pad" and net_fn is not None:
                    pnet = find_child(sub, "net")
                    if pnet and len(pnet) >= 3:
                        old_pn = _as_str(pnet[2])
                        pnet[2] = net_fn(old_pn) if old_pn else ""

    dst_pcb.parent.mkdir(parents=True, exist_ok=True)
    dst_pcb.write_text(dumps_sexp(ast) + "\n", encoding="utf-8")
    pro = src_pcb.with_suffix(".kicad_pro")
    if pro.exists():
        shutil.copy2(pro, dst_pcb.with_suffix(".kicad_pro"))
    return dst_pcb


def test_universal_compactor_zynq7020_netlist_heatmap_and_target_dims(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="in place"):
        compact_placement_universal(SOURCE_PCB, SOURCE_PCB)

    # 1. Unrouted netlist-demand mode
    out_netlist = tmp_path / "zynq_univ_netlist.kicad_pcb"
    res_nl = compact_placement_universal(SOURCE_PCB, out_netlist, run_drc=False)
    assert isinstance(res_nl, UniversalCompactionResult)
    assert res_nl.compaction_mode == "netlist_demand"
    assert res_nl.ctrl_ref == "U1"
    assert res_nl.dram_refs == ("U2", "U3")
    assert set(res_nl.cluster_refs["U1"]) == set(U1_CLUSTER_REFS)
    assert set(res_nl.cluster_refs["U2"]) == set(U2_CLUSTER_REFS)
    assert set(res_nl.cluster_refs["U3"]) == set(U3_CLUSTER_REFS)
    assert res_nl.footprint_count == 55
    assert res_nl.via_count == 155
    assert res_nl.rerouted_trunks_count == 1
    assert res_nl.rerouted_segments_count >= 2
    assert res_nl.area_reduction_pct >= 50.0
    assert res_nl.courtyard_overlap_mm2 == pytest.approx(0.0, abs=1e-4)
    assert res_nl.min_edge_clearance_mm >= 0.65 - 1e-3

    # 2. Heatmap-guided mode with DRC verification
    out_hm = tmp_path / "zynq_univ_heatmap.kicad_pcb"
    check_drc = _has_kicad_cli()
    res_hm = compact_placement_universal(
        SOURCE_PCB,
        out_hm,
        routed_reference_pcb=ROUTED_ZYNQ_FLYBY_PCB,
        run_drc=check_drc,
    )
    assert res_hm.compaction_mode == "heatmap_guided"
    assert res_hm.area_reduction_pct >= 50.0
    assert res_hm.courtyard_overlap_mm2 == pytest.approx(0.0, abs=1e-4)
    if check_drc:
        assert res_hm.drc_errors == 0
        assert res_hm.drc_unconnected == 125

    # 3. Explicit target_dims_mm mode
    out_td = tmp_path / "zynq_univ_46x45.kicad_pcb"
    res_td = compact_placement_universal(
        SOURCE_PCB,
        out_td,
        target_dims_mm=(46.0, 45.0),
        run_drc=False,
    )
    assert res_td.compaction_mode == "target_dims"
    assert (res_td.board_w_mm, res_td.board_h_mm) == (46.0, 45.0)
    assert res_td.courtyard_overlap_mm2 == pytest.approx(0.0, abs=1e-4)


def test_universal_compactor_rot90_renamed_soc1_ram0_ram1(tmp_path: Path) -> None:
    def _rename_ref(r: str) -> str:
        if r == "U1":
            return "SOC1"
        if r == "U2":
            return "RAM0"
        if r == "U3":
            return "RAM1"
        if r.startswith("R_VTT"):
            return f"RN_TERM{r[5:]}"
        return r

    def _rename_net(n: str) -> str:
        if n == "VREF_DDR":
            return "BIAS_MID_REF"
        if n.startswith("DDR_") and n not in ("DDR_VRN", "DDR_VRP"):
            return f"/DDR_CH0/{n[4:]}"
        return n

    rot90_unrouted = _rotate_and_rename_pcb(
        SOURCE_PCB,
        tmp_path / "soc1_ram0_ram1_rot90_unrouted.kicad_pcb",
        rot_deg=90.0,
        shift_xy=(17.3, 23.7),
        ref_fn=_rename_ref,
        net_fn=_rename_net,
    )
    rot90_routed = _rotate_and_rename_pcb(
        ROUTED_ZYNQ_FLYBY_PCB,
        tmp_path / "soc1_ram0_ram1_rot90_routed.kicad_pcb",
        rot_deg=90.0,
        shift_xy=(17.3, 23.7),
        ref_fn=_rename_ref,
        net_fn=_rename_net,
    )

    # Reference 0-deg compaction for rotational equivariance assertion
    res_0 = compact_placement_universal(
        SOURCE_PCB,
        tmp_path / "zynq_0deg_ref.kicad_pcb",
        routed_reference_pcb=ROUTED_ZYNQ_FLYBY_PCB,
        run_drc=False,
    )

    check_drc = _has_kicad_cli()
    out_rot90 = tmp_path / "soc1_ram0_ram1_rot90_compacted.kicad_pcb"
    res_90 = compact_placement_universal(
        rot90_unrouted,
        out_rot90,
        routed_reference_pcb=rot90_routed,
        run_drc=check_drc,
    )

    assert res_90.ctrl_ref == "SOC1"
    assert set(res_90.dram_refs) == {"RAM0", "RAM1"}
    assert res_90.footprint_count == 55
    assert res_90.via_count == 155
    assert res_90.rerouted_trunks_count == 1
    assert res_90.courtyard_overlap_mm2 == pytest.approx(0.0, abs=1e-4)

    # Exact 90-degree W <-> H swap and normalized (0, 0)..(W, H) outline
    comp_model = read_kicad_pcb(out_rot90)
    assert comp_model.outline is not None
    assert comp_model.outline.bounds == pytest.approx((0.0, 0.0, res_90.board_w_mm, res_90.board_h_mm), abs=1e-3)
    assert res_90.board_w_mm == pytest.approx(res_0.board_h_mm, abs=0.5)
    assert res_90.board_h_mm == pytest.approx(res_0.board_w_mm, abs=0.5)
    assert res_90.placement_metrics.board_placement_density_pct == pytest.approx(
        res_0.placement_metrics.board_placement_density_pct,
        abs=0.5,
    )

    if check_drc:
        assert res_90.drc_errors == 0
        assert res_90.drc_unconnected == 125


def test_universal_compactor_kintex7_4dram_layout(tmp_path: Path) -> None:
    check_drc = _has_kicad_cli()
    out_k7 = tmp_path / "kintex7_4dram_compacted.kicad_pcb"
    res = compact_placement_universal(
        KINTEX7_UNROUTED_PCB,
        out_k7,
        routed_reference_pcb=KINTEX7_ROUTED_FLYBY_PCB if KINTEX7_ROUTED_FLYBY_PCB.exists() else None,
        run_drc=check_drc,
    )

    assert res.ctrl_ref == "U1"
    assert res.dram_refs == ("U2", "U3", "U4", "U5")
    assert len(res.cluster_refs) == 5
    assert sum(len(v) for v in res.cluster_refs.values()) == 75
    assert res.footprint_count == 75
    assert res.via_count == 307
    assert res.rerouted_trunks_count == 1
    assert res.area_reduction_pct >= 35.0
    assert res.courtyard_overlap_mm2 == pytest.approx(0.0, abs=1e-4)

    # Verify both full-board plane zones AND the local In2.Cu VTT zone were reshaped inside (0.5..W-0.5, 0.5..H-0.5)
    comp_k7 = read_kicad_pcb(out_k7)
    assert len(comp_k7.zones) == 3
    vtt_zones = [z for z in comp_k7.zones if z.net_name == "VTT"]
    plane_zones = [z for z in comp_k7.zones if z.net_name in ("GND", "VDD_DDR")]
    assert len(vtt_zones) == 1
    assert len(plane_zones) == 2
    for pz in plane_zones:
        assert pz.outline.bounds == pytest.approx(
            (0.5, 0.5, res.board_w_mm - 0.5, res.board_h_mm - 0.5),
            abs=1e-3,
        )
    vx0, vy0, vx1, vy1 = vtt_zones[0].outline.bounds
    assert vx0 >= 0.5 - 1e-3 and vy0 >= 0.5 - 1e-3
    assert vx1 <= res.board_w_mm - 0.5 + 1e-3 and vy1 <= res.board_h_mm - 0.5 + 1e-3
    assert vtt_zones[0].outline.area < 0.20 * res.board_w_mm * res.board_h_mm

    if check_drc:
        assert res.drc_errors == 0
        assert res.drc_unconnected == 223


def test_universal_compactor_reshapes_gr_poly_and_gr_line_edge_cuts(tmp_path: Path) -> None:
    # 1. Replace gr_rect Edge.Cuts with gr_poly Edge.Cuts
    ast_poly = copy.deepcopy(loads_sexp(SOURCE_PCB.read_text(encoding="utf-8")))
    for idx, child in enumerate(ast_poly):
        if isinstance(child, list) and child and symbol_name(child[0]) == "gr_rect":
            lyr = find_child(child, "layer")
            if lyr and _as_str(lyr[1]) == "Edge.Cuts":
                ast_poly[idx] = [
                    Symbol("gr_poly"),
                    [
                        Symbol("pts"),
                        [Symbol("xy"), 0.0, 0.0],
                        [Symbol("xy"), 72.0, 0.0],
                        [Symbol("xy"), 72.0, 64.0],
                        [Symbol("xy"), 0.0, 64.0],
                    ],
                    [Symbol("stroke"), [Symbol("width"), 0.1], [Symbol("type"), Symbol("default")]],
                    [Symbol("fill"), Symbol("none")],
                    [Symbol("layer"), "Edge.Cuts"],
                ]
                break
    src_poly = tmp_path / "src_poly_edge.kicad_pcb"
    src_poly.write_text(dumps_sexp(ast_poly) + "\n", encoding="utf-8")
    out_poly = tmp_path / "out_poly_edge.kicad_pcb"
    res_poly = compact_placement_universal(src_poly, out_poly, run_drc=False)
    out_poly_ast = loads_sexp(out_poly.read_text(encoding="utf-8"))
    polys = [
        p
        for p in find_all_children(out_poly_ast, "gr_poly")
        if _as_str(find_child(p, "layer")[1]) == "Edge.Cuts"
    ]
    assert len(polys) == 1
    assert read_kicad_pcb(out_poly).outline.bounds == pytest.approx(
        (0.0, 0.0, res_poly.board_w_mm, res_poly.board_h_mm),
        abs=1e-3,
    )

    # 2. Replace gr_rect Edge.Cuts with 4 closed gr_line segments
    ast_lines = copy.deepcopy(loads_sexp(SOURCE_PCB.read_text(encoding="utf-8")))
    for idx, child in enumerate(ast_lines):
        if isinstance(child, list) and child and symbol_name(child[0]) == "gr_rect":
            lyr = find_child(child, "layer")
            if lyr and _as_str(lyr[1]) == "Edge.Cuts":
                del ast_lines[idx]
                for k, ((x0, y0), (x1, y1)) in enumerate(
                    [((0.0, 0.0), (72.0, 0.0)), ((72.0, 0.0), (72.0, 64.0)), ((72.0, 64.0), (0.0, 64.0)), ((0.0, 64.0), (0.0, 0.0))]
                ):
                    ast_lines.insert(
                        idx + k,
                        [
                            Symbol("gr_line"),
                            [Symbol("start"), x0, y0],
                            [Symbol("end"), x1, y1],
                            [Symbol("stroke"), [Symbol("width"), 0.1], [Symbol("type"), Symbol("default")]],
                            [Symbol("layer"), "Edge.Cuts"],
                        ],
                    )
                break
    src_lines = tmp_path / "src_lines_edge.kicad_pcb"
    src_lines.write_text(dumps_sexp(ast_lines) + "\n", encoding="utf-8")
    out_lines = tmp_path / "out_lines_edge.kicad_pcb"
    res_lines = compact_placement_universal(src_lines, out_lines, run_drc=False)
    out_lines_ast = loads_sexp(out_lines.read_text(encoding="utf-8"))
    lines = [
        ln
        for ln in find_all_children(out_lines_ast, "gr_line")
        if _as_str(find_child(ln, "layer")[1]) == "Edge.Cuts"
    ]
    assert len(lines) == 4
    assert read_kicad_pcb(out_lines).outline.bounds == pytest.approx(
        (0.0, 0.0, res_lines.board_w_mm, res_lines.board_h_mm),
        abs=1e-3,
    )


