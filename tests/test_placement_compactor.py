"""Unit and real-board integration tests for the lossless Zynq-7020 placement compactor."""

from __future__ import annotations

from pathlib import Path

import pytest

from ddr_router.eval.placement_density import evaluate_placement_density
from ddr_router.io.kicad_reader import read_kicad_pcb
from ddr_router.io.sexp_codec import find_all_children, find_child, loads_sexp
from ddr_router.verify.kicad_drc import find_kicad_cli, run_kicad_drc
from ddr_router.xp.placement_compactor import (
    DEFAULT_COMPACT_PRESETS,
    U1_CLUSTER_REFS,
    U2_CLUSTER_REFS,
    U3_CLUSTER_REFS,
    compact_zynq7020_placement,
    compute_elastic_channel_demand,
    solve_elastic_compact_offsets,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SOURCE_PCB = REPO_ROOT / "examples" / "zynq7020_ddr3_unrouted.kicad_pcb"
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

