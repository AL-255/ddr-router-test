"""Unit and integration tests for ddr_router.eval.placement_density."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from ddr_router.eval.placement_density import (
    compute_placement_density_score,
    evaluate_placement_density,
    extract_edge_cuts_polygon,
    extract_footprint_courtyard,
)
from ddr_router.eval.types import PlacementDensityMetrics
from ddr_router.io.kicad_reader import read_kicad_pcb
from ddr_router.io.sexp_codec import find_all_children, loads_sexp
from ddr_router.model.board import Footprint, Pad
from ddr_router.model.geometry import Point2D

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_pcb_text(edge_cuts: str, footprints: str, nets: str = '(net 0 "") (net 1 "DDR_DQ0")') -> str:
    return f"""(kicad_pcb (version 20241229) (generator "pytest")
  (general (thickness 1.6))
  (layers
    (0 "F.Cu" signal)
    (31 "B.Cu" signal)
    (36 "B.SilkS" user)
    (37 "F.SilkS" user)
    (44 "Edge.Cuts" user)
    (46 "B.CrtYd" user)
    (47 "F.CrtYd" user)
    (48 "B.Fab" user)
    (49 "F.Fab" user)
  )
  {nets}
  {edge_cuts}
  {footprints}
)"""


def _fp_rect(
    ref: str,
    layer: str,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    rot: float = 0.0,
    crtyd_layer: str | None = None,
    lib: str = "Test:PKG",
    pad_net_id: int = 1,
    pad_net_name: str = "DDR_DQ0",
) -> str:
    c_lyr = crtyd_layer or ("B.CrtYd" if layer == "B.Cu" else "F.CrtYd")
    hw, hh = w / 2.0, h / 2.0
    return f"""(footprint "{lib}" (layer "{layer}")
    (at {x} {y} {rot})
    (property "Reference" "{ref}" (at 0 0 0) (layer "F.SilkS"))
    (fp_rect (start {-hw} {-hh}) (end {hw} {hh}) (layer "{c_lyr}"))
    (pad "1" smd rect (at 0 0) (size 0.5 0.5) (layers "{layer}") (net {pad_net_id} "{pad_net_name}"))
  )"""


def test_edge_cuts_formats(tmp_path: Path) -> None:
    # 1. gr_rect
    rect_ast = loads_sexp(_make_pcb_text('(gr_rect (start 0 0) (end 40 25) (layer "Edge.Cuts"))', ""))
    rect_poly = extract_edge_cuts_polygon(rect_ast)
    assert rect_poly is not None
    assert math.isclose(rect_poly.area, 1000.0, rel_tol=1e-4)

    # 2. gr_line loop (with slight 0.005 mm gap to test snap recovery)
    lines = """
      (gr_line (start 0 0) (end 20 0) (layer "Edge.Cuts"))
      (gr_line (start 20.005 0) (end 20 15) (layer "Edge.Cuts"))
      (gr_line (start 20 15) (end 0 15) (layer "Edge.Cuts"))
      (gr_line (start 0 15) (end 0 0) (layer "Edge.Cuts"))
    """
    line_poly = extract_edge_cuts_polygon(loads_sexp(_make_pcb_text(lines, "")))
    assert line_poly is not None
    assert math.isclose(line_poly.area, 300.0, rel_tol=1e-3)

    # 3. gr_poly (non-rectangular L-shape: 20x20 minus 10x10 = 300 mm^2)
    l_shape = """
      (gr_poly (pts (xy 0 0) (xy 20 0) (xy 20 10) (xy 10 10) (xy 10 20) (xy 0 20)) (layer "Edge.Cuts"))
    """
    l_poly = extract_edge_cuts_polygon(loads_sexp(_make_pcb_text(l_shape, "")))
    assert l_poly is not None
    assert math.isclose(l_poly.area, 300.0, rel_tol=1e-4)

    # 4. Rounded rectangle via gr_line + gr_arc (20x20 with R=2 corners: 400 - (4 - pi)*4)
    r = 2.0
    m = r * (1.0 - math.sqrt(0.5))
    rounded = f"""
      (gr_line (start {r} 0) (end {20 - r} 0) (layer "Edge.Cuts"))
      (gr_arc (start {20 - r} 0) (mid {20 - m} {m}) (end 20 {r}) (layer "Edge.Cuts"))
      (gr_line (start 20 {r}) (end 20 {20 - r}) (layer "Edge.Cuts"))
      (gr_arc (start 20 {20 - r}) (mid {20 - m} {20 - m}) (end {20 - r} 20) (layer "Edge.Cuts"))
      (gr_line (start {20 - r} 20) (end {r} 20) (layer "Edge.Cuts"))
      (gr_arc (start {r} 20) (mid {m} {20 - m}) (end 0 {20 - r}) (layer "Edge.Cuts"))
      (gr_line (start 0 {20 - r}) (end 0 {r}) (layer "Edge.Cuts"))
      (gr_arc (start 0 {r}) (mid {m} {m}) (end {r} 0) (layer "Edge.Cuts"))
    """
    rnd_poly = extract_edge_cuts_polygon(loads_sexp(_make_pcb_text(rounded, "")))
    assert rnd_poly is not None
    expected_area = 400.0 - (4.0 - math.pi) * (r * r)
    assert math.isclose(rnd_poly.area, expected_area, rel_tol=0.01)

    # Verify full evaluate_placement_density works on polygon Edge.Cuts
    pcb = tmp_path / "l_shape.kicad_pcb"
    pcb.write_text(_make_pcb_text(l_shape, _fp_rect("U1", "F.Cu", 5.0, 5.0, 6.0, 6.0)), encoding="utf-8")
    m_res = evaluate_placement_density(pcb)
    assert isinstance(m_res, PlacementDensityMetrics)
    assert math.isclose(m_res.board_area_mm2, 300.0, rel_tol=1e-3)
    assert math.isclose(m_res.board_placement_density_pct, 12.0, rel_tol=1e-3)


def test_courtyard_fallback_hierarchy() -> None:
    def _parse_single_fp(fp_text: str) -> tuple[object, str]:
        ast = loads_sexp(_make_pcb_text('(gr_rect (start 0 0) (end 20 20) (layer "Edge.Cuts"))', fp_text))
        fp_node = find_all_children(ast, "footprint")[0]
        pads = [
            Pad("U1", "1", "smd", "rect", Point2D(10.0, 10.0), Point2D(0.0, 0.0), (1.0, 1.0), 0.0, ("F.Cu",), 1, "DDR_DQ0")
        ]
        return extract_footprint_courtyard(fp_node, Point2D(10.0, 10.0), 0.0, pads)

    # CrtYd beats Fab and SilkS
    fp_all = """(footprint "T:A" (layer "F.Cu") (at 10 10 0)
      (fp_rect (start -4 -4) (end 4 4) (layer "F.CrtYd"))
      (fp_rect (start -3 -3) (end 3 3) (layer "F.Fab"))
      (fp_rect (start -2 -2) (end 2 2) (layer "F.SilkS"))
    )"""
    poly, src = _parse_single_fp(fp_all)
    assert src == "CrtYd" and math.isclose(poly.area, 64.0, rel_tol=1e-4)  # type: ignore[union-attr]

    # Fab beats SilkS
    fp_fab = """(footprint "T:B" (layer "F.Cu") (at 10 10 0)
      (fp_rect (start -3 -3) (end 3 3) (layer "F.Fab"))
      (fp_rect (start -2 -2) (end 2 2) (layer "F.SilkS"))
    )"""
    poly, src = _parse_single_fp(fp_fab)
    assert src == "Fab" and math.isclose(poly.area, 36.0, rel_tol=1e-4)  # type: ignore[union-attr]

    # SilkS beats Pads
    fp_silk = """(footprint "T:C" (layer "F.Cu") (at 10 10 0)
      (fp_rect (start -2 -2) (end 2 2) (layer "F.SilkS"))
    )"""
    poly, src = _parse_single_fp(fp_silk)
    assert src == "SilkS" and math.isclose(poly.area, 16.0, rel_tol=1e-4)  # type: ignore[union-attr]

    # Pads fallback (1x1 pad + 0.25 margin each side => 1.5x1.5 = 2.25)
    fp_pads = '(footprint "T:D" (layer "F.Cu") (at 10 10 0))'
    poly, src = _parse_single_fp(fp_pads)
    assert src == "Pads" and math.isclose(poly.area, 2.25, rel_tol=1e-4)  # type: ignore[union-attr]


def test_double_sided_stacking_exceeds_100pct_without_overlap(tmp_path: Path) -> None:
    edge = '(gr_rect (start 0 0) (end 10 10) (layer "Edge.Cuts"))'
    # Two 8x8 footprints stacked directly opposite on F.Cu and B.Cu (rotated 45 and 0 deg)
    fps = (
        _fp_rect("U1", "F.Cu", 5.0, 5.0, 8.0, 8.0, rot=0.0)
        + _fp_rect("U2", "B.Cu", 5.0, 5.0, 8.0, 8.0, rot=0.0)
    )
    pcb = tmp_path / "double_sided.kicad_pcb"
    pcb.write_text(_make_pcb_text(edge, fps), encoding="utf-8")

    m = evaluate_placement_density(pcb)
    assert m.fcu_footprint_count == 1
    assert m.bcu_footprint_count == 1
    assert math.isclose(m.component_courtyard_area_fcu_mm2, 64.0, rel_tol=1e-4)
    assert math.isclose(m.component_courtyard_area_bcu_mm2, 64.0, rel_tol=1e-4)
    assert math.isclose(m.component_courtyard_area_total_mm2, 128.0, rel_tol=1e-4)
    assert math.isclose(m.component_projected_footprint_area_mm2, 64.0, rel_tol=1e-4)
    assert m.board_placement_density_pct > 100.0
    assert math.isclose(m.board_placement_density_pct, 128.0, rel_tol=1e-4)
    assert math.isclose(m.projected_placement_density_pct, 64.0, rel_tol=1e-4)
    assert m.courtyard_overlap_mm2 == 0.0
    assert m.courtyard_overlap_pairs == 0


def test_same_side_overlap_and_rotation_penalized(tmp_path: Path) -> None:
    edge = '(gr_rect (start 0 0) (end 30 20) (layer "Edge.Cuts"))'
    clean_fps = (
        _fp_rect("U1", "F.Cu", 7.0, 10.0, 8.0, 6.0, rot=90.0)
        + _fp_rect("U2", "F.Cu", 18.0, 10.0, 8.0, 6.0, rot=0.0)
    )
    overlap_fps = (
        _fp_rect("U1", "F.Cu", 10.0, 10.0, 8.0, 6.0, rot=0.0)
        + _fp_rect("U2", "F.Cu", 15.0, 10.0, 8.0, 6.0, rot=0.0)
    )
    pcb_clean = tmp_path / "clean.kicad_pcb"
    pcb_ov = tmp_path / "overlap.kicad_pcb"
    pcb_clean.write_text(_make_pcb_text(edge, clean_fps), encoding="utf-8")
    pcb_ov.write_text(_make_pcb_text(edge, overlap_fps), encoding="utf-8")

    m_clean = evaluate_placement_density(pcb_clean)
    m_ov = evaluate_placement_density(pcb_ov)

    assert m_clean.courtyard_overlap_pairs == 0
    assert m_clean.courtyard_overlap_mm2 == 0.0
    assert math.isclose(m_clean.component_courtyard_area_fcu_mm2, 96.0, rel_tol=1e-4)
    assert m_ov.courtyard_overlap_pairs == 1
    assert math.isclose(m_ov.courtyard_overlap_mm2, 18.0, rel_tol=1e-3)
    assert m_clean.placement_density_score_100 > m_ov.placement_density_score_100


def test_score_monotonicity_synthetic() -> None:
    loose = compute_placement_density_score(
        board_placement_density_pct=20.0,
        projected_placement_density_pct=20.0,
        placement_hull_density_pct=30.0,
        active_pin_density_per_cm2=4.0,
        ctrl_to_dram_min_gap_mm=12.0,
        dram_c2c_pitch_mm=22.0,
        courtyard_overlap_mm2=0.0,
        courtyard_overlap_pairs=0,
    )
    medium = compute_placement_density_score(
        board_placement_density_pct=40.0,
        projected_placement_density_pct=39.0,
        placement_hull_density_pct=55.0,
        active_pin_density_per_cm2=7.5,
        ctrl_to_dram_min_gap_mm=4.0,
        dram_c2c_pitch_mm=15.0,
        courtyard_overlap_mm2=0.0,
        courtyard_overlap_pairs=0,
    )
    tight = compute_placement_density_score(
        board_placement_density_pct=60.0,
        projected_placement_density_pct=58.0,
        placement_hull_density_pct=72.0,
        active_pin_density_per_cm2=11.0,
        ctrl_to_dram_min_gap_mm=0.6,
        dram_c2c_pitch_mm=11.4,
        courtyard_overlap_mm2=0.0,
        courtyard_overlap_pairs=0,
    )
    double_sided = compute_placement_density_score(
        board_placement_density_pct=115.0,
        projected_placement_density_pct=75.0,
        placement_hull_density_pct=85.0,
        active_pin_density_per_cm2=18.0,
        ctrl_to_dram_min_gap_mm=0.5,
        dram_c2c_pitch_mm=10.5,
        courtyard_overlap_mm2=0.0,
        courtyard_overlap_pairs=0,
    )
    assert 0.0 < loose < medium < tight < double_sided <= 100.0


def test_real_boards_kintex7_monotonicity_and_zynq() -> None:
    k7_boards = {
        "58x55": REPO_ROOT / "baseline_codex" / "kintex7" / "compact" / "results" / "58x55" / "routed.kicad_pcb",
        "72x64": REPO_ROOT / "baseline_codex" / "kintex7" / "compact" / "results" / "72x64" / "routed.kicad_pcb",
        "80x68": REPO_ROOT / "baseline_codex" / "kintex7" / "compact" / "results" / "80x68" / "routed.kicad_pcb",
        "108x80": REPO_ROOT / "examples" / "kintex7_7k325t_4x_ddr3_routed_flyby.kicad_pcb",
    }
    for name, path in k7_boards.items():
        if not path.exists():
            pytest.skip(f"Missing real board fixture {name}: {path}")

    res = {name: evaluate_placement_density(path) for name, path in k7_boards.items()}

    # All real boards must be overlap-free (opposite-side R_VTT stacking is valid!)
    for name, m in res.items():
        assert m.courtyard_overlap_mm2 == 0.0, f"{name} reported illegal courtyard overlap"
        assert m.courtyard_overlap_pairs == 0, f"{name} reported illegal overlap pairs"
        assert m.active_pin_count == 338, f"{name} unexpected active DDR pin count: {m.active_pin_count}"
        assert m.bcu_footprint_count == 13, f"{name} unexpected B.Cu count"

    # Strict monotonicity: 58x55 > 72x64 > 80x68 > 108x80
    assert res["58x55"].placement_density_score_100 > res["72x64"].placement_density_score_100
    assert res["72x64"].placement_density_score_100 > res["80x68"].placement_density_score_100
    assert res["80x68"].placement_density_score_100 > res["108x80"].placement_density_score_100

    assert res["58x55"].board_placement_density_pct > res["72x64"].board_placement_density_pct
    assert res["72x64"].board_placement_density_pct > res["80x68"].board_placement_density_pct
    assert res["80x68"].board_placement_density_pct > res["108x80"].board_placement_density_pct

    assert res["58x55"].projected_placement_density_pct > res["72x64"].projected_placement_density_pct
    assert res["72x64"].projected_placement_density_pct > res["80x68"].projected_placement_density_pct
    assert res["80x68"].projected_placement_density_pct > res["108x80"].projected_placement_density_pct

    assert res["58x55"].placement_hull_density_pct > res["72x64"].placement_hull_density_pct
    assert res["72x64"].placement_hull_density_pct > res["80x68"].placement_hull_density_pct
    assert res["80x68"].placement_hull_density_pct > res["108x80"].placement_hull_density_pct

    assert res["58x55"].active_pin_density_per_cm2 > res["72x64"].active_pin_density_per_cm2
    assert res["72x64"].active_pin_density_per_cm2 > res["80x68"].active_pin_density_per_cm2
    assert res["80x68"].active_pin_density_per_cm2 > res["108x80"].active_pin_density_per_cm2

    assert res["58x55"].dram_c2c_pitch_mm < res["72x64"].dram_c2c_pitch_mm
    assert res["72x64"].dram_c2c_pitch_mm < res["80x68"].dram_c2c_pitch_mm
    assert res["80x68"].dram_c2c_pitch_mm < res["108x80"].dram_c2c_pitch_mm

    # Pre-parsed BoardModel reuse must match standalone parsing 1:1
    board_58 = read_kicad_pcb(k7_boards["58x55"])
    res_58_cached = evaluate_placement_density(k7_boards["58x55"], board=board_58)
    assert res_58_cached == res["58x55"]

    # Zynq-7020 smoke test (baseline vs xp)
    zynq_base = REPO_ROOT / "baseline" / "zynq7020_ddr3_baseline.kicad_pcb"
    zynq_xp = REPO_ROOT / "examples" / "zynq7020_ddr3_routed_flyby.kicad_pcb"
    if zynq_base.exists() and zynq_xp.exists():
        zb = evaluate_placement_density(zynq_base)
        zx = evaluate_placement_density(zynq_xp)
        assert zb.courtyard_overlap_pairs == 0 and zx.courtyard_overlap_pairs == 0
        assert zb.active_pin_count == 196 and zx.active_pin_count == 196
        assert math.isclose(zb.dram_c2c_pitch_mm, 26.0, abs_tol=0.05)
        assert math.isclose(zx.dram_c2c_pitch_mm, 26.0, abs_tol=0.05)
        assert zb.footprint_count == 65 and zx.footprint_count == 55
