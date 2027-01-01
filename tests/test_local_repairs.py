"""Regression tests for differential and single-ended local repairs."""

from pathlib import Path

import pytest
import shapely as shp

from ddr_router import MemoryDesign
from ddr_router.api import _prepare
from ddr_router.model.geometry import Point2D, TraceSegment, Via
from ddr_router.xp.accordion_tuner import VectorizedSpace
from ddr_router.xp.clock_trim import _coalesce, _parallel_fold
from ddr_router.xp.impedance_trim import adjust_se_widths
from ddr_router.xp.local_detour import _grid_path, repair_crossings
from ddr_router.xp.types import XPConfig


@pytest.fixture
def breakout(tmp_path):
    design = MemoryDesign.load(Path(__file__).parents[1] / "examples/interfaces/custom_x8.yaml")
    pcb = design.write_pcb(tmp_path / "source.kicad_pcb")
    _, cfg, board = _prepare(pcb, design.interface)
    return board, cfg, XPConfig.from_router_config(cfg)


@pytest.mark.parametrize("reverse", (False, True))
def test_parallel_clock_fold_keeps_anchors_and_equal_length(breakout, reverse):
    board, cfg, xcfg = breakout
    layer = "F.Cu"
    pair = board.ddr_groups.clock_pairs[0]
    width = cfg.diff_width(layer)
    step = width + cfg.diff_gap(layer)
    p = TraceSegment(pair.pos_net_id, layer, Point2D(5, 10), Point2D(11, 10), width)
    ends = [Point2D(5, 10 + step), Point2D(11, 10 + step)]
    n = TraceSegment(pair.neg_net_id, layer, *ends[::(-1 if reverse else 1)], width)
    space = VectorizedSpace(board, [p, n], [])
    removed = {0, 1}
    gain, new = _parallel_fold(p, n, 1.6, space, removed, cfg, xcfg)
    assert gain == pytest.approx(1.6, abs=0.005)
    for original in (p, n):
        edges = [e for e in new if e.net_id == original.net_id]
        assert edges[0].start == original.start and edges[-1].end == original.end
        assert all(a.end == b.start for a, b in zip(edges, edges[1:]))
        assert all(s.width_mm == width and s.layer == layer for s in edges)
        assert sum(e.length_mm for e in edges) == pytest.approx(original.length_mm + gain, abs=1e-5)
    blocked = VectorizedSpace(board, [p, n], [], keepouts=[shp.box(4.0, 7.5, 12, 12.5)])
    assert _parallel_fold(p, n, 1.6, blocked, removed, cfg, xcfg) is None


def test_merge_stops_at_branch_and_layer_change(breakout):
    b, cfg, _ = breakout
    n = b.net_name_to_id["ca0"]
    segments = [TraceSegment(n, "B.Cu", Point2D(x, 10), Point2D(x+1, 10), 0.14)
                for x in (4, 5, 6, 7)]
    branch = TraceSegment(n, "B.Cu", Point2D(6, 10), Point2D(6, 11), 0.14)
    via = Via(n, Point2D(7, 10), 0.4, 0.2)
    merged = _coalesce(b, [*segments, branch], [via], n)
    assert len(merged) == 4 and branch in merged
    assert sorted(s.length_mm for s in merged) == [1, 1, 1, 2]


def test_crossing_detour_preserves_anchors_and_locks(breakout):
    b, cfg, xcfg = breakout
    first = TraceSegment(b.net_name_to_id["ca0"], "B.Cu", Point2D(6, 10), Point2D(10, 10), .14)
    second = TraceSegment(b.net_name_to_id["ca1"], "B.Cu", Point2D(8, 9), Point2D(8, 11), .14)
    original = [first, second]
    if VectorizedSpace(b, original, []).native is None:
        pytest.skip("native clearance library unavailable")
    assert repair_crossings(b, original, [], xcfg, locked={first.net_id}) == original
    result = repair_crossings(b, original, [], xcfg)
    traces = []
    for edge in original:
        chain = [s for s in result if s.net_id == edge.net_id]
        assert {chain[0].start, chain[-1].end} == {edge.start, edge.end}
        assert all(a.end == z.start for a, z in zip(chain, chain[1:]))
        traces.append(shp.union_all([s.to_copper_polygon() for s in chain]))
    assert traces[0].distance(traces[1]) >= xcfg.min_clearance_mm
    assert _grid_path([False]*25, 5, 6, 18) is None


def test_restore_width_preserves_ground_via_clearance(breakout):
    b, cfg, xcfg = breakout
    seg = TraceSegment(b.net_name_to_id["b0"], "F.Cu", Point2D(4, 9), Point2D(11, 9), 0.09)
    via = Via(b.net_name_to_id["GND"], Point2D(7, 9.35), 0.4, 0.2)
    parts = adjust_se_widths(b, [seg], [via], cfg, target_pct=95.0, fine=True)
    assert parts[0].start == seg.start and parts[-1].end == seg.end
    assert sum(p.length_mm for p in parts) == pytest.approx(seg.length_mm)
    assert max(s.width_mm for s in parts) > seg.width_mm
    for s in parts:
        distance = s.to_centerline().distance(shp.Point(via.pos.as_tuple())) - s.width_mm / 2
        assert distance >= max(xcfg.min_via_hole_clearance_mm + via.drill_mm / 2,
                              xcfg.min_clearance_mm + via.pad_mm / 2)
