"""Geometry and native-export checks for the terminated four-memory row."""
from dataclasses import replace
from pathlib import Path

import pytest

from ddr_router.api import _prepare
from ddr_router.model.geometry import Point2D
from ddr_router.xp.accordion_tuner import measure_em_uncontrolled_sink_paths
from ddr_router.xp.native_router import export_board_spec
from ddr_router.xp.row_bus import plan_memory_row
from ddr_router.xp.row_feeds import plan_row_feeds
from ddr_router.xp.row_route import _strobes
from ddr_router.xp.row_spacing import spaced_row

ROOT = Path(__file__).resolve().parents[1] / "examples"


@pytest.fixture(scope="module")
def setup():
    _, cfg, board = _prepare(ROOT / "experimental/kintex7_4layer_placed.kicad_pcb",
                             ROOT / "interfaces/kintex7_4layer.yaml")
    topo = cfg.topology.addr_cmd_ctrl_clock
    row = plan_memory_row(board, topo.dram_order)
    assert row is not None
    return board, cfg, row


def test_shared_row_reaches_every_pin(setup):
    board, _, row = setup
    assert board.outline.area < 6400
    assert len(row.taps) == 27
    assert row.obstacles
    assert len(row.centers) == 4
    assert len(row.copper().vias) == 108
    result = spaced_row(board, row)
    assert result is not None
    for net in row.taps:
        pads = board.get_pads_by_net(net)
        assert sum(len(board.footprints[p.footprint_ref].pads) == 2 for p in pads) == 1
        points = {pt for s in result.segments if s.net_id == net for pt in [s.start, s.end]}
        assert all(p.pos in points for p in pads if p.footprint_ref != "U1")
    with pytest.raises(ValueError):
        spaced_row(board, row, minimum=17)


def test_irregular_row_declines(setup):
    board, _, row = setup
    assert plan_memory_row(board, list(row.refs[1:2])) is None
    assert plan_memory_row(board, [row.refs[i] for i in (0, 2, 3)]) is None
    assert plan_row_feeds(board, replace(row, refs=row.refs[:3]), "U1") is None
    assert plan_row_feeds(board, row, "missing") is None


def test_controller_feeds_preserve_bus_obstacles(setup, tmp_path):
    board, cfg, row = setup
    feeds = plan_row_feeds(board, row, cfg.topology.addr_cmd_ctrl_clock.source_ref)
    assert feeds is not None
    assert len(feeds.exits) == len(set(feeds.exits.values())) == 25
    sol = feeds.solution
    assert len(sol.vias) == 139
    target = tmp_path / "board.txt"
    kwargs = dict(locked_net_ids=sol.routed_net_ids, locked_segments=sol.segments, locked_vias=sol.vias)
    export_board_spec(board, target, feeder_exits=feeds.exits, **kwargs)
    records = [s.split() for s in target.read_text().splitlines()]
    nets = {int(v[1]): v for v in records if v[0] == "net"}
    assert len(nets) == 113
    for nid, pt in feeds.exits.items():
        assert nets[nid][5] == "2"
        assert list(map(int, nets[nid][-3:])) == [round(pt.x*10), round(pt.y*10), 0]
        assert any(v[:3] == ["fixed", "0", str(nid)] for v in records)
    nid = next(iter(feeds.exits))
    with pytest.raises(ValueError, match="terminate"):
        export_board_spec(board, target, feeder_exits={nid: Point2D(1, 1)}, **kwargs)
    with pytest.raises(ValueError, match="unlocked"):
        export_board_spec(board, target, feeder_exits={-1: Point2D(1, 1)}, **kwargs)


@pytest.mark.parametrize("compact", [False, True])
def test_staged_strobes_have_equal_vias_and_lengths(setup, compact):
    board, cfg, row = setup
    src = cfg.topology.addr_cmd_ctrl_clock.source_ref
    sol = plan_row_feeds(board, row, src).solution
    assert _strobes(board, cfg, row, sol, src, compact_escapes=compact)
    if compact:
        from ddr_router.xp.sink_trim import trim_sink_lengths

        sol.segments = trim_sink_lengths(
            board, sol.segments, sol.vias, cfg, restore_widths=False, pair_limit_ps=2,
        )
    assert len(sol.routed_net_ids) == 18
    paths = measure_em_uncontrolled_sink_paths(board, sol.segments, sol.vias, cfg)
    for lane in board.ddr_groups.byte_lanes.values():
        pair = lane.dqs_pair
        p, n = pair.pos_net_id, pair.neg_net_id
        for net in (p, n):
            assert sum(v.net_id == net for v in sol.vias) == 2
        lengths = [sum(s.length_mm for s in sol.segments if s.net_id == net) for net in (p, n)]
        for net, length in zip((p, n), lengths):
            delay, distance, vias = paths[net][lane.dram_ref]
            assert distance == pytest.approx(length, abs=.005)
            assert vias == 2
            assert delay > 0
        assert abs(lengths[0] - lengths[1]) < (.25 if compact else .04)
