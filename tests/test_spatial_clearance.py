"""Regression checks for native clearance, including rotated SMD pads."""
from types import SimpleNamespace

import numpy as np
import pytest
import shapely as shp
from shapely import affinity

from ddr_router.model.geometry import Point2D, TraceSegment
from ddr_router.xp.native_clearance import NativeClearance, RailClearance, bridge_path, tree_branch
from ddr_router.xp.spatial import BoundsIndex


def test_moving_index_across_origin():
    index = BoundsIndex()
    index.add(7, -1.15, -0.15, -1.0, 0.5)
    assert index.query(-0.9, -0.02, -0.2, 0, 0.11) == [7]
    index.add(7, 2, 2, 4.5, 2)
    assert index.query(2, 2, 4, 3, 0.05) == [7]
    trial = index.copy()
    trial.add(8, 1.5, 2, 3, 2)
    assert trial.query(1, 2, 4, 3, 0.05) == [7, 8]
    assert index.query(1, 2, 4, 3, 0.05) == [7]


def test_segment_query_includes_copper_width_without_visiting_empty_bins():
    index = BoundsIndex()
    index.add(1, -1.1, 1.01, -.1, 1.1)
    index.add(2, -1.1, 2.01, -.1, 2.1)
    trace = TraceSegment(9, "F.Cu", Point2D(1e9, .75), Point2D(-1e9, .75), .36)
    assert index.near_segment(trace, .1) == [1]
    assert index.near_segment(trace, 0) == []
    index.add_segment(3, trace)
    assert len(index.bins) == 4
    assert index.query(-.2, .66, .2, .7, 0) == [3]


def test_native_distance_matches_geos(monkeypatch):
    monkeypatch.delenv("DDR_ROUTER_PYTHON_CLEARANCE", raising=False)
    geos = np.array([
        affinity.rotate(shp.box(-0.41, -0.12, 0.41, 0.12), 32),
        shp.LineString([(1.25, 1.1), (2.55, -0.15)]),
        shp.Point(-1.5, 0.5),
    ])
    checker = NativeClearance.create(geos)
    assert checker is not None
    rng = np.random.default_rng(456)
    ids = np.arange(len(geos))
    gaps = np.array([0.018, 0.09, 0.307])
    paths = rng.uniform(-3, 3, (5000, 4, 2))
    paths[0] = [[0, 0], [0.001, 0], [0.002, 0], [0.002, 0]]
    expected = (shp.distance(shp.linestrings(paths)[:, None], geos) >= gaps).all(axis=1)
    actual = checker.test(paths, ids, gaps)
    assert not actual[0]
    np.testing.assert_array_equal(actual, expected)
    with pytest.raises(ValueError):
        checker.test(paths, np.array([-1]), np.ones(1))


def test_polygon_holes_use_geos():
    ring = shp.box(0, 0, 1, 1).difference(shp.box(0.1, 0.1, 0.9, 0.9))
    assert NativeClearance.create(np.array([ring])) is None


def test_raster_and_branch(monkeypatch):
    monkeypatch.delenv("DDR_ROUTER_PYTHON_CLEARANCE", raising=False)
    obs = NativeClearance.create(np.array([shp.LineString([(0.5, -1), (0.5, 2)])]))
    cost = obs.grid((0., 0.), (11, 11), 0.1, [0], [0.07])
    assert np.all(cost[:, 5] == 255)
    assert not len(tree_branch(cost, 10, [0]))
    np.testing.assert_array_equal(tree_branch(cost, 10, [0, 8]), [8, 9, 10])
    assert not len(tree_branch(cost, 5, [8]))
    with pytest.raises(ValueError):
        tree_branch(cost, 10, [-1])


def test_bridge_requires_two_clear_drill_locations():
    cost = np.zeros((3, 15, 21), dtype=np.uint8)
    cost[0, :, 10] = 255
    cost[2] = 255
    cost[2, 7, [5, 15]] = 0
    start, goal = 7 * 21, 7 * 21 + 20
    assert not len(bridge_path(cost, start, goal, 1, 4, 500))
    path = bridge_path(cost, start, goal, 2, 4, 500)
    layers, y, x = np.unravel_index(path, cost.shape)
    np.testing.assert_array_equal(x[np.nonzero(np.diff(layers))], [5, 15])
    assert np.all(y == 7) and (path[0], path[-1]) == (start, goal)
    assert not len(bridge_path(cost, start, goal, 2, 11, 500))
    with pytest.raises(ValueError):
        bridge_path(cost, -1, goal, 2, 4, 500)


def test_rail_pad_margin(monkeypatch):
    monkeypatch.delenv("DDR_ROUTER_PYTHON_CLEARANCE", raising=False)
    pad = affinity.rotate(shp.box(-0.35, -0.25, 0.35, 0.25), 32)
    checker = SimpleNamespace(_items_by_layer={"F.Cu": [(7, "pad", pad)]},
                              _all_vias=[], min_cu_clr=0.1, min_hole_clr=0.2)
    ends = [Point2D(x, y) for x in (-2., 2.) for y in (0., 0.4)]
    rail = RailClearance.create(checker, "F.Cu", ends, 0.05, 0.2, 0.42)
    assert rail.margin(-2., 0., 2., 0., 1, 2, 0.) < 0
    assert rail.margin(-2., 0., 2., 0., 7, 2, 0.) == pytest.approx(0.42)
    for y in np.linspace(0.6, 1.5, 40):
        expected = pad.distance(shp.LineString([(-2., y), (2., y)])) - 0.05 - 0.12
        assert rail.margin(-2., y, 2., y, 1, 2, 0.) == pytest.approx(min(0.42, expected))
