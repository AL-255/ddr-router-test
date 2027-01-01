"""Native pair search, plane masks and large-coordinate broad phases."""
from types import SimpleNamespace

import numpy as np
import pytest
import shapely as shp

from ddr_router.model.geometry import Point2D
from ddr_router.xp.diff_pair_backbone import _BackboneCollisionChecker
from ddr_router.xp.native_clearance import RailClearance
from ddr_router.xp.spatial import BoundsIndex


def rails(geo):
    checker = SimpleNamespace(_items_by_layer={"B.Cu": [(7, "segment", geo)]},
                              _all_vias=[], min_cu_clr=.1, min_hole_clr=.2)
    ends = [Point2D(x, y) for x in (-4., 4.) for y in (-.15, .15)]
    return RailClearance.create(checker, "B.Cu", ends, .06, .18, .42)


def test_obstacles_crossing_a_large_window():
    index = BoundsIndex()
    index.add(1, -1e10, -1e9, 1e10, 1e9)
    index.add(2, 0, 0, 1, 1)
    assert len(index.bins) == 4
    assert index.copy().query(-1e9, -1e8, 1e9, 1e8, 0.1) == [1, 2]
    assert index.query(2e10, 0, 2e10, 1, 0.1) == []
    rail = rails(shp.LineString([(-1e10, 0), (1e10, 0)]))
    assert rail.margin(1, -1, 1, 1, 3, 4, 0) < 0
    assert rail.margin(1, -1e10, 1, 1e10, 3, 4, 0) < 0
    assert rail.margin(1, 5, 3, 5, 3, 4, 0) == .42


def test_plane_mask_matches_midpoints_with_holes():
    shape = shp.box(-1, -2, 4, 5).difference(shp.box(0, -1, 2, 4))
    checker = SimpleNamespace(in2_solid_poly=shape, _plane_cache=None)
    bounds = (-5, -4, 8, 10)
    mask = _BackboneCollisionChecker.plane_mask(checker, bounds, .5)
    assert mask is _BackboneCollisionChecker.plane_mask(checker, bounds, .5)
    for j, i in np.ndindex(mask.shape):
        assert mask[j, i] == shape.covers(shp.Point(-2.5+i*.25, -2+j*.25))


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("run", [1, 2])
def test_pair_path_portals_turns_costs_and_fallback(monkeypatch, sign, run):
    monkeypatch.delenv("DDR_ROUTER_PYTHON_PAIR", raising=False)
    rail = rails(shp.Point(4, 4))
    args = dict(bounds=(-20, -20, 20, 20), safe_rect=(-5., -5., 5., 5.),
                step=.25, half=.15, pos=1, neg=2,
                starts=[(-16, 0, 0, sign, 0.)], goals=[(16, 0, 0, sign, 0.)],
                guides=[], source=[], foreign=[], banned=[], plane=None, min_run=run)

    def search(**kwargs):
        return rail.pair_path(**(args | kwargs))

    direct = search()
    assert direct == [(x, 0, 0, sign, 1 if x == -16 else 2) for x in range(-16, 17)]
    assert search(goals=[(16, 0, 0, -sign, 0.)]) == []
    assert search(limit=3) == []
    assert search(safe_rect=None) is None
    assert search(safe_rect=(-5., -.1, 5., .1)) == []
    assert bool(search(banned=[(-16, 0, 0)])) == (run == 1)
    mask = np.ones((81, 81), dtype=np.uint8)
    mask[32:49, 29:52] = 0
    for path in (search(banned=[(0, 0, 0)]), search(plane=mask),
                 search(guides=[(-4., 1., 4., 1.5, 60., 0.)]),
                 search(foreign=[(-1., -1., 1., 1.)])):
        assert path and path != direct
        assert path[0] == direct[0] and path[-1][:4] == direct[-1][:4]
        for a, b in zip(path, path[1:]):
            assert b[3] == sign
            if a[2] != b[2]:
                assert a[4] >= run
                assert (a[2]-b[2]) % 8 in (1, 7)
    with pytest.raises(ValueError):
        search(plane=mask[:8])
    with pytest.raises(ValueError):
        search(starts=[(0, 0, 8, sign, 0.)])
    monkeypatch.setenv("DDR_ROUTER_PYTHON_PAIR", "1")
    assert search() is None
