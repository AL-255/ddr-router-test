"""Float64 accelerator for the accordion tuner's static copper obstacles."""

from __future__ import annotations

import ctypes as ct
import os
import weakref
from functools import lru_cache
from pathlib import Path

import numpy as np
import shapely as shp

from .native_build import build_native


@lru_cache(maxsize=1)
def _load():
    path = build_native(Path(__file__).with_name("spatial_clearance.cpp"), shared=True)
    lib = ct.CDLL(str(path))
    clear = lib.xp_clear_batch
    real = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    integer = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
    mask = np.ctypeslib.ndpointer(dtype=np.bool_, flags="C_CONTIGUOUS")
    clear.argtypes = [
        ct.c_int, ct.c_int, real, ct.c_int, integer, real, integer, real, real, mask,
    ]
    clear.restype = None
    byte = np.ctypeslib.ndpointer(dtype=np.uint8, flags="C_CONTIGUOUS")
    lib.xp_clear_grid.argtypes = [
        ct.c_int, ct.c_int, ct.c_double, ct.c_double, ct.c_double, ct.c_int,
        integer, real, integer, real, real, byte,
    ]
    lib.xp_clear_grid.restype = None
    lib.xp_tree_branch.argtypes = [
        ct.c_int, ct.c_int, byte, ct.c_int, ct.c_int, integer, integer,
    ]
    lib.xp_tree_branch.restype = ct.c_int
    lib.xp_bridge.argtypes = [ct.c_int, ct.c_int, ct.c_int, ct.c_int, byte, ct.c_int,
                              ct.c_int, ct.c_int, ct.c_int, integer]
    lib.xp_bridge.restype = ct.c_int
    lib.xp_rail_create.argtypes = [
        ct.c_int, integer, integer, real, real, real, real, *([ct.c_double] * 4),
    ]
    lib.xp_rail_create.restype = ct.c_void_p
    lib.xp_rail_destroy.argtypes = [ct.c_void_p]
    lib.xp_rail_destroy.restype = None
    lib.xp_rail_margin.argtypes = [
        ct.c_void_p, *([ct.c_double] * 4), ct.c_int, ct.c_int, ct.c_double,
    ]
    lib.xp_rail_margin.restype = ct.c_double
    lib.xp_pair_path.argtypes = [
        ct.c_void_p, integer, real, ct.c_int, real, ct.c_int, real, ct.c_int, integer,
        ct.c_int, ct.c_int, ct.c_int, real, ct.c_int, byte, integer,
    ]
    lib.xp_pair_path.restype = ct.c_int
    return lib


class NativeClearance:
    """Packed static obstacles shared by all bays of one routing pass."""

    @classmethod
    def create(cls, geos: np.ndarray) -> NativeClearance | None:
        if os.getenv("DDR_ROUTER_PYTHON_CLEARANCE") or not len(geos):
            return None
        types = shp.get_type_id(geos)
        if not np.isin(types, [0, 1, 3]).all() or np.any(shp.get_num_interior_rings(geos) > 0):
            return None
        if np.any(shp.is_empty(geos)):
            return None
        try:
            return cls(geos, types == 3)
        except (RuntimeError, OSError):
            return None

    def __init__(self, geos: np.ndarray, polygons: np.ndarray):
        self.clear = _load().xp_clear_batch
        self.bounds = np.ascontiguousarray(shp.bounds(geos), dtype=np.float64)
        self.coords = np.ascontiguousarray(shp.get_coordinates(geos), dtype=np.float64)
        counts = shp.get_num_coordinates(geos)
        self.rows = np.column_stack((counts.cumsum() - counts, counts, polygons)).astype(np.int32)

    def test(self, paths: np.ndarray, ids: np.ndarray, clearance: np.ndarray) -> np.ndarray:
        paths = np.ascontiguousarray(paths, dtype=np.float64)
        ids = np.ascontiguousarray(ids, dtype=np.int32)
        clearance = np.ascontiguousarray(clearance, dtype=np.float64)
        if paths.ndim != 3 or paths.shape[2] != 2 or paths.shape[1] < 2:
            raise ValueError("Expected a batch of polylines with shape [count, order, 2]")
        if ids.ndim != 1 or ids.shape != clearance.shape or np.any((ids < 0) | (ids >= len(self.rows))):
            raise ValueError("Invalid obstacle indices or clearance count")
        valid = np.isfinite(paths).all(axis=(1, 2))
        self.clear(len(paths), paths.shape[1], paths, len(ids), ids, clearance,
                   self.rows, self.coords, self.bounds, valid)
        return valid

    def grid(self, origin, shape, pitch, ids, clearance) -> np.ndarray:
        """Rasterize copper for the local single-layer search."""
        ids = np.ascontiguousarray(ids, dtype=np.int32)
        clearance = np.ascontiguousarray(clearance, dtype=np.float64)
        if ids.ndim != 1 or ids.shape != clearance.shape or np.any((ids < 0) | (ids >= len(self.rows))):
            raise ValueError("Invalid obstacle indices or clearance count")
        h, w = map(int, shape)
        if min(h, w) <= 0 or h * w > 4_000_000 or not 0.005 <= pitch <= 1:
            raise ValueError("Invalid local search dimensions")
        if not np.isfinite((*origin, *clearance)).all() or np.any(clearance < 0):
            raise ValueError("Invalid geometry")
        cost = np.zeros((h, w), dtype=np.uint8)
        _load().xp_clear_grid(w, h, *origin, pitch, len(ids), ids, clearance,
                              self.rows, self.coords, self.bounds, cost)
        return cost


def tree_branch(cost: np.ndarray, terminal: int, roots: list[int]) -> np.ndarray:
    """Return flat indices from the selected root to the terminal."""
    roots = np.ascontiguousarray(roots, dtype=np.int32)
    if (cost.ndim != 2 or cost.size > 4_000_000 or not 0 <= terminal < cost.size
            or roots.ndim != 1 or np.any((roots < 0) | (roots >= cost.size))):
        raise ValueError("Invalid local search indices")
    h, w = cost.shape
    path = np.empty(cost.size, dtype=np.int32)
    steps = _load().xp_tree_branch(w, h, cost, terminal, len(roots), roots, path)
    return path[:steps].copy()


def bridge_path(cost: np.ndarray, start: int, goal: int, cap: int,
                min_space: int, via_cost: int, *, exact: bool = False) -> np.ndarray:
    """Search two signal layers with a third cost map for through drills."""
    if (cost.ndim != 3 or cost.shape[0] != 3 or min(cost.shape[1:]) < 3
            or cost.dtype != np.uint8 or not 0 <= cap <= 6 or not 1 <= min_space <= 1000
            or not 0 < via_cost <= 1_000_000):
        raise ValueError("Invalid bridge grid or constraints")
    _, h, w = cost.shape
    states = h * w * (cap + 1)
    if states > 12_000_000 or not 0 <= start < h * w or not 0 <= goal < 2 * w * h:
        raise ValueError("Invalid bridge dimensions or endpoints")
    path = np.empty(states, dtype=np.int32)
    n = _load().xp_bridge(w, h, cap, int(exact), np.ascontiguousarray(cost), start, goal,
                          min_space, via_cost, path)
    return path[:n].copy()


class RailClearance:
    """Coordinates and net metadata for one coupled pair search."""

    @classmethod
    def create(cls, checker, layer, endpoints, hw, gap, guard):
        items = checker._items_by_layer.get(layer, ())
        vias = checker._all_vias
        geos = np.asarray([g for _, _, g in items] + [shp.Point(v.pos.as_tuple()) for v in vias],
                          dtype=object)
        packed = NativeClearance.create(geos)
        if packed is None:
            return None
        kinds = [1 if k == "segment" else 2 if k == "pad" and layer == "F.Cu" and g.area > 0.22
                 else 0 for _, k, g in items]
        ids = [nid for nid, _, _ in items] + [v.net_id for v in vias]
        meta = np.column_stack((ids, kinds + [0] * len(vias))).astype(np.int32)
        holes = np.array([0.] * len(items) + [
            hw + max(v.pad_mm / 2 + checker.min_cu_clr, v.drill_mm / 2 + checker.min_hole_clr)
            for v in vias], dtype=np.float64)
        ends = np.asarray([p.as_tuple() for p in endpoints], dtype=np.float64)
        if ends.shape != (4, 2):
            raise ValueError("Expected four endpoints for a pair search")
        lib = _load()
        handle = lib.xp_rail_create(len(ids), packed.rows, meta, packed.coords,
                                    packed.bounds, holes, ends, hw, checker.min_cu_clr, gap, guard)
        if not handle:
            return None
        obj = cls()
        obj._arrays = packed, meta, holes
        obj._ptr = handle
        obj._test = lib.xp_rail_margin
        weakref.finalize(obj, lib.xp_rail_destroy, handle)
        return obj

    def margin(self, ax, ay, bx, by, net, partner, miter):
        return self._test(self._ptr, ax, ay, bx, by, net, partner, miter)

    def pair_path(self, *, bounds, safe_rect, step, half, pos, neg, starts, goals,
                  guides, foreign, source, plane, banned, min_run, limit=85000):
        """Return start-to-goal states, [] for no route, or None for the Python fallback."""
        if os.environ.get("DDR_ROUTER_PYTHON_PAIR") or safe_rect is None:
            return None
        x0, y0, x1, y1 = bounds
        w, h = x1 - x0 + 1, y1 - y0 + 1
        if min(w, h) <= 0 or w * h > 4_000_000 or max(map(abs, bounds)) > 1_000_000_000:
            return None
        if not (min_run in (1, 2) and 1 <= limit <= 1_000_000 and step > 0 and half > 0):
            raise ValueError("Invalid coupled search parameters")
        grid = np.asarray([x0, y0, w, h, pos, neg, min_run, limit], dtype=np.int32)
        region = np.asarray([step, half, *safe_rect], dtype=np.float64)
        if region.shape != (6,) or not np.isfinite(region).all():
            raise ValueError("Invalid pair search rectangle")
        portals = []
        for rows in (starts, goals):
            data = np.ascontiguousarray(rows, dtype=np.float64)
            if not len(data):
                return []
            if (data.ndim != 2 or data.shape[1] != 5 or not np.isfinite(data).all()
                    or not np.equal(data[:, :3], np.trunc(data[:, :3])).all()
                    or not np.isin(data[:, 3], (-1, 1)).all()
                    or (data[:, 2] < 0).any() or (data[:, 2] >= 8).any()
                    or (data[:, 4] < 0).any()):
                raise ValueError("Invalid paired portal")
            if ((data[:, 0] < x0).any() or (data[:, 0] > x1).any()
                    or (data[:, 1] < y0).any() or (data[:, 1] > y1).any()):
                return None
            portals.append(data)
        start, goal = portals
        avoid = np.ascontiguousarray(list(banned), dtype=np.int32).reshape(-1, 3)
        boxes = np.ascontiguousarray([
            *guides, *((*b, 0., 0.) for b in foreign), *((*b, 0., 0.) for b in source),
        ], dtype=np.float64).reshape(-1, 6)
        if not np.isfinite(boxes).all():
            raise ValueError("Invalid pair guide")
        if plane is None:
            mask = np.empty(0, dtype=np.uint8)
        else:
            if plane.shape != (2*h-1, 2*w-1):
                raise ValueError("Invalid reference-plane mask dimensions")
            mask = np.ascontiguousarray(plane, dtype=np.uint8)
        path = np.empty((limit, 5), dtype=np.int32)
        steps = _load().xp_pair_path(
            self._ptr, grid, region, len(start), start, len(goal), goal, len(avoid), avoid,
            len(guides), len(foreign), len(source), boxes, int(plane is not None), mask, path,
        )
        if steps < 0:
            return None
        return list(map(tuple, path[:steps][::-1].tolist()))
