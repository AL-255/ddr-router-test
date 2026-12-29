"""2D geometry primitives, KiCad copper objects, and Shapely STRtree spatial index."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from shapely.geometry import LineString, Point, Polygon
from shapely.geometry.base import BaseGeometry
from shapely.strtree import STRtree


@dataclass(frozen=True)
class Point2D:
    """2D coordinate in millimeters (KiCad screen space: +X right, +Y down)."""

    x: float
    y: float

    def distance_to(self, other: "Point2D") -> float:
        return math.hypot(self.x - other.x, self.y - other.y)

    def as_tuple(self) -> Tuple[float, float]:
        return (self.x, self.y)


@dataclass(frozen=True)
class TraceSegment:
    """Straight copper track segment on a single copper layer."""

    net_id: int
    layer: str
    start: Point2D
    end: Point2D
    width_mm: float
    uuid: Optional[str] = None
    is_neckdown: bool = False
    is_meander: bool = False

    @property
    def length_mm(self) -> float:
        return self.start.distance_to(self.end)

    @property
    def midpoint(self) -> Point2D:
        return Point2D(0.5 * (self.start.x + self.end.x), 0.5 * (self.start.y + self.end.y))

    @property
    def angle_deg(self) -> float:
        return math.degrees(math.atan2(self.end.y - self.start.y, self.end.x - self.start.x))

    def to_centerline(self) -> LineString:
        return LineString([self.start.as_tuple(), self.end.as_tuple()])

    def to_copper_polygon(self, cap_resolution: int = 8) -> BaseGeometry:
        return self.to_centerline().buffer(self.width_mm / 2.0, quad_segs=cap_resolution)


@dataclass(frozen=True)
class TraceArc:
    """KiCad circular copper arc defined by (start, mid, end) points."""

    net_id: int
    layer: str
    start: Point2D
    mid: Point2D
    end: Point2D
    width_mm: float
    uuid: Optional[str] = None

    def _circle_params(self) -> Optional[Tuple[float, float, float, float, float]]:
        """Return (cx, cy, radius, start_ang, sweep_ang) or None if collinear."""
        ax, ay = self.start.x, self.start.y
        bx, by = self.mid.x, self.mid.y
        cx, cy = self.end.x, self.end.y
        d = 2.0 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
        if abs(d) < 1e-12:
            return None
        ux = (
            (ax * ax + ay * ay) * (by - cy)
            + (bx * bx + by * by) * (cy - ay)
            + (cx * cx + cy * cy) * (ay - by)
        ) / d
        uy = (
            (ax * ax + ay * ay) * (cx - bx)
            + (bx * bx + by * by) * (ax - cx)
            + (cx * cx + cy * cy) * (bx - ax)
        ) / d
        r = math.hypot(ax - ux, ay - uy)
        ang_s = math.atan2(ay - uy, ax - ux)
        ang_m = math.atan2(by - uy, bx - ux)
        ang_e = math.atan2(cy - uy, cx - ux)

        def _ccw_delta(a0: float, a1: float) -> float:
            return (a1 - a0) % (2.0 * math.pi)

        ccw_se = _ccw_delta(ang_s, ang_e)
        ccw_sm = _ccw_delta(ang_s, ang_m)
        if ccw_sm <= ccw_se + 1e-9:
            sweep = ccw_se
        else:
            sweep = ccw_se - 2.0 * math.pi
        return (ux, uy, r, ang_s, sweep)

    @property
    def length_mm(self) -> float:
        params = self._circle_params()
        if params is None:
            return self.start.distance_to(self.mid) + self.mid.distance_to(self.end)
        _, _, r, _, sweep = params
        return abs(r * sweep)

    def to_centerline(self, num_steps: int = 16) -> LineString:
        params = self._circle_params()
        if params is None:
            return LineString(
                [self.start.as_tuple(), self.mid.as_tuple(), self.end.as_tuple()]
            )
        cx, cy, r, ang_s, sweep = params
        pts = [
            (
                cx + r * math.cos(ang_s + sweep * i / num_steps),
                cy + r * math.sin(ang_s + sweep * i / num_steps),
            )
            for i in range(num_steps + 1)
        ]
        return LineString(pts)

    def to_copper_polygon(self, num_steps: int = 16) -> BaseGeometry:
        return self.to_centerline(num_steps=num_steps).buffer(self.width_mm / 2.0, quad_segs=6)


@dataclass(frozen=True)
class Via:
    """Through-hole (or blind/buried) via."""

    net_id: int
    pos: Point2D
    pad_mm: float
    drill_mm: float
    layers: Tuple[str, str] = ("F.Cu", "B.Cu")
    uuid: Optional[str] = None
    role: str = "signal"  # "signal" | "dogbone" | "stitching" | "power"

    def to_copper_polygon(self, quad_segs: int = 12) -> Polygon:
        return Point(self.pos.x, self.pos.y).buffer(self.pad_mm / 2.0, quad_segs=quad_segs)


@dataclass
class _IndexedItem:
    item_id: int
    net_id: int
    layer: str
    kind: str  # "segment" | "arc" | "via" | "pad"
    geometry: BaseGeometry
    centerline: BaseGeometry
    width_mm: float
    payload: Any


class SpatialIndex:
    """Per-layer Shapely STRtree index for fast clearance and collision queries."""

    def __init__(self) -> None:
        self._items_by_layer: Dict[str, List[_IndexedItem]] = {}
        self._trees_by_layer: Dict[str, STRtree] = {}
        self._dirty_layers: set[str] = set()
        self._next_id = 0

    def add_geometry(
        self,
        *,
        layer: str,
        net_id: int,
        kind: str,
        geometry: BaseGeometry,
        centerline: Optional[BaseGeometry] = None,
        width_mm: float = 0.0,
        payload: Any = None,
    ) -> int:
        item = _IndexedItem(
            item_id=self._next_id,
            net_id=net_id,
            layer=layer,
            kind=kind,
            geometry=geometry,
            centerline=centerline if centerline is not None else geometry,
            width_mm=width_mm,
            payload=payload,
        )
        self._next_id += 1
        self._items_by_layer.setdefault(layer, []).append(item)
        self._dirty_layers.add(layer)
        return item.item_id

    def add_segment(self, seg: TraceSegment) -> int:
        return self.add_geometry(
            layer=seg.layer,
            net_id=seg.net_id,
            kind="segment",
            geometry=seg.to_copper_polygon(),
            centerline=seg.to_centerline(),
            width_mm=seg.width_mm,
            payload=seg,
        )

    def add_arc(self, arc: TraceArc) -> int:
        return self.add_geometry(
            layer=arc.layer,
            net_id=arc.net_id,
            kind="arc",
            geometry=arc.to_copper_polygon(),
            centerline=arc.to_centerline(),
            width_mm=arc.width_mm,
            payload=arc,
        )

    def add_via(self, via: Via, layers: Sequence[str] = ("F.Cu", "B.Cu")) -> List[int]:
        poly = via.to_copper_polygon()
        pt = Point(via.pos.x, via.pos.y)
        ids: List[int] = []
        for lyr in layers:
            ids.append(
                self.add_geometry(
                    layer=lyr,
                    net_id=via.net_id,
                    kind="via",
                    geometry=poly,
                    centerline=pt,
                    width_mm=via.pad_mm,
                    payload=via,
                )
            )
        return ids

    def _ensure_tree(self, layer: str) -> Optional[STRtree]:
        items = self._items_by_layer.get(layer)
        if not items:
            return None
        if layer in self._dirty_layers or layer not in self._trees_by_layer:
            self._trees_by_layer[layer] = STRtree([it.geometry for it in items])
            self._dirty_layers.discard(layer)
        return self._trees_by_layer[layer]

    def query_nearby(
        self,
        layer: str,
        geometry: BaseGeometry,
        radius_mm: float,
        *,
        exclude_net_id: Optional[int] = None,
    ) -> List[Tuple[_IndexedItem, float]]:
        """Return (item, edge_to_edge_distance_mm) for all items within radius_mm."""
        tree = self._ensure_tree(layer)
        if tree is None:
            return []
        items = self._items_by_layer[layer]
        search_box = geometry.buffer(radius_mm)
        indices = tree.query(search_box)
        hits: List[Tuple[_IndexedItem, float]] = []
        for idx in indices:
            it = items[int(idx)]
            if exclude_net_id is not None and it.net_id == exclude_net_id:
                continue
            dist = float(geometry.distance(it.geometry))
            if dist <= radius_mm + 1e-9:
                hits.append((it, dist))
        return hits

    def min_clearance_mm(
        self,
        layer: str,
        geometry: BaseGeometry,
        *,
        search_radius_mm: float = 2.0,
        exclude_net_id: Optional[int] = None,
    ) -> Optional[float]:
        """Return minimum edge-to-edge distance to any other-net copper on layer."""
        hits = self.query_nearby(
            layer, geometry, search_radius_mm, exclude_net_id=exclude_net_id
        )
        if not hits:
            return None
        return min(dist for _, dist in hits)
