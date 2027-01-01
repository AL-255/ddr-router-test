"""Canonical PCB board representation parsed from KiCad .kicad_pcb files."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from shapely.geometry import Point, Polygon

from .geometry import Point2D, TraceArc, TraceSegment, Via
from .netlist import DDRNetGroups


@dataclass(frozen=True)
class LayerInfo:
    """Copper or technical layer entry from the KiCad layers table."""

    layer_id: int
    name: str
    layer_type: str  # "signal" | "power" | "mixed" | "user"


@dataclass(frozen=True)
class NetInfo:
    """Net declaration from the KiCad PCB header."""

    net_id: int
    name: str


@dataclass(frozen=True)
class Pad:
    """World-transformed footprint pad."""

    footprint_ref: str
    number: str
    pad_type: str  # "smd" | "thru_hole" | "np_thru_hole" | "connect"
    shape: str  # "circle" | "rect" | "roundrect" | "oval" | "custom"
    pos: Point2D  # World coordinates (mm)
    local_pos: Point2D  # Footprint-local coordinates (mm)
    size_mm: Tuple[float, float]
    rotation_deg: float
    layers: Tuple[str, ...]
    net_id: int
    net_name: str
    drill_mm: float = 0.0

    def to_copper_polygon(self, quad_segs: int = 10) -> Polygon:
        rx = self.size_mm[0] / 2.0
        ry = self.size_mm[1] / 2.0
        if self.shape == "circle" or abs(rx - ry) < 1e-6:
            return Point(self.pos.x, self.pos.y).buffer(max(rx, ry), quad_segs=quad_segs)
        return Polygon(
            [
                (self.pos.x - rx, self.pos.y - ry),
                (self.pos.x + rx, self.pos.y - ry),
                (self.pos.x + rx, self.pos.y + ry),
                (self.pos.x - rx, self.pos.y + ry),
            ]
        )


@dataclass
class Footprint:
    """Component footprint placed on the PCB."""

    reference: str
    value: str
    library_id: str
    layer: str
    pos: Point2D
    rotation_deg: float
    pads: List[Pad] = field(default_factory=list)
    uuid: Optional[str] = None
    courtyard: Optional[Polygon] = None

    @property
    def is_decoupling_cap(self) -> bool:
        """Heuristic check for a 2-pin decoupling cap bridging GND and a power rail."""
        if not self.reference.upper().startswith("C") or len(self.pads) != 2:
            return False
        nets = {p.net_name.upper() for p in self.pads if p.net_name}
        has_gnd = any(n in {"GND", "VSS", "VSSQ", "AGND", "DGND"} for n in nets)
        has_pwr = any(
            any(tok in n for tok in ("VDD", "VCC", "1V35", "1V5", "VTT", "PWR"))
            for n in nets
        )
        return has_gnd and has_pwr

    @property
    def is_vtt_resistor(self) -> bool:
        """Check whether this footprint is a 2-pin resistor tied to VTT."""
        if not self.reference.upper().startswith("R") or len(self.pads) != 2:
            return False
        return any("VTT" in p.net_name.upper() for p in self.pads)


@dataclass
class BGAInfo:
    """Auto-detected BGA grid parameters and neckdown exclusion collar."""

    footprint_ref: str
    pitch_mm: float
    pad_diameter_mm: float
    center: Point2D
    bbox: Tuple[float, float, float, float]  # (min_x, min_y, max_x, max_y)
    courtyard: Polygon
    neckdown_collar: Polygon
    ball_grid: Dict[Tuple[int, int], Pad] = field(default_factory=dict)
    num_rows: int = 0
    num_cols: int = 0

    @property
    def is_tight_pad(self) -> bool:
        """True when pad-to-pad gap < 0.30 mm (e.g. 0.52 mm Micron SMD on 0.80 mm pitch)."""
        return (self.pitch_mm - self.pad_diameter_mm) < 0.30

    def effective_neckdown_width(self, config: object) -> float:
        """Neckdown trace width inside this BGA (3.5-mil min on tight SMD pads)."""
        neck_w = float(config.impedance.neckdown.width_mm)  # type: ignore[attr-defined]
        if self.is_tight_pad:
            return min(neck_w, float(config.manufacturing.min_trace_width_mm))  # type: ignore[attr-defined]
        return neck_w

    def effective_neckdown_clearance(self, config: object) -> float:
        """Neckdown clearance inside this BGA (3.5-mil min on tight SMD pads)."""
        neck_c = float(config.impedance.neckdown.clearance_mm)  # type: ignore[attr-defined]
        if self.is_tight_pad:
            return min(neck_c, float(config.manufacturing.min_clearance_mm))  # type: ignore[attr-defined]
        return neck_c


@dataclass
class Zone:
    """Copper pour / plane zone on a PCB layer."""

    net_id: int
    net_name: str
    layer: str
    outline: Polygon
    filled_polygons: List[Polygon] = field(default_factory=list)
    uuid: Optional[str] = None

    @property
    def active_polygons(self) -> List[Polygon]:
        """Return filled polygons if present, else fall back to zone outline."""
        return self.filled_polygons if self.filled_polygons else [self.outline]


@dataclass
class BoardModel:
    """Complete parsed representation of a KiCad PCB."""

    source_path: Optional[str] = None
    kicad_version: int = 20241229
    thickness_mm: float = 1.60
    layers: Dict[str, LayerInfo] = field(default_factory=dict)
    nets: Dict[int, NetInfo] = field(default_factory=dict)
    net_name_to_id: Dict[str, int] = field(default_factory=dict)
    outline: Optional[Polygon] = None
    footprints: Dict[str, Footprint] = field(default_factory=dict)
    bgas: Dict[str, BGAInfo] = field(default_factory=dict)
    segments: List[TraceSegment] = field(default_factory=list)
    arcs: List[TraceArc] = field(default_factory=list)
    vias: List[Via] = field(default_factory=list)
    zones: List[Zone] = field(default_factory=list)
    ddr_groups: DDRNetGroups = field(default_factory=DDRNetGroups)
    dielectric_gaps_mm: Tuple[float, ...] = ()

    def get_footprint(self, ref: str) -> Optional[Footprint]:
        return self.footprints.get(ref)

    def get_pads_by_net(self, net_id: int) -> List[Pad]:
        result: List[Pad] = []
        for fp in self.footprints.values():
            for pad in fp.pads:
                if pad.net_id == net_id:
                    result.append(pad)
        return result

    def get_segments_by_net(self, net_id: int) -> List[TraceSegment]:
        return [s for s in self.segments if s.net_id == net_id]

    def get_arcs_by_net(self, net_id: int) -> List[TraceArc]:
        return [a for a in self.arcs if a.net_id == net_id]

    def get_vias_by_net(self, net_id: int) -> List[Via]:
        return [v for v in self.vias if v.net_id == net_id]

    def get_zones_on_layer(self, layer: str) -> List[Zone]:
        return [z for z in self.zones if z.layer == layer]

    def in_bga_neckdown_collar(self, pt: Point2D) -> bool:
        """Return True if pt lies inside any detected BGA neckdown collar."""
        p = Point(pt.x, pt.y)
        return any(bga.neckdown_collar.covers(p) for bga in self.bgas.values())

    def segment_in_bga_neckdown_collar(self, seg: TraceSegment) -> bool:
        """Return True if the segment is contained inside a BGA neckdown collar."""
        line = seg.to_centerline()
        return any(bga.neckdown_collar.covers(line) for bga in self.bgas.values())

    def decoupling_cap_positions(self) -> List[Tuple[str, Point2D, Tuple[str, ...]]]:
        """Return (ref, center, net_names) for all 2-pin decoupling capacitors."""
        caps: List[Tuple[str, Point2D, Tuple[str, ...]]] = []
        for fp in self.footprints.values():
            if fp.is_decoupling_cap:
                caps.append((fp.reference, fp.pos, tuple(p.net_name for p in fp.pads)))
        return caps
