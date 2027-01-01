"""Public, part-independent description of one DDR memory interface."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .config.presets import build_preset_config
from .config.schema import ByteLaneConfig, ClockPairConfig, FlightTime, NetGroupsConfig, RouterConfig
from .model.board import BoardModel

Stackup = Literal["JLC04161H-3313", "JLC06161H-3313", "JLC08161H-3313"]
Topology = Literal["fly_by", "t_topology", "daisy_chain", "star", "multidrop"]


class _Spec(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, str_min_length=1)


class Pin(_Spec):
    """Resolve a net from the numbered pad of an existing KiCad footprint."""

    ref: str
    pad: str


Signal = str | Pin


class Pair(_Spec):
    pos: Signal
    neg: Signal


class ByteLane(_Spec):
    """An ordered data group with its own strobe and optional mask."""

    memory: str
    dq: list[Signal] = Field(min_length=1)
    dqs: Pair
    dm: Signal | None = None


class MemoryLimits(_Spec):
    """Default screening targets for DDR3L-1066. Override with device requirements."""

    pair_mm: float = Field(0.25, gt=0)
    dq_dqs_mm: float = Field(1.65, gt=0)
    acc_ck_mm: float = Field(20.0, gt=0)
    pair_ps: float | None = Field(2.0, gt=0)
    dq_dqs_ps: float | None = Field(10.0, gt=0)
    acc_ck_ps: float | None = Field(125.0, gt=0)
    max_byte_vias: int = Field(2, ge=0)
    max_acc_vias: int = Field(4, ge=0)
    equal_byte_vias: bool = True
    max_next_pct: float = Field(10.0, ge=0, le=100)
    min_se_in_tolerance_pct: float = Field(90.0, ge=0, le=100)
    min_diff_in_tolerance_pct: float = Field(90.0, ge=0, le=100)
    min_coupled_pct: float = Field(80.0, ge=0, le=100)
    min_ck_minus_dqs_mm: float = -25.0
    max_ck_minus_dqs_mm: float = 206.0
    max_dq_mm: float = Field(140.0, gt=0)
    max_acc_mm: float = Field(198.0, gt=0)
    max_stub_mm: float = Field(2.0, ge=0)
    max_overshoot_mm: float = Field(6.35, ge=0)

    def bounds(self) -> dict[str, tuple[float | None, float | None]]:
        """Minimum and maximum values shared by signoff screening and RL."""
        return {
            "pair_mm": (None, self.pair_mm),
            "pair_via_difference": (None, 0),
            "dq_dqs_mm": (None, self.dq_dqs_mm),
            "acc_ck_mm": (None, self.acc_ck_mm),
            "pair_ps": (None, self.pair_ps),
            "dq_dqs_ps": (None, self.dq_dqs_ps),
            "acc_ck_ps": (None, self.acc_ck_ps),
            "byte_vias": (None, self.max_byte_vias),
            "acc_vias": (None, self.max_acc_vias),
            "byte_via_difference": (None, 0 if self.equal_byte_vias else None),
            "next_pct": (None, self.max_next_pct),
            "se_pct": (self.min_se_in_tolerance_pct, None),
            "diff_pct": (self.min_diff_in_tolerance_pct, None),
            "coupled_pct": (self.min_coupled_pct, None),
            "min_ck_minus_dqs_mm": (self.min_ck_minus_dqs_mm, None),
            "max_ck_minus_dqs_mm": (None, self.max_ck_minus_dqs_mm),
            "dq_length_mm": (None, self.max_dq_mm),
            "acc_length_mm": (None, self.max_acc_mm),
            "stub_mm": (None, self.max_stub_mm),
            "overshoot_mm": (None, self.max_overshoot_mm),
        }

    @model_validator(mode="after")
    def _ordered_window(self) -> MemoryLimits:
        if self.min_ck_minus_dqs_mm > self.max_ck_minus_dqs_mm:
            raise ValueError("The CK minus DQS window is inverted")
        return self


class Guide(_Spec):
    """Soft routing corridor in absolute board coordinates (mm)."""

    nets: list[Signal] = Field(min_length=1)
    bounds_mm: tuple[float, float, float, float]
    layer: str | None = None
    penalty: int = Field(18, gt=0, le=1000)

    @model_validator(mode="after")
    def _nonempty(self) -> Guide:
        x0, y0, x1, y1 = self.bounds_mm
        if x0 >= x1 or y0 >= y1:
            raise ValueError("Guide needs xmin < xmax and ymin < ymax")
        return self


def net_name(board: BoardModel, signal: Signal) -> str:
    if isinstance(signal, str):
        if board.net_name_to_id.get(signal, 0) <= 0:
            raise ValueError(f"PCB does not contain net {signal!r}")
        return signal
    fp = board.footprints.get(signal.ref)
    ids = {p.net_id for p in fp.pads if p.number == signal.pad} if fp else set()
    if len(ids) != 1 or min(ids) <= 0:
        raise ValueError(f"Missing, unconnected or ambiguous pad {signal.ref}.{signal.pad}")
    return board.nets[ids.pop()].name


class MemoryInterface(_Spec):
    """One controller and one clock domain on a placed, connected PCB.

    Controllers and memory parts can use any designators and net names.
    Each DQ/DM/DQS path connects the controller and one memory component.
    """

    controller: str
    memories: list[str] = Field(min_length=1)
    clock: Pair
    lanes: list[ByteLane] = Field(min_length=1)
    commands: list[Signal] = Field(min_length=1)
    resets: list[Signal] = Field(default_factory=list)
    topology: Topology = "fly_by"
    stackup: Stackup = "JLC04161H-3313"
    limits: MemoryLimits = Field(default_factory=MemoryLimits)
    flight_time: FlightTime = Field(default_factory=FlightTime)
    guides: list[Guide] = Field(default_factory=list)
    allow_dq_swaps: bool = False

    @model_validator(mode="after")
    def _device_refs(self) -> MemoryInterface:
        if self.controller in self.memories or len(set(self.memories)) != len(self.memories):
            raise ValueError("Controller and memory designators must be distinct")
        if {lane.memory for lane in self.lanes} != set(self.memories):
            raise ValueError("Every memory must have a lane, and every lane must name a memory")
        return self

    @classmethod
    def load(cls, path: str | Path) -> MemoryInterface:
        """Read a standalone interface or the validated interface of a package map."""
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        if isinstance(data, dict) and "packages" in data:
            from .design import MemoryDesign

            return MemoryDesign.model_validate(data).interface
        return cls.model_validate(data)

    def resolved(self, board: BoardModel) -> MemoryInterface:
        """Freeze selectors as net names before an authorized pad swap changes them."""
        def pair(signals: Pair) -> Pair:
            return Pair(pos=net_name(board, signals.pos), neg=net_name(board, signals.neg))

        def signals(items: list[Signal]) -> list[str]:
            return [net_name(board, item) for item in items]

        spec = self.model_copy(deep=True)
        spec.clock = pair(self.clock)
        spec.commands = signals(self.commands)
        spec.resets = signals(self.resets)
        for lane in spec.lanes:
            lane.dqs = pair(lane.dqs)
            lane.dq = signals(lane.dq)
            if lane.dm is not None:
                lane.dm = net_name(board, lane.dm)
        for guide in spec.guides:
            guide.nets = signals(guide.nets)
        return spec

    @classmethod
    def from_board(
        cls, board: BoardModel, *, stackup: Stackup, topology: Topology = "fly_by",
    ) -> MemoryInterface:
        """Export recognized signals as an editable template. Validate before routing."""
        from .topology.base import resolve_dram_order, resolve_source_ref

        groups = board.ddr_groups
        if len(groups.clock_pairs) != 1:
            raise ValueError("Specify one clock domain per interface")

        def pair(signals) -> Pair:
            if signals is None:
                raise ValueError("Each lane requires a strobe pair")
            return Pair(pos=signals.pos_name, neg=signals.neg_name)

        result = cls(
            controller=resolve_source_ref(board), memories=resolve_dram_order(board),
            stackup=stackup, topology=topology, clock=pair(groups.clock_pairs[0]),
            lanes=[ByteLane(
                memory=lane.dram_ref, dq=[board.nets[n].name for n in lane.dq_net_ids],
                dqs=pair(lane.dqs_pair),
                dm=board.nets[lane.dm_net_id].name if lane.dm_net_id is not None else None,
            ) for _, lane in sorted(groups.byte_lanes.items())],
            commands=[board.nets[n].name for n in groups.acc_net_ids],
            resets=[board.nets[n].name for n in groups.reset_net_ids],
        )
        result.bind(board)
        return result

    def bind(self, board: BoardModel) -> RouterConfig:
        """Validate connectivity and translate the spec to the pipeline's RouterConfig."""
        cfg = build_preset_config(self.stackup, "50_100", self.topology)
        topo = cfg.topology.addr_cmd_ctrl_clock
        topo.source_ref = self.controller
        topo.dram_order = list(self.memories)
        cfg.project_name = f"{self.controller}_{len(self.memories)}_memory"
        cfg.pin_swapping.allow_intra_byte_dq_swap = self.allow_dq_swaps
        declared_layers = set(cfg.stackup.signal_layers) | set(cfg.stackup.plane_layers)
        copper = {name for name in board.layers if name.endswith(".Cu")}
        if copper != declared_layers:
            raise ValueError(f"{self.stackup} requires {sorted(declared_layers)}, PCB has {sorted(copper)}")
        devices = {self.controller, *self.memories}
        missing = devices.difference(board.footprints)
        if missing:
            raise ValueError(f"Missing footprint(s) {sorted(missing)}")
        assigned: set[str] = set()

        def claim(signal: Signal, sinks: set[str], *, point_to_point: bool = False) -> str:
            name = net_name(board, signal)
            if name in assigned:
                raise ValueError(f"Net {name!r} assigned to multiple signals")
            assigned.add(name)
            pads = board.get_pads_by_net(board.net_name_to_id[name])
            refs = {p.footprint_ref for p in pads}
            if {self.controller, *sinks} - refs:
                raise ValueError(f"Net {name!r} must connect {self.controller} to {sorted(sinks)}")
            if point_to_point and (len(pads) != 2 or refs != {self.controller, *sinks}):
                raise ValueError(f"Net {name!r} must be point-to-point")
            return name

        def command(signal: Signal) -> str:
            name = net_name(board, signal)
            refs = {p.footprint_ref for p in board.get_pads_by_net(board.net_name_to_id[name])}
            sinks = set(self.memories) & refs
            if not sinks:
                raise ValueError(f"Command {name!r} does not connect to any memory")
            return claim(signal, sinks)

        all_sinks = set(self.memories)
        clock = ClockPairConfig(pos=claim(self.clock.pos, all_sinks), neg=claim(self.clock.neg, all_sinks))
        lanes = []
        for i, lane in enumerate(self.lanes):
            def data(signal: Signal) -> str:
                return claim(signal, {lane.memory}, point_to_point=True)

            dq = [re.escape(data(signal)) for signal in lane.dq]
            lanes.append(ByteLaneConfig(
                id=i, dram=lane.memory, dqs_p=data(lane.dqs.pos), dqs_n=data(lane.dqs.neg),
                dm=data(lane.dm) if lane.dm is not None else "",
                dq_pattern="^(?:" + "|".join(dq) + ")$",
            ))
        cfg.net_groups = NetGroupsConfig(
            infer_unlisted_nets=False, clock_pairs=[clock], byte_lanes=lanes,
            acc_patterns=["^" + re.escape(command(signal)) + "$" for signal in self.commands],
        )
        cfg.topology.async_reset.nets = [command(signal) for signal in self.resets]
        for ref, pads in self.flight_time.pads_ps.items():
            if ref not in devices:
                raise ValueError(f"Package timing references unknown device {ref!r}")
            for number in pads:
                if net_name(board, Pin(ref=ref, pad=number)) not in assigned:
                    raise ValueError(f"Package timing pad {ref}.{number} is outside this interface")
        cfg.flight_time = self.flight_time.model_copy(deep=True)
        for guide in self.guides:
            if guide.layer is not None and guide.layer not in cfg.stackup.signal_layers:
                raise ValueError(f"Guide layer {guide.layer!r} is not a signal layer")
            if any(net_name(board, signal) not in assigned for signal in guide.nets):
                raise ValueError("Guide references a net outside this interface")
        for name, param in (
            ("intra_pair_diff_ps", self.limits.pair_ps),
            ("dq_to_dqs_ps", self.limits.dq_dqs_ps),
            ("acc_to_ck_ps", self.limits.acc_ck_ps),
        ):
            if param is not None:
                setattr(cfg.skew_budgets, name, param)
        return cfg
