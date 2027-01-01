"""DDR net classification, differential pair specs, and byte-lane groupings."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Set


class SignalClass(str, Enum):
    """High-speed DDR and non-DDR net classifications."""

    DDR_DQ = "DDR_DQ"
    DDR_DM = "DDR_DM"
    DDR_DQS = "DDR_DQS"
    DDR_ACC = "DDR_ACC"
    DDR_CK = "DDR_CK"
    DDR_RST = "DDR_RST"
    POWER = "POWER"
    GND = "GND"
    VTT = "VTT"
    VREF = "VREF"
    OTHER = "OTHER"

    @property
    def is_ddr_high_speed(self) -> bool:
        return self in {
            SignalClass.DDR_DQ,
            SignalClass.DDR_DM,
            SignalClass.DDR_DQS,
            SignalClass.DDR_ACC,
            SignalClass.DDR_CK,
            SignalClass.DDR_RST,
        }

    @property
    def is_differential(self) -> bool:
        return self in {SignalClass.DDR_DQS, SignalClass.DDR_CK}


@dataclass(frozen=True)
class NetSpec:
    """Classified metadata for a single PCB net."""

    net_id: int
    name: str
    signal_class: SignalClass
    group_id: str = ""
    byte_lane_id: Optional[int] = None
    diff_pair_name: Optional[str] = None
    diff_polarity: Optional[str] = None  # "P" | "N" | None
    diff_partner_net_id: Optional[int] = None


@dataclass(frozen=True)
class DiffPairSpec:
    """Coupled differential pair (CK_P/N or DQS[b]_P/N)."""

    name: str
    signal_class: SignalClass
    pos_net_id: int
    neg_net_id: int
    pos_name: str
    neg_name: str
    group_id: str
    byte_lane_id: Optional[int] = None


@dataclass(frozen=True)
class ByteLaneSpec:
    """11-net DDR3L byte lane (8 DQ + 1 DM + 1 DQS differential pair)."""

    lane_id: int
    dram_ref: str
    dqs_pair: Optional[DiffPairSpec]
    dm_net_id: Optional[int]
    dq_net_ids: List[int] = field(default_factory=list)

    @property
    def all_net_ids(self) -> List[int]:
        ids = list(self.dq_net_ids)
        if self.dm_net_id is not None:
            ids.append(self.dm_net_id)
        if self.dqs_pair is not None:
            ids.extend([self.dqs_pair.pos_net_id, self.dqs_pair.neg_net_id])
        return ids


@dataclass
class DDRNetGroups:
    """Structured DDR net extraction result for a board."""

    specs_by_id: Dict[int, NetSpec] = field(default_factory=dict)
    specs_by_name: Dict[str, NetSpec] = field(default_factory=dict)
    clock_pairs: List[DiffPairSpec] = field(default_factory=list)
    byte_lanes: Dict[int, ByteLaneSpec] = field(default_factory=dict)
    acc_net_ids: List[int] = field(default_factory=list)
    reset_net_ids: List[int] = field(default_factory=list)
    gnd_net_ids: Set[int] = field(default_factory=set)
    power_net_ids: Set[int] = field(default_factory=set)
    vtt_net_ids: Set[int] = field(default_factory=set)
    vref_net_ids: Set[int] = field(default_factory=set)
    explicit_source: Optional[str] = None
    explicit_drams: List[str] = field(default_factory=list)

    @property
    def all_ddr_net_ids(self) -> Set[int]:
        return {
            nid for nid, spec in self.specs_by_id.items() if spec.signal_class.is_ddr_high_speed
        }

    def get(self, net_id: int) -> NetSpec:
        spec = self.specs_by_id.get(net_id)
        if spec is not None:
            return spec
        return NetSpec(net_id=net_id, name=f"NET_{net_id}", signal_class=SignalClass.OTHER)
