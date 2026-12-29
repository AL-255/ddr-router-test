"""JLCPCB 4-layer stackup presets and coated microstrip impedance/delay physics."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

from .schema import (
    DielectricConfig,
    DiffImpedanceConfig,
    ImpedanceConfig,
    NeckdownConfig,
    PropagationConfig,
    RouterConfig,
    SingleEndedImpedanceConfig,
    StackupConfig,
)

C0_MM_PER_NS = 299.792458


@dataclass(frozen=True)
class MicrostripResult:
    """Analytical coated microstrip impedance and propagation result."""

    width_mm: float
    height_mm: float
    z0_bare_ohm: float
    z0_coated_ohm: float
    er_eff_bare: float
    er_eff_coated: float
    velocity_mm_per_ns: float
    delay_ps_per_mm: float


@dataclass(frozen=True)
class DiffMicrostripResult:
    """Analytical edge-coupled differential microstrip result."""

    width_mm: float
    gap_mm: float
    z0_coated_ohm: float
    zdiff_bare_ohm: float
    zdiff_coated_ohm: float
    delay_ps_per_mm: float


def microstrip_impedance(
    width_mm: float,
    height_mm: float,
    copper_mm: float = 0.035,
    er: float = 4.05,
    soldermask_er: float = 3.80,
    soldermask_mm: float = 0.018,
) -> MicrostripResult:
    """Compute coated single-ended microstrip Z0 and propagation delay.

    Uses Hammerstad-Jensen finite-thickness equations with an empirical
    LPI solder-mask loading correction calibrated to JLCPCB 4-layer builds.
    """
    if width_mm <= 0 or height_mm <= 0 or copper_mm <= 0 or er <= 1.0:
        raise ValueError("Physical stackup dimensions must be positive and er > 1.0")

    we = width_mm + (copper_mm / math.pi) * math.log(
        (4.0 * math.e)
        / math.sqrt(
            (copper_mm / height_mm) ** 2
            + (1.0 / (math.pi * (width_mm / copper_mm + 1.1))) ** 2
        )
    )
    u = we / height_mm
    a = (
        1.0
        + (1.0 / 49.0) * math.log((u**4 + (u / 52.0) ** 2) / (u**4 + 0.432))
        + (1.0 / 18.7) * math.log(1.0 + (u / 18.1) ** 3)
    )
    b = 0.564 * ((er - 0.9) / (er + 3.0)) ** 0.053
    er_eff_bare = 0.5 * (er + 1.0) + 0.5 * (er - 1.0) * (1.0 + 10.0 / u) ** (-a * b)

    f_u = 6.0 + (2.0 * math.pi - 6.0) * math.exp(-((30.666 / u) ** 0.7528))
    z0_bare = (60.0 / math.sqrt(er_eff_bare)) * math.log(
        f_u / u + math.sqrt(1.0 + (2.0 / u) ** 2)
    )

    if soldermask_mm > 0:
        d_er = (soldermask_er - 1.0) * (1.0 - math.exp(-4.6 * soldermask_mm / height_mm)) * 0.16
    else:
        d_er = 0.0
    er_eff_coated = er_eff_bare + d_er
    z0_coated = z0_bare * math.sqrt(er_eff_bare / er_eff_coated)

    vp = C0_MM_PER_NS / math.sqrt(er_eff_coated)
    delay_ps_mm = 1000.0 / vp
    return MicrostripResult(
        width_mm=width_mm,
        height_mm=height_mm,
        z0_bare_ohm=z0_bare,
        z0_coated_ohm=z0_coated,
        er_eff_bare=er_eff_bare,
        er_eff_coated=er_eff_coated,
        velocity_mm_per_ns=vp,
        delay_ps_per_mm=delay_ps_mm,
    )


def diff_microstrip_impedance(
    width_mm: float,
    gap_mm: float,
    height_mm: float,
    copper_mm: float = 0.035,
    er: float = 4.05,
    soldermask_er: float = 3.80,
    soldermask_mm: float = 0.018,
) -> DiffMicrostripResult:
    """Compute edge-coupled differential microstrip Zdiff and odd-mode delay."""
    if gap_mm <= 0:
        raise ValueError("gap_mm must be positive")
    se = microstrip_impedance(
        width_mm=width_mm,
        height_mm=height_mm,
        copper_mm=copper_mm,
        er=er,
        soldermask_er=soldermask_er,
        soldermask_mm=soldermask_mm,
    )
    coupling_factor = 1.0 - 0.48 * math.exp(-0.96 * (gap_mm / height_mm))
    zdiff_bare = 2.0 * se.z0_bare_ohm * coupling_factor
    zdiff_coated = 2.0 * se.z0_coated_ohm * coupling_factor

    # Odd-mode fields couple slightly more through air/mask (~2.5-3% faster than SE)
    odd_er = max(1.0, se.er_eff_coated * (1.0 - 0.055 * math.exp(-0.5 * gap_mm / height_mm)))
    delay_odd = 1000.0 / (C0_MM_PER_NS / math.sqrt(odd_er))
    return DiffMicrostripResult(
        width_mm=width_mm,
        gap_mm=gap_mm,
        z0_coated_ohm=se.z0_coated_ohm,
        zdiff_bare_ohm=zdiff_bare,
        zdiff_coated_ohm=zdiff_coated,
        delay_ps_per_mm=delay_odd,
    )


def via_z_delay_ps(
    board_thickness_mm: float = 1.60,
    core_er: float = 4.60,
    inductance_nh: float = 0.90,
    capacitance_pf: float = 0.32,
) -> float:
    """Estimate effective through-hole via propagation delay (ps).

    Combines Z-axis TEM barrel flight time with lumped LC pad/barrel delay.
    For a 1.60 mm JLCPCB 4-layer board with 0.20/0.40 mm via, yields ~10.5 ps.
    """
    if board_thickness_mm <= 0 or core_er <= 1.0:
        raise ValueError("board_thickness_mm must be > 0 and core_er > 1.0")
    t_barrel_ps = 1000.0 * board_thickness_mm * math.sqrt(core_er) / C0_MM_PER_NS
    # sqrt(1 nH * 1 pF) = 31.6228 ps; blend barrel flight time + lumped LC delay (~10.5 ps at 1.60 mm)
    t_lc_ps = math.sqrt(max(0.0, inductance_nh * capacitance_pf)) * 31.6227766 * 0.56
    return round(0.5 * (t_barrel_ps + t_lc_ps), 2)


def build_preset_config(
    stackup_preset: Literal["JLC04161H-3313", "JLC04161H-7628"] = "JLC04161H-3313",
    impedance_profile: Literal["50_100", "40_80_ug933"] = "50_100",
    topology_mode: Literal[
        "fly_by", "t_topology", "daisy_chain", "star", "multidrop"
    ] = "fly_by",
    *,
    dram_count: int = 2,
) -> RouterConfig:
    """Build a fully populated RouterConfig for a JLCPCB 4-layer stackup preset.

    Supports both 2-DRAM (32-bit Zynq-7020, ``dram_count=2``) and 4-DRAM
    (64-bit Kintex-7 7K325T, ``dram_count=4``) inline DDR3L layouts; note also
    that ``classify_ddr_nets`` and ``resolve_dram_order`` auto-discover ``U2..U5``
    and ``BYTE0..7`` directly from any PCB even with default ``dram_count=2``.
    """
    if stackup_preset == "JLC04161H-3313":
        dielectric = DielectricConfig(
            prepreg_thickness_mm=0.0994,
            prepreg_er=4.05,
            core_thickness_mm=1.2650,
            core_er=4.60,
            outer_copper_mm=0.0350,
            inner_copper_mm=0.0152,
            soldermask_thickness_mm=0.0180,
            soldermask_er=3.80,
        )
        if impedance_profile == "50_100":
            se_w, diff_w, diff_g = 0.140, 0.120, 0.180
            se_ohm, diff_ohm = 50.0, 100.0
            se_ps, diff_ps = 6.06, 5.90
        else:
            se_w, diff_w, diff_g = 0.215, 0.175, 0.150
            se_ohm, diff_ohm = 40.0, 80.0
            se_ps, diff_ps = 6.14, 5.98
        neckdown = NeckdownConfig(
            enabled=True,
            width_mm=0.100,
            clearance_mm=0.100,
            max_length_mm=2.50,
            bga_collar_margin_mm=0.50,
        )
    elif stackup_preset == "JLC04161H-7628":
        dielectric = DielectricConfig(
            prepreg_thickness_mm=0.2104,
            prepreg_er=4.40,
            core_thickness_mm=1.0650,
            core_er=4.60,
            outer_copper_mm=0.0350,
            inner_copper_mm=0.0152,
            soldermask_thickness_mm=0.0180,
            soldermask_er=3.80,
        )
        if impedance_profile == "50_100":
            se_w, diff_w, diff_g = 0.340, 0.200, 0.180
            se_ohm, diff_ohm = 50.0, 100.0
            se_ps, diff_ps = 6.20, 6.04
        else:
            se_w, diff_w, diff_g = 0.470, 0.300, 0.180
            se_ohm, diff_ohm = 40.0, 80.0
            se_ps, diff_ps = 6.27, 6.11
        neckdown = NeckdownConfig(
            enabled=True,
            width_mm=0.120,
            clearance_mm=0.100,
            max_length_mm=3.00,
            bga_collar_margin_mm=0.50,
        )
    else:
        raise ValueError(f"Unsupported stackup preset: {stackup_preset}")

    proj_prefix = (
        "kintex7_4x_ddr3l" if dram_count >= 4 else f"zynq7020_{dram_count}x_ddr3l"
    )
    cfg = RouterConfig(
        project_name=f"{proj_prefix}_{stackup_preset.lower()}_{topology_mode}",
        stackup=StackupConfig(
            preset=stackup_preset,
            board_thickness_mm=1.60,
            dielectric=dielectric,
            propagation=PropagationConfig(
                se_ps_per_mm={"F.Cu": se_ps, "B.Cu": se_ps},
                diff_ps_per_mm={"F.Cu": diff_ps, "B.Cu": diff_ps},
                via_z_delay_ps=10.5,
            ),
        ),
        impedance=ImpedanceConfig(
            profile=impedance_profile,
            single_ended=SingleEndedImpedanceConfig(
                target_ohm=se_ohm,
                tolerance_pct=10.0,
                width_mm={"F.Cu": se_w, "B.Cu": se_w},
            ),
            differential=DiffImpedanceConfig(
                target_ohm=diff_ohm,
                tolerance_pct=10.0,
                width_mm={"F.Cu": diff_w, "B.Cu": diff_w},
                gap_mm={"F.Cu": diff_g, "B.Cu": diff_g},
            ),
            neckdown=neckdown,
        ),
    )
    cfg.topology.addr_cmd_ctrl_clock.mode = topology_mode
    if dram_count > 2:
        cfg.topology.addr_cmd_ctrl_clock.dram_order = [
            f"U{i}" for i in range(2, 2 + dram_count)
        ]
    return cfg
