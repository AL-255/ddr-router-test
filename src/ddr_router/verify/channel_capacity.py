"""Pre-route physical channel-capacity and pad-entry neckdown diagnostics.

Quantifies whether a given stackup impedance width (e.g. ``JLC04161H-7628``
50-ohm SE width ``0.340 mm``) physically fits across:
  1. Each BGA exit face at the requested ``kW`` spacing (default 3W),
  2. Escape-port pitch vs ``W_se + min_clearance`` (minimum DRC pitch), and
  3. Termination resistor (``R_VTT``) pad-to-pad gaps at nominal ``W_se``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Tuple, TYPE_CHECKING

from ..config.schema import RouterConfig
from ..model.board import BoardModel

if TYPE_CHECKING:
    from ..escape.mcmf_escape import EscapePlan


@dataclass(frozen=True)
class FaceCapacityCheck:
    """Exit capacity check for one face/layer of a BGA footprint."""

    bga_ref: str
    face: str  # "TOP" | "BOT" | "LEFT" | "RIGHT"
    layer: str
    exit_count: int
    face_span_mm: float
    kw_pitch_mm: float
    max_at_kw: int
    min_drc_pitch_mm: float
    max_at_min_drc: int
    oversubscription_kw: float
    fits_at_kw: bool
    fits_at_min_drc: bool


@dataclass(frozen=True)
class PadBankCapacityCheck:
    """Pad-entry gap check for a bank of parallel termination resistors (e.g. R_VTT)."""

    prefix: str
    pad_count: int
    min_pitch_mm: float
    min_edge_gap_mm: float
    required_width_plus_clr_mm: float
    required_neck_plus_clr_mm: float
    fits_nominal: bool
    fits_neckdown: bool


@dataclass
class ChannelCapacityReport:
    """Combined pre-route physical channel-capacity report."""

    stackup_preset: str
    se_width_mm: float
    diff_width_mm: float
    diff_gap_mm: float
    neck_width_mm: float
    kw_intra: float
    kw_pitch_mm: float
    min_drc_pitch_mm: float
    face_checks: List[FaceCapacityCheck] = field(default_factory=list)
    pad_bank_checks: List[PadBankCapacityCheck] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    @property
    def has_oversubscription(self) -> bool:
        return bool(self.warnings)

    def to_dict(self) -> Dict[str, object]:
        d = asdict(self)
        d["has_oversubscription"] = self.has_oversubscription
        return d


def analyze_channel_capacity(
    board: BoardModel,
    config: RouterConfig,
    escape_plan: Optional["EscapePlan"] = None,
    *,
    layer: str = "F.Cu",
) -> ChannelCapacityReport:
    """Analyze BGA exit-face capacity and termination pad-entry gaps."""
    se_w = config.se_width(layer)
    diff_w = config.diff_width(layer)
    diff_g = config.diff_gap(layer)
    neck_w = config.impedance.neckdown.width_mm
    min_clr = config.manufacturing.min_clearance_mm
    pad_clr = max(min_clr, 0.16)
    kw = config.spacing_rules.intra_group_kw
    kw_pitch = kw * se_w
    min_drc_pitch = se_w + min_clr

    face_checks: List[FaceCapacityCheck] = []
    pad_bank_checks: List[PadBankCapacityCheck] = []
    warnings: List[str] = []

    if escape_plan is not None:
        # Group escaped pins by (bga_ref, face, layer)
        grouped: Dict[Tuple[str, str, str], int] = {}
        for (ref, _pad), ep in escape_plan.escaped_pins.items():
            bga = board.bgas.get(ref)
            if bga is None:
                continue
            bx0, by0, bx1, by1 = bga.bbox
            ex, ey = ep.exit_pos.x, ep.exit_pos.y
            d_top = abs(ey - by0)
            d_bot = abs(ey - by1)
            d_left = abs(ex - bx0)
            d_right = abs(ex - bx1)
            best = min((d_top, "TOP"), (d_bot, "BOT"), (d_left, "LEFT"), (d_right, "RIGHT"))
            key = (ref, best[1], ep.layer)
            grouped[key] = grouped.get(key, 0) + 1

        for (ref, face, lyr), cnt in sorted(grouped.items()):
            bga = board.bgas[ref]
            bx0, by0, bx1, by1 = bga.bbox
            span = (bx1 - bx0) if face in ("TOP", "BOT") else (by1 - by0)
            max_kw = max(0, int(span // kw_pitch)) if kw_pitch > 0 else cnt
            max_drc = max(0, int(span // min_drc_pitch)) if min_drc_pitch > 0 else cnt
            over = round((cnt * kw_pitch) / span, 2) if span > 0 else 999.0
            fits_kw = cnt <= max_kw
            fits_drc = cnt <= max_drc
            fc = FaceCapacityCheck(
                bga_ref=ref,
                face=face,
                layer=lyr,
                exit_count=cnt,
                face_span_mm=round(span, 2),
                kw_pitch_mm=round(kw_pitch, 3),
                max_at_kw=max_kw,
                min_drc_pitch_mm=round(min_drc_pitch, 3),
                max_at_min_drc=max_drc,
                oversubscription_kw=over,
                fits_at_kw=fits_kw,
                fits_at_min_drc=fits_drc,
            )
            face_checks.append(fc)
            if not fits_kw:
                warnings.append(
                    f"{ref} {face} {lyr}: {cnt} exits need {cnt * kw_pitch:.1f}mm at "
                    f"{kw:.1f}W ({kw_pitch:.2f}mm pitch) vs {span:.2f}mm face "
                    f"({over:.2f}x oversubscribed; max {max_kw} at {kw:.1f}W, {max_drc} at min DRC)"
                )

    # Check termination resistor pad-to-pad gaps (e.g. R_VTT*)
    vtt_prefix = config.topology.addr_cmd_ctrl_clock.vtt_termination.resistor_prefix.upper()
    vtt_pads = [
        p
        for fp in board.footprints.values()
        if fp.reference.upper().startswith(vtt_prefix)
        for p in fp.pads
        if p.number == "1"
    ]
    if len(vtt_pads) >= 2:
        min_pitch = float("inf")
        min_gap = float("inf")
        for i in range(len(vtt_pads)):
            pa = vtt_pads[i]
            for j in range(i + 1, len(vtt_pads)):
                pb = vtt_pads[j]
                dx = abs(pa.pos.x - pb.pos.x)
                dy = abs(pa.pos.y - pb.pos.y)
                if dx < 0.2 and dy > 0.1:
                    pitch = dy
                    gap = dy - 0.5 * (pa.size_mm[1] + pb.size_mm[1])
                elif dy < 0.2 and dx > 0.1:
                    pitch = dx
                    gap = dx - 0.5 * (pa.size_mm[0] + pb.size_mm[0])
                else:
                    continue
                if pitch < min_pitch:
                    min_pitch = pitch
                if gap < min_gap:
                    min_gap = gap
        if min_pitch < float("inf"):
            req_nom = se_w + 2.0 * pad_clr
            req_neck = neck_w + 2.0 * pad_clr
            fits_nom = req_nom <= min_gap + 1e-4
            fits_neck = req_neck <= min_gap + 1e-4
            pad_bank_checks.append(
                PadBankCapacityCheck(
                    prefix=vtt_prefix,
                    pad_count=len(vtt_pads),
                    min_pitch_mm=round(min_pitch, 3),
                    min_edge_gap_mm=round(min_gap, 3),
                    required_width_plus_clr_mm=round(req_nom, 3),
                    required_neck_plus_clr_mm=round(req_neck, 3),
                    fits_nominal=fits_nom,
                    fits_neckdown=fits_neck,
                )
            )
            if not fits_nom:
                warnings.append(
                    f"{vtt_prefix} pad-1 bank ({len(vtt_pads)} pads): pitch={min_pitch:.2f}mm, "
                    f"edge gap={min_gap:.2f}mm < nominal W_se+2*clr ({req_nom:.2f}mm); "
                    f"neckdown W_neck+2*clr={req_neck:.2f}mm "
                    f"({'fits' if fits_neck else 'does NOT fit'})"
                )

    return ChannelCapacityReport(
        stackup_preset=config.stackup.preset,
        se_width_mm=se_w,
        diff_width_mm=diff_w,
        diff_gap_mm=diff_g,
        neck_width_mm=neck_w,
        kw_intra=kw,
        kw_pitch_mm=round(kw_pitch, 3),
        min_drc_pitch_mm=round(min_drc_pitch, 3),
        face_checks=face_checks,
        pad_bank_checks=pad_bank_checks,
        warnings=warnings,
    )
