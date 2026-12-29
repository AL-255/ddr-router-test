"""Independent high-speed DDR auditing, KiCad DRC runner, and PNG renderer."""

from .hs_auditor import (
    HighSpeedAuditReport,
    NetTimingMetrics,
    ReturnPathViolation,
    SkewCheckResult,
    SpacingViolation,
    StubViolation,
    ViaViolation,
    audit_board,
    audit_kicad_pcb,
    load_package_delays_csv,
)
from .kicad_drc import (
    DRCReport,
    DRCUnconnected,
    DRCViolation,
    find_kicad_cli,
    run_kicad_drc,
)
from .renderer import export_pcb_svg, render_board_views, svg_to_png

__all__ = [
    "DRCReport",
    "DRCUnconnected",
    "DRCViolation",
    "HighSpeedAuditReport",
    "NetTimingMetrics",
    "ReturnPathViolation",
    "SkewCheckResult",
    "SpacingViolation",
    "StubViolation",
    "ViaViolation",
    "audit_board",
    "audit_kicad_pcb",
    "export_pcb_svg",
    "find_kicad_cli",
    "load_package_delays_csv",
    "render_board_views",
    "run_kicad_drc",
    "svg_to_png",
]
