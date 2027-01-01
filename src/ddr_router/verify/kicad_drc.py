"""Subprocess wrapper around `kicad-cli pcb drc --format json`."""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

_KICAD_CANDIDATES = (
    Path("/Applications/KiCad/KiCad.app/Contents/MacOS/kicad-cli"),
    Path(r"C:\Program Files\KiCad\10.0\bin\kicad-cli.exe"),
    Path(r"C:\Program Files\KiCad\9.0\bin\kicad-cli.exe"),
    Path(r"C:\Program Files\KiCad\8.0\bin\kicad-cli.exe"),
)


def find_kicad_cli(explicit_path: Optional[Union[str, Path]] = None) -> Path:
    """Locate ``kicad-cli`` on PATH or in a standard KiCad installation."""
    if explicit_path is not None:
        p = Path(explicit_path)
        if not p.exists():
            raise FileNotFoundError(f"kicad-cli not found at {p}")
        return p

    on_path = shutil.which("kicad-cli")
    if on_path:
        return Path(on_path)

    for candidate in _KICAD_CANDIDATES:
        if candidate.is_file():
            return candidate

    raise FileNotFoundError(
        "Could not locate kicad-cli on PATH or in a standard KiCad installation"
    )


@dataclass(frozen=True)
class DRCViolation:
    """Single KiCad DRC violation entry."""

    violation_type: str
    severity: str
    description: str
    positions_mm: Tuple[Tuple[float, float], ...] = ()
    item_descriptions: Tuple[str, ...] = ()


@dataclass(frozen=True)
class DRCUnconnected:
    """Single KiCad unconnected-net ratline violation."""

    description: str
    severity: str
    positions_mm: Tuple[Tuple[float, float], ...] = ()
    item_descriptions: Tuple[str, ...] = ()


@dataclass
class DRCReport:
    """Parsed KiCad DRC JSON report."""

    source: str
    kicad_version: str
    exit_code: int
    violations: List[DRCViolation] = field(default_factory=list)
    unconnected_items: List[DRCUnconnected] = field(default_factory=list)
    schematic_parity: List[Dict[str, Any]] = field(default_factory=list)
    raw_json: Dict[str, Any] = field(default_factory=dict)

    @property
    def error_count(self) -> int:
        return sum(1 for v in self.violations if v.severity == "error")

    @property
    def warning_count(self) -> int:
        return sum(1 for v in self.violations if v.severity == "warning")

    @property
    def unconnected_count(self) -> int:
        return len(self.unconnected_items)

    @property
    def passed(self) -> bool:
        return self.error_count == 0 and self.unconnected_count == 0


def _extract_item_positions(
    items: List[Dict[str, Any]],
) -> Tuple[Tuple[Tuple[float, float], ...], Tuple[str, ...]]:
    positions: List[Tuple[float, float]] = []
    descs: List[str] = []
    for it in items:
        pos = it.get("pos")
        if isinstance(pos, dict) and "x" in pos and "y" in pos:
            positions.append((float(pos["x"]), float(pos["y"])))
        if "description" in it:
            descs.append(str(it["description"]))
    return tuple(positions), tuple(descs)


def copy_drc_bundle(
    pcb: Path, work_dir: Path, *, pro: Optional[Path] = None, dru: Optional[Path] = None,
) -> Path:
    """Copy only the inputs KiCad needs, preserving project and custom rule lookup."""
    copied = work_dir / pcb.name
    shutil.copy2(pcb, copied)
    for suffix, source in ((".kicad_pro", pro), (".kicad_dru", dru)):
        source = source or pcb.with_suffix(suffix)
        if source.is_file():
            shutil.copy2(source, copied.with_suffix(suffix))
    return copied


def run_kicad_drc(
    pcb_path: Union[str, Path],
    *,
    output_json_path: Optional[Union[str, Path]] = None,
    refill_zones: bool = True,
    severity_all: bool = True,
    kicad_cli: Optional[Union[str, Path]] = None,
    timeout_s: float = 120.0,
) -> DRCReport:
    """Run ``kicad-cli pcb drc`` on a KiCad board and return a structured report."""
    cli = find_kicad_cli(kicad_cli)
    pcb = Path(pcb_path)
    if not pcb.exists():
        raise FileNotFoundError(f"PCB file not found: {pcb}")

    cleanup_tmp = False
    if output_json_path is None:
        tmp = tempfile.NamedTemporaryFile(suffix="_drc.json", delete=False)
        tmp.close()
        out_json = Path(tmp.name)
        cleanup_tmp = True
    else:
        out_json = Path(output_json_path)
        out_json.parent.mkdir(parents=True, exist_ok=True)

    cmd = [str(cli), "pcb", "drc", "--format", "json"]
    if severity_all:
        cmd.append("--severity-all")
    if refill_zones:
        cmd.append("--refill-zones")
    try:
        with tempfile.TemporaryDirectory(prefix="ddr_check_") as folder:
            copy = copy_drc_bundle(pcb, Path(folder))
            cmd.extend(["--exit-code-violations", "--output", str(out_json), str(copy)])
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
        # KiCad returns 0 (clean) or 5 (violations present); other codes are fatal errors
        if proc.returncode not in (0, 5) or not out_json.exists():
            raise RuntimeError(
                f"kicad-cli pcb drc failed (rc={proc.returncode}): {proc.stderr.strip()}"
            )
        raw = json.loads(out_json.read_text(encoding="utf-8"))
    finally:
        if cleanup_tmp:
            out_json.unlink(missing_ok=True)

    violations: List[DRCViolation] = []
    for v in raw.get("violations", []):
        pos, descs = _extract_item_positions(v.get("items", []))
        violations.append(
            DRCViolation(
                violation_type=str(v.get("type", "unknown")),
                severity=str(v.get("severity", "error")),
                description=str(v.get("description", "")),
                positions_mm=pos,
                item_descriptions=descs,
            )
        )

    unconnected: List[DRCUnconnected] = []
    for u in raw.get("unconnected_items", []):
        pos, descs = _extract_item_positions(u.get("items", []))
        unconnected.append(
            DRCUnconnected(
                description=str(u.get("description", "")),
                severity=str(u.get("severity", "error")),
                positions_mm=pos,
                item_descriptions=descs,
            )
        )

    return DRCReport(
        source=str(raw.get("source", pcb)),
        kicad_version=str(raw.get("kicad_version", "")),
        exit_code=proc.returncode,
        violations=violations,
        unconnected_items=unconnected,
        schematic_parity=list(raw.get("schematic_parity", [])),
        raw_json=raw,
    )
