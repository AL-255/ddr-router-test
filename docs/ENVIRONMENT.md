# Local Environment & Toolchain Guide

This document records the verified toolchain paths, versions, installed packages, and invocation commands on the Windows ARM64 workstation (`C:\Users\andy1\github\ddr-router-test`).

## Host Platform

- **OS / Architecture**: Windows (`ARM64` / `aarch64-pc-windows-msvc`)
- **Git**: `2.56.1.windows.2` (SSH remote `git@github.com:AL-255/ddr-router-test.git` authenticated as `AL-255`)
- **Package Manager**: `uv 0.14.0` (`C:\Users\andy1\.local\bin\uv.exe`) — pre-installed

## KiCad Toolchain (Pre-installed)

- **KiCad Version**: `10.0.9` (native ARM64, installed at `C:\Program Files\KiCad\10.0`)
- **`kicad-cli` Executable**: `C:\Program Files\KiCad\10.0\bin\kicad-cli.exe` (`10.0.9`)
- **KiCad Bundled Python (with `pcbnew`)**: `C:\Program Files\KiCad\10.0\bin\python.exe` (`Python 3.11.18`, `pcbnew 10.0.9`, ARM64; note: no `pip` module bundled)
- **KiCad Share Directory** (footprints, symbols, 3D models, schemas): `C:\Program Files\KiCad\10.0\share\kicad`

### Common `kicad-cli` Commands (PowerShell)

Run DRC (with zone refill and JSON report output):

```powershell
& "C:\Program Files\KiCad\10.0\bin\kicad-cli.exe" pcb drc `
    --format json `
    --severity-all `
    --refill-zones `
    --exit-code-violations `
    --output drc_report.json `
    baseline\zynq7020_ddr3_baseline.kicad_pcb
```

Export copper layers to SVG (single composite file fitted to board area):

```powershell
& "C:\Program Files\KiCad\10.0\bin\kicad-cli.exe" pcb export svg `
    --mode-single `
    --page-size-mode 2 `
    --exclude-drawing-sheet `
    --check-zones `
    --layers "F.Cu,B.Cu,Edge.Cuts" `
    --output board_composite.svg `
    baseline\zynq7020_ddr3_baseline.kicad_pcb
```

Run a script using KiCad's bundled `pcbnew` API:

```powershell
& "C:\Program Files\KiCad\10.0\bin\python.exe" -c "import pcbnew; print(pcbnew.GetBuildVersion())"
```

## Project Python Virtual Environment (`.venv`)

- **Executable**: `C:\Users\andy1\github\ddr-router-test\.venv\Scripts\python.exe`
- **Python Version**: `CPython 3.12.16` (native ARM64, managed by `uv`)
- **Note**: Do **not** invoke bare `python` or `python3` from PATH (they resolve to WindowsApps store stubs). Always invoke `.\.venv\Scripts\python.exe` or `uv run`.

### Newly Installed Packages (in `.venv`)

All packages installed cleanly from prebuilt `win_arm64` / pure-Python wheels via `uv pip install`:

| Package | Version | Purpose |
| --- | --- | --- |
| `ddr-router` | `0.1.0` (editable) | Local package at `src/ddr_router` |
| `numpy` | `2.6.0` | Numerical arrays and geometry math |
| `scipy` | `1.18.1` | Optimization, spatial algorithms, interpolation |
| `shapely` | `2.2.0` | 2D computational geometry & `STRtree` spatial indexing |
| `networkx` | `3.7` | Graph algorithms (topology, min-cost flow, routing) |
| `sexpdata` | `1.0.2` | KiCad S-expression parsing/serialization |
| `pydantic` | `2.14.4` | Typed constraint & config schemas |
| `pyyaml` | `6.0.5` | YAML constraint/preset config loading |
| `matplotlib` | `3.11.2` | Plotting and geometric debugging visuals |
| `pillow` | `13.0.0` | Image composition, cropping, annotation |
| `resvg-py` | `0.6.0` | Fast native Rust SVG-to-PNG rasterizer (no external Cairo DLL needed) |
| `pypdfium2` | `5.16.1` | Native PDF-to-PNG rasterizer (for `kicad-cli pcb export pdf`) |
| `pytest` | `9.2.0` | Unit and integration test runner |

Transitive dependencies installed alongside the above:
`annotated-types==0.9.0`, `colorama==0.4.6`, `contourpy==1.4.0`, `cycler==1.4.0`, `fonttools==4.69.1`, `iniconfig==2.3.1`, `kiwisolver==1.5.1`, `packaging==26.4`, `pluggy==1.7.0`, `pydantic-core==2.50.5`, `pygments==2.21.1`, `pyparsing==3.3.4`, `python-dateutil==4.0.0`, `typing-extensions==4.16.0`, `typing-inspection==0.4.5`, `tzdata==2026.6`.

### Recreating `.venv`

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -e ".[dev]"
```

### Converting KiCad SVG Export to PNG (PowerShell / Python)

```powershell
@'
from pathlib import Path
import resvg_py

svg_text = Path("board_composite.svg").read_text(encoding="utf-8")
png_bytes = resvg_py.svg_to_bytes(svg_string=svg_text, zoom=4)
Path("board_composite.png").write_bytes(png_bytes)
'@ | .\.venv\Scripts\python.exe -
```
