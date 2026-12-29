# DDR Router for KiCad (Hybrid XP + Codex Engine)

A fully automated, KiCad 10-verified DDR3/DDR3L PCB router targeting 4-layer JLCPCB controlled-impedance stackups across BOTH:
- **Profile 1 — 32-bit Zynq-7020 (`XC7Z020-CLG400`) + 2× DDR3L (`MT41K256M16TW-107`, `U2..U3`)**: `72.0 × 64.0 mm`, `71` high-speed DDR3L nets (`BYTE0..3`, `125` sink paths)
- **Profile 2 — 64-bit Kintex-7 (`XC7K325T-FFG900`) + 4× Inline DDR3L (`MT41K256M16TW-107`, `U2..U5`)**: `108.0 × 80.0 mm`, `115` high-speed DDR3L nets (`BYTE0..7`, `223` sink paths)

Every benchmark board uses **verbatim official KiCad 10 BGA & SMD footprints** (`Xilinx_CLG400`, `Xilinx_FFG900_FFG901`, `Micron_FBGA-96_7.5x13.5mm_Layout9x16_P0.8mm`, `0402` passives) with solid inner `In1.Cu` (`GND`) and `In2.Cu` (`VDD_DDR` + `VTT` island) planes and **`0` KiCad 10 DRC errors / `0` unconnected items** in BOTH `as-saved` and `--refill-zones` states.

## Supported Hardware, Stackups & Topologies

- **Stackup Presets (JLCPCB 4-Layer, 1.6 mm):**
  - Primary: **`JLC04161H-3313`** (`50 Ω` SE = `0.140 mm`, `100 Ω` diff = `0.120 mm / 0.180 mm` gap, `3W/4W/5W` spacing)
  - Secondary: **`JLC04161H-7628`** (`50 Ω` SE = `0.340 mm`, `100 Ω` diff = `0.200 mm / 0.180 mm` gap, with automated channel-capacity oversubscription reporting)
- **All 5 User-Selectable ACC/CK Topologies** (plus point-to-point `BYTE0..3` / `BYTE0..7` data lanes):
  - **`fly_by`** — Monotonic `U1 -> U2 -> ... -> U_N -> R_VTT` chain
  - **`t_topology`** — Balanced binary T-tree (`M0`) for 2× DRAM and 2-level binary H/T-tree (`M0 -> M_L/M_R -> U2..U5`) for 4× inline DRAM
  - **`daisy_chain`** — Zero-stub sequential pin-to-pin chain
  - **`star`** — Centralized hub with symmetric spokes
  - **`multidrop`** — Shared trunk spine with bounded drop taps

## 6-Stage Hybrid XP + Codex Engine (`--engine xp`, default)

See [docs/XP_DDR_ALGORITHMS.md](docs/XP_DDR_ALGORITHMS.md) and [docs/ALGORITHM_PLAN.md](docs/ALGORITHM_PLAN.md) for the complete mathematical & algorithmic specification:

1. **Stage 1 — Target-Aware Ordered BGA Escape & Joint `DQ` Pin-Swap (`ordered_escape.py`)**: `169/169` (`38 -> 0` inversions) on Zynq-7020 and `311/311` (`151 -> 0` inversions, `21/21` coupled diff pairs) on Kintex-7 `7K325T`, `0` KiCad 10 DRC errors.
2. **Stage 2 — CDT Free-Space Graph & 5-Topology Sketch Planner (`sketch_planner.py`)**: `0` same-layer corridor overlaps across all 5 topologies on both 2× and 4× inline DRAMs (`0.0000 mm` 2-level H/T-tree balance).
3. **Stage 3/4 — Native C++17 ARM64 Octilinear Corridor & Atomic Neighborhood Rip-Up (`native_octilinear.cpp`, `native_router.py`)**: Auto-compiled via MSVC ARM64 (`cl /std:c++17 /O2`), `O(1)` Dial-bucket `0.10 mm` octilinear search with `SketchPlan` corridor/staggered-hub guidance and `99–100%` obtuse bends (`0` legacy `grid_pathfinder` fallback).
4. **Stage 4.5 — Post-Optimization (`post_optimize.py`)**: Breakout barrel merging & Dijkstra tree pruning (`prune_and_merge_barrels`, `G6` parity `0.0000 mm`), 3-round vectorized `STRtree` trace width restoration (`maximize_safe_trace_widths`), and sparse HiGHS LP continuous `3W/4W/5W` channel spreading + timing pre-slide (`lp_channel_spread_and_pretune`) with fixed-point pad-connectivity guarding (`_guard_lp_spread_connectivity`).
5. **Stage 5 — In-Corridor `45°`-Mitered Accordions & Return-Path GND Stitching (`accordion_tuner.py`, `bus_untangler.py`, `pipeline_v2.py`)**: Coupled `DQS`/`CK` target raising, `SK-1` diff-pair accordion closure, shared-branch vectorized `STRtree` fewer-fold `45°` accordions, new-segment-only DRC/G6 guard, `90°` corner beveler, and inner-plane-safe GND stitching vias (`<= 1.50 mm`). Fast `< 30s` in-place tuning API: `tune_routed_pcb_inplace(...)`.
6. **Stage 6 — Verification & Multi-Mode Renders (`post_optimize.py`, `xp_gate.py`, `renderer.py`)**: KiCad 10 inner-plane fill persistence (`save_filled_planes`), strict Dual-DRC gate (`require_connected_dual_drc`: `0/0` errors/opens BOTH `as-saved` and `--refill-zones`), Profile 1+2 `G0..G6` quality gate (`xp_gate.py`), and high-resolution multi-mode PCB renders (`by_layer`, `by_group`, `layer_vs_group`, `fcu_bcu_by_group`).

## Repository Structure

```text
.
├── baseline/                  # Manually engineered KiCad 10 reference PCB, schematic & renders
├── benchmarks/                # 6-tier 25-board scorecard (MD/JSON) & dual/split-layer renders
├── docs/
│   ├── ENVIRONMENT.md         # Local toolchain paths, versions & invocation guide
│   ├── STACKUP_AND_CONSTRAINTS.md  # JLCPCB 3313/7628 impedance, pinouts & constraint schema
│   ├── ALGORITHM_PLAN.md      # End-to-end automated DDR router architecture
│   └── XP_DDR_ALGORITHMS.md # Hybrid XP + Codex algorithm spec & G0..G6 gates
├── examples/
│   ├── build_zynq7020_ddr3_board.py        # Profile 1 unrouted board generator (72x64 mm, 71 HS nets)
│   ├── build_kintex7_4x_ddr3_board.py      # Profile 2 unrouted board generator (108x80 mm, 115 HS nets)
│   ├── zynq7020_ddr3_routed_*.kicad_pcb    # 6 routed Zynq-7020 boards (5 topologies + 7628)
│   ├── kintex7_7k325t_4x_ddr3_routed_*.kicad_pcb # 5 routed Kintex-7 4x DDR3L boards (5 topologies)
│   └── legacy_v1/             # Archived & length-matched legacy v1 boards + report
├── src/ddr_router/            # Automated KiCad DDR router Python + C++17 package
├── tests/                     # Full automated pytest suite
├── pyproject.toml
└── README.md
```

## Quick Start (Windows PowerShell)

```powershell
# 1. Route a Zynq-7020 2x DDR3L board (default --engine xp, fly_by on JLC04161H-3313)
C:\Users\andy1\github\ddr-router-test\.venv\Scripts\ddr-router.exe route `
  --input C:\Users\andy1\github\ddr-router-test\examples\zynq7020_ddr3_unrouted.kicad_pcb `
  --output C:\Users\andy1\github\ddr-router-test\examples\zynq7020_ddr3_routed_flyby.kicad_pcb `
  --topology fly_by --stackup JLC04161H-3313 `
  --render-dir C:\Users\andy1\github\ddr-router-test\benchmarks\renders

# 2. Route a Kintex-7 XC7K325T-FFG900 4x Inline DDR3L board (e.g. 2-level binary H/T-tree)
C:\Users\andy1\github\ddr-router-test\.venv\Scripts\ddr-router.exe route `
  --input C:\Users\andy1\github\ddr-router-test\examples\kintex7_7k325t_4x_ddr3_unrouted.kicad_pcb `
  --output C:\Users\andy1\github\ddr-router-test\examples\kintex7_7k325t_4x_ddr3_routed_t_topology.kicad_pcb `
  --topology t_topology --stackup JLC04161H-3313 `
  --render-dir C:\Users\andy1\github\ddr-router-test\benchmarks\renders

# 3. Run independent G0..G6 quality gate & KiCad 10 DRC audit
C:\Users\andy1\github\ddr-router-test\.venv\Scripts\python.exe -m ddr_router.verify.xp_gate `
  --pcb C:\Users\andy1\github\ddr-router-test\examples\zynq7020_ddr3_routed_flyby.kicad_pcb `
  --topology fly_by

# 4. Generate dual-mode & split-layer renders (by_layer, by_group, layer_vs_group, fcu_bcu_by_group)
C:\Users\andy1\github\ddr-router-test\.venv\Scripts\ddr-router.exe render `
  --input C:\Users\andy1\github\ddr-router-test\examples\kintex7_7k325t_4x_ddr3_routed_flyby.kicad_pcb `
  --out-dir C:\Users\andy1\github\ddr-router-test\benchmarks\renders --prefix kintex7_flyby

# 5. Run the complete automated test suite
C:\Users\andy1\github\ddr-router-test\.venv\Scripts\python.exe -m pytest C:\Users\andy1\github\ddr-router-test\tests -v
```

See [docs/ENVIRONMENT.md](docs/ENVIRONMENT.md) for local KiCad 10 (`kicad-cli.exe`), MSVC ARM64, and `.venv` environment setup details, and [benchmarks/benchmark_scorecard.md](benchmarks/benchmark_scorecard.md) for the full 6-tier 25-board benchmark comparison.
