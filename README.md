# DDR Router for KiCad (Hybrid XP Engine)

> **Quick Navigation:** [docs/README.md](docs/README.md) (full module guide & new-computer handoff) · [TODO.md](TODO.md) (prioritized continuation roadmap) · [docs/RL_4LAYER_MIN_AREA_REPORT.md](docs/RL_4LAYER_MIN_AREA_REPORT.md) (`0201` 4L RL `35.3×42.4 mm` & Kintex-7 Stage-0) · [docs/PERFORMANCE_OPTIMIZATION_REPORT.md](docs/PERFORMANCE_OPTIMIZATION_REPORT.md) (`NVIDIA RTX Spark N1X` C++/Par/NEON audit, `2.8–3.9×`)

A fully automated, KiCad 10-verified DDR3/DDR3L PCB router featuring a **Five-Pillar Elastic Routing & Optimization Engine** with **Universal Arbitrary-Layout Generalization (Zero Per-Layout Tuning)** across 4-layer JLCPCB controlled-impedance stackups:
- **Profile 1 — 32-bit Zynq-7020 (`XC7Z020-CLG400`) + 2× DDR3L (`MT41K256M16TW-107`, `U2..U3`)**: `72.0 × 64.0 mm` down to **`43.0 × 43.0 mm` (`-59.9%` area, 4L)**, **`38.0 × 41.5 mm` (`-65.8%`, 6L)**, and **`37.0 × 40.5 mm` (`-67.5%` area, `49.72%` density, 8L)**, `71` high-speed DDR3L nets (`BYTE0..3`, `125` sink paths)
- **Profile 2 — 64-bit Kintex-7 (`XC7K325T-FFG900`) + 4× Inline DDR3L (`MT41K256M16TW-107`, `U2..U5`)**: `108.0 × 80.0 mm` down to `58.0 × 55.0 mm` (`-63.1%` area) and multi-layer condensed **`64.5 × 68.0 mm` (6L) / `60.0 × 66.5 mm` (`-53.8%`, 8L)**, `115` high-speed DDR3L nets (`BYTE0..7`, `223` sink paths)
- **Universal Arbitrary PCB Layouts & Multi-Layer (`2/4/6/8L`) RL Database**: Connectivity-driven controller/DRAM/VTT passive auto-discovery (`SOC_CTRL`, `MEM_NORTH`/`MEM_SOUTH`, `RN_TERM*`), hierarchical JEDEC regex net classification (`/MEM/DQ*`, `/MEM/DQS*`, `/MEM/CK*`), arbitrary-axis `K`-cluster placement compaction (`compact_placement_universal`), universal 8-direction coupled diff-pair backbones, `NLAYERS = 2..6` multi-layer native octilinear routing (`--ortho-bias`, `--inner-bonus`), and a 26-board / `176`-trajectory Pass-1/fine-tune/Pass-2 RL routing dataset (`benchmarks/RL_TESTCASE_DATABASE_REPORT.md`).

Every benchmark board uses **verbatim official KiCad 10 BGA & SMD footprints** (`Xilinx_CLG400`, `Xilinx_FFG900_FFG901`, `Micron_FBGA-96_7.5x13.5mm_Layout9x16_P0.8mm`, `0402` passives) with solid inner `In1.Cu` (`GND`) and `In2.Cu` (`VDD_DDR` + `VTT` island) planes and **`0` KiCad 10 DRC errors / `0` unconnected items** in BOTH `as-saved` and `--refill-zones` states.

## Supported Hardware, Stackups & Topologies

- **Stackup Presets (JLCPCB `2/4/6/8`-Layer, 1.6 mm):**
  - `2L` Bus-to-Bus: **`JLC02161H-2L`** (`2` sig / `0` planes, `50 Ω` SE = `0.150 mm`, `100 Ω` diff = `0.130 / 0.180 mm`)
  - `4L` Primary: **`JLC04161H-3313`** (`2` sig / `2` planes, `50 Ω` SE = `0.140 mm`, `100 Ω` diff = `0.120 / 0.180 mm`, `3W/4W/5W` spacing)
  - `4L` Secondary: **`JLC04161H-7628`** (`2` sig / `2` planes, `50 Ω` SE = `0.340 mm`, `100 Ω` diff = `0.200 / 0.180 mm`, automated oversubscription reporting)
  - `6L` Condensed Stripline: **`JLC06161H-3313`** (`4` sig `F/In2/In3/B` + `2` planes `In1=GND, In4=VDD_DDR`, `0.135 mm` outer / `0.115 mm` inner stripline, 2D-FVM TEM delay `6.852 ps/mm`)
  - `8L` Ultra-Condensed Dual-GND Stripline: **`JLC08161H-3313`** (`5` sig `F/In2/In3/In5/B` + `3` planes `In1=GND, In4=GND, In6=VDD_DDR`, `0.135 mm` outer / `0.110 mm` inner stripline, 2D-FVM TEM delay `6.852 ps/mm`)
- **All 5 User-Selectable ACC/CK Topologies** (plus point-to-point `BYTE0..3` / `BYTE0..7` data lanes):
  - **`fly_by`** — Monotonic `U1 -> U2 -> ... -> U_N -> R_VTT` chain
  - **`t_topology`** — Balanced binary T-tree (`M0`) for 2× DRAM and 2-level binary H/T-tree (`M0 -> M_L/M_R -> U2..U5`) for 4× inline DRAM
  - **`daisy_chain`** — Zero-stub sequential pin-to-pin chain
  - **`star`** — Centralized hub with symmetric spokes
  - **`multidrop`** — Shared trunk spine with bounded drop taps

## Five-Pillar Elastic Routing & Optimization Engine (`--engine xp`, default)

See [docs/XP_DDR_ALGORITHMS.md](docs/XP_DDR_ALGORITHMS.md) and [docs/ALGORITHM_PLAN.md](docs/ALGORITHM_PLAN.md) for the complete mathematical & algorithmic specification:

1. **Continuous-mm Coupled Diff-Pair Backbones (`diff_pair_backbone.py`)**: Synthesizes `CK` + `DQS0..3` first in floating-point mm (`0.120/0.180 mm` on `3313`, `0.200/0.180 mm` / in-place `0.160/0.140 mm` on `7628`) with symmetric dogbone vias (`Δvias = 0`) and `45°` phase trim (**`SPEC-1 = 0.0000 mm / 0v` (`6/6`)** across all 11 upgraded Zynq-7020 boards).
2. **Native C++17 Elastic Octilinear Core (`native_octilinear.cpp`, `native_router.py`)**: Auto-compiled MSVC ARM64 `O(1)` Dial-bucket router with `--exact-data-vias 2` (`36/36` `DQ/DM` exact `2` vias, `Δvias = 0`), hard `max_acc_vias <= 4`, smooth radial elastic corridor springs, soft forward `U1 -> U2 -> U3 -> R_VTT` chaining, `--open-r2 16` (`7628`), and `In2.Cu` void avoidance.
3. **Sequential Sparse HiGHS Elastic Spring LPs (`elastic_optimizer.py`)**: Multi-joint `45°` hinge subdivision (`elastic_tauten_and_open_channels`, `elastic_length_breathe_and_plow_accordions`, `elastic_isometric_crosstalk_spread`) featuring rigid coupled-unit shifting (`Δx_P == Δx_N`), `>= 0.308 mm` via-hole exclusion, neighbor-plowing bay inflation, elastic via micro-sliding, and hard isometric length conservation (`|ΔL_net| <= 0.05 mm`).
4. **Fine `0.005 mm` Impedance-Ladder Restoration & `0.15 mm` GND Stitching (`post_optimize.py`, `bus_untangler.py`)**: `0.26 mm` necked-segment subdivision lifting `SE ±10%` to **`93.54–97.30%`** and `Diff ±10%` to **`94.29–97.68%`** (`3313`), plus drill-to-pad-safe `<= 1.495 mm` GND return stitching (up to **`96.63%`** coverage).
5. **Universal `K`-Cluster Placement Compaction & Perpendicular `3W` Gap-Capacity Calipers (`placement_compactor.py`, `channel_heatmap.py`)**: Connectivity-driven IC/cluster discovery (`discover_ic_roles_and_clusters` -> `ICClusterDiscovery`), arbitrary-axis `K`-cluster lossless compaction (`compact_placement_universal` -> `UniversalCompactionResult` across `1..N` DRAMs and arbitrary rotations with `0.0000 mm²` overlap & `0` KiCad 10 DRC errors; `72×64 mm -> 43×43 mm`, **`-59.9%` area** on Zynq-7020), and orientation-invariant discrete **perpendicular (`⊥`) `3W` gap-capacity caliper rungs (`GapRung` & `CorridorGaugeRung`)** with stackup-scaled defaults.

All routed boards pass `save_filled_planes` inner-plane persistence, `require_connected_dual_drc` (`0/0` errors/opens BOTH `as-saved` and `--refill-zones`), Profile 1+2 `G0..G6` gates (`xp_gate.py`), and dual/split + channel-caliper renders (`renderer.py`). Deterministic pre-route self-calibration (`XPPipelineOptions(auto_calibrate=True)`) derives `open_r2`, `(spread, via_cost)`, and multi-regime retry schedules automatically from the board's `3W` channel capacity ratio $\kappa$ with **zero per-layout tuning**. Fast `< 30s` in-place tuning API: `tune_routed_pcb_inplace(...)`.

## Repository Structure

```text
.
├── baseline/                  # Manually engineered KiCad 10 reference PCB, schematic & renders
├── benchmarks/                # 46-board 4D evaluation + 26-case 2/4/6/8L RL database, plots & renders
│   ├── EVALUATION_REPORT.md   # Full 46-board 4D evaluation report (Before vs After Pareto Push + 3W Calipers)
│   ├── RL_TESTCASE_DATABASE_REPORT.md # 26-case 2/4/6/8L Pass-1 vs Pass-2 RL report, policy & schema docs
│   ├── evaluation_results.{json,csv}  # Unified 46-board evaluation dataset (25 Zynq-7020 + 21 Kintex-7)
│   ├── rl_testcase_db/        # 26 unrouted + Pass-1/Pass-2 PCBs, fine_tuned_policy.json & 176-traj JSONL
│   └── eval_plots/            # 10 dark-theme dashboards, Pareto push, 3W calipers, 2D EM & RL galleries
├── docs/
│   ├── README.md              # Master documentation map, module guide & new-computer handoff
│   ├── ENVIRONMENT.md         # Local toolchain paths, versions & invocation guide
│   ├── STACKUP_AND_CONSTRAINTS.md  # JLCPCB 3313/7628 impedance, pinouts & constraint schema
│   ├── ALGORITHM_PLAN.md      # End-to-end automated DDR router architecture
│   ├── XP_DDR_ALGORITHMS.md   # Hybrid XP algorithm spec & G0..G6 gates
│   ├── RL_4LAYER_MIN_AREA_REPORT.md # 4L 0201 RL min-area & C++17 LM report (Zynq 35.3x42.4, Kintex-7 Stage-0)
│   ├── PERFORMANCE_OPTIMIZATION_REPORT.md # Spark N1X 20-core ARM64 C++/Par/NEON audit & Amdahl model
│   └── perf_patches/          # Isolated git-applyable optimization patches (cpp, parallelism, simd)
├── examples/
│   ├── build_zynq7020_ddr3_board.py        # Profile 1 unrouted board generator (72x64 mm, 71 HS nets)
│   ├── build_kintex7_4x_ddr3_board.py      # Profile 2 unrouted board generator (108x80 mm, 115 HS nets)
│   ├── zynq7020_ddr3_routed_*.kicad_pcb    # 6 routed Zynq-7020 boards (5 topologies + 7628)
│   ├── compact_zynq7020/                   # 5 routed compact Zynq-7020 boards (52x50 -> 43x43 mm) + unrouted seeds
│   ├── kintex7_7k325t_4x_ddr3_routed_*.kicad_pcb # 5 routed Kintex-7 4x DDR3L boards (5 topologies)
│   └── legacy_v1/             # Archived & length-matched legacy v1 boards + report
├── src/ddr_router/            # Automated KiCad DDR router, 4D evaluation & RL dataset engine (Python + C++17)
│   ├── eval/                  # 4D evaluation engine (Placement/Routing Density, Skew/Vias, 2D Laplace EM)
│   └── rl_dataset/            # 26-case 2/4/6/8L generator, 22-D state features, feedforward runner & tuner
├── tests/                     # Full automated pytest suite
├── pyproject.toml
└── README.md
```

## 4D DDR PCB Evaluation Engine (`ddr-router evaluate`)

The `ddr_router.eval` package (`src/ddr_router/eval/`) benchmarks **all 46 routed DDR3L PCBs** (`25` Task 1 Zynq-7020 including `5` compact boards `52×50 → 43×43 mm` + `21` Task 2 Kintex-7 boards `108×80 → 58×55 mm`) across four independent geometry, DRC, timing, and electromagnetic field engines — pushing the Zynq-7020 Pareto frontier from **`70.930`** (`zynq_codex_flyby_tuned`) to **`78.225`** (`zynq_xp_compact_46x45_t_topology`, `0/0` dual DRC, `SPEC-1 = 0.0000 mm / 0v`, `SE±10% = 94.66%`, `Diff±10% = 94.59%`, `mNEXT = 5.995%`) and achieving **`5.005%` `mNEXT`** on `72×64 mm` `t_topology`:

1. **Placement Density (`placement_density.py`, 20%):** Exact `Edge.Cuts` polygon extraction, per-side (`F.Cu`/`B.Cu`) component courtyard utilization, XY projected union, convex-hull/AABB packing ratios, active DDR pin density (`pins/cm²`), controller-to-DRAM courtyard gap, DRAM center-to-center pitch, and per-side STRtree overlap verification (`0.0000 mm²` on all 46 boards; strict monotonicity on both Zynq-7020 `43×43 (54.16) > 45×43 (53.38) > 46×45 (50.61) > 52×50 (45.14) > 72×64 (35.79)` and Kintex-7 `58×55 (61.98) > 72×64 (51.37) > 80×68 (46.70) > 108×80 (36.76)`).
2. **Routing Density, Whole-Routing-Area Outlines & Perpendicular `3W` Channel Calipers (`routing_density.py` + `channel_heatmap.py`, 15%):** Buffered Shapely union of routed HS copper enclosed by **AABB**, **Convex Hull**, and **Concave Alpha-Outline** (`union.buffer(+2.5 mm).buffer(-2.0 mm)`), wirelength per alpha/hull area (`mm/mm²`), outer copper fill %, `F.Cu`/`B.Cu` share, inner-plane HS trace length, Prim octile-MST detour ratio, and discrete perpendicular (`⊥`) `3W` gap-capacity caliper rungs (`GapRung`, `CorridorGaugeRung`).
3. **Routing Quality, Uncontrolled-Via Skew & Memory Specs (`quality_metrics.py`, 35%):** Read-only SHA-256 cached KiCad 10.0.9 DRC (`--refill-zones` + as-saved in `%TEMP%\ddr_eval_drc_cache\`), 4-layer (`F.Cu/In1.Cu/In2.Cu/B.Cu`) copper graph extraction, `G6` length parity, dangling stub detection, octilinear bend purity, `3W` spacing, return-path GND stitching coverage (`<= 1.50 mm`), **uncontrolled-via-length (`via_controlled_length_assumed = False`, `0.0 mm / 0.0 ps` per via)** pure-trace skew `ΔL (mm)` + `Δvias`, and **Xilinx UG933 / UG586 / JEDEC JESD79-3F (`MT41K256M16TW-107`)** `SPEC-1..SPEC-5` memory-spec auditing.
4. **2D Inhomogeneous Laplace PDE & MTL Modal EM Field Solver (`em_solver.py`, 30%):** Vertex-centered finite-volume quasi-static 2D Laplace PDE (`div(eps * grad(phi)) = 0` for SPD Maxwell capacitance `C` and vacuum `C0 -> L = mu0 * eps0 * inv(C0)`) across `JLC04161H-3313` and `JLC04161H-7628` conformal soldermask/prepreg/core cross-sections (zero closed-form heuristics), 2M-port modal eigendecomposition for single-aggressor and true M-conductor multi-aggressor NEXT/FEXT (`1.35 V` swing, `t_r = 150 ps`), `S31`/`S41` at `800 MHz`, reference-plane macro void/split crossings, and accordion self-coupling delay push-out.

See [benchmarks/EVALUATION_REPORT.md](benchmarks/EVALUATION_REPORT.md) for the complete 46-board scorecard, Before vs. After Pareto push, perpendicular `3W` channel gauges, and dark-theme dashboards under `benchmarks/eval_plots/`.

## Multi-Layer (`2/4/6/8L`) RL Testcase & Trajectory Database

The `ddr_router.rl_dataset` package (`src/ddr_router/rl_dataset/`) and `benchmarks/rl_testcase_db/` provide a **26-board multi-stackup contextual-bandit / offline-RL benchmark** (`16` plane-less `JLC02161H-2L` bus-to-bus permutation boards across `same_0deg`, `rot90`, `reversed`, and `randomized` regimes with strict `enable_pin_swap=False` + `10` condensed `4L / 6L / 8L` DDR3L subsystems with `0.0000 mm²` courtyard overlap) and **`176` causal `(state, action, outcome, advantage)` JSONL trajectories** (`rl_routing_dataset.jsonl`):

- **2D Laplace FVM Stripline Physics & Area Condensation (`8L < 6L < 4L`):** Verifies $\mathbf{L}\,\mathbf{C}_0 = \mu_0 \varepsilon_0 \mathbf{I}$ (`rtol < 1e-11`), $Z_0 \in [50.95, 52.76]\ \Omega$, and TEM stripline delay `6.852 ps/mm > 6.5 ps/mm >` outer microstrip delay across `JLC06161H-3313` (`In2.Cu, In3.Cu`) and `JLC08161H-3313` (`In2.Cu, In3.Cu, In5.Cu`), condensing Zynq-7020 `72×64 -> 43×43 -> 38×41.5 -> 37×40.5 mm` (`-67.5%`) and Kintex-7 `108×80 -> 71×73.5 -> 64.5×68 -> 60×66.5 mm` (`-53.8%`).
- **Pass-1 Uniform Baseline vs. 7-Regime Fine-Tuned Pass-2:** Single-shot deterministic XP routing (`auto_calibrate=False, native_seed=1`) improves net completion from **`25/26 (96.2%) -> 26/26 (100.0%)`**, KiCad 10 DRC-clean boards from **`20/26 -> 21/26`** (`16/16` DRC-clean on `2L`, `0`-via planar river routing on all `8` `2L_same` + `2L_rot90` boards), `6L/8L` inner-stripline copper share from **`39.01% -> 44.26%`** (`41.22%` on `6L`, `48.32%` on `8L`), and mean scalar RL reward from **`111.68 -> 127.92 (+16.25)`**.

See [benchmarks/RL_TESTCASE_DATABASE_REPORT.md](benchmarks/RL_TESTCASE_DATABASE_REPORT.md) for the complete 26-case Pass-1 vs. Pass-2 tables, per-regime fine-tuned policy, area-condensation progression, dataset schema, and the 3 dark-theme RL galleries (`rl_pass1_vs_pass2_dashboard.png`, `rl_bus2l_gallery.png`, `rl_multilayer_condensation_gallery.png`).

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

# 5. Run the 4D DDR PCB evaluation engine (Placement/Routing Density, Skew/Vias, 2D Laplace EM)
C:\Users\andy1\github\ddr-router-test\.venv\Scripts\ddr-router.exe evaluate `
  --task all --workers 8 --plots `
  --output-dir C:\Users\andy1\github\ddr-router-test\benchmarks

# 6. Run Pass-1 / 7-Regime Fine-Tune / Pass-2 RL sweeps across all 26 2/4/6/8-layer testcases
C:\Users\andy1\github\ddr-router-test\.venv\Scripts\python.exe `
  C:\Users\andy1\github\ddr-router-test\benchmarks\run_rl_database_passes.py --workers 8

# 7. Run the complete automated test suite (341 tests across 36 suites)
C:\Users\andy1\github\ddr-router-test\.venv\Scripts\python.exe -m pytest C:\Users\andy1\github\ddr-router-test\tests -v
```

See [docs/ENVIRONMENT.md](docs/ENVIRONMENT.md) for local KiCad 10 (`kicad-cli.exe`), MSVC ARM64, and `.venv` environment setup details, [benchmarks/EVALUATION_REPORT.md](benchmarks/EVALUATION_REPORT.md) for the comprehensive 46-board 4D evaluation report & 2D EM dashboards, and [benchmarks/benchmark_scorecard.md](benchmarks/benchmark_scorecard.md) for the 7-tier 30-board routing benchmark scorecard.
