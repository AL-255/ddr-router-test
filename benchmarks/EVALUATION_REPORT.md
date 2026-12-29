# Comprehensive 4D DDR3L PCB Evaluation Report (`zynq7020` & `kintex7`)

> **Dataset Coverage:** `41` routed DDR3L PCBs across **Task 1 (`zynq7020`, `20` boards, 32-bit DQ, `71` HS nets, `125` `U1 -> sink` paths)** and **Task 2 (`kintex7`, `21` boards, 64-bit DQ, `115` HS nets, `223` `U1 -> sink` paths)**.  
> **Timing & Via Physics Rule:** Standard `1.60 mm` 4-layer through-hole vias have **uncontrolled electrical length** (`via_controlled_length_assumed = False`, `0.0 mm / 0.0 ps` per via). Every timing check separates **pure-trace length skew `ΔL (mm)` [pure-trace 2D-EM delay `ΔT (ps)`]** from **path via-count difference `Δvias` (`max_path_vias`)**, audited against **Xilinx UG933**, **Xilinx UG586**, and **JEDEC JESD79-3F (`MT41K256M16TW-107`)** specifications.

## 1. Architecture & Four Evaluation Dimensions

Each board is parsed once into a canonical `BoardModel` and evaluated across four orthogonal physics and geometry engines under `src/ddr_router/eval/`, combined into a `0..100` composite score:

$$\text{Composite}_{100} = 0.35\,\text{RoutingQuality}_{100} + 0.30\,\text{EM\_SI}_{100} + 0.20\,\text{PlacementDensity}_{100} + 0.15\,\text{RoutingDensity}_{100}$$

1. **Placement Density (`placement_density.py`, 20%):** Exact `Edge.Cuts` polygon area, per-side (`F.Cu`/`B.Cu`) component courtyard sums, XY projected union, convex-hull & bounding-box packing ratios, active DDR pad density (`pins/cm²`), controller-to-DRAM courtyard gap, DRAM center-to-center pitch, and per-side STRtree overlap verification (opposite-side `F.Cu`/`B.Cu` stacking is never penalized).
2. **Routing Density & Whole-Routing-Area Outlines (`routing_density.py`, 15%):** Exact buffered Shapely union of all routed HS copper (`F.Cu`, `In1.Cu`, `In2.Cu`, `B.Cu` tracks, vias, and active DDR pads) enclosed by **three** polygons: **AABB**, **Convex Hull**, and **Concave Alpha-Outline** (`union.buffer(+2.5 mm).buffer(-2.0 mm)`), plus wirelength density (`mm/mm²`), outer-layer copper fill %, `F.Cu`/`B.Cu` share, inner-plane HS trace length, and Prim octile-MST detour ratio.
3. **Routing Quality, Uncontrolled-Via Skew & Memory Specs (`quality_metrics.py`, 35%):** Read-only SHA-256 cached KiCad 10.0.9 DRC (`--refill-zones` + as-saved in `%TEMP%\ddr_eval_drc_cache\`), 4-layer copper graph extraction, `G6` length parity, dangling stub detection, octilinear bend purity, `3W` spacing, return-path GND via coverage (`<= 1.50 mm`), pure-trace EM skew + `Δvias`, and `SPEC-1..SPEC-5` memory compliance.
4. **2D Inhomogeneous Laplace PDE & MTL Modal EM Solver (`em_solver.py`, 30%):** Vertex-centered finite-volume quasi-static 2D Laplace PDE (`div(eps * grad(phi)) = 0` for SPD Maxwell capacitance `C` and vacuum `C0 -> L = mu0 * eps0 * inv(C0)`) across `JLC04161H-3313` and `JLC04161H-7628` dielectrics and conformal LPI soldermask (zero closed-form formulas), 2M-port modal transmission-line eigendecomposition for single-pair and M-conductor simultaneous-switching NEXT/FEXT (`1.35 V` DDR3L swing, `t_r = 150 ps`), `S31`/`S41` at `800 MHz`, reference-plane macro void/split crossings, and accordion meander self-coupling delay push-out.

### Authoritative Memory Specification Gates (`via_delay = 0.0 ps`, `via_length = 0.0 mm`)

| Spec ID | Signal Group | Strict UG933 / UG586 Trace Limit | JEDEC / MIG Relaxed Window | Via Parity & Cap Requirement |
| --- | --- | --- | --- | --- |
| `SPEC-1` | Diff Pairs (`CK_P/N`, `DQSx_P/N`) | `abs(L_P - L_N) <= 0.25 mm` (`~1.5 ps`) | `<= 0.25 mm` | `Δvias(P, N) == 0`; `DQS <= 2`, `CK <= 4` |
| `SPEC-2` | Intra-Byte `DQ[7:0], DM` vs `DQS` | `abs(ΔL) <= 1.65 mm` (`±10 ps`; `0.83 mm` @ 1600) | `<= 1.65 mm` (`4.13 mm` deskew) | `Δvias(DQ, DQS) == 0` (strict); `max_vias <= 2` |
| `SPEC-3` | Clocked `ACC` (`24` nets) vs `CK` @ each DRAM | `abs(ΔL) <= 1.65 mm` (`±10 ps`) | `<= 20.0 mm` (`±125 ps` `1T` `tIS/tIH`) | `max_path_vias <= 4` (`Δvias` tracked) |
| `SPEC-4` | Write-Leveling (`L_CK - L_DQS` @ each lane) | `0.0 mm <= L_CK - L_DQS <= 84.0 mm` | `-25.0 mm <= L_CK - L_DQS <= 206.0 mm` | `Δvias(CK, DQS)` tracked |
| `SPEC-5` | Max Trace Length, Stubs & DRC | `0/0` DRC, `100%` paths, `DQ<=140 mm`, `ACC<=198 mm` | Same connectivity & DRC gates | Fly-by stub `<= 2.0 mm`, VTT `<= 12.0 mm` |

## 2. Visual Dashboards & 2D EM Cross-Section Figures

![2D Laplace EM Field Cross-Sections and Coupling Curves](eval_plots/em_cross_section_fields.png)

![Task 1 Zynq-7020 20-Board Evaluation Dashboard](eval_plots/task1_zynq7020_dashboard.png)

![Task 2 Kintex-7 21-Board Evaluation Dashboard](eval_plots/task2_kintex7_dashboard.png)

![Task 2 Density vs 2D EM Crosstalk and Skew Pareto Frontier](eval_plots/task2_density_vs_em_pareto.png)

![Whole-Routing-Area Outlines Gallery](eval_plots/routing_area_outlines_gallery.png)

## 3. Task 1: Zynq-7020 Dual-DDR3L (`zynq7020`) (`20` Boards)

### 3.1 Master Composite & Pareto Scorecard

| Board ID | Tier | Topology | Stackup | Composite | PD Score | RD Score | RQ Score | EM Score | DRC (Err/Unc) | UG933/586 | JEDEC-1066 | Pareto | Rank | Time (s) |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: | ---: | ---: |
| `zynq_baseline` | `manual_baseline` | `fly_by` | `JLC04161H-3313` | **51.694** | 35.608 | 17.190 | 76.610 | 50.603 | 0/0 | FAIL | FAIL | Yes | 1 | 7.872 |
| `zynq_codex_control_routed` | `baseline_codex` | `fly_by` | `JLC04161H-3313` | **64.789** | 35.788 | 72.417 | 70.797 | 73.299 | 0/0 | FAIL | FAIL | Yes | 1 | 8.364 |
| `zynq_codex_flyby_routed` | `baseline_codex` | `fly_by` | `JLC04161H-3313` | **67.977** | 35.788 | 78.526 | 76.799 | 73.870 | 0/0 | FAIL | FAIL | Yes | 1 | 8.741 |
| `zynq_codex_flyby_tuned` | `baseline_codex` | `fly_by` | `JLC04161H-3313` | **70.930** | 35.788 | 77.226 | 82.776 | 77.389 | 0/0 | FAIL | FAIL | Yes | 1 | 5.187 |
| `zynq_codex_multidrop_routed` | `baseline_codex` | `multidrop` | `JLC04161H-3313` | **66.706** | 35.788 | 68.221 | 74.339 | 77.654 | 0/0 | FAIL | FAIL | Yes | 1 | 20.072 |
| `zynq_codex_multidrop_tuned` | `baseline_codex` | `multidrop` | `JLC04161H-3313` | **68.719** | 35.788 | 67.305 | 81.848 | 76.063 | 0/0 | FAIL | FAIL | Yes | 1 | 21.303 |
| `zynq_xp_flyby` | `xp` | `fly_by` | `JLC04161H-3313` | **63.514** | 35.788 | 78.915 | 73.091 | 63.125 | 0/0 | FAIL | FAIL | Yes | 1 | 3.433 |
| `zynq_xp_flyby_7628` | `xp` | `fly_by` | `JLC04161H-7628` | **52.578** | 35.788 | 76.657 | 64.475 | 37.853 | 0/0 | FAIL | FAIL | No | 2 | 27.528 |
| `zynq_xp_t_topology` | `xp` | `t_topology` | `JLC04161H-3313` | **62.359** | 35.788 | 79.357 | 72.094 | 60.215 | 0/0 | FAIL | FAIL | Yes | 1 | 25.470 |
| `zynq_xp_daisy_chain` | `xp` | `daisy_chain` | `JLC04161H-3313` | **66.307** | 35.788 | 77.839 | 73.472 | 72.527 | 0/0 | FAIL | FAIL | Yes | 1 | 19.193 |
| `zynq_xp_star` | `xp` | `star` | `JLC04161H-3313` | **63.897** | 35.788 | 77.315 | 71.000 | 67.642 | 0/0 | FAIL | FAIL | No | 2 | 22.458 |
| `zynq_xp_multidrop` | `xp` | `multidrop` | `JLC04161H-3313` | **60.963** | 35.788 | 78.909 | 71.510 | 56.470 | 0/0 | FAIL | FAIL | Yes | 1 | 22.432 |
| `zynq_v1_flyby_matched` | `legacy_v1_matched` | `fly_by` | `JLC04161H-3313` | **51.471** | 33.889 | 77.345 | 55.507 | 45.547 | 0/0 | FAIL | FAIL | No | 2 | 22.367 |
| `zynq_v1_flyby_orig` | `legacy_v1_orig` | `fly_by` | `JLC04161H-3313` | **44.099** | 33.889 | 79.889 | 33.100 | 45.842 | 1295/0 | FAIL | FAIL | Yes | 1 | 19.625 |
| `zynq_v1_t_topology_matched` | `legacy_v1_matched` | `t_topology` | `JLC04161H-3313` | **45.962** | 34.013 | 71.513 | 55.607 | 29.899 | 0/0 | FAIL | FAIL | No | 3 | 25.385 |
| `zynq_v1_t_topology_orig` | `legacy_v1_orig` | `t_topology` | `JLC04161H-3313` | **41.998** | 34.013 | 80.080 | 33.561 | 38.125 | 1295/0 | FAIL | FAIL | Yes | 1 | 20.813 |
| `zynq_v1_multidrop_matched` | `legacy_v1_matched` | `multidrop` | `JLC04161H-3313` | **53.275** | 34.013 | 80.617 | 58.881 | 45.905 | 0/0 | FAIL | FAIL | Yes | 1 | 17.775 |
| `zynq_v1_multidrop_orig` | `legacy_v1_orig` | `multidrop` | `JLC04161H-3313` | **44.989** | 34.013 | 80.645 | 35.144 | 45.963 | 1295/0 | FAIL | FAIL | Yes | 1 | 18.724 |
| `zynq_v1_flyby_7628_matched` | `legacy_v1_matched` | `fly_by` | `JLC04161H-7628` | **46.755** | 34.013 | 81.135 | 53.725 | 29.928 | 0/0 | FAIL | FAIL | Yes | 1 | 19.948 |
| `zynq_v1_flyby_7628_orig` | `legacy_v1_orig` | `fly_by` | `JLC04161H-7628` | **37.964** | 34.013 | 81.056 | 28.734 | 29.820 | 1303/0 | FAIL | FAIL | No | 2 | 18.656 |

### 3.2 Placement Density Metrics

| Board ID | Board W×H (mm) | Board Area (mm²) | FPs (F/B) | Courtyard Total (mm²) | Board Density (%) | Projected (%) | Hull Area (mm²) | Hull Density (%) | Active Pins | Pin Density (/cm²) | Ctrl-DRAM Gap (mm) | DRAM C2C (mm) | Overlap (mm² / pairs) | PD Score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `zynq_baseline` | 72.0×64.0 | 4608.00 | 65 (29/36) | 761.75 | 16.53 | 15.79 | 1815.52 | 40.08 | 196 | 4.25 | 10.35 | 26.00 | 0.0000 / 0 | 35.608 |
| `zynq_codex_control_routed` | 72.0×64.0 | 4608.00 | 55 (46/9) | 745.01 | 16.17 | 15.94 | 1744.19 | 42.11 | 196 | 4.25 | 10.35 | 26.00 | 0.0000 / 0 | 35.788 |
| `zynq_codex_flyby_routed` | 72.0×64.0 | 4608.00 | 55 (46/9) | 745.01 | 16.17 | 15.94 | 1744.19 | 42.11 | 196 | 4.25 | 10.35 | 26.00 | 0.0000 / 0 | 35.788 |
| `zynq_codex_flyby_tuned` | 72.0×64.0 | 4608.00 | 55 (46/9) | 745.01 | 16.17 | 15.94 | 1744.19 | 42.11 | 196 | 4.25 | 10.35 | 26.00 | 0.0000 / 0 | 35.788 |
| `zynq_codex_multidrop_routed` | 72.0×64.0 | 4608.00 | 55 (46/9) | 745.01 | 16.17 | 15.94 | 1744.19 | 42.11 | 196 | 4.25 | 10.35 | 26.00 | 0.0000 / 0 | 35.788 |
| `zynq_codex_multidrop_tuned` | 72.0×64.0 | 4608.00 | 55 (46/9) | 745.01 | 16.17 | 15.94 | 1744.19 | 42.11 | 196 | 4.25 | 10.35 | 26.00 | 0.0000 / 0 | 35.788 |
| `zynq_xp_flyby` | 72.0×64.0 | 4608.00 | 55 (46/9) | 745.01 | 16.17 | 15.94 | 1744.19 | 42.11 | 196 | 4.25 | 10.35 | 26.00 | 0.0000 / 0 | 35.788 |
| `zynq_xp_flyby_7628` | 72.0×64.0 | 4608.00 | 55 (46/9) | 745.01 | 16.17 | 15.94 | 1744.19 | 42.11 | 196 | 4.25 | 10.35 | 26.00 | 0.0000 / 0 | 35.788 |
| `zynq_xp_t_topology` | 72.0×64.0 | 4608.00 | 55 (46/9) | 745.01 | 16.17 | 15.94 | 1744.19 | 42.11 | 196 | 4.25 | 10.35 | 26.00 | 0.0000 / 0 | 35.788 |
| `zynq_xp_daisy_chain` | 72.0×64.0 | 4608.00 | 55 (46/9) | 745.01 | 16.17 | 15.94 | 1744.19 | 42.11 | 196 | 4.25 | 10.35 | 26.00 | 0.0000 / 0 | 35.788 |
| `zynq_xp_star` | 72.0×64.0 | 4608.00 | 55 (46/9) | 745.01 | 16.17 | 15.94 | 1744.19 | 42.11 | 196 | 4.25 | 10.35 | 26.00 | 0.0000 / 0 | 35.788 |
| `zynq_xp_multidrop` | 72.0×64.0 | 4608.00 | 55 (46/9) | 745.01 | 16.17 | 15.94 | 1744.19 | 42.11 | 196 | 4.25 | 10.35 | 26.00 | 0.0000 / 0 | 35.788 |
| `zynq_v1_flyby_matched` | 72.0×64.0 | 4608.00 | 55 (46/9) | 745.01 | 16.17 | 15.94 | 2465.67 | 29.79 | 196 | 4.25 | 10.35 | 26.00 | 0.0000 / 0 | 33.889 |
| `zynq_v1_flyby_orig` | 72.0×64.0 | 4608.00 | 55 (46/9) | 745.01 | 16.17 | 15.94 | 2465.67 | 29.79 | 196 | 4.25 | 10.35 | 26.00 | 0.0000 / 0 | 33.889 |
| `zynq_v1_t_topology_matched` | 72.0×64.0 | 4608.00 | 55 (55/0) | 745.01 | 16.17 | 16.17 | 2465.67 | 30.21 | 196 | 4.25 | 10.35 | 26.00 | 0.0000 / 0 | 34.013 |
| `zynq_v1_t_topology_orig` | 72.0×64.0 | 4608.00 | 55 (55/0) | 745.01 | 16.17 | 16.17 | 2465.67 | 30.21 | 196 | 4.25 | 10.35 | 26.00 | 0.0000 / 0 | 34.013 |
| `zynq_v1_multidrop_matched` | 72.0×64.0 | 4608.00 | 55 (55/0) | 745.01 | 16.17 | 16.17 | 2465.67 | 30.21 | 196 | 4.25 | 10.35 | 26.00 | 0.0000 / 0 | 34.013 |
| `zynq_v1_multidrop_orig` | 72.0×64.0 | 4608.00 | 55 (55/0) | 745.01 | 16.17 | 16.17 | 2465.67 | 30.21 | 196 | 4.25 | 10.35 | 26.00 | 0.0000 / 0 | 34.013 |
| `zynq_v1_flyby_7628_matched` | 72.0×64.0 | 4608.00 | 55 (55/0) | 745.01 | 16.17 | 16.17 | 2465.67 | 30.21 | 196 | 4.25 | 10.35 | 26.00 | 0.0000 / 0 | 34.013 |
| `zynq_v1_flyby_7628_orig` | 72.0×64.0 | 4608.00 | 55 (55/0) | 745.01 | 16.17 | 16.17 | 2465.67 | 30.21 | 196 | 4.25 | 10.35 | 26.00 | 0.0000 / 0 | 34.013 |

### 3.3 Routing Density & Whole-Routing-Area Outlines

| Board ID | HS Nets | AABB Area (mm²) | Hull Area (mm²) | Alpha Area (mm²) | Alpha Perim (mm) | Alpha Verts (Comps) | Board Util (%) | vs Comp Hull (%) | HS Wirelength (mm) | WL / Alpha (mm/mm²) | Outer Fill (%) | F.Cu / B.Cu (%) | Inner HS (mm) | Octile Detour | RD Score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `zynq_baseline` | 71 | 3037.29 | 2806.12 | 2725.07 | 220.83 | 75 (1) | 59.14 | 150.10 | 6016.02 | 2.208 | 14.83 | 45.2/48.6 | 373.42 | 2.365 | 17.190 |
| `zynq_codex_control_routed` | 71 | 1782.99 | 1539.61 | 1584.75 | 150.27 | 58 (1) | 34.39 | 90.86 | 3168.97 | 2.000 | 15.87 | 44.2/55.8 | 0.00 | 1.238 | 72.417 |
| `zynq_codex_flyby_routed` | 71 | 1711.51 | 1390.09 | 1437.42 | 143.51 | 48 (1) | 31.19 | 82.41 | 3074.30 | 2.139 | 16.72 | 47.7/52.3 | 0.00 | 1.201 | 78.526 |
| `zynq_codex_flyby_tuned` | 71 | 1715.02 | 1388.23 | 1436.33 | 143.37 | 51 (1) | 31.17 | 82.35 | 3281.47 | 2.285 | 17.88 | 46.9/53.1 | 0.00 | 1.282 | 77.226 |
| `zynq_codex_multidrop_routed` | 71 | 1975.56 | 1638.29 | 1702.31 | 152.42 | 42 (1) | 36.94 | 97.60 | 3181.17 | 1.869 | 14.61 | 45.3/54.7 | 0.00 | 1.243 | 68.221 |
| `zynq_codex_multidrop_tuned` | 71 | 1953.82 | 1620.54 | 1685.49 | 151.78 | 41 (1) | 36.58 | 96.64 | 3376.89 | 2.003 | 15.62 | 45.4/54.6 | 0.00 | 1.320 | 67.305 |
| `zynq_xp_flyby` | 71 | 1699.85 | 1385.87 | 1430.05 | 141.31 | 56 (1) | 31.03 | 81.99 | 3057.79 | 2.138 | 16.44 | 45.7/54.3 | 0.00 | 1.195 | 78.915 |
| `zynq_xp_flyby_7628` | 71 | 1748.29 | 1451.25 | 1490.29 | 144.98 | 62 (1) | 32.34 | 85.44 | 3055.17 | 2.050 | 24.49 | 45.2/54.8 | 0.00 | 1.194 | 76.657 |
| `zynq_xp_t_topology` | 71 | 1637.32 | 1378.61 | 1425.13 | 140.03 | 48 (1) | 30.93 | 81.71 | 3018.51 | 2.118 | 16.45 | 47.1/52.9 | 0.00 | 1.179 | 79.357 |
| `zynq_xp_daisy_chain` | 71 | 1690.25 | 1397.30 | 1446.81 | 141.07 | 73 (1) | 31.40 | 82.95 | 3124.37 | 2.159 | 16.58 | 46.7/53.3 | 0.00 | 1.221 | 77.839 |
| `zynq_xp_star` | 71 | 1797.55 | 1430.98 | 1481.96 | 143.54 | 59 (1) | 32.16 | 84.97 | 3003.29 | 2.027 | 15.75 | 48.7/51.3 | 0.00 | 1.174 | 77.315 |
| `zynq_xp_multidrop` | 71 | 1753.33 | 1394.81 | 1441.15 | 142.85 | 54 (1) | 31.27 | 82.63 | 2993.31 | 2.077 | 15.99 | 47.1/52.9 | 0.00 | 1.170 | 78.909 |
| `zynq_v1_flyby_matched` | 71 | 2198.34 | 1818.89 | 1637.67 | 175.60 | 109 (1) | 35.54 | 66.42 | 3674.41 | 2.244 | 13.48 | 46.7/53.3 | 0.00 | 1.433 | 77.345 |
| `zynq_v1_flyby_orig` | 71 | 1717.24 | 1555.32 | 1572.82 | 158.83 | 81 (1) | 34.13 | 63.79 | 3602.16 | 2.290 | 13.82 | 46.8/53.2 | 0.00 | 1.405 | 79.889 |
| `zynq_v1_t_topology_matched` | 71 | 2028.47 | 1665.72 | 1566.31 | 173.48 | 136 (1) | 33.99 | 63.52 | 4530.62 | 2.893 | 16.35 | 48.4/51.6 | 0.00 | 1.794 | 71.513 |
| `zynq_v1_t_topology_orig` | 71 | 1691.18 | 1533.73 | 1522.83 | 159.64 | 109 (1) | 33.05 | 61.76 | 3693.09 | 2.425 | 13.97 | 49.3/50.7 | 0.00 | 1.462 | 80.080 |
| `zynq_v1_multidrop_matched` | 71 | 1726.45 | 1535.30 | 1512.13 | 159.17 | 108 (1) | 32.81 | 61.33 | 3667.44 | 2.425 | 14.30 | 48.3/51.7 | 0.00 | 1.452 | 80.617 |
| `zynq_v1_multidrop_orig` | 71 | 1726.45 | 1535.30 | 1512.13 | 159.17 | 108 (1) | 32.81 | 61.33 | 3663.51 | 2.423 | 14.29 | 48.4/51.6 | 0.00 | 1.451 | 80.645 |
| `zynq_v1_flyby_7628_matched` | 71 | 1707.04 | 1523.81 | 1497.71 | 159.54 | 114 (1) | 32.50 | 60.74 | 3662.37 | 2.445 | 14.39 | 47.5/52.5 | 0.00 | 1.450 | 81.135 |
| `zynq_v1_flyby_7628_orig` | 71 | 1707.04 | 1523.81 | 1497.71 | 159.54 | 114 (1) | 32.50 | 60.74 | 3673.64 | 2.453 | 14.38 | 47.5/52.5 | 0.00 | 1.455 | 81.056 |

### 3.4 Routing Quality, KiCad 10 DRC, Vias, Return-Path & Bends

| Board ID | DRC Refill (E/U/W) | DRC Saved (E/U) | Paths | HS Vias | Max/Mean Vias | Ret-Path (%) | Inner HS (mm / segs) | Obtuse (%) | 90° / Acute | 3W (%) | Nom W (%) | Stubs (cnt / mm) | G6 Δ (mm) | Same-Net Clr (mm) | RQ Score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `zynq_baseline` | 0/0/46 | 0/188 | 125/125 | 147 | 4/2.07 | 82.31 | 373.42 / 273 | 99.67 | 13/2 | 90.93 | 97.24 | 0 / 0.00 | 0.0000 | 0.160 | 76.610 |
| `zynq_codex_control_routed` | 0/0/40 | 0/0 | 125/125 | 218 | 7/3.07 | 32.57 | 0.00 / 0 | 100.00 | 0/0 | 63.24 | 100.00 | 0 / 0.00 | 0.0000 | 0.000 | 70.797 |
| `zynq_codex_flyby_routed` | 0/0/40 | 0/0 | 125/125 | 208 | 10/2.93 | 31.73 | 0.00 / 0 | 100.00 | 0/0 | 56.22 | 90.93 | 0 / 0.00 | 0.0000 | 0.070 | 76.799 |
| `zynq_codex_flyby_tuned` | 0/0/40 | 0/0 | 125/125 | 208 | 10/2.93 | 31.73 | 0.00 / 0 | 100.00 | 0/0 | 70.60 | 95.03 | 0 / 0.00 | 0.0000 | 0.070 | 82.776 |
| `zynq_codex_multidrop_routed` | 0/0/40 | 0/0 | 125/125 | 206 | 8/2.90 | 32.52 | 0.00 / 0 | 99.88 | 2/0 | 52.11 | 93.01 | 0 / 0.00 | 0.0000 | 0.001 | 74.339 |
| `zynq_codex_multidrop_tuned` | 0/0/40 | 0/0 | 125/125 | 206 | 8/2.90 | 32.52 | 0.00 / 0 | 99.91 | 2/0 | 72.30 | 95.36 | 0 / 0.00 | 0.0000 | 0.001 | 81.848 |
| `zynq_xp_flyby` | 0/0/79 | 0/0 | 125/125 | 200 | 9/2.82 | 62.00 | 0.00 / 0 | 100.00 | 0/0 | 75.89 | 83.59 | 0 / 0.00 | 0.0000 | 0.001 | 73.091 |
| `zynq_xp_flyby_7628` | 0/0/63 | 0/0 | 125/125 | 217 | 9/3.06 | 44.70 | 0.00 / 0 | 100.00 | 0/0 | 48.97 | 46.88 | 0 / 0.00 | 0.0000 | 0.000 | 64.475 |
| `zynq_xp_t_topology` | 0/0/82 | 0/0 | 125/125 | 217 | 9/3.06 | 63.13 | 0.00 / 0 | 100.00 | 0/0 | 81.59 | 83.31 | 0 / 0.00 | 0.0000 | 0.001 | 72.094 |
| `zynq_xp_daisy_chain` | 0/0/84 | 0/0 | 125/125 | 216 | 9/3.04 | 62.50 | 0.00 / 0 | 100.00 | 0/0 | 80.12 | 82.35 | 0 / 0.00 | 0.0000 | 0.021 | 73.472 |
| `zynq_xp_star` | 0/0/92 | 0/0 | 125/125 | 221 | 8/3.11 | 66.97 | 0.00 / 0 | 99.83 | 2/0 | 77.42 | 83.17 | 0 / 0.00 | 0.0000 | 0.000 | 71.000 |
| `zynq_xp_multidrop` | 0/0/80 | 0/0 | 125/125 | 202 | 9/2.85 | 61.39 | 0.00 / 0 | 100.00 | 0/0 | 81.35 | 82.02 | 0 / 0.00 | 0.0000 | 0.000 | 71.510 |
| `zynq_v1_flyby_matched` | 0/0/126 | 0/224 | 125/125 | 276 | 14/3.89 | 80.80 | 0.00 / 0 | 25.28 | 2734/20 | 73.70 | 0.00 | 9 / 3.40 | 0.2000 | 0.000 | 55.507 |
| `zynq_v1_flyby_orig` | 1295/0/126 | 1295/224 | 125/125 | 276 | 14/3.89 | 80.80 | 0.00 / 0 | 16.96 | 2702/20 | 72.97 | 0.00 | 9 / 3.40 | 0.2000 | 0.000 | 33.100 |
| `zynq_v1_t_topology_matched` | 0/0/228 | 0/219 | 125/125 | 306 | 11/4.31 | 72.55 | 0.00 / 0 | 69.69 | 2614/0 | 77.93 | 0.00 | 8 / 3.95 | 0.8000 | 0.008 | 55.607 |
| `zynq_v1_t_topology_orig` | 1295/0/232 | 1295/219 | 125/125 | 294 | 11/4.14 | 73.81 | 0.00 / 0 | 11.70 | 2620/15 | 76.77 | 0.00 | 8 / 3.95 | 1.6000 | 0.000 | 33.561 |
| `zynq_v1_multidrop_matched` | 0/0/134 | 0/246 | 125/125 | 301 | 15/4.24 | 82.39 | 0.00 / 0 | 14.75 | 2602/17 | 77.15 | 0.00 | 5 / 0.70 | 0.3000 | 0.000 | 58.881 |
| `zynq_v1_multidrop_orig` | 1295/0/134 | 1295/246 | 125/125 | 301 | 15/4.24 | 82.39 | 0.00 / 0 | 11.46 | 2602/18 | 77.26 | 0.00 | 5 / 0.70 | 0.3000 | 0.000 | 35.144 |
| `zynq_v1_flyby_7628_matched` | 0/0/129 | 0/239 | 125/125 | 299 | 14/4.21 | 76.59 | 0.00 / 0 | 13.79 | 2792/15 | 71.96 | 0.00 | 8 / 1.30 | 1.6000 | 0.000 | 53.725 |
| `zynq_v1_flyby_7628_orig` | 1303/0/129 | 1303/239 | 125/125 | 299 | 14/4.21 | 76.59 | 0.00 / 0 | 11.25 | 2778/15 | 71.50 | 0.00 | 8 / 1.30 | 5.0000 | 0.000 | 28.734 |

### 3.5 Uncontrolled-Via-Length (`0.0 mm/via`) Trace Skew, Via Parity & Memory Spec Compliance

| Board ID | SPEC-1 Diff `ΔL` (mm / ps) | SPEC-1 `Δv` (sym / max_v / pass) | SPEC-2 Byte `ΔL` (mm / ps) | SPEC-2 `Δv` (par / max_v / <=1.65mm / pass) | SPEC-3 ACC→CK `ΔL` (mm / ps) | SPEC-3 `Δv` (par / max_v / <=1.65 / <=20mm / pass) | SPEC-4 WL `CK−DQS` (mm, strict/MIG) | Max Len DQ / ACC (mm) | Memory Spec Summary |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `zynq_baseline` | 0.513 mm / 2.89 ps | 0v (6/6, max 2v, FAIL) | 2.811 mm / 14.46 ps | 0v (36/36, max 2v, 22/36, FAIL) | 43.407 mm / 238.74 ps | 2v (30/48, max 3v, 6/34/48, FAIL) | [19.44, 128.03] (FAIL/PASS) | 56.60 / 172.45 | `FAIL; pass=[DRC,CONN,SPEC5_LEN,STUB,BYTE_VIA<=2,ACC_VIA<=4]; fail=[SPEC1_DIFF,SPEC2_BYTE,SPEC3_ACC,SPEC4_WL]; ΔL/Δv: SK1=0.51mm/0v, SK2=2.81mm/0v, ACC=43.41mm/2v, WL=[19.4,128.0]mm` |
| `zynq_codex_control_routed` | 15.298 mm / 87.13 ps | 4v (2/6, max 4v, FAIL) | 11.340 mm / 72.35 ps | 4v (14/36, max 4v, 15/36, FAIL) | 41.195 mm / 259.11 ps | 2v (26/48, max 6v, 4/32/48, FAIL) | [2.28, 35.51] (PASS/PASS) | 34.72 / 96.61 | `FAIL; pass=[DRC,CONN,SPEC4_WL,SPEC5_LEN,STUB]; fail=[SPEC1_DIFF,SPEC2_BYTE,SPEC3_ACC,BYTE_VIA<=2,ACC_VIA<=4]; ΔL/Δv: SK1=15.30mm/4v, SK2=11.34mm/4v, ACC=41.20mm/2v, WL=[2.3,35.5]mm` |
| `zynq_codex_flyby_routed` | 1.526 mm / 8.70 ps | 0v (6/6, max 2v, FAIL) | 11.944 mm / 62.94 ps | 2v (28/36, max 2v, 13/36, FAIL) | 47.343 mm / 289.52 ps | 6v (21/48, max 8v, 8/38/48, FAIL) | [-1.23, 40.62] (FAIL/PASS) | 32.10 / 99.52 | `FAIL; pass=[DRC,CONN,SPEC5_LEN,STUB,BYTE_VIA<=2]; fail=[SPEC1_DIFF,SPEC2_BYTE,SPEC3_ACC,SPEC4_WL,ACC_VIA<=4]; ΔL/Δv: SK1=1.53mm/0v, SK2=11.94mm/2v, ACC=47.34mm/6v, WL=[-1.2,40.6]mm` |
| `zynq_codex_flyby_tuned` | 0.195 mm / 1.11 ps | 0v (6/6, max 2v, PASS) | 11.044 mm / 57.59 ps | 2v (28/36, max 2v, 14/36, FAIL) | 31.449 mm / 198.99 ps | 6v (21/48, max 8v, 5/45/48, FAIL) | [14.75, 52.64] (PASS/PASS) | 32.10 / 99.52 | `FAIL; pass=[DRC,CONN,SPEC1_DIFF,SPEC4_WL,SPEC5_LEN,STUB,BYTE_VIA<=2]; fail=[SPEC2_BYTE,SPEC3_ACC,ACC_VIA<=4]; ΔL/Δv: SK1=0.20mm/0v, SK2=11.04mm/2v, ACC=31.45mm/6v, WL=[14.7,52.6]mm` |
| `zynq_codex_multidrop_routed` | 1.609 mm / 9.17 ps | 0v (6/6, max 2v, FAIL) | 9.582 mm / 58.87 ps | 2v (31/36, max 2v, 10/36, FAIL) | 79.035 mm / 478.05 ps | 4v (22/48, max 6v, 0/31/48, FAIL) | [0.85, 40.66] (PASS/PASS) | 31.08 / 109.89 | `FAIL; pass=[DRC,CONN,SPEC4_WL,SPEC5_LEN,STUB,BYTE_VIA<=2]; fail=[SPEC1_DIFF,SPEC2_BYTE,SPEC3_ACC,ACC_VIA<=4]; ΔL/Δv: SK1=1.61mm/0v, SK2=9.58mm/2v, ACC=79.04mm/4v, WL=[0.8,40.7]mm` |
| `zynq_codex_multidrop_tuned` | 0.195 mm / 1.11 ps | 0v (6/6, max 2v, PASS) | 6.831 mm / 45.80 ps | 2v (31/36, max 2v, 18/36, FAIL) | 62.732 mm / 385.06 ps | 4v (22/48, max 6v, 4/36/48, FAIL) | [16.79, 52.21] (PASS/PASS) | 32.68 / 109.52 | `FAIL; pass=[DRC,CONN,SPEC1_DIFF,SPEC4_WL,SPEC5_LEN,STUB,BYTE_VIA<=2]; fail=[SPEC2_BYTE,SPEC3_ACC,ACC_VIA<=4]; ΔL/Δv: SK1=0.20mm/0v, SK2=6.83mm/2v, ACC=62.73mm/4v, WL=[16.8,52.2]mm` |
| `zynq_xp_flyby` | 9.293 mm / 52.79 ps | 2v (2/6, max 4v, FAIL) | 8.119 mm / 46.26 ps | 4v (20/36, max 4v, 15/36, FAIL) | 34.323 mm / 217.51 ps | 4v (33/48, max 8v, 5/33/48, FAIL) | [1.37, 29.95] (PASS/PASS) | 34.80 / 86.34 | `FAIL; pass=[DRC,CONN,SPEC4_WL,SPEC5_LEN,STUB]; fail=[SPEC1_DIFF,SPEC2_BYTE,SPEC3_ACC,BYTE_VIA<=2,ACC_VIA<=4]; ΔL/Δv: SK1=9.29mm/2v, SK2=8.12mm/4v, ACC=34.32mm/4v, WL=[1.4,29.9]mm` |
| `zynq_xp_flyby_7628` | 11.633 mm / 66.24 ps | 2v (4/6, max 6v, FAIL) | 13.597 mm / 92.55 ps | 2v (27/36, max 4v, 16/36, FAIL) | 32.864 mm / 220.91 ps | 4v (17/48, max 8v, 7/37/48, FAIL) | [2.66, 39.53] (PASS/PASS) | 39.03 / 91.88 | `FAIL; pass=[DRC,CONN,SPEC4_WL,SPEC5_LEN,STUB]; fail=[SPEC1_DIFF,SPEC2_BYTE,SPEC3_ACC,BYTE_VIA<=2,ACC_VIA<=4]; ΔL/Δv: SK1=11.63mm/2v, SK2=13.60mm/2v, ACC=32.86mm/4v, WL=[2.7,39.5]mm` |
| `zynq_xp_t_topology` | 5.987 mm / 34.00 ps | 2v (3/6, max 4v, FAIL) | 10.088 mm / 64.25 ps | 4v (22/36, max 4v, 22/36, FAIL) | 60.242 mm / 367.10 ps | 2v (22/48, max 6v, 6/29/48, FAIL) | [7.52, 14.10] (PASS/PASS) | 34.75 / 93.70 | `FAIL; pass=[DRC,CONN,SPEC4_WL,SPEC5_LEN,STUB]; fail=[SPEC1_DIFF,SPEC2_BYTE,SPEC3_ACC,BYTE_VIA<=2,ACC_VIA<=4]; ΔL/Δv: SK1=5.99mm/2v, SK2=10.09mm/4v, ACC=60.24mm/2v, WL=[7.5,14.1]mm` |
| `zynq_xp_daisy_chain` | 15.031 mm / 85.61 ps | 2v (5/6, max 4v, FAIL) | 11.278 mm / 72.03 ps | 4v (21/36, max 4v, 18/36, FAIL) | 32.630 mm / 209.16 ps | 4v (21/48, max 8v, 1/39/48, FAIL) | [1.48, 38.70] (PASS/PASS) | 38.19 / 90.93 | `FAIL; pass=[DRC,CONN,SPEC4_WL,SPEC5_LEN,STUB]; fail=[SPEC1_DIFF,SPEC2_BYTE,SPEC3_ACC,BYTE_VIA<=2,ACC_VIA<=4]; ΔL/Δv: SK1=15.03mm/2v, SK2=11.28mm/4v, ACC=32.63mm/4v, WL=[1.5,38.7]mm` |
| `zynq_xp_star` | 6.212 mm / 35.38 ps | 2v (3/6, max 4v, FAIL) | 9.866 mm / 63.70 ps | 2v (20/36, max 4v, 15/36, FAIL) | 57.081 mm / 348.08 ps | 2v (26/48, max 6v, 2/37/48, FAIL) | [7.76, 17.28] (PASS/PASS) | 30.91 / 90.92 | `FAIL; pass=[DRC,CONN,SPEC4_WL,SPEC5_LEN,STUB]; fail=[SPEC1_DIFF,SPEC2_BYTE,SPEC3_ACC,BYTE_VIA<=2,ACC_VIA<=4]; ΔL/Δv: SK1=6.21mm/2v, SK2=9.87mm/2v, ACC=57.08mm/2v, WL=[7.8,17.3]mm` |
| `zynq_xp_multidrop` | 8.868 mm / 50.61 ps | 4v (2/6, max 4v, FAIL) | 12.373 mm / 79.44 ps | 4v (18/36, max 4v, 15/36, FAIL) | 52.115 mm / 318.47 ps | 4v (17/48, max 8v, 6/30/48, FAIL) | [4.23, 16.73] (PASS/PASS) | 37.47 / 86.75 | `FAIL; pass=[DRC,CONN,SPEC4_WL,SPEC5_LEN,STUB]; fail=[SPEC1_DIFF,SPEC2_BYTE,SPEC3_ACC,BYTE_VIA<=2,ACC_VIA<=4]; ΔL/Δv: SK1=8.87mm/4v, SK2=12.37mm/4v, ACC=52.11mm/4v, WL=[4.2,16.7]mm` |
| `zynq_v1_flyby_matched` | 62.074 mm / 351.88 ps | 2v (3/6, max 4v, FAIL) | 18.806 mm / 117.19 ps | 2v (24/36, max 4v, 9/36, FAIL) | 53.751 mm / 326.32 ps | 6v (17/48, max 10v, 4/22/48, FAIL) | [11.44, 51.92] (PASS/PASS) | 46.76 / 110.67 | `FAIL; pass=[DRC,CONN,SPEC4_WL,SPEC5_LEN,STUB]; fail=[SPEC1_DIFF,SPEC2_BYTE,SPEC3_ACC,BYTE_VIA<=2,ACC_VIA<=4]; ΔL/Δv: SK1=62.07mm/2v, SK2=18.81mm/2v, ACC=53.75mm/6v, WL=[11.4,51.9]mm` |
| `zynq_v1_flyby_orig` | 63.250 mm / 358.56 ps | 2v (3/6, max 4v, FAIL) | 15.114 mm / 95.48 ps | 2v (24/36, max 4v, 7/36, FAIL) | 53.999 mm / 327.73 ps | 6v (17/48, max 10v, 4/21/48, FAIL) | [11.44, 52.33] (PASS/PASS) | 42.81 / 110.67 | `FAIL; pass=[CONN,SPEC4_WL,SPEC5_LEN,STUB]; fail=[DRC,SPEC1_DIFF,SPEC2_BYTE,SPEC3_ACC,BYTE_VIA<=2,ACC_VIA<=4]; ΔL/Δv: SK1=63.25mm/2v, SK2=15.11mm/2v, ACC=54.00mm/6v, WL=[11.4,52.3]mm` |
| `zynq_v1_t_topology_matched` | 16.388 mm / 92.94 ps | 2v (4/6, max 4v, FAIL) | 14.539 mm / 93.94 ps | 4v (19/36, max 4v, 7/36, FAIL) | 30.124 mm / 162.60 ps | 6v (13/48, max 8v, 3/43/48, FAIL) | [13.85, 30.22] (PASS/PASS) | 54.50 / 83.40 | `FAIL; pass=[DRC,CONN,SPEC4_WL,SPEC5_LEN,STUB]; fail=[SPEC1_DIFF,SPEC2_BYTE,SPEC3_ACC,BYTE_VIA<=2,ACC_VIA<=4]; ΔL/Δv: SK1=16.39mm/2v, SK2=14.54mm/4v, ACC=30.12mm/6v, WL=[13.9,30.2]mm` |
| `zynq_v1_t_topology_orig` | 2.634 mm / 14.92 ps | 2v (4/6, max 4v, FAIL) | 12.059 mm / 77.33 ps | 4v (24/36, max 4v, 9/36, FAIL) | 28.286 mm / 153.46 ps | 6v (14/48, max 8v, 3/42/48, FAIL) | [30.57, 36.82] (PASS/PASS) | 39.57 / 83.40 | `FAIL; pass=[CONN,SPEC4_WL,SPEC5_LEN,STUB]; fail=[DRC,SPEC1_DIFF,SPEC2_BYTE,SPEC3_ACC,BYTE_VIA<=2,ACC_VIA<=4]; ΔL/Δv: SK1=2.63mm/2v, SK2=12.06mm/4v, ACC=28.29mm/6v, WL=[30.6,36.8]mm` |
| `zynq_v1_multidrop_matched` | 5.599 mm / 31.75 ps | 2v (4/6, max 4v, FAIL) | 15.739 mm / 99.09 ps | 4v (18/36, max 6v, 7/36, FAIL) | 28.969 mm / 179.37 ps | 6v (21/48, max 10v, 1/36/48, FAIL) | [21.42, 38.11] (PASS/PASS) | 43.53 / 91.10 | `FAIL; pass=[DRC,CONN,SPEC4_WL,SPEC5_LEN,STUB]; fail=[SPEC1_DIFF,SPEC2_BYTE,SPEC3_ACC,BYTE_VIA<=2,ACC_VIA<=4]; ΔL/Δv: SK1=5.60mm/2v, SK2=15.74mm/4v, ACC=28.97mm/6v, WL=[21.4,38.1]mm` |
| `zynq_v1_multidrop_orig` | 5.599 mm / 31.75 ps | 2v (4/6, max 4v, FAIL) | 16.224 mm / 101.84 ps | 4v (18/36, max 6v, 8/36, FAIL) | 28.969 mm / 179.37 ps | 6v (21/48, max 10v, 1/36/48, FAIL) | [21.80, 38.11] (PASS/PASS) | 43.53 / 91.10 | `FAIL; pass=[CONN,SPEC4_WL,SPEC5_LEN,STUB]; fail=[DRC,SPEC1_DIFF,SPEC2_BYTE,SPEC3_ACC,BYTE_VIA<=2,ACC_VIA<=4]; ΔL/Δv: SK1=5.60mm/2v, SK2=16.22mm/4v, ACC=28.97mm/6v, WL=[21.8,38.1]mm` |
| `zynq_v1_flyby_7628_matched` | 7.500 mm / 42.51 ps | 2v (2/6, max 4v, FAIL) | 37.979 mm / 232.99 ps | 4v (16/36, max 6v, 10/36, FAIL) | 30.171 mm / 161.27 ps | 6v (18/48, max 10v, 7/42/48, FAIL) | [21.35, 39.51] (PASS/PASS) | 63.03 / 84.00 | `FAIL; pass=[DRC,CONN,SPEC4_WL,SPEC5_LEN,STUB]; fail=[SPEC1_DIFF,SPEC2_BYTE,SPEC3_ACC,BYTE_VIA<=2,ACC_VIA<=4]; ΔL/Δv: SK1=7.50mm/2v, SK2=37.98mm/4v, ACC=30.17mm/6v, WL=[21.4,39.5]mm` |
| `zynq_v1_flyby_7628_orig` | 7.500 mm / 42.51 ps | 2v (2/6, max 4v, FAIL) | 37.979 mm / 232.99 ps | 4v (16/36, max 6v, 9/36, FAIL) | 30.319 mm / 162.15 ps | 6v (18/48, max 10v, 7/42/48, FAIL) | [21.35, 39.51] (PASS/PASS) | 63.03 / 84.00 | `FAIL; pass=[CONN,SPEC4_WL,SPEC5_LEN,STUB]; fail=[DRC,SPEC1_DIFF,SPEC2_BYTE,SPEC3_ACC,BYTE_VIA<=2,ACC_VIA<=4]; ΔL/Δv: SK1=7.50mm/2v, SK2=37.98mm/4v, ACC=30.32mm/6v, WL=[21.4,39.5]mm` |

### 3.6 2D Laplace PDE Impedance & MTL Modal Crosstalk (`1.35 V`, `t_r = 150 ps`, `800 MHz`)

| Board ID | Stackup | SE Nom / Mean Z0 (Ω) | SE ±10% (%) | Diff Nom / Mean Zdiff (Ω) | Diff ±10% (%) | Overall ±10% (%) | EM Delay SE / Odd (ps/mm) | Pair NEXT (mV / %) | Multi-Agg NEXT (mV / %) | Multi-Agg FEXT (mV / %) | S31 / S41 @ 800MHz (dB) | Ref Plane Cov (%) / Void (mm) | Accordion Push (ps / Ω) | Worst Victim <- Aggressor | EM Score |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `zynq_baseline` | `JLC04161H-3313` | 52.89 / 59.69 | 83.22 | 99.12 / 105.57 | 62.20 | 81.73 | 5.952 / 5.698 | 128.02 / 9.48% | 307.64 / 22.79% | 210.94 / 15.62% | -16.56 / -18.48 | 100.00% / 0.00 | 53.30 / 54.35 | `DDR_CKE` <- `DDR_ODT` | 50.603 |
| `zynq_codex_control_routed` | `JLC04161H-3313` | 52.89 / 53.35 | 93.09 | 99.12 / 109.10 | 38.66 | 92.61 | 5.952 / 5.698 | 78.43 / 5.81% | 122.92 / 9.11% | 113.91 / 8.44% | -20.08 / -24.42 | 97.46% / 80.43 | 0.34 / 1.76 | `DDR_CAS_B` <- `DDR_CKE` | 73.299 |
| `zynq_codex_flyby_routed` | `JLC04161H-3313` | 52.89 / 53.90 | 85.69 | 99.12 / 101.39 | 78.98 | 85.36 | 5.952 / 5.698 | 120.46 / 8.92% | 162.78 / 12.06% | 68.81 / 5.10% | -20.51 / -28.31 | 97.59% / 73.94 | 0.61 / 18.21 | `DDR_DQ25` <- `DDR_DQ27` | 73.870 |
| `zynq_codex_flyby_tuned` | `JLC04161H-3313` | 52.89 / 53.52 | 90.99 | 99.12 / 101.67 | 77.43 | 90.27 | 5.952 / 5.698 | 93.47 / 6.92% | 145.77 / 10.80% | 74.84 / 5.54% | -20.09 / -27.59 | 97.42% / 84.65 | 1.49 / 18.21 | `DDR_A4` <- `DDR_DQ20` | 77.389 |
| `zynq_codex_multidrop_routed` | `JLC04161H-3313` | 52.89 / 53.73 | 88.17 | 99.12 / 101.02 | 79.98 | 87.78 | 5.952 / 5.698 | 93.43 / 6.92% | 115.86 / 8.58% | 97.86 / 7.25% | -21.76 / -26.01 | 97.65% / 74.85 | 0.98 / 18.21 | `DDR_CAS_B` <- `DDR_DQ27` | 77.654 |
| `zynq_codex_multidrop_tuned` | `JLC04161H-3313` | 52.89 / 53.52 | 91.21 | 99.12 / 101.36 | 77.54 | 90.52 | 5.952 / 5.698 | 109.89 / 8.14% | 118.78 / 8.80% | 95.90 / 7.10% | -18.32 / -25.87 | 97.47% / 85.40 | 1.34 / 18.21 | `DDR_A10` <- `DDR_A11` | 76.063 |
| `zynq_xp_flyby` | `JLC04161H-3313` | 52.89 / 54.33 | 79.49 | 99.12 / 112.87 | 21.62 | 78.98 | 5.952 / 5.698 | 96.63 / 7.16% | 221.27 / 16.39% | 84.21 / 6.24% | -20.97 / -26.84 | 97.15% / 87.20 | 4.20 / 7.30 | `DDR_DQ28` <- `DDR_DQ29` | 63.125 |
| `zynq_xp_flyby_7628` | `JLC04161H-7628` | 51.01 / 65.28 | 40.67 | 100.45 / 123.54 | 0.00 | 40.13 | 6.138 / 5.714 | 182.74 / 13.54% | 327.85 / 24.29% | 197.66 / 14.64% | -14.95 / -20.81 | 97.04% / 90.48 | 0.74 / 21.18 | `DDR_DQ2` <- `DDR_DQ3` | 37.853 |
| `zynq_xp_t_topology` | `JLC04161H-3313` | 52.89 / 54.29 | 79.74 | 99.12 / 112.05 | 8.11 | 78.59 | 5.952 / 5.698 | 130.05 / 9.63% | 139.80 / 10.36% | 63.32 / 4.69% | -19.31 / -30.58 | 97.09% / 87.90 | 7.13 / 8.31 | `DDR_DQ16` <- `DDR_DQ19` | 60.215 |
| `zynq_xp_daisy_chain` | `JLC04161H-3313` | 52.89 / 54.49 | 77.82 | 99.12 / 108.94 | 63.49 | 77.64 | 5.952 / 5.698 | 97.26 / 7.20% | 131.68 / 9.75% | 76.90 / 5.70% | -20.35 / -27.45 | 97.32% / 83.78 | 1.78 / 20.13 | `DDR_DQ0` <- `DDR_DQS0_P` | 72.527 |
| `zynq_xp_star` | `JLC04161H-3313` | 52.89 / 54.33 | 79.92 | 99.12 / 110.66 | 29.86 | 78.72 | 5.952 / 5.698 | 85.70 / 6.35% | 168.74 / 12.50% | 70.49 / 5.22% | -21.29 / -28.02 | 97.14% / 86.03 | 3.50 / 18.21 | `DDR_A10` <- `DDR_BA0` | 67.642 |
| `zynq_xp_multidrop` | `JLC04161H-3313` | 52.89 / 54.38 | 79.87 | 99.12 / 116.50 | 13.25 | 79.09 | 5.952 / 5.698 | 141.54 / 10.48% | 237.72 / 17.61% | 86.41 / 6.40% | -16.83 / -26.61 | 96.57% / 102.62 | 5.08 / 14.98 | `DDR_DQ27` <- `DDR_DQS3_N` | 56.470 |
| `zynq_v1_flyby_matched` | `JLC04161H-3313` | 52.89 / 61.70 | 9.88 | 99.12 / 118.37 | 13.78 | 9.96 | 5.952 / 5.698 | 130.43 / 9.66% | 226.80 / 16.80% | 122.98 / 9.11% | -16.67 / -25.61 | 100.00% / 0.00 | 1.02 / 23.42 | `DDR_A2` <- `DDR_A4` | 45.547 |
| `zynq_v1_flyby_orig` | `JLC04161H-3313` | 52.89 / 61.69 | 10.04 | 99.12 / 117.89 | 15.57 | 10.17 | 5.952 / 5.698 | 130.43 / 9.66% | 226.80 / 16.80% | 122.98 / 9.11% | -16.67 / -25.61 | 100.00% / 0.00 | 1.04 / 23.42 | `DDR_A2` <- `DDR_A4` | 45.842 |
| `zynq_v1_t_topology_matched` | `JLC04161H-3313` | 52.89 / 62.62 | 0.00 | 99.12 / 117.05 | 13.98 | 0.24 | 5.952 / 5.698 | 143.55 / 10.63% | 303.11 / 22.45% | 140.12 / 10.38% | -16.18 / -25.27 | 100.00% / 0.00 | 179.38 / 23.42 | `DDR_A4` <- `DDR_A6` | 29.899 |
| `zynq_v1_t_topology_orig` | `JLC04161H-3313` | 52.89 / 62.62 | 0.00 | 99.12 / 117.54 | 10.88 | 0.46 | 5.952 / 5.698 | 143.55 / 10.63% | 303.11 / 22.45% | 140.12 / 10.38% | -16.18 / -25.42 | 100.00% / 0.00 | 5.10 / 23.42 | `DDR_A4` <- `DDR_A6` | 38.125 |
| `zynq_v1_multidrop_matched` | `JLC04161H-3313` | 52.89 / 62.61 | 0.00 | 99.12 / 118.15 | 10.29 | 0.42 | 5.952 / 5.698 | 106.25 / 7.87% | 246.90 / 18.29% | 93.88 / 6.95% | -18.60 / -25.85 | 100.00% / 0.00 | 0.19 / 1.09 | `DDR_A2` <- `DDR_BA0` | 45.905 |
| `zynq_v1_multidrop_orig` | `JLC04161H-3313` | 52.89 / 62.61 | 0.00 | 99.12 / 118.01 | 10.68 | 0.46 | 5.952 / 5.698 | 106.25 / 7.87% | 246.90 / 18.29% | 93.89 / 6.96% | -18.60 / -25.85 | 100.00% / 0.00 | 0.19 / 1.09 | `DDR_A2` <- `DDR_BA0` | 45.963 |
| `zynq_v1_flyby_7628_matched` | `JLC04161H-7628` | 51.01 / 84.37 | 0.00 | 100.45 / 149.76 | 9.80 | 0.32 | 6.138 / 5.714 | 204.32 / 15.13% | 333.78 / 24.72% | 201.25 / 14.91% | -14.17 / -19.04 | 100.00% / 0.00 | 2.86 / 43.00 | `DDR_DQ29` <- `DDR_DQ31` | 29.928 |
| `zynq_v1_flyby_7628_orig` | `JLC04161H-7628` | 51.01 / 84.37 | 0.00 | 100.45 / 150.40 | 9.08 | 0.32 | 6.138 / 5.714 | 204.32 / 15.13% | 333.78 / 24.72% | 201.25 / 14.91% | -14.17 / -19.04 | 100.00% / 0.00 | 2.86 / 43.00 | `DDR_DQ29` <- `DDR_DQ31` | 29.820 |

## 4. Task 2: Kintex-7 7K325T Quad-DDR3L (`kintex7`) (`21` Boards)

### 4.1 Master Composite & Pareto Scorecard

| Board ID | Tier | Topology | Stackup | Composite | PD Score | RD Score | RQ Score | EM Score | DRC (Err/Unc) | UG933/586 | JEDEC-1066 | Pareto | Rank | Time (s) |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: | ---: | ---: |
| `kintex7_xp_flyby` | `xp` | `fly_by` | `JLC04161H-3313` | **59.711** | 36.757 | 83.186 | 68.139 | 53.444 | 0/0 | FAIL | FAIL | Yes | 1 | 7.753 |
| `kintex7_xp_t_topology` | `xp` | `t_topology` | `JLC04161H-3313` | **62.009** | 36.757 | 88.563 | 69.372 | 56.978 | 0/0 | FAIL | FAIL | Yes | 1 | 45.515 |
| `kintex7_xp_daisy_chain` | `xp` | `daisy_chain` | `JLC04161H-3313` | **60.808** | 36.757 | 85.554 | 67.688 | 56.443 | 0/0 | FAIL | FAIL | Yes | 1 | 41.451 |
| `kintex7_xp_star` | `xp` | `star` | `JLC04161H-3313` | **62.536** | 36.757 | 88.222 | 70.612 | 57.456 | 0/0 | FAIL | FAIL | Yes | 1 | 8.958 |
| `kintex7_xp_multidrop` | `xp` | `multidrop` | `JLC04161H-3313` | **60.709** | 36.757 | 88.594 | 68.226 | 53.964 | 0/0 | FAIL | FAIL | Yes | 1 | 38.915 |
| `kintex7_codex_108x80_control_routed` | `baseline_codex_108x80` | `fly_by` | `JLC04161H-3313` | **61.779** | 36.757 | 91.029 | 65.372 | 59.642 | 0/0 | FAIL | FAIL | Yes | 1 | 45.115 |
| `kintex7_codex_108x80_multidrop_routed` | `baseline_codex_108x80` | `multidrop` | `JLC04161H-3313` | **61.252** | 36.757 | 78.720 | 63.132 | 66.656 | 0/0 | FAIL | FAIL | Yes | 1 | 42.218 |
| `kintex7_codex_108x80_guided_routed` | `baseline_codex_108x80` | `fly_by` | `JLC04161H-3313` | **66.148** | 36.757 | 86.256 | 72.017 | 68.841 | 0/0 | FAIL | FAIL | Yes | 1 | 36.099 |
| `kintex7_codex_108x80_guided_tuned` | `baseline_codex_108x80` | `fly_by` | `JLC04161H-3313` | **66.923** | 36.757 | 85.504 | 73.798 | 69.722 | 0/0 | FAIL | FAIL | Yes | 1 | 39.362 |
| `kintex7_compact_80x68_routed` | `baseline_codex_compact` | `multidrop` | `JLC04161H-3313` | **63.105** | 46.698 | 92.131 | 67.160 | 54.799 | 0/0 | FAIL | FAIL | Yes | 1 | 36.483 |
| `kintex7_compact_72x64_routed` | `baseline_codex_compact` | `multidrop` | `JLC04161H-3313` | **67.953** | 51.368 | 88.182 | 68.237 | 68.563 | 0/0 | FAIL | FAIL | Yes | 1 | 20.708 |
| `kintex7_compact_64x60_routed` | `baseline_codex_compact` | `multidrop` | `JLC04161H-3313` | **68.340** | 57.574 | 84.784 | 67.787 | 67.942 | 0/0 | FAIL | FAIL | Yes | 1 | 23.431 |
| `kintex7_compact_64x57_routed` | `baseline_codex_compact` | `multidrop` | `JLC04161H-3313` | **68.490** | 58.351 | 84.743 | 67.787 | 67.942 | 0/0 | FAIL | FAIL | Yes | 1 | 22.709 |
| `kintex7_compact_60x59_routed` | `baseline_codex_compact` | `multidrop` | `JLC04161H-3313` | **66.419** | 59.608 | 84.571 | 67.618 | 60.486 | 0/0 | FAIL | FAIL | Yes | 1 | 22.918 |
| `kintex7_compact_60x56_routed` | `baseline_codex_compact` | `multidrop` | `JLC04161H-3313` | **66.566** | 60.403 | 84.491 | 67.618 | 60.486 | 0/0 | FAIL | FAIL | Yes | 1 | 20.825 |
| `kintex7_compact_58x58_routed` | `baseline_codex_compact` | `multidrop` | `JLC04161H-3313` | **66.534** | 61.174 | 82.904 | 67.663 | 60.604 | 0/0 | FAIL | FAIL | Yes | 1 | 20.688 |
| `kintex7_compact_58x55_routed` | `baseline_codex_compact_58x55` | `multidrop` | `JLC04161H-3313` | **66.681** | 61.980 | 82.813 | 67.663 | 60.604 | 0/0 | FAIL | FAIL | Yes | 1 | 21.185 |
| `kintex7_compact_58x55_tap` | `baseline_codex_compact_58x55` | `multidrop` | `JLC04161H-3313` | **68.152** | 61.980 | 84.174 | 67.717 | 64.763 | 0/0 | FAIL | FAIL | Yes | 1 | 19.473 |
| `kintex7_compact_58x55_tap_tuned` | `baseline_codex_compact_58x55` | `multidrop` | `JLC04161H-3313` | **69.393** | 61.980 | 84.386 | 69.162 | 67.108 | 0/0 | FAIL | FAIL | Yes | 1 | 16.513 |
| `kintex7_compact_58x55_guided` | `baseline_codex_compact_58x55` | `fly_by` | `JLC04161H-3313` | **68.168** | 61.980 | 78.955 | 68.028 | 67.064 | 0/0 | FAIL | FAIL | No | 2 | 12.931 |
| `kintex7_compact_58x55_guided_tuned` | `baseline_codex_compact_58x55` | `fly_by` | `JLC04161H-3313` | **68.484** | 61.980 | 79.002 | 68.720 | 67.284 | 0/0 | FAIL | FAIL | Yes | 1 | 12.550 |

### 4.2 Placement Density Metrics

| Board ID | Board W×H (mm) | Board Area (mm²) | FPs (F/B) | Courtyard Total (mm²) | Board Density (%) | Projected (%) | Hull Area (mm²) | Hull Density (%) | Active Pins | Pin Density (/cm²) | Ctrl-DRAM Gap (mm) | DRAM C2C (mm) | Overlap (mm² / pairs) | PD Score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `kintex7_xp_flyby` | 108.0×80.0 | 8640.00 | 75 (62/13) | 1797.95 | 20.81 | 20.55 | 5071.62 | 35.00 | 338 | 3.91 | 12.15 | 22.40 | 0.0000 / 0 | 36.757 |
| `kintex7_xp_t_topology` | 108.0×80.0 | 8640.00 | 75 (62/13) | 1797.95 | 20.81 | 20.55 | 5071.62 | 35.00 | 338 | 3.91 | 12.15 | 22.40 | 0.0000 / 0 | 36.757 |
| `kintex7_xp_daisy_chain` | 108.0×80.0 | 8640.00 | 75 (62/13) | 1797.95 | 20.81 | 20.55 | 5071.62 | 35.00 | 338 | 3.91 | 12.15 | 22.40 | 0.0000 / 0 | 36.757 |
| `kintex7_xp_star` | 108.0×80.0 | 8640.00 | 75 (62/13) | 1797.95 | 20.81 | 20.55 | 5071.62 | 35.00 | 338 | 3.91 | 12.15 | 22.40 | 0.0000 / 0 | 36.757 |
| `kintex7_xp_multidrop` | 108.0×80.0 | 8640.00 | 75 (62/13) | 1797.95 | 20.81 | 20.55 | 5071.62 | 35.00 | 338 | 3.91 | 12.15 | 22.40 | 0.0000 / 0 | 36.757 |
| `kintex7_codex_108x80_control_routed` | 108.0×80.0 | 8640.00 | 75 (62/13) | 1797.95 | 20.81 | 20.55 | 5071.62 | 35.00 | 338 | 3.91 | 12.15 | 22.40 | 0.0000 / 0 | 36.757 |
| `kintex7_codex_108x80_multidrop_routed` | 108.0×80.0 | 8640.00 | 75 (62/13) | 1797.95 | 20.81 | 20.55 | 5071.62 | 35.00 | 338 | 3.91 | 12.15 | 22.40 | 0.0000 / 0 | 36.757 |
| `kintex7_codex_108x80_guided_routed` | 108.0×80.0 | 8640.00 | 75 (62/13) | 1797.95 | 20.81 | 20.55 | 5071.62 | 35.00 | 338 | 3.91 | 12.15 | 22.40 | 0.0000 / 0 | 36.757 |
| `kintex7_codex_108x80_guided_tuned` | 108.0×80.0 | 8640.00 | 75 (62/13) | 1797.95 | 20.81 | 20.55 | 5071.62 | 35.00 | 338 | 3.91 | 12.15 | 22.40 | 0.0000 / 0 | 36.757 |
| `kintex7_compact_80x68_routed` | 80.0×68.0 | 5440.00 | 75 (62/13) | 1797.95 | 33.05 | 32.63 | 3815.05 | 46.53 | 338 | 6.21 | 6.45 | 18.00 | 0.0000 / 0 | 46.698 |
| `kintex7_compact_72x64_routed` | 72.0×64.0 | 4608.00 | 75 (62/13) | 1797.95 | 39.02 | 38.52 | 3294.13 | 53.89 | 338 | 7.33 | 4.05 | 15.60 | 0.0000 / 0 | 51.368 |
| `kintex7_compact_64x60_routed` | 64.0×60.0 | 3840.00 | 75 (62/13) | 1797.95 | 46.82 | 46.23 | 2807.22 | 63.24 | 338 | 8.80 | 1.25 | 13.00 | 0.0000 / 0 | 57.574 |
| `kintex7_compact_64x57_routed` | 64.0×57.0 | 3648.00 | 75 (62/13) | 1797.95 | 49.29 | 48.66 | 2802.35 | 63.35 | 338 | 9.27 | 1.25 | 13.00 | 0.0000 / 0 | 58.351 |
| `kintex7_compact_60x59_routed` | 60.0×59.0 | 3540.00 | 75 (62/13) | 1797.95 | 50.79 | 50.15 | 2613.33 | 67.93 | 338 | 9.55 | 1.05 | 11.60 | 0.0000 / 0 | 59.608 |
| `kintex7_compact_60x56_routed` | 60.0×56.0 | 3360.00 | 75 (62/13) | 1797.95 | 53.51 | 52.83 | 2604.41 | 68.16 | 338 | 10.06 | 1.05 | 11.60 | 0.0000 / 0 | 60.403 |
| `kintex7_compact_58x58_routed` | 58.0×58.0 | 3364.00 | 75 (62/13) | 1797.95 | 53.45 | 52.77 | 2546.09 | 69.72 | 338 | 10.05 | 0.55 | 11.40 | 0.0000 / 0 | 61.174 |
| `kintex7_compact_58x55_routed` | 58.0×55.0 | 3190.00 | 75 (62/13) | 1797.95 | 56.36 | 55.65 | 2536.44 | 69.99 | 338 | 10.60 | 0.55 | 11.40 | 0.0000 / 0 | 61.980 |
| `kintex7_compact_58x55_tap` | 58.0×55.0 | 3190.00 | 75 (62/13) | 1797.95 | 56.36 | 55.65 | 2536.44 | 69.99 | 338 | 10.60 | 0.55 | 11.40 | 0.0000 / 0 | 61.980 |
| `kintex7_compact_58x55_tap_tuned` | 58.0×55.0 | 3190.00 | 75 (62/13) | 1797.95 | 56.36 | 55.65 | 2536.44 | 69.99 | 338 | 10.60 | 0.55 | 11.40 | 0.0000 / 0 | 61.980 |
| `kintex7_compact_58x55_guided` | 58.0×55.0 | 3190.00 | 75 (62/13) | 1797.95 | 56.36 | 55.65 | 2536.44 | 69.99 | 338 | 10.60 | 0.55 | 11.40 | 0.0000 / 0 | 61.980 |
| `kintex7_compact_58x55_guided_tuned` | 58.0×55.0 | 3190.00 | 75 (62/13) | 1797.95 | 56.36 | 55.65 | 2536.44 | 69.99 | 338 | 10.60 | 0.55 | 11.40 | 0.0000 / 0 | 61.980 |

### 4.3 Routing Density & Whole-Routing-Area Outlines

| Board ID | HS Nets | AABB Area (mm²) | Hull Area (mm²) | Alpha Area (mm²) | Alpha Perim (mm) | Alpha Verts (Comps) | Board Util (%) | vs Comp Hull (%) | HS Wirelength (mm) | WL / Alpha (mm/mm²) | Outer Fill (%) | F.Cu / B.Cu (%) | Inner HS (mm) | Octile Detour | RD Score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `kintex7_xp_flyby` | 115 | 4554.15 | 3337.71 | 3284.33 | 233.86 | 108 (1) | 38.01 | 64.76 | 7055.84 | 2.148 | 16.09 | 46.7/53.3 | 0.00 | 1.261 | 83.186 |
| `kintex7_xp_t_topology` | 115 | 4026.96 | 3126.26 | 3022.12 | 234.62 | 141 (1) | 34.98 | 59.59 | 6582.23 | 2.178 | 16.48 | 49.3/50.7 | 0.00 | 1.176 | 88.563 |
| `kintex7_xp_daisy_chain` | 115 | 4093.35 | 3131.08 | 3129.81 | 230.20 | 113 (1) | 36.23 | 61.71 | 7045.91 | 2.251 | 16.80 | 47.1/52.9 | 0.00 | 1.259 | 85.554 |
| `kintex7_xp_star` | 115 | 3957.66 | 3088.83 | 3031.34 | 229.58 | 124 (1) | 35.09 | 59.77 | 6652.03 | 2.194 | 16.57 | 50.7/49.3 | 0.00 | 1.189 | 88.222 |
| `kintex7_xp_multidrop` | 115 | 3906.80 | 3008.15 | 2981.50 | 228.59 | 94 (1) | 34.51 | 58.79 | 6800.07 | 2.281 | 17.24 | 50.9/49.1 | 0.00 | 1.215 | 88.594 |
| `kintex7_codex_108x80_control_routed` | 115 | 4019.84 | 2911.49 | 2835.97 | 229.03 | 75 (1) | 32.82 | 55.92 | 6808.32 | 2.401 | 18.76 | 44.2/55.8 | 0.00 | 1.215 | 91.029 |
| `kintex7_codex_108x80_multidrop_routed` | 115 | 4615.05 | 3638.61 | 3603.35 | 241.54 | 82 (1) | 41.70 | 71.05 | 7061.82 | 1.960 | 15.31 | 42.9/57.1 | 0.00 | 1.260 | 78.720 |
| `kintex7_codex_108x80_guided_routed` | 115 | 4212.77 | 3119.29 | 3070.49 | 230.29 | 101 (1) | 35.54 | 60.54 | 7147.43 | 2.328 | 18.12 | 41.0/59.0 | 0.00 | 1.276 | 86.256 |
| `kintex7_codex_108x80_guided_tuned` | 115 | 4328.87 | 3181.96 | 3089.28 | 233.46 | 120 (1) | 35.76 | 60.91 | 7304.35 | 2.364 | 18.47 | 41.4/58.6 | 0.00 | 1.304 | 85.504 |
| `kintex7_compact_80x68_routed` | 115 | 2774.80 | 2286.41 | 2152.91 | 196.17 | 82 (1) | 39.58 | 56.43 | 5198.37 | 2.415 | 18.98 | 42.5/57.5 | 0.00 | 1.184 | 92.131 |
| `kintex7_compact_72x64_routed` | 115 | 2275.24 | 1941.88 | 1982.12 | 178.16 | 87 (1) | 43.02 | 60.17 | 4750.58 | 2.397 | 19.40 | 44.5/55.5 | 0.00 | 1.248 | 88.182 |
| `kintex7_compact_64x60_routed` | 115 | 1956.35 | 1684.52 | 1727.69 | 163.14 | 62 (1) | 44.99 | 61.54 | 4270.84 | 2.472 | 20.48 | 43.6/56.4 | 0.00 | 1.350 | 84.784 |
| `kintex7_compact_64x57_routed` | 115 | 1956.35 | 1684.52 | 1727.69 | 163.14 | 62 (1) | 47.36 | 61.65 | 4270.84 | 2.472 | 20.48 | 43.6/56.4 | 0.00 | 1.350 | 84.743 |
| `kintex7_compact_60x59_routed` | 115 | 1840.09 | 1566.40 | 1599.28 | 157.86 | 74 (1) | 45.18 | 61.20 | 4119.59 | 2.576 | 21.20 | 42.8/57.2 | 0.00 | 1.391 | 84.571 |
| `kintex7_compact_60x56_routed` | 115 | 1840.09 | 1566.40 | 1599.28 | 157.86 | 74 (1) | 47.60 | 61.41 | 4119.59 | 2.576 | 21.20 | 42.8/57.2 | 0.00 | 1.391 | 84.491 |
| `kintex7_compact_58x58_routed` | 115 | 1854.71 | 1563.10 | 1602.75 | 156.11 | 67 (1) | 47.64 | 62.95 | 4042.30 | 2.522 | 20.93 | 40.4/59.6 | 0.00 | 1.402 | 82.904 |
| `kintex7_compact_58x55_routed` | 115 | 1854.71 | 1563.10 | 1602.75 | 156.11 | 67 (1) | 50.24 | 63.19 | 4042.30 | 2.522 | 20.93 | 40.4/59.6 | 0.00 | 1.402 | 82.813 |
| `kintex7_compact_58x55_tap` | 115 | 1804.81 | 1536.06 | 1564.47 | 154.64 | 68 (1) | 49.04 | 61.68 | 4024.08 | 2.572 | 21.37 | 40.2/59.8 | 0.00 | 1.396 | 84.174 |
| `kintex7_compact_58x55_tap_tuned` | 115 | 1783.79 | 1523.78 | 1555.72 | 153.94 | 65 (1) | 48.77 | 61.34 | 4038.65 | 2.596 | 21.75 | 40.2/59.8 | 0.00 | 1.401 | 84.386 |
| `kintex7_compact_58x55_guided` | 115 | 1983.55 | 1689.82 | 1701.82 | 162.65 | 86 (1) | 53.35 | 67.09 | 4163.76 | 2.447 | 20.42 | 42.1/57.9 | 0.00 | 1.444 | 78.955 |
| `kintex7_compact_58x55_guided_tuned` | 115 | 1981.65 | 1682.59 | 1697.02 | 162.03 | 87 (1) | 53.20 | 66.91 | 4180.56 | 2.463 | 20.75 | 42.1/57.9 | 0.00 | 1.450 | 79.002 |

### 4.4 Routing Quality, KiCad 10 DRC, Vias, Return-Path & Bends

| Board ID | DRC Refill (E/U/W) | DRC Saved (E/U) | Paths | HS Vias | Max/Mean Vias | Ret-Path (%) | Inner HS (mm / segs) | Obtuse (%) | 90° / Acute | 3W (%) | Nom W (%) | Stubs (cnt / mm) | G6 Δ (mm) | Same-Net Clr (mm) | RQ Score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `kintex7_xp_flyby` | 0/0/124 | 0/0 | 223/223 | 461 | 15/4.01 | 62.47 | 0.00 / 0 | 99.92 | 2/0 | 76.05 | 81.34 | 0 / 0.00 | 0.0000 | 0.000 | 68.139 |
| `kintex7_xp_t_topology` | 0/0/115 | 0/0 | 223/223 | 462 | 14/4.02 | 56.49 | 0.00 / 0 | 100.00 | 0/0 | 79.65 | 82.25 | 0 / 0.00 | 0.0000 | 0.001 | 69.372 |
| `kintex7_xp_daisy_chain` | 0/0/110 | 0/0 | 223/223 | 480 | 16/4.17 | 52.50 | 0.00 / 0 | 99.97 | 1/0 | 79.58 | 79.19 | 0 / 0.00 | 0.0236 | 1.000 | 67.688 |
| `kintex7_xp_star` | 0/0/118 | 0/0 | 223/223 | 467 | 14/4.06 | 59.53 | 0.00 / 0 | 100.00 | 0/0 | 87.77 | 82.48 | 0 / 0.00 | 0.0000 | 0.000 | 70.612 |
| `kintex7_xp_multidrop` | 0/0/121 | 0/0 | 223/223 | 477 | 16/4.15 | 54.51 | 0.00 / 0 | 100.00 | 0/0 | 76.63 | 81.76 | 0 / 0.00 | 0.0000 | 0.060 | 68.226 |
| `kintex7_codex_108x80_control_routed` | 0/0/38 | 0/0 | 223/223 | 497 | 16/4.32 | 28.37 | 0.00 / 0 | 99.98 | 1/0 | 57.83 | 91.05 | 0 / 0.00 | 0.0000 | 0.000 | 65.372 |
| `kintex7_codex_108x80_multidrop_routed` | 0/0/38 | 0/0 | 223/223 | 468 | 15/4.07 | 25.64 | 0.00 / 0 | 99.92 | 0/3 | 54.50 | 94.67 | 0 / 0.00 | 0.0000 | 0.000 | 63.132 |
| `kintex7_codex_108x80_guided_routed` | 0/0/38 | 0/0 | 223/223 | 552 | 20/4.80 | 27.36 | 0.00 / 0 | 100.00 | 0/0 | 60.44 | 89.48 | 0 / 0.00 | 0.0000 | 1.000 | 72.017 |
| `kintex7_codex_108x80_guided_tuned` | 0/0/38 | 0/0 | 223/223 | 552 | 20/4.80 | 27.36 | 0.00 / 0 | 100.00 | 0/0 | 70.31 | 91.58 | 0 / 0.00 | 0.0000 | 1.000 | 73.798 |
| `kintex7_compact_80x68_routed` | 0/0/38 | 0/0 | 223/223 | 428 | 13/3.72 | 32.01 | 0.00 / 0 | 100.00 | 0/0 | 56.23 | 80.70 | 0 / 0.00 | 0.0000 | 1.000 | 67.160 |
| `kintex7_compact_72x64_routed` | 0/0/38 | 0/0 | 223/223 | 453 | 13/3.94 | 31.35 | 0.00 / 0 | 100.00 | 0/0 | 61.65 | 82.08 | 0 / 0.00 | 0.0000 | 1.000 | 68.237 |
| `kintex7_compact_64x60_routed` | 0/0/38 | 0/0 | 223/223 | 472 | 15/4.10 | 36.86 | 0.00 / 0 | 100.00 | 0/0 | 60.19 | 83.04 | 0 / 0.00 | 0.0000 | 1.000 | 67.787 |
| `kintex7_compact_64x57_routed` | 0/0/38 | 0/0 | 223/223 | 472 | 15/4.10 | 36.86 | 0.00 / 0 | 100.00 | 0/0 | 60.19 | 83.04 | 0 / 0.00 | 0.0000 | 1.000 | 67.787 |
| `kintex7_compact_60x59_routed` | 0/0/38 | 0/0 | 223/223 | 470 | 18/4.09 | 35.11 | 0.00 / 0 | 100.00 | 0/0 | 58.21 | 74.68 | 0 / 0.00 | 0.0000 | 0.160 | 67.618 |
| `kintex7_compact_60x56_routed` | 0/0/38 | 0/0 | 223/223 | 470 | 18/4.09 | 35.11 | 0.00 / 0 | 100.00 | 0/0 | 58.21 | 74.68 | 0 / 0.00 | 0.0000 | 0.160 | 67.618 |
| `kintex7_compact_58x58_routed` | 0/0/38 | 0/0 | 223/223 | 464 | 17/4.04 | 37.93 | 0.00 / 0 | 100.00 | 0/0 | 58.17 | 78.66 | 0 / 0.00 | 0.0000 | 0.160 | 67.663 |
| `kintex7_compact_58x55_routed` | 0/0/38 | 0/0 | 223/223 | 464 | 17/4.04 | 37.93 | 0.00 / 0 | 100.00 | 0/0 | 58.17 | 78.66 | 0 / 0.00 | 0.0000 | 0.160 | 67.663 |
| `kintex7_compact_58x55_tap` | 0/0/38 | 0/0 | 223/223 | 466 | 17/4.05 | 37.55 | 0.00 / 0 | 100.00 | 0/0 | 60.16 | 76.42 | 0 / 0.00 | 0.0000 | 0.163 | 67.717 |
| `kintex7_compact_58x55_tap_tuned` | 0/0/38 | 0/0 | 223/223 | 466 | 17/4.05 | 37.55 | 0.00 / 0 | 100.00 | 0/0 | 69.03 | 80.62 | 0 / 0.00 | 0.0000 | 0.169 | 69.162 |
| `kintex7_compact_58x55_guided` | 0/0/38 | 0/0 | 223/223 | 492 | 16/4.28 | 38.01 | 0.00 / 0 | 100.00 | 0/0 | 60.22 | 73.33 | 0 / 0.00 | 0.0000 | 1.000 | 68.028 |
| `kintex7_compact_58x55_guided_tuned` | 0/0/38 | 0/0 | 223/223 | 492 | 16/4.28 | 38.01 | 0.00 / 0 | 100.00 | 0/0 | 71.16 | 77.03 | 0 / 0.00 | 0.0000 | 1.000 | 68.720 |

### 4.5 Uncontrolled-Via-Length (`0.0 mm/via`) Trace Skew, Via Parity & Memory Spec Compliance

| Board ID | SPEC-1 Diff `ΔL` (mm / ps) | SPEC-1 `Δv` (sym / max_v / pass) | SPEC-2 Byte `ΔL` (mm / ps) | SPEC-2 `Δv` (par / max_v / <=1.65mm / pass) | SPEC-3 ACC→CK `ΔL` (mm / ps) | SPEC-3 `Δv` (par / max_v / <=1.65 / <=20mm / pass) | SPEC-4 WL `CK−DQS` (mm, strict/MIG) | Max Len DQ / ACC (mm) | Memory Spec Summary |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `kintex7_xp_flyby` | 10.083 mm / 57.25 ps | 2v (6/12, max 10v, FAIL) | 11.392 mm / 76.49 ps | 4v (39/72, max 6v, 34/72, FAIL) | 59.133 mm / 373.93 ps | 6v (31/96, max 14v, 15/60/96, FAIL) | [1.76, 77.78] (PASS/PASS) | 49.70 / 168.76 | `FAIL; pass=[DRC,CONN,SPEC4_WL,SPEC5_LEN,STUB]; fail=[SPEC1_DIFF,SPEC2_BYTE,SPEC3_ACC,BYTE_VIA<=2,ACC_VIA<=4]; ΔL/Δv: SK1=10.08mm/2v, SK2=11.39mm/4v, ACC=59.13mm/6v, WL=[1.8,77.8]mm` |
| `kintex7_xp_t_topology` | 7.659 mm / 43.51 ps | 4v (5/12, max 8v, FAIL) | 24.560 mm / 156.13 ps | 4v (46/72, max 4v, 28/72, FAIL) | 57.635 mm / 352.65 ps | 6v (40/96, max 10v, 14/77/96, FAIL) | [6.00, 31.72] (PASS/PASS) | 65.27 / 117.61 | `FAIL; pass=[DRC,CONN,SPEC4_WL,SPEC5_LEN,STUB]; fail=[SPEC1_DIFF,SPEC2_BYTE,SPEC3_ACC,BYTE_VIA<=2,ACC_VIA<=4]; ΔL/Δv: SK1=7.66mm/4v, SK2=24.56mm/4v, ACC=57.64mm/6v, WL=[6.0,31.7]mm` |
| `kintex7_xp_daisy_chain` | 23.558 mm / 133.49 ps | 2v (6/12, max 10v, FAIL) | 19.685 mm / 124.22 ps | 4v (41/72, max 4v, 32/72, FAIL) | 37.777 mm / 193.77 ps | 6v (18/96, max 12v, 6/82/96, FAIL) | [16.52, 101.90] (FAIL/PASS) | 52.87 / 162.00 | `FAIL; pass=[DRC,CONN,SPEC5_LEN,STUB]; fail=[SPEC1_DIFF,SPEC2_BYTE,SPEC3_ACC,SPEC4_WL,BYTE_VIA<=2,ACC_VIA<=4]; ΔL/Δv: SK1=23.56mm/2v, SK2=19.69mm/4v, ACC=37.78mm/6v, WL=[16.5,101.9]mm` |
| `kintex7_xp_star` | 21.073 mm / 119.95 ps | 4v (5/12, max 10v, FAIL) | 12.085 mm / 80.84 ps | 4v (44/72, max 4v, 26/72, FAIL) | 63.620 mm / 386.65 ps | 8v (29/96, max 10v, 8/69/96, FAIL) | [8.32, 54.98] (PASS/PASS) | 49.50 / 123.43 | `FAIL; pass=[DRC,CONN,SPEC4_WL,SPEC5_LEN,STUB]; fail=[SPEC1_DIFF,SPEC2_BYTE,SPEC3_ACC,BYTE_VIA<=2,ACC_VIA<=4]; ΔL/Δv: SK1=21.07mm/4v, SK2=12.08mm/4v, ACC=63.62mm/8v, WL=[8.3,55.0]mm` |
| `kintex7_xp_multidrop` | 5.148 mm / 29.22 ps | 2v (10/12, max 8v, FAIL) | 18.332 mm / 116.37 ps | 4v (41/72, max 6v, 29/72, FAIL) | 54.818 mm / 342.23 ps | 6v (32/96, max 10v, 8/66/96, FAIL) | [9.45, 64.63] (PASS/PASS) | 53.22 / 150.94 | `FAIL; pass=[DRC,CONN,SPEC4_WL,SPEC5_LEN,STUB]; fail=[SPEC1_DIFF,SPEC2_BYTE,SPEC3_ACC,BYTE_VIA<=2,ACC_VIA<=4]; ΔL/Δv: SK1=5.15mm/2v, SK2=18.33mm/4v, ACC=54.82mm/6v, WL=[9.4,64.6]mm` |
| `kintex7_codex_108x80_control_routed` | 22.632 mm / 128.87 ps | 6v (5/12, max 10v, FAIL) | 18.661 mm / 119.65 ps | 4v (36/72, max 6v, 19/72, FAIL) | 61.367 mm / 382.10 ps | 6v (22/96, max 14v, 1/54/96, FAIL) | [12.17, 60.77] (PASS/PASS) | 51.71 / 152.10 | `FAIL; pass=[DRC,CONN,SPEC4_WL,SPEC5_LEN,STUB]; fail=[SPEC1_DIFF,SPEC2_BYTE,SPEC3_ACC,BYTE_VIA<=2,ACC_VIA<=4]; ΔL/Δv: SK1=22.63mm/6v, SK2=18.66mm/4v, ACC=61.37mm/6v, WL=[12.2,60.8]mm` |
| `kintex7_codex_108x80_multidrop_routed` | 12.023 mm / 68.54 ps | 4v (5/12, max 8v, FAIL) | 36.214 mm / 222.26 ps | 2v (48/72, max 4v, 20/72, FAIL) | 123.123 mm / 750.62 ps | 6v (38/96, max 12v, 7/55/96, FAIL) | [-4.75, 38.61] (FAIL/PASS) | 62.58 / 193.70 | `FAIL; pass=[DRC,CONN,SPEC5_LEN,STUB]; fail=[SPEC1_DIFF,SPEC2_BYTE,SPEC3_ACC,SPEC4_WL,BYTE_VIA<=2,ACC_VIA<=4]; ΔL/Δv: SK1=12.02mm/4v, SK2=36.21mm/2v, ACC=123.12mm/6v, WL=[-4.7,38.6]mm` |
| `kintex7_codex_108x80_guided_routed` | 2.214 mm / 12.62 ps | 2v (8/12, max 4v, FAIL) | 19.052 mm / 120.53 ps | 4v (42/72, max 6v, 15/72, FAIL) | 66.242 mm / 360.60 ps | 14v (28/96, max 18v, 3/61/96, FAIL) | [20.51, 101.81] (FAIL/PASS) | 51.75 / 177.53 | `FAIL; pass=[DRC,CONN,SPEC5_LEN,STUB]; fail=[SPEC1_DIFF,SPEC2_BYTE,SPEC3_ACC,SPEC4_WL,BYTE_VIA<=2,ACC_VIA<=4]; ΔL/Δv: SK1=2.21mm/2v, SK2=19.05mm/4v, ACC=66.24mm/14v, WL=[20.5,101.8]mm` |
| `kintex7_codex_108x80_guided_tuned` | 3.559 mm / 20.28 ps | 2v (8/12, max 4v, FAIL) | 18.911 mm / 119.73 ps | 4v (42/72, max 6v, 23/72, FAIL) | 68.520 mm / 373.43 ps | 14v (28/96, max 18v, 4/70/96, FAIL) | [22.70, 103.51] (FAIL/PASS) | 51.72 / 177.34 | `FAIL; pass=[DRC,CONN,SPEC5_LEN,STUB]; fail=[SPEC1_DIFF,SPEC2_BYTE,SPEC3_ACC,SPEC4_WL,BYTE_VIA<=2,ACC_VIA<=4]; ΔL/Δv: SK1=3.56mm/2v, SK2=18.91mm/4v, ACC=68.52mm/14v, WL=[22.7,103.5]mm` |
| `kintex7_compact_80x68_routed` | 22.377 mm / 127.41 ps | 2v (8/12, max 6v, FAIL) | 15.790 mm / 99.73 ps | 2v (50/72, max 4v, 21/72, FAIL) | 57.800 mm / 353.98 ps | 6v (26/96, max 12v, 12/71/96, FAIL) | [2.42, 35.81] (PASS/PASS) | 40.49 / 115.78 | `FAIL; pass=[DRC,CONN,SPEC4_WL,SPEC5_LEN,STUB]; fail=[SPEC1_DIFF,SPEC2_BYTE,SPEC3_ACC,BYTE_VIA<=2,ACC_VIA<=4]; ΔL/Δv: SK1=22.38mm/2v, SK2=15.79mm/2v, ACC=57.80mm/6v, WL=[2.4,35.8]mm` |
| `kintex7_compact_72x64_routed` | 23.942 mm / 136.25 ps | 4v (8/12, max 8v, FAIL) | 19.099 mm / 119.64 ps | 4v (50/72, max 4v, 19/72, FAIL) | 74.596 mm / 457.84 ps | 6v (34/96, max 10v, 9/67/96, FAIL) | [8.98, 31.92] (PASS/PASS) | 43.32 / 128.77 | `FAIL; pass=[DRC,CONN,SPEC4_WL,SPEC5_LEN,STUB]; fail=[SPEC1_DIFF,SPEC2_BYTE,SPEC3_ACC,BYTE_VIA<=2,ACC_VIA<=4]; ΔL/Δv: SK1=23.94mm/4v, SK2=19.10mm/4v, ACC=74.60mm/6v, WL=[9.0,31.9]mm` |
| `kintex7_compact_64x60_routed` | 46.207 mm / 263.16 ps | 6v (3/12, max 10v, FAIL) | 28.051 mm / 171.64 ps | 4v (31/72, max 6v, 23/72, FAIL) | 70.846 mm / 429.80 ps | 8v (18/96, max 10v, 2/41/96, FAIL) | [10.84, 41.55] (PASS/PASS) | 47.16 / 116.73 | `FAIL; pass=[DRC,CONN,SPEC4_WL,SPEC5_LEN,STUB]; fail=[SPEC1_DIFF,SPEC2_BYTE,SPEC3_ACC,BYTE_VIA<=2,ACC_VIA<=4]; ΔL/Δv: SK1=46.21mm/6v, SK2=28.05mm/4v, ACC=70.85mm/8v, WL=[10.8,41.5]mm` |
| `kintex7_compact_64x57_routed` | 46.207 mm / 263.16 ps | 6v (3/12, max 10v, FAIL) | 28.051 mm / 171.64 ps | 4v (31/72, max 6v, 23/72, FAIL) | 70.846 mm / 429.80 ps | 8v (18/96, max 10v, 2/41/96, FAIL) | [10.84, 41.55] (PASS/PASS) | 47.16 / 116.73 | `FAIL; pass=[DRC,CONN,SPEC4_WL,SPEC5_LEN,STUB]; fail=[SPEC1_DIFF,SPEC2_BYTE,SPEC3_ACC,BYTE_VIA<=2,ACC_VIA<=4]; ΔL/Δv: SK1=46.21mm/6v, SK2=28.05mm/4v, ACC=70.85mm/8v, WL=[10.8,41.5]mm` |
| `kintex7_compact_60x59_routed` | 13.177 mm / 75.03 ps | 4v (7/12, max 8v, FAIL) | 18.186 mm / 112.94 ps | 4v (31/72, max 6v, 20/72, FAIL) | 73.695 mm / 445.96 ps | 6v (25/96, max 12v, 7/49/96, FAIL) | [-2.14, 24.27] (FAIL/PASS) | 36.83 / 108.69 | `FAIL; pass=[DRC,CONN,SPEC5_LEN,STUB]; fail=[SPEC1_DIFF,SPEC2_BYTE,SPEC3_ACC,SPEC4_WL,BYTE_VIA<=2,ACC_VIA<=4]; ΔL/Δv: SK1=13.18mm/4v, SK2=18.19mm/4v, ACC=73.69mm/6v, WL=[-2.1,24.3]mm` |
| `kintex7_compact_60x56_routed` | 13.177 mm / 75.03 ps | 4v (7/12, max 8v, FAIL) | 18.186 mm / 112.94 ps | 4v (31/72, max 6v, 20/72, FAIL) | 73.695 mm / 445.96 ps | 6v (25/96, max 12v, 7/49/96, FAIL) | [-2.14, 24.27] (FAIL/PASS) | 36.83 / 108.69 | `FAIL; pass=[DRC,CONN,SPEC5_LEN,STUB]; fail=[SPEC1_DIFF,SPEC2_BYTE,SPEC3_ACC,SPEC4_WL,BYTE_VIA<=2,ACC_VIA<=4]; ΔL/Δv: SK1=13.18mm/4v, SK2=18.19mm/4v, ACC=73.69mm/6v, WL=[-2.1,24.3]mm` |
| `kintex7_compact_58x58_routed` | 15.182 mm / 86.45 ps | 4v (5/12, max 6v, FAIL) | 47.628 mm / 287.98 ps | 4v (44/72, max 4v, 17/72, FAIL) | 70.054 mm / 423.02 ps | 10v (23/96, max 14v, 10/52/96, FAIL) | [-0.17, 24.67] (FAIL/PASS) | 67.58 / 103.75 | `FAIL; pass=[DRC,CONN,SPEC5_LEN,STUB]; fail=[SPEC1_DIFF,SPEC2_BYTE,SPEC3_ACC,SPEC4_WL,BYTE_VIA<=2,ACC_VIA<=4]; ΔL/Δv: SK1=15.18mm/4v, SK2=47.63mm/4v, ACC=70.05mm/10v, WL=[-0.2,24.7]mm` |
| `kintex7_compact_58x55_routed` | 15.182 mm / 86.45 ps | 4v (5/12, max 6v, FAIL) | 47.628 mm / 287.98 ps | 4v (44/72, max 4v, 17/72, FAIL) | 70.054 mm / 423.02 ps | 10v (23/96, max 14v, 10/52/96, FAIL) | [-0.17, 24.67] (FAIL/PASS) | 67.58 / 103.75 | `FAIL; pass=[DRC,CONN,SPEC5_LEN,STUB]; fail=[SPEC1_DIFF,SPEC2_BYTE,SPEC3_ACC,SPEC4_WL,BYTE_VIA<=2,ACC_VIA<=4]; ΔL/Δv: SK1=15.18mm/4v, SK2=47.63mm/4v, ACC=70.05mm/10v, WL=[-0.2,24.7]mm` |
| `kintex7_compact_58x55_tap` | 6.117 mm / 34.74 ps | 2v (8/12, max 6v, FAIL) | 43.921 mm / 265.14 ps | 4v (50/72, max 4v, 18/72, FAIL) | 80.625 mm / 484.35 ps | 12v (26/96, max 14v, 8/54/96, FAIL) | [-7.31, 27.80] (FAIL/PASS) | 61.15 / 105.18 | `FAIL; pass=[DRC,CONN,SPEC5_LEN,STUB]; fail=[SPEC1_DIFF,SPEC2_BYTE,SPEC3_ACC,SPEC4_WL,BYTE_VIA<=2,ACC_VIA<=4]; ΔL/Δv: SK1=6.12mm/2v, SK2=43.92mm/4v, ACC=80.62mm/12v, WL=[-7.3,27.8]mm` |
| `kintex7_compact_58x55_tap_tuned` | 5.680 mm / 32.45 ps | 2v (8/12, max 6v, FAIL) | 43.772 mm / 264.29 ps | 4v (50/72, max 4v, 17/72, FAIL) | 80.079 mm / 481.20 ps | 12v (26/96, max 14v, 8/54/96, FAIL) | [-8.41, 27.87] (FAIL/PASS) | 61.11 / 104.68 | `FAIL; pass=[DRC,CONN,SPEC5_LEN,STUB]; fail=[SPEC1_DIFF,SPEC2_BYTE,SPEC3_ACC,SPEC4_WL,BYTE_VIA<=2,ACC_VIA<=4]; ΔL/Δv: SK1=5.68mm/2v, SK2=43.77mm/4v, ACC=80.08mm/12v, WL=[-8.4,27.9]mm` |
| `kintex7_compact_58x55_guided` | 4.441 mm / 25.31 ps | 2v (5/12, max 4v, FAIL) | 32.118 mm / 194.52 ps | 2v (36/72, max 6v, 16/72, FAIL) | 85.095 mm / 510.25 ps | 8v (28/96, max 12v, 3/53/96, FAIL) | [-5.92, 28.04] (FAIL/PASS) | 46.86 / 109.48 | `FAIL; pass=[DRC,CONN,SPEC5_LEN,STUB]; fail=[SPEC1_DIFF,SPEC2_BYTE,SPEC3_ACC,SPEC4_WL,BYTE_VIA<=2,ACC_VIA<=4]; ΔL/Δv: SK1=4.44mm/2v, SK2=32.12mm/2v, ACC=85.09mm/8v, WL=[-5.9,28.0]mm` |
| `kintex7_compact_58x55_guided_tuned` | 3.709 mm / 21.13 ps | 2v (5/12, max 4v, FAIL) | 31.913 mm / 193.37 ps | 2v (36/72, max 6v, 19/72, FAIL) | 84.604 mm / 507.49 ps | 8v (28/96, max 12v, 5/53/96, FAIL) | [-5.50, 30.30] (FAIL/PASS) | 46.86 / 109.42 | `FAIL; pass=[DRC,CONN,SPEC5_LEN,STUB]; fail=[SPEC1_DIFF,SPEC2_BYTE,SPEC3_ACC,SPEC4_WL,BYTE_VIA<=2,ACC_VIA<=4]; ΔL/Δv: SK1=3.71mm/2v, SK2=31.91mm/2v, ACC=84.60mm/8v, WL=[-5.5,30.3]mm` |

### 4.6 2D Laplace PDE Impedance & MTL Modal Crosstalk (`1.35 V`, `t_r = 150 ps`, `800 MHz`)

| Board ID | Stackup | SE Nom / Mean Z0 (Ω) | SE ±10% (%) | Diff Nom / Mean Zdiff (Ω) | Diff ±10% (%) | Overall ±10% (%) | EM Delay SE / Odd (ps/mm) | Pair NEXT (mV / %) | Multi-Agg NEXT (mV / %) | Multi-Agg FEXT (mV / %) | S31 / S41 @ 800MHz (dB) | Ref Plane Cov (%) / Void (mm) | Accordion Push (ps / Ω) | Worst Victim <- Aggressor | EM Score |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `kintex7_xp_flyby` | `JLC04161H-3313` | 52.89 / 54.82 | 74.82 | 99.12 / 111.49 | 15.68 | 73.14 | 5.952 / 5.698 | 126.35 / 9.36% | 294.30 / 21.80% | 121.97 / 9.04% | -16.98 / -24.62 | 97.48% / 177.56 | 13.14 / 20.13 | `DDR_DM1` <- `DDR_DQ3` | 53.444 |
| `kintex7_xp_t_topology` | `JLC04161H-3313` | 52.89 / 54.83 | 75.30 | 99.12 / 111.75 | 25.44 | 74.01 | 5.952 / 5.698 | 132.68 / 9.83% | 278.02 / 20.59% | 113.94 / 8.44% | -15.47 / -25.51 | 97.58% / 159.44 | 4.08 / 20.13 | `DDR_DQ25` <- `DDR_DQ26` | 56.978 |
| `kintex7_xp_daisy_chain` | `JLC04161H-3313` | 52.89 / 54.99 | 72.99 | 99.12 / 111.30 | 20.65 | 72.09 | 5.952 / 5.698 | 126.59 / 9.38% | 266.03 / 19.71% | 117.85 / 8.73% | -15.93 / -25.37 | 97.46% / 179.27 | 4.69 / 3.55 | `DDR_A4` <- `DDR_CK_P` | 56.443 |
| `kintex7_xp_star` | `JLC04161H-3313` | 52.89 / 54.86 | 74.91 | 99.12 / 111.28 | 35.73 | 74.20 | 5.952 / 5.698 | 119.73 / 8.87% | 281.48 / 20.85% | 96.22 / 7.13% | -18.02 / -26.50 | 97.06% / 195.61 | 16.61 / 18.21 | `DDR_DQ29` <- `DDR_DQ30` | 57.456 |
| `kintex7_xp_multidrop` | `JLC04161H-3313` | 52.89 / 54.80 | 75.81 | 99.12 / 112.76 | 9.18 | 74.86 | 5.952 / 5.698 | 138.02 / 10.22% | 250.58 / 18.56% | 105.68 / 7.83% | -16.78 / -26.18 | 97.56% / 166.04 | 9.77 / 18.21 | `DDR_DQ24` <- `DDR_DQ25` | 53.964 |
| `kintex7_codex_108x80_control_routed` | `JLC04161H-3313` | 52.89 / 53.82 | 86.01 | 99.12 / 108.21 | 35.35 | 84.81 | 5.952 / 5.698 | 142.49 / 10.55% | 257.68 / 19.09% | 155.31 / 11.50% | -15.73 / -26.24 | 97.47% / 172.33 | 1.17 / 7.30 | `DDR_DQ2` <- `DDR_DQ6` | 59.642 |
| `kintex7_codex_108x80_multidrop_routed` | `JLC04161H-3313` | 52.89 / 53.47 | 91.01 | 99.12 / 110.03 | 38.51 | 89.99 | 5.952 / 5.698 | 105.51 / 7.82% | 222.67 / 16.49% | 103.63 / 7.68% | -20.43 / -25.28 | 96.82% / 224.85 | 2.66 / 18.21 | `DDR_DQ29` <- `DDR_DQ30` | 66.656 |
| `kintex7_codex_108x80_guided_routed` | `JLC04161H-3313` | 52.89 / 54.09 | 83.08 | 99.12 / 100.51 | 86.07 | 83.23 | 5.952 / 5.698 | 130.49 / 9.67% | 230.65 / 17.09% | 142.67 / 10.57% | -16.64 / -26.25 | 97.18% / 201.75 | 1.33 / 18.21 | `DDR_DM1` <- `DDR_DQ8` | 68.841 |
| `kintex7_codex_108x80_guided_tuned` | `JLC04161H-3313` | 52.89 / 53.86 | 86.42 | 99.12 / 100.69 | 84.94 | 86.35 | 5.952 / 5.698 | 131.12 / 9.71% | 216.06 / 16.00% | 143.76 / 10.65% | -16.62 / -26.27 | 97.23% / 202.34 | 1.25 / 18.21 | `DDR_DM1` <- `DDR_DQ8` | 69.722 |
| `kintex7_compact_80x68_routed` | `JLC04161H-3313` | 52.89 / 54.62 | 75.54 | 99.12 / 111.95 | 16.52 | 74.69 | 5.952 / 5.698 | 144.40 / 10.70% | 285.67 / 21.16% | 106.17 / 7.87% | -17.61 / -27.89 | 96.17% / 199.12 | 0.00 / 0.00 | `DDR_DM0` <- `DDR_DQ10` | 54.799 |
| `kintex7_compact_72x64_routed` | `JLC04161H-3313` | 52.89 / 54.37 | 78.23 | 99.12 / 106.47 | 56.49 | 77.80 | 5.952 / 5.698 | 109.22 / 8.09% | 189.79 / 14.06% | 72.22 / 5.35% | -18.39 / -28.28 | 95.99% / 190.61 | 0.00 / 0.00 | `DDR_A5` <- `DDR_A9` | 68.563 |
| `kintex7_compact_64x60_routed` | `JLC04161H-3313` | 52.89 / 54.52 | 75.63 | 99.12 / 105.74 | 51.09 | 75.21 | 5.952 / 5.698 | 107.84 / 7.99% | 149.57 / 11.08% | 64.03 / 4.74% | -22.00 / -30.90 | 94.29% / 243.99 | 0.05 / 1.31 | `DDR_DM5` <- `DDR_DQ44` | 67.942 |
| `kintex7_compact_64x57_routed` | `JLC04161H-3313` | 52.89 / 54.52 | 75.63 | 99.12 / 105.74 | 51.09 | 75.21 | 5.952 / 5.698 | 107.84 / 7.99% | 149.57 / 11.08% | 64.03 / 4.74% | -22.00 / -30.90 | 94.29% / 243.99 | 0.05 / 1.31 | `DDR_DM5` <- `DDR_DQ44` | 67.942 |
| `kintex7_compact_60x59_routed` | `JLC04161H-3313` | 52.89 / 55.05 | 68.78 | 99.12 / 107.19 | 52.09 | 68.48 | 5.952 / 5.698 | 126.39 / 9.36% | 214.65 / 15.90% | 119.93 / 8.88% | -18.16 / -24.79 | 93.45% / 269.88 | 1.68 / 7.30 | `DDR_CKE` <- `DDR_DQ42` | 60.486 |
| `kintex7_compact_60x56_routed` | `JLC04161H-3313` | 52.89 / 55.05 | 68.78 | 99.12 / 107.19 | 52.09 | 68.48 | 5.952 / 5.698 | 126.39 / 9.36% | 214.65 / 15.90% | 119.93 / 8.88% | -18.16 / -24.79 | 93.45% / 269.88 | 1.68 / 7.30 | `DDR_CKE` <- `DDR_DQ42` | 60.486 |
| `kintex7_compact_58x58_routed` | `JLC04161H-3313` | 52.89 / 54.83 | 71.82 | 99.12 / 109.20 | 28.49 | 71.08 | 5.952 / 5.698 | 120.27 / 8.91% | 184.96 / 13.70% | 80.13 / 5.93% | -20.67 / -29.66 | 93.51% / 262.32 | 0.22 / 7.30 | `DDR_A9` <- `DDR_CK_P` | 60.604 |
| `kintex7_compact_58x55_routed` | `JLC04161H-3313` | 52.89 / 54.83 | 71.82 | 99.12 / 109.20 | 28.49 | 71.08 | 5.952 / 5.698 | 120.27 / 8.91% | 184.96 / 13.70% | 80.13 / 5.93% | -20.67 / -29.66 | 93.51% / 262.32 | 0.22 / 7.30 | `DDR_A9` <- `DDR_CK_P` | 60.604 |
| `kintex7_compact_58x55_tap` | `JLC04161H-3313` | 52.89 / 54.84 | 71.60 | 99.12 / 106.93 | 55.86 | 71.34 | 5.952 / 5.698 | 120.27 / 8.91% | 179.97 / 13.33% | 78.06 / 5.78% | -20.67 / -29.25 | 93.43% / 264.33 | 0.51 / 3.42 | `DDR_A9` <- `DDR_CK_P` | 64.763 |
| `kintex7_compact_58x55_tap_tuned` | `JLC04161H-3313` | 52.89 / 54.49 | 76.83 | 99.12 / 106.83 | 62.72 | 76.60 | 5.952 / 5.698 | 101.65 / 7.53% | 232.38 / 17.21% | 77.96 / 5.78% | -21.98 / -28.80 | 93.45% / 264.45 | 0.63 / 3.85 | `DDR_A9` <- `DDR_CK_P` | 67.108 |
| `kintex7_compact_58x55_guided` | `JLC04161H-3313` | 52.89 / 54.73 | 72.67 | 99.12 / 105.76 | 72.07 | 72.66 | 5.952 / 5.698 | 89.10 / 6.60% | 273.51 / 20.26% | 95.26 / 7.06% | -20.32 / -28.00 | 92.93% / 294.18 | 0.07 / 3.92 | `DDR_A8` <- `DDR_A9` | 67.064 |
| `kintex7_compact_58x55_guided_tuned` | `JLC04161H-3313` | 52.89 / 54.33 | 78.51 | 99.12 / 104.57 | 58.61 | 78.04 | 5.952 / 5.698 | 88.46 / 6.55% | 243.66 / 18.05% | 90.70 / 6.72% | -20.19 / -28.05 | 93.01% / 292.21 | 0.29 / 3.92 | `DDR_A6` <- `DDR_A7` | 67.284 |

## 5. Multi-Objective Pareto Frontier & Engineering Takeaways

### 5.1 Per-Task Pareto Frontier Summary

Pareto dominance is evaluated independently per task across 7 simultaneous objectives: `max(placement_density_score_100)`, `max(routing_density_score_100)`, `max(routing_quality_score_100)`, `max(em_si_score_100)`, `min(em_worst_victim_multi_next_pct)`, `min(total_hs_vias)`, and `min(sk1_worst_diff_pair_ps)`.

- **Task 1 (`zynq7020`) Highest Composite Score:** `zynq_codex_flyby_tuned` (**`70.930/100`**, `RQ=82.776`, `EM=77.389`, `RD=77.226`, `PD=35.788`, `0/0` DRC, `SPEC-1` `0.195 mm / 0v`).
- **Task 1 Pareto-Optimal Set (`15/20` rank-1; `12` DRC-clean):** `zynq_baseline`, `zynq_codex_control_routed`, `zynq_codex_flyby_routed`, `zynq_codex_flyby_tuned`, `zynq_codex_multidrop_routed`, `zynq_codex_multidrop_tuned`, `zynq_xp_flyby`, `zynq_xp_t_topology`, `zynq_xp_daisy_chain`, `zynq_xp_multidrop`, `zynq_v1_flyby_orig`, `zynq_v1_t_topology_orig`, `zynq_v1_multidrop_matched`, `zynq_v1_multidrop_orig`, `zynq_v1_flyby_7628_matched`.
- **Task 2 (`kintex7`) Highest Composite Score:** `kintex7_compact_58x55_tap_tuned` (**`69.393/100`**, `PD=61.980` at `58×55 mm`, `RD=84.386`, `RQ=69.162`, `EM=67.108`, `0/0` DRC).
- **Task 2 Pareto-Optimal Set (`20/21` rank-1; all `0/0` DRC):** `kintex7_xp_flyby`, `kintex7_xp_t_topology`, `kintex7_xp_daisy_chain`, `kintex7_xp_star`, `kintex7_xp_multidrop`, `kintex7_codex_108x80_control_routed`, `kintex7_codex_108x80_multidrop_routed`, `kintex7_codex_108x80_guided_routed`, `kintex7_codex_108x80_guided_tuned`, `kintex7_compact_80x68_routed`, `kintex7_compact_72x64_routed`, `kintex7_compact_64x60_routed`, `kintex7_compact_64x57_routed`, `kintex7_compact_60x59_routed`, `kintex7_compact_60x56_routed`, `kintex7_compact_58x58_routed`, `kintex7_compact_58x55_routed`, `kintex7_compact_58x55_tap`, `kintex7_compact_58x55_tap_tuned`, `kintex7_compact_58x55_guided_tuned`.

### 5.2 Placement Compaction Monotonicity on Kintex-7 (`108×80 mm` → `58×55 mm`)

Shrinking the 75-component Kintex-7 4×DDR3L layout from `8640.00 mm²` (`108×80 mm`) down to `3190.00 mm²` (`58×55 mm`, **-63.08% board area**) yields strictly monotonic placement density gains with **zero** same-side courtyard overlaps (`0.0000 mm²`) and `0/0` KiCad 10 DRC violations across every step:

- `108×80 mm` (`8640 mm²`): `20.81%` board courtyard density, `3.91 pins/cm²`, `22.40 mm` DRAM C2C → `PD = 36.757`
- `80×68 mm` (`5440 mm²`): `33.05%` board courtyard density, `6.21 pins/cm²`, `18.00 mm` DRAM C2C → `PD = 46.698`
- `72×64 mm` (`4608 mm²`): `39.02%` board courtyard density, `7.33 pins/cm²`, `15.60 mm` DRAM C2C → `PD = 51.368`
- `58×55 mm` (`3190 mm²`): `56.36%` board courtyard density, `10.60 pins/cm²`, `11.40 mm` DRAM C2C → `PD = 61.980`
- Compaction also cuts total HS DDR copper wirelength by **43.0%** (`7061.82 mm` on `108×80` multidrop → `4024.08 mm` on `58×55` U4-tap) and halves the concave alpha-outline area (`3603.35 mm²` → `1555.72 mm²`).

### 5.3 Key Signal-Integrity & Router Architecture Findings

1. **Uncontrolled Via Length (`0.0 mm/via`) Exposes Hidden Timing Debt Across All 41 Boards (`0/41` Strict Pass):** Even when routers close KiCad DRC to `0/0` (`37/41` boards) and `100%` sink connectivity (`41/41` boards), **0/41 boards** simultaneously satisfy strict Xilinx UG933/UG586 or JEDEC DDR3L-1066 specifications once via transitions are decoupled from trace length. Specifically, `zynq_codex_flyby_tuned` and `zynq_codex_multidrop_tuned` close `SPEC-1` (`0.195–0.196 mm / 0Δvias`) and `SPEC-4` Write-Leveling, yet still exhibit `Δvias = 2` and `6.83–11.04 mm` trace skew on intra-byte `SPEC-2` and `31.45–62.73 mm` (`Δvias = 4..6`) on `SPEC-3` ACC-to-CK.
2. **True 2D Laplace PDE + M-Conductor MTL Crosstalk Captures Multi-Aggressor & Accordion Physics:** Simultaneous multi-aggressor switching (`worst_victim_multi_next_pct`) is **1.6×–2.4× higher** than single-pair NEXT (`worst_pair_next_pct`) across dense escape channels (`8.58%` lowest multi-NEXT on `zynq_codex_multidrop_routed` and `11.08%` on `kintex7_compact_64x60/64x57`, vs `22.79%` on `zynq_baseline`). Furthermore, tightly packed legacy/manual accordions suffer up to **`53.30 ps`** of self-coupling odd-mode flight-time push-out (`zynq_baseline`), proving why `>= 3W` meander leg spacing is mandatory.
3. **Stackup-Aware Geometry (`JLC04161H-7628` vs `JLC04161H-3313`):** On `0.2104 mm` `7628` prepreg, `0.340 mm` SE traces achieve `50.98 Ω` (`zynq_xp_flyby_7628`), whereas BGA neckdowns (`0.090–0.120 mm`) jump above `80–95 Ω`, dropping length-weighted `±10%` impedance compliance to `40.7%` (and `0.0%` on legacy `0.092 mm` `v1_flyby_7628` boards) and raising crosstalk (`24.29%` multi-NEXT). Thin `0.0994 mm` `3313` prepreg (`0.140 mm` → `52.96 Ω`, `0.120/0.180 mm` → `99.29 Ω`) is far better matched to `0.80 mm` pitch DDR3 BGAs.
4. **Inner-Plane Reference Integrity vs Via Count Trade-Off:** `zynq_baseline` achieves the lowest Zynq via count (`147` vias, `Δvias = 0` on all byte lanes) only by routing `373.42 mm` (`273` segments) on `In2.Cu`, which raises characteristic impedance over the `1.265 mm` core to `>95 Ω` and elevates crosstalk (`22.79%` multi-NEXT). All `xp` and `baseline_codex` boards preserve `0.00 mm` inner-plane HS routing (`100%` outer `F.Cu`/`B.Cu` microstrip discipline).

