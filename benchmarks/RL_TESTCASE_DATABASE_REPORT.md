# Multi-Layer (`2L / 4L / 6L / 8L`) DDR Router RL Testcase & Trajectory Database Report

> **Database Scope:** `26` unrouted + dual-pass routed KiCad 10 PCBs (`16` two-layer `JLC02161H-2L` bus-to-bus across `4` structural permutation regimes with strict `enable_pin_swap=False` + `10` condensed `4L / 6L / 8L` DDR3L subsystems), **`176` total causal `(state, action, outcome, advantage)` RL trajectories** in `benchmarks/rl_testcase_db/rl_routing_dataset.jsonl`.

## 1. Executive Summary & Pass-1 vs. Pass-2 Aggregate Gains

Each testcase is routed in **causal single-shot feed-forward mode** (`auto_calibrate=False`, deterministic `native_seed=1, native_retry_seeds=()`, and `enable_pin_swap=False` across all `16` two-layer bus testcases so mirrored/randomized BGA permutations must be physically untangled in copper). **Pass 1** evaluates a uniform untuned baseline action vector (`via_cost=420, spread_cost=6, ortho_layer_bias=0, inner_layer_bonus=0`); **Parameter Fine-Tuning** optimizes per-regime action vectors across `7` structural regimes; and **Pass 2** executes the fine-tuned policy across all `26` boards.

| Aggregate Metric (All `26` Testcases) | Pass 1 (Uniform Baseline) | Pass 2 (Fine-Tuned Policy) | Counterfactual Delta (`Pass 2 - Pass 1`) |
| :--- | ---: | ---: | ---: |
| **Mean Scalar RL Reward** | `111.675` | **`127.924`** | **`+16.249`** |
| **Mean 4D Composite Score (`0..100`)** | `73.302` | **`73.163`** | **`-0.140`** |
| **KiCad 10 DRC-Clean Boards (`0` err / `0` open)** | `20 / 26` | **`21 / 26`** | **`+1` boards** |
| **Mean Net Completion Rate** | `96.15%` | **`100.00%`** | **`+3.85%`** |
| **Mean High-Speed Vias / Board (`Vias / Net`)** | `81.46` (`1.30`) | **`86.65` (`1.35`)** | **`+5.19` (`+0.05`)** |
| **Mean 6L Inner-Stripline Share (`In2.Cu + In3.Cu`)** | `36.51%` | **`41.22%`** | **`+4.71%`** |
| **Mean 8L Inner-Stripline Share (`In2 + In3 + In5`)** | `42.34%` | **`48.32%`** | **`+5.97%`** |
| **Mean Worst Multi-Aggressor NEXT (`% of 1.35 V`)** | `4.94%` | **`5.35%`** | **`+0.41%`** |
| **Total JSONL RL Trajectories Recorded** | `26` (Pass 1) | `26` (Pass 2) | **`176` total** (incl. tuning trials) |

### Visual Galleries & Dashboards

![RL Pass-1 vs Pass-2 Analytical Dashboard](eval_plots/rl_pass1_vs_pass2_dashboard.png)

![Two-Layer Bus-to-Bus Pass-1 vs Pass-2 Copper Gallery](eval_plots/rl_bus2l_gallery.png)

![Multi-Layer 4L/6L/8L Area Condensation and Inner-Stripline Gallery](eval_plots/rl_multilayer_condensation_gallery.png)

## 2. Multi-Layer Stackup Presets & 2D Laplace FVM Stripline Physics

The 2D inhomogeneous finite-volume Laplace PDE solver (`src/ddr_router/eval/em_solver.py`) solves exact Dirichlet boundary conditions on both lower (`y = 0`) and upper (`y = h_sub + t_cu + h_top_diel`, `top_ground_plane=True`) reference planes for `6L` and `8L` inner stripline signal layers, satisfying $\mathbf{L}\,\mathbf{C}_0 = \mu_0 \varepsilon_0 \mathbf{I}$ to `< 1e-32` (`rtol < 1e-11`) and producing pure TEM propagation ($\tau_{\text{stripline}} = 6.852\text{ ps/mm} > 6.5\text{ ps/mm} > \tau_{\text{microstrip}}$) with vanishing matched-port far-end crosstalk (`FEXT < 0.05 mV`).

| Stackup Preset | Copper / Signal / Plane | Active Signal Layers | Reference Planes | Nominal SE Width (mm) | Diff `W / G` (mm) | 2D-FVM SE $Z_0$ ($\Omega$) | 2D-FVM $Z_{\text{diff}}$ ($\Omega$) | 2D-FVM Delay (ps/mm) |
| :--- | :---: | :--- | :--- | :---: | :---: | ---: | ---: | ---: |
| `JLC02161H-2L` | `2 / 2 / 0` | `F.Cu, B.Cu` | *(plane-less 2L core)* | `0.150` | `0.130 / 0.180` | `50.14` | `94.37` | `6.053` |
| `JLC04161H-3313` | `4 / 2 / 2` | `F.Cu, B.Cu` | `In1=GND, In2=VDD_DDR` | `0.140` | `0.120 / 0.180` | `52.89` | `99.12` | `5.952` |
| `JLC06161H-3313` | `6 / 4 / 2` | `F.Cu, In2.Cu, In3.Cu, B.Cu` | `In1=GND, In4=VDD_DDR` | `0.135` outer / `0.115` SL | `0.115 / 0.180` | `50.41` outer / `52.31` SL | `96.44` outer / `91.49` SL | `5.972` outer / **`6.852` SL** |
| `JLC08161H-3313` | `8 / 5 / 3` | `F.Cu, In2, In3, In5, B.Cu` | `In1=GND, In4=GND, In6=VDD` | `0.135` outer / `0.110` SL | `0.115 / 0.180` | `50.41` outer / `52.76` (`In2/3`), `51.10` (`In5`) | `96.44` outer / `91.15–92.71` SL | `5.972` outer / **`6.852` SL** |

## 3. Multi-Layer Area Condensation Progression (`area(8L) < area(6L) < area(4L)`)

Unlocking `4` signal layers on `JLC06161H-3313` (`2.0×` `3W` corridor capacity) and `5` signal layers on `JLC08161H-3313` (`2.5×` `3W` corridor capacity with dual `In1.Cu` + `In4.Cu` `GND` shields) enables `compact_placement_universal` to condense board outlines strictly beyond the 4-layer routing saturation limit while preserving **`0.0000 mm²` courtyard overlap** and **`0` unrouted seed KiCad 10 DRC errors** across every board:

| Subsystem Family | Milestone / Case ID | Stackup (`Cu / Sig`) | Dimensions `W × H` (mm) | Board Area (`mm²`) | vs. `4L` Full Area | Placement Density (%) | Courtyard Overlap (`mm²`) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Zynq-7020 (`71` nets) | `examples/zynq7020_ddr3_unrouted` *(4L Full Ref)* | `JLC04161H-3313` (`4/2`) | `72.0 × 64.0` | `4608.0` | Baseline (`100.0%`) | `16.17%` | `0.0000` |
| Zynq-7020 (`71` nets) | `ddr4l_zynq_rot90_compact_flyby` | `JLC04161H-3313` (`4/2`) | `46.5 × 41.0` | `1906.5` | **`-58.6%`** | `39.08%` | `0.0000` |
| Zynq-7020 (`71` nets) | `ddr4l_zynq_43x43_flyby` | `JLC04161H-3313` (`4/2`) | `43.0 × 43.0` | `1849.0` | **`-59.9%`** | `40.29%` | `0.0000` |
| Zynq-7020 (`71` nets) | `ddr6l_zynq_40x43_flyby` | `JLC06161H-3313` (`6/4`) | `40.0 × 43.0` | `1720.0` | **`-62.7%`** | `43.31%` | `0.0000` |
| Zynq-7020 (`71` nets) | `ddr6l_zynq_38x39_flyby` | `JLC06161H-3313` (`6/4`) | `38.0 × 41.5` | `1577.0` | **`-65.8%`** | `47.24%` | `0.0000` |
| Zynq-7020 (`71` nets) | `ddr8l_zynq_38x39_t_topology` | `JLC08161H-3313` (`8/5`) | `37.5 × 41.0` | `1537.5` | **`-66.6%`** | `48.46%` | `0.0000` |
| Zynq-7020 (`71` nets) | **`ddr8l_zynq_ultra_condensed_flyby`** | `JLC08161H-3313` (`8/5`) | `37.0 × 40.5` | `1498.5` | **`-67.5%`** | `49.72%` | `0.0000` |
| Kintex-7 (`115` nets) | `examples/kintex7_7k325t_4x_ddr3_unrouted` *(4L Full Ref)* | `JLC04161H-3313` (`4/2`) | `108.0 × 80.0` | `8640.0` | Baseline (`100.0%`) | `16.59%` | `0.0000` |
| Kintex-7 (`115` nets) | *(4L Universal Compactor Limit)* | `JLC04161H-3313` (`4/2`) | `71.0 × 73.5` | `5218.5` | **`-39.6%`** | `27.47%` | `0.0000` |
| Kintex-7 (`115` nets) | `ddr6l_kintex7_condensed_flyby` | `JLC06161H-3313` (`6/4`) | `64.5 × 68.0` | `4386.0` | **`-49.2%`** | `40.99%` | `0.0000` |
| Kintex-7 (`115` nets) | **`ddr8l_kintex7_ultra_condensed_flyby`** | `JLC08161H-3313` (`8/5`) | `60.0 × 66.5` | `3990.0` | **`-53.8%`** | `45.06%` | `0.0000` |
| 1-DRAM (`49` nets) | `ddr4l_1dram_compact_flyby` | `JLC04161H-3313` (`4/2`) | `27.0 × 44.0` | `1188.0` | Baseline (`100.0%`) | `49.61%` | `0.0000` |
| 1-DRAM (`49` nets) | **`ddr6l_1dram_condensed_flyby`** | `JLC06161H-3313` (`6/4`) | `26.5 × 42.0` | `1113.0` | **`-6.3%`** | `52.95%` | `0.0000` |

## 4. Fine-Tuned Per-Regime Policy & Pass-1 vs. Pass-2 Regime Breakdown

### 4.1 Winning Fine-Tuned Action Hyperparameters (`fine_tuned_policy.json`)

| Structural Regime | `via_cost` | `spread_cost` | `ortho_layer_bias` | `inner_layer_bonus` | `exact_data_vias` | `coupled_diff` | `max_iters` | `refine_rounds` | `tauten / xtalk` |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | :---: |
| *Pass-1 Uniform Baseline* | `420` | `6` | `0.0` | `0.0` | `0 / 2` | `4L+ only` | `140` | `0` | `2 / 2` |
| `2L_same` (`T1_2l_same`, 0°) | `900` | `6` | `2.0` | `0.0` | `0` | `False` | `180` | `5` | `3 / 4` |
| `2L_rot90` (`T2_2l_ortho90`, 90°) | `950` | `7` | `0.0` | `0.0` | `0` | `False` | `180` | `5` | `4 / 4` |
| `2L_reversed` (`T3_2l_reversed`) | `420` | `6` | `0.0` | `0.0` | `0` | `False` | `140` | `0` | `2 / 2` |
| `2L_randomized` (`T4_2l_random`) | `360` | `7` | `6.0` | `0.0` | `0` | `False` | `200` | `5` | `4 / 4` |
| `4L_condensed` (`T5_4l_compact`) | `300` | `3` | `4.0` | `0.0` | `0` | `False` | `200` | `5` | `4 / 4` |
| `6L_condensed` (`T6_6l_condensed`) | `300` | `4` | `3.0` | `4.0` | `0` | `False` | `220` | `5` | `4 / 4` |
| `8L_ultra_condensed` (`T7_8l_ultra_condensed`) | `240` | `4` | `3.0` | `7.0` | `0` | `False` | `220` | `5` | `4 / 4` |

### 4.2 Per-Regime Pass-1 vs. Pass-2 Performance Summary

| Structural Regime | Cases | DRC Clean (`P1 -> P2`) | Completion (`P1 -> P2`) | Mean Vias/Net (`P1 -> P2`) | Inner Stripline % (`P1 -> P2`) | Mean 4D Comp (`P1 -> P2`) | Mean RL Reward (`P1 -> P2`) | Mean `ΔReward` |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: |
| `2L_same` (`T1_2l_same`, 0°) | `4` | `4/4 -> 4/4` | `100.0% -> 100.0%` | `0.00 -> 0.00` | `0.0% -> 0.0%` | `76.82 -> 77.63` | `155.24 -> 156.33` | **`+1.09`** |
| `2L_rot90` (`T2_2l_ortho90`, 90°) | `4` | `4/4 -> 4/4` | `100.0% -> 100.0%` | `0.03 -> 0.00` | `0.0% -> 0.0%` | `72.55 -> 72.32` | `149.52 -> 149.62` | **`+0.10`** |
| `2L_reversed` (`T3_2l_reversed`) | `4` | `4/4 -> 4/4` | `100.0% -> 100.0%` | `1.18 -> 1.18` | `0.0% -> 0.0%` | `72.60 -> 72.60` | `144.55 -> 144.55` | **`+0.00`** |
| `2L_randomized` (`T4_2l_random`) | `4` | `4/4 -> 4/4` | `100.0% -> 100.0%` | `0.92 -> 0.80` | `0.0% -> 0.0%` | `72.36 -> 72.15` | `143.14 -> 148.15` | **`+5.01`** |
| `4L_condensed` (`T5_4l_compact`) | `3` | `0/3 -> 0/3` | `66.7% -> 100.0%` | `2.10 -> 2.89` | `0.0% -> 0.0%` | `68.85 -> 64.24` | `-41.00 -> 38.84` | **`+79.84`** |
| `6L_condensed` (`T6_6l_condensed`) | `4` | `2/4 -> 3/4` | `100.0% -> 100.0%` | `2.71 -> 2.61` | `36.5% -> 41.2%` | `74.00 -> 76.02` | `89.94 -> 125.37` | **`+35.44`** |
| `8L_ultra_condensed` (`T7_8l_ultra_condensed`) | `3` | `2/3 -> 2/3` | `100.0% -> 100.0%` | `2.72 -> 2.72` | `42.3% -> 48.3%` | `75.32 -> 75.54` | `99.00 -> 104.48` | **`+5.48`** |
| **All `26` Testcases** | **`26`** | **`20/26 -> 21/26`** | **`96.2% -> 100.0%`** | **`1.30 -> 1.35`** | **`6L: 41.2% / 8L: 48.3%`** | **`73.30 -> 73.16`** | **`111.67 -> 127.92`** | **`+16.25`** |

## 5. Complete 26-Case Pass-1 vs. Pass-2 Benchmark Scorecard

### 5.1 Part A — `16` Two-Layer (`JLC02161H-2L`, `enable_pin_swap=False`) Bus-to-Bus Testcases

| Case ID | Tier | Size (mm) | Nets | P1 DRC (`E/U`) | P2 DRC (`E/U`) | Vias (`P1 -> P2`) | Wirelength mm (`P1 -> P2`) | P2 `F.Cu / B.Cu` (%) | mNEXT % (`P1 -> P2`) | 4D Comp (`P1 -> P2`) | RL Reward (`P1 -> P2`) | `ΔReward` |
| :--- | :--- | ---: | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: |
| `bus2l_same_0deg_11n_relaxed` | `T1_2l_same` | `22×24` | `11` | `0/0` | **`0/0`** | `0 -> 0` | `140.0 -> 136.7` | `100/0%` | `5.72 -> 3.63` | `75.71 -> 76.24` | `153.42 -> 155.45` | **`+2.03`** |
| `bus2l_same_0deg_11n_compact` | `T1_2l_same` | `15×16` | `11` | `0/0` | **`0/0`** | `0 -> 0` | `72.0 -> 71.7` | `100/0%` | `4.16 -> 4.26` | `80.43 -> 82.00` | `158.16 -> 159.06` | **`+0.90`** |
| `bus2l_same_0deg_16n` | `T1_2l_same` | `19×20` | `16` | `0/0` | **`0/0`** | `0 -> 0` | `153.6 -> 145.3` | `100/0%` | `4.45 -> 5.77` | `73.22 -> 73.78` | `155.10 -> 154.63` | **`-0.47`** |
| `bus2l_same_0deg_22n_dualbyte` | `T1_2l_same` | `24×22` | `22` | `0/0` | **`0/0`** | `0 -> 0` | `235.3 -> 226.2` | `100/0%` | `5.94 -> 4.47` | `77.92 -> 78.49` | `154.27 -> 156.18` | **`+1.91`** |
| `bus2l_rot90_ccw_11n` | `T2_2l_ortho90` | `22×22` | `11` | `0/0` | **`0/0`** | `0 -> 0` | `164.5 -> 164.7` | `100/0%` | `3.68 -> 6.09` | `73.62 -> 73.30` | `150.57 -> 148.98` | **`-1.59`** |
| `bus2l_rot90_cw_11n_compact` | `T2_2l_ortho90` | `18×18` | `11` | `0/0` | **`0/0`** | `0 -> 0` | `117.3 -> 117.7` | `100/0%` | `4.70 -> 4.75` | `76.24 -> 75.77` | `151.72 -> 151.41` | **`-0.31`** |
| `bus2l_rot90_ccw_16n` | `T2_2l_ortho90` | `24×24` | `16` | `0/0` | **`0/0`** | `2 -> 0` | `254.4 -> 256.3` | `100/0%` | `3.12 -> 3.71` | `71.24 -> 70.71` | `152.13 -> 154.20` | **`+2.06`** |
| `bus2l_rot90_ccw_22n_dualbyte` | `T2_2l_ortho90` | `28×28` | `22` | `0/0` | **`0/0`** | `0 -> 0` | `467.8 -> 443.9` | `100/0%` | `12.29 -> 11.89` | `69.10 -> 69.50` | `143.66 -> 143.88` | **`+0.22`** |
| `bus2l_reversed_11n` | `T3_2l_reversed` | `20×22` | `11` | `0/0` | **`0/0`** | `10 -> 10` | `152.8 -> 152.8` | `86/14%` | `3.99 -> 3.99` | `74.77 -> 74.77` | `145.80 -> 145.80` | **`+0.00`** |
| `bus2l_reversed_11n_vertical` | `T3_2l_reversed` | `22×20` | `11` | `0/0` | **`0/0`** | `12 -> 12` | `153.4 -> 153.4` | `78/22%` | `2.16 -> 2.16` | `75.48 -> 75.48` | `148.05 -> 148.05` | **`+0.00`** |
| `bus2l_reversed_16n` | `T3_2l_reversed` | `22×24` | `16` | `0/0` | **`0/0`** | `22 -> 22` | `275.8 -> 275.8` | `74/26%` | `3.60 -> 3.60` | `68.37 -> 68.37` | `143.85 -> 143.85` | **`+0.00`** |
| `bus2l_reversed_22n_dualbyte` | `T3_2l_reversed` | `26×26` | `22` | `0/0` | **`0/0`** | `30 -> 30` | `413.6 -> 413.6` | `73/27%` | `6.89 -> 6.89` | `71.80 -> 71.80` | `140.49 -> 140.49` | **`+0.00`** |
| `bus2l_random_s101_11n` | `T4_2l_random` | `22×22` | `11` | `0/0` | **`0/0`** | `2 -> 0` | `157.6 -> 158.6` | `100/0%` | `3.29 -> 3.41` | `75.67 -> 73.31` | `151.76 -> 151.35` | **`-0.40`** |
| `bus2l_random_s202_16n` | `T4_2l_random` | `24×24` | `16` | `0/0` | **`0/0`** | `14 -> 16` | `253.5 -> 247.0` | `72/28%` | `4.18 -> 2.28` | `70.24 -> 70.89` | `146.89 -> 148.12` | **`+1.23`** |
| `bus2l_random_s303_16n_rot90` | `T4_2l_random` | `25×25` | `16` | `0/0` | **`0/0`** | `20 -> 16` | `268.6 -> 270.9` | `79/21%` | `3.50 -> 3.76` | `70.47 -> 69.17` | `146.25 -> 146.00` | **`-0.25`** |
| `bus2l_random_s404_22n_dualbyte` | `T4_2l_random` | `28×26` | `22` | `0/0` | **`0/0`** | `30 -> 26` | `380.9 -> 372.6` | `71/29%` | `2.47 -> 2.54` | `73.07 -> 75.22` | `127.68 -> 147.13` | **`+19.45`** |

### 5.2 Part B — `10` Multi-Stackup (`4L / 6L / 8L`) Condensed DDR3L Subsystem Testcases

| Case ID | Stackup (`Cu/Sig`) | Size (mm) | Nets | P1 DRC (`E/U`) | P2 DRC (`E/U`) | Vias (`P1 -> P2`) | Stripline Share (`P1 -> P2`) | P2 Layer WL `F / In2 / In3 / In5 / B` (mm) | mNEXT % (`P1 -> P2`) | 4D Comp (`P1 -> P2`) | RL Reward (`P1 -> P2`) | `ΔReward` |
| :--- | :--- | ---: | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: |
| `ddr4l_1dram_compact_flyby` | `JLC04161H-3313` (`4/2`) | `27.0×44.0` | `49` | `6/0` | **`4/0`** | `138 -> 124` | `0.0% -> 0.0%` | `549 / 0 / 0 / 0 / 776` | `4.89 -> 5.11` | `70.30 -> 67.05` | `46.96 -> 68.66` | **`+21.70`** |
| `ddr4l_zynq_43x43_flyby` | `JLC04161H-3313` (`4/2`) | `43.0×43.0` | `71` | `19/0` | **`5/0`** | `247 -> 218` | `0.0% -> 0.0%` | `939 / 0 / 0 / 0 / 1378` | `7.49 -> 11.24` | `67.75 -> 63.90` | `-75.55 -> 36.94` | **`+112.49`** |
| `ddr4l_zynq_rot90_compact_flyby` | `JLC04161H-3313` (`4/2`) | `46.5×41.0` | `71` | `0/125` | **`11/0`** | `0 -> 218` | `0.0% -> 0.0%` | `1173 / 0 / 0 / 0 / 1351` | `0.00 -> 10.78` | `68.49 -> 61.78` | `-94.41 -> 10.91` | **`+105.32`** |
| `ddr6l_1dram_condensed_flyby` | `JLC06161H-3313` (`6/4`) | `26.5×42.0` | `49` | `0/0` | **`0/0`** | `110 -> 104` | `33.9% -> 41.4%` | `305 / 245 / 196 / 0 / 318` | `2.82 -> 2.52` | `80.01 -> 78.53` | `140.93 -> 139.69` | **`-1.24`** |
| `ddr6l_zynq_40x43_flyby` | `JLC06161H-3313` (`6/4`) | `40.0×43.0` | `71` | `0/0` | **`0/0`** | `189 -> 174` | `36.8% -> 39.5%` | `559 / 376 / 387 / 0 / 610` | `8.07 -> 6.81` | `76.50 -> 76.87` | `133.75 -> 135.23` | **`+1.48`** |
| `ddr6l_zynq_38x39_flyby` | `JLC06161H-3313` (`6/4`) | `38.0×41.5` | `71` | `3/0` | **`0/0`** | `180 -> 179` | `35.8% -> 40.2%` | `566 / 351 / 402 / 0 / 557` | `3.35 -> 4.22` | `74.58 -> 78.00` | `95.87 -> 137.49` | **`+41.62`** |
| `ddr6l_kintex7_condensed_flyby` | `JLC06161H-3313` (`6/4`) | `64.5×68.0` | `115` | `22/0` | **`3/0`** | `392 -> 384` | `39.6% -> 43.8%` | `1198 / 938 / 990 / 0 / 1276` | `11.96 -> 7.63` | `64.89 -> 70.68` | `-10.81 -> 89.08` | **`+99.89`** |
| `ddr8l_zynq_38x39_t_topology` | `JLC08161H-3313` (`8/5`) | `37.5×41.0` | `71` | `0/0` | **`0/0`** | `178 -> 174` | `38.0% -> 47.6%` | `448 / 253 / 269 / 283 / 436` | `4.49 -> 6.09` | `78.90 -> 79.41` | `136.57 -> 137.21` | **`+0.64`** |
| `ddr8l_zynq_ultra_condensed_flyby` | `JLC08161H-3313` (`8/5`) | `37.0×40.5` | `71` | `0/0` | **`0/0`** | `177 -> 178` | `40.8% -> 45.6%` | `453 / 222 / 333 / 241 / 496` | `6.05 -> 3.99` | `78.22 -> 79.41` | `135.75 -> 138.28` | **`+2.53`** |
| `ddr8l_kintex7_ultra_condensed_flyby` | `JLC08161H-3313` (`8/5`) | `60.0×66.5` | `115` | `16/0` | **`13/0`** | `365 -> 368` | `48.3% -> 51.7%` | `1028 / 626 / 769 / 673 / 907` | `5.12 -> 7.42` | `68.85 -> 67.81` | `24.68 -> 37.96` | **`+13.27`** |

## 6. RL Dataset Schema & Offline Policy-Learning Specification (`src/ddr_router/rl_dataset/schema.py`)

Every line in `benchmarks/rl_testcase_db/rl_routing_dataset.jsonl` serializes an immutable `RLTrajectoryRecord` dataclass (`load_trajectories_jsonl('benchmarks/rl_testcase_db/rl_routing_dataset.jsonl')`) containing:

1. **`case_id` (`str`) & `pass_id` (`"pass1_baseline"` | `"tune_trial_*"` | `"pass2_finetuned"`)**
2. **`state` (`RLStateFeatures`, 22-dimensional pre-route context vector `rec.state.to_vector()`):**
   - **Stackup & Layer Topology (`3` dims):** `num_copper_layers`, `num_signal_layers`, `num_plane_layers`
   - **Board & Placement Compaction Geometry (`7` dims):** `board_width_mm`, `board_height_mm`, `board_area_mm2`, `aspect_ratio`, `placement_density_pct`, `ctrl_to_dram_gap_mm`, `min_inter_ic_gap_mm`
   - **Netlist & Topological Permutation Complexity (`7` dims):** `hs_net_count`, `diff_pair_count`, `byte_lane_count`, `shared_acc_count`, `kendall_tau_inversion_ratio` ($\tau \in [0, 1]$ measuring physical pin-order crossover demand), `mean_pin_span_mm`, `orientation_angle_delta_deg`
   - **Design Rules & Multi-Layer `3W` Channel Capacity (`5` dims):** `pitch_3w_mm`, `se_width_mm`, `min_clearance_mm`, `channel_capacity_ratio_kappa` ($\kappa$), `p15_free_3w_tracks`
3. **`action` (`RLActionParams`, 14-dimensional routing & elastic-LP action vector):**
   - **Native C++17 Multi-Layer Search Forces:** `via_cost`, `spread_cost`, `ortho_layer_bias` (`--ortho-bias`, alternating H/V layer preference), `inner_layer_bonus` (`--inner-bonus`, outer-layer cost offset steering open-board trunks onto shielded `In2/In3/In5` striplines), `open_r2`, `exact_data_vias`, `use_coupled_diff_backbones`, `native_max_iters`, `native_refine_rounds`
   - **Timing & HiGHS Elastic Spring LP Controls:** `dqs_margin_mm`, `ck_margin_mm`, `max_accordion_amplitude_mm`, `elastic_tauten_rounds`, `elastic_xtalk_rounds`
4. **`outcome` (`RLOutcomeMetrics`, 26 physical, DRC, 2D-EM SI & scalar reward fields):**
   - `routed_nets`, `total_nets`, `completion_rate`, `native_conflicts`, `drc_errors`, `drc_unconnected`, `drc_clean`
   - `total_hs_vias`, `vias_per_net`, `total_wirelength_mm`, `layer_wirelength_mm` (`F.Cu`, `In2.Cu`, `In3.Cu`, `In5.Cu`, `B.Cu`), `inner_stripline_share_pct`, `non_obtuse_bends`
   - `se_within_10pct_pct`, `diff_within_10pct_pct`, `worst_multi_next_pct`, `sk1_ps`, `sk2_ps`, `sk3_ps`
   - `placement_density_score_100`, `routing_density_score_100`, `routing_quality_score_100`, `em_si_score_100`, `composite_score_100`, `runtime_s`, and **`rl_reward`**
5. **`counterfactual_advantage_vs_pass1` (`float`):** Exact paired baseline-subtracted return $A_i = R_{\text{pass}}(s_i, a_i) - R_{\text{pass1}}(s_i, a_{\text{base}})$ for variance-reduced contextual bandit, advantage-weighted regression (AWR), or offline PPO/IQL training.

```python
from pathlib import Path
import numpy as np
from ddr_router.rl_dataset import load_trajectories_jsonl

records = load_trajectories_jsonl(Path('benchmarks/rl_testcase_db/rl_routing_dataset.jsonl'))
X_state = np.asarray([r.state.to_vector() for r in records], dtype=np.float64)  # (N, 22)
y_reward = np.asarray([r.outcome.rl_reward for r in records], dtype=np.float64)  # (N,)
adv = np.asarray([r.counterfactual_advantage_vs_pass1 for r in records], dtype=np.float64)
```
