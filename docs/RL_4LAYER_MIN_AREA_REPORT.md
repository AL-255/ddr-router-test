# 4-Layer (`JLC04161H-3313`) `0201` RL Minimum-Area Optimization Report

**Status:** Zynq-7020 (`71` HS nets) completed 8-gen `fly_by` + 2-gen `t_topology` `0201` RL training (`0/0` dual KiCad 10 DRC on **`35.3 × 42.4 mm = 1,496.72 mm²`**, plus a C++17 atomic trapezoid length-matching Pareto point at **`36.9 × 44.0 mm = 1,623.60 mm²`**). Kintex-7 (`115` HS nets) completed `0201` coupled-diff Stage-0 seed routing (**`69.7 × 70.5 mm = 4,913.85 mm²`**, `9/9` pairs coupled `Δv = 0`, `Diff±10% = 97.31%`, ready for multi-gen RL continuation on the new workstation).

---

## 1. Problem Formulation (`RL4LayerMinAreaEnv`)

Implemented in [src/ddr_router/rl_planner/](file:///C:/Users/andy1/github/ddr-router-test/src/ddr_router/rl_planner/) (`env_4layer.py`, `policy_net.py`, `ppo_cem_trainer.py`) and orchestrated by [benchmarks/run_rl_4layer_min_area.py](file:///C:/Users/andy1/github/ddr-router-test/benchmarks/run_rl_4layer_min_area.py) (Zynq-7020) and [benchmarks/run_rl_4layer_kintex7.py](file:///C:/Users/andy1/github/ddr-router-test/benchmarks/run_rl_4layer_kintex7.py) (Kintex-7):

- **Policy Architecture:** `MLPActorCritic` (`22-D` state → `64` hidden → `20-D` continuous/discrete action, **`7,210` parameters**, orthogonal init, Adam `lr = 3.5e-4`, `max_grad_norm = 0.65`). Finite-difference gradient check: `max_abs_err = 2.785e-09 < 1e-5`; offline BC pretrain NLL `151.85 → 37.46`.
- **Action Space (Joint Placement + Channel Planning + Fan-Out/Routing):**
  - *Placement (`0201` termination compaction, `0.0000 mm²` courtyard overlap):* `dram_c2c_mm`, `ctrl_to_dram_dy_mm`, `ctrl_lateral_dx_mm`, `dram_stagger_dy_mm`, `edge_clearance_mm`.
  - *Channel Planning:* `softbox_pad_lateral_mm`, `softbox_pad_far_mm`, `softbox_out_penalty`, `hub_normal_offset_ratio`, `corridor_penalty_scale`, `in2_void_penalty`, `dqs_margin_mm`, `max_accordion_amplitude_mm`.
  - *Fan-Out & Native Router:* `fanout_strategy` (`coupled_2via`, `coupled_flex0via`, `oer_pinswap`), `routing_style` (`compact`, `corridor`), `neck_collar_scale`, `via_cost`, `spread_cost`, `ortho_layer_bias`, `elastic_tauten_rounds`.
- **Key Physics & Constraint Upgrades:**
  - **2D Backside Anti-Loop Hard Barrier:** Prevents address/command/control (`ACC`) traces from wrapping behind the controller BGA or outer `VTT` rails (`backside_overshoot_mm <= 6.35 mm`).
  - **Exact `0201` Passive Compaction:** Migrates termination resistors from `0402` to `Resistor_SMD:R_0201_0603Metric` (`31/31` on Zynq-7020, `35/35` on Kintex-7 at `0.90 mm` grid pitch).
  - **Continuous-mm Coupled `100 Ω` `CK + DQS` Backbones:** Routes differential pairs first at exact `0.120 / 0.180 mm` (`JLC04161H-3313`) with paired symmetric dogbone vias (`Δv = 0`).
  - **C++17 Atomic Trapezoid Length-Matching Pass (`enable_cpp_length_match`, opt-in default `False`):** Added inside `native_octilinear.cpp` / `native_router.py` with:
    1. Fixed `10×` `octile()` unit scaling (`100` units/mm instead of `10`).
    2. All-layer via-hole + same-layer trace blocker collection (`collect_blockers_along`) matching `stamp_path()`.
    3. Octilinear-snapped 2-point trapezoid flat `W1 → W2` detours (eliminating hairpin apex reversals).
    4. Fixed ghost `busy=+1` probe leak before restoring `saved_s` paths.
    5. Anti-ping-pong deficit threshold (`>= 40`) and ceiling-creep guards on byte-lane & `ACC` blockers.

---

## 2. Zynq-7020 + 2× DDR3L (`71` HS Nets, `125` Sink Paths, `31/31` `0201`)

### 2.1 Primary Minimum-Area Dual-Topology Winners & C++17 LM Pareto Point

Baseline `43.0 × 43.0 mm` (`0402`): `board_area = 1,849.00 mm²`, `alpha_concave = 1,056.64 mm²`. Manual `72.0 × 64.0 mm` reference: `4,608.00 mm²`.

| Metric | `zynq7020_rl_min_area_routed_flyby` | `zynq7020_rl_min_area_routed_t_topology` | `zynq7020_rl_lm_pareto_37x44_flyby` (C++17 LM) |
| --- | --- | --- | --- |
| **Board `W × H` / Area** | **`35.3 × 42.4 mm = 1,496.72 mm²`** (`-19.05%` vs `43×43`, `-67.52%` vs `72×64`) | **`35.3 × 42.4 mm = 1,496.72 mm²`** (`-19.05%` vs `43×43`, `-67.52%` vs `72×64`) | **`36.9 × 44.0 mm = 1,623.60 mm²`** (`-12.19%` vs `43×43`) |
| **`alpha_concave` Outline Area** | **`900.40 mm²`** (`-14.79%` vs `43×43`) | **`861.59 mm²`** (`-18.46%` vs `43×43`) | Compact `0201` envelope |
| **Dual KiCad 10 DRC (`as-saved` / `refilled`)** | **`0 / 0`** (`71/71` nets, `125/125` paths) | **`0 / 0`** (`71/71` nets, `125/125` paths) | **`0 / 0`** (`71/71` nets, `125/125` paths) |
| **Termination Package / Overlap** | `31/31` `0201` / `0.0000 mm²` | `31/31` `0201` / `0.0000 mm²` | `31/31` `0201` / `0.0000 mm²` |
| **Backside Overshoot** | `4.778 mm` (`<= 6.35 mm`) | `3.178 mm` (`<= 6.35 mm`) | **`2.98 mm`** (`<= 6.35 mm`) |
| **2D-Laplace EM (`SE±10%` / `Diff±10%`)** | **`91.31%` / `95.38%`** (`Z0=53.65 Ω`, `Zdiff=99.79 Ω`) | **`90.02%` / `95.06%`** (`Z0=53.77 Ω`, `Zdiff=100.03 Ω`) | `89.3%` / **`94.0%`** |
| **Worst `mNEXT` / `EM_SI`** | `14.09%` / `77.47` | **`8.24%`** / **`82.42`** | — |
| **HS Vias (`BYTE` / `ACC`)** | `203` (`2` / `4`) | **`198`** (`2` / `4`) | `211` (`2` / `4`) |
| **`SK1` / `Δvias` / `sk9` Coupled** | **`0.000 mm` / `0v`** (`91.3–100%`) | **`0.000 mm` / `0v`** (`91.9–100%`) | **`0.000 mm` / `0v`** (`99.5%` min / `99.9%` mean) |
| **`SK2` DQ-DQS Skew** | `8.966 mm` | `9.080 mm` | **`8.281 mm`** (`19/36 <= 1.65 mm`, `24/36 <= 4.13 mm`) |
| **`ACC-CK` Skew / `WL`** | `34.715 mm` | `43.471 mm` | **`35.736 mm`** (`47/48 <= 20.0 mm`, `WL=[10.0, 41.7] mm`) |
| **4D Composite Score / RL Reward** | `74.600` / **`+251.39`** | **`77.121`** / **`+256.64`** | Length-matched Pareto point |

### 2.2 Training Progression (`288` Stage-A + `50` Stage-B Rollouts)

- **`fly_by` Gen 00:** `2/5` feasible (`36.0 × 43.2 = 1,555.20 mm²`, `R = +243.94`; **`35.6 × 42.5 = 1,513.00 mm²`**, `R = +250.77`).
- **`fly_by` Gen 01–03:** Explored down to `35.2 × 42.8 = 1,506.56 mm²` (`DRC = 1/0`).
- **`fly_by` Gen 04:** **`35.3 × 42.4 = 1,496.72 mm²`** (`0/0` dual DRC, `alpha = 900.40 mm²`, `R = +251.39`).
- **`fly_by` Gen 05–07:** Probed floor at `35.1 × 42.4 = 1,488.24 mm²` and confirmed `35.3 × 42.8 = 1,510.84 mm²` (`0/0` DRC, `SE/Diff = 92.26%/95.58%`, `R = +250.97`).
- **`t_topology` Gen 00–01 (on joint `35.3 × 42.4 mm` placement):** Both generations hit `0/0` dual DRC; best `Gen 00 c04` (`alpha = 861.59 mm²`, `vias = 198`, `R = +256.64`).
- **Learned Policy Center:** `dram_c2c ≈ 18.22 mm`, `ctrl_to_dram_dy ≈ 19.61 mm`, `dx ≈ -0.23 mm`, `stagger ≈ -0.05 mm`, `edge ≈ 0.58 mm`, `softbox_lat ≈ 6.14–6.42 mm`, `fanout_strategy = coupled_2via`, `routing_style = compact`, `via_cost = 321–344`, `spread_cost = 3`.

### 2.3 Standalone C++17 Atomic Trapezoid LM Closure (`mid38x44`, `23.24 s`, `0` conflicts)

Before Stage 5A, the standalone C++17 length matcher closed **`23/36` byte-lane nets `<= 1.65 mm`** (`B0`: `7/9`, spread `10.32 → 4.88 mm`; `B1`: `6/9`, `11.82 → 7.98 mm`; `B2`: `4/9`, `13.06 → 8.36 mm`; `B3`: `6/9`, `11.46 → 8.18 mm`). *Open issue for next workstation:* `Stage 4.5A` (`pipeline_v2.py:5376`) unfroze `cpp_lm`-matched nets within `vmax - 0.50`, shrinking `ΔWL = -6.41 mm` and partially undoing closure.

---

## 3. Kintex-7 `XC7K325T` + 4× Inline DDR3L (`115` HS Nets, `223` Sink Paths, `35/35` `0201`)

### 3.1 Key Fixes Applied Before Stage-0 Routing

1. **Exact `0.90 mm` `0.10 mm`-grid `R_VTT` pitch fix** on `examples/kintex7_7k325t_4x_ddr3_0201_unrouted.kicad_pcb` (`0` DRC errors / `223` opens).
2. **OER Pin-Swap Capture Fix:** Ensured routing always runs through `run_xp_pipeline(...)` with `do_dq_swap = bool(opts.enable_pin_swap and len(resolved_drams) > 2)` so `esc.pin_swaps` and dogbone portals are applied and written back to KiCad AST.

### 3.2 Stage-0 Coupled-Diff `0201` Seed (`stage0_coupled_diff_flyby.kicad_pcb`)

Verified metadata from [benchmarks/rl_4layer_kintex7/stage0_coupled_diff_flyby_meta.json](file:///C:/Users/andy1/github/ddr-router-test/benchmarks/rl_4layer_kintex7/stage0_coupled_diff_flyby_meta.json) (manual `108.0 × 80.0 mm = 8,640.00 mm²` baseline):

| Metric | `stage0_coupled_diff_flyby` | Note |
| --- | --- | --- |
| **Board `W × H` / Area** | **`69.7 × 70.5 mm = 4,913.85 mm²`** (`-43.13%` vs `108×80`) | `alpha_concave = 2,268.89 mm²` |
| **Termination / Overlap** | `35/35` `0201` / `0.0000 mm²` | `115/115` nets, `223/223` paths |
| **KiCad 10 DRC** | `12` errors / `0` unconnected (`hole_clr=5, short=3, clr=2, cross=2`) | Stage-0 pre-RL baseline |
| **2D-Laplace EM (`SE±10%` / `Diff±10%`)** | `81.35%` / **`97.31%`** (`Z0=54.55 Ω`, `Zdiff=99.50 Ω`) | `EM_SI = 73.23`, `4D = 63.13` |
| **Coupled Differential (`9/9` pairs)** | **`SK1 = 0.000 mm` / `0.000 ps`, `Δv = 0` (`9/9`)** | `sk9` min **`98.8%`**, mean **`99.87%`** |
| **HS Vias (`BYTE` / `ACC`) / Overshoot** | `526` (`6` / `14`) / `5.592 mm` (`<= 6.35 mm`) | `WL` MIG capture PASS |
| **Skew (`SK2` / `ACC-CK`)** | `19.503 mm` / `82.117 mm` | Open target for multi-gen LM RL |

*(Note: Any later Stage-0 LM candidate selected during final wrap-up is exported to `examples/compact_kintex7/kintex7_0201_coupled_diff_routed_flyby.kicad_pcb`.)*

---

## 4. Artifact, Checkpoint & Render Index

- **Zynq-7020 `0201` Winners:**
  - `examples/compact_zynq7020/zynq7020_rl_min_area_unrouted.{kicad_pcb,kicad_pro}`
  - `examples/compact_zynq7020/zynq7020_rl_min_area_routed_flyby.{kicad_pcb,kicad_pro}`
  - `examples/compact_zynq7020/zynq7020_rl_min_area_routed_t_topology.{kicad_pcb,kicad_pro}`
  - `examples/compact_zynq7020/zynq7020_rl_lm_pareto_37x44_flyby.{kicad_pcb,kicad_pro}`
- **Zynq-7020 RL Checkpoints & Logs:** `benchmarks/rl_4layer_min_area/` (`policy_checkpoint.{npz,json}`, `training_history.json`, `rollouts.jsonl`, `leaderboard.csv`, `best_zynq7020_4l_min_area_*.kicad_pcb`).
- **Kintex-7 `0201` Stage-0 Seed & Exports:** `benchmarks/rl_4layer_kintex7/stage0_coupled_diff_flyby.{kicad_pcb,kicad_pro}` (+ `_meta.json`), `examples/kintex7_7k325t_4x_ddr3_0201_unrouted.{kicad_pcb,kicad_pro}`, and `examples/compact_kintex7/`.
- **Renders & Dashboards:**
  - `benchmarks/renders/diff_audit_zynq7020_0201_ck_dqs.png` (high-zoom `CK` + `DQS0..3` + `SK1–SK4` skew bars)
  - `benchmarks/renders/rl_progress_series/all_steps_same_scale_overview.png` (`1:1` scale `[0..74]×[0..66] mm`)
  - `benchmarks/eval_plots/rl_4layer_progress_series.png` & `rl_4layer_training_curves.png`
  - `benchmarks/renders/diff_audit_kintex7_0201_ck_dqs.png` & `benchmarks/renders/kintex7_stage0_coupled_diff_layer_vs_group.png`
  - `benchmarks/renders/rl_kintex7_progress_series/all_steps_same_scale_overview.png` (`1:1` scale `[0..110]×[0..82] mm`)
  - `benchmarks/renders/xp_routing_guides_best_cases.png` & `benchmarks/eval_plots/xp_routing_guides_best_cases.png` (2×4 multi-stage XP routing-guides gallery across all 4 best `0201` cases, rendered by `benchmarks/render_xp_routing_guides.py`)
- **Automated Verification:** `pytest tests/test_rl_4layer_planner.py` (`10/10` passed) and `pytest tests/test_xp_accordion.py tests/test_em_uncontrolled_via_tuning.py -q` (`31/31` passed).
