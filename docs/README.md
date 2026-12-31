# Documentation & Repository Navigation Guide (`docs/README.md`)

Welcome to the **XP DDR Router for KiCad** documentation index and **new-computer continuation handoff**. This guide explains every file in `docs/`, `src/ddr_router/`, `examples/`, `benchmarks/`, and `tests/`, plus exact setup and next-step commands.

---

## 1. Documentation Index (`docs/`)

| File | Purpose |
| --- | --- |
| [README.md](README.md) | This master navigation guide, module-by-module map, and new-computer handoff. |
| [../TODO.md](../TODO.md) | Prioritized continuation roadmap (`P0/P1/P2`) for length matching, Kintex-7 RL, perf merges, cross-platform builds, and 6L/8L RL. |
| [ALGORITHM_PLAN.md](ALGORITHM_PLAN.md) | End-to-end automated DDR3/DDR3L router architecture and pipeline dataflow. |
| [XP_DDR_ALGORITHMS.md](XP_DDR_ALGORITHMS.md) | Hybrid XP routing specification, five-pillar elastic engine, and `G0..G6` quality gates. |
| [STACKUP_AND_CONSTRAINTS.md](STACKUP_AND_CONSTRAINTS.md) | JLCPCB `2/4/6/8L` impedance presets (`JLC02161H-2L`, `JLC04161H-3313/7628`, `JLC06161H-3313`, `JLC08161H-3313`), pinouts, and constraint schema. |
| [ENVIRONMENT.md](ENVIRONMENT.md) | Local Windows ARM64 toolchain paths (`KiCad 10.0.9`, `.venv` Python `3.12.16`, `uv`, MSVC ARM64, package versions). |
| [RL_4LAYER_MIN_AREA_REPORT.md](RL_4LAYER_MIN_AREA_REPORT.md) | Complete 4-layer `JLC04161H-3313` `0201` RL minimum-area report (Zynq-7020 `35.3×42.4 mm` dual-topo + `36.9×44.0 mm` C++17 LM Pareto; Kintex-7 `69.7×70.5 mm` Stage-0 coupled-diff seed). |
| [PERFORMANCE_OPTIMIZATION_REPORT.md](PERFORMANCE_OPTIMIZATION_REPORT.md) | Master `NVIDIA RTX Spark N1X` (`20-core ARM64`, `25.00 MiB` L2, `24.00 MiB` L3) audit synthesizing Pillar 1 (C++17), Pillar 2 (Multi-level Parallelism), and Pillar 3 (ARM64 NEON SIMD), Amdahl's Law projections (`2.8–3.9×`), and staged integration plan. |
| `perf_patches/cpp_kernels_integration.patch` | Clean unified diff adding the 4 Pillar 1 C++17 kernel prototypes into `src/ddr_router/`. |
| `perf_patches/parallelism_drc_em_pool.patch` | Isolated Pillar 2 hunk patch modifying `post_optimize.py`, `quality_metrics.py`, `em_solver.py`, and `ppo_cem_trainer.py` (concurrent dual-DRC, parallel EM LUT build, persistent `ProcessPoolExecutor`, dynamic straggler boost). |
| `perf_patches/simd_neon_integration.patch` | Clean unified diff adding the 2 Pillar 3 portable ARM64 NEON / AVX2 / scalar files (`xp_simd.hpp`, `xp_em_sor_kernel.cpp`). |

---

## 2. Source Code Guide (`src/ddr_router/`)

### Top-Level Entrypoints
- `cli.py` — Command-line interface (`ddr-router route|render|evaluate|...`).
- `pipeline.py` — Legacy/shared pipeline helpers (`_sync_kicad_project_file`, top-level dispatch).

### `xp/` — Hybrid XP Five-Pillar Routing Engine (Primary)
- `pipeline_v2.py` — Unified 6-stage orchestrator (`run_xp_pipeline`, `XPPipelineOptions`, auto-calibration, `0201` & coupled-diff routing, dual-DRC gate, renders).
- `types.py` — Shared dataclasses (`XPConfig`, `OrderedEscapeResult`, `SketchPlan`, `AccordionBay`, bend utilities).
- `ordered_escape.py` — Stage 1: target-aware ordered escape routing + joint intra-byte DQ pin-swap.
- `diff_pair_backbone.py` — Stage 1.5: continuous-mm edge-coupled `CK` + `DQS` backbones (`0.120/0.180 mm` `3313`), paired symmetric dogbone vias (`Δv = 0`), and trombone bays.
- `sketch_planner.py` — Stage 2: CDT free-space graph and 5-topology corridors/hubs.
- `native_octilinear.cpp` — Stage 3/4: C++17 octilinear negotiated-congestion Dial-bucket A* + atomic neighborhood rip-up + opt-in C++17 atomic trapezoid length matcher (`enable_cpp_length_match`).
- `native_router.py` — Auto-compiling MSVC ARM64 wrapper (`vcvarsarm64.bat`), board-spec exporter, and solution importer for `native_octilinear.cpp`.
- `elastic_optimizer.py` — Stage 4.5/5: sequential sparse HiGHS Elastic Spring LPs (`elastic_tauten_and_open_channels`, `elastic_length_breathe_and_plow_accordions`, `elastic_isometric_crosstalk_spread`, rigid coupled-pair shifting).
- `accordion_tuner.py` — `45°` trapezoid accordion & diff-pair trombone synthesis + uncontrolled-via tuning (`0.0 mm/ps` per via).
- `post_optimize.py` — Barrel pruning, `0.005 mm` impedance-ladder width restoration, `lp_channel_spread_and_pretune`, `save_filled_planes`, and `require_connected_dual_drc`.
- `bus_untangler.py` — Planar 2-layer via-matrix permutation, Yan-Wong river untangling, and `0.15 mm`-lattice GND return stitching.
- `placement_compactor.py` — Universal `K`-cluster connectivity-driven placement compactor (`discover_ic_roles_and_clusters`, `compact_placement_universal`).
- `acc_ck_connector.py` / `ribbon_connector.py` / `hug_contour_router.py` — Specialized connector and contour-hugging bus helpers.

### `rl_planner/` — Online Actor-Critic RL Minimum-Area Planner
- `env_4layer.py` — `RL4LayerMinAreaEnv` (4-layer `0201` placement + channel-plan + routing + dual-DRC + 2D-EM reward environment, backside anti-loop barrier).
- `policy_net.py` — `MLPActorCritic` (`22 → 64 → 20`, `7,210` params, Adam + finite-diff verified gradients).
- `ppo_cem_trainer.py` — Parallel PPO + CEM elite-perturbation trainer with checkpoint save/resume.

### `rl_dataset/` — Offline `2/4/6/8L` RL Testcase & Trajectory Database
- `generator.py` — Synthesizes 26 multi-stackup boards (`16` `JLC02161H-2L` + `10` condensed `4/6/8L`).
- `schema.py` — 22-D state features, action space, and JSONL trajectory schema.
- `feedforward_runner.py` / `fine_tuner.py` — Deterministic Pass-1 runner, 7-regime policy fine-tuner, and Pass-2 evaluator.

### `eval/` — 4D DDR PCB Evaluation Engine (`ddr-router evaluate`)
- `evaluator.py` / `catalog.py` / `types.py` — Unified 4D evaluation runner, board catalog, and metric dataclasses.
- `placement_density.py` — Exact `Edge.Cuts` courtyard packing, projected union, pin density, overlap check.
- `routing_density.py` — AABB/convex-hull/concave-alpha outlines, wirelength density, copper fill, octile-MST detour ratio.
- `channel_heatmap.py` — Orientation-invariant perpendicular (`⊥`) `3W` gap-capacity caliper rungs (`GapRung`, `CorridorGaugeRung`).
- `quality_metrics.py` — SHA-256 cached KiCad 10 dual-DRC, 4-layer graph connectivity, uncontrolled-via skew, and UG933/JEDEC `SPEC-1..SPEC-5` checks.
- `em_solver.py` — Vertex-centered FVM 2D inhomogeneous Laplace PDE (`scipy.sparse.linalg.splu`) + MTL modal NEXT/FEXT/S-params + disk-cached `EmFieldLut`.
- `visualizer.py` — Dark-theme dashboards, Pareto plots, and EM field visualizers.

### `io/`, `model/`, `config/`, `topology/`, `length_tune/`, `detail_route/`, `escape/`, `global_route/`, `verify/`
- `io/` — `sexp_codec.py` (lossless KiCad S-expression parser/writer), `kicad_reader.py` (hierarchical JEDEC net classifier & PCB loader), `kicad_writer.py` (lossless write-back), `kicad_mod.py` (footprint parser).
- `model/` — `board.py`, `geometry.py`, `netlist.py`, `solution.py` immutable/typed board & solution data model.
- `config/` — `presets.py` (JLCPCB `2/4/6/8L` stackups & impedance widths), `schema.py` (Pydantic constraint schema).
- `topology/` — `base.py` (source/DRAM/VTT discovery) + `flyby.py`, `t_topology.py`, `daisy_chain.py`, `star.py`, `multidrop.py`.
- `length_tune/` — `delay_model.py`, `meander_synth.py`, `phase_bump.py`, `skew_solver.py` (delay graphs, mitered diff offsets, skew target solving).
- `escape/` — `bga_grid.py`, `mcmf_escape.py`, `pin_swap.py` (BGA ring/escape modeling, min-cost flow, pin-swap application).
- `global_route/` — `tile_grid.py`, `stitching.py`, `via_bounded_router.py` (coarse routing & layer-transition planners).
- `detail_route/` — `clearance_kernel.py`, `diff_pair_router.py`, `drc_repair.py`, `grid_pathfinder.py`, `octilinear_astar.py`, `pathfinder.py`, `planar_bus_router.py` (reusable clearance/geometry & legacy detail-route modules).
- `verify/` — `kicad_drc.py` (`kicad-cli pcb drc` wrapper), `hs_auditor.py` (high-speed rule auditor), `xp_gate.py` (`G0..G6` quality gate), `channel_capacity.py`, `renderer.py` (composite/split/group SVG→PNG renders), `benchmark.py`.

---

## 3. Examples, Benchmarks & Tests Guide

### `examples/`
- `build_zynq7020_ddr3_board.py` / `build_kintex7_4x_ddr3_board.py` — Unrouted official-footprint board generators (`72×64 mm`, `108×80 mm`).
- `zynq7020_ddr3_routed_*.kicad_pcb` — 6 routed Zynq-7020 boards (all 5 topologies + `JLC04161H-7628`).
- `kintex7_7k325t_4x_ddr3_routed_*.kicad_pcb` — 5 routed Kintex-7 `4× DDR3L` boards (all 5 topologies).
- `kintex7_7k325t_4x_ddr3_0201_unrouted.{kicad_pcb,kicad_pro}` — `0201` Kintex-7 unrouted seed (`0.90 mm`-grid `R_VTT` pitch, `0` DRC errors).
- `compact_zynq7020/` — Compacted `52×50 → 43×43 mm` (`0402`) + RL `0201` winners (`35.3×42.4 mm` `fly_by` & `t_topology`, `36.9×44.0 mm` C++17 LM Pareto).
- `compact_kintex7/` — Exported Kintex-7 `0201` coupled-diff routed board(s).
- `legacy_v1/` — Archived v1 reference boards and renders.

### `benchmarks/`
- `EVALUATION_REPORT.md` / `evaluation_results.{json,csv}` / `eval_task1_zynq7020.*` / `eval_task2_kintex7.*` — 46-board 4D evaluation dataset & report.
- `RL_TESTCASE_DATABASE_REPORT.md` / `rl_testcase_db/` — 26-board `2/4/6/8L` Pass-1/Pass-2 dataset & `176`-trajectory JSONL.
- `benchmark_scorecard.{md,json}` / `generate_xp_scorecard.py` — 7-tier 30-board routing scorecard.
- `run_eval_task1_zynq7020.py`, `run_eval_task2_kintex7.py`, `run_rl_database_passes.py` — Reproducible eval & dataset runners.
- `run_rl_4layer_min_area.py` / `run_rl_4layer_kintex7.py` / `render_rl_4layer_progress_series.py` — Online 4L `0201` RL runners & progress-series renderer.
- `render_xp_routing_guides.py` — Multi-stage XP routing-guides renderer (`CDT` mesh, `OER` escape portals, `SketchCorridor` ribbons & `M0` T-hub, coupled `CK/DQS` trombone bays, BGA neckdown collars, `softbox`, and `+2.50/+6.55 mm` anti-loop barrier) producing `renders/xp_routing_guides_best_cases.png` & `eval_plots/xp_routing_guides_best_cases.png`.
- `rl_4layer_min_area/` — Saved Zynq-7020 `0201` checkpoints (`policy_checkpoint.{npz,json}`), `training_history.json`, `rollouts.jsonl`, `leaderboard.csv`, best PCBs.
- `rl_4layer_kintex7/` — Kintex-7 `0201` Stage-0 coupled-diff PCB & metadata JSON.
- `perf_prototypes/` — Preserved standalone C++17 / ARM64 NEON prototypes from the performance audit:
  - `native_octilinear_opt.cpp` (Opt-V2 `8 B CellHot` + `8 B AStarHot`, `1.54–1.67×`, `-29–36%` RSS)
  - `native_octilinear_par.cpp` (Shared `BaseCell` RO + Portfolio racing & Actual-Path-Tile wavefront prototype, `2.05–3.25×`)
  - `spatial_clearance_kernel.cpp` (`ctypes` spatial-hash clearance/nudge/crosstalk DLL, `31.6–58.6×` Stage 5A)
  - `sexp_fast_kernel.cpp` (zero-copy KiCad S-exp tokenizer, `123–196×`)
  - `coupled_diff_pair_astar.cpp` (Stage 1.5 coupled `(x,y,dir)` A*, `22.5 Mexp/s` synth)
  - `xp_simd.hpp` (portable NEON/AVX2/scalar 8-dir A*, `XpBitmaskDialPQ`, `vfmaq_f32` dist2/overlap)
  - `xp_em_sor_kernel.cpp` (`NEON_split` Red-Black SOR inhomogeneous FVM PDE DLL, `58.8×` vs NumPy)
- `eval_plots/` & `renders/` — All dark-theme evaluation dashboards, RL training curves, diff-pair audit sheets, and `1:1` progress-series PNGs.

### `tests/`
38 pytest suites (`test_*.py` + `conftest.py`) covering presets, KiCad IO, escape, topology, global/detail route, length tuning, XP modules (`test_xp_*`), diff-pair backbones, uncontrolled-via tuning, placement compactor, universal arbitrary layouts, 4D eval (`test_eval_*`), RL dataset (`test_rl_testcase_database.py`), and 4L `0201` RL planner (`test_rl_4layer_planner.py`).

---

## 4. New-Computer Continuation Handoff Guide

### 4.1 Environment Bootstrap (Windows ARM64 or x86-64)
1. Install **KiCad 10.0.x** (ensuring `kicad-cli` is in `PATH` or `C:\Program Files\KiCad\10.0\bin\kicad-cli.exe`).
2. Install **`uv`** and recreate `.venv`:
   ```powershell
   uv venv --python 3.12 .venv
   uv pip install --python .venv\Scripts\python.exe -e ".[dev]"
   ```
3. For native C++17 routing, install **MSVC Build Tools** (ARM64 `vcvarsarm64.bat` on ARM64 Windows; on x86-64 adjust compiler env in `native_router.py`).
4. Verify baseline health:
   ```powershell
   .\.venv\Scripts\python.exe -m pytest tests\test_rl_4layer_planner.py tests\test_xp_accordion.py tests\test_em_uncontrolled_via_tuning.py -q
   ```

### 4.2 Current Snapshot (Hand-Off State)
- **Zynq-7020 `0201` 4L:** `35.3 × 42.4 mm = 1,496.72 mm²` (`0/0` dual DRC, `125/125`, `fly_by` `R=+251.39` & `t_topology` `R=+256.64`, `SE/Diff > 90%/95%`); C++17 LM Pareto `36.9 × 44.0 mm = 1,623.60 mm²` (`0/0` dual DRC, `47/48` `ACC-CK <= 20 mm`, `24/36` `SK2 <= 4.13 mm`).
- **Kintex-7 `0201` 4L:** Stage-0 coupled-diff seed `69.7 × 70.5 mm = 4,913.85 mm²` (`9/9` pairs `Δv = 0`, `Diff±10% = 97.31%`, `sk9 = 99.87%`, `12` DRC errors / `0` opens).
- **Performance Audit:** Complete in `PERFORMANCE_OPTIMIZATION_REPORT.md` + `docs/perf_patches/*.patch` + `benchmarks/perf_prototypes/*`. **None** of the perf patches have been applied to `src/` yet.

### 4.3 Recommended Next Steps on New Computer
1. **Wave 1 Perf Wins (`~0.5 day`, immediate `1.3–1.8×` RL gen speedup):**
   - Apply `docs/perf_patches/parallelism_drc_em_pool.patch` (check `git apply --check` first!).
   - Deduplicate `pipeline_v2.py:5724,6258` and `env_4layer.py:1109,1163` (`3–4 → 2` concurrent `kicad-cli` calls).
   - Enable MSVC flags `/O2 /Oi /Ot /Ob3 /fp:fast /GL` + `/link /LTCG` in `src/ddr_router/xp/native_router.py`.
2. **Wave 2 Perf Wins (`~2–3 days`, `~4×` Stage 3/4):**
   - Merge `benchmarks/perf_prototypes/native_octilinear_opt.cpp` (porting `corridor_penalty_for`, `improve_neighborhood`, `net_has_flyby_backtap_or_wrap`) + `xp_simd.hpp` (`XpBitmaskDialPQ`, NEON 8-dir) + `--portfolio K` from `native_octilinear_par.cpp`.
3. **Wave 3 Perf Wins (`~3–5 days`):**
   - Add OBB SMD pad check to `spatial_clearance_kernel.cpp`, then wire into Stage 5A/4.5/5B/1; pair `coupled_diff_pair_astar.cpp` with a C++ `_BackboneCollisionChecker` to shrink Kintex-7 Stage 1.5 (`40.4 s → ~8 s`).
4. **Complete Length-Matching Closure & Multi-Gen Kintex-7 RL:**
   - Freeze `cpp_lm`-matched byte-lane nets in `pipeline_v2.py:5376` (`Stage 4.5A` currently shrinks `ΔWL = -6.41 mm`).
   - Run multi-generation Kintex-7 `0201` RL via `.\.venv\Scripts\python.exe benchmarks\run_rl_4layer_kintex7.py --workers 5` resuming from `benchmarks/rl_4layer_kintex7/stage0_coupled_diff_flyby.kicad_pcb`.
