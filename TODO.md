# XP DDR Router — Prioritized Continuation Roadmap (`TODO.md`)

Actionable checklist for continuing development cleanly on a new workstation (Windows ARM64, Windows x86-64, or Linux). Every item maps directly to verified codebase locations, checkpoints, and patches in this repository.

---

## P0 — 4-Layer `PASS_JEDEC_1066` / `UG933` Length Matching & Multi-Gen Kintex-7 RL

- [ ] **Close remaining `SK2 <= 1.65 mm` and `ACC-CK <= 20.0 mm` on 4-layer `JLC04161H-3313` (`0201`):**
  - Targets: **`36/36`** byte-lane nets (Zynq-7020) and **`72/72`** (Kintex-7) within `SK2 <= 1.65 mm` (`UG933 ±10 ps`), and **`48/48`** (Zynq-7020) / **`104/104`** (Kintex-7) within `ACC-CK <= 20.0 mm` (`JEDEC 1T ±125 ps`), while preserving `SK1 <= 0.25 mm`, `Δvias == 0`, `Diff±10% >= 90%`, `SE±10% >= 90%`, `0/0` dual KiCad 10 DRC, and `overshoot <= 6.35 mm`.
  - **Fix `Stage 4.5A` tauten unfreeze regression** at `src/ddr_router/xp/pipeline_v2.py` (~line `5376`): freeze `cpp_lm`-matched byte-lane nets inside `vmax - 0.50` so `Stage 4.5A` stops shrinking `ΔWL = -6.41 mm` after the C++17 atomic trapezoid pass.
  - **Fix `DDR_A11@U2` single-net wrap (`+35.91 mm`) & `B1..B3` byte-lane spread** (`B1: 6.12 mm`, `B2: 7.21 mm`, `B3: 7.41 mm` on `mid38x44`):
    - Test `open_r2 = 6` alongside `4` to open cleaner serpentine headroom without DRC conflicts.
    - Add a targeted Pass-2 midpoint centering / `ACC` outlier round on `DDR_A11@U2`, `DDR_A12@U3`, `DDR_BA2@U3` and remaining `B1..B3` shorts while keeping anti-ping-pong (`deficit_delta >= 40`) and ceiling-creep guards active.
  - **Verify `2` remaining pytest failures** (`45x43 t_topology` and `zynq7020_full_71_net_native_route` out of `70` tests run in the LM suite).
- [ ] **Run multi-gen parallel Kintex-7 `XC7K325T` + 4× DDR3L `0201` RL:**
  - Resume from `benchmarks/rl_4layer_kintex7/stage0_coupled_diff_flyby.kicad_pcb` (`69.7 × 70.5 mm = 4,913.85 mm²`, `9/9` coupled diff `Δv = 0`, `Diff±10% = 97.31%`).
  - Command: `.\.venv\Scripts\python.exe benchmarks\run_rl_4layer_kintex7.py --workers 5`
  - Gates: BOTH `fly_by` and `t_topology`, `board_area < 6,400 mm²`, `35/35` `R_0201_0603Metric`, `9/9` coupled diff `Δv = 0`, `0/0` dual DRC (`223/223` paths), `overshoot <= 6.35 mm`, `SE±10% >= 85%`, `Diff±10% >= 88%`.
- [ ] **Finish widened-sigma Zynq-7020 `0201` RL refinement (`< 1,849 mm²`):**
  - Build on `examples/compact_zynq7020/zynq7020_rl_min_area_routed_{flyby,t_topology}.kicad_pcb` (`35.3 × 42.4 mm = 1,496.72 mm²`) and `zynq7020_rl_lm_pareto_37x44_flyby.kicad_pcb` (`36.9 × 44.0 mm = 1,623.60 mm²`) to jointly hit `< 1,849 mm²` **and** full `PASS_JEDEC_1066` closure.
- [ ] **Re-render final visual verification sheets:**
  - Re-run `benchmarks/render_rl_4layer_progress_series.py` to update both `1:1` same-scale chronological progress series (`Zynq-7020` and `Kintex-7`) and both `CK/DQS` diff + `SK1–SK4` skew audit PNGs showing green `[PASS]` bars.

---

## P0 / P1 — Merge `2.8–3.9×` Performance Optimization Prototypes

See [docs/PERFORMANCE_OPTIMIZATION_REPORT.md](docs/PERFORMANCE_OPTIMIZATION_REPORT.md) for exact Amdahl's Law math, cache footprints, and safety gates.

- [ ] **Wave 1 — Zero-Risk Python & Compiler Wins (`~0.5 day`, immediate `1.3–1.8×` RL gen):**
  - Apply `docs/perf_patches/parallelism_drc_em_pool.patch` (`git apply --check` first) across `post_optimize.py`, `quality_metrics.py`, `em_solver.py`, and `ppo_cem_trainer.py` (concurrent isolated dual-DRC, parallel `EmFieldLut._load_or_build()`, persistent `ProcessPoolExecutor`, dynamic straggler boost).
  - Deduplicate redundant `kicad-cli` calls in `src/ddr_router/xp/pipeline_v2.py` (`lines 5724–5731`, `6258–6265`: `3 → 2` calls) and `src/ddr_router/rl_planner/env_4layer.py` (`lines 1109`, `1163`: `4 → 2` calls).
  - Enable MSVC flags `/O2 /Oi /Ot /Ob3 /fp:fast /GL` + `/link /LTCG` in `src/ddr_router/xp/native_router.py`.
- [ ] **Wave 2 — Native C++17 Core + SIMD + Portfolio Racing (`~2–3 days`, `~4×` Stage 3/4):**
  - Port `corridor_penalty_for`, `improve_neighborhood`, and `net_has_flyby_backtap_or_wrap` into `benchmarks/perf_prototypes/native_octilinear_opt.cpp` (`Opt-V2`: `8 B CellHot` + `8 B AStarHot`, `1.54–1.67×`, `-29–36%` RSS) and merge over `src/ddr_router/xp/native_octilinear.cpp`.
  - Apply `docs/perf_patches/simd_neon_integration.patch` / integrate `benchmarks/perf_prototypes/xp_simd.hpp` (`XpBitmaskDialPQ` with `_CountTrailingZeros64`, branchless 8-dir neighbor eval).
  - Port `--portfolio K` shared immutable `BaseCell (8 B)` multi-seed racing with `std::atomic<bool> solved` from `benchmarks/perf_prototypes/native_octilinear_par.cpp` (`2.05–3.25×`, `-33–35%` RAM, zero convergence risk) and wire to `compute_straggler_threads()`.
- [ ] **Wave 3 — C++17 `ctypes` Geometry & Stage 1.5 Offloads (`~3–5 days`):**
  - Add oriented bounding-box (OBB) SMD pad check to `benchmarks/perf_prototypes/spatial_clearance_kernel.cpp` (`88.5% → 100%` parity), then wire into Stage 5A (`31.6–58.6×`), Stage 4.5, Stage 5B (`78.6 s` un-capped Zynq), and Stage 1 (`shapely.distance`).
  - Build a C++ `_BackboneCollisionChecker` companion for `benchmarks/perf_prototypes/coupled_diff_pair_astar.cpp` (`22.5 Mexp/s` synth) to shrink Kintex-7 Stage 1.5 (`40.4 s → ~8.1 s`).
  - Optionally wire `benchmarks/perf_prototypes/sexp_fast_kernel.cpp` (`123–196×` tokenize; `-0.51–0.82 s`/read) and `benchmarks/perf_prototypes/xp_em_sor_kernel.cpp` (`NEON_split` `58.8×` vs NumPy, `~11.7×` vs `splu` for cold sweeps only; avoid `vld2q_f32`; keep `float64` `splu` for final signoff).
- [ ] **Cross-Platform Portability (Windows x86-64 / ARM64 / Linux):**
  - Generalize `src/ddr_router/xp/native_router.py` compiler discovery beyond `vcvarsarm64.bat` to support MSVC x64 (`vcvars64.bat`), `clang++` / `clang-cl`, and `g++` (`-O3 -std=c++17`).
  - Verify `xp_simd.hpp` `#elif defined(__AVX2__)` and portable scalar fallback paths compile and pass parity tests if the new workstation is x86-64.

---

## P2 — 6L / 8L Multi-Stackup RL Training, Tightening & Packaging

- [ ] **Train multi-stackup RL policies on the 26-board database (`benchmarks/rl_testcase_db/` / `examples/rl_testcases/` if exported):**
  - Train unified contextual policies across `JLC06161H-3313` (6L), `JLC08161H-3313` (8L), and `JLC02161H-2L` (2L bus-to-bus).
  - Evaluate the **6-layer `PASS_STRICT_UG933_UG586` area-vs-skew Pareto front** (inner stripline routing `In2.Cu` / `In3.Cu` frees outer-layer accordion area).
- [ ] **Tighten Kintex-7 `DQS0..2` pad-entry symmetry:**
  - Reduce `BYTE0_DQS` (`0.450 mm`), `BYTE1_DQS` (`0.298 mm`), and `BYTE2_DQS` (`0.450 mm`) intra-pair pad-entry skew in `stage0_coupled_diff_flyby_meta.json` to **`<= 0.25 mm`**.
- [ ] **Packaging & Repository Hygiene:**
  - Package `ddr-router` CLI and a KiCad 10 action plugin wrapper for interactive PCB routing/evaluation inside `pcbnew`.
  - Keep the read-only external reference baseline directory strictly excluded from git commits and PRs; keep `0` stray `.kicad_prl`/`.lck` files in the repo.
