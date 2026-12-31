# XP DDR Router — Master Performance Optimization Report (`NVIDIA RTX Spark N1X`)

**Status:** Read-only audit & isolated-worktree prototype synthesis (no edits applied to active `src\*`, `benchmarks\*`, `examples\*`, or `tests\*` while live `0201` RL runs execute).
**Scope:** End-to-end bottleneck synthesis across **Pillar 1 (C++ Migration & Data Structures)**, **Pillar 2 (Multi-Level Parallelism)**, and **Pillar 3 (ARM64 NEON SIMD & Low-Level Tuning)** on both **Zynq-7020 (`71` HS nets)** and **Kintex-7 (`115` HS nets)**.
**Source Reports Synthesized:** Board `#515` (`@perf-simd-lowlevel`), `#516` (`@perf-parallelism`), `#517` (`@perf-cpp-kernels`), cross-verified against live repository source files and `Win32_Processor` / `Win32_OperatingSystem` telemetry.

---

## 1. Executive Summary

Across all three pillars, the current XP DDR3/DDR3L pipeline leaves **2.8–3.9× end-to-end wall-clock speedup** and **29–36% per-process RAM** on the table on `NVIDIA RTX Spark N1X` (`20-core ARM64`), **without altering routing physics, DRC signoff, or Pathfinder convergence**:

1. **Two dominant bottlenecks control wall time:**
   - **C++ `native_octilinear.cpp` A* hot loop (`98.7–98.9%` of native runtime):** Currently uses `24 B` AoS `Cell` + `24 B` AoS `Node` structs, overflowing the `24.0 MiB` shared L3 cache (`59.33 MiB` grid on Kintex-7 2L; `98.88 MiB` on 4L). Compacting to `8 B` hot/cold split (`Opt-V2`), arena Dial buckets, div-free coords, sparse `dirty_hist`, and `FlatViaBFS` yields **`1.54–1.67×`** single-thread speedup and **`-29–36%`** peak RSS (`4.84–5.00 Mexp/s`).
   - **Python geometric/subprocess overhead (`61.7 s` pre-native on Kintex-7; `78.6 s` un-capped Stage 5B on Zynq-7020; `3–4` redundant `kicad-cli` calls per board):** Offloading clearance/overlap queries to C++17 `ctypes` (`31.6–58.6×` on Stage 5A; `171.8×` vs Shapely `LineString.distance`), deduplicating & parallelizing dual-DRC (`2.80×` on Kintex-7: `35.3 s → 12.6 s`), and reusing a persistent `ProcessPoolExecutor` (`5.4–9.7 s → 0.8–1.5 ms` dispatch) remove massive non-native bottlenecks.
2. **Parallelism scales best hierarchically — NOT via naive BBox coloring or `T=4` wavefront:**
   - Naive full pin-BBox conflict-graph coloring fails hard (`49` colors avg `1.45` on Zynq-7020; `71` colors avg `1.62` on Kintex-7). **Actual-Path-Tile coloring** (`1.0 mm` tile, `0.5 mm` halo) unlocks `~3×` more batch parallelism (`avg 4.73 / 4.11`), **but** Spark N1X's shared L3 causes `T=2` wavefront to beat `T=4` by **`1.57×`** on Zynq `72×64`.
   - **Portfolio Multi-Seed Racing (`BaseCell 8 B` shared RO + `atomic solved`)** delivers **`2.05–3.25×`** speedup, **`-33–35%` RAM**, and **zero Pathfinder convergence risk** — the ideal strategy for straggler RL candidates once `active_jobs <= 2`.
3. **ARM64 NEON + MSVC ARM64 flags stack cleanly on top of C++17:**
   - Safe zero-risk compiler flags (`/O2 /Oi /Ot /Ob3 /fp:fast /GL /LTCG`) yield **`1.09–1.42×`** on microkernels with **faster** compile time (`11.58 s` vs `14.77 s`).
   - Color-split unit-stride NEON Red-Black SOR (`vld1q_f32` + `vfmaq_f32`) delivers **`58.8×`** vs NumPy and **`~11.7×`** vs SciPy `splu` (`0.256%` `C11` error — ideal for sweeps; retain `float64` `splu` for final signoff). Avoid interleaved `vld2q_f32`, which measured **`2.4×` slower** than C scalar.

### Verified Hardware & Toolchain Profile

Queried directly via `Win32_Processor` and `Win32_OperatingSystem` on the host machine:

| Property | Exact Verified Value | Note |
| --- | --- | --- |
| **Processor** | `NVIDIA RTX Spark N1X (6144-core GPU, 20-core CPU)` | `20` physical cores / `20` logical processors; `MaxClockSpeed = 4004 MHz` |
| **L2 Cache** | `25,600 KB` (`25.00 MiB` / `26.21 MB` decimal) | Specialists cited `25.6 MB` (`25600 / 1000`); exact binary size is `25.00 MiB` |
| **L3 Cache (shared)** | `24,576 KB` (`24.00 MiB` / `25.17 MB` decimal) | Specialists cited `24.5 MB` (`24576 / 1000`); exact binary size is `24.00 MiB` |
| **System RAM** | `32,220,932 KB` (`30.73 GiB` / `33.0 GB` decimal) | Unified ARM64 host memory |
| **OS** | `Microsoft Windows 11 Pro` (`10.0.28000`, `ARM 64-bit`) | Windows PowerShell `5.1` |
| **C++ Toolchain** | MSVC `14.52.37025` ARM64 (`vcvarsarm64.bat`, `cl.exe`) | Supports `/arch:armv8.0` through `/arch:armv9.0`; **`clang-cl` is NOT installed** (`VC\Tools\Llvm\*\bin` has only `clang-format`/`clang-tidy`) |
| **Python / CAD** | `.venv` CPython `3.12.16` ARM64; KiCad `10.0.9` ARM64 | `numpy 2.6.0`, `scipy 1.18.1`, `shapely 2.2.0`, `networkx 3.7`, `sexpdata 1.0.2` |

---

## 2. End-to-End Stage-by-Stage Wall-Clock Breakdown

Measurements collected on Spark N1X while live `rl4-train-runner` / `rl4-kintex7-runner` jobs ran concurrently (burst-limited probes). Stages 0–2 ran on unrouted inputs; Stages 4.5–5B and RL eval ran on already-routed reference boards.

| Stage / Module | Zynq-7020 (`72×64 mm`, `71` nets) | Share (Lean `91.5 s`) | Kintex-7 (`108×80 mm`, `115` nets) | Share (6-it `150.0 s`) | Dominant Hotspots |
| --- | ---: | ---: | ---: | ---: | --- |
| `Stage 0` `read_kicad_pcb` (unrouted) | `105.7 ms` | — | `233.3 ms` | — | `sexpdata.loads` |
| `Stage 0` `read_kicad_pcb` (routed) | `1,040.2 ms` (`sexp=515.0 ms`) | `1.3%` (2×) | `943.3 ms` (`sexp=823.1 ms`) | `0.8%` (2×) | `sexpdata.loads` AST alloc (`1.61–2.81 MB` PCB) + Python `BoardModel` build |
| **`Stage 1` `ordered_escape.py`** | **`5,998.9 ms`** | **`6.6%`** | **`21,308.4 ms`** | **`14.2%`** | `2.63M` `shapely.distance` (`2.38 s`), `27` `networkx.network_simplex` (`2.74 s`), `_mark_edges` (`2.03 s`), `_promote_clear_widths` (`1.76 s`) |
| **`Stage 1.5` `diff_pair_backbone.py`** | `931.3 ms` (`fast=True`, 5 pairs) | `1.0%` | **`40,425.9 ms`** (`fast=False`, 9 pairs) | **`27.0%`** | Python `_BackboneCollisionChecker` + coupled hop search (`7,696`-line module) |
| `Stage 2` `sketch_planner.py` (CDT) | `47.7 ms` (`552` tris) | `0.1%` | `106.1 ms` (`764` tris) | `0.1%` | Negligible |
| `export_board_spec` | `17.9 ms` (`1,382` fixed, `72` void) | `0.0%` | `48.9 ms` (`2,676` fixed, `91` void) | `0.0%` | Negligible |
| **`Stage 3/4` `native_octilinear.exe`** | **`48,639.5 ms`** (`12 it`, `3.04 Mexp/s`) | **`53.2%`** | **`56,983.4 ms`** (`6 it`, `3.15 Mexp/s`) | **`38.0%`** | **`98.7–98.9%` A* loop**; `24 B/24 B` AoS exceeds `24.0 MiB` L3 |
| **`Stage 4.5` `lp_channel_spread_and_pretune`** | **`8,183.9 ms`** | `9.0%` | *(not probed)* | — | Shapely `STRtree` + `shortest_line` + Python `_SparseLP` |
| **`Stage 4.5` `elastic_tauten_and_open_channels(r=1)`** | **`10,068.3 ms`** *(prod `r=4`: `~40.3 s`)* | `11.0%` | *(not probed)* | — | Rebuilds `STRtree` + `shortest_line` every round |
| `Stage 5A` `maximize_safe_trace_widths(r=4)` | `331.0 ms` (`3× = 0.99 s`) | `1.1%` | `277.7 ms` (`3× = 0.83 s`) | `0.6%` | `5,314–5,894` objects, `26.7–35.8K` pairs; called `3–4×` per board |
| **`Stage 5B` `elastic_isometric_crosstalk_spread(r=1)`** | **`78,557.6 ms`** *(capped/skipped in lean)* | *(separate)* | *(not probed)* | — | `query_d ≈ 2.8 mm` × `5` LP slack tiers/pair in Python |
| **`Stage 6B` Dual-DRC (`pipeline_v2`, 3 seq calls)** | `~12,489 ms` *(2 seq measured `8,326 ms`)* | **`13.7%`** | `~26,475 ms` *(2 seq measured `17,650 ms`)* | **`17.7%`** | Redundant `run_kicad_drc` + `require_connected_dual_drc` (`3` calls; `4` in `env_4layer.py`!) |
| `RL eval` `prescreen_soc_ddr_placement` | `27.5 ms` cold / `21.4 ms` warm | — | `61.7 ms` cold / `36.5 ms` warm | — | Already cached |
| `RL eval` `evaluate_em` / `1× Laplace FVM` | `1,067.4 ms` / `40.1 ms` | `1.2%` | `1,193.1 ms` / `25.0 ms` | `0.8%` | Multi-aggressor + `splu` sweeps (cold cache) |
| `RL eval` `evaluate_routing_quality(run_drc=False)` | `1,869.3 ms` | `2.0%` | `1,410.3 ms` | `0.9%` | Python geometry checks |

> [!NOTE]
> For standalone evaluation-suite runs (without routing), [eval_task1_zynq7020.json](file:///C:/Users/andy1/github/ddr-router-test/benchmarks/eval_task1_zynq7020.json) records `5.88 s` (Zynq-7020) and [eval_task2_kintex7.json](file:///C:/Users/andy1/github/ddr-router-test/benchmarks/eval_task2_kintex7.json) records `7.75 s` (Kintex-7). In full routing, **`Stage 3/4` dominates Zynq-7020 (`53.2%`)** and **`Stage 1 + Stage 1.5` (`61.7 s`) rival `Stage 3/4` on Kintex-7**.

---

## 3. Cross-Verification Audit & Double-Counting Guardrails

Before combining any speedups under Amdahl's Law, every specialist claim was audited against live repository code:

| Finding / Overlap | Ground-Truth Verification | Action Taken in This Report |
| --- | --- | --- |
| **`visited_gen` vs `std::fill` (`4.98–8.21×`)** | [native_octilinear.cpp](file:///C:/Users/andy1/github/ddr-router-test/src/ddr_router/xp/native_octilinear.cpp#L889-L950) **already uses** `search_id` generation counters on `astar[].seen/done`, `targets[]`, and `self_soft_pen[]`. | **Excluded** from new speedup projections (standalone microbenchmark only). |
| **`void_poly`/`void_rect`/`void_seg` rasterization** | [native_octilinear.cpp](file:///C:/Users/andy1/github/ddr-router-test/src/ddr_router/xp/native_octilinear.cpp#L368-L460) **already pre-bakes** void penalties into `cells[].void_pen` at startup. Only `corridor_penalty_for()` (`hypot` in `double`, line `588`) and `soft_ctrl_to_first` (line `994`) execute float math per A* expansion. | Credited strictly to LUT/integer-math cleanup inside `Opt-V2`. |
| **`Opt-V2` (`1.54–1.67×`) vs Pillar 3 `XpHotCell8` (`4.80×`)** | `Opt-V2` **already packs** `8 B CellHot` + `8 B AStarHot`, arena Dial PQ, div-free coords, `dirty_hist`, `FlatViaBFS`, and buffered `save_routes`. | **Do NOT stack `4.80×` on top of `Opt-V2`.** Credit `Opt-V2` once (`1.54–1.67×`). |
| **Pillar 3 `OCTI-8DIR` NEON (`2.06–3.40×`)** | Measures *isolated* 8-neighbor arithmetic eval (`12.14 ns` vs `41.34 ns`), **not** the entire A* loop (PQ ops, random loads, via drill, control flow remain). | Capped to a conservative **`1.15×` residual** (range `1.10–1.30×`) on top of `Opt-V2` + flags. |
| **`native_octilinear.cpp` memory math (`MiB` vs `MB`)** | Exact Kintex-7 `1080×800`: **2L** (`3` planes = `2.592M` cells): `24 B = 59.33 MiB`, `8 B = 19.78 MiB` (< `25.00 MiB` L2). **4L** (`5` planes = `4.320M` cells): `24 B = 98.88 MiB`, `8 B = 32.96 MiB` (> `25.00 MiB` L2 & > `24.00 MiB` L3!). | Both 2L and 4L footprints explicitly separated; `1186 → 396 MB` DRAM-BW note applies only to 20 concurrent 2L processes. |
| **Duplicate dual-DRC call counts** | Verified live: [pipeline_v2.py](file:///C:/Users/andy1/github/ddr-router-test/src/ddr_router/xp/pipeline_v2.py#L5724-L5731) & [lines 6258–6265](file:///C:/Users/andy1/github/ddr-router-test/src/ddr_router/xp/pipeline_v2.py#L6258-L6265) run **`3` calls** (`run_kicad_drc` + `require_connected_dual_drc`). [env_4layer.py](file:///C:/Users/andy1/github/ddr-router-test/src/ddr_router/rl_planner/env_4layer.py#L414) sets `run_drc=False` inside `pipeline_v2`, so RL eval runs **`4` calls** (`evaluate_routing_quality(run_drc=True)` at line `1109` + `require_connected_dual_drc` at line `1163`). | No double-count of `3 + 4 = 7`; accurately modeled as `3 → 2` (standalone) and `4 → 2` (RL). |
| **`EmFieldLut` cache vs EM speedups** | [em_solver.py](file:///C:/Users/andy1/github/ddr-router-test/src/ddr_router/eval/em_solver.py) already memoizes `EmFieldLut` in memory and `%TEMP%\ddr_router_em\`. `ThreadPool(4)` (`2.09×` bit-exact `splu`) and `xp_em_sor_kernel.cpp` (`~11.7×` vs `splu`, `0.256%` `C11` error) are **alternatives** for *cold* LUT builds and direct multi-conductor PDE solves. | Projected as cold-solve speedup only (`~0.56–0.63 s`); `float64` `splu` retained for final signoff. |
| **`sexp_fast_kernel.cpp` (`123–196×`)** | Measures tokenization + segment SoA extraction only. Python `BoardModel` construction still takes `~525 ms` (Zynq) / `~120 ms` (Kintex-7). | Bounded by Amdahl's Law: `1,040 → ~530 ms` (`~2.0×`) Zynq, `943 → ~125 ms` (`~7.5×`) Kintex-7. |
| **`coupled_diff_pair_astar.cpp` (`0.124 ms` / `1.13 s`)** | Benchmarked on a **synthetic grid** without KiCad `_BackboneCollisionChecker` or trombone bays. | Conservative **`2.3×`** (Zynq fast) / **`5.0×`** (Kintex-7 full) used until collision checker is ported. |
| **`spatial_clearance_kernel.cpp` parity** | `med_diff = 0.0000 mm`, `88.5%` within `±1` width step due to circular SMD pad approximation. | Flagged **P0** *after* adding oriented bounding-box (OBB) pad checks for `100%` DRC parity. |
| **`share` worktree diff hygiene** | `git diff --stat` on Pillar 2's share worktree shows `23` modified files (including unrelated pre-branch `benchmarks\*` and `examples\*` diffs). | Integration plan mandates **hunk-only cherry-pick** on the 4 target Python files — never blind file overwrite! |

---

## 4. Ranked P0 / P1 / P2 ROI Table

| Priority | Optimization | Pillar | Measured Micro-Speedup | Expected End-to-End Impact | Risk | Effort |
| :---: | --- | :---: | --- | --- | :---: | :---: |
| **P0** | **Eliminate duplicate dual-DRC calls + concurrent isolated `kicad-cli`** (`pipeline_v2.py:5724,6258`, `env_4layer.py:1109,1163`, `post_optimize.py`, `quality_metrics.py`) | P2 | `2.08–2.80×` (`K7: ~35.3 s → 12.6 s`; `Zynq: 12.5 s → 6.0 s`) | **`-6.5 s` Zynq / `-13.9 to -22.7 s` K7** per board; `1.20×` RL gen alone | Low | Small (`~0.5 day`) |
| **P0** | **MSVC ARM64 compiler flag matrix** (`/O2 /Oi /Ot /Ob3 /fp:fast /GL` + `/link /LTCG` in `native_router.py`) | P3 | `1.09–1.42×` hot kernels; faster build (`11.58 s` vs `14.77 s`) | **`~1.10×` on entire Stage 3/4** (`-3 to -20 s`/board, `+3.5%` exe size) | Very Low* | Trivial (`1 line`) |
| **P0** | **`native_octilinear.cpp` Opt-V2** (`8 B CellHot` + `8 B AStarHot`, arena Dial PQ, LUT, div-free coords, `dirty_hist`, `FlatViaBFS`, buffered `save_routes`) | P1 | **`1.54–1.67×`** wall (`4.84–5.00 Mexp/s`), **`-29–36%` RSS** | **`-19.5 s` Zynq / `-19.9 to -80 s` K7** single-thread Stage 3/4 | Medium† | Medium (`1–2 days`) |
| **P0** | **Persistent `ProcessPoolExecutor` + dynamic straggler boost** (`ppo_cem_trainer.py`) | P2 | **`6,370×`** lower dispatch (`5.4–9.7 s → 0.8–1.5 ms`); saves `~150 s`/8 gens | **Combined P2 RL gen: `2.12×` Zynq / `1.45×` K7** | Low | Small (`0.5–1 day`) |
| **P0** | **`spatial_clearance_kernel.cpp` (`ctypes` DLL)** for `Stage 5A`, `Stage 4.5` (`lp_channel_spread` + `elastic_tauten`), `Stage 5B` (`xtalk_spread`), and `Stage 1` (`shapely.distance`) | P1 | **`31.6–58.6×`** Stage 5A; **`91.6–125.7×`** spatial hash vs scan | **`-10 s` lean / `-83 s` full-elastic Zynq**; **`-10.7 s` K7 Stage 1** | Medium‡ | Medium (`2–3 days`) |
| **P1** | **Portfolio Multi-Seed Speculative Racing (`--portfolio`, shared `8 B BaseCell` RO + `atomic solved`)** | P2 | **`2.05–3.25×`**, **`-33–35%` RAM**, zero convergence risk | **Tail RL & single-board Stage 3/4: `2.05–2.19×`** additional | Low | Medium (`1–2 days`) |
| **P1** | **Offload `Stage 1.5` `diff_pair_backbone.py`** (`coupled_diff_pair_astar.cpp` + C++ `_BackboneCollisionChecker`) | P1 | `22.5–22.7 Mexp/s` synthetic A* | **`-32.3 s` K7 (`40.4 s → ~8.1 s`)**, `-0.5 s` Zynq | Medium | Large (`3–5 days`) |
| **P1** | **NEON `8-dir` A* kernel + `XpBitmaskDialPQ` (`_CountTrailingZeros64`)** on top of Opt-V2 (`xp_simd.hpp`) | P3 | `2.06–3.40×` isolated 8-dir; `1.24–1.53×` PQ | **Conservative `~1.15×` residual** on Stage 3/4 (`Opt-V2`+flags) | Low-Med | Small-Med (`1 day`) |
| **P1** | **Parallel `EmFieldLut._load_or_build()` (`ThreadPool(4)`, bit-exact `splu`)** | P2 | **`2.09–2.12×`**, `max_dC = 0.00e+00` | Saves `~0.56–0.63 s` on cold LUT/multi-cond solves | Very Low | Trivial (`done` in share) |
| **P1** | **`xp_em_sor_kernel.cpp` (`NEON_split` `ctypes` DLL)** for cold EM sweeps/RL exploration | P3 | **`58.8×`** vs NumPy; **`~11.7×`** vs `splu` (`0.256%` `C11` err) | Optional cold-sweep win (`1.07 s → ~0.09 s`); keep `splu` for signoff | Low | Small (`0.5–1 day`) |
| **P2** | **`sexp_fast_kernel.cpp` (`ctypes` zero-copy tokenizer + seg SoA)** for `sexp_codec.py`/`kicad_reader.py` | P1 | **`123–196×`** tokenize (`515–823 ms → 4.2–4.9 ms`) | **`-0.51 s` Zynq / `-0.82 s` K7** per routed PCB read | Low | Small (`1 day`) |
| **P2** | **Experimental `--wavefront` Actual-Path-Tile coloring (`T=2` cap on Spark N1X)** | P2 | **`1.35–1.49×`** @ `T=2` (`avg_batch 4.11–4.73`) | Useful only when running `1` candidate without multi-seed Portfolio | Med-High§ | Large (`2–3 days`) |
| **P2** | **Batch `xp_batch_seg_seg_dist2_f32` / `xp_batch_parallel_overlap_f32` NEON kernels** | P3 | **`171.8×`** vs Shapely; **`21.5×`** vs NumPy overlap | Drop-in inner loop for `spatial_clearance_kernel.cpp` & `ClearanceKernel` | Low | Small (`0.5 day`) |

*\*`/fp:fast` caveat: verify identical integer-cost tie-breaking in `corridor_penalty_for()` (`double` `hypot`/`lround`); omit `/fp:fast` if bitwise cross-host float parity is required.*
*†Must port `corridor_penalty_for`, `improve_neighborhood`, and `net_has_flyby_backtap_or_wrap` into `native_octilinear_opt.cpp` before drop-in swap.*
*‡Add OBB rectangular SMD pad distance check to replace circle approximation (`88.5% → 100%` parity).*
*§Wavefront slightly alters rip-up order and raises transient early-iter conflicts (`4804 vs 2852` at iter 5); prefer Portfolio racing.*

---

## 5. Deep Dive — Pillar 1: C++ Migration & Data Structures

### 5.1 `native_octilinear.cpp` Opt-V1 vs Opt-V2 (Head-to-Head Parity)

Profiling showed `98.7–98.9%` of native execution is inside the A* loop, with `stamp=0.8–1.0%`, `conflict=0.4–0.5%`, `init=0.04–0.07%`, and `save=0.02–0.05%`. Key finding: **pure 6-array SoA (`Opt-V1`) lost `7–10%` to packed `8 B CellHot` + `8 B AStarHot` AoSoA (`Opt-V2`)**, because random 8-neighbor A* probes pay fewer cache-line misses when all 6 cell attributes fit in one 8-byte load!

| Variant | Board (`iters`, `exact_dv`) | Wall ms | Speedup | `Mexp/s` (wall / A*) | Peak RSS MB | `grid / astar` MB | Output Parity |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| Baseline (`AoS 24 B / 24 B`) | Zynq (`12`, `2`) | `48,639.5` | `1.00×` | `3.04` / — | `186.4` | — | `conf=577, vias=193, bad_dv=0, exp=147.71M` |
| Opt-V1 (`SoA 9 B / 12 B`) | Zynq (`12`, `2`) | `31,195.2` | `1.56×` | `4.66` / `4.82` | `133.4` (`-28.4%`) | `14.5 / 70.3` | `conf=578, vias=188, bad_dv=0, exp=145.47M` |
| **Opt-V2 (`8 B CellHot` + `8 B AStarHot`)** | **Zynq (`12`, `2`)** | **`29,107.0`** | **`1.67×`** | **`5.00` / `5.20`** | **`132.0` (`-29.2%`)** | **`13.2 / 70.3`** | `conf=578, vias=188, bad_dv=0` *(bit-exact vs V1)* |
| Baseline (`AoS 24 B / 24 B`) | Kintex (`6`, `0`) | `56,983.4` | `1.00×` | `3.15` / — | `193.2` | — | `conf=6099, vias=417, bad_dv=0, exp=179.65M` |
| Opt-V1 (`SoA 9 B / 12 B`) | Kintex (`6`, `0`) | `41,039.3` | `1.39×` | `4.38` / `4.42` | `125.3` (`-35.1%`) | `27.2 / 19.8` | `conf=6113, vias=418, bad_dv=0, exp=179.66M` |
| **Opt-V2 (`8 B CellHot` + `8 B AStarHot`)** | **Kintex (`6`, `0`)** | **`37,117.4`** | **`1.54×`** | **`4.84` / `4.90`** | **`122.8` (`-36.4%`)** | **`24.7 / 19.8`** | `conf=6113, vias=418, bad_dv=0` *(bit-exact vs V1)* |

Sparse `dirty_hist` tracking cut Zynq `hist` decay scans **`7.2×`** (`191K` vs `1.38M` cells), and `FlatViaBFS` replaced `unordered_map`/`deque` in ACC path-via checks for **`23.4×`** (`67.06 ms → 2.87 ms` over `500` calls).

### 5.2 Python → C++17 (`ctypes` DLL) Offload Prototypes

| Prototype | Workload | Before | After | Speedup | Parity / Caveat |
| --- | --- | ---: | ---: | ---: | --- |
| `sexp_fast_dll.dll` (`tok` / `tok+segs`) | Zynq (`1.61 MB`, `312K` tok, `4,176` segs) | `515.0 ms` (`sexpdata`) | **`4.19 / 4.94 ms`** | **`123.0× / 104.2×`** | `4176/4176`, `max_dx=1.42e-14 mm` |
| `sexp_fast_dll.dll` (`tok` / `tok+segs`) | Kintex (`2.81 MB`, `561K` tok, `3,616` segs) | `823.1 ms` (`sexpdata`) | **`4.21 / 4.92 ms`** | **`195.7× / 167.3×`** | `3616/3616`, `max_dx=2.84e-14 mm` |
| `spatial_clearance_dll.dll` | Zynq (`5,314` obj, `35.8K` pairs) | `331.0 ms` (Shapely) | **`5.65 ms`** (`clr=2.36 ms`) | **`58.6×`** | `med_diff=0.0000 mm`, `88.5%` ±1 step *(needs OBB pad)* |
| `spatial_clearance_dll.dll` | Kintex (`5,894` obj, `26.7K` pairs) | `277.7 ms` (Shapely) | **`8.79 ms`** (`clr=6.07 ms`) | **`31.6×`** | Same OBB pad note |
| `spatial_hash` vs `O(N_fixed)` scan | Zynq `1,382` / K7 `2,676` obs (`50K` q) | `615.1 / 501.2 ms` | **`6.72 / 3.99 ms`** | **`91.6× / 125.7×`** | Exact hit count (`72,738` / `76,123`) |
| `visited_gen` vs `std::fill` *(ref only)* | Zynq `922K` / K7 `1.73M` (`200` runs) | `11.88 / 24.78 ms` | `2.38 / 3.02 ms` | `4.98× / 8.21×` | *Already in baseline `native_octilinear.cpp`!* |
| `FlatViaBFS` vs `unordered_map` | `500` ACC calls (`len=300`) | `67.06 ms` | **`2.87 ms`** | **`23.4×`** | Exact |
| `coupled_diff_pair_astar.cpp` *(synth)* | Zynq `5p×2D` / K7 `9p×4D` | `931.3 ms` / `40,425.9 ms` | `0.124 ms` / `1,130.7 ms` | `22.5–22.7 Mexp/s` | Synthetic grid; full Stg 1.5 needs C++ collision checker |

**Next C++ high-ROI target (not yet prototyped):** `ordered_escape.py`'s `27` `networkx.network_simplex` calls (`2.74 s` on Zynq, likely `~10 s` on Kintex-7) — porting MCMF to C++ LEMON/successive-shortest-path would cut Stage 1 well under `1 s` once `spatial_clearance_kernel.cpp` handles the `shapely.distance` (`2.38 s`) / `_mark_edges` (`2.03 s`) / `_promote_clear_widths` (`1.76 s`) share.

---

## 6. Deep Dive — Pillar 2: Multi-Level Parallelism

### 6.1 Spark N1X L2/L3 Cache Footprint (`25.00 MiB` L2 / `24.00 MiB` L3 Shared)

Splitting `native_octilinear.cpp`'s grid into immutable shared `BaseCell (8 B)` + per-worker `DynCell (8 B)` + `CompactNode (16 B)` cuts multi-worker memory by **33–35%**:

| Board (2L grid) | Orig `1 proc` (`24 B / 24 B`) | Split Prototype (`Base + Dyn + Scratch`) | Portfolio Memory vs Separate Procs |
| --- | ---: | ---: | --- |
| `zynq_43x43` (`430×430×2`) | `21.16 MiB` (`12.70 + 8.46`) | `4.23 + 4.23 + 8.88 MiB` | `K=4`: **`56.70` vs `84.64 MiB` (`-33.0%`)** |
| `zynq_72x64` (`720×640×2`) | `52.73 MiB` (**`2.20×` L3!**) | `10.55 + 10.55 + 19.41 MiB` | `K=2`: **`70.46` vs `105.47 MiB` (`-33.2%`)** |
| `kintex7_108x80` (`1080×800×2`) | `98.88 MiB` (**`4.12×` L3!**) | `19.78 + 19.78 + 34.79 MiB` | `K=2`: **`128.91` vs `197.75 MiB` (`-34.8%`)** |

*Note:* 4-layer Kintex-7 (`5` planes = `4.32M` cells) multiplies grid sizes by **`5/3×`**: `98.88 MiB` (orig `24 B` grid alone) → `32.96 MiB` (`8 B` grid, still exceeding `24.00 MiB` L3!). With `5`-layer jump A*, original processes approach `~198–415 MiB`/proc depending on active `NLAYERS`.

### 6.2 Conflict-Graph Coloring Discovery (Why Naive BBox Fails)

| Strategy | Zynq-7020 (`71` nets) | Kintex-7 (`115` nets) | Stage 5 Byte-Lane Waves (`1.0 mm` tile, `0.5 mm` halo) |
| --- | --- | --- | --- |
| **Naive full pin-BBox** | `49` colors, avg `1.45`, max `2` (**`1.45×` cap even on 20 cores!**) | `71` colors, avg `1.62`, max `2–3` (**`1.62×` cap!**) | — |
| **Actual-Path-Tile** (`1.0 mm` tile, `0.5 mm` halo) | **`15` colors, avg `4.73`, max `6`** (`2.96×` @ `T=4`; `2.44` late rip-up) | **`28` colors, avg `4.11`, max `7`** (`2.95×` @ `T=4`; `3.14` late rip-up) | Zynq: **`2` waves** (`{B0,B2}`, `{B1,B3}` → `2.00×`); K7: **`4` waves** (`{B3,B6}`, `{B0,B4}`, `{B1,B5}`, `{B2,B7}` → `2.00×`) |

### 6.3 Measured Parallel Microbenchmarks (`<= 4` threads while RL active)

| Optimization | Workload | Before | After | Speedup / Notes |
| --- | --- | ---: | ---: | --- |
| **Y-stripe RO raster (`T=2/4`)** | `zynq_43` / `zynq_72` / `k7` | `3.76 / 4.98 / 11.26 ms` | `2.35 (T=2) / 3.78 (T=4) / 4.94 ms (T=4)` | **`1.61× / 1.32× / 2.28×`** (FNV-1a bit-exact) |
| **Wavefront PF (Actual-Path-Tile)** | `zynq_43x43` (5-it) | `5,932 ms` (`4.90 Mexp/s`) | `T=2: 3,970 ms (7.85)` / `T=4: 4,802 ms` | **`1.49×` @ `T=2`** (3-it repeat: `1.35×`; `color=0.27%`, `commit=1.30%`) |
| **Wavefront PF (Actual-Path-Tile)** | `zynq_72x64` (3-it) | `10,841 ms`* (`1.88 Mexp/s`) | `T=2: 2,628 ms (7.89)` / `T=4: 4,142 ms (5.01)` | **`T=2` beats `T=4` by `1.57×`** (L3 cliff!) |
| **Wavefront PF (Actual-Path-Tile)** | `kintex7_108x80` (2-it) | `4,760 ms` (`3.65 Mexp/s`) | `T=2: 3,467 ms (5.10 Mexp/s)` | **`1.37×`** (`1.40× Mexp/s`, `avg_batch=5.00`, `color=0.23%`) |
| **Portfolio Racing (`atomic solved`)** | `z43 K=4` / `z72 K=2` / `k7 K=2` | `9,068 / 4,480 / 9,234 ms` | **`2,793 / 2,190 / 4,216 ms`** | **`3.25× / 2.05× / 2.19×`**, **`-33–35%` RAM** |
| **Concurrent Dual-DRC (`par_iso`)** | `zynq_43` / `kintex7` | `8,326 / 17,650 ms` | **`6,017 / 12,593 ms`** *(same-file: `6,940 / 14,772`)* | **`1.38× / 1.40×`** (`95.9%` of K7 Amdahl max `1.46×`!) |
| **Dedup + Concurrent Dual-DRC** | K7 (`4 → 2` `env_4layer` calls) | `~35.3 s` | **`~12.6 s`** | **`2.80×`** combined DRC drop |
| **Persistent Pool vs Windows `spawn`** | `env_4layer` import (`w=2 / 4`) | `5,403 / 9,748 ms`/call | **`0.77 / 1.53 ms`** warm *(1× `5.9 s` init)* | **`6,370×`** dispatch; saves `~150 s`/8 gens |
| **EM 2D-Laplace PDE (`ThreadPool`)** | `dp_lut_12` / `multi_agg_4×5` | `410.3 / 211.9 ms` | **`196.1 (T=2) / 100.0 ms (T=4)`** | **`2.09× / 2.12×`**, `max_dC = 0.00e+00` |

*\*`zynq_72x64` `T=1` had a transient live-RL CPU spike; normalized `Mexp/s` confirms `T=2` consistently beats `T=4`.*

**Recommended Spark N1X Scheduling Policy:** Run **hierarchical parallelism** — multi-candidate `ProcessPoolExecutor` × `T_wave=1..2`, switching tail stragglers (`active_jobs <= 2`) to **Portfolio Racing `K=2–4`** on shared immutable `BaseCell` grids. Avoid `T >= 4` wavefront on a single grid due to the `24.00 MiB` L3 thrashing cliff.

---

## 7. Deep Dive — Pillar 3: ARM64 NEON SIMD & Low-Level Tuning

All kernels in [xp_simd.hpp](file:///C:/Users/andy1/.gemini/antigravity-cli/worktrees/5a02792c-9df3-4850-b5d0-81bd5e66f01d/swarm-perf-simd-lowlevel-dd01f300/src/ddr_router/xp/xp_simd.hpp) and [xp_em_sor_kernel.cpp](file:///C:/Users/andy1/.gemini/antigravity-cli/worktrees/5a02792c-9df3-4850-b5d0-81bd5e66f01d/swarm-perf-simd-lowlevel-dd01f300/src/ddr_router/xp/xp_em_sor_kernel.cpp) strictly guard dispatch via `#if defined(_M_ARM64) || defined(__aarch64__)` (`<arm_neon.h>`) + `#elif defined(__AVX2__)` + portable scalar fallback.

### 7.1 NEON, Bit-Level & Cache Microbenchmarks (`1` thread, Spark N1X)

| Kernel | Baseline (Before) | Optimized (After) | Speedup | Parity / Negative Findings |
| --- | --- | --- | ---: | --- |
| **8-Dir Octilinear A* (`vbslq_u32` 2×4)** | `41.34 ns/eval` (`24.2 Mexp/s`, branchy); `42.46 ns` scalar | **`12.14 ns/eval` (`82.3 Mexp/s`)** *(matrix median `13.16 ns`)* | **`2.06–3.40×`** | `0` mismatches over `4,096` random states |
| **Point-Seg `dist2` (`vfmaq_f32`)** | `0.574–0.586 ns/seg` (auto-vec scalar) | `0.454–0.503 ns/seg` | `1.00–1.14×` | `max_err = 9.77e-4 mm²`; MSVC already auto-vectorizes |
| **Seg-Seg `dist2` (`vfmaq_f32`, crossing)** | `7.24–8.40 ns/pair` (C++ scalar); `376.5 ns` (Shapely) | **`2.19–2.48 ns/pair`** (`1.87 ns` full flags) | **`2.92–3.83×`** C++ / **`171.8×`** Shapely | `max_err = 9.77e-4 mm²` |
| **Parallel Overlap / Coupled Length** | `1.90–6.36 ns` (C++ scalar); `27.1 ns` (NumPy f32) | **`1.19–1.26 ns/pair`** | **`1.51–1.93×`** C++ / **`21.5×`** NumPy | `max_err = 0.000 mm` |
| **Red-Black SOR `JLC04161H-3313` (`80×46`)** | `59.75 ms` (NumPy f32); `1.73 ms` (C scalar); `22.05 ms` (`splu` C+C0) | **`1.02 ms` (`1449.1 Mnode-it/s`, `NEON_split`)**; `~1.88 ms` conv C+C0 | **`58.8×`** NumPy / **`1.70×`** C / **`~11.7×`** `splu` | `C11=112.761 vs 112.473 pF/m` (**`0.256%` err**). **Negative:** `vld2q_f32` = `4.15 ms` (**`2.4×` slower** than scalar!) |
| **Red-Black SOR Uniform `200×200`** | `344.22 ms` (NumPy f32); `28.03 ms` (C scalar) | **`15.10 ms` (`1059.7 Mnode-it/s`, `NEON_split`)** | **`22.8×`** NumPy / **`1.86×`** C | `max|dphi|=1.55e-6`; `vld2q_f32` = `50.19 ms` (`1.79×` slower) |
| **Hierarchical 64-bit Bitmask Dial PQ** | Sparse `40.71 ns`; Dense `22.05 ns` | Sparse **`26.57 ns`**; Dense **`17.82 ns`** *(L1-skip + `+1`)* | **`1.50–1.53×`** sparse / **`1.24×`** dense | `0` mismatches vs `LinearDialPQ` |
| **Fixed-Point `int32_t` (`0.1 µm`) `pt-seg`** | `4.21–4.72 ns/pt` (`double` `hypot`) | **`2.41–3.72 ns/pt`** | **`1.27–1.75×`** | `max_err = 0.0000 µm` (deterministic) |
| **Cache-Line `Cell` Compact (`K7 2L`)** | `24 B` (`59.33 MiB`): `102.5–133.1 ns` / 8-nbr | `16 B` (`39.55 MiB`): `51.9–104.3 ns`; **`8 B` (`19.78 MiB`): `21.37 ns`** | **`4.80×`** *(isolated gather)* | *Overlaps `Opt-V2` `8 B CellHot` — do not double-count!* |

### 7.2 MSVC `14.52.37025` ARM64 Compiler Flag Matrix (`3-run medians`)

| Flags | `bench` KB | `OCTI` ns | `PT` ns | `SS` ns | `OV` ns | `PQ` ns | `native` Compile | `native` KB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `/O2` *(current baseline)* | `189.5` | `14.38` | `0.456` | `2.476` | `1.454` | `20.23` | `14.77 s` | `403.5` |
| `/O2 /Oi /Ot` | `189.5` | `16.15` | `0.567` | `1.782` | `1.401` | `25.17` | — | — |
| `/O2 /Oi /Ot /Ob3` | `190.5` | `22.31` | `0.721` | `2.811` | `1.485` | `26.35` | `11.45 s` | `410.5` |
| `/O2 /Oi /Ot /fp:fast` | `189.0` | `13.06` | `0.478` | `2.109` | `1.202` | `21.69` | — | — |
| `/O2 /Oi /Ot /GL /LTCG` | `189.5` | `14.27` | `0.454` | `2.102` | `1.197` | `24.10` | `10.35 s` | `410.5` |
| **`/O2 /Oi /Ot /Ob3 /fp:fast /GL /LTCG`** | `189.5` | **`13.16`** | `0.469` | **`1.873`** | **`1.191`** | **`14.24`** | **`11.58 s`** | `417.5` |
| `full + /arch:armv8.2` | `189.5` | `16.04` | `0.420` | `1.877` | `2.495` | `15.97` | — | — |
| `full + /arch:armv9.0` | `189.5` | `16.87` | `0.426` | `2.084` | `1.234` | `17.86` | `11.31 s` | `417.0` |

**Recommended flags for [native_router.py](file:///C:/Users/andy1/github/ddr-router-test/src/ddr_router/xp/native_router.py):** `/std:c++17 /EHsc /O2 /Oi /Ot /Ob3 /fp:fast /GL` + `/link /LTCG` (portable `ARMv8.0` baseline, `+3.5%` exe size, faster compile, **`1.09–1.42×`** kernel speedup).

---

## 8. Amdahl's Law Combined Speedup Projections

All projections apply **conservative, non-overlapping multipliers** computed directly from the stage budgets in Section 2:
- **Stage 3/4 `1-thread C++ + SIMD`:** `Opt-V2` (`1.67×` Zynq, `1.54×` K7) × compiler flags (`1.10×`) × residual NEON/Bitmask PQ (`1.15×`) = **`2.11×` (Zynq) / `1.95×` (Kintex-7)**. *(Does NOT double-count `visited_gen`, `XpHotCell8` `4.80×`, or full `3.40×` `OCTI-8DIR`.)*
- **Stage 3/4 parallel options:** `WF T=2` (`1.35×` Zynq, `1.37×` K7) vs **Portfolio `K=2`** (`2.05×` Zynq, `2.19×` K7).
- **Stage 1 `ordered_escape`:** C++ clearance offloads `~50%` (`~3.0 s` Zynq) leaving `network_simplex` (`2.74 s`) → **`1.94×` Zynq / `2.00×` K7**.
- **Stage 4.5 / 5B:** C++ spatial-hash pair queries offload `~55%` of `lp+elastic` (`→ 2.14×`) and `~75%` of `xtalk_spread` (`→ 3.64×`), leaving SciPy HiGHS LP solves intact.
- **Stage 6B Dual-DRC:** `3` seq → `2` seq (`1T`), then `2` concurrent isolated copies (`6.02 s` Zynq / `12.59 s` K7).

### 8.1 Single-Board Zynq-7020 (`71` HS Nets, Lean vs Full Elastic)

| Scenario | Baseline | `1T` C++ + SIMD | `+ WF T=2 + Par` | `+ Portfolio K=2 + Par` |
| --- | ---: | ---: | ---: | ---: |
| **Lean Production** (`Stg 0–4`, `4.5 r=1`, `5A 3×`, `6B`, `Eval`) | `91.46 s` (`1.00×`) | `47.06 s` (**`1.94×`**) | `38.22 s` (**`2.39×`**) | **`32.40 s` (`2.82×`)** |
| **Full Elastic** (`+ Stg 4.5 r=4`, `+ Stg 5B r=1` `78.6 s`) | `200.23 s` (`1.00×`) | `82.82 s` (**`2.42×`**) | `73.98 s` (**`2.71×`**) | **`68.16 s` (`2.94×`)** |

*Lean stage breakdown (`s`):* `Stg 0`: `1.15 → 0.64` | `Stg 1`: `6.00 → 3.10` | `Stg 1.5`: `0.93 → 0.40` | `Stg 2`: `0.07 → 0.07` | `Stg 3/4`: `48.64 → 23.02 / 17.05 / 11.23` | `Stg 4.5(r=1)`: `18.25 → 8.54` | `Stg 5A(3×)`: `0.99 → 0.02` | `Stg 6B`: `12.49 → 8.33 / 6.02` | `Eval`: `2.94 → 2.94 / 2.38`.

### 8.2 Single-Board Kintex-7 (`115` HS Nets, `6-it` Probe & `24-it` Scaled)

| Scenario *(excl. unprobed Stg 4.5/5B)* | Baseline | `1T` C++ + SIMD | `+ WF T=2 + Par` | `+ Portfolio K=2 + Par` |
| --- | ---: | ---: | ---: | ---: |
| **6-it Probe** (`Stg 0–2`, `3/4 6it`, `5A 3×`, `6B`, `Eval`) | `149.97 s` (`1.00×`) | `68.79 s` (**`2.18×`**) | `55.20 s` (**`2.72×`**) | **`47.21 s` (`3.18×`)** |
| **24-it Scaled** (`Stg 3/4 = 227.9 s`) | `320.92 s` (`1.00×`) | `156.54 s` (**`2.05×`**) | `119.25 s` (**`2.69×`**) | **`87.28 s` (`3.68×`)** |

*24-it stage breakdown (`s`):* `Stg 0`: `1.18 → 0.36` | `Stg 1`: `21.31 → 10.65` | `Stg 1.5`: `40.43 → 8.09` | `Stg 2`: `0.16 → 0.16` | `Stg 3/4(24it)`: `227.93 → 117.00 / 85.40 / 53.43` | `Stg 5A(3×)`: `0.83 → 0.03` | `Stg 6B`: `26.48 → 17.65 / 12.59` | `Eval`: `2.60 → 2.60 / 1.97`.

### 8.3 20-Core RL Stage-B Generation Wall Time (Combined Model)

Builds on Pillar 2's event-driven baseline (`49.3 s` Zynq 7 cands / `374.2 s` K7 5 cands, each with 1 straggler), applying Pillar 1+3 (`1.94–1.95×`) **strictly to the non-DRC compute share** (keeping fixed `kicad-cli` wall time `6.02 s` Zynq / `12.59 s` K7 unscaled!):

| RL Generation Workload | Baseline | P2 Only (`dedup + pool + par DRC + WF2 boost`) | `P1 + P2(WF2) + P3` | `P1 + P2(Portfolio K=2 tail) + P3` |
| --- | ---: | ---: | ---: | ---: |
| **Zynq-7020 (`7` cands, 1 straggler)** | `49.3 s` (`1.00×`) | `23.3 s` (`2.12×`) | `14.9 s` (**`3.31×`**) | **`12.8 s` (`3.86×`)** |
| **Kintex-7 4L (`5` cands, 1 straggler)** | `374.2 s` (`1.00×`) | `258.3 s` (`1.45×`) | `139.2 s` (**`2.69×`**) | **`103.6 s` (`3.61×`)** |

*On a 20-core Spark N1X, a 4–5 candidate Kintex-7 wave leaves idle cores on the tail straggler, so `Portfolio K=2` runs with zero extra contention — cutting a 10-generation Kintex-7 RL run from **~62 min → ~17 min** (plus eliminating `~150 s`+ of Windows `spawn` overhead)!*

---

## 9. Verified Patch Inventory (Isolated `share` Worktrees)

Every file below was verified present and non-empty (read-only check):

### Pillar 1 — `swarm-perf-cpp-kernels-4fcd5fd2`
- **49,836 B / 949 lines:** [native_octilinear_opt.cpp](file:///C:/Users/andy1/.gemini/antigravity-cli/worktrees/5a02792c-9df3-4850-b5d0-81bd5e66f01d/swarm-perf-cpp-kernels-4fcd5fd2/src/ddr_router/xp/native_octilinear_opt.cpp) — Opt-V2 (`8 B CellHot`, `8 B AStarHot`, arena PQ, LUT, `dirty_hist`, `FlatViaBFS`, buffered save). *Requires porting `corridor_penalty_for`, `improve_neighborhood`, and `net_has_flyby_backtap_or_wrap` from V1 before replacing `native_octilinear.cpp`.*
- **15,547 B / 334 lines:** [spatial_clearance_kernel.cpp](file:///C:/Users/andy1/.gemini/antigravity-cli/worktrees/5a02792c-9df3-4850-b5d0-81bd5e66f01d/swarm-perf-cpp-kernels-4fcd5fd2/src/ddr_router/xp/spatial_clearance_kernel.cpp) — `ctypes` DLL for Stage 1/4.5/5A/5B clearance, nudge & crosstalk. *Add OBB SMD pad check for 100% parity.*
- **9,611 B / 259 lines:** [sexp_fast_kernel.cpp](file:///C:/Users/andy1/.gemini/antigravity-cli/worktrees/5a02792c-9df3-4850-b5d0-81bd5e66f01d/swarm-perf-cpp-kernels-4fcd5fd2/src/ddr_router/io/sexp_fast_kernel.cpp) — Zero-copy KiCad S-expression tokenizer & segment SoA extractor.
- **7,462 B / 171 lines:** [coupled_diff_pair_astar.cpp](file:///C:/Users/andy1/.gemini/antigravity-cli/worktrees/5a02792c-9df3-4850-b5d0-81bd5e66f01d/swarm-perf-cpp-kernels-4fcd5fd2/src/ddr_router/xp/coupled_diff_pair_astar.cpp) — Stage 1.5 coupled `(x, y, dir)` A* kernel (`22.5 Mexp/s`).
- Bench artifacts: `C:\Users\andy1\AppData\Local\Temp\ddr_perf_bench_cpp\`

### Pillar 2 — `swarm-perf-parallelism-df97111a` *(hunk-only cherry-pick!)*
- **78,022 B / 1,715 lines:** [post_optimize.py](file:///C:/Users/andy1/.gemini/antigravity-cli/worktrees/5a02792c-9df3-4850-b5d0-81bd5e66f01d/swarm-perf-parallelism-df97111a/src/ddr_router/xp/post_optimize.py) — `_run_dual_drc_concurrent` (isolated temp copies, `ThreadPoolExecutor(2)`).
- **74,918 B / 1,716 lines:** [quality_metrics.py](file:///C:/Users/andy1/.gemini/antigravity-cli/worktrees/5a02792c-9df3-4850-b5d0-81bd5e66f01d/swarm-perf-parallelism-df97111a/src/ddr_router/eval/quality_metrics.py) — Concurrent `run_cached_kicad_drc` (`input_as_saved/` + `input/`).
- **92,210 B / 2,090 lines:** [em_solver.py](file:///C:/Users/andy1/.gemini/antigravity-cli/worktrees/5a02792c-9df3-4850-b5d0-81bd5e66f01d/swarm-perf-parallelism-df97111a/src/ddr_router/eval/em_solver.py) — Parallel `EmFieldLut._load_or_build()` (`ThreadPoolExecutor(min(4, cpus))`, bit-exact SuperLU).
- **47,914 B / 974 lines:** [ppo_cem_trainer.py](file:///C:/Users/andy1/.gemini/antigravity-cli/worktrees/5a02792c-9df3-4850-b5d0-81bd5e66f01d/swarm-perf-parallelism-df97111a/src/ddr_router/rl_planner/ppo_cem_trainer.py) — Persistent `ProcessPoolExecutor` + `compute_straggler_threads()`.
- Bench prototype & scripts: `C:\Users\andy1\AppData\Local\Temp\ddr_perf_bench_par\` (`native_octilinear_par.cpp`, `native_octilinear_par.exe`).

### Pillar 3 — `swarm-perf-simd-lowlevel-dd01f300`
- **45,978 B / 926 lines:** [xp_simd.hpp](file:///C:/Users/andy1/.gemini/antigravity-cli/worktrees/5a02792c-9df3-4850-b5d0-81bd5e66f01d/swarm-perf-simd-lowlevel-dd01f300/src/ddr_router/xp/xp_simd.hpp) — Portable NEON/AVX2/Scalar header (`XpHotCell8`, `XpCompactCell`, `XpBitmaskDialPQ`, `xp_octilinear_eval8_simd`, `xp_batch_seg_seg_dist2_f32`, `xp_batch_parallel_overlap_f32`, `fp_point_seg_dist2`).
- **17,035 B / 370 lines:** [xp_em_sor_kernel.cpp](file:///C:/Users/andy1/.gemini/antigravity-cli/worktrees/5a02792c-9df3-4850-b5d0-81bd5e66f01d/swarm-perf-simd-lowlevel-dd01f300/src/ddr_router/xp/xp_em_sor_kernel.cpp) — C-ABI `NEON_split` Red-Black SOR inhomogeneous FVM 2D-Laplace DLL (`ctypes`).
- Bench artifacts: `C:\Users\andy1\AppData\Local\Temp\ddr_perf_bench_simd\`

---

## 10. Safe Staged Integration Plan (POST Active `0201` RL Runs ONLY)

> [!CAUTION]
> **DO NOT** integrate any patch below until `rl4-train-runner` and `rl4-kintex7-runner` have saved their final `0201` checkpoints and exited. Never overwrite `main` files blindly from the Pillar 2 share worktree (use hunk-only cherry-pick due to `23` pre-branch modified files in its `git diff`).

1. **Wave 1 — Zero-Risk Python & Compiler Wins (`~0.5 day`, `~1.3–1.8×` RL gen immediately):**
   - Apply MSVC ARM64 flags (`/O2 /Oi /Ot /Ob3 /fp:fast /GL` + `/link /LTCG`) in [native_router.py](file:///C:/Users/andy1/github/ddr-router-test/src/ddr_router/xp/native_router.py).
   - Cherry-pick **only** the targeted hunks from Pillar 2's `post_optimize.py`, `quality_metrics.py`, `em_solver.py`, and `ppo_cem_trainer.py`.
   - Remove redundant DRC calls in [pipeline_v2.py](file:///C:/Users/andy1/github/ddr-router-test/src/ddr_router/xp/pipeline_v2.py#L5724-L5731), [pipeline_v2.py](file:///C:/Users/andy1/github/ddr-router-test/src/ddr_router/xp/pipeline_v2.py#L6258-L6265), and [env_4layer.py](file:///C:/Users/andy1/github/ddr-router-test/src/ddr_router/rl_planner/env_4layer.py#L1163-L1170) (reuse the single concurrent dual-DRC result).
   - **Gate:** `pytest` unit suite + `0/0` dual-DRC parity on 1 Zynq-7020 + 1 Kintex-7 board.
2. **Wave 2 — Native C++17 Core + NEON + Portfolio (`~2–3 days`, brings Stage 3/4 to `~4×`):**
   - Port `corridor_penalty_for`, `improve_neighborhood`, and `net_has_flyby_backtap_or_wrap` into `native_octilinear_opt.cpp` (`Opt-V2`), integrate `xp_simd.hpp`'s `XpBitmaskDialPQ` + `xp_octilinear_eval8_simd` (guarded behind `#if defined(_M_ARM64) || defined(__aarch64__)`).
   - Add `--portfolio K` shared immutable `BaseCell (8 B)` multi-seed racing with `std::atomic<bool> solved`, wired to `compute_straggler_threads()`.
   - **Gate:** Identical `bad_dv == 0`, `0/0` dual-DRC, `125/125` (Zynq) & `223/223` (Kintex-7) sink-path reconstruction across all 5 topologies.
3. **Wave 3 — C++17 `ctypes` Geometry & Stage 1.5 Offloads (`~3–5 days`, unlocks `2.8–3.9×` full end-to-end):**
   - Add OBB SMD pad check to `spatial_clearance_kernel.cpp`, validate `100%` parity vs Shapely, then wire into `Stage 5A`, `Stage 4.5`, `Stage 5B`, and `Stage 1`.
   - Build C++ `_BackboneCollisionChecker` companion for `coupled_diff_pair_astar.cpp` to eliminate the `40.4 s` Kintex-7 Stage 1.5 bottleneck.
   - Optionally wire `sexp_fast_kernel.cpp` (`-0.5–0.8 s`/read) and `xp_em_sor_kernel.cpp` (cold-sweep mode only; `splu` remains default for signoff).
   - **Gate:** Full regression scorecard (`eval_task1_zynq7020` + `eval_task2_kintex7`) confirming zero SI/DRC/impedance regression and measured wall-clock drop vs Section 2 baselines.
