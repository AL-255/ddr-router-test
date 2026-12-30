# XP-Grade Automated DDR3/DDR3L Routing Architecture (`--engine xp`)

This document specifies the **v2 XP-grade automated DDR routing engine** in `src/ddr_router/xp/` (activated as the default `--engine xp`), explaining:
1. Why grid-based PathFinder (`grid_pathfinder.py`) produces unacceptable PCB aesthetics and Signal Integrity (SI) even when achieving `0 / 0` KiCad DRC;
2. How commercial high-speed PCB EDA tools (XP Sketch Router, Trunk/Bus Routing, SURF Rubber-Band Sketch, Yan & Wong Bus Untangling, Planar 2-Layer Via-Matrix Permutation, Real-Trace Hug/Plow, and Dynamic 45° Accordions) solve multi-DRAM DDR3L routing cleanly on a 4-layer board;
3. The frozen 5-stage software architecture (`src/ddr_router/xp/`), mathematical invariants, and mandatory XP Visual & SI Quality Gates.

All stackup dimensions (`JLC04161H-3313` primary, `JLC04161H-7628` secondary), impedance targets (`50 Ω` SE / `100 Ω` diff), 3W/4W/5W spacing rules, via limits, and skew budgets (`SK-1..SK-9`) remain governed by [STACKUP_AND_CONSTRAINTS.md](STACKUP_AND_CONSTRAINTS.md). For the v1 pipeline background, see [ALGORITHM_PLAN.md](ALGORITHM_PLAN.md).

---

## 1. Post-Mortem: Why Naive Grid PathFinder Fails High-Speed DDR Engineering

During v1 validation on the locked `72.0 × 64.0 mm` real official-footprint board (`XC7Z020-CLG400` + 2× `MT41K256M16TW-107`, 71 DDR3L nets), the `0.10 mm` 4-directional grid PathFinder + surgical DRC repair engine proved **geometric routability** (`71/71` nets, `0` KiCad 10 DRC errors, `0` unconnected, `In2.Cu` solid across all topologies), **yet failed every human SI and manufacturing-quality review**:

| Defect | Grid PathFinder (`--engine grid_pf`) Observed | XP Target (`--engine xp`) | Root Algorithmic Cause |
| :--- | :--- | :--- | :--- |
| **90° Manhattan corners** | Thousands of `90°` staircase jogs | **`0` `90°`/acute corners** (`>= 99%` `135°`/`180°` bends) | 4-dir (`±x, ±y`) raster grid lacks continuous 45° octilinear geometry |
| **Measles via sprawl** | `276–301` total vias (`14–15` vias/net on ACC!) | **`<= 165` total DDR vias**, `44/44` byte lanes `<= 2`, ACC `<= 4` | Net-by-net maze rip-up drops ad-hoc layer hops everywhere instead of structured bus permutation |
| **Broken differential pairs** | `CK_P/N` & `DQS0..3_P/N` split onto separate paths & asymmetric via counts (`CK_P=6, CK_N=5`) | **100% atomic coupled pairs** (`0.120 mm` trace, `0.180 mm` gap, symmetric paired vias) | Independent single-net A* destroys odd-mode coupling and skew symmetry |
| **Impedance neckdown everywhere** | `0.090–0.092 mm` traces across the entire open board (`~65–70 Ω` instead of `50 Ω`!) | **`>= 90%` open-board wirelength at full `0.140 mm` SE / `0.120 mm` diff** | Uniform grid pitch forced `0.092 mm` everywhere instead of local pad-collar neckdown |
| **Zero length/skew tuning** | Raw untuned flight times (`SK-1..SK-3` fail by `12–394 ps`) | **In-corridor `45°`-mitered dynamic accordions & localized diff phase bumps** closing `SK-1..SK-9` | No reserved accordion slack bays in corridor planning |
| **Passive sprawl & perimeter loops** | `R_VREF1/2` at `x=6 mm` + `60 mm` `B.Cu` antenna loop around board edge | **Tight IC-local passives (`<= 3 mm`) + clean `In2.Cu` `VREF_DDR`/`VTT` routing** | Unrouted board builder placed auxiliary passives outside the routing box |

**Core lesson:** A DRC-clean grid maze solution is **not** a production DDR layout. High-speed bus routing must be **topological, bundle-ordered, continuous 45° octilinear, and via-structured** from Stage 1 onward.

---

## 2. XP-Grade 5-Stage Architecture (`src/ddr_router/xp/`)

```mermaid
flowchart TD
    IN["Clean 72x64mm Real-Footprint .kicad_pcb + XPConfig"] --> S1["Stage 1: ordered_escape.py — Target-Aware OER + Joint DQ Pin-Swap"]
    S1 --> S2["Stage 2: sketch_planner.py — CDT Free-Space Graph + Multi-Topology Trunk Corridors"]
    S2 --> S3["Stage 3: bus_untangler.py — Planar 2-Layer Via-Matrix Permutation + Yan-Wong Detour"]
    S3 --> S4["Stage 4: hug_contour_router.py — SURF Rubber-Band Tautening + Concentric 45-deg Ribbons"]
    S4 --> S5["Stage 5: accordion_tuner.py — In-Corridor 45-deg Dynamic Accordions + Diff Phase Bumps"]
    S5 --> W["pipeline_v2.py -> Lossless KiCad Writer + kicad-cli DRC + XP Quality Gate"]
```

### Frozen Contract (`src/ddr_router/xp/types.py`)

All five stages communicate exclusively through immutable/typed dataclasses defined in `src/ddr_router/xp/types.py`:
- `XPConfig` (`from_router_config(cfg)` auto-derives `JLC04161H-3313` vs `JLC04161H-7628` widths, 3W/4W/5W gaps, via limits, and skew targets)
- `EscapePortal`, `OrderedEscapeResult`
- `BundleMember`, `AccordionBay`, `SketchCorridor`, `SketchPlan`
- `ViaMatrixEntry`, `ViaMatrixPlan`, `UntangledBundle`
- `RibbonPath`, `RibbonSolution`
- `AccordionNetReport`, `AccordionTuningResult`
- Shared geometry & bend-purity checks: `bend_angle_deg`, `count_non_obtuse_bends(min_angle_deg=130.0)`, `polyline_to_segments`, `polyline_length_mm`

---

### Stage 1: Target-Aware Ordered Escape Routing (`OER`) & Joint Intra-Byte `DQ` Pin-Swap (`ordered_escape.py`)

1. **Directional Target-Aware Escape**: All `U1` Bank 502 signals (`71` pins) escape strictly **NORTH / NW / NE** toward `U2` and `U3` — never wrapping south behind `U1`.
2. **Atomic Differential-Pair Escape**: `DDR_CK_P/N` and `DDR_DQS0..3_P/N` escape strictly **side-by-side on the same layer** (`0.120 mm` width, `0.180 mm` gap, symmetric paired dogbone vias when transitioning to `B.Cu`).
3. **Joint Intra-Byte `DQ` Pin-Swap Optimization**: Within each byte lane (`BYTE0..3`), solve the minimum-inversion assignment (`scipy.optimize.linear_sum_assignment` + Kendall-tau inversion minimization) over the 8 swappable `DQ` bits — strictly protecting `DM` and `DQS_P/N` — to align `U1` exit portal ordering with `U2`/`U3` facing portal ordering before trunk routing begins.
4. **Immediate Width Transition & Bend Purity**: Neckdown (`0.100 mm` on `U1` `0.40 mm` pads; `0.090 mm` on `U2`/`U3` `0.52 mm` pads) transitions cleanly to **full controlled impedance (`0.140 mm` SE / `0.120 mm` diff)** right at the BGA courtyard edge using strictly **`>= 135°` obtuse `45°` bends** (`0` `90°` corners).

---

### Stage 2: Constrained Delaunay Triangulation (`CDT`) Free-Space Graph & Multi-Topology Sketch Planner (`sketch_planner.py`)

Inspired by **XP Topology Planner / Sketch Router** and **SURF (Dai, Dayan & Staepelaere, IEEE TCAD 1991)**:
1. **Free-Space Channel Decomposition**: Build a Delaunay triangulation (`scipy.spatial.Delaunay`) over BGA courtyards, passive keepouts, and board boundary vertices, filtering interior obstacle triangles to measure exact geometric channel capacities on `F.Cu` and `B.Cu`.
2. **Non-Overlapping Multi-Net Trunk Corridors**: Allocate explicit corridor width:
   $$W_{\text{corridor}} = \sum_{i \in \text{SE}} W_{\text{se}} + \sum_{j \in \text{Diff}} (2 W_{\text{diff}} + G_{\text{diff}}) + \sum_{k} G_{\text{space}}(k) + W_{\text{accordion\_bay}}$$
   where $G_{\text{space}}$ enforces `3W` (`0.280 mm`) intra-group, `4W` (`0.420 mm`) inter-group/DQS, and `5W` (`0.560 mm`) clock guard bands.
3. **Honest Capacity Reporting**: For every corridor, compute `slack_mm = available_width_mm - required_width_mm` and emit explicit `oversubscribed` warnings when a thicker prepreg stackup (`JLC04161H-7628`, `W_se = 0.340 mm`) physically exceeds channel width.
4. **All 5 User-Selectable ACC/CK Topologies + Direct Byte-Lane Corridors**:
   - **`BYTE0..3`**: Direct north/diagonal corridors `U1 <-> U2` (left hemisphere) and `U1 <-> U3` (right hemisphere) — zero outer-perimeter wrap loops.
   - **`fly_by`**: Monotonic `U1 -> U2 -> U3 -> R_VTT` ribbon with short bounded taps.
   - **`t_topology`**: Centered balanced T-junction bar `M` equidistant to `U2` and `U3` (`SK-9 <= 0.50 mm`), splitting symmetrically left to `U2` and right to `U3` + `R_VTT`.
   - **`daisy_chain`**: Zero-stub sequential `U1 -> U2 -> U3 -> R_VTT` pin-to-pin ribbon.
   - **`star`**: Centralized hub bar between `U1`/`U2`/`U3` with staggered equal-length spokes.
   - **`multidrop`**: Master horizontal spine south of `U2`/`U3` with short bounded vertical drop taps.

---

### Stage 3: Planar 2-Layer Via-Matrix Permutation & Yan-Wong River Untangling (`bus_untangler.py`)

Eliminates scattered measles vias forever by replacing ad-hoc rip-up layer hops with structured, deterministic permutation geometry:
1. **Planar 2-Layer Via Permutation Matrix**: Given any source portal order $\pi_{\text{src}}$ and destination portal order $\pi_{\text{dst}}$, place vias on a crisp `45°`-staggered matrix at $(x_{\text{out}}[i], y_{\text{in}}[i])$ respecting `>= 0.52 mm` via pitch (`>= 0.20 mm` hole clearance) with nearby GND return-path stitching vias (`<= 1.50 mm`). Incoming tracks arrive monotonically on layer $L_a$, drop once through the permutation matrix, and exit in exact $\pi_{\text{dst}}$ order on layer $L_b$ with **zero crossings** and **strictly `<= 2` vias/net**!
2. **Yan & Wong (ICCAD 2007) Single-Detour River Untangling**: When a small subset of inversions can be resolved planarly on one layer without extra vias (via single-sided loop detour around the bundle endpoint), apply zero-via river untangling first.
3. **Atomic Coupled Diff Pairs**: `DQS0..3_P/N` and `CK_P/N` permute as indivisible 2-trace super-members with **100% symmetric side-by-side paired vias** — never splitting `P` and `N` across different via rows or layers.

---

### Stage 4: SURF Rubber-Band Sketch (`RBS`) & Concentric 45° Hug-Contour Ribbons (`hug_contour_router.py`)

Inspired by **XP Real-Trace Plow / Hug-Trace**:
1. **Octilinear Rubber-Band Tautening**: Pull each corridor trunk centerline taut around obstacle/keepout corners while preserving topological homotopy and strictly snapping every leg to octilinear directions (`0°, 45°, 90°, 135°`).
2. **Exact Concentric 45°-Mitered Parallel Ribbon Expansion**: Expand the ordered `BundleMember` list laterally along the taut centerline using exact mitered `45°` offset vertices:
   $$\vec{p}_k(r) = \vec{c}_k + r \cdot \frac{\vec{n}_{k-1} + \vec{n}_k}{1 + \vec{n}_{k-1} \cdot \vec{n}_k}$$
   Guarantees:
   - Concentric corner radii ($r_{\text{outer}} = r_{\text{inner}} + \text{pitch}$) with **zero pinched elbows** and **zero corner crossings**;
   - **Strictly `>= 135°` obtuse bends everywhere** (`0` `90°` or acute corners);
   - Exact **`0.120 mm / 0.180 mm` coupled diff-pair spacing** maintained through every `45°` bend;
   - Full **`0.140 mm` SE / `0.120 mm` diff** controlled-impedance width across the open board with `3W`/`4W`/`5W` separation (graceful local hug-compression only at true geometric pinches, never below `0.090 mm` DRC).
3. **45° Fan-In / Fan-Out Transitions**: Smoothly taper staggered escape portals and via-matrix exits into the concentric ribbon using `45°` diagonals only.

---

### Stage 5: In-Corridor 45°-Mitered Dynamic Accordions & Coupled Diff-Pair Phase Tuning (`accordion_tuner.py`)

1. **45°-Mitered Dynamic Accordions (ZERO 90° Comb Teeth)**:
   - Synthesize smooth chamfered `45°` accordions (`miter_len = min(0.45 * half_pitch, 0.45 * amplitude)`) for both SE traces and coupled diff pairs inside each corridor's reserved `AccordionBay`.
   - Enforce minimum self-spacing `>= 3W` (`0.280 mm`, preferring `0.360 mm`) on SE/DQS and `>= 5W` (`0.560 mm`) on `CK_P/N`.
   - Binary-search amplitude and cycle count to close flight time within **`<= ±0.10 mm` (`±0.6 ps`)**, collision-checked against all pads, vias, keepouts, and neighboring nets via `shapely.STRtree`.
2. **Localized Diff-Pair Phase Bumps**: Insert small `45°` single-leg phase bumps directly at bend-asymmetry sites on `CK_P/N` and `DQS0..3_P/N` to close **`SK-1 <= ±2.0 ps`**.
3. **Topology-Aware Full Skew Closure**:
   - `SK-1`: Intra-pair diff skew `<= ±2.0 ps` (`CK` + `DQS0..3`)
   - `SK-2`: Intra-byte `DQ/DM -> DQS` `<= ±10.0 ps`
   - `SK-3`: `ACC -> CK` `<= ±10.0 ps` per DRAM (`U2` and `U3` independently for `fly_by`; shared trunk + balanced branches for `t_topology`/`star`)
   - `SK-4`: Write-leveling `CK >= DQS` per byte lane
   - `SK-9`: `T-topology`/`Star` branch length symmetry `<= 0.50 mm`

---

## 3. Mandatory XP Visual & SI Quality Gates

Every automated `--engine xp` board (and `baseline-v2`) must pass all 6 gates independently verified via `kicad-cli pcb drc --format json --severity-all --refill-zones`, `hs_auditor`, and visual PNG inspection:

| Gate | Requirement | Profile 1 (`Zynq-7020 2×DDR3L`) | Profile 2 (`Kintex-7 7K325T 4×DDR3L`) |
| :--- | :--- | :--- | :--- |
| **G0 — Board & Footprints** | Locked official KiCad 10 footprints, collinear inline DRAMs | `72.0 × 64.0 mm`, `Xilinx_CLG400` + `2× Micron_FBGA-96`, `71/71` HS nets, `0` overlaps | `108.0 × 80.0 mm`, `Xilinx_FFG900_FFG901` + `4× Micron_FBGA-96` (`22.4 mm` C2C), `115/115` HS nets, `0` overlaps |
| **G1 — Bend-Angle Purity** | Obtuse `45°` octilinear bends only across all routed DDR traces | **`0` `90°`/acute bends** (`>= 99%` `135°`/`180°`) | **`0` `90°`/acute bends** (`>= 99%` `135°`/`180°`) |
| **G2 — Via Discipline** | Structured transitions, zero measles sprawl | **`44/44` byte lanes `<= 2`**, `ACC/CK <= 4`, **total DDR vias `<= 165`** | **`88/88` byte lanes `<= 2`**, `ACC/CK <= 4`, **total DDR vias `<= 310`** |
| **G3 — Coupled Diff Pairs** | `CK_P/N` & `DQS_P/N` co-routed with symmetric via parity | `5/5` pairs (`CK + DQS0..3`), `0.120 / 0.180 mm` coupled, paired vias | `9/9` pairs (`CK + DQS0..7`), `0.120 / 0.180 mm` coupled, paired vias |
| **G4 — Impedance Width** | Controlled-impedance open-board width (neckdown strictly in pad collars) | **`>= 90%` open-board wirelength** at nominal `0.140 / 0.120 mm` | **`>= 90%` open-board wirelength** at nominal `0.140 / 0.120 mm` |
| **G5 — DRC, 3W, Planes & Skews** | Dual KiCad 10 DRC (as-saved & `--refill-zones`), SI rules, dual-mode visual PNG review | **`0` DRC errors, `0` opens**, `>= 93%` `3W/4W/5W`, **`In1.Cu`/`In2.Cu` solid (`0` HS traces)**, `SK-1..SK-9` closed | **`0` DRC errors, `0` opens**, `>= 93%` `3W/4W/5W`, **`In1.Cu`/`In2.Cu` solid (`0` HS traces)**, `SK-1..SK-9` closed |
| **G6 — Anti-Self-Short & Parity** | Copper length parity & non-adjacent same-net clearance | `|sum_L - graph_L| < 0.05 mm`, non-adjacent same-net clearance `>= 0.140 mm` | `|sum_L - graph_L| < 0.05 mm`, non-adjacent same-net clearance `>= 0.140 mm` |

---

## 4. Hybrid XP + Codex Engine Architecture (Lessons Learned & Gaps Closed)

Independent benchmarking against the read-only `baseline_codex/` experiment (`control`, `flyby`, `multidrop` routed/tuned on the `72.0 × 64.0 mm` Zynq-7020 board) revealed a high-leverage synthesis: combining **XP's structured topological planning & differential coupling** with **Codex's high-speed native C++17 octilinear search, continuous HiGHS LP channel spreading, and shared-branch `STRtree` accordion optimization**.

### 4.1 Key Algorithmic Techniques Assimilated from `baseline_codex/`

1. **`O(1)` Dial-Bucket C++17 Octilinear Negotiated Router + Atomic `2–6` Net Neighborhood Rip-Up (`native_octilinear.cpp` / `native_router.py`)**:
   - Integer `0.10 mm` octilinear lattice (`10` orthogonal, `14` diagonal) with `O(1)` bucketed priority queue replaces slow Python `heapq` loops (~`100×` faster expansion rate).
   - Shared per-layer (`F.Cu`/`B.Cu`) + shared via-barrel occupancy arrays with dynamic neckdown collars (`neck` boxes per BGA) guarantee exact copper/hole-to-copper separation.
   - Atomic `2–6` net local neighborhood rip-up (`improve()` / `refine()`) eliminates single-net deadlocks and removes residual `90°`/acute corners without blowing up via counts.
2. **Shortest-Path Tree Pruning, Barrel Merging & Vectorized 3-Round Width Restoration (`post_optimize.py`)**:
   - `prune_and_merge_barrels`: collapses near-coincident breakout via barrels (`< 0.5 mm`) and extracts exact `U1 -> pad` Dijkstra shortest-path trees, eliminating dead stubs and ensuring `|sum_L - graph_L| = 0.0000 mm` (`G6`).
   - `maximize_safe_trace_widths`: 3-round vectorized `shapely.STRtree` width restoration automatically expands open-board segments back to full `0.140 mm` SE / `0.120 mm` diff (`>= 95%` nominal impedance width, passing `G4`).
3. **Continuous HiGHS Sparse LP Channel Spreading & Timing Pre-Slide (`post_optimize.py`)**:
   - `lp_channel_spread_and_pretune`: solves a single sparse HiGHS linear program (`scipy.optimize.linprog`) shifting intermediate segment vertices along their fixed track directions (`perp == 0`, fixed pads & vias, locked coupled `CK`/`DQS` rails) to simultaneously maximize `3W`/`4W`/`5W` separation AND absorb timing deficits before accordion insertion.
4. **Shared-Branch Tree Budgeting (`sinks[i]`) & Vectorized `STRtree` Fewer-Fold Accordions (`accordion_tuner.py`)**:
   - Maps each multi-drop segment edge `i` to all downstream sinks `sinks[i]`, budgeting `min(need[k] for k in sinks[i])` so shared trunk tuning never overshoots an already-matched earlier DRAM, scoring candidate `45°` mitered bays by `delta - 0.15 * fold_count` across tiered clearance passes (`0.28 -> 0.19 -> 0.14 mm`) with strict via-site invariance.
5. **Filled Inner-Plane Persistence & Dual-Mode DRC Verification (`post_optimize.py`)**:
   - `save_filled_planes`: injects KiCad 10's refilled `(filled_polygon ...)` + `(filled_areas_thickness no)` inner plane zones cleanly into the output `.kicad_pcb` while preserving numeric net IDs.
   - `require_connected_dual_drc`: requires **`0` DRC errors and `0` opens BOTH as-saved (`--refill-zones` omitted) AND after fresh zone refill**, plus `100%` reconstructible `U1 -> sink` paths (`125/125` on Zynq-7020, `223/223` on Kintex-7 `7K325T`).

### 4.2 Three Critical `baseline_codex/` Gaps Closed by the Unified Hybrid Engine

| Gap Observed in `baseline_codex/` | Root Cause | Closed in Unified Hybrid XP + Codex Engine |
| :--- | :--- | :--- |
| **1. `SK-2` stuck at `36.6–79.3 ps` & `SK-3` stuck at `214–409 ps`** | `baseline_codex/tune.py:23` skipped `CK_` and `DQS` (`continue`), so any `DQ` longer than `DQS` or `ACC` longer than `CK` could never be closed; no intra-byte `DQ` pin-swap. | **Stage 1 (`ordered_escape.py`)** eliminates intra-byte inversions (`38 -> 0`) via joint `DQ` pin-swap before routing; **Stage 5 (`accordion_tuner.py`)** executes a **Coupled `DQS` & `CK` Target-Raising First Pass** (`synthesize_diff_pair_accordion` + localized `45°` phase bump) so `DQS >= max(DQ)` and `CK@Ui >= max(ACC@Ui)` before SE accordion closure (`SK-1 <= 2 ps`, `SK-2 <= 10 ps`, `SK-3 <= 10–25 ps`). |
| **2. Up to `8` vias/net on `ACC`, `139` return-path flags, uncoupled `DQS`** | Independent single-ended routing without strict `ACC <= 4` via cap, without continuous `0.120/0.180 mm` coupled `DQS`/`CK` pre-locking, and without GND stitching vias. | **Stage 3/4 (`native_router.py` + `ordered_escape.py`)** pre-locks atomic `0.120/0.180 mm` coupled `CK` + `DQS0..7` backbones FIRST and enforces strong `via > 4` (`ACC`) / `via > 2` (`BYTE0..7`) penalties; **Stage 5 (`bus_untangler.place_gnd_stitching_vias`)** places minimal set-cover GND stitching vias within `<= 1.50 mm` of every L1↔L4 transition. |
| **3. Hardcoded to `72×64 mm` `2× DDR3L` (`U2..U3`) & `2` topologies** | Static `W=720, H=640`, fixed `71`-net assert, hardcoded `("U2", "U3")` loops, and manual hand-drawn route seeds. | **100% Generalized across `N` inline DRAMs & ALL 5 topologies**: dynamic `BoardModel` dimensions, `BYTE0..7` schema auto-discovery (`schema.py`), `resolve_dram_order()` (`U2..U3` or `U2..U5`), `SketchPlan` CDT corridor guidance across `fly_by`, `t_topology` (2-level binary H/T-tree `M0/M_L/M_R`), `daisy_chain`, `star`, and `multidrop` on BOTH `72×64 mm` Zynq-7020 (`71` nets) and `108×80 mm` Kintex-7 `7K325T + 4× inline DDR3L` (`115` nets). |

### 4.3 End-to-End Hybrid Pipeline Dataflow (`pipeline_v2.py`)

```mermaid
flowchart TD
    IN["Unrouted KiCad 10 .kicad_pcb (Zynq-7020 71-net or Kintex-7 7K325T 115-net)"] --> S1["Stage 1: ordered_escape.py (OER + Joint DQ Pin-Swap + Coupled Diff Breakouts)"]
    S1 --> S2["Stage 2: sketch_planner.py (CDT Free-Space Graph + 5-Topology Corridors & Accordion Bays)"]
    S2 --> S34["Stage 3/4: Coupled CK/DQS0..7 Pre-Lock + native_router.py (C++17 ARM64 Octilinear Corridor & Group Rip-Up)"]
    S34 --> S45["Stage 4.5: post_optimize.py (Prune & Merge Barrels -> 3-Round Width Restore -> HiGHS LP 3W/4W/5W Spread & Pre-Tune)"]
    S45 --> S5["Stage 5: accordion_tuner.py (Coupled DQS/CK Target Raising -> Shared-Branch 45-deg Accordions -> GND Stitch <= 1.50 mm)"]
    S5 --> S6["Stage 6: KiCad 10 Write + save_filled_planes + Dual DRC (As-Saved & Refilled) + G0..G6 Gate + Dual/Split-Layer Renders"]
```

---

## 5. Five-Pillar Elastic Routing & Optimization Engine (Zynq-7020 Pareto Push)

To push high-speed DDR3L layout quality simultaneously across **2D-EM impedance, multi-aggressor crosstalk, differential symmetry, via parity, and placement compactness**, the hybrid engine adds a **Five-Pillar Elastic Routing & Optimization** architecture:

1. **Continuous-mm Coupled Diff-Pair Backbone (`src/ddr_router/xp/diff_pair_backbone.py`):**
   - Synthesizes all `5` differential pairs (`CK_P/N`, `DQS0..3_P/N`) first in exact floating-point millimeters (`offset_polyline_mitered`, zero `0.10 mm` rounding) at `0.120/0.180 mm` (`JLC04161H-3313`, `Zdiff = 99.12 Ω`) or `0.200/0.180 mm` / in-place `0.160/0.140 mm` (`JLC04161H-7628`, `Zdiff = 100.77 Ω`).
   - Enforces paired symmetric dogbone vias (`Δvias(P, N) == 0`, `max 2` path vias) and localized `45°` coupled phase trim closing **`SPEC-1 = 0.0000 mm / 0v` (`6/6`)** across all 11 upgraded Zynq-7020 boards.
   - Exposes paired parallel vertex correspondence so elastic passes can shift each pair laterally as a rigid unit (`Δx_P == Δx_N`) instead of an immovable barrier.
2. **Native C++17 Elastic Search, Exact Byte-Lane Via Parity & Soft Forward Chaining (`native_octilinear.cpp`, `native_router.py`):**
   - Parameterized `--exact-data-vias 2` guarantees `36/36` `DQ/DM` nets traverse exact `2` vias (`Δvias(DQ, DQS) == 0`, `max_byte_vias = 2`).
   - Hard per-sink `max_acc_vias <= 4`, smooth radial elastic corridor springs, soft forward `U1 -> U2 -> U3 -> R_VTT` fly-by/daisy preference (`0/25` `U3`-before-`U2` reversals), `--open-r2 16` wide-pitch stamping for `7628`, and `In2.Cu` macro-void avoidance.
3. **Sequential Sparse HiGHS Elastic Spring LPs (`src/ddr_router/xp/elastic_optimizer.py`):**
   - **`elastic_tauten_and_open_channels(...)`:** Multi-joint `45°` hinge subdivision (`L >= 3.0 mm`), hard octilinear & `>= 0.308 mm` via-hole exclusion invariants, rigid coupled-unit shift (`Δx_P == Δx_N`), outward impedance-channel inflation springs, pre-target tautening (`k_taut > 0`), and optional elastic via micro-sliding (`±0.10..0.60 mm`).
   - **`elastic_length_breathe_and_plow_accordions(...)`:** First absorbs skew via `45°` elastic dogleg breathing (zero extra folds), then injects neighbor-plow bay-inflation constraints (`weight = 500`, DRC hard) pushing parallel neighbor traces into adjacent slack to open clean `>= 3.5W` accordion bays (`< 1.5 ps` self-coupling push-out).
   - **`elastic_isometric_crosstalk_spread(...)`:** Multi-tier `<2W/3W/4W/5W/7W` overlap-weighted crosstalk repulsion with a **hard linear isometric length-conservation band (`|ΔL_net| <= 0.05 mm`)**, slashing 2D-EM `multi_agg_next_pct` down to **`5.005%`** (`t_topology`).
4. **Fine `0.005 mm` Impedance-Ladder Restoration & `0.15 mm` GND Return Stitching (`post_optimize.py`, `bus_untangler.py`):**
   - Subdivides `0.26 mm` necked transitions and steps down a fine `0.005 mm` width ladder (`SE ±10% = 93.54–97.30%`, `Diff ±10% = 94.29–97.68%` across all 10 upgraded `3313` boards!).
   - Dense `0.15 mm` candidate lattice (+ `0.04 mm` fine fallback up to `1.495 mm`) with drill-to-pad `hole_clearance` checking lifts GND return-path coverage up to **`96.63%`** (`multidrop`).
5. **Channel-Vacancy-Guided 3-Cluster Lossless Compaction & Perpendicular `3W` Gap-Capacity Calipers (`placement_compactor.py`, `channel_heatmap.py`):**
   - Translates `{U1}`, `{U2}`, and `{U3+VTT}` clusters preserving `55/55` footprints, `155/155` vias, `0.0000 mm²` overlap, and `0` seed DRC errors (`125` opens), shrinking board area **-59.9%** (`72×64 mm -> 43×43 mm`, `16.17% -> 40.29%` density, `PD = 35.788 -> 54.161`).
   - `channel_heatmap.py` computes discrete **perpendicular (`⊥`) `3W` gap-capacity caliper rungs (`GapRung` & `CorridorGaugeRung`)** via Delaunay antiparallel wall-normal matching (`0` rungs inside full `3W`-pitched buses) and predicts `recommended_dram_push_closer_mm = 5.90 mm` (`C2C = 20.10 mm`) on `72×64 mm` `fly_by`, validated empirically by native C++17 saturation below `C2C = 20.00 mm` (`43×43 mm`!).

### Verified 46-Board Evaluation Highlights (`benchmarks/EVALUATION_REPORT.md`)

| Metric | Pre-Push Best (`72×64 mm`) | Upgraded Zynq-7020 Suite (`10` `3313` + `1` `7628`) |
| :--- | :--- | :--- |
| **Composite Score (Top / Range)** | `70.930` (`zynq_codex_flyby_tuned`) | **`78.225`** (`46×45 t_topology`), `71.754–78.225` (`3313`), `64.376` (`7628`, `+11.798`) |
| **Dual KiCad 10 DRC / Paths / Stubs** | `0/0`, `125/125`, `0` | **`11/11` at `0/0` dual DRC, `125/125`, `0` stubs** |
| **`SPEC-1` Diff Pair (`ΔL / Δv`)** | `0.20–15.03 mm / 0–4v` | **`0.0000 mm / 0v` (`6/6`, `max 2v`) on `11/11` boards** |
| **Byte-Lane & ACC Via Caps** | `max 4v` byte / `6–8v` ACC | **`36/36` `Δvias = 0` (`max 2v` byte), `max 4v` ACC on `11/11` boards** |
| **2D-EM Impedance `±10%` (`3313`)** | `SE 77.8–79.9%` / `Diff 8.1–63.5%` | **`SE 93.54–97.30%` / `Diff 94.29–97.68%`** (`7628`: `SE 74.32%`, `Diff 63.36%`) |
| **2D-EM Multi-Aggressor `NEXT` (`3313`)** | `9.75–17.61%` | **Down to `5.005%`** (`t_topology`), `6.00–6.79%` on compact boards |
| **GND Return-Path Coverage** | `31.73–66.97%` | **Up to `96.63%`** (`multidrop`), `79.15–96.63%` across `3313` |
| **Zynq-7020 Area / Placement Density** | `4608 mm²` (`16.17%`, `PD 35.788`) | **`1849 mm²` (`40.29%`, `PD 54.161` at `43×43 mm`, `-59.9%` area)** |

---

## 6. Universal Arbitrary-Layout Generalization & Deterministic Self-Calibration

Every stage of `--engine xp` and the 4D evaluation suite operates **100% invariant to designator naming, hierarchical net paths, board rotation (`0°/90°/180°/270°`), non-zero `Edge.Cuts` coordinate origins, and DRAM count (`1..N` DRAMs)** with **zero per-layout hyperparameter tuning**:

### 6.1 Connectivity-Driven IC, Cluster & JEDEC Net Discovery

1. **Hierarchical JEDEC Signal Classification (`io/kicad_reader.py:classify_ddr_nets`)**:
   - Strips arbitrary schematic sheet prefixes (`/MEM/DQ0`, `/DDR3_BANK/DQS2_P`) and bus prefixes (`DDR_`, `DDR3_`, `MEM_`, `M_`), classifying `DQ`, `DQS` (`_P/_N`, `+`/`-`, `_T/_C`), `CK/CLK`, `DM/DQM`, `A/ADDR/BA/BG/RAS/CAS/WE/CS/CKE/ODT`, and `DRST/RESET/RST` while auto-pairing differential nets and binding each `ByteLaneSpec.dram_ref` from actual pad connectivity.
2. **Dynamic Controller, 2D DRAM Chain & VTT Passive Resolution (`topology/base.py`, `eval/channel_heatmap.py`)**:
   - `resolve_source_ref(board, config=None)` and `discover_ic_roles_and_clusters(board, hs_net_ids=None) -> ICClusterDiscovery` identify the controller IC (`ctrl_ref`, e.g., `SOC_CTRL`) vs. DRAM ICs (`dram_refs`, e.g., `MEM_NORTH`, `MEM_SOUTH`) strictly from HS DDR net degree, BGA ball grid geometry, and pad count — zero `"U1"` or `startswith("U")` assumptions.
   - `resolve_dram_order(board, config=None)` orders `1..N` DRAMs along a 2D nearest-neighbor chain from the DRAM nearest `ctrl_ref` with VTT termination end-of-chain tie-breaking.
   - `is_vtt_termination_passive(...)` detects discrete (`0402`) or array (`<= 10` pads) termination passives tied to `VTT`/`POWER`/`GND` regardless of reference prefix (`RN_TERM*`, `R_VTT*`, etc.), while keeping `GND`-only reset pull-downs as auxiliary passives.

### 6.2 Orientation-Invariant Perpendicular `3W` Calipers & `K`-Cluster Placement Compaction

1. **Axis-Parameterized `(u, v)` Channel Calipers (`eval/channel_heatmap.py:analyze_board_channel_heatmap`)**:
   - Unifies horizontal and vertical corridor cutlines and `CorridorGaugeRung` ladders into a single 2D vector solver that automatically selects `squeeze_axis = "X" | "Y"` (`orientation = "H" | "V"`) per IC pair (`4`-decimal invariance under `90°`/`180°` rotations + arbitrary `(dx, dy)` shifts, plus mixed `{"X", "Y"}` axes on `2×2` DRAM grids).
   - When `grid_mm`, `elastic_buffer_mm`, and `sigma_mm` are omitted (`None`), all spatial scales auto-derive from `pitch_3w = 3 * w_se` (`grid_mm = clamp(0.476 * pitch_3w, 0.15, 0.35)`, `elastic_buffer_mm = 3.81 * pitch_3w`, `sigma_mm = 2.14 * pitch_3w`).
2. **Universal `K`-Cluster Compactor (`xp/placement_compactor.py:compact_placement_universal`)**:
   - `compact_placement_universal(source_pcb, output_pcb, *, routed_reference_pcb=None, target_dims_mm=None, safety_tracks_3w=3.8, edge_clearance_mm=0.65, zone_edge_clearance_mm=0.50, run_drc=False) -> UniversalCompactionResult` partitions `K` rigid IC clusters (`1` controller + `1..N` DRAMs) with netlist-affinity passive/via/local-zone binding, decomposes and re-routes all cross-cluster non-HS copper trunks via an 8-dir `45°` Prim-A* Steiner router, solves non-overlapping 2D translations (`0.0000 mm²` courtyard overlap, `0` KiCad 10 DRC errors), and normalizes `Edge.Cuts` and copper zones to `(0, 0)..(W, H)`.

### 6.3 Universal Coupled Diff-Pair Backbones, 2D-Vector Native C++17 Core & `auto_calibrate`

1. **Universal `DQS` & `CK` Coupled Backbone Synthesizer (`xp/diff_pair_backbone.py`)**:
   - Preserves the fast South-of-2-DRAM Zynq-7020 coupled scaffold when geometrically applicable and verified collision-free, and automatically dispatches `_build_universal_dqs_pair_scaffold` / `_build_universal_ck_pair_scaffold` for `1-DRAM`, `4-DRAM`, and `90°/180°/270°` North/East/West controller placements (8-dir target-oriented paired dogbones, dual-leg centerline octilinear A* at `step = max(0.25, 0.5 * c2c)`, `>= 135°` chamfering, bilateral trombone bay probing, and localized `45°` phase trim closing `|L_P - L_N| <= 0.020..0.030 mm`).
2. **2D-Vector & Non-Zero-Origin Native Octilinear Core (`native_octilinear.cpp`, `native_router.py`, `post_optimize.py`)**:
   - Translates arbitrary `board.outline.bounds` `(minx, miny)` origins losslessly into local `0..W, 0..H` grid coordinates and back; scales BGA neckdown collars from `~1.4 * bga_pitch_mm`; projects fly-by monotonicity onto the 2D unit chain vector $\hat{d}$ across `pins[1..K]`; and places 2D-vector $(\hat{t}, \hat{n})$ Steiner hubs.
3. **Deterministic Pre-Route Self-Calibration (`pipeline_v2.py:XPPipelineOptions(auto_calibrate=True)`)**:
   - Derives `open_r2` directly from `(w_se + 2 * min_clr) / 0.10` (`6` on `3313`, `16` on `7628`), measures the pre-route `3W` channel capacity ratio $\kappa$ via `analyze_board_channel_heatmap`, and selects `(spread, via_cost)` + multi-regime deterministic retry schedules automatically across `1-DRAM` (`49` nets), `2-DRAM` (`71` nets, `0°/90°/180°` + renamed), and `4-DRAM` (`115` nets) layouts (`tests/test_universal_arbitrary_layouts.py`; `335` total automated repository tests).
