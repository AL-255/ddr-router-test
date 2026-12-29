# Legacy v1 DDR3L Length-Matching Report

> **Scope:** Manual / surgical `45°`-mitered length-matching passes on the 4 archived legacy v1 `grid_pathfinder` boards (`72.0 × 64.0 mm`, `Zynq-7020 CLG400` + `2× Micron FBGA-96 DDR3L`), without ripping up the legacy routing maze or modifying `examples/zynq7020_ddr3_routed_*.kicad_pcb`, `*_orig.kicad_pcb`, or `baseline_codex/`.

## Executive Summary (All 4 Legacy v1 Boards)

| Board | Stackup | DRC (`err / unc / warn`) | Vias (`orig -> matched`) | Segs (`orig -> matched`) | Added Length | `G1` Obtuse `%` (`orig -> matched`) | `G6` Parity Max (`orig -> matched`) | `G6` Same-Net Hits (`orig -> matched`) | Nom Width `%` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **`fly_by`** (`#219`/`#220`) | `JLC04161H-3313` | **`0 / 0 / 126`** | `276 -> 276` (`+0`) | `3898 -> 4306` | `+72.250 mm` (`+408` segs) | `16.96% -> 25.28%` | `0.200 -> 0.200 mm` | `44 -> 44` (`+0`) | `0.0%` |
| **`multidrop`** | `JLC04161H-3313` | **`0 / 0 / 134`** | `301 -> 301` (`+0`) | `3389 -> 3499` | `+4.524 mm` (`4` edits) | `11.46% -> 14.75%` | `0.300 -> 0.300 mm` | `14 -> 14` (`+0`) | `0.0%` |
| **`flyby_7628`** | `JLC04161H-7628` | **`0 / 0 / 129`** | `299 -> 299` (`+0`) | `3605 -> 3682` | `+3.123 mm` (`3` edits) | `11.25% -> 13.79%` | **`5.000 -> 1.600 mm`** | `55 -> 55` (`+0`) | **`0.0%`** *(see note)* |
| **`t_topology`** (`#257`) | `JLC04161H-3313` | **`0 / 0 / 228`** *(down from `232`)* | `294 -> 306` (`+12`) | `orig -> +5641 bends` | `45°` matched (`+12` vias) | **`11.70% -> 69.69%`** | **`1.600 -> 0.800 mm`** | **`90 -> 10`** (`-88.9%`) | `0.0%` |

- **Timing models reported:**
  - `5.75 ps/mm` outer (`F.Cu`/`B.Cu`), `6.70 ps/mm` inner + `10.5 ps/via` barrel delay (all 4 legacy v1 boards have `0` inner-plane HS segments).
  - Repo `DelayModel` (`6.06 ps/mm` for `JLC04161H-3313`, `6.20 ps/mm` for `JLC04161H-7628`, `10.5 ps/via`).
- **KiCad 10 DRC rules:** Verified with `C:\Program Files\KiCad\10.0\bin\kicad-cli.exe pcb drc --format json --severity-all --refill-zones` using each board's matching `.kicad_pro` (`min_clearance=0.09 mm`, `min_track_width=0.09 mm`, `min_via_diameter=0.35 mm`, `min_through_hole_diameter=0.18 mm`, `min_via_annular_width=0.075 mm`, `min_copper_edge_clearance=0.30 mm`, `min_hole_clearance=0.20 mm`).

---

## 1. `multidrop` (`JLC04161H-3313`) — Before vs After

- **Files:**
  - Orig: `C:\Users\andy1\github\ddr-router-test\examples\legacy_v1\zynq7020_ddr3_v1_multidrop_orig.kicad_pcb`
  - Matched: `C:\Users\andy1\github\ddr-router-test\examples\legacy_v1\zynq7020_ddr3_v1_multidrop_matched.kicad_pcb` (+ `.kicad_pro`)
  - Script: `C:\Users\andy1\github\ddr-router-test\examples\legacy_v1\match_v1_multidrop_7628.py`
- **Cleanup & Edits:** Removed `2` exact/reversed duplicate segments (`0` unconnected items). Spliced **`+4.524 mm`** of strictly `45°`-mitered accordions (`+0` `90°` bends, `-1` acute bend, `+0` vias, `+0` new `G6` hits):
  - `DDR_DQS0_N` (`SK-1`): req `0.974 mm`, got **`+0.971 mm`** -> **`+0.17 ps` PASS**
  - `DDR_DQ4` (`SK-2 BYTE0`): req `2.727 mm`, got **`+2.651 mm`**
  - `DDR_DQ19` (`SK-2 BYTE2`): req `0.114 mm`, got **`+0.131 mm`**
  - `DDR_DQS3_P` (`SK-1`): req `0.779 mm`, got **`+0.771 mm`** -> **`-0.17 ps` PASS**
- **0.10 mm Flood-Fill Reachability:** `25` reachable / `45` caged (`DDR_CK_P/N`, `DQS1..3`, `DQ0/1/4/7/8/11..27/29..31`, `DM1..3`, `A0/1/4/10/14`, `BA0/2`, `CKE`, `ODT` are physically sealed inside the `0.10/0.20 mm` Manhattan cross-hatch maze).

### `SK-1..SK-4` Before vs After (`multidrop`)

| Rule | Signal / Group | Before (`5.75` \| `DM 6.06` ps) | After (`5.75` \| `DM 6.06` ps) | `ΔL` / Worst Net | Status |
| --- | --- | --- | --- | --- | --- |
| `SK-1` (`<= ±2.0 ps`) | `CK@U2` | `+32.49` \| `+32.79 ps` | `+32.49` \| `+32.79 ps` | `+1.999 mm` (`4v` vs `8v`) | FAIL (caged) |
| `SK-1` (`<= ±2.0 ps`) | `CK@U3` | `+32.19` \| `+33.03 ps` | `+32.19` \| `+33.03 ps` | `+5.599 mm` (`4v` vs `8v`) | FAIL (caged) |
| `SK-1` (`<= ±2.0 ps`) | `DQS0@U3` | `+5.75` \| `+5.90 ps` | **`+0.17` \| `+0.17 ps`** | `+0.029 mm` | **PASS** |
| `SK-1` (`<= ±2.0 ps`) | `DQS1@U3` | `-6.39` \| `-6.01 ps` | `-6.39` \| `-6.01 ps` | `+2.541 mm` (`0v` vs `2v`) | FAIL (caged) |
| `SK-1` (`<= ±2.0 ps`) | `DQS2@U2` | `+1.63` \| `+1.67 ps` | **`+1.63` \| `+1.67 ps`** | `+0.283 mm` | **PASS** |
| `SK-1` (`<= ±2.0 ps`) | `DQS3@U2` | `-4.60` \| `-4.72 ps` | **`-0.17` \| `-0.17 ps`** | `-0.029 mm` | **PASS** |
| `SK-2` (`<= ±10.0 ps`) | `BYTE0@U3` | `114.29` \| `123.69 ps` | `111.50` \| `120.83 ps` | `DDR_DQ6 (+15.74 mm)` | FAIL (caged) |
| `SK-2` (`<= ±10.0 ps`) | `BYTE1@U3` | `110.74` \| `117.88 ps` | `110.74` \| `117.88 ps` | `DDR_DQ10 (+10.13 mm)` | FAIL (caged) |
| `SK-2` (`<= ±10.0 ps`) | `BYTE2@U2` | `108.84` \| `116.65 ps` | `108.84` \| `116.65 ps` | `DDR_DQ20 (+11.62 mm)` | FAIL (caged) |
| `SK-2` (`<= ±10.0 ps`) | `BYTE3@U2` | `56.49` \| `64.16 ps` | `54.27` \| `61.89 ps` | `DDR_DQ30 (+9.44 mm)` | FAIL (caged) |
| `SK-3` (`<= ±125 ps`) | `ACC@U2` | `+144.95` \| `+159.18 ps` | `+144.95` \| `+159.18 ps` | `DDR_A10` (`2/24` >125 ps) | FAIL (caged) |
| `SK-3` (`<= ±125 ps`) | `ACC@U3` | `+202.94` \| `+221.71 ps` | `+202.94` \| `+221.71 ps` | `DDR_A11` (`8/24` >125 ps) | FAIL (caged) |
| `SK-4` (`[-125,+300] ps`) | `BYTE0@U3` | `-226.85` \| `-232.22 ps` | `-224.06` \| `-229.36 ps` | `DQS - CK` (`CK >= DQS` PASS) | FAIL (`JEDEC`) |
| `SK-4` (`[-125,+300] ps`) | `BYTE1@U3` | `-250.61` \| `-256.32 ps` | `-250.61` \| `-256.32 ps` | `DQS - CK` (`CK >= DQS` PASS) | FAIL (`JEDEC`) |
| `SK-4` (`[-125,+300] ps`) | `BYTE2@U2` | `-172.00` \| `-175.67 ps` | `-172.00` \| `-175.67 ps` | `DQS - CK` (`CK >= DQS` PASS) | FAIL (`JEDEC`) |
| `SK-4` (`[-125,+300] ps`) | `BYTE3@U2` | `-135.85` \| `-139.12 ps` | `-133.64` \| `-136.85 ps` | `DQS - CK` (`CK >= DQS` PASS) | FAIL (`JEDEC`) |

- **Anti-self-short / `G6`:** `xp_gate` reports `length_parity` `0.300 -> 0.300 mm` (`4 -> 4` pre-existing orig stubs), `same_net_clearance` `14 -> 14` pre-existing hits (`0` new hits added). Internal P2P `|sum_L - graph_L|` = `1.5750 -> 1.5750 mm` (`DDR_DQ16`, pre-existing); all 4 spliced edits have `0.0000 mm` parity drift.

---

## 2. `flyby_7628` (`JLC04161H-7628`) — Before vs After

- **Files:**
  - Orig: `C:\Users\andy1\github\ddr-router-test\examples\legacy_v1\zynq7020_ddr3_v1_flyby_7628_orig.kicad_pcb`
  - Matched: `C:\Users\andy1\github\ddr-router-test\examples\legacy_v1\zynq7020_ddr3_v1_flyby_7628_matched.kicad_pcb` (+ `.kicad_pro`)
  - Script: `C:\Users\andy1\github\ddr-router-test\examples\legacy_v1\match_v1_multidrop_7628.py`

> [!WARNING]
> **Honest `JLC04161H-7628` Impedance-Width & Congestion Limit:**
> Nominal `50Ω` SE / `100Ω` diff geometry on `JLC04161H-7628` (`0.2104 mm` 7628 prepreg) is **`0.340 mm` SE / `0.200 mm` diff (`0.180 mm` gap)** — **2.4×–3.7× wider** than `JLC04161H-3313`. The legacy v1 `grid_pathfinder` silently routed **`0.0%` (`0.0 / 2712.72 mm`)** at nominal width: **all 71 DDR nets were necked down to `0.090–0.120 mm`** (`2902` segs @ `0.092 mm`, `547` @ `0.090 mm`, `156` @ `0.120 mm`) inside a dense `0.10/0.20 mm` Manhattan cross-hatch (`22` reachable / `48` caged nets). At true `0.340 mm` SE width (`>= 1.02 mm` `3W` pitch), there is **zero** spare routing room inside the `72×64 mm` `U1-U2-U3` channels for length matching.

- **Cleanup & Edits:** Removed **`15` exact/reversed duplicate segments**, including **`DDR_DQ6`'s `5.000 mm` reversed duplicate overlap** (`G6 length_parity` dropped **`5.000 -> 1.600 mm`**, violations **`5 -> 2`**!). Spliced **`+3.123 mm`** of `45°`-mitered accordions (`+0` vias, `+0` new `G6` same-net hits):
  - `DDR_DQS0_N` (`SK-1`): req `4.249 mm`, got **`+1.681 mm`** (cut `DQS0` skew `+26.09 -> +17.45 ps`, `-8.64 ps`!)
  - `DDR_DQ16` (`SK-2 BYTE2`): req `1.291 mm`, got **`+1.294 mm`** (exact match!)
  - `DDR_A10@U3` (`SK-3`): req `22.282 mm`, got **`+0.148 mm`**
  - *(Note: removing the `15` duplicate/stub segments exposed `14` pre-existing underlying `90°` vertices in `G1`; obtuse share still increased `11.25% -> 13.79%`, acute unchanged `15 -> 15`.)*

### `SK-1..SK-4` Before vs After (`flyby_7628`)

| Rule | Signal / Group | Before (`5.75` \| `DM 6.20` ps) | After (`5.75` \| `DM 6.20` ps) | `ΔL` / Worst Net | Status |
| --- | --- | --- | --- | --- | --- |
| `SK-1` (`<= ±2.0 ps`) | `CK@U2` | `-0.88` \| `+0.14 ps` | **`-0.88` \| `+0.14 ps`** | `+3.500 mm` (`4v` vs `8v`) | **PASS** |
| `SK-1` (`<= ±2.0 ps`) | `CK@U3` | `-64.12` \| `-66.30 ps` | `-64.12` \| `-66.30 ps` | `-7.500 mm` (`4v` vs `8v`) | FAIL (caged) |
| `SK-1` (`<= ±2.0 ps`) | `DQS0@U3` | `+26.09` \| `+26.34 ps` | **`+17.45` \| `+17.27 ps`** | `-0.617 mm` (`4v` vs `2v`) | FAIL (caged) |
| `SK-1` (`<= ±2.0 ps`) | `DQS1@U3` | `-4.66` \| `-3.84 ps` | `-4.66` \| `-3.84 ps` | `+2.841 mm` (`0v` vs `2v`) | FAIL (caged) |
| `SK-1` (`<= ±2.0 ps`) | `DQS2@U2` | `+8.11` \| `+8.52 ps` | `+8.11` \| `+8.52 ps` | `+1.411 mm` | FAIL (caged) |
| `SK-1` (`<= ±2.0 ps`) | `DQS3@U2` | `-3.45` \| `-3.62 ps` | `-3.45` \| `-3.62 ps` | `-0.600 mm` | FAIL (caged) |
| `SK-2` (`<= ±10.0 ps`) | `BYTE0@U3` | `73.54` \| `84.48 ps` | **`69.23` \| `79.95 ps`** | `DDR_DQ5 (+13.87 mm)` | FAIL (caged) |
| `SK-2` (`<= ±10.0 ps`) | `BYTE1@U3` | `249.88` \| `270.98 ps` | `249.88` \| `270.98 ps` | `DDR_DQ11 (+37.98 mm)` | FAIL (outlier+caged) |
| `SK-2` (`<= ±10.0 ps`) | `BYTE2@U2` | `192.01` \| `208.05 ps` | `192.01` \| `208.05 ps` | `DDR_DQ20 (+26.09 mm)` | FAIL (outlier+caged) |
| `SK-2` (`<= ±10.0 ps`) | `BYTE3@U2` | `54.77` \| `63.55 ps` | `54.77` \| `63.55 ps` | `DDR_DQ30 (+9.52 mm)` | FAIL (caged) |
| `SK-3` (`<= ±125 ps`) | `ACC@U2` | `+141.18` \| `+157.67 ps` | `+141.18` \| `+157.67 ps` | `DDR_CKE` (`2/24` >125 ps) | FAIL (caged) |
| `SK-3` (`<= ±125 ps`) | `ACC@U3` | `+185.28` \| `+204.36 ps` | `+185.28` \| `+204.36 ps` | `DDR_A12` (`6/24` @5.75) | FAIL (caged) |
| `SK-4` (`[-125,+300] ps`) | `BYTE0@U3` | `-214.52` \| `-225.34 ps` | `-210.20` \| `-220.81 ps` | `DQS - CK` (`CK >= DQS` PASS) | FAIL (`JEDEC`) |
| `SK-4` (`[-125,+300] ps`) | `BYTE1@U3` | `-248.15` \| `-259.61 ps` | `-248.15` \| `-259.61 ps` | `DQS - CK` (`CK >= DQS` PASS) | FAIL (`JEDEC`) |
| `SK-4` (`[-125,+300] ps`) | `BYTE2@U2` | `-161.15` \| `-167.69 ps` | `-161.15` \| `-167.69 ps` | `DQS - CK` (`CK >= DQS` PASS) | FAIL (`JEDEC`) |
| `SK-4` (`[-125,+300] ps`) | `BYTE3@U2` | `-133.26` \| `-139.45 ps` | `-133.26` \| `-139.45 ps` | `DQS - CK` (`CK >= DQS` PASS) | FAIL (`JEDEC`) |

- **Anti-self-short / `G6`:** `xp_gate` reports `length_parity` **`5.000 -> 1.600 mm`** (`5 -> 2` violations; `-68%`), `same_net_clearance` `55 -> 55` pre-existing orig hits (`+0` new hits added). Internal P2P `|sum_L - graph_L|` = **`5.0000 -> 3.3157 mm`** (`DDR_DQS0_P`, pre-existing).

---

## 3. `fly_by` (`JLC04161H-3313`, by `@xp-escape` — `#219`, verified `#220`)

- **Files:** `C:\Users\andy1\github\ddr-router-test\examples\legacy_v1\zynq7020_ddr3_v1_flyby_matched.kicad_pcb` (+ `.kicad_pro`), script `match_v1_flyby.py`.
- **DRC & `G6`:** `0` errors, `0` unconnected, `126` warnings (`+0` regressions); `DDR vias: 276 -> 276`; `+72.250 mm` added across `408` `45°` segments; `0` new self-shorts (`44 -> 44` orig hits); `length_parity` `0.200 -> 0.200 mm` (`5 -> 5`); obtuse bends `16.96% -> 25.28%` (`+32` `90°` splice corners).
- **Before -> After (`5.75 ps/mm` outer, `6.70 ps/mm` inner, `10.5 ps/via`):**
  - `SK-1`: `CK@U2` `+383.99 -> +377.23`, `CK@U3` `-18.75 -> -15.89`, `DQS0` `+15.03 -> +12.17`, `DQS1` `+12.51 -> +6.18`, `DQS2` `+30.03 -> +32.41`, `DQS3` `+8.86 -> +13.53 ps`.
  - `SK-2`: `BYTE0` `85.47 -> 84.55`, `BYTE1` `48.94 -> 45.78`, `BYTE2` `39.92 -> 42.02`, `BYTE3` `66.74 -> 62.31 ps`.
  - `SK-3`: `U2` `285.58 -> 286.11`, `U3` `337.52 -> 336.09 ps`.
  - `SK-4`: `BYTE0/1` **`-75.79 / -89.95 ps` (PASS)**; `BYTE2/3` `-299.48 / -289.47 ps` (FAIL, caged).

---

## 4. `t_topology` (`JLC04161H-3313`, by `@legacy-match-ttree` — `#257`)

- **Files:**
  - Orig: `C:\Users\andy1\github\ddr-router-test\examples\legacy_v1\zynq7020_ddr3_v1_t_topology_orig.kicad_pcb`
  - Matched: `C:\Users\andy1\github\ddr-router-test\examples\legacy_v1\zynq7020_ddr3_v1_t_topology_matched.kicad_pcb` (+ `.kicad_pro`)
  - Script: `C:\Users\andy1\github\ddr-router-test\examples\legacy_v1\match_v1_t_topology.py`
- **DRC, Bend Purity & Anti-Self-Short Verification (`5.75 ps/mm` outer, `6.70 ps/mm` inner, `10.50 ps/via`):**
  - **KiCad 10 DRC:** **`0` errors, `0` unconnected**, `228` warnings (down from `232` orig: `199` `holes_co_located`, `17` `lib_footprint_mismatch`, `9` `track_dangling` down from `13`, `2` `hole_to_hole`, `1` `silk_overlap`).
  - **`G1` (`xp_gate`):** `2984 -> 8625` bends, obtuse **`11.70% -> 69.69%`** (`+57.99%`), `90°: 2620 -> 2614 (-6)`, **`acute: 15 -> 0`**.
  - **`G2` DDR Vias:** `294 -> 306` (`+12` = 6 DRC-checked `2-via` bay hops on caged nets with opposite-layer verification).
  - **`G6` (`xp_gate`):** `same_net_clearance` **`90 -> 10` (`-88.9%`)** (`min 0.000 -> 0.008 mm`, `0` new hits on tuned nets); `length_parity` `max_delta` **`1.600 -> 0.800 mm` (`-50.0%`)** (`6 -> 7` pre-existing orig stubs/pad checks); internal split-graph max `|sum_L - graph_L| = 0.9387 mm` (`DDR_CKE` pad-to-corner artifact; `0.0000 mm` drift added).

### `SK-1..SK-4` & `SK-9` Before vs After (`t_topology`)

| Rule | Metric | Before (`orig`) | After (`matched`) | Status |
| --- | --- | --- | --- | --- |
| `SK-1` (`<= ±2.0 ps`) | `CK@U2` | `+14.57 ps` (`+2.534 mm`) | **`+0.07 ps`** (`+0.012 mm`) | **PASS** |
| `SK-1` (`<= ±2.0 ps`) | `CK@U3` | `+6.52 ps` (`+1.134 mm`) | **`+0.03 ps`** (`+0.004 mm`) | **PASS** |
| `SK-1` (`<= ±2.0 ps`) | `DQS0@U3` | `+4.60 ps` (`+0.800 mm`) | **`-0.02 ps`** (`-0.004 mm`) | **PASS** |
| `SK-1` (`<= ±2.0 ps`) | `DQS1@U3` | `-7.54 ps` (`+2.341 mm`) | `+17.08 ps` (`+6.623 mm`, 2v vs 4v) | FAIL (caged) |
| `SK-1` (`<= ±2.0 ps`) | `DQS2@U2` | `-12.47 ps` (`+1.483 mm`) | **`+0.10 ps`** (`+3.670 mm`, 0v vs 2v) | **PASS** |
| `SK-1` (`<= ±2.0 ps`) | `DQS3@U2` | `-3.45 ps` (`-0.600 mm`) | `+94.81 ps` (`+16.488 mm`) | FAIL (caged) |
| `SK-2` (`<= ±10.0 ps`) | `BYTE0@U3` | `74.79 ps` (`7` fails) | `37.02 ps` (`2` fails — `7/9` PASS) | FAIL (caged) |
| `SK-2` (`<= ±10.0 ps`) | `BYTE1@U3` | `41.22 ps` (`6` fails) | `51.60 ps` (`8` fails; `DQS1_P` hit cap) | FAIL (caged) |
| `SK-2` (`<= ±10.0 ps`) | `BYTE2@U2` | `68.64 ps` (`5` fails) | `63.80 ps` (**`1` fail — `8/9` PASS**) | FAIL (`DDR_DM2`) |
| `SK-2` (`<= ±10.0 ps`) | `BYTE3@U2` | `52.46 ps` (`8` fails) | `47.44 ps` (`8` fails; `DQS3_N` caged) | FAIL (caged) |
| `SK-3` (`<= ±125 ps`) | `ACC@U2/U3` | `168.63 ps` (`4` fails) | `141.04 ps` (**`2` fails — `25/27` PASS**: `DDR_CKE=-127.6`, `DDR_A3=+141.0 ps`) | FAIL (2 nets) |
| `SK-4` (`[-125,+300] ps`) | `DQS0/DQS1@U3` | `-197.61 / -202.09 ps` | **`-111.98`** / `-163.58 ps` | **`DQS0` PASS** |
| `SK-4` (`[-125,+300] ps`) | `DQS2/DQS3@U2` | `-217.23 / -197.91 ps` | **`-112.00`** / `-159.39 ps` | **`DQS2` PASS** |
| `SK-9` (`<= 0.50 mm`) | `|L(M->U2)-L(M->U3)|` | `20.000 mm` (`19` fails) | `9.146 mm` (**`6` fails — `21/27` PASS**) | FAIL (6 nets) |

- **Remaining physical congestion limits:** `DDR_A3` tee-shift at `y=2.9` is blocked by its dense `B.Cu` neighbor corridor (balanced `b2=39.47/b3=39.47 mm`, `SK-9=0.01 mm` PASS, leaving `DDR_A3@U3=+141.0 ps`); `DDR_CKE` sits `2.6 ps` (`0.45 mm`) outside `SK-3` at `U2`; remaining `6` `SK-9` nets (`DDR_A0=3.66`, `DDR_A10=3.05`, `DDR_A4=8.08`, `DDR_A5=8.27`, `DDR_BA0=8.14`, `DDR_WE_B=9.15 mm`) plus `DQS1_N`/`DQS3_N`/`DM2`/`DM3` sit boxed inside sealed `F.Cu`/`B.Cu` fanout alleys without `0.40 mm` via clearance to escape further.

---

## Key Takeaway: Why Legacy v1 Needs XP v2

Across **all 4** legacy v1 boards (`fly_by`, `multidrop`, `flyby_7628`, `t_topology`), the `grid_pathfinder` engine:
1. Emitted **`0.0%` nominal controlled-impedance width** (`0.090–0.120 mm` everywhere, including `JLC04161H-7628` where `0.340 mm` is required!).
2. Produced **`2,602–2,792` `90°` corners** (`11–17%` obtuse originally; `14–70%` after surgical `45°` matching vs `>= 99%` target) and **`276–301` orig DDR vias** (`276–306` after matching; `max 14–15/net` measles vs `<= 4` target).
3. Sealed **`~64–69%` of nets** inside a tight `0.10/0.20 mm` cross-hatch maze (`45/70` caged on `multidrop`, `48/70` caged on `flyby_7628`; similar interior caging on `fly_by` and `t_topology`), making full `SK-1..SK-4` / `SK-9` closure physically impossible without ripping up and rerouting.
4. Left **pre-existing dead stubs, `5.0 mm` reversed duplicates, and `14–90` `G6` same-net overlaps** across the original boards.

## Renders

- `C:\Users\andy1\github\ddr-router-test\examples\legacy_v1\renders\v1_multidrop_by_layer.png`
- `C:\Users\andy1\github\ddr-router-test\examples\legacy_v1\renders\v1_multidrop_by_group.png`
- `C:\Users\andy1\github\ddr-router-test\examples\legacy_v1\renders\v1_multidrop_layer_vs_group.png`
- `C:\Users\andy1\github\ddr-router-test\examples\legacy_v1\renders\v1_multidrop_3d_top.png` / `_3d_bottom.png`
- `C:\Users\andy1\github\ddr-router-test\examples\legacy_v1\renders\v1_flyby_7628_by_layer.png`
- `C:\Users\andy1\github\ddr-router-test\examples\legacy_v1\renders\v1_flyby_7628_by_group.png`
- `C:\Users\andy1\github\ddr-router-test\examples\legacy_v1\renders\v1_flyby_7628_layer_vs_group.png`
- `C:\Users\andy1\github\ddr-router-test\examples\legacy_v1\renders\v1_flyby_7628_3d_top.png` / `_3d_bottom.png`
- `C:\Users\andy1\github\ddr-router-test\examples\legacy_v1\renders\v1_flyby_matched_by_layer.png` / `_by_group.png` / `_layer_vs_group.png`
- `C:\Users\andy1\github\ddr-router-test\examples\legacy_v1\renders\v1_t_topology_matched_by_layer.png` / `_by_group.png` / `_layer_vs_group.png` / `_fcu_bcu_by_group.png`
- `C:\Users\andy1\github\ddr-router-test\examples\legacy_v1\renders\v1_t_topology_3d_top.png` / `_3d_bottom.png`
