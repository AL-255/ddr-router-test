# JLCPCB 4-Layer Stackup, Hardware Pinout, and DDR3L Routing Constraints Specification

This document defines the physical stackup models, microstrip impedance calculations, propagation-delay physics, manufacturing limits, target hardware signal groupings, pin-swap rules, timing/skew budgets, and machine-readable constraint schema shared by the manual reference baseline (`baseline/`) and the automated KiCad DDR router (`src/ddr_router/`).

---

## 1. Target Hardware & Low-Layer Design Scope

| Parameter | Specification |
| --- | --- |
| **SoC / Memory Controller** | Xilinx Zynq-7020 (`XC7Z020-CLG400`), PS DDR Bank 502 (dedicated hard memory controller) |
| **Memory Devices** | 2x Micron `MT41K256M16TW-107` (4 Gb DDR3L-1866, 256M x 16, 96-ball TFBGA, 0.80 mm pitch, `8.0 mm x 14.0 mm`) |
| **Bus Organization** | 32-bit DDR3L (4 byte lanes: Byte 0–1 on `U2`, Byte 2–3 on `U3`), single-rank (`CS_B` shared), `VDD/VDDQ = 1.35 V`, `VTT = VREF = 0.675 V` |
| **Operating Rate** | Up to **1066 MT/s** (533 MHz `CK`, Zynq-7020 PS DDR3L maximum); memory silicon rated to 1866 MT/s |
| **Primary Stackup** | JLCPCB 4-layer **`JLC04161H-3313`** (1.60 mm nominal) |
| **Secondary Stackup Preset** | JLCPCB 4-layer **`JLC04161H-7628`** (1.60 mm nominal) |
| **Routing Layers Available** | **2 signal layers only**: `F.Cu` (L1) and `B.Cu` (L4), with solid reference planes on `In1.Cu` (L2 GND) and `In2.Cu` (L3 1.35V PWR / GND) |
| **Supported ACC/CK Topologies** | **Fly-by** (primary baseline), **T-topology**, **Daisy-chain**, **Star**, **Multidrop** (+ Point-to-Point for `DQ`/`DQS`/`DM`) |

Routing a 32-bit DDR3L interface (71 high-speed signal nets) on a 4-layer board with only two routing layers and 0.80 mm pitch BGAs is fundamentally constrained by:
1. **Escape channel density** (strictly 1 trace per 0.80 mm BGA ball/via channel under standard JLCPCB 3.5 mil / 0.09 mm rules).
2. **Crosstalk spacing** (3W–5W spacing outside the BGA escape neckdown consumes substantial horizontal routing pitch on L1/L4).
3. **Via count & return-path continuity** (max 2 vias/net, solid L2 GND and L3 PWR planes without slots, and AC return-current bridging across `L1 <-> L4` transitions).

---

## 2. JLCPCB 4-Layer Stackup Parameters

### 2.1 Primary Preset: `JLC04161H-3313` (1.60 mm)

`JLC04161H-3313` uses thin single-ply `3313` prepreg (`0.0994 mm`) between outer signal layers and inner reference planes. This tight coupling cuts 50 Ω microstrip trace width by more than 2x compared to `7628`, dramatically reducing 3W crosstalk footprints and enabling clean 0.80 mm BGA routing on 4 layers.

| Layer | KiCad Layer | Function | Material | Nominal Thickness | Copper Weight | $E_r$ ($D_k$ @ 1 GHz) | $\tan\delta$ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Solder Mask (Top) | `F.Mask` | Overcoat | LPI Epoxy | `0.015–0.025 mm` (~0.6–1.0 mil) | — | `3.80` | `0.025` |
| **L1 (Top)** | `F.Cu` | **High-speed signal routing** | Electroplated Cu | `0.0350 mm` (1.38 mil) | 1 oz | — | — |
| Prepreg 1 | — | L1–L2 dielectric (`3313 x 1`) | FR-4 3313 | **`0.0994 mm`** (3.91 mil nominal; ~3.5 mil pressed) | — | **`4.05`** | `0.020` |
| **L2 (Inner 1)** | `In1.Cu` | **Solid GND reference plane** | Rolled/ED Cu | `0.0152 mm` (0.60 mil) | 0.5 oz | — | — |
| Core | — | Central rigid core | FR-4 Core | **`1.2650 mm`** (49.8 mil) | — | **`4.60`** | `0.020` |
| **L3 (Inner 2)** | `In2.Cu` | **1.35 V `VDDQ` PWR + GND reference plane** | Rolled/ED Cu | `0.0152 mm` (0.60 mil) | 0.5 oz | — | — |
| Prepreg 2 | — | L3–L4 dielectric (`3313 x 1`) | FR-4 3313 | **`0.0994 mm`** (3.91 mil) | — | **`4.05`** | `0.020` |
| **L4 (Bottom)** | `B.Cu` | **High-speed signal routing** | Electroplated Cu | `0.0350 mm` (1.38 mil) | 1 oz | — | — |
| Solder Mask (Bot) | `B.Mask` | Overcoat | LPI Epoxy | `0.015–0.025 mm` | — | `3.80` | `0.025` |
| **Total Stackup** | — | Nominal finished thickness | — | **`~1.564 mm`** copper+dielectric (`~1.60 mm` w/ mask) | — | — | — |

### 2.2 Secondary Preset: `JLC04161H-7628` (1.60 mm)

`JLC04161H-7628` uses thicker `7628` prepreg (`0.2104 mm`). It yields wider, lower-loss traces and easier etching for 100 Ω differential pairs, at the cost of >2x wider 3W routing channels.

| Layer | KiCad Layer | Material | Nominal Thickness | Copper Weight | $E_r$ ($D_k$) |
| --- | --- | --- | --- | --- | --- |
| **L1 (Top)** | `F.Cu` | Electroplated Cu | `0.0350 mm` | 1 oz | — |
| Prepreg 1 | — | FR-4 `7628 x 1` | **`0.2104 mm`** (8.28 mil) | — | **`4.40`** |
| **L2 (Inner 1)** | `In1.Cu` | Solid GND Plane | `0.0152 mm` | 0.5 oz | — |
| Core | — | FR-4 Core | **`1.0650 mm`** (41.9 mil) | — | **`4.60`** |
| **L3 (Inner 2)** | `In2.Cu` | 1.35 V PWR / GND Plane | `0.0152 mm` | 0.5 oz | — |
| Prepreg 2 | — | FR-4 `7628 x 1` | **`0.2104 mm`** (8.28 mil) | — | **`4.40`** |
| **L4 (Bottom)** | `B.Cu` | Electroplated Cu | `0.0350 mm` | 1 oz | — |
| **Total Stackup** | — | Nominal finished thickness | **`~1.586 mm`** (`~1.60 mm` w/ mask) | — | — |

### 2.3 Reference Plane Strategy on 4 Layers

- **L1 (`F.Cu`) traces** reference **L2 (`In1.Cu`)**, which MUST be an unbroken solid `GND` plane across the entire Zynq–DRAM–VTT region.
- **L4 (`B.Cu`) traces** reference **L3 (`In2.Cu`)**. Because L3 carries the `1.35 V` DDR3L `VDDQ`/`VCCO_DDR` plane (and optionally a `GND` pour outside the DDR power island, plus a localized `VTT` 0.675 V island strictly under the VTT termination resistors—never under high-speed traces):
  1. Every L4 DDR trace MUST remain entirely over a single continuous reference copper region on L3 (do NOT cross the `1.35 V` / `GND` plane split!).
  2. Every `L1 <-> L4` signal via transitions its return current between L2 (`GND`) and L3 (`1.35 V` or `GND`). Therefore, every `L1 <-> L4` signal via MUST have either:
     - a **GND stitching via** within `<= 1.5 mm` (where L3 is `GND`), OR
     - a low-ESL `0402` **`100 nF` decoupling capacitor** bridging L2 (`GND`) to L3 (`1.35 V`) within `<= 2.0 mm` (where L3 is `1.35 V`), providing a low-impedance AC return path at DDR3 edge frequencies ($f_{\text{knee}} \approx 0.5 / t_r \approx 2.5\text{ GHz}$).

---

## 3. Microstrip Impedance Models, Trace Widths & 3W Clearance Tables

### 3.1 Analytical Microstrip Equations

For an outer-layer microstrip of physical width $w$, copper thickness $t$, dielectric height $h$, substrate permittivity $\varepsilon_r$, and solder mask ($\varepsilon_{r,\text{sm}} \approx 3.8$, thickness $t_{\text{sm}} \approx 0.015\text{–}0.025\text{ mm}$), the router computes characteristic impedance using Hammerstad–Jensen finite-thickness equations with coated-microstrip correction:

1. **Effective width** (accounting for finite copper thickness $t$):
   $$w_e = w + \frac{t}{\pi} \ln\!\left(\frac{4e}{\sqrt{(t/h)^2 + \left(\frac{1}{\pi(w/t + 1.1)}\right)^2}}\right), \qquad u = \frac{w_e}{h}$$

2. **Bare microstrip effective permittivity** $\varepsilon_{\text{eff,bare}}$:
   $$a(u) = 1 + \frac{1}{49}\ln\!\left(\frac{u^4 + (u/52)^2}{u^4 + 0.432}\right) + \frac{1}{18.7}\ln\!\left(1 + (u/18.1)^3\right)$$
   $$b(\varepsilon_r) = 0.564\left(\frac{\varepsilon_r - 0.9}{\varepsilon_r + 3.0}\right)^{0.053}$$
   $$\varepsilon_{\text{eff,bare}} = \frac{\varepsilon_r + 1}{2} + \frac{\varepsilon_r - 1}{2}\left(1 + \frac{10}{u}\right)^{-a(u)b(\varepsilon_r)}$$

3. **Bare single-ended impedance** $Z_{0,\text{bare}}$:
   $$f(u) = 6 + (2\pi - 6)\exp\!\left(-\left(\frac{30.666}{u}\right)^{0.7528}\right)$$
   $$Z_{0,\text{bare}} = \frac{60}{\sqrt{\varepsilon_{\text{eff,bare}}}} \ln\!\left(\frac{f(u)}{u} + \sqrt{1 + \left(\frac{2}{u}\right)^2}\right)$$

4. **Solder-mask coated correction** (calibrated to 2D BEM field solvers / JLCPCB impedance calculator, lowering $Z_0$ by ~3.5–5.5% and raising $\varepsilon_{\text{eff}}$ by ~0.18–0.30 on thin 3313 prepreg):
   $$\varepsilon_{\text{eff,sm}} = \varepsilon_{\text{eff,bare}} + \Delta\varepsilon_{\text{sm}}, \qquad Z_{0,\text{sm}} \approx Z_{0,\text{bare}} \sqrt{\frac{\varepsilon_{\text{eff,bare}}}{\varepsilon_{\text{eff,sm}}}}$$

5. **Edge-coupled differential impedance** $Z_{\text{diff}}$ (for intra-pair edge-to-edge gap $s$):
   $$Z_{\text{diff}} \approx 2 Z_{0,\text{sm}} \left(1 - 0.48 \exp\!\left(-0.96 \frac{s}{h}\right)\right)$$
   (Note: in `src/ddr_router/config/`, exact JLCPCB field-solver lookup tables override the closed-form approximation for built-in presets, while the analytical equations handle arbitrary user stackups.)

### 3.2 Calibrated Trace Geometries (`JLC04161H-3313` vs `JLC04161H-7628`)

> **Impedance Target Note (50 Ω / 100 Ω vs UG933 40 Ω / 80 Ω):**
> The primary project baseline uses **50 Ω single-ended / 100 Ω differential** (matching standard JEDEC DDR3/3L and 49.9 Ω VTT termination while maximizing 4-layer 3W routing density). Xilinx **UG933 Table 5-10** also specifies an alternative **40 Ω SE / 80 Ω diff** ($\pm 10\%$) profile for Zynq-7000 PS DDR; both profiles are supported as first-class presets in the YAML schema below.

| Stackup Preset | Impedance Profile | Target SE $Z_0$ | SE Trace Width $W_{\text{se}}$ | Target Diff $Z_{\text{diff}}$ | Diff Trace Width $W_{\text{diff}}$ | Diff Gap $S_{\text{diff}}$ | Coated $\varepsilon_{\text{eff}}$ | Delay $t_{pd}$ (SE / Diff) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **`JLC04161H-3313`** *(Primary)* | **50 Ω / 100 Ω** *(Baseline)* | `50 Ω` (±10%) | **`0.140 mm`** (5.51 mil) | `100 Ω` (±10%) | **`0.120 mm`** (4.72 mil) | **`0.180 mm`** (7.09 mil) | `3.30` | **`6.06 ps/mm`** / `5.90 ps/mm` |
| `JLC04161H-3313` *(UG933 Alt)* | 40 Ω / 80 Ω | `40 Ω` (±10%) | `0.215 mm` (8.46 mil) | `80 Ω` (±10%) | `0.175 mm` (6.89 mil) | `0.150 mm` (5.91 mil) | `3.39` | `6.14 ps/mm` / `5.98 ps/mm` |
| **`JLC04161H-7628`** *(Secondary)* | **50 Ω / 100 Ω** | `50 Ω` (±10%) | **`0.340 mm`** (13.39 mil) | `100 Ω` (±10%) | **`0.200 mm`** (7.87 mil) | **`0.180 mm`** (7.09 mil) | `3.45` | **`6.20 ps/mm`** / `6.04 ps/mm` |
| `JLC04161H-7628` *(UG933 Alt)* | 40 Ω / 80 Ω | `40 Ω` (±10%) | `0.470 mm` (18.50 mil) | `80 Ω` (±10%) | `0.300 mm` (11.81 mil) | `0.180 mm` (7.09 mil) | `3.53` | `6.27 ps/mm` / `6.11 ps/mm` |

> **Important JLC04161H-3313 Manufacturing Trap Avoided:**
> Attempting 100 Ω differential on `JLC04161H-3313` with a tight `5 mil` (`0.127 mm`) gap forces individual trace widths down to `~3.42 mil` (`0.087 mm`), which **violates** JLCPCB's `3.5 mil` (`0.090 mm`) standard minimum trace width. Using **`W_diff = 0.120 mm` (4.72 mil) with `S_diff = 0.180 mm` (7.09 mil)** achieves ~100 Ω differential while staying **33% above** JLCPCB's minimum trace width and preserving clean fabrication tolerances.

### 3.3 3W / kW Crosstalk Clearance Tables

**Convention:** For trace width $W$, the **$kW$ rule** specifies a **center-to-center (C2C)** pitch of $k \cdot W$, which corresponds to an **edge-to-edge (E2E) copper clearance** of $(k - 1) \cdot W$:
$$S_{\text{E2E}}(k) = (k - 1) \cdot W_{\text{ref}}, \qquad P_{\text{C2C}}(k) = k \cdot W_{\text{ref}}$$
For two traces of different widths $W_1, W_2$ with class multiplier $k = \max(k_1, k_2)$, the required edge-to-edge clearance is:
$$S_{\text{E2E}}(n_1, n_2) = (k - 1) \cdot \max(W_1, W_2)$$

#### Spacing Table — `JLC04161H-3313` (50 Ω / 100 Ω Baseline, $W_{\text{se}} = 0.140\text{ mm}$)

| Signal Pair / Interaction Class | Rule ($kW$ C2C) | Edge-to-Edge Multiplier | Min E2E Clearance (mm) | Min C2C Pitch (mm) | Notes |
| --- | --- | --- | --- | --- | --- |
| **Intra-group SE–SE** (`DQ-DQ` same byte, `ACC-ACC`) | **3W** | `2W` | **`0.280 mm`** | `0.420 mm` | Primary 3W rule (~70% crosstalk reduction vs 1W) |
| **Inter-group SE–SE** (Byte $i$ to Byte $j$, Byte to ACC) | **4W** | `3W` | **`0.420 mm`** | `0.560 mm` | Prevents cross-byte & ACC-to-DQ switching noise |
| **`DQS_P/N` pair to any `DQ`/`DM`/other net** | **4W** | `3W` | **`0.420 mm`** | `0.560 mm` | Measured from outer edges of `DQS` legs |
| **`CK_P/N` pair to any other net** | **5W** | `4W` | **`0.560 mm`** | `0.700 mm` | Maximum clock isolation (minimize jitter) |
| **Meander self-spacing** (adjacent legs of same serpentine) | **>= 3W** (pref 3.5W–4W) | `>= 2W` (pref `2.5–3W`) | **`>= 0.280 mm`** (pref `0.350–0.420 mm`) | `>= 0.420 mm` | Prevents self-coupling phase velocity speedup |
| **Intra-pair diff (`P` to `N` of same pair)** | Coupled $S_{\text{diff}}$ | — | **`0.180 mm`** (fixed) | `0.300 mm` | Controlled 100 Ω differential coupling |
| **BGA Escape Neckdown** (inside BGA courtyard + 0.5 mm collar, length `<= 2.5 mm`) | Neckdown exception | — | **`0.100 mm`** | `0.200 mm` | Uses `W_neck = 0.100 mm` strictly inside BGA pin field |

#### Spacing Table — `JLC04161H-7628` (50 Ω / 100 Ω Preset, $W_{\text{se}} = 0.340\text{ mm}$)

| Signal Pair / Interaction Class | Rule ($kW$ C2C) | Min E2E Clearance (mm) | Min C2C Pitch (mm) |
| --- | --- | --- | --- |
| Intra-group SE–SE (`DQ-DQ`, `ACC-ACC`) | 3W (`2W` E2E) | `0.680 mm` | `1.020 mm` |
| Inter-group SE–SE / `DQS`-to-`DQ` | 4W (`3W` E2E) | `1.020 mm` | `1.360 mm` |
| `CK_P/N`-to-any | 5W (`4W` E2E) | `1.360 mm` | `1.700 mm` |
| BGA Escape Neckdown (strictly inside BGA field, `<= 3.0 mm`) | Neckdown (`W_neck = 0.120 mm`) | `0.100 mm` | `0.220 mm` |

---

## 4. Propagation Velocity, Flight Time, and Via Z-Delay Physics

### 4.1 Trace Propagation Delay ($t_{pd}$)

With $c_0 = 299.792458\text{ mm/ns}$:
$$v_p = \frac{c_0}{\sqrt{\varepsilon_{\text{eff}}}}, \qquad t_{pd} = \frac{1000}{v_p} = \frac{\sqrt{\varepsilon_{\text{eff}}}}{0.299792}\ \text{ps/mm}$$

- **`JLC04161H-3313` (L1 `F.Cu` and L4 `B.Cu`, symmetric 3313 prepreg)**:
  - Single-ended microstrip (`W = 0.140 mm`): $\varepsilon_{\text{eff,sm}} \approx 3.30 \Rightarrow v_p \approx 165.0\text{ mm/ns} \Rightarrow \mathbf{t_{pd,\text{se}} = 6.06\text{ ps/mm}}$.
  - Differential odd-mode microstrip (`W = 0.120 mm, S = 0.180 mm`): odd-mode fields spend slightly more energy in air/solder mask ($\varepsilon_{\text{eff,odd}} \approx 3.12 \Rightarrow v_{p,\text{odd}} \approx 169.7\text{ mm/ns} \Rightarrow \mathbf{t_{pd,\text{diff}} = 5.90\text{ ps/mm}}$). Accounting for this ~2.6% velocity difference prevents systematic skew error when matching long SE traces (`ACC`) against differential `CK`.
- **`JLC04161H-7628` (L1 & L4)**:
  - Single-ended (`W = 0.340 mm`): $\varepsilon_{\text{eff,sm}} \approx 3.45 \Rightarrow v_p \approx 161.4\text{ mm/ns} \Rightarrow \mathbf{t_{pd,\text{se}} = 6.20\text{ ps/mm}}$.
  - Differential odd-mode (`W = 0.200 mm, S = 0.180 mm`): $\mathbf{t_{pd,\text{diff}} = 6.04\text{ ps/mm}}$.

### 4.2 Through-Hole Via Z-Delay Model

On a 1.60 mm 4-layer PCB, an `L1 <-> L4` through-hole via (`0.20 mm` drill / `0.40 mm` pad, `0.70 mm` anti-pad) traverses the full board height $H_{\text{pcb}} = 1.60\text{ mm}$:
1. **Z-axis barrel propagation time** through the FR-4 core ($\varepsilon_{r,\text{core}} \approx 4.6$):
   $$t_{\text{barrel}} = \frac{H_{\text{pcb}} \sqrt{\varepsilon_{r,\text{core}}}}{c_0} = \frac{1.60 \times 2.145}{0.299792} \approx 11.45\text{ ps}$$
2. **Lumped-element equivalent delay** ($L_{\text{via}} \approx 0.90\text{ nH}$, $C_{\text{via}} \approx 0.32\text{ pF}$ for `0.20/0.40 mm` via with `0.70 mm` anti-pad):
   $$t_{\text{via,eff}} \approx \mathbf{10.5\text{ ps / via}} \quad (\approx \mathbf{1.73\text{ mm}} \text{ equivalent L1/L4 microstrip length on 3313})$$

**Critical Via Rules:**
- **Hard Via Cap**: Strictly **`<= 2` vias per DDR signal net** (`0` vias for L1-only signals; `2` vias for `L1 -> L4 -> L1` signals).
- **Intra-Byte Via Parity**: Whenever feasible, match the via count across all 11 nets of a byte lane (`DQ[7:0]`, `DM`, `DQS_P/N`) so first-order via delay and impedance discontinuity cancel out. When mixed via counts are unavoidable (e.g., 0-via vs 2-via within a byte lane), the length-tuning engine MUST include $N_{\text{via}} \cdot 10.5\text{ ps}$ in flight-time equalization!
- **Differential Via Symmetry**: Both legs of a differential pair (`CK_P/N`, `DQS_P/N`) MUST transition layers together with identical via count (`0` or `2` each), placed symmetrically side-by-side (`<= 0.80 mm` pair via pitch) with paired GND return vias.

---

## 5. JLCPCB 4-Layer Manufacturing & 0.80 mm BGA Escape Rules

### 5.1 JLCPCB Standard 4-Layer Capabilities (No Special-Process Surcharge)

| DFM Parameter | JLCPCB 4-Layer Minimum | Project Baseline Design Rule | Margin |
| --- | --- | --- | --- |
| Min outer trace width (1 oz) | `0.090 mm` (3.5 mil) | `0.100 mm` (neckdown) / `0.140 mm` (SE) / `0.120 mm` (diff) | `+11%` to `+55%` |
| Min outer trace-to-trace clearance | `0.090 mm` (3.5 mil) | `0.100 mm` (neckdown) / `0.280 mm` (3W) | `+11%` to `+211%` |
| Min via drill diameter | `0.200 mm` (7.9 mil) | **`0.200 mm`** | At standard min |
| Min via pad diameter (for 0.20 mm drill) | `0.350 mm` (0.40 mm recommended) | **`0.400 mm`** (`0.100 mm` annular ring) | Safe standard tier |
| Via hole-to-inner-plane clearance | `0.200–0.254 mm` | **`0.250 mm`** (`0.700 mm` anti-pad on L2/L3) | Preserves copper web |
| BGA pad size (0.80 mm pitch) | `0.35–0.40 mm` NSMD | **`0.380 mm` NSMD** (0.05 mm mask expansion) | IPC-7351B compliant |
| Board edge to copper clearance | `0.300 mm` | `0.500 mm` | `+67%` |
| Solder mask bridge minimum | `0.080–0.100 mm` | `0.100 mm` (`0.42 mm` pad gap on BGA) | Full mask dams |

### 5.2 0.80 mm Pitch BGA Escape Geometry Verification

Both the `XC7Z020-CLG400` (`20 x 20` grid, `17 x 17 mm`) and `MT41K256M16TW-107` (`16 x 9` grid with empty cols 4–6, `8 x 14 mm`) use **$P = 0.80\text{ mm}$ ball pitch**:

1. **L1 Routing Channel Between Adjacent BGA Pads** (`0.38 mm` NSMD pads):
   - Edge-to-edge gap = $0.80 - 0.38 = \mathbf{0.420\text{ mm}}$.
   - **1 trace (`W_neck = 0.100 mm`)**: clearance each side = $(0.420 - 0.100)/2 = \mathbf{0.160\text{ mm}}$ (`> 0.100 mm`, PASS). Even a full-width `0.140 mm` SE trace has `0.140 mm` clearance each side!
   - **2 traces**: requires $2(0.090) + 3(0.090) = 0.450\text{ mm} > 0.420\text{ mm}$ (**IMPOSSIBLE** on standard JLC rules). Therefore, the router enforces **strictly 1 trace per BGA channel**.
2. **Diagonal Dogbone Via Geometry** (`0.20 mm` drill / `0.40 mm` pad centered in `0.80 x 0.80 mm` cell):
   - Center-to-center distance from BGA pad to via = $0.80\sqrt{2}/2 = \mathbf{0.5657\text{ mm}}$.
   - Edge-to-edge pad-to-via clearance = $0.5657 - (0.190 + 0.200) = \mathbf{0.1757\text{ mm}}$ (~6.9 mil, **PASS**).
3. **L4 Routing Channel Between Adjacent Dogbone Vias** (`0.40 mm` via pads at `0.80 mm` pitch):
   - Edge-to-edge gap = $0.80 - 0.40 = \mathbf{0.400\text{ mm}}$.
   - **1 trace (`W_neck = 0.100 mm`)**: clearance each side = `0.150 mm` (**PASS**). Full `0.140 mm` trace: `0.130 mm` clearance each side (**PASS**).
4. **L2/L3 Reference Plane Web Integrity Under BGA**:
   - With `0.20 mm` drill and `0.25 mm` hole-to-plane clearance, anti-pad diameter = `0.700 mm`.
   - Copper web remaining between two adjacent dogbone vias on `0.80 mm` pitch = $0.800 - 0.700 = \mathbf{0.100\text{ mm}}$, preserving continuous reference plane return paths under the BGA instead of merging into a solid plane void.
5. **Dogbone vs Via-in-Pad (VIPPO)**:
   - Default is **dogbone fanout** (zero extra fabrication cost on JLCPCB 4-layer). Via-in-pad (`via_in_pad: true` in config) is supported optionally for users ordering JLCPCB epoxy-filled plated-over vias (VIPPO).

---

## 6. Hardware Signal Grouping, Pin-Swap Rules & DDR3L Skew Budgets

### 6.1 Complete 32-Bit DDR3L Signal Inventory (71 High-Speed Signal Nets)

| Group ID | Net Class | Signals | Count | Topology | Termination |
| --- | --- | --- | --- | --- | --- |
| `BYTE0` | `DDR_DQ` / `DDR_DQS` | `DDR_DQ[7:0]`, `DDR_DM0`, `DDR_DQS0_P`, `DDR_DQS0_N` | 11 | Point-to-Point (`U1 <-> U2` Lower) | On-Die (ODT / DCI) |
| `BYTE1` | `DDR_DQ` / `DDR_DQS` | `DDR_DQ[15:8]`, `DDR_DM1`, `DDR_DQS1_P`, `DDR_DQS1_N` | 11 | Point-to-Point (`U1 <-> U2` Upper) | On-Die (ODT / DCI) |
| `BYTE2` | `DDR_DQ` / `DDR_DQS` | `DDR_DQ[23:16]`, `DDR_DM2`, `DDR_DQS2_P`, `DDR_DQS2_N` | 11 | Point-to-Point (`U1 <-> U3` Lower) | On-Die (ODT / DCI) |
| `BYTE3` | `DDR_DQ` / `DDR_DQS` | `DDR_DQ[31:24]`, `DDR_DM3`, `DDR_DQS3_P`, `DDR_DQS3_N` | 11 | Point-to-Point (`U1 <-> U3` Upper) | On-Die (ODT / DCI) |
| `ADDR_BA` | `DDR_ACC` | `DDR_A[14:0]`, `DDR_BA[2:0]` | 18 | Configurable (Fly-by default) | `49.9 Ω` 1% to `VTT` (0.675 V) |
| `CMD_CTRL` | `DDR_ACC` | `DDR_RAS_B`, `DDR_CAS_B`, `DDR_WE_B`, `DDR_CS_B`, `DDR_CKE`, `DDR_ODT` | 6 | Configurable (Fly-by default) | `49.9 Ω` 1% to `VTT` (0.675 V) |
| `CLOCK` | `DDR_CK` | `DDR_CK_P`, `DDR_CK_N` | 2 (1 pair) | Configurable (Fly-by default) | Split `49.9 Ω + 49.9 Ω` + `10 nF` AC cap to `GND`/`VDDQ` (or `100 Ω` diff) |
| `ASYNC_RST` | `DDR_RST` | `DDR_DRST_B` (`RESET#`) | 1 | Multidrop / Fly-by (`U1 -> U2, U3`) | `4.7 kΩ` pull-down to `GND` (no VTT; no tight CK skew) |
| **Total DDR Signals** | — | — | **71** | 44 P2P + 24 ACC + 2 CK + 1 RST | — |

**Non-high-speed DDR support pins** (also present on `U1`, `U2`, `U3`):
- Zynq DCI calibration: `PS_DDR_VRP` (`80.6 Ω` 1% to `GND`), `PS_DDR_VRN` (`80.6 Ω` 1% to `VCCO_DDR` 1.35 V).
- DRAM ZQ calibration: `U2.ZQ` and `U3.ZQ` (each `240 Ω` 1% to `GND`).
- Reference voltage: `VREFCA`, `VREFDQ` (`0.675 V`, decoupled with `0.1 uF` local to each pin, wide `>= 0.30 mm` trace isolated by `>= 0.50 mm` from high-speed nets).
- Power/Ground: `VCCO_DDR` / `VDD` / `VDDQ` (`1.35 V`) and `VSS` / `VSSQ` (`GND`).

### 6.2 Legal Pin-Swap Rules (Xilinx Zynq-7020 PS DDR3L, UG933)

| Swap Type | Allowed on Zynq-7020 PS DDR3L? | Exact Rule & Constraints |
| --- | --- | --- |
| **Intra-byte `DQ` bit swap** (e.g., `DQ[0..7]` permuted within Byte 0) | **YES (Allowed)** | Any permutation of the 8 `DQ` pins **strictly within the same byte lane** (`DQ[0:7]`, `DQ[8:15]`, `DQ[16:23]`, or `DQ[24:31]`). Because Vivado fixes Zynq PS pin names, swaps are realized in the schematic/PCB netlist. Data written and read back is bit-identical; Zynq PS DDR3 training supports per-byte deskew. *(Note: Forbidden on LPDDR2.)* |
| **`DM` swapped with `DQ`** | **NO (Forbidden)** | `DM` (`LDM`/`UDM`) is a dedicated write-mask input pin on the DRAM; it MUST always connect from Zynq `PS_DDR_DM[b]` to the corresponding DRAM `LDM`/`UDM` of that byte lane. |
| **`DQS_P/N` swapped with `DQ` or polarity inverted** | **NO (Forbidden)** | `DQS_P` must connect to `LDQS`/`UDQS` and `DQS_N` to `LDQS#`/`UDQS#` of the same byte lane. |
| **Cross-byte `DQ` bit swap** (e.g., `DQ[2]` <-> `DQ[10]`) | **NO (Forbidden)** | Violates byte-lane strobe capture domain (`DQS0` vs `DQS1`). |
| **Whole byte-lane swap** (e.g., Byte 0 <-> Byte 1 on `U2`, or Byte 0/1 <-> Byte 2/3) | **YES (Conditional)** | Allowed **only** if all 11 signals `{DQ[7:0], DM, DQS_P, DQS_N}` move together as an atomic bundle and ECC is disabled. Must update Vivado board delay parameters (`PCW_UIPARAM_DDR_BOARD_DELAY0..3`) to reflect physical byte-to-chip order for write leveling! |
| **Address / Bank / Command / Control / Clock swap** | **NO (Forbidden)** | Single-rank x16 DDR3L uses fixed `A[14:0]`, `BA[2:0]`, `RAS/CAS/WE/CS/CKE/ODT`, `CK_P/N`. |

### 6.3 DDR3L Flight-Time & Physical Length Skew Budgets

Flight-time matching MUST include **die-to-ball package delays** (when provided in CSV), **trace propagation delay** ($t_{pd,\text{se}}$ vs $t_{pd,\text{diff}}$), and **via z-delay** ($N_{\text{via}} \cdot 10.5\text{ ps}$):
$$T_{\text{total}}(n, \text{sink}) = T_{\text{pkg,src}}(n) + \sum_{s \in \text{path}(n,\text{sink})} \ell_s \cdot t_{pd}(\text{layer}_s, \text{mode}_s) + N_{\text{via}} \cdot t_{\text{via}} + T_{\text{pkg,sink}}(n)$$

| Constraint ID | Timing / Skew Metric | UG933 / JEDEC Spec (ps) | Equiv. Length on `3313` (mm) | Baseline Target (mm) | Enforcement Formula |
| --- | --- | --- | --- | --- | --- |
| `SK-1` | **Intra-pair diff skew** (`CK_P` vs `CK_N`, `DQS_P` vs `DQS_N`) | **`<= ±2.0 ps`** (max ±5 ps) | `<= ±0.34 mm` | **`<= ±0.25 mm`** | $\|T(P) - T(N)\| \le 2.0\text{ ps}$ |
| `SK-2` | **Intra-byte `DQ`/`DM` to `DQS`** (per byte lane $b \in \{0..3\}$) | **`<= ±10.0 ps`** (UG933 Table 5-9) | `<= ±1.65 mm` | **`<= ±1.00 mm`** | $\|T(\text{DQ}_i) - T(\text{DQS}_b)\| \le 10.0\text{ ps}$ |
| `SK-3` | **`ACC` to `CK` at each DRAM** ($U_k$, all 24 clocked ACC nets) | **`<= ±10.0 ps`** (UG933 Table 5-9; relaxed ±25 ps <=800 MT/s) | `<= ±1.65 mm` | **`<= ±1.20 mm`** | $\forall k:\ \|T(\text{ACC}_m, U_k) - T(\text{CK}, U_k)\| \le 10.0\text{ ps}$ |
| `SK-4` | **Write-leveling `CK` vs `DQS`** (per byte lane $b$ on chip $c$) | **`T_CK(c) >= T_DQS(b)`** (max `+500 ps`) | `L_CK >= L_DQS` (`+0` to `+80 mm`) | `+5` to `+35 mm` | $0 \le T(\text{CK}, c) - T(\text{DQS}_b) \le 500\text{ ps}$ |
| `SK-5` | **Byte-to-byte `DQS` spread** (same DRAM chip) | `<= 250 ps` (write-leveling range) | `<= 41 mm` | `<= 15 mm` | $\max_b T(\text{DQS}_b) - \min_b T(\text{DQS}_b) \le 250\text{ ps}$ |
| `SK-6` | **Max absolute trace delay** (Zynq-7020 PS DDR3L) | `<= 850 ps` (`DQ/DQS`), `<= 1200 ps` (`ACC/CK`) | `<= 140 mm` / `<= 198 mm` | `<= 75 mm` / `<= 95 mm` | Limits attenuation & ISI on FR-4 |
| `SK-7` | **Fly-by tap stub length** (trunk to DRAM ball) | — | **`<= 2.0 mm`** (ideal `<= 1.0 mm`) | `<= 1.5 mm` | Suppresses stub ringing |
| `SK-8` | **VTT termination distance** past last DRAM (`U3`) | — | **`<= 12.0 mm`** (ideal `<= 8.0 mm`) | `<= 10.0 mm` | Keeps end-of-line stub electrically short |
| `SK-9` | **T-topology / Star branch symmetry** (`M -> U2` vs `M -> U3`) | `<= ±3.0 ps` | `<= ±0.50 mm` | `<= ±0.40 mm` | Required when `topology.mode` is `t_topology` or `star` |

### 6.4 Multi-Chip Topology Specifications (User-Selectable)

The automated router supports five user-selectable topologies for the shared `ADDR_BA`, `CMD_CTRL`, and `CLOCK` groups:

| Topology | Routing Graph Structure | Termination | Key Geometric Constraints | Write Leveling Required? | Best Use Case / 4-Layer Trade-off |
| --- | --- | --- | --- | --- | --- |
| **`fly_by`** *(Primary)* | Monotonic trunk `U1 -> U2 -> U3 -> VTT` with ultra-short taps | Parallel `49.9 Ω` to `VTT` at end of chain | Stub `<= 2.0 mm`, VTT `<= 12 mm` past `U3`, `ACC` matched to `CK` at **every** chip | **Yes** (`CK >= DQS`) | **Best SI at >=1066 MT/s**; cleanest planar bus on 4 layers; JEDEC standard for DDR3/3L |
| **`t_topology`** | Shared trunk `U1 -> M`, symmetric split `M -> U2` and `M -> U3` | Optional series/parallel or ODT; symmetric VTT optional at both leaves | Branch balance `\|L(M->U2) - L(M->U3)\| <= 0.5 mm`, matched across all 26 ACC+CK nets | Optional (matched flight time) | Equal arrival time at `U2`/`U3`; good for 2-chip DDR3 <=1066 MT/s; doubles branch congestion near split `M` |
| **`daisy_chain`** | Direct pin-to-pin `U1 -> U2_ball -> U3_ball` (zero separate stub) | Optional end VTT after `U3` | Direct pad-in / pad-out or dogbone-via-in/out; `ACC` matched to `CK` per chip | **Yes** (`CK >= DQS`) | Lowest stub inductance; requires careful 2-via budget management on 4 layers |
| **`star`** | Central hub `H` near midpoint between `U1` and `{U2, U3}` with equal spokes | Source series resistor (`22–33 Ω`) near `U1` or hub | Spoke balance `<= 0.5 mm`; hub area congestion high for 26 nets | Optional | Multi-chip symmetric arrival (`>=2` DRAMs); higher reflection at hub -> best `<= 800 MT/s` |
| **`multidrop`** | Minimum-wirelength spine + tapped drops (`U1 -> trunk -> taps`) | Optional far-end pull/VTT | Configurable max stub (`<= 5.0 mm` for slow nets like `DRST_B`, `<= 2.0 mm` for ACC) | Dependent on order | Ideal default for async `DRST_B` and low-speed control buses |

---

## 7. Shared Baseline Design Parameters (Synchronized with `baseline/`)

The manual reference board (`baseline/zynq7020_ddr3_baseline.kicad_pcb`) and the default automated router configuration share the following locked parameters so benchmarking is strictly apples-to-apples:

### 7.1 Locked Electrical, Geometry & DFM Parameters

| Parameter | Locked Value | Notes |
| --- | --- | --- |
| **Stackup** | `JLC04161H-3313` (4-layer, 1.60 mm) | `F.Cu` (sig), `In1.Cu` (`GND`), `In2.Cu` (1.35 V `VDD_DDR` + `VTT`/`VREF` island), `B.Cu` (sig) |
| **Topology** | `fly_by` (ACC/CK `U1 -> U2 -> U3 -> R_VTT`) + `point_to_point` (DQ/DQS/DM) | Baseline ground-truth topology |
| **50 Ω SE Trace Width** | **`0.140 mm`** | `DQ`, `DM`, `A[14:0]`, `BA[2:0]`, `RAS/CAS/WE/CS/CKE/ODT`, `DRST_B` |
| **100 Ω Diff Width / Gap** | **`0.120 mm` / `0.180 mm`** | `CK_P/N`, `DQS[3:0]_P/N` |
| **BGA Neckdown Width / Clear** | **`0.100 mm` / `0.100 mm`** | Strictly inside BGA courtyard + 0.5 mm collar (`<= 2.5 mm` length) |
| **3W / 4W / 5W Clearances (E2E)** | **`0.280 mm` / `0.420 mm` / `0.560 mm`** | Intra-group 3W / inter-group & DQS 4W / CK 5W |
| **Signal & Stitching Via** | **`0.200 mm` drill / `0.400 mm` pad** | `0.250 mm` inner-plane hole clearance (`0.700 mm` anti-pad) |
| **BGA Pad Diameter** | **`0.380 mm` NSMD** | Both `XC7Z020-CLG400` and `MT41K256M16TW-107` (0.80 mm pitch) |
| **Max Vias per DDR Net** | **`2`** | `0` for L1-only; `2` for `L1 -> L4 -> L1`; GND/cap return path `<= 1.5–2.0 mm` |
| **Propagation & Via Delay** | **`6.06 ps/mm`** (SE), `5.90 ps/mm` (Diff), **`10.5 ps/via`** | Used for flight-time closure |
| **Skew Targets** | Diff `<= ±0.25 mm`, DQ-DQS `<= ±1.0 mm`, ACC-CK `<= ±1.2 mm`, `CK >= DQS` | Tighter than UG933 ±10 ps (±1.65 mm) for safety margin |

### 7.2 Locked Baseline Board Outline & Component Placement

All active ICs and passives are placed on `F.Cu` (KiCad screen coordinates, origin top-left `(0, 0)`):

| Reference / Feature | Value / Part | Center `(X, Y)` mm | Rotation (KiCad) | Orientation & Routing Role |
| --- | --- | --- | --- | --- |
| **Board Outline** | `Edge.Cuts` | **`72.0 mm x 64.0 mm`** | — | `X in [0, 72]`, `Y in [0, 64]` (compact 4-layer midpoint, 26.0 mm DRAM C2C) |
| **`U1`** | `XC7Z020-CLG400` (`17 x 17 mm`) | **`(35.8, 46.8)`** | **`270°`** (`90°` CW) | Bank 502 faces UP (`-Y`): Byte 2/3 left, ACC center, Byte 0/1 right |
| **`U2`** | `MT41K256M16TW-107` (`7.5 x 13.5 mm`, `DQ[31:16]`) | **`(22.8, 19.2)`** | **`180°`** | Rows `A..H` (DQ) face DOWN toward `U1`; Rows `J..T` (ACC) face UP |
| **`U3`** | `MT41K256M16TW-107` (`7.5 x 13.5 mm`, `DQ[15:0]`) | **`(48.8, 19.2)`** | **`180°`** | Rows `A..H` (DQ) face DOWN toward `U1`; Rows `J..T` (ACC) face UP |
| **`R_VTT_L` / `R_VTT_R`** | 26x `0402` `49.9 Ω` 1% to `VTT` (`0.675 V`) | Left & right of `U3` | — | Split banks for `U3` cols 7–9 (`R_VTT_L`) and cols 1–3 (`R_VTT_R`), all `<= 8.0 mm` from `U3` pads |
| **Support Passives** | `DRST_B` `4.7 kΩ` to `GND`; `U2/U3.ZQ` `240 Ω` 1% to `GND`; `U1.VRN/VRP` `80.6 Ω` to `VDD_DDR`/`GND`; `0402` `100 nF` decoupling & `VREF` caps | Adjacent to IC pins | — | Authentic hardware support network |
| **Baseline Pin-Swap Policy** | Legal within-byte `DQ` swap + optional `Byte 2 <-> Byte 3` swap on `U3` | — | — | Yields clean planar byte-lane routing & mirror symmetry; exact map logged in `baseline/BASELINE_REPORT.md` |

*(Note: While Section 7.2 locks the exact reference benchmark geometry, `src/ddr_router/io/` parses board outline, stackup, zones, and `(x, y, rot)` placement dynamically from any input `.kicad_pcb` file.)*

---

## 8. Machine-Readable Constraint Schema (YAML / Pydantic)

The automated router reads a validated YAML (or JSON) configuration file parsed into typed `pydantic` models (`src/ddr_router/config/schema.py`). Below is the canonical reference configuration for the primary `JLC04161H-3313` fly-by target.

```yaml
schema_version: "1.0"
project_name: "zynq7020_2x_ddr3l_jlc3313_flyby"

stackup:
  preset: "JLC04161H-3313"          # "JLC04161H-3313" | "JLC04161H-7628" | "custom"
  board_thickness_mm: 1.60
  signal_layers: ["F.Cu", "B.Cu"]
  plane_layers:
    "In1.Cu": { net: "GND", role: "ground_ref" }
    "In2.Cu": { net: "VDD_DDR", role: "power_ref", allow_gnd_pour: true, island_nets: ["VTT", "VREF"] }
  dielectric:
    prepreg_thickness_mm: 0.0994
    prepreg_er: 4.05
    core_thickness_mm: 1.2650
    core_er: 4.60
    outer_copper_mm: 0.0350
    inner_copper_mm: 0.0152
    soldermask_thickness_mm: 0.018
    soldermask_er: 3.80
  propagation:
    se_ps_per_mm: { "F.Cu": 6.06, "B.Cu": 6.06 }
    diff_ps_per_mm: { "F.Cu": 5.90, "B.Cu": 5.90 }
    via_z_delay_ps: 10.5

manufacturing:
  min_trace_width_mm: 0.090         # JLCPCB 3.5 mil capability
  min_clearance_mm: 0.090
  min_via_drill_mm: 0.200
  min_via_pad_mm: 0.400
  inner_plane_hole_clearance_mm: 0.250
  board_edge_clearance_mm: 0.500
  bga_pad_diameter_mm: 0.380
  via_in_pad: false                 # false = dogbone fanout (standard JLC 4-layer)

impedance:
  profile: "50_100"                 # "50_100" | "40_80_ug933" | "custom"
  single_ended:
    target_ohm: 50.0
    tolerance_pct: 10.0
    width_mm: { "F.Cu": 0.140, "B.Cu": 0.140 }
  differential:
    target_ohm: 100.0
    tolerance_pct: 10.0
    width_mm: { "F.Cu": 0.120, "B.Cu": 0.120 }
    gap_mm: { "F.Cu": 0.180, "B.Cu": 0.180 }
  neckdown:
    enabled: true
    width_mm: 0.100
    clearance_mm: 0.100
    max_length_mm: 2.50
    bga_collar_margin_mm: 0.50      # Allowed strictly within BGA courtyard + 0.5 mm

spacing_rules:                      # kW center-to-center => (k-1)*W edge-to-edge
  intra_group_kw: 3.0               # 3W C2C -> 0.280 mm E2E
  inter_group_kw: 4.0               # 4W C2C -> 0.420 mm E2E
  dqs_to_other_kw: 4.0              # 4W C2C -> 0.420 mm E2E
  ck_to_other_kw: 5.0               # 5W C2C -> 0.560 mm E2E
  meander_self_kw: 3.5              # >=3.0W required; 3.5W (0.350 mm E2E) preferred
  non_ddr_to_ddr_mm: 0.500

via_rules:
  signal_via: { drill_mm: 0.200, pad_mm: 0.400 }
  stitching_via: { drill_mm: 0.200, pad_mm: 0.400, net: "GND" }
  max_vias_per_net:
    default: 2
    DDR_DQ: 2
    DDR_DQS: 2
    DDR_ACC: 2
    DDR_CK: 2
  match_via_count_within_byte_lane: true
  diff_pair_symmetric_vias: true
  return_path:
    enforce_stitching_or_decap: true
    max_gnd_via_distance_mm: 1.50
    max_decap_distance_mm: 2.00
    forbid_plane_split_crossing: true

topology:
  data_lanes:
    mode: "point_to_point"
  addr_cmd_ctrl_clock:
    mode: "fly_by"                  # "fly_by" | "t_topology" | "daisy_chain" | "star" | "multidrop"
    source_ref: "U1"
    dram_order: ["U2", "U3"]        # Ordered fly-by / daisy-chain visit sequence
    vtt_termination:
      enabled: true
      resistor_prefix: "R_VTT"      # Matches R_VTT_L / R_VTT_R or explicit per-net pin map
      max_distance_after_last_dram_mm: 12.0
    max_stub_length_mm: 2.0         # Fly-by / multidrop tap stub cap
    max_branch_mismatch_mm: 0.50    # Used for "t_topology" and "star"
  async_reset:
    nets: ["DDR_DRST_B"]
    mode: "multidrop"
    max_stub_length_mm: 5.0

pin_swapping:
  allow_intra_byte_dq_swap: true    # Legal on Zynq-7020 PS DDR3L (UG933)
  allow_byte_lane_swap: false       # Optional: true moves {DQ[7:0], DM, DQS_P/N} atomically
  forbid_dm_dq_swap: true           # Always true for DDR3/3L
  forbid_dqs_polarity_swap: true    # Always true

skew_budgets:
  include_via_z_delay: true
  package_delay_csv: null           # Optional Xilinx CLG400 package flight-time CSV
  intra_pair_diff_ps: 2.0           # CK_P/N and DQS_P/N
  dq_to_dqs_ps: 10.0                # UG933 Table 5-9
  acc_to_ck_ps: 10.0                # Evaluated per DRAM U2, U3
  ck_minus_dqs_min_ps: 0.0          # Write leveling: CK >= DQS
  ck_minus_dqs_max_ps: 500.0
  max_byte_to_byte_spread_ps: 250.0
  max_dq_delay_ps: 850.0
  max_acc_ck_delay_ps: 1200.0

net_groups:
  clock_pairs:
    - { name: "CK", pos: "DDR_CK_P", neg: "DDR_CK_N" }
  byte_lanes:
    - { id: 0, dram: "U2", dqs_p: "DDR_DQS0_P", dqs_n: "DDR_DQS0_N", dm: "DDR_DM0", dq_pattern: "DDR_DQ[0-7]$" }
    - { id: 1, dram: "U2", dqs_p: "DDR_DQS1_P", dqs_n: "DDR_DQS1_N", dm: "DDR_DM1", dq_pattern: "DDR_DQ(8|9|1[0-5])$" }
    - { id: 2, dram: "U3", dqs_p: "DDR_DQS2_P", dqs_n: "DDR_DQS2_N", dm: "DDR_DM2", dq_pattern: "DDR_DQ(1[6-9]|2[0-3])$" }
    - { id: 3, dram: "U3", dqs_p: "DDR_DQS3_P", dqs_n: "DDR_DQS3_N", dm: "DDR_DM3", dq_pattern: "DDR_DQ(2[4-9]|3[0-1])$" }
  acc_patterns:
    - "^DDR_A([0-9]|1[0-4])$"
    - "^DDR_BA[0-2]$"
    - "^DDR_(RAS|CAS|WE|CS|CKE|ODT)(_B)?$"
```

Switching topologies requires changing only `topology.addr_cmd_ctrl_clock.mode` (e.g., to `"t_topology"`, `"daisy_chain"`, `"star"`, or `"multidrop"`), while switching stackups requires changing `stackup.preset` to `"JLC04161H-7628"` (which automatically loads the 7628 trace widths, 3W clearances, and `6.20 ps/mm` propagation constants).
