# Automated KiCad DDR Router — Software & Algorithm Architecture Plan

This document specifies the end-to-end software architecture, canonical data structures, routing algorithms, complexity bounds, failure-mode mitigations, and phased implementation roadmap for `ddr_router` (`src/ddr_router/`), an automated DDR3/DDR3L PCB router for KiCad targeting low-layer-count stackups (`JLC04161H-3313` and `JLC04161H-7628`).

All physical constants, impedance tables, 3W/kW rules, via limits, and skew budgets are governed by [STACKUP_AND_CONSTRAINTS.md](STACKUP_AND_CONSTRAINTS.md). Local tool invocations (`kicad-cli`, `.venv` Python 3.12) are governed by [ENVIRONMENT.md](ENVIRONMENT.md).

> **v2 Architecture Upgrade (`--engine xp`):** For the XP-grade 5-stage engine (`src/ddr_router/xp/` — Target-Aware OER, CDT Sketch/Trunk Corridors, Planar 2-Layer Via-Matrix Permutation, SURF Rubber-Band Concentric 45° Hug-Contour Ribbons, and In-Corridor 45° Dynamic Accordions), see [XP_DDR_ALGORITHMS.md](XP_DDR_ALGORITHMS.md).

---

## 1. System Overview & End-to-End Pipeline

Routing 71 high-speed DDR3L nets across two 0.80 mm pitch BGAs on a **4-layer PCB (only 2 routing layers: `F.Cu` and `B.Cu`)** cannot be solved reliably by a naive net-by-net A* maze router. A naive router quickly exhausts BGA escape channels, introduces unrecoverable net crossings that blow past the `<= 2` via cap, starves meander tuning space, or breaks return-path integrity.

Instead, `ddr_router` decomposes the problem into **seven deterministic, verifiable stages** with targeted feedback loops:

```mermaid
flowchart TD
    IN["Input: Unrouted/Partial .kicad_pcb + constraints.yaml"] --> A["Stage A: Lossless KiCad S-Expr Parser & DDR Net/BGA Extractor"]
    A --> B["Stage B: Multi-Topology Synthesizer (Fly-by / T / Daisy / Star / Multidrop)"]
    B --> C["Stage C: 4-Layer 0.8mm BGA Escape Router & DQ/Byte Pin-Swap Optimizer"]
    C --> D["Stage D: Congestion-Aware Global Router, Layer Assignment & Stitching Planner"]
    D --> E["Stage E: 45-deg Octilinear Detailed Router (PathFinder + Diff Pairs + 3W Kernel)"]
    E -->|Unroutable / Congestion Feedback| D
    E --> F["Stage F: Flight-Time & Skew Tuning Engine (3W Meanders + Phase Bumps + Via Delay)"]
    F -->|Meander Starvation -> Detour Request| E
    F --> W["Lossless KiCad S-Expr Writer (.kicad_pcb)"]
    W --> G["Stage G: Verification & Benchmark Harness (3W/Via/Skew Audit + kicad-cli DRC)"]
    G -->|Report + Renders + Baseline Scorecard| OUT["Output: DRC-Clean .kicad_pcb + Audit JSON + PNG Renders"]
```

### 1.1 Python Package Architecture (`src/ddr_router/`)

All core libraries are already installed in `.venv` (`numpy`, `scipy`, `shapely`, `networkx`, `sexpdata`, `pydantic`, `pyyaml`, `matplotlib`, `pillow`, `resvg-py`, `pytest`):

```text
src/ddr_router/
├── __init__.py
├── cli.py                      # CLI entrypoint: route, verify, benchmark, render
├── config/
│   ├── schema.py               # Pydantic v2 models for constraints.yaml
│   └── presets.py              # Built-in JLC04161H-3313 & JLC04161H-7628 impedance/DFM presets
├── model/
│   ├── board.py                # BoardModel, Footprint, Pad, BGAInfo, Zone, Keepout
│   ├── netlist.py              # NetSpec, PinGroup, DiffPairSpec, ByteLaneSpec
│   ├── geometry.py             # Octilinear segment, arc, via, Shapely STRtree spatial index
│   └── solution.py             # TopologyTree, EscapePlan, RoutingSolution, PinSwapMap
├── io/
│   ├── sexp_codec.py           # Lossless KiCad 8/9/10 S-expression AST parser & formatter
│   ├── kicad_reader.py         # .kicad_pcb -> BoardModel + BGA auto-detection + net grouping
│   └── kicad_writer.py         # RoutingSolution -> lossless .kicad_pcb patch & optional swap report
├── topology/
│   ├── base.py                 # TopologyTree IR + stub/branch constraint annotations
│   ├── flyby.py                # Monotonic Fly-by trunk + short tap + VTT attachment
│   ├── t_topology.py           # Recursive balanced binary H-tree / T-branch synthesizer
│   ├── daisy_chain.py          # Zero-stub pin-to-pin sequential chain
│   ├── star.py                 # Constrained Weber/minimax hub + equal-length spokes
│   └── multidrop.py            # Rectilinear Steiner spine + bounded-stub taps
├── escape/
│   ├── bga_grid.py             # 0.8mm BGA pitch/ring analyzer & dogbone via candidate generator
│   ├── mcmf_escape.py          # Planar 1-trace/channel Min-Cost Max-Flow (NetworkX) escaper
│   └── pin_swap.py             # Intra-byte DQ linear assignment + whole-byte permutation solver
├── global_route/
│   ├── tile_grid.py            # Coarse 2-layer tile graph with 3W-weighted channel capacities
│   ├── via_bounded_router.py   # Augmented state-space (tile, layer, vias_used <= K_max) global router
│   └── stitching.py            # L1<->L4 return-path GND stitching via & decap proximity planner
├── detail_route/
│   ├── clearance_kernel.py     # Dynamic 3W/4W/5W + BGA neckdown spatial clearance engine (STRtree)
│   ├── octilinear_astar.py     # 8-dir 45-deg A* with >=135-deg bend enforcement & via state
│   ├── diff_pair_router.py     # Coupled centerline-first super-trace router + launch/landing breakout
│   └── pathfinder.py           # Negotiated-congestion rip-up-and-reroute outer loop
├── length_tune/
│   ├── delay_model.py          # Layer/mode ps/mm + via z-delay + optional CSV package delay calculator
│   ├── phase_bump.py           # Localized intra-pair differential skew compensation bumps
│   ├── meander_synth.py        # Collision-free 45-deg trombone generator (SE + coupled diff) with >=3W self-space
│   └── skew_solver.py          # Topology-aware target solver (DQ->DQS, ACC->CK per DRAM, CK>=DQS)
└── verify/
    ├── kicad_drc.py            # Subprocess wrapper for `kicad-cli pcb drc --format json --refill-zones`
    ├── hs_auditor.py           # Independent 3W, via-cap, return-path, plane-split, stub & skew checker
    ├── renderer.py             # `kicad-cli pcb export svg` + `resvg-py` PNG visualization generator
    └── benchmark.py            # Automated quantitative comparison against manual `baseline/`
```

### 1.2 Core Canonical Data Structures

- **`BoardModel`**: Holds board outline polygon (`Edge.Cuts`), copper layer stack, footprints with world-transformed pads `(x, y, shape, size, layer_mask, net_id)`, detected `BGAInfo` objects (pitch, rows/cols, center, courtyard polygon, neckdown collar polygon), copper zones (L2 GND, L3 VDDQ/GND), keepouts, and preserved non-DDR copper.
- **`TopologyTree`**: For each net $n$, a rooted directed tree $T_n = (V_n, E_n)$ where vertices are `PinNode`, `SteinerBranchNode`, or `TerminationNode`, and edges carry `(min_len, max_len, max_stub_len, balance_group_id, required_layer_hint)`.
- **`SpatialIndex` (`clearance_kernel.py`)**: Per-layer (`F.Cu`, `B.Cu`, `AllDrill`) `shapely.STRtree` indexing buffered segments, vias, pads, and plane-void polygons for $O(\log M)$ collision and clearance queries.
- **`RoutingSolution`**: Complete set of `TraceSegment(net_id, layer, p0, p1, width, is_neckdown, is_meander)`, `Via(net_id, x, y, drill, pad, role={"signal","dogbone","stitching"})`, and optional `PinSwapMap`.

---

## 2. Stage (a): Lossless KiCad `.kicad_pcb` Parser/Writer & DDR Net Extractor

### 2.1 Lossless S-Expression Round-Trip Architecture

KiCad 8/9/10 `.kicad_pcb` files are structured S-expression trees containing board setup, stackup, nets, footprints (with embedded pads, graphics, courtyard), copper segments, arcs, vias, and zones. A naive regenerate-from-scratch writer risks losing footprint properties, zone hatching, design rules, or KiCad 10 UUIDs.

**Round-trip strategy:**
1. Parse the full `.kicad_pcb` using `sexpdata.loads(..., nil=None, true=None, false=None)` into a preserved AST list.
2. Index top-level children by head symbol (`kicad_pcb`, `version`, `setup`, `layers`, `net`, `footprint`, `segment`, `arc`, `via`, `zone`, `gr_line`/`gr_rect`/`gr_poly`).
3. **Never mutate** non-DDR footprints, silkscreen, board setup, zones, or non-DDR copper segments.
4. Compute exact world coordinates for every pad inside every footprint `(at fx fy frot)` with pad `(at px py prot)`:
   $$\begin{bmatrix} x_w \\ y_w \end{bmatrix} = \begin{bmatrix} fx \\ fy \end{bmatrix} + R(-\theta_f) \begin{bmatrix} px \\ py \end{bmatrix}$$
   *(Note KiCad's screen-space Y-down coordinate system and CCW-positive footprint angle convention! Verified against `pcbnew` in unit tests.)*
5. On write-back: remove only existing `segment`/`arc`/`via` nodes belonging to routed DDR net IDs (plus previously tagged `ddr_router` stitching vias), append freshly serialized KiCad 10 S-expression `segment` and `via` nodes with deterministic UUIDv5 strings, and (if pin-swapping occurred) update pad net assignments on the swapped DRAM balls and emit a `pin_swaps.json` + KiCad netlist back-annotation patch.

### 2.2 Automatic BGA & DDR Signal Group Extraction

1. **BGA Auto-Detection**: Any footprint with `>= 48` circular SMD pads arranged on a regular lattice (inferred via histogram of nearest-neighbor pad distances -> `P = 0.80 mm`) is instantiated as a `BGAInfo` object with:
   - Row/column integer indices `(r, c)` (handling missing letters `I, O, Q, S, X, Z` and empty center alleys like columns 4–6 of the 96-ball DDR3L FBGA).
   - Outer ring depth `ring(r, c) = min distance to exposed BGA perimeter` (counting the empty center channel of the 96-ball FBGA as an interior routing alley!).
   - Courtyard polygon + `neckdown_collar = buffer(courtyard, 0.50 mm)`.
2. **DDR Group Classification**: Match net names against YAML regex/explicit tables (`net_groups`) to construct:
   - 4 `ByteLaneSpec` objects (`BYTE0..BYTE3`), each binding `dqs_pair`, `dm_net`, `dq_nets[0..7]`, and its target DRAM (`U2` or `U3`).
   - 1 `ClockPairSpec` (`DDR_CK_P/N`).
   - 24 `ACC` nets (`DDR_A[14:0]`, `DDR_BA[2:0]`, `DDR_RAS/CAS/WE/CS/CKE/ODT`) and 1 `ASYNC_RST` net (`DDR_DRST_B`).
   - Automatic discovery of VTT termination resistor pads (`RT*` or any 2-pin resistor whose other pad connects to `VTT` / `GND` AC cap).

---

## 3. Stage (b): Multi-Topology Synthesizer

Every DDR net $n$ is transformed into a concrete `TopologyTree` $T_n$ before global routing. Differential pairs (`CK`, `DQS`) are synthesized as a single **coupled pair tree** (using pad midpoints) so both legs share identical branching topology.

### 3.1 Supported Topology Algorithms

#### 1. Fly-By (`fly_by`) — Primary DDR3L Topology
- **Visit ordering**: Sort DRAMs along `dram_order` (`[U2, U3]`) or, if omitted, by projecting DRAM centroids onto the principal axis perpendicular to the Zynq Bank 502 edge.
- **Trunk corridor generation**: For each net $n$, define a monotonic trunk spine passing adjacent to `U2`'s pin and `U3`'s pin, then terminating at its paired VTT resistor pad `RT_n`.
- **Tap placement**: For each DRAM $U_k$, place a virtual tap node $t_k$ on the trunk minimizing Euclidean distance to the DRAM escape port subject to $\|t_k - p_{U_k}\| \le L_{\text{stub,max}}$ (`<= 2.0 mm`; ideally `0 mm` when routed directly through the DRAM dogbone via!).
- **VTT attachment**: Attach edge `(t_last -> VTT_pad)` with constraint `len <= 12.0 mm`.
- **Delay coupling**: Annotate each DRAM node $U_k$ with a per-chip skew constraint binding $T(n, U_k)$ to $T(\text{CK}, U_k) \pm 10\text{ ps}$.

#### 2. T-Topology / Balanced Binary H-Tree (`t_topology`)
- **2-DRAM balanced split (`U2`, `U3`)**:
  1. Compute the perpendicular bisector $\mathcal{B}$ of the segment joining escape ports $p_{U2}$ and $p_{U3}$.
  2. Sample candidate branch points $M \in \mathcal{B}$ outside component courtyards and minimize $d(p_{U1}, M) + \lambda \cdot \text{congestion}(M)$ (where `congestion` spreads the 26 ACC+CK split points cleanly along a stagger line so they don't pile onto one coordinate!).
  3. Construct tree `U1 -> M`, `M -> U2`, `M -> U3`, annotating `(M -> U2)` and `(M -> U3)` with `balance_group_id` enforcing $|L(M \to U_2) - L(M \to U_3)| \le 0.50\text{ mm}$.
- **4-DRAM generalization**: Recursively pair `(U2, U3) -> M_01` and `(U4, U5) -> M_23`, then balance `M_root -> {M_01, M_23}` (classic H-tree).
- **Termination**: If VTT is enabled, attach symmetric VTT resistors at each leaf (`U2`, `U3`) or omit for point-to-2-point source/ODT termination.

#### 3. Daisy-Chain (`daisy_chain`)
- Direct sequential pin-to-pin chain `U1 -> p_U2 -> p_U3 (-> VTT)` with **zero stub nodes** (`stub = 0 mm`).
- The trace enters `U2`'s escape via/pad and exits directly toward `U3`.
- **Via-budget safeguard**: Because entering/exiting `U2` on L4 via a dogbone via uses 1 via for `U2` (and 1 via for `U1`, 1 via for `U3` = 3 vias if all three drop to L4!), the topology synthesizer marks `daisy_chain` trunks with a strong preference for **L1 continuous routing** (`0` vias) or **shared L4-trunk-with-L1-bridge** when `max_vias = 2` (or explicitly flags if `max_vias` must be `<= 3` for multi-drop L4 trunks).

#### 4. Star (`star`)
- Compute a central hub $H$ per net (staggered across the 26 nets along a bus-order channel between `U1` and the DRAM array) by solving the constrained minimax center:
  $$H^* = \arg\min_{H \in \mathcal{F}_{\text{free}}} \left[ \max_{k} \|H - p_{U_k}\|_1 + \beta \|H - p_{U_1}\|_1 \right]$$
- Build tree `U1 -> H` and radial spokes `H -> U_k` for all $k$, annotating all spokes with equal-length balance constraint (`<= 0.50 mm` mismatch) so every DRAM sees identical arrival time.

#### 5. Multidrop (`multidrop`)
- Construct a bounded-stub Rectilinear Steiner Minimum Tree (RSMT) via Han/Prim-Steiner heuristic over `{U1, U2, ..., U_M}`, enforcing `stub_len <= max_stub_length_mm` (default `5.0 mm` for `DRST_B`, `2.0 mm` for clocked signals).

#### 6. Point-to-Point (`point_to_point`)
- Trivial 2-terminal tree `U1 -> U_dram` for all 44 byte-lane signals (`DQ[31:0]`, `DM[3:0]`, `DQS[3:0]_P/N`).

---

## 4. Stage (c): 4-Layer 0.8 mm BGA Escape Router & Pin-Swap Co-Optimization

BGA escape on a 4-layer board is the single highest-leverage stage: bad escape ordering creates crossovers outside the BGA that cannot be untangled with only 2 routing layers and `<= 2` vias/net.

### 4.1 0.80 mm BGA Layer Escape Partitioning

For `XC7Z020-CLG400` (Bank 502 sits along one quadrant/edge of the 20x20 grid, roughly 4–5 rows deep) and `MT41K256M16TW-107` (96-ball FBGA with 3-column-wide wings on each side of the empty center channel):
- **Ring 1 (outermost row)** and **Ring 2 (second row)** can escape directly on **L1 (`F.Cu`)** using 1 trace per 0.80 mm pad gap (`0.42 mm` gap >= `0.10 mm` neckdown + `2 x 0.10 mm` clearance -> **0 vias!**).
- **Ring 3+ (inner rows)** drop through diagonal **dogbone vias** (`0.20/0.40 mm`, centered at `(+/-0.40, +/-0.40) mm`) to **L4 (`B.Cu`)**, where 1 trace per 0.80 mm via-to-via gap (`0.40 mm` gap) routes cleanly out to the DRAM-facing edge!
- **96-ball FBGA Center Alley Advantage**: Columns 4, 5, and 6 of `MT41K256M16TW-107` have **no balls** (`2.40 mm` wide empty corridor!). L1 and L4 traces (especially the Fly-by ACC/CK trunk or inner DQ signals) can pass cleanly through this center alley without adding vias!

### 4.2 Exact Planar Escape via Min-Cost Max-Flow (MCMF)

On each layer $\ell \in \{\text{L1}, \text{L4}\}$, we solve BGA escape as an exact **planar single-layer channel assignment** problem using `networkx.min_cost_flow`:

1. **Grid Graph Construction**:
   - Vertices: BGA balls (on L1) or dogbone via pads (on L4), intermediate channel-gap nodes between adjacent balls/vias (horizontal, vertical, and diagonal gaps), and ordered boundary escape ports along the target side(s) of the BGA courtyard.
   - Capacities: Every channel-gap node has vertex capacity **`1`** (enforcing the JLC 0.80 mm 1-trace/channel physical law via standard node-splitting `u_in -> u_out` with cap 1).
   - Edge costs: Euclidean length + angular turn penalty + **target-port alignment cost** (pulling each signal's boundary exit port toward its destination DRAM / fly-by bus slot to minimize external crossovers!).
2. **Differential-Pair Super-Flow**:
   - `DQS_P/N` and `CK_P/N` balls are always adjacent on both CLG400 and MT41K256M16TW. They are escaped **first** as locked adjacent-channel pairs so their launch skew is `< 0.5 mm` before the MCMF solver routes the remaining single-ended balls.
3. **Layer Assignment Coupling**:
   - Solve a 2-layer capacity-aware assignment minimizing:
     $$\min \sum_{n} \left( c_{\text{via}} \cdot \mathbb{1}[\text{layer}(n) = \text{L4}] + c_{\text{parity}} \cdot \text{ByteViaVariance}(b(n)) + c_{\text{cross}} \cdot \text{PortCrossing}(n) \right)$$
   - Whenever an entire byte lane cannot fit on L1, preferring all 11 signals of a dense inner byte lane on L4 (or splitting cleanly into L1 outer bytes + L4 inner bytes) keeps **intra-byte via count matched**!

### 4.3 Joint Intra-Byte DQ & Byte-Lane Pin-Swap Co-Optimization

When `pin_swapping.allow_intra_byte_dq_swap: true`:
1. Given the ordered escape ports on `U1` (`u_0, ..., u_7`) and on DRAM `U2`/`U3` (`v_0, ..., v_7`) for each byte lane $b \in \{0, 1, 2, 3\}$:
2. Build an $8 \times 8$ cost matrix $C^{(b)}$ where entry $C^{(b)}_{ij}$ is the cost of mapping Zynq `DQ_i` to DRAM `DQ_j`:
   $$C^{(b)}_{ij} = \|p(u_i) - p(v_j)\|_2 + w_{\text{layer}} \cdot \mathbb{1}[\text{layer}(u_i) \neq \text{layer}(v_j)] + w_{\text{order}} \cdot \left|\text{rank}(u_i) - \text{rank}(v_j)\right|$$
   Notice that matching monotonic boundary ranks (`rank(u_i) == rank(v_j)`) mathematically **eliminates all intra-byte crossovers** (making the byte lane 100% planar on a single layer!) while matching escape layers eliminates unnecessary vias!
3. Solve each $8 \times 8$ assignment optimally in `< 0.1 ms` via `scipy.optimize.linear_sum_assignment` (Hungarian algorithm), keeping `DM` and `DQS_P/N` strictly pinned.
4. If `allow_byte_lane_swap: true`, evaluate all legal byte-lane permutations (at most $2! \times 2! = 4$ intra-chip swaps or $4! = 24$ global swaps) in an outer loop and select the minimum total crossing + wirelength assignment.

---

## 5. Stage (d): Congestion-Aware Global Router & Layer Assignment

### 5.1 2-Layer 3W-Aware Tile Grid

Overlay a coarse global routing grid $G_g = (V_g, E_g)$ with tile size `1.0 mm x 1.0 mm` across L1 (`F.Cu`) and L4 (`B.Cu`):
- Each horizontal/vertical tile boundary $e$ has physical width $W_{\text{tile}} = 1.0\text{ mm}$ minus blocked width (pads, keepouts, pre-routed vias).
- **Effective Track Demand**: Each net $n$ consumes its **full 3W/4W/5W pitch** when crossing an edge:
  - SE (`DQ`/`DM`/`ACC`, 3W): `0.420 mm` (`3 x 0.140 mm`)
  - `DQS_P/N` pair (coupled + 4W guards): `2(0.120) + 0.180 + 0.420 = 0.840 mm`
  - `CK_P/N` pair (coupled + 5W guards): `2(0.120) + 0.180 + 0.560 = 0.980 mm`
- This guarantees the global router never packs more tracks into a corridor than can legally pass 3W/4W/5W rules during detailed routing!

### 5.2 Hard Via-Count Budget Enforcement (Augmented State-Space Search)

To guarantee **strict mathematical compliance** with `max_vias_per_net` ($K_{\max} = 2$), global routing runs Dijkstra / A* on the augmented state graph:
$$S = (x, y, \ell, k), \qquad \ell \in \{\text{L1}, \text{L4}\}, \qquad k \in \{0, 1, \dots, K_{\max}\}$$
- Moving along the same layer: $(x, y, \ell, k) \to (x', y', \ell, k)$ (no via consumed).
- Changing layer: $(x, y, \ell, k) \to (x, y, \bar{\ell}, k + 1)$ is **only generated if $k + 1 \le K_{\max}$** AND tile $(x, y)$ has available via + stitching-via capacity AND does not violate L2/L3 reference plane continuity!
- **Multi-Terminal Via Budget (Fly-By / T-Topology)**:
  - For a 2-DRAM fly-by net (`U1 -> U2 -> U3 -> VTT`) where all component pads sit on L1:
    - **0-via profile**: Entire trunk + taps + VTT stay on L1 (ideal for outer-ring ACC pins!).
    - **2-via profile**: Escape `U1` via dogbone to L4 (`via #1`), traverse under L1 DQ lanes on L4, then pop back up to L1 (`via #2`) just before `U2` so `U2 -> U3 -> VTT` runs cleanly on L1 (passing through `U2`/`U3`'s empty center alley or front edge)!
    - Any topology plan requiring `> 2` vias is rejected unless `via_rules.max_vias_per_net.DDR_ACC` is explicitly raised by the user.

### 5.3 Bus Ordering & Return-Path Stitching Via Co-Placement

1. **Global Routing Priority Order**:
   1. `DDR_CK_P/N` (highest priority; straightest unobstructed corridor + 5W halo).
   2. `DDR_DQS[3:0]_P/N` (clean parallel channels per byte lane + 4W halo).
   3. `ACC` bus (`A[14:0]`, `BA[2:0]`, `CMD_CTRL`) routed as a **coherent parallel ribbon** (sharing the same layer profile and monotonic bus order so adjacent signals never cross).
   4. `DQ[31:0]` & `DM[3:0]` grouped by byte lane, reserving **meander expansion pockets** (explicit free-space buffers in tiles along each byte lane for Stage F!).
2. **Return-Path Co-Placement**:
   - Whenever a signal transitions `L1 <-> L4` at $(x_v, y_v)$, query L3 (`In2.Cu`) copper net at $(x_v, y_v)$:
     - If L3 is `GND`: automatically reserve a **GND stitching via** (`0.20/0.40 mm`) at the closest collision-free grid point within `<= 1.50 mm` (preferring `0.60–1.00 mm`).
     - If L3 is `VDD_DDR` (1.35 V): verify an existing `0402` `100 nF` decoupling capacitor (`L2 GND <-> L3 VDD_DDR`) exists within `<= 2.00 mm`; if not, emit a warning and either nudge the signal via closer to an existing decoupling cap or flag the exact `(x, y)` coordinate for a bridge capacitor.
   - **Plane-Split Guard**: Edges on L4 that cross any boundary between L3 `VDD_DDR` and L3 `GND` (or the `VTT`/`VREF` islands) receive `cost = +infinity` (`forbid_plane_split_crossing: true`).

---

## 6. Stage (e): Detailed Router (45° Octilinear PathFinder + Diff Pairs + Dynamic 3W Kernel)

### 6.1 Octilinear Routing Graph & Bend Rules

- Fine detailed routing grid with pitch `g = 0.050 mm` (`2 mil`, refining to `0.025 mm` inside BGA escape collars), restricted to the bounding box of each net's global-routing corridor (expanded by `±2.0 mm` halo to keep search fast).
- **8-direction moves** ($\Delta \in \{0^\circ, \pm 45^\circ, \pm 90^\circ, \pm 135^\circ, 180^\circ\}$) with state `(x, y, layer, prev_dir, vias_used)`:
  - **Strict Bend Rule**: Only transitions with $|\Delta\theta| \le 45^\circ$ (interior angle $\ge 135^\circ$) are allowed — **90° and acute corners are structurally impossible**!
  - Diagonal step length is $g\sqrt{2}$; turn penalty encourages long straight runs.

### 6.2 Dynamic 3W / kW Clearance Kernel (`clearance_kernel.py`)

Every placed trace segment, pad, and via is indexed in a per-layer `shapely.STRtree`. When routing candidate net $n_1$ (width $W_1$, group $G_1$, class $C_1$) near existing geometry belonging to net $n_2$ ($W_2, G_2, C_2$) at midpoint $p$:

```python
def required_clearance_mm(n1: NetSpec, n2: NetSpec, pt: Point, board: BoardModel) -> float:
    if n1.id == n2.id:
        return 0.0  # Same-net self-clearance handled by meander kernel
    if n1.is_diff_partner(n2):
        return n1.diff_gap_mm  # Fixed 0.180 mm intra-pair coupling
    if board.in_bga_neckdown_collar(pt):
        return config.impedance.neckdown.clearance_mm  # 0.100 mm strictly inside BGA field
    k = max(rule_kw(n1, n2), rule_kw(n2, n1))  # 3.0 intra, 4.0 inter/DQS, 5.0 CK
    return (k - 1.0) * max(n1.width_mm, n2.width_mm)
```

- During A* expansion, a fast pre-inflated numpy obstacle bitmap (updated incrementally per net) prunes 99% of invalid grid nodes in $O(1)$ array lookup; final candidate segments are verified against exact `STRtree` Shapely Euclidean distance before committing.
- **Neckdown Length Guard**: Tracks cumulative distance spent with `W = W_neck` inside a BGA collar; forces smooth taper back to nominal `W_se` (`0.140 mm`) or `W_diff` (`0.120 mm`) immediately upon crossing the collar boundary (and always within `<= 2.50 mm`).

### 6.3 Coupled Differential-Pair Router (`CK_P/N`, `DQS[3:0]_P/N`)

Routing `P` and `N` independently breaks differential impedance and causes massive skew. Instead, `diff_pair_router.py` uses a **3-phase coupled strategy**:
1. **Launch & Landing Uncoupled Breakout**: Route `P` and `N` locally from their BGA pads (typically `0.80 mm` apart) to a pair of aligned coupled-entry points spaced exactly `P_c2c = W_diff + S_diff = 0.300 mm` apart, keeping uncoupled length `<= 2.0 mm`. Record initial launch asymmetry $\Delta L_{\text{launch}} = L_P - L_N$.
2. **Centerline-First Coupled Trunk**: Route a single **virtual super-trace** of width $W_{\text{super}} = 2 W_{\text{diff}} + S_{\text{diff}} = 0.420\text{ mm}$ with outer guard clearance (`0.420 mm` for `DQS`, `0.560 mm` for `CK`) using the octilinear A* router.
3. **Symmetric Mitered Expansion**: Offset the centerline left and right by $\pm (W_{\text{diff}} + S_{\text{diff}})/2 = \pm 0.150\text{ mm}$ with exact 45° mitered bends. Every 45° turn introduces a known geometric difference $\Delta L_{\text{turn}} = 2 \cdot (0.150\text{ mm}) \cdot \tan(22.5^\circ) \approx 0.124\text{ mm}$ between inner and outer legs, which is accumulated and passed to Stage F (`phase_bump.py`).

### 6.4 Negotiated-Congestion Rip-Up-and-Reroute (PathFinder)

If any net fails to find a zero-violation route in one pass, the detailed router executes **PathFinder negotiated congestion** (`pathfinder.py`):
- **Edge/Cell Cost**:
  $$\text{cost}(u \to v, n) = \big(b(v) + h(v)\big) \cdot p(v) + \alpha_{\text{bend}} \mathbb{1}_{\text{bend}} + \alpha_{\text{via}} \mathbb{1}_{\text{via}} + \alpha_{\text{guide}} d_{\text{corridor}}(v)$$
  - $b(v)$: base step length.
  - $h(v)$: **historical congestion penalty**, initialized to `0` and incremented by $\Delta h = 0.5$ after each iteration for every cell/halo still experiencing an overlap or 3W violation.
  - $p(v)$: **present sharing factor**, starting at `1.0` in iteration 1 and growing exponentially $p_t = 1 + 0.5 \cdot 1.35^t$ so illegal overlaps become prohibitively expensive.
- **Selective Rip-Up**: Only nets involved in a short or 3W clearance violation are ripped up and re-ordered (hardest/longest-violating net first).
- **Convergence & Feedback**: Terminates as soon as `short_count == 0` AND `clearance_3w_violations == 0` (typically 3–12 iterations, `< 10 s`). If unresolved after `T_max = 25` iterations, exports congestion hotspots back to Stage D (global router) to re-assign layers or shift bus corridors.

---

## 7. Stage (f): Length & Skew Tuning Engine

### 7.1 Flight-Time Model (`delay_model.py`)

Every routed net path from source pad $s$ to sink pad $d$ has exact flight time:
$$T(n, d) = T_{\text{pkg}}(s) + T_{\text{pkg}}(d) + N_{\text{via}}(s \to d) \cdot t_{\text{via}} + \sum_{e \in \text{path}(s \to d)} \|e\|_2 \cdot t_{pd}(\text{layer}(e), \text{mode}(e))$$
where $t_{\text{via}} = 10.5\text{ ps}$, $t_{pd,\text{se}} = 6.06\text{ ps/mm}$, and $t_{pd,\text{diff}} = 5.90\text{ ps/mm}$ (for `JLC04161H-3313`).

### 7.2 Topology-Aware Target Delay Solver (`skew_solver.py`)

Tuning executes in strict dependency order so upstream matches never invalidate downstream matches:

1. **Step 1 — Intra-Pair Phase Equalization (`CK_P/N`, `DQS[3:0]_P/N`)**:
   - Compute residual skew $\Delta T = T(P) - T(N)$ at every bend and pad launch/landing.
   - Insert localized **45° phase bumps** on the shorter leg **as close as possible to the skew origin** (within `<= 3.0 mm` of asymmetric pad breakout or net-unbalanced 45° bends) to prevent differential-to-common-mode conversion! Target: $|T(P) - T(N)| \le 2.0\text{ ps}$ (`<= 0.34 mm`, baseline `<= 0.25 mm`).
2. **Step 2 — Write-Leveling & Clock Target Anchor**:
   - Evaluate natural (un-meandered) flight times of `CK` to `U2`/`U3` and all four `DQS` pairs.
   - Set per-chip `CK` arrival target $T^*_{\text{CK}}(U_k) \ge \max(\text{natural } T_{\text{CK}}(U_k), \max_{b \in U_k} T_{\text{DQS},b} + 10\text{ ps})$ so write leveling (`CK >= DQS`) is guaranteed with margin.
3. **Step 3 — ACC-to-CK Tuning (Topology-Specific)**:
   - **Fly-by / Daisy-chain**: Match **segment-by-segment**!
     - On segment `U1 -> U2`: tune all 24 ACC nets (and `CK` if shorter than longest ACC net) so $T(\text{net}, U_2) \in [T^*_{\text{CK}}(U_2) - 8\text{ ps}, T^*_{\text{CK}}(U_2) + 8\text{ ps}]$ (leaving `2 ps` margin inside UG933's `±10 ps`).
     - On segment `U2 -> U3`: tune inter-DRAM segment so $\Delta T_{U_2 \to U_3}(\text{net})$ matches $\Delta T_{U_2 \to U_3}(\text{CK})$, ensuring simultaneous closure at **both** `U2` and `U3`!
   - **T-topology / Star**:
     - First equalize branch legs `M -> U2` and `M -> U3` to within `±0.40 mm` (`±2.4 ps`).
     - Then tune shared trunk `U1 -> M` to match `CK` within `±8 ps`.
4. **Step 4 — Intra-Byte `DQ`/`DM` to `DQS` Tuning**:
   - For each byte lane $b \in \{0..3\}$, set $T^*_b = \max\big(T(\text{DQS}_b),\ \max_{i \in b} T(\text{DQ}_i),\ T(\text{DM}_b)\big)$ (subject to $T^*_b \le T^*_{\text{CK}}(\text{chip}(b)) - 5\text{ ps}$).
   - Meander all shorter `DQ`/`DM` traces (and `DQS` as a coupled pair if one `DQ` is naturally longest) to hit $|T - T^*_b| \le 6.0\text{ ps}$ (`<= 1.0 mm`, comfortably inside UG933 `±10 ps`).

### 7.3 Collision-Free 3W Trombone Meander Synthesizer (`meander_synth.py`)

For a trace needing added length $\Delta L_{\text{req}} > 0$:
1. **Free-Space Envelope Scan**: Walk along every straight segment of the trace (outside BGA neckdown collars) at `0.10 mm` increments; query `STRtree` perpendicularly left and right to compute the exact collision-free meander envelope $(M_L(s), M_R(s))$ respecting **full 3W/4W/5W clearance** to all neighboring nets and vias!
2. **Wave Geometry**: Generate 45°-chamfered trombone waves with:
   - Chamfer size $c = 1.5 W$ (`0.21 mm` for SE, `0.30 mm` for diff pair) to preserve 50 Ω / 100 Ω impedance around bends.
   - Leg pitch $P_{\text{wave}} = W + S_{\text{self}}$ where $S_{\text{self}} \ge \max(2W, 0.350\text{ mm})$ (`3.5W` C2C preferred) so adjacent trombone legs do not self-couple and speed up propagation velocity!
   - Exact length gain of $N$ half-waves of amplitude $A$ (perpendicular height from centerline) and chamfer $c$:
     $$\Delta L(N, A, c) = N \cdot \Big(2A - 2(2 - \sqrt{2})c\Big) \approx N \cdot (2A - 1.1716\,c)$$
   - Fit $(N, A)$ via closed-form + binary search bounded by $\min(M_L, M_R)$ to achieve **$\pm 0.05\text{ mm}$ ($\pm 0.3\text{ ps}$) tuning precision**!
   - For differential pairs (`DQS`, `CK`), meander the **centerline** with $P_{\text{wave}} \ge W_{\text{super}} + 0.350\text{ mm}$ and symmetrically offset `+`/`-` legs so `S_diff = 0.180 mm` stays unbroken through the entire serpentine.
3. **Meander Starvation Mitigation**:
   - If local free-space envelopes cannot absorb $\Delta L_{\text{req}}$:
     1. **Corridor Space-Borrowing (Push-and-Shove)**: Slide adjacent parallel traces laterally within their slack to widen the envelope of the starved net.
     2. **Controlled Detour Feedback**: Send a `DetourRequest(net_id, extra_len_mm)` back to Stage E (detailed router), adding an intermediate waypoint in an open routing pocket and re-running local rip-up.

---

## 8. Stage (g): Verification & Benchmarking Harness

### 8.1 Dual-Layer Automated Verification

1. **Native KiCad DRC (`verify/kicad_drc.py`)**:
   - Runs:
     ```powershell
     & "C:\Program Files\KiCad\10.0\bin\kicad-cli.exe" pcb drc `
       --format json --severity-all --refill-zones --exit-code-violations `
       --output <report.json> <routed.kicad_pcb>
     ```
   - Hard pass gate: **`0` DRC errors**, **`0` unconnected items**.
2. **Independent High-Speed DDR Auditor (`verify/hs_auditor.py`)**:
   Independently parses the final `.kicad_pcb` (never trusting internal router memory!) and audits:
   - **3W / 4W / 5W Clearance Audit**: Exact Shapely distance between every pair of DDR segments outside BGA neckdown polygons; outputs compliance %, worst-case clearance per class, and exact `(x, y)` coordinates of any violation.
   - **Neckdown Audit**: Confirms no segment uses `W < W_nominal` outside a BGA collar or exceeds `2.50 mm` length.
   - **Via Cap & Parity Audit**: Verifies `via_count(n) <= 2` for every DDR net, differential pair via symmetry, and reports intra-byte via variance.
   - **Return-Path & Plane-Split Audit**: Verifies every `L1 <-> L4` signal via has a GND stitching via (`<= 1.50 mm`) or L2–L3 decoupling cap (`<= 2.00 mm`), and confirms **zero** L1/L4 DDR segments cross a void or net split on L2/L3.
   - **Topology Audit**: Checks fly-by stub lengths (`<= 2.0 mm`), VTT distance (`<= 12.0 mm`), or T-topology/Star branch symmetry (`<= 0.50 mm`).
   - **Flight-Time & Skew Audit**: Full per-net table of L1 length, L4 length, via count, via z-delay, package delay, total flight time (ps), and pass/fail against `SK-1..SK-9`.

### 8.2 Quantitative Comparison Against Manual Baseline (`baseline/`)

The benchmark harness (`verify/benchmark.py`) strips all DDR copper from `baseline/zynq7020_ddr3_baseline.kicad_pcb` (preserving exact board outline, stackup, zones, and component placement), runs `ddr_router` across all 5 topologies (`fly_by`, `t_topology`, `daisy_chain`, `star`, `multidrop`), and emits a side-by-side scorecard comparing automated `fly_by` directly against the manual baseline:

| Benchmark Metric | Manual Baseline (`baseline/`) | Automated `ddr_router` (`fly_by`) | Target Goal |
| --- | --- | --- | --- |
| KiCad DRC Errors / Unconnected | Ground truth (`0 / 0`) | Automated check | **`0 / 0`** |
| Max / Mean Vias per DDR Net | Ground truth (`<= 2`) | Automated check | **`<= 2` max**, equal or lower mean |
| 3W / 4W / 5W Compliance (%) | Ground truth | Automated check | **`100%`** outside BGA neckdown |
| Return-Path Stitching Coverage (%) | Ground truth | Automated check | **`100%`** |
| Worst Intra-Pair Diff Skew (ps / mm) | Ground truth | Automated check | **`<= ±2.0 ps` (`<= ±0.34 mm`)** |
| Worst Intra-Byte `DQ-DQS` Skew (ps / mm) | Ground truth | Automated check | **`<= ±10.0 ps` (`<= ±1.65 mm`)** |
| Worst `ACC-CK` Skew per DRAM (ps / mm) | Ground truth | Automated check | **`<= ±10.0 ps` (`<= ±1.65 mm`)** |
| Write-Leveling `CK >= DQS` Pass | Ground truth | Automated check | **100% PASS** |
| Total DDR Wirelength (mm) & Bounding Area | Ground truth | Automated check | Within `±15%` of manual |
| End-to-End Runtime (seconds) | Manual hours | Automated wall-clock | **`< 60 s`** (Python 3.12) |

Visual regression renders (`verify/renderer.py`) automatically export `F.Cu`, `B.Cu`, composite, and zoomed BGA/fly-by PNGs via `kicad-cli pcb export svg` + `resvg-py`.

---

## 9. Complexity Analysis, Failure Modes & Mitigations

### 9.1 Computational Complexity & Runtime Budget (71 DDR Nets)

| Stage | Core Algorithm | Time Complexity | Memory | Target Runtime (Python 3.12) |
| --- | --- | --- | --- | --- |
| **(a) S-Expr I/O & BGA Extract** | Linear AST walk + k-d pitch clustering | $O(N_{\text{tokens}} + P \log P)$ | `< 30 MB` | `< 0.5 s` |
| **(b) Topology Synthesizer** | Geometric projection / bisector / Steiner | $O(N_{\text{nets}} \cdot M_{\text{dram}})$ | `< 10 MB` | `< 0.1 s` |
| **(c) BGA Escape + Pin-Swap** | MCMF (`networkx`) + Hungarian (`scipy`) | $O(V_b E_b \log V_b + 4 \cdot 8^3)$ | `< 25 MB` | `< 0.5 s` |
| **(d) Global Router + Stitching** | Via-bounded A* on `1 mm` 2-layer tiles | $O(N_{\text{nets}} \cdot K_{\max} |V_g| \log |V_g|)$ | `< 40 MB` | `< 2.0 s` |
| **(e) Detailed PathFinder** | Corridor-bounded octilinear A* + `STRtree` | $O(T_{\text{iter}} \cdot N_{\text{rip}} \cdot |V_{\text{corr}}| \log |V_{\text{corr}}|)$ | `< 150 MB` | `5–25 s` |
| **(f) Length & Skew Tuning** | Free-space scan + binary-search trombones | $O(N_{\text{nets}} \cdot S_{\text{pts}} \log M_{\text{seg}})$ | `< 50 MB` | `2–8 s` |
| **(g) Verification + `kicad-cli`** | `STRtree` audit + `kicad-cli pcb drc` | $O(M_{\text{seg}} \log M_{\text{seg}})$ + CLI | `< 100 MB` | `3–6 s` |
| **Total End-to-End** | — | — | **`< 250 MB`** | **`~12–42 s`** |

*(If Stage (e) inner A* loops ever become a hotspot on larger boards, the 2D numpy cost-grid priority queue can be vectorized or accelerated with Cython/Numba without changing any module interfaces.)*

### 9.2 Engineering Failure Modes & Concrete Mitigations

| Failure Mode | Root Cause on 4-Layer 0.8 mm BGA | Mitigation Built Into Architecture |
| --- | --- | --- |
| **BGA escape gridlock** | Inner rings trapped behind outer rings on only 2 routing layers | MCMF globally optimizes all escape channels jointly; `DQ` intra-byte pin-swap eliminates crossings before escape; 96-ball FBGA empty center alley (cols 4–6) explicitly opened as a routing highway |
| **Fly-by exceeding 2-via cap** | Trunk routed on L4 tries to via up separately at `U1`, `U2`, `U3` (3+ vias) | Augmented state space `(x, y, layer, k <= 2)` forces either all-L1 fly-by (`0` vias) or single `L1 -> L4 -> L1` underpass (`2` vias) popping up before `U2` so `U2 -> U3 -> VTT` stays on L1 |
| **3W channel exhaustion on `JLC04161H-7628`** | `0.34 mm` SE trace requires `1.02 mm` C2C pitch (`26` ACC nets need `~27 mm` corridor width) | Global router measures exact 3W pitch demand before detailed routing; spreads bus across L1 + L4 corridors and warns early if board area is physically insufficient for 7628 + 3W |
| **Meander starvation** | Shortest net boxed in by tight parallel neighbors with no lateral room for trombones | Stage (d) reserves explicit meander pockets per byte lane; Stage (f) performs corridor push-and-shove space borrowing and, if needed, triggers a Stage (e) detour feedback pass |
| **Broken L4 return path across L3 split** | L4 trace crosses `1.35 V VDD_DDR` / `GND` or `VTT`/`VREF` island boundary on `In2.Cu` | L3 zone polygon boundaries are exported as hard keepout barriers to L4 global & detailed routers (`cost = +inf`), and verified independently in Stage (g) |
| **T-topology / Star congestion spike at split point** | 26 ACC+CK nets all splitting at identical $(x, y)$ coordinate | Stage (b) staggers branch/hub nodes monotonically along a 45° diagonal bus-order line spaced by `>= 3W` (`0.42 mm`) so parallel branches fan out cleanly without crossovers |
| **KiCad 10 S-expression compatibility drift** | Missing UUIDs, wrong pad rotation sign, or stale zone fills triggering false DRC errors | Lossless AST preservation + deterministic UUIDv5 generation + mandatory `--refill-zones` in `kicad-cli pcb drc` + automated unit test round-tripping the real `baseline/` board |

---

## 10. Phased Implementation Roadmap & Acceptance Gates

| Phase | Scope & Deliverables | Automated Acceptance Gate (`pytest` + `kicad-cli`) |
| --- | --- | --- |
| **Phase 1: Core I/O, Config & Independent Verifier** | `config/` (`schema.py`, `presets.py`), `model/`, `io/` (`sexp_codec.py`, `kicad_reader.py`, `kicad_writer.py`), `verify/` (`kicad_drc.py`, `hs_auditor.py`, `renderer.py`) | Lossless round-trip of `baseline/zynq7020_ddr3_baseline.kicad_pcb` produces `0` diff in DRC (`0` errors); `hs_auditor.py` reproduces every baseline length, via count, and 3W metric within `0.02 mm` |
| **Phase 2: Topology Synthesizer & 0.8 mm BGA Escape** | `topology/` (all 5 topologies + P2P), `escape/` (`bga_grid.py`, `mcmf_escape.py`, `pin_swap.py`) | 100% escape of all 71 DDR nets on `U1`, `U2`, `U3` with `<= 1` dogbone via/pin, `0` BGA DRC errors, and verified crossing reduction via `DQ` intra-byte pin-swap |
| **Phase 3: Global Router & Stitching Via Planner** | `global_route/` (`tile_grid.py`, `via_bounded_router.py`, `stitching.py`) | 100% of 71 nets globally routed with `<= 2` vias/net, `0` L3 plane-split crossings, and `100%` L1<->L4 return-path coverage |
| **Phase 4: Detailed Octilinear & Diff-Pair Router** | `detail_route/` (`clearance_kernel.py`, `octilinear_astar.py`, `diff_pair_router.py`, `pathfinder.py`) | `0` shorts, `0` unconnected items, `100%` 3W/4W/5W compliance outside BGA neckdown, `0` `kicad-cli pcb drc` errors on stripped baseline board |
| **Phase 5: Length & Skew Tuning Engine** | `length_tune/` (`delay_model.py`, `phase_bump.py`, `meander_synth.py`, `skew_solver.py`) | All `SK-1..SK-9` timing budgets PASS (`±2 ps` diff, `±10 ps` DQ-DQS & ACC-CK per DRAM, `CK >= DQS`) with `0` DRC errors and `>= 3W` meander self-spacing |
| **Phase 6: Multi-Topology Sweep & Baseline Benchmark** | `cli.py`, `verify/benchmark.py`, full regression suite across `fly_by`, `t_topology`, `daisy_chain`, `star`, `multidrop`, and `JLC04161H-7628` | Complete benchmark scorecard comparing `ddr_router` vs manual `baseline/`, plus rendered copper PNGs and `0` DRC across all supported topologies |
