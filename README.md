# DDR Router for KiCad

An automated DDR3/DDR3L PCB router for KiCad targeting low-layer-count stackups (JLCPCB 4-layer), designed around a **Xilinx Zynq-7020 (`XC7Z020-CLG400`)** PS DDR Bank 502 connected to **2x DDR3L x16 (`MT41K256M16TW-107`, 96-ball FBGA, 0.8 mm pitch)** forming a 32-bit DDR3L memory subsystem.

## Target Hardware & Stackup

- **SoC**: Xilinx Zynq-7020 (`XC7Z020-CLG400`), PS DDR Bank 502 (32-bit interface: `DQ[31:0]`, `DQS[3:0]_P/N`, `DM[3:0]`, `A[14:0]`, `BA[2:0]`, `RAS_B`, `CAS_B`, `WE_B`, `CS_B`, `CKE`, `ODT`, `DRST_B`, `CK_P/N`).
- **Memory**: 2x Micron `MT41K256M16TW-107` (16-bit DDR3L, 96-ball FBGA, 0.8 mm pitch) with VTT termination resistors.
- **Primary Stackup**: JLCPCB 4-layer **`JLC04161H-3313`** (1.6 mm nominal thickness: `F.Cu` 1 oz signal, `In1.Cu` 0.5 oz solid GND plane, `In2.Cu` 0.5 oz PWR/GND reference plane, `B.Cu` 1 oz signal), with **`JLC04161H-7628`** as secondary preset.

## Planned Capabilities

- **User-Selectable Topologies** for Address/Command/Control/Clock nets (plus point-to-point byte lanes for `DQ`/`DQS`/`DM`):
  - **Fly-by** (with end-of-chain VTT termination)
  - **T-topology** (balanced symmetric branches)
  - **Daisy-chain**
  - **Star**
  - **Multidrop**
- **Strict Design Rules & High-Speed Constraints**:
  - Configurable **3W / kW crosstalk spacing** (e.g., 3W intra-group, 4W–5W clock/inter-group, with documented BGA neckdown handling)
  - **Via count limits** per net/net class (e.g., <= 2 vias per DDR signal net, matched via counts within byte lanes, and GND return-path stitching vias near `L1 <-> L4` transitions)
  - **Impedance-controlled** single-ended (50 ohm) and differential (100 ohm) trace geometries calibrated to the target JLCPCB stackup
  - **DDR3L length / flight-time skew matching** (intra-byte `DQ`-to-`DQS`, intra-pair differential skew, `DQS`-to-`CK` write-leveling bounds, and `Addr/Cmd/Ctrl`-to-`CK` skew, including via z-delay)
  - **Automated verification** via custom geometric rule checks plus `kicad-cli pcb drc`

## Repository Structure

```text
.
├── baseline/                  # Manually routed KiCad reference project & report
├── docs/
│   ├── ENVIRONMENT.md         # Local toolchain paths, versions, and invocation guide
│   ├── STACKUP_AND_CONSTRAINTS.md  # Stackup impedance, pinouts, and constraint schema
│   └── ALGORITHM_PLAN.md      # Automated DDR router architecture & algorithm design
├── src/
│   └── ddr_router/            # Automated KiCad DDR router Python package
├── tests/                     # Automated unit & integration tests (planned)
├── pyproject.toml             # Python package configuration & dependencies
└── README.md
```

## Quick Start

See [docs/ENVIRONMENT.md](docs/ENVIRONMENT.md) for exact KiCad (`kicad-cli`, `pcbnew`) and Python `.venv` paths and commands on this workstation.
