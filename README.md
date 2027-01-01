# DDR Router for KiCad

Route a placed memory interface or generate a KiCad 10 breakout from a controller and memory ball maps. The Python library and CLI share a routing policy, a C++17 search engine, and a checker that reads the saved board back from disk.

[Start with a package map](examples/interfaces/custom_x8.yaml) · [Use an existing PCB](examples/interfaces/zynq_6layer.yaml) · [See the routing guides](docs/figures/zynq_comparison.png) · [Open issues](TODO.md)

## Try the browser editor

Choose a **Scenario** in the [live editor](https://al-255.github.io/ddr-router-test/) or open a tested placement below. Click **Route All** to generate fresh copper from the visible guides. Click the example name to compare the run with its reference.

- [Zynq-7020 with a split clock](https://al-255.github.io/ddr-router-test/?example=matched) routes 71 signals to 98 IC receivers. The reference passes 36 data, 48 command and 5 pair length checks.
- [Kintex-7 with four memories](https://al-255.github.io/ddr-router-test/?example=row) routes 115 signals to 196 IC receivers. The reference passes 72 data, 96 command and 9 pair length checks. The [eight byte lanes](https://al-255.github.io/ddr-router-test/?example=bank) and [four-receiver clock](https://al-255.github.io/ddr-router-test/?example=clock) can also be run separately.

The [browser benchmarks](demo/README.md) count paths between IC pads. The KiCad benchmarks below include passive terminations, modeled delays, impedance, crosstalk and two DRC runs. For example, the Zynq board adds 27 termination paths to the 98 IC paths.

## Install

Use Python 3.10 or later, KiCad 10 with `kicad-cli`, and a C++17 compiler. Install in a virtual environment from the repository root.

```sh
python -m pip install -e ".[dev]"
ddr-router --help
```

The first native run builds the router and clearance library in a private temporary cache. Set `CXX` to a compiler executable if auto-detection cannot find Clang, GCC, or MSVC. Pass `--kicad-cli PATH` to select a specific KiCad installation. For the optional PCB Editor action, run `ddr-router install-kicad-plugin --directory PATH` with your KiCad scripting plugins directory and refresh action plugins. Keep the Python environment installed.

## Route a design

```sh
ddr-router route-design --input examples/interfaces/custom_x8.yaml --output out/custom.kicad_pcb --report out/custom.json --plot out/custom.png
ddr-router plot-ddr --report out/custom.json --output out/guide.svg
ddr-router check-ddr --input out/custom.kicad_pcb --interface examples/interfaces/custom_x8.yaml --report out/custom_check.json
ddr-router route-design --input examples/interfaces/shuffled_x8.yaml --output out/shuffled.kicad_pcb --report out/shuffled.json --plot out/shuffled.png --attempts 12 --search-budget 59 --first-pass
ddr-router route-ddr --input examples/experimental/zynq_4layer_placed.kicad_pcb --interface examples/interfaces/zynq_4layer.yaml --output out/x32.kicad_pcb --report out/x32.json --plot out/x32.svg
ddr-router check-ddr --input out/x32.kicad_pcb --interface examples/interfaces/zynq_4layer.yaml --report out/check.json
```

Use a separate output path. The commands return a nonzero status on failed checks. A failed candidate can still be written for diagnosis. Inspect `failures`, `warnings`, `checks`, and any `pin_swaps` before using a board.

```python
from ddr_router import Guide, MemoryDesign, plot_ddr, route_design

design = MemoryDesign.load("examples/interfaces/custom_x8.yaml")
design.interface.stackup = "JLC06161H-3313"
design.interface.guides = [
    Guide(nets=["sample+"], layer="In3.Cu", bounds_mm=(5, 5, 9, 15), penalty=30)
]
report = route_design(design, "out/guided.kicad_pcb")
plot_ddr(report, "out/guided.png", interface=design.interface)
print(report.passed, report.failures, report.routing_area_mm2, report.runtime_s)
```

The optional `--plot` writes PNG, SVG, or PDF. On the left, dashed lines show the planned channels, diamonds mark junctions, solid dark lines show coupled backbones and dotted boxes mark user corridors. The right panel shows the final copper at the same scale. For a search, call `plot_ddr(result.best, ...)`. New reports store the resolved interface. Reopen a saved plan with `plot_ddr(RouteReport.load("out/custom.json"), "out/guide.svg")` or use `plot-ddr`. Keep the JSON beside its board or use `--pcb` to locate it. An audit alone cannot recover the original plan.

### Supply a new controller or memory

- **Placed KiCad board** · Use `MemoryInterface` with `route_ddr` or `evaluate_ddr`. Use your actual net names or a pad selector such as `{ref: U17, pad: B4}`. Declare the source, ordered memories, one clock pair, data lanes, commands, optional resets, stackup, and device limits. Each lane has one receiving memory, DQ signals, a strobe pair, and an optional mask.
- **Package map** · Use `MemoryDesign` with `route_design`. Supply a grid of rows with pitch and diameter or individual named balls with `xy_mm` relative to the package center. In a row, `null` omits a ball and `'-'` creates an unused pad. Rotations use multiples of 90 degrees. Set every package's `at_mm` and the board size for fixed placement, or omit positions for automatic placement. The generated board is a DDR breakout. Add the actual power network, termination, decoupling, and non-DDR circuitry to a production design.
- **Guidance** · `guides` are soft rectangular preferences in board millimeters, ordered as xmin, ymin, xmax, ymax. A signal-layer name is optional. A strobe layer request applies to both rails. Routed reports expose the user requests, the planner's sketch or aligned channels, and the differential backbone geometry under `routing_guides`. The planner can bypass a sketch when it locks coupled pairs. Final copper can differ after tuning.
- **Pin swapping** · `allow_dq_swaps` defaults to false. Only enable it when the devices and controller configuration permit exchanging DQ balls within one lane. Reconcile the reported changes with your schematic before fabrication.
- **Timing** · Override the [limits](src/ddr_router/interface.py) with the controller and memory requirements. Set `flight_time.via_ps` and `flight_time.pads_ps` by reference and pad number for known package delays. The default uses board trace delay and zero extra via and package delay.

The supported DDR presets are `JLC04161H-3313`, `JLC06161H-3313`, and `JLC08161H-3313`. The data model covers one clock domain with point-to-point data groups. The tested devices use DDR3/DDR3L. New pinouts, shared buses, and timing budgets can be infeasible. The library does not infer electrical limits from a device name.

## Measured results

Each row is one end-to-end run with the packaged policy, warm native builds, and serial benchmarks on ARM64 macOS with KiCad 10.0.9. Times include saved-board verification. Area is the projected DDR routing envelope from the alpha outline, measured once across signal layers. Different placements and topologies prevent attributing area differences to layer count alone.

| Design | Layers | Paths | Time (s) | Covered (mm²) | Board (mm²) | Worst DQ (ps) | Worst command (ps) | NEXT (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [Synthetic x8](examples/verified/custom_4layer.json) | 4 | 23 | 1.87 | 112.02 | 320 | 0.753 | 19.368 | 1.52 |
| [Synthetic x8](examples/verified/custom_6layer.json) | 6 | 23 | 2.24 | 112.01 | 320 | 0.628 | 19.615 | 1.27 |
| [Synthetic x8](examples/verified/custom_8layer.json) | 8 | 23 | 1.80 | 112.01 | 320 | 0.628 | 19.615 | 1.27 |
| [Single memory x16](examples/verified/single_6layer.json) | 6 | 76 | 16.05 | 398.68 | 1113 | 9.738 | 72.658 | 4.65 |
| [Zynq x32 T](examples/verified/zynq_4layer.json) | 4 | 125 | 48.96 | 1155.73 | 1801.36 | 9.313 | 124.277 | 7.48 |
| [Zynq x32 fly-by](examples/verified/zynq_6layer.json) | 6 | 125 | 31.17 | 775.43 | 1720 | 9.956 | 109.118 | 8.58 |
| [Zynq x32 T](examples/verified/zynq_8layer.json) | 8 | 125 | 43.14 | 615.77 | 1537.5 | 9.261 | 120.519 | 3.67 |

All seven [saved examples](examples/verified) passed KiCad DRC before and after refill and the configured engineering checks. The x32 designs each passed 36 data-to-strobe and 48 command-to-clock comparisons. Each check enforces **both** physical length and modeled delay, with these defaults.

| Check | Threshold |
|---|---|
| Intra-pair skew | 0.25 mm and 2 ps, equal via counts |
| DQ or DM relative to local DQS | 1.65 mm and 10 ps, equal byte via counts |
| Address, command, or control relative to local CK | 20 mm and 125 ps |
| Byte and command via budgets | 2 and 4 per path |
| Estimated worst multi-aggressor NEXT | At most 10% |
| Estimated impedance within 10% of target | At least 90% of single-ended and differential length |
| Weakest differential pair coupling | At least 80% of exposed length |

The smallest command-length margin on the four-layer design is 0.636 mm. The checker measures to the centers of pads and vias, and applies the specified vertical and package delays separately. Treat the numbers as model-based screening. The archived six- and eight-layer PCBs declare dielectric spacings that differ from the selected JLC presets. The reports flag this discrepancy. Confirm stackup, materials, package delay, termination, and signal integrity against the actual devices and fabricator before release.

![Routing guide, final copper, and timing distributions for three Zynq x32 layouts](docs/figures/zynq_comparison.png)

[Synthetic x8 guides and copper](docs/figures/custom_4layer.png) · [Shuffled x8 guides and copper](docs/figures/shuffled_4layer.png) · [Single-memory x16 guides and copper](docs/figures/single_6layer.png) · [Inspect the four-layer clock and command paths on both sides](docs/figures/zynq_4layer_copper.png)

## Experimental Kintex-7 row

Use `python benchmarks/benchmark_memory.py --output out/row --cases kintex7_4layer` to route the [terminated x64 input](examples/experimental/kintex7_4layer_placed.kicad_pcb) with [its limits](examples/interfaces/kintex7_4layer.yaml). A failing electrical check returns a nonzero status. The 83.6 × 75.7 mm board includes 35 resistors. Its shared command tracks and staged differential escapes connect all 115 DDR nets and 223 paths. The saved and refilled files passed KiCad DRC in the measured 26.89 s run.

This board still fails electrical screening. The worst data skew was 33.48 mm and 204.77 ps, estimated worst NEXT was 14.06%, and 86.29% of the single-ended length met impedance tolerance. The web example measures IC paths in a different placement.

## Policy and search

The packaged contextual bandit estimates action rewards using measured routing trials with similar geometry, layer count, access, pin ordering, and topology. It chooses routing settings such as via cost, escape opening, strobe layers and clock length reserve. The native router constructs copper. Complete verified designs rank above failed ones, with a preference for smaller covered area. `optimize_ddr` can explore multiple actions and allowed channel widths, choosing the smallest verified absolute area. Set `first_pass=True` (CLI `--first-pass`) to stop at the first verified solution. Its search budget limits new attempts. Each running attempt finishes verification.

```python
from ddr_router import AreaPolicy, MemoryDesign, optimize_ddr

model = AreaPolicy.load()
result = optimize_ddr(MemoryDesign.load("examples/interfaces/custom_x8.yaml"),
                      "out/best.kicad_pcb", policy=model, attempts=4,
                      channels_mm=(4.0, 6.0), search_budget_s=55)
model.save("out/local-policy.json")
print(result.passed, result.best.routing_area_mm2, result.runtime_s)
```

Use `--policy` to load a local checkpoint and `--learn` to record new observations. The shipped policy includes 585 outcomes across 77 layouts, including the dense four-layer Zynq case. The detailed training records were rechecked on retained copper using center-to-center path lengths. Older records with partial metrics supply a prior and cannot earn the verified reward. Reference boards demonstrate reproducibility. The separate generalization tests use held-out pitch, geometry, rotations or pin maps.

| Evaluation cases | Fixed settings | One learned action | Learned with retries |
|---|---:|---:|---:|
| [Aligned pin banks](benchmarks/area_policy/transfer.json) | 15/15 | 15/15 | Not run |
| [Shuffled development maps](benchmarks/area_policy/shuffled.json) | 3/18 | 12/18 | [18/18](benchmarks/area_policy/retry.json) |
| [Shuffled holdouts](benchmarks/area_policy/holdout/shuffled.json) | 8/18 | 15/18 | [18/18](benchmarks/area_policy/holdout/retry.json) |

Across the 15 aligned layouts, covered area fell from 2,811.42 to 2,788.58 mm² (0.81% less). Some individual layouts grew. Seeds 105 and 919 informed the escape strategy. The fresh holdouts used seeds 4027 and 6271. For the six fresh layouts passing both fixed settings and the first policy action, total covered area changed from 1,021.60 to 1,018.67 mm². The longest serial holdout search took 29.45 seconds including verification, with a 59-second launch budget. These results cover synthetic single-memory x4, x8 and x16 pin banks on three stackups. They do not guarantee a solution for any arbitrary pinout or a hard runtime bound.

![Held-out area changes and completion counts](docs/figures/policy_transfer.png)

## Reproduction and source map

```sh
python benchmarks/benchmark_memory.py --output examples/verified
python benchmarks/benchmark_transfer.py --output benchmarks/area_policy --jobs 3
python benchmarks/benchmark_shuffled.py --output benchmarks/area_policy --jobs 3
python benchmarks/benchmark_shuffled.py --output benchmarks/area_policy --arms policy --attempts 16 --search-budget 59
python benchmarks/benchmark_shuffled.py --output benchmarks/area_policy/holdout --seeds 4027 6271 --jobs 2
python benchmarks/benchmark_shuffled.py --output benchmarks/area_policy/holdout --seeds 4027 6271 --arms policy --attempts 16 --search-budget 59
python benchmarks/render_ddr_results.py
python benchmarks/train_area_policy.py --output out/model.json --report out/validation.json
python -m pytest -q
```

| Task | Start here |
|---|---|
| Integrate a PCB or package map | [Public API](src/ddr_router/api.py), [interface](src/ddr_router/interface.py), [placement](src/ddr_router/design.py) |
| Search placements and routing settings | [Search](src/ddr_router/search.py), [area policy](src/ddr_router/rl_planner/area_policy.py), [measured trials](benchmarks/area_policy) |
| Inspect the router | [Pipeline](src/ddr_router/xp/pipeline_v2.py), [differential routing](src/ddr_router/xp/diff_pair_backbone.py), [native engine](src/ddr_router/xp/native_octilinear.cpp) |
| Check a route | [Geometry and timing](src/ddr_router/eval/quality_metrics.py), [electrical model](src/ddr_router/eval/em_solver.py), [KiCad DRC](src/ddr_router/verify/kicad_drc.py) |
| Inspect historical benchmarks | [Evaluation report](benchmarks/EVALUATION_REPORT.md), [26-case dataset](benchmarks/RL_TESTCASE_DATABASE_REPORT.md), [scorecard](benchmarks/benchmark_scorecard.md) |
