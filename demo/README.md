# Guided routing scenarios

[Open the editor](https://al-255.github.io/ddr-router-test/). Select a **Scenario** to start from a KiCad placement. [Zynq-7020](https://al-255.github.io/ddr-router-test/?scenario=zynq) has 71 signals and 98 controller-to-memory paths. [Kintex-7 325T](https://al-255.github.io/ddr-router-test/?scenario=kintex) has 115 signals and 196 IC paths across four receivers. Both use the four-layer JLC04161H-3313 stackup.

## Reproduce a run

Open **Examples**, select a layout and click **Route All**. The WebAssembly router starts with an empty copper layer and runs in a browser worker. Click the example name in the sidebar to compare the measurements. The reload button restores its placement and guides. A link with `?example=` opens the original inputs. Export JSON to keep edits.

| Scenario | Example | Guided nets | IC paths | Reference checks |
|---|---|---:|---:|---|
| Zynq | [Split clock, all groups](https://al-255.github.io/ddr-router-test/?example=matched) | 71 | 98 | 36 data, 48 command and 5 pair checks pass. All 91 checkpoints reached |
| Zynq | [Winding guide](https://al-255.github.io/ddr-router-test/?example=winding) | 44 | 44 | All byte lengths matched |
| Zynq | [Tall loop](https://al-255.github.io/ddr-router-test/?example=tall) | 44 | 44 | Matched, exceeds 140 mm |
| Zynq | [Narrow guides, all groups](https://al-255.github.io/ddr-router-test/?example=seven) | 71 | 98 | 36 data and 5 pairs pass, 42 of 48 commands pass |
| Kintex | [Four memories, all groups](https://al-255.github.io/ddr-router-test/?example=row) | 115 | 196 | 72 data, 96 command and 9 pair checks pass. All 127 checkpoints reached |
| Kintex | [Eight bytes, wide guides](https://al-255.github.io/ddr-router-test/?example=bank) | 88 | 88 | 72 data and 8 pairs pass. All 88 checkpoints reached |
| Kintex | [Eight bytes, narrow guides](https://al-255.github.io/ddr-router-test/?example=eight) | 88 | 88 | 72 data and 8 pairs pass. Partial guide coverage |
| Kintex | [Four-receiver clock](https://al-255.github.io/ddr-router-test/?example=clock) | 2 | 8 | Coupled and matched at four receivers |

**Reproduced** means the run matches the saved browser measurements, including any warnings. Runtime varies by device. The full-board Python benchmarks include termination and verification stages outside the browser preview.

## Editing

- Drag a package to move it. Right-click during the drag to rotate 90 degrees. The package inspector also accepts numeric coordinates and rotations.
- Select a signal group in the side panel or on a straight connection hint. Drag a hint to place a waypoint. Draw path supports both continuous strokes and individual clicks. Move a vertex to edit it, click a segment to add a vertex, or right-click a vertex to remove it.
- Use Select or a modifier click to select multiple groups. Share guide links their path, width and layer preferences. Unlink keeps the individual guide copies. A linked bundle negotiates its wires together.
- Guide width ranges from one 3W pitch per signal to 50 mm. The Zynq trace width is 0.14 mm. Width is the preferred corridor size, not an electrical spacing guarantee.
- Route All includes every group with a drawn guide. Other routed copper stays in place. The action can be cancelled or undone as a batch.
- Select the Zynq clock and enable **Prefer split clock** for a front-layer stem with two matched back-layer branches. If the split has no room, the editor can use a chain and reports that change. The matched example uses a short jog in the editable clock guide to add delay to both branches.
- Click the dimensions to resize or fit the board. Dragging outside the outline also expands it. A large resize keeps the layout in view. Use Fit layout (`F`) to frame the components, guides and copper, or the zoom readout (`Shift+F`) to see the entire outline. Neither changes the board size.
- Use the layer control in the status bar to color routed copper by layer. Straight hints have no assigned layer.
- Export produces a JSON layout or a PNG of the current view. Coordinates are in millimetres relative to the upper-left corner. Front and back use indices 0 and 1.

## Measurements

Routing uses the active packages and guides to choose search windows. Long bundles can use separate endpoint searches joined by parallel tracks. The grid solver removes empty coordinate spans, restores straight runs, then checks the result against the original pads and copper. Guide coverage uses the original width and coordinates. Route All negotiates independent guides together where possible and reports partial coverage.

On an evenly spaced memory row, the router can plan the shared bus in a single repeating interval. It chooses escape vias, lays out the clock rails together, then fills in the command tracks around them. The controller feeders and data groups negotiate the remaining space together. The four-memory example includes a clock jog that changes the delay on both rails. Editing the receiver positions or pin arrangement can trigger the slower general search.

The editor keeps its canvas the size of the viewport, clips long strokes and draws relative to the visible area. Empty space outside the search windows does not increase grid size. Moving chips, adding turns, or placing obstacles inside those windows can change routing time. Coordinates use JavaScript numbers with a 0.1 mm placement grid. Very large coordinates eventually lose precision.

The preview checks connectivity, compares DQ and DM lengths to their local mean DQS length, checks pair skew at each receiver, and reports via-count and maximum-length issues. Commands are compared to the mean CK length at the same receiver. Reset uses a separate timing domain and is excluded from the command count. The clock and command via limits apply to each source-to-receiver path. Enforce differential builds coupled rails for the clock by default and is optional for DQS. Parallel coverage is measured by projected same-layer overlap between rails separated by 0.235 to 0.365 mm.

The preview omits terminations, power distribution, package delays, fabrication checks, KiCad DRC and simulation of crosstalk and impedance. A routed group can still violate an electrical limit. In particular, a very long guide can exceed the 140 mm DQ limit even with matched trace lengths.

## Local build

Use Node.js 22 or newer and Emscripten 4.0.21 with `em++` on the path.

```sh
node demo/build.mjs
node --test demo/tests/editor.test.mjs
node demo/benchmark.mjs
python3 -m http.server 8848 --bind 127.0.0.1 --directory demo/dist
```

Open [the local editor](http://127.0.0.1:8848/). For frontend-only edits after a build, run `node demo/build.mjs --static-only`. The Pages workflow publishes only the allowlisted static assets in `demo/dist`.

The linked-lane regression fixtures reproduce a winding guide and a long loop. Their checks cover all 44 nets, the total grid size, clearance, physical length matching, via equality and the expected maximum-length failure on the tall loop.

The catalog and benchmark runner share [scenarios.mjs](scenarios.mjs). After reviewing an intentional solver or fixture change, run `node demo/benchmark.mjs --record` and inspect the diff in [reference.mjs](reference.mjs). The recorder checks connectivity, clearance and enforced pairs before writing any measurements.
