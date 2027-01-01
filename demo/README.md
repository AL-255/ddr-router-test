# Zynq-7020 guided routing demo

[Open the editor](https://al-255.github.io/ddr-router-test/). Routing runs in a browser worker using the C++ octilinear router compiled to WebAssembly. The editor uses the three ICs from the four-layer Zynq-7020 DDR3L x32 example. It contains 71 signals and 98 controller-to-memory connections.

## Editing

- Drag a package to move it. Right-click during the drag to rotate 90 degrees. The package inspector also accepts numeric coordinates and rotations.
- Select a signal group in the side panel or on a straight connection hint. Drag a hint to place a waypoint. Draw path supports both continuous strokes and individual clicks. Move a vertex to edit it, click a segment to add a vertex, or right-click a vertex to remove it.
- Use Select or a modifier click to select multiple groups. Share guide links their path, width and layer preferences. Unlink keeps the individual guide copies. A linked bundle negotiates its wires together.
- Guide width ranges from one 3W pitch per signal to 50 mm. The Zynq trace width is 0.14 mm. Width is the preferred corridor size, not an electrical spacing guarantee.
- Route All includes every group with a drawn guide. Other routed copper stays in place. The action can be cancelled or undone as a batch.
- Click the dimensions to resize or fit the board. Dragging outside the outline also expands it. A large resize keeps the layout in view. Use Fit layout (`F`) to frame the components, guides and copper, or the zoom readout (`Shift+F`) to see the entire outline. Neither changes the board size.
- Use the layer control in the status bar to color routed copper by layer. Straight hints have no assigned layer.
- Export produces a JSON layout or a PNG of the current view. Coordinates are in millimetres relative to the upper-left corner. Front and back use indices 0 and 1.

## Measurements

Routing uses the active packages and guides to choose search windows. Long bundles can use separate endpoint searches joined by parallel tracks. The grid solver removes empty coordinate spans, restores straight runs, then checks the result against the original pads and copper. Guide coverage uses the original width and coordinates. Route All negotiates independent guides together where possible and reports partial coverage.

The editor keeps its canvas the size of the viewport, clips long strokes and draws relative to the visible area. Empty space outside the search windows does not increase grid size. Moving chips, adding turns, or placing obstacles inside those windows can change routing time. Coordinates use JavaScript numbers with a 0.1 mm placement grid. Very large coordinates eventually lose precision.

The preview checks connectivity, compares the lengths of DQ and DM to their own mean DQS length, checks pair skew at each receiver, and reports via-count and maximum-length issues. Enforce differential builds coupled rails for the clock by default and is optional for DQS. Parallel coverage is measured by projected same-layer overlap between rails separated by 0.235 to 0.365 mm.

The preview omits terminations, power distribution, package delays, fabrication checks, KiCad DRC and simulation of crosstalk and impedance. A routed group can still violate an electrical limit. In particular, a very long guide can exceed the 140 mm DQ limit even with matched trace lengths.

## Local build

Use Node.js 22 or newer and Emscripten 4.0.21 with `em++` on the path.

```sh
node demo/build.mjs
node --test demo/tests/editor.test.mjs
python3 -m http.server 8848 --bind 127.0.0.1 --directory demo/dist
```

Open [the local editor](http://127.0.0.1:8848/). For frontend-only edits after a build, run `node demo/build.mjs --static-only`. The Pages workflow publishes only the allowlisted static assets in `demo/dist`.

The linked-lane regression fixtures reproduce a winding guide and a long loop. Their checks cover all 44 nets, the total grid size, clearance, physical length matching, via equality and the expected maximum-length failure on the tall loop.
