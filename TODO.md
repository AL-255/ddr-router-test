# DDR Router development status

Use the [integration guide](README.md), [verified boards](examples/verified), and
[guide and copper comparison](docs/figures/zynq_comparison.png) as the current
reference. Earlier reports describe previous revisions. A pass requires the
selected interface limits and the saved and refilled KiCad DRC checks.

## P0. Routing and length matching

- [x] Route the four-layer Zynq-7020 with 0201 termination below 1,849 mm² board area. The [placed input](examples/experimental/zynq_4layer_placed.kicad_pcb) occupies 1,801.36 mm². The [T result](examples/verified/zynq_4layer.json) closes 36/36 data and 48/48 command comparisons and all 125 paths. Receiver-level adjustments handle the long A11 route and short commands. The board uses JLC04161H-3313.
- [x] Preserve matched byte lanes during stage 4.5 and tune against the local clock and strobe at each receiver. Run the [geometry regressions](tests/test_local_repairs.py) after changing the tuning passes.
- [x] Render same-scale planner, copper, and timing figures with [render_ddr_results.py](benchmarks/render_ddr_results.py). Keep the actual planned corridors and differential paths in each report. Historical progress plots remain historical.
- [ ] Increase the four-layer timing margin and find a compact fly-by placement that passes the same checks. The initial T result has only 0.0066 mm of physical command margin. A second verified tuning pass raised this to 0.6363 mm at the same area. Recheck both length and delay after every width or placement change.
- [x] Run multiple Kintex-7 XC7K325T generations with both topologies and check the saved boards. The four-memory benchmark has 115 DDR nets and 223 source-to-sink paths. Its 24 shared commands give 96 command comparisons. CK is the reference and the resets are separate. The earlier 104-command assumption does not match this netlist.
- [ ] Close the Kintex x64 checks on a **common** four-layer placement for fly-by and T. Retain the 35 0201 resistors, board area under 6,400 mm², 223 paths, dual DRC, and at most 6.35 mm overshoot. Check all nine physical pairs at 12 sinks for matched via counts and at most 0.25 mm skew. Enforce all 72 data and 96 command comparisons, the device via budget and NEXT. The [terminated row](examples/experimental/kintex7_4layer_placed.kicad_pcb) now connects all paths with two clean DRC runs. Data skew, NEXT and single-ended impedance remain open. The historical benchmark allows 85% single-ended and 88% differential impedance coverage. The public defaults require 90% for each.
- [ ] Make the larger benchmark consistently finish under 60 seconds. Profile native negotiated congestion, coupled clock construction and elastic length tuning separately. Preserve failed trials in the search history.
- [ ] Generate a final Kintex timing and guide comparison when both topologies close. Never mark a board as passed using connectivity alone.

## P1. Performance and portability

- [x] Parallelize isolated saved and refilled DRC and the cold EM lookup-table build. Reuse a process pool for RL rollouts and vary the native portfolio for trailing jobs.
- [x] Merge 8-byte base, hot cell and A* records, the SIMD priority queue and shared-grid search in [native_octilinear.cpp](src/ddr_router/xp/native_octilinear.cpp). Preserve corridor costs, fly-by guards and neighborhood refinement.
- [x] Add compiler discovery, an architecture-specific native cache and optimized compiler flags in [native_build.py](src/ddr_router/xp/native_build.py). Ship the C++ files and headers in the Python wheel.
- [x] Integrate native clearance tests for rotated pads, traces and vias. Check parity with [test_spatial_clearance.py](tests/test_spatial_clearance.py). Index local pad, trace and via candidates for stitching and cleanup.
- [ ] Reduce the remaining coupled-backbone collision and path-search time on the four-DRAM T layout. Keep the existing double-precision electrical checks for verification. Benchmark the optional tokenizer and EM prototypes before replacing production implementations.
- [ ] Verify AVX2 and scalar paths on x86-64 Linux and Windows, and MSVC or clang-cl on Windows ARM64. Performance claims in the README refer to the measured host only.
- [ ] Repeat serial benchmarks on a second machine. Record cold and warm runs separately and report the tail of the runtime distribution.

## P2. Generalization and integration

- [x] Provide controller-independent [interface and limits](src/ddr_router/interface.py), [ball maps and placement](src/ddr_router/design.py), [guided routing and checking](src/ddr_router/api.py), and [area search](src/ddr_router/search.py).
- [x] Train a contextual area policy on the retained 3313 and bus examples plus measured synthetic maps. Evaluate held-out aligned and shuffled maps separately. The active DDR presets are the JLC 3313 four-, six- and eight-layer stacks.
- [x] Measure bounded search on independently shuffled single-memory packages. The [serial holdout run](benchmarks/area_policy/holdout/retry.json) passed 18 of 18 within a minute after correcting center-to-center length measurements. The slowest search finished in 29.45 seconds.
- [ ] Improve single-action selection on crossed four-layer banks. The initial action passed 15 of 18 fresh shuffled maps. Both x16 maps and one x8 map on four layers needed retries. Add further held-out layouts with several receivers, inactive balls and dissimilar pitches.
- [x] Package the CLI and [KiCad action](src/ddr_router/kicad_action). Keep external reference boards and KiCad session files out of version control.
- [ ] Broaden independent tests beyond single-domain DDR3/DDR3L layouts. Add rank-specific command and timing models before claiming multi-rank coverage.
- [ ] Validate the six- and eight-layer stack declarations against the supplied fabrication data. Electrical checks use preset gaps where an archived board disagrees.
- [ ] Extend the strict six-layer area versus skew study on inner signal layers. Keep archived two-layer buses separate from DDR support.
- [ ] Exercise the action in an interactive KiCad 10 installation on every target OS and verify schematic synchronization for user-authorized DQ swaps.
