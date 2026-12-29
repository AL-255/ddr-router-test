# XP DDR3L Benchmark Scorecard (6-Tier Comparison)

## Summary Matrix

| Tier | Board | Profile | Topology | Stackup | KiCad 10 DRC (Err/Unc) | Bends (90°/Acute, %Obtuse) | Vias (Tot / Max / Byte<=2) | Diff Coupled % (Parity) | Nom Width % | 3W % | `|sum_L-graph_L|` | In1/In2 HS | SK-1..SK-9 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `legacy_v1_orig` | `v1_flyby_7628_orig` | `zynq7020_2x` | `fly_by` | `JLC04161H-7628` | `1303/0` | 2778/15 (11.25%) | 299 / 14 / 38/44 | 9.1% (MISMATCH) | 0.0% | 71.5% | 5.000mm (FAIL) | 0 (0.0mm) | FAIL (11) |
| `legacy_v1_orig` | `v1_flyby_orig` | `zynq7020_2x` | `fly_by` | `JLC04161H-3313` | `1295/0` | 2702/20 (16.96%) | 276 / 14 / 40/44 | 1.4% (MISMATCH) | 0.0% | 73.0% | 2.225mm (FAIL) | 0 (0.0mm) | FAIL (12) |
| `legacy_v1_orig` | `v1_multidrop_orig` | `zynq7020_2x` | `multidrop` | `JLC04161H-3313` | `1295/0` | 2602/18 (11.46%) | 301 / 15 / 36/44 | 22.6% (MISMATCH) | 0.0% | 77.3% | 1.575mm (FAIL) | 0 (0.0mm) | FAIL (11) |
| `legacy_v1_orig` | `v1_t_topology_orig` | `zynq7020_2x` | `t_topology` | `JLC04161H-3313` | `1295/0` | 2620/15 (11.70%) | 294 / 11 / 39/44 | 16.3% (MISMATCH) | 0.0% | 76.8% | 1.600mm (FAIL) | 0 (0.0mm) | FAIL (12) |
| `legacy_v1_matched` | `v1_flyby_7628_matched` | `zynq7020_2x` | `fly_by` | `JLC04161H-7628` | `0/0` | 2792/15 (13.79%) | 299 / 14 / 38/44 | 9.1% (MISMATCH) | 0.0% | 72.0% | 3.316mm (FAIL) | 0 (0.0mm) | FAIL (11) |
| `legacy_v1_matched` | `v1_flyby_matched` | `zynq7020_2x` | `fly_by` | `JLC04161H-3313` | `0/0` | 2734/20 (25.28%) | 276 / 14 / 40/44 | 1.4% (MISMATCH) | 0.0% | 73.7% | 2.225mm (FAIL) | 0 (0.0mm) | FAIL (12) |
| `legacy_v1_matched` | `v1_multidrop_matched` | `zynq7020_2x` | `multidrop` | `JLC04161H-3313` | `0/0` | 2602/17 (14.75%) | 301 / 15 / 36/44 | 28.3% (MISMATCH) | 0.0% | 77.2% | 1.575mm (FAIL) | 0 (0.0mm) | FAIL (9) |
| `legacy_v1_matched` | `v1_t_topology_matched` | `zynq7020_2x` | `t_topology` | `JLC04161H-3313` | `0/0` | 2614/0 (69.69%) | 306 / 11 / 34/44 | 15.3% (MISMATCH) | 0.0% | 77.9% | 0.800mm (FAIL) | 0 (0.0mm) | FAIL (8) |
| `baseline` | `baseline` | `zynq7020_2x` | `fly_by` | `JLC04161H-3313` | `0/0` | 13/2 (99.67%) | 147 / 4 / 44/44 | 41.1% (OK) | 97.2% | 90.9% | 0.463mm (FAIL) | 273 (373.4mm) | FAIL (4) |
| `baseline_codex` | `codex_control_routed` | `zynq7020_2x` | `fly_by` | `JLC04161H-3313` | `0/0` | 0/0 (100.00%) | 218 / 7 / 39/44 | 0.0% (MISMATCH) | 100.0% | 63.2% | 0.400mm (FAIL) | 0 (0.0mm) | FAIL (12) |
| `baseline_codex` | `codex_flyby_routed` | `zynq7020_2x` | `fly_by` | `JLC04161H-3313` | `0/0` | 0/0 (100.00%) | 208 / 10 / 44/44 | 97.1% (OK) | 90.9% | 56.2% | 0.424mm (FAIL) | 0 (0.0mm) | FAIL (11) |
| `baseline_codex` | `codex_flyby_tuned` | `zynq7020_2x` | `fly_by` | `JLC04161H-3313` | `0/0` | 0/0 (100.00%) | 208 / 10 / 44/44 | 97.0% (OK) | 95.0% | 70.6% | 0.424mm (FAIL) | 0 (0.0mm) | FAIL (6) |
| `baseline_codex` | `codex_multidrop_routed` | `zynq7020_2x` | `multidrop` | `JLC04161H-3313` | `0/0` | 2/0 (99.88%) | 206 / 8 / 44/44 | 97.0% (OK) | 93.0% | 52.1% | 0.441mm (FAIL) | 0 (0.0mm) | FAIL (11) |
| `baseline_codex` | `codex_multidrop_tuned` | `zynq7020_2x` | `multidrop` | `JLC04161H-3313` | `0/0` | 2/0 (99.91%) | 206 / 8 / 44/44 | 97.1% (OK) | 95.4% | 72.3% | 0.400mm (FAIL) | 0 (0.0mm) | FAIL (5) |
| `zynq7020_xp` | `daisy_chain` | `zynq7020_2x` | `daisy_chain` | `JLC04161H-3313` | `0/0` | 0/0 (100.00%) | 216 / 9 / 42/44 | 3.2% (MISMATCH) | 82.3% | 80.1% | 0.400mm (FAIL) | 0 (0.0mm) | FAIL (10) |
| `zynq7020_xp` | `flyby` | `zynq7020_2x` | `fly_by` | `JLC04161H-3313` | `0/0` | 0/0 (100.00%) | 200 / 9 / 41/44 | 0.0% (MISMATCH) | 83.6% | 75.9% | 0.300mm (FAIL) | 0 (0.0mm) | FAIL (10) |
| `zynq7020_xp` | `flyby_7628` | `zynq7020_2x` | `fly_by` | `JLC04161H-7628` | `0/0` | 0/0 (100.00%) | 217 / 9 / 42/44 | 0.3% (MISMATCH) | 46.9% | 49.0% | 0.200mm (FAIL) | 0 (0.0mm) | FAIL (11) |
| `zynq7020_xp` | `multidrop` | `zynq7020_2x` | `multidrop` | `JLC04161H-3313` | `0/0` | 0/0 (100.00%) | 202 / 9 / 42/44 | 0.0% (MISMATCH) | 82.0% | 81.3% | 0.302mm (FAIL) | 0 (0.0mm) | FAIL (10) |
| `zynq7020_xp` | `star` | `zynq7020_2x` | `star` | `JLC04161H-3313` | `0/0` | 2/0 (99.83%) | 221 / 8 / 38/44 | 0.0% (MISMATCH) | 83.2% | 77.4% | 0.341mm (FAIL) | 0 (0.0mm) | FAIL (11) |
| `zynq7020_xp` | `t_topology` | `zynq7020_2x` | `t_topology` | `JLC04161H-3313` | `0/0` | 0/0 (100.00%) | 217 / 9 / 42/44 | 0.0% (MISMATCH) | 83.3% | 81.6% | 0.386mm (FAIL) | 0 (0.0mm) | FAIL (12) |
| `kintex7_xp` | `k7_daisy_chain` | `kintex7_4x` | `daisy_chain` | `JLC04161H-3313` | `0/0` | 1/0 (99.97%) | 480 / 16 / 69/88 | 0.0% (MISMATCH) | 79.2% | 79.6% | 0.960mm (FAIL) | 0 (0.0mm) | FAIL (27) |
| `kintex7_xp` | `k7_flyby` | `kintex7_4x` | `fly_by` | `JLC04161H-3313` | `0/0` | 2/0 (99.92%) | 461 / 15 / 75/88 | 1.5% (MISMATCH) | 81.3% | 76.0% | 0.566mm (FAIL) | 0 (0.0mm) | FAIL (24) |
| `kintex7_xp` | `k7_multidrop` | `kintex7_4x` | `multidrop` | `JLC04161H-3313` | `0/0` | 0/0 (100.00%) | 477 / 16 / 66/88 | 0.6% (MISMATCH) | 81.8% | 76.6% | 0.702mm (FAIL) | 0 (0.0mm) | FAIL (23) |
| `kintex7_xp` | `k7_star` | `kintex7_4x` | `star` | `JLC04161H-3313` | `0/0` | 0/0 (100.00%) | 467 / 14 / 72/88 | 0.0% (MISMATCH) | 82.5% | 87.8% | 0.702mm (FAIL) | 0 (0.0mm) | FAIL (21) |
| `kintex7_xp` | `k7_t_topology` | `kintex7_4x` | `t_topology` | `JLC04161H-3313` | `0/0` | 0/0 (100.00%) | 462 / 14 / 74/88 | 0.0% (MISMATCH) | 82.2% | 79.7% | 0.841mm (FAIL) | 0 (0.0mm) | FAIL (19) |

## Skew Closure Details (`SK-1..SK-9`)

| Board | SK-1 (ps) | SK-2 (ps) | SK-3 (ps) | SK-4 min (ps) | SK-5 (ps) | SK-6a (ps) | SK-6b (ps) | SK-9 (mm) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `v1_flyby_7628_orig` | 66.30 (FAIL) | 270.98 (FAIL) | 210.47 (FAIL) | 139.45 (PASS) | 34.27 (PASS) | 432.79 (PASS) | 625.78 (PASS) | — |
| `v1_flyby_orig` | 394.18 (FAIL) | 95.51 (FAIL) | 286.79 (FAIL) | 296.88 (PASS) | 31.11 (PASS) | 280.45 (PASS) | 694.96 (PASS) | — |
| `v1_multidrop_orig` | 33.03 (FAIL) | 124.90 (FAIL) | 221.71 (FAIL) | 139.12 (PASS) | 36.54 (PASS) | 307.01 (PASS) | 684.74 (PASS) | — |
| `v1_t_topology_orig` | 386.90 (FAIL) | 84.52 (FAIL) | 306.06 (FAIL) | 379.32 (PASS) | 19.85 (PASS) | 267.81 (PASS) | 578.69 (PASS) | — |
| `v1_flyby_7628_matched` | 66.30 (FAIL) | 270.98 (FAIL) | 210.47 (FAIL) | 139.45 (PASS) | 38.80 (PASS) | 432.79 (PASS) | 625.78 (PASS) | — |
| `v1_flyby_matched` | 387.23 (FAIL) | 96.92 (FAIL) | 287.80 (FAIL) | 296.67 (PASS) | 31.54 (PASS) | 283.34 (PASS) | 694.96 (PASS) | — |
| `v1_multidrop_matched` | 33.03 (FAIL) | 122.04 (FAIL) | 221.71 (FAIL) | 136.85 (PASS) | 38.82 (PASS) | 307.01 (PASS) | 684.74 (PASS) | — |
| `v1_t_topology_matched` | 96.69 (FAIL) | 62.41 (FAIL) | 154.90 (FAIL) | 113.22 (PASS) | 75.00 (PASS) | 330.20 (PASS) | 578.63 (PASS) | — |
| `baseline` | 1.99 (PASS) | 9.77 (PASS) | 812.84 (FAIL) | 94.85 (FAIL) | 167.13 (PASS) | 362.35 (PASS) | 1103.86 (PASS) | — |
| `codex_control_routed` | 111.26 (FAIL) | 97.02 (FAIL) | 269.01 (FAIL) | 13.45 (PASS) | 47.22 (PASS) | 231.38 (PASS) | 671.26 (PASS) | — |
| `codex_flyby_routed` | 9.00 (FAIL) | 82.13 (FAIL) | 309.81 (FAIL) | -7.27 (FAIL) | 72.42 (PASS) | 210.40 (PASS) | 692.51 (PASS) | — |
| `codex_flyby_tuned` | 1.15 (PASS) | 79.31 (FAIL) | 214.33 (FAIL) | 87.00 (PASS) | 47.89 (PASS) | 210.40 (PASS) | 690.99 (PASS) | — |
| `codex_multidrop_routed` | 9.49 (FAIL) | 58.21 (FAIL) | 504.89 (FAIL) | 5.01 (PASS) | 60.38 (PASS) | 198.09 (PASS) | 707.92 (PASS) | — |
| `codex_multidrop_tuned` | 1.15 (PASS) | 36.60 (FAIL) | 408.64 (FAIL) | 99.04 (PASS) | 33.28 (PASS) | 198.09 (PASS) | 705.70 (PASS) | — |
| `daisy_chain` | 109.68 (FAIL) | 70.77 (FAIL) | 228.19 (FAIL) | 8.63 (PASS) | 75.13 (PASS) | 267.34 (PASS) | 620.71 (PASS) | — |
| `flyby` | 75.83 (FAIL) | 54.89 (FAIL) | 212.71 (FAIL) | 18.61 (PASS) | 36.27 (PASS) | 231.88 (PASS) | 598.58 (PASS) | — |
| `flyby_7628` | 91.27 (FAIL) | 98.87 (FAIL) | 198.85 (FAIL) | 26.58 (PASS) | 46.00 (PASS) | 263.00 (PASS) | 612.68 (PASS) | — |
| `multidrop` | 31.32 (FAIL) | 78.65 (FAIL) | 312.11 (FAIL) | 35.46 (PASS) | 95.50 (PASS) | 234.97 (PASS) | 568.65 (PASS) | — |
| `star` | 36.65 (FAIL) | 66.03 (FAIL) | 361.83 (FAIL) | 56.28 (PASS) | 48.59 (PASS) | 219.36 (PASS) | 598.05 (PASS) | — |
| `t_topology` | 43.33 (FAIL) | 74.73 (FAIL) | 349.42 (FAIL) | 54.88 (PASS) | 57.58 (PASS) | 218.78 (PASS) | 592.59 (PASS) | — |
| `k7_daisy_chain` | 117.99 (FAIL) | 135.10 (FAIL) | 234.70 (FAIL) | 118.45 (FAIL) | 113.45 (PASS) | 341.39 (PASS) | 1249.16 (FAIL) | — |
| `k7_flyby` | 38.49 (FAIL) | 78.88 (FAIL) | 397.91 (FAIL) | 31.36 (FAIL) | 108.21 (PASS) | 311.35 (PASS) | 1262.82 (FAIL) | — |
| `k7_multidrop` | 27.61 (FAIL) | 137.15 (FAIL) | 340.69 (FAIL) | 76.74 (PASS) | 116.18 (PASS) | 344.63 (PASS) | 1114.83 (PASS) | — |
| `k7_star` | 145.33 (FAIL) | 89.32 (FAIL) | 406.08 (FAIL) | 70.11 (PASS) | 105.05 (PASS) | 316.20 (PASS) | 1050.10 (PASS) | — |
| `k7_t_topology` | 45.19 (FAIL) | 176.35 (FAIL) | 366.15 (FAIL) | 56.28 (PASS) | 89.18 (PASS) | 437.54 (PASS) | 969.21 (PASS) | — |

## Differential Pair Coupling Details

| Board | Pair | Vias P/N | Parity | Open Len (mm) | Coupled % | Width OK % |
| --- | --- | --- | --- | --- | --- | --- |
| `v1_flyby_7628_orig` | `CK` | 4/8 | FAIL | 75.71 | 8.7% | 0.0% |
| `v1_flyby_7628_orig` | `DQS0` | 4/2 | FAIL | 15.30 | 0.0% | 0.0% |
| `v1_flyby_7628_orig` | `DQS1` | 0/2 | FAIL | 19.30 | 21.2% | 0.0% |
| `v1_flyby_7628_orig` | `DQS2` | 0/0 | OK | 14.10 | 15.6% | 0.0% |
| `v1_flyby_7628_orig` | `DQS3` | 2/2 | OK | 17.60 | 0.0% | 0.0% |
| `v1_flyby_orig` | `CK` | 6/5 | FAIL | 100.78 | 0.0% | 0.0% |
| `v1_flyby_orig` | `DQS0` | 2/2 | OK | 15.60 | 0.0% | 0.0% |
| `v1_flyby_orig` | `DQS1` | 2/2 | OK | 18.50 | 7.0% | 0.0% |
| `v1_flyby_orig` | `DQS2` | 4/2 | FAIL | 20.40 | 0.0% | 0.0% |
| `v1_flyby_orig` | `DQS3` | 2/2 | OK | 18.20 | 0.0% | 0.0% |
| `v1_multidrop_orig` | `CK` | 4/8 | FAIL | 70.31 | 0.3% | 0.0% |
| `v1_multidrop_orig` | `DQS0` | 2/2 | OK | 18.90 | 4.2% | 0.0% |
| `v1_multidrop_orig` | `DQS1` | 0/2 | FAIL | 14.20 | 51.4% | 0.0% |
| `v1_multidrop_orig` | `DQS2` | 0/0 | OK | 14.60 | 52.1% | 0.0% |
| `v1_multidrop_orig` | `DQS3` | 2/2 | OK | 20.50 | 4.9% | 0.0% |
| `v1_t_topology_orig` | `CK` | 6/8 | FAIL | 91.96 | 4.5% | 0.0% |
| `v1_t_topology_orig` | `DQS0` | 2/2 | OK | 17.30 | 0.0% | 0.0% |
| `v1_t_topology_orig` | `DQS1` | 2/4 | FAIL | 13.70 | 0.0% | 0.0% |
| `v1_t_topology_orig` | `DQS2` | 0/2 | FAIL | 19.00 | 7.4% | 0.0% |
| `v1_t_topology_orig` | `DQS3` | 2/2 | OK | 18.30 | 69.4% | 0.0% |
| `v1_flyby_7628_matched` | `CK` | 4/8 | FAIL | 75.71 | 8.7% | 0.0% |
| `v1_flyby_7628_matched` | `DQS0` | 4/2 | FAIL | 14.10 | 0.0% | 0.0% |
| `v1_flyby_7628_matched` | `DQS1` | 0/2 | FAIL | 19.30 | 21.2% | 0.0% |
| `v1_flyby_7628_matched` | `DQS2` | 0/0 | OK | 14.10 | 15.6% | 0.0% |
| `v1_flyby_7628_matched` | `DQS3` | 2/2 | OK | 17.60 | 0.0% | 0.0% |
| `v1_flyby_matched` | `CK` | 6/5 | FAIL | 100.78 | 0.0% | 0.0% |
| `v1_flyby_matched` | `DQS0` | 2/2 | OK | 15.60 | 0.0% | 0.0% |
| `v1_flyby_matched` | `DQS1` | 2/2 | OK | 18.50 | 7.0% | 0.0% |
| `v1_flyby_matched` | `DQS2` | 4/2 | FAIL | 21.60 | 0.0% | 0.0% |
| `v1_flyby_matched` | `DQS3` | 2/2 | OK | 19.19 | 0.0% | 0.0% |
| `v1_multidrop_matched` | `CK` | 4/8 | FAIL | 70.31 | 0.3% | 0.0% |
| `v1_multidrop_matched` | `DQS0` | 2/2 | OK | 18.90 | 4.2% | 0.0% |
| `v1_multidrop_matched` | `DQS1` | 0/2 | FAIL | 14.20 | 51.4% | 0.0% |
| `v1_multidrop_matched` | `DQS2` | 0/0 | OK | 14.60 | 52.1% | 0.0% |
| `v1_multidrop_matched` | `DQS3` | 2/2 | OK | 21.27 | 33.3% | 0.0% |
| `v1_t_topology_matched` | `CK` | 6/8 | FAIL | 95.02 | 4.8% | 0.0% |
| `v1_t_topology_matched` | `DQS0` | 2/2 | OK | 32.72 | 26.3% | 0.0% |
| `v1_t_topology_matched` | `DQS1` | 2/4 | FAIL | 26.25 | 12.0% | 0.0% |
| `v1_t_topology_matched` | `DQS2` | 0/2 | FAIL | 45.89 | 3.1% | 0.0% |
| `v1_t_topology_matched` | `DQS3` | 2/2 | OK | 41.04 | 30.2% | 0.0% |
| `baseline` | `CK` | 2/2 | OK | 131.19 | 90.7% | 96.6% |
| `baseline` | `DQS0` | 2/2 | OK | 38.98 | 14.4% | 88.4% |
| `baseline` | `DQS1` | 2/2 | OK | 20.04 | 47.2% | 100.0% |
| `baseline` | `DQS2` | 2/2 | OK | 22.21 | 0.8% | 100.0% |
| `baseline` | `DQS3` | 2/2 | OK | 43.26 | 52.5% | 100.0% |
| `codex_control_routed` | `CK` | 3/7 | FAIL | 42.76 | 0.0% | 100.0% |
| `codex_control_routed` | `DQS0` | 2/0 | FAIL | 16.14 | 0.0% | 100.0% |
| `codex_control_routed` | `DQS1` | 2/0 | FAIL | 13.67 | 0.0% | 100.0% |
| `codex_control_routed` | `DQS2` | 4/4 | OK | 13.86 | 0.0% | 100.0% |
| `codex_control_routed` | `DQS3` | 4/0 | FAIL | 12.82 | 0.0% | 100.0% |
| `codex_flyby_routed` | `CK` | 3/3 | OK | 45.78 | 85.3% | 100.0% |
| `codex_flyby_routed` | `DQS0` | 2/2 | OK | 17.23 | 100.0% | 100.0% |
| `codex_flyby_routed` | `DQS1` | 2/2 | OK | 16.03 | 100.0% | 100.0% |
| `codex_flyby_routed` | `DQS2` | 2/2 | OK | 13.85 | 100.0% | 100.0% |
| `codex_flyby_routed` | `DQS3` | 2/2 | OK | 20.82 | 100.0% | 100.0% |
| `codex_flyby_tuned` | `CK` | 3/3 | OK | 60.74 | 88.0% | 100.0% |
| `codex_flyby_tuned` | `DQS0` | 2/2 | OK | 18.06 | 97.2% | 100.0% |
| `codex_flyby_tuned` | `DQS1` | 2/2 | OK | 14.70 | 100.0% | 100.0% |
| `codex_flyby_tuned` | `DQS2` | 2/2 | OK | 15.48 | 100.0% | 100.0% |
| `codex_flyby_tuned` | `DQS3` | 2/2 | OK | 20.82 | 100.0% | 100.0% |
| `codex_multidrop_routed` | `CK` | 3/3 | OK | 44.58 | 84.9% | 100.0% |
| `codex_multidrop_routed` | `DQS0` | 2/2 | OK | 17.23 | 100.0% | 100.0% |
| `codex_multidrop_routed` | `DQS1` | 2/2 | OK | 16.03 | 100.0% | 100.0% |
| `codex_multidrop_routed` | `DQS2` | 2/2 | OK | 13.64 | 100.0% | 100.0% |
| `codex_multidrop_routed` | `DQS3` | 2/2 | OK | 19.46 | 100.0% | 100.0% |
| `codex_multidrop_tuned` | `CK` | 3/3 | OK | 60.74 | 88.0% | 100.0% |
| `codex_multidrop_tuned` | `DQS0` | 2/2 | OK | 18.53 | 97.3% | 100.0% |
| `codex_multidrop_tuned` | `DQS1` | 2/2 | OK | 14.70 | 100.0% | 100.0% |
| `codex_multidrop_tuned` | `DQS2` | 2/2 | OK | 14.88 | 100.0% | 100.0% |
| `codex_multidrop_tuned` | `DQS3` | 2/2 | OK | 19.46 | 100.0% | 100.0% |
| `daisy_chain` | `CK` | 6/4 | FAIL | 39.73 | 16.0% | 100.0% |
| `daisy_chain` | `DQS0` | 4/2 | FAIL | 24.28 | 0.0% | 100.0% |
| `daisy_chain` | `DQS1` | 2/2 | OK | 16.29 | 0.0% | 100.0% |
| `daisy_chain` | `DQS2` | 2/2 | OK | 15.29 | 0.0% | 100.0% |
| `daisy_chain` | `DQS3` | 2/2 | OK | 18.60 | 0.0% | 100.0% |
| `flyby` | `CK` | 3/5 | FAIL | 42.15 | 0.0% | 100.0% |
| `flyby` | `DQS0` | 4/2 | FAIL | 14.72 | 0.0% | 71.2% |
| `flyby` | `DQS1` | 2/0 | FAIL | 16.49 | 0.0% | 100.0% |
| `flyby` | `DQS2` | 2/2 | OK | 18.27 | 0.0% | 100.0% |
| `flyby` | `DQS3` | 2/0 | FAIL | 18.63 | 0.0% | 40.8% |
| `flyby_7628` | `CK` | 7/5 | FAIL | 49.94 | 1.6% | 66.4% |
| `flyby_7628` | `DQS0` | 2/2 | OK | 14.93 | 0.0% | 100.0% |
| `flyby_7628` | `DQS1` | 2/2 | OK | 16.37 | 0.0% | 100.0% |
| `flyby_7628` | `DQS2` | 2/2 | OK | 16.20 | 0.0% | 78.2% |
| `flyby_7628` | `DQS3` | 2/0 | FAIL | 21.71 | 0.0% | 88.3% |
| `multidrop` | `CK` | 7/4 | FAIL | 41.00 | 0.0% | 93.8% |
| `multidrop` | `DQS0` | 2/2 | OK | 16.63 | 0.0% | 61.7% |
| `multidrop` | `DQS1` | 2/0 | FAIL | 14.54 | 0.0% | 0.0% |
| `multidrop` | `DQS2` | 2/2 | OK | 19.21 | 0.0% | 15.5% |
| `multidrop` | `DQS3` | 4/0 | FAIL | 22.02 | 0.0% | 100.0% |
| `star` | `CK` | 6/7 | FAIL | 41.84 | 0.0% | 92.9% |
| `star` | `DQS0` | 2/2 | OK | 18.63 | 0.0% | 100.0% |
| `star` | `DQS1` | 2/0 | FAIL | 15.76 | 0.0% | 38.1% |
| `star` | `DQS2` | 2/4 | FAIL | 15.34 | 0.0% | 86.2% |
| `star` | `DQS3` | 2/2 | OK | 22.55 | 0.0% | 26.8% |
| `t_topology` | `CK` | 4/7 | FAIL | 39.42 | 0.0% | 92.1% |
| `t_topology` | `DQS0` | 4/2 | FAIL | 21.35 | 0.0% | 100.0% |
| `t_topology` | `DQS1` | 2/0 | FAIL | 16.23 | 0.0% | 100.0% |
| `t_topology` | `DQS2` | 2/2 | OK | 18.27 | 0.0% | 29.6% |
| `t_topology` | `DQS3` | 2/2 | OK | 20.33 | 0.0% | 100.0% |
| `k7_daisy_chain` | `CK` | 9/12 | FAIL | 109.65 | 0.0% | 68.1% |
| `k7_daisy_chain` | `DQS0` | 4/4 | OK | 26.25 | 0.0% | 52.6% |
| `k7_daisy_chain` | `DQS1` | 2/2 | OK | 34.39 | 0.0% | 90.7% |
| `k7_daisy_chain` | `DQS2` | 4/2 | FAIL | 11.80 | 0.0% | 100.0% |
| `k7_daisy_chain` | `DQS3` | 2/2 | OK | 21.06 | 0.0% | 55.0% |
| `k7_daisy_chain` | `DQS4` | 2/2 | OK | 17.77 | 0.0% | 50.7% |
| `k7_daisy_chain` | `DQS5` | 2/2 | OK | 24.77 | 0.0% | 84.6% |
| `k7_daisy_chain` | `DQS6` | 4/2 | FAIL | 36.29 | 0.0% | 36.9% |
| `k7_daisy_chain` | `DQS7` | 2/0 | FAIL | 30.04 | 0.0% | 82.7% |
| `k7_flyby` | `CK` | 13/12 | FAIL | 109.34 | 5.9% | 70.1% |
| `k7_flyby` | `DQS0` | 2/4 | FAIL | 18.55 | 0.0% | 100.0% |
| `k7_flyby` | `DQS1` | 0/2 | FAIL | 34.00 | 0.0% | 100.0% |
| `k7_flyby` | `DQS2` | 4/2 | FAIL | 17.70 | 0.0% | 100.0% |
| `k7_flyby` | `DQS3` | 2/2 | OK | 25.69 | 7.8% | 56.5% |
| `k7_flyby` | `DQS4` | 2/2 | OK | 17.05 | 0.0% | 78.9% |
| `k7_flyby` | `DQS5` | 2/2 | OK | 27.48 | 0.0% | 71.7% |
| `k7_flyby` | `DQS6` | 2/4 | FAIL | 30.24 | 0.0% | 79.5% |
| `k7_flyby` | `DQS7` | 0/0 | OK | 29.84 | 0.0% | 80.6% |
| `k7_multidrop` | `CK` | 15/10 | FAIL | 100.45 | 5.1% | 74.7% |
| `k7_multidrop` | `DQS0` | 2/2 | OK | 18.64 | 0.0% | 56.9% |
| `k7_multidrop` | `DQS1` | 2/2 | OK | 26.16 | 0.0% | 100.0% |
| `k7_multidrop` | `DQS2` | 4/4 | OK | 14.47 | 0.0% | 100.0% |
| `k7_multidrop` | `DQS3` | 2/2 | OK | 16.52 | 0.0% | 92.3% |
| `k7_multidrop` | `DQS4` | 2/2 | OK | 14.92 | 0.0% | 94.3% |
| `k7_multidrop` | `DQS5` | 2/2 | OK | 24.97 | 0.0% | 100.0% |
| `k7_multidrop` | `DQS6` | 2/4 | FAIL | 35.96 | 0.0% | 91.7% |
| `k7_multidrop` | `DQS7` | 4/2 | FAIL | 27.33 | 0.0% | 81.9% |
| `k7_star` | `CK` | 13/14 | FAIL | 115.12 | 0.0% | 91.8% |
| `k7_star` | `DQS0` | 2/0 | FAIL | 29.31 | 0.0% | 54.0% |
| `k7_star` | `DQS1` | 0/2 | FAIL | 32.09 | 0.0% | 100.0% |
| `k7_star` | `DQS2` | 4/2 | FAIL | 14.12 | 0.0% | 0.0% |
| `k7_star` | `DQS3` | 2/2 | OK | 15.75 | 0.0% | 78.5% |
| `k7_star` | `DQS4` | 2/2 | OK | 14.18 | 0.0% | 85.0% |
| `k7_star` | `DQS5` | 2/2 | OK | 22.99 | 0.0% | 96.9% |
| `k7_star` | `DQS6` | 2/4 | FAIL | 36.45 | 0.0% | 20.3% |
| `k7_star` | `DQS7` | 4/0 | FAIL | 25.19 | 0.0% | 17.5% |
| `k7_t_topology` | `CK` | 12/12 | OK | 111.69 | 0.0% | 88.2% |
| `k7_t_topology` | `DQS0` | 2/0 | FAIL | 29.38 | 0.0% | 68.7% |
| `k7_t_topology` | `DQS1` | 2/2 | OK | 23.76 | 0.0% | 0.0% |
| `k7_t_topology` | `DQS2` | 4/2 | FAIL | 13.62 | 0.0% | 100.0% |
| `k7_t_topology` | `DQS3` | 2/2 | OK | 16.70 | 0.0% | 100.0% |
| `k7_t_topology` | `DQS4` | 2/2 | OK | 16.45 | 0.0% | 75.1% |
| `k7_t_topology` | `DQS5` | 2/2 | OK | 22.88 | 0.0% | 96.3% |
| `k7_t_topology` | `DQS6` | 0/4 | FAIL | 35.03 | 0.0% | 72.6% |
| `k7_t_topology` | `DQS7` | 4/2 | FAIL | 26.95 | 0.0% | 100.0% |
