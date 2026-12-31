# 4-Layer (`JLC04161H-3313`) `0201` Actor-Critic RL Minimum-Area Report

> Canonical documentation is also maintained at [docs/RL_4LAYER_MIN_AREA_REPORT.md](file:///C:/Users/andy1/github/ddr-router-test/docs/RL_4LAYER_MIN_AREA_REPORT.md).

## Summary of 4-Layer (`JLC04161H-3313`) `0201` Results

| Board / Milestone | Package | Outline `W x H` (`Area`) | vs. Full Baseline | vs. Prior `0402` Floor | `alpha_concave` | Dual KiCad 10 DRC | `SE+-10%` / `Diff+-10%` | Coupled Diff `SK1` / `Delta_v` / `sk9` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Zynq-7020 Full `72x64` (`fly_by`)** | `0402` | `72.0 x 64.0 mm` (`4,608.00 mm^2`) | `0.00%` | `+149.22%` | `1,303.65 mm^2` | `0 / 0` (`125/125`) | `88.78%` / `96.26%` | `0.000 mm` / `0v` / `93.8%` |
| **Zynq-7020 Prior Floor `43x43` (`fly_by`)** | `0402` | `43.0 x 43.0 mm` (`1,849.00 mm^2`) | `-59.87%` | `0.00%` | `1,056.64 mm^2` | `0 / 0` (`125/125`) | `91.84%` / `94.68%` | `0.000 mm` / `0v` / `91.2%` |
| **Zynq-7020 RL `0201` Min-Area Winner (`fly_by`)** | `0201` (`31/31`) | **`35.3 x 42.4 mm` (`1,496.72 mm^2`)** | **`-67.52%`** | **`-19.05%`** | **`900.40 mm^2`** (`-14.79%`) | **`0 / 0` (`125/125`)** | **`91.31%` / `95.38%`** | **`0.000 mm` / `0v` / `91.3%`** |
| **Zynq-7020 RL `0201` Min-Area Winner (`t_topology`)** | `0201` (`31/31`) | **`35.3 x 42.4 mm` (`1,496.72 mm^2`)** | **`-67.52%`** | **`-19.05%`** | **`861.59 mm^2`** (`-18.46%`) | **`0 / 0` (`125/125`)** | **`90.02%` / `95.06%`** | **`0.000 mm` / `0v` / `91.9%`** |
| **Zynq-7020 RL + C++17 LM Pareto (`fly_by`)** | `0201` (`31/31`) | **`36.9 x 44.0 mm` (`1,623.60 mm^2`)** | **`-64.77%`** | **`-12.19%`** | **`956.8 mm^2`** | **`0 / 0` (`125/125`)** | `89.30%` / **`94.00%`** | **`0.000 mm` / `0v` / `99.5%`** (`47/48 ACC<=20`, `19/36 SK2<=1.65`) |
| **Kintex-7 `4xDDR3L` Full `108x80` (`fly_by`)** | `0402` | `108.0 x 80.0 mm` (`8,640.00 mm^2`) | `0.00%` | — | `3,284.33 mm^2` | `0 / 0` (`223/223`) | `87.10%` / `54.20%` | — |
| **Kintex-7 `4xDDR3L` `0201` Coupled-Diff Seed (`fly_by`)** | `0201` (`35/35`) | **`69.7 x 70.5 mm` (`4,913.85 mm^2`)** | **`-43.13%`** | — | **`2,268.89 mm^2`** (`-30.92%`) | `12 / 0` (`223/223`) | `81.35%` / **`97.31%`** | **`0.000 mm` / `0v` / `98.8%`** (`9/9` coupled pairs, `Zdiff=99.50 Ohm`) |

## Key Visual Dashboards & Same-Scale Chronological Progress Series

- **Zynq-7020 1:1 Same-Scale Overview (`[0..74] x [0..66] mm`):** [all_steps_same_scale_overview.png](file:///C:/Users/andy1/github/ddr-router-test/benchmarks/renders/rl_progress_series/all_steps_same_scale_overview.png)
- **Zynq-7020 High-Zoom Coupled Differential & Skew Audit (`CK + DQS0..3`):** [diff_audit_zynq7020_0201_ck_dqs.png](file:///C:/Users/andy1/github/ddr-router-test/benchmarks/renders/diff_audit_zynq7020_0201_ck_dqs.png)
- **Kintex-7 1:1 Same-Scale Overview (`[0..110] x [0..82] mm`):** [all_steps_same_scale_overview.png](file:///C:/Users/andy1/github/ddr-router-test/benchmarks/renders/rl_kintex7_progress_series/all_steps_same_scale_overview.png)
- **Kintex-7 High-Zoom Coupled Differential & Skew Audit (`CK + DQS0..7`):** [diff_audit_kintex7_0201_ck_dqs.png](file:///C:/Users/andy1/github/ddr-router-test/benchmarks/renders/diff_audit_kintex7_0201_ck_dqs.png)
- **RL Training Curves & 4-Layer Minimum-Area Comparison:** [rl_4layer_training_curves.png](file:///C:/Users/andy1/github/ddr-router-test/benchmarks/eval_plots/rl_4layer_training_curves.png), [rl_4layer_min_area_comparison.png](file:///C:/Users/andy1/github/ddr-router-test/benchmarks/eval_plots/rl_4layer_min_area_comparison.png)
