# SECONDNet 3-Seed Paper Upgrade Log

Upgraded LaTeX tables (`tab1_main_3769.tex`, `tab3_posthoc_ablation.tex`, `tab4_latency_pareto.tex`) and `figures/fig1..fig4.png` have been written with full 3-seed SECONDNet (`666, 667, 668`) results.

## Key SECONDNet 3-Seed Numbers for `main.tex` Prose Verification

| Condition | Class | S0 Raw | S1 Dropout Raw | S2_A2 Raw | S2 + SoftFusion | Δ(S2 Raw − S1 Raw) | Δ(S2 Soft − S0 Raw) |
|---|---|---:|---:|---:|---:|---:|---:|
| `full_clean3769` | Car | 81.52±0.06 | 81.28±0.27 | 81.38±0.21 | 81.09±0.08 | +0.10 (3/3) | -0.43 (0/3) |
| `full_clean3769` | Pedestrian | 50.17±1.00 | 50.32±2.48 | 50.58±0.74 | 52.85±1.49 | +0.25 (1/3) | +2.68 (3/3) |
| `full_clean3769` | Cyclist | 66.15±2.94 | 65.17±0.75 | 67.77±2.28 | 68.45±1.11 | +2.60 (2/3) | +2.31 (2/3) |
| `lidar32` | Car | 73.74±0.09 | 75.19±0.31 | 76.36±0.07 | 76.03±0.11 | +1.17 (3/3) | +2.29 (3/3) |
| `lidar32` | Pedestrian | 47.57±0.84 | 47.69±3.94 | 51.13±0.73 | 52.71±1.44 | +3.44 (3/3) | +5.13 (3/3) |
| `lidar32` | Cyclist | 54.21±2.97 | 57.54±0.75 | 61.52±0.85 | 62.65±0.43 | +3.98 (3/3) | +8.44 (3/3) |
| `lidar16` | Car | 57.29±0.60 | 58.31±0.27 | 67.30±0.05 | 67.58±0.17 | +9.00 (3/3) | +10.29 (3/3) |
| `lidar16` | Pedestrian | 19.23±1.70 | 27.79±3.55 | 46.45±0.60 | 48.47±0.08 | +18.66 (3/3) | +29.24 (3/3) |
| `lidar16` | Cyclist | 27.06±1.04 | 35.00±0.98 | 44.27±0.53 | 46.69±1.07 | +9.27 (3/3) | +19.63 (3/3) |
| `range_decay` | Car | 74.10±0.16 | 75.04±0.64 | 75.46±0.37 | 75.53±0.21 | +0.42 (2/3) | +1.43 (3/3) |
| `range_decay` | Pedestrian | 48.66±1.31 | 49.90±2.43 | 50.18±1.38 | 51.69±1.64 | +0.28 (1/3) | +3.03 (3/3) |
| `range_decay` | Cyclist | 53.36±0.69 | 56.80±1.17 | 59.40±1.60 | 60.02±0.93 | +2.60 (3/3) | +6.66 (3/3) |
