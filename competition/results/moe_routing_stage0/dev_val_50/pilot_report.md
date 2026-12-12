# Stage 0 MoE Routing Perturbation Pilot — Verdict: **GO**

- Scenes evaluated: `50` ({'jar_3d': 30, 'kubri_2d': 20})
- Best homogeneous routing arm: `route_sigma_0.30`

## Pre-Registered Go/No-Go Gates

| Gate | Passed | Summary |
| --- | :---: | --- |
| `gate1_coherence_and_circuit_diversity` | YES | PASS (2 arm(s): route_sigma_0.15, route_sigma_0.30) |
| `gate2_error_decorrelation` | YES | PASS (4 arm/domain hit(s), best delta_r=0.340) |
| `gate3_accuracy_win` | YES | PASS (hetero_replay SLE=0.01890 vs best control=0.02507, gain=+0.00617 / 24.6%) |

## Per-Arm Summary (Fixed Prompt, Engine-Parity HF BF16)

| Arm | Valid | Mean SLE | RMSE | MAE | Bias | Bias²% | Pairwise r | D_expert | Tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `route_sigma_0.30` | 100.0% | 0.02035 | 0.1427 | 29.74 | -0.0876 | 37.7% | 0.606 | 0.578 | 90.1 |
| `route_sigma_0.15` | 100.0% | 0.02298 | 0.1516 | 31.20 | -0.0941 | 38.5% | 0.635 | 0.411 | 91.6 |
| `5x_temp_0.7` | 100.0% | 0.02507 | 0.1583 | 32.84 | -0.0988 | 39.0% | 0.593 | 0.439 | 89.1 |
| `route_sigma_0.75` | 96.8% | 0.02518 | 0.1587 | 30.59 | -0.1121 | 49.9% | 0.388 | 0.861 | 90.2 |
| `drop_p_0.10` | 99.2% | 0.02540 | 0.1594 | 32.30 | -0.0925 | 33.7% | 0.563 | 0.655 | 92.9 |
| `route_sigma_0.50` | 100.0% | 0.02608 | 0.1615 | 32.38 | -0.1021 | 39.9% | 0.519 | 0.745 | 90.6 |
| `1x_greedy` | 100.0% | 0.03076 | 0.1754 | 33.88 | -0.1171 | 44.6% | — | — | 90.2 |
| `route_sigma_0.50_full_logit` | 99.6% | 0.03225 | 0.1796 | 32.94 | -0.1069 | 35.5% | 0.451 | 0.812 | 87.2 |
| `drop_p_0.25` | 85.2% | 0.03981 | 0.1995 | 35.34 | -0.1044 | 27.4% | 0.433 | 0.819 | 107.6 |
| `route_sigma_1.00` | 91.6% | 0.04093 | 0.2023 | 33.73 | -0.1360 | 45.2% | 0.160 | 0.910 | 97.0 |

**Best heterogeneous 5-agent replay:** `['drop_p_0.10', 'drop_p_0.25', 'route_sigma_0.30', 'route_sigma_0.30', 'route_sigma_0.30']` -> SLE `0.01890` (RMSE `0.1375`)

## Paired Contrasts (Best Routing Arm vs Controls)

- `route_sigma_0.30_vs_1x_greedy` (`N=50`): diff `-0.01040`, 95% BCa `[-0.02487, -0.00256]`, Wilcoxon `p = 0.1059`
- `route_sigma_0.30_vs_5x_temp_0.7` (`N=50`): diff `-0.00472`, 95% BCa `[-0.01125, +0.00195]`, Wilcoxon `p = 0.01906`
