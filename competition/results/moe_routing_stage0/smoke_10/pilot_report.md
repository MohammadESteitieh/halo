# Stage 0 MoE Routing Perturbation Pilot — Verdict: **GO**

- Scenes evaluated: `10` ({'jar_3d': 5, 'kubri_2d': 5})
- Best homogeneous routing arm: `route_sigma_0.30`

## Pre-Registered Go/No-Go Gates

| Gate | Passed | Summary |
| --- | :---: | --- |
| `gate1_coherence_and_circuit_diversity` | YES | PASS (3 arm(s): drop_p_0.10, route_sigma_0.15, route_sigma_0.30) |
| `gate2_error_decorrelation` | YES | PASS (7 arm/domain hit(s), best delta_r=0.526) |
| `gate3_accuracy_win` | YES | PASS (hetero_replay SLE=0.01542 vs best control=0.02143, gain=+0.00601 / 28.0%) |

## Per-Arm Summary (Fixed Prompt, Engine-Parity HF BF16)

| Arm | Valid | Mean SLE | RMSE | MAE | Bias | Bias²% | Pairwise r | D_expert | Tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `route_sigma_0.30` | 100.0% | 0.01555 | 0.1247 | 21.80 | -0.0848 | 46.2% | 0.544 | 0.588 | 91.7 |
| `drop_p_0.10` | 100.0% | 0.01872 | 0.1368 | 23.70 | -0.0986 | 51.9% | 0.433 | 0.625 | 93.3 |
| `drop_p_0.25` | 96.0% | 0.01988 | 0.1410 | 25.52 | -0.0809 | 32.9% | 0.488 | 0.809 | 94.9 |
| `route_sigma_0.50_full_logit` | 100.0% | 0.02119 | 0.1456 | 25.80 | -0.0859 | 34.8% | 0.441 | 0.812 | 88.0 |
| `5x_temp_0.7` | 100.0% | 0.02143 | 0.1464 | 23.10 | -0.0820 | 31.4% | 0.687 | 0.455 | 89.3 |
| `1x_greedy` | 100.0% | 0.02256 | 0.1502 | 25.30 | -0.0728 | 23.5% | — | — | 93.9 |
| `route_sigma_0.75` | 92.0% | 0.02397 | 0.1548 | 25.76 | -0.1250 | 65.2% | 0.318 | 0.859 | 89.5 |
| `route_sigma_0.50` | 100.0% | 0.02910 | 0.1706 | 25.70 | -0.1182 | 48.0% | 0.553 | 0.715 | 93.3 |
| `route_sigma_0.15` | 100.0% | 0.03131 | 0.1769 | 29.20 | -0.1301 | 54.0% | 0.585 | 0.394 | 91.2 |
| `route_sigma_1.00` | 90.0% | 0.05745 | 0.2397 | 35.03 | -0.1642 | 46.9% | 0.497 | 0.910 | 98.7 |

**Best heterogeneous 5-agent replay:** `['drop_p_0.10', 'drop_p_0.25', 'drop_p_0.25', 'drop_p_0.25', 'route_sigma_0.50']` -> SLE `0.01542` (RMSE `0.1242`)

## Paired Contrasts (Best Routing Arm vs Controls)

- `route_sigma_0.30_vs_1x_greedy` (`N=10`): diff `-0.00701`, 95% BCa `[-0.03246, +0.00338]`, Wilcoxon `p = 1`
- `route_sigma_0.30_vs_5x_temp_0.7` (`N=10`): diff `-0.00587`, 95% BCa `[-0.01416, +0.00002]`, Wilcoxon `p = 0.1484`
