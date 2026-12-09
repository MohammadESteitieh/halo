# Temperature Allocation Experiment Report

## Part 1: Pilot Exact Replay (`dev_pilot`)

- Grid: `[0.0, 0.3, 0.7, 1.0, 1.3]`, scenes: `30`, draws/T: `8`, fallback count: `89.39`
- Best grid multiset: `[0.0, 0.0, 0.0, 0.0, 0.0]` (SLE `0.171091`, RMSE `0.4136`)
- Best shared T: `0.00` (SLE `0.171091`, RMSE `0.4136`)
- 5-fold CV optimism: multiset `+0.000700`, shared `+0.000000`

| Arm | Calls | Mean SLE | RMSE (log10) | MAE (beans) | Fallback rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| best_grid_multiset | 5 | 0.171091 | 0.4136 | 79.90 | 0.000% |
| best_grid_shared | 5 | 0.171091 | 0.4136 | 79.90 | 0.000% |
| 1_greedy | 1 | 0.169966 | 0.4123 | 79.30 | 0.000% |
| 5_greedy | 5 | 0.171091 | 0.4136 | 79.90 | 0.000% |
| random_mix | 5 | 0.178099 | 0.4220 | 81.73 | 0.000% |
| dev_selected | 5 | 0.171091 | 0.4136 | 79.90 | 0.000% |
| oracle_closest_guess | 10 | 0.174406 | 0.4176 | 81.46 | 0.000% |

## Part 2: Hurdle Mechanism Analysis

- Mechanism verdict: Null mechanism recorded: best simulated mix (0.0, 0.0, 0.0, 0.0, 0.3) yields predicted advantage -0.000340 <= threshold 0.000100 over shared T=0.00 (FE omnibus p=0.6171, CV MSE reduction=-0.000024).
- FE omnibus p=0.6171, non-monotonic=True, max opposite-sign scene rate=0.000
- Unseen-scene 5-fold CV RMSE: scene-only `0.1215` vs T+scene `0.1216`

| T | Valid rate | FE shift vs T0 | FE p | q10 | q50 | q90 | IQR (90-10) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.00 | 100.000% | +0.0000 | 1 | -0.4517 | -0.4115 | -0.3574 | 0.0943 |
| 0.30 | 100.000% | -0.0079 | 0.1766 | -0.4735 | -0.4115 | -0.3574 | 0.1161 |
| 0.70 | 100.000% | -0.0141 | 0.3363 | -0.5097 | -0.4115 | -0.3303 | 0.1795 |
| 1.00 | 100.000% | -0.0167 | 0.1609 | -0.5290 | -0.4115 | -0.3201 | 0.2090 |
| 1.30 | 100.000% | -0.0160 | 0.3132 | -0.5590 | -0.4115 | -0.2826 | 0.2764 |

## Part 3: Surrogate & `dev_val` Frozen Allocations

- Frozen `t*_1d`: `[0.0929, 0.0929, 0.0929, 0.0929, 0.0929]` (SLE `0.184233`)
- Frozen `t*_5d`: `[0.0, 0.0, 0.0142, 0.0314, 0.0597]` (SLE `0.188895`)
- Dev-fitted bias shift `b_hat`: `-0.42150` -> bias-corrected 1D SLE `0.006567`

## Confirmatory Contrasts

| Contrast | N | Mean Diff (SLE) | 95% BCa CI | Wilcoxon p | Holm p | Verdict |
| --- | ---: | ---: | --- | ---: | ---: | --- |
| 5D vs 1D (Primary) | 100 | -0.001423 | [-0.007621, +0.000755] | 0.6949 | - | inconclusive |
| 5D vs Bias-Corrected 1D | 100 | +0.158151 | [+0.142259, +0.174256] | 5.111e-18 | 3.471e-17 | inferior |
| Bias-Corrected 1D vs Tuned 1D | 100 | -0.159574 | [-0.175725, -0.143691] | 4.959e-18 | 3.471e-17 | superior |
| 5D vs 5-Greedy | 100 | -0.003365 | [-0.007575, -0.001379] | 0.009344 | 0.03738 | superior |
| 5D vs 1-Greedy | 100 | -0.004195 | [-0.008106, -0.001987] | 0.003729 | 0.01864 | superior |
| 5D vs Random Mix | 100 | -0.004324 | [-0.011695, +0.001897] | 0.1352 | 0.2705 | inconclusive |
| 5D vs Dev-Selected | 100 | -0.002480 | [-0.005977, -0.000913] | 0.01516 | 0.04547 | superior |
| 5D vs Oracle Closest-Guess | 100 | -0.003183 | [-0.015975, +0.008167] | 0.8374 | 0.8374 | inconclusive |

## Transfer Benchmarks

| Benchmark | Arm | Mean SLE | RMSE (log10) | MAE (beans) | Valid rate |
| --- | --- | ---: | ---: | ---: | ---: |
| ood_transfer | 1_greedy | 0.110134 | 0.3319 | 67.58 | 100.000% |
| ood_transfer | 5_greedy | 0.112878 | 0.3360 | 67.60 | 100.000% |
| ood_transfer | dev_selected | 0.112955 | 0.3361 | 67.67 | 100.000% |
| ood_transfer | random_mix | 0.116295 | 0.3410 | 68.38 | 100.000% |
| ood_transfer | tuned_1d | 0.108580 | 0.3295 | 66.78 | 100.000% |
| ood_transfer | bias_corrected_1d | 0.027514 | 0.1659 | 41.63 | 100.000% |
| ood_transfer | opt_5d | 0.112646 | 0.3356 | 67.50 | 100.000% |
| kubricount_transfer | 1_greedy | 0.067490 | 0.2598 | 13.06 | 94.000% |
| kubricount_transfer | 5_greedy | 0.067868 | 0.2605 | 13.30 | 94.000% |
| kubricount_transfer | dev_selected | 0.067881 | 0.2605 | 13.32 | 94.000% |
| kubricount_transfer | random_mix | 0.062877 | 0.2508 | 12.34 | 94.400% |
| kubricount_transfer | tuned_1d | 0.065024 | 0.2550 | 12.22 | 94.000% |
| kubricount_transfer | bias_corrected_1d | 0.142094 | 0.3770 | 43.54 | 94.000% |
| kubricount_transfer | opt_5d | 0.065427 | 0.2558 | 12.64 | 94.000% |
| gemma4_frozen_transfer | 1_greedy | 0.109323 | 0.3306 | 74.19 | 100.000% |
| gemma4_frozen_transfer | 5_greedy | 0.108759 | 0.3298 | 74.12 | 100.000% |
| gemma4_frozen_transfer | dev_selected | 0.107859 | 0.3284 | 73.97 | 100.000% |
| gemma4_frozen_transfer | random_mix | 0.108565 | 0.3295 | 73.98 | 100.000% |
| gemma4_frozen_transfer | tuned_1d | 0.106947 | 0.3270 | 73.67 | 100.000% |
| gemma4_frozen_transfer | bias_corrected_1d | 0.032938 | 0.1815 | 36.25 | 100.000% |
| gemma4_frozen_transfer | opt_5d | 0.107907 | 0.3285 | 73.96 | 100.000% |

## Halo Async-GRPO Controller (`ft-hf`)

| Seed | Base SLE | Trained SLE | Delta |
| ---: | ---: | ---: | ---: |
| 0 | 0.176269 | 0.176955 | +0.000686 |
| 1 | 0.171581 | 0.168931 | -0.002650 |
| 2 | 0.176622 | 0.171909 | -0.004714 |
