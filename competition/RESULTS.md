# Phase 3 experimental results

These measurements come from a single NVIDIA H100 80GB HBM3 GPU running BF16 `vllm 0.32.0` inside `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`. Total real VLM draws across all seven stages equal 15,940 calls.

## Summary

1. Both models parsed with high reliability. `Qwen/Qwen3-VL-30B-A3B-Instruct` achieved 100.0% valid parsing across all 12,040 3D jar calls and 94.08% across 1,300 KubriCount calls. `google/gemma-4-26B-A4B-it` achieved 100.0% valid parsing across all 2,600 confirmatory transfer calls.
2. The preregistered hurdle mechanism was null, with FE omnibus `p = 0.6171` and CV MSE reduction `-0.000024`. Higher temperature monotonically widened spread, raising `q90 - q10` from `0.0943` at `T = 0.0` to `0.2764` at `T = 1.3`.
3. On `N = 100` confirmatory 3D jars, frozen `opt_5d` `[0.0, 0.0, 0.0142, 0.0314, 0.0597]` improved significantly over `5_greedy` by `-0.003365` SLE with Holm `p = 0.03738`, `1_greedy` by `-0.004195` SLE with Holm `p = 0.01864`, and `dev_selected` by `-0.002480` SLE with Holm `p = 0.04547`. The primary contrast `opt_5d` vs `tuned_1d` was inconclusive at `-0.001423` SLE, 95% BCa CI `[-0.007621, +0.000755]`, and Wilcoxon `p = 0.6949`.
4. Scalar log10 bias calibration from `dev_val` at `b_hat = -0.42150`, correcting a 2.64x undercount, reduced confirmatory `tuned_1d` SLE from `0.169287` to `0.009713` at Holm `p = 3.471e-17`. It also improved OOD jar transfer from `0.108580` to `0.027514` and Gemma 4 frozen transfer from `0.106947` to `0.032938`, while degrading KubriCount transfer from `0.065024` to `0.142094`, where low-count natural images lack that scalar jar bias.

## Stage ledger

| Stage | Model | Scenes | Calls | Valid calls | Valid rate | Mean latency (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `preflight` | `Qwen/Qwen3-VL-30B-A3B-Instruct` | 10 | 200 | 200 | 100.000% | 370.9 |
| `pilot` | `Qwen/Qwen3-VL-30B-A3B-Instruct` | 30 | 1200 | 1200 | 100.000% | 198.0 |
| `dev_val_search` | `Qwen/Qwen3-VL-30B-A3B-Instruct` | 30 | 6000 | 6000 | 100.000% | 193.1 |
| `confirmatory` | `Qwen/Qwen3-VL-30B-A3B-Instruct` | 100 | 3600 | 3600 | 100.000% | 200.8 |
| `ood_transfer` | `Qwen/Qwen3-VL-30B-A3B-Instruct` | 40 | 1040 | 1040 | 100.000% | 201.1 |
| `kubricount_transfer` | `Qwen/Qwen3-VL-30B-A3B-Instruct` | 50 | 1300 | 1223 | 94.077% | 325.7 |
| `gemma4_transfer` | `google/gemma-4-26B-A4B-it` | 100 | 2600 | 2600 | 100.000% | 295.4 |

## Confirmatory arms and contrasts (`N = 100`)

| Arm | Calls/scene | Mean SLE | RMSE (log10) | MAE (beans) | Fallback rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| `bias_corrected_1d` | 5 | 0.009713 | 0.0986 | 23.84 | 0.000% |
| `opt_5d` | 5 | 0.167864 | 0.4097 | 77.75 | 0.000% |
| `tuned_1d` | 5 | 0.169287 | 0.4114 | 78.06 | 0.000% |
| `dev_selected` | 5 | 0.170344 | 0.4127 | 78.23 | 0.000% |
| `oracle_closest_guess` | 10 | 0.171048 | 0.4136 | 79.69 | 0.000% |
| `5_greedy` | 5 | 0.171229 | 0.4138 | 78.20 | 0.000% |
| `1_greedy` | 1 | 0.172059 | 0.4148 | 78.19 | 0.000% |
| `random_mix` | 5 | 0.172189 | 0.4150 | 78.75 | 0.000% |

See [report.md](results/phase3/report/report.md) for the full contrast table, by-temperature fixed-effects shifts, and transfer tables, and [results_bundle.json](results/phase3/results_bundle.json) for machine-readable statistics.

## Figures

- [pilot_allocations.png](results/phase3/report/pilot_allocations.png)
- [part2_error_and_occlusion.png](results/phase3/report/part2_error_and_occlusion.png)
- [confirmatory_forest.png](results/phase3/report/confirmatory_forest.png)
- [transfer_benchmarks.png](results/phase3/report/transfer_benchmarks.png)

## Phase 4 status

Halo Async-GRPO training on `Qwen/Qwen3-4B-Instruct-2507` and three-seed base vs trained evaluation have no completed results in [results_bundle.json](results/phase3/results_bundle.json). The latest [execution update](https://github.com/MohammadESteitieh/halo-private/issues/3#issuecomment-7563116363) reports a queued Vertex AI Spot job with an A100 trainer and an H100 hosting both vLLM servers; it does not confirm training or evaluation completion.
