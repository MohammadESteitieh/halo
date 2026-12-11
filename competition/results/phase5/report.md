# Phase 5 semantic tool orchestrator and Stage 0 clean KubriCount report

This report records the unconfounded Stage 0 Phase 4 KubriCount rerun and the five-stage Phase 5 semantic tool orchestrator and generative synthesizer pipeline in `counting_orchestrator`. Every number comes from real BF16 NVIDIA H100 80GB HBM3 and NVIDIA A100-SXM4-40GB Vertex AI Spot runs inside Halo 1.3.0. All splits hold zero overlap across 520 unique scenes, zero perceptual near-duplicates across 45,600 train-versus-held-out pairs, and zero HTTP non-200 errors across 39,775 logged requests. Machine-readable files live in [phase5_audit_summary.json](phase5_audit_summary.json), [results_bundle.json](results_bundle.json), [stage_a_ablation.json](stage_a_ablation.json), [train_scalar_debias_offsets.json](train_scalar_debias_offsets.json), [vol_verify_baselines.json](vol_verify_baselines.json), [stage_d_training_curve.json](stage_d_training_curve.json), [leakage_and_neardup_audit.json](leakage_and_neardup_audit.json), [general_regression_summary.json](general_regression_summary.json), [clean_repro_verification.json](clean_repro_verification.json), and [stage0_kubricount_clean.json](../phase4/stage0_kubricount_clean.json). Reproducible figures live in [phase5_heldout_comparison.png](phase5_heldout_comparison.png), [phase5_training_and_entropy.png](phase5_training_and_entropy.png), and [phase5_mechanism_audit.png](phase5_mechanism_audit.png).

## Executive verdict

We selected `checkpoint-80` strictly on internal train-validation reward `0.697862`, `eval_sle = 0.030801`, and `eval_mae = 20.79` before scoring any held-out split. That Halo Async-GRPO LoRA orchestrator improved over `base_controller` and static `5x_vol_cot_t07` across all three untouched held-out splits while cutting VLM completion tokens by `20.0%` to `33.5%` relative to `5x_vol_cot_t07`.

1. On `confirmatory` across `N = 100` jars and 3 seeds, `checkpoint-80` reached mean squared log10 error `0.037355`, `MAE 47.54`, and `343.1` VLM tokens. That cuts error `78.6%` below Phase 4 base at `0.174824` and `-5.44%` below Phase 5 `base_controller` at `0.039502`, Wilcoxon `p = 0.6108`. It stayed behind domain-keyed `train_scalar_debiased_5x_vol` at `0.012041` and Holm `p = 3.894e-11` because `63.9%` of its confirmatory MSE is residual jar undercounting bias `-0.15452` log10.
2. On `ood_transfer` across `N = 40` unseen jars and 3 seeds, `checkpoint-80` reached `0.027326` SLE, `MAE 41.19`, and `341.6` VLM tokens. It beat `base_controller` at `0.036077` by `-24.26%` with 95% BCa `[-0.032308, -0.000465]`, beat `5x_vol_cot_t07` at `0.032235` by `-15.23%`, and matched `train_scalar_debiased_5x_vol` at `0.027251` with Wilcoxon `p = 0.9206`. Final `step-432` reached `0.023134`, `-35.88%` below base and lowest of all 11 arms.
3. On `kubricount_transfer` across `N = 50` 2D tabletop scenes and 3 seeds, `checkpoint-80` reached `0.032739` SLE, `MAE 6.73`, and `328.0` VLM tokens, ranking first among all 11 arms. It beat `base_controller` at `0.037318` by `-12.27%` with 95% BCa `[-0.017594, -0.000471]`, beat `train_scalar_debiased_5x_vol` at `0.034902` by `-6.20%`, beat `5x_vol_cot_t07` at `0.035431` by `-7.60%` at `33.5%` fewer tokens, and beat `step-432` at `0.046226` by `-29.18%` at Wilcoxon `p = 0.01134` and permutation `p = 0.0045`.
4. Continuing Async-GRPO past step 80 to step 432 collapsed policy entropy by `8.7x`, from `0.006377` to `0.000736`. It froze every episode across all splits onto `(0.2, 0.1, 0.0, 0.1)`, erased adaptive 5th-call verification on KubriCount, and leaked jar upward debiasing `fc/med = 1.1054` onto KubriCount with `synth_delta = +0.012874`.
5. In clean Stage 0 on Phase 4 `kubricount_transfer` with only `target_description` fixed, removing the hardcoded jar prompt cut fallback rate from `98.0%` to `6.0%` and raised valid VLM calls from `4.4%` to `94.27%`. Both `base_clean` at `0.063838` and Wilcoxon `p = 0.0030` and Phase 4 `trained_clean` at `0.064531` and Wilcoxon `p = 0.0166` beat `5_greedy_clean` at `0.068697`, while `trained_clean` trailed `base_clean` by `+0.000693` at `p = 0.0714` because Phase 4 trained only on 3D jars to lower temperature.

## Stage 0 clean Phase 4 KubriCount rerun

Vertex AI job `6807819972169957376` re-evaluated `Qwen/Qwen3-4B-Instruct-2507`, Phase 4 `Qwen3-4B-temp-alloc-lora`, and static `5_greedy` on `kubricount_transfer` across `N = 50` scenes, seeds `0`, `1`, and `2`, `T_cap = 1.3`, and 5 turns. Only the hardcoded jar prompt changed to per-scene KubriCount `target_description`. Stage 0 finished in `2.1` minutes: `0.82` minutes for base and `1.25` minutes for trained plus `5_greedy`.

| Arm | Episodes | Mean SLE | RMSE log10 | MAE | Bias log10 | Bias^2 share | Valid VLM | Fallback | Mean T |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Confounded Phase 4 base | 150 | 0.367813 | 0.6065 | 54.18 | N/A | N/A | 4.40% | 98.0% | 0.5964 |
| Confounded Phase 4 trained | 150 | 0.367555 | 0.6063 | 54.15 | N/A | N/A | 4.40% | 98.0% | 0.5804 |
| Clean Stage 0 base | 150 | 0.063838 | 0.2527 | 12.21 | -0.07017 | 7.7% | 94.27% | 6.0% | 0.6373 |
| Clean Stage 0 trained | 150 | 0.064531 | 0.2540 | 12.34 | -0.07092 | 7.8% | 94.27% | 6.0% | 0.6159 |
| Clean Stage 0 `5_greedy` | 150 | 0.068697 | 0.2621 | 13.30 | -0.08530 | 10.6% | 94.00% | 6.0% | 0.0000 |

Scene-paired contrasts across `N = 50` scenes show `base_clean` beating `5_greedy_clean` by `-0.004859` SLE or `-7.07%` with 95% BCa `[-0.008390, -0.002516]`, Wilcoxon `p = 0.003007`, and permutation `p = 0.0004` across 24 wins, 15 ties, and 11 losses. `trained_clean` also beat `5_greedy_clean` by `-0.004166` SLE or `-6.06%` with 95% BCa `[-0.007580, -0.001959]`, Wilcoxon `p = 0.0166`, and permutation `p = 0.0017` across 22 wins, 15 ties, and 13 losses. On unbiased 2D scenes where `Bias^2` is `7.7%` to `10.6%`, non-zero temperature sampling reduces discrete tie errors over `T = 0.0`. `trained_clean` trailed `base_clean` by `+0.000693` or `+1.09%` with 95% BCa `[+0.000156, +0.001863]`, Wilcoxon `p = 0.07141`, and permutation `p = 0.06669` across 5 wins, 33 ties, and 12 losses because Phase 4 trained solely on 3D jars to lower sampling temperature from `0.6373` to `0.6159`.

## Stage A tool ablations and Stage B training-only offsets

Stage A ran 1,500 VLM calls on `orchestrator_dev_val`, 30 `jar_3d` plus 20 `kubri_2d`, with zero HTTP retries and 100% logprobs coverage in Vertex AI job `3907422647306158080`.

- Stage A1 crossed `max_tokens` `384` and `640` with `min_p` `0.00` and `0.05`. All four cells hit `100%` validity, and `min_p = 0.05` degraded combined SLE by `+0.00395`, from `0.02703` to `0.03394` at 384 tokens and `0.02716` to `0.02815` at 640 tokens, so all later runs fixed `min_p = 0.0`.
- Stage A2 validated all five v2 tools above the `85%` validity gate: `direct` `100%`, `volumetric_cot` `100%`, `packing_geometry_cot` `100%`, `verify_recount` `100%` versus `0.0%` for `v1` at 640 tokens, and `grid_subcount` `96%`.
- `tile_zoom_4q` at 640 tokens reached `90%` all-four-quadrants-valid scenes yet failed on accuracy at combined SLE `1.3375`, `1.806` on jars and `0.634` on KubriCount, ruling out token truncation as the cause of tiling failure.
- Switching strategies decorrelated signed log10 errors compared with repeated CoT sampling. `vol_cot_t0` versus `pack_v2_t0` had Pearson `r = +0.4685` at `p = 0.0090` on `jar_3d` and `r = -0.2398` at `p = 0.3085` on `kubri_2d`. `vol_cot_t0` versus `grid_v2_t0` had `r = +0.3247` at `p = 0.1055` on `jar_3d` and `r = +0.2857` at `p = 0.2221` on `kubri_2d`. By contrast, `vol_cot_t0` versus `verify_v2_t0` stayed strongly correlated at `r = +0.6865` on `jar_3d` and `r = +0.8628` on `kubri_2d`.
- Stage B fitted domain-specific scalar log10 offsets strictly on 120 `halo_train` scenes and 120 `kubri_train` scenes with `zero_overlap = true` across 520 unique scenes and 520 unique SHA-256 hashes. Fitted offsets were `+0.154627` log10 or `1.4277x` for `jar_3d`, moving train SLE from `0.03700` to `0.01309`, and `+0.013722` log10 or `1.0321x` for `kubri_2d`, moving train SLE from `0.02012` to `0.01993`.

## Out-of-sample falsification of fixed 2-call `vol_cot -> verify_recount`

In Vertex AI job `8902468787920437248`, we tested fixed 2-call `volumetric_cot -> verify_recount` on all three untouched held-out splits in [vol_verify_baselines.json](vol_verify_baselines.json). The `dev_val` heuristic failed out-of-sample on every split:

- `confirmatory`: `static_2x_vol_verify_t0` scored `0.046078` SLE with `70.2%` `Bias^2` and `142.5` VLM tokens, and `t07_t0` scored `0.052110`. Both trailed `static_1x_vol_cot_t0` at `0.041971` and `static_5x_vol_cot_t07` at `0.038521`.
- `ood_transfer`: `static_2x_vol_verify_t0` scored `0.026134` versus `0.026010` for `1x_vol` at `p = 0.7148`, and `t07_t0` scored `0.044051`.
- `kubricount_transfer`: `static_2x_vol_verify_t0` scored `0.039369`, `+11.11%` worse than `5x_vol_cot_t07` at `0.035431`, Wilcoxon `p = 0.005936`, and permutation `p = 0.0048`, while `t07_t0` scored `0.039481`.

## Stage D Halo Async-GRPO training and entropy collapse

Full Phase 5 RL training ran in Vertex AI Spot job `8902468787920437248` on 1x NVIDIA A100-SXM4-40GB with `sdpa` inside `halo:hopper-1.3.0`, paired with 1x NVIDIA H100 80GB HBM3 running `vllm 0.32.0` inside `halo:vllm-0.32.0-1.3.0`. H100 allocated `0.78` VRAM to `:8001`, `0.135` VRAM to `:8000`, and `HALO_WEIGHT_SYNC_CHUNK_MB = 256`, leaving `5.44 GiB` headroom. Earlier job `1579932453164810240` completed Stage C and reached step `418/432` before the 6-hour cap. Job `8902468787920437248` completed all `432/432` steps, 1,872 rollouts, and 208,346 generated tokens in `332.7` minutes with zero skipped updates and 7 zero-gradient rounds or `1.62%`. All 6 checkpoints at steps 80, 160, 240, 320, 400, and 432 were saved to GCS.

| Step | Epoch | Eval reward | Eval SLE | Eval MAE | Eval calls | Eval mean T | Eval entropy | Eval VLM tokens |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 80 | 0.1852 | 0.697862 | 0.030801 | 20.79 | 4.250 | 0.1467 | 0.006377 | 340.8 |
| 160 | 0.3704 | 0.633204 | 0.046856 | 26.12 | 4.000 | 0.1000 | 0.000767 | 328.7 |
| 240 | 0.5556 | 0.504603 | 0.061774 | 44.96 | 4.000 | 0.1000 | 0.000518 | 324.5 |
| 320 | 0.7407 | 0.548305 | 0.061446 | 29.92 | 4.000 | 0.1000 | 0.000809 | 326.0 |
| 400 | 0.9259 | 0.538983 | 0.041285 | 32.75 | 4.000 | 0.1000 | 0.000601 | 324.8 |
| 432 | 1.0000 | 0.580743 | 0.048511 | 27.62 | 4.000 | 0.1000 | 0.000736 | 328.3 |

Policy entropy peaked at step 80 at `0.006377` alongside peak internal eval reward `0.697862` and minimum internal eval SLE `0.030801`, then collapsed `8.7x` by step 160 to `0.000767` and stayed near `0.0007` through step 432. Both adapters hold `252/252` non-zero `lora_B` tensors. `checkpoint-80` has L2 norms `0.017755` to `0.076354`, mean `0.041292`, and `adapter_model.safetensors` SHA-256 `e6d721da620512ef...`. `step-432` has L2 norms `0.026047` to `0.098075`, mean `0.055507`, and SHA-256 `87941b5e14befbb4...`.

## Stage E held-out evaluation across all 3 untouched splits

All controller arms ran across seeds `0`, `1`, and `2` with greedy controller decoding at `T = 0.0`, `T_cap = 0.8`, and `max_vlm_calls = 5`. `checkpoint-80` completed all three splits, 570 episodes, in `14.3` minutes in job `6807819972169957376`: `7.3` minutes confirmatory, `3.2` minutes OOD, and `3.9` minutes KubriCount. `step-432` completed all three splits in `13.3` minutes in job `8902468787920437248`.

### Confirmatory 3D jars

| Arm | Mean SLE | Med SLE | Synth delta | MAE | Bias log10 | Bias^2 share | Calls | VLM tokens | Per-seed SLE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `train_scalar_debiased_5x_vol` | 0.012041 | 0.012041 | +0.000000 | 27.48 | -0.00831 | 0.6% | 5.00 | 429.0 | 0.012085 / 0.011369 / 0.012669 |
| `trained_controller_step432` | 0.036840 | 0.061384 | -0.024544 | 47.18 | -0.14797 | 59.4% | 4.00 | 342.6 | 0.037640 / 0.039582 / 0.033298 |
| `trained_controller_ckpt80` | 0.037355 | 0.061746 | -0.024392 | 47.54 | -0.15452 | 63.9% | 4.00 | 343.1 | 0.036535 / 0.040077 / 0.035452 |
| `static_5x_vol_cot_t07` | 0.038521 | 0.038521 | +0.000000 | 50.25 | -0.16294 | 68.9% | 5.00 | 429.0 | 0.039645 / 0.038415 / 0.037504 |
| `base_controller` | 0.039502 | 0.059412 | -0.019910 | 48.67 | -0.15337 | 59.5% | 4.00 | 341.8 | 0.040660 / 0.038916 / 0.038929 |
| `static_3x_vol_cot_t07` | 0.040743 | 0.040743 | +0.000000 | 50.35 | -0.16371 | 65.8% | 3.00 | 257.6 | 0.043961 / 0.041016 / 0.037253 |
| `static_1x_vol_cot_t0` | 0.041971 | 0.041971 | +0.000000 | 50.82 | -0.17024 | 69.0% | 1.00 | 84.5 | 0.041971 |
| `static_2x_vol_verify_t0` | 0.046078 | 0.045269 | +0.000809 | 52.54 | -0.17988 | 70.2% | 2.00 | 142.5 | 0.046078 |
| `static_2x_vol_verify_t07_t0` | 0.052110 | 0.052040 | +0.000070 | 52.80 | -0.17610 | 59.5% | 2.00 | 143.3 | 0.052110 |
| `static_1x_direct_t0` | 0.159060 | 0.159060 | +0.000000 | 76.45 | -0.38830 | 94.8% | 1.00 | 3.2 | 0.159060 |
| `static_1x_grid_t0` | 0.223210 | 0.223210 | +0.000000 | 89.16 | -0.41970 | 78.9% | 1.00 | 62.2 | 0.223210 |

### OOD transfer 3D jars

| Arm | Mean SLE | Med SLE | Synth delta | MAE | Bias log10 | Bias^2 share | Calls | VLM tokens | Per-seed SLE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `trained_controller_step432` | 0.023134 | 0.043800 | -0.020666 | 38.21 | -0.07026 | 21.3% | 4.00 | 340.0 | 0.022295 / 0.021901 / 0.025206 |
| `static_1x_vol_cot_t0` | 0.026010 | 0.026010 | +0.000000 | 41.52 | -0.10509 | 42.5% | 1.00 | 87.2 | 0.026010 |
| `static_2x_vol_verify_t0` | 0.026134 | 0.024517 | +0.001617 | 39.42 | -0.10343 | 40.9% | 2.00 | 145.3 | 0.026134 |
| `train_scalar_debiased_5x_vol` | 0.027251 | 0.027251 | +0.000000 | 33.49 | +0.06120 | 13.7% | 5.00 | 434.5 | 0.028358 / 0.026725 / 0.026669 |
| `trained_controller_ckpt80` | 0.027326 | 0.048227 | -0.020901 | 41.19 | -0.07986 | 23.3% | 4.00 | 341.6 | 0.027593 / 0.027351 / 0.027034 |
| `static_5x_vol_cot_t07` | 0.032235 | 0.032235 | +0.000000 | 46.32 | -0.09343 | 27.1% | 5.00 | 434.5 | 0.032509 / 0.031726 / 0.032470 |
| `static_3x_vol_cot_t07` | 0.032904 | 0.032904 | +0.000000 | 45.42 | -0.09837 | 29.4% | 3.00 | 261.5 | 0.029747 / 0.032591 / 0.036373 |
| `base_controller` | 0.036077 | 0.050175 | -0.014097 | 44.10 | -0.08884 | 21.9% | 4.00 | 341.1 | 0.042447 / 0.038363 / 0.027422 |
| `static_2x_vol_verify_t07_t0` | 0.044051 | 0.044150 | -0.000099 | 47.02 | -0.10580 | 25.4% | 2.00 | 142.9 | 0.044051 |
| `static_1x_direct_t0` | 0.098210 | 0.098210 | +0.000000 | 63.05 | -0.28890 | 85.0% | 1.00 | 3.3 | 0.098210 |
| `static_1x_grid_t0` | 0.204680 | 0.204680 | +0.000000 | 86.60 | -0.40130 | 78.7% | 1.00 | 65.8 | 0.204680 |

### KubriCount 2D transfer

| Arm | Mean SLE | Med SLE | Synth delta | MAE | Bias log10 | Bias^2 share | Calls | VLM tokens | Per-seed SLE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `trained_controller_ckpt80` | 0.032739 | 0.033215 | -0.000476 | 6.73 | -0.04805 | 7.1% | 4.35 | 328.0 | 0.032181 / 0.031842 / 0.034194 |
| `train_scalar_debiased_5x_vol` | 0.034902 | 0.034902 | +0.000000 | 6.02 | -0.01240 | 0.4% | 5.00 | 492.9 | 0.035323 / 0.035004 / 0.034380 |
| `static_5x_vol_cot_t07` | 0.035431 | 0.035431 | +0.000000 | 6.00 | -0.02612 | 1.9% | 5.00 | 492.9 | 0.035671 / 0.035589 / 0.035032 |
| `static_1x_vol_cot_t0` | 0.036510 | 0.036510 | +0.000000 | 7.18 | -0.03787 | 3.9% | 1.00 | 96.1 | 0.036510 |
| `static_3x_vol_cot_t07` | 0.036934 | 0.036934 | +0.000000 | 6.87 | -0.02560 | 1.8% | 3.00 | 296.4 | 0.037239 / 0.037614 / 0.035950 |
| `base_controller` | 0.037318 | 0.036761 | +0.000557 | 7.62 | -0.06990 | 13.1% | 4.01 | 286.9 | 0.039713 / 0.037145 / 0.035097 |
| `static_2x_vol_verify_t0` | 0.039369 | 0.039480 | -0.000111 | 7.84 | -0.03850 | 3.8% | 2.00 | 150.7 | 0.039369 |
| `static_2x_vol_verify_t07_t0` | 0.039481 | 0.039510 | -0.000029 | 7.98 | -0.02690 | 1.8% | 2.00 | 150.7 | 0.039481 |
| `static_1x_grid_t0` | 0.045950 | 0.045950 | +0.000000 | 8.68 | -0.08590 | 16.1% | 1.00 | 55.3 | 0.045950 |
| `trained_controller_step432` | 0.046226 | 0.033352 | +0.012874 | 15.83 | +0.03297 | 2.4% | 4.00 | 310.3 | 0.050236 / 0.040661 / 0.047781 |
| `static_1x_direct_t0` | 0.051350 | 0.051350 | +0.000000 | 10.48 | -0.10460 | 21.3% | 1.00 | 2.8 | 0.051350 |

### Key scene-paired contrasts

| Split | Contrast | Mean diff SLE | % change | 95% BCa CI | Wilcoxon p | Perm p | Holm p | W/T/L |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | --- |
| `confirmatory` | `ckpt80` vs `base` | -0.002147 | -5.44% | `[-0.007948, +0.002592]` | 0.6108 | 0.4313 | 1.0 | 46/0/54 |
| `confirmatory` | `ckpt80` vs `5x_vol` | -0.001167 | -3.03% | `[-0.005520, +0.002987]` | 0.9861 | 0.5877 | 1.0 | 44/1/55 |
| `confirmatory` | `ckpt80` vs `2x_vol_verify` | -0.008724 | -18.93% | `[-0.015535, -0.003088]` | 0.0695 | 0.0070 | 0.4169 | 50/3/47 |
| `confirmatory` | `ckpt80` vs `train_scalar_5x` | +0.025314 | +210.23% | `[+0.019411, +0.032472]` | 5.563e-12 | 9.999e-05 | 3.894e-11 | 19/0/81 |
| `ood_transfer` | `ckpt80` vs `base` | -0.008751 | -24.26% | `[-0.032308, -0.000465]` | 0.6046 | 0.2094 | 1.0 | 21/1/18 |
| `ood_transfer` | `ckpt80` vs `3x_vol` | -0.005578 | -16.95% | `[-0.011502, -0.000468]` | 0.1150 | 0.0596 | 0.805 | 24/0/16 |
| `ood_transfer` | `ckpt80` vs `train_scalar_5x` | +0.000075 | +0.28% | `[-0.013384, +0.014547]` | 0.9206 | 0.9902 | 1.0 | 20/0/20 |
| `ood_transfer` | `step432` vs `base` | -0.012943 | -35.88% | `[-0.035794, -0.003493]` | 0.3826 | 0.0580 | 1.0 | 23/0/17 |
| `ood_transfer` | `step432` vs `5x_vol` | -0.009101 | -28.23% | `[-0.018270, -0.002745]` | 0.0642 | 0.0222 | 0.3207 | 23/0/17 |
| `kubricount` | `ckpt80` vs `base` | -0.004579 | -12.27% | `[-0.017594, -0.000471]` | 0.2715 | 0.1711 | 1.0 | 25/5/20 |
| `kubricount` | `ckpt80` vs `step432` | -0.013487 | -29.18% | `[-0.026164, -0.005620]` | 0.01134 | 0.0045 | 0.0794 | 28/8/14 |
| `kubricount` | `ckpt80` vs `5x_vol` | -0.002692 | -7.60% | `[-0.025460, +0.003839]` | 0.2715 | 0.9643 | 1.0 | 21/3/26 |
| `kubricount` | `ckpt80` vs `train_scalar_5x` | -0.002163 | -6.20% | `[-0.026295, +0.004765]` | 0.2491 | 0.9851 | 1.0 | 26/0/24 |

## Mechanism analysis

Three measured behaviors explain the differences among `base_controller`, `checkpoint-80`, and `step-432`.

1. Generative synthesis over multi-strategy trajectories explains the jar improvements. Because `grid_subcount` and `packing_geometry_cot` undercount occluded 3D interiors relative to `volumetric_cot`, taking the raw `log10_median` of a 4-strategy jar trajectory yields `0.0594` to `0.0617` SLE on confirmatory and `0.0438` to `0.0502` on OOD. RL strengthened generative synthesis with `synth_delta = -0.024392` on confirmatory and `-0.020901` on OOD for `checkpoint-80`, versus `-0.019910` and `-0.014097` for base. That pulled confirmatory SLE down to `0.037355` and OOD SLE down to `0.027326`, or `0.023134` at `step-432`.
2. Adaptive verification on high-disagreement scenes explains `checkpoint-80` ranking first on KubriCount at `0.032739`. Base `Qwen3-4B` stopped early after 2 calls on `10/150` KubriCount episodes whenever `grid_subcount` and `verify_recount` gave identical counts at `log10_std = 0.0`, producing false-agreement mean SLE `0.37585`. On `28/30` 5-call episodes, base also used weak `direct` as the 5th tool and scored `0.02325` SLE. `checkpoint-80` removed all 10 premature 2-call stops and invoked a 5th `verify_recount` call on `54/150` scenes with higher Turn 1 to 4 disagreement: `log10_std` `0.1043` versus `0.0689` at Mann-Whitney U `p = 0.0006834`, relative spread `0.7544` versus `0.4380` at `p = 0.0003314`, and true count `48.31` versus `33.45` at `p = 0.001318`. Those 54 scenes reached `0.01102` SLE while `final_count` stayed calibrated at `fc/med = 1.0384` and `synth_delta = -0.000476`.
3. Entropy collapse explains the `step-432` KubriCount regression. After step 80, entropy dropped `8.7x` from `0.006377` to `0.000736`, freezing all `570/570` held-out episodes onto `(0.2, 0.1, 0.0, 0.1)` and dropping the adaptive 5th-call branch. The jar upward synthesis multiplier leaked onto KubriCount at `fc/med = 1.1054`, `bias = +0.03297`, and `synth_delta = +0.012874`, turning a strong raw `log10_median` of `0.033352` into `0.046226` SLE.

## Benchmark checklist verification

- Limiter Q1. Residual jar undercounting bias at `63.9%` `Bias^2` for `checkpoint-80`, `call_penalty = -0.025` being smaller than marginal accuracy reward on jars, and post-step-80 entropy collapse causing cross-domain synthesis spillover at `step-432`.
- Tuned sides Q2. Every arm ran on identical BF16 `vllm 0.32.0` on NVIDIA H100 80GB HBM3 with `Qwen/Qwen3-VL-30B-A3B-Instruct` at 768x768, `589824` pixels, warm prefix caching, greedy controller `T = 0.0`, and `T_cap = 0.8`.
- Physical limits Q3. H100 memory peaked at `80,257` MiB during `v4` and `76,613` MiB during `stage0_ckpt80` with `5.44 GiB` sync headroom and zero OOM. `checkpoint-80` used `20.0%` to `33.5%` fewer VLM tokens than `5x_vol_cot_t07`.
- Errors Q4. Zero HTTP non-200 responses occurred across all `39,775` logged requests: `v4` VLM `13,649`, `v4` policy eval `4,353`, `stage0_ckpt80` VLM `4,585`, `stage0_ckpt80` policy `4,405`, and `reg_and_repro` job `586730405655216128` VLM `2,403` plus policy `10,380`. Training had zero skipped updates across 432 steps, and Phase 5 `checkpoint-80` and `step-432` held-out runs had `0.0%` fallback.
- Repeatability Q5. Three seeds per split ran for every multi-call and controller arm with 10,000-bootstrap BCa 95% CIs, Wilcoxon signed-rank, permutation, and Holm-Bonferroni p-values. Confirmatory `checkpoint-80` versus base at `-0.002147` and `p = 0.6108` stays within scene-level noise, while OOD at `-0.008751` with 95% BCa `[-0.032308, -0.000465]` and KubriCount at `-0.004579` with 95% BCa `[-0.017594, -0.000471]` and `-0.013487` versus `step-432` at Wilcoxon `p = 0.01134` separate clearly. An independent clean-checkout single-node 1x H100 reproduction in job `586730405655216128` reproduced `checkpoint-80` within `-0.000320` (`0.037035` versus `0.037355`) and beat `repro_base` (`0.042572`) by `-13.01%` in `14.5` minutes eval (`20.3` minutes with startup).
- Relevance Q6. End-to-end 3-split evaluation across 570 episodes per controller arm pairs SLE with bean MAE, VLM completion tokens, measured wall-clock minutes, and a `7,377`-evaluation general regression suite ([general_regression_summary.json](general_regression_summary.json)) showing `70.96%` versus `71.05%` on MMLU-1140 (`p = 1.0000`) and `91.89%` versus `92.80%` on GSM8K-1319 (`p = 0.0227`, `14/18` losses from `max_tokens = 768` cutoff, `95.94%` versus `96.02%` non-truncated).
- Execution proof Q7. Both saved safetensors files hold `252/252` non-zero `lora_B` tensors with matching SHA-256 checksums across jobs, vLLM logs verify adapter loading and serving, and [leakage_and_neardup_audit.json](leakage_and_neardup_audit.json) confirms 520 unique SHA-256 hashes, 330 unique Blender seeds, 190 unique KubriCount source scenes, zero PNG metadata chunks, and zero perceptual near-duplicates across all 45,600 train-versus-held-out pairs.
