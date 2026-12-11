# Experimental results

Phase 3 sweeps ran on one NVIDIA H100 80GB HBM3 GPU running BF16 `vllm 0.32.0` inside `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`. Those seven stages totaled 15,940 real VLM calls. Phase 4 Halo Async-GRPO training and three-seed base versus trained evaluation ran in Vertex AI Spot job `7047944515583213568` under run ID `run_20261209_v5_a100_h100`. Phase 5 semantic tool orchestration, clean Stage 0 Phase 4 KubriCount rerun, general capability regression checks, and clean-checkout confirmatory reproduction ran in Vertex AI Spot jobs `3907422647306158080`, `1579932453164810240`, `8902468787920437248`, `6807819972169957376`, and `586730405655216128`. Training jobs paired one NVIDIA A100-SXM4-40GB trainer with one NVIDIA H100 80GB HBM3 dual-vLLM server.

## Phase 3 summary

1. Both models parsed reliably on 3D jars. `Qwen/Qwen3-VL-30B-A3B-Instruct` achieved 100.0% valid parsing across all 12,040 3D jar calls and 94.08% across 1,300 KubriCount calls. `google/gemma-4-26B-A4B-it` achieved 100.0% valid parsing across all 2,600 confirmatory transfer calls.
2. The preregistered hurdle mechanism was null, with fixed-effects omnibus `p = 0.6171` and cross-validated MSE reduction `-0.000024`. Higher temperature monotonically widened spread and raised `q90 - q10` from `0.0943` at `T = 0.0` to `0.2764` at `T = 1.3`.
3. On `N = 100` confirmatory 3D jars, frozen `opt_5d` `[0.0, 0.0, 0.0142, 0.0314, 0.0597]` improved over `5_greedy` by `-0.003365` SLE at Holm `p = 0.03738`. It also beat `1_greedy` by `-0.004195` SLE at Holm `p = 0.01864` and `dev_selected` by `-0.002480` SLE at Holm `p = 0.04547`. The primary contrast `opt_5d` versus `tuned_1d` was inconclusive at `-0.001423` SLE, 95% BCa CI `[-0.007621, +0.000755]`, and Wilcoxon `p = 0.6949`.
4. Scalar log10 bias calibration from `dev_val` at `b_hat = -0.42150` corrects a 2.64x undercount and reduced confirmatory `tuned_1d` SLE from `0.169287` to `0.009713` at Holm `p = 3.471e-17`. It also lowered OOD jar transfer SLE from `0.108580` to `0.027514` and Gemma 4 frozen transfer SLE from `0.106947` to `0.032938`. On KubriCount transfer, the same shift raised SLE from `0.065024` to `0.142094` because low-count KubriCount scenes lack that jar bias.

## Phase 3 stage ledger

| Stage | Model | Scenes | Calls | Valid calls | Valid rate | Mean latency (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `preflight` | `Qwen/Qwen3-VL-30B-A3B-Instruct` | 10 | 200 | 200 | 100.000% | 370.9 |
| `pilot` | `Qwen/Qwen3-VL-30B-A3B-Instruct` | 30 | 1200 | 1200 | 100.000% | 198.0 |
| `dev_val_search` | `Qwen/Qwen3-VL-30B-A3B-Instruct` | 30 | 6000 | 6000 | 100.000% | 193.1 |
| `confirmatory` | `Qwen/Qwen3-VL-30B-A3B-Instruct` | 100 | 3600 | 3600 | 100.000% | 200.8 |
| `ood_transfer` | `Qwen/Qwen3-VL-30B-A3B-Instruct` | 40 | 1040 | 1040 | 100.000% | 201.1 |
| `kubricount_transfer` | `Qwen/Qwen3-VL-30B-A3B-Instruct` | 50 | 1300 | 1223 | 94.077% | 325.7 |
| `gemma4_transfer` | `google/gemma-4-26B-A4B-it` | 100 | 2600 | 2600 | 100.000% | 295.4 |

## Phase 3 confirmatory arms (`N = 100`)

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

See [phase3/report/report.md](results/phase3/report/report.md) for the full Phase 3 contrast table, by-temperature fixed-effects shifts, and transfer tables, and [phase3/results_bundle.json](results/phase3/results_bundle.json) for machine-readable statistics.

## Phase 4 Halo Async-GRPO results

Halo Async-GRPO trained a LoRA adapter on `Qwen/Qwen3-4B-Instruct-2507` with `r = 32`, `alpha = 64`, and attention projections `q_proj`, `k_proj`, `v_proj`, and `o_proj`. Training ran for 162 steps and 3 epochs on `halo_train` across 108 train scenes and 12 eval scenes, generating 1,404 rollouts and 66,176 tokens in 3,318 seconds, or 55.3 minutes. The trainer used `loss_type = dapo`, `beta = 0.01`, `learning_rate = 5e-6`, `rollout_temperature = 0.7`, and `attn_implementation = sdpa` on A100. Base and trained evaluations ran across seeds `0`, `1`, and `2` with greedy controller decoding at `T = 0.0` against frozen `Qwen/Qwen3-VL-30B-A3B-Instruct` at 768x768 on H100 BF16. Confirmatory evaluation took `1.23` minutes for base and `0.95` minutes for the trained adapter.

Weight and log checks verified that trained evaluation served the trained LoRA weights rather than the base model. Checkpoint `checkpoint-162` saved `adapter_model.safetensors` at `47,224,912` bytes with SHA-256 `ed2f781fd3fa4c0edfc999f25ee2926cfa981712593682b68cee7964d8e6124d`. All 144 `lora_B` tensors are non-zero with L2 norms between `0.005190` and `0.018707`, mean `0.008404`. The evaluation log `policy_vllm_eval.log` recorded loading `Qwen3-4B-temp-alloc-lora`, JIT compilation of Triton `_lora_shrink_kernel` during inference, and 2,850 HTTP 200 completions with zero errors.

### Base versus trained controller across all three splits

| Split | Episodes | Arm | Mean SLE | RMSE (log10) | MAE (beans) | Mean objective | Valid VLM | Fallback | Mean T |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `confirmatory` | 300 | Base `Qwen3-4B` | 0.174824 | 0.4181 | 79.23 | 0.16851 | 100.0% | 0.0% | 0.6402 |
| `confirmatory` | 300 | Trained LoRA | 0.172598 | 0.4154 | 78.83 | 0.17027 | 100.0% | 0.0% | 0.6203 |
| `ood_transfer` | 120 | Base `Qwen3-4B` | 0.118606 | 0.3444 | 68.09 | 0.34249 | 100.0% | 0.0% | 0.6325 |
| `ood_transfer` | 120 | Trained LoRA | 0.117513 | 0.3428 | 67.84 | 0.35050 | 100.0% | 0.0% | 0.6227 |
| `kubricount_transfer` (confounded) | 150 | Base `Qwen3-4B` | 0.367813 | 0.6065 | 54.18 | 0.27232 | 4.4% | 98.0% | 0.5964 |
| `kubricount_transfer` (confounded) | 150 | Trained LoRA | 0.367555 | 0.6063 | 54.15 | 0.27384 | 4.4% | 98.0% | 0.5804 |

### Scene-paired contrasts and per-seed confirmatory spread

| Contrast | N scenes | Mean diff SLE | 95% BCa CI | Wilcoxon p | Permutation p | Notes |
| --- | ---: | ---: | --- | ---: | ---: | --- |
| Confirmatory Trained vs Base | 100 | -0.002226 | `[-0.005148, -0.000330]` | 0.2665 | 0.0630 | 28 wins, 53 ties, 19 losses |
| OOD transfer Trained vs Base | 40 | -0.001093 | `[-0.006309, +0.010269]` | 0.1790 | 0.8435 | 14 wins, 20 ties, 6 losses |
| KubriCount Trained vs Base | 50 | -0.000257 | `[-0.001544, +0.000000]` | 0.3173 | 1.0000 | 98% fallback prompt mismatch |
| Confirmatory Trained vs Phase 3 `5_greedy` | 100 | +0.001369 | `[-0.004536, +0.007755]` | 0.8400 | 0.6653 | Trained remains behind static greedy |
| Confirmatory Trained vs Phase 3 `opt_5d` | 100 | +0.004734 | `[-0.000712, +0.011084]` | 0.3080 | 0.1181 | Trained remains behind frozen `opt_5d` |
| Confirmatory Base vs Phase 3 `opt_5d` | 100 | +0.006960 | `[+0.001190, +0.013719]` | 0.1099 | 0.0296 | Base ramp worse than `opt_5d` |

Per-seed confirmatory SLE for base versus trained was `0.176269` versus `0.176955` on seed 0, `0.171581` versus `0.168931` on seed 1, and `0.176622` versus `0.171909` on seed 2.

### What RL changed and what limited the gain

At greedy evaluation, base `Qwen/Qwen3-4B-Instruct-2507` emitted a fixed ascending ramp `(0.1, 0.3, 0.6, 0.9, 1.3)` on 297 of 300 confirmatory episodes. During training, Async-GRPO lowered mean rollout temperature from `0.6167` across the first 20 steps to `0.5187` across the last 20 steps. Last-20-step mean KL reached `0.0339`, with an all-step mean of `0.0290`, and internal eval SLE moved from `0.17398` at step 20 to `0.16224` at step 162.

At greedy confirmatory evaluation, 51 of 300 episodes switched off the base ramp to lower-temperature schedules such as `(0.1, 0.25, 0.4, 0.6, 1.3)` and `(0.1, 0.3, 0.5, 0.7, 1.0)`. On those 51 episodes, mean temperature dropped from `0.641` to `0.524` and mean SLE dropped by `-0.013864` with 95% BCa `[-0.026841, -0.003614]` and Wilcoxon `p = 0.0319`. Those 51 changed episodes contributed `-0.002357` of the `-0.002226` overall reduction, while the 249 identical-schedule episodes showed minor BF16 batching jitter of `+0.000158`.

Two limiters explain why the trained controller remained behind Phase 3 `5_greedy` at `0.171229` and `opt_5d` at `0.167864`. First, global undercounting bias at `b_hat = -0.42150` accounts for `94.9%` of direct-integer MSE at `T = 0.0` and pins the objective near `0.16`. That flat reward left low within-group variance at `reward/within_group_std = 0.0289`, `28.1%` degenerate GRPO groups, and `8.6%` zero-gradient rounds. Second, 162 steps at `learning_rate = 5e-6` and `beta = 0.01` kept last-20-step mean KL at `0.034`, so greedy decoding kept turns 4 and 5 near high temperatures on 83% of confirmatory episodes.

KubriCount Phase 4 evaluation is confounded and does not measure controller transfer. Unlike Phase 3, `TemperatureAllocationEnvironment` hardcodes `VLM_GUESS_PROMPT` to ask for jelly beans inside a jar. On KubriCount tabletop object scenes, `Qwen/Qwen3-VL-30B-A3B-Instruct` answered `"0"` on 713 of 750 turns and returned non-digit text on 4 more turns per arm, with two citing no jar or jelly beans and two giving short missing-information replies. Only `4.4%` of VLM calls parsed as positive integers, so 147 of 150 episodes fell back to the jar prior `89.3868` on both arms. Only `kubri_testA_001` yielded at least three valid guesses across all three seeds.

See [phase4/report.md](results/phase4/report.md), [phase4/phase4_audit_summary.json](results/phase4/phase4_audit_summary.json), [phase4/halo_eval_summary.json](results/phase4/halo_eval_summary.json), [phase4/stage0_kubricount_clean.json](results/phase4/stage0_kubricount_clean.json), and [phase4/results_bundle.json](results/phase4/results_bundle.json) for full merged records.

### Stage 0 clean Phase 4 KubriCount rerun

To remove the Phase 4 KubriCount prompt confound without changing the trained adapter, Vertex AI job `6807819972169957376` re-evaluated `Qwen/Qwen3-4B-Instruct-2507`, Phase 4 `Qwen3-4B-temp-alloc-lora`, and static `5_greedy` on `kubricount_transfer` across `N = 50` scenes and 3 seeds at `T_cap = 1.3` and 5 turns with per-scene KubriCount `target_description`. Replacing only the prompt lifted valid VLM calls from `4.4%` to `94.27%` and cut fallback rate from `98.0%` to `6.0%`.

| Arm | Episodes | Mean SLE | RMSE log10 | MAE | Bias log10 | Bias^2 share | Valid VLM | Fallback | Mean T |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Clean Stage 0 base | 150 | 0.063838 | 0.2527 | 12.21 | -0.07017 | 7.7% | 94.27% | 6.0% | 0.6373 |
| Clean Stage 0 trained | 150 | 0.064531 | 0.2540 | 12.34 | -0.07092 | 7.8% | 94.27% | 6.0% | 0.6159 |
| Clean Stage 0 `5_greedy` | 150 | 0.068697 | 0.2621 | 13.30 | -0.08530 | 10.6% | 94.00% | 6.0% | 0.0000 |

On unbiased 2D KubriCount scenes, `base_clean` beat `5_greedy_clean` by `-0.004859` or `-7.07%` at Wilcoxon `p = 0.003007` and permutation `p = 0.0004`. `trained_clean` also beat `5_greedy_clean` by `-0.004166` or `-6.06%` at Wilcoxon `p = 0.0166` and permutation `p = 0.0017`. Phase 4 `trained_clean` trailed `base_clean` by `+0.000693` or `+1.09%` at Wilcoxon `p = 0.07141` and permutation `p = 0.06669`, with 5 wins, 33 ties, and 12 losses, because Phase 4 trained only on 3D jars to lower sampling temperature.

## Exploratory post-hoc volumetric CoT probe

Separate from pre-registered Phase 3 and Phase 4, we ran a 1,200-call H100 BF16 volumetric chain-of-thought probe on `dev_pilot` over 30 scenes, 5 temperatures, and 8 draws per temperature with `Qwen/Qwen3-VL-30B-A3B-Instruct`. Full statistics live in [cot_analysis_summary.json](results/cot_probe/cot_analysis_summary.json).

Volumetric CoT reduced global `Bias^2` share from `94.94%` at `T = 0.0` in direct-integer mode to `29.34%` overall and lowered best 5-call SLE by `86.5%` versus Phase 3 `5_greedy`, from `0.171091` to `0.023037` at Wilcoxon `p = 1.86e-9`. Tuned homogeneous `5 x T = 0.7` beat greedy CoT `5 x T = 0.0` by `43.2%`, from `0.040571` to `0.023037`. Heterogeneous 5D mixing still failed the pre-registered kill rule because `5 x T = 0.7` beat the best 5D mix `[0.3, 0.7, 0.7, 0.7, 0.7]` at `0.023899`, gain `-0.000862` and `p = 0.2988`. High temperature also degraded CoT validity to `80.0%` at `T = 1.0` and `35.0%` valid with `60.8%` truncated at `T = 1.3`.

## Phase 5 semantic tool orchestrator and generative synthesizer

Phase 5 replaced the 1-parameter temperature environment with `counting_orchestrator` in [orchestrator_env.py](temp_alloc/halo_env/orchestrator_env.py). In this 4D multi-turn Halo `AsyncEnvironmentBase`, `Qwen/Qwen3-4B-Instruct-2507` chooses among five validated v2 counting tools (`direct`, `volumetric_cot`, `packing_geometry_cot`, `grid_subcount`, `verify_recount`) and sets sampling temperature up to `T_cap = 0.8`. It also chooses when to stop within 5 VLM calls and outputs a synthesized `final_count`. Training used 240 balanced scenes, 120 `halo_train` plus 120 `kubri_train`. Strict checks confirmed `zero_overlap = true` across 520 unique scenes, 520 unique SHA-256 hashes, 330 unique Blender seeds, and 190 unique KubriCount source scenes. The audit also verified zero PNG metadata chunks and zero perceptual near-duplicates across all 45,600 train-versus-held-out pairs in [leakage_and_neardup_audit.json](results/phase5/leakage_and_neardup_audit.json).

- Stage A ran 1,500 H100 calls on `orchestrator_dev_val`, 30 jars plus 20 KubriCount, with zero retries and 100% logprobs coverage. All five v2 tools passed the `85%` validity gate: `direct` `100%`, `volumetric_cot` `100%`, `packing_geometry_cot` `100%`, `verify_recount` `100%` versus `0.0%` for `v1` at 640 tokens, and `grid_subcount` `96%`. Setting `min_p = 0.05` worsened SLE by `+0.00395`, and `tile_zoom_4q` at 640 tokens scored `1.3375` SLE despite `90%` validity. Strategy switching lowered error correlation: `vol_cot_t0` versus `pack_v2_t0` had `r = +0.4685` on jars and `r = -0.2398` on KubriCount, and `vol_cot_t0` versus `grid_v2_t0` had `r = +0.3247` on jars and `r = +0.2857` on KubriCount.
- Stage B fitted training-only scalar offsets strictly on `halo_train` plus `kubri_train`: `+0.154627` log10 or `1.4277x` on `jar_3d`, and `+0.013722` log10 or `1.0321x` on `kubri_2d`, saved in [train_scalar_debias_offsets.json](results/phase5/train_scalar_debias_offsets.json).
- Out-of-sample held-out runs falsified fixed 2-call `vol_cot -> verify_recount` on all three splits at `0.046078` confirmatory, `0.026134` OOD, and `0.039369` KubriCount in [vol_verify_baselines.json](results/phase5/vol_verify_baselines.json).
- Stage D Halo Async-GRPO LoRA with `r = 32`, `alpha = 64`, and `q/k/v/o/gate/up/down_proj` ran 432 steps, 1,872 rollouts, and 208,346 tokens in `332.7` minutes with zero skipped updates and 7 zero-gradient rounds in job `8902468787920437248`. Internal train-val reward peaked at `checkpoint-80` with `eval_reward = 0.697862`, `eval_sle = 0.030801`, `eval_mae = 20.79`, and `eval_entropy = 0.006377`. Policy entropy then collapsed `8.7x` by step 160 to `0.000767` and finished at `eval_reward = 0.580743`, `eval_sle = 0.048511`, and `eval_entropy = 0.000736` at `step-432`. Both adapters hold `252/252` non-zero `lora_B` tensors, and all `26,992` logged HTTP calls returned HTTP `200`.

### Stage E held-out summary across all three untouched splits

| Split | Arm | Mean SLE | Med SLE | Synth delta | MAE | Bias log10 | Bias^2 share | Calls | VLM tokens |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `confirmatory` (300 eps) | `train_scalar_debiased_5x_vol` | 0.012041 | 0.012041 | +0.000000 | 27.48 | -0.00831 | 0.6% | 5.00 | 429.0 |
| `confirmatory` (300 eps) | `trained_controller_step432` | 0.036840 | 0.061384 | -0.024544 | 47.18 | -0.14797 | 59.4% | 4.00 | 342.6 |
| `confirmatory` (300 eps) | `trained_controller_ckpt80` | 0.037355 | 0.061746 | -0.024392 | 47.54 | -0.15452 | 63.9% | 4.00 | 343.1 |
| `confirmatory` (300 eps) | `static_5x_vol_cot_t07` | 0.038521 | 0.038521 | +0.000000 | 50.25 | -0.16294 | 68.9% | 5.00 | 429.0 |
| `confirmatory` (300 eps) | `base_controller` | 0.039502 | 0.059412 | -0.019910 | 48.67 | -0.15337 | 59.5% | 4.00 | 341.8 |
| `confirmatory` (100 eps) | `static_1x_vol_cot_t0` | 0.041971 | 0.041971 | +0.000000 | 50.82 | -0.17024 | 69.0% | 1.00 | 84.5 |
| `confirmatory` (100 eps) | `static_2x_vol_verify_t0` | 0.046078 | 0.045269 | +0.000809 | 52.54 | -0.17988 | 70.2% | 2.00 | 142.5 |
| `ood_transfer` (120 eps) | `trained_controller_step432` | 0.023134 | 0.043800 | -0.020666 | 38.21 | -0.07026 | 21.3% | 4.00 | 340.0 |
| `ood_transfer` (40 eps) | `static_1x_vol_cot_t0` | 0.026010 | 0.026010 | +0.000000 | 41.52 | -0.10509 | 42.5% | 1.00 | 87.2 |
| `ood_transfer` (120 eps) | `train_scalar_debiased_5x_vol` | 0.027251 | 0.027251 | +0.000000 | 33.49 | +0.06120 | 13.7% | 5.00 | 434.5 |
| `ood_transfer` (120 eps) | `trained_controller_ckpt80` | 0.027326 | 0.048227 | -0.020901 | 41.19 | -0.07986 | 23.3% | 4.00 | 341.6 |
| `ood_transfer` (120 eps) | `static_5x_vol_cot_t07` | 0.032235 | 0.032235 | +0.000000 | 46.32 | -0.09343 | 27.1% | 5.00 | 434.5 |
| `ood_transfer` (120 eps) | `base_controller` | 0.036077 | 0.050175 | -0.014097 | 44.10 | -0.08884 | 21.9% | 4.00 | 341.1 |
| `kubricount_transfer` (150 eps) | `trained_controller_ckpt80` | 0.032739 | 0.033215 | -0.000476 | 6.73 | -0.04805 | 7.1% | 4.35 | 328.0 |
| `kubricount_transfer` (150 eps) | `train_scalar_debiased_5x_vol` | 0.034902 | 0.034902 | +0.000000 | 6.02 | -0.01240 | 0.4% | 5.00 | 492.9 |
| `kubricount_transfer` (150 eps) | `static_5x_vol_cot_t07` | 0.035431 | 0.035431 | +0.000000 | 6.00 | -0.02612 | 1.9% | 5.00 | 492.9 |
| `kubricount_transfer` (50 eps) | `static_1x_vol_cot_t0` | 0.036510 | 0.036510 | +0.000000 | 7.18 | -0.03787 | 3.9% | 1.00 | 96.1 |
| `kubricount_transfer` (150 eps) | `base_controller` | 0.037318 | 0.036761 | +0.000557 | 7.62 | -0.06990 | 13.1% | 4.01 | 286.9 |
| `kubricount_transfer` (150 eps) | `trained_controller_step432` | 0.046226 | 0.033352 | +0.012874 | 15.83 | +0.03297 | 2.4% | 4.00 | 310.3 |

`checkpoint-80` improved over both `base_controller` and `5x_vol_cot_t07` across all three held-out splits while reducing VLM completion tokens by `20.0%` to `33.5%` relative to `5x_vol_cot_t07`. On `kubricount_transfer`, `checkpoint-80` removed all 10 premature 2-call false-agreement exits that scored `0.37585` SLE on `base_controller`. It ran a 5th `verify_recount` call on 54 scenes with higher Turn 1 to 4 disagreement, `log10_std` `0.1043` versus `0.0689` at Mann-Whitney U `p = 0.0006834` and relative spread `0.7544` versus `0.4380` at `p = 0.0003314`, reaching `0.01102` SLE on those scenes. Continuing RL to `step-432` lowered `ood_transfer` SLE to `0.023134` and leaked jar upward synthesis onto KubriCount at `fc/med = 1.1054` and `synth_delta = +0.012874`, regressing `+29.2%` versus `checkpoint-80` at Wilcoxon `p = 0.01134` and permutation `p = 0.0045`. Complete 11-arm tables, BCa CIs, Holm-Bonferroni p-values, and Q1 to Q7 checks live in [phase5/report.md](results/phase5/report.md) and [phase5/phase5_audit_summary.json](results/phase5/phase5_audit_summary.json).

### General capability regression check and clean-checkout reproduction

In Vertex AI job `586730405655216128` on 1x NVIDIA H100 80GB, we ran 7,377 greedy evaluations at `T = 0.0` with zero HTTP errors via [eval_general_regression.py](temp_alloc/halo_env/eval_general_regression.py). The suite covers all 1,319 GSM8K test problems at `max_tokens = 768` and 1,140 stratified MMLU items across all 57 subjects in [general_regression_summary.json](results/phase5/general_regression_summary.json).

| Benchmark | Items | Base `Qwen3-4B` | `ckpt-80` LoRA | `step-432` LoRA | `ckpt-80` vs Base | McNemar exact p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Stratified MMLU (57 subjects) | 1,140 | 71.05% (810) | 70.96% (809) | 70.70% (806) | -0.09 pp (`[-0.70, +0.44]`) | 1.0000 |
| Full GSM8K test (`max_tokens=768`) | 1,319 | 92.80% (1,224) | 91.89% (1,212) | 92.12% (1,215) | -0.91 pp (`[-1.67, -0.30]`) | 0.0227 |
| GSM8K non-truncated subset (`finish_reason=stop`) | 1,257 | 96.02% | 95.94% | 96.09% (`n=1254`) | -0.08 pp | N/A |

On MMLU, `checkpoint-80` matched the base model at `p = 1.0000`. On GSM8K, 14 of 18 `checkpoint-80` losses hit the 768-token cutoff, raising truncation from `3.79%` to `4.25%`. On the 1,257 non-truncated GSM8K problems, accuracy matched base within `-0.08 pp`. In the same job, a clean checkout built the 520-scene dataset outside the repository in 24 seconds and ran `eval_orchestrator` across 3 seeds on `confirmatory`. Base finished in `7.2` minutes at SLE `0.042572` and `340.8` VLM tokens, and `checkpoint-80` finished in `7.3` minutes at SLE `0.037035` and `342.4` VLM tokens, a `-13.01%` shift with 95% BCa `[-0.012059, -0.000553]`. Both arms finished in `14.5` minutes, or `20.3` minutes with `5.5` minutes of dual-vLLM startup, leaving the checkout untouched with zero HTTP non-200 errors across `12,783` requests and `39,775` total across all Phase 5 and Stage 0 runs in [clean_repro_verification.json](results/phase5/clean_repro_verification.json).

## Figures

- [pilot_allocations.png](results/phase3/report/pilot_allocations.png)
- [part2_error_and_occlusion.png](results/phase3/report/part2_error_and_occlusion.png)
- [confirmatory_forest.png](results/phase3/report/confirmatory_forest.png)
- [transfer_benchmarks.png](results/phase3/report/transfer_benchmarks.png)
- [halo_controller.png](results/phase4/halo_controller.png)
- [phase5_heldout_comparison.png](results/phase5/phase5_heldout_comparison.png)
- [phase5_training_and_entropy.png](results/phase5/phase5_training_and_entropy.png)
- [phase5_mechanism_audit.png](results/phase5/phase5_mechanism_audit.png)
