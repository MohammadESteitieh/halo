# RL semantic tool orchestrator and synthesizer for 3D and 2D VLM counting

Team lead: @MohammadESteitieh

## What we did and why

Vision-language models show large bias and variance when queried for direct integer counts of dense 3D objects, and scalar temperature selection cannot erase a 2.64x systematic undercount. We built a 520-scene disjoint benchmark pairing 330 Blender 4.3 3D jars with 190 KubriCount 2D scenes. We progressed from Phase 3 causal temperature sweeps and Phase 4 scalar temperature RL to a Phase 5 Halo Async-GRPO semantic tool orchestrator and generative synthesizer on `Qwen/Qwen3-4B-Instruct-2507` querying frozen `Qwen/Qwen3-VL-30B-A3B-Instruct`.

## Method

1. Benchmark construction. Six procedural 3D jar geometries with analytical signed-distance containment cover `preflight`, `dev_pilot`, `dev_val`, `confirmatory`, `ood_transfer`, and `halo_train`, paired with 190 disjoint KubriCount scenes across 120 `kubri_train`, 20 `kubri_dev_val`, and 50 `kubricount_transfer`. Every image is a metadata-stripped 768x768 RGB PNG verified with [verify_dataset.py](temp_alloc/renderer/verify_dataset.py) and `zero_overlap = true` across 520 unique SHA-256 hashes.
2. Phase 3 empirical sweeps and Phase 4 scalar temperature RL. Seven H100 BF16 stages totaled 15,940 real VLM calls across `Qwen/Qwen3-VL-30B-A3B-Instruct` and `google/gemma-4-26B-A4B-it`. We then trained 162 Async-GRPO steps on `temperature_allocation` in [environment.py](temp_alloc/halo_env/environment.py) and ran a clean Stage 0 KubriCount rerun fixing the `target_description` prompt confound.
3. Phase 5 semantic tool orchestrator. In [orchestrator_env.py](temp_alloc/halo_env/orchestrator_env.py), a LoRA policy on `Qwen/Qwen3-4B-Instruct-2507` with `r = 32`, `alpha = 64`, and `q/k/v/o/gate/up/down_proj` receives domain context, prior tool calls, guesses, and logprob confidence telemetry without raw images. On each turn it selects among five Stage-A-validated v2 tools (`direct`, `volumetric_cot`, `packing_geometry_cot`, `grid_subcount`, `verify_recount`) and sampling temperature up to `T_cap = 0.8`, or stops and outputs a synthesized `final_count`. Training ran on 240 balanced scenes, 120 jars and 120 KubriCount, for 432 Halo Async-GRPO steps and 1,872 rollouts.

## Results

### Phase 3 sweeps and Phase 4 temperature RL with clean Stage 0

- On `N = 100` confirmatory 3D jars, Phase 3 `opt_5d` reached `0.167864` SLE, beating `5_greedy` at `0.171229` with `p_Holm = 0.03738` and `1_greedy` at `0.172059` with `p_Holm = 0.01864`, while remaining inconclusive against `tuned_1d` at `0.169287` and `p = 0.6949`. Global undercounting bias `b_hat = -0.42150` caused `94.9%` of direct-integer MSE at `T = 0.0`.
- Phase 4 Halo Async-GRPO ran 162 steps in `55.3` minutes and lowered confirmatory SLE from `0.174824` to `0.172598`, diff `-0.002226` at permutation `p = 0.0630`, and OOD SLE from `0.118606` to `0.117513`, still trailing static `5_greedy` at `0.171229`.
- Fixing only `target_description` in clean Stage 0 KubriCount dropped fallback rate from `98.0%` to `6.0%` and raised valid VLM calls from `4.4%` to `94.27%`. Both `base_clean` at `0.063838` and Wilcoxon `p = 0.0030` and Phase 4 `trained_clean` at `0.064531` and Wilcoxon `p = 0.0166` beat `5_greedy_clean` at `0.068697`, while `trained_clean` trailed `base_clean` by `+0.000693` at `p = 0.0714` because Phase 4 trained only on jars.

### Phase 5 semantic tool orchestrator across all three untouched splits

Stage A ran 1,500 calls on `orchestrator_dev_val`. All five v2 tools reached `96%` to `100%` validity, `min_p = 0.05` degraded SLE by `+0.00395`, and `tile_zoom_4q` at 640 tokens scored `1.3375` SLE despite `90%` validity. Cross-strategy error correlation fell to `r = +0.4685` on jars and `r = -0.2398` on KubriCount for `vol_cot` versus `pack_v2`. Held-out tests falsified fixed 2-call `vol_cot -> verify_recount` at `0.046078` confirmatory, `0.026134` OOD, and `0.039369` KubriCount.

Stage D ran 432 Async-GRPO steps in `332.7` minutes with zero skipped updates and zero HTTP non-200 errors across `26,992` logged requests. Internal train-val reward peaked at `checkpoint-80` with `eval_reward = 0.697862`, `eval_sle = 0.030801`, and `eval_entropy = 0.006377`. Policy entropy then collapsed `8.7x` by step 160 to `0.000767` and ended at `0.000736` for `step-432`. Both adapters hold `252/252` non-zero `lora_B` tensors.

| Split | Base SLE | `ckpt-80` SLE | `step-432` SLE | `5x_vol` SLE | `train_scalar_5x` SLE | `ckpt-80` vs Base | `ckpt-80` VLM tok vs `5x_vol` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `confirmatory` (300 eps) | 0.039502 | 0.037355 | 0.036840 | 0.038521 | 0.012041 | -5.44% (`p = 0.6108`) | 343.1 vs 429.0 (-20.0%) |
| `ood_transfer` (120 eps) | 0.036077 | 0.027326 | 0.023134 | 0.032235 | 0.027251 | -24.26% (BCa `[-0.0323, -0.0005]`) | 341.6 vs 434.5 (-21.4%) |
| `kubricount_transfer` (150 eps) | 0.037318 | 0.032739 | 0.046226 | 0.035431 | 0.034902 | -12.27% (BCa `[-0.0176, -0.0005]`) | 328.0 vs 492.9 (-33.5%) |

`checkpoint-80` beat both `base_controller` and static `5x_vol_cot_t07` across every split while cutting VLM completion tokens by `20.0%` to `33.5%`. On 3D jars, RL strengthened generative synthesis with `synth_delta = -0.024392` on confirmatory and `-0.020901` on OOD. On 2D KubriCount, `checkpoint-80` ranked first among all 11 arms. It removed all 10 premature 2-call false-agreement exits that scored `0.37585` SLE on base, and it ran a 5th `verify_recount` call on 54 high-disagreement scenes where Turn 1 to 4 `log10_std` was `0.1043` versus `0.0689` at Mann-Whitney U `p = 0.0006834`, achieving `0.01102` SLE on those scenes while keeping `fc/med = 1.0384`. Continuing RL to `step-432` pushed OOD to `0.023134`, `-35.88%` versus base, then leaked jar upward synthesis onto KubriCount at `fc/med = 1.1054` and `synth_delta = +0.012874`, a `+29.2%` regression versus `checkpoint-80` at Wilcoxon `p = 0.01134` and permutation `p = 0.0045`.

Full tables and statistical tests live in [RESULTS.md](RESULTS.md), [phase5/report.md](results/phase5/report.md), and [phase5/phase5_audit_summary.json](results/phase5/phase5_audit_summary.json).

## How to reproduce

1. Verify rendered datasets strictly:

```bash
python3 -m competition.temp_alloc.renderer.verify_dataset \
  --benchmark-dir /path/to/benchmark \
  --kubricount-dir /path/to/kubricount_transfer
```

2. Build zero-overlap Phase 5 orchestrator JSONLs:

```bash
python3 -m competition.temp_alloc.halo_env.orchestrator_dataset \
  --benchmark-dir /path/to/benchmark \
  --kubri-train-dir /path/to/kubri_train \
  --kubri-dev-val-dir /path/to/kubri_dev_val \
  --kubricount-transfer-dir /path/to/kubricount_transfer \
  --output-dir /tmp/phase5_datasets
```

3. Run Phase 5 evaluation across three seeds with both vLLM servers active inside Halo 1.3.0:

```bash
python3 -m competition.temp_alloc.halo_env.eval_orchestrator \
  --mode eval \
  --dataset /tmp/phase5_datasets/confirmatory.jsonl \
  --controller-url http://localhost:8000/v1 \
  --controller-model Qwen/Qwen3-4B-Instruct-2507 \
  --vlm-url http://localhost:8001/v1 \
  --vlm-model Qwen/Qwen3-VL-30B-A3B-Instruct \
  --output-dir /tmp/halo_eval/base \
  --seeds 0 1 2
```

For trained evaluation, serve `checkpoint-80` with `--enable-lora --lora-modules Qwen3-4B-orchestrator-ckpt80-lora=/path/to/adapter_dir`, pass `--controller-model Qwen3-4B-orchestrator-ckpt80-lora`, and write to a separate directory outside the repository. Public Hugging Face checkpoint and dataset URLs and a clean-checkout single-node H100 rerun remain pending publication approval.

## Third-party materials

- `Qwen/Qwen3-4B-Instruct-2507`
- `Qwen/Qwen3-VL-30B-A3B-Instruct`
- `google/gemma-4-26B-A4B-it`
- `liuchang666/KubriCount`
- Blender 4.3 `bpy`
- Halo framework in `whitecircle/halo`

## Platforms used

- Google Cloud Compute Engine `a3-highgpu-1g` with 1x NVIDIA H100 80GB Spot in `us-central1` executed all 7 Phase 3 BF16 vLLM stages totaling 15,940 calls and the 1,200-call CoT probe on `halo:vllm-0.32.0-1.3.0`.
- Google Cloud Vertex AI Spot jobs paired 1x NVIDIA A100-SXM4-40GB on `a2-highgpu-1g` with `halo:hopper-1.3.0` and `sdpa` against 1x NVIDIA H100 80GB on `a3-highgpu-1g` with `halo:vllm-0.32.0-1.3.0`. Job `7047944515583213568` ran 162 Phase 4 steps in `55.3` minutes, job `3907422647306158080` ran Stage A and B, job `1579932453164810240` ran Stage C and 418 of 432 steps, job `8902468787920437248` ran 432 Phase 5 steps in `332.7` minutes plus `step-432` and `vol_verify` evals, and job `6807819972169957376` ran clean Stage 0 in `2.1` minutes plus `checkpoint-80` 3-split eval in `14.3` minutes.
