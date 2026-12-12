# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: `ft-hf`
- Model: `Qwen/Qwen3-4B-Instruct-2507` with frozen VLM estimator `Qwen/Qwen3-VL-30B-A3B-Instruct`
- Category: N/A
- Reference row: N/A
- Best-use tracks: none
- Team lead: @MohammadESteitieh
- Branch of the public fork that holds the final code: `work`, not yet pushed to the public fork
- Published Hugging Face links: [adapter](https://huggingface.co/Riseify/qwen3-4b-counting-orchestrator-lora), [520-scene dataset](https://huggingface.co/datasets/Riseify/halo-counting-orchestrator-520), and [static Space writeup](https://huggingface.co/spaces/Riseify/halo-counting-orchestrator-writeup)

## What changed and why

We built a 520-scene counting benchmark and Halo Async-GRPO stack under [competition/temp_alloc/](temp_alloc/). The benchmark pairs 330 disjoint Blender 4.3 3D jar scenes with 190 disjoint KubriCount 2D scenes. We post-trained a `Qwen/Qwen3-4B-Instruct-2507` LoRA orchestrator in `counting_orchestrator` to choose counting tools, temperatures, stopping steps, and generative final counts over frozen `Qwen/Qwen3-VL-30B-A3B-Instruct`.

## Result

Phase 5 Halo Async-GRPO LoRA training ran 432 steps at `r = 32` and `alpha = 64` with 1,872 rollouts, seed `42`, `332.7` minutes runtime, and zero skipped updates. Training used 1x NVIDIA A100-SXM4-40GB with `sdpa` inside `halo:hopper-1.3.0`, paired with 1x NVIDIA H100 80GB HBM3 running `vllm 0.32.0` inside `halo:vllm-0.32.0-1.3.0` in Vertex AI Spot jobs `8902468787920437248`, `6807819972169957376`, and `586730405655216128`. We selected `checkpoint-80` strictly by peak internal train-val reward `0.697862` and `eval_sle = 0.030801`, with `252/252` non-zero `lora_B` tensors and zero HTTP non-200 errors across `39,775` logged requests.

On `confirmatory` across `N = 100` jars and 3 seeds, taking `7.3` minutes on 1x H100, `checkpoint-80` lowered mean squared log10 error from `0.039502` to `0.037355`, a `-5.44%` shift at Wilcoxon `p = 0.6108`. It used `343.1` VLM tokens versus `429.0` for `5x_vol` at `0.038521`. Per-seed confirmatory SLE moved from `0.040660` to `0.036535` on seed 0, `0.038916` to `0.040077` on seed 1, and `0.038929` to `0.035452` on seed 2.

On `ood_transfer` across `N = 40` scenes and 3 seeds, `checkpoint-80` cut SLE from `0.036077` to `0.027326`, a `-24.26%` shift with 95% BCa `[-0.032308, -0.000465]`. On `kubricount_transfer` across `N = 50` scenes and 3 seeds, `checkpoint-80` cut SLE from `0.037318` to `0.032739`, a `-12.27%` shift with 95% BCa `[-0.017594, -0.000471]`, ranking first among 11 arms and beating `5x_vol` at `0.035431` and `train_scalar_debiased_5x_vol` at `0.034902`.

Final `step-432` reached `0.036840` on confirmatory and `0.023134` on OOD, then regressed to `0.046226` on KubriCount, a `-0.013487` gap for `checkpoint-80` at Wilcoxon `p = 0.01134` and permutation `p = 0.0045`. In clean Stage 0 Phase 4 KubriCount with `target_description` fixed, Phase 4 LoRA moved SLE from `0.063838` to `0.064531`. Earlier Phase 4 direct-integer control moved confirmatory from `0.174824` to `0.172598` and OOD from `0.118606` to `0.117513`. A clean-checkout single-node 1x H100 reproduction in job `586730405655216128` finished both arms in `14.5` minutes, `20.3` minutes with startup, scoring `0.042572` base and `0.037035` `checkpoint-80`. General regression checks over `7,377` evaluations showed `0.709649` versus `0.710526` base on stratified MMLU (`p = 1.0`) and `0.918878` versus `0.927976` base on full GSM8K (`p = 0.022656`), while `step-432` scored `0.707018` on MMLU and `0.921152` on GSM8K. Full tables live in [RESULTS.md](RESULTS.md) and [phase5/report.md](results/phase5/report.md).

## How to reproduce

```bash
python3 -m competition.temp_alloc.halo_env.eval_orchestrator --mode eval --dataset confirmatory.jsonl --controller-url http://localhost:8000/v1 --controller-model Qwen/Qwen3-4B-Instruct-2507 --vlm-url http://localhost:8001/v1 --vlm-model Qwen/Qwen3-VL-30B-A3B-Instruct --output-dir /tmp/halo_eval/base --seeds 0 1 2
```

Run this inside Halo 1.3.0 with prepared `confirmatory.jsonl` and both vLLM servers active. For trained evaluation, serve the `checkpoint-80` LoRA adapter, pass its served ID to `--controller-model`, and write outputs outside the repository.

## What it builds on

- `Qwen/Qwen3-4B-Instruct-2507`
- `Qwen/Qwen3-VL-30B-A3B-Instruct`
- `google/gemma-4-26B-A4B-it`
- `liuchang666/KubriCount`
- `openai/gsm8k`
- `cais/mmlu`
- Blender 4.3.0 `bpy`

## Limits

Confirmatory `checkpoint-80` gain over `base_controller` is `-0.002147` at Wilcoxon `p = 0.6108`, within scene-level noise. Both Phase 5 checkpoints trail domain-keyed `train_scalar_debiased_5x_vol` at `0.012041` on in-distribution jars because `63.9%` of `checkpoint-80` confirmatory MSE remains residual jar undercounting bias. Early stopping below 4 calls on jars did not emerge under `call_penalty = -0.025`. Training past step 80 collapsed entropy `8.7x` and leaked jar synthesis bias onto KubriCount, shifting SLE from `0.032739` to `0.046226`. On GSM8K at `max_tokens = 768`, `checkpoint-80` dropped `-0.91 pp` to `0.918878` at `p = 0.022656`, with `14/18` losses from the token cutoff (`0.959427` versus `0.960223` on `1,257` non-truncated items). The X post and public-fork push remain pending final confirmation.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @MohammadESteitieh, 2026-12-09; @B2707, 2026-12-09; @zaifnatra, 2026-12-11
