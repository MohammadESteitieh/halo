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

## What changed and why

We built a temperature-allocation benchmark and Halo Async-GRPO training stack under [competition/temp_alloc/](temp_alloc/). It includes 330 disjoint Blender 4.3 3D jar scenes, 50 KubriCount scenes, a BF16 vLLM sweep pipeline, and a 5-turn `temperature_allocation` `AsyncEnvironmentBase` that post-trains a `Qwen/Qwen3-4B-Instruct-2507` LoRA controller over frozen `Qwen/Qwen3-VL-30B-A3B-Instruct`.

## Result

Phase 4 Halo Async-GRPO LoRA training ran 162 steps and 3 epochs with `r = 32`, `alpha = 64`, 1,404 rollouts, default seed `42`, and `55.3` minutes runtime in Vertex AI Spot run `run_20261209_v5_a100_h100`. Training used 1x NVIDIA A100-SXM4-40GB with `sdpa`, paired with 1x NVIDIA H100 80GB HBM3 hosting both vLLM servers at `1.2` minutes per three-seed confirmatory evaluation.

On confirmatory across `N = 100` jars and 3 seeds, trained LoRA lowered mean squared log10 error from `0.174824` to `0.172598`. That scene-paired shift is `-0.002226` SLE, with 95% BCa `[-0.005148, -0.000330]`, Wilcoxon `p = 0.2665`, and permutation `p = 0.0630`. Per-seed confirmatory SLE moved from `0.176269` to `0.176955` on seed 0, `0.171581` to `0.168931` on seed 1, and `0.176622` to `0.171909` on seed 2. OOD transfer across `N = 40` scenes moved from `0.118606` to `0.117513`, and KubriCount transfer across `N = 50` scenes moved from `0.367813` to `0.367555` under 98% fallback. Full tables live in [RESULTS.md](RESULTS.md) and [phase4_audit_summary.json](results/phase4/phase4_audit_summary.json).

## How to reproduce

```bash
python3 -m competition.temp_alloc.halo_env.eval_controller --dataset confirmatory.jsonl --controller-url http://localhost:8000/v1 --controller-model Qwen/Qwen3-4B-Instruct-2507 --vlm-url http://localhost:8001/v1 --vlm-model Qwen/Qwen3-VL-30B-A3B-Instruct --output-dir /tmp/halo_eval/base --seeds 0 1 2
```

Run this inside Halo 1.3.0 with prepared `confirmatory.jsonl` and both vLLM servers active. For trained evaluation, serve the LoRA adapter, pass its served ID to `--controller-model`, and write outputs outside the repository.

## What it builds on

- `Qwen/Qwen3-4B-Instruct-2507`
- `Qwen/Qwen3-VL-30B-A3B-Instruct`
- `google/gemma-4-26B-A4B-it`
- `liuchang666/KubriCount`
- Blender 4.3 `bpy`

## Limits

Trained LoRA still trails Phase 3 static `5_greedy` at `0.171229` and `opt_5d` at `0.167864` because `94.9%` of direct-integer VLM MSE on jars at `T = 0.0` comes from global undercounting bias at `b_hat = -0.42150` that temperature selection cannot remove. KubriCount Phase 4 evaluation is confounded by the hardcoded jelly-bean jar prompt, so `713/750` VLM calls returned `"0"` and `98.0%` of episodes fell back on both arms. Public Hugging Face checkpoint and dataset URLs, public writeup URL, X post, and clean-checkout single-node H100 reproduction remain pending approval.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @MohammadESteitieh, 2026-12-09; @B2707, 2026-12-09
