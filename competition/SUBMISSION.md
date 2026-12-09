# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: `ft-hf`
- Model: `Qwen/Qwen3-4B-Instruct-2507` (with frozen VLM estimator `Qwen/Qwen3-VL-30B-A3B-Instruct`)
- Category (optimization tracks): N/A
- Reference row (optimization tracks): N/A
- Best-use tracks: none yet (pending partner GPU compute approval)
- Team lead: @MohammadESteitieh
- Branch of the public fork that holds the final code: `work` (not yet pushed to public fork)

## What changed and why

We built the full end-to-end temperature-allocation experiment and Halo Async-GRPO training stack under [competition/temp_alloc/](temp_alloc/): a seeded Blender 4.3 3D jelly-bean jar benchmark (330 disjoint scenes across 6 shapes with analytical SDF containment), an OpenAI-compatible BF16 vLLM sweep harness, exact pilot combinatorics + clustered FE hurdle modeling + Ridge 5D surrogate optimization, and a custom `temperature_allocation` `AsyncEnvironmentBase` (`Qwen/Qwen3-4B-Instruct-2507` LoRA controller querying frozen `Qwen/Qwen3-VL-30B-A3B-Instruct`). Inference-only VLM sweeps are ineligible on their own under `ft-hf`, so Halo post-training of the 5-turn controller is integrated as the primary trainable contribution.

## Result

Phase 3 BF16 sweeps are complete on an NVIDIA H100 80GB GPU across `Qwen/Qwen3-VL-30B-A3B-Instruct` and `google/gemma-4-26B-A4B-it`, and verified outputs live in [RESULTS.md](RESULTS.md) and [results/phase3/results_bundle.json](results/phase3/results_bundle.json). Phase 4 Halo Async-GRPO controller training and 3-seed evaluation remain pending (`result.baseline: null`, `result.value: null`).

## How to reproduce

```bash
python3 -m competition.temp_alloc.halo_env.eval_controller --dataset confirmatory.jsonl --controller-model Qwen/Qwen3-4B-Instruct-2507 --vlm-model Qwen/Qwen3-VL-30B-A3B-Instruct --seeds 0 1 2
```

Requires Halo container runtime + 2x H100 GPUs keeping trainer and rollout server devices disjoint; runtime pending measurement.

## What it builds on

- `Qwen/Qwen3-4B-Instruct-2507`
- `Qwen/Qwen3-VL-30B-A3B-Instruct`
- `google/gemma-4-26B-A4B-it`
- `liuchang666/KubriCount`
- Blender 4.3 (`bpy`)

## Limits

Phase 4 Halo Async-GRPO controller training and 3-seed evaluation remain unmeasured pending Vertex AI 2x H100 Spot execution; no synthetic or mock numbers are reported.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @MohammadESteitieh, 2026-12-09
