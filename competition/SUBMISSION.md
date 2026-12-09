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
python3 -m competition.temp_alloc.halo_env.eval_controller --dataset confirmatory.jsonl --controller-url http://localhost:8000/v1 --controller-model Qwen/Qwen3-4B-Instruct-2507 --vlm-url http://localhost:8001/v1 --vlm-model Qwen/Qwen3-VL-30B-A3B-Instruct --output-dir /tmp/halo_eval/base --seeds 0 1 2
```

This base-controller example requires the Halo 1.3.0 runtime, prepared `confirmatory.jsonl` with accessible image paths, and running controller/VLM servers at the supplied URLs. For trained evaluation, serve the trained checkpoint or adapter, set `--controller-model` to its served ID, and use a separate output directory. Public data/checkpoint links and a clean-checkout reproduction run remain pending.

## What it builds on

- `Qwen/Qwen3-4B-Instruct-2507`
- `Qwen/Qwen3-VL-30B-A3B-Instruct`
- `google/gemma-4-26B-A4B-it`
- `liuchang666/KubriCount`
- Blender 4.3 (`bpy`)

## Limits

Phase 4 results remain pending. The latest reported job uses an A100 trainer and an H100 hosting both vLLM servers; see [Phase 4 status](RESULTS.md#phase-4-status). The manifest's single-node H100 reproduction configuration still needs validation.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @MohammadESteitieh, 2026-12-09
