# Submission

## Track

- Track: `ft-hf`
- Model: `Qwen/Qwen3-VL-4B-Instruct` visual decision model over `Qwen/Qwen3-VL-30B-A3B-Instruct` sparse MoE estimator
- Category: N/A
- Reference row: N/A
- Best-use tracks: `modal`
- Team lead: @MohammadESteitieh
- Branch of the public fork that holds the final code: `exp/moe-routing-crowd`
- Published Hugging Face links: [LoRA adapter](https://huggingface.co/MESteitieh/qwen3-vl-4b-jev-moe-router-lora), [rollout bank and GRPO dataset](https://huggingface.co/datasets/MESteitieh/halo-moe-jev-rollout-bank), [520-task image benchmark](https://huggingface.co/datasets/Riseify/halo-counting-orchestrator-520), and [static Space writeup](https://huggingface.co/spaces/MESteitieh/halo-moe-jev-writeup)

## What changed and why

We built a persistent MoE router-perturbation inference mechanism and a White Circle Halo offline GRPO visual decision model under [competition/temp_alloc/moe_routing/](temp_alloc/moe_routing/) for 2D and 3D visual counting tasks (`520` disjoint images: `330` Blender 4.3 3D glass jars and `190` KubriCount 2D object piles, audited for zero overlap and zero perceptual near-duplicates). Keeping decoding greedy (`T = 0`) and adding a fixed per-pass Gaussian bias (`sigma = 0.30`) in selection-only mode onto the router logits of `Qwen/Qwen3-VL-30B-A3B-Instruct` elicits internal crowd diversity from a single MoE model. We then post-trained a 4B visual decision model (`Qwen/Qwen3-VL-4B-Instruct` LoRA, `r = 32`, `alpha = 64`) using stock White Circle Halo `OfflineGRPOTrainer` (`scripts/training/grpo/offline.py`, vision-language mode, `dapo` loss, `z_norm` advantages) over full-spectrum counterfactual action groups to allocate crowd size `K` up front from the image and prompt.

## Result

On the 50-task validation pilot (`Modal`, 8x H100, `2.71 H100-hrs`, `2,300` calls), selection-only `5x Routed` (`sigma = 0.30`) achieved `0.02035` SLE (`100%` valid), cutting error by `-18.8%` vs. `5x Temp` (`0.02507`, `p = 0.019`) and `-33.8%` vs. `1x Greedy` (`0.03076`), while perturbing softmax weights (`full-logit` at `sigma = 0.50`) degraded SLE by `+23.7%` (`0.03225`).

Across all **190 held-out tasks** (`100` in-domain 3D jars, `40` unseen-geometry OOD 3D jars, `50` 2D objects; `9,360` H200 BF16 calls across the full 480-task bank, `14.1 H200-hrs`), Part 1 `5x MoE Routed` cut SLE from `0.03607` (`5x Temp`) to `0.02915` (`-19.2%`, `p < 0.001`), and `16x MoE Routed` reached `0.02637` (`-26.9%` vs. `5x Temp`, `-32.7%` vs. `1x Greedy` `0.03916`, both `p < 0.001`). On the 40 unseen OOD jars, `5x Temp` worsened error by `+49.7%` over greedy (`0.03925` vs. `0.02621`), whereas `16x MoE Routed` cut error to `0.02019` (`-48.6%` vs. `5x Temp`, `p < 0.001`).

For Part 2 (Halo offline GRPO, `7.1 H200-hrs` across runs and 3-seed evals, checkpoints selected strictly on `orchestrator_dev_val`), `K_cap = 16` Epoch 2 improved validation SLE from `0.02119` to `0.01993` (`-5.9%`, beating fixed `5x Routed`) and `K_cap = 5` Epoch 1 improved validation SLE from `0.02177` to `0.02074` (`-4.7%`). Across all 190 held-out tasks (3 seeds = 570 episodes, `100%` valid JSON), GRPO `K_cap = 16` reached `0.02893` SLE (`32.77` MAE, `6.29` avg calls; `-19.8%` vs. `5x Temp`, `p = 0.005`; `-26.1%` vs. `1x Greedy`, `p < 0.001`; `61%` fewer passes than `16x Routed`) and cut combined 140-task 3D jar SLE by `-5.7%` over the zero-shot base 4B model (`0.02774` to `0.02616`; `-6.9%` on 100 in-domain jars, `0.03007` to `0.02801`). GRPO `K_cap = 5` reached `0.03067` SLE (`33.60` MAE) at `2.97` avg calls (`-15.0%` vs. `5x Temp`, `p = 0.030`, with `41%` less compute; `-4.8%` on 140 3D jars and `-8.3%` on OOD jars over base). Both GRPO models allocated roughly 2x more passes to hard 3D jars (`7.02` to `7.40` calls in `K<=16`) than to easier 2D tasks (`3.96` calls, `24%` single-pass).

## How to reproduce

```bash
python3 -m competition.temp_alloc.moe_routing.jev_pipeline eval \
  --label halo_grpo_jev_k16 \
  --model Qwen/Qwen3-VL-4B-Instruct \
  --adapter-path MESteitieh/qwen3-vl-4b-jev-moe-router-lora \
  --rollout-bank MESteitieh/halo-moe-jev-rollout-bank \
  --k-cap 16 --lambda-compute 0.0015 --seeds 0,1,2 \
  --download-hf-dataset --output-dir /tmp/halo_eval/jev_k16
```

Run inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` on 1 GPU (`~5.5 min` on H200). Omit `--adapter-path` to score the zero-shot base decision model, or pass `--adapter-path MESteitieh/qwen3-vl-4b-jev-moe-router-lora` with `--k-cap 5 --lambda-compute 0.0005` and subfolder `k5` for the budget-matched ablation.

## What it builds on

- `Qwen/Qwen3-VL-30B-A3B-Instruct`
- `Qwen/Qwen3-VL-4B-Instruct`
- `Qwen/Qwen3-4B-Instruct-2507`
- `liuchang666/KubriCount`
- Blender `4.3.0` (`bpy`)
- White Circle Halo `1.3.0` (`d18283633f241412d888c2d9a3c3858698be38bd`)

## Limits

Internal MoE crowds reduce variance and moderate bias (3D jar MAE `48.22` to `42.02`), but cannot remove systematic undercounting under complete physical occlusion. On the 190 held-out tasks overall, the zero-shot 4B base decision model was already well-calibrated (`0.02896` SLE at `3.58` calls), so while GRPO improved validation (`-5.9%`), 3D jar accuracy (`-5.7%`), and overall MAE (`33.36` to `32.77`), routing `24%` of 2D tasks to `K = 1` slightly raised 2D error (`0.03236` to `0.03666`) and kept the net 190-task SLE gain over base modest (`0.02896` to `0.02893`). The persistent router-bias hook runs on PyTorch/Hugging Face BF16 (`~4.5 s/pass` on H200) rather than paged-attention vLLM. Generalization across other MoE backbones and broad VLM benchmarks remains future work.

## Acknowledgment

- Rules read and accepted by: @MohammadESteitieh, 2026-12-09; @B2707, 2026-12-09; @zaifnatra, 2026-12-11
