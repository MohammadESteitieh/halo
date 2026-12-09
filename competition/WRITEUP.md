# Adaptive temperature allocation controller for VLM counting

Team lead: @MohammadESteitieh

## What we did and why

Vision-language models show high variance and count bias on dense 3D objects when queried at arbitrary sampling temperatures. We built a 330-scene Blender 4.3 jar benchmark paired with 50 KubriCount scenes to separate true temperature-allocation effects from sampling noise. We then wrapped the task in a Halo `AsyncEnvironmentBase` controller on `Qwen/Qwen3-4B-Instruct-2507` querying frozen `Qwen/Qwen3-VL-30B-A3B-Instruct`.

## Method

1. Benchmark construction. Six procedural jar geometries with analytical signed-distance containment cover `preflight`, `dev_pilot`, `dev_val`, `confirmatory`, `ood_transfer`, and `halo_train`, alongside 50 `kubricount_transfer` scenes. Every image is a metadata-stripped 768x768 RGB PNG verified with [verify_dataset.py](temp_alloc/renderer/verify_dataset.py).
2. Phase 3 empirical sweeps. Seven BF16 stages on NVIDIA H100 80GB totaled 15,940 real calls across `Qwen/Qwen3-VL-30B-A3B-Instruct` and `google/gemma-4-26B-A4B-it`. The analysis combined exact 126-multiset pilot replay, fixed-effects hurdle regression, Ridge 5D surrogate optimization, and paired BCa plus Holm-Bonferroni scoring.
3. Phase 4 Halo Async-GRPO controller. A 5-turn LoRA controller on `Qwen/Qwen3-4B-Instruct-2507` in [environment.py](temp_alloc/halo_env/environment.py) reads previous temperatures and frozen VLM guesses without seeing the raw image. At each turn, it outputs the next temperature in `[0.0, 1.3]` to minimize final geometric-median squared log10 error.

## Results

### Phase 3 BF16 VLM sweeps on H100

- `Qwen/Qwen3-VL-30B-A3B-Instruct` achieved 100.0% valid parsing on all 12,040 3D jar calls and 94.08% across 1,300 KubriCount calls, and `google/gemma-4-26B-A4B-it` achieved 100.0% valid parsing on 2,600 transfer calls.
- The hurdle mechanism test was null, with fixed-effects omnibus `p = 0.6171` and cross-validated MSE reduction `-0.000024`. Higher temperature monotonically widened dispersion and raised `q90 - q10` from `0.0943` at `T = 0.0` to `0.2764` at `T = 1.3`.
- On 100 confirmatory jars, `opt_5d` `[0.0, 0.0, 0.0142, 0.0314, 0.0597]` reached mean SLE `0.167864`, beating `5_greedy` at `p_Holm = 0.03738`, `1_greedy` at `p_Holm = 0.01864`, and `dev_selected` at `p_Holm = 0.04547`. The primary contrast `opt_5d` versus `tuned_1d` was inconclusive at `-0.001423` SLE and `p = 0.6949`.
- Scalar log10 shift `b_hat = -0.42150` from `dev_val` cut confirmatory `tuned_1d` SLE from `0.169287` to `0.009713`, OOD transfer SLE from `0.108580` to `0.027514`, and Gemma 4 transfer SLE from `0.106947` to `0.032938`, while degrading KubriCount from `0.065024` to `0.142094`.

| Contrast | N | Mean diff SLE | 95% BCa CI | Holm p | Verdict |
| --- | ---: | ---: | --- | ---: | --- |
| `5D vs 1D` Primary | 100 | -0.001423 | `[-0.007621, +0.000755]` | N/A | `inconclusive` |
| `5D vs Bias-Corrected 1D` | 100 | +0.158151 | `[+0.142259, +0.174256]` | 3.471e-17 | `inferior` |
| `Bias-Corrected 1D vs Tuned 1D` | 100 | -0.159574 | `[-0.175725, -0.143691]` | 3.471e-17 | `superior` |
| `5D vs 5-Greedy` | 100 | -0.003365 | `[-0.007575, -0.001379]` | 0.03738 | `superior` |
| `5D vs 1-Greedy` | 100 | -0.004195 | `[-0.008106, -0.001987]` | 0.01864 | `superior` |
| `5D vs Random Mix` | 100 | -0.004324 | `[-0.011695, +0.001897]` | 0.2705 | `inconclusive` |
| `5D vs Dev-Selected` | 100 | -0.002480 | `[-0.005977, -0.000913]` | 0.04547 | `superior` |
| `5D vs Oracle Closest-Guess` | 100 | -0.003183 | `[-0.015975, +0.008167]` | 0.8374 | `inconclusive` |

Phase 3 figures live in [pilot_allocations.png](results/phase3/report/pilot_allocations.png), [part2_error_and_occlusion.png](results/phase3/report/part2_error_and_occlusion.png), [confirmatory_forest.png](results/phase3/report/confirmatory_forest.png), and [transfer_benchmarks.png](results/phase3/report/transfer_benchmarks.png).

### Phase 4 Halo Async-GRPO controller

Halo Async-GRPO trained `Qwen/Qwen3-4B-Instruct-2507` LoRA with `r = 32` and `alpha = 64` for 162 steps and 3 epochs on `halo_train`, totaling 1,404 rollouts in 55.3 minutes. We evaluated base versus trained controllers across seeds `0`, `1`, and `2` on all three splits. Both `adapter_model.safetensors`, which holds 144 of 144 non-zero `lora_B` tensors, and `policy_vllm_eval.log`, which logged adapter loading, Triton `_lora_shrink_kernel` JIT, and 2,850 HTTP 200 completions, verified that trained evaluation served the trained adapter.

| Split | Episodes | Base SLE | Trained SLE | Scene-paired diff | 95% BCa CI | Permutation p | Valid VLM | Fallback |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| `confirmatory` | 300 | 0.174824 | 0.172598 | -0.002226 | `[-0.005148, -0.000330]` | 0.0630 | 100.0% | 0.0% |
| `ood_transfer` | 120 | 0.118606 | 0.117513 | -0.001093 | `[-0.006309, +0.010269]` | 0.8435 | 100.0% | 0.0% |
| `kubricount_transfer` (confounded) | 150 | 0.367813 | 0.367555 | -0.000257 | `[-0.001544, +0.000000]` | 1.0000 | 4.4% | 98.0% |

Base `Qwen/Qwen3-4B-Instruct-2507` emitted a fixed ascending ramp `(0.1, 0.3, 0.6, 0.9, 1.3)` on 297 of 300 confirmatory episodes at mean `T = 0.6402`. After Async-GRPO training, 51 of 300 confirmatory episodes switched to lower-temperature schedules with mean `T = 0.524`. Those 51 episodes lowered SLE by `-0.013864` at Wilcoxon `p = 0.0319` and drove the overall `-0.002226` gain from `0.174824` to `0.172598`. Across all 100 confirmatory scenes, the trained controller still trailed Phase 3 static `5_greedy` at `0.171229`, diff `+0.001369` and permutation `p = 0.6653`, and `opt_5d` at `0.167864`, diff `+0.004734` and permutation `p = 0.1181`. Global undercounting bias accounts for `94.9%` of direct-integer VLM MSE at `T = 0.0`, which left `reward/within_group_std = 0.0289` and `28.1%` degenerate groups and capped scalar temperature-control gains.

KubriCount Phase 4 evaluation is confounded by a prompt mismatch. `TemperatureAllocationEnvironment` sends the hardcoded jelly-bean jar prompt rather than per-scene KubriCount prompts, so `Qwen/Qwen3-VL-30B-A3B-Instruct` answered `"0"` on 713 of 750 turns and triggered the jar fallback `89.3868` on 147 of 150 episodes on both arms. Phase 4 training and evaluation plots live in [halo_controller.png](results/phase4/halo_controller.png), and machine-readable audit stats live in [RESULTS.md](RESULTS.md) and [phase4_audit_summary.json](results/phase4/phase4_audit_summary.json).

### Exploratory post-hoc volumetric CoT probe

In a separate post-hoc diagnostic on `dev_pilot` totaling 1,200 H100 calls in [cot_analysis_summary.json](results/cot_probe/cot_analysis_summary.json), volumetric chain-of-thought prompting cut `Qwen/Qwen3-VL-30B-A3B-Instruct` global `Bias^2` share from `94.94%` to `29.34%`. Best 5-call SLE dropped by `86.5%` versus Phase 3 `5_greedy`, from `0.171091` to `0.023037`. Even after breaking the undercounting anchor, homogeneous `5 x T = 0.7` at `0.023037` beat the best heterogeneous 5D mix `[0.3, 0.7, 0.7, 0.7, 0.7]` at `0.023899`, `p = 0.2988`, while `T = 1.3` dropped format validity to `35.0%`.

## How to reproduce

1. Verify rendered datasets strictly:

```bash
python3 -m competition.temp_alloc.renderer.verify_dataset \
  --benchmark-dir /path/to/benchmark \
  --kubricount-dir /path/to/kubricount_transfer
```

2. Run Phase 3 sweeps and statistical analysis:

```bash
python3 -m competition.temp_alloc.compute.run_phase3_pipeline \
  --benchmark-manifest /path/to/benchmark/private_scene_manifest.jsonl \
  --kubricount-manifest /path/to/kubricount_transfer/private_scene_manifest.jsonl \
  --output-dir /tmp/phase3_outputs
```

3. Run base-controller evaluation across three seeds with prepared `confirmatory.jsonl`, accessible image paths, and controller and VLM servers running at the supplied URLs:

```bash
python3 -m competition.temp_alloc.halo_env.eval_controller \
  --dataset confirmatory.jsonl \
  --controller-url http://localhost:8000/v1 \
  --controller-model Qwen/Qwen3-4B-Instruct-2507 \
  --vlm-url http://localhost:8001/v1 \
  --vlm-model Qwen/Qwen3-VL-30B-A3B-Instruct \
  --output-dir /tmp/halo_eval/base \
  --seeds 0 1 2
```

For trained evaluation, serve `Qwen3-4B-temp-alloc-lora`, pass `--controller-model Qwen3-4B-temp-alloc-lora`, and write to a separate output directory outside the repository. Public Hugging Face data and checkpoint URLs and a clean-checkout single-node H100 reproduction run remain pending publication approval.

## Third-party materials

- `Qwen/Qwen3-4B-Instruct-2507`
- `Qwen/Qwen3-VL-30B-A3B-Instruct`
- `google/gemma-4-26B-A4B-it`
- `liuchang666/KubriCount`
- Blender 4.3 `bpy`
- Halo framework in `whitecircle/halo`

## Platforms used

- Google Cloud Compute Engine `a3-highgpu-1g`, 1x NVIDIA H100 80GB Spot in `us-central1`: executed all 7 Phase 3 BF16 vLLM stages totaling 15,940 calls and the 1,200-call post-hoc CoT probe on `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`.
- Google Cloud Vertex AI Spot job `7047944515583213568` under run ID `run_20261209_v5_a100_h100`: 1x NVIDIA A100-SXM4-40GB trainer on `a2-highgpu-1g` with `halo:hopper-1.3.0` and `sdpa` paired with 1x NVIDIA H100 80GB dual-vLLM server on `a3-highgpu-1g` with `halo:vllm-0.32.0-1.3.0` ran 162 Async-GRPO steps in `55.3` minutes plus three-seed base evaluation in `2.63` minutes and trained evaluation in `2.42` minutes across all three splits.
