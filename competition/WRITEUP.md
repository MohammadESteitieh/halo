# Adaptive temperature allocation controller for VLM counting

Team lead: @MohammadESteitieh

## What we did and why

Vision-language models show high variance and count bias on dense 3D objects when queried at arbitrary sampling temperatures. We built a 330-scene Blender 4.3 jar benchmark and paired it with 50 KubriCount scenes to separate true temperature-allocation effects from sampling noise, then wrapped the task in a Halo `AsyncEnvironmentBase` controller on `Qwen/Qwen3-4B-Instruct-2507` querying frozen `Qwen/Qwen3-VL-30B-A3B-Instruct`.

## Method

1. **Benchmark construction**: Six procedural jar geometries with analytical signed-distance containment across `preflight`, `dev_pilot`, `dev_val`, `confirmatory`, `ood_transfer`, and `halo_train` splits, plus 50 `kubricount_transfer` scenes. Images are stripped 768x768 RGB PNGs verified with [verify_dataset.py](temp_alloc/renderer/verify_dataset.py).
2. **Phase 3 empirical sweeps**: Seven BF16 stages on NVIDIA H100 80GB totaling 15,940 real calls across `Qwen/Qwen3-VL-30B-A3B-Instruct` and `google/gemma-4-26B-A4B-it`, combining exact 126-multiset pilot replay, fixed-effects hurdle regression, Ridge 5D surrogate optimization, and paired BCa plus Holm-Bonferroni scoring.
3. **Phase 4 Halo Async-GRPO controller**: A 5-turn LoRA controller on `Qwen/Qwen3-4B-Instruct-2507` via [environment.py](temp_alloc/halo_env/environment.py) receives previous temperatures and frozen VLM estimates without seeing the raw image, selecting each next sampling temperature to minimize final geometric-median squared log10 error.

## Results

### Phase 3 BF16 VLM sweeps on H100

- `Qwen/Qwen3-VL-30B-A3B-Instruct` achieved 100.0% valid parsing on all 12,040 3D jar calls and 94.08% across 1,300 KubriCount calls; `google/gemma-4-26B-A4B-it` achieved 100.0% valid parsing on 2,600 transfer calls.
- The hurdle mechanism test was null, with FE omnibus `p = 0.6171` and CV MSE reduction `-0.000024`. Higher temperature monotonically widened dispersion, raising `q90 - q10` from `0.0943` at `T = 0.0` to `0.2764` at `T = 1.3`.
- On 100 confirmatory jars, `opt_5d` `[0.0, 0.0, 0.0142, 0.0314, 0.0597]` achieved mean SLE `0.167864`, beating `5_greedy` at `p_Holm = 0.03738`, `1_greedy` at `p_Holm = 0.01864`, and `dev_selected` at `p_Holm = 0.04547`, while `opt_5d` vs `tuned_1d` was inconclusive at `-0.001423` SLE and `p = 0.6949`.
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

Phase 3 figures live in [pilot_allocations.png](results/phase3/report/pilot_allocations.png), [part2_error_and_occlusion.png](results/phase3/report/part2_error_and_occlusion.png), [confirmatory_forest.png](results/phase3/report/confirmatory_forest.png), and [transfer_benchmarks.png](results/phase3/report/transfer_benchmarks.png). Complete machine-readable stats live in [RESULTS.md](RESULTS.md) and [results_bundle.json](results/phase3/results_bundle.json).

### Phase 4 Halo Async-GRPO controller

`[PENDING PHASE 4]`: Training and three-seed base vs trained controller results remain pending; see [Phase 4 status](RESULTS.md#phase-4-status).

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

3. Run base-controller evaluation across three seeds with prepared `confirmatory.jsonl`, accessible image paths, and controller/VLM servers already running at the supplied URLs:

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

For trained evaluation, serve the trained checkpoint or adapter, set `--controller-model` to its served ID, and use a separate output directory. Public data/checkpoint links and a clean-checkout reproduction run remain pending.

## Third-party materials

- `Qwen/Qwen3-4B-Instruct-2507`
- `Qwen/Qwen3-VL-30B-A3B-Instruct`
- `google/gemma-4-26B-A4B-it`
- `liuchang666/KubriCount`
- Blender 4.3 `bpy`
- Halo framework in `whitecircle/halo`

## Platforms used

- Google Cloud Compute Engine `a3-highgpu-1g`, 1x NVIDIA H100 80GB Spot in `us-central1`: executed all 7 Phase 3 BF16 vLLM stages totaling 15,940 real calls on `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`.
- Google Cloud Vertex AI Spot, one A100 trainer using `halo:hopper-1.3.0` and one H100 hosting both servers using `halo:vllm-0.32.0-1.3.0`: the reported Phase 4 job is queued. Completed work and compute usage remain unmeasured; see [Phase 4 status](RESULTS.md#phase-4-status).
