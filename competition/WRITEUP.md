# RL semantic tool orchestrator and synthesizer for 3D and 2D VLM counting

Team lead: @MohammadESteitieh

## What we did and why

Vision-language models show large bias and variance when queried for direct integer counts of dense 3D objects, and scalar temperature selection cannot erase a 2.64x systematic undercount. We built a 520-scene disjoint benchmark pairing 330 Blender 4.3 3D jars with 190 KubriCount 2D scenes. We progressed from Phase 3 causal temperature sweeps and Phase 4 scalar temperature RL to a Phase 5 Halo Async-GRPO semantic tool orchestrator and generative synthesizer on `Qwen/Qwen3-4B-Instruct-2507` querying frozen `Qwen/Qwen3-VL-30B-A3B-Instruct`.

## Method

1. Benchmark construction. Six procedural 3D jar geometries with analytical signed-distance containment cover `preflight`, `dev_pilot`, `dev_val`, `confirmatory`, `ood_transfer`, and `halo_train`, paired with 190 disjoint KubriCount scenes across 120 `kubri_train`, 20 `kubri_dev_val`, and 50 `kubricount_transfer`. Every image is a metadata-stripped 768x768 RGB PNG verified with [verify_dataset.py](temp_alloc/renderer/verify_dataset.py) and [audit_near_duplicates.py](temp_alloc/analysis/audit_near_duplicates.py). Across all 520 scenes and 45,600 train-versus-held-out pairs, we verified 520 unique SHA-256 hashes, 330 unique Blender seeds, 190 unique KubriCount source scenes, zero PNG metadata chunks, and zero perceptual near-duplicates at full-frame or center-crop RGB cosine `>= 0.99`, with maximum center-crop cosine `0.8159` on 3D jars and `0.6416` on KubriCount in [leakage_and_neardup_audit.json](results/phase5/leakage_and_neardup_audit.json).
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

Full tables and statistical tests live in [RESULTS.md](RESULTS.md), [phase5/report.md](results/phase5/report.md), and [phase5/phase5_audit_summary.json](results/phase5/phase5_audit_summary.json). Reproducible Phase 5 figures generated via [plot_phase5.py](temp_alloc/analysis/plot_phase5.py) live in [phase5_heldout_comparison.png](results/phase5/phase5_heldout_comparison.png), [phase5_training_and_entropy.png](results/phase5/phase5_training_and_entropy.png), and [phase5_mechanism_audit.png](results/phase5/phase5_mechanism_audit.png).

### General capability regression check

We evaluated base `Qwen/Qwen3-4B-Instruct-2507`, `checkpoint-80`, and `step-432` across `2,459` general items (`7,377` greedy `T = 0.0` runs, zero HTTP errors) in Vertex AI job `586730405655216128` via [eval_general_regression.py](temp_alloc/halo_env/eval_general_regression.py) and [general_regression_summary.json](results/phase5/general_regression_summary.json). On stratified MMLU across all 57 subjects (`1,140` items), `checkpoint-80` scored `70.96%` versus `71.05%` base (`-0.09 pp`, McNemar exact `p = 1.0000`, `step-432` `70.70%`). On full GSM8K (`1,319` items, `max_tokens = 768`), `checkpoint-80` scored `91.89%` versus `92.80%` base (`-0.91 pp`, McNemar exact `p = 0.0227`, `step-432` `92.12%`). Fourteen of 18 `checkpoint-80` GSM8K losses hit the `768`-token length cutoff, and accuracy on the `1,257` non-truncated items matched base within `-0.08 pp` (`95.94%` versus `96.02%`).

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

For trained evaluation, serve `checkpoint-80` with `--enable-lora --lora-modules Qwen3-4B-orchestrator-ckpt80-lora=/path/to/adapter_dir`, pass `--controller-model Qwen3-4B-orchestrator-ckpt80-lora`, and write to a separate directory outside the repository. We verified this clean-checkout single-node 1x H100 reproduction end to end in Vertex AI job `586730405655216128` ([clean_repro_verification.json](results/phase5/clean_repro_verification.json)): dual-vLLM startup took `5.5` minutes, dataset preparation took `24` seconds, base 3-seed confirmatory took `7.2` minutes (`0.042572` SLE), and `checkpoint-80` took `7.3` minutes (`0.037035` SLE, `-13.01%`, 95% BCa `[-0.012059, -0.000553]`), totaling `20.3` minutes inside the 30-minute rerun budget with zero edits to the checkout tree. The published adapter lives at `https://huggingface.co/Riseify/qwen3-4b-counting-orchestrator-lora`, the 520-scene dataset at `https://huggingface.co/datasets/Riseify/halo-counting-orchestrator-520`, and the live static Space writeup at `https://huggingface.co/spaces/Riseify/halo-counting-orchestrator-writeup`.

## Third-party materials

- `Qwen/Qwen3-4B-Instruct-2507`, Hugging Face Hub revision `cdbee75f17c01a7cc42f958dc650907174af0554`
- `Qwen/Qwen3-VL-30B-A3B-Instruct`, Hugging Face Hub revision `9c4b90e1e4ba969fd3b5378b57d966d725f1b86c`
- `google/gemma-4-26B-A4B-it`, Hugging Face Hub revision `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`
- `liuchang666/KubriCount`, Hugging Face Hub revision `74c5b85bc3119dadb689c40c485187372a42ece9`, level-1 `train`, `testA`, and `testB` splits
- `openai/gsm8k`, Hugging Face Hub revision `740312add88f781978c0658806c59bc2815b9866`, `main` config, `test` split
- `cais/mmlu`, Hugging Face Hub revision `c30699e8356da336a370243923dbaf21066bb9fe`, `all` config, `test` split
- Blender `4.3.0` (`bpy 4.3.0`, Cycles renderer)
- White Circle Halo `1.3.0` in `whitecircle/halo` at commit `d18283633f241412d888c2d9a3c3858698be38bd`, images `halo:hopper-1.3.0` and `halo:vllm-0.32.0-1.3.0`, `vllm 0.32.0`, `peft 0.22.0`, and Transformers `5.24.1`

## Platforms used

- Google Cloud Compute Engine `a3-highgpu-1g` with 1x NVIDIA H100 80GB Spot in `us-central1` executed all 7 Phase 3 BF16 vLLM stages totaling 15,940 calls and the 1,200-call CoT probe on `halo:vllm-0.32.0-1.3.0`.
- Google Cloud Vertex AI Spot jobs paired 1x NVIDIA A100-SXM4-40GB on `a2-highgpu-1g` with `halo:hopper-1.3.0` and `sdpa` against 1x NVIDIA H100 80GB on `a3-highgpu-1g` with `halo:vllm-0.32.0-1.3.0`. Job `7047944515583213568` ran 162 Phase 4 steps in `55.3` minutes, job `3907422647306158080` ran Stage A and B, job `1579932453164810240` ran Stage C and 418 of 432 steps, job `8902468787920437248` ran 432 Phase 5 steps in `332.7` minutes plus `step-432` and `vol_verify` evals, job `6807819972169957376` ran clean Stage 0 in `2.1` minutes plus `checkpoint-80` 3-split eval in `14.3` minutes, and job `586730405655216128` ran the 7,377-item GSM8K and MMLU general regression audit plus clean-checkout confirmatory reproduction in `29.3` minutes total.
