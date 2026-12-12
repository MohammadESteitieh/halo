# Halo Async-GRPO counting orchestrator adapter

Built for the White Circle Halo Competition.

This LoRA adapter, `Qwen3-4B-orchestrator-ckpt80-lora`, post-trains `Qwen/Qwen3-4B-Instruct-2507` with Halo Async-GRPO to orchestrate five visual counting tools, per-turn sampling temperatures, stopping steps, and generative final counts over frozen `Qwen/Qwen3-VL-30B-A3B-Instruct`. We also report the final `step-432` comparison checkpoint and clean Stage 0 results for the Phase 4 `Qwen3-4B-temp-alloc-lora` adapter.

## Model and training configuration

- Base policy model: `Qwen/Qwen3-4B-Instruct-2507` in BF16.
- Frozen vision estimator: `Qwen/Qwen3-VL-30B-A3B-Instruct` served at 768x768 with `589824` pixels via BF16 `vllm 0.32.0`.
- LoRA configuration: `r = 32`, `alpha = 64`, `lora_dropout = 0.05`, and target modules `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, and `down_proj`.
- Halo environment: `counting_orchestrator` in [orchestrator_env.py](temp_alloc/halo_env/orchestrator_env.py), launched via [train_orchestrator.py](temp_alloc/halo_env/train_orchestrator.py) and [async_grpo_orchestrator.yaml](temp_alloc/configs/async_grpo_orchestrator.yaml).
- Training settings: `max_vlm_calls = 5`, `max_turns = 6`, `t_cap = 0.8`, `reward_scale = 0.025`, `call_penalty = 0.025`, `cot_min_p = 0.05`, `loss_type = dapo`, `scale_rewards = group`, `scale_rewards_std_floor = 0.05`, `balance_token_mass = true`, `beta = 0.0`, `vllm_importance_sampling_correction = true` (`isr_geo_band_min = 0.8`, `isr_geo_band_max = 1.25`, `isr_veto_min = 1.0e-4`, `isr_opsm_delta = 0.2`), `learning_rate = 1.5e-05` with cosine schedule and 5 warmup steps, `num_generations = 8`, `num_iterations = 2`, `epsilon = 0.2`, `epsilon_high = 0.28`, `per_device_train_batch_size = 1`, `gradient_accumulation_steps = 8`, and seed `42`. Training used 240 balanced scenes, 120 `halo_train` plus 120 `kubri_train` with `zero_overlap = true` across 520 scenes, on 1x NVIDIA A100-SXM4-40GB with `sdpa` synced over TCP NCCL to 1x NVIDIA H100 80GB HBM3.
- Runtime and checksums: full training completed 432 steps, 1,872 rollouts, and 208,346 generated tokens in `332.7` minutes with zero skipped updates in Vertex AI Spot job `8902468787920437248`. Flagship `checkpoint-80` was selected strictly on peak internal train-val reward `0.697862`, `eval_sle = 0.030801`, and `eval_entropy = 0.006377`. Its `adapter_model.safetensors` is `132,188,392` bytes with SHA-256 `e6d721da620512efd76a2ba5ec54df2451872d701c800d89c01b0e2988ed27ff` and `252/252` non-zero `lora_B` tensors spanning L2 `0.017755` to `0.076354`, mean `0.041292`. Archive `checkpoint-80_adapter.tar.gz` is `104,060,729` bytes. Final `step-432` archive `adapter_only.tar.gz` is `106,073,820` bytes with `252/252` non-zero `lora_B` tensors spanning L2 `0.026047` to `0.098075`, mean `0.055507`, and `adapter_model.safetensors` SHA-256 `87941b5e14befbb4ec72c610577d6e71f3303c09f6ff69303dd5bec87dec3e11`. Both adapters are published at `https://huggingface.co/Riseify/qwen3-4b-counting-orchestrator-lora` (`checkpoint-80` at repo root, `step-432` under `checkpoints/step-432/`).

## Evaluation results

All splits ran across seeds `0`, `1`, and `2` with greedy controller decoding at `T = 0.0` on H100 BF16 with zero HTTP non-200 errors across `26,992` logged requests. Full 11-arm tables and paired contrasts live in [RESULTS.md](RESULTS.md), [phase5/report.md](results/phase5/report.md), and [phase5/phase5_audit_summary.json](results/phase5/phase5_audit_summary.json).

| Split | Episodes | Arm | Mean SLE | Med SLE | MAE | Calls | VLM tokens | Fallback |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `confirmatory` | 300 | Base `Qwen/Qwen3-4B-Instruct-2507` | 0.039502 | 0.059412 | 48.67 | 4.00 | 341.8 | 0.0% |
| `confirmatory` | 300 | `Qwen3-4B-orchestrator-ckpt80-lora` | 0.037355 | 0.061746 | 47.54 | 4.00 | 343.1 | 0.0% |
| `confirmatory` | 300 | `step-432` final | 0.036840 | 0.061384 | 47.18 | 4.00 | 342.6 | 0.0% |
| `ood_transfer` | 120 | Base `Qwen/Qwen3-4B-Instruct-2507` | 0.036077 | 0.050175 | 44.10 | 4.00 | 341.1 | 0.0% |
| `ood_transfer` | 120 | `Qwen3-4B-orchestrator-ckpt80-lora` | 0.027326 | 0.048227 | 41.19 | 4.00 | 341.6 | 0.0% |
| `ood_transfer` | 120 | `step-432` final | 0.023134 | 0.043800 | 38.21 | 4.00 | 340.0 | 0.0% |
| `kubricount_transfer` | 150 | Base `Qwen/Qwen3-4B-Instruct-2507` | 0.037318 | 0.036761 | 7.62 | 4.01 | 286.9 | 0.0% |
| `kubricount_transfer` | 150 | `Qwen3-4B-orchestrator-ckpt80-lora` | 0.032739 | 0.033215 | 6.73 | 4.35 | 328.0 | 0.0% |
| `kubricount_transfer` | 150 | `step-432` final | 0.046226 | 0.033352 | 15.83 | 4.00 | 310.3 | 0.0% |

Compared with `base_controller`, `checkpoint-80` moved SLE by `-0.002147` or `-5.44%` at Wilcoxon `p = 0.6108` on `confirmatory`, by `-0.008751` or `-24.26%` with 95% BCa `[-0.032308, -0.000465]` on `ood_transfer`, and by `-0.004579` or `-12.27%` with 95% BCa `[-0.017594, -0.000471]` on `kubricount_transfer`. It ranked first of 11 arms on KubriCount and beat `5x_vol_cot_t07` on all three splits with `20.0%` to `33.5%` fewer VLM completion tokens. On clean Stage 0 Phase 4 KubriCount with `target_description` fixed, Phase 4 `Qwen3-4B-temp-alloc-lora` scored `0.064531` versus `0.063838` base and `0.068697` `5_greedy`. On general capability regression checks (`7,377` greedy runs in job `586730405655216128`, [general_regression_summary.json](results/phase5/general_regression_summary.json)), `checkpoint-80` scored `70.96%` versus `71.05%` base on stratified MMLU (`1,140` items, McNemar `p = 1.0000`) and `91.89%` versus `92.80%` base on full GSM8K (`1,319` items, `-0.91 pp`, `p = 0.0227`, with `14/18` losses at `max_tokens = 768` and `95.94%` versus `96.02%` on `1,257` non-truncated items).

## How to reproduce evaluation

This base-controller command requires prepared `confirmatory.jsonl` with accessible image paths and both vLLM servers running inside Halo 1.3.0. On 1x NVIDIA H100 80GB hosting both servers, `checkpoint-80` confirmatory evaluation took `7.3` minutes, and all three splits finished in `14.3` minutes.

```bash
python3 -m competition.temp_alloc.halo_env.eval_orchestrator \
  --mode eval \
  --dataset confirmatory.jsonl \
  --controller-url http://localhost:8000/v1 \
  --controller-model Qwen/Qwen3-4B-Instruct-2507 \
  --vlm-url http://localhost:8001/v1 \
  --vlm-model Qwen/Qwen3-VL-30B-A3B-Instruct \
  --output-dir /tmp/halo_eval/base \
  --seeds 0 1 2
```

For trained evaluation, serve the adapter with `--enable-lora --lora-modules Qwen3-4B-orchestrator-ckpt80-lora=/path/to/adapter_dir`, pass `--controller-model Qwen3-4B-orchestrator-ckpt80-lora`, and write to a separate directory outside the repository. Clean-checkout single-node 1x H100 reproduction passed in Vertex AI job `586730405655216128` (`14.5` minutes eval, `20.3` minutes with startup, base `0.042572`, `checkpoint-80` `0.037035`, zero repo writes, [clean_repro_verification.json](results/phase5/clean_repro_verification.json)). The published adapter lives at `https://huggingface.co/Riseify/qwen3-4b-counting-orchestrator-lora`, the 520-scene dataset at `https://huggingface.co/datasets/Riseify/halo-counting-orchestrator-520`, and the interactive writeup at `https://huggingface.co/spaces/Riseify/halo-counting-orchestrator-writeup`.

## Limitations

- Confirmatory `checkpoint-80` gain over `base_controller` is `-0.002147` at Wilcoxon `p = 0.6108`, within scene-level noise. Both Phase 5 checkpoints trail domain-keyed `train_scalar_debiased_5x_vol` at `0.012041` on in-distribution jars because `63.9%` of `checkpoint-80` confirmatory MSE remains residual jar undercounting bias.
- Neither RL checkpoint learned early stopping below 4 calls on jars because marginal accuracy reward exceeded `call_penalty = -0.025` per call.
- Continuing RL past step 80 to `step-432` collapsed policy entropy `8.7x`, from `0.006377` to `0.000736`, and spilled jar upward debiasing onto KubriCount, shifting SLE from `0.032739` to `0.046226` at Wilcoxon `p = 0.01134`. Early stopping on train-val reward is required to preserve cross-domain transfer.
- Training ran on a 2-pool Vertex AI Spot topology pairing 1x A100 trainer with `sdpa` against 1x H100 dual-vLLM server rather than a single multi-GPU H100 node using `flash_attention_2`.
