# Halo Async-GRPO temperature allocation controller

Built for the White Circle Halo Competition.

This LoRA adapter, `Qwen3-4B-temp-alloc-lora`, post-trains `Qwen/Qwen3-4B-Instruct-2507` with Halo Async-GRPO to assign sequential sampling temperatures over five turns to a frozen `Qwen/Qwen3-VL-30B-A3B-Instruct` estimator. Training and three-seed base versus trained evaluations completed in Vertex AI Spot run `run_20261209_v5_a100_h100`.

## Model and training configuration

- Base policy model: `Qwen/Qwen3-4B-Instruct-2507` in BF16.
- Frozen vision estimator: `Qwen/Qwen3-VL-30B-A3B-Instruct` served at 768x768 pixel budget `589824` via BF16 `vllm 0.32.0`.
- LoRA configuration: `r = 32`, `alpha = 64`, `lora_dropout = 0.05`, target modules `q_proj`, `k_proj`, `v_proj`, and `o_proj`.
- Halo environment: `temperature_allocation` in [environment.py](temp_alloc/halo_env/environment.py), launched via [train_controller.py](temp_alloc/halo_env/train_controller.py) and [async_grpo_temp_controller.yaml](temp_alloc/configs/async_grpo_temp_controller.yaml).
- Completed run settings: `max_turns = 5`, `t_cap = 1.3`, `reward_scale = 0.08`, `loss_type = dapo`, `beta = 0.01`, `num_generations = 4`, `per_device_train_batch_size = 2`, `gradient_accumulation_steps = 4`, `num_train_epochs = 3.0`, `learning_rate = 5.0e-06`, `rollout_temperature = 0.7`, `attn_implementation = sdpa` on 1x NVIDIA A100-SXM4-40GB inside `halo:hopper-1.3.0`, default Trainer seed `42`, synced over TCP NCCL to 1x NVIDIA H100 80GB HBM3 inside `halo:vllm-0.32.0-1.3.0`.
- Training runtime and checksums: 162 steps, 1,404 rollouts, 66,176 generated tokens, and 3,318 seconds or `55.3` minutes. Checkpoint `checkpoint-162` saved `adapter_model.safetensors` at `47,224,912` bytes with SHA-256 `ed2f781fd3fa4c0edfc999f25ee2926cfa981712593682b68cee7964d8e6124d` and 144 of 144 non-zero `lora_B` tensors. Compact archive `adapter_only.tar.gz` is `39,343,448` bytes with SHA-256 `9a5a06252d4ea4f551f80e82eabcf6923e2469e4e6a3ce020dc184fb00ac7ee2`, staged on GCS pending Hugging Face upload approval.

## Evaluation results

All splits ran across seeds `0`, `1`, and `2` with greedy controller decoding at `T = 0.0` on H100 BF16. Full paired statistics and log checks live in [RESULTS.md](RESULTS.md) and [phase4_audit_summary.json](results/phase4/phase4_audit_summary.json).

| Split | Episodes | Arm | Mean SLE | RMSE log10 | MAE beans | Valid VLM rate | Fallback rate |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `confirmatory` | 300 | Base `Qwen/Qwen3-4B-Instruct-2507` | 0.174824 | 0.4181 | 79.23 | 100.0% | 0.0% |
| `confirmatory` | 300 | Trained LoRA `Qwen3-4B-temp-alloc-lora` | 0.172598 | 0.4154 | 78.83 | 100.0% | 0.0% |
| `ood_transfer` | 120 | Base `Qwen/Qwen3-4B-Instruct-2507` | 0.118606 | 0.3444 | 68.09 | 100.0% | 0.0% |
| `ood_transfer` | 120 | Trained LoRA `Qwen3-4B-temp-alloc-lora` | 0.117513 | 0.3428 | 67.84 | 100.0% | 0.0% |
| `kubricount_transfer` (confounded) | 150 | Base `Qwen/Qwen3-4B-Instruct-2507` | 0.367813 | 0.6065 | 54.18 | 4.4% | 98.0% |
| `kubricount_transfer` (confounded) | 150 | Trained LoRA `Qwen3-4B-temp-alloc-lora` | 0.367555 | 0.6063 | 54.15 | 4.4% | 98.0% |

On confirmatory across `N = 100` scenes, the trained adapter changed schedules on 51 of 300 episodes and lowered mean SLE by `-0.002226`, with 95% BCa `[-0.005148, -0.000330]`, Wilcoxon `p = 0.2665`, and permutation `p = 0.0630`. On OOD transfer across `N = 40` scenes, mean SLE shifted by `-0.001093`, with 95% BCa `[-0.006309, +0.010269]` and permutation `p = 0.8435`.

## How to reproduce evaluation

This base-controller command requires prepared `confirmatory.jsonl` with accessible image paths and both vLLM servers running inside the Halo 1.3.0 runtime. On 1x NVIDIA H100 80GB hosting both servers, confirmatory evaluation took `1.23` minutes for base and `0.95` minutes for the trained LoRA adapter.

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

For trained evaluation, serve the LoRA adapter with `--enable-lora --lora-modules Qwen3-4B-temp-alloc-lora=/path/to/adapter_dir`, set `--controller-model Qwen3-4B-temp-alloc-lora`, and write to a separate output directory outside the repository. Public Hugging Face checkpoint and dataset links and a clean-checkout single-node H100 reproduction run remain pending publication approval. See [run_phase4_halo.py](temp_alloc/compute/run_phase4_halo.py) for full launch commands.

## Limitations

- Scalar temperature selection cannot remove the `b_hat = -0.42150` log10 undercounting bias of direct-integer `Qwen/Qwen3-VL-30B-A3B-Instruct` on dense jars, which accounts for `94.9%` of MSE at `T = 0.0`. The trained controller at `0.172598` still trails Phase 3 static `5_greedy` at `0.171229` and `opt_5d` at `0.167864`.
- `TemperatureAllocationEnvironment` hardcodes a jelly-bean jar prompt for all VLM calls, so `Qwen/Qwen3-VL-30B-A3B-Instruct` answered `"0"` on 713 of 750 KubriCount turns and fell back to the jar prior on `98.0%` of KubriCount episodes on both arms.
- Training ran on a 2-pool Vertex AI Spot topology with 1x A100 trainer using `sdpa` and 1x H100 dual-vLLM server rather than a single multi-GPU H100 node using `flash_attention_2`.
