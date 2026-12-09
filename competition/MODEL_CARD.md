# Halo Async-GRPO temperature allocation controller

Built for the White Circle Halo Competition.

This draft describes planned LoRA post-training of `Qwen/Qwen3-4B-Instruct-2507` with Halo Async-GRPO to assign sequential sampling temperatures over 5 turns to a frozen `Qwen/Qwen3-VL-30B-A3B-Instruct` estimator. A completed adapter and its evaluation results are pending.

## Model and training configuration

- Base policy model: `Qwen/Qwen3-4B-Instruct-2507` in BF16. The checked-in recipe selects `flash_attention_2`; the reported A100 trainer uses `sdpa`. The completed run's configuration remains to be recorded.
- Frozen vision estimator: `Qwen/Qwen3-VL-30B-A3B-Instruct` served at 768x768 pixel budget `589824`.
- LoRA configuration: `r = 32`, `alpha = 64`, target modules `q_proj`, `k_proj`, `v_proj`, and `o_proj`.
- Halo environment: `temperature_allocation` defined in [environment.py](temp_alloc/halo_env/environment.py) via [train_controller.py](temp_alloc/halo_env/train_controller.py) and [async_grpo_temp_controller.yaml](temp_alloc/configs/async_grpo_temp_controller.yaml).
- Training settings: `max_turns = 5`, `t_cap = 1.3`, `reward_scale = 0.08`, `loss_type = dapo`, `beta = 0.01`, `num_generations = 4`, `per_device_train_batch_size = 2`, `gradient_accumulation_steps = 4`, `num_train_epochs = 3.0`, `learning_rate = 5.0e-06`, `rollout_temperature = 0.7`.

## Evaluation results

Phase 4 training and three-seed evaluation results are pending; see [Phase 4 status](RESULTS.md#phase-4-status). No synthetic or mock scores appear in this table.

| Split | Arm | Mean SLE | RMSE log10 | MAE beans | Valid VLM rate |
| --- | --- | --- | --- | --- | --- |
| `confirmatory` | Base `Qwen/Qwen3-4B-Instruct-2507` | `[PENDING PHASE 4]` | `[PENDING PHASE 4]` | `[PENDING PHASE 4]` | `[PENDING PHASE 4]` |
| `confirmatory` | Trained LoRA `Qwen3-4B-temp-alloc-lora` | `[PENDING PHASE 4]` | `[PENDING PHASE 4]` | `[PENDING PHASE 4]` | `[PENDING PHASE 4]` |
| `ood_transfer` | Base `Qwen/Qwen3-4B-Instruct-2507` | `[PENDING PHASE 4]` | `[PENDING PHASE 4]` | `[PENDING PHASE 4]` | `[PENDING PHASE 4]` |
| `ood_transfer` | Trained LoRA `Qwen3-4B-temp-alloc-lora` | `[PENDING PHASE 4]` | `[PENDING PHASE 4]` | `[PENDING PHASE 4]` | `[PENDING PHASE 4]` |
| `kubricount_transfer` | Base `Qwen/Qwen3-4B-Instruct-2507` | `[PENDING PHASE 4]` | `[PENDING PHASE 4]` | `[PENDING PHASE 4]` | `[PENDING PHASE 4]` |
| `kubricount_transfer` | Trained LoRA `Qwen3-4B-temp-alloc-lora` | `[PENDING PHASE 4]` | `[PENDING PHASE 4]` | `[PENDING PHASE 4]` | `[PENDING PHASE 4]` |

## How to reproduce evaluation

This base-controller example requires prepared `confirmatory.jsonl` with accessible image paths and controller/VLM servers already running at the supplied URLs inside the Halo 1.3.0 setup.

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

For trained evaluation, serve the trained checkpoint or adapter, set `--controller-model` to its served ID, and use a separate output directory. Public data/checkpoint links and a clean-checkout reproduction run remain pending. See [run_phase4_halo.py](temp_alloc/compute/run_phase4_halo.py) for training and server launch commands.

## Limitations

- The trained controller relies on scalar temperature selection over a frozen multimodal estimator; Phase 3 sweeps measured a systematic `b_hat = -0.42150` log10 undercounting bias on `Qwen/Qwen3-VL-30B-A3B-Instruct` across dense jars that a pure temperature controller cannot directly recalibrate without count-level post-processing.
- Training metrics and the final runtime configuration require completed Phase 4 artifacts.
