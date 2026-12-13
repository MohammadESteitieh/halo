#!/usr/bin/env bash
# End-to-end 2-round iterative Halo VLM Offline GRPO pipeline for Jev on 1x H200.
# Usage:
#   bash competition/temp_alloc/moe_routing/run_jev_experiment.sh <k_cap> <lambda_compute> <bank_jsonl> <out_root>
set -euxo pipefail

K_CAP="${1:?k_cap required (16 or 5)}"
LAMBDA_COMPUTE="${2:?lambda_compute required}"
BANK_JSONL="${3:?rollout_bank.jsonl path required}"
OUT_ROOT="${4:?output root directory required}"

CFG="competition/temp_alloc/configs/jev_offline_grpo_k${K_CAP}.yaml"
WORK_DIR="/tmp/jev_work_k${K_CAP}"
IMG_DIR="/tmp/jev_images"
DS_CACHE="/tmp/dataset_cache"

mkdir -p "${OUT_ROOT}" "${WORK_DIR}" "${IMG_DIR}" "${DS_CACHE}"

# Pre-populate resized training images in IMG_DIR so resumed JSONL image paths always exist
python3 - <<PY
from pathlib import Path
from competition.temp_alloc.moe_routing.build_rollout_bank import _ensure_dataset_extracted
from competition.temp_alloc.moe_routing.jev_pipeline import DEFAULT_JEV_IMAGE_SIZE, _prepare_resized_image
from competition.temp_alloc.moe_routing.run_pilot import load_pilot_scenes

ds_root = _ensure_dataset_extracted(
    dataset_dir=None, dataset_archive=None, download_hf_dataset=True, cache_dir=Path("${DS_CACHE}")
)
img_dir = Path("${IMG_DIR}")
for sp in ("orchestrator_train", "orchestrator_dev_val", "confirmatory", "ood_transfer", "kubricount_transfer"):
    for s in load_pilot_scenes(ds_root, sp):
        _prepare_resized_image(s["image_path"], img_dir, s["scene_id"], DEFAULT_JEV_IMAGE_SIZE)
print("Prepared resized Jev images in", img_dir)
PY

make_runtime_cfg() {
  local base_cfg="$1"
  local out_cfg="$2"
  local ds_path="$3"
  local out_dir="$4"
  local epochs="$5"
  local grad_accum="$6"
  python3 - "$base_cfg" "$out_cfg" "$ds_path" "$out_dir" "$epochs" "$grad_accum" <<'PYEOF'
import sys, yaml
base_cfg, out_cfg, ds_path, out_dir, epochs, grad_accum = sys.argv[1:]
with open(base_cfg) as f:
    cfg = yaml.safe_load(f)
cfg["dataset"] = [ds_path]
cfg["output_dir"] = out_dir
cfg["num_train_epochs"] = float(epochs)
cfg["gradient_accumulation_steps"] = int(grad_accum)
with open(out_cfg, "w") as f:
    yaml.safe_dump(cfg, f, sort_keys=False)
PYEOF
}

resolve_adapter_dir() {
  local base_dir="$1"
  if [ -f "${base_dir}/adapter_config.json" ]; then
    echo "${base_dir}"
    return 0
  fi
  python3 -c "
import pathlib, re, sys
root = pathlib.Path(sys.argv[1])
cands = sorted(
    [p for p in root.glob('checkpoint-*') if (p / 'adapter_config.json').is_file()],
    key=lambda p: int(re.search(r'(\d+)$', p.name).group(1)),
)
if not cands:
    raise SystemExit(f'No adapter_config.json found under {root}')
print(cands[-1])
" "${base_dir}"
}

# 0. Evaluate Base Qwen3-VL-4B-Instruct Jev (dev_val + 190 held-out, 3 seeds)
if [ ! -f "${OUT_ROOT}/eval_base/base_jev_k${K_CAP}_eval_summary.json" ]; then
  python3 -m competition.temp_alloc.moe_routing.jev_pipeline eval \
    --label "base_jev_k${K_CAP}" \
    --rollout-bank "${BANK_JSONL}" \
    --k-cap "${K_CAP}" \
    --lambda-compute "${LAMBDA_COMPUTE}" \
    --download-hf-dataset \
    --dataset-cache-dir "${DS_CACHE}" \
    --image-cache-dir "${IMG_DIR}" \
    --output-dir "${OUT_ROOT}/eval_base"
fi

# 1. Round 1: Sample G=8 completions per scene on orchestrator_train (N=240)
if [ -f "${OUT_ROOT}/round1_train.jsonl" ]; then
  cp "${OUT_ROOT}/round1_train.jsonl" "${WORK_DIR}/round1_train.jsonl"
else
  python3 -m competition.temp_alloc.moe_routing.jev_pipeline sample \
    --rollout-bank "${BANK_JSONL}" \
    --split orchestrator_train \
    --k-cap "${K_CAP}" \
    --lambda-compute "${LAMBDA_COMPUTE}" \
    --group-size 8 \
    --temperature 0.95 \
    --seed 42 \
    --download-hf-dataset \
    --dataset-cache-dir "${DS_CACHE}" \
    --image-cache-dir "${IMG_DIR}" \
    --output-jsonl "${WORK_DIR}/round1_train.jsonl"
  cp "${WORK_DIR}/round1_train.jsonl" "${OUT_ROOT}/round1_train.jsonl"
  cp "${WORK_DIR}/round1_train.stats.json" "${OUT_ROOT}/round1_train.stats.json" 2>/dev/null || true
fi

# 2. Round 1: Stock White Circle Halo Offline GRPO (VLM, PEFT LoRA, kl_beta=0.04)
if [ ! -f "${OUT_ROOT}/round1_ckpt/adapter_config.json" ]; then
  rm -rf "${WORK_DIR}/round1_run"
  make_runtime_cfg "${CFG}" "${WORK_DIR}/round1_cfg.yaml" "${WORK_DIR}/round1_train.jsonl" "${WORK_DIR}/round1_run" 2.0 16
  torchrun --nproc_per_node=1 scripts/training/grpo/offline.py "${WORK_DIR}/round1_cfg.yaml"
  ADAPTER_DIR=$(resolve_adapter_dir "${WORK_DIR}/round1_run")
  mkdir -p "${OUT_ROOT}/round1_ckpt"
  cp -r "${ADAPTER_DIR}/"* "${OUT_ROOT}/round1_ckpt/"
  cp "${WORK_DIR}/round1_run/trainer_state.json" "${OUT_ROOT}/round1_trainer_state.json" 2>/dev/null || \
    cp "${ADAPTER_DIR}/trainer_state.json" "${OUT_ROOT}/round1_trainer_state.json" 2>/dev/null || true
fi

# Evaluate Round 1 checkpoint
if [ ! -f "${OUT_ROOT}/eval_round1/grpo_r1_jev_k${K_CAP}_eval_summary.json" ]; then
  python3 -m competition.temp_alloc.moe_routing.jev_pipeline eval \
    --label "grpo_r1_jev_k${K_CAP}" \
    --adapter-path "${OUT_ROOT}/round1_ckpt" \
    --rollout-bank "${BANK_JSONL}" \
    --k-cap "${K_CAP}" \
    --lambda-compute "${LAMBDA_COMPUTE}" \
    --download-hf-dataset \
    --dataset-cache-dir "${DS_CACHE}" \
    --image-cache-dir "${IMG_DIR}" \
    --output-dir "${OUT_ROOT}/eval_round1"
fi

# 3. Round 2: On-policy re-sampling from Round 1 checkpoint (G=8), pooled with Round 1 (G=16)
if [ -f "${OUT_ROOT}/round2_only.jsonl" ]; then
  cp "${OUT_ROOT}/round2_only.jsonl" "${WORK_DIR}/round2_only.jsonl"
else
  python3 -m competition.temp_alloc.moe_routing.jev_pipeline sample \
    --adapter-path "${OUT_ROOT}/round1_ckpt" \
    --rollout-bank "${BANK_JSONL}" \
    --split orchestrator_train \
    --k-cap "${K_CAP}" \
    --lambda-compute "${LAMBDA_COMPUTE}" \
    --group-size 8 \
    --temperature 0.95 \
    --seed 142 \
    --download-hf-dataset \
    --dataset-cache-dir "${DS_CACHE}" \
    --image-cache-dir "${IMG_DIR}" \
    --output-jsonl "${WORK_DIR}/round2_only.jsonl"
  cp "${WORK_DIR}/round2_only.jsonl" "${OUT_ROOT}/round2_only.jsonl"
  cp "${WORK_DIR}/round2_only.stats.json" "${OUT_ROOT}/round2_only.stats.json" 2>/dev/null || true
fi

python3 -m competition.temp_alloc.moe_routing.jev_pipeline merge-grpo \
  --inputs "${WORK_DIR}/round1_train.jsonl" "${WORK_DIR}/round2_only.jsonl" \
  --output-jsonl "${WORK_DIR}/round2_pooled.jsonl"
cp "${WORK_DIR}/round2_pooled.jsonl" "${OUT_ROOT}/round2_pooled.jsonl"

# 4. Round 2: Single clean Halo Offline GRPO PEFT LoRA anchored directly to base Qwen3-VL-4B-Instruct
if [ ! -f "${OUT_ROOT}/round2_ckpt/adapter_config.json" ]; then
  rm -rf "${WORK_DIR}/round2_run"
  make_runtime_cfg "${CFG}" "${WORK_DIR}/round2_cfg.yaml" "${WORK_DIR}/round2_pooled.jsonl" "${WORK_DIR}/round2_run" 2.0 16
  torchrun --nproc_per_node=1 scripts/training/grpo/offline.py "${WORK_DIR}/round2_cfg.yaml"
  ADAPTER_DIR=$(resolve_adapter_dir "${WORK_DIR}/round2_run")
  mkdir -p "${OUT_ROOT}/round2_ckpt"
  cp -r "${ADAPTER_DIR}/"* "${OUT_ROOT}/round2_ckpt/"
  cp "${WORK_DIR}/round2_run/trainer_state.json" "${OUT_ROOT}/round2_trainer_state.json" 2>/dev/null || \
    cp "${ADAPTER_DIR}/trainer_state.json" "${OUT_ROOT}/round2_trainer_state.json" 2>/dev/null || true
fi

# 5. Evaluate Round 2 checkpoint across dev_val + all 190 untouched held-out scenes (3 seeds)
if [ ! -f "${OUT_ROOT}/eval_round2/grpo_r2_jev_k${K_CAP}_eval_summary.json" ]; then
  python3 -m competition.temp_alloc.moe_routing.jev_pipeline eval \
    --label "grpo_r2_jev_k${K_CAP}" \
    --adapter-path "${OUT_ROOT}/round2_ckpt" \
    --rollout-bank "${BANK_JSONL}" \
    --k-cap "${K_CAP}" \
    --lambda-compute "${LAMBDA_COMPUTE}" \
    --download-hf-dataset \
    --dataset-cache-dir "${DS_CACHE}" \
    --image-cache-dir "${IMG_DIR}" \
    --output-dir "${OUT_ROOT}/eval_round2"
fi

echo "=== JEV K_cap=${K_CAP} COMPLETE ==="
