#!/usr/bin/env bash
set -euo pipefail

K_CAP="${1:?K_cap required (16 or 5)}"
LAMBDA_COMPUTE="${2:?lambda_compute required}"
BANK_JSONL="${3:?rollout_bank.jsonl path required}"
BASE_ROLLOUT_JSONL="${4:?base round1_train.jsonl path required}"
OUT_ROOT="${5:?output root directory required}"

CFG="competition/temp_alloc/configs/jev_offline_grpo_k${K_CAP}.yaml"
WORK_DIR="/tmp/jev_cf_k${K_CAP}"
IMG_DIR="/tmp/jev_images"
DS_CACHE="/tmp/dataset_cache"

mkdir -p "${OUT_ROOT}" "${WORK_DIR}" "${IMG_DIR}" "${DS_CACHE}"

# 1. Build full-spectrum counterfactual Offline GRPO dataset with unbiased U-statistic E[SLE(K)]
if [ -f "${OUT_ROOT}/cf_train.jsonl" ]; then
  cp "${OUT_ROOT}/cf_train.jsonl" "${WORK_DIR}/cf_train.jsonl"
else
  python3 -m competition.temp_alloc.moe_routing.jev_pipeline build-counterfactual \
    --rollout-bank "${BANK_JSONL}" \
    --base-rollout-jsonl "${BASE_ROLLOUT_JSONL}" \
    --split orchestrator_train \
    --k-cap "${K_CAP}" \
    --lambda-compute "${LAMBDA_COMPUTE}" \
    --n-boot 128 \
    --seed 42 \
    --download-hf-dataset \
    --dataset-cache-dir "${DS_CACHE}" \
    --image-cache-dir "${IMG_DIR}" \
    --output-jsonl "${WORK_DIR}/cf_train.jsonl"
  cp "${WORK_DIR}/cf_train.jsonl" "${OUT_ROOT}/cf_train.jsonl"
  cp "${WORK_DIR}/cf_train.stats.json" "${OUT_ROOT}/cf_train.stats.json" 2>/dev/null || true
fi

# 2. Write runtime Halo Offline GRPO YAML (z_norm advantages, kl_beta=0.02, 3 epochs, save every epoch)
python3 - "${CFG}" "${WORK_DIR}/cf_cfg.yaml" "${WORK_DIR}/cf_train.jsonl" "${WORK_DIR}/cf_run" <<'PYEOF'
import sys, yaml
base_cfg, out_cfg, ds_path, out_dir = sys.argv[1:]
with open(base_cfg) as f:
    cfg = yaml.safe_load(f)
cfg["dataset"] = [ds_path]
cfg["output_dir"] = out_dir
cfg["advantage_method"] = "z_norm"
cfg["kl_beta"] = 0.02
cfg["learning_rate"] = 1.0e-4
cfg["num_train_epochs"] = 3.0
cfg["gradient_accumulation_steps"] = 16
cfg["save_strategy"] = "epoch"
cfg["save_total_limit"] = 3
with open(out_cfg, "w") as f:
    yaml.safe_dump(cfg, f, sort_keys=False)
PYEOF

# 3. Stock White Circle Halo VLM Offline GRPO training
if [ ! -d "${OUT_ROOT}/ckpts/epoch3" ]; then
  rm -rf "${WORK_DIR}/cf_run"
  torchrun --nproc_per_node=1 scripts/training/grpo/offline.py "${WORK_DIR}/cf_cfg.yaml"
  mkdir -p "${OUT_ROOT}/ckpts"
  python3 - "${WORK_DIR}/cf_run" "${OUT_ROOT}/ckpts" <<'PYEOF'
import pathlib, re, shutil, sys
run_dir = pathlib.Path(sys.argv[1])
dst_root = pathlib.Path(sys.argv[2])
ckpts = sorted(
    [p for p in run_dir.glob("checkpoint-*") if (p / "adapter_config.json").is_file()],
    key=lambda p: int(re.search(r"(\d+)$", p.name).group(1)),
)
for i, ck in enumerate(ckpts, start=1):
    dst = dst_root / f"epoch{i}"
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(ck, dst)
    print(f"Saved {ck.name} -> {dst}")
if (run_dir / "trainer_state.json").is_file():
    shutil.copy2(run_dir / "trainer_state.json", dst_root.parent / "trainer_state.json")
elif ckpts and (ckpts[-1] / "trainer_state.json").is_file():
    shutil.copy2(ckpts[-1] / "trainer_state.json", dst_root.parent / "trainer_state.json")
PYEOF
fi

# 4. Evaluate all 3 epoch checkpoints (selection strictly by orchestrator_dev_val; 3-seed held-out logged)
for EP in epoch1 epoch2 epoch3; do
  CKPT_DIR="${OUT_ROOT}/ckpts/${EP}"
  EVAL_DIR="${OUT_ROOT}/eval_${EP}"
  if [ -f "${CKPT_DIR}/adapter_config.json" ] && [ ! -f "${EVAL_DIR}/cf_${EP}_jev_k${K_CAP}_eval_summary.json" ]; then
    python3 -m competition.temp_alloc.moe_routing.jev_pipeline eval \
      --label "cf_${EP}_jev_k${K_CAP}" \
      --adapter-path "${CKPT_DIR}" \
      --rollout-bank "${BANK_JSONL}" \
      --k-cap "${K_CAP}" \
      --lambda-compute "${LAMBDA_COMPUTE}" \
      --download-hf-dataset \
      --dataset-cache-dir "${DS_CACHE}" \
      --image-cache-dir "${IMG_DIR}" \
      --output-dir "${EVAL_DIR}"
  fi
done

echo "=== JEV COUNTERFACTUAL K_cap=${K_CAP} COMPLETE ==="
