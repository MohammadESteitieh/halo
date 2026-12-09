"""Modal runner for BF16 vLLM jar sweeps and Halo Async-GRPO training."""

from __future__ import annotations

import argparse
import logging
import os
import shlex
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

import modal

logger = logging.getLogger(__name__)

VLLM_HALO_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
HOPPER_HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
DEFAULT_VOLUME_NAME = "halo-temp-alloc-vol"
REPO_ROOT = Path(__file__).resolve().parents[3]

IGNORE_PATTERNS = [
    ".git/**",
    "**/.git/**",
    "**/__pycache__/**",
    "**/*.pyc",
    ".pytest_cache/**",
    ".venv/**",
    "out/**",
    "checkpoints/**",
    "trajectories/**",
    "competition/results/raw/**",
    "**/data/**",
    "**/*.png",
]

vllm_image = (
    modal.Image.from_registry(VLLM_HALO_IMAGE)
    .entrypoint([])
    .pip_install("httpx", "scipy", "scikit-learn", "matplotlib", "pillow", "pydantic", "pyyaml")
    .env(
        {
            "PYTHONPATH": "/workspace",
            "HALO_IN_CONTAINER": "1",
            "VLLM_USE_V2_MODEL_RUNNER": "1",
            "VLLM_SERVER_DEV_MODE": "0",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
        }
    )
    .add_local_dir(str(REPO_ROOT / "competition"), remote_path="/workspace/competition", ignore=IGNORE_PATTERNS)
)

hopper_image = (
    modal.Image.from_registry(HOPPER_HALO_IMAGE)
    .entrypoint([])
    .pip_install("httpx", "scipy", "scikit-learn", "matplotlib", "pillow", "pydantic", "pyyaml")
    .env(
        {
            "PYTHONPATH": "/workspace",
            "HALO_IN_CONTAINER": "1",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
        }
    )
    .add_local_dir(str(REPO_ROOT / "competition"), remote_path="/workspace/competition", ignore=IGNORE_PATTERNS)
)

volume = modal.Volume.from_name(DEFAULT_VOLUME_NAME, create_if_missing=True, version=2)
app = modal.App("halo-temp-alloc")


def build_modal_remote_command(
    stage: str,
    model_id: str,
    manifest: str = "/mnt/halo/benchmark/private_scene_manifest.jsonl",
    output_dir: str = "/mnt/halo/outputs",
    extra_args: list[str] | None = None,
) -> list[str]:
    """Build the command executed inside a Modal GPU container for a sweep stage."""
    cmd = [
        "python3",
        "-m",
        "competition.temp_alloc.serving.vllm_runner",
        "--stage",
        stage,
        "--model",
        model_id,
        "--manifest",
        manifest,
        "--output-dir",
        output_dir,
    ]
    if extra_args:
        cmd.extend(extra_args)
    return cmd


def build_modal_pipeline_command(
    *,
    benchmark_manifest: str = "/mnt/halo/benchmark/private_scene_manifest.jsonl",
    kubricount_manifest: str | None = "/mnt/halo/kubricount_transfer/private_scene_manifest.jsonl",
    output_dir: str = "/mnt/halo/outputs/phase3",
    primary_model: str = "Qwen/Qwen3-VL-30B-A3B-Instruct",
    transfer_model: str = "google/gemma-4-26B-A4B-it",
    resume: bool = True,
    skip_gemma4: bool = False,
    extra_args: list[str] | None = None,
) -> list[str]:
    """Build the command executed inside a Modal GPU container for the full Phase 3 pipeline."""
    cmd = [
        "python3",
        "-m",
        "competition.temp_alloc.compute.run_phase3_pipeline",
        "--benchmark-manifest",
        benchmark_manifest,
        "--output-dir",
        output_dir,
        "--primary-model",
        primary_model,
        "--transfer-model",
        transfer_model,
    ]
    if kubricount_manifest:
        cmd.extend(["--kubricount-manifest", kubricount_manifest])
    if resume:
        cmd.append("--resume")
    if skip_gemma4:
        cmd.append("--skip-gemma4")
    if extra_args:
        cmd.extend(extra_args)
    return cmd


def _ensure_volume_dirs(base: str = "/mnt/halo") -> None:
    for sub in ("hf", "hf/datasets", "tmp", "benchmark", "outputs", "checkpoints"):
        (Path(base) / sub).mkdir(parents=True, exist_ok=True)


@app.function(
    image=vllm_image,
    gpu="H200",
    volumes={"/mnt/halo": volume},
    timeout=4 * 3600,
)
def run_vllm_stage(
    stage: str,
    model_id: str,
    manifest: str = "/mnt/halo/benchmark/private_scene_manifest.jsonl",
    output_dir: str = "/mnt/halo/outputs",
    extra_args: list[str] | None = None,
) -> int:
    """Execute one vLLM serving and inference sweep stage on a single H200 GPU."""
    _ensure_volume_dirs()
    os.chdir("/workspace")
    cmd = build_modal_remote_command(
        stage=stage,
        model_id=model_id,
        manifest=manifest,
        output_dir=output_dir,
        extra_args=extra_args,
    )
    logger.info("Running Modal vLLM stage: %s", shlex.join(cmd))
    proc = subprocess.run(cmd, check=False)
    volume.commit()
    return int(proc.returncode)


@app.function(
    image=vllm_image,
    gpu="H200",
    volumes={"/mnt/halo": volume},
    timeout=8 * 3600,
)
def run_phase3_pipeline(
    benchmark_manifest: str = "/mnt/halo/benchmark/private_scene_manifest.jsonl",
    kubricount_manifest: str | None = "/mnt/halo/kubricount_transfer/private_scene_manifest.jsonl",
    output_dir: str = "/mnt/halo/outputs/phase3",
    primary_model: str = "Qwen/Qwen3-VL-30B-A3B-Instruct",
    transfer_model: str = "google/gemma-4-26B-A4B-it",
    resume: bool = True,
    skip_gemma4: bool = False,
    extra_args: list[str] | None = None,
) -> int:
    """Execute the full resumable Phase 3 GPU pipeline on a single H200 GPU."""
    _ensure_volume_dirs()
    os.chdir("/workspace")
    cmd = build_modal_pipeline_command(
        benchmark_manifest=benchmark_manifest,
        kubricount_manifest=kubricount_manifest,
        output_dir=output_dir,
        primary_model=primary_model,
        transfer_model=transfer_model,
        resume=resume,
        skip_gemma4=skip_gemma4,
        extra_args=extra_args,
    )
    logger.info("Running Modal Phase 3 pipeline: %s", shlex.join(cmd))
    proc = subprocess.run(cmd, check=False)
    volume.commit()
    return int(proc.returncode)


@app.function(
    image=hopper_image,
    gpu="H200:2",
    volumes={"/mnt/halo": volume},
    timeout=6 * 3600,
)
def run_halo_shell_script(script_cmd: str) -> int:
    """Execute a multi-GPU Halo training or evaluation command on 2x H200.

    Caller must pass external ``--rollout_server_url`` and ``--environment_kwargs.vlm_base_url``
    (hosted in separate containers with vLLM) when running Async-GRPO in ``hopper-1.3.0``.
    """
    _ensure_volume_dirs()
    os.chdir("/workspace")
    proc = subprocess.run(["bash", "-lc", script_cmd], check=False)
    volume.commit()
    return int(proc.returncode)


@app.local_entrypoint()
def main(
    stage: str = "preflight",
    model_id: str = "Qwen/Qwen3-VL-30B-A3B-Instruct",
    extra_args: str = "",
    pipeline: bool = False,
    benchmark_manifest: str = "/mnt/halo/benchmark/private_scene_manifest.jsonl",
    kubricount_manifest: str = "/mnt/halo/kubricount_transfer/private_scene_manifest.jsonl",
    output_dir: str = "/mnt/halo/outputs/phase3",
    transfer_model: str = "google/gemma-4-26B-A4B-it",
    resume: bool = True,
    skip_gemma4: bool = False,
) -> None:
    """Run one inference stage or the full Phase 3 pipeline remotely on Modal H200."""
    parsed_extra = shlex.split(extra_args) if extra_args.strip() else []
    if pipeline:
        rc = run_phase3_pipeline.remote(
            benchmark_manifest=benchmark_manifest,
            kubricount_manifest=kubricount_manifest or None,
            output_dir=output_dir,
            primary_model=model_id,
            transfer_model=transfer_model,
            resume=resume,
            skip_gemma4=skip_gemma4,
            extra_args=parsed_extra or None,
        )
    else:
        rc = run_vllm_stage.remote(stage=stage, model_id=model_id, extra_args=parsed_extra)
    if rc != 0:
        raise SystemExit(rc)


def _cli() -> int:
    parser = argparse.ArgumentParser(description="Validate Modal runner command construction.")
    parser.add_argument("--mode", choices=("stage", "pipeline"), default="stage")
    parser.add_argument("--pipeline", action="store_true", help="Alias for --mode pipeline.")
    parser.add_argument("--stage", default="preflight")
    parser.add_argument("--model-id", default="Qwen/Qwen3-VL-30B-A3B-Instruct")
    parser.add_argument("--transfer-model", default="google/gemma-4-26B-A4B-it")
    parser.add_argument("--benchmark-manifest", default="/mnt/halo/benchmark/private_scene_manifest.jsonl")
    parser.add_argument("--kubricount-manifest", default="/mnt/halo/kubricount_transfer/private_scene_manifest.jsonl")
    parser.add_argument("--output-dir", default="/mnt/halo/outputs/phase3")
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--skip-gemma4", action="store_true")
    parser.add_argument("--extra-arg", action="append", default=[])
    args = parser.parse_args()
    if args.pipeline or args.mode == "pipeline":
        cmd = build_modal_pipeline_command(
            benchmark_manifest=args.benchmark_manifest,
            kubricount_manifest=args.kubricount_manifest or None,
            output_dir=args.output_dir,
            primary_model=args.model_id,
            transfer_model=args.transfer_model,
            resume=args.resume,
            skip_gemma4=args.skip_gemma4,
            extra_args=args.extra_arg or None,
        )
    else:
        cmd = build_modal_remote_command(
            stage=args.stage,
            model_id=args.model_id,
            extra_args=args.extra_arg or None,
        )
    sys.stdout.write(f"{shlex.join(cmd)}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
