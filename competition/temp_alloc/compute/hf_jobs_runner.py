"""Hugging Face Jobs runner for BF16 vLLM sweeps and Halo training."""

from __future__ import annotations

import argparse
import json
import logging
import os
import shlex
import sys
from dataclasses import dataclass
from typing import Any

from huggingface_hub import Volume, get_token, run_job

logger = logging.getLogger(__name__)

VLLM_HALO_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
HOPPER_HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"


@dataclass(frozen=True)
class HFJobSpec:
    """Typed specification for submitting a Hugging Face GPU job."""

    image: str
    command: list[str]
    flavor: str
    timeout: str
    name: str
    env: dict[str, str]
    bucket_source: str


def build_hf_job_spec(
    stage: str,
    model_id: str,
    bucket_source: str,
    flavor: str = "h200",
    timeout: str = "3h",
    job_name: str | None = None,
    manifest: str = "/outputs/benchmark/private_scene_manifest.jsonl",
    extra_args: list[str] | None = None,
    mode: str = "vllm",
    kubricount_manifest: str | None = None,
    transfer_model: str = "google/gemma-4-26B-A4B-it",
    output_dir: str = "/outputs/results/phase3",
    resume: bool = True,
    skip_gemma4: bool = False,
) -> HFJobSpec:
    """Construct an HF Jobs configuration for vLLM inference, full Phase 3 pipeline, or Halo training."""
    if mode == "vllm":
        image = VLLM_HALO_IMAGE
        inner_cmd = [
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
            "/outputs/results",
        ]
        if extra_args:
            inner_cmd.extend(extra_args)
    elif mode == "pipeline":
        image = VLLM_HALO_IMAGE
        inner_cmd = [
            "python3",
            "-m",
            "competition.temp_alloc.compute.run_phase3_pipeline",
            "--benchmark-manifest",
            manifest,
            "--output-dir",
            output_dir,
            "--primary-model",
            model_id,
            "--transfer-model",
            transfer_model,
        ]
        if kubricount_manifest:
            inner_cmd.extend(["--kubricount-manifest", kubricount_manifest])
        if resume:
            inner_cmd.append("--resume")
        if skip_gemma4:
            inner_cmd.append("--skip-gemma4")
        if extra_args:
            inner_cmd.extend(extra_args)
    elif mode == "halo":
        image = HOPPER_HALO_IMAGE
        inner_cmd = list(extra_args or [])
        if not inner_cmd:
            raise ValueError("mode='halo' requires extra_args containing the Halo command")
    else:
        raise ValueError(f"Unsupported mode {mode!r}; expected 'vllm', 'halo', or 'pipeline'")

    bootstrap = (
        "mkdir -p /outputs/hf /outputs/tmp /outputs/results && "
        "if [ -d /outputs/workspace/competition ]; then cp -r /outputs/workspace/competition /workspace/; fi && "
        "exec " + shlex.join(inner_cmd)
    )
    env = {
        "PYTHONPATH": "/workspace",
        "HALO_IN_CONTAINER": "1",
        "CUDA_DEVICE_MAX_CONNECTIONS": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "HF_HOME": "/outputs/hf",
        "HF_DATASETS_CACHE": "/outputs/hf/datasets",
        "TMPDIR": "/outputs/tmp",
        "VLLM_USE_V2_MODEL_RUNNER": "1",
        "VLLM_SERVER_DEV_MODE": "0",
    }
    default_name = "halo-temp-alloc-phase3-pipeline" if mode == "pipeline" else f"halo-temp-alloc-{stage}"
    return HFJobSpec(
        image=image,
        command=["bash", "-lc", bootstrap],
        flavor=flavor,
        timeout=timeout,
        name=job_name or default_name,
        env=env,
        bucket_source=bucket_source,
    )


def submit_hf_job(spec: HFJobSpec, namespace: str | None = None) -> dict[str, Any]:
    """Submit an HF Job using the active Hugging Face token without logging secrets."""
    hf_token = os.environ.get("HF_TOKEN") or get_token()
    if not hf_token:
        raise RuntimeError("Missing Hugging Face token; run `hf auth login` or set HF_TOKEN.")
    job = run_job(
        image=spec.image,
        command=spec.command,
        flavor=spec.flavor,
        timeout=spec.timeout,
        name=spec.name,
        namespace=namespace,
        env=spec.env,
        secrets={"HF_TOKEN": hf_token},
        volumes=[Volume(type="bucket", source=spec.bucket_source, mount_path="/outputs")],
    )
    return {"id": job.id, "url": job.url, "status": getattr(job, "status", None)}


def _cli() -> int:
    parser = argparse.ArgumentParser(description="Build or submit a Halo competition HF Job.")
    parser.add_argument("--stage", default="preflight")
    parser.add_argument("--model-id", default="Qwen/Qwen3-VL-30B-A3B-Instruct")
    parser.add_argument("--bucket", required=True)
    parser.add_argument("--flavor", default="h200")
    parser.add_argument("--timeout", default="3h")
    parser.add_argument("--manifest", default="/outputs/benchmark/private_scene_manifest.jsonl")
    parser.add_argument("--kubricount-manifest", default=None)
    parser.add_argument("--transfer-model", default="google/gemma-4-26B-A4B-it")
    parser.add_argument("--output-dir", default="/outputs/results/phase3")
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--skip-gemma4", action="store_true")
    parser.add_argument("--mode", choices=("vllm", "halo", "pipeline"), default="vllm")
    parser.add_argument("--job-name", default=None)
    parser.add_argument("--namespace", default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--extra-arg", action="append", default=[])
    args = parser.parse_args()

    spec = build_hf_job_spec(
        stage=args.stage,
        model_id=args.model_id,
        bucket_source=args.bucket,
        flavor=args.flavor,
        timeout=args.timeout,
        job_name=args.job_name,
        manifest=args.manifest,
        extra_args=args.extra_arg or None,
        mode=args.mode,
        kubricount_manifest=args.kubricount_manifest,
        transfer_model=args.transfer_model,
        output_dir=args.output_dir,
        resume=args.resume,
        skip_gemma4=args.skip_gemma4,
    )
    if args.dry_run:
        payload = {
            "image": spec.image,
            "flavor": spec.flavor,
            "timeout": spec.timeout,
            "name": spec.name,
            "bucket_source": spec.bucket_source,
            "command": spec.command,
            "env": spec.env,
        }
        sys.stdout.write(json.dumps(payload, indent=2) + "\n")
        return 0

    result = submit_hf_job(spec, namespace=args.namespace)
    sys.stdout.write(json.dumps(result, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
