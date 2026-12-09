"""Unit tests for Modal and Hugging Face Jobs compute runners."""

from __future__ import annotations

import pytest

from competition.temp_alloc.compute.hf_jobs_runner import HOPPER_HALO_IMAGE, VLLM_HALO_IMAGE, build_hf_job_spec
from competition.temp_alloc.compute.modal_runner import (
    HOPPER_HALO_IMAGE as MODAL_HOPPER_IMAGE,
)
from competition.temp_alloc.compute.modal_runner import (
    VLLM_HALO_IMAGE as MODAL_VLLM_IMAGE,
)
from competition.temp_alloc.compute.modal_runner import (
    build_modal_remote_command,
)


def test_build_modal_remote_command_includes_stage_and_model() -> None:
    cmd = build_modal_remote_command(
        stage="pilot",
        model_id="Qwen/Qwen3-VL-30B-A3B-Instruct",
        extra_args=["--t-cap", "1.3"],
    )
    assert cmd[:4] == ["python3", "-m", "competition.temp_alloc.serving.vllm_runner", "--stage"]
    assert "pilot" in cmd
    assert "--model" in cmd
    assert "--manifest" in cmd
    assert "Qwen/Qwen3-VL-30B-A3B-Instruct" in cmd
    assert cmd[-2:] == ["--t-cap", "1.3"]
    assert MODAL_VLLM_IMAGE == "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
    assert MODAL_HOPPER_IMAGE == "public.ecr.aws/whitecircle/halo:hopper-1.3.0"


def test_build_hf_job_spec_vllm_and_halo_modes() -> None:
    vllm_spec = build_hf_job_spec(
        stage="preflight",
        model_id="Qwen/Qwen3-VL-30B-A3B-Instruct",
        bucket_source="Riseify/halo-runs",
        flavor="h200",
    )
    assert vllm_spec.image == VLLM_HALO_IMAGE
    assert vllm_spec.flavor == "h200"
    assert vllm_spec.bucket_source == "Riseify/halo-runs"
    assert vllm_spec.env["PYTHONPATH"] == "/workspace"
    assert vllm_spec.env["HALO_IN_CONTAINER"] == "1"
    assert "HF_TOKEN" not in vllm_spec.env
    assert "competition.temp_alloc.serving.vllm_runner" in vllm_spec.command[2]
    assert "--model " in vllm_spec.command[2]
    assert "--manifest " in vllm_spec.command[2]

    halo_spec = build_hf_job_spec(
        stage="train",
        model_id="Qwen/Qwen3-4B-Instruct-2507",
        bucket_source="Riseify/halo-runs",
        flavor="h200x2",
        mode="halo",
        extra_args=["python3", "-m", "competition.temp_alloc.halo_env.train_controller"],
    )
    assert halo_spec.image == HOPPER_HALO_IMAGE
    assert halo_spec.flavor == "h200x2"
    assert "train_controller" in halo_spec.command[2]

    with pytest.raises(ValueError, match="requires extra_args"):
        build_hf_job_spec(
            stage="train",
            model_id="Qwen/Qwen3-4B-Instruct-2507",
            bucket_source="Riseify/halo-runs",
            mode="halo",
        )
