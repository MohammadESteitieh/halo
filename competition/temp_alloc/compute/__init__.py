"""Cloud GPU compute runners and Phase 3 pipeline orchestrator."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from competition.temp_alloc.compute.hf_jobs_runner import build_hf_job_spec
    from competition.temp_alloc.compute.modal_runner import (
        build_modal_pipeline_command,
        build_modal_remote_command,
    )
    from competition.temp_alloc.compute.run_phase3_pipeline import (
        Phase3PipelineConfig,
        build_dry_run_plan,
        execute_phase3_pipeline,
    )

__all__ = [
    "Phase3PipelineConfig",
    "build_dry_run_plan",
    "build_hf_job_spec",
    "build_modal_pipeline_command",
    "build_modal_remote_command",
    "execute_phase3_pipeline",
]


def __getattr__(name: str) -> Any:
    """Lazily expose runner helpers so ``python -m`` avoids RuntimeWarning and eager modal imports."""
    if name == "build_hf_job_spec":
        from competition.temp_alloc.compute.hf_jobs_runner import (  # noqa: PLC0415
            build_hf_job_spec,
        )

        return build_hf_job_spec
    if name == "build_modal_remote_command":
        from competition.temp_alloc.compute.modal_runner import (  # noqa: PLC0415
            build_modal_remote_command,
        )

        return build_modal_remote_command
    if name == "build_modal_pipeline_command":
        from competition.temp_alloc.compute.modal_runner import (  # noqa: PLC0415
            build_modal_pipeline_command,
        )

        return build_modal_pipeline_command
    if name in ("Phase3PipelineConfig", "build_dry_run_plan", "execute_phase3_pipeline"):
        from competition.temp_alloc.compute import run_phase3_pipeline as _pipeline  # noqa: PLC0415

        return getattr(_pipeline, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
