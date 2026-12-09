"""Cloud GPU compute runners for Modal and Hugging Face Jobs."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from competition.temp_alloc.compute.hf_jobs_runner import build_hf_job_spec
    from competition.temp_alloc.compute.modal_runner import build_modal_remote_command

__all__ = ["build_hf_job_spec", "build_modal_remote_command"]


def __getattr__(name: str) -> Any:
    """Lazily expose runner helpers so ``python -m`` avoids RuntimeWarning."""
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
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
