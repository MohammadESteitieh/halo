"""Training entrypoint registering ``temperature_allocation`` before invoking Halo's environmental GRPO."""

import os
import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

_existing_pythonpath = os.environ.get("PYTHONPATH", "")
_pythonpath_entries = [entry for entry in _existing_pythonpath.split(os.pathsep) if entry]
if _REPO_ROOT not in _pythonpath_entries:
    os.environ["PYTHONPATH"] = (
        f"{_REPO_ROOT}{os.pathsep}{_existing_pythonpath}" if _existing_pythonpath else _REPO_ROOT
    )

from competition.temp_alloc.halo_env import environment as _temp_alloc_env  # noqa: E402
from halo.entrypoints.script import with_distributed_teardown  # noqa: E402
from scripts.training.grpo.environmental import main as run_environmental_grpo  # noqa: E402


def main() -> None:
    """Ensure ``temperature_allocation`` is registered and launch Halo environmental GRPO."""
    _temp_alloc_env.register_temperature_allocation_environment()
    with_distributed_teardown(run_environmental_grpo)()


if __name__ == "__main__":
    main()
