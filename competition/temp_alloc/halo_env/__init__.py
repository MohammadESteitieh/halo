"""Halo Async-GRPO environment and training kit for sequential temperature allocation."""

import importlib.util
import sys

if "torch" in sys.modules or importlib.util.find_spec("torch") is not None:
    from competition.temp_alloc.halo_env.environment import (
        ENVIRONMENT_NAME,
        VLM_GUESS_PROMPT,
        TemperatureAllocationEnvironment,
        compute_swarm_aggregate,
        compute_vlm_seed,
        parse_temperature_action,
        parse_vlm_guess,
        register_temperature_allocation_environment,
    )

    __all__ = [
        "ENVIRONMENT_NAME",
        "TemperatureAllocationEnvironment",
        "VLM_GUESS_PROMPT",
        "compute_swarm_aggregate",
        "compute_vlm_seed",
        "parse_temperature_action",
        "parse_vlm_guess",
        "register_temperature_allocation_environment",
    ]
else:
    __all__ = []
