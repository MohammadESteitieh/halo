"""Counting-task prompts shared by dataset construction and the rollout environment."""

from typing import Literal, cast, get_args

CountingTask = Literal["jelly_beans", "objects"]

VLM_GUESS_PROMPT = (
    "Estimate the total number of jelly beans inside the jar, including beans hidden behind others. "
    "Return one positive integer and nothing else."
)


def require_counting_task(value: str) -> CountingTask:
    """Return a supported task name or raise without inferring it from a scene's answer."""
    if value not in get_args(CountingTask):
        raise ValueError(f"counting_task must be one of {get_args(CountingTask)}, got {value!r}")
    return cast(CountingTask, value)


def format_controller_prompt(
    scene_id: str, *, max_turns: int = 5, t_cap: float = 1.3, counting_task: CountingTask = "jelly_beans"
) -> str:
    """Format the Turn 1 task prompt without exposing ground truth."""
    task = require_counting_task(counting_task)
    subject = "jelly beans in jar" if task == "jelly_beans" else "objects in image"
    return (
        f"Assign {max_turns} sequential sampling temperatures (turns 1..{max_turns}, max T={t_cap:g}) "
        f"for a vision estimator counting {subject} scene {scene_id}. "
        'Output JSON {"temperature": <float>} for Turn 1.'
    )


def build_controller_system_prompt(
    t_cap: float, max_turns: int = 5, *, counting_task: CountingTask = "jelly_beans"
) -> str:
    """Return the task-specific system prompt instructing the controller to output JSON temperatures."""
    task = require_counting_task(counting_task)
    subject = "jelly beans in a jar" if task == "jelly_beans" else "objects in an image"
    unit = "jar" if task == "jelly_beans" else "image"
    return (
        f"You are an adaptive sampling-temperature controller for a frozen vision estimator counting {subject}. "
        f"You have a sequential budget of {max_turns} guesses per {unit}. At each turn, inspect the running guess history "
        f"and remaining budget, then choose the next sampling temperature T in [0.0, {t_cap:.2f}]. "
        f'Output ONLY a valid JSON object of the form {{"temperature": <float in [0.0, {t_cap:.2f}]>}} with no prose, '
        f"no markdown fences, and no extra keys."
    )
