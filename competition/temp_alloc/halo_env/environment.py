"""Halo Async-GRPO environment for sequential temperature allocation over a frozen VLM."""

import asyncio
import base64
import hashlib
import json
import logging
import math
import re
import statistics
import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from competition.temp_alloc.halo_env.counting_task import (
    VLM_GUESS_PROMPT,
    build_controller_system_prompt,
    require_counting_task,
)
from halo.config_validation import require_finite, require_int, require_text
from halo.environments.environment_base import AsyncEnvironmentBase
from halo.environments.episodes.episode_keys import (
    ANSWER_KEY,
    COMPLETED_KEY,
    CONTEXT_KEY,
    EPISODE_INVALID_KEY,
    EPISODE_INVALID_REASON_KEY,
    LAST_TURN_KEY,
)
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import Message, StepOutcome, Trajectory
from halo.environments.registry import register_environment
from halo.inference.response import ENGINE_CUT_FINISH_REASONS, FINISH_REASON_LENGTH

logger = logging.getLogger(__name__)

ENVIRONMENT_NAME = "temperature_allocation"

VLM_MAX_TOKENS = 24
VLM_TOP_P = 1.0
VLM_TOP_K = -1
VLM_MIN_P = 0.0
VLM_REPETITION_PENALTY = 1.0
VLM_PRESENCE_PENALTY = 0.0
VLM_FREQUENCY_PENALTY = 0.0

OUTCOME_METRIC_KEYS = (
    "outcome/loss_log10_sq",
    "outcome/mae_beans",
    "outcome/used_fallback",
    "outcome/mean_temperature",
    "outcome/std_temperature",
    "outcome/vlm_tokens",
    "outcome/vlm_latency_ms",
)

_RETRYABLE_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})
_ASCII_DIGITS_RE = re.compile(r"[0-9]+")
_EMBEDDED_JSON_TEMP_RE = re.compile(r'\{\s*"temperature"\s*:\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)\s*\}')
_BARE_FLOAT_RE = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?")


@dataclass(frozen=True)
class ParsedTemperatureAction:
    """Result of parsing one controller turn's temperature output."""

    temperature: float
    format_ok: bool
    in_range: bool
    raw_value: float | None = None
    parse_error: str | None = None


@dataclass(frozen=True)
class ParsedVLMGuess:
    """Strict parse outcome for a single frozen-VLM integer guess."""

    guess: int | None
    valid: bool
    failure_reason: str | None = None


@dataclass(frozen=True)
class VLMResponse:
    """Raw completion response and accounting from one frozen VLM request."""

    raw_text: str
    finish_reason: str | None
    completion_tokens: int
    latency_ms: float


class VLMServerError(RuntimeError):
    """Raised when the frozen VLM server fails after bounded retries."""


def normalize_v1_base_url(base_url: str) -> str:
    """Normalize an OpenAI-compatible server base URL so it ends with ``/v1``."""
    stripped = base_url.strip().rstrip("/")
    return stripped if stripped.endswith("/v1") else f"{stripped}/v1"


def compute_vlm_seed(split: str, scene_id: str, arm_id: str, temperature: float, draw_idx: int) -> int:
    """Compute a deterministic 31-bit integer seed ``H(split, scene_id, arm_id, T, draw_idx)``."""
    payload = f"{split}:{scene_id}:{arm_id}:{temperature:.6f}:{draw_idx}"
    digest = hashlib.sha256(payload.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") >> 1


def parse_temperature_action(
    action: str, t_cap: float, *, default_temperature: float = 0.7
) -> ParsedTemperatureAction:
    """Parse controller output, preferring strict ``{"temperature": x}`` JSON."""
    raw = action.strip()
    clamped_default = min(max(float(default_temperature), 0.0), t_cap)

    if raw.startswith("{") and raw.endswith("}"):
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            obj = None
        if isinstance(obj, dict) and set(obj.keys()) == {"temperature"}:
            val = obj["temperature"]
            if not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(val):
                raw_val = float(val)
                in_range = 0.0 <= raw_val <= t_cap
                clamped = min(max(raw_val, 0.0), t_cap)
                return ParsedTemperatureAction(
                    temperature=clamped,
                    format_ok=True,
                    in_range=in_range,
                    raw_value=raw_val,
                    parse_error=None if in_range else "out_of_range",
                )

    embedded = _EMBEDDED_JSON_TEMP_RE.search(raw)
    if embedded is not None:
        raw_val = float(embedded.group(1))
        if math.isfinite(raw_val):
            in_range = 0.0 <= raw_val <= t_cap
            return ParsedTemperatureAction(
                temperature=min(max(raw_val, 0.0), t_cap),
                format_ok=False,
                in_range=in_range,
                raw_value=raw_val,
                parse_error="embedded_json" if in_range else "embedded_json_out_of_range",
            )

    if _BARE_FLOAT_RE.fullmatch(raw):
        raw_val = float(raw)
        if math.isfinite(raw_val):
            in_range = 0.0 <= raw_val <= t_cap
            return ParsedTemperatureAction(
                temperature=min(max(raw_val, 0.0), t_cap),
                format_ok=False,
                in_range=in_range,
                raw_value=raw_val,
                parse_error="bare_float" if in_range else "bare_float_out_of_range",
            )

    return ParsedTemperatureAction(
        temperature=clamped_default,
        format_ok=False,
        in_range=False,
        raw_value=None,
        parse_error="unparseable",
    )


def parse_vlm_guess(
    raw_text: str,
    finish_reason: str | None,
    *,
    completion_tokens: int | None = None,
    max_tokens: int = VLM_MAX_TOKENS,
) -> ParsedVLMGuess:
    """Strictly parse a VLM integer guess, rejecting truncations and non-ASCII-digit outputs."""
    if finish_reason == FINISH_REASON_LENGTH or (completion_tokens is not None and completion_tokens >= max_tokens):
        return ParsedVLMGuess(guess=None, valid=False, failure_reason="length_truncated")
    if finish_reason in ENGINE_CUT_FINISH_REASONS:
        return ParsedVLMGuess(guess=None, valid=False, failure_reason=f"finish_reason_{finish_reason}")
    trimmed = (raw_text or "").strip()
    if not _ASCII_DIGITS_RE.fullmatch(trimmed):
        return ParsedVLMGuess(guess=None, valid=False, failure_reason="non_integer_output")
    guess = int(trimmed)
    if guess < 1:
        return ParsedVLMGuess(guess=None, valid=False, failure_reason="non_positive_integer")
    return ParsedVLMGuess(guess=guess, valid=True, failure_reason=None)


def compute_swarm_aggregate(valid_guesses: Sequence[int], fallback_count: float) -> float:
    """Compute ``10 ** median(log10(valid_guesses))`` for ``>= 3`` valid guesses, else ``fallback_count``."""
    if len(valid_guesses) < 3:
        return float(fallback_count)
    log_median = statistics.median(math.log10(float(guess)) for guess in valid_guesses)
    return float(10.0**log_median)


def _read_png_base64(image_path: str) -> str:
    data = Path(image_path).read_bytes()
    return base64.b64encode(data).decode("ascii")


def _extract_choice_finish_reason(choice: dict[str, Any]) -> str | None:
    reason = choice.get("finish_reason") or choice.get("stop_reason")
    return reason if isinstance(reason, str) else None


def build_target_vlm_prompt(target_description: str | None = None) -> str:
    """Return frozen VLM integer-guess prompt, using ``target_description`` when supplied."""
    desc = (target_description or "").strip()
    if desc:
        return f"Estimate the total number of {desc}. Return one positive integer and nothing else."
    return VLM_GUESS_PROMPT


def _build_vlm_payload(
    image_b64: str,
    model: str,
    temperature: float,
    seed: int,
    *,
    disable_thinking: bool = False,
    prompt_text: str | None = None,
) -> dict[str, Any]:
    vlm_prompt = prompt_text if prompt_text is not None else VLM_GUESS_PROMPT
    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_b64}"}},
                    {"type": "text", "text": vlm_prompt},
                ],
            }
        ],
        "temperature": float(temperature),
        "top_p": VLM_TOP_P,
        "max_tokens": VLM_MAX_TOKENS,
        "top_k": VLM_TOP_K,
        "min_p": VLM_MIN_P,
        "repetition_penalty": VLM_REPETITION_PENALTY,
        "presence_penalty": VLM_PRESENCE_PENALTY,
        "frequency_penalty": VLM_FREQUENCY_PENALTY,
        "seed": int(seed),
    }
    if disable_thinking:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    return payload


def _format_turn_observation(
    turn_idx: int,
    max_turns: int,
    t_cap: float,
    temperature: float,
    guess: int | None,
    temperatures: Sequence[float],
    guesses: Sequence[int | None],
) -> str:
    guess_str = str(guess) if guess is not None else "INVALID"
    history_parts = [
        f"turn {idx}: T={t:.2f} -> {g if g is not None else 'INVALID'}"
        for idx, (t, g) in enumerate(zip(temperatures, guesses, strict=True), start=1)
    ]
    remaining = max_turns - turn_idx
    return (
        f"[Turn {turn_idx}/{max_turns}] chosen_T={temperature:.2f}, vlm_guess={guess_str}.\n"
        f"Running guesses so far: [{', '.join(history_parts)}].\n"
        f'Remaining turns: {remaining}. Output ONLY {{"temperature": <float in [0.0, {t_cap:.2f}]>}} '
        f"for Turn {turn_idx + 1}."
    )


class TemperatureAllocationEnvironment(AsyncEnvironmentBase):
    """Multi-turn Async-GRPO environment allocating sequential sampling temperatures for a frozen VLM."""

    DEFAULT_MAX_TURNS = 5
    requires_answer = True
    SHAPING_COMPONENTS = ("valid_frac", "format_ok", "invalid_temps")

    LENGTH_CUTOFF_NUDGE = (
        "Your previous turn was cut off before outputting a temperature JSON, so no guess was drawn. "
        'Output ONLY {"temperature": <float>} now.'
    )
    LENGTH_CUTOFF_NUDGE_NO_REASONING = LENGTH_CUTOFF_NUDGE
    EMPTY_TURN_NUDGE = (
        "Your previous turn produced no visible temperature JSON (text inside your reasoning is not read), "
        'so no guess was drawn. Output ONLY {"temperature": <float>} now.'
    )
    EMPTY_TURN_NUDGE_NO_REASONING = (
        "Your previous turn produced no visible temperature JSON, so no guess was drawn. "
        'Output ONLY {"temperature": <float>} now.'
    )

    system_prompt: str | None = build_controller_system_prompt(1.3, DEFAULT_MAX_TURNS)

    def __init__(
        self,
        vlm_base_url: str,
        vlm_model: str,
        t_cap: float = 1.3,
        vlm_timeout: float = 30.0,
        reward_scale: float = 0.08,
        step_penalty: float = 0.0,
        vlm_max_retries: int = 2,
        vlm_retry_backoff: float = 0.5,
        vlm_disable_thinking: bool = False,
        system_prompt: str | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the temperature allocation environment; every parameter is a YAML ``environment_kwargs`` key."""
        owner = type(self).__name__
        require_text(owner, vlm_base_url=vlm_base_url, vlm_model=vlm_model)
        require_finite(owner, gt=0, t_cap=t_cap, vlm_timeout=vlm_timeout, reward_scale=reward_scale)
        require_finite(owner, ge=0, step_penalty=step_penalty, vlm_retry_backoff=vlm_retry_backoff)
        require_int(owner, ge=0, vlm_max_retries=vlm_max_retries)
        super().__init__(**kwargs)

        self.vlm_base_url = normalize_v1_base_url(vlm_base_url)
        self.vlm_model = vlm_model.strip()
        self.t_cap = float(t_cap)
        self.vlm_timeout = float(vlm_timeout)
        self.reward_scale = float(reward_scale)
        self.step_penalty = float(step_penalty)
        self.vlm_max_retries = int(vlm_max_retries)
        self.vlm_retry_backoff = float(vlm_retry_backoff)
        self.vlm_disable_thinking = bool(vlm_disable_thinking)
        self._system_prompt_override = system_prompt
        self.system_prompt = (
            system_prompt if system_prompt is not None else build_controller_system_prompt(self.t_cap, self.max_turns)
        )
        # Keyed by event-loop id so concurrent episodes share a pool on the same loop and tolerate closed loops.
        self._clients_by_loop: dict[int, tuple[asyncio.AbstractEventLoop, httpx.AsyncClient]] = {}

    def verify_backend(self) -> None:
        """Probe the frozen VLM server ``/v1/models`` endpoint synchronously before checking external scorers."""
        models_url = f"{self.vlm_base_url}/models"
        response = httpx.get(models_url, timeout=min(self.vlm_timeout, 10.0))
        response.raise_for_status()
        payload = response.json()
        data = payload.get("data") if isinstance(payload, dict) else None
        if isinstance(data, list) and data:
            served_ids = {entry.get("id") for entry in data if isinstance(entry, dict) and entry.get("id")}
            if served_ids and self.vlm_model not in served_ids:
                raise ValueError(
                    f"Frozen VLM server at {self.vlm_base_url} serves {sorted(served_ids)}, "
                    f"which does not include vlm_model={self.vlm_model!r}"
                )
        super().verify_backend()

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        """Merge base environment rollout metrics with numeric ``outcome/*`` keys recorded on the trajectory."""
        metrics = super().rollout_metrics(trajectory)
        for key in OUTCOME_METRIC_KEYS:
            value = trajectory.info.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
                metrics[key] = float(value)
        return metrics

    def close(self) -> None:
        """Close all loop-bound async HTTP clients and release parent resources."""
        clients = list(self._clients_by_loop.values())
        self._clients_by_loop.clear()
        if clients:
            try:
                running_loop = asyncio.get_running_loop()
            except RuntimeError:
                running_loop = None
            same_loop_clients = [client for loop, client in clients if loop is running_loop]
            other_clients = [client for loop, client in clients if loop is not running_loop]
            if running_loop is not None:
                if same_loop_clients:
                    self._run_or_schedule(self._aclose_clients(same_loop_clients))
                for client in other_clients:
                    if not client.is_closed:
                        self._run_or_schedule(self._aclose_clients([client]))
            else:
                self._run_or_schedule(self._aclose_clients([client for _, client in clients]))
        super().close()

    @staticmethod
    async def _aclose_clients(clients: Sequence[httpx.AsyncClient]) -> None:
        for client in clients:
            if not getattr(client, "is_closed", False):
                try:
                    await client.aclose()
                except Exception:
                    logger.debug("Ignoring error closing loop-bound VLM httpx client", exc_info=True)

    def _get_http_client(self) -> httpx.AsyncClient:
        loop = asyncio.get_running_loop()
        for loop_id, (saved_loop, _) in list(self._clients_by_loop.items()):
            if saved_loop.is_closed():
                self._clients_by_loop.pop(loop_id, None)
        entry = self._clients_by_loop.get(id(loop))
        if entry is None or getattr(entry[1], "is_closed", False):
            client = httpx.AsyncClient(timeout=httpx.Timeout(self.vlm_timeout))
            self._clients_by_loop[id(loop)] = (loop, client)
            return client
        return entry[1]

    def _reset_single(self, prompt: str | list[dict[str, str]], context: dict[str, Any] | None = None) -> Trajectory:
        ctx = dict(context or {})
        image_path = ctx.get("image_path")
        if not isinstance(image_path, str) or not image_path.strip():
            raise ValueError(f"{type(self).__name__} requires a non-empty context['image_path'], got {image_path!r}")
        fallback_count = ctx.get("fallback_count")
        if fallback_count is None:
            raise ValueError(f"{type(self).__name__} requires context['fallback_count']")
        fallback_value = float(fallback_count)
        require_finite(type(self).__name__, gt=0, fallback_count=fallback_value)

        counting_task = require_counting_task(ctx.get("counting_task", "jelly_beans"))
        if ctx.get("split") == "kubricount_transfer" and counting_task != "objects":
            raise ValueError("KubriCount requires counting_task='objects'; rebuild the evaluation dataset")
        target_description = str(ctx.get("target_description") or "").strip()
        vlm_prompt = ctx.get("vlm_prompt")
        if vlm_prompt is None and target_description:
            vlm_prompt = build_target_vlm_prompt(target_description)
        elif vlm_prompt is None and counting_task == "jelly_beans":
            vlm_prompt = VLM_GUESS_PROMPT
        require_text(type(self).__name__, vlm_prompt=vlm_prompt)
        system_prompt = self._system_prompt_override
        if system_prompt is None:
            system_prompt = build_controller_system_prompt(self.t_cap, self.max_turns, counting_task=counting_task)

        scene_id = str(ctx.get("scene_id") or "")
        extra_info: dict[str, Any] = {
            "scene_id": scene_id,
            "image_path": image_path,
            "fallback_count": fallback_value,
            "target_description": target_description,
            "counting_task": counting_task,
            "vlm_prompt": vlm_prompt,
            "guesses": [],
            "temperatures": [],
            "valid_flags": [],
            "parse_errors": [],
            "vlm_latency_ms": [],
            "vlm_completion_tokens": [],
            "format_ok_turns": [],
            "invalid_temp_turns": [],
            "turn_records": [],
            "_episode_nonce": uuid.uuid4().hex,
        }
        return self._init_trajectory(prompt, ctx, system_prompt=system_prompt, extra_info=extra_info)

    async def _reset_single_async(
        self, prompt: str | list[dict[str, str]], context: dict[str, Any] | None = None
    ) -> Trajectory:
        return self._reset_single(prompt, context)

    def _step_single(self, trajectory: Trajectory, action: str, context: dict[str, Any] | None = None) -> StepOutcome:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self._step_single_async(trajectory, action, context))
        raise RuntimeError(f"{type(self).__name__} must be stepped via step_async inside a running event loop")

    async def _step_single_async(
        self, trajectory: Trajectory, action: str, context: dict[str, Any] | None = None
    ) -> StepOutcome:
        ctx = context or {}
        last_turn = bool(ctx.get(LAST_TURN_KEY))
        last_msg = trajectory.last_assistant_message()
        if last_msg.truncated or ctx.get("finish_reason") in ENGINE_CUT_FINISH_REASONS:
            return self._recover_length_cutoff(trajectory, last_turn=last_turn)
        if not action.strip():
            return self._recover_empty_turn(trajectory, last_turn=last_turn)

        parsed_action = parse_temperature_action(action, t_cap=self.t_cap)
        turn_idx = len(trajectory.info["temperatures"]) + 1
        episode_ctx = trajectory.info.get(CONTEXT_KEY) or {}
        eval_seed = episode_ctx.get("seed", ctx.get("seed"))
        if eval_seed is not None:
            split_name = str(episode_ctx.get("split", "eval"))
            arm_id = f"halo_eval_{eval_seed}"
        else:
            split_name = "halo_train"
            arm_id = str(trajectory.info.get("_episode_nonce", "train"))

        vlm_seed = compute_vlm_seed(
            split_name,
            trajectory.info["scene_id"],
            arm_id,
            parsed_action.temperature,
            turn_idx,
        )

        try:
            vlm_reply = await self._query_vlm_with_retries(
                image_path=trajectory.info["image_path"],
                temperature=parsed_action.temperature,
                seed=vlm_seed,
                prompt_text=trajectory.info["vlm_prompt"],
            )
        except VLMServerError as exc:
            reason = str(exc)
            logger.warning("Frozen VLM request failed for scene_id=%s: %s", trajectory.info["scene_id"], reason)
            trajectory.info[EPISODE_INVALID_KEY] = True
            trajectory.info[EPISODE_INVALID_REASON_KEY] = reason
            return StepOutcome(
                trajectory=trajectory,
                reward=0.0,
                done=True,
                truncated=False,
                info={EPISODE_INVALID_KEY: True, EPISODE_INVALID_REASON_KEY: reason},
            )

        parsed_vlm = parse_vlm_guess(
            vlm_reply.raw_text,
            vlm_reply.finish_reason,
            completion_tokens=vlm_reply.completion_tokens,
            max_tokens=VLM_MAX_TOKENS,
        )

        trajectory.info["temperatures"].append(parsed_action.temperature)
        trajectory.info["format_ok_turns"].append(parsed_action.format_ok)
        trajectory.info["invalid_temp_turns"].append(not parsed_action.in_range)
        trajectory.info["guesses"].append(parsed_vlm.guess)
        trajectory.info["valid_flags"].append(parsed_vlm.valid)
        trajectory.info["parse_errors"].append(parsed_vlm.failure_reason)
        trajectory.info["vlm_latency_ms"].append(vlm_reply.latency_ms)
        trajectory.info["vlm_completion_tokens"].append(vlm_reply.completion_tokens)
        trajectory.info["turn_records"].append(
            {
                "turn": turn_idx,
                "assistant_turn": trajectory.num_turns,
                "chosen_temperature": parsed_action.temperature,
                "raw_temperature": parsed_action.raw_value,
                "format_ok": parsed_action.format_ok,
                "temp_in_range": parsed_action.in_range,
                "controller_parse_error": parsed_action.parse_error,
                "vlm_seed": vlm_seed,
                "vlm_raw_text": vlm_reply.raw_text,
                "vlm_finish_reason": vlm_reply.finish_reason,
                "vlm_guess": parsed_vlm.guess,
                "vlm_valid": parsed_vlm.valid,
                "vlm_failure_reason": parsed_vlm.failure_reason,
                "vlm_completion_tokens": vlm_reply.completion_tokens,
                "vlm_latency_ms": vlm_reply.latency_ms,
            }
        )

        step_reward = -self.step_penalty if self.step_penalty else 0.0
        done = len(trajectory.info["temperatures"]) >= self.max_turns
        if done:
            trajectory.info[COMPLETED_KEY] = True
            return StepOutcome(
                trajectory=trajectory,
                reward=step_reward,
                done=True,
                truncated=False,
                info={COMPLETED_KEY: True},
            )
        if last_turn or trajectory.num_turns >= self.max_turns:
            return StepOutcome(
                trajectory=trajectory,
                reward=step_reward,
                done=True,
                truncated=True,
                info={"turn": turn_idx},
            )

        observation_text = _format_turn_observation(
            turn_idx=turn_idx,
            max_turns=self.max_turns,
            t_cap=self.t_cap,
            temperature=parsed_action.temperature,
            guess=parsed_vlm.guess,
            temperatures=trajectory.info["temperatures"],
            guesses=trajectory.info["guesses"],
        )
        trajectory.add_message(Message.user(observation_text))
        return StepOutcome(
            trajectory=trajectory,
            reward=step_reward,
            done=False,
            truncated=False,
            info={"turn": turn_idx},
        )

    async def _query_vlm_with_retries(
        self,
        *,
        image_path: str,
        temperature: float,
        seed: int,
        prompt_text: str | None = None,
    ) -> VLMResponse:
        image_b64 = await asyncio.to_thread(_read_png_base64, image_path)
        payload = _build_vlm_payload(
            image_b64=image_b64,
            model=self.vlm_model,
            temperature=temperature,
            seed=seed,
            disable_thinking=self.vlm_disable_thinking,
            prompt_text=prompt_text,
        )
        url = f"{self.vlm_base_url}/chat/completions"
        client = self._get_http_client()
        last_error: str = "unknown VLM error"

        for attempt in range(self.vlm_max_retries + 1):
            started = time.perf_counter()
            try:
                response = await client.post(url, json=payload)
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_error = f"{type(exc).__name__}: {exc}"
            else:
                latency_ms = (time.perf_counter() - started) * 1000.0
                if response.status_code == 200:
                    try:
                        body = response.json()
                        choices = body.get("choices")
                        if not isinstance(choices, list) or not choices:
                            raise ValueError(f"missing choices in VLM response: {body!r}")
                        choice = choices[0]
                        message = choice.get("message") or {}
                        content = message.get("content")
                        raw_text = content if isinstance(content, str) else ""
                        usage = body.get("usage") or {}
                        completion_tokens = int(usage.get("completion_tokens") or 0)
                        finish_reason = _extract_choice_finish_reason(choice)
                        return VLMResponse(
                            raw_text=raw_text,
                            finish_reason=finish_reason,
                            completion_tokens=completion_tokens,
                            latency_ms=latency_ms,
                        )
                    except (ValueError, KeyError, TypeError) as exc:
                        last_error = f"malformed VLM response: {exc}"
                elif response.status_code in _RETRYABLE_STATUS_CODES or 500 <= response.status_code < 600:
                    last_error = f"VLM HTTP {response.status_code}: {response.text[:300]}"
                else:
                    raise VLMServerError(f"VLM HTTP {response.status_code}: {response.text[:300]}")

            if attempt < self.vlm_max_retries:
                backoff = self.vlm_retry_backoff * (2**attempt)
                if backoff > 0:
                    await asyncio.sleep(backoff)

        raise VLMServerError(f"VLM server unreachable after {self.vlm_max_retries + 1} attempts: {last_error}")

    def _grade_episode(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
        if trajectory.info.get(EPISODE_INVALID_KEY):
            return EpisodeGrade(
                objective=0.0,
                shaping={"valid_frac": 0.0, "format_ok": 0.0, "invalid_temps": 0.0},
            )

        stored_ctx = trajectory.info.get(CONTEXT_KEY) or {}
        truth_raw = stored_ctx.get(ANSWER_KEY)
        if truth_raw is None and context is not None:
            truth_raw = context.get(ANSWER_KEY)
        if truth_raw is None:
            logger.warning(
                "Episode for scene_id=%s has no %r; marking invalid", trajectory.info.get("scene_id"), ANSWER_KEY
            )
            trajectory.info[EPISODE_INVALID_KEY] = True
            trajectory.info[EPISODE_INVALID_REASON_KEY] = f"missing or null {ANSWER_KEY!r} in episode context"
            return EpisodeGrade(
                objective=0.0,
                shaping={"valid_frac": 0.0, "format_ok": 0.0, "invalid_temps": 0.0},
            )

        try:
            truth = float(truth_raw)
        except (TypeError, ValueError) as exc:
            trajectory.info[EPISODE_INVALID_KEY] = True
            trajectory.info[EPISODE_INVALID_REASON_KEY] = f"invalid {ANSWER_KEY!r}={truth_raw!r}: {exc}"
            return EpisodeGrade(
                objective=0.0,
                shaping={"valid_frac": 0.0, "format_ok": 0.0, "invalid_temps": 0.0},
            )

        if not math.isfinite(truth) or truth <= 0.0:
            trajectory.info[EPISODE_INVALID_KEY] = True
            trajectory.info[EPISODE_INVALID_REASON_KEY] = f"non-positive {ANSWER_KEY!r}={truth_raw!r}"
            return EpisodeGrade(
                objective=0.0,
                shaping={"valid_frac": 0.0, "format_ok": 0.0, "invalid_temps": 0.0},
            )

        guesses: list[int | None] = trajectory.info.get("guesses", [])
        valid_flags: list[bool] = trajectory.info.get("valid_flags", [])
        temperatures: list[float] = trajectory.info.get("temperatures", [])
        format_ok_turns: list[bool] = trajectory.info.get("format_ok_turns", [])
        invalid_temp_turns: list[bool] = trajectory.info.get("invalid_temp_turns", [])

        valid_guesses = [g for g, ok in zip(guesses, valid_flags, strict=True) if ok and g is not None]
        fallback_count = float(trajectory.info["fallback_count"])
        used_fallback = len(valid_guesses) < 3
        agg = compute_swarm_aggregate(valid_guesses, fallback_count=fallback_count)
        loss_log10_sq = (math.log10(agg / truth)) ** 2
        objective = min(max(float(math.exp(-loss_log10_sq / self.reward_scale)), 0.0), 1.0)
        mae_beans = abs(agg - truth)

        valid_vlm_frac = sum(1 for ok in valid_flags if ok) / len(valid_flags) if valid_flags else 0.0
        total_turns = max(trajectory.num_turns, len(format_ok_turns))
        format_ok_frac = sum(1 for ok in format_ok_turns if ok) / total_turns if total_turns else 0.0
        invalid_temp_count = sum(1 for bad in invalid_temp_turns if bad)

        mean_temp = float(statistics.fmean(temperatures)) if temperatures else 0.0
        std_temp = float(statistics.pstdev(temperatures)) if len(temperatures) >= 2 else 0.0
        vlm_tokens = float(sum(trajectory.info.get("vlm_completion_tokens", [])))
        vlm_latency = float(sum(trajectory.info.get("vlm_latency_ms", [])))

        trajectory.info["agg_estimate"] = agg
        trajectory.info["outcome/loss_log10_sq"] = loss_log10_sq
        trajectory.info["outcome/mae_beans"] = mae_beans
        trajectory.info["outcome/used_fallback"] = 1.0 if used_fallback else 0.0
        trajectory.info["outcome/mean_temperature"] = mean_temp
        trajectory.info["outcome/std_temperature"] = std_temp
        trajectory.info["outcome/vlm_tokens"] = vlm_tokens
        trajectory.info["outcome/vlm_latency_ms"] = vlm_latency

        return EpisodeGrade(
            objective=objective,
            shaping={
                "valid_frac": valid_vlm_frac,
                "format_ok": format_ok_frac,
                "invalid_temps": -0.05 * invalid_temp_count,
            },
        )


def register_temperature_allocation_environment() -> None:
    """Register ``temperature_allocation`` in Halo's environment registry idempotently."""
    register_environment(ENVIRONMENT_NAME, lambda c: TemperatureAllocationEnvironment(**c), override=True)


register_temperature_allocation_environment()
