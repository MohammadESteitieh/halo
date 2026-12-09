"""Async OpenAI-compatible inference client, JSONL logging, and preflight checks."""

import asyncio
import base64
import hashlib
import json
import logging
import random
import struct
import time
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from .parser import FAILURE_REASONS, parse_positive_int

logger = logging.getLogger(__name__)

DEFAULT_PROMPT = (
    "Estimate the total number of jelly beans inside the jar, including beans hidden behind others. "
    "Return one positive integer and nothing else."
)
DEFAULT_MAX_TOKENS = 24
DEFAULT_PILOT_GRID: tuple[float, ...] = (0.0, 0.3, 0.7, 1.0, 1.3)
PREFLIGHT_CAP_ORDER: tuple[float, ...] = (1.3, 1.2, 1.0)
PREFLIGHT_FALLBACK_GRIDS: dict[float, tuple[float, ...]] = {
    1.3: (0.0, 0.3, 0.7, 1.0, 1.3),
    1.2: (0.0, 0.3, 0.7, 1.0, 1.2),
    1.0: (0.0, 0.25, 0.5, 0.75, 1.0),
}
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_RETRYABLE_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})


@dataclass(frozen=True, slots=True)
class ImagePayload:
    """Lossless PNG metadata and base64 data URI for an inference call."""

    sha256: str
    width: int
    height: int
    data_url: str


@dataclass(frozen=True, slots=True)
class DrawSpec:
    """Specification for a single independent n=1 inference draw."""

    split: str
    arm_id: str
    scene_id: str
    image_path: str
    temperature: float
    draw_idx: int
    prompt: str | None = None


@dataclass(frozen=True, slots=True)
class TemperaturePreflightStats:
    """Validity, truncation, and diversity metrics for one preflight temperature."""

    temperature: float
    total_draws: int
    valid_count: int
    truncated_count: int
    valid_rate: float
    truncated_rate: float
    duplicate_rate: float
    all_identical_scene_rate: float
    failure_counts: dict[str, int]


@dataclass(frozen=True, slots=True)
class PreflightEvaluation:
    """Outcome of evaluating preflight logs for a candidate temperature grid."""

    t_cap: float
    grid: tuple[float, ...]
    passed: bool
    per_temperature: dict[float, TemperaturePreflightStats]
    failed_temperatures: tuple[float, ...]
    t0_duplicate_rate: float | None
    reasons: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class PreflightSelectionResult:
    """Outcome of running the 1.3 -> 1.2 -> 1.0 preflight cap fallback ladder."""

    passed: bool
    selected_t_cap: float | None
    selected_grid: tuple[float, ...]
    evaluations: tuple[PreflightEvaluation, ...]
    halted_reason: str | None = None


def hash_prompt(prompt: str) -> str:
    """Return the SHA-256 hex digest of the exact prompt text."""
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def canonical_temperature(temperature: float) -> float:
    """Round a sampling temperature to 6 decimal places for stable keying."""
    return round(float(temperature), 6)


def deterministic_seed(
    split: str,
    scene_id: str,
    arm_id: str,
    temperature: float,
    draw_idx: int,
) -> int:
    """Return a deterministic 31-bit non-negative seed via SHA-256 mod ``2**31 - 1``."""
    key = f"{split}|{scene_id}|{arm_id}|{float(temperature):.6f}|{int(draw_idx)}"
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % (2**31 - 1)


def draw_record_key(
    split: str,
    arm_id: str,
    scene_id: str,
    temperature: float,
    draw_idx: int,
) -> tuple[str, str, str, float, int]:
    """Return the unique deduplication and resume key for one draw record."""
    return (
        str(split),
        str(arm_id),
        str(scene_id),
        canonical_temperature(temperature),
        int(draw_idx),
    )


def load_lossless_png(
    image_path: str | Path | None = None,
    *,
    image_bytes: bytes | None = None,
) -> ImagePayload:
    """Read raw PNG bytes without re-encoding and extract SHA-256 and pixel dimensions."""
    if image_bytes is None:
        if image_path is None:
            raise ValueError("Either image_path or image_bytes must be provided.")
        raw = Path(image_path).read_bytes()
    else:
        raw = image_bytes
    if len(raw) < 24 or raw[:8] != _PNG_SIGNATURE or raw[12:16] != b"IHDR":
        raise ValueError(f"Expected a valid lossless PNG image, got invalid header for {image_path!r}.")
    width, height = struct.unpack(">II", raw[16:24])
    digest = hashlib.sha256(raw).hexdigest()
    b64 = base64.b64encode(raw).decode("ascii")
    return ImagePayload(
        sha256=digest,
        width=int(width),
        height=int(height),
        data_url=f"data:image/png;base64,{b64}",
    )


def build_extra_body(*, disable_thinking: bool = False) -> dict[str, Any]:
    """Build vLLM/SGLang sampling overrides that bypass model ``generation_config.json`` defaults."""
    extra: dict[str, Any] = {
        "top_k": -1,
        "min_p": 0.0,
        "repetition_penalty": 1.0,
    }
    if disable_thinking:
        extra["chat_template_kwargs"] = {"enable_thinking": False}
    return extra


def build_chat_completion_payload(
    *,
    model: str,
    image_data_url: str,
    temperature: float,
    seed: int,
    prompt: str = DEFAULT_PROMPT,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    disable_thinking: bool = False,
) -> dict[str, Any]:
    """Build an OpenAI ``/v1/chat/completions`` HTTP JSON payload with explicit decoding settings."""
    extra_body = build_extra_body(disable_thinking=disable_thinking)
    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": image_data_url}},
                    {"type": "text", "text": prompt},
                ],
            }
        ],
        "n": 1,
        "temperature": float(temperature),
        "top_p": 1.0,
        "presence_penalty": 0.0,
        "frequency_penalty": 0.0,
        "max_tokens": int(max_tokens),
        "seed": int(seed),
    }
    payload.update(extra_body)
    return payload


def extract_decoding_settings(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Return the serialized decoding hyperparameters from a chat-completion payload."""
    keys = (
        "n",
        "temperature",
        "top_p",
        "presence_penalty",
        "frequency_penalty",
        "max_tokens",
        "top_k",
        "min_p",
        "repetition_penalty",
        "chat_template_kwargs",
    )
    return {key: payload[key] for key in keys if key in payload}


def shuffle_draw_specs(specs: Sequence[DrawSpec], shuffle_seed: int = 0) -> list[DrawSpec]:
    """Deterministically randomize execution order across ``(scene, T, draw_idx)``."""
    ordered = sorted(
        specs,
        key=lambda spec: (
            spec.split,
            spec.arm_id,
            spec.scene_id,
            canonical_temperature(spec.temperature),
            spec.draw_idx,
        ),
    )
    rng = random.Random(shuffle_seed)
    rng.shuffle(ordered)
    return ordered


def load_existing_draws(
    jsonl_path: Path,
) -> tuple[list[dict[str, Any]], dict[tuple[str, str, str, float, int], dict[str, Any]]]:
    """Load existing JSONL draw records and index them by resume key."""
    if not jsonl_path.exists():
        return [], {}
    records: list[dict[str, Any]] = []
    by_key: dict[tuple[str, str, str, float, int], dict[str, Any]] = {}
    with jsonl_path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                record = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Malformed JSONL record in {jsonl_path} at line {line_no}: {exc}") from exc
            key = draw_record_key(
                record["split"],
                record["arm_id"],
                record["scene_id"],
                record["T"],
                record["draw_idx"],
            )
            if key not in by_key:
                records.append(record)
            by_key[key] = record
    return records, by_key


def _extract_choice_content(choice: Mapping[str, Any]) -> str:
    """Extract string message content from an OpenAI chat completion choice."""
    message = choice.get("message") or {}
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, Mapping) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "".join(parts)
    return ""


@dataclass(slots=True)
class AsyncInferenceClient:
    """Async httpx client for frozen n=1 VLM jar estimation and JSONL logging."""

    base_url: str
    model_id: str
    checkpoint_revision: str = "unknown"
    container_digest: str = "unknown"
    disable_thinking: bool = False
    prompt: str = DEFAULT_PROMPT
    max_tokens: int = DEFAULT_MAX_TOKENS
    timeout_s: float = 120.0
    max_concurrency: int = 16
    max_retries: int = 3
    retry_backoff_s: float = 0.5
    api_key: str | None = None
    transport: httpx.AsyncBaseTransport | None = None
    _image_cache: dict[str, ImagePayload] = field(default_factory=dict, init=False, repr=False)

    def _get_image_payload(self, image_path: str | Path) -> ImagePayload:
        resolved = str(Path(image_path).resolve())
        cached = self._image_cache.get(resolved)
        if cached is None:
            cached = load_lossless_png(resolved)
            self._image_cache[resolved] = cached
        return cached

    def _build_headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    async def infer_single_draw(
        self,
        spec: DrawSpec,
        http_client: httpx.AsyncClient,
        *,
        image_bytes: bytes | None = None,
    ) -> dict[str, Any]:
        """Issue one independent n=1 completion call and return a full structured record."""
        image_payload = (
            load_lossless_png(image_bytes=image_bytes)
            if image_bytes is not None
            else self._get_image_payload(spec.image_path)
        )
        seed = deterministic_seed(
            spec.split,
            spec.scene_id,
            spec.arm_id,
            spec.temperature,
            spec.draw_idx,
        )
        prompt_used = spec.prompt or self.prompt
        payload = build_chat_completion_payload(
            model=self.model_id,
            image_data_url=image_payload.data_url,
            temperature=spec.temperature,
            seed=seed,
            prompt=prompt_used,
            max_tokens=self.max_tokens,
            disable_thinking=self.disable_thinking,
        )
        endpoint = f"{self.base_url.rstrip('/')}/v1/chat/completions"

        last_exc: Exception | None = None
        response: httpx.Response | None = None
        latency_ms = 0.0
        for attempt in range(self.max_retries + 1):
            start = time.perf_counter()
            try:
                response = await http_client.post(endpoint, json=payload, headers=self._build_headers())
                if response.status_code in _RETRYABLE_STATUS_CODES and attempt < self.max_retries:
                    delay = self.retry_backoff_s * (2**attempt)
                    logger.warning(
                        "Retryable HTTP %d for scene=%s T=%.3f draw=%d; sleeping %.2fs",
                        response.status_code,
                        spec.scene_id,
                        spec.temperature,
                        spec.draw_idx,
                        delay,
                    )
                    await asyncio.sleep(delay)
                    continue
                response.raise_for_status()
                latency_ms = (time.perf_counter() - start) * 1000.0
                break
            except (httpx.TransportError, httpx.TimeoutException) as exc:
                last_exc = exc
                if attempt >= self.max_retries:
                    raise
                delay = self.retry_backoff_s * (2**attempt)
                logger.warning(
                    "Transport error (%s) for scene=%s T=%.3f draw=%d; sleeping %.2fs",
                    exc,
                    spec.scene_id,
                    spec.temperature,
                    spec.draw_idx,
                    delay,
                )
                await asyncio.sleep(delay)

        if response is None:
            raise RuntimeError(f"Inference request failed with no response: {last_exc}")
        body = response.json()
        choices = body.get("choices") or []
        if not choices:
            raise ValueError(f"Completion response missing choices for scene={spec.scene_id}: {body!r}")
        choice = choices[0]
        raw_text = _extract_choice_content(choice)
        finish_reason = choice.get("finish_reason")
        stop_reason = choice.get("stop_reason")
        usage = body.get("usage") or {}
        parsed = parse_positive_int(
            raw_text,
            finish_reason,
            stop_reason=stop_reason,
            completion_tokens=usage.get("completion_tokens"),
            max_tokens=self.max_tokens,
        )
        return {
            "scene_id": spec.scene_id,
            "split": spec.split,
            "arm_id": spec.arm_id,
            "T": canonical_temperature(spec.temperature),
            "draw_idx": int(spec.draw_idx),
            "prompt_hash": hash_prompt(prompt_used),
            "image_sha256": image_payload.sha256,
            "image_width": image_payload.width,
            "image_height": image_payload.height,
            "model_id": self.model_id,
            "checkpoint_revision": self.checkpoint_revision,
            "container_digest": self.container_digest,
            "decoding_settings": extract_decoding_settings(payload),
            "seed": seed,
            "raw_text": raw_text,
            "finish_reason": finish_reason,
            "parsed_count": parsed.parsed_count,
            "valid": parsed.valid,
            "failure_reason": parsed.failure_reason,
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "latency_ms": round(latency_ms, 3),
        }

    async def run_draws(
        self,
        specs: Sequence[DrawSpec],
        output_jsonl: Path | str | None = None,
        *,
        shuffle_seed: int = 0,
        resume: bool = True,
    ) -> list[dict[str, Any]]:
        """Execute missing draws in shuffled order and append records safely to JSONL."""
        out_path = Path(output_jsonl) if output_jsonl is not None else None
        existing_by_key: dict[tuple[str, str, str, float, int], dict[str, Any]] = {}
        if out_path is not None:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            if resume and out_path.exists():
                _, existing_by_key = load_existing_draws(out_path)

        pending: list[DrawSpec] = []
        seen_pending: set[tuple[str, str, str, float, int]] = set()
        for spec in specs:
            key = draw_record_key(spec.split, spec.arm_id, spec.scene_id, spec.temperature, spec.draw_idx)
            if key in existing_by_key or key in seen_pending:
                continue
            seen_pending.add(key)
            pending.append(spec)

        if pending:
            shuffled = shuffle_draw_specs(pending, shuffle_seed=shuffle_seed)
            semaphore = asyncio.Semaphore(max(1, self.max_concurrency))
            write_lock = asyncio.Lock()
            client_kwargs: dict[str, Any] = {"timeout": self.timeout_s}
            if self.transport is not None:
                client_kwargs["transport"] = self.transport

            file_handle = out_path.open("a", encoding="utf-8") if out_path is not None else None
            try:
                async with httpx.AsyncClient(**client_kwargs) as http_client:

                    async def _execute_one(spec: DrawSpec) -> None:
                        async with semaphore:
                            record = await self.infer_single_draw(spec, http_client)
                        key = draw_record_key(
                            record["split"],
                            record["arm_id"],
                            record["scene_id"],
                            record["T"],
                            record["draw_idx"],
                        )
                        async with write_lock:
                            existing_by_key[key] = record
                            if file_handle is not None:
                                file_handle.write(json.dumps(record, sort_keys=False) + "\n")
                                file_handle.flush()

                    await asyncio.gather(*(_execute_one(spec) for spec in shuffled))
            finally:
                if file_handle is not None:
                    file_handle.close()

        return [
            existing_by_key[draw_record_key(s.split, s.arm_id, s.scene_id, s.temperature, s.draw_idx)]
            for s in specs
        ]


def _compute_duplicate_metrics(records: Sequence[Mapping[str, Any]]) -> tuple[float, float]:
    """Compute within-scene repeat rate and all-identical-scene fraction."""
    by_scene: dict[str, list[str]] = defaultdict(list)
    for rec in records:
        token = str(rec["parsed_count"]) if rec.get("valid") else str(rec.get("raw_text") or "").strip()
        by_scene[str(rec["scene_id"])].append(token)
    repeats = 0
    possible_repeats = 0
    multi_draw_scenes = 0
    all_identical_scenes = 0
    for values in by_scene.values():
        if len(values) <= 1:
            continue
        multi_draw_scenes += 1
        unique_count = len(set(values))
        repeats += len(values) - unique_count
        possible_repeats += len(values) - 1
        if unique_count == 1:
            all_identical_scenes += 1
    duplicate_rate = (repeats / possible_repeats) if possible_repeats > 0 else 0.0
    all_identical_rate = (all_identical_scenes / multi_draw_scenes) if multi_draw_scenes > 0 else 0.0
    return duplicate_rate, all_identical_rate


def evaluate_preflight(
    records: Sequence[Mapping[str, Any]],
    expected_grid: Sequence[float] | None = None,
    *,
    min_valid_rate: float = 0.95,
    max_truncated_rate: float = 0.025,
    diversity_temp_threshold: float = 0.7,
) -> PreflightEvaluation:
    """Evaluate preflight records strictly on validity, truncation, and stochastic diversity."""
    by_temp: dict[float, list[Mapping[str, Any]]] = defaultdict(list)
    for rec in records:
        by_temp[canonical_temperature(float(rec["T"]))].append(rec)

    if expected_grid is None:
        grid = tuple(sorted(by_temp.keys()))
    else:
        grid = tuple(canonical_temperature(t) for t in expected_grid)

    if not grid:
        raise ValueError("Cannot evaluate preflight on an empty grid or record set.")

    t_cap = max(grid)
    per_temperature: dict[float, TemperaturePreflightStats] = {}
    failed_temperatures: list[float] = []
    reasons: list[str] = []

    for temp in grid:
        temp_records = by_temp.get(temp, [])
        total = len(temp_records)
        if total == 0:
            per_temperature[temp] = TemperaturePreflightStats(
                temperature=temp,
                total_draws=0,
                valid_count=0,
                truncated_count=0,
                valid_rate=0.0,
                truncated_rate=0.0,
                duplicate_rate=0.0,
                all_identical_scene_rate=0.0,
                failure_counts=dict.fromkeys(FAILURE_REASONS, 0),
            )
            failed_temperatures.append(temp)
            reasons.append(f"T={temp:.2f}: missing preflight draws (0 responses).")
            continue

        valid_count = sum(1 for rec in temp_records if bool(rec.get("valid")))
        truncated_count = sum(
            1
            for rec in temp_records
            if rec.get("failure_reason") == "truncated" or rec.get("finish_reason") == "length"
        )
        valid_rate = valid_count / total
        truncated_rate = truncated_count / total
        duplicate_rate, all_identical_rate = _compute_duplicate_metrics(temp_records)
        failure_counts = dict.fromkeys(FAILURE_REASONS, 0)
        for rec in temp_records:
            reason = str(rec.get("failure_reason") or "none")
            failure_counts[reason] = failure_counts.get(reason, 0) + 1

        per_temperature[temp] = TemperaturePreflightStats(
            temperature=temp,
            total_draws=total,
            valid_count=valid_count,
            truncated_count=truncated_count,
            valid_rate=valid_rate,
            truncated_rate=truncated_rate,
            duplicate_rate=duplicate_rate,
            all_identical_scene_rate=all_identical_rate,
            failure_counts=failure_counts,
        )

        temp_failed = False
        if valid_rate + 1e-12 < min_valid_rate:
            temp_failed = True
            reasons.append(
                f"T={temp:.2f}: valid_rate={valid_rate:.3f} ({valid_count}/{total}) < {min_valid_rate:.3f}."
            )
        if truncated_rate - 1e-12 > max_truncated_rate:
            temp_failed = True
            reasons.append(
                f"T={temp:.2f}: truncated_rate={truncated_rate:.3f} ({truncated_count}/{total}) "
                f"> {max_truncated_rate:.3f}."
            )
        has_multi_draws = any(
            sum(1 for rec in temp_records if rec.get("scene_id") == sid) > 1
            for sid in {rec.get("scene_id") for rec in temp_records}
        )
        if temp + 1e-9 >= diversity_temp_threshold and has_multi_draws and duplicate_rate >= 1.0 - 1e-12:
            temp_failed = True
            reasons.append(
                f"T={temp:.2f}: degenerate zero stochastic diversity (duplicate_rate={duplicate_rate:.3f})."
            )
        if temp_failed:
            failed_temperatures.append(temp)

    t0_stats = per_temperature.get(0.0)
    t0_duplicate_rate = t0_stats.duplicate_rate if t0_stats is not None else None
    passed = len(failed_temperatures) == 0
    return PreflightEvaluation(
        t_cap=t_cap,
        grid=grid,
        passed=passed,
        per_temperature=per_temperature,
        failed_temperatures=tuple(failed_temperatures),
        t0_duplicate_rate=t0_duplicate_rate,
        reasons=tuple(reasons),
    )


def choose_preflight_cap(
    evaluations_by_cap: Mapping[float, PreflightEvaluation],
) -> tuple[float | None, tuple[float, ...], tuple[PreflightEvaluation, ...]]:
    """Select the highest passing ``T_cap`` along ``1.3 -> 1.2 -> 1.0``."""
    history: list[PreflightEvaluation] = []
    for cap in PREFLIGHT_CAP_ORDER:
        key = canonical_temperature(cap)
        if key not in evaluations_by_cap:
            continue
        evaluation = evaluations_by_cap[key]
        history.append(evaluation)
        if evaluation.passed:
            return cap, PREFLIGHT_FALLBACK_GRIDS[cap], tuple(history)
    return None, (), tuple(history)


def build_grid_draw_specs(
    scenes: Iterable[Mapping[str, Any]],
    grid: Sequence[float],
    *,
    split: str,
    arm_id: str,
    draws_per_setting: int,
) -> list[DrawSpec]:
    """Create DrawSpecs across every ``(scene, T, draw_idx)`` in a grid."""
    specs: list[DrawSpec] = []
    for scene in scenes:
        scene_id = str(scene["scene_id"])
        image_path = str(scene["image_path"])
        for temp in grid:
            for draw_idx in range(draws_per_setting):
                specs.append(
                    DrawSpec(
                        split=split,
                        arm_id=arm_id,
                        scene_id=scene_id,
                        image_path=image_path,
                        temperature=canonical_temperature(temp),
                        draw_idx=draw_idx,
                    )
                )
    return specs


async def run_preflight_with_fallback(
    client: AsyncInferenceClient,
    scenes: Sequence[Mapping[str, Any]],
    output_jsonl: Path | str | None = None,
    *,
    split: str = "preflight",
    arm_id: str = "preflight",
    draws_per_setting: int = 4,
    shuffle_seed: int = 0,
    min_valid_rate: float = 0.95,
    max_truncated_rate: float = 0.025,
    fallback_only_on_cap: bool = True,
) -> PreflightSelectionResult:
    """Execute preflight with ``1.3 -> 1.2 -> 1.0`` cap fallback based solely on validity/runtime."""
    evaluations: list[PreflightEvaluation] = []
    for cap in PREFLIGHT_CAP_ORDER:
        grid = PREFLIGHT_FALLBACK_GRIDS[cap]
        specs = build_grid_draw_specs(
            scenes,
            grid,
            split=split,
            arm_id=arm_id,
            draws_per_setting=draws_per_setting,
        )
        records = await client.run_draws(specs, output_jsonl=output_jsonl, shuffle_seed=shuffle_seed, resume=True)
        evaluation = evaluate_preflight(
            records,
            expected_grid=grid,
            min_valid_rate=min_valid_rate,
            max_truncated_rate=max_truncated_rate,
        )
        evaluations.append(evaluation)
        if evaluation.passed:
            return PreflightSelectionResult(
                passed=True,
                selected_t_cap=cap,
                selected_grid=grid,
                evaluations=tuple(evaluations),
                halted_reason=None,
            )
        if fallback_only_on_cap and any(t < cap - 1e-9 for t in evaluation.failed_temperatures):
            return PreflightSelectionResult(
                passed=False,
                selected_t_cap=None,
                selected_grid=(),
                evaluations=tuple(evaluations),
                halted_reason=(
                    f"Lower temperature(s) {evaluation.failed_temperatures} failed during T_cap={cap:.2f}; "
                    "diagnose prompt, template, or engine before running the pilot."
                ),
            )
    return PreflightSelectionResult(
        passed=False,
        selected_t_cap=None,
        selected_grid=(),
        evaluations=tuple(evaluations),
        halted_reason="T_cap=1.0 failed preflight criteria; halt and revise setup before running the pilot.",
    )
