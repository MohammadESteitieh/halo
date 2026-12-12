"""Halo Async-GRPO closed-loop counting orchestrator and generative synthesizer over a frozen VLM."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import io
import json
import logging
import math
import re
import statistics
import time
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import httpx
from PIL import Image, ImageDraw, ImageFont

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

ENVIRONMENT_NAME = "counting_orchestrator"

VALID_STRATEGIES = (
    "volumetric_cot",
    "packing_geometry_cot",
    "grid_subcount",
    "verify_recount",
    "direct",
)
_STRATEGY_SET = frozenset(VALID_STRATEGIES)

VLM_COT_MAX_TOKENS = 640
VLM_DIRECT_MAX_TOKENS = 24
VLM_COT_MIN_P = 0.05
VLM_WINDOW_SIZE = 16
VLM_TOP_P = 1.0
VLM_TOP_K = -1
VLM_REPETITION_PENALTY = 1.0
VLM_PRESENCE_PENALTY = 0.0
VLM_FREQUENCY_PENALTY = 0.0

OUTCOME_METRIC_KEYS = (
    "outcome/loss_log10_sq",
    "outcome/mae_beans",
    "outcome/used_fallback",
    "outcome/num_vlm_calls",
    "outcome/valid_vlm_calls",
    "outcome/vlm_tokens",
    "outcome/vlm_latency_ms",
    "outcome/finalized",
    "outcome/unique_strategies",
    "outcome/mean_temperature",
    "outcome/early_finalize_refusals",
)

_RETRYABLE_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})
_DIRECT_INT_RE = re.compile(r"^[0-9]+$")
_FINAL_LINE_RE = re.compile(r"^FINAL_COUNT:\s*([0-9]+)$")
_RELAXED_INT_RE = re.compile(r"\b([0-9]+)\b")
_JSON_OBJ_RE = re.compile(r"\{[^{}]*\}")
_HAS_DIGIT_RE = re.compile(r"[0-9]")
_DIGITS_ONLY_RE = re.compile(r"[0-9]+")
_LEADING_WS_DIGITS_RE = re.compile(r"\s+[0-9]+")
_WS_WRAPPED_DIGITS_RE = re.compile(r"\s*[0-9]+\s*")


@dataclass(frozen=True)
class ParsedControllerAction:
    """Result of parsing one orchestrator turn JSON action."""

    action_type: str  # "query" | "finalize"
    strategy: str | None = None
    temperature: float | None = None
    in_range: bool = True
    final_count: int | None = None
    format_ok: bool = True
    parse_error: str | None = None


@dataclass(frozen=True)
class ParsedVLMResponse:
    """Strict parse outcome for one frozen VLM response."""

    guess: int | None
    valid: bool
    failure_reason: str | None = None
    relaxed_guess: int | None = None


@dataclass(frozen=True)
class VLMCallResult:
    """Raw completion, token count, latency, and DeepConf/Self-Certainty logprob metrics."""

    raw_text: str
    finish_reason: str | None
    completion_tokens: int
    latency_ms: float
    logprobs_present: bool
    num_scored_tokens: int
    bottom10_conf: float | None
    lowest_group_conf: float | None
    tail_conf: float | None
    mean_conf: float | None
    self_certainty_top5: float | None
    answer_token_prob: float | None
    answer_token_mean_conf: float | None


class VLMServerError(RuntimeError):
    """Raised when the frozen VLM server fails after bounded retries."""


def normalize_v1_base_url(base_url: str) -> str:
    """Normalize an OpenAI-compatible server base URL so it ends with ``/v1``."""
    stripped = base_url.strip().rstrip("/")
    return stripped if stripped.endswith("/v1") else f"{stripped}/v1"


def compute_orchestrator_vlm_seed(
    split: str,
    scene_id: str,
    arm_id: str,
    strategy: str,
    view: str,
    temperature: float,
    draw_idx: int,
) -> int:
    """Compute a deterministic 31-bit integer seed ``H(split, scene_id, arm_id, strategy, view, T, draw_idx)``."""
    payload = f"{split}|{scene_id}|{arm_id}|{strategy}|{view}|{float(temperature):.6f}|{int(draw_idx)}"
    digest = hashlib.sha256(payload.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") >> 1


def build_orchestrator_system_prompt(*, t_cap: float = 0.8, max_vlm_calls: int = 5) -> str:
    """System prompt teaching Qwen3-4B the 4D query/finalize orchestrator + synthesizer role."""
    strats = ", ".join(VALID_STRATEGIES)
    return (
        "You are an adaptive visual-counting orchestrator and verifier controlling a frozen VLM.\n"
        f"You have a maximum budget of {max_vlm_calls} VLM queries per scene with sampling temperature T in [0.0, {t_cap:.1f}].\n"
        f"Available strategies: {strats}.\n"
        "- volumetric_cot: counts visible front items and estimates hidden interior depth layers if inside a 3D container.\n"
        "- packing_geometry_cot: estimates horizontal cross-section x height x random packing density or regional occupancy.\n"
        "- grid_subcount: overlays a 2x2 Q1..Q4 quadrant grid and sums surface + interior subcounts without verbose item lists.\n"
        "- verify_recount: concisely audits prior numeric estimates for double-counting or hidden-layer omissions.\n"
        "- direct: low-token baseline direct integer count.\n"
        "You may inspect candidate estimates, reasoning summaries, and logprob confidence scores "
        "(higher bottom10_conf, higher lowest_group_conf, and higher ans_prob mean sharper model confidence), "
        "query complementary strategies when estimates disagree or look uncertain, or finalize early once confident "
        "(after at least 1 VLM query).\n"
        "On EVERY turn output ONLY a single valid JSON object with no prose or markdown fences:\n"
        f'- Query: {{"action": "query", "strategy": "<strategy>", "temperature": <float in [0.0, {t_cap:.1f}]>}}\n'
        '- Finalize (only after >= 1 VLM query): {"action": "finalize", "final_count": <positive integer>}'
    )


def build_strategy_vlm_prompt(
    *,
    strategy: str,
    domain: str,
    target_description: str,
    prior_valid_guesses: Sequence[int] = (),
) -> tuple[str, str, int]:
    """Return ``(view, prompt_text, max_tokens)`` for a validated Phase 5 strategy."""
    desc = target_description.strip() or "items in this scene"
    if strategy == "direct":
        prompt = f"Estimate the total number of {desc}. Return one positive integer and nothing else."
        return "full", prompt, VLM_DIRECT_MAX_TOKENS

    if strategy == "volumetric_cot":
        if domain == "jar_3d":
            lines = [
                f"Estimate the total number of {desc}.",
                "Work through three brief steps:",
                "1. Estimate how many beans are visible on the front surface.",
                "2. Estimate the jar's depth in bean layers and hidden interior beans behind the surface.",
                "3. Sum visible and hidden interior beans into the total count.",
                "Keep your explanation under 120 words and end with one final line:",
                "FINAL_COUNT: <positive integer>",
            ]
        else:
            lines = [
                f"Estimate the total number of {desc}.",
                "Work through three brief steps:",
                "1. Scan foreground, midground, and background clusters to note object density.",
                "2. Count clearly separated items plus partially occluded visible instances without double-counting.",
                "3. Sum the cluster counts into the total visible count.",
                "Keep your explanation under 120 words and end with one final line:",
                "FINAL_COUNT: <positive integer>",
            ]
        return "full", "\n".join(lines), VLM_COT_MAX_TOKENS

    if strategy == "packing_geometry_cot":
        if domain == "jar_3d":
            lines = [
                f"Estimate the total number of {desc} using 3D physical packing geometry.",
                "Work through three brief steps:",
                "1. Estimate container width W and depth D in bean widths; compute cross-section pi*(W/2)*(D/2) "
                "(do not double-multiply pi by 0.78), then multiply by ~0.64 realistic random packing efficiency and wall voids.",
                "2. Estimate the filled height H in stacked bean layers from jar floor to top surface (exclude empty headroom).",
                "3. Compute filled slice * H (adjusting for neck taper) and sanity-check against visible front count.",
                "Keep your explanation under 120 words and end with one final line:",
                "FINAL_COUNT: <positive integer>",
            ]
        else:
            lines = [
                f"Estimate the total number of {desc} using spatial occupancy and spacing.",
                "Work through three brief steps:",
                "1. Identify which sub-regions contain objects and exclude empty background area.",
                "2. Count a representative patch carefully and gauge total occupied area in patch equivalents, "
                "accounting for overlap and scale changes between front and back.",
                "3. Sanity-check the implied total directly against visible instances so you do not extrapolate over empty space.",
                "Keep your explanation under 120 words and end with one final line:",
                "FINAL_COUNT: <positive integer>",
            ]
        return "full", "\n".join(lines), VLM_COT_MAX_TOKENS

    if strategy == "grid_subcount":
        if domain == "jar_3d":
            lines = [
                f"A 2x2 grid splits this image into Q1 (top-left), Q2 (top-right), Q3 (bottom-left), Q4 (bottom-right) to count {desc}.",
                "Do NOT list individual object colors, shapes, or positions.",
                "Write at most 4 short lines (under 100 words total):",
                "- Q1, Q2, Q3, Q4 visible counts (boundary items assigned strictly to their center quadrant)",
                "- Visible sum = Q1 + Q2 + Q3 + Q4",
                "- Hidden interior depth adjustment inside the 3D jar behind occupied quadrants",
                "- FINAL_COUNT: <positive integer>",
            ]
        else:
            lines = [
                f"A 2x2 grid splits this image into Q1 (top-left), Q2 (top-right), Q3 (bottom-left), Q4 (bottom-right) to count {desc}.",
                "Do NOT list individual object colors, shapes, or positions.",
                "Write at most 4 short lines (under 100 words total):",
                "- Q1, Q2, Q3, Q4 visible counts (boundary items assigned strictly to their center quadrant; include partially occluded objects once)",
                "- Sanity check against border double-counting",
                "- FINAL_COUNT: <positive integer>",
            ]
        return "grid_2x2", "\n".join(lines), VLM_COT_MAX_TOKENS

    if strategy == "verify_recount":
        if prior_valid_guesses:
            prior_str = ", ".join(str(g) for g in prior_valid_guesses)
            lead = f"Prior numeric estimates for {desc}: [{prior_str}]."
        else:
            lead = f"Perform an independent verification count for {desc}."
        lines = [
            lead,
            "Write at most 3 concise bullets (under 80 words total, no markdown headers):",
            "- Check whether prior estimates undercounted hidden interior depth or partially occluded items.",
            "- Check whether geometry extrapolated over empty regions or double-counted quadrant edges.",
            "- State the verified count cleanly.",
            "End with one final line: FINAL_COUNT: <positive integer>",
        ]
        return "full", "\n".join(lines), VLM_COT_MAX_TOKENS

    raise ValueError(f"Unknown counting strategy: {strategy!r}")


def _load_pil_font(size: int = 18) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


@lru_cache(maxsize=512)
def get_view_image_base64(image_path: str, view: str) -> str:
    """Return cached base64-encoded PNG bytes for ``view in {'full', 'grid_2x2'}``."""
    path = Path(image_path)
    if view == "full":
        return base64.b64encode(path.read_bytes()).decode("ascii")
    if view != "grid_2x2":
        raise ValueError(f"Unsupported visual view: {view!r}")

    with Image.open(path) as im:
        canvas = im.convert("RGB")
        w, h = canvas.size
        draw = ImageDraw.Draw(canvas)
        mid_x, mid_y = w // 2, h // 2
        draw.line([(mid_x, 0), (mid_x, h)], fill=(0, 0, 0), width=4)
        draw.line([(0, mid_y), (w, mid_y)], fill=(0, 0, 0), width=4)
        draw.line([(mid_x, 0), (mid_x, h)], fill=(0, 255, 255), width=2)
        draw.line([(0, mid_y), (w, mid_y)], fill=(0, 255, 255), width=2)
        font = _load_pil_font(18)
        for label, (x0, y0) in (("Q1", (8, 8)), ("Q2", (w - 48, 8)), ("Q3", (8, h - 32)), ("Q4", (w - 48, h - 32))):
            draw.rectangle([x0, y0, x0 + 40, y0 + 24], fill=(10, 14, 20), outline=(0, 255, 255), width=1)
            draw.text((x0 + 8, y0 + 3), label, fill=(0, 255, 255), font=font)
        buf = io.BytesIO()
        canvas.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("ascii")


def parse_orchestrator_action(
    raw_action: str,
    *,
    t_cap: float = 0.8,
    default_strategy: str = "volumetric_cot",
    default_temperature: float = 0.7,
) -> ParsedControllerAction:
    """Strictly parse query/finalize JSON objects, with safe bounded recovery and ``format_ok`` tracking."""
    raw = raw_action.strip()
    clamped_default_t = min(max(float(default_temperature), 0.0), t_cap)

    def _interpret_dict(obj: dict[str, Any], *, strict: bool) -> ParsedControllerAction | None:
        act = obj.get("action")
        if act == "query":
            keys_ok = set(obj.keys()) == {"action", "strategy", "temperature"}
            raw_strat = str(obj.get("strategy") or "").strip().lower()
            strat_ok = raw_strat in _STRATEGY_SET
            raw_t = obj.get("temperature")
            t_is_num = not isinstance(raw_t, bool) and isinstance(raw_t, (int, float)) and math.isfinite(float(raw_t))
            if not strat_ok and not t_is_num:
                return None
            strat = raw_strat if strat_ok else default_strategy
            if t_is_num:
                t_val = float(raw_t)
                in_range = 0.0 <= t_val <= t_cap
                clamped_t = min(max(t_val, 0.0), t_cap)
            else:
                t_val = clamped_default_t
                in_range = False
                clamped_t = clamped_default_t
            fmt_ok = bool(strict and keys_ok and strat_ok)
            err = None if (fmt_ok and in_range) else ("out_of_range" if fmt_ok else "non_canonical_query")
            return ParsedControllerAction(
                action_type="query",
                strategy=strat,
                temperature=clamped_t,
                in_range=in_range,
                format_ok=fmt_ok,
                parse_error=err,
            )

        if act == "finalize":
            keys_ok = set(obj.keys()) == {"action", "final_count"}
            fc = obj.get("final_count")
            if isinstance(fc, bool) or not isinstance(fc, (int, float)) or not math.isfinite(float(fc)):
                return None
            fc_int = int(round(float(fc)))
            in_range = fc_int >= 1 and abs(float(fc) - float(fc_int)) < 1e-6
            clamped_fc = max(1, fc_int)
            fmt_ok = bool(strict and keys_ok)
            err = None if (fmt_ok and in_range) else "invalid_final_count"
            return ParsedControllerAction(
                action_type="finalize",
                final_count=clamped_fc,
                in_range=in_range,
                format_ok=fmt_ok,
                parse_error=err,
            )

        # Backwards compatibility or minor schema slip {"temperature": x} -> query volumetric_cot
        if "temperature" in obj and act is None:
            raw_t = obj.get("temperature")
            if not isinstance(raw_t, bool) and isinstance(raw_t, (int, float)) and math.isfinite(float(raw_t)):
                t_val = float(raw_t)
                return ParsedControllerAction(
                    action_type="query",
                    strategy=default_strategy,
                    temperature=min(max(t_val, 0.0), t_cap),
                    in_range=0.0 <= t_val <= t_cap,
                    format_ok=False,
                    parse_error="missing_action_field",
                )
        return None

    if raw.startswith("{") and raw.endswith("}"):
        try:
            parsed_obj = json.loads(raw)
        except json.JSONDecodeError:
            parsed_obj = None
        if isinstance(parsed_obj, dict):
            res = _interpret_dict(parsed_obj, strict=True)
            if res is not None:
                return res

    for match in _JSON_OBJ_RE.finditer(raw):
        try:
            cand = json.loads(match.group(0))
        except json.JSONDecodeError:
            continue
        if isinstance(cand, dict):
            res = _interpret_dict(cand, strict=False)
            if res is not None:
                return res

    # Last-resort text scan (never marked format_ok)
    lower = raw.lower()
    if "finalize" in lower:
        ints = _RELAXED_INT_RE.findall(raw)
        if ints:
            val = max(1, int(ints[-1]))
            return ParsedControllerAction(
                action_type="finalize",
                final_count=val,
                in_range=True,
                format_ok=False,
                parse_error="unstructured_finalize",
            )
    for st in VALID_STRATEGIES:
        if st in lower:
            return ParsedControllerAction(
                action_type="query",
                strategy=st,
                temperature=clamped_default_t,
                in_range=False,
                format_ok=False,
                parse_error="unstructured_strategy",
            )

    return ParsedControllerAction(
        action_type="query",
        strategy=default_strategy,
        temperature=clamped_default_t,
        in_range=False,
        format_ok=False,
        parse_error="unparseable",
    )


def parse_vlm_response(
    raw_text: str | None,
    finish_reason: str | None,
    *,
    strategy: str,
    completion_tokens: int | None = None,
    max_tokens: int,
    allow_zero: bool = False,
) -> ParsedVLMResponse:
    """Strictly parse CoT ``FINAL_COUNT: <int>`` or direct integer VLM replies."""
    min_val = 0 if allow_zero else 1
    trimmed = (raw_text or "").strip()
    relaxed: int | None = None
    if trimmed:
        all_ints = _RELAXED_INT_RE.findall(trimmed)
        if all_ints:
            cand = int(all_ints[-1])
            if cand >= min_val:
                relaxed = cand

    if finish_reason == FINISH_REASON_LENGTH or finish_reason in ENGINE_CUT_FINISH_REASONS:
        return ParsedVLMResponse(guess=None, valid=False, failure_reason="truncated", relaxed_guess=relaxed)
    if completion_tokens is not None and completion_tokens >= max_tokens and finish_reason != "stop":
        return ParsedVLMResponse(guess=None, valid=False, failure_reason="truncated", relaxed_guess=relaxed)
    if finish_reason is not None and finish_reason != "stop":
        return ParsedVLMResponse(
            guess=None, valid=False, failure_reason=f"finish_reason_{finish_reason}", relaxed_guess=relaxed
        )
    if not trimmed:
        return ParsedVLMResponse(guess=None, valid=False, failure_reason="empty", relaxed_guess=None)

    if strategy == "direct":
        if not _DIRECT_INT_RE.fullmatch(trimmed):
            return ParsedVLMResponse(guess=None, valid=False, failure_reason="non_digit", relaxed_guess=relaxed)
        val = int(trimmed)
        if val < min_val:
            return ParsedVLMResponse(guess=None, valid=False, failure_reason="non_positive", relaxed_guess=relaxed)
        return ParsedVLMResponse(guess=val, valid=True, failure_reason=None, relaxed_guess=val)

    lines = [ln.strip() for ln in trimmed.splitlines() if ln.strip()]
    if not lines:
        return ParsedVLMResponse(guess=None, valid=False, failure_reason="empty", relaxed_guess=None)
    m = _FINAL_LINE_RE.fullmatch(lines[-1])
    if m is None:
        return ParsedVLMResponse(guess=None, valid=False, failure_reason="non_digit", relaxed_guess=relaxed)
    val = int(m.group(1))
    if val < min_val:
        return ParsedVLMResponse(guess=None, valid=False, failure_reason="non_positive", relaxed_guess=relaxed)
    return ParsedVLMResponse(guess=val, valid=True, failure_reason=None, relaxed_guess=val)


def _extract_answer_token_metrics(
    entries: Sequence[Mapping[str, Any]],
    token_cs: Sequence[float],
    parsed_count: int | None,
    valid: bool,
) -> tuple[float | None, float | None]:
    if not valid or parsed_count is None or not entries:
        return None, None
    target = str(parsed_count)
    idx = len(entries) - 1
    skipped = 0
    while idx >= 0 and skipped <= 5:
        tok = str(entries[idx].get("token") or "")
        if _HAS_DIGIT_RE.search(tok):
            break
        idx -= 1
        skipped += 1
    if idx < 0:
        return None, None

    collected = ""
    matched_indices: list[int] = []
    started = False
    while idx >= 0:
        tok = str(entries[idx].get("token") or "")
        if not started:
            if not _WS_WRAPPED_DIGITS_RE.fullmatch(tok):
                break
            digits = tok.strip()
            started = True
        else:
            if _DIGITS_ONLY_RE.fullmatch(tok):
                digits = tok
            elif _LEADING_WS_DIGITS_RE.fullmatch(tok):
                digits = tok.lstrip()
            else:
                break
        cand = digits + collected
        if not target.endswith(cand):
            break
        collected = cand
        matched_indices.append(idx)
        if collected == target or _LEADING_WS_DIGITS_RE.fullmatch(tok):
            break
        idx -= 1

    if collected != target or not matched_indices:
        return None, None

    lps: list[float] = []
    cs: list[float] = []
    for i in reversed(matched_indices):
        lp = entries[i].get("logprob")
        if isinstance(lp, (int, float)) and math.isfinite(float(lp)):
            lps.append(float(lp))
        cs.append(float(token_cs[i]))
    if len(lps) != len(matched_indices):
        return None, None
    return float(math.exp(sum(lps))), float(sum(cs) / len(cs))


def extract_vlm_confidences(
    choice: Mapping[str, Any],
    *,
    parsed_count: int | None,
    valid: bool,
    window_size: int = VLM_WINDOW_SIZE,
) -> dict[str, Any]:
    """Compute DeepConf (positive polarity: higher = sharper confidence) & Self-Certainty from vLLM logprobs."""
    empty = {
        "logprobs_present": False,
        "num_scored_tokens": 0,
        "bottom10_conf": None,
        "lowest_group_conf": None,
        "tail_conf": None,
        "mean_conf": None,
        "self_certainty_top5": None,
        "answer_token_prob": None,
        "answer_token_mean_conf": None,
    }
    lp_obj = choice.get("logprobs")
    content = lp_obj.get("content") if isinstance(lp_obj, Mapping) else None
    if not isinstance(content, list) or not content:
        return empty
    entries = [e for e in content if isinstance(e, Mapping)]
    if not entries:
        return empty

    token_cs: list[float] = []
    token_kls: list[float] = []
    for entry in entries:
        raw_lp = entry.get("logprob")
        chosen_lp = float(raw_lp) if isinstance(raw_lp, (int, float)) and math.isfinite(float(raw_lp)) else None
        top_list = entry.get("top_logprobs") or []
        lps = [
            float(t["logprob"])
            for t in top_list
            if isinstance(t, Mapping)
            and isinstance(t.get("logprob"), (int, float))
            and math.isfinite(float(t["logprob"]))
        ]
        k = len(lps)
        if k > 0:
            c_i = -sum(lps) / float(k)
            kl_i = c_i - math.log(float(k))
        else:
            c_i = -chosen_lp if chosen_lp is not None else 0.0
            kl_i = c_i
        token_cs.append(c_i)
        token_kls.append(kl_i)

    n = len(token_cs)
    w = min(window_size, n)
    if n <= w:
        windows = [sum(token_cs) / float(n)]
    else:
        pref = [0.0] * (n + 1)
        for i, val in enumerate(token_cs):
            pref[i + 1] = pref[i] + val
        windows = [(pref[j + w] - pref[j]) / float(w) for j in range(n - w + 1)]

    sorted_wins = sorted(windows)
    m_bot = max(1, int(math.ceil(0.10 * len(sorted_wins))))
    bottom10_conf = sum(sorted_wins[:m_bot]) / float(m_bot)
    lowest_group_conf = sorted_wins[0]
    tail_k = max(1, min(n, max(8, int(math.ceil(0.10 * n)))))
    tail_conf = sum(token_cs[-tail_k:]) / float(tail_k)
    mean_conf = sum(token_cs) / float(n)
    self_certainty_top5 = sum(token_kls) / float(n)
    ans_prob, ans_conf = _extract_answer_token_metrics(entries, token_cs, parsed_count, valid)

    return {
        "logprobs_present": True,
        "num_scored_tokens": n,
        "bottom10_conf": round(bottom10_conf, 4),
        "lowest_group_conf": round(lowest_group_conf, 4),
        "tail_conf": round(tail_conf, 4),
        "mean_conf": round(mean_conf, 4),
        "self_certainty_top5": round(self_certainty_top5, 4),
        "answer_token_prob": round(ans_prob, 4) if ans_prob is not None else None,
        "answer_token_mean_conf": round(ans_conf, 4) if ans_conf is not None else None,
    }


def summarize_vlm_trace(raw_text: str, *, max_chars: int = 180) -> str:
    """Compact reasoning summary stripping final FINAL_COUNT line and newlines."""
    lines = [ln.strip() for ln in (raw_text or "").splitlines() if ln.strip()]
    kept = [ln for ln in lines if not _FINAL_LINE_RE.fullmatch(ln)]
    joined = " ".join(kept) if kept else (lines[0] if lines else "")
    collapsed = re.sub(r"\s+", " ", joined).strip()
    if len(collapsed) <= max_chars:
        return collapsed
    return collapsed[: max_chars - 3].rstrip() + "..."


def compute_log10_median_aggregate(valid_guesses: Sequence[int], fallback_count: float) -> float:
    """Aggregate valid positive guesses by geometric median (``10 ** median(log10(x))``), fallback only on empty."""
    clean = [int(g) for g in valid_guesses if isinstance(g, (int, float)) and not isinstance(g, bool) and g >= 1]
    if not clean:
        return float(fallback_count)
    return float(10.0 ** statistics.median(math.log10(float(g)) for g in clean))


def _compute_log10_iqr(valid_guesses: Sequence[int]) -> float | None:
    if len(valid_guesses) < 2:
        return None
    logs = sorted(math.log10(float(g)) for g in valid_guesses if g >= 1)
    if len(logs) < 2:
        return None
    q75 = logs[(3 * (len(logs) - 1)) // 4]
    q25 = logs[(len(logs) - 1) // 4]
    return float(q75 - q25)


def build_vlm_chat_payload(
    *,
    image_b64: str,
    model: str,
    prompt_text: str,
    temperature: float,
    max_tokens: int,
    seed: int,
    min_p: float = 0.0,
    disable_thinking: bool = False,
) -> dict[str, Any]:
    """Construct the ``/v1/chat/completions`` payload for frozen Qwen3-VL with ``logprobs: True``."""
    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_b64}"}},
                    {"type": "text", "text": prompt_text},
                ],
            }
        ],
        "temperature": float(temperature),
        "top_p": VLM_TOP_P,
        "max_tokens": int(max_tokens),
        "top_k": VLM_TOP_K,
        "min_p": float(min_p),
        "repetition_penalty": VLM_REPETITION_PENALTY,
        "presence_penalty": VLM_PRESENCE_PENALTY,
        "frequency_penalty": VLM_FREQUENCY_PENALTY,
        "logprobs": True,
        "top_logprobs": 5,
        "seed": int(seed),
    }
    if disable_thinking:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    return payload


def _format_query_observation(
    *,
    calls_made: int,
    max_vlm_calls: int,
    t_cap: float,
    turn_records: Sequence[Mapping[str, Any]],
    valid_guesses: Sequence[int],
) -> str:
    latest = turn_records[-1]
    remaining_calls = max_vlm_calls - calls_made
    b10 = f"{latest['bottom10_conf']:.3f}" if latest.get("bottom10_conf") is not None else "NA"
    lg = f"{latest['lowest_group_conf']:.3f}" if latest.get("lowest_group_conf") is not None else "NA"
    ap = f"{latest['answer_token_prob']:.3f}" if latest.get("answer_token_prob") is not None else "NA"
    est = latest["vlm_guess"] if latest.get("vlm_valid") else f"INVALID({latest.get('vlm_failure_reason')})"
    iqr = _compute_log10_iqr(valid_guesses)
    iqr_str = f"{iqr:.4f}" if iqr is not None else "NA"
    med_str = f"{compute_log10_median_aggregate(valid_guesses, 1):.1f}" if valid_guesses else "NA"

    base = (
        f"[VLM Query {calls_made}/{max_vlm_calls}] strategy={latest['strategy']}, T={latest['temperature']:.2f}, "
        f"estimate={est}, bottom10_conf={b10}, lowest_group_conf={lg}, ans_prob={ap}, "
        f'summary="{latest["summary"]}".\n'
        f"Valid estimates={list(valid_guesses)}, geom_median={med_str}, log10_IQR={iqr_str}. "
    )
    if remaining_calls <= 0:
        return (
            base + "VLM query budget exhausted (0 queries left). You MUST finalize now: output ONLY "
            '{"action": "finalize", "final_count": <positive integer>}.'
        )
    strats = "|".join(VALID_STRATEGIES)
    return (
        base + f"Remaining queries={remaining_calls}. Output ONLY "
        f'{{"action": "query", "strategy": "<{strats}>", "temperature": <float in [0.0, {t_cap:.1f}]>}} '
        'OR {"action": "finalize", "final_count": <positive integer>}.'
    )


class CountingOrchestratorEnvironment(AsyncEnvironmentBase):
    """Multi-turn closed-loop Async-GRPO orchestrator + generative synthesizer over a frozen VLM."""

    DEFAULT_MAX_TURNS = 6
    requires_answer = True
    SHAPING_COMPONENTS = ("vlm_valid", "format_ok", "call_efficiency", "finalized")

    LENGTH_CUTOFF_NUDGE = (
        "Your previous turn was truncated before completing a JSON action. "
        'Output ONLY a compact JSON object {"action": "query", ...} or {"action": "finalize", "final_count": <int>}.'
    )
    LENGTH_CUTOFF_NUDGE_NO_REASONING = LENGTH_CUTOFF_NUDGE
    EMPTY_TURN_NUDGE = (
        "Your previous turn produced no visible JSON action. "
        'Output ONLY {"action": "query", ...} or {"action": "finalize", "final_count": <int>}.'
    )
    EMPTY_TURN_NUDGE_NO_REASONING = EMPTY_TURN_NUDGE

    system_prompt: str | None = build_orchestrator_system_prompt(t_cap=0.8, max_vlm_calls=5)

    def __init__(
        self,
        vlm_base_url: str,
        vlm_model: str,
        t_cap: float = 0.8,
        max_vlm_calls: int = 5,
        vlm_timeout: float = 180.0,
        reward_scale: float = 0.025,
        vlm_max_retries: int = 2,
        vlm_retry_backoff: float = 0.5,
        vlm_disable_thinking: bool = False,
        cot_min_p: float = VLM_COT_MIN_P,
        call_penalty: float = 0.025,
        system_prompt: str | None = None,
        **kwargs: Any,
    ) -> None:
        owner = type(self).__name__
        require_text(owner, vlm_base_url=vlm_base_url, vlm_model=vlm_model)
        require_finite(owner, gt=0, t_cap=t_cap, vlm_timeout=vlm_timeout, reward_scale=reward_scale)
        require_finite(
            owner, ge=0, vlm_retry_backoff=vlm_retry_backoff, cot_min_p=cot_min_p, call_penalty=call_penalty
        )
        require_int(owner, ge=1, max_vlm_calls=max_vlm_calls)
        require_int(owner, ge=0, vlm_max_retries=vlm_max_retries)
        super().__init__(**kwargs)

        self.vlm_base_url = normalize_v1_base_url(vlm_base_url)
        self.vlm_model = vlm_model.strip()
        self.t_cap = float(t_cap)
        self.max_vlm_calls = int(max_vlm_calls)
        self.vlm_timeout = float(vlm_timeout)
        self.reward_scale = float(reward_scale)
        self.vlm_max_retries = int(vlm_max_retries)
        self.vlm_retry_backoff = float(vlm_retry_backoff)
        self.vlm_disable_thinking = bool(vlm_disable_thinking)
        self.cot_min_p = float(cot_min_p)
        self.call_penalty = float(call_penalty)
        self.system_prompt = (
            system_prompt
            if system_prompt is not None
            else build_orchestrator_system_prompt(t_cap=self.t_cap, max_vlm_calls=self.max_vlm_calls)
        )
        self._clients_by_loop: dict[int, tuple[asyncio.AbstractEventLoop, httpx.AsyncClient]] = {}

    def verify_backend(self) -> None:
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
        metrics = super().rollout_metrics(trajectory)
        for key in OUTCOME_METRIC_KEYS:
            value = trajectory.info.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
                metrics[key] = float(value)
        return metrics

    def close(self) -> None:
        clients = list(self._clients_by_loop.values())
        self._clients_by_loop.clear()
        if clients:
            try:
                running_loop = asyncio.get_running_loop()
            except RuntimeError:
                running_loop = None
            same = [c for lp, c in clients if lp is running_loop]
            other = [c for lp, c in clients if lp is not running_loop]
            if running_loop is not None:
                if same:
                    self._run_or_schedule(self._aclose_clients(same))
                for c in other:
                    if not c.is_closed:
                        self._run_or_schedule(self._aclose_clients([c]))
            else:
                self._run_or_schedule(self._aclose_clients([c for _, c in clients]))
        super().close()

    @staticmethod
    async def _aclose_clients(clients: Sequence[httpx.AsyncClient]) -> None:
        for client in clients:
            if not getattr(client, "is_closed", False):
                try:
                    await client.aclose()
                except Exception:
                    logger.debug("Ignoring error closing VLM httpx client", exc_info=True)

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
            raise ValueError(f"{type(self).__name__} requires non-empty context['image_path'], got {image_path!r}")
        fallback_count = ctx.get("fallback_count")
        if fallback_count is None:
            raise ValueError(f"{type(self).__name__} requires context['fallback_count']")
        fallback_value = float(fallback_count)
        require_finite(type(self).__name__, gt=0, fallback_count=fallback_value)

        domain = str(ctx.get("domain") or "jar_3d").strip()
        target_desc = str(ctx.get("target_description") or "").strip()
        if not target_desc:
            target_desc = (
                "jelly beans inside the transparent jar (including hidden interior beans behind the visible surface)"
                if domain == "jar_3d"
                else "visible object instances in this image (including partially occluded ones)"
            )

        extra_info: dict[str, Any] = {
            "scene_id": str(ctx.get("scene_id") or ""),
            "domain": domain,
            "target_description": target_desc,
            "image_path": image_path,
            "fallback_count": fallback_value,
            "turn_records": [],
            "valid_guesses": [],
            "format_ok_turns": [],
            "early_finalize_refusals": 0,
            "finalized_cleanly": False,
            "final_count": None,
            "_episode_nonce": uuid.uuid4().hex,
        }
        return self._init_trajectory(prompt, ctx, system_prompt=self.system_prompt, extra_info=extra_info)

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
        last_turn = bool(ctx.get(LAST_TURN_KEY)) or trajectory.num_turns >= self.max_turns
        last_msg = trajectory.last_assistant_message()
        if last_msg.truncated or ctx.get("finish_reason") in ENGINE_CUT_FINISH_REASONS:
            return self._recover_length_cutoff(trajectory, last_turn=last_turn)
        if not action.strip():
            return self._recover_empty_turn(trajectory, last_turn=last_turn)

        parsed = parse_orchestrator_action(action, t_cap=self.t_cap)
        calls_made = len(trajectory.info["turn_records"])

        if parsed.action_type == "finalize":
            if calls_made == 0:
                trajectory.info["format_ok_turns"].append(False)
                trajectory.info["early_finalize_refusals"] += 1
                if last_turn:
                    return StepOutcome(trajectory=trajectory, reward=0.0, done=True, truncated=True, info={})
                strats = "|".join(VALID_STRATEGIES)
                trajectory.add_message(
                    Message.user(
                        "You cannot finalize before making at least 1 VLM query. "
                        f'Output ONLY {{"action": "query", "strategy": "<{strats}>", '
                        f'"temperature": <float in [0.0, {self.t_cap:.1f}]>}}.'
                    )
                )
                return StepOutcome(
                    trajectory=trajectory,
                    reward=0.0,
                    done=False,
                    truncated=False,
                    info={"early_finalize_refused": True},
                )

            trajectory.info["format_ok_turns"].append(parsed.format_ok and parsed.in_range)
            trajectory.info["final_count"] = parsed.final_count
            trajectory.info["finalized_cleanly"] = True
            trajectory.info[COMPLETED_KEY] = True
            return StepOutcome(
                trajectory=trajectory,
                reward=0.0,
                done=True,
                truncated=False,
                info={COMPLETED_KEY: True, "final_count": parsed.final_count},
            )

        # Query action
        if calls_made >= self.max_vlm_calls:
            # Budget exhausted without finalizing: stop truncated and aggregate valid guesses cleanly.
            trajectory.info["format_ok_turns"].append(False)
            return StepOutcome(
                trajectory=trajectory,
                reward=0.0,
                done=True,
                truncated=True,
                info={"vlm_budget_exhausted": True},
            )

        strategy = parsed.strategy or "volumetric_cot"
        temperature = float(parsed.temperature if parsed.temperature is not None else 0.7)
        view, prompt_text, vlm_max_tokens = build_strategy_vlm_prompt(
            strategy=strategy,
            domain=trajectory.info["domain"],
            target_description=trajectory.info["target_description"],
            prior_valid_guesses=trajectory.info["valid_guesses"],
        )
        min_p = self.cot_min_p if (strategy != "direct" and temperature > 0.0) else 0.0

        episode_ctx = trajectory.info.get(CONTEXT_KEY) or {}
        eval_seed = episode_ctx.get("seed", ctx.get("seed"))
        if eval_seed is not None:
            split_name = str(episode_ctx.get("split", "eval"))
            arm_id = f"orch_eval_{eval_seed}"
        else:
            split_name = "orch_train"
            arm_id = str(trajectory.info.get("_episode_nonce", "train"))

        draw_idx = calls_made + 1
        vlm_seed = compute_orchestrator_vlm_seed(
            split_name,
            trajectory.info["scene_id"],
            arm_id,
            strategy,
            view,
            temperature,
            draw_idx,
        )

        try:
            vlm_res = await self._query_vlm_with_retries(
                image_path=trajectory.info["image_path"],
                view=view,
                prompt_text=prompt_text,
                temperature=temperature,
                max_tokens=vlm_max_tokens,
                min_p=min_p,
                seed=vlm_seed,
                strategy=strategy,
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

        parsed_vlm = parse_vlm_response(
            vlm_res.raw_text,
            vlm_res.finish_reason,
            strategy=strategy,
            completion_tokens=vlm_res.completion_tokens,
            max_tokens=vlm_max_tokens,
        )
        # Compute answer token probability aligned with parsed count when available.
        ans_prob = vlm_res.answer_token_prob
        ans_conf = vlm_res.answer_token_mean_conf

        trajectory.info["format_ok_turns"].append(parsed.format_ok and parsed.in_range)
        if parsed_vlm.valid and parsed_vlm.guess is not None:
            trajectory.info["valid_guesses"].append(parsed_vlm.guess)

        trajectory.info["turn_records"].append(
            {
                "query_idx": draw_idx,
                "assistant_turn": trajectory.num_turns,
                "strategy": strategy,
                "view": view,
                "temperature": temperature,
                "min_p": min_p,
                "controller_format_ok": parsed.format_ok,
                "controller_in_range": parsed.in_range,
                "controller_parse_error": parsed.parse_error,
                "vlm_seed": vlm_seed,
                "vlm_raw_text": vlm_res.raw_text,
                "summary": summarize_vlm_trace(vlm_res.raw_text),
                "vlm_finish_reason": vlm_res.finish_reason,
                "vlm_guess": parsed_vlm.guess,
                "vlm_relaxed_guess": parsed_vlm.relaxed_guess,
                "vlm_valid": parsed_vlm.valid,
                "vlm_failure_reason": parsed_vlm.failure_reason,
                "vlm_completion_tokens": vlm_res.completion_tokens,
                "vlm_latency_ms": vlm_res.latency_ms,
                "logprobs_present": vlm_res.logprobs_present,
                "bottom10_conf": vlm_res.bottom10_conf,
                "lowest_group_conf": vlm_res.lowest_group_conf,
                "self_certainty_top5": vlm_res.self_certainty_top5,
                "answer_token_prob": ans_prob,
                "answer_token_mean_conf": ans_conf,
            }
        )

        if last_turn:
            return StepOutcome(
                trajectory=trajectory,
                reward=0.0,
                done=True,
                truncated=True,
                info={"vlm_calls": draw_idx},
            )

        obs_text = _format_query_observation(
            calls_made=draw_idx,
            max_vlm_calls=self.max_vlm_calls,
            t_cap=self.t_cap,
            turn_records=trajectory.info["turn_records"],
            valid_guesses=trajectory.info["valid_guesses"],
        )
        trajectory.add_message(Message.user(obs_text))
        return StepOutcome(
            trajectory=trajectory,
            reward=0.0,
            done=False,
            truncated=False,
            info={"vlm_calls": draw_idx},
        )

    async def _query_vlm_with_retries(
        self,
        *,
        image_path: str,
        view: str,
        prompt_text: str,
        temperature: float,
        max_tokens: int,
        min_p: float,
        seed: int,
        strategy: str,
    ) -> VLMCallResult:
        image_b64 = await asyncio.to_thread(get_view_image_base64, image_path, view)
        payload = build_vlm_chat_payload(
            image_b64=image_b64,
            model=self.vlm_model,
            prompt_text=prompt_text,
            temperature=temperature,
            max_tokens=max_tokens,
            min_p=min_p,
            seed=seed,
            disable_thinking=self.vlm_disable_thinking,
        )
        url = f"{self.vlm_base_url}/chat/completions"
        client = self._get_http_client()
        last_error = "unknown VLM error"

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
                        finish_reason = choice.get("finish_reason") or choice.get("stop_reason")
                        finish_str = finish_reason if isinstance(finish_reason, str) else None
                        parsed_pre = parse_vlm_response(
                            raw_text,
                            finish_str,
                            strategy=strategy,
                            completion_tokens=completion_tokens,
                            max_tokens=max_tokens,
                        )
                        lp_metrics = extract_vlm_confidences(
                            choice,
                            parsed_count=parsed_pre.guess,
                            valid=parsed_pre.valid,
                        )
                        return VLMCallResult(
                            raw_text=raw_text,
                            finish_reason=finish_str,
                            completion_tokens=completion_tokens,
                            latency_ms=latency_ms,
                            logprobs_present=bool(lp_metrics["logprobs_present"]),
                            num_scored_tokens=int(lp_metrics["num_scored_tokens"]),
                            bottom10_conf=lp_metrics["bottom10_conf"],
                            lowest_group_conf=lp_metrics["lowest_group_conf"],
                            tail_conf=lp_metrics["tail_conf"],
                            mean_conf=lp_metrics["mean_conf"],
                            self_certainty_top5=lp_metrics["self_certainty_top5"],
                            answer_token_prob=lp_metrics["answer_token_prob"],
                            answer_token_mean_conf=lp_metrics["answer_token_mean_conf"],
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
        zero_shaping = {"vlm_valid": 0.0, "format_ok": 0.0, "call_efficiency": 0.0, "finalized": 0.0}
        if trajectory.info.get(EPISODE_INVALID_KEY):
            return EpisodeGrade(objective=0.0, shaping=zero_shaping)

        stored_ctx = trajectory.info.get(CONTEXT_KEY) or {}
        truth_raw = stored_ctx.get(ANSWER_KEY)
        if truth_raw is None and context is not None:
            truth_raw = context.get(ANSWER_KEY)
        if truth_raw is None:
            trajectory.info[EPISODE_INVALID_KEY] = True
            trajectory.info[EPISODE_INVALID_REASON_KEY] = f"missing or null {ANSWER_KEY!r}"
            return EpisodeGrade(objective=0.0, shaping=zero_shaping)
        try:
            truth = float(truth_raw)
        except (TypeError, ValueError) as exc:
            trajectory.info[EPISODE_INVALID_KEY] = True
            trajectory.info[EPISODE_INVALID_REASON_KEY] = f"invalid {ANSWER_KEY!r}: {exc}"
            return EpisodeGrade(objective=0.0, shaping=zero_shaping)
        if not math.isfinite(truth) or truth <= 0.0:
            trajectory.info[EPISODE_INVALID_KEY] = True
            trajectory.info[EPISODE_INVALID_REASON_KEY] = f"non-positive {ANSWER_KEY!r}"
            return EpisodeGrade(objective=0.0, shaping=zero_shaping)

        turn_records: list[dict[str, Any]] = trajectory.info.get("turn_records", [])
        valid_guesses: list[int] = trajectory.info.get("valid_guesses", [])
        format_ok_turns: list[bool] = trajectory.info.get("format_ok_turns", [])
        fallback_count = float(trajectory.info["fallback_count"])
        finalized_cleanly = bool(trajectory.info.get("finalized_cleanly", False))
        final_count = trajectory.info.get("final_count")

        num_vlm_calls = len(turn_records)
        valid_vlm_calls = sum(1 for r in turn_records if r.get("vlm_valid"))
        valid_vlm_frac = (valid_vlm_calls / num_vlm_calls) if num_vlm_calls else 0.0

        total_turns = max(trajectory.num_turns, len(format_ok_turns))
        format_ok_frac = (sum(1 for ok in format_ok_turns if ok) / total_turns) if total_turns else 0.0

        if finalized_cleanly and final_count is not None and num_vlm_calls >= 1:
            pred = float(final_count)
            used_fallback = False
        elif valid_guesses:
            pred = compute_log10_median_aggregate(valid_guesses, fallback_count=fallback_count)
            used_fallback = False
        else:
            pred = fallback_count
            used_fallback = True

        loss_log10_sq = (math.log10(pred / truth)) ** 2
        objective = min(max(float(math.exp(-loss_log10_sq / self.reward_scale)), 0.0), 1.0)

        call_eff = -self.call_penalty * float(max(0, num_vlm_calls - 1))
        finalized_bonus = 0.05 if finalized_cleanly else 0.0

        temps = [float(r["temperature"]) for r in turn_records]
        uniq_strats = len({r["strategy"] for r in turn_records})
        vlm_tokens = float(sum(float(r.get("vlm_completion_tokens") or 0.0) for r in turn_records))
        vlm_latency = float(sum(float(r.get("vlm_latency_ms") or 0.0) for r in turn_records))

        trajectory.info["agg_estimate"] = pred
        trajectory.info["outcome/loss_log10_sq"] = loss_log10_sq
        trajectory.info["outcome/mae_beans"] = abs(pred - truth)
        trajectory.info["outcome/used_fallback"] = 1.0 if used_fallback else 0.0
        trajectory.info["outcome/num_vlm_calls"] = float(num_vlm_calls)
        trajectory.info["outcome/valid_vlm_calls"] = float(valid_vlm_calls)
        trajectory.info["outcome/vlm_tokens"] = vlm_tokens
        trajectory.info["outcome/vlm_latency_ms"] = vlm_latency
        trajectory.info["outcome/finalized"] = 1.0 if finalized_cleanly else 0.0
        trajectory.info["outcome/unique_strategies"] = float(uniq_strats)
        trajectory.info["outcome/mean_temperature"] = float(statistics.fmean(temps)) if temps else 0.0
        trajectory.info["outcome/early_finalize_refusals"] = float(trajectory.info.get("early_finalize_refusals", 0))

        return EpisodeGrade(
            objective=objective,
            shaping={
                "vlm_valid": 0.05 * valid_vlm_frac,
                "format_ok": 0.05 * format_ok_frac,
                "call_efficiency": call_eff,
                "finalized": finalized_bonus,
            },
        )


def register_counting_orchestrator_environment() -> None:
    """Register ``counting_orchestrator`` in Halo's environment registry idempotently."""
    register_environment(ENVIRONMENT_NAME, lambda c: CountingOrchestratorEnvironment(**c), override=True)


register_counting_orchestrator_environment()
