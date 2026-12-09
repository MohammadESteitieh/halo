"""Strict integer parsing and log10-median swarm aggregation for jar counts."""

import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

logger = logging.getLogger(__name__)

FailureReason = Literal["truncated", "empty", "non_digit", "zero_or_negative", "none"]
FAILURE_REASONS: tuple[FailureReason, ...] = (
    "truncated",
    "empty",
    "non_digit",
    "zero_or_negative",
    "none",
)

# Restrict to ASCII digits only; str.isdigit() and \d accept Unicode superscripts and non-Latin numerals.
_ASCII_DIGITS_RE = re.compile(r"[0-9]+")


@dataclass(frozen=True, slots=True)
class ParseResult:
    """Structured parse outcome for a single VLM count response."""

    valid: bool
    parsed_count: int | None
    failure_reason: FailureReason


@dataclass(frozen=True, slots=True)
class SwarmAggregate:
    """Aggregated log10-median estimate and validity diagnostics for one swarm."""

    estimate: float
    valid_count: int
    used_fallback: bool


def parse_positive_int(
    raw_text: str | None,
    finish_reason: str | None,
    *,
    stop_reason: str | None = None,
    completion_tokens: int | None = None,
    max_tokens: int | None = None,
) -> ParseResult:
    """Parse an integer jar estimate under strict ASCII and stop-reason rules."""
    if finish_reason in ("length", "abort") or stop_reason in ("length", "abort"):
        logger.debug("Rejected incomplete completion (finish_reason=%r, stop_reason=%r).", finish_reason, stop_reason)
        return ParseResult(valid=False, parsed_count=None, failure_reason="truncated")
    if (
        completion_tokens is not None
        and max_tokens is not None
        and completion_tokens >= max_tokens
        and finish_reason != "stop"
    ):
        logger.debug("Rejected budget-exhausted completion (%d/%d tokens).", completion_tokens, max_tokens)
        return ParseResult(valid=False, parsed_count=None, failure_reason="truncated")
    trimmed = (raw_text or "").strip()
    if not trimmed:
        logger.debug("Rejected empty completion.")
        return ParseResult(valid=False, parsed_count=None, failure_reason="empty")
    if _ASCII_DIGITS_RE.fullmatch(trimmed) is None:
        logger.debug("Rejected non-ASCII-digit completion: %r", trimmed[:64])
        return ParseResult(valid=False, parsed_count=None, failure_reason="non_digit")
    parsed = int(trimmed)
    if parsed <= 0:
        logger.debug("Rejected non-positive completion: %d", parsed)
        return ParseResult(valid=False, parsed_count=None, failure_reason="zero_or_negative")
    return ParseResult(valid=True, parsed_count=parsed, failure_reason="none")


def compute_fallback_count(truths: Sequence[int | float] | np.ndarray) -> float:
    """Compute the frozen dev-pilot fallback count ``10 ** median(log10(truths))``."""
    arr = np.asarray(truths, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("truths must be non-empty to compute the fallback count.")
    if np.any(~np.isfinite(arr)) or np.any(arr <= 0.0):
        raise ValueError("All truth counts must be finite and strictly positive.")
    return float(10.0 ** float(np.median(np.log10(arr))))


def aggregate_swarm(
    valid_guesses: Sequence[int] | np.ndarray,
    fallback_count: float,
    min_valid: int = 3,
) -> SwarmAggregate:
    """Aggregate valid swarm guesses via ``10 ** median(log10(valid_guesses))`` or fallback."""
    if fallback_count <= 0.0 or not np.isfinite(fallback_count):
        raise ValueError(f"fallback_count must be finite and positive, got {fallback_count!r}.")
    if min_valid < 1:
        raise ValueError(f"min_valid must be >= 1, got {min_valid!r}.")
    arr = np.asarray(valid_guesses, dtype=np.float64)
    valid_count = int(arr.size)
    if valid_count < min_valid:
        return SwarmAggregate(
            estimate=float(fallback_count),
            valid_count=valid_count,
            used_fallback=True,
        )
    if np.any(arr <= 0.0) or np.any(~np.isfinite(arr)):
        raise ValueError("All valid_guesses must be finite positive integers.")
    estimate = float(10.0 ** float(np.median(np.log10(arr))))
    return SwarmAggregate(
        estimate=estimate,
        valid_count=valid_count,
        used_fallback=False,
    )
