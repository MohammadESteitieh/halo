"""Jev front-door multimodal confidence router and Halo Offline GRPO dataset/eval utilities.

Jev (Qwen/Qwen3-VL-4B-Instruct) inspects (image, counting prompt) before any 30B call and
predicts a calibrated confidence c in [0, 1]. Confidence maps deterministically to crowd size:

    K(c) = max(1, ceil((1 - c) * K_cap))

where K = 1 routes to 1x unperturbed greedy 30B (sigma=0.0, T=0.0) and K >= 2 routes to K
persistent-MoE-router-perturbed 30B sub-networks (sigma=0.30, T=0.0, selection_only=True),
aggregated by median.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
import statistics
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

JEV_SYSTEM_PROMPT = (
    "You are Jev, a fast visual difficulty assessor for an object-counting system. "
    "Before a larger counting model runs, inspect the image and estimate how confident "
    "you are that a SINGLE greedy pass will get an accurate count."
)


def build_jev_user_prompt(*, domain: str, target_description: str, k_cap: int) -> str:
    desc = target_description.strip() or "items in this scene"
    domain_hint = (
        "3D transparent container with potential interior occlusion and overlapping layers"
        if domain == "jar_3d"
        else "2D scene with potential clutter and partial occlusion"
    )
    return (
        f"Counting task: Estimate the total number of {desc}.\n"
        f"Scene type: {domain_hint}.\n"
        f"A confidence near 1.0 allocates 1 greedy pass; lower confidence allocates up to {k_cap} "
        "diverse MoE expert-routed passes (more accurate on hard/occluded scenes, higher compute cost).\n"
        "Respond with ONLY one compact JSON object on a single line:\n"
        '{"difficulty": "low"|"medium"|"high", "reason": "<under 15 words>", "confidence": <float 0.00 to 1.00>}'
    )


def confidence_to_k(confidence: float, *, k_cap: int) -> int:
    """Map confidence c in [0, 1] to integer crowd size K in [1, k_cap]."""
    if k_cap < 1:
        raise ValueError(f"k_cap must be >= 1, got {k_cap}")
    c = min(1.0, max(0.0, float(confidence)))
    return max(1, min(k_cap, int(math.ceil((1.0 - c) * k_cap))))


@dataclass(frozen=True)
class ParsedJevDecision:
    confidence: float | None
    difficulty: str | None
    reason: str | None
    valid: bool
    failure_reason: str | None = None


_JSON_OBJ_RE = re.compile(r"\{[^{}]*\}", re.DOTALL)
_CONF_FALLBACK_RE = re.compile(r'"confidence"\s*:\s*([0-9]+(?:\.[0-9]+)?)')


def parse_jev_response(raw_text: str | None) -> ParsedJevDecision:
    """Strictly parse Jev's JSON decision; return valid=False on malformed output."""
    text = (raw_text or "").strip()
    if not text:
        return ParsedJevDecision(None, None, None, False, "empty")
    # Strip optional markdown code fences
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text).strip()

    obj: dict[str, Any] | None = None
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            obj = parsed
    except json.JSONDecodeError:
        m = _JSON_OBJ_RE.search(text)
        if m:
            try:
                parsed = json.loads(m.group(0))
                if isinstance(parsed, dict):
                    obj = parsed
            except json.JSONDecodeError:
                obj = None

    if obj is None:
        return ParsedJevDecision(None, None, None, False, "invalid_json")
    if "confidence" not in obj:
        return ParsedJevDecision(None, None, None, False, "missing_confidence")
    try:
        conf = float(obj["confidence"])
    except (TypeError, ValueError):
        return ParsedJevDecision(None, None, None, False, "non_numeric_confidence")
    if not math.isfinite(conf) or not (0.0 <= conf <= 1.0):
        return ParsedJevDecision(None, None, None, False, "out_of_range_confidence")

    diff = str(obj.get("difficulty", "")).strip().lower() or None
    reason = str(obj.get("reason", "")).strip() or None
    return ParsedJevDecision(confidence=conf, difficulty=diff, reason=reason, valid=True, failure_reason=None)


def load_rollout_bank(bank_path: Path) -> dict[tuple[str, str], dict[str, list[dict[str, Any]]]]:
    """Load merged rollout_bank.jsonl indexed by (split, scene_id) -> arm_id -> sorted records."""
    bank: dict[tuple[str, str], dict[str, list[dict[str, Any]]]] = {}
    for line in bank_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        key = (str(r["split"]), str(r["scene_id"]))
        bank.setdefault(key, {}).setdefault(str(r["arm_id"]), []).append(r)
    for arm_map in bank.values():
        for arm_id, rows in arm_map.items():
            rows.sort(key=lambda x: int(x["agent_idx"]))
    return bank


def aggregate_prediction(rows: Sequence[dict[str, Any]]) -> float:
    vals = [int(x["parsed_count"]) for x in rows if x.get("valid") and x.get("parsed_count") is not None and int(x["parsed_count"]) > 0]
    if not vals:
        return float(rows[0]["fallback_count"])
    return float(statistics.median(vals))


def compute_sle(pred: float, true_count: float) -> float:
    return (math.log10(max(1.0, float(pred))) - math.log10(max(1.0, float(true_count)))) ** 2


def expected_scene_sle_by_k(
    arm_map: dict[str, list[dict[str, Any]]],
    *,
    k_cap: int,
    route_arm: str = "route_sigma_0.30",
    n_bootstrap_subsets: int = 64,
    seed: int = 42,
) -> dict[int, float]:
    """Compute variance-reduced expected SLE for K=1..k_cap on one scene.

    K=1 uses exact 1x_greedy; K>=2 averages SLE over deterministic random K-subsets of route_arm.
    """
    greedy_rows = arm_map["1x_greedy"]
    gt = float(greedy_rows[0]["true_count"])
    out: dict[int, float] = {1: compute_sle(aggregate_prediction(greedy_rows[:1]), gt)}

    route_rows = arm_map[route_arm]
    pool_n = len(route_rows)
    scene_id = str(greedy_rows[0]["scene_id"])
    rng_seed = int.from_bytes(hashlib.sha256(f"{scene_id}:{seed}".encode()).digest()[:8], "big")
    rng = random.Random(rng_seed)

    for k in range(2, min(k_cap, pool_n) + 1):
        if k == pool_n:
            out[k] = compute_sle(aggregate_prediction(route_rows), gt)
        else:
            sles = [
                compute_sle(aggregate_prediction(rng.sample(route_rows, k)), gt)
                for _ in range(n_bootstrap_subsets)
            ]
            out[k] = float(statistics.mean(sles))
    return out


def eval_scene_for_seed(
    arm_map: dict[str, list[dict[str, Any]]],
    *,
    k: int,
    eval_seed: int,
    route_arm: str = "route_sigma_0.30",
) -> tuple[float, float, float]:
    """Evaluate one scene at crowd size k for a specific evaluation seed (returns pred, sle, mae)."""
    greedy_rows = arm_map["1x_greedy"]
    gt = float(greedy_rows[0]["true_count"])
    if k <= 1:
        pred = aggregate_prediction(greedy_rows[:1])
    else:
        route_rows = list(arm_map[route_arm])
        scene_id = str(greedy_rows[0]["scene_id"])
        perm_seed = int.from_bytes(hashlib.sha256(f"eval:{scene_id}:{eval_seed}".encode()).digest()[:8], "big")
        rng = random.Random(perm_seed)
        rng.shuffle(route_rows)
        pred = aggregate_prediction(route_rows[: min(k, len(route_rows))])
    return pred, compute_sle(pred, gt), abs(pred - gt)


def score_jev_reward(
    *,
    parsed: ParsedJevDecision,
    sle_by_k: dict[int, float],
    k_cap: int,
    lambda_compute: float,
    format_penalty: float = -1.0,
) -> tuple[float, int]:
    """Compute scalar verifiable GRPO reward for a Jev completion."""
    if not parsed.valid or parsed.confidence is None:
        return float(format_penalty), 1
    k = confidence_to_k(parsed.confidence, k_cap=k_cap)
    k_eff = min(k, max(sle_by_k.keys()))
    cost_frac = 0.0 if k_cap <= 1 else (k_eff - 1) / float(k_cap - 1)
    reward = -float(sle_by_k[k_eff]) - float(lambda_compute) * cost_frac
    return reward, k_eff


def calibrate_lambda_on_dev(
    bank: dict[tuple[str, str], dict[str, list[dict[str, Any]]]],
    *,
    split: str = "orchestrator_dev_val",
    k_cap: int = 16,
    route_arm: str = "route_sigma_0.30",
) -> dict[str, Any]:
    """Inspect oracle Pareto curve across candidate lambda_compute values on dev_val."""
    scene_maps = [arm_map for (sp, _sid), arm_map in sorted(bank.items()) if sp == split]
    sles_per_scene = [expected_scene_sle_by_k(m, k_cap=k_cap, route_arm=route_arm) for m in scene_maps]
    candidates = [0.001, 0.002, 0.004, 0.006, 0.008, 0.010, 0.012, 0.015, 0.020, 0.030]
    table = []
    for lam in candidates:
        ks, sles = [], []
        for sm in sles_per_scene:
            best_k = max(
                sm.keys(),
                key=lambda k: -sm[k] - lam * ((k - 1) / max(1, k_cap - 1)),
            )
            ks.append(best_k)
            sles.append(sm[best_k])
        table.append(
            {
                "lambda_compute": lam,
                "oracle_mean_sle": round(float(statistics.mean(sles)), 6),
                "oracle_avg_k": round(float(statistics.mean(ks)), 2),
                "frac_k1": round(sum(1 for k in ks if k == 1) / max(1, len(ks)), 3),
                "frac_kmax": round(sum(1 for k in ks if k == k_cap) / max(1, len(ks)), 3),
            }
        )
    return {"split": split, "k_cap": k_cap, "n_scenes": len(scene_maps), "grid": table}


def bootstrap_paired_bca(
    diffs: Sequence[float],
    *,
    n_resamples: int = 10000,
    seed: int = 42,
) -> tuple[float, float]:
    """Return 95% percentile/BCa bootstrap CI on paired differences (a - b)."""
    arr = np.asarray(diffs, dtype=np.float64)
    if arr.size == 0:
        return (0.0, 0.0)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_resamples, arr.size))
    means = arr[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return (float(lo), float(hi))
