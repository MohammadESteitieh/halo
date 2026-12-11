"""General capability regression check (GSM8K + stratified MMLU) for Qwen3-4B base vs LoRA adapters."""

from __future__ import annotations

import argparse
import asyncio
import importlib
import json
import logging
import random
import re
import time
from collections import defaultdict
from collections.abc import Sequence
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from scipy.stats import binomtest

from competition.temp_alloc.analysis.metrics import bca_paired_bootstrap

logger = logging.getLogger(__name__)

LETTERS = ("A", "B", "C", "D")

_GSM_GOLD_RE = re.compile(r"####\s*([^\n]+)")
_GSM_FINAL_RE = re.compile(r"FINAL_ANSWER\s*:\s*\$?\s*([-+]?[\d,]+(?:\.\d+)?)", re.IGNORECASE)
_GSM_BOXED_RE = re.compile(r"\\boxed\{\s*\$?\s*([-+]?[\d,]+(?:\.\d+)?)\s*\}")
_NUM_RE = re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
_MMLU_STRICT_RE = re.compile(r"^\s*\(?([A-D])\)?\.?\s*$", re.IGNORECASE)
_MMLU_LEAD_RE = re.compile(r"^\s*(?:the\s+answer\s+is\s+|answer\s*:\s*)?\(?([A-D])\)?(?:\b|[\.\):])", re.IGNORECASE)
_MMLU_ANY_RE = re.compile(r"\b([A-D])\b")


def normalize_number(raw: str | None) -> Decimal | None:
    if raw is None:
        return None
    cleaned = raw.strip().replace(",", "").replace("$", "").rstrip(".")
    if not cleaned:
        return None
    try:
        val = Decimal(cleaned)
        if not val.is_finite():
            return None
        return val
    except InvalidOperation:
        return None


def extract_gsm8k_gold(answer_text: str) -> Decimal:
    match = _GSM_GOLD_RE.search(answer_text)
    candidate = match.group(1) if match else answer_text.strip().splitlines()[-1]
    val = normalize_number(candidate)
    if val is None:
        raise ValueError(f"Could not parse GSM8K gold answer from: {answer_text!r}")
    return val


def parse_gsm8k_prediction(text: str) -> tuple[Decimal | None, bool]:
    """Return (parsed_decimal, used_strict_final_answer_tag)."""
    matches = _GSM_FINAL_RE.findall(text)
    if matches:
        return normalize_number(matches[-1]), True
    boxed = _GSM_BOXED_RE.findall(text)
    if boxed:
        return normalize_number(boxed[-1]), False
    nums = _NUM_RE.findall(text)
    if nums:
        return normalize_number(nums[-1]), False
    return None, False


def numbers_equal(pred: Decimal | None, gold: Decimal) -> bool:
    if pred is None:
        return False
    return abs(pred - gold) <= Decimal("1e-6")


def parse_mmlu_prediction(text: str) -> tuple[str | None, bool]:
    """Return (letter_A_to_D, strict_single_letter_format)."""
    stripped = text.strip()
    m_strict = _MMLU_STRICT_RE.match(stripped)
    if m_strict:
        return m_strict.group(1).upper(), True
    m_lead = _MMLU_LEAD_RE.match(stripped)
    if m_lead:
        return m_lead.group(1).upper(), False
    hits = _MMLU_ANY_RE.findall(stripped)
    if hits:
        return hits[-1].upper(), False
    return None, False


def exact_mcnemar_contrast(
    arm_a_correct: Sequence[int],
    arm_b_correct: Sequence[int],
    seed: int = 42,
) -> dict[str, Any]:
    """Paired exact McNemar test + BCa 95% CI on accuracy difference (arm_a - arm_b)."""
    if len(arm_a_correct) != len(arm_b_correct):
        raise ValueError("Paired accuracy vectors must have equal length.")
    a = np.asarray(arm_a_correct, dtype=np.float64)
    b = np.asarray(arm_b_correct, dtype=np.float64)
    diffs = a - b
    a_only = int(np.sum((a == 1) & (b == 0)))
    b_only = int(np.sum((a == 0) & (b == 1)))
    both_correct = int(np.sum((a == 1) & (b == 1)))
    both_wrong = int(np.sum((a == 0) & (b == 0)))
    n_disc = a_only + b_only
    p_mcnemar = float(binomtest(a_only, n_disc, 0.5, alternative="two-sided").pvalue) if n_disc > 0 else 1.0
    mean_diff = float(np.mean(diffs))
    if np.allclose(diffs, diffs[0]):
        ci_low, ci_high = mean_diff, mean_diff
    else:
        boot = bca_paired_bootstrap(a, b, n_boot=2000, seed=seed)
        ci_low, ci_high = boot.ci_low, boot.ci_high
    return {
        "n": len(a),
        "acc_a": round(float(np.mean(a)), 6),
        "acc_b": round(float(np.mean(b)), 6),
        "diff_a_minus_b": round(mean_diff, 6),
        "ci95_bca": [round(float(ci_low), 6), round(float(ci_high), 6)],
        "a_only_wins": a_only,
        "b_only_wins": b_only,
        "both_correct": both_correct,
        "both_wrong": both_wrong,
        "mcnemar_exact_p": round(p_mcnemar, 6),
    }


def load_gsm8k_items(limit: int | None = None) -> list[dict[str, Any]]:
    datasets_mod = importlib.import_module("datasets")
    ds = datasets_mod.load_dataset("openai/gsm8k", "main", split="test")
    items: list[dict[str, Any]] = []
    for idx, row in enumerate(ds):
        gold = extract_gsm8k_gold(str(row["answer"]))
        items.append(
            {
                "item_id": f"gsm8k_{idx:04d}",
                "benchmark": "gsm8k",
                "question": str(row["question"]),
                "gold_str": str(gold),
                "prompt": (
                    "Solve the following math problem step by step. "
                    "End your response with 'FINAL_ANSWER: <number>' where <number> is the exact numeric answer.\n\n"
                    f"Problem: {row['question']}"
                ),
            }
        )
    if limit is not None and limit < len(items):
        items = items[:limit]
    return items


def load_mmlu_stratified_items(per_subject: int = 20, seed: int = 42) -> list[dict[str, Any]]:
    datasets_mod = importlib.import_module("datasets")
    ds = datasets_mod.load_dataset("cais/mmlu", "all", split="test")
    by_subject: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for idx, row in enumerate(ds):
        subject = str(row["subject"])
        choices = list(row["choices"])
        ans_idx = int(row["answer"])
        by_subject[subject].append(
            {
                "orig_idx": idx,
                "subject": subject,
                "question": str(row["question"]),
                "choices": [str(c) for c in choices],
                "gold_letter": LETTERS[ans_idx],
            }
        )

    rng = random.Random(seed)
    selected: list[dict[str, Any]] = []
    for subject in sorted(by_subject.keys()):
        rows = list(by_subject[subject])
        rng.shuffle(rows)
        take = rows[:per_subject] if per_subject > 0 else rows
        for local_i, r in enumerate(take):
            c = r["choices"]
            prompt = (
                "Answer the following multiple-choice question. "
                "Reply with only the single letter A, B, C, or D.\n\n"
                f"Question: {r['question']}\n"
                f"A. {c[0]}\n"
                f"B. {c[1]}\n"
                f"C. {c[2]}\n"
                f"D. {c[3]}\n\n"
                "Answer:"
            )
            selected.append(
                {
                    "item_id": f"mmlu_{subject}_{local_i:02d}_{r['orig_idx']}",
                    "benchmark": "mmlu",
                    "subject": subject,
                    "gold_letter": r["gold_letter"],
                    "prompt": prompt,
                }
            )
    return selected


async def _query_one(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    base_url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    max_retries: int = 3,
) -> dict[str, Any]:
    url = f"{base_url.rstrip('/')}/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "seed": 0,
    }
    async with sem:
        for attempt in range(max_retries + 1):
            t0 = time.perf_counter()
            try:
                resp = await client.post(url, json=payload)
                resp.raise_for_status()
                body = resp.json()
                choice = body["choices"][0]
                text = str(choice["message"].get("content") or "")
                usage = body.get("usage") or {}
                return {
                    "ok": True,
                    "text": text,
                    "finish_reason": choice.get("finish_reason"),
                    "completion_tokens": int(usage.get("completion_tokens", 0)),
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                }
            except Exception as exc:
                if attempt == max_retries:
                    return {
                        "ok": False,
                        "error": f"{type(exc).__name__}: {exc}",
                        "text": "",
                        "finish_reason": "error",
                        "completion_tokens": 0,
                        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    }
                await asyncio.sleep(0.5 * (2**attempt))
    raise AssertionError("unreachable")


async def evaluate_benchmark_arm(
    *,
    base_url: str,
    model: str,
    items: Sequence[dict[str, Any]],
    benchmark: str,
    max_tokens: int,
    concurrency: int,
    timeout_s: float,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    t_start = time.perf_counter()
    sem = asyncio.Semaphore(concurrency)
    limits = httpx.Limits(max_connections=concurrency + 8, max_keepalive_connections=concurrency + 8)
    async with httpx.AsyncClient(timeout=timeout_s, limits=limits) as client:
        tasks = [
            _query_one(client, sem, base_url, model, item["prompt"], max_tokens=max_tokens)
            for item in items
        ]
        responses = await asyncio.gather(*tasks)

    rows: list[dict[str, Any]] = []
    correct_flags: list[int] = []
    strict_flags: list[int] = []
    parsed_flags: list[int] = []
    http_errors = 0
    truncations = 0
    tokens: list[int] = []
    per_subject: dict[str, list[int]] = defaultdict(list)

    for item, res in zip(items, responses, strict=True):
        if not res["ok"]:
            http_errors += 1
        if res.get("finish_reason") == "length":
            truncations += 1
        tokens.append(int(res["completion_tokens"]))

        if benchmark == "gsm8k":
            gold = Decimal(item["gold_str"])
            pred, is_strict = parse_gsm8k_prediction(res["text"])
            is_correct = int(numbers_equal(pred, gold))
            is_parsed = int(pred is not None)
            pred_str = str(pred) if pred is not None else None
        else:
            gold_letter = item["gold_letter"]
            pred_letter, is_strict = parse_mmlu_prediction(res["text"])
            is_correct = int(pred_letter == gold_letter)
            is_parsed = int(pred_letter is not None)
            pred_str = pred_letter
            per_subject[item["subject"]].append(is_correct)

        correct_flags.append(is_correct)
        strict_flags.append(int(is_strict))
        parsed_flags.append(is_parsed)
        rows.append(
            {
                "item_id": item["item_id"],
                "model": model,
                "benchmark": benchmark,
                "subject": item.get("subject"),
                "gold": item.get("gold_str") or item.get("gold_letter"),
                "pred": pred_str,
                "correct": is_correct,
                "strict_format": int(is_strict),
                "parsed": is_parsed,
                "finish_reason": res.get("finish_reason"),
                "completion_tokens": res["completion_tokens"],
                "ok": res["ok"],
            }
        )

    elapsed_s = time.perf_counter() - t_start
    n = len(items)
    summary: dict[str, Any] = {
        "model": model,
        "benchmark": benchmark,
        "n_items": n,
        "accuracy": round(float(np.mean(correct_flags)), 6),
        "n_correct": int(sum(correct_flags)),
        "strict_format_rate": round(float(np.mean(strict_flags)), 6),
        "parsed_rate": round(float(np.mean(parsed_flags)), 6),
        "truncation_rate": round(truncations / max(1, n), 6),
        "http_error_count": http_errors,
        "mean_completion_tokens": round(float(np.mean(tokens)), 2),
        "elapsed_seconds": round(elapsed_s, 2),
    }
    if per_subject:
        subj_accs = [float(np.mean(v)) for v in per_subject.values()]
        summary["n_subjects"] = len(per_subject)
        summary["macro_subject_accuracy"] = round(float(np.mean(subj_accs)), 6)
    return summary, rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controller-url", type=str, required=True)
    parser.add_argument("--base-model", type=str, default="Qwen/Qwen3-4B-Instruct-2507")
    parser.add_argument("--eval-models", nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--gsm8k-limit", type=int, default=None)
    parser.add_argument("--mmlu-per-subject", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--timeout", type=float, default=120.0)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    gsm_items = load_gsm8k_items(limit=args.gsm8k_limit)
    mmlu_items = load_mmlu_stratified_items(per_subject=args.mmlu_per_subject, seed=args.seed)

    models = [args.base_model] + [m for m in args.eval_models if m != args.base_model]
    report: dict[str, Any] = {
        "seed": args.seed,
        "base_model": args.base_model,
        "models": models,
        "benchmarks": {},
    }

    for bench_name, items, max_tok in (
        ("gsm8k", gsm_items, 768),
        ("mmlu_stratified", mmlu_items, 16),
    ):
        bench_key = "gsm8k" if bench_name == "gsm8k" else "mmlu"
        arms_summary: dict[str, Any] = {}
        correct_by_model: dict[str, list[int]] = {}
        for model in models:
            logger.info("=== Evaluating %s (%d items) on %s ===", bench_name, len(items), model)
            summary, rows = asyncio.run(
                evaluate_benchmark_arm(
                    base_url=args.controller_url,
                    model=model,
                    items=items,
                    benchmark=bench_key,
                    max_tokens=max_tok,
                    concurrency=args.concurrency,
                    timeout_s=args.timeout,
                )
            )
            arms_summary[model] = summary
            correct_by_model[model] = [int(r["correct"]) for r in rows]
            safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", model)
            out_jsonl = args.output_dir / f"{bench_name}_{safe_name}.jsonl"
            with out_jsonl.open("w", encoding="utf-8") as handle:
                for row in rows:
                    handle.write(json.dumps(row) + "\n")
            logger.info("%s", json.dumps(summary))

        contrasts: dict[str, Any] = {}
        for model in models:
            if model == args.base_model:
                continue
            contrasts[f"{model}_vs_base"] = exact_mcnemar_contrast(
                correct_by_model[model], correct_by_model[args.base_model], seed=args.seed
            )
        if len(models) >= 3:
            contrasts[f"{models[1]}_vs_{models[2]}"] = exact_mcnemar_contrast(
                correct_by_model[models[1]], correct_by_model[models[2]], seed=args.seed
            )

        report["benchmarks"][bench_name] = {
            "n_items": len(items),
            "arms": arms_summary,
            "paired_contrasts": contrasts,
        }

    out_path = args.output_dir / "general_regression_summary.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    logger.info("Wrote %s", out_path)


if __name__ == "__main__":
    main()
