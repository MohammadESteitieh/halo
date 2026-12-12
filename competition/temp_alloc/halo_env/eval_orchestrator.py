"""Stage A ablation, training-only scalar debias fitter, and 3-seed Phase 5 orchestrator evaluator."""

from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import io
import json
import logging
import math
import os
import statistics
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from PIL import Image

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
_existing_pythonpath = os.environ.get("PYTHONPATH", "")
_pythonpath_entries = [entry for entry in _existing_pythonpath.split(os.pathsep) if entry]
if _REPO_ROOT not in _pythonpath_entries:
    os.environ["PYTHONPATH"] = (
        f"{_REPO_ROOT}{os.pathsep}{_existing_pythonpath}" if _existing_pythonpath else _REPO_ROOT
    )

from competition.temp_alloc.analysis.metrics import bca_paired_bootstrap, holm_bonferroni_mapping  # noqa: E402
from competition.temp_alloc.halo_env.orchestrator_env import (  # noqa: E402
    OUTCOME_METRIC_KEYS,
    VALID_STRATEGIES,
    VLM_COT_MAX_TOKENS,
    VLM_COT_MIN_P,
    CountingOrchestratorEnvironment,
    build_strategy_vlm_prompt,
    build_vlm_chat_payload,
    compute_log10_median_aggregate,
    compute_orchestrator_vlm_seed,
    extract_vlm_confidences,
    get_view_image_base64,
    normalize_v1_base_url,
    parse_vlm_response,
)
from halo.environments.episodes.episode_keys import EPISODE_INVALID_REASON_KEY, REWARD_COMPONENTS_KEY  # noqa: E402
from halo.environments.episodes.messages import Trajectory  # noqa: E402

logger = logging.getLogger(__name__)

DEFAULT_SEEDS = (0, 1, 2)
_RETRYABLE_CODES = frozenset({408, 429, 500, 502, 503, 504})

_TILE_QUADS = {
    "tile_q1": ("Q1 (top-left)", (0, 0, 384, 384), "right and bottom edges"),
    "tile_q2": ("Q2 (top-right)", (384, 0, 768, 384), "left and bottom edges"),
    "tile_q3": ("Q3 (bottom-left)", (0, 384, 384, 768), "right and top edges"),
    "tile_q4": ("Q4 (bottom-right)", (384, 384, 768, 768), "left and top edges"),
}


@lru_cache(maxsize=512)
def _get_any_view_base64(image_path: str, view: str) -> str:
    if view in ("full", "grid_2x2"):
        return get_view_image_base64(image_path, view)
    if view not in _TILE_QUADS:
        raise ValueError(f"Unsupported visual view: {view!r}")
    _, box, _ = _TILE_QUADS[view]
    with Image.open(image_path) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        if w != 768 or h != 768:
            sx, sy = w / 768.0, h / 768.0
            box = (
                int(round(box[0] * sx)),
                int(round(box[1] * sy)),
                int(round(box[2] * sx)),
                int(round(box[3] * sy)),
            )
        cropped = rgb.crop(box).resize((768, 768), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        cropped.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("ascii")


def _build_v1_prompt_and_view(
    *,
    strategy_v1: str,
    domain: str,
    target_description: str,
    view: str = "full",
    prior_vol_count: int | None = None,
    prior_grid_count: int | None = None,
) -> tuple[str, str, int, bool]:
    """Return exact Gate-0 ``(view, prompt_text, max_tokens, allow_zero)`` at matched 640 token cap."""
    desc = target_description.strip() or "items in this scene"
    if strategy_v1 == "packing_geometry_cot_v1":
        if domain == "jar_3d":
            p = "\n".join(
                [
                    "Estimate the total number of jelly beans inside the jar using 3D cross-sectional packing geometry.",
                    "Work through three brief steps:",
                    "1. Estimate the jar's horizontal cross-section in bean widths: count how many beans span the visible width W, estimate depth D (~W for round jars, or estimate front-to-back aspect), and compute beans per horizontal slice (about 0.78 * W * D for circular cross-section or W * D for square, adjusting for packing gaps).",
                    "2. Estimate the vertical fill height H in stacked bean layers from the jar floor up to the top bean surface.",
                    "3. Multiply horizontal slice count by vertical height H (and adjust if the jar neck narrows or top surface is uneven) to compute the total count.",
                    "End with a single final line in the exact format: FINAL_COUNT: <positive integer>",
                ]
            )
        else:
            p = "\n".join(
                [
                    f"Estimate the total number of {desc} using spatial density and occupancy estimation.",
                    "Work through three brief steps:",
                    f"1. Judge how much of the image frame contains {desc} and estimate the typical item size relative to the occupied region.",
                    "2. Account for empty background, overlap between adjacent instances, and foreground/background scale.",
                    "3. Scale representative density and verify against a full-frame sanity check to compute the total count.",
                    "End with a single final line in the exact format: FINAL_COUNT: <positive integer>",
                ]
            )
        return "full", p, VLM_COT_MAX_TOKENS, False

    if strategy_v1 == "grid_subcount_v1":
        if domain == "jar_3d":
            p = "\n".join(
                [
                    "The image has a 2x2 grid splitting it into Q1 (top-left), Q2 (top-right), Q3 (bottom-left), and Q4 (bottom-right).",
                    "Estimate the total number of jelly beans inside the jar (visible plus hidden interior beans).",
                    "Work through three brief steps:",
                    "1. For each quadrant Q1, Q2, Q3, and Q4, count only visible beans whose centers fall inside that quadrant (assign boundary-crossing beans to the single quadrant containing their center).",
                    "2. For each occupied quadrant, estimate the hidden interior beans lying behind that quadrant's visible surface inside the jar volume.",
                    "3. Sum the four quadrant totals (visible + hidden) to compute the total count.",
                    "End with a single final line in the exact format: FINAL_COUNT: <positive integer>",
                ]
            )
        else:
            p = "\n".join(
                [
                    "The image has a 2x2 grid splitting it into Q1 (top-left), Q2 (top-right), Q3 (bottom-left), and Q4 (bottom-right).",
                    f"Estimate the total number of {desc}.",
                    "Work through three brief steps:",
                    "1. Count visible items in Q1, Q2, Q3, and Q4 separately, assigning any boundary-crossing instance strictly to the single quadrant containing its center.",
                    "2. Check that partially occluded instances in dense regions are counted once and no border instance is double-counted.",
                    "3. Sum Q1 + Q2 + Q3 + Q4 to compute the total visible count.",
                    "End with a single final line in the exact format: FINAL_COUNT: <positive integer>",
                ]
            )
        return "grid_2x2", p, VLM_COT_MAX_TOKENS, False

    if strategy_v1 == "tile_zoom_4q":
        quad_label, _, cut_edges = _TILE_QUADS[view]
        if domain == "jar_3d":
            p = "\n".join(
                [
                    f"This image is a 2x zoomed crop of quadrant {quad_label} of a transparent jar of jelly beans. The {cut_edges} of this crop touch neighboring quadrants.",
                    f"Count ONLY the jelly beans (visible surface plus hidden interior beans directly behind them) whose 3D center lies inside this {quad_label} crop; exclude beans mostly cut off across the {cut_edges}. If this quadrant shows only background and no jar beans, output 0.",
                    "Briefly estimate visible and hidden interior beans in this quadrant and compute the quadrant count.",
                    "End with a single final line in the exact format: FINAL_COUNT: <non-negative integer>",
                ]
            )
        else:
            p = "\n".join(
                [
                    f"This image is a 2x zoomed crop of quadrant {quad_label} of a scene containing {desc}. The {cut_edges} of this crop border adjacent quadrants.",
                    f"Count ONLY items whose center lies inside this {quad_label} crop (exclude clipped fragments across the {cut_edges}). If zero instances are centered here, output 0.",
                    "Briefly scan this zoomed region and compute its quadrant count.",
                    "End with a single final line in the exact format: FINAL_COUNT: <non-negative integer>",
                ]
            )
        return view, p, VLM_COT_MAX_TOKENS, True

    if strategy_v1 == "critique_verify_v1":
        vol_str = str(prior_vol_count) if prior_vol_count is not None else "unavailable"
        grid_str = str(prior_grid_count) if prior_grid_count is not None else "unavailable"
        p = "\n".join(
            [
                f"Two prior analyses estimated {desc}:",
                f"- Volumetric/region CoT estimate: {vol_str}",
                f"- 2x2 grid quadrant CoT estimate: {grid_str}",
                "Inspect the image carefully to critique and verify these estimates:",
                "1. Check whether prior estimates undercounted hidden interior layers or overlapping instances, or overcounted boundary crossings.",
                "2. Independently verify the count from the image.",
                "3. Compute a verified final total count.",
                "End with a single final line in the exact format: FINAL_COUNT: <positive integer>",
            ]
        )
        return "full", p, VLM_COT_MAX_TOKENS, False

    raise ValueError(f"Unknown v1 strategy: {strategy_v1!r}")


def _derive_controller_seed(eval_seed: int, scene_id: str, turn_idx: int) -> int:
    payload = f"orch_ctrl:{eval_seed}:{scene_id}:{turn_idx}"
    digest = hashlib.sha256(payload.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") >> 1


def load_jsonl_rows(path: str | Path) -> list[dict[str, Any]]:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"JSONL file not found: {p}")
    rows = [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not rows:
        raise ValueError(f"JSONL file {p} is empty")
    return rows


def fit_scalar_offsets_from_episodes(episodes: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Fit per-domain multiplicative log10 debiasing shifts strictly from training episodes."""
    by_dom: dict[str, list[float]] = defaultdict(list)
    by_dom_losses: dict[str, list[float]] = defaultdict(list)
    for ep in episodes:
        dom = str(ep["domain"])
        pred = float(ep["agg_estimate"])
        truth = float(ep["truth"])
        if pred > 0 and truth > 0:
            by_dom[dom].append(math.log10(truth) - math.log10(pred))
            by_dom_losses[dom].append((math.log10(pred / truth)) ** 2)

    offsets: dict[str, float] = {}
    stats_out: dict[str, dict[str, float]] = {}
    for dom, shifts in sorted(by_dom.items()):
        shift = float(statistics.fmean(shifts))
        factor = float(10.0**shift)
        offsets[dom] = shift
        raw_sle = float(statistics.fmean(by_dom_losses[dom]))
        debiased_sle = float(statistics.fmean((s - shift) ** 2 for s in shifts))
        stats_out[dom] = {
            "n_scenes": float(len(shifts)),
            "log10_shift": shift,
            "multiplier": factor,
            "train_raw_sle": raw_sle,
            "train_in_sample_debiased_sle": debiased_sle,
        }
    return {"offsets_log10": offsets, "fit_stats": stats_out}


def paired_bca(
    a: Sequence[float], b: Sequence[float], *, n_resamples: int = 10_000, seed: int = 42
) -> dict[str, float]:
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    if arr_a.shape != arr_b.shape or arr_a.ndim != 1 or arr_a.size == 0:
        raise ValueError(f"Invalid paired arrays: {arr_a.shape} vs {arr_b.shape}")
    if arr_a.size == 1:
        diff = float(arr_a[0] - arr_b[0])
        return {
            "n_scenes": 1.0,
            "mean_a": float(arr_a[0]),
            "mean_b": float(arr_b[0]),
            "mean_diff": diff,
            "bca_ci_low": diff,
            "bca_ci_high": diff,
            "wilcoxon_stat": 0.0,
            "wilcoxon_p": 1.0,
        }
    res = bca_paired_bootstrap(arr_a, arr_b, n_boot=n_resamples, seed=seed, alpha=0.05)
    return {
        "n_scenes": float(res.n_scenes),
        "mean_a": float(res.mean_a),
        "mean_b": float(res.mean_b),
        "mean_diff": float(res.mean_diff),
        "bca_ci_low": float(res.ci_low),
        "bca_ci_high": float(res.ci_high),
        "wilcoxon_stat": float(res.wilcoxon_stat),
        "wilcoxon_p": float(res.wilcoxon_p),
    }


async def _post_json_with_retry(
    client: httpx.AsyncClient,
    url: str,
    payload: Mapping[str, Any],
    *,
    label: str = "VLM",
    max_retries: int = 2,
    backoff: float = 0.5,
) -> tuple[dict[str, Any], float, int]:
    last_err = "unknown"
    for attempt in range(max_retries + 1):
        t0 = time.perf_counter()
        try:
            resp = await client.post(url, json=payload)
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            last_err = f"{type(exc).__name__}: {exc}"
        else:
            lat_ms = (time.perf_counter() - t0) * 1000.0
            if resp.status_code == 200:
                return resp.json(), lat_ms, attempt
            if resp.status_code in _RETRYABLE_CODES or 500 <= resp.status_code < 600:
                last_err = f"HTTP {resp.status_code}"
            else:
                raise RuntimeError(f"{label} non-retryable HTTP {resp.status_code}: {resp.text[:300]}")
        if attempt < max_retries:
            await asyncio.sleep(backoff * (2**attempt))
    raise RuntimeError(f"{label} failed after {max_retries + 1} attempts: {last_err}")


async def _post_vlm_with_retry(
    client: httpx.AsyncClient,
    url: str,
    payload: Mapping[str, Any],
    *,
    max_retries: int = 2,
    backoff: float = 0.5,
) -> tuple[dict[str, Any], float, int]:
    return await _post_json_with_retry(client, url, payload, label="VLM", max_retries=max_retries, backoff=backoff)


async def _run_raw_vlm_draw(
    client: httpx.AsyncClient,
    *,
    vlm_v1_url: str,
    vlm_model: str,
    row: Mapping[str, Any],
    strategy: str,
    temperature: float,
    min_p: float,
    seed: int,
    prior_valid_guesses: Sequence[int] = (),
    view_override: str | None = None,
    prompt_override: str | None = None,
    max_tokens_override: int | None = None,
    allow_zero: bool = False,
    parse_strategy: str | None = None,
) -> dict[str, Any]:
    domain = str(row.get("domain") or "jar_3d")
    desc = str(row.get("target_description") or "items in the scene")
    if prompt_override is not None:
        view = view_override or "full"
        prompt_text = prompt_override
        max_tokens = int(max_tokens_override or VLM_COT_MAX_TOKENS)
    else:
        view, prompt_text, max_tokens = build_strategy_vlm_prompt(
            strategy=strategy,
            domain=domain,
            target_description=desc,
            prior_valid_guesses=prior_valid_guesses,
        )
        if max_tokens_override is not None:
            max_tokens = int(max_tokens_override)
    image_b64 = await asyncio.to_thread(_get_any_view_base64, str(row["image_path"]), view)
    payload = build_vlm_chat_payload(
        image_b64=image_b64,
        model=vlm_model,
        prompt_text=prompt_text,
        temperature=temperature,
        max_tokens=max_tokens,
        min_p=min_p,
        seed=seed,
    )
    body, lat_ms, retries = await _post_vlm_with_retry(client, f"{vlm_v1_url}/chat/completions", payload)
    choice = body["choices"][0]
    raw_text = (choice.get("message") or {}).get("content") or ""
    finish_reason = choice.get("finish_reason") or choice.get("stop_reason")
    comp_toks = int((body.get("usage") or {}).get("completion_tokens") or 0)
    eff_strat = parse_strategy or strategy
    parsed = parse_vlm_response(
        raw_text,
        finish_reason if isinstance(finish_reason, str) else None,
        strategy=eff_strat,
        completion_tokens=comp_toks,
        max_tokens=max_tokens,
        allow_zero=allow_zero,
    )
    lp = extract_vlm_confidences(choice, parsed_count=parsed.guess, valid=parsed.valid)
    return {
        "scene_id": str(row["scene_id"]),
        "domain": domain,
        "truth": float(row["answer"]),
        "fallback_count": float(row["fallback_count"]),
        "strategy": strategy,
        "view": view,
        "temperature": float(temperature),
        "min_p": float(min_p),
        "max_tokens": int(max_tokens),
        "seed": int(seed),
        "valid": bool(parsed.valid),
        "guess": parsed.guess,
        "failure_reason": parsed.failure_reason,
        "completion_tokens": comp_toks,
        "latency_ms": lat_ms,
        "retries": retries,
        "logprobs_present": bool(lp["logprobs_present"]),
        "bottom10_conf": lp["bottom10_conf"],
        "lowest_group_conf": lp["lowest_group_conf"],
        "answer_token_prob": lp["answer_token_prob"],
    }


def _summarize_stage_a_arm(recs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    valids = [r for r in recs if r["valid"] and r["guess"] is not None]
    pos_valids = [r for r in valids if float(r["guess"]) > 0]
    errs = [math.log10(float(r["guess"]) / float(r["truth"])) for r in pos_valids]
    trunc = sum(1 for r in recs if r.get("failure_reason") == "truncated")
    nondig = sum(1 for r in recs if r.get("failure_reason") == "non_digit")
    return {
        "n": len(recs),
        "valid": len(valids),
        "valid_rate": len(valids) / len(recs) if recs else 0.0,
        "truncated": trunc,
        "truncated_rate": trunc / len(recs) if recs else 0.0,
        "non_digit": nondig,
        "logprobs_rate": sum(1 for r in recs if r.get("logprobs_present")) / len(recs) if recs else 0.0,
        "mean_tokens": float(statistics.fmean(float(r["completion_tokens"]) for r in recs)) if recs else 0.0,
        "draw_sle_valid": float(statistics.fmean(e * e for e in errs)) if errs else None,
        "signed_bias_valid": float(statistics.fmean(errs)) if errs else None,
        "retries": sum(int(r.get("retries") or 0) for r in recs),
    }


async def run_stage_a_ablation(
    *,
    dataset_path: Path,
    vlm_url: str,
    vlm_model: str,
    output_dir: Path,
    vlm_timeout: float = 180.0,
    max_concurrent: int = 16,
    fail_if_v2_below_85: bool = False,
) -> dict[str, Any]:
    """Run Stage A1 (2x2 decoding factorial) + Stage A2 (matched 640-tok v1 vs v2 A/B & tile_zoom_4q)."""
    rows = load_jsonl_rows(dataset_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    phase1_ckpt = output_dir / "stage_a_phase1_draws.jsonl"
    vlm_v1 = normalize_v1_base_url(vlm_url)
    sem = asyncio.Semaphore(max_concurrent)
    draws_log: list[dict[str, Any]] = []

    async with httpx.AsyncClient(timeout=httpx.Timeout(vlm_timeout)) as client:

        async def _guarded(coro):
            async with sem:
                return await coro

        # Spec entry: (arm_tag, row, strategy_label, view, prompt_override, max_tokens, T, min_p, draw_idx, allow_zero, parse_strat)
        specs: list[tuple[str, Mapping[str, Any], str, str, str | None, int, float, float, int, bool, str]] = []
        for row in rows:
            dom = str(row.get("domain") or "jar_3d")
            desc = str(row.get("target_description") or "items in this scene")

            # Stage A1: 2x2 factorial on unchanged volumetric_cot at T=0.7 (3 draws/scene)
            for max_tok in (384, 640):
                for min_p in (0.0, 0.05):
                    for d_idx in (1, 2, 3):
                        tag = f"a1_max{max_tok}_minp{int(round(min_p * 100)):02d}"
                        specs.append(
                            (
                                tag,
                                row,
                                "volumetric_cot",
                                "full",
                                None,
                                max_tok,
                                0.7,
                                min_p,
                                d_idx,
                                False,
                                "volumetric_cot",
                            )
                        )

            # Stage A2 Pass 1: original v1 vs fixed v2 at matched max_tokens=640 (+ direct at VLM_DIRECT_MAX_TOKENS=24)
            specs.append(("direct_t0", row, "direct", "full", None, 24, 0.0, 0.0, 1, False, "direct"))
            specs.append(
                (
                    "vol_cot_t0",
                    row,
                    "volumetric_cot",
                    "full",
                    None,
                    VLM_COT_MAX_TOKENS,
                    0.0,
                    0.0,
                    1,
                    False,
                    "volumetric_cot",
                )
            )

            for T, mp in ((0.0, 0.0), (0.7, VLM_COT_MIN_P)):
                t_lbl = "t0" if T == 0.0 else "t07"
                # v1 prompts (exact Gate-0 wording, matched max_tokens=640)
                v_p1, txt_p1, mt_p1, az_p1 = _build_v1_prompt_and_view(
                    strategy_v1="packing_geometry_cot_v1", domain=dom, target_description=desc
                )
                specs.append(
                    (
                        f"pack_v1_{t_lbl}",
                        row,
                        "packing_geometry_cot_v1",
                        v_p1,
                        txt_p1,
                        mt_p1,
                        T,
                        mp,
                        1,
                        az_p1,
                        "packing_geometry_cot",
                    )
                )
                v_g1, txt_g1, mt_g1, az_g1 = _build_v1_prompt_and_view(
                    strategy_v1="grid_subcount_v1", domain=dom, target_description=desc
                )
                specs.append(
                    (
                        f"grid_v1_{t_lbl}",
                        row,
                        "grid_subcount_v1",
                        v_g1,
                        txt_g1,
                        mt_g1,
                        T,
                        mp,
                        1,
                        az_g1,
                        "grid_subcount",
                    )
                )
                # v2 prompts (fixed orchestrator_env prompts, matched max_tokens=640)
                specs.append(
                    (
                        f"pack_v2_{t_lbl}",
                        row,
                        "packing_geometry_cot_v2",
                        "full",
                        None,
                        VLM_COT_MAX_TOKENS,
                        T,
                        mp,
                        1,
                        False,
                        "packing_geometry_cot",
                    )
                )
                specs.append(
                    (
                        f"grid_v2_{t_lbl}",
                        row,
                        "grid_subcount_v2",
                        "grid_2x2",
                        None,
                        VLM_COT_MAX_TOKENS,
                        T,
                        mp,
                        1,
                        False,
                        "grid_subcount",
                    )
                )

            # tile_zoom_4q at MATCHED max_tokens=640 (eliminating Gate-0 384 cap confound!)
            for q in ("tile_q1", "tile_q2", "tile_q3", "tile_q4"):
                v_tq, txt_tq, mt_tq, az_tq = _build_v1_prompt_and_view(
                    strategy_v1="tile_zoom_4q", domain=dom, target_description=desc, view=q
                )
                specs.append(
                    (f"tile4q_640_{q}", row, "tile_zoom_4q", v_tq, txt_tq, mt_tq, 0.0, 0.0, 1, az_tq, "tile_zoom_4q")
                )

        async def _run_spec(sp):
            arm_tag, row, s_lbl, view, p_ovr, mt, T, mp, d_idx, az, p_strat = sp
            seed = compute_orchestrator_vlm_seed("stage_a", str(row["scene_id"]), arm_tag, s_lbl, view, T, d_idx)
            kwargs: dict[str, Any] = {
                "vlm_v1_url": vlm_v1,
                "vlm_model": vlm_model,
                "row": row,
                "strategy": p_strat,
                "temperature": T,
                "min_p": mp,
                "seed": seed,
                "max_tokens_override": mt,
                "allow_zero": az,
                "parse_strategy": p_strat,
            }
            if p_ovr is not None:
                kwargs["view_override"] = view
                kwargs["prompt_override"] = p_ovr
            res = await _run_raw_vlm_draw(client, **kwargs)
            res["arm_tag"] = arm_tag
            res["strategy_label"] = s_lbl
            return res

        total_p1 = len(specs)
        done_p1 = 0

        async def _run_spec_tracked(sp):
            nonlocal done_p1
            res = await _guarded(_run_spec(sp))
            done_p1 += 1
            if done_p1 % 200 == 0 or done_p1 == total_p1:
                logger.info("Stage A Pass 1 progress: %d/%d draws", done_p1, total_p1)
            return res

        loaded_p1: list[dict[str, Any]] | None = None
        if phase1_ckpt.is_file():
            try:
                cand_rows = [
                    json.loads(ln) for ln in phase1_ckpt.read_text(encoding="utf-8").splitlines() if ln.strip()
                ]
                if len(cand_rows) == total_p1:
                    loaded_p1 = cand_rows
                    logger.info("Stage A Pass 1 loaded %d draws from checkpoint %s", len(loaded_p1), phase1_ckpt)
            except (json.JSONDecodeError, OSError):
                loaded_p1 = None

        if loaded_p1 is not None:
            phase1_res = loaded_p1
        else:
            phase1_res = list(await asyncio.gather(*[_run_spec_tracked(sp) for sp in specs]))
            tmp_ckpt = phase1_ckpt.with_suffix(".jsonl.tmp")
            tmp_ckpt.write_text("".join(json.dumps(r) + "\n" for r in phase1_res), encoding="utf-8")
            tmp_ckpt.replace(phase1_ckpt)
        draws_log.extend(phase1_res)

        prior_by_tag: dict[tuple[str, str], int] = {}
        for r in phase1_res:
            if r["valid"] and r["guess"] is not None:
                prior_by_tag[(r["scene_id"], r["arm_tag"])] = int(r["guess"])

        # Pass 2: original critique_verify_v1 vs fixed verify_recount_v2 (T=0.0 & T=0.4)
        async def _run_verify_v1(row: Mapping[str, Any], T: float) -> dict[str, Any]:
            sid = str(row["scene_id"])
            dom = str(row.get("domain") or "jar_3d")
            desc = str(row.get("target_description") or "items in this scene")
            t_lbl = "t0" if T == 0.0 else "t04"
            arm_tag = f"verify_v1_{t_lbl}"
            v_cv, txt_cv, mt_cv, _ = _build_v1_prompt_and_view(
                strategy_v1="critique_verify_v1",
                domain=dom,
                target_description=desc,
                prior_vol_count=prior_by_tag.get((sid, "vol_cot_t0")),
                prior_grid_count=prior_by_tag.get((sid, "grid_v1_t0")),
            )
            seed = compute_orchestrator_vlm_seed("stage_a", sid, arm_tag, "critique_verify_v1", v_cv, T, 1)
            res = await _run_raw_vlm_draw(
                client,
                vlm_v1_url=vlm_v1,
                vlm_model=vlm_model,
                row=row,
                strategy="critique_verify_v1",
                temperature=T,
                min_p=VLM_COT_MIN_P if T > 0 else 0.0,
                seed=seed,
                view_override=v_cv,
                prompt_override=txt_cv,
                max_tokens_override=mt_cv,
                parse_strategy="verify_recount",
            )
            res["arm_tag"] = arm_tag
            res["strategy_label"] = "critique_verify_v1"
            return res

        async def _run_verify_v2(row: Mapping[str, Any], T: float) -> dict[str, Any]:
            sid = str(row["scene_id"])
            t_lbl = "t0" if T == 0.0 else "t04"
            arm_tag = f"verify_v2_{t_lbl}"
            priors = [c for k in ("vol_cot_t0", "grid_v1_t0") if (c := prior_by_tag.get((sid, k))) is not None]
            seed = compute_orchestrator_vlm_seed("stage_a", sid, arm_tag, "verify_recount", "full", T, 1)
            res = await _run_raw_vlm_draw(
                client,
                vlm_v1_url=vlm_v1,
                vlm_model=vlm_model,
                row=row,
                strategy="verify_recount",
                temperature=T,
                min_p=VLM_COT_MIN_P if T > 0 else 0.0,
                seed=seed,
                prior_valid_guesses=priors,
                parse_strategy="verify_recount",
            )
            res["arm_tag"] = arm_tag
            res["strategy_label"] = "verify_recount_v2"
            return res

        p2_specs = [("v1", r, T) for r in rows for T in (0.0, 0.4)] + [("v2", r, T) for r in rows for T in (0.0, 0.4)]
        total_p2 = len(p2_specs)
        done_p2 = 0

        async def _run_p2_tracked(kind: str, r: Mapping[str, Any], T: float) -> dict[str, Any]:
            nonlocal done_p2
            coro = _run_verify_v1(r, T) if kind == "v1" else _run_verify_v2(r, T)
            res = await _guarded(coro)
            done_p2 += 1
            if done_p2 % 50 == 0 or done_p2 == total_p2:
                logger.info("Stage A Pass 2 progress: %d/%d verify draws", done_p2, total_p2)
            return res

        draws_log.extend(await asyncio.gather(*[_run_p2_tracked(k, r, T) for k, r, T in p2_specs]))

    # --- Summarize Stage A1: 2x2 factorial (max_tokens in {384,640} x min_p in {0.00,0.05}) ---
    a1_cells: dict[str, Any] = {}
    for mt in (384, 640):
        for mp in (0.0, 0.05):
            key = f"max{mt}_minp{int(round(mp * 100)):02d}"
            sub = [d for d in draws_log if d["arm_tag"] == f"a1_{key}"]
            by_sid: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for d in sub:
                by_sid[d["scene_id"]].append(d)
            sles_all, sles_jar, sles_kub = [], [], []
            fbs = 0
            for _sid, srecs in sorted(by_sid.items()):
                dom = srecs[0]["domain"]
                truth = float(srecs[0]["truth"])
                fb = float(srecs[0]["fallback_count"])
                vgs = [int(r["guess"]) for r in srecs if r["valid"] and r["guess"] is not None]
                if not vgs:
                    fbs += 1
                err = (math.log10(compute_log10_median_aggregate(vgs, fallback_count=fb) / truth)) ** 2
                sles_all.append(err)
                (sles_jar if dom == "jar_3d" else sles_kub).append(err)
            cell = _summarize_stage_a_arm(sub)
            cell["scene_sle_3draw_combined"] = float(statistics.fmean(sles_all))
            cell["scene_sle_3draw_jar"] = float(statistics.fmean(sles_jar)) if sles_jar else None
            cell["scene_sle_3draw_kub"] = float(statistics.fmean(sles_kub)) if sles_kub else None
            cell["scene_fallbacks"] = fbs
            cell["by_domain"] = {
                "jar_3d": _summarize_stage_a_arm([d for d in sub if d["domain"] == "jar_3d"]),
                "kubri_2d": _summarize_stage_a_arm([d for d in sub if d["domain"] == "kubri_2d"]),
            }
            a1_cells[key] = cell

    a1_effects = {
        "valid_rate_main_effect_640_minus_384": 0.5
        * (
            (a1_cells["max640_minp00"]["valid_rate"] - a1_cells["max384_minp00"]["valid_rate"])
            + (a1_cells["max640_minp05"]["valid_rate"] - a1_cells["max384_minp05"]["valid_rate"])
        ),
        "valid_rate_main_effect_minp05_minus_00": 0.5
        * (
            (a1_cells["max384_minp05"]["valid_rate"] - a1_cells["max384_minp00"]["valid_rate"])
            + (a1_cells["max640_minp05"]["valid_rate"] - a1_cells["max640_minp00"]["valid_rate"])
        ),
        "valid_rate_interaction": (
            (a1_cells["max640_minp05"]["valid_rate"] - a1_cells["max640_minp00"]["valid_rate"])
            - (a1_cells["max384_minp05"]["valid_rate"] - a1_cells["max384_minp00"]["valid_rate"])
        ),
        "sle_main_effect_640_minus_384": 0.5
        * (
            (
                a1_cells["max640_minp00"]["scene_sle_3draw_combined"]
                - a1_cells["max384_minp00"]["scene_sle_3draw_combined"]
            )
            + (
                a1_cells["max640_minp05"]["scene_sle_3draw_combined"]
                - a1_cells["max384_minp05"]["scene_sle_3draw_combined"]
            )
        ),
        "sle_main_effect_minp05_minus_00": 0.5
        * (
            (
                a1_cells["max384_minp05"]["scene_sle_3draw_combined"]
                - a1_cells["max384_minp00"]["scene_sle_3draw_combined"]
            )
            + (
                a1_cells["max640_minp05"]["scene_sle_3draw_combined"]
                - a1_cells["max640_minp00"]["scene_sle_3draw_combined"]
            )
        ),
    }

    # --- Summarize Stage A2: matched-640 original v1 vs fixed v2 + tile_zoom_4q@640 ---
    a2_arms: dict[str, Any] = {}
    for tag in sorted({d["arm_tag"] for d in draws_log if not d["arm_tag"].startswith("a1_")}):
        sub = [d for d in draws_log if d["arm_tag"] == tag]
        a2_arms[tag] = {
            "combined": _summarize_stage_a_arm(sub),
            "jar_3d": _summarize_stage_a_arm([d for d in sub if d["domain"] == "jar_3d"]),
            "kubri_2d": _summarize_stage_a_arm([d for d in sub if d["domain"] == "kubri_2d"]),
        }

    # Aggregate tile_zoom_4q scene-level 4-quadrant sums at matched max_tokens=640
    tile_by_scene: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for d in draws_log:
        if d["strategy_label"] == "tile_zoom_4q":
            tile_by_scene[d["scene_id"]].append(d)
    tile_eval: dict[str, Any] = {}
    for scope, dom_f in (("combined", None), ("jar_3d", "jar_3d"), ("kubri_2d", "kubri_2d")):
        sles, ok4, fbs, toks = [], 0, 0, []
        for _sid, srecs in sorted(tile_by_scene.items()):
            dom = srecs[0]["domain"]
            if dom_f is not None and dom != dom_f:
                continue
            truth = float(srecs[0]["truth"])
            fb = float(srecs[0]["fallback_count"])
            toks.append(float(sum(float(r["completion_tokens"]) for r in srecs)))
            if len(srecs) == 4 and all(r["valid"] and r["guess"] is not None for r in srecs):
                ok4 += 1
                qsum = sum(int(r["guess"]) for r in srecs)
                pred = float(qsum) if qsum >= 1 else fb
                if qsum < 1:
                    fbs += 1
            else:
                pred = fb
                fbs += 1
            sles.append((math.log10(pred / truth)) ** 2)
        tile_eval[scope] = {
            "n_scenes": len(sles),
            "all4_valid_scenes": ok4,
            "all4_valid_rate": ok4 / len(sles) if sles else 0.0,
            "fallback_count": fbs,
            "mean_sle": float(statistics.fmean(sles)) if sles else None,
            "mean_tokens": float(statistics.fmean(toks)) if toks else 0.0,
        }

    # Paired v2 - v1 deltas (combining both temperatures evaluated per pair)
    def _pair_delta(v1_tags: tuple[str, ...], v2_tags: tuple[str, ...]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for scope, dom_f in (("combined", None), ("jar_3d", "jar_3d"), ("kubri_2d", "kubri_2d")):
            r1 = [d for d in draws_log if d["arm_tag"] in v1_tags and (dom_f is None or d["domain"] == dom_f)]
            r2 = [d for d in draws_log if d["arm_tag"] in v2_tags and (dom_f is None or d["domain"] == dom_f)]
            s1, s2 = _summarize_stage_a_arm(r1), _summarize_stage_a_arm(r2)
            out[scope] = {
                "v1_valid_rate": s1["valid_rate"],
                "v2_valid_rate": s2["valid_rate"],
                "delta_valid_rate": s2["valid_rate"] - s1["valid_rate"],
                "v1_mean_tokens": s1["mean_tokens"],
                "v2_mean_tokens": s2["mean_tokens"],
                "v1_draw_sle": s1["draw_sle_valid"],
                "v2_draw_sle": s2["draw_sle_valid"],
                "v1_bias": s1["signed_bias_valid"],
                "v2_bias": s2["signed_bias_valid"],
            }
        return out

    v2_vs_v1 = {
        "packing_geometry_cot": _pair_delta(("pack_v1_t0", "pack_v1_t07"), ("pack_v2_t0", "pack_v2_t07")),
        "grid_subcount": _pair_delta(("grid_v1_t0", "grid_v1_t07"), ("grid_v2_t0", "grid_v2_t07")),
        "verify_recount": _pair_delta(("verify_v1_t0", "verify_v1_t04"), ("verify_v2_t0", "verify_v2_t04")),
    }

    # Check Phase 5 v2 tool gates (>= 85% validity on all 5 orchestrator_env tools)
    v2_map = {
        "direct": [d for d in draws_log if d["arm_tag"] == "direct_t0"],
        "volumetric_cot": [d for d in draws_log if d["arm_tag"] in ("vol_cot_t0", "a1_max640_minp05")],
        "packing_geometry_cot": [d for d in draws_log if d["arm_tag"] in ("pack_v2_t0", "pack_v2_t07")],
        "grid_subcount": [d for d in draws_log if d["arm_tag"] in ("grid_v2_t0", "grid_v2_t07")],
        "verify_recount": [d for d in draws_log if d["arm_tag"] in ("verify_v2_t0", "verify_v2_t04")],
    }
    v2_validity = {
        st: sum(1 for r in recs if r["valid"]) / len(recs) if recs else 0.0 for st, recs in sorted(v2_map.items())
    }
    all_v2_ok = all(v >= 0.85 for v in v2_validity.values()) and set(VALID_STRATEGIES).issubset(v2_validity)

    # Valid-only oracle at T=0 on untouched dev_val (strictly no fallback cheating)
    def _valid_only_oracle(arm_tags: Sequence[str]) -> dict[str, Any]:
        by_sid: dict[str, dict[str, Any]] = defaultdict(dict)
        for d in draws_log:
            if d["arm_tag"] in arm_tags:
                by_sid[d["scene_id"]][d["arm_tag"]] = d
        errs_all, errs_jar, errs_kub = [], [], []
        picks: dict[str, Counter[str]] = defaultdict(Counter)
        fbs = 0
        for row in rows:
            sid = str(row["scene_id"])
            dom = str(row.get("domain") or "jar_3d")
            truth = float(row["answer"])
            fb = float(row["fallback_count"])
            smap = by_sid.get(sid, {})
            valids = [(tag, r) for tag, r in smap.items() if r["valid"] and r["guess"] is not None]
            if valids:
                best_tag, best_r = min(valids, key=lambda kv: (math.log10(float(kv[1]["guess"]) / truth)) ** 2)
                err = (math.log10(float(best_r["guess"]) / truth)) ** 2
                picks[dom][best_tag] += 1
            else:
                err = (math.log10(fb / truth)) ** 2
                fbs += 1
            errs_all.append(err)
            (errs_jar if dom == "jar_3d" else errs_kub).append(err)
        return {
            "combined_sle": float(statistics.fmean(errs_all)) if errs_all else None,
            "jar_3d_sle": float(statistics.fmean(errs_jar)) if errs_jar else None,
            "kubri_2d_sle": float(statistics.fmean(errs_kub)) if errs_kub else None,
            "fallback_count": fbs,
            "pick_counts": {k: dict(v) for k, v in picks.items()},
        }

    valid_only_oracle = {
        "v1_arms_t0": _valid_only_oracle(("direct_t0", "vol_cot_t0", "pack_v1_t0", "grid_v1_t0", "verify_v1_t0")),
        "v2_arms_t0": _valid_only_oracle(("direct_t0", "vol_cot_t0", "pack_v2_t0", "grid_v2_t0", "verify_v2_t0")),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "stage_a_draws.jsonl").write_text("".join(json.dumps(r) + "\n" for r in draws_log), encoding="utf-8")
    summary = {
        "n_scenes": len(rows),
        "total_calls": len(draws_log),
        "stage_a1_2x2_factorial": {"cells": a1_cells, "effects": a1_effects},
        "stage_a2_arms": a2_arms,
        "stage_a2_tile_zoom_4q_at_640": tile_eval,
        "stage_a2_v2_minus_v1": v2_vs_v1,
        "stage_a2_valid_only_oracle_t0": valid_only_oracle,
        "v2_strategy_validity_overall": v2_validity,
        "all_5_v2_tools_valid_ge_85pct": all_v2_ok,
        "logprobs_coverage_all": sum(1 for r in draws_log if r.get("logprobs_present")) / len(draws_log),
        "total_http_retries": sum(int(r.get("retries") or 0) for r in draws_log),
    }
    (output_dir / "stage_a_ablation.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    logger.info(
        "Stage A complete (%d calls): v2_ok=%s, v2_valid=%s, A1_main_tokens_effect=%.3f, A1_main_minp_effect=%.3f",
        len(draws_log),
        all_v2_ok,
        {k: round(v, 3) for k, v in v2_validity.items()},
        a1_effects["valid_rate_main_effect_640_minus_384"],
        a1_effects["valid_rate_main_effect_minp05_minus_00"],
    )
    if fail_if_v2_below_85 and not all_v2_ok:
        raise RuntimeError(
            f"Stage A tool gate FAILED (<85% valid on v2 tools): { {k: round(v, 4) for k, v in v2_validity.items()} }"
        )
    return summary


async def _run_static_baseline_episodes(
    *,
    vlm_v1_url: str,
    vlm_model: str,
    rows: Sequence[Mapping[str, Any]],
    split_name: str,
    strategy: str,
    temperature: float,
    min_p: float,
    k_draws: int,
    arm_name: str,
    seeds: Sequence[int] = (0,),
    vlm_timeout: float = 180.0,
    max_concurrent: int = 16,
) -> list[dict[str, Any]]:
    sem = asyncio.Semaphore(max_concurrent)
    total_eps = len(seeds) * len(rows)
    done_eps = 0
    async with httpx.AsyncClient(timeout=httpx.Timeout(vlm_timeout)) as client:

        async def _eval_one(seed: int, row: Mapping[str, Any]) -> dict[str, Any]:
            nonlocal done_eps
            sid = str(row["scene_id"])
            dom = str(row.get("domain") or "jar_3d")
            truth = float(row["answer"])
            fb = float(row["fallback_count"])
            view = "grid_2x2" if strategy == "grid_subcount" else "full"
            draws = []
            for d_idx in range(1, k_draws + 1):
                vlm_seed = compute_orchestrator_vlm_seed(
                    split_name, sid, f"{arm_name}_s{seed}", strategy, view, temperature, d_idx
                )
                async with sem:
                    res = await _run_raw_vlm_draw(
                        client,
                        vlm_v1_url=vlm_v1_url,
                        vlm_model=vlm_model,
                        row=row,
                        strategy=strategy,
                        temperature=temperature,
                        min_p=min_p,
                        seed=vlm_seed,
                    )
                draws.append(res)
            valids = [int(d["guess"]) for d in draws if d["valid"] and d["guess"] is not None]
            used_fb = len(valids) == 0
            pred = compute_log10_median_aggregate(valids, fallback_count=fb)
            loss_sq = (math.log10(pred / truth)) ** 2
            done_eps += 1
            if done_eps % 100 == 0 or done_eps == total_eps:
                logger.info("Baseline [%s/%s] progress: %d/%d episodes", split_name, arm_name, done_eps, total_eps)
            return {
                "arm": arm_name,
                "seed": int(seed),
                "scene_id": sid,
                "domain": dom,
                "truth": truth,
                "fallback_count": fb,
                "episode_invalid": False,
                "truncated": False,
                "agg_estimate": pred,
                "loss_log10_sq": loss_sq,
                "mae_beans": abs(pred - truth),
                "used_fallback": used_fb,
                "num_vlm_calls": k_draws,
                "valid_vlm_calls": len(valids),
                "vlm_completion_tokens": float(sum(float(d["completion_tokens"]) for d in draws)),
                "vlm_latency_ms": float(sum(float(d["latency_ms"]) for d in draws)),
                "controller_completion_tokens": 0.0,
                "controller_latency_ms": 0.0,
                "strategies": [d["strategy"] for d in draws],
                "temperatures": [d["temperature"] for d in draws],
                "format_ok_turns": [],
                "finalized": True,
                "draws": draws,
            }

        tasks = [_eval_one(sd, row) for sd in seeds for row in rows]
        return list(await asyncio.gather(*tasks))


def _derive_3x_from_5x_episodes(
    episodes_5x: Sequence[Mapping[str, Any]], *, arm_name: str = "static_3x_vol_cot_t07"
) -> list[dict[str, Any]]:
    out = []
    for ep in episodes_5x:
        draws = list(ep["draws"])[:3]
        truth = float(ep["truth"])
        fb = float(ep["fallback_count"])
        valids = [int(d["guess"]) for d in draws if d["valid"] and d["guess"] is not None]
        used_fb = len(valids) == 0
        pred = compute_log10_median_aggregate(valids, fallback_count=fb)
        out.append(
            {
                **ep,
                "arm": arm_name,
                "agg_estimate": pred,
                "loss_log10_sq": (math.log10(pred / truth)) ** 2,
                "mae_beans": abs(pred - truth),
                "used_fallback": used_fb,
                "num_vlm_calls": len(draws),
                "valid_vlm_calls": len(valids),
                "vlm_completion_tokens": float(sum(float(d["completion_tokens"]) for d in draws)),
                "vlm_latency_ms": float(sum(float(d["latency_ms"]) for d in draws)),
                "draws": draws,
            }
        )
    return out


def _apply_scalar_offsets(
    episodes_5x: Sequence[Mapping[str, Any]],
    offsets_log10: Mapping[str, float],
    *,
    arm_name: str = "train_scalar_debiased_5x_vol",
) -> list[dict[str, Any]]:
    out = []
    for ep in episodes_5x:
        dom = str(ep["domain"])
        shift = float(offsets_log10.get(dom, 0.0))
        pred = float(ep["agg_estimate"]) * (10.0**shift)
        truth = float(ep["truth"])
        out.append(
            {
                **ep,
                "arm": arm_name,
                "agg_estimate": pred,
                "loss_log10_sq": (math.log10(pred / truth)) ** 2,
                "mae_beans": abs(pred - truth),
            }
        )
    return out


async def run_fit_train_offsets(
    *,
    halo_train_path: Path,
    kubri_train_path: Path,
    vlm_url: str,
    vlm_model: str,
    output_path: Path,
    vlm_timeout: float = 180.0,
    max_concurrent: int = 16,
) -> dict[str, Any]:
    """Fit frozen out-of-sample scalar-debiasing shifts on training splits only."""
    vlm_v1 = normalize_v1_base_url(vlm_url)
    train_rows = load_jsonl_rows(halo_train_path) + load_jsonl_rows(kubri_train_path)
    eps = await _run_static_baseline_episodes(
        vlm_v1_url=vlm_v1,
        vlm_model=vlm_model,
        rows=train_rows,
        split_name="stage_b_train_fit",
        strategy="volumetric_cot",
        temperature=0.7,
        min_p=VLM_COT_MIN_P,
        k_draws=5,
        arm_name="train_static_5x_vol_cot_t07",
        seeds=(0,),
        vlm_timeout=vlm_timeout,
        max_concurrent=max_concurrent,
    )
    fitted = fit_scalar_offsets_from_episodes(eps)
    payload = {
        "vlm_model": vlm_model,
        "fitted_on": {"halo_train": str(halo_train_path), "kubri_train": str(kubri_train_path)},
        **fitted,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    logger.info("Stage B frozen training scalar offsets -> %s: %s", output_path, payload["fit_stats"])
    return payload


async def _query_controller_turn(
    client: httpx.AsyncClient,
    *,
    controller_v1_url: str,
    controller_model: str,
    messages: list[dict[str, Any]],
    temperature: float,
    max_tokens: int,
    seed: int,
    max_retries: int = 2,
    backoff: float = 0.5,
) -> dict[str, Any]:
    payload = {
        "model": controller_model,
        "messages": messages,
        "temperature": float(temperature),
        "top_p": 1.0,
        "top_k": -1,
        "min_p": 0.0,
        "repetition_penalty": 1.0,
        "max_tokens": int(max_tokens),
        "seed": int(seed),
    }
    body, lat_ms, _ = await _post_json_with_retry(
        client,
        f"{controller_v1_url}/chat/completions",
        payload,
        label="Controller",
        max_retries=max_retries,
        backoff=backoff,
    )
    choice = body["choices"][0]
    msg = choice.get("message") or {}
    usage = body.get("usage") or {}
    finish_reason = choice.get("finish_reason") or choice.get("stop_reason")
    return {
        "text": msg.get("content") or "",
        "finish_reason": finish_reason,
        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
        "completion_tokens": int(usage.get("completion_tokens") or 0),
        "latency_ms": lat_ms,
    }


def _episode_from_trajectory(
    *,
    arm_name: str,
    seed: int,
    row: Mapping[str, Any],
    traj: Trajectory,
    env_metrics: Mapping[str, float],
    controller_turns: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    info = traj.info
    turns = info.get("turn_records", [])
    return {
        "arm": arm_name,
        "seed": int(seed),
        "scene_id": str(row["scene_id"]),
        "domain": str(row.get("domain") or "jar_3d"),
        "truth": float(row["answer"]),
        "fallback_count": float(row["fallback_count"]),
        "episode_invalid": bool(traj.episode_invalid),
        "invalid_reason": info.get(EPISODE_INVALID_REASON_KEY),
        "truncated": bool(traj.truncated),
        "finalized": bool(info.get("finalized_cleanly", False)),
        "final_count": info.get("final_count"),
        "early_finalize_refusals": int(info.get("early_finalize_refusals", 0)),
        "strategies": [t["strategy"] for t in turns],
        "temperatures": [t["temperature"] for t in turns],
        "vlm_guesses": [t["vlm_guess"] for t in turns],
        "valid_flags": [t["vlm_valid"] for t in turns],
        "format_ok_turns": list(info.get("format_ok_turns", [])),
        "turn_records": turns,
        "agg_estimate": info.get("agg_estimate"),
        "loss_log10_sq": info.get("outcome/loss_log10_sq"),
        "mae_beans": info.get("outcome/mae_beans"),
        "used_fallback": bool(info.get("outcome/used_fallback", 0.0)),
        "num_vlm_calls": len(turns),
        "valid_vlm_calls": sum(1 for t in turns if t.get("vlm_valid")),
        "objective": info.get(REWARD_COMPONENTS_KEY, {}).get("reward/objective"),
        "total_reward": float(traj.total_reward),
        "reward_components": dict(info.get(REWARD_COMPONENTS_KEY, {})),
        "controller_prompt_tokens": sum(int(t.get("prompt_tokens") or 0) for t in controller_turns),
        "controller_completion_tokens": sum(int(t.get("completion_tokens") or 0) for t in controller_turns),
        "controller_latency_ms": sum(float(t.get("latency_ms") or 0.0) for t in controller_turns),
        "vlm_completion_tokens": float(info.get("outcome/vlm_tokens", 0.0)),
        "vlm_latency_ms": float(info.get("outcome/vlm_latency_ms", 0.0)),
        "metrics": {k: env_metrics[k] for k in OUTCOME_METRIC_KEYS if k in env_metrics},
    }


def _summarize_episodes(episodes: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    valid = [e for e in episodes if not e.get("episode_invalid") and e.get("loss_log10_sq") is not None]
    n_tot = len(episodes)
    if not valid:
        return {"n_episodes": n_tot, "n_valid_episodes": 0, "mse_log10": None}

    errs = [math.log10(float(e["agg_estimate"]) / float(e["truth"])) for e in valid]
    sles = [float(e["loss_log10_sq"]) for e in valid]
    mse = float(statistics.fmean(sles))
    bias = float(statistics.fmean(errs))
    bias2 = bias * bias
    all_strats = [s for e in valid for s in e.get("strategies", [])]
    turn1_strats = [e["strategies"][0] for e in valid if e.get("strategies")]
    all_temps = [float(t) for e in valid for t in e.get("temperatures", [])]
    all_fmt = [bool(f) for e in valid for f in e.get("format_ok_turns", [])]
    total_calls = sum(int(e.get("num_vlm_calls") or 0) for e in valid)
    valid_calls = sum(int(e.get("valid_vlm_calls") or 0) for e in valid)

    return {
        "n_episodes": n_tot,
        "n_valid_episodes": len(valid),
        "n_invalid_episodes": n_tot - len(valid),
        "mse_log10": mse,
        "rmse_log10": math.sqrt(mse),
        "mae_beans": float(statistics.fmean(float(e["mae_beans"]) for e in valid)),
        "global_log10_bias": bias,
        "bias2_share": (bias2 / mse) if mse > 0 else 0.0,
        "fallback_count": sum(1 for e in valid if e.get("used_fallback")),
        "fallback_rate": float(statistics.fmean(1.0 if e.get("used_fallback") else 0.0 for e in valid)),
        "mean_vlm_calls": total_calls / len(valid),
        "valid_vlm_rate": valid_calls / max(1, total_calls),
        "format_ok_rate": (sum(1 for f in all_fmt if f) / len(all_fmt)) if all_fmt else 1.0,
        "finalized_rate": float(statistics.fmean(1.0 if e.get("finalized") else 0.0 for e in valid)),
        "mean_temperature": float(statistics.fmean(all_temps)) if all_temps else 0.0,
        "mean_vlm_completion_tokens": float(
            statistics.fmean(float(e.get("vlm_completion_tokens") or 0.0) for e in valid)
        ),
        "mean_vlm_latency_ms": float(statistics.fmean(float(e.get("vlm_latency_ms") or 0.0) for e in valid)),
        "mean_controller_completion_tokens": float(
            statistics.fmean(float(e.get("controller_completion_tokens") or 0.0) for e in valid)
        ),
        "strategy_counts": dict(Counter(all_strats)),
        "turn1_strategy_counts": dict(Counter(turn1_strats)),
    }


def _scene_means(episodes: Sequence[Mapping[str, Any]]) -> dict[str, tuple[float, float]]:
    by_s: dict[str, list[float]] = defaultdict(list)
    toks_s: dict[str, list[float]] = defaultdict(list)
    for ep in episodes:
        if not ep.get("episode_invalid") and ep.get("loss_log10_sq") is not None:
            sid = str(ep["scene_id"])
            by_s[sid].append(float(ep["loss_log10_sq"]))
            toks_s[sid].append(float(ep.get("vlm_completion_tokens") or 0.0))
    return {sid: (float(statistics.fmean(by_s[sid])), float(statistics.fmean(toks_s[sid]))) for sid in by_s}


def compute_contrasts(
    controller_eps: Sequence[Mapping[str, Any]],
    baselines_by_arm: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    n_resamples: int = 10_000,
) -> dict[str, Any]:
    ctrl_map = _scene_means(controller_eps)
    contrasts: dict[str, Any] = {}
    raw_p: dict[str, float] = {}
    for arm, base_eps in sorted(baselines_by_arm.items()):
        base_map = _scene_means(base_eps)
        shared = sorted(set(ctrl_map) & set(base_map))
        if not shared:
            continue
        sle_a = [ctrl_map[s][0] for s in shared]
        sle_b = [base_map[s][0] for s in shared]
        tok_a = float(statistics.fmean(ctrl_map[s][1] for s in shared))
        tok_b = float(statistics.fmean(base_map[s][1] for s in shared))
        stat = paired_bca(sle_a, sle_b, n_resamples=n_resamples)
        stat["ctrl_vlm_tokens"] = tok_a
        stat["base_vlm_tokens"] = tok_b
        stat["vlm_token_pct_vs_base"] = ((tok_a - tok_b) / tok_b * 100.0) if tok_b > 0 else 0.0
        contrasts[arm] = stat
        raw_p[arm] = stat["wilcoxon_p"]
    if raw_p:
        holm = holm_bonferroni_mapping(raw_p)
        for arm, hp in holm.items():
            contrasts[arm]["holm_p"] = float(hp)
    return contrasts


async def evaluate_orchestrator(
    *,
    dataset_path: Path,
    controller_url: str,
    controller_model: str,
    vlm_url: str,
    vlm_model: str,
    output_dir: Path,
    split_name: str,
    arm_name: str = "controller",
    seeds: Sequence[int] = DEFAULT_SEEDS,
    t_cap: float = 0.8,
    max_vlm_calls: int = 5,
    max_turns: int = 6,
    reward_scale: float = 0.025,
    controller_temperature: float = 0.0,
    controller_max_tokens: int = 96,
    controller_timeout: float = 120.0,
    vlm_timeout: float = 180.0,
    max_concurrent: int = 16,
    run_matched_baselines: bool = False,
    scalar_offsets_json: Path | None = None,
    baseline_episodes_jsonl: Path | None = None,
    bca_resamples: int = 10_000,
) -> dict[str, Any]:
    """Run 3-seed evaluation of a served orchestrator controller plus optional live baselines."""
    rows = load_jsonl_rows(dataset_path)
    controller_v1 = normalize_v1_base_url(controller_url)
    vlm_v1 = normalize_v1_base_url(vlm_url)

    env = CountingOrchestratorEnvironment(
        vlm_base_url=vlm_v1,
        vlm_model=vlm_model,
        t_cap=t_cap,
        max_vlm_calls=max_vlm_calls,
        max_turns=max_turns,
        reward_scale=reward_scale,
        vlm_timeout=vlm_timeout,
    )
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sem = asyncio.Semaphore(max_concurrent)

    try:
        total_ctrl_eps = len(seeds) * len(rows)
        done_ctrl_eps = 0
        async with httpx.AsyncClient(timeout=httpx.Timeout(controller_timeout)) as ctrl_client:

            async def run_one(seed: int, row: Mapping[str, Any]) -> dict[str, Any]:
                nonlocal done_ctrl_eps
                async with sem:
                    ctx = {
                        "scene_id": row["scene_id"],
                        "image_path": row["image_path"],
                        "fallback_count": row["fallback_count"],
                        "answer": row["answer"],
                        "domain": row.get("domain", "jar_3d"),
                        "target_description": row.get("target_description", ""),
                        "seed": seed,
                        "split": split_name,
                    }
                    eids, steps = await env.reset_async([row["prompt"]], [ctx])
                    eid = eids[0]
                    step = steps[0]
                    ctrl_turns: list[dict[str, Any]] = []
                    try:
                        for t_idx in range(1, max_turns + 1):
                            if step.done:
                                break
                            msgs = [
                                m.to_dict(include_thinking=False)
                                for m in env.observation_view(step.trajectory.messages)
                            ]
                            req_seed = _derive_controller_seed(seed, str(row["scene_id"]), t_idx)
                            reply = await _query_controller_turn(
                                ctrl_client,
                                controller_v1_url=controller_v1,
                                controller_model=controller_model,
                                messages=msgs,
                                temperature=controller_temperature,
                                max_tokens=controller_max_tokens,
                                seed=req_seed,
                            )
                            ctrl_turns.append(reply)
                            step = (
                                await env.step_async(
                                    [eid],
                                    [reply["text"]],
                                    [{"finish_reason": reply.get("finish_reason"), "seed": seed}],
                                )
                            )[0]
                        traj = step.trajectory
                        if not traj.done:
                            traj = env.finalize_truncated([eid])[0].trajectory
                        metrics = env.rollout_metrics(traj)
                        done_ctrl_eps += 1
                        if done_ctrl_eps % 100 == 0 or done_ctrl_eps == total_ctrl_eps:
                            logger.info(
                                "Eval [%s/%s] progress: %d/%d episodes",
                                split_name,
                                arm_name,
                                done_ctrl_eps,
                                total_ctrl_eps,
                            )
                        return _episode_from_trajectory(
                            arm_name=arm_name,
                            seed=seed,
                            row=row,
                            traj=traj,
                            env_metrics=metrics,
                            controller_turns=ctrl_turns,
                        )
                    finally:
                        env.cleanup([eid])

            controller_eps = list(await asyncio.gather(*[run_one(sd, row) for sd in seeds for row in rows]))
    finally:
        env.close()

    baselines_by_arm: dict[str, list[dict[str, Any]]] = {}
    if run_matched_baselines:
        ep_5x = await _run_static_baseline_episodes(
            vlm_v1_url=vlm_v1,
            vlm_model=vlm_model,
            rows=rows,
            split_name=split_name,
            strategy="volumetric_cot",
            temperature=0.7,
            min_p=VLM_COT_MIN_P,
            k_draws=5,
            arm_name="static_5x_vol_cot_t07",
            seeds=seeds,
            vlm_timeout=vlm_timeout,
            max_concurrent=max_concurrent,
        )
        baselines_by_arm["static_5x_vol_cot_t07"] = ep_5x
        baselines_by_arm["static_3x_vol_cot_t07"] = _derive_3x_from_5x_episodes(ep_5x)
        if scalar_offsets_json is not None and scalar_offsets_json.is_file():
            off_payload = json.loads(scalar_offsets_json.read_text(encoding="utf-8"))
            baselines_by_arm["train_scalar_debiased_5x_vol"] = _apply_scalar_offsets(
                ep_5x, off_payload["offsets_log10"]
            )
        baselines_by_arm["static_1x_vol_cot_t0"] = await _run_static_baseline_episodes(
            vlm_v1_url=vlm_v1,
            vlm_model=vlm_model,
            rows=rows,
            split_name=split_name,
            strategy="volumetric_cot",
            temperature=0.0,
            min_p=0.0,
            k_draws=1,
            arm_name="static_1x_vol_cot_t0",
            seeds=(0,),
            vlm_timeout=vlm_timeout,
            max_concurrent=max_concurrent,
        )
        baselines_by_arm["static_1x_grid_t0"] = await _run_static_baseline_episodes(
            vlm_v1_url=vlm_v1,
            vlm_model=vlm_model,
            rows=rows,
            split_name=split_name,
            strategy="grid_subcount",
            temperature=0.0,
            min_p=0.0,
            k_draws=1,
            arm_name="static_1x_grid_t0",
            seeds=(0,),
            vlm_timeout=vlm_timeout,
            max_concurrent=max_concurrent,
        )
        baselines_by_arm["static_1x_direct_t0"] = await _run_static_baseline_episodes(
            vlm_v1_url=vlm_v1,
            vlm_model=vlm_model,
            rows=rows,
            split_name=split_name,
            strategy="direct",
            temperature=0.0,
            min_p=0.0,
            k_draws=1,
            arm_name="static_1x_direct_t0",
            seeds=(0,),
            vlm_timeout=vlm_timeout,
            max_concurrent=max_concurrent,
        )

    if baseline_episodes_jsonl is not None and baseline_episodes_jsonl.is_file():
        ext_rows = load_jsonl_rows(baseline_episodes_jsonl)
        for ep in ext_rows:
            arm_k = str(ep.get("arm") or "external")
            if arm_k != arm_name:
                baselines_by_arm.setdefault(arm_k, []).append(ep)

    contrasts = compute_contrasts(controller_eps, baselines_by_arm, n_resamples=bca_resamples)
    per_seed = {str(sd): _summarize_episodes([e for e in controller_eps if e["seed"] == sd]) for sd in seeds}
    overall = _summarize_episodes(controller_eps)
    baseline_summaries = {k: _summarize_episodes(v) for k, v in sorted(baselines_by_arm.items())}

    summary = {
        "arm_name": arm_name,
        "controller_model": controller_model,
        "vlm_model": vlm_model,
        "split": split_name,
        "seeds": list(seeds),
        "overall": overall,
        "per_seed": per_seed,
        "baselines": baseline_summaries,
        "paired_contrasts": contrasts,
    }

    ep_path = out_dir / "episodes.jsonl"
    with ep_path.open("w", encoding="utf-8") as handle:
        for e in controller_eps:
            handle.write(json.dumps(e) + "\n")
        for arm_k, eps in sorted(baselines_by_arm.items()):
            # Avoid duplicating imported baselines if baseline_episodes_jsonl was already provided separately.
            if run_matched_baselines and arm_k in (
                "static_5x_vol_cot_t07",
                "static_3x_vol_cot_t07",
                "train_scalar_debiased_5x_vol",
                "static_1x_vol_cot_t0",
                "static_1x_grid_t0",
                "static_1x_direct_t0",
            ):
                for e in eps:
                    handle.write(json.dumps(e) + "\n")

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    logger.info(
        "Eval [%s/%s] (%s): MSE=%.5f, MAE=%.2f, calls=%.2f, tok=%.1f, valid=%.1f%%, fmt=%.1f%%, strats=%s",
        split_name,
        arm_name,
        controller_model,
        overall.get("mse_log10") or -1.0,
        overall.get("mae_beans") or -1.0,
        overall.get("mean_vlm_calls") or 0.0,
        overall.get("mean_vlm_completion_tokens") or 0.0,
        100.0 * (overall.get("valid_vlm_rate") or 0.0),
        100.0 * (overall.get("format_ok_rate") or 0.0),
        overall.get("strategy_counts"),
    )
    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 5 counting orchestrator evaluator & ablation runner")
    parser.add_argument(
        "--mode",
        choices=("eval", "stage_a_ablation", "fit_train_offsets"),
        default="eval",
    )
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--halo-train-dataset", type=Path, default=None)
    parser.add_argument("--kubri-train-dataset", type=Path, default=None)
    parser.add_argument("--controller-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--controller-model", default="Qwen/Qwen3-4B-Instruct-2507")
    parser.add_argument("--vlm-url", default="http://127.0.0.1:8001/v1")
    parser.add_argument("--vlm-model", default="Qwen/Qwen3-VL-30B-A3B-Instruct")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--split-name", default="confirmatory")
    parser.add_argument("--arm-name", default="controller")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--t-cap", type=float, default=0.8)
    parser.add_argument("--max-vlm-calls", type=int, default=5)
    parser.add_argument("--max-turns", type=int, default=6)
    parser.add_argument("--reward-scale", type=float, default=0.025)
    parser.add_argument("--controller-temperature", type=float, default=0.0)
    parser.add_argument("--controller-max-tokens", type=int, default=96)
    parser.add_argument("--controller-timeout", type=float, default=120.0)
    parser.add_argument("--vlm-timeout", type=float, default=180.0)
    parser.add_argument("--max-concurrent", type=int, default=16)
    parser.add_argument("--run-matched-baselines", action="store_true")
    parser.add_argument("--scalar-offsets-json", type=Path, default=None)
    parser.add_argument("--baseline-episodes-jsonl", type=Path, default=None)
    parser.add_argument("--fail-if-v2-below-85", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    if args.mode == "stage_a_ablation":
        if args.dataset is None or args.output_dir is None:
            raise ValueError("--mode stage_a_ablation requires --dataset and --output-dir")
        asyncio.run(
            run_stage_a_ablation(
                dataset_path=args.dataset,
                vlm_url=args.vlm_url,
                vlm_model=args.vlm_model,
                output_dir=args.output_dir,
                vlm_timeout=args.vlm_timeout,
                max_concurrent=args.max_concurrent,
                fail_if_v2_below_85=args.fail_if_v2_below_85,
            )
        )
        return
    if args.mode == "fit_train_offsets":
        if args.halo_train_dataset is None or args.kubri_train_dataset is None or args.output_json is None:
            raise ValueError(
                "--mode fit_train_offsets requires --halo-train-dataset, --kubri-train-dataset, and --output-json"
            )
        asyncio.run(
            run_fit_train_offsets(
                halo_train_path=args.halo_train_dataset,
                kubri_train_path=args.kubri_train_dataset,
                vlm_url=args.vlm_url,
                vlm_model=args.vlm_model,
                output_path=args.output_json,
                vlm_timeout=args.vlm_timeout,
                max_concurrent=args.max_concurrent,
            )
        )
        return

    if args.dataset is None or args.output_dir is None:
        raise ValueError("--mode eval requires --dataset and --output-dir")
    asyncio.run(
        evaluate_orchestrator(
            dataset_path=args.dataset,
            controller_url=args.controller_url,
            controller_model=args.controller_model,
            vlm_url=args.vlm_url,
            vlm_model=args.vlm_model,
            output_dir=args.output_dir,
            split_name=args.split_name,
            arm_name=args.arm_name,
            seeds=args.seeds,
            t_cap=args.t_cap,
            max_vlm_calls=args.max_vlm_calls,
            max_turns=args.max_turns,
            reward_scale=args.reward_scale,
            controller_temperature=args.controller_temperature,
            controller_max_tokens=args.controller_max_tokens,
            controller_timeout=args.controller_timeout,
            vlm_timeout=args.vlm_timeout,
            max_concurrent=args.max_concurrent,
            run_matched_baselines=args.run_matched_baselines,
            scalar_offsets_json=args.scalar_offsets_json,
            baseline_episodes_jsonl=args.baseline_episodes_jsonl,
        )
    )


if __name__ == "__main__":
    main()
