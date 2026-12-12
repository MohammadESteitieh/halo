"""Standalone 3-seed async evaluator for trained or base Halo temperature controllers."""

import argparse
import asyncio
import hashlib
import json
import logging
import math
import os
import statistics
import sys
import time
from collections import defaultdict
from collections.abc import Awaitable, Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import httpx
import numpy as np

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
_existing_pythonpath = os.environ.get("PYTHONPATH", "")
_pythonpath_entries = [entry for entry in _existing_pythonpath.split(os.pathsep) if entry]
if _REPO_ROOT not in _pythonpath_entries:
    os.environ["PYTHONPATH"] = (
        f"{_REPO_ROOT}{os.pathsep}{_existing_pythonpath}" if _existing_pythonpath else _REPO_ROOT
    )

from competition.temp_alloc.analysis.metrics import (  # noqa: E402
    bca_paired_bootstrap,
    holm_bonferroni_mapping,
)
from competition.temp_alloc.halo_env.environment import (  # noqa: E402
    OUTCOME_METRIC_KEYS,
    TemperatureAllocationEnvironment,
    normalize_v1_base_url,
)
from halo.environments.episodes.episode_keys import EPISODE_INVALID_REASON_KEY, REWARD_COMPONENTS_KEY  # noqa: E402
from halo.environments.episodes.messages import Trajectory  # noqa: E402

logger = logging.getLogger(__name__)

DEFAULT_SEEDS = (0, 1, 2)


def _derive_request_seed(eval_seed: int, scene_id: str, turn_idx: int) -> int:
    payload = f"controller:{eval_seed}:{scene_id}:{turn_idx}"
    digest = hashlib.sha256(payload.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") >> 1


def load_eval_dataset(dataset_path: str | Path) -> list[dict[str, Any]]:
    """Load JSONL evaluation rows built by ``dataset_builder.py``."""
    path = Path(dataset_path)
    if not path.is_file():
        raise FileNotFoundError(f"Evaluation dataset not found: {path}")
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            record = json.loads(stripped)
            if not isinstance(record, dict):
                raise ValueError(f"Expected JSON object on line {line_no} of {path}")
            rows.append(record)
    if not rows:
        raise ValueError(f"Evaluation dataset {path} is empty")
    return rows


def _load_baseline_payload(baseline_path: str | Path) -> Any:
    """Read either a JSON value or JSONL episode records."""
    path = Path(baseline_path)
    if not path.is_file():
        raise FileNotFoundError(f"Baseline file not found: {path}")

    text = path.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"Baseline file {path} is empty")

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return [json.loads(line) for line in text.splitlines() if line.strip()]


def _validate_kubricount_records(
    records: Any, *, expected_rows: Sequence[Mapping[str, Any]], expected_seeds: Sequence[int]
) -> None:
    """Require matched tasks and complete paired coverage for KubriCount comparisons."""
    if not isinstance(records, list) or not records:
        raise ValueError("KubriCount baselines require episode records with task metadata")
    rows_by_scene = {str(row["scene_id"]): row for row in expected_rows}
    if len(rows_by_scene) != len(expected_rows):
        raise ValueError("KubriCount dataset contains duplicate scene IDs")
    if not expected_seeds or any(type(seed) is not int for seed in expected_seeds):
        raise ValueError("KubriCount requires integer evaluation seeds")
    if len(set(expected_seeds)) != len(expected_seeds):
        raise ValueError("KubriCount evaluation seeds must be unique")
    expected_pairs = {(seed, scene_id) for seed in expected_seeds for scene_id in rows_by_scene}
    seen = set()
    for rec in records:
        if not isinstance(rec, dict):
            raise ValueError("KubriCount baseline episode records must be JSON objects")
        if rec.get("arm") != "controller" or rec.get("episode_invalid") is not False:
            raise ValueError("KubriCount comparisons require valid controller episodes only")
        loss = rec.get("loss_log10_sq")
        if isinstance(loss, bool) or not isinstance(loss, (int, float)) or not math.isfinite(loss) or loss < 0:
            raise ValueError("KubriCount comparisons require a finite nonnegative loss for every episode")
        seed, scene_id = rec.get("seed"), rec.get("scene_id")
        if type(seed) is not int or not isinstance(scene_id, str):
            raise ValueError("KubriCount episode records require integer seed and scene_id metadata")
        pair = (seed, scene_id)
        if pair not in expected_pairs or pair in seen:
            raise ValueError("KubriCount episode coverage must match dataset scenes and requested seeds exactly")
        seen.add(pair)
        row = rows_by_scene[scene_id]
        expected_metadata = {
            "counting_task": "objects",
            "vlm_prompt": row["vlm_prompt"],
            "fallback_count": float(row["fallback_count"]),
            "fallback_source": row.get("fallback_source"),
            "truth": float(row["answer"]),
        }
        if not isinstance(row.get("fallback_source"), str) or not row["fallback_source"].strip():
            raise ValueError("KubriCount dataset requires fallback_source metadata; rebuild the dataset")
        for key, expected in expected_metadata.items():
            if key not in rec or isinstance(rec[key], bool) or rec[key] != expected:
                raise ValueError(f"KubriCount episode {scene_id!r} has mismatched {key} metadata")
    if seen != expected_pairs:
        raise ValueError("KubriCount episode coverage must match dataset scenes and requested seeds exactly")


def load_baseline_losses(
    baseline_path: str | Path,
    *,
    expected_rows: Sequence[Mapping[str, Any]] | None = None,
    expected_seeds: Sequence[int] | None = None,
) -> dict[tuple[int | None, str], float]:
    """Load scene losses, optionally requiring complete, matched KubriCount episodes."""
    payload = _load_baseline_payload(baseline_path)
    if expected_rows is not None or expected_seeds is not None:
        if expected_rows is None or expected_seeds is None:
            raise ValueError("KubriCount validation requires both expected_rows and expected_seeds")
        records = [payload] if isinstance(payload, dict) and "scene_id" in payload else payload
        _validate_kubricount_records(records, expected_rows=expected_rows, expected_seeds=expected_seeds)
    losses: dict[tuple[int | None, str], float] = {}
    if isinstance(payload, dict):
        if "scene_id" in payload:
            records = [payload]
        else:
            for scene_id, val in payload.items():
                loss = float(val)
                if not math.isfinite(loss) or loss < 0:
                    raise ValueError(f"Invalid baseline loss for scene {scene_id!r}: {loss!r}")
                losses[(None, str(scene_id))] = loss
            return losses
    elif isinstance(payload, list):
        records = payload
    else:
        raise ValueError("Baseline must contain episode records or a scene-to-loss mapping")
    for rec in records:
        if not isinstance(rec, dict):
            raise ValueError("Baseline episode records must be JSON objects")
        if rec.get("episode_invalid") or rec.get("arm", "controller") != "controller":
            raise ValueError("Baseline file must contain valid controller episodes only")
        if not isinstance(rec.get("scene_id"), str) or not rec["scene_id"].strip():
            raise ValueError("Baseline episode records require a nonempty scene_id")
        scene_id = str(rec["scene_id"])
        seed = int(rec["seed"]) if rec.get("seed") is not None else None
        if "loss_log10_sq" in rec and rec["loss_log10_sq"] is not None:
            loss = float(rec["loss_log10_sq"])
        elif "outcome/loss_log10_sq" in rec and rec["outcome/loss_log10_sq"] is not None:
            loss = float(rec["outcome/loss_log10_sq"])
        else:
            agg = float(rec["agg_estimate"])
            truth = float(rec["truth"] if "truth" in rec else rec["true_count"])
            loss = (math.log10(agg / truth)) ** 2
        if not math.isfinite(loss) or loss < 0:
            raise ValueError(f"Invalid baseline loss for scene {scene_id!r}: {loss!r}")
        if (seed, scene_id) in losses:
            raise ValueError(f"Duplicate baseline episode for seed={seed}, scene_id={scene_id!r}")
        losses[(seed, scene_id)] = loss
    return losses


def parse_static_baselines(specs: Sequence[str] | None, *, max_turns: int = 5) -> dict[str, tuple[float, ...]]:
    """Parse ``name=t1,t2,...`` static temperature baseline specs."""
    parsed: dict[str, tuple[float, ...]] = {}
    for spec in specs or ():
        if "=" not in spec:
            raise ValueError(f"Static baseline spec must have form 'name=t1,t2,...', got {spec!r}")
        name, raw_temps = spec.split("=", 1)
        name = name.strip()
        if not name:
            raise ValueError(f"Empty baseline name in {spec!r}")
        temps = tuple(float(part.strip()) for part in raw_temps.split(",") if part.strip())
        if len(temps) == 1:
            temps = temps * max_turns
        if len(temps) != max_turns:
            raise ValueError(f"Static baseline {name!r} must provide 1 or {max_turns} temperatures, got {len(temps)}")
        parsed[name] = temps
    return parsed


def paired_bca_bootstrap(
    controller_losses: Sequence[float],
    baseline_losses: Sequence[float],
    *,
    n_resamples: int = 10_000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, float]:
    """Compute paired BCa bootstrap CI and two-sided Wilcoxon test on ``controller - baseline`` loss."""
    ctrl = np.asarray(controller_losses, dtype=np.float64)
    base = np.asarray(baseline_losses, dtype=np.float64)
    if ctrl.shape != base.shape:
        raise ValueError(f"Shape mismatch in paired contrast: {ctrl.shape} vs {base.shape}")
    if ctrl.ndim != 1 or ctrl.size == 0:
        raise ValueError("Paired contrast requires non-empty 1D arrays")

    n = int(ctrl.size)
    if n == 1:
        diff_val = float(ctrl[0] - base[0])
        return {
            "n_scenes": 1.0,
            "controller_mse_log10": float(ctrl[0]),
            "baseline_mse_log10": float(base[0]),
            "mean_diff": diff_val,
            "bca_ci_low": diff_val,
            "bca_ci_high": diff_val,
            "wilcoxon_stat": 0.0,
            "wilcoxon_p": 1.0,
        }

    res = bca_paired_bootstrap(ctrl, base, n_boot=n_resamples, seed=seed, alpha=alpha)
    return {
        "n_scenes": float(res.n_scenes),
        "controller_mse_log10": res.mean_a,
        "baseline_mse_log10": res.mean_b,
        "mean_diff": res.mean_diff,
        "bca_ci_low": res.ci_low,
        "bca_ci_high": res.ci_high,
        "wilcoxon_stat": res.wilcoxon_stat,
        "wilcoxon_p": res.wilcoxon_p,
    }


async def _query_controller_turn(
    client: httpx.AsyncClient,
    *,
    controller_v1_url: str,
    controller_model: str,
    messages: list[dict[str, Any]],
    temperature: float,
    max_tokens: int,
    seed: int,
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
    started = time.perf_counter()
    response = await client.post(f"{controller_v1_url}/chat/completions", json=payload)
    latency_ms = (time.perf_counter() - started) * 1000.0
    response.raise_for_status()
    body = response.json()
    choice = body["choices"][0]
    message = choice.get("message") or {}
    usage = body.get("usage") or {}
    finish_reason = choice.get("finish_reason") or choice.get("stop_reason")
    return {
        "text": message.get("content") or "",
        "finish_reason": finish_reason,
        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
        "completion_tokens": int(usage.get("completion_tokens") or 0),
        "latency_ms": latency_ms,
    }


def _build_episode_record(
    *,
    arm_name: str,
    seed: int,
    row: Mapping[str, Any],
    traj: Trajectory,
    env_metrics: Mapping[str, float],
    controller_turns: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    info = traj.info
    env_turns = info.get("turn_records", [])
    env_by_assistant_turn = {
        rec["assistant_turn"]: rec for rec in env_turns if isinstance(rec, Mapping) and "assistant_turn" in rec
    }
    merged_turns = []
    for idx, ctrl in enumerate(controller_turns, start=1):
        env_turn = env_by_assistant_turn.get(
            idx,
            env_turns[idx - 1]
            if not env_by_assistant_turn and idx - 1 < len(env_turns)
            else {"assistant_turn": idx, "unproductive_turn": True},
        )
        merged_turns.append(
            {
                **env_turn,
                "controller_raw_text": ctrl.get("text", ""),
                "controller_finish_reason": ctrl.get("finish_reason"),
                "controller_prompt_tokens": ctrl.get("prompt_tokens", 0),
                "controller_completion_tokens": ctrl.get("completion_tokens", 0),
                "controller_latency_ms": ctrl.get("latency_ms", 0.0),
            }
        )

    ctrl_tokens = sum(int(t.get("completion_tokens", 0)) for t in controller_turns)
    ctrl_prompt_tokens = sum(int(t.get("prompt_tokens", 0)) for t in controller_turns)
    ctrl_latency_ms = sum(float(t.get("latency_ms", 0.0)) for t in controller_turns)

    return {
        "arm": arm_name,
        "seed": seed,
        "scene_id": str(row["scene_id"]),
        "truth": float(row["answer"]),
        "fallback_count": float(row["fallback_count"]),
        "fallback_source": row.get("fallback_source"),
        "counting_task": info.get("counting_task", "jelly_beans"),
        "vlm_prompt": info.get("vlm_prompt"),
        "episode_invalid": traj.episode_invalid,
        "invalid_reason": info.get(EPISODE_INVALID_REASON_KEY),
        "truncated": traj.truncated,
        "temperatures": list(info.get("temperatures", [])),
        "vlm_guesses": list(info.get("guesses", [])),
        "valid_flags": list(info.get("valid_flags", [])),
        "format_ok_turns": list(info.get("format_ok_turns", [])),
        "invalid_temp_turns": list(info.get("invalid_temp_turns", [])),
        "turns": merged_turns,
        "agg_estimate": info.get("agg_estimate"),
        "loss_log10_sq": info.get("outcome/loss_log10_sq"),
        "mae_beans": info.get("outcome/mae_beans"),
        "used_fallback": bool(info.get("outcome/used_fallback", 0.0)),
        "objective": info.get(REWARD_COMPONENTS_KEY, {}).get("reward/objective"),
        "total_reward": float(traj.total_reward),
        "reward_components": dict(info.get(REWARD_COMPONENTS_KEY, {})),
        "controller_prompt_tokens": ctrl_prompt_tokens,
        "controller_completion_tokens": ctrl_tokens,
        "controller_latency_ms": ctrl_latency_ms,
        "vlm_completion_tokens": float(info.get("outcome/vlm_tokens", 0.0)),
        "vlm_latency_ms": float(info.get("outcome/vlm_latency_ms", 0.0)),
        "metrics": {k: env_metrics[k] for k in OUTCOME_METRIC_KEYS if k in env_metrics},
    }


async def _run_arm_over_seeds(
    *,
    arm_name: str,
    env: TemperatureAllocationEnvironment,
    rows: Sequence[Mapping[str, Any]],
    seeds: Sequence[int],
    split_name: str,
    max_concurrent: int,
    step_policy: Callable[[Trajectory, Mapping[str, Any], int, int], Awaitable[dict[str, Any]]],
) -> list[dict[str, Any]]:
    semaphore = asyncio.Semaphore(max_concurrent)

    async def run_one(seed: int, row: Mapping[str, Any]) -> dict[str, Any]:
        async with semaphore:
            ctx = {
                "scene_id": row["scene_id"],
                "image_path": row["image_path"],
                "fallback_count": row["fallback_count"],
                "answer": row["answer"],
                "seed": seed,
                "split": split_name,
            }
            if row.get("target_description"):
                ctx["target_description"] = row["target_description"]
            for key in ("counting_task", "vlm_prompt"):
                if key in row:
                    ctx[key] = row[key]
            episode_ids, steps = await env.reset_async([row["prompt"]], [ctx])
            eid = episode_ids[0]
            step = steps[0]
            controller_turns: list[dict[str, Any]] = []
            try:
                for turn_idx in range(1, env.max_turns + 1):
                    if step.done:
                        break
                    ctrl_reply = await step_policy(step.trajectory, row, seed, turn_idx)
                    controller_turns.append(ctrl_reply)
                    step_ctx = {"finish_reason": ctrl_reply.get("finish_reason"), "seed": seed}
                    step = (await env.step_async([eid], [ctrl_reply["text"]], [step_ctx]))[0]
                traj = step.trajectory
                if not traj.done:
                    traj = env.finalize_truncated([eid])[0].trajectory
                metrics = env.rollout_metrics(traj)
                return _build_episode_record(
                    arm_name=arm_name,
                    seed=seed,
                    row=row,
                    traj=traj,
                    env_metrics=metrics,
                    controller_turns=controller_turns,
                )
            finally:
                env.cleanup([eid])

    tasks = [run_one(seed, row) for seed in seeds for row in rows]
    return list(await asyncio.gather(*tasks))


def _summarize_episodes(episodes: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    valid_eps = [ep for ep in episodes if not ep["episode_invalid"] and ep["loss_log10_sq"] is not None]
    n_total = len(episodes)
    n_valid = len(valid_eps)
    n_invalid = n_total - n_valid

    if not valid_eps:
        return {
            "n_episodes": n_total,
            "n_valid_episodes": 0,
            "n_invalid_episodes": n_invalid,
            "mse_log10": math.nan,
            "rmse_log10": math.nan,
            "mae_beans": math.nan,
        }

    mse_log10 = float(statistics.fmean(float(ep["loss_log10_sq"]) for ep in valid_eps))
    mae_beans = float(statistics.fmean(float(ep["mae_beans"]) for ep in valid_eps))
    all_valid_flags = [flag for ep in valid_eps for flag in ep["valid_flags"]]
    all_format_flags = [flag for ep in valid_eps for flag in ep["format_ok_turns"]]
    all_invalid_temp_flags = [flag for ep in valid_eps for flag in ep["invalid_temp_turns"]]
    all_temps = [float(t) for ep in valid_eps for t in ep["temperatures"]]

    return {
        "n_episodes": n_total,
        "n_valid_episodes": n_valid,
        "n_invalid_episodes": n_invalid,
        "mse_log10": mse_log10,
        "rmse_log10": math.sqrt(mse_log10),
        "mae_beans": mae_beans,
        "mean_objective": float(
            statistics.fmean(float(ep["objective"]) for ep in valid_eps if ep["objective"] is not None)
        ),
        "mean_total_reward": float(statistics.fmean(float(ep["total_reward"]) for ep in valid_eps)),
        "fallback_rate": float(statistics.fmean(1.0 if ep["used_fallback"] else 0.0 for ep in valid_eps)),
        "valid_vlm_rate": float(sum(1 for f in all_valid_flags if f) / max(1, len(all_valid_flags))),
        "format_ok_rate": float(sum(1 for f in all_format_flags if f) / max(1, len(all_format_flags))),
        "invalid_temp_rate": float(sum(1 for f in all_invalid_temp_flags if f) / max(1, len(all_invalid_temp_flags))),
        "mean_temperature": float(statistics.fmean(all_temps)) if all_temps else math.nan,
        "std_temperature": float(statistics.pstdev(all_temps)) if len(all_temps) >= 2 else 0.0,
        "mean_controller_completion_tokens": float(
            statistics.fmean(float(ep["controller_completion_tokens"]) for ep in valid_eps)
        ),
        "mean_controller_prompt_tokens": float(
            statistics.fmean(float(ep["controller_prompt_tokens"]) for ep in valid_eps)
        ),
        "mean_controller_latency_ms": float(statistics.fmean(float(ep["controller_latency_ms"]) for ep in valid_eps)),
        "mean_vlm_completion_tokens": float(statistics.fmean(float(ep["vlm_completion_tokens"]) for ep in valid_eps)),
        "mean_vlm_latency_ms": float(statistics.fmean(float(ep["vlm_latency_ms"]) for ep in valid_eps)),
    }


def _scene_mean_losses(episodes: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    by_scene: dict[str, list[float]] = defaultdict(list)
    for ep in episodes:
        if not ep["episode_invalid"] and ep["loss_log10_sq"] is not None:
            by_scene[str(ep["scene_id"])].append(float(ep["loss_log10_sq"]))
    return {scene_id: float(statistics.fmean(vals)) for scene_id, vals in by_scene.items()}


def _compare_against_baselines(
    controller_episodes: Sequence[Mapping[str, Any]],
    *,
    static_arm_episodes: Mapping[str, Sequence[Mapping[str, Any]]],
    external_baselines: Mapping[str, Mapping[tuple[int | None, str], float]],
    seeds: Sequence[int],
) -> dict[str, Any]:
    ctrl_scene_means = _scene_mean_losses(controller_episodes)
    contrasts: dict[str, Any] = {}

    for base_name, base_eps in static_arm_episodes.items():
        base_scene_means = _scene_mean_losses(base_eps)
        shared_scenes = sorted(set(ctrl_scene_means) & set(base_scene_means))
        if shared_scenes:
            overall = paired_bca_bootstrap(
                [ctrl_scene_means[s] for s in shared_scenes],
                [base_scene_means[s] for s in shared_scenes],
            )
            per_seed: dict[str, Any] = {}
            for seed in seeds:
                c_map = {
                    str(ep["scene_id"]): float(ep["loss_log10_sq"])
                    for ep in controller_episodes
                    if ep["seed"] == seed and not ep["episode_invalid"] and ep["loss_log10_sq"] is not None
                }
                b_map = {
                    str(ep["scene_id"]): float(ep["loss_log10_sq"])
                    for ep in base_eps
                    if ep["seed"] == seed and not ep["episode_invalid"] and ep["loss_log10_sq"] is not None
                }
                s_shared = sorted(set(c_map) & set(b_map))
                if s_shared:
                    per_seed[str(seed)] = paired_bca_bootstrap(
                        [c_map[s] for s in s_shared],
                        [b_map[s] for s in s_shared],
                    )
            contrasts[base_name] = {"whole_scene_mean": overall, "per_seed": per_seed}

    for base_name, loss_map in external_baselines.items():
        base_by_scene: dict[str, list[float]] = defaultdict(list)
        for (_, scene_id), loss in loss_map.items():
            base_by_scene[scene_id].append(loss)
        base_scene_means = {sid: float(statistics.fmean(vals)) for sid, vals in base_by_scene.items()}
        shared_scenes = sorted(set(ctrl_scene_means) & set(base_scene_means))
        if shared_scenes:
            contrasts[base_name] = {
                "whole_scene_mean": paired_bca_bootstrap(
                    [ctrl_scene_means[s] for s in shared_scenes],
                    [base_scene_means[s] for s in shared_scenes],
                )
            }

    raw_pvals = {
        name: entry["whole_scene_mean"]["wilcoxon_p"]
        for name, entry in contrasts.items()
        if "whole_scene_mean" in entry
    }
    if raw_pvals:
        holm_adjusted = holm_bonferroni_mapping(raw_pvals)
        for name, adj_p in holm_adjusted.items():
            contrasts[name]["whole_scene_mean"]["holm_p"] = adj_p

    return contrasts


async def evaluate_controller(
    *,
    dataset_path: str | Path,
    controller_url: str,
    controller_model: str,
    vlm_url: str,
    vlm_model: str,
    output_dir: str | Path,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    split_name: str = "confirmatory",
    t_cap: float = 1.3,
    max_turns: int = 5,
    reward_scale: float = 0.08,
    controller_temperature: float = 0.0,
    controller_max_tokens: int = 64,
    controller_timeout: float = 30.0,
    vlm_timeout: float = 30.0,
    max_concurrent: int = 16,
    static_baselines: Mapping[str, Sequence[float]] | None = None,
    baseline_files: Mapping[str, str | Path] | None = None,
) -> dict[str, Any]:
    """Run 3-seed async evaluation of a served controller vs optional static baselines."""
    rows = load_eval_dataset(dataset_path)
    for row in rows:
        if row.get("split", split_name) != split_name:
            raise ValueError(f"Dataset split does not match --split-name {split_name!r}")
        if split_name == "kubricount_transfer" and (
            row.get("counting_task") != "objects"
            or not isinstance(row.get("vlm_prompt"), str)
            or not row["vlm_prompt"].strip()
        ):
            raise ValueError(
                "KubriCount requires counting_task='objects' and vlm_prompt; rebuild the evaluation dataset"
            )
    external_baselines = {
        name: load_baseline_losses(
            path,
            expected_rows=rows if split_name == "kubricount_transfer" else None,
            expected_seeds=seeds if split_name == "kubricount_transfer" else None,
        )
        for name, path in (baseline_files or {}).items()
    }
    controller_v1 = normalize_v1_base_url(controller_url)

    env = TemperatureAllocationEnvironment(
        vlm_base_url=vlm_url,
        vlm_model=vlm_model,
        t_cap=t_cap,
        vlm_timeout=vlm_timeout,
        reward_scale=reward_scale,
        max_turns=max_turns,
    )
    out_dir = Path(output_dir)
    if any((out_dir / name).exists() for name in ("episodes.jsonl", "summary.json")):
        raise FileExistsError(
            f"Evaluation outputs already exist in {out_dir}; use a new directory to preserve prior results"
        )
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(controller_timeout)) as ctrl_client:

            async def controller_policy(
                traj: Trajectory, row: Mapping[str, Any], seed: int, turn_idx: int
            ) -> dict[str, Any]:
                messages = [m.to_dict(include_thinking=False) for m in env.observation_view(traj.messages)]
                req_seed = _derive_request_seed(seed, str(row["scene_id"]), turn_idx)
                return await _query_controller_turn(
                    ctrl_client,
                    controller_v1_url=controller_v1,
                    controller_model=controller_model,
                    messages=messages,
                    temperature=controller_temperature,
                    max_tokens=controller_max_tokens,
                    seed=req_seed,
                )

            controller_episodes = await _run_arm_over_seeds(
                arm_name="controller",
                env=env,
                rows=rows,
                seeds=seeds,
                split_name=split_name,
                max_concurrent=max_concurrent,
                step_policy=controller_policy,
            )

            static_arm_episodes: dict[str, list[dict[str, Any]]] = {}
            for base_name, schedule in (static_baselines or {}).items():
                temps = tuple(float(t) for t in schedule)
                if len(temps) == 1:
                    temps = temps * max_turns
                if len(temps) != max_turns:
                    raise ValueError(
                        f"Static baseline {base_name!r} must provide 1 or {max_turns} temperatures, got {len(temps)}"
                    )

                async def static_policy(
                    _traj: Trajectory,
                    _row: Mapping[str, Any],
                    _seed: int,
                    turn_idx: int,
                    *,
                    _temps: tuple[float, ...] = temps,
                ) -> dict[str, Any]:
                    chosen_t = _temps[turn_idx - 1]
                    return {
                        "text": json.dumps({"temperature": chosen_t}),
                        "finish_reason": "stop",
                        "prompt_tokens": 0,
                        "completion_tokens": 0,
                        "latency_ms": 0.0,
                    }

                static_arm_episodes[base_name] = await _run_arm_over_seeds(
                    arm_name=base_name,
                    env=env,
                    rows=rows,
                    seeds=seeds,
                    split_name=split_name,
                    max_concurrent=max_concurrent,
                    step_policy=static_policy,
                )
    finally:
        env.close()

    episodes_path = out_dir / "episodes.jsonl"
    with episodes_path.open("w", encoding="utf-8") as handle:
        for ep in controller_episodes:
            handle.write(json.dumps(ep) + "\n")
        for eps in static_arm_episodes.values():
            for ep in eps:
                handle.write(json.dumps(ep) + "\n")

    if split_name == "kubricount_transfer" and external_baselines:
        _validate_kubricount_records(controller_episodes, expected_rows=rows, expected_seeds=seeds)

    contrasts = _compare_against_baselines(
        controller_episodes,
        static_arm_episodes=static_arm_episodes,
        external_baselines=external_baselines,
        seeds=seeds,
    )

    per_seed_summary = {
        str(seed): _summarize_episodes([ep for ep in controller_episodes if ep["seed"] == seed]) for seed in seeds
    }
    overall_summary = _summarize_episodes(controller_episodes)
    static_summaries = {name: _summarize_episodes(eps) for name, eps in static_arm_episodes.items()}

    summary = {
        "controller_model": controller_model,
        "controller_url": controller_v1,
        "vlm_model": vlm_model,
        "vlm_url": env.vlm_base_url,
        "dataset": str(dataset_path),
        "split": split_name,
        "seeds": list(seeds),
        "overall": overall_summary,
        "per_seed": per_seed_summary,
        "static_baselines": static_summaries,
        "paired_contrasts": contrasts,
    }

    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    logger.info(
        "Controller eval complete (%s over %d jars x %d seeds): MSE_log10=%.5f, RMSE_log10=%.5f, "
        "MAE=%.2f beans, valid=%.1f%%, format_ok=%.1f%%, ctrl_tok/ep=%.1f, ctrl_lat_ms/ep=%.1f",
        controller_model,
        len(rows),
        len(seeds),
        overall_summary["mse_log10"],
        overall_summary["rmse_log10"],
        overall_summary["mae_beans"],
        100.0 * overall_summary.get("valid_vlm_rate", 0.0),
        100.0 * overall_summary.get("format_ok_rate", 0.0),
        overall_summary.get("mean_controller_completion_tokens", 0.0),
        overall_summary.get("mean_controller_latency_ms", 0.0),
    )
    for base_name, contrast in contrasts.items():
        whole = contrast["whole_scene_mean"]
        logger.info(
            "Contrast vs %s (N=%d): diff=%.5f 95%% BCa CI=[%.5f, %.5f], Wilcoxon p=%.4g",
            base_name,
            int(whole["n_scenes"]),
            whole["mean_diff"],
            whole["bca_ci_low"],
            whole["bca_ci_high"],
            whole["wilcoxon_p"],
        )
    return summary


def _parse_baseline_files(entries: Sequence[str] | None) -> dict[str, str]:
    files: dict[str, str] = {}
    for entry in entries or ():
        if "=" not in entry:
            raise ValueError(f"--baseline-file must have form 'name=path', got {entry!r}")
        name, path = entry.split("=", 1)
        files[name.strip()] = path.strip()
    return files


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for standalone 3-seed controller evaluation."""
    parser = argparse.ArgumentParser(description="Evaluate a served Halo temperature controller across 3 seeds")
    parser.add_argument("--dataset", required=True, help="Path to confirmatory.jsonl")
    parser.add_argument("--controller-url", required=True, help="Controller vLLM OpenAI base URL")
    parser.add_argument("--controller-model", required=True, help="Served controller model or LoRA adapter id")
    parser.add_argument("--vlm-url", required=True, help="Frozen VLM vLLM OpenAI base URL")
    parser.add_argument("--vlm-model", required=True, help="Frozen VLM served model id")
    parser.add_argument("--output-dir", required=True, help="Directory to write episodes.jsonl and summary.json")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS), help="Evaluation seeds")
    parser.add_argument("--split-name", default="confirmatory", help="Split name hashed into VLM request seeds")
    parser.add_argument("--t-cap", type=float, default=1.3, help="Upper temperature bound")
    parser.add_argument("--max-turns", type=int, default=5, help="Guesses per episode")
    parser.add_argument("--reward-scale", type=float, default=0.08, help="Exponential reward scale")
    parser.add_argument("--controller-temperature", type=float, default=0.0, help="Controller sampling temperature")
    parser.add_argument("--controller-max-tokens", type=int, default=64, help="Max tokens per controller turn")
    parser.add_argument("--controller-timeout", type=float, default=30.0, help="HTTP timeout for controller calls")
    parser.add_argument("--vlm-timeout", type=float, default=30.0, help="HTTP timeout for VLM calls")
    parser.add_argument("--max-concurrent", type=int, default=16, help="Max concurrent episodes")
    parser.add_argument(
        "--static-baseline",
        action="append",
        default=[],
        help="Optional inline static baseline 'name=t1,t2,t3,t4,t5' run alongside controller",
    )
    parser.add_argument(
        "--baseline-file",
        action="append",
        default=[],
        help="Optional precomputed baseline loss file 'name=path/to/losses.jsonl'",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point for 3-seed async controller evaluation."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    static_baselines = parse_static_baselines(args.static_baseline, max_turns=args.max_turns)
    baseline_files = _parse_baseline_files(args.baseline_file)
    asyncio.run(
        evaluate_controller(
            dataset_path=args.dataset,
            controller_url=args.controller_url,
            controller_model=args.controller_model,
            vlm_url=args.vlm_url,
            vlm_model=args.vlm_model,
            output_dir=args.output_dir,
            seeds=args.seeds,
            split_name=args.split_name,
            t_cap=args.t_cap,
            max_turns=args.max_turns,
            reward_scale=args.reward_scale,
            controller_temperature=args.controller_temperature,
            controller_max_tokens=args.controller_max_tokens,
            controller_timeout=args.controller_timeout,
            vlm_timeout=args.vlm_timeout,
            max_concurrent=args.max_concurrent,
            static_baselines=static_baselines,
            baseline_files=baseline_files,
        )
    )


if __name__ == "__main__":
    main()
