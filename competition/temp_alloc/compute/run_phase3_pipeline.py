"""Turnkey, resumable Phase 3 GPU pipeline orchestrator aligned with the temperature-allocation spec."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import math
import sys
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from competition.temp_alloc.analysis import (
    CandidatePool,
    DevValFreezeResult,
    Part2HurdleSummary,
    PilotReplaySummary,
    SampleSizeResult,
    apply_bias_correction,
    bca_paired_bootstrap,
    build_candidate_pool,
    build_pilot_dataset,
    classify_occlusion_regime,
    compute_confirmatory_sample_size,
    compute_exact_pilot_replay,
    evaluate_dev_val_candidates,
    fit_part2_hurdle,
    fit_quadratic_surrogate,
    holm_bonferroni_mapping,
    mae_beans,
    multiset_to_temperatures,
    rmse_log10,
    squared_log_error,
    to_json_compatible,
    write_report_bundle,
)
from competition.temp_alloc.serving import (
    AsyncInferenceClient,
    GpuInfo,
    VllmServerProcess,
    aggregate_swarm,
    build_vllm_serve_command,
    canonical_temperature,
    collect_container_digest,
    collect_hf_local_metadata,
    draw_record_key,
    execute_stage,
    fetch_server_metadata,
    load_existing_draws,
    load_scene_manifest,
    query_gpu_metadata,
    resolve_tensor_parallel_size,
    wait_for_vllm_health,
)
from competition.temp_alloc.serving.vllm_runner import _sample_random_mix_tuple

logger = logging.getLogger(__name__)

DEFAULT_PRIMARY_MODEL = "Qwen/Qwen3-VL-30B-A3B-Instruct"
DEFAULT_TRANSFER_MODEL = "google/gemma-4-26B-A4B-it"
REQUIRED_BENCHMARK_SPLITS: tuple[str, ...] = (
    "preflight",
    "dev_pilot",
    "dev_val",
    "confirmatory",
)
PRIMARY_STAGES: tuple[str, ...] = (
    "preflight",
    "pilot",
    "dev_val_search",
    "confirmatory",
    "ood_transfer",
    "kubricount_transfer",
)


@dataclass(frozen=True, slots=True)
class Phase3PipelineConfig:
    """Configuration for executing the turnkey Phase 3 GPU experiment pipeline."""

    benchmark_manifest: Path
    output_dir: Path
    kubricount_manifest: Path | None = None
    primary_model: str = DEFAULT_PRIMARY_MODEL
    transfer_model: str = DEFAULT_TRANSFER_MODEL
    primary_base_url: str | None = None
    transfer_base_url: str | None = None
    host: str = "127.0.0.1"
    port: int = 8000
    tensor_parallel_size: int | None = None
    max_model_len: int = 4096
    max_concurrency: int = 16
    draws_per_setting: int = 8
    preflight_draws: int = 4
    resume: bool = False
    skip_gemma4: bool = False
    dry_run: bool = False
    shuffle_seed: int = 0
    b_eval: int = 20
    delta_min: float = 0.005
    n_boot: int = 10000
    part2_n_sim: int = 1000
    health_timeout_s: float = 600.0


def _write_json(path: Path, payload: Any) -> Path:
    """Serialize a JSON-compatible payload atomically to ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = to_json_compatible(payload)
    path.write_text(json.dumps(clean, indent=2) + "\n", encoding="utf-8")
    return path


def _normalize_scene_rows(
    rows: Sequence[Mapping[str, Any]], *, default_split: str | None = None
) -> list[dict[str, Any]]:
    """Copy scene dicts and populate occlusion_regime when missing."""
    normalized: list[dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        if default_split is not None and not item.get("split"):
            item["split"] = default_split
        if "visible_fraction" in item and item["visible_fraction"] is not None:
            vis = float(item["visible_fraction"])
        else:
            vis = 0.5
            item["visible_fraction"] = vis
        if not item.get("occlusion_regime"):
            item["occlusion_regime"] = classify_occlusion_regime(vis)
        normalized.append(item)
    return normalized


def _load_and_validate_splits(
    benchmark_manifest: Path,
    kubricount_manifest: Path | None,
) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]]]:
    """Load benchmark splits and optional KubriCount rows, enforcing zero split overlap."""
    all_rows = _normalize_scene_rows(load_scene_manifest(benchmark_manifest, split_filter=None))
    by_split: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in all_rows:
        split = str(row.get("split") or "")
        if not split:
            raise ValueError(f"Scene {row.get('scene_id')!r} in {benchmark_manifest} is missing a 'split' field.")
        by_split[split].append(row)

    missing = [split for split in REQUIRED_BENCHMARK_SPLITS if not by_split.get(split)]
    if missing:
        raise ValueError(
            f"Benchmark manifest {benchmark_manifest} is missing required non-empty splits: {missing}. "
            f"Present splits: {sorted(by_split.keys())}."
        )

    seen_ids: dict[str, str] = {}
    for split_name, rows in by_split.items():
        for row in rows:
            sid = str(row["scene_id"])
            prev = seen_ids.get(sid)
            if prev is not None:
                raise ValueError(
                    f"Scene overlap violation: scene_id={sid!r} appears in both {prev!r} and {split_name!r}."
                )
            seen_ids[sid] = split_name

    kubricount_rows: list[dict[str, Any]] = []
    if kubricount_manifest is not None:
        kubricount_rows = _normalize_scene_rows(
            load_scene_manifest(kubricount_manifest, split_filter=None),
            default_split="kubricount_transfer",
        )
        if not kubricount_rows:
            raise ValueError(f"KubriCount manifest {kubricount_manifest} contains zero scenes.")

    return dict(by_split), kubricount_rows


class _ModelServerSession:
    """Lazy single-server vLLM session that starts at most one server per model."""

    def __init__(
        self,
        *,
        model_id: str,
        base_url: str | None,
        host: str,
        port: int,
        tensor_parallel_size: int | None,
        max_model_len: int,
        max_concurrency: int,
        disable_thinking: bool,
        log_path: Path,
        health_timeout_s: float,
        gpus: Sequence[GpuInfo],
        container_digest: str,
    ) -> None:
        self.model_id = model_id
        self.base_url = base_url
        self.host = host
        self.port = port
        self.tensor_parallel_size = tensor_parallel_size
        self.max_model_len = max_model_len
        self.max_concurrency = max_concurrency
        self.disable_thinking = disable_thinking
        self.log_path = log_path
        self.health_timeout_s = health_timeout_s
        self.gpus = list(gpus)
        self.container_digest = container_digest
        self.hf_metadata = collect_hf_local_metadata(model_id)
        self._server_proc: VllmServerProcess | None = None
        self._client: AsyncInferenceClient | None = None
        self._server_metadata: dict[str, Any] | None = None

    def serve_command(self) -> list[str]:
        """Build the frozen vLLM command for this model session."""
        tp_size = resolve_tensor_parallel_size(
            self.model_id,
            self.gpus,
            requested_tp=self.tensor_parallel_size,
        )
        return build_vllm_serve_command(
            self.model_id,
            host=self.host,
            port=self.port,
            tensor_parallel_size=tp_size,
            max_model_len=self.max_model_len,
            model_type=self.hf_metadata.get("model_type"),
        )

    async def ensure_client(self) -> tuple[AsyncInferenceClient, dict[str, Any]]:
        """Return the active AsyncInferenceClient, lazily starting vLLM once if needed."""
        if self._client is not None and self._server_metadata is not None:
            return self._client, self._server_metadata

        if self.base_url:
            active_url = self.base_url.rstrip("/")
            await wait_for_vllm_health(active_url, timeout_s=self.health_timeout_s)
        else:
            cmd = self.serve_command()
            active_url = f"http://{self.host}:{self.port}"
            proc_ctx = VllmServerProcess(cmd, self.log_path)
            proc_ctx.__enter__()
            self._server_proc = proc_ctx
            try:
                await wait_for_vllm_health(
                    active_url,
                    proc=proc_ctx.proc,
                    timeout_s=self.health_timeout_s,
                )
            except BaseException:
                self.close()
                raise

        server_meta = await fetch_server_metadata(active_url)
        self._server_metadata = server_meta
        self._client = AsyncInferenceClient(
            base_url=active_url,
            model_id=self.model_id,
            checkpoint_revision=str(self.hf_metadata.get("checkpoint_revision") or "unknown"),
            container_digest=self.container_digest,
            disable_thinking=self.disable_thinking,
            max_concurrency=self.max_concurrency,
        )
        return self._client, server_meta

    def close(self) -> None:
        """Terminate any managed vLLM subprocess cleanly."""
        if self._server_proc is not None:
            try:
                self._server_proc.terminate()
            finally:
                self._server_proc = None
        self._client = None
        self._server_metadata = None

    async def __aenter__(self) -> _ModelServerSession:
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def _select_oracle_best_temp(
    probe_records: Sequence[Mapping[str, Any]],
    truth: float,
    grid: Sequence[float],
) -> float:
    """Reproduce vllm_runner's deterministic closest-probe temperature selection rule."""
    best_temp = min(canonical_temperature(t) for t in grid)
    best_err = float("inf")
    for rec in sorted(probe_records, key=lambda item: float(item["T"])):
        if rec.get("valid") and rec.get("parsed_count"):
            err = abs(math.log10(float(rec["parsed_count"]) / truth))
            if err < best_err - 1e-12:
                best_err = err
                best_temp = canonical_temperature(float(rec["T"]))
    return best_temp


def _load_stage_manifest_if_valid(stages_dir: Path, stage: str) -> dict[str, Any] | None:
    """Load ``<stage>_manifest.json`` if present and structurally valid."""
    manifest_path = stages_dir / f"{stage}_manifest.json"
    draws_path = stages_dir / f"{stage}_draws.jsonl"
    if not manifest_path.exists() or not draws_path.exists():
        return None
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(manifest, dict) or manifest.get("stage") != stage:
        return None
    return manifest


def _is_preflight_complete(
    stages_dir: Path,
    scenes: Sequence[Mapping[str, Any]],
    *,
    draws_per_setting: int,
) -> tuple[bool, dict[str, Any] | None]:
    """Verify preflight manifest and JSONL draws cover the selected passing grid."""
    manifest = _load_stage_manifest_if_valid(stages_dir, "preflight")
    if manifest is None:
        return False, None
    selection = manifest.get("preflight_selection")
    if not isinstance(selection, Mapping) or not selection.get("passed"):
        return False, None
    selected_grid = [canonical_temperature(float(t)) for t in selection.get("selected_grid") or ()]
    if not selected_grid:
        return False, None
    split_name = str(scenes[0].get("split") or "preflight")
    try:
        _, by_key = load_existing_draws(stages_dir / "preflight_draws.jsonl")
    except ValueError:
        return False, None
    for scene in scenes:
        sid = str(scene["scene_id"])
        for temp in selected_grid:
            for d_idx in range(draws_per_setting):
                if draw_record_key(split_name, "preflight", sid, temp, d_idx) not in by_key:
                    return False, None
    return True, manifest


def _is_pilot_complete(
    stages_dir: Path,
    scenes: Sequence[Mapping[str, Any]],
    *,
    grid: Sequence[float],
    draws_per_setting: int,
) -> tuple[bool, dict[str, Any] | None]:
    """Verify pilot manifest and JSONL draws cover every ``(scene, T, draw_idx)`` on the frozen grid."""
    manifest = _load_stage_manifest_if_valid(stages_dir, "pilot")
    if manifest is None:
        return False, None
    canonical_grid = [canonical_temperature(t) for t in grid]
    manifest_grid = [canonical_temperature(float(t)) for t in manifest.get("grid") or ()]
    if manifest_grid != canonical_grid:
        return False, None
    split_name = str(scenes[0].get("split") or "pilot")
    try:
        _, by_key = load_existing_draws(stages_dir / "pilot_draws.jsonl")
    except ValueError:
        return False, None
    for scene in scenes:
        sid = str(scene["scene_id"])
        for temp in canonical_grid:
            for d_idx in range(draws_per_setting):
                if draw_record_key(split_name, "pilot", sid, temp, d_idx) not in by_key:
                    return False, None
    return True, manifest


def _is_arm_stage_complete(
    stages_dir: Path,
    stage: str,
    scenes: Sequence[Mapping[str, Any]],
    *,
    grid: Sequence[float],
    arms_config: Mapping[str, Sequence[float]],
    include_random_mix: bool = False,
    include_oracle_closest: bool = False,
    shuffle_seed: int = 0,
) -> tuple[bool, dict[str, Any] | None]:
    """Verify manifest and JSONL draws cover every fixed, random_mix, and oracle draw."""
    manifest = _load_stage_manifest_if_valid(stages_dir, stage)
    if manifest is None:
        return False, None
    canonical_grid = [canonical_temperature(t) for t in grid]
    manifest_grid = [canonical_temperature(float(t)) for t in manifest.get("grid") or ()]
    if manifest_grid != canonical_grid:
        return False, None
    split_name = str(scenes[0].get("split") or stage)
    try:
        _, by_key = load_existing_draws(stages_dir / f"{stage}_draws.jsonl")
    except ValueError:
        return False, None

    for arm_id, temps in arms_config.items():
        for scene in scenes:
            sid = str(scene["scene_id"])
            for draw_idx, temp in enumerate(temps):
                key = draw_record_key(split_name, str(arm_id), sid, float(temp), draw_idx)
                if key not in by_key:
                    return False, None

    if include_random_mix:
        for scene in scenes:
            sid = str(scene["scene_id"])
            sampled = _sample_random_mix_tuple(canonical_grid, scene_id=sid, seed=shuffle_seed)
            for draw_idx, temp in enumerate(sampled):
                if draw_record_key(split_name, "random_mix", sid, temp, draw_idx) not in by_key:
                    return False, None

    if include_oracle_closest:
        for scene in scenes:
            sid = str(scene["scene_id"])
            probe_recs: list[dict[str, Any]] = []
            for draw_idx, temp in enumerate(canonical_grid):
                probe_key = draw_record_key(split_name, "oracle_closest_probe", sid, temp, draw_idx)
                rec = by_key.get(probe_key)
                if rec is None:
                    return False, None
                probe_recs.append(rec)
            truth = float(scene["true_count"])
            best_temp = _select_oracle_best_temp(probe_recs, truth, canonical_grid)
            for draw_idx in range(1, 6):
                follow_key = draw_record_key(split_name, "oracle_closest_followup", sid, best_temp, draw_idx)
                if follow_key not in by_key:
                    return False, None

    return True, manifest


def _load_filtered_draws(
    jsonl_path: Path,
    *,
    split: str,
    scene_ids: set[str],
    arm_ids: set[str] | None = None,
    allowed_temps: set[float] | None = None,
) -> list[dict[str, Any]]:
    """Load deduplicated JSONL draw records matching split, scene, arm, and temperature filters."""
    _, by_key = load_existing_draws(jsonl_path)
    filtered: list[dict[str, Any]] = []
    for rec in by_key.values():
        if str(rec.get("split")) != split:
            continue
        if str(rec.get("scene_id")) not in scene_ids:
            continue
        if arm_ids is not None and str(rec.get("arm_id")) not in arm_ids:
            continue
        if allowed_temps is not None and canonical_temperature(float(rec["T"])) not in allowed_temps:
            continue
        filtered.append(rec)
    return filtered


def _build_dev_val_arms(
    pool: CandidatePool,
) -> tuple[dict[str, list[float]], dict[str, tuple[float, ...]], dict[str, str]]:
    """Build equal-budget 1D and 5D arm maps from a CandidatePool."""
    arms_config: dict[str, list[float]] = {}
    arm_vectors: dict[str, tuple[float, ...]] = {}
    arm_families: dict[str, str] = {}
    for idx, cand in enumerate(pool.candidates_1d):
        arm_id = f"1d_{idx:02d}"
        vec = tuple(canonical_temperature(t) for t in cand)
        arms_config[arm_id] = list(vec)
        arm_vectors[arm_id] = vec
        arm_families[arm_id] = "1d"
    for idx, cand in enumerate(pool.candidates_5d):
        arm_id = f"5d_{idx:02d}"
        vec = tuple(canonical_temperature(t) for t in cand)
        arms_config[arm_id] = list(vec)
        arm_vectors[arm_id] = vec
        arm_families[arm_id] = "5d"
    return arms_config, arm_vectors, arm_families


def _build_confirmatory_fixed_arms(
    *,
    grid: Sequence[float],
    pilot_replay: PilotReplaySummary,
    part2_summary: Part2HurdleSummary,
    dev_val_freeze: DevValFreezeResult,
) -> dict[str, list[float]]:
    """Assemble the frozen fixed arms required by the specification before opening confirmatory."""
    t0 = canonical_temperature(float(grid[0]))
    dev_sel_temp = pilot_replay.baselines["dev_selected"].selected_temperature
    if dev_sel_temp is None:
        dev_sel_temp = pilot_replay.best_shared.temperatures[0]
    dev_sel_t = canonical_temperature(float(dev_sel_temp))

    fixed_arms: dict[str, list[float]] = {
        "1_greedy": [t0],
        "5_greedy": [t0] * 5,
        "tuned_1d": [canonical_temperature(t) for t in dev_val_freeze.t_star_1d],
        "opt_5d": [canonical_temperature(t) for t in dev_val_freeze.t_star_5d],
        "dev_selected": [dev_sel_t] * 5,
    }
    if part2_summary.nominated_mix is not None:
        fixed_arms["part2_mix"] = [canonical_temperature(t) for t in part2_summary.nominated_mix]
    return fixed_arms


@dataclass(frozen=True, slots=True)
class _ScoredArm:
    """Per-arm scored summary plus aligned per-scene arrays for paired contrasts."""

    arm: str
    calls_per_scene: int
    temperatures: tuple[float, ...] | None
    mean_sle: float
    rmse_log10: float
    mean_mae_beans: float
    valid_rate: float
    invalid_rate: float
    fallback_rate: float
    complete_case_scenes: int
    complete_case_sle: float | None
    total_calls: int
    total_prompt_tokens: int
    total_completion_tokens: int
    mean_latency_ms: float | None
    scene_estimates: np.ndarray
    scene_sle: np.ndarray
    scene_used_fallback: np.ndarray

    def to_summary_dict(self) -> dict[str, Any]:
        """Return a compact JSON-serializable summary dict (without bulky scene arrays)."""
        return {
            "arm": self.arm,
            "calls_per_scene": self.calls_per_scene,
            "temperatures": list(self.temperatures) if self.temperatures is not None else None,
            "mean_sle": self.mean_sle,
            "rmse_log10": self.rmse_log10,
            "mean_mae_beans": self.mean_mae_beans,
            "valid_rate": self.valid_rate,
            "invalid_rate": self.invalid_rate,
            "fallback_rate": self.fallback_rate,
            "complete_case_scenes": self.complete_case_scenes,
            "complete_case_sle": self.complete_case_sle,
            "total_calls": self.total_calls,
            "total_prompt_tokens": self.total_prompt_tokens,
            "total_completion_tokens": self.total_completion_tokens,
            "mean_latency_ms": self.mean_latency_ms,
        }


def _score_stage_arms(
    draw_records: Sequence[Mapping[str, Any]],
    scenes: Sequence[Mapping[str, Any]],
    *,
    fixed_arms: Mapping[str, Sequence[float]],
    fallback_count: float,
    b_hat: float,
    include_random_mix: bool = False,
    include_oracle_closest: bool = False,
) -> tuple[list[str], dict[str, _ScoredArm]]:
    """Score all frozen arms (plus bias-corrected 1D, random_mix, oracle_closest) on a stage."""
    scene_ids = sorted(str(scene["scene_id"]) for scene in scenes)
    truth_by_id = {str(scene["scene_id"]): float(scene["true_count"]) for scene in scenes}
    truths = np.asarray([truth_by_id[sid] for sid in scene_ids], dtype=np.float64)

    by_arm_scene: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for rec in draw_records:
        by_arm_scene[(str(rec["arm_id"]), str(rec["scene_id"]))].append(rec)

    def _score_one(
        arm_name: str,
        *,
        eval_arm_id: str,
        billing_arm_ids: Sequence[str],
        expected_eval_draws: int,
        calls_per_scene: int,
        min_valid: int,
        temperatures: tuple[float, ...] | None,
    ) -> _ScoredArm:
        estimates: list[float] = []
        used_fb: list[bool] = []
        billed_records: list[Mapping[str, Any]] = []
        for sid in scene_ids:
            eval_recs = sorted(by_arm_scene.get((eval_arm_id, sid), []), key=lambda item: int(item["draw_idx"]))
            if len(eval_recs) != expected_eval_draws:
                raise ValueError(
                    f"Incomplete draws for arm={eval_arm_id!r}, scene={sid!r}: "
                    f"expected {expected_eval_draws}, found {len(eval_recs)}."
                )
            valid_guesses = [
                int(rec["parsed_count"]) for rec in eval_recs if bool(rec.get("valid")) and rec.get("parsed_count")
            ]
            agg = aggregate_swarm(valid_guesses, fallback_count, min_valid=min_valid)
            estimates.append(agg.estimate)
            used_fb.append(agg.used_fallback)
            for b_arm in billing_arm_ids:
                billed_records.extend(by_arm_scene.get((b_arm, sid), []))

        est_arr = np.asarray(estimates, dtype=np.float64)
        fb_arr = np.asarray(used_fb, dtype=bool)
        sle_arr = squared_log_error(est_arr, truths)
        cc_mask = ~fb_arr
        cc_scenes = int(np.sum(cc_mask))
        cc_sle = float(np.mean(sle_arr[cc_mask])) if cc_scenes > 0 else None

        total_calls = len(billed_records)
        valid_calls = sum(1 for rec in billed_records if bool(rec.get("valid")))
        valid_rate = (valid_calls / total_calls) if total_calls else 0.0
        prompt_tokens = sum(
            int(rec["prompt_tokens"]) for rec in billed_records if rec.get("prompt_tokens") is not None
        )
        completion_tokens = sum(
            int(rec["completion_tokens"]) for rec in billed_records if rec.get("completion_tokens") is not None
        )
        latencies = [float(rec["latency_ms"]) for rec in billed_records if rec.get("latency_ms") is not None]
        mean_latency = (sum(latencies) / len(latencies)) if latencies else None

        return _ScoredArm(
            arm=arm_name,
            calls_per_scene=calls_per_scene,
            temperatures=temperatures,
            mean_sle=float(np.mean(sle_arr)),
            rmse_log10=rmse_log10(est_arr, truths),
            mean_mae_beans=mae_beans(est_arr, truths),
            valid_rate=valid_rate,
            invalid_rate=1.0 - valid_rate,
            fallback_rate=float(np.mean(fb_arr)),
            complete_case_scenes=cc_scenes,
            complete_case_sle=cc_sle,
            total_calls=total_calls,
            total_prompt_tokens=prompt_tokens,
            total_completion_tokens=completion_tokens,
            mean_latency_ms=mean_latency,
            scene_estimates=est_arr,
            scene_sle=sle_arr,
            scene_used_fallback=fb_arr,
        )

    scored: dict[str, _ScoredArm] = {}
    for arm_id, temps in fixed_arms.items():
        n_draws = len(temps)
        min_valid = 1 if n_draws == 1 else 3
        scored[arm_id] = _score_one(
            arm_id,
            eval_arm_id=arm_id,
            billing_arm_ids=(arm_id,),
            expected_eval_draws=n_draws,
            calls_per_scene=n_draws,
            min_valid=min_valid,
            temperatures=tuple(canonical_temperature(t) for t in temps),
        )

    if "tuned_1d" in scored:
        t1d = scored["tuned_1d"]
        raw_bc = np.asarray(apply_bias_correction(t1d.scene_estimates, b_hat), dtype=np.float64)
        bc_est = np.where(t1d.scene_used_fallback, float(fallback_count), raw_bc)
        bc_sle = squared_log_error(bc_est, truths)
        cc_mask = ~t1d.scene_used_fallback
        cc_scenes = int(np.sum(cc_mask))
        cc_sle = float(np.mean(bc_sle[cc_mask])) if cc_scenes > 0 else None
        scored["bias_corrected_1d"] = _ScoredArm(
            arm="bias_corrected_1d",
            calls_per_scene=t1d.calls_per_scene,
            temperatures=t1d.temperatures,
            mean_sle=float(np.mean(bc_sle)),
            rmse_log10=rmse_log10(bc_est, truths),
            mean_mae_beans=mae_beans(bc_est, truths),
            valid_rate=t1d.valid_rate,
            invalid_rate=t1d.invalid_rate,
            fallback_rate=t1d.fallback_rate,
            complete_case_scenes=cc_scenes,
            complete_case_sle=cc_sle,
            total_calls=t1d.total_calls,
            total_prompt_tokens=t1d.total_prompt_tokens,
            total_completion_tokens=t1d.total_completion_tokens,
            mean_latency_ms=t1d.mean_latency_ms,
            scene_estimates=bc_est,
            scene_sle=bc_sle,
            scene_used_fallback=t1d.scene_used_fallback,
        )

    if include_random_mix:
        scored["random_mix"] = _score_one(
            "random_mix",
            eval_arm_id="random_mix",
            billing_arm_ids=("random_mix",),
            expected_eval_draws=5,
            calls_per_scene=5,
            min_valid=3,
            temperatures=None,
        )

    if include_oracle_closest:
        scored["oracle_closest_guess"] = _score_one(
            "oracle_closest_guess",
            eval_arm_id="oracle_closest_followup",
            billing_arm_ids=("oracle_closest_probe", "oracle_closest_followup"),
            expected_eval_draws=5,
            calls_per_scene=10,
            min_valid=3,
            temperatures=None,
        )

    return scene_ids, scored


def _compute_confirmatory_contrasts(
    scored_arms: Mapping[str, _ScoredArm],
    *,
    equivalence_margin: float,
    n_boot: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Compute paired whole-scene BCa + Wilcoxon + Holm-Bonferroni contrasts on confirmatory."""
    contrast_specs: list[tuple[str, str, str, bool]] = [
        ("5D vs 1D (Primary)", "opt_5d", "tuned_1d", True),
        ("5D vs Bias-Corrected 1D", "opt_5d", "bias_corrected_1d", False),
        ("Bias-Corrected 1D vs Tuned 1D", "bias_corrected_1d", "tuned_1d", False),
        ("5D vs 5-Greedy", "opt_5d", "5_greedy", False),
        ("5D vs 1-Greedy", "opt_5d", "1_greedy", False),
        ("5D vs Random Mix", "opt_5d", "random_mix", False),
        ("5D vs Dev-Selected", "opt_5d", "dev_selected", False),
        ("5D vs Oracle Closest-Guess", "opt_5d", "oracle_closest_guess", False),
    ]
    if "part2_mix" in scored_arms:
        contrast_specs.extend(
            [
                ("Part 2 Nominated Mix vs Tuned 1D", "part2_mix", "tuned_1d", False),
                ("5D vs Part 2 Nominated Mix", "opt_5d", "part2_mix", False),
            ]
        )

    raw_results: list[dict[str, Any]] = []
    secondary_p_map: dict[str, float] = {}
    for idx, (name, arm_a_key, arm_b_key, is_primary) in enumerate(contrast_specs):
        if arm_a_key not in scored_arms or arm_b_key not in scored_arms:
            continue
        arm_a = scored_arms[arm_a_key]
        arm_b = scored_arms[arm_b_key]
        res = bca_paired_bootstrap(
            arm_a.scene_sle,
            arm_b.scene_sle,
            n_boot=n_boot,
            seed=seed + idx,
            alpha=0.05,
            equivalence_margin=equivalence_margin,
        )
        cc_mask = (~arm_a.scene_used_fallback) & (~arm_b.scene_used_fallback)
        cc_n = int(np.sum(cc_mask))
        cc_mean_diff: float | None = None
        cc_ci_low: float | None = None
        cc_ci_high: float | None = None
        if cc_n >= 2:
            cc_res = bca_paired_bootstrap(
                arm_a.scene_sle[cc_mask],
                arm_b.scene_sle[cc_mask],
                n_boot=n_boot,
                seed=seed + 100 + idx,
                alpha=0.05,
                equivalence_margin=equivalence_margin,
            )
            cc_mean_diff = cc_res.mean_diff
            cc_ci_low = cc_res.ci_low
            cc_ci_high = cc_res.ci_high
        elif cc_n == 1:
            cc_mean_diff = float((arm_a.scene_sle[cc_mask] - arm_b.scene_sle[cc_mask])[0])

        entry: dict[str, Any] = {
            "name": name,
            "arm_a": arm_a_key,
            "arm_b": arm_b_key,
            "is_primary": is_primary,
            "n_scenes": res.n_scenes,
            "mean_a": res.mean_a,
            "mean_b": res.mean_b,
            "mean_diff": res.mean_diff,
            "ci_low": res.ci_low,
            "ci_high": res.ci_high,
            "wilcoxon_stat": res.wilcoxon_stat,
            "wilcoxon_p": res.wilcoxon_p,
            "holm_p": None,
            "equivalent": res.equivalent,
            "verdict": res.verdict,
            "complete_case_n": cc_n,
            "complete_case_mean_diff": cc_mean_diff,
            "complete_case_ci_low": cc_ci_low,
            "complete_case_ci_high": cc_ci_high,
        }
        raw_results.append(entry)
        if not is_primary:
            secondary_p_map[name] = res.wilcoxon_p

    holm_adjusted = holm_bonferroni_mapping(secondary_p_map)
    for entry in raw_results:
        if not entry["is_primary"]:
            entry["holm_p"] = holm_adjusted[entry["name"]]
    return raw_results


def _compute_occlusion_breakdown(
    scene_ids: Sequence[str],
    scenes: Sequence[Mapping[str, Any]],
    scored_arms: Mapping[str, _ScoredArm],
) -> dict[str, dict[str, Any]]:
    """Summarize confirmatory SLE per occlusion regime to test Part 2 subgroup predictions."""
    regime_by_id = {str(scene["scene_id"]): str(scene["occlusion_regime"]) for scene in scenes}
    breakdown: dict[str, dict[str, Any]] = {}
    for regime in ("low", "medium", "high"):
        indices = [idx for idx, sid in enumerate(scene_ids) if regime_by_id.get(sid) == regime]
        if not indices:
            continue
        arm_means: dict[str, float] = {}
        for arm_key in ("tuned_1d", "bias_corrected_1d", "opt_5d", "part2_mix", "5_greedy"):
            if arm_key in scored_arms:
                arm_means[arm_key] = float(np.mean(scored_arms[arm_key].scene_sle[indices]))
        entry: dict[str, Any] = {"n_scenes": len(indices), "mean_sle_by_arm": arm_means}
        if "opt_5d" in arm_means and "tuned_1d" in arm_means:
            entry["opt_5d_minus_tuned_1d"] = arm_means["opt_5d"] - arm_means["tuned_1d"]
        breakdown[regime] = entry
    return breakdown


def _ordered_arm_summary_rows(scored_arms: Mapping[str, _ScoredArm]) -> list[dict[str, Any]]:
    """Return scored arm summaries in canonical presentation order."""
    preferred = (
        "1_greedy",
        "5_greedy",
        "dev_selected",
        "random_mix",
        "tuned_1d",
        "bias_corrected_1d",
        "part2_mix",
        "opt_5d",
        "oracle_closest_guess",
    )
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for name in preferred:
        if name in scored_arms:
            rows.append(scored_arms[name].to_summary_dict())
            seen.add(name)
    for name, arm in scored_arms.items():
        if name not in seen:
            rows.append(arm.to_summary_dict())
    return rows


def build_dry_run_plan(config: Phase3PipelineConfig) -> dict[str, Any]:
    """Validate manifests and construct the execution plan without starting vLLM or issuing requests."""
    splits, kubricount_rows = _load_and_validate_splits(
        config.benchmark_manifest,
        config.kubricount_manifest,
    )
    gpus = query_gpu_metadata()
    primary_hf = collect_hf_local_metadata(config.primary_model)
    primary_tp = resolve_tensor_parallel_size(
        config.primary_model,
        gpus,
        requested_tp=config.tensor_parallel_size,
    )
    primary_cmd = (
        None
        if config.primary_base_url
        else build_vllm_serve_command(
            config.primary_model,
            host=config.host,
            port=config.port,
            tensor_parallel_size=primary_tp,
            max_model_len=config.max_model_len,
            model_type=primary_hf.get("model_type"),
        )
    )

    transfer_tp: int | None = None
    transfer_cmd: list[str] | None = None
    if not config.skip_gemma4:
        transfer_hf = collect_hf_local_metadata(config.transfer_model)
        transfer_tp = resolve_tensor_parallel_size(
            config.transfer_model,
            gpus,
            requested_tp=config.tensor_parallel_size,
        )
        transfer_cmd = (
            None
            if config.transfer_base_url
            else build_vllm_serve_command(
                config.transfer_model,
                host=config.host,
                port=config.port,
                tensor_parallel_size=transfer_tp,
                max_model_len=config.max_model_len,
                model_type=transfer_hf.get("model_type"),
            )
        )

    stages_dir = config.output_dir / "stages"
    preflight_complete, _ = (
        _is_preflight_complete(stages_dir, splits["preflight"], draws_per_setting=config.preflight_draws)
        if config.resume
        else (False, None)
    )

    planned_stages: list[dict[str, Any]] = [
        {
            "stage": "preflight",
            "model": config.primary_model,
            "split": "preflight",
            "num_scenes": len(splits["preflight"]),
            "estimated_calls": len(splits["preflight"]) * 5 * config.preflight_draws,
            "resume_complete": preflight_complete,
        },
        {
            "stage": "pilot",
            "model": config.primary_model,
            "split": "dev_pilot",
            "num_scenes": len(splits["dev_pilot"]),
            "estimated_calls": len(splits["dev_pilot"]) * 5 * config.draws_per_setting,
        },
        {
            "stage": "dev_val_search",
            "model": config.primary_model,
            "split": "dev_val",
            "num_scenes": len(splits["dev_val"]),
            "estimated_calls": len(splits["dev_val"]) * 2 * config.b_eval * 5,
            "b_eval_per_family": config.b_eval,
        },
        {
            "stage": "confirmatory",
            "model": config.primary_model,
            "split": "confirmatory",
            "num_scenes": len(splits["confirmatory"]),
            "estimated_calls_base_without_part2": len(splits["confirmatory"]) * (1 + 5 * 5 + 10),
        },
    ]
    if splits.get("ood_transfer"):
        planned_stages.append(
            {
                "stage": "ood_transfer",
                "model": config.primary_model,
                "split": "ood_transfer",
                "num_scenes": len(splits["ood_transfer"]),
                "estimated_calls_base_without_part2": len(splits["ood_transfer"]) * (1 + 5 * 5),
            }
        )
    if kubricount_rows:
        planned_stages.append(
            {
                "stage": "kubricount_transfer",
                "model": config.primary_model,
                "split": str(kubricount_rows[0].get("split") or "kubricount_transfer"),
                "num_scenes": len(kubricount_rows),
                "estimated_calls_base_without_part2": len(kubricount_rows) * (1 + 5 * 5),
            }
        )
    if not config.skip_gemma4:
        planned_stages.append(
            {
                "stage": "gemma4_transfer",
                "model": config.transfer_model,
                "split": "confirmatory",
                "num_scenes": len(splits["confirmatory"]),
                "disable_thinking": True,
                "estimated_calls_base_without_part2": len(splits["confirmatory"]) * (1 + 5 * 5),
            }
        )

    return {
        "mode": "dry_run",
        "benchmark_manifest": str(config.benchmark_manifest),
        "kubricount_manifest": str(config.kubricount_manifest) if config.kubricount_manifest else None,
        "output_dir": str(config.output_dir),
        "primary_model": config.primary_model,
        "primary_base_url": config.primary_base_url,
        "primary_tp_size": primary_tp,
        "primary_vllm_command": primary_cmd,
        "transfer_model": config.transfer_model,
        "transfer_base_url": config.transfer_base_url,
        "transfer_tp_size": transfer_tp,
        "transfer_vllm_command": transfer_cmd,
        "skip_gemma4": config.skip_gemma4,
        "resume": config.resume,
        "split_counts": {name: len(rows) for name, rows in sorted(splits.items())},
        "kubricount_count": len(kubricount_rows),
        "gpus": [asdict(gpu) for gpu in gpus],
        "stages": planned_stages,
        "parameters": {
            "draws_per_setting": config.draws_per_setting,
            "preflight_draws": config.preflight_draws,
            "b_eval": config.b_eval,
            "delta_min": config.delta_min,
            "n_boot": config.n_boot,
            "part2_n_sim": config.part2_n_sim,
            "max_concurrency": config.max_concurrency,
            "shuffle_seed": config.shuffle_seed,
        },
    }


async def execute_phase3_pipeline(config: Phase3PipelineConfig) -> dict[str, Any]:
    """Execute the full resumable Phase 3 GPU pipeline and write freezes, bundle, and report."""
    if config.dry_run:
        return build_dry_run_plan(config)

    splits, kubricount_rows = _load_and_validate_splits(
        config.benchmark_manifest,
        config.kubricount_manifest,
    )
    output_dir = config.output_dir
    stages_dir = output_dir / "stages"
    logs_dir = output_dir / "logs"
    report_dir = output_dir / "report"
    stages_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    gpus = query_gpu_metadata()
    container_digest = collect_container_digest()
    stage_status: dict[str, str] = {}
    stage_manifests: dict[str, dict[str, Any]] = {}

    preflight_scenes = splits["preflight"]
    pilot_scenes = splits["dev_pilot"]
    dev_val_scenes = splits["dev_val"]
    confirmatory_scenes = splits["confirmatory"]
    ood_scenes = splits.get("ood_transfer", [])

    primary_session = _ModelServerSession(
        model_id=config.primary_model,
        base_url=config.primary_base_url,
        host=config.host,
        port=config.port,
        tensor_parallel_size=config.tensor_parallel_size,
        max_model_len=config.max_model_len,
        max_concurrency=config.max_concurrency,
        disable_thinking=False,
        log_path=logs_dir / "vllm_primary.log",
        health_timeout_s=config.health_timeout_s,
        gpus=gpus,
        container_digest=container_digest,
    )

    async with primary_session:
        # 1. Preflight -> freeze T_cap and pilot grid (1.3 -> 1.2 -> 1.0).
        pre_done, pre_manifest = (
            _is_preflight_complete(
                stages_dir,
                preflight_scenes,
                draws_per_setting=config.preflight_draws,
            )
            if config.resume
            else (False, None)
        )
        if pre_done and pre_manifest is not None:
            logger.info("Resuming: skipping completed stage 'preflight'.")
            stage_status["preflight"] = "skipped_resumed"
        else:
            client, server_meta = await primary_session.ensure_client()
            pre_manifest = await execute_stage(
                stage="preflight",
                client=client,
                scenes=preflight_scenes,
                output_dir=stages_dir,
                draws_per_setting=config.preflight_draws,
                shuffle_seed=config.shuffle_seed,
                server_metadata=server_meta,
                hf_metadata=primary_session.hf_metadata,
                gpus=gpus,
            )
            stage_status["preflight"] = "executed"
        stage_manifests["preflight"] = pre_manifest

        selection = pre_manifest.get("preflight_selection") or {}
        if not selection.get("passed"):
            reason = selection.get("halted_reason") or "Preflight criteria failed."
            raise RuntimeError(f"Phase 3 pipeline halted after preflight: {reason}")
        selected_t_cap = canonical_temperature(float(selection["selected_t_cap"]))
        selected_grid = tuple(canonical_temperature(float(t)) for t in selection["selected_grid"])
        logger.info("Frozen preflight cap T_cap=%.2f with grid=%s", selected_t_cap, selected_grid)

        # 2. Pilot on dev_pilot using the exact frozen grid.
        pil_done, pil_manifest = (
            _is_pilot_complete(
                stages_dir,
                pilot_scenes,
                grid=selected_grid,
                draws_per_setting=config.draws_per_setting,
            )
            if config.resume
            else (False, None)
        )
        if pil_done and pil_manifest is not None:
            logger.info("Resuming: skipping completed stage 'pilot'.")
            stage_status["pilot"] = "skipped_resumed"
        else:
            client, server_meta = await primary_session.ensure_client()
            pil_manifest = await execute_stage(
                stage="pilot",
                client=client,
                scenes=pilot_scenes,
                output_dir=stages_dir,
                grid=selected_grid,
                draws_per_setting=config.draws_per_setting,
                shuffle_seed=config.shuffle_seed,
                server_metadata=server_meta,
                hf_metadata=primary_session.hf_metadata,
                gpus=gpus,
            )
            stage_status["pilot"] = "executed"
        stage_manifests["pilot"] = pil_manifest

        # 3. Post-pilot exact replay, power calculation, Part 2 hurdle, Part 3 surrogate & candidate pool.
        pilot_split_name = str(pilot_scenes[0].get("split") or "dev_pilot")
        pilot_scene_meta = {str(row["scene_id"]): row for row in pilot_scenes}
        pilot_truths = {sid: float(row["true_count"]) for sid, row in pilot_scene_meta.items()}
        pilot_draws = _load_filtered_draws(
            stages_dir / "pilot_draws.jsonl",
            split=pilot_split_name,
            scene_ids=set(pilot_scene_meta.keys()),
            arm_ids={"pilot"},
            allowed_temps=set(selected_grid),
        )
        pilot_ds = build_pilot_dataset(pilot_draws, pilot_truths, grid=selected_grid)
        fallback_count = pilot_ds.fallback_count
        n_folds = min(5, len(pilot_ds.scene_ids))
        pilot_replay = compute_exact_pilot_replay(
            pilot_ds,
            n_folds=n_folds,
            cv_seed=config.shuffle_seed,
        )
        pilot_diffs = pilot_replay.best_multiset.scene_sle - pilot_replay.best_shared.scene_sle
        power_res: SampleSizeResult = compute_confirmatory_sample_size(
            pilot_diffs,
            delta_min=config.delta_min,
            min_n=60,
            max_n=150,
        )
        n_conf_available = len(confirmatory_scenes)
        power_target_met = n_conf_available >= power_res.n_conf
        if not power_target_met:
            logger.warning(
                "Pre-registered power target N_conf=%d exceeds available confirmatory scenes (%d); "
                "proceeding with all %d scenes and recording shortfall in preregistered_freeze.json.",
                power_res.n_conf,
                n_conf_available,
                n_conf_available,
            )

        part2_summary = fit_part2_hurdle(
            pilot_draws,
            pilot_scene_meta,
            grid=selected_grid,
            fallback_count=fallback_count,
            n_folds=n_folds,
            n_sim=config.part2_n_sim,
            seed=config.shuffle_seed,
        )

        alloc_matrix = np.asarray(
            [multiset_to_temperatures(alloc.multiset, selected_grid) for alloc in pilot_replay.allocations],
            dtype=np.float64,
        )
        loss_vector = np.asarray([alloc.mean_sle for alloc in pilot_replay.allocations], dtype=np.float64)
        surrogate = fit_quadratic_surrogate(alloc_matrix, loss_vector)
        candidate_pool = build_candidate_pool(
            selected_t_cap,
            alloc_matrix,
            loss_vector,
            surrogate,
            b_eval=config.b_eval,
            seed=config.shuffle_seed,
        )

        preregistered_freeze = {
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "primary_model": config.primary_model,
            "transfer_model": None if config.skip_gemma4 else config.transfer_model,
            "selected_t_cap": selected_t_cap,
            "selected_grid": list(selected_grid),
            "preflight_selection": selection,
            "fallback_count": fallback_count,
            "delta_min": config.delta_min,
            "equivalence_margin": config.delta_min,
            "power_analysis": {
                **asdict(power_res),
                "n_conf_available": n_conf_available,
                "power_target_met": power_target_met,
            },
            "pilot_highlights": {
                "num_scenes": pilot_replay.num_scenes,
                "draws_per_temp": pilot_replay.draws_per_temp,
                "best_multiset_temps": list(pilot_replay.best_multiset.temperatures),
                "best_multiset_sle": pilot_replay.best_multiset.mean_sle,
                "best_shared_temp": pilot_replay.best_shared.temperatures[0],
                "best_shared_sle": pilot_replay.best_shared.mean_sle,
                "dev_selected_temp": pilot_replay.baselines["dev_selected"].selected_temperature,
                "cv_multiset_sle": pilot_replay.cv_multiset_sle,
                "cv_shared_sle": pilot_replay.cv_shared_sle,
                "optimism_multiset": pilot_replay.optimism_multiset,
                "optimism_shared": pilot_replay.optimism_shared,
            },
            "part2_nomination": {
                "nominated_mix": list(part2_summary.nominated_mix)
                if part2_summary.nominated_mix is not None
                else None,
                "null_mechanism": part2_summary.null_mechanism,
                "predicted_advantage": part2_summary.predicted_advantage,
                "best_subgroup": part2_summary.best_subgroup,
                "fe_omnibus_p": part2_summary.fe_omnibus_p,
                "occlusion_interaction_p": part2_summary.occlusion_interaction_p,
                "mechanism_summary": part2_summary.mechanism_summary,
            },
            "part3_surrogate": {
                "alpha": surrogate.alpha,
                "loo_rmse": surrogate.loo_rmse,
                "in_sample_r2": surrogate.in_sample_r2,
                "surrogate_1d_opt": list(candidate_pool.surrogate_1d_opt),
                "surrogate_5d_opt": list(candidate_pool.surrogate_5d_opt),
                "b_eval_1d": len(candidate_pool.candidates_1d),
                "b_eval_5d": len(candidate_pool.candidates_5d),
            },
        }
        _write_json(output_dir / "preregistered_freeze.json", preregistered_freeze)

        dev_val_arms, dev_val_vectors, dev_val_families = _build_dev_val_arms(candidate_pool)
        candidates_payload = {
            "t_cap": candidate_pool.t_cap,
            "b_eval": config.b_eval,
            "candidates_1d": [list(c) for c in candidate_pool.candidates_1d],
            "candidates_5d": [list(c) for c in candidate_pool.candidates_5d],
            "surrogate_1d_opt": list(candidate_pool.surrogate_1d_opt),
            "surrogate_5d_opt": list(candidate_pool.surrogate_5d_opt),
            "arms": dev_val_arms,
            "arm_families": dev_val_families,
        }
        _write_json(output_dir / "candidates_dev_val.json", candidates_payload)

        # 4. Equal-budget dev_val_search -> freeze t*_1d, t*_5d, b_hat, and confirmatory arms.
        dv_done, dv_manifest = (
            _is_arm_stage_complete(
                stages_dir,
                "dev_val_search",
                dev_val_scenes,
                grid=selected_grid,
                arms_config=dev_val_arms,
                shuffle_seed=config.shuffle_seed,
            )
            if config.resume
            else (False, None)
        )
        if dv_done and dv_manifest is not None:
            logger.info("Resuming: skipping completed stage 'dev_val_search'.")
            stage_status["dev_val_search"] = "skipped_resumed"
        else:
            client, server_meta = await primary_session.ensure_client()
            dv_manifest = await execute_stage(
                stage="dev_val_search",
                client=client,
                scenes=dev_val_scenes,
                output_dir=stages_dir,
                grid=selected_grid,
                arms_config=dev_val_arms,
                shuffle_seed=config.shuffle_seed,
                server_metadata=server_meta,
                hf_metadata=primary_session.hf_metadata,
                gpus=gpus,
            )
            stage_status["dev_val_search"] = "executed"
        stage_manifests["dev_val_search"] = dv_manifest

        dev_val_split_name = str(dev_val_scenes[0].get("split") or "dev_val")
        dev_val_truths = {str(row["scene_id"]): float(row["true_count"]) for row in dev_val_scenes}
        dev_val_draws = _load_filtered_draws(
            stages_dir / "dev_val_search_draws.jsonl",
            split=dev_val_split_name,
            scene_ids=set(dev_val_truths.keys()),
            arm_ids=set(dev_val_arms.keys()),
        )
        dev_val_freeze = evaluate_dev_val_candidates(
            dev_val_draws,
            dev_val_truths,
            arm_vectors=dev_val_vectors,
            arm_families=dev_val_families,
            fallback_count=fallback_count,
        )
        _write_json(output_dir / "dev_val_freeze.json", dev_val_freeze)

        fixed_arms = _build_confirmatory_fixed_arms(
            grid=selected_grid,
            pilot_replay=pilot_replay,
            part2_summary=part2_summary,
            dev_val_freeze=dev_val_freeze,
        )
        confirmatory_arms_payload = {
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "grid": list(selected_grid),
            "fallback_count": fallback_count,
            "b_hat": dev_val_freeze.b_hat,
            "part2_nominated": "part2_mix" in fixed_arms,
            "include_random_mix": True,
            "include_oracle_closest": True,
            "fixed_arms": fixed_arms,
        }
        _write_json(output_dir / "confirmatory_arms.json", confirmatory_arms_payload)

        # 5. Confirmatory evaluation on held-out confirmatory split.
        conf_done, conf_manifest = (
            _is_arm_stage_complete(
                stages_dir,
                "confirmatory",
                confirmatory_scenes,
                grid=selected_grid,
                arms_config=fixed_arms,
                include_random_mix=True,
                include_oracle_closest=True,
                shuffle_seed=config.shuffle_seed,
            )
            if config.resume
            else (False, None)
        )
        if conf_done and conf_manifest is not None:
            logger.info("Resuming: skipping completed stage 'confirmatory'.")
            stage_status["confirmatory"] = "skipped_resumed"
        else:
            client, server_meta = await primary_session.ensure_client()
            conf_manifest = await execute_stage(
                stage="confirmatory",
                client=client,
                scenes=confirmatory_scenes,
                output_dir=stages_dir,
                grid=selected_grid,
                arms_config=fixed_arms,
                include_random_mix=True,
                include_oracle_closest=True,
                shuffle_seed=config.shuffle_seed,
                server_metadata=server_meta,
                hf_metadata=primary_session.hf_metadata,
                gpus=gpus,
            )
            stage_status["confirmatory"] = "executed"
        stage_manifests["confirmatory"] = conf_manifest

        # 6. OOD transfer on held-out jar shapes (primary model).
        if ood_scenes:
            ood_done, ood_manifest = (
                _is_arm_stage_complete(
                    stages_dir,
                    "ood_transfer",
                    ood_scenes,
                    grid=selected_grid,
                    arms_config=fixed_arms,
                    include_random_mix=True,
                    shuffle_seed=config.shuffle_seed,
                )
                if config.resume
                else (False, None)
            )
            if ood_done and ood_manifest is not None:
                logger.info("Resuming: skipping completed stage 'ood_transfer'.")
                stage_status["ood_transfer"] = "skipped_resumed"
            else:
                client, server_meta = await primary_session.ensure_client()
                ood_manifest = await execute_stage(
                    stage="ood_transfer",
                    client=client,
                    scenes=ood_scenes,
                    output_dir=stages_dir,
                    grid=selected_grid,
                    arms_config=fixed_arms,
                    include_random_mix=True,
                    shuffle_seed=config.shuffle_seed,
                    server_metadata=server_meta,
                    hf_metadata=primary_session.hf_metadata,
                    gpus=gpus,
                )
                stage_status["ood_transfer"] = "executed"
            stage_manifests["ood_transfer"] = ood_manifest

        # 7. External KubriCount transfer (primary model, when manifest provided).
        if kubricount_rows:
            kubri_done, kubri_manifest = (
                _is_arm_stage_complete(
                    stages_dir,
                    "kubricount_transfer",
                    kubricount_rows,
                    grid=selected_grid,
                    arms_config=fixed_arms,
                    include_random_mix=True,
                    shuffle_seed=config.shuffle_seed,
                )
                if config.resume
                else (False, None)
            )
            if kubri_done and kubri_manifest is not None:
                logger.info("Resuming: skipping completed stage 'kubricount_transfer'.")
                stage_status["kubricount_transfer"] = "skipped_resumed"
            else:
                client, server_meta = await primary_session.ensure_client()
                kubri_manifest = await execute_stage(
                    stage="kubricount_transfer",
                    client=client,
                    scenes=kubricount_rows,
                    output_dir=stages_dir,
                    grid=selected_grid,
                    arms_config=fixed_arms,
                    include_random_mix=True,
                    shuffle_seed=config.shuffle_seed,
                    server_metadata=server_meta,
                    hf_metadata=primary_session.hf_metadata,
                    gpus=gpus,
                )
                stage_status["kubricount_transfer"] = "executed"
            stage_manifests["kubricount_transfer"] = kubri_manifest

    # Primary server is now cleanly shut down before launching the Gemma 4 transfer server.
    if not config.skip_gemma4:
        transfer_session = _ModelServerSession(
            model_id=config.transfer_model,
            base_url=config.transfer_base_url,
            host=config.host,
            port=config.port,
            tensor_parallel_size=config.tensor_parallel_size,
            max_model_len=config.max_model_len,
            max_concurrency=config.max_concurrency,
            disable_thinking=True,
            log_path=logs_dir / "vllm_transfer.log",
            health_timeout_s=config.health_timeout_s,
            gpus=gpus,
            container_digest=container_digest,
        )
        async with transfer_session:
            g4_done, g4_manifest = (
                _is_arm_stage_complete(
                    stages_dir,
                    "gemma4_transfer",
                    confirmatory_scenes,
                    grid=selected_grid,
                    arms_config=fixed_arms,
                    include_random_mix=True,
                    shuffle_seed=config.shuffle_seed,
                )
                if config.resume
                else (False, None)
            )
            if g4_done and g4_manifest is not None:
                logger.info("Resuming: skipping completed stage 'gemma4_transfer'.")
                stage_status["gemma4_transfer"] = "skipped_resumed"
            else:
                client, server_meta = await transfer_session.ensure_client()
                g4_manifest = await execute_stage(
                    stage="gemma4_transfer",
                    client=client,
                    scenes=confirmatory_scenes,
                    output_dir=stages_dir,
                    grid=selected_grid,
                    arms_config=fixed_arms,
                    include_random_mix=True,
                    shuffle_seed=config.shuffle_seed,
                    server_metadata=server_meta,
                    hf_metadata=transfer_session.hf_metadata,
                    gpus=gpus,
                )
                stage_status["gemma4_transfer"] = "executed"
            stage_manifests["gemma4_transfer"] = g4_manifest
    else:
        stage_status["gemma4_transfer"] = "skipped_by_flag"

    # 8. Score confirmatory and transfer stages, compute BCa + Holm-Bonferroni, and write report bundle.
    conf_split_name = str(confirmatory_scenes[0].get("split") or "confirmatory")
    conf_draws = _load_filtered_draws(
        stages_dir / "confirmatory_draws.jsonl",
        split=conf_split_name,
        scene_ids={str(row["scene_id"]) for row in confirmatory_scenes},
    )
    conf_scene_ids, conf_scored = _score_stage_arms(
        conf_draws,
        confirmatory_scenes,
        fixed_arms=fixed_arms,
        fallback_count=fallback_count,
        b_hat=dev_val_freeze.b_hat,
        include_random_mix=True,
        include_oracle_closest=True,
    )
    conf_contrasts = _compute_confirmatory_contrasts(
        conf_scored,
        equivalence_margin=config.delta_min,
        n_boot=config.n_boot,
        seed=config.shuffle_seed,
    )
    conf_by_occlusion = _compute_occlusion_breakdown(conf_scene_ids, confirmatory_scenes, conf_scored)

    transfer_summary: dict[str, list[dict[str, Any]]] = {}
    if ood_scenes:
        ood_split_name = str(ood_scenes[0].get("split") or "ood_transfer")
        ood_draws = _load_filtered_draws(
            stages_dir / "ood_transfer_draws.jsonl",
            split=ood_split_name,
            scene_ids={str(row["scene_id"]) for row in ood_scenes},
        )
        _, ood_scored = _score_stage_arms(
            ood_draws,
            ood_scenes,
            fixed_arms=fixed_arms,
            fallback_count=fallback_count,
            b_hat=dev_val_freeze.b_hat,
            include_random_mix=True,
        )
        transfer_summary["ood_transfer"] = _ordered_arm_summary_rows(ood_scored)

    if kubricount_rows:
        kubri_split_name = str(kubricount_rows[0].get("split") or "kubricount_transfer")
        kubri_draws = _load_filtered_draws(
            stages_dir / "kubricount_transfer_draws.jsonl",
            split=kubri_split_name,
            scene_ids={str(row["scene_id"]) for row in kubricount_rows},
        )
        _, kubri_scored = _score_stage_arms(
            kubri_draws,
            kubricount_rows,
            fixed_arms=fixed_arms,
            fallback_count=fallback_count,
            b_hat=dev_val_freeze.b_hat,
            include_random_mix=True,
        )
        transfer_summary["kubricount_transfer"] = _ordered_arm_summary_rows(kubri_scored)

    if not config.skip_gemma4:
        g4_draws = _load_filtered_draws(
            stages_dir / "gemma4_transfer_draws.jsonl",
            split=conf_split_name,
            scene_ids={str(row["scene_id"]) for row in confirmatory_scenes},
        )
        _, g4_scored = _score_stage_arms(
            g4_draws,
            confirmatory_scenes,
            fixed_arms=fixed_arms,
            fallback_count=fallback_count,
            b_hat=dev_val_freeze.b_hat,
            include_random_mix=True,
        )
        transfer_summary["gemma4_frozen_transfer"] = _ordered_arm_summary_rows(g4_scored)

    # NOTE: halo_controller is intentionally omitted (never fabricated) until Halo Async-GRPO training runs.
    results_bundle: dict[str, Any] = {
        "metadata": {
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "primary_model": config.primary_model,
            "transfer_model": None if config.skip_gemma4 else config.transfer_model,
            "benchmark_manifest": str(config.benchmark_manifest),
            "kubricount_manifest": str(config.kubricount_manifest) if config.kubricount_manifest else None,
            "stage_status": stage_status,
            "halo_eval_status": "pending",
        },
        "preregistered_freeze": preregistered_freeze,
        "confirmatory_arms": confirmatory_arms_payload,
        "equivalence_margin": config.delta_min,
        "pilot": pilot_replay,
        "part2": part2_summary,
        "part3": dev_val_freeze,
        "confirmatory_summary": _ordered_arm_summary_rows(conf_scored),
        "confirmatory_contrasts": conf_contrasts,
        "confirmatory_by_occlusion": conf_by_occlusion,
        "transfer": transfer_summary,
    }
    _write_json(output_dir / "results_bundle.json", results_bundle)
    written_report = write_report_bundle(results_bundle, report_dir)

    return {
        "mode": "executed",
        "output_dir": str(output_dir),
        "stage_status": stage_status,
        "selected_t_cap": selected_t_cap,
        "selected_grid": list(selected_grid),
        "preregistered_freeze": str(output_dir / "preregistered_freeze.json"),
        "candidates_dev_val": str(output_dir / "candidates_dev_val.json"),
        "dev_val_freeze": str(output_dir / "dev_val_freeze.json"),
        "confirmatory_arms": str(output_dir / "confirmatory_arms.json"),
        "results_bundle": str(output_dir / "results_bundle.json"),
        "report_artifacts": {key: str(path) for key, path in written_report.items()},
        "halo_eval_status": "pending",
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the turnkey Phase 3 GPU orchestrator."""
    parser = argparse.ArgumentParser(
        description="Run the turnkey, resumable Phase 3 temperature-allocation GPU pipeline."
    )
    parser.add_argument("--benchmark-manifest", type=Path, required=True)
    parser.add_argument("--kubricount-manifest", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--primary-model", default=DEFAULT_PRIMARY_MODEL)
    parser.add_argument("--transfer-model", default=DEFAULT_TRANSFER_MODEL)
    parser.add_argument("--primary-base-url", default=None)
    parser.add_argument("--transfer-base-url", default=None)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--tensor-parallel-size", type=int, default=None)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--max-concurrency", type=int, default=16)
    parser.add_argument("--draws-per-setting", type=int, default=8)
    parser.add_argument("--preflight-draws", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip-gemma4", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--shuffle-seed", type=int, default=0)
    parser.add_argument("--b-eval", type=int, default=20)
    parser.add_argument("--delta-min", type=float, default=0.005)
    parser.add_argument("--n-boot", type=int, default=10000)
    parser.add_argument("--part2-n-sim", type=int, default=1000)
    parser.add_argument("--health-timeout-s", type=float, default=600.0)
    return parser.parse_args(argv)


def config_from_args(args: argparse.Namespace) -> Phase3PipelineConfig:
    """Construct a Phase3PipelineConfig from parsed CLI arguments."""
    return Phase3PipelineConfig(
        benchmark_manifest=args.benchmark_manifest,
        kubricount_manifest=args.kubricount_manifest,
        output_dir=args.output_dir,
        primary_model=args.primary_model,
        transfer_model=args.transfer_model,
        primary_base_url=args.primary_base_url,
        transfer_base_url=args.transfer_base_url,
        host=args.host,
        port=args.port,
        tensor_parallel_size=args.tensor_parallel_size,
        max_model_len=args.max_model_len,
        max_concurrency=args.max_concurrency,
        draws_per_setting=args.draws_per_setting,
        preflight_draws=args.preflight_draws,
        resume=args.resume,
        skip_gemma4=args.skip_gemma4,
        dry_run=args.dry_run,
        shuffle_seed=args.shuffle_seed,
        b_eval=args.b_eval,
        delta_min=args.delta_min,
        n_boot=args.n_boot,
        part2_n_sim=args.part2_n_sim,
        health_timeout_s=args.health_timeout_s,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for executing or dry-running the Phase 3 pipeline."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    config = config_from_args(args)
    summary = asyncio.run(execute_phase3_pipeline(config))
    sys.stdout.write(json.dumps(to_json_compatible(summary), indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
