"""Self-contained vLLM server lifecycle manager and inference stage CLI runner."""

import argparse
import asyncio
import contextlib
import importlib.metadata
import json
import logging
import math
import os
import random
import signal
import subprocess
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from .client import (
    DEFAULT_PILOT_GRID,
    AsyncInferenceClient,
    DrawSpec,
    canonical_temperature,
    run_preflight_with_fallback,
)
from .parser import FAILURE_REASONS

logger = logging.getLogger(__name__)

STAGES: tuple[str, ...] = (
    "preflight",
    "pilot",
    "dev_val_search",
    "confirmatory",
    "ood_transfer",
    "kubricount_transfer",
    "gemma4_transfer",
)
STAGE_DEFAULT_SPLIT: dict[str, str] = {
    "preflight": "preflight",
    "pilot": "dev_pilot",
    "dev_val_search": "dev_val",
    "confirmatory": "confirmatory",
    "ood_transfer": "ood_transfer",
    "kubricount_transfer": "kubricount_transfer",
    "gemma4_transfer": "confirmatory",
}
QWEN3_VL_PIXEL_BUDGET = 589824  # 768 * 768 = 576 patches at Qwen3-VL's 32px stride
_HIGH_VRAM_SINGLE_GPU_MIB = 92000


@dataclass(frozen=True, slots=True)
class GpuInfo:
    """Hardware descriptor returned by ``nvidia-smi``."""

    index: int
    name: str
    memory_mib: int


def query_gpu_metadata() -> list[GpuInfo]:
    """Query visible NVIDIA GPUs via ``nvidia-smi``; returns empty list if unavailable."""
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
    except (FileNotFoundError, subprocess.SubprocessError):
        return []

    visible_env = os.environ.get("CUDA_VISIBLE_DEVICES")
    visible_indices: set[int] | None = None
    if visible_env:
        parsed_indices: set[int] = set()
        for token in visible_env.split(","):
            token = token.strip()
            if token.isdigit():
                parsed_indices.add(int(token))
        if parsed_indices:
            visible_indices = parsed_indices

    gpus: list[GpuInfo] = []
    for raw_line in proc.stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 3:
            continue
        idx = int(parts[0])
        if visible_indices is not None and idx not in visible_indices:
            continue
        gpus.append(GpuInfo(index=idx, name=parts[1], memory_mib=int(float(parts[2]))))
    return gpus


def is_qwen3_vl_model(model_id: str, model_type: str | None = None) -> bool:
    """Return True when ``model_id`` or ``model_type`` identifies a Qwen3-VL model."""
    lowered = model_id.lower()
    if "qwen3-vl" in lowered or "qwen3_vl" in lowered:
        return True
    return bool(model_type and model_type.lower().startswith("qwen3_vl"))


def is_gemma4_model(model_id: str, model_type: str | None = None) -> bool:
    """Return True when ``model_id`` or ``model_type`` identifies a Gemma 4 model."""
    lowered = model_id.lower()
    if "gemma-4" in lowered or "gemma4" in lowered:
        return True
    return bool(model_type and model_type.lower().startswith("gemma4"))


def resolve_tensor_parallel_size(
    model_id: str,
    gpus: Sequence[GpuInfo],
    requested_tp: int | None = None,
) -> int:
    """Resolve TP=1 vs TP=2 from explicit override, GPU VRAM, and model size."""
    if requested_tp is not None:
        if requested_tp < 1:
            raise ValueError(f"tensor_parallel_size must be >= 1, got {requested_tp}.")
        return int(requested_tp)
    if not gpus:
        return 1
    lowered = model_id.lower()
    needs_two_on_80gb = "30b" in lowered or "32b" in lowered or "35b" in lowered
    min_mem_mib = min(gpu.memory_mib for gpu in gpus)
    if needs_two_on_80gb and min_mem_mib < _HIGH_VRAM_SINGLE_GPU_MIB and len(gpus) >= 2:
        return 2
    return 1


def build_vllm_serve_command(
    model_id: str,
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
    tensor_parallel_size: int = 1,
    max_model_len: int = 4096,
    dtype: str = "bfloat16",
    model_type: str | None = None,
    extra_args: Sequence[str] = (),
) -> list[str]:
    """Construct the frozen ``vllm serve`` command line for a multimodal checkpoint."""
    cmd = [
        "vllm",
        "serve",
        model_id,
        "--host",
        host,
        "--port",
        str(port),
        "--dtype",
        dtype,
        "--max-model-len",
        str(max_model_len),
        "--generation-config",
        "vllm",
        "--enable-prefix-caching",
        "--limit-mm-per-prompt",
        json.dumps({"image": 1, "video": 0}),
        "--tensor-parallel-size",
        str(tensor_parallel_size),
    ]
    if is_qwen3_vl_model(model_id, model_type=model_type):
        cmd.extend(
            [
                "--mm-processor-kwargs",
                json.dumps(
                    {
                        "min_pixels": QWEN3_VL_PIXEL_BUDGET,
                        "max_pixels": QWEN3_VL_PIXEL_BUDGET,
                    }
                ),
            ]
        )
    cmd.extend(extra_args)
    return cmd


def _read_package_version(package_name: str) -> str | None:
    try:
        return importlib.metadata.version(package_name)
    except importlib.metadata.PackageNotFoundError:
        return None


def collect_hf_local_metadata(model_id: str) -> dict[str, Any]:
    """Inspect local HuggingFace directory or cache for revision SHA and model config."""
    meta: dict[str, Any] = {
        "model_id": model_id,
        "checkpoint_revision": "unknown",
        "model_type": None,
        "architectures": [],
        "packages": {
            pkg: ver
            for pkg in ("vllm", "transformers", "torch", "httpx")
            if (ver := _read_package_version(pkg)) is not None
        },
    }
    local_dir = Path(model_id)
    config_path: Path | None = None
    if local_dir.is_dir():
        cfg = local_dir / "config.json"
        if cfg.exists():
            config_path = cfg
        head_file = local_dir / ".git" / "HEAD"
        if head_file.exists():
            meta["checkpoint_revision"] = head_file.read_text(encoding="utf-8").strip()
    else:
        hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
        hub_dir = hf_home / "hub" / f"models--{model_id.replace('/', '--')}"
        ref_file = hub_dir / "refs" / "main"
        if ref_file.exists():
            rev = ref_file.read_text(encoding="utf-8").strip()
            meta["checkpoint_revision"] = rev
            cfg = hub_dir / "snapshots" / rev / "config.json"
            if cfg.exists():
                config_path = cfg

    if config_path is not None:
        cfg_data = json.loads(config_path.read_text(encoding="utf-8"))
        meta["model_type"] = cfg_data.get("model_type")
        meta["architectures"] = cfg_data.get("architectures") or []
    return meta


def collect_container_digest() -> str:
    """Read container digest from standard Halo environment variables or metadata files."""
    for env_var in ("HALO_CONTAINER_DIGEST", "CONTAINER_DIGEST", "IMAGE_DIGEST"):
        value = os.environ.get(env_var)
        if value:
            return value.strip()
    digest_file = Path("/etc/halo-image-digest")
    if digest_file.exists():
        return digest_file.read_text(encoding="utf-8").strip()
    return "unknown"


async def wait_for_vllm_health(
    base_url: str,
    *,
    proc: subprocess.Popen[str] | None = None,
    timeout_s: float = 300.0,
    poll_interval_s: float = 1.0,
    transport: httpx.AsyncBaseTransport | None = None,
) -> None:
    """Poll ``/health`` until vLLM responds 200 OK or raise on process crash/timeout."""
    deadline = time.monotonic() + timeout_s
    health_url = f"{base_url.rstrip('/')}/health"
    kwargs: dict[str, Any] = {"timeout": 5.0}
    if transport is not None:
        kwargs["transport"] = transport

    async with httpx.AsyncClient(**kwargs) as client:
        while True:
            if proc is not None and (rc := proc.poll()) is not None:
                raise RuntimeError(f"vLLM server exited prematurely with return code {rc}.")
            try:
                resp = await client.get(health_url)
                if resp.status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out waiting {timeout_s:.1f}s for vLLM health at {health_url}.")
            await asyncio.sleep(poll_interval_s)


async def fetch_server_metadata(
    base_url: str,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
) -> dict[str, Any]:
    """Query ``/v1/models`` (and ``/version`` when exposed) from a live OpenAI/vLLM server."""
    base = base_url.rstrip("/")
    kwargs: dict[str, Any] = {"timeout": 10.0}
    if transport is not None:
        kwargs["transport"] = transport

    info: dict[str, Any] = {"models": [], "vllm_version": None}
    async with httpx.AsyncClient(**kwargs) as client:
        models_resp = await client.get(f"{base}/v1/models")
        models_resp.raise_for_status()
        models_data = models_resp.json()
        info["models"] = models_data.get("data") or []
        try:
            ver_resp = await client.get(f"{base}/version")
            if ver_resp.status_code == 200:
                info["vllm_version"] = ver_resp.json().get("version")
        except (httpx.HTTPError, ValueError):
            pass
    return info


class VllmServerProcess:
    """Context-managed ``vllm serve`` subprocess with clean process-group teardown."""

    def __init__(
        self,
        cmd: Sequence[str],
        log_path: Path,
        *,
        env_overrides: Mapping[str, str] | None = None,
        shutdown_timeout_s: float = 15.0,
    ) -> None:
        self.cmd = list(cmd)
        self.log_path = log_path
        self.env_overrides = dict(env_overrides or {})
        self.shutdown_timeout_s = shutdown_timeout_s
        self.proc: subprocess.Popen[str] | None = None
        self._log_handle: Any = None

    def __enter__(self) -> "VllmServerProcess":
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_handle = self.log_path.open("w", encoding="utf-8")
        env = dict(os.environ)
        env["VLLM_USE_V2_MODEL_RUNNER"] = "1"
        env.update(self.env_overrides)
        logger.info("Starting vLLM server: %s", " ".join(self.cmd))
        self.proc = subprocess.Popen(
            self.cmd,
            env=env,
            stdout=self._log_handle,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
        return self

    def terminate(self) -> None:
        """Send SIGTERM to the server process group and fall back to SIGKILL after timeout."""
        if self.proc is None:
            return
        if self.proc.poll() is None:
            logger.info("Terminating vLLM server pid=%d", self.proc.pid)
            with contextlib.suppress(ProcessLookupError):
                os.killpg(self.proc.pid, signal.SIGTERM)
            try:
                self.proc.wait(timeout=self.shutdown_timeout_s)
            except subprocess.TimeoutExpired:
                logger.warning("vLLM server pid=%d did not exit cleanly; sending SIGKILL.", self.proc.pid)
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(self.proc.pid, signal.SIGKILL)
                self.proc.wait(timeout=5.0)
        if self._log_handle is not None:
            self._log_handle.close()
            self._log_handle = None

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.terminate()


def load_scene_manifest(manifest_path: Path, *, split_filter: str | None = None) -> list[dict[str, Any]]:
    """Load scenes from a JSON list, dict(scenes=...), or JSONL manifest and resolve image paths."""
    raw_text = manifest_path.read_text(encoding="utf-8").strip()
    if not raw_text:
        return []
    parsed: Any = None
    is_single_json = False
    if manifest_path.suffix.lower() != ".jsonl":
        try:
            parsed = json.loads(raw_text)
            is_single_json = True
        except json.JSONDecodeError:
            is_single_json = False

    if is_single_json:
        if isinstance(parsed, dict):
            if "scenes" in parsed:
                rows = list(parsed["scenes"])
            elif "records" in parsed:
                rows = list(parsed["records"])
            else:
                raise ValueError(f"Unsupported manifest dict keys in {manifest_path}: {sorted(parsed.keys())}")
        elif isinstance(parsed, list):
            rows = parsed
        else:
            raise ValueError(f"Unsupported manifest root type in {manifest_path}: {type(parsed).__name__}")
    else:
        rows = [json.loads(line) for line in raw_text.splitlines() if line.strip()]

    base_dir = manifest_path.parent
    scenes: list[dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        if split_filter is not None and item.get("split") != split_filter:
            continue
        img = Path(str(item["image_path"]))
        if not img.exists():
            candidates = [base_dir / img] if not img.is_absolute() else []
            candidates.append(base_dir / "images" / img.name)
            for candidate in candidates:
                if candidate.exists():
                    item["image_path"] = str(candidate)
                    break
        scenes.append(item)
    return scenes


def _sample_random_mix_tuple(
    grid: Sequence[float],
    scene_id: str,
    seed: int = 0,
) -> list[float]:
    """Sample an i.i.d. uniform 5-tuple from ``grid``, rejecting all-equal tuples."""
    if len(grid) < 2:
        raise ValueError("random_mix requires at least 2 distinct grid temperatures.")
    rng = random.Random(f"random_mix|{seed}|{scene_id}")
    while True:
        picks = [canonical_temperature(rng.choice(grid)) for _ in range(5)]
        if len(set(picks)) >= 2:
            return picks


def _build_arm_specs(
    scenes: Sequence[Mapping[str, Any]],
    *,
    split: str,
    arms: Mapping[str, Sequence[float]],
) -> list[DrawSpec]:
    """Build independent DrawSpecs for fixed temperature-vector arms."""
    specs: list[DrawSpec] = []
    for arm_id, temps in arms.items():
        for scene in scenes:
            scene_id = str(scene["scene_id"])
            image_path = str(scene["image_path"])
            scene_prompt = str(scene["prompt"]) if scene.get("prompt") else None
            for draw_idx, temp in enumerate(temps):
                specs.append(
                    DrawSpec(
                        split=split,
                        arm_id=str(arm_id),
                        scene_id=scene_id,
                        image_path=image_path,
                        temperature=canonical_temperature(float(temp)),
                        draw_idx=draw_idx,
                        prompt=scene_prompt,
                    )
                )
    return specs


async def _run_oracle_closest_arm(
    client: AsyncInferenceClient,
    scenes: Sequence[Mapping[str, Any]],
    grid: Sequence[float],
    *,
    split: str,
    output_jsonl: Path,
    shuffle_seed: int,
) -> list[dict[str, Any]]:
    """Run the 10-call oracle closest-guess baseline (5 grid probes + 5 fresh draws)."""
    probe_specs: list[DrawSpec] = []
    for scene in scenes:
        scene_id = str(scene["scene_id"])
        image_path = str(scene["image_path"])
        scene_prompt = str(scene["prompt"]) if scene.get("prompt") else None
        for draw_idx, temp in enumerate(grid):
            probe_specs.append(
                DrawSpec(
                    split=split,
                    arm_id="oracle_closest_probe",
                    scene_id=scene_id,
                    image_path=image_path,
                    temperature=canonical_temperature(temp),
                    draw_idx=draw_idx,
                    prompt=scene_prompt,
                )
            )
    probe_records = await client.run_draws(
        probe_specs,
        output_jsonl=output_jsonl,
        shuffle_seed=shuffle_seed,
        resume=True,
    )

    probes_by_scene: dict[str, list[dict[str, Any]]] = {}
    for rec in probe_records:
        probes_by_scene.setdefault(str(rec["scene_id"]), []).append(rec)

    followup_specs: list[DrawSpec] = []
    min_grid_temp = min(canonical_temperature(t) for t in grid)
    for scene in scenes:
        scene_id = str(scene["scene_id"])
        image_path = str(scene["image_path"])
        scene_prompt = str(scene["prompt"]) if scene.get("prompt") else None
        raw_truth = scene.get("true_count")
        if raw_truth is None or isinstance(raw_truth, bool) or float(raw_truth) <= 0.0:
            raise ValueError(
                f"Scene {scene_id!r} missing positive 'true_count'; cannot run oracle_closest on public manifests."
            )
        truth = float(raw_truth)
        best_temp = min_grid_temp
        best_err = float("inf")
        for rec in sorted(probes_by_scene.get(scene_id, []), key=lambda item: float(item["T"])):
            if rec.get("valid") and rec.get("parsed_count"):
                err = abs(math.log10(float(rec["parsed_count"]) / truth))
                if err < best_err - 1e-12:
                    best_err = err
                    best_temp = float(rec["T"])
        for draw_idx in range(1, 6):
            followup_specs.append(
                DrawSpec(
                    split=split,
                    arm_id="oracle_closest_followup",
                    scene_id=scene_id,
                    image_path=image_path,
                    temperature=canonical_temperature(best_temp),
                    draw_idx=draw_idx,
                    prompt=scene_prompt,
                )
            )
    followup_records = await client.run_draws(
        followup_specs,
        output_jsonl=output_jsonl,
        shuffle_seed=shuffle_seed + 1,
        resume=True,
    )
    return [*probe_records, *followup_records]


def _summarize_records(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Summarize completion validity, failure modes, tokens, and latency."""
    total = len(records)
    valid_count = sum(1 for rec in records if bool(rec.get("valid")))
    failure_counts = Counter(str(rec.get("failure_reason") or "none") for rec in records)
    latencies = [float(rec["latency_ms"]) for rec in records if rec.get("latency_ms") is not None]
    prompt_tokens = sum(int(rec["prompt_tokens"]) for rec in records if rec.get("prompt_tokens") is not None)
    completion_tokens = sum(
        int(rec["completion_tokens"]) for rec in records if rec.get("completion_tokens") is not None
    )
    return {
        "total_calls": total,
        "valid_calls": valid_count,
        "valid_rate": (valid_count / total) if total else 0.0,
        "failure_counts": {reason: failure_counts.get(reason, 0) for reason in FAILURE_REASONS},
        "total_prompt_tokens": prompt_tokens,
        "total_completion_tokens": completion_tokens,
        "mean_latency_ms": (sum(latencies) / len(latencies)) if latencies else None,
    }


async def execute_stage(
    *,
    stage: str,
    client: AsyncInferenceClient,
    scenes: Sequence[Mapping[str, Any]],
    output_dir: Path,
    grid: Sequence[float] = DEFAULT_PILOT_GRID,
    draws_per_setting: int = 8,
    arms_config: Mapping[str, Sequence[float]] | None = None,
    include_random_mix: bool = False,
    include_oracle_closest: bool = False,
    shuffle_seed: int = 0,
    server_metadata: Mapping[str, Any] | None = None,
    hf_metadata: Mapping[str, Any] | None = None,
    gpus: Sequence[GpuInfo] = (),
) -> dict[str, Any]:
    """Run one frozen inference stage and write JSONL draws plus a stage manifest."""
    if stage not in STAGES:
        raise ValueError(f"Unknown stage {stage!r}; expected one of {STAGES}.")
    if not scenes:
        raise ValueError(f"Stage {stage!r} received zero scenes.")
    output_dir.mkdir(parents=True, exist_ok=True)
    draws_path = output_dir / f"{stage}_draws.jsonl"
    split_name = str(scenes[0].get("split") or stage)

    stage_extra: dict[str, Any] = {}
    if stage == "preflight":
        selection = await run_preflight_with_fallback(
            client,
            scenes,
            output_jsonl=draws_path,
            split=split_name,
            draws_per_setting=draws_per_setting,
            shuffle_seed=shuffle_seed,
        )
        all_records = []
        active_grid: tuple[float, ...] = ()
        if selection.selected_grid:
            active_grid = selection.selected_grid
        elif selection.evaluations:
            active_grid = selection.evaluations[-1].grid
        allowed_temps = {canonical_temperature(t) for t in active_grid}
        allowed_scenes = {str(s["scene_id"]) for s in scenes}
        if draws_path.exists():
            raw_records = [
                json.loads(line) for line in draws_path.read_text(encoding="utf-8").splitlines() if line.strip()
            ]
            all_records = [
                rec
                for rec in raw_records
                if rec.get("split") == split_name
                and rec.get("arm_id") == "preflight"
                and str(rec.get("scene_id")) in allowed_scenes
                and canonical_temperature(float(rec["T"])) in allowed_temps
            ]
        stage_extra["preflight_selection"] = asdict(selection)
        summary_path = output_dir / "preflight_summary.json"
        summary_path.write_text(json.dumps(asdict(selection), indent=2), encoding="utf-8")
    elif stage == "pilot":
        specs = _build_arm_specs(
            scenes,
            split=split_name,
            arms={
                f"pilot_T{canonical_temperature(t):.2f}": [canonical_temperature(t)] * draws_per_setting for t in grid
            },
        )
        # Keep pilot arm_id canonical ("pilot") with distinct T and draw_idx per grid point.
        pilot_specs: list[DrawSpec] = []
        for scene in scenes:
            scene_id = str(scene["scene_id"])
            image_path = str(scene["image_path"])
            scene_prompt = str(scene["prompt"]) if scene.get("prompt") else None
            for temp in grid:
                for draw_idx in range(draws_per_setting):
                    pilot_specs.append(
                        DrawSpec(
                            split=split_name,
                            arm_id="pilot",
                            scene_id=scene_id,
                            image_path=image_path,
                            temperature=canonical_temperature(temp),
                            draw_idx=draw_idx,
                            prompt=scene_prompt,
                        )
                    )
        del specs
        all_records = await client.run_draws(
            pilot_specs,
            output_jsonl=draws_path,
            shuffle_seed=shuffle_seed,
            resume=True,
        )
    else:
        arms: dict[str, Sequence[float]] = dict(arms_config or {"5_greedy": [0.0] * 5, "1_greedy": [0.0]})
        specs = _build_arm_specs(scenes, split=split_name, arms=arms)
        if include_random_mix:
            for scene in scenes:
                scene_id = str(scene["scene_id"])
                image_path = str(scene["image_path"])
                scene_prompt = str(scene["prompt"]) if scene.get("prompt") else None
                sampled_temps = _sample_random_mix_tuple(grid, scene_id=scene_id, seed=shuffle_seed)
                for draw_idx, temp in enumerate(sampled_temps):
                    specs.append(
                        DrawSpec(
                            split=split_name,
                            arm_id="random_mix",
                            scene_id=scene_id,
                            image_path=image_path,
                            temperature=temp,
                            draw_idx=draw_idx,
                            prompt=scene_prompt,
                        )
                    )
        all_records = await client.run_draws(
            specs,
            output_jsonl=draws_path,
            shuffle_seed=shuffle_seed,
            resume=True,
        )
        if include_oracle_closest:
            oracle_records = await _run_oracle_closest_arm(
                client,
                scenes,
                grid,
                split=split_name,
                output_jsonl=draws_path,
                shuffle_seed=shuffle_seed + 1000,
            )
            all_records.extend(oracle_records)

    manifest = {
        "stage": stage,
        "split": split_name,
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "num_scenes": len(scenes),
        "grid": [canonical_temperature(t) for t in grid],
        "draws_jsonl": str(draws_path),
        "model_id": client.model_id,
        "checkpoint_revision": client.checkpoint_revision,
        "container_digest": client.container_digest,
        "disable_thinking": client.disable_thinking,
        "gpus": [asdict(gpu) for gpu in gpus],
        "hf_metadata": dict(hf_metadata or {}),
        "server_metadata": dict(server_metadata or {}),
        "summary": _summarize_records(all_records),
        **stage_extra,
    }
    manifest_path = output_dir / f"{stage}_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def _load_arms_argument(arms_json: Path | None, candidates_json: Path | None) -> dict[str, list[float]] | None:
    """Load arm vectors from ``--arms-json`` or Part 3 ``--candidates-json``."""
    if arms_json is not None:
        raw = json.loads(arms_json.read_text(encoding="utf-8"))
        return {str(name): [float(t) for t in temps] for name, temps in raw.items()}
    if candidates_json is not None:
        raw = json.loads(candidates_json.read_text(encoding="utf-8"))
        arms: dict[str, list[float]] = {}
        for idx, cand in enumerate(raw.get("candidates_1d", [])):
            vec = [float(cand)] * 5 if isinstance(cand, (int, float)) else [float(x) for x in cand]
            arms[f"1d_{idx:02d}"] = vec
        for idx, cand in enumerate(raw.get("candidates_5d", [])):
            arms[f"5d_{idx:02d}"] = [float(x) for x in cand]
        return arms
    return None


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the vLLM inference stage runner."""
    parser = argparse.ArgumentParser(description="Run frozen VLM jar-counting inference stages against vLLM.")
    parser.add_argument("--stage", required=True, choices=STAGES)
    parser.add_argument("--manifest", type=Path, required=True, help="Path to scene manifest JSON/JSONL.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", default="Qwen/Qwen3-VL-30B-A3B-Instruct")
    parser.add_argument("--base-url", default=None, help="Existing OpenAI/vLLM URL (skips local server launch).")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--tensor-parallel-size", type=int, default=None)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--split", default=None, help="Optional split filter on the scene manifest.")
    parser.add_argument("--grid", type=float, nargs="+", default=list(DEFAULT_PILOT_GRID))
    parser.add_argument("--draws-per-setting", type=int, default=None)
    parser.add_argument("--arms-json", type=Path, default=None)
    parser.add_argument("--candidates-json", type=Path, default=None)
    parser.add_argument("--include-random-mix", action="store_true")
    parser.add_argument("--include-oracle-closest", action="store_true")
    parser.add_argument("--disable-thinking", action="store_true")
    parser.add_argument("--max-concurrency", type=int, default=16)
    parser.add_argument("--shuffle-seed", type=int, default=0)
    parser.add_argument("--health-timeout-s", type=float, default=300.0)
    return parser.parse_args(argv)


async def run_cli(args: argparse.Namespace) -> dict[str, Any]:
    """Execute the configured vLLM server + inference stage end to end."""
    if args.split is not None:
        scenes = load_scene_manifest(args.manifest, split_filter=args.split)
    else:
        all_manifest_rows = load_scene_manifest(args.manifest, split_filter=None)
        present_splits = {str(r["split"]) for r in all_manifest_rows if r.get("split")}
        if not present_splits:
            scenes = all_manifest_rows
        else:
            default_split = STAGE_DEFAULT_SPLIT[args.stage]
            scenes = [r for r in all_manifest_rows if r.get("split") == default_split]
            if not scenes:
                raise ValueError(
                    f"Stage {args.stage!r} requires split {default_split!r}, "
                    f"but manifest {args.manifest} only contains {sorted(present_splits)}."
                )
    gpus = query_gpu_metadata()
    hf_meta = collect_hf_local_metadata(args.model)
    container_digest = collect_container_digest()
    disable_thinking = bool(args.disable_thinking or args.stage == "gemma4_transfer" or is_gemma4_model(args.model))
    draws_per_setting = args.draws_per_setting
    if draws_per_setting is None:
        draws_per_setting = 4 if args.stage == "preflight" else 8
    arms_config = _load_arms_argument(args.arms_json, args.candidates_json)

    async def _run_against_url(base_url: str) -> dict[str, Any]:
        server_meta = await fetch_server_metadata(base_url)
        client = AsyncInferenceClient(
            base_url=base_url,
            model_id=args.model,
            checkpoint_revision=str(hf_meta.get("checkpoint_revision") or "unknown"),
            container_digest=container_digest,
            disable_thinking=disable_thinking,
            max_concurrency=args.max_concurrency,
        )
        return await execute_stage(
            stage=args.stage,
            client=client,
            scenes=scenes,
            output_dir=args.output_dir,
            grid=args.grid,
            draws_per_setting=draws_per_setting,
            arms_config=arms_config,
            include_random_mix=args.include_random_mix,
            include_oracle_closest=args.include_oracle_closest,
            shuffle_seed=args.shuffle_seed,
            server_metadata=server_meta,
            hf_metadata=hf_meta,
            gpus=gpus,
        )

    if args.base_url:
        await wait_for_vllm_health(args.base_url, timeout_s=args.health_timeout_s)
        return await _run_against_url(args.base_url)

    tp_size = resolve_tensor_parallel_size(args.model, gpus, requested_tp=args.tensor_parallel_size)
    cmd = build_vllm_serve_command(
        args.model,
        host=args.host,
        port=args.port,
        tensor_parallel_size=tp_size,
        max_model_len=args.max_model_len,
        model_type=hf_meta.get("model_type"),
    )
    server_url = f"http://{args.host}:{args.port}"
    log_path = args.output_dir / f"vllm_{args.stage}.log"
    with VllmServerProcess(cmd, log_path) as server:
        await wait_for_vllm_health(server_url, proc=server.proc, timeout_s=args.health_timeout_s)
        return await _run_against_url(server_url)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for launching a stage against local or remote vLLM."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    manifest = asyncio.run(run_cli(args))
    logger.info(
        "Stage %s finished: %d/%d valid calls, manifest at %s",
        manifest["stage"],
        manifest["summary"]["valid_calls"],
        manifest["summary"]["total_calls"],
        args.output_dir / f"{args.stage}_manifest.json",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
